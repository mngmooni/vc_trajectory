"""Training loop with KL warm-up, free bits, early stopping, and resumable Drive checkpoints."""
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from . import paths
from .configs import CVAEConfig, EvaluationSetup
from .dataset import SequenceDataset, prepare_training_data
from .models import TrajectoryCVAE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def checkpoint_directory(setup: EvaluationSetup, config: CVAEConfig) -> Path:
    # a short fingerprint of the settings: changing any setting trains into a fresh folder
    fingerprint = hashlib.md5(repr(config).encode()).hexdigest()[:8]
    directory = paths.CHECKPOINTS_DIR / setup.name / config.name / f"seed{config.seed}_{fingerprint}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _to_device(batch: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


@torch.no_grad()
def evaluate_negative_elbo(model: TrajectoryCVAE, loader, device) -> Dict[str, float]:
    model.eval()
    totals, count = {}, 0
    for batch in loader:
        batch = _to_device(batch, device)
        _, report = model(batch, kl_weight=1.0, free_bits_per_dim=0.0)
        size = len(batch["condition"])
        for name, value in report.items():
            totals[name] = totals.get(name, 0.0) + value * size
        count += size
    return {name: value / count for name, value in totals.items()}


def train_trajectory_model(setup: EvaluationSetup, config: CVAEConfig, train_samples, train_future_events,
                           device=None, resume: bool = True) -> Dict:
    """Trains one experiment and returns its training history. Best weights are saved as best.pt."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_directory = checkpoint_directory(setup, config)
    summary_path, history_path = output_directory / "summary.json", output_directory / "history.json"
    if resume and summary_path.exists() and history_path.exists() and (output_directory / "best.pt").exists():
        # finished earlier: reuse it as is (no retraining, validation NLL not re-estimated)
        with open(summary_path) as file:
            summary = json.load(file)
        with open(history_path) as file:
            history = json.load(file)
        print(f"{setup.name} / {config.name} / seed {config.seed}: already trained, reusing "
              f"(validation NLL {summary['validation_nll']:.3f})")
        return dict(history=history, best_validation=summary["best_validation_negative_elbo"],
                    best_epoch=summary["best_epoch"], validation_nll=summary["validation_nll"],
                    checkpoint=str(output_directory / "best.pt"))

    set_seed(config.seed)
    train_tensors, validation_tensors, preprocessor, amount_normalizer = prepare_training_data(
        train_samples, train_future_events, config)
    print(f"{setup.name} / {config.name}: {len(train_tensors['condition']):,} train, "
          f"{len(validation_tensors['condition']):,} validation snapshots")

    train_loader = torch.utils.data.DataLoader(SequenceDataset(train_tensors), batch_size=config.batch_size,
                                               shuffle=True, drop_last=False)
    validation_loader = torch.utils.data.DataLoader(SequenceDataset(validation_tensors), batch_size=1024)

    model = TrajectoryCVAE(condition_dim=train_tensors["condition"].shape[1], config=config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    last_checkpoint_path, best_checkpoint_path = output_directory / "last.pt", output_directory / "best.pt"

    start_epoch, best_validation, epochs_without_improvement, history = 0, float("inf"), 0, []
    if resume and last_checkpoint_path.exists():
        saved = torch.load(last_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        start_epoch, best_validation = saved["epoch"] + 1, saved["best_validation"]
        epochs_without_improvement, history = saved["epochs_without_improvement"], saved["history"]
        print(f"Resumed from epoch {start_epoch}")

    steps_per_epoch = len(train_loader)
    warmup_epochs = config.kl_warmup_epochs if config.use_latent else 0
    warmup_steps = max(1, warmup_epochs * steps_per_epoch)
    for epoch in range(start_epoch, config.max_epochs):
        if epochs_without_improvement >= config.early_stopping_patience:
            break
        model.train()
        epoch_start, running = time.time(), {}
        for step, batch in enumerate(train_loader):
            global_step = epoch * steps_per_epoch + step
            kl_weight = min(1.0, global_step / warmup_steps) if config.use_latent else 0.0
            loss, report = model(_to_device(batch, device), kl_weight=kl_weight,
                                 free_bits_per_dim=config.free_bits_per_dim)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            for name, value in report.items():
                running[name] = running.get(name, 0.0) + value / steps_per_epoch

        validation = evaluate_negative_elbo(model, validation_loader, device)
        still_warming_up = epoch < warmup_epochs          # KL weight below 1: not a finished model yet
        improved = (not still_warming_up) and validation["negative_elbo"] < best_validation
        if improved:
            best_validation, epochs_without_improvement = validation["negative_elbo"], 0
        elif not still_warming_up:
            epochs_without_improvement += 1
        history.append(dict(epoch=epoch, kl_weight=kl_weight, seconds=time.time() - epoch_start,
                            **{f"train_{k}": v for k, v in running.items()},
                            **{f"validation_{k}": v for k, v in validation.items()}))
        print(f"epoch {epoch:2d}  train -ELBO {running['negative_elbo']:.3f}  "
              f"validation -ELBO {validation['negative_elbo']:.3f}  KL {validation['kl']:.3f}"
              f"{'  (warm-up)' if still_warming_up else ''}{'  *' if improved else ''}")

        saved_state = dict(model_state=model.state_dict(), optimizer_state=optimizer.state_dict(), epoch=epoch,
                           best_validation=best_validation, epochs_without_improvement=epochs_without_improvement,
                           history=history, config=config, condition_dim=train_tensors["condition"].shape[1],
                           preprocessor=preprocessor, amount_normalizer=amount_normalizer)
        torch.save(saved_state, last_checkpoint_path)
        if improved:
            torch.save(saved_state, best_checkpoint_path)

    with open(output_directory / "history.json", "w") as file:
        json.dump(history, file, indent=1)

    best_state = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state"])
    validation_nll = estimate_validation_nll(model, validation_loader, device,
                                             config.importance_samples_for_validation_nll)
    print(f"best epoch {best_state['epoch']}: validation -ELBO {best_validation:.3f}, "
          f"validation NLL (importance-weighted) {validation_nll:.3f}")
    with open(output_directory / "summary.json", "w") as file:
        json.dump(dict(best_epoch=best_state["epoch"], best_validation_negative_elbo=best_validation,
                       validation_nll=validation_nll), file, indent=1)
    return dict(history=history, best_validation=best_validation, best_epoch=best_state["epoch"],
                validation_nll=validation_nll, checkpoint=str(best_checkpoint_path))


@torch.no_grad()
def estimate_validation_nll(model: TrajectoryCVAE, loader, device, number_of_samples: int) -> float:
    """Average negative log-likelihood per validation snapshot (exact without z, importance-weighted with z)."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = _to_device(batch, device)
        log_likelihood = model.importance_weighted_log_likelihood(batch, number_of_samples)
        total += -log_likelihood.sum().item()
        count += len(log_likelihood)
    return total / count


def load_trained_model(setup: EvaluationSetup, config: CVAEConfig, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint_directory(setup, config) / "best.pt", map_location=device, weights_only=False)
    model = TrajectoryCVAE(condition_dim=saved["condition_dim"], config=saved["config"]).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model, saved["preprocessor"], saved["amount_normalizer"], saved["history"]
