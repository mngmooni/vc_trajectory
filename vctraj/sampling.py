"""Sampling future paths from a trained model and turning them into probabilities.

Big-exit probability uses a Rao-Blackwellised estimate: at every sampled step we add the
model's probability that *this* event is a big exit (instead of the 0/1 of the sampled event),
then continue the path with the sampled event. Same expectation, much lower Monte Carlo noise
than counting sampled big exits, which matters at a 2-3% base rate.
"""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from .configs import TERMINAL_TOKENS, TOKEN_TO_INDEX, SamplingConfig
from .dataset import AmountNormalizer
from .models import (ACQUISITION_INDEX, CLOSE_INDEX, IPO_INDEX, TERMINAL_INDICES, TrajectoryCVAE,
                     normal_mixture_log_density, normal_mixture_log_survival, sample_normal_mixture)

INDEX_TO_TOKEN = {index: token for token, index in TOKEN_TO_INDEX.items()}


def _initial_state(model: TrajectoryCVAE, condition: torch.Tensor, number_of_latent_draws: Optional[int] = None):
    condition_hidden = model.condition_encoder(condition)
    if model.config.use_latent:
        latent = torch.randn(condition.shape[0], model.config.latent_dim, device=condition.device)
    else:
        latent = torch.zeros(condition.shape[0], model.config.latent_dim, device=condition.device)
    hidden = model.initial_decoder_state(condition_hidden, latent)
    return condition_hidden, hidden, model.start_embedding(condition.shape[0], condition.device)


def _rollout(model: TrajectoryCVAE, condition_hidden, hidden, current_input, elapsed_months, horizon_months: float,
             max_steps: int, amount_normalizer: AmountNormalizer, record_paths: bool):
    """Continues paths from the given decoder state until a terminal event, the horizon, or max_steps."""
    number_of_paths = condition_hidden.shape[0]
    device = condition_hidden.device
    terminal_indices = TERMINAL_INDICES.to(device)
    big_threshold = torch.full((number_of_paths,), amount_normalizer.big_exit_threshold, device=device)
    acquisition_types = torch.full((number_of_paths,), ACQUISITION_INDEX, dtype=torch.long, device=device)

    alive = torch.ones(number_of_paths, dtype=torch.bool, device=device)
    probability = {name: torch.zeros(number_of_paths, device=device)
                   for name in ["big_exit", "big_exit_upper", "any_exit", "closed"]}
    record = dict(events_in_horizon=torch.zeros(number_of_paths, dtype=torch.long, device=device),
                  first_gap_months=torch.full((number_of_paths,), float("nan"), device=device),
                  terminal_index=torch.full((number_of_paths,), -1, dtype=torch.long, device=device),
                  round_log_amounts=[],
                  event_elapsed_months=[], event_type_indices=[], event_is_big_exit=[])   # per step, for drawing example paths

    for step in range(max_steps):
        output, hidden = model.decoder_run(current_input.unsqueeze(1), condition_hidden, hidden)
        output = output.squeeze(1)
        gap_log_weights, gap_means, gap_log_scales = model.gap_parameters(output)
        gap = sample_normal_mixture(gap_log_weights, gap_means, gap_log_scales).exp().clamp(
            min=model.config.minimum_gap_months)
        new_elapsed = elapsed_months + gap
        within = alive & (new_elapsed <= horizon_months)
        weight = within.float()

        type_log_probs = model.type_log_probabilities(output, gap)
        type_probs = type_log_probs.exp()
        disclosure_probability = torch.sigmoid(model.disclosure_head(output).squeeze(-1))
        acquisition_amount = model.amount_parameters(output, acquisition_types)
        big_amount_probability = normal_mixture_log_survival(big_threshold, *acquisition_amount).exp()
        ipo_p, acquisition_p, close_p = type_probs[:, IPO_INDEX], type_probs[:, ACQUISITION_INDEX], type_probs[:, CLOSE_INDEX]

        probability["big_exit"] += weight * (ipo_p + acquisition_p * disclosure_probability * big_amount_probability)
        probability["big_exit_upper"] += weight * (ipo_p + acquisition_p * (
            disclosure_probability * big_amount_probability + 1.0 - disclosure_probability))
        probability["any_exit"] += weight * (ipo_p + acquisition_p)
        probability["closed"] += weight * close_p

        sampled_type = torch.distributions.Categorical(logits=type_log_probs).sample()
        is_acquisition = sampled_type == ACQUISITION_INDEX
        sampled_disclosed = torch.bernoulli(disclosure_probability) * is_acquisition.float()
        sampled_amount = sample_normal_mixture(*model.amount_parameters(output, sampled_type))
        is_terminal = torch.isin(sampled_type, terminal_indices)
        amount_known = (~is_terminal) | (is_acquisition & (sampled_disclosed > 0))

        if record_paths:
            record["events_in_horizon"] += within.long()
            if step == 0:
                record["first_gap_months"] = torch.where(within, gap, record["first_gap_months"])
            record["terminal_index"] = torch.where(within & is_terminal, sampled_type, record["terminal_index"])
            funding_amount = torch.where(within & ~is_terminal, amount_normalizer.destandardize(sampled_amount),
                                         torch.full_like(sampled_amount, float("nan")))
            record["round_log_amounts"].append(funding_amount)
            record["event_elapsed_months"].append(torch.where(within, new_elapsed, torch.full_like(new_elapsed, float("nan"))))
            record["event_type_indices"].append(torch.where(within, sampled_type, torch.full_like(sampled_type, -1)))
            sampled_big_exit = (sampled_type == IPO_INDEX) | (is_acquisition & (sampled_disclosed > 0) & (sampled_amount > big_threshold))
            record["event_is_big_exit"].append(within & sampled_big_exit)

        alive = within & ~is_terminal
        elapsed_months = new_elapsed
        current_input = model.embed_events(sampled_type, gap, sampled_amount * amount_known.float(),
                                           amount_known.float(), sampled_disclosed)
        if not alive.any():
            break
    return probability, record


@torch.no_grad()
def score_companies(model: TrajectoryCVAE, condition_features: np.ndarray, amount_normalizer: AmountNormalizer,
                    horizon_months: float, sampling: SamplingConfig = SamplingConfig(),
                    paths_to_record_per_company: int = 10, device=None):
    """Returns (probabilities table with one row per company, generated path summary table)."""
    device = device or next(model.parameters()).device
    torch.manual_seed(sampling.seed)
    paths_per_company = sampling.paths_per_company
    companies_per_chunk = max(1, sampling.max_paths_per_chunk // paths_per_company)
    probability_rows, path_rows = [], []

    for chunk_start in range(0, len(condition_features), companies_per_chunk):
        chunk = torch.tensor(condition_features[chunk_start: chunk_start + companies_per_chunk],
                             dtype=torch.float32, device=device)
        repeated = chunk.repeat_interleave(paths_per_company, dim=0)
        condition_hidden, hidden, start_input = _initial_state(model, repeated)
        elapsed = torch.zeros(len(repeated), device=device)
        probability, record = _rollout(model, condition_hidden, hidden, start_input, elapsed, horizon_months,
                                       model.config.max_events, amount_normalizer, record_paths=True)
        per_company = {name: values.view(len(chunk), paths_per_company).mean(1).cpu().numpy()
                       for name, values in probability.items()}
        probability_rows.append(pd.DataFrame(per_company))

        keep = torch.arange(len(repeated), device=device).view(len(chunk), paths_per_company)[:, :paths_to_record_per_company].reshape(-1)
        amounts = (torch.stack(record["round_log_amounts"], dim=1)[keep].cpu().numpy()
                   if record["round_log_amounts"] else np.zeros((len(keep), 0)))
        terminal = record["terminal_index"][keep].cpu().numpy()
        path_rows.append(pd.DataFrame({
            "company_position": (chunk_start + keep.cpu().numpy() // paths_per_company),
            "events_in_horizon": record["events_in_horizon"][keep].cpu().numpy(),
            "first_gap_months": record["first_gap_months"][keep].cpu().numpy(),
            "terminal_token": [INDEX_TO_TOKEN.get(int(index), "") for index in terminal],
            "round_log_amounts": [row[~np.isnan(row)].tolist() for row in amounts],
        }))
    return pd.concat(probability_rows, ignore_index=True), pd.concat(path_rows, ignore_index=True)


# ----- scenarios ----------------------------------------------------------------------------
@torch.no_grad()
def scenario_with_fixed_events(model: TrajectoryCVAE, condition_vector: np.ndarray, fixed_events: List[Dict],
                               amount_normalizer: AmountNormalizer, horizon_months: float,
                               number_of_latent_draws: int = 4000, seed: int = 0, device=None) -> Dict[str, float]:
    """P(big exit within the horizon | the fixed events happen), with z re-weighted by how well it
    explains the fixed events (importance weighting). fixed_events: list of
    dict(token='B', months_after_previous=12.0, log_amount=7.3), funding rounds only.
    This is a conditional prediction, not the causal effect of making the event happen."""
    device = device or next(model.parameters()).device
    torch.manual_seed(seed)
    condition = torch.tensor(np.asarray(condition_vector, dtype=np.float32).reshape(1, -1), device=device)
    repeated = condition.repeat(number_of_latent_draws, 1)
    condition_hidden, hidden, current_input = _initial_state(model, repeated)
    log_weight = torch.zeros(number_of_latent_draws, device=device)
    elapsed = torch.zeros(number_of_latent_draws, device=device)

    for event in fixed_events:
        if event["token"] in TERMINAL_TOKENS:
            raise ValueError("fixed events must be funding rounds")
        output, hidden = model.decoder_run(current_input.unsqueeze(1), condition_hidden, hidden)
        output = output.squeeze(1)
        gap = torch.full((number_of_latent_draws,), float(event["months_after_previous"]), device=device)
        event_type = torch.full((number_of_latent_draws,), TOKEN_TO_INDEX[event["token"]], dtype=torch.long, device=device)
        log_weight += normal_mixture_log_density(torch.log(gap), *model.gap_parameters(output)) - torch.log(gap)
        log_weight += model.type_log_probabilities(output, gap).gather(-1, event_type.unsqueeze(-1)).squeeze(-1)
        amount_known = event.get("log_amount") is not None
        standardized = torch.full((number_of_latent_draws,), amount_normalizer.standardize(event["log_amount"])
                                  if amount_known else 0.0, device=device)
        if amount_known:
            log_weight += normal_mixture_log_density(standardized, *model.amount_parameters(output, event_type))
        known = torch.full((number_of_latent_draws,), float(amount_known), device=device)
        current_input = model.embed_events(event_type, gap, standardized, known, torch.zeros_like(known))
        elapsed = elapsed + gap

    remaining_steps = model.config.max_events - len(fixed_events)
    probability, _ = _rollout(model, condition_hidden, hidden, current_input, elapsed, horizon_months,
                              remaining_steps, amount_normalizer, record_paths=False)
    weights = torch.softmax(log_weight, dim=0)
    effective_sample_size = float(1.0 / (weights ** 2).sum())
    result = {name: float((weights * values).sum()) for name, values in probability.items()}
    result["effective_sample_size"] = effective_sample_size
    return result


@torch.no_grad()
def scenario_no_event_before(model: TrajectoryCVAE, condition_vector: np.ndarray, months_without_event: float,
                             amount_normalizer: AmountNormalizer, horizon_months: float,
                             number_of_draws: int = 20000, seed: int = 0, device=None) -> Dict[str, float]:
    """P(big exit | nothing happens in the first `months_without_event` months), by keeping only the
    sampled paths that satisfy the condition (exact conditioning by rejection)."""
    device = device or next(model.parameters()).device
    torch.manual_seed(seed)
    condition = torch.tensor(np.asarray(condition_vector, dtype=np.float32).reshape(1, -1), device=device)
    repeated = condition.repeat(number_of_draws, 1)
    condition_hidden, hidden, start_input = _initial_state(model, repeated)
    probability, record = _rollout(model, condition_hidden, hidden, start_input, torch.zeros(number_of_draws, device=device),
                                   horizon_months, model.config.max_events, amount_normalizer, record_paths=True)
    first_gap = record["first_gap_months"]
    kept = torch.isnan(first_gap) | (first_gap > months_without_event)
    result = {name: float(values[kept].mean()) for name, values in probability.items()}
    result["kept_paths"] = int(kept.sum())
    return result


@torch.no_grad()
def unconditional_scenario(model: TrajectoryCVAE, condition_vector: np.ndarray, amount_normalizer: AmountNormalizer,
                           horizon_months: float, number_of_draws: int = 20000, seed: int = 0, device=None):
    return scenario_no_event_before(model, condition_vector, 0.0, amount_normalizer, horizon_months,
                                    number_of_draws, seed, device)


@torch.no_grad()
def sample_example_paths(model: TrajectoryCVAE, condition_vector: np.ndarray, amount_normalizer: AmountNormalizer,
                         horizon_months: float, number_of_paths: int = 10, seed: int = 0, device=None) -> List[List[Dict]]:
    """Draws full example paths for one company, for plotting. Each path is a list of events
    dict(month=..., token=..., log_amount=... or None), ending at a terminal event or the horizon.
    log_amount is only available for funding rounds. big_exit marks an IPO or a disclosed acquisition of
    at least $100M (the lower-bound label used for the main results)."""
    device = device or next(model.parameters()).device
    torch.manual_seed(seed)
    condition = torch.tensor(np.asarray(condition_vector, dtype=np.float32).reshape(1, -1), device=device)
    repeated = condition.repeat(number_of_paths, 1)
    condition_hidden, hidden, start_input = _initial_state(model, repeated)
    _, record = _rollout(model, condition_hidden, hidden, start_input, torch.zeros(number_of_paths, device=device),
                         horizon_months, model.config.max_events, amount_normalizer, record_paths=True)
    months = torch.stack(record["event_elapsed_months"], dim=1).cpu().numpy()
    types = torch.stack(record["event_type_indices"], dim=1).cpu().numpy()
    amounts = torch.stack(record["round_log_amounts"], dim=1).cpu().numpy()
    big_exit_flags = torch.stack(record["event_is_big_exit"], dim=1).cpu().numpy()
    example_paths = []
    for path_index in range(number_of_paths):
        events = []
        for step in range(months.shape[1]):
            if types[path_index, step] < 0:
                break
            amount = amounts[path_index, step]
            events.append(dict(month=float(months[path_index, step]), token=INDEX_TO_TOKEN[int(types[path_index, step])],
                               log_amount=None if np.isnan(amount) else float(amount),
                               big_exit=bool(big_exit_flags[path_index, step])))
        example_paths.append(events)
    return example_paths
