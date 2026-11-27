"""Shared evaluation: every method is scored on the same test candidates and labels.

Main label  big_exit_lower : IPO, or disclosed acquisition >= $100M (observed big exits)
Bound label big_exit_upper : also counts undisclosed acquisitions as big
Ties in a ranking are broken by the order of test samples (sorted by company id).
"""
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import paths
from .configs import DAYS_PER_MONTH, FUNDING_TOKENS, TERMINAL_TOKENS

TOP_K_VALUES = (50, 100, 200, 500)


def sort_test_samples(test_samples: pd.DataFrame) -> pd.DataFrame:
    return test_samples.sort_values("company_id").reset_index(drop=True)


def save_scores(setup_name: str, method_name: str, test_samples: pd.DataFrame,
                big_exit_score: np.ndarray, extra_columns: Optional[Dict[str, np.ndarray]] = None,
                scores_dir: Path = None) -> Path:
    scores_dir = Path(scores_dir or paths.SCORES_DIR) / setup_name
    scores_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"sample_id": test_samples.sample_id.values, "company_id": test_samples.company_id.values,
                          "big_exit_score": big_exit_score})
    for column_name, values in (extra_columns or {}).items():
        table[column_name] = values
    output_path = scores_dir / f"{method_name}.csv"
    table.to_csv(output_path, index=False)
    return output_path


def load_all_scores(setup_name: str, test_samples: pd.DataFrame, scores_dir: Path = None) -> Dict[str, np.ndarray]:
    scores_dir = Path(scores_dir or paths.SCORES_DIR) / setup_name
    scores = {}
    for score_file in sorted(scores_dir.glob("*.csv")):
        table = pd.read_csv(score_file).set_index("sample_id")
        scores[score_file.stem] = table.big_exit_score.reindex(test_samples.sample_id).to_numpy()
    return scores


def top_k_indices(score: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-score, kind="stable")[:k]


def ranking_metrics(score: np.ndarray, big_exit: np.ndarray, any_exit: np.ndarray,
                    top_k_values: Iterable[int] = TOP_K_VALUES) -> Dict[str, float]:
    metrics = {"auroc": roc_auc_score(big_exit, score), "auprc": average_precision_score(big_exit, score)}
    for k in top_k_values:
        chosen = top_k_indices(score, k)
        metrics[f"big@{k}"] = float(big_exit[chosen].sum())
        metrics[f"any@{k}"] = float(any_exit[chosen].sum())
    return metrics


def bootstrap_intervals(score: np.ndarray, big_exit: np.ndarray, any_exit: np.ndarray,
                        number_of_resamples: int = 1000, seed: int = 0,
                        metric_names=("auprc", "big@100", "big@200")) -> Dict[str, tuple]:
    """Company-level bootstrap (one test row per company). Top-K is re-taken inside each resample
    with K scaled to the resample size, so it stays comparable."""
    random_generator = np.random.default_rng(seed)
    number_of_companies = len(score)
    collected = {name: [] for name in metric_names}
    for _ in range(number_of_resamples):
        resample = random_generator.integers(0, number_of_companies, number_of_companies)
        resampled = ranking_metrics(score[resample], big_exit[resample], any_exit[resample])
        for name in metric_names:
            collected[name].append(resampled[name])
    return {name: (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
            for name, values in collected.items()}


def results_table(test_samples: pd.DataFrame, scores_by_method: Dict[str, np.ndarray],
                  number_of_resamples: int = 1000, seed: int = 0) -> pd.DataFrame:
    big_lower = test_samples.big_exit_lower.to_numpy()
    big_upper = test_samples.big_exit_upper.to_numpy()
    any_exit = test_samples.any_exit.to_numpy()
    rows = []
    base_rate = big_lower.mean()
    random_row = {"method": "random (expected)", "auroc": 0.5, "auprc": base_rate}
    for k in TOP_K_VALUES:
        random_row[f"big@{k}"] = k * base_rate
        random_row[f"any@{k}"] = k * any_exit.mean()
    random_row["big@200 upper bound"] = 200 * big_upper.mean()
    rows.append(random_row)
    for method_name, score in scores_by_method.items():
        row = {"method": method_name}
        row.update(ranking_metrics(score, big_lower, any_exit))
        row["big@200 upper bound"] = ranking_metrics(score, big_upper, any_exit)["big@200"]
        if number_of_resamples:
            intervals = bootstrap_intervals(score, big_lower, any_exit, number_of_resamples, seed)
            for name, (low, high) in intervals.items():
                row[f"{name} 95% CI"] = f"[{low:.3g}, {high:.3g}]"
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_table(probability: np.ndarray, labels: np.ndarray, number_of_bins: int = 10) -> pd.DataFrame:
    """Quantile bins of predicted probability; observed rate and counts per bin."""
    bin_edges = np.unique(np.quantile(probability, np.linspace(0, 1, number_of_bins + 1)))
    bin_index = np.clip(np.searchsorted(bin_edges, probability, side="right") - 1, 0, len(bin_edges) - 2)
    table = pd.DataFrame({"bin": bin_index, "predicted": probability, "observed": labels})
    summary = table.groupby("bin").agg(mean_predicted=("predicted", "mean"), observed_rate=("observed", "mean"),
                                       companies=("observed", "size"), positives=("observed", "sum"))
    return summary.reset_index()


def brier_score(probability: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probability - labels) ** 2))


def portfolio_illustration(model_probability: np.ndarray, big_exit: np.ndarray,
                           comparison_scores: Dict[str, np.ndarray], portfolio_size: int = 20,
                           number_of_simulations: int = 10000, seed: int = 0) -> Dict:
    """Illustration only (companies treated as independent, so this is not a portfolio optimiser):
      - the model's predicted distribution of big exits in its own top-`portfolio_size` picks
      - realised big exits of random portfolios of the same size
      - realised big exits of the model's and other methods' top picks
    """
    random_generator = np.random.default_rng(seed)
    model_top = top_k_indices(model_probability, portfolio_size)
    predicted_counts = (random_generator.random((number_of_simulations, portfolio_size))
                        < model_probability[model_top]).sum(1)
    random_counts = np.array([big_exit[random_generator.choice(len(big_exit), portfolio_size, replace=False)].sum()
                              for _ in range(number_of_simulations)])
    realised = {"model top picks": float(big_exit[model_top].sum())}
    for method_name, score in comparison_scores.items():
        realised[f"{method_name} top picks"] = float(big_exit[top_k_indices(score, portfolio_size)].sum())
    return dict(predicted_counts=predicted_counts, random_counts=random_counts, realised=realised,
                predicted_probability_at_least_one=float((predicted_counts >= 1).mean()),
                random_probability_at_least_one=float((random_counts >= 1).mean()))


def real_path_summary(test_samples: pd.DataFrame, test_future_events: pd.DataFrame) -> pd.DataFrame:
    """Same columns as the generated summary, from the observed test futures."""
    events_by_sample = {sample_id: group.sort_values("order") for sample_id, group in test_future_events.groupby("sample_id")}
    rows = []
    for sample in test_samples.itertuples(index=False):
        future = events_by_sample.get(sample.sample_id, test_future_events.iloc[0:0])
        terminal = future[future.token.isin(TERMINAL_TOKENS)]
        rows.append(dict(
            events_in_horizon=len(future),
            first_gap_months=((future.date.iloc[0] - sample.decision_date).days / DAYS_PER_MONTH) if len(future) else np.nan,
            terminal_token=terminal.token.iloc[0] if len(terminal) else "",
            round_log_amounts=future[future.token.isin(FUNDING_TOKENS)].log_amount.dropna().tolist(),
        ))
    return pd.DataFrame(rows)


def save_seed_ensemble(setup_name: str, test_samples: pd.DataFrame, seed_method_names, ensemble_method_name: str,
                       scores_dir: Path = None) -> Optional[Path]:
    """Averages every probability column over the seed score files (a mixture of the trained models)
    and saves it as one more method. Skips if any seed is missing."""
    scores_dir = Path(scores_dir or paths.SCORES_DIR) / setup_name
    files = [scores_dir / f"{name}.csv" for name in seed_method_names]
    if not all(file.exists() for file in files):
        print("ensemble skipped (missing seeds):", ensemble_method_name)
        return None
    tables = [pd.read_csv(file).set_index("sample_id").reindex(test_samples.sample_id) for file in files]
    probability_columns = [column for column in tables[0].columns if column.endswith("_score")]
    averaged = sum(table[probability_columns] for table in tables) / len(tables)
    extra_columns = {column: averaged[column].to_numpy() for column in probability_columns if column != "big_exit_score"}
    return save_scores(setup_name, ensemble_method_name, test_samples, averaged.big_exit_score.to_numpy(),
                       extra_columns, scores_dir=scores_dir.parent)
