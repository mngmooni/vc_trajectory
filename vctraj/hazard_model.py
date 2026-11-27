"""Discrete-time competing-risks hazard model: a censoring-aware, non-generative baseline.

Each training snapshot is expanded into quarterly rows from its decision date until a
terminal event or the end of its observation window. Each row's outcome is one of
{no event, big exit, other exit, closed}. A multinomial logistic regression gives the
quarterly hazards, and
    P(big exit within 3 years) = sum_k  P(still alive at quarter k) * hazard_big(k).
Quarters after the observation window are never labelled, so censored snapshots are
used without being treated as failures.
"""
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .configs import BIG_EXIT_LOG10_USD, TERMINAL_TOKENS, EvaluationSetup, FeatureOptions
from .features import FeaturePreprocessor, company_level_split

NO_EVENT, BIG_EXIT, OTHER_EXIT, CLOSED = 0, 1, 2, 3
QUARTERS_PER_YEAR = 4


def _first_terminal_per_sample(future_events: pd.DataFrame) -> pd.DataFrame:
    terminal = future_events[future_events.token.isin(TERMINAL_TOKENS)].sort_values(["sample_id", "order"])
    terminal = terminal.drop_duplicates("sample_id").set_index("sample_id")
    is_big = (terminal.token == "IPO") | ((terminal.token == "ACQ") & (terminal.log_amount >= BIG_EXIT_LOG10_USD))
    terminal["outcome_class"] = np.select([is_big, terminal.token == "ACQ", terminal.token == "CLOSE"],
                                          [BIG_EXIT, OTHER_EXIT, CLOSED], default=OTHER_EXIT)
    return terminal[["date", "outcome_class"]].rename(columns={"date": "terminal_date"})


def _quarter_one_hot(quarter_indices: np.ndarray, number_of_quarters: int) -> np.ndarray:
    one_hot = np.zeros((len(quarter_indices), number_of_quarters), dtype=np.float32)
    one_hot[np.arange(len(quarter_indices)), quarter_indices] = 1.0
    return one_hot


def build_person_period_rows(samples: pd.DataFrame, future_events: pd.DataFrame,
                             sample_features: np.ndarray, number_of_quarters: int) -> Tuple[np.ndarray, np.ndarray]:
    terminal = _first_terminal_per_sample(future_events)
    terminal = terminal.reindex(samples.sample_id)
    feature_blocks, quarter_blocks, outcome_blocks = [], [], []
    for row_position, (decision_date, observation_end, terminal_date, outcome_class) in enumerate(zip(
            samples.decision_date, samples.observation_end, terminal.terminal_date, terminal.outcome_class)):
        for quarter in range(number_of_quarters):
            quarter_start = decision_date + pd.DateOffset(months=3 * quarter)
            quarter_end = decision_date + pd.DateOffset(months=3 * (quarter + 1))
            if quarter_start >= observation_end:
                break
            event_in_quarter = pd.notna(terminal_date) and quarter_start <= terminal_date < quarter_end
            if event_in_quarter:
                feature_blocks.append(row_position); quarter_blocks.append(quarter)
                outcome_blocks.append(int(outcome_class))
                break
            if quarter_end > observation_end:   # quarter only partly observed and nothing happened
                break
            feature_blocks.append(row_position); quarter_blocks.append(quarter); outcome_blocks.append(NO_EVENT)
    rows = np.hstack([sample_features[np.array(feature_blocks)],
                      _quarter_one_hot(np.array(quarter_blocks), number_of_quarters)])
    return rows, np.array(outcome_blocks)


def predict_big_exit_probability(model: LogisticRegression, sample_features: np.ndarray,
                                 number_of_quarters: int) -> Dict[str, np.ndarray]:
    survival = np.ones(len(sample_features))
    cumulative = {"big_exit": np.zeros(len(sample_features)), "any_exit": np.zeros(len(sample_features)),
                  "closed": np.zeros(len(sample_features))}
    class_position = {label: position for position, label in enumerate(model.classes_)}
    for quarter in range(number_of_quarters):
        quarter_features = np.hstack([sample_features,
                                      _quarter_one_hot(np.full(len(sample_features), quarter), number_of_quarters)])
        hazards = model.predict_proba(quarter_features)
        hazard_of = lambda label: hazards[:, class_position[label]] if label in class_position else 0.0
        cumulative["big_exit"] += survival * hazard_of(BIG_EXIT)
        cumulative["any_exit"] += survival * (hazard_of(BIG_EXIT) + hazard_of(OTHER_EXIT))
        cumulative["closed"] += survival * hazard_of(CLOSED)
        survival = survival * hazard_of(NO_EVENT)
    return cumulative


def run_hazard_baseline(setup: EvaluationSetup, train_samples: pd.DataFrame, train_future_events: pd.DataFrame,
                        test_samples: pd.DataFrame, options: FeatureOptions = FeatureOptions(),
                        validation_fraction: float = 0.1, seed: int = 0):
    """Returns (scores_by_method, chosen_settings)."""
    number_of_quarters = setup.horizon_years * QUARTERS_PER_YEAR
    split = company_level_split(train_samples, validation_fraction, seed)
    preprocessor = FeaturePreprocessor(options).fit(train_samples[split == "train"])

    in_train = (split == "train").to_numpy()
    in_validation = ((split == "validation") & (train_samples.window_complete == 1)).to_numpy()
    rows, outcomes = build_person_period_rows(train_samples[in_train], train_future_events,
                                              preprocessor.transform(train_samples[in_train]), number_of_quarters)
    validation_features = preprocessor.transform(train_samples[in_validation])
    validation_labels = train_samples.loc[in_validation, "big_exit_lower"].to_numpy()

    best_model, best_score, best_strength = None, -1.0, None
    for regularization_strength in [0.01, 0.1, 1.0]:
        model = LogisticRegression(C=regularization_strength, max_iter=3000)
        model.fit(rows, outcomes)
        predicted = predict_big_exit_probability(model, validation_features, number_of_quarters)["big_exit"]
        score = average_precision_score(validation_labels, predicted) if validation_labels.sum() else 0.0
        if score > best_score:
            best_model, best_score, best_strength = model, score, regularization_strength

    test_probabilities = predict_big_exit_probability(best_model, preprocessor.transform(test_samples),
                                                      number_of_quarters)
    suffix = "" if options.include_industry_and_state else "_no_industry_state"
    settings = dict(C=best_strength, validation_auprc=best_score, person_period_rows=int(len(outcomes)),
                    outcome_counts={int(k): int(v) for k, v in zip(*np.unique(outcomes, return_counts=True))})
    scores = {f"hazard_competing_risks{suffix}": test_probabilities["big_exit"]}
    extra = {f"hazard_competing_risks{suffix}": test_probabilities}
    return scores, settings, extra
