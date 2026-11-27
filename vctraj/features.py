"""Point-in-time company snapshots: features known at the decision date, and the future
events that follow it (censored where the observation window ends).

Every feature uses only events dated strictly before the decision date.
"""
import bisect
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .configs import (BIG_EXIT_LOG10_USD, DAYS_PER_MONTH, FUNDING_TOKENS, STAGE_ORDER, TERMINAL_TOKENS,
                      EvaluationSetup, FeatureOptions)

HISTORY_FEATURE_COLUMNS = (
    ["n_rounds", "cum_log_raised", "months_since_first_round", "months_since_last_round",
     "last_log_amount", "max_stage", "mean_participants", "age_months"]
    + [f"n_{token}" for token in FUNDING_TOKENS]
    + ["months_between_last_two_rounds", "last_round_growth_log10", "rounds_in_last_24_months"]
    + ["investor_score_max", "investor_score_mean", "has_top_investor", "number_of_investors"]
)
FOUNDER_FEATURE_COLUMNS = ["founder_prior_exit", "founder_prior_big_exit"]
STATIC_COLUMNS = ["category_code", "state_code"]


def numeric_feature_columns(options: FeatureOptions) -> List[str]:
    return HISTORY_FEATURE_COLUMNS + (FOUNDER_FEATURE_COLUMNS if options.include_founder_history else [])


def months_between(later: pd.Timestamp, earlier: pd.Timestamp) -> float:
    return (later - earlier).days / DAYS_PER_MONTH


class InvestorTrackRecord:
    """Investor score at time t = number of the investor's portfolio companies that had a
    big exit before t (and after the investor first came in)."""

    def __init__(self, participations: pd.DataFrame, big_exit_dates: pd.Series):
        first_participation = participations.groupby(["investor_id", "company_id"]).round_date.min().reset_index()
        first_participation = first_participation.join(big_exit_dates, on="company_id")
        successful = first_participation.dropna(subset=["big_exit_date"])
        successful = successful[successful.round_date < successful.big_exit_date]
        self.exit_dates_by_investor: Dict[str, List[pd.Timestamp]] = {
            investor: sorted(group.big_exit_date.tolist()) for investor, group in successful.groupby("investor_id")}
        self.participations_by_company: Dict[str, pd.DataFrame] = {
            company: group.sort_values("round_date") for company, group in participations.groupby("company_id")}

    def score(self, investor_id: str, decision_date: pd.Timestamp) -> int:
        exit_dates = self.exit_dates_by_investor.get(investor_id)
        return 0 if not exit_dates else bisect.bisect_left(exit_dates, decision_date)

    def company_investor_features(self, company_id: str, decision_date: pd.Timestamp,
                                  top_threshold: float) -> Dict[str, float]:
        participations = self.participations_by_company.get(company_id)
        if participations is None:
            investors = []
        else:
            investors = participations[participations.round_date < decision_date].investor_id.unique().tolist()
        if not investors:
            return dict(investor_score_max=0.0, investor_score_mean=0.0, has_top_investor=0.0, number_of_investors=0.0)
        scores = np.array([self.score(investor, decision_date) for investor in investors], dtype=float)
        log_scores = np.log1p(scores)
        return dict(investor_score_max=float(log_scores.max()), investor_score_mean=float(log_scores.mean()),
                    has_top_investor=float((scores >= top_threshold).any()), number_of_investors=float(len(investors)))


class FounderTrackRecord:
    """Founder experience at time t: did any founder of the company previously work (any title)
    at another VC-funded company that exited (IPO or acquisition) before t, and was that exit big?

    Who the founders are comes from the 2013 people table; the timing comes from the other
    company's exit date, so only exits before t count. The number of founders recorded is not
    used as a feature: better-documented (often more successful) companies list more founders.
    """

    def __init__(self, founder_links: pd.DataFrame, person_company_links: pd.DataFrame, exit_dates: pd.DataFrame):
        exited = person_company_links.join(exit_dates, on="company_id").dropna(subset=["any_exit_date"])
        self.exits_by_person: Dict[str, List[tuple]] = {
            person: list(zip(group.company_id, group.any_exit_date, group.big_exit_date))
            for person, group in exited.groupby("person_id")}
        self.founders_by_company: Dict[str, List[str]] = founder_links.groupby("company_id").person_id.apply(list).to_dict()

    def company_founder_features(self, company_id: str, decision_date: pd.Timestamp) -> Dict[str, float]:
        prior_exit, prior_big_exit = False, False
        for person in self.founders_by_company.get(company_id, []):
            for other_company, exit_date, big_exit_date in self.exits_by_person.get(person, []):
                if other_company == company_id:
                    continue
                prior_exit |= exit_date < decision_date
                prior_big_exit |= pd.notna(big_exit_date) and big_exit_date < decision_date
        return dict(founder_prior_exit=float(prior_exit), founder_prior_big_exit=float(prior_big_exit))


def compute_history_features(past_rounds: pd.DataFrame, decision_date: pd.Timestamp,
                             founded_at: pd.Timestamp) -> Dict[str, float]:
    """past_rounds: this company's funding events dated before decision_date, sorted by date."""
    features = {}
    features["n_rounds"] = float(len(past_rounds))
    known_amounts = past_rounds.log_amount.dropna()
    features["cum_log_raised"] = float(np.log10(1 + (10 ** known_amounts).sum())) if len(known_amounts) else 0.0
    if len(past_rounds):
        features["months_since_first_round"] = months_between(decision_date, past_rounds.date.iloc[0])
        features["months_since_last_round"] = months_between(decision_date, past_rounds.date.iloc[-1])
        features["last_log_amount"] = past_rounds.log_amount.iloc[-1]
        features["max_stage"] = float(max(STAGE_ORDER[token] for token in past_rounds.token))
        features["mean_participants"] = past_rounds.participants.mean()
    else:
        features.update(months_since_first_round=np.nan, months_since_last_round=np.nan,
                        last_log_amount=np.nan, max_stage=-1.0, mean_participants=np.nan)
    features["age_months"] = months_between(decision_date, founded_at) if pd.notna(founded_at) else np.nan
    for token in FUNDING_TOKENS:
        features[f"n_{token}"] = float((past_rounds.token == token).sum())
    # momentum
    if len(past_rounds) >= 2:
        features["months_between_last_two_rounds"] = months_between(past_rounds.date.iloc[-1], past_rounds.date.iloc[-2])
        features["last_round_growth_log10"] = past_rounds.log_amount.iloc[-1] - past_rounds.log_amount.iloc[-2]
    else:
        features["months_between_last_two_rounds"] = np.nan
        features["last_round_growth_log10"] = np.nan
    recent_cutoff = decision_date - pd.DateOffset(months=24)
    features["rounds_in_last_24_months"] = float((past_rounds.date >= recent_cutoff).sum())
    return features


def outcome_labels(future_events: pd.DataFrame) -> Dict[str, float]:
    """Labels from the future events inside the observation window (already cut at the first terminal)."""
    terminal_events = future_events[future_events.token.isin(TERMINAL_TOKENS)]
    first_terminal = terminal_events.iloc[0] if len(terminal_events) else None
    terminal_token = first_terminal.token if first_terminal is not None else None
    disclosed_big_acquisition = (terminal_token == "ACQ" and pd.notna(first_terminal.log_amount)
                                 and first_terminal.log_amount >= BIG_EXIT_LOG10_USD)
    undisclosed_acquisition = terminal_token == "ACQ" and pd.isna(first_terminal.log_amount)
    big_exit_lower = terminal_token == "IPO" or disclosed_big_acquisition
    return dict(
        big_exit_lower=float(big_exit_lower),                                   # main label
        big_exit_upper=float(big_exit_lower or undisclosed_acquisition),        # undisclosed ACQ counted as big
        any_exit=float(terminal_token in ("IPO", "ACQ")),
        closed=float(terminal_token == "CLOSE"),
        undisclosed_acquisition=float(undisclosed_acquisition),
        next_round=float(future_events.token.isin(FUNDING_TOKENS).any()),
        terminal_token=terminal_token or "",
    )


def build_snapshot_samples(setup: EvaluationSetup, companies: pd.DataFrame, events: pd.DataFrame,
                           track_record: InvestorTrackRecord, founder_record: FounderTrackRecord,
                           options: FeatureOptions, split: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """split='train': yearly snapshots before the decision date, futures censored at the decision date.
    split='test': one snapshot on the decision date, futures observed for the full horizon.

    Returns (samples, future_events): one row per snapshot, and the long table of its future events.
    """
    if split == "train":
        decision_dates = [pd.Timestamp(f"{year}-01-01") for year in setup.training_years]
    elif split == "test":
        decision_dates = [setup.decision_date]
    else:
        raise ValueError(split)

    events_by_company = {company: group for company, group in events.groupby("company_id", sort=False)}
    horizon = pd.DateOffset(years=setup.horizon_years)
    sample_rows, future_rows = [], []

    for decision_date in decision_dates:
        alive = companies[(companies.first_funding_date < decision_date) &
                          (companies.terminal_date.isna() | (companies.terminal_date >= decision_date))]
        if split == "train":
            observation_end = min(decision_date + horizon, setup.decision_date)
        else:
            observation_end = decision_date + horizon
        for company_id, company in alive.iterrows():
            company_events = events_by_company[company_id]
            past_rounds = company_events[(company_events.date < decision_date) &
                                         company_events.token.isin(FUNDING_TOKENS)]
            future = company_events[(company_events.date >= decision_date) & (company_events.date < observation_end)]
            terminal_positions = np.flatnonzero(future.token.isin(TERMINAL_TOKENS).values)
            if len(terminal_positions):
                future = future.iloc[: terminal_positions[0] + 1]
            sample_id = f"{setup.name}|{split}|{decision_date.year}|{company_id}"

            row = dict(sample_id=sample_id, company_id=company_id, decision_date=decision_date,
                       observation_end=observation_end,
                       window_complete=float(observation_end == decision_date + horizon),
                       founded_year=company.founded_year)
            row.update(compute_history_features(past_rounds, decision_date, company.founded_at))
            row.update(track_record.company_investor_features(company_id, decision_date,
                                                              options.top_investor_score_threshold))
            row.update(founder_record.company_founder_features(company_id, decision_date))
            for column in STATIC_COLUMNS:
                row[column] = company[column]
            row.update(outcome_labels(future))
            sample_rows.append(row)

            for order, (_, event) in enumerate(future.iterrows()):
                future_rows.append(dict(sample_id=sample_id, order=order, date=event.date, token=event.token,
                                        log_amount=event.log_amount, disclosed=event.disclosed))

    samples = pd.DataFrame(sample_rows)
    future_events = pd.DataFrame(future_rows, columns=["sample_id", "order", "date", "token", "log_amount", "disclosed"])
    return samples, future_events


def company_level_split(samples: pd.DataFrame, validation_fraction: float, seed: int) -> pd.Series:
    """'train' / 'validation' per sample, splitting by company so no company is in both."""
    companies = np.sort(samples.company_id.unique())
    random_generator = np.random.default_rng(seed)
    validation_companies = set(random_generator.choice(companies, size=int(len(companies) * validation_fraction),
                                                       replace=False))
    return pd.Series(np.where(samples.company_id.isin(validation_companies), "validation", "train"),
                     index=samples.index, name="split")


class FeaturePreprocessor:
    """Fit on training samples only: median imputation + missing flags, one-hot of top
    industries/states, standardisation."""

    def __init__(self, options: FeatureOptions):
        self.options = options

    def fit(self, training_samples: pd.DataFrame) -> "FeaturePreprocessor":
        self.numeric_columns = numeric_feature_columns(self.options)
        numeric = training_samples[self.numeric_columns].astype(float)
        self.medians = numeric.median()
        self.columns_with_missing = [column for column in self.numeric_columns if numeric[column].isna().any()]
        self.top_industries = (training_samples.category_code.value_counts()
                               .head(self.options.number_of_top_industries).index.tolist())
        raw_matrix = self._raw_matrix(training_samples)
        self.means = raw_matrix.mean()
        self.stds = raw_matrix.std().replace(0, 1.0).fillna(1.0)
        self.feature_names = raw_matrix.columns.tolist()
        return self

    def _raw_matrix(self, samples: pd.DataFrame) -> pd.DataFrame:
        numeric = samples[self.numeric_columns].astype(float)
        matrix = numeric.fillna(self.medians)
        for column in self.columns_with_missing:
            matrix[f"{column}_missing"] = numeric[column].isna().astype(float)
        if self.options.include_industry_and_state:
            for industry in self.top_industries:
                matrix[f"industry_{industry}"] = (samples.category_code == industry).astype(float)
            for state in self.options.top_states:
                matrix[f"state_{state}"] = (samples.state_code == state).astype(float)
        return matrix

    def transform(self, samples: pd.DataFrame) -> np.ndarray:
        matrix = self._raw_matrix(samples)[self.feature_names]
        return ((matrix - self.means) / self.stds).to_numpy(dtype=np.float32)
