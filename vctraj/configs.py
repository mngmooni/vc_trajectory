"""Experiment settings in one place."""
from dataclasses import dataclass, field, replace
from typing import List

import pandas as pd

# Event vocabulary: funding rounds first, then terminal (absorbing) events
FUNDING_TOKENS = ["SEED", "A", "B", "C", "DPLUS", "VENT", "OTHER"]
TERMINAL_TOKENS = ["IPO", "ACQ", "CLOSE"]
EVENT_TOKENS = FUNDING_TOKENS + TERMINAL_TOKENS
TOKEN_TO_INDEX = {token: index for index, token in enumerate(EVENT_TOKENS)}

ROUND_CODE_TO_TOKEN = {
    "seed": "SEED", "angel": "SEED",
    "a": "A", "b": "B", "c": "C",
    "d": "DPLUS", "e": "DPLUS", "f": "DPLUS", "g": "DPLUS", "private_equity": "DPLUS",
    "unattributed": "VENT", "partial": "VENT",
    "debt_round": "OTHER", "convertible": "OTHER", "grant": "OTHER",
    "secondary_market": "OTHER", "crowd": "OTHER", "crowd_equity": "OTHER",
}
STAGE_ORDER = {"SEED": 0, "VENT": 1, "OTHER": 1, "A": 2, "B": 3, "C": 4, "DPLUS": 5}

DATA_END_DATE = pd.Timestamp("2013-12-12")
BIG_EXIT_LOG10_USD = 8.0          # $100M
DAYS_PER_MONTH = 30.44


@dataclass(frozen=True)
class EvaluationSetup:
    """One decision date: training snapshots before it, test candidates on it."""
    name: str
    decision_date: pd.Timestamp
    first_training_year: int
    horizon_years: int = 3

    @property
    def training_years(self) -> List[int]:
        return list(range(self.first_training_year, self.decision_date.year))

    @property
    def test_window_end(self) -> pd.Timestamp:
        return self.decision_date + pd.DateOffset(years=self.horizon_years)

    @property
    def horizon_months(self) -> float:
        return 12.0 * self.horizon_years


MAIN_SETUP = EvaluationSetup(name="main_2010", decision_date=pd.Timestamp("2010-01-01"), first_training_year=2001)
BACKTEST_SETUP = EvaluationSetup(name="backtest_2007", decision_date=pd.Timestamp("2007-01-01"), first_training_year=2001)
ALL_SETUPS = [MAIN_SETUP, BACKTEST_SETUP]


@dataclass(frozen=True)
class FeatureOptions:
    include_industry_and_state: bool = True   # 2013-snapshot fields; can leak post-2010 information
    number_of_top_industries: int = 15
    top_states: tuple = ("CA", "NY", "MA", "TX", "WA")
    top_investor_score_threshold: float = 3.0


@dataclass(frozen=True)
class CVAEConfig:
    name: str = "cvae"
    use_latent: bool = True                    # False -> autoregressive model without z
    latent_dim: int = 4
    hidden_dim: int = 128
    event_embedding_dim: int = 32
    number_of_mixture_components: int = 3
    max_events: int = 8
    minimum_gap_months: float = 0.25           # same-day events are clamped to ~1 week
    complete_windows_only: bool = False        # ablation: drop censored training samples
    include_industry_and_state: bool = True    # ablation: drop 2013-snapshot static fields
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 50
    early_stopping_patience: int = 6
    kl_warmup_epochs: int = 8                  # best-model selection and early stopping start after this
    free_bits_per_dim: float = 0.05
    weight_decay: float = 1e-5
    importance_samples_for_validation_nll: int = 50
    validation_fraction: float = 0.1
    seed: int = 0

    def variant(self, **changes) -> "CVAEConfig":
        return replace(self, **changes)


@dataclass(frozen=True)
class SamplingConfig:
    paths_per_company: int = 500
    max_paths_per_chunk: int = 200_000
    seed: int = 0


# Main model: industry/state excluded. Chosen on validation NLL (3.523 vs 3.551 with them) and because
# industry/state come from the 2013 snapshot. It keeps its original experiment name so the existing
# checkpoint and score file are reused unchanged.
MAIN_EXPERIMENT = "cvae_no_industry_state"
MAIN_CVAE = CVAEConfig(name=MAIN_EXPERIMENT, include_industry_and_state=False)

# Main model + ablations, each differs from the main model in exactly one setting
CVAE_EXPERIMENTS = {
    MAIN_EXPERIMENT: MAIN_CVAE,
    "ar_no_latent_no_industry_state": MAIN_CVAE.variant(
        name="ar_no_latent_no_industry_state", use_latent=False),
    "cvae_complete_windows_only_no_industry_state": MAIN_CVAE.variant(
        name="cvae_complete_windows_only_no_industry_state", complete_windows_only=True),
    "cvae_single_component_no_industry_state": MAIN_CVAE.variant(
        name="cvae_single_component_no_industry_state", number_of_mixture_components=1),
    "cvae": MAIN_CVAE.variant(name="cvae", include_industry_and_state=True),   # same as the earlier main model
}

# Readable labels for tables and figures
EXPERIMENT_LABELS = {
    MAIN_EXPERIMENT: "main CVAE",
    "ar_no_latent_no_industry_state": "no latent z (autoregressive)",
    "cvae_complete_windows_only_no_industry_state": "complete windows only (no censoring)",
    "cvae_single_component_no_industry_state": "single mixture component",
    "cvae": "with industry/state",
}

# Earlier ablations built around the with-industry/state model. Already trained; kept for reference only.
EARLIER_EXPERIMENTS = {
    "ar_no_latent": CVAEConfig(name="cvae").variant(name="ar_no_latent", use_latent=False),
    "cvae_complete_windows_only": CVAEConfig(name="cvae").variant(name="cvae_complete_windows_only",
                                                                  complete_windows_only=True),
    "cvae_single_component": CVAEConfig(name="cvae").variant(name="cvae_single_component",
                                                             number_of_mixture_components=1),
}

# Extra training seeds for the claims that matter most (seed 0 is the default run)
EXTRA_SEEDS = (1, 2)
SEEDED_EXPERIMENTS = (MAIN_EXPERIMENT, "ar_no_latent_no_industry_state",
                      "cvae_complete_windows_only_no_industry_state")
BACKTEST_EXPERIMENTS = (MAIN_EXPERIMENT, "ar_no_latent_no_industry_state")


def experiment_config(experiment_name: str, seed: int = 0) -> CVAEConfig:
    return CVAE_EXPERIMENTS[experiment_name].variant(seed=seed)


def score_name(experiment_name: str, seed: int = 0) -> str:
    """Score file name. Seed 0 keeps the plain name so earlier score files stay valid."""
    return experiment_name if seed == 0 else f"{experiment_name}_seed{seed}"


def experiment_runs():
    """All (setup, experiment name, seed) runs used by notebooks 04 and 05."""
    runs = [(MAIN_SETUP, name, 0) for name in CVAE_EXPERIMENTS]
    runs += [(MAIN_SETUP, name, seed) for name in SEEDED_EXPERIMENTS for seed in EXTRA_SEEDS]
    runs += [(BACKTEST_SETUP, name, 0) for name in BACKTEST_EXPERIMENTS]
    return runs
