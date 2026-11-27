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
    include_founder_history: bool = True      # founders' prior exits (exit dated before the decision date)
    number_of_top_industries: int = 15
    top_states: tuple = ("CA", "NY", "MA", "TX", "WA")
    top_investor_score_threshold: float = 3.0

    @property
    def method_suffix(self) -> str:
        """Suffix added to baseline method names for the feature set used."""
        return (("" if self.include_industry_and_state else "_no_industry_state")
                + ("" if self.include_founder_history else "_no_founder_history"))


# Feature sets the baselines are run with (first one = same features as the main CVAE)
BASELINE_FEATURE_SETS = [
    FeatureOptions(include_industry_and_state=False, include_founder_history=True),
    FeatureOptions(include_industry_and_state=False, include_founder_history=False),
    FeatureOptions(include_industry_and_state=True, include_founder_history=True),
]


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
    include_founder_history: bool = True       # founders' prior exits as condition features
    conditional_prior: bool = False            # True: learned prior p(z | condition) instead of N(0, I)
    decoder_input_dropout: float = 0.0         # drop previous-event inputs to the decoder while training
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


# Main model, fixed before running (not picked on the test set):
#  - industry/state excluded (chosen earlier on validation NLL; 2013-snapshot fields)
#  - founders' prior exits added as features
#  - z made useful: learned conditional prior p(z | condition), decoder input dropout, free bits 0.25/dim
MAIN_EXPERIMENT = "cvae"
MAIN_CVAE = CVAEConfig(name=MAIN_EXPERIMENT, include_industry_and_state=False, include_founder_history=True,
                       conditional_prior=True, decoder_input_dropout=0.25, free_bits_per_dim=0.25)

# Main model + ablations, each changes one thing. The model without z also turns off the z-only
# settings (decoder dropout), so it is the plain autoregressive model, not a handicapped one.
CVAE_EXPERIMENTS = {
    MAIN_EXPERIMENT: MAIN_CVAE,
    "ar_no_latent": MAIN_CVAE.variant(name="ar_no_latent", use_latent=False, decoder_input_dropout=0.0),
    "cvae_standard_prior": MAIN_CVAE.variant(name="cvae_standard_prior", conditional_prior=False),
    "cvae_no_decoder_dropout": MAIN_CVAE.variant(name="cvae_no_decoder_dropout", decoder_input_dropout=0.0),
    "cvae_low_free_bits": MAIN_CVAE.variant(name="cvae_low_free_bits", free_bits_per_dim=0.05),
    "cvae_no_founder_history": MAIN_CVAE.variant(name="cvae_no_founder_history", include_founder_history=False),
    "cvae_complete_windows_only": MAIN_CVAE.variant(name="cvae_complete_windows_only", complete_windows_only=True),
}

# Readable labels for tables and figures
EXPERIMENT_LABELS = {
    MAIN_EXPERIMENT: "main CVAE",
    "ar_no_latent": "no latent z (autoregressive)",
    "cvae_standard_prior": "N(0, I) prior instead of p(z | condition)",
    "cvae_no_decoder_dropout": "no decoder input dropout",
    "cvae_low_free_bits": "free bits 0.05 instead of 0.25",
    "cvae_no_founder_history": "without founder history",
    "cvae_complete_windows_only": "complete windows only (no censoring)",
}

# Extra training seeds for the claims that matter most (seed 0 is the default run).
# The seed changes the initial weights and the train/validation company split; the test set is fixed.
EXTRA_SEEDS = (1, 2)
SEEDED_EXPERIMENTS = (MAIN_EXPERIMENT, "ar_no_latent", "cvae_complete_windows_only",
                      "cvae_low_free_bits")   # best validation NLL among the CVAE settings (seed 0)
BACKTEST_EXPERIMENTS = (MAIN_EXPERIMENT, "ar_no_latent")


def experiment_config(experiment_name: str, seed: int = 0) -> CVAEConfig:
    return CVAE_EXPERIMENTS[experiment_name].variant(seed=seed)


def score_name(experiment_name: str, seed: int = 0) -> str:
    """Score file name: plain name for seed 0, _seed<k> otherwise."""
    return experiment_name if seed == 0 else f"{experiment_name}_seed{seed}"


def ensemble_name(experiment_name: str) -> str:
    return f"{experiment_name}_seed_ensemble"


def experiment_runs():
    """All (setup, experiment name, seed) runs used by notebooks 04 and 05."""
    runs = [(MAIN_SETUP, name, 0) for name in CVAE_EXPERIMENTS]
    runs += [(MAIN_SETUP, name, seed) for name in SEEDED_EXPERIMENTS for seed in EXTRA_SEEDS]
    runs += [(BACKTEST_SETUP, name, 0) for name in BACKTEST_EXPERIMENTS]
    return runs
