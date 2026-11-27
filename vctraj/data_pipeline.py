"""Runs the whole data preparation and loads its outputs."""
import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from . import paths
from .configs import ALL_SETUPS, EvaluationSetup, FeatureOptions
from .data_preparation import (build_big_exit_dates_all_companies, build_companies_and_events,
                               build_investor_participations, exit_dates_from_events,
                               build_people_links, load_raw_tables)
from .features import FounderTrackRecord, InvestorTrackRecord, build_snapshot_samples


def run_data_preparation(raw_data_dir: Path = None, output_dir: Path = None,
                         recovered_ipo_dates: Optional[pd.DataFrame] = None,
                         options: FeatureOptions = FeatureOptions()) -> Dict:
    raw_data_dir = Path(raw_data_dir or paths.RAW_DATA_DIR)
    output_dir = Path(output_dir or paths.PROCESSED_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_tables = load_raw_tables(raw_data_dir)
    companies, events, preparation_log = build_companies_and_events(raw_tables, us_only=True,
                                                                    recovered_ipo_dates=recovered_ipo_dates)
    big_exit_dates = build_big_exit_dates_all_companies(raw_tables, recovered_ipo_dates)
    track_record = InvestorTrackRecord(build_investor_participations(raw_tables), big_exit_dates)
    founder_links, person_company_links = build_people_links(raw_tables)
    founder_record = FounderTrackRecord(founder_links, person_company_links,
                                        exit_dates_from_events(events))

    companies.reset_index().to_parquet(output_dir / "companies.parquet")
    events.to_parquet(output_dir / "events.parquet")

    for setup in ALL_SETUPS:
        for split in ["train", "test"]:
            samples, future_events = build_snapshot_samples(setup, companies, events, track_record,
                                                                   founder_record, options, split)
            samples.to_parquet(output_dir / f"{setup.name}_{split}_samples.parquet")
            future_events.to_parquet(output_dir / f"{setup.name}_{split}_future_events.parquet")
            preparation_log[f"{setup.name}_{split}"] = summarize_samples(samples)
            print(f"{setup.name} {split}: {len(samples):,} snapshots")

    with open(output_dir / "preparation_log.json", "w") as file:
        json.dump(preparation_log, file, indent=2, default=str)
    return preparation_log


def summarize_samples(samples: pd.DataFrame) -> Dict:
    return dict(
        snapshots=int(len(samples)),
        companies=int(samples.company_id.nunique()),
        complete_windows=int(samples.window_complete.sum()),
        big_exit_lower=int(samples.big_exit_lower.sum()),
        big_exit_lower_in_complete_windows=int(samples.loc[samples.window_complete == 1, "big_exit_lower"].sum()),
        big_exit_upper=int(samples.big_exit_upper.sum()),
        any_exit=int(samples.any_exit.sum()),
        closed=int(samples.closed.sum()),
        undisclosed_acquisition=int(samples.undisclosed_acquisition.sum()),
        founder_prior_exit=int(samples.founder_prior_exit.sum()),
        big_exit_rate_with_founder_prior_exit=float(samples.loc[samples.founder_prior_exit == 1, "big_exit_lower"].mean()),
        big_exit_rate_without=float(samples.loc[samples.founder_prior_exit == 0, "big_exit_lower"].mean()),
    )


def load_setup(setup: EvaluationSetup, processed_dir: Path = None) -> Dict[str, pd.DataFrame]:
    processed_dir = Path(processed_dir or paths.PROCESSED_DIR)
    loaded = {}
    for split in ["train", "test"]:
        loaded[f"{split}_samples"] = pd.read_parquet(processed_dir / f"{setup.name}_{split}_samples.parquet")
        loaded[f"{split}_future_events"] = pd.read_parquet(processed_dir / f"{setup.name}_{split}_future_events.parquet")
    return loaded
