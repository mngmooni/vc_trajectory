"""Snapshot samples + future events -> padded tensors for the trajectory model."""
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import torch

from .configs import (BIG_EXIT_LOG10_USD, DAYS_PER_MONTH, TERMINAL_TOKENS, TOKEN_TO_INDEX, CVAEConfig,
                      FeatureOptions)
from .features import FeaturePreprocessor, company_level_split

ACQUISITION_INDEX = TOKEN_TO_INDEX["ACQ"]


@dataclass
class AmountNormalizer:
    """Standardises log10(USD) amounts so the mixture heads work on a unit scale."""
    mean: float
    std: float

    def standardize(self, log_amount):
        return (log_amount - self.mean) / self.std

    def destandardize(self, standardized):
        return standardized * self.std + self.mean

    @property
    def big_exit_threshold(self) -> float:
        return self.standardize(BIG_EXIT_LOG10_USD)


def fit_amount_normalizer(future_events: pd.DataFrame) -> AmountNormalizer:
    known_amounts = future_events.log_amount.dropna()
    return AmountNormalizer(mean=float(known_amounts.mean()), std=float(known_amounts.std()))


def build_sequence_tensors(samples: pd.DataFrame, future_events: pd.DataFrame, condition_features: np.ndarray,
                           amount_normalizer: AmountNormalizer, config: CVAEConfig) -> Dict[str, torch.Tensor]:
    number_of_samples, max_events = len(samples), config.max_events
    event_types = np.zeros((number_of_samples, max_events), dtype=np.int64)
    gap_months = np.ones((number_of_samples, max_events), dtype=np.float32)
    standardized_amount = np.zeros((number_of_samples, max_events), dtype=np.float32)
    amount_mask = np.zeros((number_of_samples, max_events), dtype=np.float32)
    disclosed = np.zeros((number_of_samples, max_events), dtype=np.float32)
    disclosure_mask = np.zeros((number_of_samples, max_events), dtype=np.float32)
    event_mask = np.zeros((number_of_samples, max_events), dtype=np.float32)
    number_of_events = np.zeros(number_of_samples, dtype=np.int64)
    censor_remaining_months = np.zeros(number_of_samples, dtype=np.float32)
    ends_with_terminal = np.zeros(number_of_samples, dtype=np.float32)
    overflow_count = 0

    events_by_sample = {sample_id: group.sort_values("order") for sample_id, group in future_events.groupby("sample_id")}
    for row_position, sample in enumerate(samples.itertuples(index=False)):
        future = events_by_sample.get(sample.sample_id)
        previous_date = sample.decision_date
        kept = 0
        if future is not None:
            if len(future) > max_events:
                overflow_count += 1
            for event in future.head(max_events).itertuples(index=False):
                gap = max((event.date - previous_date).days / DAYS_PER_MONTH, config.minimum_gap_months)
                event_types[row_position, kept] = TOKEN_TO_INDEX[event.token]
                gap_months[row_position, kept] = gap
                if pd.notna(event.log_amount) and event.token != "IPO":
                    standardized_amount[row_position, kept] = amount_normalizer.standardize(event.log_amount)
                    amount_mask[row_position, kept] = 1.0
                if event.token == "ACQ":
                    disclosed[row_position, kept] = float(pd.notna(event.log_amount))
                    disclosure_mask[row_position, kept] = 1.0
                event_mask[row_position, kept] = 1.0
                previous_date = event.date
                kept += 1
            truncated = len(future) > max_events
            last_token = future.token.iloc[min(len(future), max_events) - 1]
            ends_with_terminal[row_position] = float(last_token in TERMINAL_TOKENS and not truncated)
            if truncated:
                previous_date = sample.observation_end    # no censoring term for the cut tail
        number_of_events[row_position] = kept
        if ends_with_terminal[row_position] == 0:
            censor_remaining_months[row_position] = max((sample.observation_end - previous_date).days / DAYS_PER_MONTH, 0.0)

    if overflow_count:
        print(f"  {overflow_count} sequences longer than {max_events} events were truncated")
    return dict(
        condition=torch.tensor(condition_features, dtype=torch.float32),
        event_types=torch.tensor(event_types), gap_months=torch.tensor(gap_months),
        standardized_amount=torch.tensor(standardized_amount), amount_mask=torch.tensor(amount_mask),
        disclosed=torch.tensor(disclosed), disclosure_mask=torch.tensor(disclosure_mask),
        event_mask=torch.tensor(event_mask), number_of_events=torch.tensor(number_of_events),
        censor_remaining_months=torch.tensor(censor_remaining_months),
        ends_with_terminal=torch.tensor(ends_with_terminal),
    )


class SequenceDataset(torch.utils.data.Dataset):
    def __init__(self, tensors: Dict[str, torch.Tensor]):
        self.tensors = tensors
        self.length = len(tensors["condition"])

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return {name: tensor[index] for name, tensor in self.tensors.items()}


def prepare_training_data(train_samples: pd.DataFrame, train_future_events: pd.DataFrame, config: CVAEConfig):
    """Company-level train/validation split, preprocessing fitted on the train part only.
    Validation keeps censored snapshots too, so its ELBO is comparable across ablations."""
    split = company_level_split(train_samples, config.validation_fraction, config.seed)
    is_train = split == "train"
    if config.complete_windows_only:
        is_train &= train_samples.window_complete == 1
    is_validation = split == "validation"

    options = FeatureOptions(include_industry_and_state=config.include_industry_and_state,
                             include_founder_history=config.include_founder_history)
    preprocessor = FeaturePreprocessor(options).fit(train_samples[split == "train"])
    train_part, validation_part = train_samples[is_train], train_samples[is_validation]
    amount_normalizer = fit_amount_normalizer(
        train_future_events[train_future_events.sample_id.isin(train_part.sample_id)])

    train_tensors = build_sequence_tensors(train_part, train_future_events, preprocessor.transform(train_part),
                                           amount_normalizer, config)
    validation_tensors = build_sequence_tensors(validation_part, train_future_events,
                                                preprocessor.transform(validation_part), amount_normalizer, config)
    return train_tensors, validation_tensors, preprocessor, amount_normalizer
