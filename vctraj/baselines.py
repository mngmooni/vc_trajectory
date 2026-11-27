"""Non-generative baselines that score test companies by their chance of a big exit.

Label policies for the classifiers (named so the table cannot hide which one was used):
  complete_windows_only  - train only on snapshots whose 3-year window is fully observed
  censored_as_negative   - train on all snapshots; an unobserved outcome counts as "no exit" (biased)
Hyperparameters are chosen on a company-level validation split of the *training* snapshots
(complete windows only), never on the test set.
"""
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .configs import FeatureOptions
from .features import FeaturePreprocessor, company_level_split

LABEL_POLICIES = ["complete_windows_only", "censored_as_negative"]


def heuristic_scores(test_samples: pd.DataFrame) -> Dict[str, np.ndarray]:
    total_raised = test_samples.cum_log_raised.fillna(0).to_numpy()
    return {
        "heuristic_total_raised": total_raised,
        "heuristic_stage_then_raised": test_samples.max_stage.to_numpy() * 10 + total_raised,
    }


def _training_rows(train_samples: pd.DataFrame, split: pd.Series, label_policy: str):
    in_train = split == "train"
    if label_policy == "complete_windows_only":
        in_train &= train_samples.window_complete == 1
    elif label_policy != "censored_as_negative":
        raise ValueError(label_policy)
    in_validation = (split == "validation") & (train_samples.window_complete == 1)
    return in_train, in_validation


def _validation_score(labels: np.ndarray, scores: np.ndarray) -> float:
    return average_precision_score(labels, scores) if labels.sum() > 0 else 0.0


def fit_logistic_regression(features_train, labels_train, features_validation, labels_validation):
    best_model, best_score, best_strength = None, -1.0, None
    for regularization_strength in [0.01, 0.1, 1.0, 10.0]:
        model = LogisticRegression(C=regularization_strength, max_iter=3000)
        model.fit(features_train, labels_train)
        score = _validation_score(labels_validation, model.predict_proba(features_validation)[:, 1])
        if score > best_score:
            best_model, best_score, best_strength = model, score, regularization_strength
    return best_model, dict(C=best_strength, validation_auprc=best_score)


def fit_xgboost(features_train, labels_train, features_validation, labels_validation, seed: int = 0):
    import xgboost

    best_model, best_score, best_settings = None, -1.0, None
    for max_depth in [2, 3, 4]:
        for learning_rate in [0.03, 0.1]:
            for min_child_weight in [1, 5]:
                model = xgboost.XGBClassifier(
                    n_estimators=600, max_depth=max_depth, learning_rate=learning_rate,
                    min_child_weight=min_child_weight, subsample=0.8, colsample_bytree=0.8,
                    reg_lambda=1.0, eval_metric="aucpr", early_stopping_rounds=40, random_state=seed)
                model.fit(features_train, labels_train,
                          eval_set=[(features_validation, labels_validation)], verbose=False)
                score = _validation_score(labels_validation, model.predict_proba(features_validation)[:, 1])
                if score > best_score:
                    best_model, best_score = model, score
                    best_settings = dict(max_depth=max_depth, learning_rate=learning_rate,
                                         min_child_weight=min_child_weight,
                                         best_iteration=int(model.best_iteration), validation_auprc=score)
    return best_model, best_settings


def run_classifier_baselines(train_samples: pd.DataFrame, test_samples: pd.DataFrame,
                             options: FeatureOptions = FeatureOptions(), target: str = "big_exit_lower",
                             validation_fraction: float = 0.1, seed: int = 0):
    """Returns (scores_by_method, chosen_settings_by_method)."""
    split = company_level_split(train_samples, validation_fraction, seed)
    preprocessor = FeaturePreprocessor(options).fit(train_samples[split == "train"])
    test_features = preprocessor.transform(test_samples)
    suffix = "" if options.include_industry_and_state else "_no_industry_state"

    scores, settings = {}, {}
    for label_policy in LABEL_POLICIES:
        in_train, in_validation = _training_rows(train_samples, split, label_policy)
        features_train = preprocessor.transform(train_samples[in_train])
        labels_train = train_samples.loc[in_train, target].to_numpy()
        features_validation = preprocessor.transform(train_samples[in_validation])
        labels_validation = train_samples.loc[in_validation, target].to_numpy()

        logistic, logistic_settings = fit_logistic_regression(features_train, labels_train,
                                                              features_validation, labels_validation)
        scores[f"logistic_{label_policy}{suffix}"] = logistic.predict_proba(test_features)[:, 1]
        settings[f"logistic_{label_policy}{suffix}"] = dict(logistic_settings, train_rows=int(in_train.sum()),
                                                            train_positives=int(labels_train.sum()))

        booster, booster_settings = fit_xgboost(features_train, labels_train,
                                                features_validation, labels_validation, seed)
        scores[f"xgboost_{label_policy}{suffix}"] = booster.predict_proba(test_features)[:, 1]
        settings[f"xgboost_{label_policy}{suffix}"] = dict(booster_settings, train_rows=int(in_train.sum()),
                                                           train_positives=int(labels_train.sum()))
    return scores, settings
