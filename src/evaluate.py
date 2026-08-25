"""This project's evaluation metric and cross-validation harness.

Official metric (Zindi Climate & Health Risk Prediction Challenge, see
docs/competition_rules.txt): Final Score = 0.60 * F1 + 0.40 * ROC-AUC.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import (
    CV_FOLDS,
    GROUP_COL,
    METRIC_WEIGHT_AUC,
    METRIC_WEIGHT_F1,
    RANDOM_STATE,
    SEED_ENSEMBLE_SEEDS,
)
from src.model import (
    fit_seed_ensemble,
    fit_seed_ensemble_with_proba_fns,
    fit_stacking_ensemble,
    predict_ensemble,
    predict_seed_ensemble,
    predict_seed_ensemble_with_proba_fns,
    predict_stacked,
)


def combined_score(y_true, y_pred_label, y_pred_proba) -> dict:
    """Compute F1, ROC-AUC, and the official blended competition score.

    Returns a dict with keys "f1", "auc", "final_score" so callers can
    check every metric component individually (needed by the project's
    gate: a change must not regress any component).
    """
    f1 = f1_score(y_true, y_pred_label)
    auc = roc_auc_score(y_true, y_pred_proba)
    final_score = METRIC_WEIGHT_F1 * f1 + METRIC_WEIGHT_AUC * auc
    return {"f1": f1, "auc": auc, "final_score": final_score}


def cross_validate_grouped(
    build_pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """Group K-Fold cross-validation, grouped by `GROUP_COL` (location).

    Train and test share only 1 of 39/11 unique locations (see EDA in
    notebooks/01_eda), so a plain StratifiedKFold would leak location-level
    signal between train and validation folds and overestimate the score
    relative to the true (spatially disjoint) test set. GroupKFold ensures
    no location appears in both the training and validation split of a
    fold. Confirmed with the user as the default CV strategy for this
    project (2026-08-23).

    `build_pipeline` is a zero-argument callable returning an unfitted
    sklearn-compatible pipeline (see src/model.py), so each fold trains a
    fresh, independent model.
    """
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(X, y, groups=groups)
    ):
        pipeline = build_pipeline()
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])

        y_val = y.iloc[val_idx]
        proba = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
        label = (proba >= 0.5).astype(int)

        scores = combined_score(y_val, label, proba)
        scores["fold"] = fold
        rows.append(scores)

    return pd.DataFrame(rows)


def cross_validate_grouped_ensemble(
    builders: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """Group K-Fold cross-validation for an equal-weight model ensemble.

    Same `GroupKFold`-by-`location` rationale as `cross_validate_grouped`
    (see its docstring). `builders` is a dict of name -> zero-argument
    callable, each building an unfitted model; every fold fits each
    model once on the training split and scores the equal-weight average
    of their `predict_proba` on the validation split (see
    `src/model.py::predict_ensemble`). Validated in
    notebooks/07_ensemble.ipynb.
    """
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(X, y, groups=groups)
    ):
        models = []
        for build_model in builders.values():
            model = build_model()
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            models.append(model)

        y_val = y.iloc[val_idx]
        label, proba = predict_ensemble(models, X.iloc[val_idx])

        scores = combined_score(y_val, label, proba)
        scores["fold"] = fold
        rows.append(scores)

    return pd.DataFrame(rows)


def cross_validate_grouped_seed_ensemble(
    builders_factory,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    seeds: list[int] = SEED_ENSEMBLE_SEEDS,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """Group K-Fold cross-validation for a seed-ensembled stacking model.

    Outer `GroupKFold` for evaluation, same `GROUP_COL`-by-location
    rationale as `cross_validate_grouped`. Each fold fits the full
    stacking pipeline once per seed (`src/model.py::fit_seed_ensemble`)
    and scores the average of their probabilities
    (`src/model.py::predict_seed_ensemble`). Validated in
    notebooks/15_hillclimb_and_seed_ensembling.ipynb: beats a
    single-seed stacking ensemble on both F1 and AUC. Fixed 0.5
    threshold throughout (competition rules).

    `builders_factory` is a one-argument callable: `seed -> builders`
    (same contract `fit_seed_ensemble` expects).
    """
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(X, y, groups=groups)
    ):
        fitted_ensembles = fit_seed_ensemble(
            builders_factory,
            X.iloc[train_idx],
            y.iloc[train_idx],
            groups.iloc[train_idx],
            seeds,
        )

        y_val = y.iloc[val_idx]
        label, proba = predict_seed_ensemble(fitted_ensembles, X.iloc[val_idx])

        scores = combined_score(y_val, label, proba)
        scores["fold"] = fold
        rows.append(scores)

    return pd.DataFrame(rows)


def cross_validate_grouped_seed_ensemble_with_proba_fns(
    builders_factory,
    proba_fns: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    seeds: list[int] = SEED_ENSEMBLE_SEEDS,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """Like `cross_validate_grouped_seed_ensemble`, for base models
    needing per-model probability extraction instead of the standard
    `predict_proba(X)[:, 1]` -- see
    `model.py::fit_stacking_ensemble_with_proba_fns`'s docstring (a
    custom training objective, e.g. `build_xgboost_focal`, means
    `predict_proba` can't be trusted). `builders_factory(seed)` must
    return a builders dict sharing keys with `proba_fns`.

    Validated in notebooks/16_covariate_shift_correction.ipynb
    (2026-08-25) for `build_xgboost_focal`/`build_lightgbm_focal`
    (focal loss, `config.FOCAL_GAMMA`): the first technique to beat the
    5-seed production default on both F1 and AUC since seed ensembling
    itself (notebooks/15). Now the default in `src/train.py`.
    """
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(X, y, groups=groups)
    ):
        fitted_ensembles = fit_seed_ensemble_with_proba_fns(
            builders_factory,
            proba_fns,
            X.iloc[train_idx],
            y.iloc[train_idx],
            groups.iloc[train_idx],
            seeds,
        )

        y_val = y.iloc[val_idx]
        label, proba = predict_seed_ensemble_with_proba_fns(
            fitted_ensembles, proba_fns, X.iloc[val_idx]
        )

        scores = combined_score(y_val, label, proba)
        scores["fold"] = fold
        rows.append(scores)

    return pd.DataFrame(rows)


def cross_validate_grouped_stacked(
    builders: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """Nested Group K-Fold cross-validation for a stacking ensemble.

    Outer `GroupKFold` for evaluation, same `GROUP_COL`-by-location
    rationale as `cross_validate_grouped`. Each fold's stacking ensemble
    is fit with `src/model.py::fit_stacking_ensemble`, which itself runs
    an inner `GroupKFold` on that fold's training locations so the
    meta-model never sees a base model's own training predictions.
    Validated in notebooks/09_random_forest_and_stacking.ipynb. Scores
    at the fixed 0.5 decision threshold -- this competition's rules
    forbid any other value (see `model.py::select_optimal_threshold`'s
    docstring).
    """
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(X, y, groups=groups)
    ):
        base_models, meta_model = fit_stacking_ensemble(
            builders, X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
        )

        y_val = y.iloc[val_idx]
        label, proba = predict_stacked(base_models, meta_model, X.iloc[val_idx])

        scores = combined_score(y_val, label, proba)
        scores["fold"] = fold
        rows.append(scores)

    return pd.DataFrame(rows)
