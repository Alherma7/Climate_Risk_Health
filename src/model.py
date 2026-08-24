"""Pipeline builders: one function per model/variant, plus inference.

Each builder returns an unfitted sklearn-compatible estimator (a
Pipeline where preprocessing is needed) so src/evaluate.py can fit a
fresh copy per CV fold.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CATBOOST_PARAMS,
    LIGHTGBM_PARAMS,
    RANDOM_STATE,
    SEED_ENSEMBLE_SEEDS,
    STACKING_INNER_SPLITS,
    XGBOOST_PARAMS,
)


def build_logistic_regression_baseline(
    categorical_features: list[str], numeric_features: list[str]
) -> Pipeline:
    """Baseline pipeline: median/most-frequent imputation + one-hot/scaling
    + class-balanced Logistic Regression.

    Source: starter baseline (notebooks/00_starter_reference.ipynb). Kept
    as the reference model other techniques must beat.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_xgboost_baseline(
    scale_pos_weight: float, random_state: int | None = None
) -> XGBClassifier:
    """XGBoost baseline: native categorical support, no preprocessing
    pipeline needed (no missing values in this dataset, per EDA; trees
    don't need feature scaling).

    Requires `X`'s categorical columns to already be pandas `category`
    dtype (see `src/features.py::cast_categorical_dtype`) --
    `enable_categorical=True` consumes that dtype directly instead of
    one-hot encoding. `scale_pos_weight` (typically neg/pos class count
    ratio) mirrors `class_weight="balanced"` in the logistic regression
    baseline.

    Source: XGBoost docs "Categorical Data"; Building ML Systems Ch. 8
    ("Boosting Methods — XGBoost"); default hyperparameters and
    validation result recorded in `src/config.py::XGBOOST_PARAMS`.
    Current default model (replaced
    `build_logistic_regression_baseline`, kept above for reference and
    as the model other techniques are compared against).

    `random_state`, when given, overrides `XGBOOST_PARAMS`'s own value
    -- used by `fit_seed_ensemble` to fit the same model across several
    seeds; every other caller omits it and gets the validated default.
    """
    params = (
        XGBOOST_PARAMS
        if random_state is None
        else {**XGBOOST_PARAMS, "random_state": random_state}
    )
    return XGBClassifier(scale_pos_weight=scale_pos_weight, **params)


def build_lightgbm_baseline(random_state: int | None = None) -> LGBMClassifier:
    """LightGBM: native categorical support (pandas `category` dtype),
    same requirements as `build_xgboost_baseline`.

    Source: LightGBM docs "Categorical Feature Support". Validated
    individually in notebooks/03_gradient_boosting_baselines.ipynb
    (Final Score 0.787, close behind XGBoost's 0.788) and as an ensemble
    component in notebooks/07_ensemble.ipynb. Not used standalone in the
    default pipeline — see `predict_ensemble`. `random_state` overrides
    `LIGHTGBM_PARAMS`'s value, same purpose as `build_xgboost_baseline`'s.
    """
    params = (
        LIGHTGBM_PARAMS
        if random_state is None
        else {**LIGHTGBM_PARAMS, "random_state": random_state}
    )
    return LGBMClassifier(**params)


def build_catboost_baseline(
    categorical_features: list[str], random_state: int | None = None
) -> CatBoostClassifier:
    """CatBoost: native categorical support via explicit `cat_features`
    (column names), unlike LightGBM/XGBoost which infer it from dtype.

    Source: CatBoost docs "Categorical features". Validated individually
    in notebooks/03_gradient_boosting_baselines.ipynb (Final Score
    0.784) and as an ensemble component in notebooks/07_ensemble.ipynb.
    Not used standalone in the default pipeline — see `predict_ensemble`.
    `random_state` overrides `CATBOOST_PARAMS`'s value, same purpose as
    `build_xgboost_baseline`'s.
    """
    params = (
        CATBOOST_PARAMS
        if random_state is None
        else {**CATBOOST_PARAMS, "random_state": random_state}
    )
    return CatBoostClassifier(cat_features=categorical_features, **params)


def predict(model, X) -> tuple:
    """Score new/unseen data at inference time.

    `model` is any fitted estimator exposing `predict_proba` (a
    `Pipeline` or a bare classifier like `XGBClassifier`). Returns
    (binary_label, probability) using the 0.5 threshold, matching the
    columns required by the submission format (TargetF1, TargetRAUC).
    """
    proba = model.predict_proba(X)[:, 1]
    label = (proba >= 0.5).astype(int)
    return label, proba


def predict_ensemble(models: list, X) -> tuple:
    """Score new/unseen data with the equal-weight average of
    `predict_proba` across multiple fitted models (soft voting).

    Source: Hands-On ML Ch. 7 (voting classifiers); Building ML Systems
    Ch. 8 (Stacking Ensembles, simplified here to equal weights rather
    than a trained meta-model, to avoid the leakage risk of fitting
    blend weights without a nested CV). Validated in
    notebooks/07_ensemble.ipynb: averaging XGBoost + LightGBM + CatBoost
    beats XGBoost alone (Final Score 0.791 vs. 0.788); every 2-model
    pair improves AUC but regresses F1 and does not clear the gate — all
    three models are required. Confirmed with the user (2026-08-23)
    despite ~3x the training/inference cost of a single model. Returns
    (binary_label, probability) using the 0.5 threshold, matching the
    submission format.
    """
    proba = np.mean([model.predict_proba(X)[:, 1] for model in models], axis=0)
    label = (proba >= 0.5).astype(int)
    return label, proba


def fit_stacking_ensemble(
    builders: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_inner_splits: int = STACKING_INNER_SPLITS,
) -> tuple:
    """Fit a stacking ensemble: base models refit on the full data, plus a
    `LogisticRegression` meta-model trained on out-of-fold base-model
    predictions from an inner `GroupKFold` (grouped by the same location
    column as the project's outer CV) so the meta-model never trains on a
    row a base model has already seen as its own training target.

    Source: Hearty, *Advanced Machine Learning with Python*, Ch. 8 "Using
    stacking ensembles"; Richert & Coelho, *Building Machine Learning
    Systems*, Ch. 8 "Stacking". Validated in
    notebooks/09_random_forest_and_stacking.ipynb (2026-08-24): beats
    `predict_ensemble`'s equal-weight average on both F1 (+0.0153) and
    AUC (+0.0007) -- the largest single win in the project so far,
    replacing the equal-weight ensemble as the default in `src/train.py`.

    Does NOT tune a decision threshold (see `select_optimal_threshold`'s
    docstring for why: the competition's rules explicitly forbid it).
    `predict_stacked` is always called with the default 0.5 threshold.

    `builders` is a dict of name -> zero-argument callable building an
    unfitted base model (same contract as
    `evaluate.py::cross_validate_grouped_ensemble`). Returns
    `(fitted_base_models, fitted_meta_model)`.
    """
    k_inner = min(n_inner_splits, groups.nunique())
    gkf = GroupKFold(n_splits=k_inner)
    oof_meta = np.zeros((len(X), len(builders)))
    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        for j, build_model in enumerate(builders.values()):
            model = build_model()
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            oof_meta[val_idx, j] = model.predict_proba(X.iloc[val_idx])[:, 1]

    meta_model = LogisticRegression(random_state=RANDOM_STATE)
    meta_model.fit(oof_meta, y)

    fitted_base_models = []
    for build_model in builders.values():
        model = build_model()
        model.fit(X, y)
        fitted_base_models.append(model)

    return fitted_base_models, meta_model


def select_optimal_threshold(y_true, y_proba, grid=None) -> float:
    """Sweep candidate decision thresholds, return the one maximizing F1.

    NOT USED in this project's default pipeline. Validated as a real win
    in notebooks/10_threshold_tuning.ipynb (2026-08-24, F1 +0.0040 over
    a fixed 0.5 threshold) and briefly graduated into `src/`, submitted
    on the 3rd and 4th leaderboard entries -- then retracted the same
    day (see README Progress log) after re-reading the competition's
    "AI4EAC Health Challenge Info.pdf" (2026-03-26 webinar slides, not
    tracked in this repo): *"Setting a probability threshold is strictly
    forbidden. Your binary target should be based on the default
    threshold of 0.5."* A validated technique that a competition's rules
    happen to prohibit is still prohibited -- kept here only as correct,
    tested, reusable code for a *different* project without that
    constraint, not as evidence the rule doesn't apply. Source for the
    technique itself (still accurate, independent of this competition):
    Geron, *Hands-On Machine Learning*, Ch. 3 "Classification"
    (precision/recall tradeoff).

    Equivalent to maximizing F1 alone: AUC is a ranking metric, constant
    across the sweep.
    """
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)
    best_threshold, best_f1 = 0.5, -1.0
    for candidate in grid:
        label = (y_proba >= candidate).astype(int)
        f1 = f1_score(y_true, label, zero_division=0)
        if f1 > best_f1:
            best_f1, best_threshold = f1, candidate
    return best_threshold


def predict_stacked(base_models: list, meta_model, X, threshold: float = 0.5) -> tuple:
    """Score new/unseen data with a fitted stacking ensemble (see
    `fit_stacking_ensemble`).

    `base_models` and `meta_model` are fitted estimators exposing
    `predict_proba`. `threshold` stays at the default 0.5 everywhere in
    this project's pipeline: the competition's rules forbid submitting
    any other value for the binary target (see
    `select_optimal_threshold`'s docstring). The parameter itself is
    kept only because thresholding is intrinsic to turning a probability
    into a label, not because a different value is ever actually passed
    here. Returns `(binary_label, probability)` matching the submission
    format.
    """
    meta_features = np.column_stack(
        [model.predict_proba(X)[:, 1] for model in base_models]
    )
    proba = meta_model.predict_proba(meta_features)[:, 1]
    label = (proba >= threshold).astype(int)
    return label, proba


def fit_seed_ensemble(
    builders_factory,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    seeds: list[int] = SEED_ENSEMBLE_SEEDS,
) -> list:
    """Fit the stacking ensemble once per seed in `seeds`, varying only
    the base models' `random_state` (the meta-model's `LogisticRegression`
    stays at `RANDOM_STATE` inside `fit_stacking_ensemble` -- matches what
    was actually validated, not a broader claim that meta-model seeding
    doesn't matter).

    Source: NVIDIA, "The Kaggle Grandmasters Playbook" (seed ensembling
    -- "ensembling XGBoost models across 100 different seeds clearly
    outperformed single-seed training"), reviewed 2026-08-24 while
    researching AUC-improvement ideas (see `RESOURCES.md`). Validated in
    notebooks/15_hillclimb_and_seed_ensembling.ipynb: beats a
    single-seed stacking ensemble on both F1 (+0.0029) and AUC
    (+0.0015) -- variance reduction, consistent with the ~0.02-0.03
    fold-to-fold spread observed throughout this project. Replaces
    `fit_stacking_ensemble` as the default in `src/train.py`.

    `builders_factory` is a one-argument callable: `seed -> builders`
    (a dict of name -> zero-argument model-building callable, same
    contract `fit_stacking_ensemble` expects). Returns a list of
    `(fitted_base_models, fitted_meta_model)` tuples, one per seed, for
    `predict_seed_ensemble` to average.
    """
    return [
        fit_stacking_ensemble(builders_factory(seed), X, y, groups)
        for seed in seeds
    ]


def predict_seed_ensemble(fitted_ensembles: list, X) -> tuple:
    """Score new/unseen data by averaging `predict_stacked`'s probability
    across each seed's fitted stacking ensemble (see `fit_seed_ensemble`).

    `fitted_ensembles` is a list of `(base_models, meta_model)` tuples.
    Fixed 0.5 threshold (this competition's rules forbid any other
    value -- see `select_optimal_threshold`'s docstring). Returns
    `(binary_label, probability)` matching the submission format.
    """
    probas = [
        predict_stacked(base_models, meta_model, X)[1]
        for base_models, meta_model in fitted_ensembles
    ]
    avg_proba = np.mean(probas, axis=0)
    label = (avg_proba >= 0.5).astype(int)
    return label, avg_proba
