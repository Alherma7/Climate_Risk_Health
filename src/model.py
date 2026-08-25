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
    FOCAL_GAMMA,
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


def fit_stacking_ensemble_with_proba_fns(
    builders: dict,
    proba_fns: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_inner_splits: int = STACKING_INNER_SPLITS,
) -> tuple:
    """Like `fit_stacking_ensemble`, but extracts each base model's
    positive-class probability via a per-model callable in `proba_fns`
    (name -> (model, X) -> np.ndarray) instead of always calling
    `model.predict_proba(X)[:, 1]`.

    Needed for a model fit with a custom training objective (see
    `build_xgboost_focal`/`build_lightgbm_focal`): `predict_proba` is
    not reliable for a non-built-in objective -- LightGBM's sklearn
    wrapper explicitly warns and returns raw scores instead when a
    custom objective is set (notebooks/16_covariate_shift_correction.ipynb,
    2026-08-25). `builders` and `proba_fns` must share keys. Returns
    `(fitted_base_models: dict[name, model], fitted_meta_model)` --
    a dict, not the list `fit_stacking_ensemble` returns, so
    `predict_stacked_with_proba_fns` can look up each model's
    extractor by name.
    """
    names = list(builders.keys())
    k_inner = min(n_inner_splits, groups.nunique())
    gkf = GroupKFold(n_splits=k_inner)
    oof_meta = np.zeros((len(X), len(names)))
    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        for j, name in enumerate(names):
            model = builders[name]()
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            oof_meta[val_idx, j] = proba_fns[name](model, X.iloc[val_idx])

    meta_model = LogisticRegression(random_state=RANDOM_STATE)
    meta_model.fit(oof_meta, y)

    fitted_base_models = {}
    for name in names:
        model = builders[name]()
        model.fit(X, y)
        fitted_base_models[name] = model

    return fitted_base_models, meta_model


def predict_stacked_with_proba_fns(
    fitted_base_models: dict, proba_fns: dict, meta_model, X
) -> tuple:
    """Like `predict_stacked`, but each base model's probability is
    extracted via `proba_fns[name](model, X)` instead of
    `model.predict_proba(X)[:, 1]` (see
    `fit_stacking_ensemble_with_proba_fns`'s docstring for why).
    `fitted_base_models` and `proba_fns` share keys. Fixed 0.5
    threshold, same competition-rules reason as `predict_stacked`.
    """
    names = list(fitted_base_models.keys())
    meta_features = np.column_stack(
        [proba_fns[name](fitted_base_models[name], X) for name in names]
    )
    proba = meta_model.predict_proba(meta_features)[:, 1]
    label = (proba >= 0.5).astype(int)
    return label, proba


def fit_seed_ensemble_with_proba_fns(
    builders_factory,
    proba_fns: dict,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    seeds: list[int] = SEED_ENSEMBLE_SEEDS,
) -> list:
    """Like `fit_seed_ensemble`, for base models needing per-model
    probability extraction (see
    `fit_stacking_ensemble_with_proba_fns`'s docstring). `proba_fns`
    doesn't vary by seed -- only `builders_factory(seed)` does.
    """
    return [
        fit_stacking_ensemble_with_proba_fns(
            builders_factory(seed), proba_fns, X, y, groups
        )
        for seed in seeds
    ]


def predict_seed_ensemble_with_proba_fns(
    fitted_ensembles: list, proba_fns: dict, X
) -> tuple:
    """Like `predict_seed_ensemble`, for base models needing per-model
    probability extraction (see
    `fit_stacking_ensemble_with_proba_fns`'s docstring).
    """
    probas = [
        predict_stacked_with_proba_fns(fitted_base_models, proba_fns, meta_model, X)[1]
        for fitted_base_models, meta_model in fitted_ensembles
    ]
    avg_proba = np.mean(probas, axis=0)
    label = (avg_proba >= 0.5).astype(int)
    return label, avg_proba


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def focal_loss_grad_analytical(
    x: np.ndarray, y: np.ndarray, gamma: float, alpha: float
) -> np.ndarray:
    """Analytical gradient of focal loss w.r.t. the raw margin `x`
    (before the sigmoid), for `y` in {0, 1}.

    `FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)`, `p_t = p` if
    `y=1` else `1-p`, `alpha_t = alpha` if `y=1` else `1-alpha`. Source:
    Lin, Goyal, Girshick, He, Dollar, "Focal Loss for Dense Object
    Detection", ICCV 2017 (arXiv:1708.02002). Derived by hand and
    verified against a numerical (finite-difference) gradient over
    2000 random (x, y) samples in
    notebooks/16_covariate_shift_correction.ipynb (2026-08-25): max
    absolute error 4.11e-10.
    """
    p = _sigmoid(x)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    grad_pos = alpha * (1 - p) ** gamma * (gamma * p * np.log(p) - (1 - p))
    grad_neg = (1 - alpha) * p ** gamma * (p - gamma * (1 - p) * np.log(1 - p))
    return np.where(y == 1, grad_pos, grad_neg)


FOCAL_HESS_EPS = 1e-4
FOCAL_HESS_FLOOR = 1e-6


def focal_loss_hess_numerical(
    x: np.ndarray,
    y: np.ndarray,
    gamma: float,
    alpha: float,
    eps: float = FOCAL_HESS_EPS,
) -> np.ndarray:
    """Hessian of focal loss w.r.t. the raw margin `x`, via a central
    finite difference of the verified `focal_loss_grad_analytical`
    (deliberately not hand-derived -- the second derivative is far more
    error-prone to get right by hand than the first, and this notebook
    already has a trustworthy gradient to differentiate numerically).
    Not floored here -- see `FOCAL_HESS_FLOOR` and `make_focal_objective`
    for why a floor is applied at the point of use, not baked into this
    function: focal loss is non-convex in places (confirmed in
    notebooks/16_covariate_shift_correction.ipynb, ~29% of a random
    test grid had non-positive Hessian), and Newton boosting needs a
    strictly positive Hessian per leaf.
    """
    return (
        focal_loss_grad_analytical(x + eps, y, gamma, alpha)
        - focal_loss_grad_analytical(x - eps, y, gamma, alpha)
    ) / (2 * eps)


def compute_focal_alpha(y: pd.Series) -> float:
    """Focal loss's `alpha` (class-balance weight), computed from `y`'s
    actual class balance: the fraction belonging to the negative (0)
    class.

    Source: notebooks/16_covariate_shift_correction.ipynb (2026-08-25)
    -- the focal loss paper's own default (`alpha=0.25`) was tuned for
    detection's typically extreme background/foreground imbalance and
    assumes the positive class is rare; in this dataset the positive
    class (65%) is the *majority*, so using 0.25 as-is would upweight
    the wrong class. `neg / (neg + pos)` upweights the minority class
    (0, "not climate-sensitive", ~35%) in the same direction
    `scale_pos_weight`/`auto_class_weights="Balanced"` already do
    elsewhere in this project, just expressed as focal loss's `alpha_t`
    term instead of a separate multiplier.
    """
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    return neg / (neg + pos)


def make_focal_objective(gamma: float, alpha: float):
    """Build an XGBoost/LightGBM sklearn-API custom objective:
    `objective(y_true, y_pred) -> (grad, hess)`, where `y_pred` is the
    raw margin (both libraries' custom-objective convention -- not a
    probability). See `focal_loss_grad_analytical`/
    `focal_loss_hess_numerical` for the math and its source/verification.
    """

    def objective(y_true, y_pred):
        grad = focal_loss_grad_analytical(y_pred, y_true, gamma, alpha)
        hess = focal_loss_hess_numerical(y_pred, y_true, gamma, alpha)
        hess = np.maximum(hess, FOCAL_HESS_FLOOR)
        return grad, hess

    return objective


def build_xgboost_focal(
    alpha: float, gamma: float = FOCAL_GAMMA, random_state: int | None = None
) -> XGBClassifier:
    """XGBoost with a focal-loss custom training objective (see
    `make_focal_objective`) instead of the default `binary:logistic`.

    Requires the same `category`-dtype categorical columns as
    `build_xgboost_baseline`. `alpha` is not read from
    `XGBOOST_PARAMS` -- pass `compute_focal_alpha(y)`'s result; unlike
    `scale_pos_weight` on the standard objective, XGBoost's own
    class-imbalance handling has no effect once a custom objective is
    supplied, so `alpha` folds that role into the loss itself instead.

    Source: Lin, Goyal, Girshick, He, Dollar, "Focal Loss for Dense
    Object Detection", ICCV 2017 (arXiv:1708.02002). Validated in
    notebooks/16_covariate_shift_correction.ipynb (2026-08-25):
    `gamma=3.0` (this function's default, `config.FOCAL_GAMMA`) is the
    only one of 9 techniques tried that day targeting this project's
    AUC gap to clear the gate, against both a single-seed pilot and the
    real 5-seed production default (F1 +0.0047, AUC +0.0012). Replaces
    `build_xgboost_baseline` as the default in `src/train.py`
    (`build_xgboost_baseline` kept for reference).
    """
    params = dict(XGBOOST_PARAMS)
    params.pop("objective", None)
    params.pop("eval_metric", None)
    if random_state is not None:
        params["random_state"] = random_state
    return XGBClassifier(objective=make_focal_objective(gamma, alpha), **params)


def build_lightgbm_focal(
    alpha: float, gamma: float = FOCAL_GAMMA, random_state: int | None = None
) -> LGBMClassifier:
    """LightGBM with a focal-loss custom training objective (see
    `make_focal_objective`) instead of the default `binary` objective.

    `is_unbalance` (`LIGHTGBM_PARAMS`) is dropped: like XGBoost's
    `scale_pos_weight`, it has no effect once a custom objective
    replaces LightGBM's built-in loss, so `alpha` (see
    `compute_focal_alpha`) handles class balance instead. Same source
    and validation as `build_xgboost_focal`. Replaces
    `build_lightgbm_baseline` as the default in `src/train.py`.
    """
    params = dict(LIGHTGBM_PARAMS)
    params.pop("objective", None)
    params.pop("is_unbalance", None)
    if random_state is not None:
        params["random_state"] = random_state
    return LGBMClassifier(objective=make_focal_objective(gamma, alpha), **params)


def xgb_focal_proba(model: XGBClassifier, X) -> np.ndarray:
    """Positive-class probability for an XGBoost model fit with a
    custom objective, via `sigmoid(raw margin)`.

    `predict_proba` is not trustworthy here in general -- it happened
    to match this manual extraction exactly in
    notebooks/16_covariate_shift_correction.ipynb's smoke test for
    XGBoost specifically, but LightGBM's sklearn wrapper explicitly
    does *not* (see `lgbm_focal_proba`), so both are extracted manually
    for consistency rather than relying on a framework behavior that's
    already known to differ between the two libraries.
    """
    return _sigmoid(model.predict(X, output_margin=True))


def lgbm_focal_proba(model: LGBMClassifier, X) -> np.ndarray:
    """Positive-class probability for a LightGBM model fit with a
    custom objective, via `sigmoid(raw margin)`. Necessary, not just
    consistent: LightGBM's sklearn wrapper explicitly warns
    ("Cannot compute class probabilities or labels due to the usage of
    customized objective function. Returning raw scores instead.") and
    `predict_proba` returns a 1-D raw-score array instead of the usual
    2-column probability array when a custom objective is set
    (confirmed in notebooks/16_covariate_shift_correction.ipynb).
    """
    return _sigmoid(model.predict(X, raw_score=True))
