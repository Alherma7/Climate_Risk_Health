"""Paths, column names, and constants shared across the pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

TRAIN_PATH = RAW_DIR / "Train.csv"
TEST_PATH = RAW_DIR / "Test.csv"
CLIMATE_FEATURES_PATH = RAW_DIR / "climate_features.csv"
SAMPLE_SUBMISSION_PATH = RAW_DIR / "SampleSubmission.csv"

ID_COL = "ID"
TARGET = "is_climate_sensitive"
DATE_COL = "deathdate"
GROUP_COL = "location"

# Submission columns required by the competition (Zindi Climate & Health
# Risk Prediction Challenge).
SUBMISSION_LABEL_COL = "TargetF1"
SUBMISSION_PROBA_COL = "TargetRAUC"

# Columns that are never model features: identifiers, the target, the
# raw date string (day_of_year is derived from it instead), and the
# CV group column.
NON_FEATURE_COLS = [ID_COL, TARGET, DATE_COL, GROUP_COL]

# Features dropped from the default pipeline after validation.
# latitude/longitude: originally dropped for the logistic regression
# baseline (notebooks/02_location_handling_validation.ipynb, 2026-08-23)
# -- dropping them beat keeping them raw or combining with a coarse
# "district" alternative. SUPERSEDED 2026-08-24
# (notebooks/12_location_handling_revalidation.ipynb): that decision was
# never re-tested after XGBoost/LightGBM/CatBoost + stacking became the
# default (notebooks/03, 09). Re-run against the current pipeline: raw
# lat/long alone still loses, but lat/long + `district` together (see
# features.py::add_district) win, reversing the earlier LR-era "combined
# cancels out" finding. latitude/longitude are therefore back in the
# feature set; only hot_days_30d stays dropped.
# hot_days_30d: constant column (always 0) confirmed in EDA
# (notebooks/01_eda_signal_ranking.ipynb) and confirmed as an exact
# no-op on CV score when dropped (notebooks/04_feature_engineering_batch.ipynb,
# 2026-08-23) -- zero variance, a tree can never split on it.
DROPPED_FEATURES = ["hot_days_30d"]

RANDOM_STATE = 42
CV_FOLDS = 5

# Stacking meta-model: number of inner GroupKFold splits used to generate
# out-of-fold base-model predictions the meta-model trains on (see
# src/model.py::fit_stacking_ensemble). 4, not CV_FOLDS's 5, because the
# inner split runs on a training fold that already has ~8 fewer locations
# than the full dataset -- keeps a similar group-per-fold ratio.
STACKING_INNER_SPLITS = 4

# Seed ensemble: random seeds for src/model.py::fit_seed_ensemble, which
# fits the full stacking pipeline once per seed (varying only the base
# models' random_state; the meta-model keeps RANDOM_STATE) and averages
# the resulting probabilities. Validated in
# notebooks/15_hillclimb_and_seed_ensembling.ipynb (2026-08-24): beats a
# single-seed stacking ensemble on both F1 (+0.0029) and AUC (+0.0015),
# consistent with the ~0.02-0.03 fold-to-fold spread observed throughout
# this project -- real model instability that averaging smooths out.
SEED_ENSEMBLE_SEEDS = [42, 1, 2, 3, 4]

# XGBoost baseline hyperparameters: library-default-ish starting point,
# not yet tuned (tuning happens after model work is validated, per
# structuring-ml-projects step 8). Validated as the default model in
# notebooks/03_gradient_boosting_baselines.ipynb (2026-08-23): beats the
# logistic regression baseline on both F1 and AUC, robustly across every
# CV fold (Final Score 0.788 vs. 0.754), narrowly ahead of LightGBM
# (0.787, within noise) and CatBoost (0.784). User confirmed adopting
# XGBoost as the new default (2026-08-23).
XGBOOST_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "enable_categorical": True,
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
}

# LightGBM / CatBoost: validated alongside XGBoost in
# notebooks/03_gradient_boosting_baselines.ipynb (2026-08-23) -- both
# beat the logistic regression baseline but trailed XGBoost slightly as
# standalone models (Final Score 0.787 and 0.784 vs. 0.788). Not adopted
# individually, but kept as ensemble components: averaging all three
# beats XGBoost alone (see ENSEMBLE_MODELS below).
LIGHTGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "objective": "binary",
    "is_unbalance": True,
    "random_state": RANDOM_STATE,
    "verbosity": -1,
}
CATBOOST_PARAMS = {
    "iterations": 300,
    "learning_rate": 0.05,
    "depth": 6,
    "auto_class_weights": "Balanced",
    "random_state": RANDOM_STATE,
    "verbose": False,
}

# Ensemble: equal-weight average of predict_proba across XGBoost,
# LightGBM, and CatBoost (see src/model.py::predict_ensemble). Validated
# in notebooks/07_ensemble.ipynb (2026-08-23): every 2-model pair
# improves AUC but regresses F1; only the full 3-model average clears
# the gate (Final Score 0.791 vs. 0.788 for XGBoost alone), with the
# gain spread across folds, not concentrated in one. User confirmed
# adopting it despite ~3x training/inference cost (2026-08-23).
# SUPERSEDED 2026-08-24: a trained stacking meta-model over the same 3
# base models (src/model.py::fit_stacking_ensemble) beats this
# equal-weight average on both F1 (+0.0153) and AUC (+0.0007) --
# notebooks/09_random_forest_and_stacking.ipynb, the largest single win
# in the project. predict_ensemble is kept for reference/reuse (e.g. as
# a component test fixture) but is no longer the default in
# src/train.py. SUPERSEDED AGAIN 2026-08-24 (same day): a single
# stacking ensemble is itself now wrapped in a 5-seed average (see
# SEED_ENSEMBLE_SEEDS above, src/model.py::fit_seed_ensemble) -- beats a
# single-seed stacking ensemble on both F1 (+0.0029) and AUC (+0.0015),
# notebooks/15_hillclimb_and_seed_ensembling.ipynb. This is now the
# default in src/train.py.

# Official competition metric: Final Score = 0.60 * F1 + 0.40 * ROC-AUC
# (see docs/competition_rules.txt and notebooks/00_starter_reference.ipynb).
METRIC_WEIGHT_F1 = 0.60
METRIC_WEIGHT_AUC = 0.40

# Focal loss: focusing parameter (gamma) for the custom training
# objective in src/model.py::build_xgboost_focal / build_lightgbm_focal.
# Source: Lin, Goyal, Girshick, He, Dollar, "Focal Loss for Dense Object
# Detection", ICCV 2017 (arXiv:1708.02002) -- down-weights the loss
# contribution of confidently-correct examples and concentrates
# gradient on ones the model is currently unsure about, targeting the
# under-confidence-on-unseen-locations finding from
# notebooks/14_pseudo_labeling.ipynb without estimating anything
# location-level (unlike every other AUC-gap technique tried the same
# day, all of which failed -- see README Progress log, 2026-08-25).
# `alpha` (the class-balance term) is computed at runtime from the
# actual training label distribution
# (src/model.py::compute_focal_alpha), not a fixed constant here, since
# it depends on the data. Validated in
# notebooks/16_covariate_shift_correction.ipynb: a small grid
# {0, 0.5, 1, 2, 3, 4, 5} found a non-monotonic peak at gamma=3.0 -- the
# only one of 9 techniques tried that day to clear the gate against
# both a single-seed pilot and the actual 5-seed production default,
# beating the latter on both F1 (+0.0047) and AUC (+0.0012). Now the
# default in src/train.py, replacing the standard binary:logistic /
# binary objective for XGBoost/LightGBM (CatBoost has no equivalent
# custom-objective path this clean, kept on its default loss).
FOCAL_GAMMA = 3.0
