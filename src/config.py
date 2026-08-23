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

RANDOM_STATE = 42
CV_FOLDS = 5

# Official competition metric: Final Score = 0.60 * F1 + 0.40 * ROC-AUC
# (see docs/competition_rules.txt and notebooks/00_starter_reference.ipynb).
METRIC_WEIGHT_F1 = 0.60
METRIC_WEIGHT_AUC = 0.40
