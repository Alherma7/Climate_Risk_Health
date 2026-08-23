"""Pipeline builders: one function per model/variant, plus inference.

Each builder returns an unfitted sklearn-compatible Pipeline so
src/evaluate.py can fit a fresh copy per CV fold.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE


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


def predict(pipeline: Pipeline, X) -> tuple:
    """Score new/unseen data at inference time.

    Returns (binary_label, probability) using the 0.5 threshold, matching
    the columns required by the submission format (TargetF1, TargetRAUC).
    """
    proba = pipeline.predict_proba(X)[:, 1]
    label = (proba >= 0.5).astype(int)
    return label, proba
