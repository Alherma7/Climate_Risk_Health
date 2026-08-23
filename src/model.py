"""Pipeline builders: one function per model/variant, plus inference.

Each builder returns an unfitted sklearn-compatible estimator (a
Pipeline where preprocessing is needed) so src/evaluate.py can fit a
fresh copy per CV fold.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import RANDOM_STATE, XGBOOST_PARAMS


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


def build_xgboost_baseline(scale_pos_weight: float) -> XGBClassifier:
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
    """
    return XGBClassifier(scale_pos_weight=scale_pos_weight, **XGBOOST_PARAMS)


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
