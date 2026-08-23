"""Feature engineering functions.

Every function here must be validated against the project's evaluation
metric in a notebook before being added (see RESOURCES.md for sources
and README.md Progress log for validation results).
"""

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.config import DATE_COL


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive day-of-year from `DATE_COL`.

    Source: starter baseline (notebooks/00_starter_reference.ipynb).
    Returns a copy; does not mutate the input.
    """
    out = df.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL], errors="coerce")
    out["day_of_year"] = out[DATE_COL].dt.dayofyear
    return out


def select_feature_columns(
    df: pd.DataFrame, exclude: list[str]
) -> tuple[list[str], list[str]]:
    """Split df's columns into (categorical, numeric) feature lists.

    Every column in `exclude` is left out of both lists (see
    `config.NON_FEATURE_COLS` and `config.DROPPED_FEATURES`). Categorical
    vs. numeric is determined via `is_numeric_dtype` rather than a
    `dtype == "object"` check, since pandas 3.x infers a dedicated "str"
    dtype for text columns, not "object".
    """
    candidate_cols = [c for c in df.columns if c not in exclude]
    numeric = [c for c in candidate_cols if is_numeric_dtype(df[c])]
    categorical = [c for c in candidate_cols if c not in numeric]
    return categorical, numeric


def cast_categorical_dtype(
    df: pd.DataFrame, categorical_features: list[str]
) -> pd.DataFrame:
    """Cast `categorical_features` columns to pandas `category` dtype.

    Required by `src/model.py::build_xgboost_baseline` (and LightGBM,
    validated but not adopted): both use `category`-dtype columns as
    native categorical features instead of one-hot encoding. Returns a
    copy; does not mutate the input.
    """
    out = df.copy()
    for col in categorical_features:
        out[col] = out[col].astype("category")
    return out
