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


def add_district(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a coarse `district` column from the free-text `location`
    column, e.g. "Kabila, Kasonga, Kikuube, Western Region, Uganda" ->
    "Kikuube". Drops the trailing country ("Uganda") and any trailing
    tokens ending in "region", then takes what's left closest to the
    country.

    Source: notebooks/02_location_handling_validation.ipynb, revalidated
    against the current stacking pipeline in
    notebooks/12_location_handling_revalidation.ipynb (2026-08-24):
    combined with keeping `latitude`/`longitude` (unlike the earlier
    logistic-regression-era result, where this combination canceled out
    district's gain), this is the best-performing location variant for
    XGBoost/LightGBM/CatBoost. Returns a copy; does not mutate the
    input.
    """
    out = df.copy()

    def parse_district(location: str) -> str:
        parts = [p.strip() for p in location.split(",")]
        if parts and parts[-1] == "Uganda":
            parts = parts[:-1]
        while parts and parts[-1].lower().endswith("region"):
            parts.pop()
        return parts[-1] if parts else "UNKNOWN"

    out["district"] = out["location"].apply(parse_district)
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


UNKNOWN_CATEGORY = "UNKNOWN"


def cast_categorical_dtype(
    df: pd.DataFrame,
    categorical_features: list[str],
    reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Cast `categorical_features` columns to pandas `category` dtype.

    Required by `src/model.py::build_xgboost_baseline` (and LightGBM,
    validated but not adopted): both use `category`-dtype columns as
    native categorical features instead of one-hot encoding.

    Every column always gets `UNKNOWN_CATEGORY` added to its category
    list, even though no row actually has that value yet -- this lets a
    later reference-based cast (below) route genuinely unseen values to
    it without XGBoost rejecting a category its training-time DMatrix
    never registered.

    `reference`, when given, must already have `categorical_features`
    cast through this function (e.g. the training dataframe, cast
    first). `df`'s columns are cast to *those exact categories*
    instead of inferring their own, and any value in `df` that isn't
    one of `reference`'s categories is replaced with
    `UNKNOWN_CATEGORY` (not left as the category dtype's usual `NaN`
    for unrecognized values: CatBoost's `cat_features` rejects NaN
    outright -- `"cat_features must be integer or string ... NaN
    values should be converted to string"` -- while XGBoost/LightGBM
    are fine with either, so a string sentinel is the one representation
    that works across all three). Without `reference`, casting `train`
    and `test` separately can silently assign each dataframe a
    different category set; if a column has values in `test` that never
    appear in `train` (e.g. `district`, see `add_district`), predicting
    with a `category`-dtype-native model raises rather than degrading
    gracefully -- caught end-to-end running `python -m src.train` after
    `notebooks/12_location_handling_revalidation.ipynb` (2026-08-24)
    adopted `district`, first as an `XGBoostError: Found a category not
    in the training set`, then (after routing unseen values to `NaN`
    instead) as a `CatBoostError` on that same `NaN`. `zone`/`gender`
    never hit this because their train/test category sets happen to
    fully overlap. `src/train.py` passes the already-cast `train` as
    `test`'s `reference` for exactly this reason. Returns a copy; does
    not mutate the input.
    """
    out = df.copy()
    for col in categorical_features:
        if reference is not None:
            known_categories = reference[col].cat.categories
            values = out[col].astype(object)
            values = values.where(values.isin(known_categories), UNKNOWN_CATEGORY)
            out[col] = pd.Categorical(values, categories=known_categories)
        else:
            categories = sorted(out[col].astype(object).dropna().unique().tolist())
            if UNKNOWN_CATEGORY not in categories:
                categories.append(UNKNOWN_CATEGORY)
            out[col] = pd.Categorical(out[col], categories=categories)
    return out
