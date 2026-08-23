"""Feature engineering functions.

Every function here must be validated against the project's evaluation
metric in a notebook before being added (see RESOURCES.md for sources
and README.md Progress log for validation results).
"""

import pandas as pd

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
