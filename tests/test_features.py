"""Tests for src/features.py."""

import pandas as pd

from src.features import add_date_features


def test_add_date_features_known_day_of_year():
    df = pd.DataFrame({"deathdate": ["2007-01-01", "2007-12-31"]})

    out = add_date_features(df)

    assert out["day_of_year"].tolist() == [1, 365]


def test_add_date_features_invalid_date_becomes_nan():
    df = pd.DataFrame({"deathdate": ["not-a-date"]})

    out = add_date_features(df)

    assert out["day_of_year"].isna().all()


def test_add_date_features_does_not_mutate_input():
    df = pd.DataFrame({"deathdate": ["2007-01-01"]})

    add_date_features(df)

    assert "day_of_year" not in df.columns
    assert df["deathdate"].iloc[0] == "2007-01-01"
