"""Tests for src/features.py."""

import pandas as pd

from src.features import (
    add_date_features,
    cast_categorical_dtype,
    select_feature_columns,
)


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


def test_select_feature_columns_splits_by_dtype_and_excludes():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "target": [0, 1],
            "age": [10.0, 20.0],
            "zone": ["Rural", "Peri_urban"],
            "latitude": [0.5, 0.6],
        }
    )

    categorical, numeric = select_feature_columns(
        df, exclude=["id", "target", "latitude"]
    )

    assert categorical == ["zone"]
    assert numeric == ["age"]


def test_select_feature_columns_excludes_everything_listed():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})

    categorical, numeric = select_feature_columns(df, exclude=["a", "b"])

    assert categorical == []
    assert numeric == []


def test_select_feature_columns_handles_exclude_not_in_df():
    df = pd.DataFrame({"age": [10.0, 20.0]})

    categorical, numeric = select_feature_columns(
        df, exclude=["not_a_real_column"]
    )

    assert categorical == []
    assert numeric == ["age"]


def test_cast_categorical_dtype_casts_only_listed_columns():
    df = pd.DataFrame({"zone": ["Rural", "Peri_urban"], "age": [10.0, 20.0]})

    out = cast_categorical_dtype(df, ["zone"])

    assert isinstance(out["zone"].dtype, pd.CategoricalDtype)
    assert not isinstance(out["age"].dtype, pd.CategoricalDtype)


def test_cast_categorical_dtype_does_not_mutate_input():
    df = pd.DataFrame({"zone": ["Rural", "Peri_urban"]})

    cast_categorical_dtype(df, ["zone"])

    assert not isinstance(df["zone"].dtype, pd.CategoricalDtype)


def test_cast_categorical_dtype_empty_list_is_noop():
    df = pd.DataFrame({"zone": ["Rural", "Peri_urban"]})

    out = cast_categorical_dtype(df, [])

    assert not isinstance(out["zone"].dtype, pd.CategoricalDtype)
