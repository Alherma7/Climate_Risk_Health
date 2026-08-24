"""Tests for src/features.py."""

import pandas as pd

from src.features import (
    UNKNOWN_CATEGORY,
    add_date_features,
    add_district,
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


def test_add_district_extracts_token_before_country_and_region():
    df = pd.DataFrame(
        {"location": ["Kabila, Kasonga, Kikuube, Western Region, Uganda"]}
    )

    out = add_district(df)

    assert out["district"].tolist() == ["Kikuube"]


def test_add_district_handles_no_trailing_region_token():
    df = pd.DataFrame({"location": ["Iganga Town, Iganga, Uganda"]})

    out = add_district(df)

    assert out["district"].tolist() == ["Iganga"]


def test_add_district_does_not_mutate_input():
    df = pd.DataFrame({"location": ["Iganga, Uganda"]})

    add_district(df)

    assert "district" not in df.columns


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


def test_cast_categorical_dtype_reference_maps_unseen_values_to_unknown():
    train_df = pd.DataFrame({"district": ["Iganga", "Mayuge"]})
    test_df = pd.DataFrame({"district": ["Iganga", "Kalangala"]})

    train_out = cast_categorical_dtype(train_df, ["district"])
    test_out = cast_categorical_dtype(test_df, ["district"], reference=train_out)

    assert test_out["district"].iloc[0] == "Iganga"
    assert test_out["district"].iloc[1] == UNKNOWN_CATEGORY
    assert list(test_out["district"].cat.categories) == list(
        train_out["district"].cat.categories
    )


def test_cast_categorical_dtype_always_includes_unknown_category():
    df = pd.DataFrame({"zone": ["Rural", "Peri_urban"]})

    out = cast_categorical_dtype(df, ["zone"])

    assert UNKNOWN_CATEGORY in out["zone"].cat.categories
    assert (out["zone"] == UNKNOWN_CATEGORY).sum() == 0


def test_cast_categorical_dtype_reference_keeps_known_values_unchanged():
    train_df = pd.DataFrame({"zone": ["Rural", "Peri_urban"]})
    test_df = pd.DataFrame({"zone": ["Peri_urban", "Rural"]})

    train_out = cast_categorical_dtype(train_df, ["zone"])
    test_out = cast_categorical_dtype(test_df, ["zone"], reference=train_out)

    assert test_out["zone"].tolist() == ["Peri_urban", "Rural"]
