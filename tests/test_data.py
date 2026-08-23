"""Tests for src/data.py."""

from src.config import DATE_COL, ID_COL
from src.data import load_raw_data


def test_load_raw_data_merges_climate_features():
    train, test = load_raw_data()

    assert "elevation" in train.columns
    assert "elevation" in test.columns
    assert ID_COL in train.columns
    assert DATE_COL in train.columns


def test_load_raw_data_no_duplicate_date_column():
    train, _ = load_raw_data()

    date_columns = [c for c in train.columns if c == DATE_COL]
    assert len(date_columns) == 1


def test_load_raw_data_no_id_duplicated_by_merge():
    train, test = load_raw_data()

    assert train[ID_COL].is_unique
    assert test[ID_COL].is_unique
