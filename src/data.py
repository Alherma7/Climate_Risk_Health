"""Loading and merging the raw competition data."""

import pandas as pd

from src.config import (
    CLIMATE_FEATURES_PATH,
    DATE_COL,
    ID_COL,
    TEST_PATH,
    TRAIN_PATH,
)


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and merge Train/Test with the downloaded climate features.

    Merges on `ID_COL`; drops the duplicated `DATE_COL` from the climate
    features file before merging, since it is already present in
    Train/Test.
    """
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    climate_features = pd.read_csv(CLIMATE_FEATURES_PATH)
    climate_features = climate_features.drop(columns=[DATE_COL])

    train = train.merge(climate_features, on=ID_COL, how="left")
    test = test.merge(climate_features, on=ID_COL, how="left")
    return train, test


def save_output(df: pd.DataFrame, path) -> None:
    """Write a dataframe to `path` as CSV without the pandas index."""
    df.to_csv(path, index=False)
