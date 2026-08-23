"""End-to-end pipeline: load -> features -> fit -> evaluate -> output.

Run as a script from the project root: `python -m src.train`.
"""

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.config import (
    GROUP_COL,
    ID_COL,
    OUTPUTS_DIR,
    SUBMISSION_LABEL_COL,
    SUBMISSION_PROBA_COL,
    TARGET,
)
from src.data import load_raw_data, save_output
from src.evaluate import cross_validate_grouped
from src.features import add_date_features
from src.model import build_logistic_regression_baseline, predict


def main() -> None:
    train, test = load_raw_data()
    train = add_date_features(train)
    test = add_date_features(test)

    feature_cols = [
        c
        for c in train.columns
        if c not in (TARGET, ID_COL, "deathdate")
    ]
    # pandas 3.x infers a dedicated "str" dtype for text columns (not
    # "object"), so numeric/categorical must be split via is_numeric_dtype
    # rather than a dtype == "object" check.
    numeric_features = [
        c
        for c in feature_cols
        if is_numeric_dtype(train[c]) and c != GROUP_COL
    ]
    categorical_features = [
        c
        for c in feature_cols
        if c not in numeric_features and c != GROUP_COL
    ]

    X = train[categorical_features + numeric_features]
    y = train[TARGET]
    groups = train[GROUP_COL]

    cv_scores = cross_validate_grouped(
        lambda: build_logistic_regression_baseline(
            categorical_features, numeric_features
        ),
        X,
        y,
        groups,
    )
    print(cv_scores)
    print(cv_scores.mean(numeric_only=True))

    pipeline = build_logistic_regression_baseline(
        categorical_features, numeric_features
    )
    pipeline.fit(X, y)
    X_test = test[categorical_features + numeric_features]
    label, proba = predict(pipeline, X_test)

    submission = pd.DataFrame(
        {
            "ID": test[ID_COL],
            SUBMISSION_LABEL_COL: label,
            SUBMISSION_PROBA_COL: proba,
        }
    )
    save_output(submission, OUTPUTS_DIR / "submission.csv")


if __name__ == "__main__":
    main()
