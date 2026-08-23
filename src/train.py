"""End-to-end pipeline: load -> features -> fit -> evaluate -> output.

Run as a script from the project root: `python -m src.train`.
"""

import pandas as pd

from src.config import (
    DROPPED_FEATURES,
    GROUP_COL,
    ID_COL,
    NON_FEATURE_COLS,
    OUTPUTS_DIR,
    SUBMISSION_LABEL_COL,
    SUBMISSION_PROBA_COL,
    TARGET,
)
from src.data import load_raw_data, save_output
from src.evaluate import cross_validate_grouped
from src.features import add_date_features, select_feature_columns
from src.model import build_logistic_regression_baseline, predict


def main() -> None:
    train, test = load_raw_data()
    train = add_date_features(train)
    test = add_date_features(test)

    categorical_features, numeric_features = select_feature_columns(
        train, exclude=NON_FEATURE_COLS + DROPPED_FEATURES
    )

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
