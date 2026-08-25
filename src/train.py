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
from src.evaluate import cross_validate_grouped_seed_ensemble_with_proba_fns
from src.features import (
    add_date_features,
    add_district,
    cast_categorical_dtype,
    select_feature_columns,
)
from src.model import (
    build_catboost_baseline,
    build_lightgbm_focal,
    build_xgboost_focal,
    compute_focal_alpha,
    fit_seed_ensemble_with_proba_fns,
    lgbm_focal_proba,
    predict_seed_ensemble_with_proba_fns,
    xgb_focal_proba,
)


def main() -> None:
    train, test = load_raw_data()
    train = add_district(add_date_features(train))
    test = add_district(add_date_features(test))

    categorical_features, numeric_features = select_feature_columns(
        train, exclude=NON_FEATURE_COLS + DROPPED_FEATURES
    )
    train = cast_categorical_dtype(train, categorical_features)
    test = cast_categorical_dtype(test, categorical_features, reference=train)

    X = train[categorical_features + numeric_features]
    y = train[TARGET]
    groups = train[GROUP_COL]

    alpha = compute_focal_alpha(y)

    def builders_factory(seed):
        return {
            "xgboost": lambda: build_xgboost_focal(alpha, random_state=seed),
            "lightgbm": lambda: build_lightgbm_focal(alpha, random_state=seed),
            "catboost": lambda: build_catboost_baseline(categorical_features, seed),
        }

    proba_fns = {
        "xgboost": xgb_focal_proba,
        "lightgbm": lgbm_focal_proba,
        "catboost": lambda m, Xd: m.predict_proba(Xd)[:, 1],
    }

    cv_scores = cross_validate_grouped_seed_ensemble_with_proba_fns(
        builders_factory, proba_fns, X, y, groups
    )
    print(cv_scores)
    print(cv_scores.mean(numeric_only=True))

    fitted_ensembles = fit_seed_ensemble_with_proba_fns(
        builders_factory, proba_fns, X, y, groups
    )

    X_test = test[categorical_features + numeric_features]
    label, proba = predict_seed_ensemble_with_proba_fns(
        fitted_ensembles, proba_fns, X_test
    )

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
