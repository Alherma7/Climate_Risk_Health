# Climate & Health Risk Prediction Challenge

Zindi competition: predict whether a recorded death is
**climate-sensitive** (`is_climate_sensitive`, binary) from mortality
records plus historical climate/environmental features (CHIRPS rainfall,
ERA5 temperature, MODIS NDVI, SRTM elevation/slope).

- **Official metric**: Final Score = 0.60 × F1 + 0.40 × ROC-AUC
  (`src/evaluate.py::combined_score`). Submissions require `ID`,
  `TargetF1` (binary), `TargetRAUC` (probability).
- Competition rules: `docs/competition_rules.txt`.
- Reference starter notebook (provided by Zindi, unmodified):
  `notebooks/00_starter_reference.ipynb`.
- Technique sources: `RESOURCES.md`.

## Setup

Raw competition files (`Train.csv`, `Test.csv`, `climate_features.csv`,
`SampleSubmission.csv`, both data dictionaries) are not tracked in git —
place them in `data/raw/` (already done in this checkout).

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Run the baseline pipeline end to end:

```
.venv\Scripts\python -m src.train
```

Run tests:

```
.venv\Scripts\python -m pytest tests/ -q
```

## Progress

- **2026-08-23** — Project structured per `structuring-ml-projects`
  skill: `data/raw` + `data/processed`, `src/`, `tests/`, `notebooks/`,
  `models/`, `outputs/`. Local git repo initialized. Isolated venv
  (Python 3.13) created and pinned to `requirements.txt`, avoiding a
  numpy 2.x / numexpr-bottleneck conflict present in the base Anaconda
  environment.
- **2026-08-23** — EDA finding: train has 3146 rows across 39 unique
  `location` values; test has 1030 rows across 11 unique `location`
  values; **only 1 location overlaps between train and test**. Confirmed
  with the user that this requires `GroupKFold` grouped by `location` as
  the default CV strategy instead of plain `StratifiedKFold`, to avoid
  leaking location-level signal between train/validation folds (see
  `RESOURCES.md` → scikit-learn `GroupKFold` entry).
- **2026-08-23** — Baseline wired into `src/`: logistic regression
  pipeline (median/most-frequent imputation, one-hot encoding, scaling,
  `class_weight="balanced"`), ported from the Zindi starter notebook
  (Bishop PRML Ch. 4 for the underlying method). 5-fold `GroupKFold`
  CV on the merged train set:

  | fold | F1 | AUC | Final Score |
  |---|---|---|---|
  | 0 | 0.793 | 0.793 | 0.793 |
  | 1 | 0.790 | 0.746 | 0.772 |
  | 2 | 0.678 | 0.668 | 0.674 |
  | 3 | 0.769 | 0.740 | 0.758 |
  | 4 | 0.690 | 0.659 | 0.678 |
  | **mean** | **0.744** | **0.721** | **0.735** |

  Note the wide fold-to-fold spread (0.674–0.793): expected given only
  ~8 locations per validation fold and heterogeneous per-location base
  rates — a reminder that a single train/test-style holdout would be an
  unreliable proxy for the true (spatially disjoint) test score here.
  This is today's baseline number that any future feature/model change
  must beat (or at least not regress) on **every** metric component
  (step 6 of the project's gate).
- **2026-08-23** — Unit tests added for `src/data.py`, `src/features.py`,
  `src/evaluate.py` (8 tests, all passing), covering the merge logic, the
  `day_of_year` date feature on known/invalid inputs, and the metric
  formula against hand-checkable F1/AUC values.

## Next steps

- [ ] Full EDA notebook (`notebooks/01_eda_*.ipynb`): missing values,
      target balance, single-feature signal (AUC/correlation) per raw and
      downloaded climate feature, before deciding what's worth
      engineering further.
- [ ] Validate the starter notebook's extra engineered features
      (`temperature_range`, `is_rainy_day_current`) against the
      GroupKFold baseline before wiring them into `src/features.py`.
- [ ] Try gradient-boosted tree baselines (LightGBM / XGBoost / CatBoost)
      as a validated experiment against the logistic regression baseline
      (source: Hands-On ML Ch. 7, Building ML Systems Ch. 8).
- [ ] Decide how to handle `location` / `latitude` / `longitude` at
      inference time, given train/test locations are almost entirely
      disjoint (drop, geo-cluster into coarser regions, or
      distance-to-nearest-train-location features) — needs human review,
      since this is a modeling judgment call with no single "correct"
      source.
- [ ] Investigate class balance handling beyond `class_weight="balanced"`
      once EDA confirms the target distribution.
- [ ] Hyperparameter tuning only after feature/model work is validated,
      via random search reusing the `GroupKFold` harness (source: Dive
      into Deep Learning Ch. 19; Bergstra & Bengio, JMLR 2012).
- [ ] First leaderboard submission to sanity-check local CV against the
      public score.
