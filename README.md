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
.venv\Scripts\python -m ipykernel install --user --name climate-risk-health --display-name "Climate Risk Health (.venv)"
```

Select the `Climate Risk Health (.venv)` kernel when opening any
notebook under `notebooks/`, so it runs against the pinned
`requirements.txt` environment rather than a system/Anaconda kernel.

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

- **2026-08-23** — Full EDA (`notebooks/01_eda_signal_ranking.ipynb`),
  executed via a dedicated project kernel (`climate-risk-health`,
  registered from `.venv`). Key findings:
  - **No missing values** anywhere in train or test, before or after the
    `climate_features.csv` merge.
  - **Target is moderately imbalanced**: 65.1% climate-sensitive (1) vs.
    34.9% not (0) — already addressed by `class_weight="balanced"` in the
    baseline; revisit (e.g. `scale_pos_weight`) once gradient-boosted
    models are tried.
  - **Categorical columns match the data dictionary literally**: `zone`
    is exactly `{Rural, Peri_urban}` (1972 / 1174), `gender` is exactly
    `{Male, Female}` (1645 / 1501) — no undocumented categories.
  - **The train/test split is spatial, not temporal**: both cover
    2007–2022 with overlapping ranges (train 2007-10-02→2022-12-13, test
    2007-11-24→2022-05-17). This confirms the generalization challenge
    found earlier is specifically about unseen `location`s, not unseen
    time periods — no time-based split is needed on top of `GroupKFold`.
  - **`age` dominates single-feature signal by a wide margin**:
    single-feature AUC (`max(AUC, 1-AUC)` of the raw value against the
    target) is **0.734** for `age`, vs. 0.50–0.54 for every other numeric
    feature (best of the rest: `max_daily_rain_30d` at 0.538). Target
    rate by age band tells a clear story: `<=1y` → 81.8% (n=1393, the
    single largest age group), `1-5y` → 90.6% (n=363), `5-15y` → 62.1%,
    `15-40y` → 52.1%, `40-60y` → 46.6%, `60+y` → 29.6%. This strongly
    suggests `is_climate_sensitive` tracks specific causes of death
    concentrated in young children, not raw climate exposure. **Biggest
    implication for feature engineering**: age×climate interaction terms
    are a much more promising direction than climate features alone, and
    should be prioritized in the next validation round.
  - **`hot_days_30d` is a constant column (always 0)** for every record
    in this dataset — no day in any 30-day window exceeded the 35°C
    threshold. Zero variance, so it contributes no signal (`NaN` on the
    single-feature AUC check, correctly, since `nunique() < 2`). Drop
    candidate — carries no risk either way, but no reason to keep it.
  - **`elevation` and `slope` are almost collinear** (r = 0.993), and the
    `rain_sum_*`/`tavg_*` window families are highly correlated with each
    other as expected (e.g. `tavg_7d` vs `tavg_30d` r = 0.877,
    `rain_sum_30d` vs `rain_days_30d` r = 0.822) — relevant for any future
    feature-selection or regularization step, especially for the linear
    baseline.
  - `zone`/`gender` target-rate spread is small (Peri_urban 64.1% vs.
    Rural 65.7%; Female 67.2% vs. Male 63.2%) and `day_of_year` shows
    almost no seasonal signal on its own (AUC 0.509) — consistent with
    their low ranking, no surprises.
  - `ndvi_30d`/`ndvi_90d` stay within the documented [-1, 1] range
    (observed 0.32–0.84), `elevation` (1088–1660 m) and `slope`
    (0.01–5.57°) are plausible for the Iganga/Uganda region — no data
    quality issue found in the literal range checks.
- **2026-08-23** — Validated 4 location-handling variants
  (`notebooks/02_location_handling_validation.ipynb`) to answer the
  human-review question flagged above: keep `latitude`/`longitude` raw
  (current baseline), drop them entirely, replace with a coarse
  `district` parsed from `location`'s free text, or both. Model held
  constant (logistic regression), only the feature set varied, all under
  the same `GroupKFold`-by-`location` harness, baseline recomputed in
  the same run (0.7350, matching the earlier recorded number).

  | variant | F1 | AUC | Final Score | vs. baseline |
  |---|---|---|---|---|
  | A — raw lat/long (current) | 0.744 | 0.721 | 0.735 | — |
  | **B — drop lat/long entirely** | **0.762** | **0.742** | **0.754** | **+0.019, WIN** |
  | C — district instead of lat/long | 0.761 | 0.739 | 0.752 | +0.017, WIN |
  | D — district + lat/long | 0.744 | 0.722 | 0.735 | -0.0002, no win |

  **B (drop `latitude`/`longitude`/`location` entirely) wins clearly**
  on both metric components, and is simpler than C — the parsed
  `district` feature (validated qualitatively: it correctly recovers
  real Uganda district names like Iganga, Mayuge, Bugweri, Kikuube,
  Mitooma, Sembabule, Kalangala, Entebbe City / Mbale City from the raw
  text) doesn't add anything beyond what dropping lat/long alone
  achieves, and combining both (D) cancels the gain — confirming raw
  lat/long, not a lack of geography, was the problem.

  **Caveat surfaced for the human decision**: the gain is not evenly
  spread across folds. Folds 0-3 are within noise of baseline; nearly
  the entire +0.019 average gain comes from fold 4 alone (A: 0.678 vs.
  B: 0.770). Fold 4's held-out group includes `Kikuube`, whose
  coordinates are apparently far enough from that fold's training
  distribution that raw lat/long makes the linear model extrapolate
  badly — mechanistically consistent with the spatial-generalization
  concern that motivated this investigation, but measured from 1 of 5
  folds, a small sample. **Recommendation: adopt B**, pending user
  confirmation given that caveat (see Next steps).
- **2026-08-23** — `D_district_plus_latlong` logged as a negative
  result: no improvement over baseline (Final Score -0.0002); code from
  the district-parsing experiment stays in
  `notebooks/02_location_handling_validation.ipynb`, available for
  reuse, but not wired into `src/`.
- **2026-08-23** — User confirmed adopting B (also matches the Zindi
  starter notebook's own baseline, which drops the same two columns).
  Graduated into `src/`: `config.py` gained `NON_FEATURE_COLS` and
  `DROPPED_FEATURES = ["latitude", "longitude"]` (with the rationale and
  citation above inline as a comment); the ad-hoc numeric/categorical
  split that used to live inline in `src/train.py` was extracted into
  `src/features.py::select_feature_columns` (now unit-tested — 3 new
  tests: dtype split + exclusion, excluding every column, and an
  exclude value absent from the dataframe). `python -m src.train`
  reproduces the notebook's numbers exactly: F1=0.762, AUC=0.742, Final
  Score=**0.754** — this is now the default baseline any future change
  must beat.
- **2026-08-23** — Validated gradient-boosted tree baselines
  (`notebooks/03_gradient_boosting_baselines.ipynb`): LightGBM, XGBoost,
  CatBoost, all with library-default-ish hyperparameters (not tuned —
  tuning comes after model work per step 8), native categorical support
  (no one-hot encoding), same feature set and `GroupKFold`-by-`location`
  harness as the LR baseline, recomputed in the same run.

  | model | F1 | AUC | Final Score | vs. LR baseline |
  |---|---|---|---|---|
  | LR baseline (current) | 0.762 | 0.742 | 0.754 | — |
  | **XGBoost** | **0.789** | **0.786** | **0.788** | **+0.034, WIN** |
  | LightGBM | 0.790 | 0.783 | 0.787 | +0.033, WIN |
  | CatBoost | 0.782 | 0.788 | 0.784 | +0.030, WIN |

  All three beat the LR baseline clearly on both F1 and AUC, and —
  unlike the location-handling experiment — **the win is robust across
  every one of the 5 folds**, not concentrated in one. The largest jump
  is in fold 2, precisely the fold where LR generalized worst (0.673),
  consistent with the EDA hypothesis that age×climate interactions
  matter: trees capture those automatically, a linear model without
  explicit interaction terms cannot. Feature importance (XGBoost)
  confirms `age` dominates by a wide margin (0.207, next closest ~0.05),
  matching the EDA's single-feature AUC ranking — a domain-sensible
  qualitative check, not just a good number. XGBoost and LightGBM are
  effectively tied (delta 0.0007, inside fold-to-fold noise); CatBoost
  trails both by a small but consistent margin.
- **2026-08-23** — User confirmed adopting XGBoost. Graduated into
  `src/`: `config.py` gained `XGBOOST_PARAMS` (hyperparameters +
  validation result cited inline); `features.py` gained
  `cast_categorical_dtype` (3 new unit tests: casts only the listed
  columns, doesn't mutate the input, empty-list no-op); `model.py`
  gained `build_xgboost_baseline` (`build_logistic_regression_baseline`
  kept for reference, no longer the default); `predict()`'s type hint
  loosened from `Pipeline` to any fitted estimator with
  `predict_proba`, since XGBoost is used bare (no preprocessing
  `Pipeline` needed — no missing values, trees don't need scaling).
  `python -m src.train` reproduces the notebook's numbers exactly:
  F1=0.789, AUC=0.786, Final Score=**0.788** — new default baseline.

## Next steps

- [x] Full EDA notebook (`notebooks/01_eda_signal_ranking.ipynb`) —
      done 2026-08-23, findings above.
- [x] Try gradient-boosted tree baselines (LightGBM / XGBoost /
      CatBoost) — done 2026-08-23, all three win clearly and robustly
      (see Progress log). User confirmed XGBoost; graduated into
      `src/model.py::build_xgboost_baseline`, new default baseline
      (Final Score 0.788, up from 0.754).
- [ ] Age×climate interaction features are now lower priority than
      before: the gradient-boosted models already capture them
      automatically (largest per-fold gain is in the fold where the
      linear model struggled most), so hand-crafted interaction terms
      would mainly matter if a linear model stays in play. Revisit only
      if sticking with logistic regression for some reason (e.g.
      interpretability).
- [ ] Validate the starter notebook's extra engineered features
      (`temperature_range`, `is_rainy_day_current`) against the current
      best model before wiring them into `src/features.py`.
- [x] `location`/`latitude`/`longitude` handling — resolved 2026-08-23.
      User confirmed adopting variant B (drop `latitude`/`longitude`
      entirely; `location` was already excluded as the CV group). Now
      the default in `src/train.py` via `config.DROPPED_FEATURES`. New
      baseline: Final Score 0.754 (up from 0.735).
- [ ] Drop `hot_days_30d` (constant column, zero variance, confirmed via
      EDA) — low-risk cleanup, still needs a unit test on the drop logic
      before wiring into `src/features.py` or `src/data.py`.
- [ ] For the linear baseline specifically, consider dropping one of
      `elevation`/`slope` (r = 0.993) to reduce multicollinearity; not
      needed for tree-based models.
- [ ] Investigate class balance handling beyond `class_weight="balanced"`
      (target is 65/35, moderate not severe) once gradient boosting is
      tried — e.g. `scale_pos_weight` equivalents.
- [ ] Hyperparameter tuning only after feature/model work is validated,
      via random search reusing the `GroupKFold` harness (source: Dive
      into Deep Learning Ch. 19; Bergstra & Bengio, JMLR 2012).
- [ ] First leaderboard submission to sanity-check local CV against the
      public score.
