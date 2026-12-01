# Development log

Full dated record of every experiment, decision and bug, kept as it was
written during the project. For a summary, see the
[README](../README.md). Notebooks and comments that cite the "README
Progress log" or "Next steps" refer to this file.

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
- **2026-08-23** — Validated a batch of 3 small feature candidates
  (`notebooks/04_feature_engineering_batch.ipynb`) against the XGBoost
  baseline, following the project's rule of finishing feature work
  before hyperparameter tuning:
  - **Drop `hot_days_30d`**: confirmed an *exact* no-op (Final Score
    0.7881 → 0.7881, identical per-fold numbers) — as predicted from
    the EDA (constant column, zero variance, a tree can never split on
    it). Adopted as a safe cleanup: `config.DROPPED_FEATURES` now also
    excludes it.
  - **`temperature_range`** (`max_temperature - min_temperature`, from
    the starter notebook): F1 +0.0050 but AUC **-0.0005** — fails the
    gate (a component regression is never adopted, however small).
    Logged as a negative result; code stays in the notebook only, not
    ported to `src/features.py`.
  - **`is_rainy_day_current`** (`precipitation > 0`, from the starter
    notebook): both F1 and AUC regress slightly — also a negative
    result, same treatment.
  - Combined variant correctly skipped (neither individual candidate
    won). Net effect: `hot_days_30d` removed, nothing else changes.
    XGBoost, Final Score 0.788, remains the default.
- **2026-08-23** — XGBoost hyperparameter tuning via random search
  (`notebooks/05_hyperparameter_tuning.ipynb`): 40 configurations
  sampled over a 9-dimensional space (source: XGBoost docs "Notes on
  Parameter Tuning"), each evaluated with the full 5-fold `GroupKFold`
  harness (200 fits total), random search preferred over grid search
  per step 8 (Bergstra & Bengio, JMLR 2012). Baseline
  (`config.XGBOOST_PARAMS`, untuned) recomputed in this run: F1=0.7893,
  AUC=0.7863, Final=0.7881.

  **No win**: the best trial improves Final Score (+0.0037) and AUC
  (+0.0111), but F1 regresses slightly (-0.0013) — fails the gate's hard
  rule (no regression on any component, however small). Logged as a
  negative result; `config.XGBOOST_PARAMS` unchanged.

  Stability check on the top 10 trials: `learning_rate` and `reg_alpha`
  show real clustering (top10-std/full-range-std = 0.34 and 0.09 — top
  trials consistently prefer a low learning rate, ~0.01–0.03, and low L1
  regularization), but every other hyperparameter is scattered across
  its full range in the top 10 (ratios 0.85–1.16) — no consistent
  preference found for those. So even the near-win looks only partly
  trustworthy, not just gated out on a technicality. **Conclusion**: the
  untuned defaults were already solid; this round didn't find a robust
  improvement. A narrower follow-up search around low `learning_rate` +
  higher `n_estimators` is a reasonable next attempt if tuning is
  revisited, not done in this round.
- **2026-08-23** — Round 2: narrowed random search
  (`notebooks/06_hyperparameter_tuning_round2.ipynb`), informed by round
  1's stability check — only `learning_rate` and `reg_alpha` free
  (loguniform, narrowed toward round 1's cluster), `n_estimators` raised
  to 400–1500 to compensate for lower learning rates needing more
  rounds, everything else fixed at XGBoost defaults (round 1 found no
  signal there). 50 trials, 250 fits.

  **No win, again**: best trial F1=0.7910 (+0.0017), AUC=0.7861
  (-0.0002), Final=0.7891 (+0.0009) — AUC regresses by a hair, fails the
  same gate. The margin is much smaller than round 1's, well inside the
  ~0.02–0.03 fold-to-fold noise seen throughout this project. Stability
  check: only `learning_rate` still clusters (std ratio 0.37); even
  `reg_alpha`, which looked promising in round 1, doesn't replicate once
  `learning_rate` is controlled for — it was likely a secondary
  correlate, not an independent lever.

  **Tuning stopped here.** Two rounds (90 trials, 450 fits total)
  converge on the same conclusion: `config.XGBOOST_PARAMS` (untuned) is
  already close to optimal for this feature set — remaining gains are
  smaller than CV noise, so continuing to search this space is not a
  good use of time. Better next levers if more score is wanted:
  feature engineering with a specific hypothesis (not blind search), or
  ensembling XGBoost with the already-validated LightGBM (0.787) and
  CatBoost (0.784) models — independently trained models scoring close
  together are a more plausible source of real improvement than
  squeezing XGBoost's own hyperparameters further.
- **2026-08-23** — Ensembling the three validated models
  (`notebooks/07_ensemble.ipynb`): equal-weight averaging of
  `predict_proba` (soft voting), every non-trivial combination of
  XGBoost/LightGBM/CatBoost, same `GroupKFold`-by-`location` harness,
  each fold fitting all three models once.

  | variant | F1 | AUC | Final Score | vs. XGBoost alone |
  |---|---|---|---|---|
  | XGBoost alone (baseline) | 0.789 | 0.786 | 0.788 | — |
  | XGBoost + LightGBM | 0.789 | 0.788 | 0.789 | +0.0006, no win |
  | XGBoost + CatBoost | 0.786 | 0.793 | 0.789 | +0.0009, no win |
  | LightGBM + CatBoost | 0.788 | 0.792 | 0.790 | +0.0015, no win |
  | **All three, equal weight** | **0.789** | **0.793** | **0.791** | **+0.0026, WIN** |

  Every 2-model pair improves AUC but trades away some F1 — same
  regression-on-one-component pattern that sank every hyperparameter
  tuning trial. Only the full 3-way average keeps F1 essentially flat
  while clearly improving AUC, clearing the gate. Per-fold: 3 of 5 folds
  improve (up to +0.0093), 2 regress negligibly (-0.0001, -0.0007) — a
  modest, broad-based win, not concentrated in one fold. **Trade-off**:
  adopting this means fitting and predicting with 3 models instead of
  1 (~3x compute) for a real but small gain (+0.0026 Final Score) —
  flagged for the user before graduating into `src/`.
- **2026-08-23** — User confirmed adopting the 3-model ensemble.
  Graduated into `src/`: `config.py` gained `LIGHTGBM_PARAMS` and
  `CATBOOST_PARAMS` (mirroring `XGBOOST_PARAMS`'s pattern, rationale
  cited inline); `model.py` gained `build_lightgbm_baseline`,
  `build_catboost_baseline`, and `predict_ensemble` (equal-weight
  `predict_proba` averaging — 3 new unit tests on fake models: averaging
  is correct, thresholding at 0.5 is correct, single-model case reduces
  to that model's own probabilities); `evaluate.py` gained
  `cross_validate_grouped_ensemble`, reusing `predict_ensemble` (no
  duplicated averaging logic). `src/train.py` now fits and predicts
  with all three models by default. `python -m src.train` reproduces
  the notebook's numbers exactly: F1=0.789, AUC=0.793, Final
  Score=**0.791** — new default baseline. 17/17 tests passing.
- **2026-08-23** — First Zindi leaderboard submission (3-model ensemble,
  `outputs/submission.csv`). **Public score matches the local CV score
  (~0.791)**. This validates the project's central methodological
  choice: `GroupKFold` grouped by `location` (adopted after EDA found
  train/test share almost no locations) is a faithful proxy for
  real held-out performance, not an optimistic overestimate — every
  win/no-win decision made against this CV throughout the project (data
  handling, model choice, tuning, ensembling) was trustworthy evidence,
  not noise. No action needed; recorded as confirmation the workflow is
  sound.
- **2026-08-24** — Feature engineering with a specific climate-health
  mechanism (`notebooks/08_climate_health_mechanism_features.ipynb`),
  per the prior "Next for more score" item. Literature search (this
  dataset is Uganda mortality data; EDA found `age` dominates signal
  with target rate peaking under 5) surfaced Ronald et al., "Climate-driven
  malaria mortality among children in malaria-endemic areas of Uganda"
  (BMC Public Health, 2025): temperature 25.2-29.9 degC at a 5-11 week
  lag raises child malaria mortality specifically; rainfall >646mm at
  an 11-12 week lag raises all-age mortality but not child mortality.
  Added to `RESOURCES.md`. Tested 3 candidates against the XGBoost
  baseline (0.788), same `GroupKFold`-by-`location` harness, one axis
  at a time:

  | variant | F1 | AUC | Final Score | vs. baseline |
  |---|---|---|---|---|
  | XGBoost baseline | 0.7893 | 0.7863 | 0.7881 | — |
  | `young_child` (age<=5) | 0.7893 | 0.7863 | 0.7881 | +0.0000, no-op |
  | `young_child_x_tavg_30d` | 0.7823 | 0.7860 | 0.7838 | -0.0044, no win |
  | `high_rain_90d` (>646mm) | 0.7851 | 0.7846 | 0.7849 | -0.0032, no win |

  **All three failed the gate** — none adopted. `young_child` is an
  *exact* no-op (XGBoost already splits raw `age` at any threshold it
  wants, including 5); the interaction and threshold features actively
  regress both metric components, same failure mode as
  `temperature_range`/`is_rainy_day_current` in notebook 04. Combined
  with that earlier result, this establishes a general pattern for this
  model class: hand-engineered features built purely from columns
  already in the input never beat leaving XGBoost to find the split/
  interaction itself — a feature only has a chance to win when it
  encodes information not already present in the raw columns (e.g.
  `district` parsed from free-text `location`, which did win). Logged
  as three negative results; code stays in the notebook, not wired into
  `src/`. Current default remains the 3-model ensemble, Final Score
  0.791.
- **2026-08-24** — User asked to revisit the local ML books for
  techniques not yet tried. `RESOURCES.md` gained Hearty, *Advanced
  Machine Learning with Python*, Ch. 8 "Ensemble Methods" ("Using random
  forests", "Using stacking ensembles" — both untried so far). Tested in
  `notebooks/09_random_forest_and_stacking.ipynb`, same `GroupKFold`-
  by-`location` harness, baselines recomputed in this run:

  | experiment | F1 | AUC | Final Score | vs. its baseline |
  |---|---|---|---|---|
  | Random Forest standalone | 0.7909 | 0.7895 | 0.7904 | +0.0022 vs. XGBoost (0.7881), WIN |
  | 4-model ensemble (+RF, equal-weight) | 0.7889 | 0.7947 | 0.7912 | F1 -0.0004, no win vs. 3-model (0.7908) |
  | Stacked 3-model (trained LR meta-model) | 0.8047 | 0.7935 | 0.8002 | +0.0095 vs. equal-weight 3-model (0.7908), WIN |
  | Stacked 4-model (+RF) | 0.8043 | 0.7946 | 0.8004 | F1 -0.0004, no win vs. stacked 3-model |

  **Stacking wins clearly — the largest single win in the project.**
  Instead of averaging XGBoost/LightGBM/CatBoost probabilities equally
  (1/3 each), a `LogisticRegression` meta-model is trained on
  out-of-fold base-model predictions (inner `GroupKFold` on each outer
  fold's training locations, so the meta-model never sees a base
  model's own training predictions — proper nested CV, addressing the
  leakage concern that made `notebooks/07_ensemble.ipynb` choose
  equal-weight averaging originally). Per-fold meta-model coefficients
  are qualitatively sensible and stable: CatBoost gets the largest
  weight in every fold (1.8-2.7), XGBoost and LightGBM smaller and more
  variable (LightGBM even slightly negative in one fold) — consistent
  with CatBoost's narrow standalone edge on AUC back in notebook 03,
  now being explicitly exploited rather than diluted by equal weighting.
  Random Forest won standalone (a genuinely decorrelated bagging model
  beating the boosting-only baseline) but adds nothing once stacking is
  already extracting the boosting models' complementary signal — not
  adopted, stays in the notebook only. Graduated into `src/`:
  `model.py` gained `fit_stacking_ensemble` (nested-CV meta-model
  training) and `predict_stacked` (2 new unit tests, mirroring
  `predict_ensemble`'s pattern); `evaluate.py` gained
  `cross_validate_grouped_stacked`; `train.py` now fits/predicts with
  the stacking ensemble instead of `predict_ensemble`; `config.py`
  gained `STACKING_INNER_SPLITS = 4`, and its `predict_ensemble` comment
  is marked superseded (kept for reference/reuse, no longer the
  default). `python -m src.train` reproduces the notebook's numbers
  exactly: F1=0.8047, AUC=0.7935, Final Score=**0.8002** — new default
  baseline. 19/19 tests passing.
- **2026-08-24** — Second Zindi leaderboard submission (stacking
  pipeline, `outputs/submission.csv`). Public score **0.7934**
  (F1=0.8029, AUC=0.7791 — 0.60*F1 + 0.40*AUC = 0.7934 exactly, formula
  reconfirmed against the leaderboard's own numbers). Local CV was
  Final=0.8002 (F1=0.8047, AUC=0.7935): public trails by -0.0068 Final,
  driven mostly by AUC (-0.0144) rather than F1 (-0.0018). The first
  submission (equal-weight ensemble) matched local CV almost exactly
  (~0.791 both); this is the first time public and local have diverged
  by more than fold-to-fold noise on one component. Within the
  0.02-0.03 fold-to-fold spread documented since the earliest CV runs,
  so not treated as a sign `GroupKFold`-by-`location` stopped being a
  valid proxy — but noted as the first real crack in an otherwise
  perfect track record, worth re-checking if a future AUC-focused
  change (e.g. more hyperparameter tuning) looks good locally but the
  gap doesn't close on a third submission.
- **2026-08-24** — User asked whether anything else from the local
  books was untried. Identified classification-threshold tuning (Géron
  Ch. 3, precision/recall tradeoff — already cited for the F1/AUC metric
  pair itself, but never applied): every prediction function
  (`predict`, `predict_ensemble`, `predict_stacked`) had hardcoded
  `proba >= 0.5`, despite F1 (60% of the metric) being
  threshold-dependent on a 65/35 imbalanced target, while AUC is not.
  Validated in `notebooks/10_threshold_tuning.ipynb`: reused notebook
  09's nested-CV stacking structure so the threshold is always selected
  from out-of-fold training predictions, never from the fold it then
  scores (test-set threshold tuning would be invalid).

  | variant | F1 | AUC | Final Score | vs. baseline |
  |---|---|---|---|---|
  | Fixed 0.5 threshold (prior default) | 0.8047 | 0.7935 | 0.8002 | — |
  | Per-fold tuned threshold (nested-CV OOF selection) | 0.8088 | 0.7935 | 0.8027 | +0.0024, WIN |

  AUC is unchanged to 4 decimal places (a ranking metric, threshold-
  independent by construction) — the entire gain is F1. Selected
  thresholds cluster consistently below 0.5 across every fold
  (0.350–0.430, mean 0.399), matching the class imbalance direction.
  **Adopted.** Graduated into `src/`: `model.py::fit_stacking_ensemble`
  now also selects a threshold via the new `select_optimal_threshold`
  (sweeps candidates, maximizes F1 on its own out-of-fold predictions)
  and returns `(base_models, meta_model, threshold)`; `predict_stacked`
  gained a `threshold` parameter (default 0.5, preserved for
  backward-compat/tests); `train.py` and
  `evaluate.py::cross_validate_grouped_stacked` now pass it explicitly.
  4 new unit tests. `python -m src.train` reproduces the notebook's
  numbers exactly: F1=0.8088, AUC=0.7935, Final Score=**0.8027** — new
  default baseline (production threshold, fit on the full training set:
  **0.360**). 22/22 tests passing.
- **2026-08-24** — Third Zindi leaderboard submission (threshold-tuned
  stacking pipeline, `outputs/submission.csv`). Public score **0.8061**
  (F1=0.8240, AUC=0.7791). AUC is bit-for-bit identical to the second
  submission's 0.779132 — correctly confirms the threshold has zero
  effect on the ranking/probability output, and that the AUC gap vs.
  local CV (0.7935) traces entirely to notebook 09's stacking ensemble,
  not to threshold tuning. F1 gained more publicly (+0.0211, 0.8029 to
  0.8240) than the local nested-CV estimate predicted (+0.0040) — a
  favorable surprise: the single production threshold (0.360, averaged
  over 5 local folds) happened to suit the real test distribution better
  than the local per-fold average suggested. Direction of every
  local-CV decision has now matched the leaderboard on all 3
  submissions; magnitude has varied more on this one. See Next steps
  for full detail.
- **2026-08-24** — Tuned the stacking meta-model's own regularization
  (`notebooks/11_meta_model_regularization.ipynb`), motivated by
  unstable per-fold meta-model coefficients observed in notebook 09
  (e.g. XGBoost's weight ranged -0.195 to 1.144 across folds). Small
  grid over `LogisticRegression`'s `C` (single scalar, per
  `structuring-ml-projects` step 8 doesn't need random search), `C`
  selected per outer fold via a further grouped inner CV over that
  fold's out-of-fold meta-features -- never the outer validation fold.
  Threshold tuning (notebook 10) applied identically in both arms to
  isolate `C`'s effect alone.

  | variant | F1 | AUC | Final Score | vs. baseline |
  |---|---|---|---|---|
  | Default C=1.0 (current default) | 0.8088 | 0.7935 | 0.8027 | — |
  | Tuned C (per-fold grouped inner CV) | 0.8095 | 0.7922 | 0.8026 | F1 +0.0008, AUC -0.0013, no win |

  **No win** — AUC regresses by a hair, fails the gate despite F1
  ticking up slightly. The selected `C` was also unstable across folds
  (4 of 5 picked the strongest tested regularization, `C=0.01`; fold 0
  picked the untuned default, `C=1.0`) — with only ~25-31 training
  locations per outer fold further split for the `C` search, there
  isn't enough independent signal to trust the selection, the same
  "hyperparameter search can't reliably beat sensible defaults at this
  sample size" conclusion notebooks 05/06 reached for XGBoost, now
  holding for the meta-model too. Logged as a negative result; not
  adopted. Current default pipeline unchanged: stacking + tuned
  threshold, Final Score 0.8027.
- **2026-08-24** — User reported a leaderboard check: position 144,
  top public score AUC=0.8821/F1=0.8531 -> Final **0.8647**, vs. this
  project's 0.8061. That gap (~0.06, achievable with the same
  competition-provided data per `docs/competition_rules.txt`) corrected
  the earlier "near ceiling" conclusion. Re-examined the project's own
  history for a methodological gap and found one: dropping
  `latitude`/`longitude` (`notebooks/02_location_handling_validation.ipynb`)
  was validated with **logistic regression held constant**, before
  XGBoost/LightGBM/CatBoost + stacking were adopted, and never
  re-tested against them. Re-ran the same 4 location variants from
  notebook 02 against the current pipeline
  (`notebooks/12_location_handling_revalidation.ipynb`):

  | variant | F1 | AUC | Final Score | vs. baseline |
  |---|---|---|---|---|
  | A_no_geo (prior default) | 0.8088 | 0.7935 | 0.8027 | — |
  | B_keep_latlong | 0.8084 | 0.7929 | 0.8022 | no win (confirms notebook 02's finding still holds for trees) |
  | C_district_categorical | 0.8091 | 0.7945 | 0.8033 | +0.0006, WIN |
  | **D_district_plus_latlong** | **0.8103** | **0.7946** | **0.8040** | **+0.0013, WIN (best)** |

  Raw lat/long alone (B) still loses for trees, same as for LR. But the
  *combination* result reverses: notebook 02 found `district + lat/long`
  canceled out district's gain for LR; here it's the best variant,
  beating district alone. Plausible mechanism: trees can use `district`
  as the primary (better-behaved) geography signal while still mining
  non-extrapolated local structure from lat/long via additional splits
  — something one global linear coefficient can't do. **Adopted: D**
  (small, +0.0013 Final Score — doesn't explain the leaderboard gap on
  its own, but real and methodologically motivated, not blind search).

  **Bug found and fixed while wiring this into `src/`**: running
  `python -m src.train` end-to-end (not just the CV, which never
  exercises the train/test boundary) raised
  `XGBoostError: Found a category not in the training set: Kalangala`.
  Root cause: `cast_categorical_dtype` inferred `train`'s and `test`'s
  categories independently; `district` has 4 test-only and 4
  train-only values (only `Iganga`/`Bugweri` overlap, per notebook 02),
  unlike `zone`/`gender` which happen to fully overlap — so this bug was
  latent until `district` was adopted. Fixed by adding a `reference`
  parameter: `test`'s categories are forced to match `train`'s exactly,
  with unseen values mapped to a sentinel. First attempt mapped them to
  `NaN` (fixed XGBoost) but broke CatBoost
  (`CatBoostError: ... NaN values should be converted to string`);
  final fix uses a literal `"UNKNOWN"` string category, always present
  (even with 0 occurrences) in every cast dataframe so XGBoost's
  training-time DMatrix already recognizes it. 4 new unit tests for
  `cast_categorical_dtype`'s `reference` parameter (unseen values map to
  `UNKNOWN`, known values pass through unchanged, `UNKNOWN` is always a
  valid category even when unused, `reference`'s own categories are
  preserved exactly). `python -m src.train` now runs clean end-to-end,
  reproducing notebook 12's numbers exactly: F1=0.8103, AUC=0.7946,
  Final Score=**0.8040** — new default baseline, production threshold
  0.380. 28/28 tests passing.
- **2026-08-24** — Tested the two follow-up ideas the location-handling
  revalidation raised (`notebooks/13_age_zone_and_district_deviation_features.ipynb`):
  `age_x_zone` (re-checking the early-deprioritized age×zone
  interaction, never actually tested), and `elevation`/`slope`/
  `ndvi_30d` expressed as deviation from their own `district`'s mean (a
  group-level statistic, not a simple interaction — a tree can't
  reconstruct a district average from a few splits, so this doesn't
  fall under the "trees already have this" pattern that sank most
  earlier candidates). District means computed per outer fold from that
  fold's training split only (leakage-safe).

  | variant | F1 | AUC | Final Score | vs. baseline |
  |---|---|---|---|---|
  | Baseline (current default) | 0.8103 | 0.7946 | 0.8040 | — |
  | age_x_zone | 0.8094 | 0.7947 | 0.8035 | F1 -0.0009, no win |
  | elevation_dev_district | 0.8093 | 0.7971 | 0.8044 | F1 -0.0010, AUC +0.0025, no win |
  | slope_dev_district | 0.8091 | 0.7948 | 0.8034 | F1 -0.0012, no win |
  | ndvi_30d_dev_district | 0.8061 | 0.7939 | 0.8012 | F1 -0.0042, AUC -0.0007, no win |

  **All four fail the gate.** `age_x_zone` regresses F1 with AUC flat —
  confirms the original deprioritization reasoning was right, just
  never previously verified with an actual number for this specific
  pair. `elevation_dev_district` is the interesting near-miss: AUC
  improves meaningfully (+0.0025, the largest single-feature AUC gain
  since notebook 12) and Final Score even ticks up (+0.0004), but F1
  regresses slightly (-0.0010) — fails the hard "no regression on any
  component" rule regardless of the good Final Score, same as
  `temperature_range` in notebook 04. `slope_dev_district` is close to
  a no-op (consistent with `elevation`/`slope`'s r=0.993 collinearity
  from the original EDA); `ndvi_30d_dev_district` is the clearest loss.
  **Not adopted; no changes to `src/`.** Current default pipeline
  unchanged: `district` + raw lat/long, Final Score 0.8040.
- **2026-08-24** — Fourth Zindi leaderboard submission (district +
  lat/long pipeline, `outputs/submission.csv`, after the
  `cast_categorical_dtype` bug fix). Public score **0.8065**
  (F1=0.8240, AUC=0.7801; 0.60*0.8240 + 0.40*0.7801 = 0.8065, formula
  confirmed exact again). **F1 is bit-for-bit identical to the third
  submission's 0.824034334**; AUC moved only +0.00098 (0.779132 to
  0.780112). Local CV predicted a real, if modest, gain (+0.0013 Final
  Score) from this change — essentially none of it is visible in this
  public score. Not treated as a red flag: the public leaderboard is
  only ~20-30% of the test set (per `docs/competition_rules.txt`), so a
  +0.0013 local gain measured over 5 full folds of ~3,146 rows can
  easily land within sampling noise on a ~200-300-row public slice,
  including landing on the *exact same* predicted-positive set (hence
  identical F1) while probabilities shift just enough to move AUC a
  hair. This is a real limit of what a small, genuinely-validated
  change can be expected to show on the public leaderboard specifically
  — the private leaderboard (the other 70-80% of test, revealed at
  challenge close) is a more reliable judge of small local-CV gains
  than any single public submission. No action taken.
- **2026-08-24** — **Threshold tuning retracted — competition rules
  violation.** While investigating the AUC gap to the leaderboard
  leader (user's suggestion: check for a comparable public solution),
  found this competition's discussion board referencing an
  "AI4EAC Health Challenge Info.pdf" (webinar slides, not tracked in
  this repo) with a stated 0.5-threshold instruction. User downloaded
  and confirmed the exact wording: *"Setting a probability threshold is
  strictly forbidden. Your binary target should be based on the default
  threshold of 0.5."* `docs/competition_rules.txt` alone hadn't made
  this unambiguous — its language ("do not set thresholds ... to
  improve your place on the leaderboard") reads as being about not
  rounding the `TargetRAUC` probability column, not the mandatory
  `TargetF1` binary column, and the mandatory two-column submission
  format seemed to require *some* threshold decision. The PDF settles
  it: 0.5, no exceptions.

  Threshold tuning (notebook 10, graduated 2026-08-24, submitted on the
  3rd and 4th leaderboard entries at thresholds 0.360/0.380) is
  therefore **retracted**, effective immediately:
  - `src/model.py::fit_stacking_ensemble` no longer calls
    `select_optimal_threshold`; reverted to returning
    `(fitted_base_models, fitted_meta_model)` (2-tuple, as before
    notebook 10).
  - `src/model.py::predict_stacked`'s `threshold` parameter stays at
    its default `0.5`; no caller passes anything else.
    `select_optimal_threshold` itself is kept in `src/model.py`,
    unused, as correct/tested code for a different project without this
    constraint (docstrings on both functions updated to explain why).
  - `src/evaluate.py::cross_validate_grouped_stacked` and
    `src/train.py` updated to match (no threshold argument anywhere).
  - Unit tests for `select_optimal_threshold` and `predict_stacked`'s
    `threshold` parameter are kept (the code is still correct, just
    unused) but the test file docstring now says why they're not
    exercising the default pipeline.
  - `notebooks/10_threshold_tuning.ipynb` marked RETRACTED at the top
    (not deleted — kept as an accurate historical record of a real,
    validated, but rules-prohibited win).

  **Corrected local CV number, fixed 0.5 threshold**: F1=0.8033,
  AUC=0.7946 (unchanged, since AUC never depended on the threshold),
  **Final Score=0.7998** — down from the invalid 0.8040/0.8027/0.8002
  figures logged between notebooks 10 and 13, all of which used the
  now-retracted tuned threshold. `python -m src.train` reproduces this
  exactly. 28/28 tests still passing (no test asserted a specific
  non-default threshold was reachable through the public pipeline
  API). `outputs/submission.csv` regenerated at the 0.5 threshold
  (positive rate back to ~70%, matching the ~65% training prior,
  vs. ~84% under the retracted low threshold).

  **The 3rd and 4th leaderboard submissions used a threshold this
  competition's rules forbid.** Those public scores (0.8061, 0.8065)
  are not achievable through a compliant pipeline and should not be
  treated as representative of this project's actual standing — the
  true current standing is whatever a 5th, 0.5-threshold submission
  scores. This project cannot retract an already-made Zindi submission;
  whether any disclosure or corrective action is warranted (e.g. not
  selecting either of those two submissions as 1 of the 2 the private
  leaderboard judges) is the user's call, not something decided here.
- **2026-08-24** — User asked to research comparable projects for ideas
  to close the AUC gap to the leaderboard leader (~0.10, vs. ~0.03 on
  F1 — a ranking/generalization problem specifically). This
  competition's own discussion board had no useful technical content.
  Reviewed NVIDIA's "Kaggle Grandmasters Playbook" (7 tabular-data
  techniques) and a public winning Zindi solution (Busara Mental Health
  Challenge) — logged in `RESOURCES.md`'s new "Comparable projects"
  section (previously empty). The Busara repo was less rigorous than
  this project's own pipeline (no CV, hand-tuned threshold — exactly
  what this project's rules forbid) and had nothing to adopt. The
  Playbook surfaced pseudo-labeling as the most promising untried
  lever, motivating a fresh look at Hearty Ch. 5 "Semi-Supervised
  Learning" (self-training), tested in
  `notebooks/14_pseudo_labeling.ipynb`: fit the ensemble on a fold's
  training locations, pseudo-label confident predictions on the
  held-out fold's *features* (simulating the real unseen-test-locations
  scenario inside the existing `GroupKFold` harness), refit on the
  augmented set, score on the held-out fold's true labels.

  | variant | F1 | AUC | Final Score | vs. baseline | pseudo-labeled/fold |
  |---|---|---|---|---|---|
  | Baseline (current default) | 0.8033 | 0.7946 | 0.7998 | — | — |
  | Self-training, t=0.9 | 0.8018 | 0.7946 | 0.7989 | F1 -0.0015, no win | 0-7 (~0.5%) |
  | Self-training, t=0.75 | 0.8041 | 0.7818 | 0.7952 | F1 +0.0008, AUC -0.0127, no win | ~310-340 (~51%) |

  **No win at either threshold, and instructively so.** `t=0.9` barely
  pseudo-labeled anything — the model is markedly *less* confident on
  held-out (spatially shifted) locations than in-distribution, so a
  strict confidence bar starves the technique of material right where
  it's most needed. `t=0.75` had real volume but hurt AUC more than any
  other single experiment in this project (-0.0127): pseudo-labels at
  that confidence level are wrong often enough to inject real noise,
  and that noise specifically corrupts probability ranking, not just
  hard classification. **Root-cause takeaway**: this project's actual
  problem is the model being *insufficiently* confident on unseen
  locations — the opposite of what self-training needs to bootstrap
  from, so it was a poor mechanistic fit here regardless of tuning.
  Not adopted; no changes to `src/`. Current default unchanged
  (Final Score 0.7998).
- **2026-08-24** — Tested the two remaining ideas from the Kaggle
  Grandmasters Playbook review
  (`notebooks/15_hillclimb_and_seed_ensembling.ipynb`), against the
  current default (fixed 0.5 threshold, `district` + raw lat/long,
  Final Score 0.7998 recomputed this run):

  | variant | F1 | AUC | Final Score | vs. baseline |
  |---|---|---|---|---|
  | Baseline (trained meta-model) | 0.8033 | 0.7946 | 0.7998 | — |
  | Hill-climbing ensemble weights | 0.7905 | 0.7938 | 0.7919 | F1 -0.0128, AUC -0.0007, no win |
  | **Seed ensemble (5 seeds)** | **0.8062** | **0.7960** | **0.8021** | **+0.0023, WIN (both components)** |

  **Hill-climbing loses clearly**: per-fold weights were unstable and
  often extreme (XGBoost dropped to 0 weight in 4 of 5 folds; CatBoost
  got 100% weight in one fold) — a classic small-sample overfit, same
  lesson as notebook 11's meta-model `C` tuning: not enough signal at
  ~25-31 training locations per fold for an aggressive discrete search
  to beat the trained `LogisticRegression` meta-model's smoother,
  regularized combination. **Seed ensembling wins, and on both
  components** — refitting the full stacking pipeline across 5 seeds
  (varying only the base models' `random_state`; the meta-model stays
  at `RANDOM_STATE`) and averaging probabilities reduces variance
  consistent with the ~0.02-0.03 fold-to-fold spread seen throughout
  this project. This is the first technique since the district/lat-long
  fix to move AUC in the right direction, not just F1 — directly
  relevant to the AUC gap this whole research round was launched to
  investigate. **Adopted.** Graduated into `src/`:
  `build_xgboost_baseline`/`build_lightgbm_baseline`/
  `build_catboost_baseline` gained an optional `random_state` override
  (defaults preserve prior behavior exactly, no regression risk to
  existing callers); `model.py` gained `fit_seed_ensemble` (fits the
  stacking pipeline once per seed) and `predict_seed_ensemble`
  (averages `predict_stacked` across seeds); `evaluate.py` gained
  `cross_validate_grouped_seed_ensemble`; `config.py` gained
  `SEED_ENSEMBLE_SEEDS = [42, 1, 2, 3, 4]`; `train.py` rewired to use
  the seed ensemble as the default. 3 new unit tests for
  `predict_seed_ensemble`, mirroring `predict_ensemble`/
  `predict_stacked`'s pattern. `python -m src.train` reproduces the
  notebook's numbers closely: F1=0.8062, AUC=0.7960, Final
  Score=**0.8021** — new default baseline (took ~45 minutes to run,
  5x the single-seed pipeline's cost, all 3 base model families fit 5
  times per fold). 31/31 tests passing.
- **2026-08-24** — Fifth Zindi leaderboard submission (seed-ensemble
  pipeline, fixed 0.5 threshold, `outputs/submission.csv`) — the first
  submission since the threshold-tuning retraction, and it also carries
  seed ensembling, so it fulfills both pending submission checklist
  items at once. Public score **0.8002** (F1=0.8113, AUC=0.7835;
  0.60*0.8113 + 0.40*0.7835 = 0.8002, formula confirmed exact).

  Submissions 3 and 4 aren't a fair comparison point (retracted
  non-compliant threshold), so the correct baseline is **submission 2**
  — the last one that also used the fixed 0.5 threshold (single-seed
  stacking, no `district`/lat/long):

  | | F1 | AUC | Final Score |
  |---|---|---|---|
  | Submission 2 (0.5 threshold, single-seed stacking) | 0.8029 | 0.7791 | 0.7934 |
  | Submission 5 (0.5 threshold, district+lat/long, seed ensemble) | 0.8113 | 0.7835 | 0.8002 |
  | **Delta** | **+0.0084** | **+0.0044** | **+0.0068** |

  **Both components improved publicly, cleanly**, under a fair
  apples-to-apples comparison — the accumulated work since submission 2
  (the district/lat-long fix, notebook 12; seed ensembling, notebook
  15) is real on the leaderboard, not just locally. Notably, **AUC
  moved in the right direction this time** (+0.0044 public vs. +0.0025
  local for the combined change) — the first submission where a public
  AUC gain was actually observed, after the second/third/fourth
  submissions either showed a persistent AUC gap or (for AUC-neutral
  threshold tuning) no AUC movement by design. Still a small fraction
  of the ~0.10 gap to the leaderboard leader, but a genuine step in the
  right direction on the metric component that mattered most.
- **2026-08-25** — Systematic attack on the AUC gap: covariate shift
  correction (`notebooks/16_covariate_shift_correction.ipynb`). Train
  and held-out-fold locations are confirmed distinguishable by a
  domain classifier (AUC 0.69-0.91 across folds) -- real, detectable
  covariate shift, exactly as the project's `GroupKFold`-by-`location`
  choice always assumed. Three importance-weighting variants (D2L Ch.
  4.7.3 WERM, `sample_weight` refitting the stacking ensemble) **all
  failed the gate** against the single-seed pilot baseline (F1=0.8033,
  AUC=0.7946, Final=0.7998): unnormalized weights (F1 +0.0058, AUC
  -0.0089), weights renormalized to mean 1 (F1 +0.0018, AUC -0.0108,
  worse), weights from a domain classifier restricted to geo/climate
  features only (F1 +0.0018, AUC -0.0104, no better -- age/zone/gender
  barely drove domain separability to begin with). Root cause: with
  only ~25-31 training locations per fold, any decision derived from
  the domain classifier is too noisy to trust, regardless of which
  features drive it. Full detail and citations in `RESOURCES.md`.
- **2026-08-25** — Same investigation, adversarial-validation feature
  selection (drop, don't reweight): iteratively remove the
  domain-classifier's top-importance feature per outer fold (LightGBM,
  capped at 5 drops or domain AUC<0.55). **Catastrophic**: F1 -0.0049,
  AUC -0.1369 -- the project's single worst experiment. Diagnostic
  showed exactly why: `latitude`/`longitude` were correctly dropped
  every fold (domain AUC 0.98-1.0, a near-exact location fingerprint),
  but the same greedy procedure also dropped `age` -- the single most
  predictive feature in the project (single-feature AUC 0.734, EDA) --
  in 3 of 5 folds; those exact 3 folds collapsed to AUC ~0.55-0.58
  while the 2 folds keeping `age` stayed near baseline (~0.79-0.81), a
  clean causal confirmation. Not adopted.
- **2026-08-25** — Same investigation, targeted regularization via
  XGBoost/LightGBM `interaction_constraints`: block `age`/`zone`/`gender`
  from interacting with geo/climate features within a single tree path
  (CatBoost has no equivalent, left unconstrained), attacking the same
  diagnosis without any per-fold domain classifier. Closest near-miss
  of the day: F1 +0.0023, AUC -0.0024, Final Score **+0.0004** (first
  positive Final Score of the whole investigation) -- still fails the
  hard no-regression gate. A refinement letting `district` interact
  with both the demographic and geo/climate groups (hypothesis:
  district-level malaria endemicity might legitimately interact with
  age) was slightly worse (F1 +0.0003, AUC -0.0029). Not adopted.
- **2026-08-25** — Same investigation, spatial smoothing (IDW,
  Tobler's First Law of Geography): a cheap standalone diagnostic (no
  model fitting -- blend the IDW-weighted empirical target rate of
  nearby training locations, Haversine distance) showed ~zero
  standalone ranking power (fold AUCs 0.45-0.52) -- killed before the
  expensive full model blend was built. Likely cause: raw
  location-level target rate is confounded by each location's age
  composition, swamping any true geographic signal. Not adopted.
- **2026-08-25** — Same investigation, focal loss (Lin et al., ICCV
  2017): identified via a research pass specifically looking for a
  technique mechanistically distinct from the 4 same-day failures
  above (none of which touch the training objective itself, and all of
  which either depend on noisy small-sample location estimation or
  risk damaging `age`'s signal). Focal loss reshapes the *training
  loss* by prediction confidence, not rows/features/locations --
  directly targets the model's under-confidence on unseen locations
  found in notebook 14. Implemented as a custom XGBoost/LightGBM
  training objective: gradient derived by hand and verified against a
  numerical finite-difference check (max error 4.11e-10); Hessian
  obtained by finite-differencing the *verified* gradient rather than
  hand-deriving the harder second derivative, floored positive (focal
  loss is non-convex in places -- ~29% of a random test grid had
  non-positive numerical Hessian). `alpha` (class-balance term) set
  from this dataset's actual class balance (~0.35, `neg/(neg+pos)`),
  not the paper's own default of 0.25 -- that default was tuned for
  detection's much more extreme imbalance and would upweight the wrong
  class here, since class 1 is the *majority* (65%) in this dataset,
  unlike the paper's rare-foreground setting. A smoke test caught a
  real, known pitfall before it could bite silently: LightGBM's
  sklearn wrapper explicitly warns and returns *raw scores* (not
  probabilities) from `predict_proba` once a custom objective is set
  (XGBoost happened to still match manually-computed
  `sigmoid(raw_margin)` exactly, but both are extracted manually for
  consistency rather than trusting a framework behavior already known
  to differ between the two libraries).

  A small `gamma` grid {0, 0.5, 1, 2, 3, 4, 5} against the single-seed
  pilot baseline found a **non-monotonic peak at `gamma=3.0`** (F1
  +0.0023, AUC +0.0011, Final +0.0018) -- `gamma=0` (plain
  alpha-weighted cross-entropy, no confidence reshaping) actually
  regressed slightly (Final -0.0005), confirming the gain comes from
  focal loss's mechanism specifically, not just the `alpha` class-balance
  term alone; `gamma=2.0` (the paper's own default) also cleared the
  gate but by less (Final +0.0005); `gamma=4.0`/`5.0` fell back off the
  peak. **Re-validated at full production scale** (5-seed ensemble,
  baseline recomputed this run: F1=0.8062, AUC=0.7960, Final=0.8021,
  matching the previously-recorded number almost exactly) --
  `gamma=3.0` **wins decisively, the largest AUC win of the entire
  investigation**: F1=0.8109 (+0.0047), AUC=0.7972 (**+0.0012**),
  Final Score=**0.8054** (+0.0033). The only one of 9 AUC-gap
  techniques tried this session to clear the gate at both pilot and
  production scale. **Adopted.** Graduated into `src/`:
  `config.py` gained `FOCAL_GAMMA = 3.0`; `model.py` gained
  `focal_loss_grad_analytical`, `focal_loss_hess_numerical`,
  `compute_focal_alpha`, `make_focal_objective`, `build_xgboost_focal`,
  `build_lightgbm_focal`, `xgb_focal_proba`, `lgbm_focal_proba`, and
  four `_with_proba_fns` counterparts to `fit_stacking_ensemble`/
  `predict_stacked`/`fit_seed_ensemble`/`predict_seed_ensemble` (a
  model fit with a custom objective can't rely on `predict_proba`, so
  these accept a per-model probability-extractor callable instead --
  kept as separate, generically-named functions rather than modifying
  the existing tested ones, since only 2 of 3 base models need it);
  `evaluate.py` gained `cross_validate_grouped_seed_ensemble_with_proba_fns`;
  `train.py` rewired to build focal-loss XGBoost/LightGBM (CatBoost
  unchanged) as the default. 6 new unit tests, including a permanent
  finite-difference regression test for the gradient formula (37/37
  passing). `python -m src.train` reproduces the notebook's numbers
  exactly: F1=0.8109, AUC=0.7972, Final Score=**0.8054** — new default
  baseline.
- **2026-08-25** — Amended the `structuring-ml-projects` skill's
  "recompute the baseline in the same run" rule (used by this and
  future projects): recomputing an expensive baseline (e.g. the ~45min
  5-seed ensemble) a second time in the same session when nothing
  upstream changed was flagged as wasted effort for a project at this
  scale. New rule: recompute when cheap, when anything upstream may
  have changed, or for a final graduation decision; a same-session,
  nothing-changed number may be reused instead, noted as reused (not
  recomputed) in the log.
- **2026-08-25** — Seventh Zindi leaderboard submission (focal-loss
  pipeline, `outputs/submission.csv`). Public score **0.800433**
  (F1=0.812207, AUC=0.782773; 0.60*0.812207 + 0.40*0.782773 = 0.800433,
  formula confirmed exact again). Compared fairly against submission
  5/6 (last also-focal-free, 0.5-threshold seed ensemble): public F1
  0.8113→0.8122 (+0.0009), AUC 0.7835→0.7828 (**-0.0007**), Final
  0.8002→0.8004 (+0.0002) — essentially flat publicly, in sharp
  contrast to the clear, double-validated local win (+0.0047 F1,
  +0.0012 AUC, +0.0033 Final). AUC specifically moved a hair in the
  *wrong* direction on the public slice, despite being the one
  technique all session that improved AUC robustly and repeatedly
  locally. Consistent with this project's established pattern (the
  public leaderboard is only ~20-30% of the test set, per
  `docs/competition_rules.txt` — submission 4's local +0.0013 gain
  similarly didn't register publicly) rather than evidence the local
  win is spurious: this local gain is itself smaller than the
  documented ~0.02-0.03 fold-to-fold noise band, so landing within
  public-sample noise on a ~200-300-row slice is unsurprising. The
  private leaderboard (revealed at challenge close) remains the more
  reliable judge of a small, genuinely-validated local-CV gain than any
  single public submission. No action taken.
- **2026-08-28** — **External data ruling reversed.** The 2026-08-24
  call ruling out external data (`docs/competition_rules.txt`: *"You
  may use only the datasets provided for this challenge"*) was based
  on Zindi's generic Rules-tab boilerplate. The user found the
  challenge's own Description/Data tab says the opposite: *"Participants
  are encouraged to use publicly available climate datasets to enrich
  the training data. Permitted sources include temperature reanalysis
  products such as ERA5, rainfall datasets such as CHIRPS, and
  satellite-derived environmental indicators such as NDVI or land
  surface temperature... All external datasets used must be publicly
  accessible... share links to any external data sources on the
  competition forum."* A forum thread confirms this wasn't just stale
  copy: another participant flagged the exact Rules-vs-Data
  contradiction, and Zindi staff (`meganomaly`) replied *"I have edited
  the rules so it's clearer"* — i.e. the platform itself resolved the
  conflict in favor of the Data tab's wording. A second forum thread
  shows another participant's disclosed external sources (per the
  "share on forum" transparency requirement): APHRC IMHDSS Climate &
  Health (Hugging Face, CC-BY 4.0), Malaria Atlas Project PfPR 2-10
  rasters (CC-BY 4.0), WHO GHO Uganda malaria estimates (CC BY-NC-SA
  3.0 IGO), CHIRPS v2.0 Africa monthly rainfall (CC-BY 4.0), WorldPop
  Uganda 2020 1km (CC-BY 4.0), OSM Uganda health amenities via Overpass
  API (ODbL 1.0), Natural Earth lakes (public domain). **Net effect**:
  external public climate/health datasets are permitted after all,
  reopening the health-facility-distance / malaria-incidence join idea
  shelved on 2026-08-24 (see that Progress entry and the "still ruled
  out" note in Next steps below, both superseded by this entry) — not
  yet designed or attempted; needs its own brainstorm/EDA pass and a
  RESOURCES.md citation per source before any feature is built, same
  as every other technique in this project. `docs/competition_rules.txt`
  itself is Zindi's generic template and still contains the outdated
  line; not edited here since it's a literal saved copy of that tab,
  but must not be read as still governing this project's data
  decisions.
- **2026-08-28** — **External data scope narrowed again; APHRC/HDSS
  dataset ruled out.** While evaluating candidate sources, the
  APHRC Climate_and_Health dataset on Hugging Face
  (https://huggingface.co/datasets/APHRC/Climate_and_Health) turned out
  to be individual-record-level data from the same Iganga-Mayuge HDSS
  site and 2007-2022 period as this competition (schema confirmed via
  the HF datasets-server API: `gender`, `birthdate`, `deathdate`, `age`,
  `ICD10causeofdeaths`, `ICD10codes`, `GeneralCoD`
  [communicable/non-communicable], `causeofdeath`, plus climate columns
  matching `Train.csv`'s granularity almost exactly). `GeneralCoD`/
  `causeofdeath` are almost certainly the basis `is_climate_sensitive`
  was derived from. Stopped mid-investigation (was about to check row
  overlap against `Test.csv` via exact-match on deathdate/age/gender/
  climate values; did not complete it, since doing so would itself be
  executing the exact leak vector below) once a third forum thread
  surfaced: a participant asked Zindi directly whether public
  non-climate (health/demographic/surveillance) datasets are permitted
  at all, and whether joining one at the individual-record level to look
  up test-row labels is a "data leak" under the rules -- unanswered by
  Zindi as of this writing. That thread also reports the corrected Rules
  tab text verbatim: *"the datasets provided for this challenge as well
  as publicly available **climate** datasets"* -- scoped to climate
  data specifically, not the broader "any public dataset" reading. Net
  effect: **APHRC/HDSS-style individual-record datasets are ruled out
  entirely**, independent of the 2026-08-28 external-data reversal above
  -- this is a distinct, unresolved rules question, not covered by
  Zindi's climate-data clarification, and the disqualification risk
  ("data leaks... practices that compromise the inherent value of your
  solution", `docs/competition_rules.txt`) is real regardless of forum
  precedent (one participant disclosing use of it does not mean it's
  safe). The MAP subnational/national malaria-rate data
  (region/country x year aggregates, no individual records, no
  cause-of-death) is unaffected by this concern and remains in progress
  -- see the next Progress entry.
- **2026-08-29** — **External data, paso 1: MAP/WHO GHO/OSM Overpass/CHIRPS
  screened, none clearly worth pursuing.** Per user decision, evaluated 4
  of the 6 disclosed candidate sources without adding new geospatial
  dependencies (`geopandas`/`shapely`/`rasterio` deferred to a possible
  round 2): `notebooks/17_external_data_eda.ipynb`. Built a manual
  district-to-region lookup (`DISTRICT_TO_REGION`, verified against
  Wikipedia's UBOS-sourced "Districts of Uganda" table) since train/test
  only carry `district`, not the region MAP/WHO GHO data is keyed on.
  Single-feature AUC screen (same convention as notebook 01): MAP mortality/
  incidence/prevalence rate 0.589/0.572/0.551, WHO GHO incidence/mortality/
  ITN-coverage 0.611/0.608/0.510, OSM Overpass distance-to-nearest-health-
  facility 0.500 (pure noise). **Critical caveat found the same session**:
  raw `year` alone (never tried as a feature before) scores AUC 0.608 --
  practically identical to WHO GHO's and MAP's numbers -- meaning these
  externally-sourced malaria indicators most likely aren't adding genuine
  malaria-risk signal beyond what the record's own calendar year already
  encodes, not evidence of a real regional/temporal malaria-risk effect.
  CHIRPS closed without downloading anything: the competition's own
  `downloaded_climate_features_data_dictionary.csv` already cites "CHIRPS
  Daily" as the source of 5 existing rain features -- redundancy confirmed
  by documentation. **Net result**: none of the 4 sources show a signal
  that clearly beats a simpler explanation (temporal trend or no signal at
  all); none validated with `GroupKFold` or graduated to `src/`. Open
  question for the user: whether to close the external-data avenue here,
  test `year` itself as a feature first (the actually-untested idea this
  session surfaced), or still attempt WorldPop/Natural Earth lakes (round
  2, needs new geospatial libraries) despite this round's weak results.
- **2026-12-01** — **Project closed.** The competition closed on
  2026-10-18. No experiment was run after 2026-08-29. The external-data
  avenue is closed as screened above; raw `year` as a feature, WorldPop
  and Natural Earth lakes were never validated. The final compliant
  pipeline is the focal-loss seed ensemble (local CV 0.8054, public score
  0.800433). `04_external_data_eda.ipynb` was renumbered to
  `17_external_data_eda.ipynb` (two notebooks shared the `04` prefix).

## Next steps (as left at close)

- [x] Full EDA notebook (`notebooks/01_eda_signal_ranking.ipynb`) —
      done 2026-08-23, findings above.
- [x] Try gradient-boosted tree baselines (LightGBM / XGBoost /
      CatBoost) — done 2026-08-23, all three win clearly and robustly
      (see Progress log). User confirmed XGBoost; graduated into
      `src/model.py::build_xgboost_baseline`, new default baseline
      (Final Score 0.788, up from 0.754).
- [x] Age×climate interaction features — deprioritized, not pursued:
      the gradient-boosted models already capture them automatically
      (largest per-fold gain in `notebooks/03_gradient_boosting_baselines.ipynb`
      was in the fold where the linear model struggled most). Would
      only matter if reverting to a linear model (e.g. for
      interpretability) — not planned.
- [x] Validate the starter notebook's extra engineered features
      (`temperature_range`, `is_rainy_day_current`) — done 2026-08-23,
      both failed the gate (see Progress log), logged as negative
      results, not wired in.
- [x] `location`/`latitude`/`longitude` handling — resolved 2026-08-23.
      User confirmed adopting variant B (drop `latitude`/`longitude`
      entirely; `location` was already excluded as the CV group). Now
      the default in `src/train.py` via `config.DROPPED_FEATURES`. New
      baseline: Final Score 0.754 (up from 0.735).
- [x] Drop `hot_days_30d` — done 2026-08-23, confirmed an exact no-op,
      now in `config.DROPPED_FEATURES`.
- [ ] (not pursued, project closed) For the linear baseline specifically, consider dropping one of
      `elevation`/`slope` (r = 0.993) to reduce multicollinearity; not
      needed for tree-based models, so low priority now that XGBoost is
      the default — only relevant if `build_logistic_regression_baseline`
      is revisited.
- [x] Investigate class balance handling beyond `class_weight="balanced"`
      — done: XGBoost uses `scale_pos_weight` (neg/pos ratio, see
      `src/train.py`), the tree-model equivalent.
- [x] Hyperparameter tuning for XGBoost via random search — done
      2026-08-23, two rounds (`notebooks/05_hyperparameter_tuning.ipynb`,
      40 trials; `notebooks/06_hyperparameter_tuning_round2.ipynb`, 50
      trials narrowed to the signal round 1 found). Neither round found
      a robust win — remaining gains are smaller than CV fold-to-fold
      noise. **Stopped**: `config.XGBOOST_PARAMS` stays untuned. Not
      worth a third round on this same model/feature set.
- [x] Ensemble XGBoost + LightGBM + CatBoost — done 2026-08-23, user
      confirmed adopting the 3-model equal-weight average despite ~3x
      compute cost; graduated into `src/model.py::predict_ensemble` +
      `src/evaluate.py::cross_validate_grouped_ensemble`. New default
      baseline: Final Score 0.791 (up from 0.788).
- [x] First leaderboard submission — done 2026-08-23, public score
      matches local CV (~0.791). Confirms `GroupKFold`-by-`location` is
      a trustworthy proxy; every prior win/no-win decision in this
      project stands validated.
- [x] **Feature engineering with a specific new hypothesis** — done
      2026-08-24 (`notebooks/08_climate_health_mechanism_features.ipynb`):
      malaria-mortality-in-Uganda-children paper (Ronald et al. 2025)
      motivated `young_child`, `young_child_x_tavg_30d`, `high_rain_90d`.
      All three failed the gate (see Progress log) — established that
      for this model class, features built purely from existing columns
      don't beat letting XGBoost find the split/interaction itself.
      Default pipeline unchanged: 3-model ensemble, Final Score 0.791.
- [x] Revisit local ML books for untried techniques — done 2026-08-24
      (`notebooks/09_random_forest_and_stacking.ipynb`): Random Forest
      (won standalone, not adopted — redundant once stacking is used)
      and a trained stacking meta-model (won clearly, adopted). New
      default: `src/model.py::fit_stacking_ensemble` +
      `src/evaluate.py::cross_validate_grouped_stacked`, Final Score
      0.8002 (up from 0.791) — see Progress log for full detail.
- [x] Second leaderboard submission with the stacking pipeline — done
      2026-08-24. Public score **0.7934** (F1=0.8029, AUC=0.7791;
      0.60*0.8029 + 0.40*0.7791 = 0.7934, formula confirmed exact
      against the leaderboard's reported score). Local CV was
      F1=0.8047, AUC=0.7935, Final=0.8002. Public trails local by
      -0.0068 Final (-0.0018 F1, -0.0144 AUC) — a real but modest gap,
      the first time this project's public score hasn't landed almost
      exactly on the local CV number (the first submission matched to
      ~0.000). Still within the fold-to-fold spread documented
      throughout this project (individual folds have ranged over
      0.02-0.03 on Final Score, more on AUC alone), so not treated as
      evidence the CV strategy broke — but the AUC-specific gap is
      larger than the F1 gap, worth watching if a future change is
      AUC-heavy (e.g. more tuning) rather than assuming it's pure noise
      without another data point. No action taken; `GroupKFold`-by-
      `location` remains the trusted CV strategy.
- [x] ~~Classification threshold tuning~~ — done 2026-08-24
      (`notebooks/10_threshold_tuning.ipynb`), **retracted 2026-08-24**:
      a real win (F1 +0.0040) that turned out to be against this
      competition's explicit rules ("Setting a probability threshold is
      strictly forbidden"). No longer adopted — see the retraction
      Progress log entry for full detail. Default pipeline uses the
      fixed 0.5 threshold everywhere; corrected Final Score 0.7998.
- [x] Third leaderboard submission — done 2026-08-24. Public score
      **0.8061** (F1=0.8240, AUC=0.7791; 0.60*0.8240 + 0.40*0.7791 =
      0.8061, formula confirmed exact again). Two clean confirmations:
      (1) **AUC is bit-for-bit identical to the second submission**
      (0.779131652, both submissions) — exactly as predicted, since the
      decision threshold cannot affect a ranking metric; also confirms
      the graduated code change had zero unintended effect on the
      probability outputs, only on the label column. (2) The AUC gap
      vs. local CV (0.7935) is therefore entirely attributable to the
      stacking ensemble itself (notebook 09's change), not to threshold
      tuning — now observed unchanged across two submissions, though
      still only one underlying probability vector, so not independent
      evidence of anything beyond what the second submission already
      showed. **F1 gained far more publicly than locally**: public F1
      +0.0211 (0.8029 to 0.8240) vs. the +0.0040 the nested-CV estimate
      predicted — a good surprise, not a red flag, but a reminder that
      the single fixed production threshold (0.360, an average over 5
      local folds) can land closer to optimal for the actual test
      distribution than the local per-fold average suggested, in either
      direction. `GroupKFold`-by-`location` continues to correctly
      predict the *direction* of every change (win/no-win has matched
      3/3 submissions); the *magnitude* has varied more this time.
- [x] Meta-model regularization tuning — done 2026-08-24
      (`notebooks/11_meta_model_regularization.ipynb`): `C` search, no
      win (AUC -0.0013) and the selected `C` was unstable across folds.
      Not adopted; default pipeline unchanged, Final Score 0.8027.
- [x] Revalidate location handling against the current (tree/stacking)
      pipeline — done 2026-08-24
      (`notebooks/12_location_handling_revalidation.ipynb`): the
      lat/long-drop decision had only ever been tested against logistic
      regression. `district` (parsed location, kept alongside raw
      lat/long) wins for the current pipeline, reversing the LR-era
      "combining them cancels the gain" finding. Adopted — small
      (+0.0013 Final Score) but real. Uncovered and fixed a real bug in
      the process: `cast_categorical_dtype` let `train`/`test` infer
      independent category sets, which broke `python -m src.train` the
      moment a column (`district`) had non-overlapping train/test
      values. New default: Final Score 0.8040 (up from 0.8027). Full
      detail in Progress log.
      **Correction to an earlier version of this note**, twice over:
      (1) it previously claimed Final Score ~0.803 was near this
      project's ceiling — wrong, disproven by the user's leaderboard
      check (top public score 0.8647 vs. this project's 0.8061, using
      the same competition-provided data) that prompted this
      revalidation and found a real, previously-unquestioned
      methodological gap. (2) it also suggested an external data join
      (health-facility distance, historical malaria incidence by
      district) as a next lever — that is against
      `docs/competition_rules.txt` (*"You may use only the datasets
      provided for this challenge"*), a disqualification risk, not a
      modeling tradeoff; ruled out entirely, not attempted, remains
      ruled out.
- [x] age×zone interaction and district-relative geo deviations — done
      2026-08-24 (`notebooks/13_age_zone_and_district_deviation_features.ipynb`):
      both follow-ups from the location-handling revalidation tested,
      neither adopted. `age_x_zone` confirms trees already capture it
      (no win). `elevation_dev_district` is a genuine near-miss (AUC
      +0.0025, Final Score +0.0004) but F1 regresses slightly, failing
      the hard gate. `slope_dev_district`/`ndvi_30d_dev_district` lose
      outright. No changes to `src/`; default pipeline unchanged
      (Final Score 0.8040). Full detail in Progress log.
- [x] Fourth leaderboard submission — done 2026-08-24. Public **0.8065**
      (F1=0.8240, identical to submission 3; AUC=0.7801, +0.00098). The
      local +0.0013 Final Score gain essentially didn't register
      publicly — attributed to public-leaderboard sample-size noise
      (~20-30% of test), not a sign the change is wrong. See Progress
      log for full reasoning.
- [ ] (not pursued, project closed) **Next for more score**: with age×zone and the geo-deviation
      follow-ups now also tried, this round's concrete, source-grounded
      ideas are exhausted again. `elevation_dev_district`'s near-miss
      (real AUC signal, small F1 cost) is the one lead worth
      remembering if a future change specifically targets F1 and could
      be paired with it — not on its own, since pairing a losing change
      with a winning one to net out positive isn't how the gate works,
      but if a genuine F1-focused win is found later, re-testing the
      combination could be worth a few minutes. Otherwise: **external
      data is no longer ruled out** — see the 2026-08-28 Progress log
      correction, this reverses the note below and the 2026-08-24 entry
      it refers to. Still ruled out: the previously-tried local-books
      ideas that already failed their gate (AdaBoost, meta-model
      tuning, 2 rounds of feature engineering hypotheses) or were judged
      low-probability without being tried (feature selection, PCA) — no
      new evidence has appeared to revisit those.
      The clearest remaining lesson from this session: re-examining the
      project's *own past decisions* against the *current* pipeline
      (location handling) found more score than any new technique tried
      since notebook 10 — worth remembering before assuming an old,
      once-settled decision is still correct as the pipeline evolves.
- [x] **Threshold tuning retracted** — done 2026-08-24, competition
      rules forbid it ("Setting a probability threshold is strictly
      forbidden"). Reverted `src/model.py`/`evaluate.py`/`train.py` to
      the fixed 0.5 threshold everywhere. Corrected default: F1=0.8033,
      AUC=0.7946, **Final Score=0.7998**. Full detail in Progress log.
- [x] Fifth leaderboard submission with the compliant (fixed 0.5
      threshold) pipeline — done 2026-08-24. Public **0.8002**
      (F1=0.8113, AUC=0.7835). This is also the seed-ensemble pipeline,
      so it doubles as the sixth submission below. Compared fairly
      against submission 2 (last also-0.5-threshold submission): F1
      +0.0084, **AUC +0.0044**, Final +0.0068 — both components
      improved publicly. Full detail in Progress log.
- [x] User decided (2026-08-25): no disclosure or corrective action for
      the 3rd/4th submissions. The rules violation itself was already
      corrected the same day it was found (2026-08-24 retraction, see
      Progress log) — the fixed 0.5 threshold has been the only one
      used in every pipeline and submission since.
- [x] Research comparable projects for AUC-improvement ideas — done
      2026-08-24: NVIDIA Kaggle Grandmasters Playbook + Busara Zindi
      repo reviewed (`RESOURCES.md`), pseudo-labeling tried
      (`notebooks/14_pseudo_labeling.ipynb`), no win at either
      confidence threshold tested (0.9, 0.75) — informative root cause
      found (model under-confident on unseen locations, the opposite of
      what self-training needs). Not adopted. Still untried from the
      same Playbook review: hill-climbing ensemble weights (alternative
      to the trained-LR stacking meta-model), seed ensembling (cheap
      variance reduction) — neither chosen yet, still open options.
- [x] Hill-climbing ensemble weights and seed ensembling — done
      2026-08-24 (`notebooks/15_hillclimb_and_seed_ensembling.ipynb`).
      Hill-climbing lost (unstable, overfit per-fold weights). **Seed
      ensembling won on both F1 and AUC** — adopted, graduated into
      `src/model.py::fit_seed_ensemble`/`predict_seed_ensemble`. New
      default: Final Score 0.8021 (up from 0.7998), first technique
      since the district/lat-long fix to move AUC itself, not just F1.
      Costs ~45 minutes to run `python -m src.train` (5x the
      single-seed pipeline). Full detail in Progress log.
- [x] Sixth leaderboard submission with the seed-ensemble pipeline —
      done 2026-08-24, same submission as the fifth above (see there).
      AUC gain confirmed publicly (+0.0044, vs. +0.0025 local for the
      same combined change) — the first submission where public AUC
      genuinely improved.
- [x] **AUC gap investigation** — done 2026-08-25
      (`notebooks/16_covariate_shift_correction.ipynb`), 9 techniques
      tried against the diagnosed root cause (model under-confident on
      unseen locations). 8 failed the gate: covariate-shift importance
      reweighting (3 variants, D2L Ch. 4.7.3), adversarial-validation
      feature selection (catastrophic, dropped `age`), XGBoost/LightGBM
      `interaction_constraints` (2 variants, closest near-miss), IDW
      spatial smoothing (killed at a cheap diagnostic stage). **Focal
      loss (Lin et al., ICCV 2017) won** — the first technique since
      seed ensembling to close any of the gap: F1 +0.0047, **AUC
      +0.0012**, Final Score +0.0033 against the real 5-seed production
      default, `gamma=3.0` found via a small grid. Adopted; new default
      Final Score **0.8054** (up from 0.8021). Full detail and every
      variant's numbers in Progress log and `RESOURCES.md`.
- [x] Seventh leaderboard submission with the focal-loss pipeline —
      done 2026-08-25. Public **0.800433** (F1=0.812207, AUC=0.782773).
      Compared against submission 5/6 (last also-0.5-threshold
      submission): F1 +0.0009, **AUC -0.0007**, Final +0.0002 —
      essentially flat publicly despite a clear, double-validated local
      win. Consistent with this project's established public-sample-size
      caveat (submission 4 saw the same pattern); not treated as
      evidence against the local result. See Progress log.
- [ ] (not pursued, project closed) **AUC gap remains the project's biggest lever**, smaller than
      before (~0.10 to the leaderboard leader, unchanged in absolute
      terms since the leader's own score isn't re-checked here, but
      this project's local AUC is now 0.7972 vs. 0.7960 before).
      Focal loss is the first technique since seed ensembling to move
      AUC via an actual mechanism (confidence-based loss reshaping)
      rather than variance reduction, but the public leaderboard didn't
      confirm it this round (see submission 7 above) — worth watching
      on a future submission before assuming the gain is fully real at
      the scale local CV suggests. Every technique in the
      "detect-shift-then-correct" family (reweighting, feature
      dropping) is now well-established as failing at this project's
      scale (only 39 training locations); a further AUC-focused idea
      should either avoid per-location estimation entirely (like focal
      loss did) or accept it'll be noisy below ~30 locations per fold.
- [x] **External data, paso 1** — MAP, WHO GHO, OSM Overpass screened
      (`notebooks/17_external_data_eda.ipynb`, 2026-08-29); CHIRPS closed
      by documentation (redundant with existing rain features). See the
      2026-08-29 Progress entry — none of the 4 show signal clearly
      beyond a temporal-trend proxy (`year` alone scores as well as
      WHO GHO/MAP), none validated with `GroupKFold` or graduated.
- [ ] (not pursued, project closed) **External data, decision point** — with paso 1's weak results, three
      options open, to discuss with the user: (a) close the external-data
      avenue here; (b) test raw `year` as a feature with a full
      `GroupKFold` validation first (this session's actual finding, never
      tried before, cheaper than any external join); (c) still attempt
      **WorldPop Uganda 2020 1km** (raster) and/or **Natural Earth lakes**
      (shapefile) despite this round's weak results — both need adding
      `rasterio`/`geopandas`/`shapely`, deliberately deferred in paso 1 per
      the user's "no more libraries for now" instruction. APHRC IMHDSS
      Climate & Health stays ruled out entirely (individual-record leak
      risk, see 2026-08-28 entry above). Any source used for training must
      stay publicly accessible and get posted to the competition forum per
      the Data tab's transparency requirement before submitting anything
      trained on it.
