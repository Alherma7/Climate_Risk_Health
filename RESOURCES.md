# Resources

Every technique used in `src/` must be listed here with a one-line
rationale connecting it to a specific function or decision in this
repo, per the project's `structuring-ml-projects` workflow. Local books
live in `C:\Users\alher\Desktop\Libros`.

## Local books

- **Bishop, *Pattern Recognition and Machine Learning* (2006)**,
  Ch. 4 "Probabilistic Generative & Discriminative Models" (logistic
  regression, IRLS)
  Why: theoretical grounding for `src/model.py::build_logistic_regression_baseline`,
  the reference model every other technique must beat (per the
  notebook-graduation gate).

- **Géron, *Hands-On Machine Learning with Scikit-Learn and TensorFlow***,
  Ch. 3 "Classification" (confusion matrix, precision/recall, ROC) and
  Ch. 7 "Ensemble Learning and Random Forests" (Bagging, Random Forests,
  Boosting: AdaBoost, Gradient Boosting)
  Why: source for the F1/ROC-AUC metric pair used in
  `src/evaluate.py::combined_score`, and the planned next step of trying
  gradient-boosted tree baselines (LightGBM/XGBoost/CatBoost) as a
  validated experiment against the logistic regression baseline. The
  Ensemble Learning chapter's voting-classifier concept also backs the
  equal-weight probability averaging tested in
  `notebooks/07_ensemble.ipynb`. Ch. 3's precision/recall tradeoff is
  also the source for `src/model.py::select_optimal_threshold`
  (`notebooks/10_threshold_tuning.ipynb`, 2026-08-24): a real win in
  isolation (F1 +0.0040, AUC unchanged), graduated into `src/` and
  submitted twice, then **retracted the same day** — the competition's
  "AI4EAC Health Challenge Info.pdf" webinar slides state *"Setting a
  probability threshold is strictly forbidden. Your binary target
  should be based on the default threshold of 0.5"*, which
  `docs/competition_rules.txt` alone hadn't made unambiguous. The
  technique and its source citation remain accurate; the function stays
  in `src/` as correct, tested, unused code, not wired into this
  project's pipeline. See docs/PROGRESS.md (2026-08-24) for the
  retraction and corrected local CV number.

- **Richert & Coelho, *Building Machine Learning Systems with Python***,
  Ch. 2 "Classifying with Real-world Examples" (cross-validation) and
  Ch. 8 "Ensemble Methods" (Boosting via XGBoost, Stacking)
  Why: cross-validation rationale that generalizes to the project's
  `GroupKFold` choice in `src/evaluate.py::cross_validate_grouped`
  (holding out an entire group, here `location`, is this book's
  cross-validation principle applied to grouped/non-i.i.d. data); XGBoost
  chapter backs the same planned gradient-boosting experiment as above;
  its Stacking Ensembles section is the direct precedent for combining
  multiple independently-trained models in
  `notebooks/07_ensemble.ipynb` (a simpler equal-weight average was used
  instead of a trained stacking meta-model, to avoid the added leakage
  risk of fitting blend weights without a nested CV).

- **Forte, *Real-World Machine Learning***, Ch. 4 "Model Evaluation and
  Optimization" (overfitting, cross-validation, ROC, grid search) and
  Ch. 5–6 "Feature Engineering" / "Example: NYC Taxi Data" (categorical
  and date-time feature engineering)
  Why: direct precedent for engineering date/categorical features from a
  geolocated, timestamped dataset (`deathdate`, `zone`, `gender`,
  `location`) in `src/features.py`, structurally the closest comparable
  project to this one's raw schema.

- **Zhang et al., *Dive into Deep Learning***, Ch. 19 "Hyperparameter
  Optimization" (Random Search vs. Grid Search, Multi-Fidelity methods)
  Why: backs the project rule (`structuring-ml-projects` step 8) of
  preferring random search over grid search for multi-dimensional
  hyperparameter tuning, once feature/model work is validated first.
  Also backs `notebooks/11_meta_model_regularization.ipynb`'s small-grid
  search (single scalar -- `C` -- doesn't need random search per the
  same step) over the stacking meta-model's regularization, motivated
  by unstable per-fold meta-model coefficients observed in notebook 09.
  Result: no win (F1 +0.0008, AUC -0.0013) and the selected `C` itself
  was unstable across folds -- not adopted, same "not enough signal for
  hyperparameter search to beat defaults" conclusion notebooks 05/06
  reached for XGBoost.

- **Hearty, *Advanced Machine Learning with Python***, Ch. 7 "Feature
  Engineering Part II" (rescaling, derived variables, feature selection)
  Why: reference for candidate derived-feature techniques (e.g. rescaling
  climate variables, feature selection before tuning) to evaluate against
  the baseline once EDA is complete. Also backs the two candidates in
  `notebooks/13_age_zone_and_district_deviation_features.ipynb`
  (2026-08-24): `age_x_zone` (a "derived variable", but built purely
  from raw features a tree can already combine -- no win, as expected)
  and district-relative geo deviations (`elevation`/`slope`/`ndvi_30d`
  minus their own district's mean -- a genuinely new group-level
  statistic, not just an interaction, per the same chapter's "creating
  effective derived variables"). `elevation_dev_district` came closest
  (AUC +0.0025) but F1 regressed slightly -- no win, none adopted.

- **Hearty, *Advanced Machine Learning with Python***, Ch. 8 "Ensemble
  Methods" — "Using random forests" (p.205) and "Using stacking
  ensembles" (p.215)
  Why: source for two candidate next-round experiments in
  `notebooks/09_random_forest_and_stacking.ipynb` — (1) Random Forest as
  a bagging-based model, structurally decorrelated from the three
  boosting models already in the ensemble ("perhaps the most successful
  ensemble technique used by competitive data scientists... randomness
  ... [gives] the forest diverse trees"), worth testing both standalone
  and as a 4th ensemble member; (2) a trained stacking/blending
  meta-model as an alternative to the equal-weight average in
  `predict_ensemble`, on the book's point that stacking can outperform
  simple voting/averaging by learning blend weights instead of fixing
  them at 1/n. Complements Richert & Coelho Ch. 8 (already cited above),
  which motivated evaluating stacking in `notebooks/07_ensemble.ipynb`
  but was skipped there in favor of equal-weight averaging specifically
  to avoid the leakage risk of fitting blend weights without a nested
  CV — `notebooks/09_random_forest_and_stacking.ipynb` revisits it with
  a proper nested-CV stacking procedure (inner GroupKFold to generate
  out-of-fold base-model predictions for the meta-model's own training
  data). Result: Random Forest won standalone but not as a 4th
  ensemble/stacking member (not adopted); the stacking meta-model itself
  won clearly (+0.0095 Final Score over equal-weight averaging) and is
  now the default in `src/model.py::fit_stacking_ensemble` /
  `src/train.py` (2026-08-24).

- **Zhang et al., *Dive into Deep Learning***, Ch. 4.7.3 "Correction of
  Distribution Shift" -- Covariate Shift Correction (pp. 159-161)
  Why: reviewed 2026-08-25 while investigating the AUC gap -- train/test
  share almost no `location`s (EDA, notebook 01) and several raw
  features correlate with location, textbook covariate shift (`P(X)`
  differs, `P(y|X)` assumed stable). No local book covers geostatistics
  or domain adaptation directly; this is D2L's own treatment. Motivated
  three variants in `notebooks/16_covariate_shift_correction.ipynb`: a
  logistic-regression domain classifier (source=training-fold
  locations, target=held-out-fold locations, features only) estimates
  per-row importance weights `beta_i = p(z=1|x_i)/p(z=0|x_i)`, used as
  `sample_weight` refitting the stacking ensemble's base models.
  Domain-classifier AUC (0.687-0.911 across folds) confirmed real,
  detectable covariate shift in every variant tried. All three failed
  the gate regardless: unnormalized weights (F1 +0.0058, AUC -0.0089),
  weights renormalized to mean 1 (F1 +0.0018, AUC -0.0108, worse), and
  weights from a domain classifier restricted to geo/climate features
  only excluding age/zone/gender (F1 +0.0018, AUC -0.0104, no better --
  age/zone/gender barely contributed to domain separability in the
  first place). Not adopted -- see docs/PROGRESS.md (2026-08-25).

## Papers

- **Bergstra & Bengio, "Random Search for Hyper-Parameter Optimization"
  (JMLR 2012)**
  Why: primary source (also cited by Dive into Deep Learning Ch. 19,
  above) for preferring random search over grid search when tuning more
  than one hyperparameter at once.

- **Ronald et al., "Climate-driven malaria mortality among children in
  malaria-endemic areas of Uganda", BMC Public Health (2025)**
  (https://pmc.ncbi.nlm.nih.gov/articles/PMC12360017/)
  Why: this project's dataset is Uganda mortality records (Iganga
  district and neighbors, per `notebooks/02_location_handling_validation.ipynb`)
  where EDA found `age` dominates single-feature signal with target
  rate peaking in children under 5. This paper gives a region- and
  age-specific mechanism (temperature 25.2-29.9 degC at a 5-11 week lag
  raises child malaria mortality; rainfall >646mm at 11-12 week lag
  raises all-age mortality but not specifically child mortality),
  motivating the `young_child`, `young_child_x_tavg_30d`, and
  `high_rain_90d` candidate features tested in
  `notebooks/08_climate_health_mechanism_features.ipynb`. All three
  failed the gate (logged as negative results) — cited here per step 3
  regardless of outcome, since the source justified building and
  testing the experiment.

- **Lin, Goyal, Girshick, He, Dollar, "Focal Loss for Dense Object
  Detection", ICCV 2017 (arXiv:1708.02002)**
  Why: identified 2026-08-25 via a deep-reasoning research pass
  specifically looking for an AUC-gap technique mechanistically
  distinct from 7 same-day failures (all rooted in noisy small-sample
  location estimation -- only 39 training locations -- or accidental
  damage to `age`'s signal, notebook 16). Focal loss reshapes the
  *training loss* by confidence, not rows/features/locations: it
  down-weights confidently-correct examples and concentrates gradient
  on ones the model is currently unsure about, directly targeting the
  model's under-confidence on unseen locations found in
  `notebooks/14_pseudo_labeling.ipynb`. Implemented as a custom
  XGBoost/LightGBM training objective (gradient derived by hand,
  verified against a numerical finite-difference check to 4e-10 max
  error; Hessian obtained by finite-differencing the verified gradient
  rather than hand-deriving the harder second derivative, floored
  positive since focal loss is non-convex in places). `alpha`
  (class-balance term) set from this dataset's own class balance
  (~0.35), not the paper's own default of 0.25 (tuned for detection's
  much more extreme, oppositely-directed imbalance). A small `gamma`
  grid {0, 0.5, 1, 2, 3, 4, 5} found a non-monotonic peak at
  `gamma=3.0` -- the only one of 9 AUC-gap techniques tried on
  2026-08-25 to clear the gate, at both single-seed-pilot and real
  5-seed-production scale (vs. production default: F1 +0.0047, AUC
  +0.0012). **Adopted** -- now the default in
  `src/model.py::build_xgboost_focal`/`build_lightgbm_focal`,
  `src/train.py`. See docs/PROGRESS.md (2026-08-25) for full detail.

- **Waldo Tobler, "A Computer Movie Simulating Urban Growth in the
  Detroit Region", *Economic Geography*, 46(sup1), 1970, pp. 234-240**
  Why: Tobler's First Law of Geography ("everything is related to
  everything else, but near things are more related than distant
  things") is the classical justification for Inverse Distance
  Weighting (IDW) spatial interpolation. No local book covers
  geostatistics, so this is the source of record. Motivated a
  standalone diagnostic in `notebooks/16_covariate_shift_correction.ipynb`
  (2026-08-25): blend the model's prediction with the IDW-weighted
  empirical target rate of nearby training locations (Haversine
  distance, power=2), to borrow strength for unseen locations from
  their geographic neighbors. The cheap standalone check (no model
  fitting) showed the IDW signal alone has ~zero ranking power (fold
  AUCs 0.45-0.52) -- killed before the expensive full blend was built.
  Likely cause: raw location-level target rate is confounded by each
  location's age composition (independent of geography), swamping any
  true geographic risk signal. Not adopted.

- **UnfoldAI, "Addressing train-test divergence: The power of
  adversarial validation"** (https://unfoldai.com/adversarial-validation/)
  Why: reviewed 2026-08-25 for a methodology to identify and drop (not
  reweight) the specific features most responsible for train/held-out
  separability, as a structurally different way to act on the same
  covariate-shift diagnosis as the D2L-sourced reweighting variants
  above (no small-sample row-weighting risk, since dropping only
  removes information). Methodology: merge source/target rows
  (excluding the true label), train a classifier to distinguish them,
  rank features by importance, iteratively remove the most
  discriminative feature(s), and stop once ROC-AUC moves back toward
  0.5. Implemented in `notebooks/16_covariate_shift_correction.ipynb`
  with a LightGBM domain classifier (capped at 5 removed features or
  AUC<0.55), applied per outer fold. Result: catastrophic (AUC -0.137)
  -- `latitude`/`longitude` were correctly dropped every fold (domain
  AUC 0.98-1.0, a near-exact location fingerprint), but the same greedy
  procedure also dropped `age` -- this project's single most predictive
  feature -- in 3 of 5 folds; those exact 3 folds collapsed to AUC
  ~0.55-0.58 while the 2 folds that kept `age` stayed near baseline.
  Not adopted, but the failure mechanism is a clean, useful finding
  (see docs/PROGRESS.md).

## Official library docs

- **scikit-learn: `sklearn.model_selection.GroupKFold`**
  (https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
  Why: no local book covers grouped/spatial cross-validation directly, so
  this is the source of record for `cross_validate_grouped`'s use of
  `GroupKFold` grouped by `location` — confirmed with the user
  (2026-08-23) after EDA showed train and test share only 1 of 39/11
  locations, so a plain `StratifiedKFold` would leak location-level
  signal between folds.

- **LightGBM docs — "Categorical Feature Support"**
  (https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html#categorical-feature-support)
  Why: no local book covers LightGBM specifically (Hands-On ML Ch. 7 and
  Building ML Systems Ch. 8 cover gradient boosting generically /
  XGBoost by name only); source of record for
  `build_lightgbm_baseline`'s use of pandas `category`-dtype columns
  instead of one-hot encoding (`notebooks/03_gradient_boosting_baselines.ipynb`).

- **XGBoost docs — "Categorical Data"**
  (https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html)
  Why: source of record for `build_xgboost_baseline`'s
  `enable_categorical=True` usage; general boosting rationale still
  backed by Building ML Systems Ch. 8 ("Boosting Methods — XGBoost").

- **XGBoost docs — "Notes on Parameter Tuning"**
  (https://xgboost.readthedocs.io/en/stable/tutorials/param_tuning.html)
  Why: source for the hyperparameter search-space ranges (`max_depth`,
  `min_child_weight`, `subsample`, `colsample_bytree`, `gamma`,
  `reg_alpha`, `reg_lambda`) used in
  `notebooks/05_hyperparameter_tuning.ipynb`'s random search — no local
  book covers XGBoost-specific tuning ranges.

- **CatBoost docs — "Categorical features"**
  (https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic)
  Why: no local book covers CatBoost; source of record for
  `build_catboost_baseline`'s `cat_features` usage. Also the source of
  record for `src/features.py::cast_categorical_dtype`'s `UNKNOWN`
  string-sentinel fix (2026-08-24): CatBoost's `cat_features` rejects
  NaN outright (`"NaN values should be converted to string"`), unlike
  XGBoost/LightGBM which tolerate it — found when adopting `district`
  (see notebook 12/Progress log) exposed a train/test category mismatch
  bug that a first fix (mapping unseen test categories to NaN) solved
  for XGBoost but broke for CatBoost; a string sentinel works for all
  three.

- **XGBoost docs, "Feature Interaction Constraints"**
  (https://xgboost.readthedocs.io/en/stable/tutorials/feature_interaction_constraint.html)
  Why: reviewed 2026-08-25 for a regularization approach targeting the
  same covariate-shift diagnosis from a different mechanism -- restrict
  what the base models are structurally allowed to fit, rather than
  detecting shift with an auxiliary classifier and reweighting/dropping
  (the family of techniques that failed above). "The constraint `[0,
  1]` indicates that variables x0 and x1 are allowed to interact with
  each other but with no other variable." LightGBM exposes the same
  mechanism (integer feature-index groups only in its Python API,
  unlike XGBoost which also accepts feature names -- GitHub
  lightgbm-org/LightGBM#6376); CatBoost has no equivalent, left
  unconstrained. Implemented in
  `notebooks/16_covariate_shift_correction.ipynb`: block
  age/zone/gender from interacting with geo/climate features in the
  same tree path. Closest near-miss of the reweighting/feature-family
  attempts: F1 +0.0023, AUC -0.0024, Final Score +0.0004 (first
  positive Final Score of the day) -- still fails the gate's
  no-regression rule. A refinement letting `district` interact with
  both groups (hypothesis: district-level malaria endemicity might
  legitimately interact with age) was slightly worse (F1 +0.0003, AUC
  -0.0029). Not adopted.

## External data sources

- **Malaria Atlas Project (MAP)** (https://data.malariaatlas.org, CC-BY 4.0)
  Why: disclosed by another Zindi participant per the Data tab's
  transparency requirement, evaluated 2026-08-29 in
  `notebooks/17_external_data_eda.ipynb` after the 2026-08-28 external-data
  rules reversal. `subnational_unit.csv`/`national_unit.csv` give
  Incidence Rate, Infection Prevalence and Mortality Rate by Uganda region
  (Northern/Eastern/Central/Western) and year, 2007-2022 — exactly this
  project's date range. Single-feature AUC: 0.589/0.572/0.551
  (mortality/incidence/prevalence). Caveat found the same session: raw
  `year` alone scores 0.608, nearly identical to these — see the "Chequeo
  de cordura" note in the notebook and the docs/PROGRESS.md entry
  (2026-08-29). Not yet validated with `GroupKFold`; not graduated.

- **WHO Global Health Observatory (GHO) OData API**
  (https://ghoapi.azureedge.net, WHO open data terms)
  Why: same 2026-08-29 evaluation. Uganda-only, national-level (no
  regional breakdown) malaria incidence/mortality/ITN-coverage indicators
  by year. Single-feature AUC 0.611/0.608/0.510. The incidence/mortality
  numbers are within noise of raw `year`'s own AUC (0.608) -- likely a
  temporal-trend proxy, not genuine malaria signal, pending further
  validation. Not graduated.

- **OpenStreetMap via Overpass API** (https://overpass-api.de, ODbL 1.0)
  Why: same session, distance from each record's lat/long to the nearest
  tagged health facility (`amenity` in hospital/clinic/doctors/
  health_post/dispensary) within the dataset's bounding box. Single-feature
  AUC 0.500 -- indistinguishable from pure noise. Candidate closed, no
  further validation planned for this exact feature. Note: the default
  `requests` User-Agent gets a 406 from Overpass's Apache front-end; a
  custom `User-Agent` header is required (see notebook cell).

- **Wikipedia, "Districts of Uganda"** (UBOS-sourced table)
  (https://en.wikipedia.org/wiki/Districts_of_Uganda)
  Why: this project's `district` column (`src/features.py::add_district`)
  has no regional (admin1) counterpart, but the MAP/WHO GHO joins above
  need one. Rather than add `geopandas`/`shapely` for a spatial join
  against real admin1 boundaries, the 10 districts present in train+test
  were checked one by one against this UBOS-sourced table (plus the
  Entebbe/Mbale city pages for the two city-status edge cases) and mapped
  manually to Central/Eastern/Western (see `DISTRICT_TO_REGION` in
  `notebooks/17_external_data_eda.ipynb`). No Northern-region district
  appears in this dataset.

## Comparable projects

- **NVIDIA, "The Kaggle Grandmasters Playbook: 7 Battle-Tested Modeling
  Techniques for Tabular Data"**
  (https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/)
  Why: reviewed 2026-08-24 while investigating the ~0.06 Final Score gap
  to the leaderboard leader (AUC gap specifically ~0.10, much larger
  than the F1 gap ~0.03 -- pointed at a ranking/generalization problem,
  not a classification-accuracy one). This project's own competition
  had no useful public solutions to review (see below), but this
  writeup's 7 techniques mapped cleanly against what's already been
  tried here: diverse baselines (done, notebook 03), stacking with OOF
  features (done, notebook 09, this project's largest single win),
  full-data retraining (already done in `fit_stacking_ensemble`) — vs.
  what hadn't been: **pseudo-labeling on unlabeled data** (motivated a
  fresh look at Hearty Ch. 5 "Semi-Supervised Learning", already in the
  local library but never cited before; directly targets this
  project's central generalization problem -- unseen test locations --
  by letting the model see the *feature* distribution of
  `data/raw/Test.csv`, which is one of this competition's own provided
  files, not external data), hill-climbing ensemble weights (an
  alternative to the trained-LR stacking meta-model), and seed
  ensembling (cheap variance reduction across random initializations).
  Results (2026-08-24): pseudo-labeling failed both thresholds tried
  (`notebooks/14_pseudo_labeling.ipynb`); hill-climbing lost clearly,
  overfitting the small inner-CV OOF set with unstable per-fold weights
  (`notebooks/15_hillclimb_and_seed_ensembling.ipynb`); **seed
  ensembling won on both F1 (+0.0029) and AUC (+0.0015)** -- the first
  technique since the district/lat-long fix to move AUC in the right
  direction, not just F1 -- and is now the default in
  `src/model.py::fit_seed_ensemble`/`predict_seed_ensemble`.

- **GitHub: Neshmwaniki/zindi_busara — winning solution, Busara Mental
  Health Challenge (Zindi)** (https://github.com/Neshmwaniki/zindi_busara)
  Why: checked 2026-08-24 as a candidate comparable Zindi health-domain
  solution. Reviewed `busara_final.py` directly: no cross-validation,
  no explicit class-imbalance handling, and a hand-tuned probability
  threshold (0.5-0.6 treated as positive) -- notably, exactly the kind
  of threshold manipulation this project's own competition explicitly
  forbids (see docs/PROGRESS.md, 2026-08-24 retraction). Logged as
  reviewed-but-not-useful: less rigorous than this project's own
  pipeline, no technique worth adopting from it.

- **Hearty, *Advanced Machine Learning with Python***, Ch. 5
  "Semi-Supervised Learning" (self-training, Contrastive Pessimistic
  Likelihood Estimation)
  Why: source for the pseudo-labeling experiment motivated by the
  Kaggle Grandmasters Playbook review above (2026-08-24) — self-training
  is the book's simplest semi-supervised technique and the direct match
  for this project's use case: iteratively adding confidently-predicted
  `Test.csv` rows (features only, using the competition's own provided
  file) to the training set to help the model adapt to the test
  distribution's unseen locations. CPLE (the book's more advanced
  method) not used -- self-training's simplicity fits a first attempt
  better, and per this project's validate-before-adopting rule, only
  worth reaching for CPLE if plain self-training under-delivers.
  Result (`notebooks/14_pseudo_labeling.ipynb`, 2026-08-24): no win at
  either confidence threshold tested (0.9: too strict, ~0.5% of rows
  pseudo-labeled, marginal regression; 0.75: real volume (~51%) but AUC
  -0.0127, the project's largest single-experiment AUC hit -- lenient
  pseudo-labels were wrong often enough to corrupt calibration). Root
  cause: this project's actual problem is *insufficient* model
  confidence on unseen locations, which is the opposite of what
  self-training needs to bootstrap from -- so plain self-training was a
  poor mechanistic fit here, CPLE not attempted. Not adopted.
