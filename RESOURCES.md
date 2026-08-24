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
  project's pipeline. See README Progress log (2026-08-24) for the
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
  forbids (see README Progress log, 2026-08-24 retraction). Logged as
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
