# Climate & Health Risk Prediction

Predicts whether a recorded death in Uganda is **climate-sensitive**, from
the person's basic data (age, gender, zone, place, date) and the climate
around that date: rainfall, temperature, vegetation and terrain.

Built for Zindi's
[Climate Risk and Health Prediction Challenge](https://zindi.world/competitions/climate-risk-health-prediction-challenge),
open from 2026-08-18 to 2026-10-18.

| | Final Score | F1 | ROC-AUC |
|---|---|---|---|
| **Final pipeline, public leaderboard** | **0.8004** | 0.8122 | 0.7828 |
| Final pipeline, local cross-validation | 0.8054 | 0.8109 | 0.7972 |
| Baseline (logistic regression), local | 0.735 | 0.744 | 0.721 |

Final Score = 0.60 × F1 + 0.40 × ROC-AUC. The public leaderboard covers
only 20–30% of the test set.

## The problem

The training set has 3,146 deaths from 39 locations and the test set 1,030
from 11. **Only one location appears in both**, so the model has to work in
places it has never seen. For that reason every experiment was scored with
5-fold `GroupKFold` grouped by location: no location is ever in both the
training and the validation side.

Age carries most of the signal (AUC 0.734 alone; every climate variable is
between 0.50 and 0.54). About 91% of deaths at ages 1–5 are
climate-sensitive, against 30% over 60.

## The final pipeline

1. **Features**: the competition's columns plus day of year and the
   district, read from the location text.
2. **Three base models**: XGBoost, LightGBM and CatBoost. The first two are
   trained with focal loss (γ = 3), which concentrates on the cases the
   model is unsure about.
3. **Stacking**: a logistic regression learns how to combine the three,
   using out-of-fold predictions only.
4. **Seed ensemble**: steps 2 and 3 are repeated with 5 seeds and averaged.
5. **Output**: a probability, and a label at the fixed 0.5 threshold the
   rules require.

## What worked

| Change | Local Final Score |
|---|---|
| Logistic regression baseline | 0.735 |
| Drop raw latitude/longitude | 0.754 |
| Switch to XGBoost | 0.788 |
| Average XGBoost, LightGBM and CatBoost | 0.791 |
| Trained stacking instead of a plain average | 0.8002 |
| District + latitude/longitude (see note) | 0.7998 |
| 5-seed ensemble | 0.8021 |
| **Focal loss** | **0.8054** |

Note: district + latitude/longitude was adopted while the pipeline used a
tuned threshold, where it gained +0.0013. At the 0.5 threshold it does not
improve the score (0.8002 → 0.7998), and it was not tested again separately.

Scores vary by about 0.02–0.03 between folds, so the last small gains are
uncertain. Focal loss gained +0.0033 locally but only +0.0002 on the public
leaderboard.

## What didn't

| Tried | Result |
|---|---|
| Hyperparameter search (90 trials) | No gain outside noise |
| Hand-made features (malaria/rain thresholds, temperature range, age × zone) | Trees already find these splits |
| Adding a Random Forest to the ensemble | Good alone, adds nothing to the stack |
| Hill-climbed ensemble weights | F1 −0.0128, unstable weights |
| Pseudo-labeling | AUC −0.0127, the model is unsure on new locations |
| Covariate-shift reweighting | AUC −0.009 to −0.011 |
| Adversarial feature selection | AUC −0.137, it removed age |
| Blocking age × climate interactions | F1 +0.0023, AUC −0.0024 |
| Spatial smoothing of location rates | No signal (AUC 0.45–0.52) |
| External malaria data (MAP, WHO) | Screened only: no better than the calendar year alone |
| Distance to health facility (OpenStreetMap) | Screened only: no signal (AUC 0.500) |

**Withdrawn: threshold tuning.** It raised the local score, and two
submissions used it (public 0.8061 and 0.8065) before we found that the
rules forbid any threshold other than 0.5. It was removed from the pipeline
and those scores are not counted as results here.

**Not used: individual health records.** One public dataset appears to cover
the same population with causes of death, which could reveal test labels. It
was ruled out as a possible data leak.

## Repository layout

```
src/            pipeline: config, data, features, model, evaluation, training
tests/          unit tests
notebooks/      00 Zindi starter, 01 EDA, 02-17 one experiment round each
docs/
  PROGRESS.md            full dated development log
  competition_rules.txt  saved copy of the competition rules
RESOURCES.md    source of every technique and dataset considered
```

## Reproduce

Competition data is not included. Download it from Zindi into `data/raw/`
(`Train.csv`, `Test.csv`, `climate_features.csv`, `SampleSubmission.csv`).
Then, with Python 3.13 on Windows:

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests/ -q
.venv\Scripts\python -m src.train
```

Training takes about 45 minutes and writes `outputs/submission.csv`.
