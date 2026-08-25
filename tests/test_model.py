"""Tests for src/model.py.

`predict_ensemble`, `predict_stacked`, `select_optimal_threshold`,
`predict_seed_ensemble`, and their `_with_proba_fns` counterparts are
tested: they're the deterministic pieces of plumbing in this module
(averaging/blending, thresholding, threshold selection, and
seed-averaging on known inputs). The `build_*` functions and
`fit_stacking_ensemble`/`fit_seed_ensemble`/their `_with_proba_fns`
counterparts (which fit real models via GroupKFold) just wire
hyperparameters or a CV loop around a constructor and are covered by
the evaluation metric / notebooks, not unit tests (see
structuring-ml-projects: don't unit-test model quality itself).

`select_optimal_threshold` and `predict_stacked`'s `threshold` parameter
are tested here as correct, reusable code -- not because either is used
in this project's default pipeline. This competition's rules forbid
submitting any decision threshold other than 0.5 (see
`select_optimal_threshold`'s docstring), so `fit_stacking_ensemble`/
`predict_stacked`/`train.py` never call it. The tests stay to prove the
function itself works, in case it's reused in a project without that
constraint.

`focal_loss_grad_analytical` and `compute_focal_alpha` are tested too:
the former against an independent finite-difference implementation
(the same check performed in
notebooks/16_covariate_shift_correction.ipynb, kept here as a
permanent regression test), the latter on known class-balance inputs.
`focal_loss_hess_numerical`, `make_focal_objective`, `build_xgboost_focal`,
`build_lightgbm_focal`, `xgb_focal_proba`, and `lgbm_focal_proba` are
not unit-tested directly -- they either compose already-tested pieces,
wire hyperparameters, or require a fitted model (covered by the
evaluation metric / notebook 16, same reasoning as the other `build_*`
functions above).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.model import (
    compute_focal_alpha,
    focal_loss_grad_analytical,
    predict_ensemble,
    predict_seed_ensemble,
    predict_seed_ensemble_with_proba_fns,
    predict_stacked,
    predict_stacked_with_proba_fns,
    select_optimal_threshold,
)


class _FakeModel:
    def __init__(self, proba_positive_class):
        self._proba_positive_class = np.asarray(proba_positive_class)

    def predict_proba(self, X):
        negative = 1 - self._proba_positive_class
        return np.column_stack([negative, self._proba_positive_class])


def test_predict_ensemble_averages_probabilities():
    models = [_FakeModel([0.8, 0.2]), _FakeModel([0.4, 0.6])]

    label, proba = predict_ensemble(models, X=None)

    assert proba.tolist() == pytest.approx([0.6, 0.4])


def test_predict_ensemble_thresholds_at_point_five():
    models = [_FakeModel([0.9, 0.4]), _FakeModel([0.9, 0.4])]

    label, proba = predict_ensemble(models, X=None)

    assert label.tolist() == [1, 0]


def test_predict_ensemble_single_model_matches_its_own_proba():
    models = [_FakeModel([0.3, 0.7])]

    label, proba = predict_ensemble(models, X=None)

    assert proba.tolist() == [0.3, 0.7]
    assert label.tolist() == [0, 1]


class _FakeMetaModel:
    """Fake meta-model recording the meta-feature matrix it was scored on,
    so a test can assert predict_stacked builds it correctly."""

    def __init__(self, proba_positive_class):
        self._proba_positive_class = np.asarray(proba_positive_class)
        self.seen_meta_features = None

    def predict_proba(self, meta_features):
        self.seen_meta_features = meta_features
        negative = 1 - self._proba_positive_class
        return np.column_stack([negative, self._proba_positive_class])


def test_predict_stacked_builds_meta_features_from_base_model_probas():
    base_models = [_FakeModel([0.8, 0.2]), _FakeModel([0.4, 0.6])]
    meta_model = _FakeMetaModel([0.5, 0.5])

    predict_stacked(base_models, meta_model, X=None)

    assert meta_model.seen_meta_features.tolist() == [[0.8, 0.4], [0.2, 0.6]]


def test_predict_stacked_uses_meta_models_own_probability():
    base_models = [_FakeModel([0.8, 0.2])]
    meta_model = _FakeMetaModel([0.1, 0.9])

    label, proba = predict_stacked(base_models, meta_model, X=None)

    assert proba.tolist() == [0.1, 0.9]
    assert label.tolist() == [0, 1]


def test_predict_stacked_uses_given_threshold_instead_of_point_five():
    base_models = [_FakeModel([0.8, 0.2])]
    meta_model = _FakeMetaModel([0.3, 0.3])

    label, proba = predict_stacked(base_models, meta_model, X=None, threshold=0.2)

    assert label.tolist() == [1, 1]


def test_select_optimal_threshold_finds_a_perfectly_separating_threshold():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9])

    threshold = select_optimal_threshold(y_true, y_proba)
    label = (y_proba >= threshold).astype(int)

    assert f1_score(y_true, label) == 1.0


def test_select_optimal_threshold_beats_point_five_when_it_is_suboptimal():
    # All 3 positives score just under 0.5; a fixed 0.5 threshold misses
    # all of them (F1=0), but a lower threshold recovers them perfectly.
    y_true = np.array([0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.45, 0.46, 0.47])

    threshold = select_optimal_threshold(y_true, y_proba)
    label = (y_proba >= threshold).astype(int)

    assert f1_score(y_true, label) == 1.0
    assert threshold < 0.45


def test_predict_seed_ensemble_averages_across_ensembles():
    ensemble_a = ([_FakeModel([0.8, 0.2])], _FakeMetaModel([0.9, 0.1]))
    ensemble_b = ([_FakeModel([0.8, 0.2])], _FakeMetaModel([0.7, 0.3]))

    label, proba = predict_seed_ensemble([ensemble_a, ensemble_b], X=None)

    assert proba.tolist() == pytest.approx([0.8, 0.2])


def test_predict_seed_ensemble_thresholds_at_point_five():
    ensemble_a = ([_FakeModel([0.9, 0.4])], _FakeMetaModel([0.9, 0.4]))
    ensemble_b = ([_FakeModel([0.9, 0.4])], _FakeMetaModel([0.9, 0.4]))

    label, proba = predict_seed_ensemble([ensemble_a, ensemble_b], X=None)

    assert label.tolist() == [1, 0]


def test_predict_seed_ensemble_single_seed_matches_its_own_proba():
    ensemble_a = ([_FakeModel([0.3, 0.7])], _FakeMetaModel([0.3, 0.7]))

    label, proba = predict_seed_ensemble([ensemble_a], X=None)

    assert proba.tolist() == [0.3, 0.7]
    assert label.tolist() == [0, 1]


def test_predict_stacked_with_proba_fns_builds_meta_features_from_extractors():
    fitted_base_models = {"a": _FakeModel([0.8, 0.2]), "b": _FakeModel([0.4, 0.6])}
    proba_fns = {
        "a": lambda m, X: m.predict_proba(X)[:, 1],
        "b": lambda m, X: m.predict_proba(X)[:, 1],
    }
    meta_model = _FakeMetaModel([0.5, 0.5])

    predict_stacked_with_proba_fns(fitted_base_models, proba_fns, meta_model, X=None)

    assert meta_model.seen_meta_features.tolist() == [[0.8, 0.4], [0.2, 0.6]]


def test_predict_stacked_with_proba_fns_never_calls_predict_proba():
    # The whole reason this function exists: a model fit with a custom
    # training objective (see build_xgboost_focal/build_lightgbm_focal)
    # can't be trusted to expose probabilities via predict_proba --
    # LightGBM's sklearn wrapper returns raw scores instead in that
    # case. Only the per-model proba_fns extractor may be used.
    class _MarginOnlyModel:
        def predict_proba(self, X):
            raise AssertionError("predict_proba should not be called")

    fitted_base_models = {"a": _MarginOnlyModel()}
    proba_fns = {"a": lambda m, X: np.array([0.7, 0.3])}
    meta_model = _FakeMetaModel([0.5, 0.5])

    predict_stacked_with_proba_fns(fitted_base_models, proba_fns, meta_model, X=None)

    assert meta_model.seen_meta_features.tolist() == [[0.7], [0.3]]


def test_predict_seed_ensemble_with_proba_fns_averages_across_ensembles():
    proba_fns = {"a": lambda m, X: m.predict_proba(X)[:, 1]}
    ensemble_a = ({"a": _FakeModel([0.8, 0.2])}, _FakeMetaModel([0.9, 0.1]))
    ensemble_b = ({"a": _FakeModel([0.8, 0.2])}, _FakeMetaModel([0.7, 0.3]))

    label, proba = predict_seed_ensemble_with_proba_fns(
        [ensemble_a, ensemble_b], proba_fns, X=None
    )

    assert proba.tolist() == pytest.approx([0.8, 0.2])


def _focal_loss_reference(x, y, gamma, alpha):
    """Independent (non-src) focal loss value, used only to numerically
    verify focal_loss_grad_analytical via finite differences."""
    p = 1.0 / (1.0 + np.exp(-x))
    p = np.clip(p, 1e-7, 1 - 1e-7)
    pt = np.where(y == 1, p, 1 - p)
    at = np.where(y == 1, alpha, 1 - alpha)
    return -at * (1 - pt) ** gamma * np.log(pt)


def test_focal_loss_grad_analytical_matches_finite_difference():
    rng = np.random.default_rng(0)
    x = rng.uniform(-6, 6, size=500)
    y = rng.integers(0, 2, size=500)
    gamma, alpha, eps = 2.0, 0.25, 1e-4

    analytical = focal_loss_grad_analytical(x, y, gamma, alpha)
    numerical = (
        _focal_loss_reference(x + eps, y, gamma, alpha)
        - _focal_loss_reference(x - eps, y, gamma, alpha)
    ) / (2 * eps)

    assert np.max(np.abs(analytical - numerical)) < 1e-4


def test_compute_focal_alpha_balanced_classes():
    y = pd.Series([0, 0, 1, 1])

    assert compute_focal_alpha(y) == pytest.approx(0.5)


def test_compute_focal_alpha_upweights_the_minority_class():
    # 1 negative out of 4 rows -- alpha should equal its share (0.25),
    # matching this project's actual class balance (positive is the
    # majority, unlike the focal loss paper's detection setting).
    y = pd.Series([0, 1, 1, 1])

    assert compute_focal_alpha(y) == pytest.approx(0.25)
