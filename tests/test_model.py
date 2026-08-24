"""Tests for src/model.py.

`predict_ensemble` and `predict_stacked` are tested: they're the
deterministic pieces of plumbing in this module (averaging/blending +
thresholding on known inputs). The `build_*` functions and
`fit_stacking_ensemble` (which fits real models via GroupKFold) just wire
hyperparameters or a CV loop around a constructor and are covered by the
evaluation metric / notebooks, not unit tests (see
structuring-ml-projects: don't unit-test model quality itself).
"""

import numpy as np
import pytest

from src.model import predict_ensemble, predict_stacked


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
