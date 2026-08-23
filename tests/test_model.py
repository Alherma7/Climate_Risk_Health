"""Tests for src/model.py.

Only `predict_ensemble` is tested: it's the one deterministic piece of
plumbing in this module (averaging + thresholding on known inputs). The
`build_*` functions just wire hyperparameters into a constructor and are
covered by the evaluation metric / notebooks, not unit tests (see
structuring-ml-projects: don't unit-test model quality itself).
"""

import numpy as np
import pytest

from src.model import predict_ensemble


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
