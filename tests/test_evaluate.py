"""Tests for src/evaluate.py, including the metric formula itself."""

from src.evaluate import combined_score


def test_combined_score_perfect_predictions():
    y_true = [0, 1, 0, 1]
    y_pred_label = [0, 1, 0, 1]
    y_pred_proba = [0.01, 0.99, 0.02, 0.98]

    scores = combined_score(y_true, y_pred_label, y_pred_proba)

    assert scores["f1"] == 1.0
    assert scores["auc"] == 1.0
    assert scores["final_score"] == 1.0


def test_combined_score_matches_official_weights_by_hand():
    # F1 = 0.5 (1 TP, 1 FP, 1 FN out of 4), AUC computed separately;
    # final_score must equal 0.60 * F1 + 0.40 * AUC exactly.
    y_true = [0, 1, 0, 1]
    y_pred_label = [1, 1, 0, 0]
    y_pred_proba = [0.6, 0.9, 0.3, 0.4]

    scores = combined_score(y_true, y_pred_label, y_pred_proba)

    expected = 0.60 * scores["f1"] + 0.40 * scores["auc"]
    assert scores["final_score"] == expected
