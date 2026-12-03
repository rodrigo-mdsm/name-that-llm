import pandas as pd
import pytest

from name_that_llm.error_analysis import align_oof, class_metrics, paired_outcomes, transition_counts


LABELS = ["a", "b"]


def _frame(ids=(1, 2), truths=("a", "b"), preds=("a", "a")):
    return pd.DataFrame({"id": ids, "prompt_id": ["p1", "p2"], "fold": [0, 1], "y_true": truths, "y_pred": preds})


def test_align_oof_uses_id_and_rejects_different_truth_or_duplicate_ids():
    left = _frame()
    right = left.iloc[::-1].reset_index(drop=True).copy()
    right["y_pred"] = ["a", "a"]
    aligned_left, aligned_right = align_oof(left, right, LABELS)
    assert aligned_left.id.tolist() == aligned_right.id.tolist() == [1, 2]
    with pytest.raises(ValueError, match="y_true"):
        align_oof(left, _frame(truths=("b", "a")), LABELS)
    with pytest.raises(ValueError, match="unique"):
        align_oof(_frame(ids=(1, 1)), left, LABELS)


def test_class_metrics_uses_requested_class_order_and_support():
    result = class_metrics(["a", "a", "b"], ["a", "b", "b"], ["b", "a"])
    assert result.index.tolist() == ["b", "a"]
    assert result.loc["b", "support"] == 1
    assert result.loc["a", "recall"] == pytest.approx(0.5)
    assert result.loc["a", "f1"] == pytest.approx(2 / 3)


def test_paired_outcomes_and_transition_counts():
    counts = paired_outcomes(["a", "a", "b", "b"], ["b", "a", "a", "b"], ["a", "b", "a", "b"])
    assert counts == {
        "corrected": 1, "regressed": 1, "wrong_both": 1, "correct_both": 1,
        "baseline_only_correct": 1, "candidate_only_correct": 1,
    }
    transitions = transition_counts(["a"], ["b"], ["a"])
    assert transitions.iloc[0].to_dict() == {"y_true": "a", "before": "b", "after": "a", "count": 1}
