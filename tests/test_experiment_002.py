from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from name_that_llm.experiment_002 import (  # noqa: E402
    build_pipeline,
    run_experiment_002,
    save_experiment_artifacts,
)
from name_that_llm.validation import (  # noqa: E402
    TARGET_LABELS,
    build_fold_assignments,
    load_fold_assignments,
    save_fold_assignments,
    write_fold_metadata,
)


def synthetic_training_frame() -> pd.DataFrame:
    rows = []
    for prompt_number in range(5):
        for label_number, label in enumerate(TARGET_LABELS):
            rows.append(
                {
                    "id": f"sample-{prompt_number}-{label_number}",
                    "prompt_id": f"prompt-{prompt_number}",
                    "text": (
                        f"AUTHORSTYLE_{label} prompt={prompt_number} "
                        f"sample={label_number} unicode—punctuation"
                    ),
                    "model": label,
                }
            )
    return pd.DataFrame(rows)


def prepare_fold_files(frame: pd.DataFrame, folder: Path) -> Path:
    fold_path = folder / "folds.csv"
    save_fold_assignments(build_fold_assignments(frame), fold_path)
    write_fold_metadata(frame, fold_path)
    return fold_path


def test_pipeline_uses_approved_word_configuration() -> None:
    pipeline = build_pipeline()
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    assert vectorizer.analyzer == "word"
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.lowercase is False
    assert vectorizer.strip_accents is None
    assert vectorizer.token_pattern == r"(?u)\b\w\w+\b"
    assert vectorizer.min_df == 2
    assert vectorizer.max_features is None
    assert vectorizer.sublinear_tf is True
    assert vectorizer.norm == "l2"
    assert classifier.C == 1.0
    assert classifier.max_iter == 2000
    assert classifier.solver == "lbfgs"
    assert classifier.class_weight == "balanced"


def test_oof_coverage_probability_alignment_and_fold_local_vectorizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = synthetic_training_frame()
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        temp_path = Path(temp_dir)
        fold_path = prepare_fold_files(frame, temp_path)
        assignments, splits = load_fold_assignments(fold_path, frame)
        fit_texts: list[list[str]] = []
        original_fit_transform = TfidfVectorizer.fit_transform

        def recording_fit_transform(
            vectorizer: TfidfVectorizer, raw_documents: object, y: object = None
        ) -> object:
            documents = list(raw_documents)  # type: ignore[arg-type]
            fit_texts.append(documents)
            return original_fit_transform(vectorizer, documents, y)

        monkeypatch.setattr(TfidfVectorizer, "fit_transform", recording_fit_transform)
        oof, summary = run_experiment_002(frame, fold_path)

        assert len(oof) == len(frame)
        assert oof.id.tolist() == frame.id.tolist()
        assert oof.id.is_unique
        assert oof.y_pred.notna().all()
        assert set(oof.y_pred).issubset(set(TARGET_LABELS))
        assert oof.fold.value_counts().sort_index().to_dict() == {
            fold: len(valid_idx) for fold, (_, valid_idx) in enumerate(splits)
        }
        expected_folds = assignments.sort_values("row_index")["fold"].to_numpy()
        np.testing.assert_array_equal(oof.fold.to_numpy(), expected_folds)
        assert len(fit_texts) == 5
        for fold_number, (train_idx, valid_idx) in enumerate(splits):
            assert set(fit_texts[fold_number]) == set(frame.iloc[train_idx].text)
            assert set(fit_texts[fold_number]).isdisjoint(
                set(frame.iloc[valid_idx].text)
            )

        probability_columns = [f"prob__{label}" for label in TARGET_LABELS]
        assert [c for c in oof.columns if c.startswith("prob__")] == probability_columns
        probabilities = oof[probability_columns].to_numpy()
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        assert summary["experiment_id"] == "EXP-002"
        assert summary["validation"]["class_order"] == list(TARGET_LABELS)
        assert len(summary["fold_metrics"]) == 5
        assert all(item["vocabulary_size"] > 0 for item in summary["fold_metrics"])
        assert len(summary["overall_oof"]["confusion_matrix"]) == 18
        assert len(summary["overall_oof"]["per_class_recall"]) == 18


def test_artifacts_are_created_and_reloadable() -> None:
    frame = synthetic_training_frame()
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        temp_path = Path(temp_dir)
        fold_path = prepare_fold_files(frame, temp_path)
        oof, summary = run_experiment_002(frame, fold_path)
        oof_path, metrics_path = save_experiment_artifacts(
            oof, summary, temp_path / "outputs" / "exp002"
        )
        saved_oof = pd.read_csv(oof_path)
        saved_summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert len(saved_oof) == len(frame)
        assert saved_oof.id.is_unique
        assert saved_summary["experiment_id"] == "EXP-002"

        y_true = saved_oof.y_true.to_numpy()
        y_pred = saved_oof.y_pred.to_numpy()
        overall_recalls = recall_score(
            y_true, y_pred, labels=TARGET_LABELS, average=None, zero_division=0
        )
        overall = saved_summary["overall_oof"]
        assert overall["labels"] == list(TARGET_LABELS)
        assert overall["balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(y_true, y_pred)
        )
        assert overall["balanced_accuracy"] == pytest.approx(
            float(np.mean(overall_recalls))
        )
        assert overall["macro_f1"] == pytest.approx(
            f1_score(
                y_true,
                y_pred,
                labels=TARGET_LABELS,
                average="macro",
                zero_division=0,
            )
        )
        assert overall["per_class_recall"] == pytest.approx(
            dict(zip(TARGET_LABELS, overall_recalls.tolist()))
        )
        np.testing.assert_array_equal(
            overall["confusion_matrix"],
            confusion_matrix(y_true, y_pred, labels=TARGET_LABELS),
        )

        fold_scores = []
        for fold_number, fold_metrics in enumerate(saved_summary["fold_metrics"]):
            fold_mask = saved_oof.fold.to_numpy() == fold_number
            fold_y_true = y_true[fold_mask]
            fold_y_pred = y_pred[fold_mask]
            fold_recalls = recall_score(
                fold_y_true,
                fold_y_pred,
                labels=TARGET_LABELS,
                average=None,
                zero_division=0,
            )
            fold_ba = float(np.mean(fold_recalls))
            fold_scores.append(fold_ba)
            assert fold_metrics["balanced_accuracy"] == pytest.approx(fold_ba)
            assert fold_metrics["macro_f1"] == pytest.approx(
                f1_score(
                    fold_y_true,
                    fold_y_pred,
                    labels=TARGET_LABELS,
                    average="macro",
                    zero_division=0,
                )
            )
            assert fold_metrics["per_class_recall"] == pytest.approx(
                dict(zip(TARGET_LABELS, fold_recalls.tolist()))
            )
            np.testing.assert_array_equal(
                fold_metrics["confusion_matrix"],
                confusion_matrix(fold_y_true, fold_y_pred, labels=TARGET_LABELS),
            )
        assert saved_summary["mean_fold_balanced_accuracy"] == pytest.approx(
            np.mean(fold_scores)
        )
        assert saved_summary["std_fold_balanced_accuracy_sample"] == pytest.approx(
            np.std(fold_scores, ddof=1)
        )


def test_runner_rejects_unexpected_labels() -> None:
    frame = synthetic_training_frame()
    frame.loc[0, "model"] = "unknown-model"
    with pytest.raises(ValueError, match="official class set"):
        run_experiment_002(frame, "unused-folds.csv")
