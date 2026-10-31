from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from name_that_llm.experiment_001 import (  # noqa: E402
    build_pipeline,
    run_experiment_001,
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
    assignments = build_fold_assignments(frame)
    save_fold_assignments(assignments, fold_path)
    write_fold_metadata(frame, fold_path)
    return fold_path


def test_pipeline_uses_the_approved_configuration() -> None:
    pipeline = build_pipeline()
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    assert vectorizer.analyzer == "char"
    assert vectorizer.ngram_range == (2, 5)
    assert vectorizer.lowercase is False
    assert vectorizer.strip_accents is None
    assert vectorizer.sublinear_tf is True
    assert vectorizer.norm == "l2"
    assert vectorizer.use_idf is True
    assert classifier.C == 1.0
    assert classifier.max_iter == 2000
    assert classifier.solver == "lbfgs"
    assert classifier.class_weight == "balanced"


def test_oof_coverage_probabilities_metrics_and_fold_local_vectorizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = synthetic_training_frame()
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        temp_path = Path(temp_dir)
        fold_path = prepare_fold_files(frame, temp_path)
        _, splits = load_fold_assignments(fold_path, frame)
        fit_texts: list[list[str]] = []
        original_fit_transform = TfidfVectorizer.fit_transform

        def recording_fit_transform(
            vectorizer: TfidfVectorizer, raw_documents: object, y: object = None
        ) -> object:
            docs = list(raw_documents)  # type: ignore[arg-type]
            fit_texts.append(docs)
            return original_fit_transform(vectorizer, docs, y)

        monkeypatch.setattr(
            TfidfVectorizer, "fit_transform", recording_fit_transform
        )
        oof, summary = run_experiment_001(frame, fold_path)

        assert len(oof) == len(frame)
        assert oof.id.tolist() == frame.id.tolist()
        assert oof.id.is_unique
        assert oof.y_pred.notna().all()
        assert oof.fold.notna().all()
        assert oof.fold.value_counts().sort_index().to_dict() == {
            fold: len(valid_idx) for fold, (_, valid_idx) in enumerate(splits)
        }
        assert len(fit_texts) == 5
        for fold_number, (train_idx, valid_idx) in enumerate(splits):
            assert set(fit_texts[fold_number]) == set(frame.iloc[train_idx].text)
            assert set(fit_texts[fold_number]).isdisjoint(
                set(frame.iloc[valid_idx].text)
            )
            assert set(frame.iloc[train_idx].model) == set(TARGET_LABELS)
            assert set(frame.iloc[valid_idx].model) == set(TARGET_LABELS)

        probability_columns = [f"prob__{label}" for label in TARGET_LABELS]
        assert all(column in oof.columns for column in probability_columns)
        probabilities = oof[probability_columns].to_numpy()
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        assert summary["validation"]["class_order"] == list(TARGET_LABELS)
        assert len(summary["fold_metrics"]) == 5
        assert len(summary["overall_oof"]["confusion_matrix"]) == 18
        assert len(summary["overall_oof"]["per_class_recall"]) == 18
        assert summary["mean_fold_balanced_accuracy"] >= 0.0
        assert summary["std_fold_balanced_accuracy_sample"] >= 0.0


def test_experiment_artifacts_are_created_and_reloadable() -> None:
    frame = synthetic_training_frame()
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        temp_path = Path(temp_dir)
        fold_path = prepare_fold_files(frame, temp_path)
        oof, summary = run_experiment_001(frame, fold_path)
        oof_path, metrics_path = save_experiment_artifacts(
            oof, summary, temp_path / "outputs" / "exp001"
        )
        saved_oof = pd.read_csv(oof_path)
        saved_summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert len(saved_oof) == len(frame)
        assert saved_oof.id.is_unique
        assert saved_summary["experiment_id"] == "EXP-001"
