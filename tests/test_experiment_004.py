from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm import experiment_004  # noqa: E402
from name_that_llm.experiment_004 import (  # noqa: E402
    build_pipeline,
    run_experiment_004,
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pipeline_configuration_and_sparse_normalized_output() -> None:
    pipeline = build_pipeline()
    union = pipeline.named_steps["features"]
    branches = dict(union.transformer_list)
    char = branches["char"]
    word = branches["word"]
    svc = pipeline.named_steps["classifier"]

    assert isinstance(union, experiment_004.FeatureUnion)
    assert union.transformer_weights is None
    assert char.analyzer == "char"
    assert char.ngram_range == (2, 5)
    assert char.lowercase is False
    assert char.strip_accents is None
    assert char.sublinear_tf is True
    assert char.norm == "l2"
    assert word.analyzer == "word"
    assert word.ngram_range == (1, 2)
    assert word.lowercase is False
    assert word.strip_accents is None
    assert word.tokenizer is None
    assert word.token_pattern == TfidfVectorizer().token_pattern
    assert word.min_df == 2
    assert word.max_features is None
    assert word.sublinear_tf is True
    assert word.norm == "l2"
    assert pipeline.named_steps["normalize"].norm == "l2"

    params = svc.get_params()
    assert params["C"] == 1.0
    assert params["class_weight"] == "balanced"
    assert params["penalty"] == "l2"
    assert params["loss"] == "squared_hinge"
    assert params["dual"] is True
    assert params["tol"] == 1e-4
    assert params["multi_class"] == "ovr"
    assert params["fit_intercept"] is True
    assert params["intercept_scaling"] == 1.0
    assert params["max_iter"] == 10_000
    assert params["random_state"] == 42

    frame = synthetic_training_frame()
    combined = pipeline[:-1].fit_transform(frame.text.to_numpy(), frame.model.to_numpy())
    assert sparse.issparse(combined)
    np.testing.assert_allclose(
        np.sqrt(np.asarray(combined.multiply(combined).sum(axis=1)).ravel()),
        1.0,
        atol=1e-6,
    )


def test_fold_local_fit_decision_score_alignment_and_warning_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = synthetic_training_frame()
    reports_dir = REPO_ROOT / "reports"
    canonical_paths = [
        reports_dir / "validation_folds_5_seed42.csv",
        reports_dir / "validation_folds_5_seed42.json",
    ]
    canonical_hashes = {path: sha256(path) for path in canonical_paths if path.is_file()}
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        temp_path = Path(temp_dir)
        fold_path = prepare_fold_files(frame, temp_path)
        metadata_path = fold_path.with_suffix(".json")
        fold_hash_before = sha256(fold_path)
        assignments, splits = load_fold_assignments(fold_path, frame)

        import name_that_llm.validation as validation

        def reject_fold_generation(*args: object, **kwargs: object) -> object:
            raise AssertionError("experiment unexpectedly regenerated fold assignments")

        monkeypatch.setattr(validation, "build_fold_assignments", reject_fold_generation)
        loader_calls: list[Path] = []
        original_loader = experiment_004.load_fold_assignments

        def recording_loader(path: str | Path, *args: object, **kwargs: object):
            loader_calls.append(Path(path))
            return original_loader(path, *args, **kwargs)

        monkeypatch.setattr(experiment_004, "load_fold_assignments", recording_loader)

        vectorizer_fit_calls: list[tuple[str, list[str]]] = []
        original_vectorizer_fit = TfidfVectorizer.fit_transform

        def recording_vectorizer_fit(
            vectorizer: TfidfVectorizer, raw_documents: object, y: object = None
        ) -> object:
            documents = list(raw_documents)  # type: ignore[arg-type]
            vectorizer_fit_calls.append((vectorizer.analyzer, documents))
            return original_vectorizer_fit(vectorizer, documents, y)

        monkeypatch.setattr(TfidfVectorizer, "fit_transform", recording_vectorizer_fit)

        original_svc_fit = LinearSVC.fit
        svc_fit_calls = 0

        def warning_once_fit(classifier: LinearSVC, X: object, y: object):
            nonlocal svc_fit_calls
            result = original_svc_fit(classifier, X, y)
            svc_fit_calls += 1
            if svc_fit_calls == 1:
                warnings.warn("simulated convergence warning", ConvergenceWarning)
            return result

        monkeypatch.setattr(LinearSVC, "fit", warning_once_fit)
        oof, summary = run_experiment_004(
            frame, fold_path, metadata_path=metadata_path
        )

        assert loader_calls == [fold_path]
        assert sha256(fold_path) == fold_hash_before
        assert len(vectorizer_fit_calls) == 2 * len(splits)
        for fold_number, (train_idx, valid_idx) in enumerate(splits):
            branch_calls = vectorizer_fit_calls[2 * fold_number : 2 * fold_number + 2]
            assert [analyzer for analyzer, _ in branch_calls] == ["char", "word"]
            expected_train_texts = set(frame.iloc[train_idx].text)
            expected_valid_texts = set(frame.iloc[valid_idx].text)
            for _, fit_texts in branch_calls:
                assert set(fit_texts) == expected_train_texts
                assert set(fit_texts).isdisjoint(expected_valid_texts)

        assert len(oof) == len(frame)
        assert oof.id.tolist() == frame.id.tolist()
        assert oof.id.is_unique
        assert oof.prompt_id.tolist() == frame.prompt_id.tolist()
        assert oof.y_true.tolist() == frame.model.tolist()
        np.testing.assert_array_equal(
            oof.fold.to_numpy(), assignments.sort_values("row_index").fold.to_numpy()
        )
        assert set(oof.y_pred).issubset(set(TARGET_LABELS))
        decision_columns = [f"decision__{label}" for label in TARGET_LABELS]
        assert [column for column in oof if column.startswith("decision__")] == decision_columns
        assert not any(column.startswith("prob__") for column in oof)
        scores = oof[decision_columns].to_numpy()
        assert np.isfinite(scores).all()
        predicted_from_scores = np.asarray(TARGET_LABELS)[np.argmax(scores, axis=1)]
        np.testing.assert_array_equal(predicted_from_scores, oof.y_pred.to_numpy())
        assert summary["prediction_scores"]["type"].startswith("raw uncalibrated")
        assert summary["prediction_scores"]["shape"] == [len(frame), len(TARGET_LABELS)]
        assert summary["prediction_scores"]["class_order"] == list(TARGET_LABELS)
        assert len(summary["fold_metrics"]) == 5
        assert all("n_iter" in fold for fold in summary["fold_metrics"])
        assert summary["convergence"]["warning_count"] == 1
        assert summary["fold_metrics"][0]["convergence_warnings"] == [
            "simulated convergence warning"
        ]
        assert summary["fold_metrics"][0]["converged_without_warning"] is False

    for path, original_hash in canonical_hashes.items():
        assert sha256(path) == original_hash


def test_canonical_fold_artifacts_load_with_expected_protocol_when_available() -> None:
    train_path = REPO_ROOT / "data" / "train.csv"
    fold_path = REPO_ROOT / "reports" / "validation_folds_5_seed42.csv"
    metadata_path = REPO_ROOT / "reports" / "validation_folds_5_seed42.json"
    if not (train_path.is_file() and fold_path.is_file() and metadata_path.is_file()):
        pytest.skip("local training data and canonical fold artifacts are unavailable")

    train = pd.read_csv(train_path)
    assignments, splits = load_fold_assignments(fold_path, train)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["splitter"] == {
        "name": "StratifiedGroupKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": 42,
    }
    assert metadata["target_column"] == "model"
    assert metadata["grouping_column"] == "prompt_id"
    assert len(assignments) == len(train)
    assert len(splits) == 5
    for train_idx, valid_idx in splits:
        assert set(train.iloc[train_idx].model) == set(TARGET_LABELS)
        assert set(train.iloc[valid_idx].model) == set(TARGET_LABELS)
        assert set(train.iloc[train_idx].prompt_id).isdisjoint(
            set(train.iloc[valid_idx].prompt_id)
        )


def test_reloaded_artifacts_have_independently_recalculated_metrics() -> None:
    frame = synthetic_training_frame()
    reports_dir = REPO_ROOT / "reports"
    protected_paths = [
        reports_dir / "validation_folds_5_seed42.csv",
        reports_dir / "validation_folds_5_seed42.json",
        REPO_ROOT / "outputs" / "exp001" / "oof_predictions.csv",
        REPO_ROOT / "outputs" / "exp001" / "metrics.json",
        REPO_ROOT / "outputs" / "exp002" / "oof_predictions.csv",
        REPO_ROOT / "outputs" / "exp002" / "metrics.json",
        REPO_ROOT / "outputs" / "exp003" / "oof_predictions.csv",
        REPO_ROOT / "outputs" / "exp003" / "metrics.json",
    ]
    original_hashes = {path: sha256(path) for path in protected_paths if path.is_file()}
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        temp_path = Path(temp_dir)
        fold_path = prepare_fold_files(frame, temp_path)
        oof, summary = run_experiment_004(frame, fold_path)
        oof_path, metrics_path = save_experiment_artifacts(
            oof, summary, temp_path / "outputs" / "exp004"
        )
        saved_oof = pd.read_csv(oof_path)
        saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        y_true = saved_oof.y_true.to_numpy()
        y_pred = saved_oof.y_pred.to_numpy()
        recalls = recall_score(
            y_true, y_pred, labels=TARGET_LABELS, average=None, zero_division=0
        )
        pooled = saved_metrics["overall_oof"]
        assert pooled["balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(y_true, y_pred)
        )
        assert pooled["balanced_accuracy"] == pytest.approx(float(np.mean(recalls)))
        assert pooled["macro_f1"] == pytest.approx(
            f1_score(
                y_true,
                y_pred,
                labels=TARGET_LABELS,
                average="macro",
                zero_division=0,
            )
        )
        assert pooled["per_class_recall"] == pytest.approx(
            dict(zip(TARGET_LABELS, recalls.tolist()))
        )
        np.testing.assert_array_equal(
            pooled["confusion_matrix"],
            confusion_matrix(y_true, y_pred, labels=TARGET_LABELS),
        )

        fold_scores = []
        for fold_number, fold_metrics in enumerate(saved_metrics["fold_metrics"]):
            mask = saved_oof.fold.to_numpy() == fold_number
            fold_y = y_true[mask]
            fold_pred = y_pred[mask]
            fold_recalls = recall_score(
                fold_y, fold_pred, labels=TARGET_LABELS, average=None, zero_division=0
            )
            fold_ba = float(np.mean(fold_recalls))
            fold_scores.append(fold_ba)
            assert fold_metrics["balanced_accuracy"] == pytest.approx(fold_ba)
            assert fold_metrics["macro_f1"] == pytest.approx(
                f1_score(
                    fold_y,
                    fold_pred,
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
                confusion_matrix(fold_y, fold_pred, labels=TARGET_LABELS),
            )
        assert saved_metrics["mean_fold_balanced_accuracy"] == pytest.approx(
            np.mean(fold_scores)
        )
        assert saved_metrics["std_fold_balanced_accuracy_sample"] == pytest.approx(
            np.std(fold_scores, ddof=1)
        )

    for path, original_hash in original_hashes.items():
        assert sha256(path) == original_hash
