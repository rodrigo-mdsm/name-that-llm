from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm import experiment_006  # noqa: E402
from name_that_llm.experiment_006 import (  # noqa: E402
    build_pipeline,
    run_experiment_006,
    save_artifacts,
)
from name_that_llm.stylometry import (  # noqa: E402
    FEATURE_NAMES,
    extract_feature_matrix,
    extract_features,
)
from name_that_llm.validation import (  # noqa: E402
    TARGET_LABELS,
    build_fold_assignments,
    calculate_metrics,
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
                    "id": f"id-{prompt_number}-{label_number}",
                    "prompt_id": f"prompt-{prompt_number}",
                    "text": (
                        f"style_{label} prompt={prompt_number} count={label_number} "
                        "punctuation—unicode!"
                    ),
                    "model": label,
                }
            )
    return pd.DataFrame(rows)


def make_fold_artifacts(frame: pd.DataFrame, folder: Path) -> Path:
    fold_path = folder / "folds.csv"
    save_fold_assignments(build_fold_assignments(frame), fold_path)
    write_fold_metadata(frame, fold_path)
    return fold_path


def test_pipeline_uses_standard_scaler_and_required_logistic_configuration() -> None:
    pipeline = build_pipeline()
    assert [name for name, _ in pipeline.steps] == ["scaler", "classifier"]
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    assert isinstance(scaler, StandardScaler)
    assert scaler.with_mean is True and scaler.with_std is True
    assert isinstance(classifier, LogisticRegression)
    assert classifier.C == 1.0
    assert classifier.max_iter == 2000
    assert classifier.solver == "lbfgs"
    assert classifier.class_weight == "balanced"


def test_feature_matrix_is_text_only_fixed_order_and_30_columns() -> None:
    frame = synthetic_training_frame()
    matrix = extract_feature_matrix(frame["text"].to_numpy())
    assert len(FEATURE_NAMES) == 30
    assert matrix.shape == (len(frame), 30)
    np.testing.assert_array_equal(
        matrix[0],
        np.asarray(list(extract_features(frame.text.iloc[0]).values())),
    )
    assert np.isfinite(matrix).all()


def test_canonical_folds_match_provenance_without_modification() -> None:
    fold_path = REPO_ROOT / "reports" / "validation_folds_5_seed42.csv"
    metadata_path = fold_path.with_suffix(".json")
    expected_hash = "8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de"
    expected_source_fingerprint = (
        "c4c2ef0ac11bf655ede2a7ef00bdf58a18c5b5f1b656a0f2c46c94b945f2dbc5"
    )
    original_bytes = fold_path.read_bytes()
    original_metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(original_metadata_bytes)
    assignments = pd.read_csv(fold_path)

    assert hashlib.sha256(original_bytes).hexdigest() == expected_hash
    assert metadata["fold_csv_sha256"] == expected_hash
    assert metadata["splitter"] == {
        "name": "StratifiedGroupKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": 42,
    }
    assert metadata["target_column"] == "model"
    assert metadata["grouping_column"] == "prompt_id"
    assert metadata["source_data_fingerprint"] == expected_source_fingerprint
    assert metadata["source_row_count"] == 2699
    assert metadata["official_class_labels"] == list(TARGET_LABELS)
    assert assignments.fold.nunique() == 5
    assert assignments.fold.value_counts().sort_index().tolist() == [
        539,
        540,
        540,
        540,
        540,
    ]
    assert assignments.id.is_unique
    assert fold_path.read_bytes() == original_bytes
    assert metadata_path.read_bytes() == original_metadata_bytes


def test_fold_local_scaler_canonical_folds_oof_metrics_and_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as folder:
        temp_path = Path(folder)
        fold_path = make_fold_artifacts(frame, temp_path)
        original_fold_bytes = fold_path.read_bytes()
        assignments, splits = load_fold_assignments(fold_path, frame)
        feature_matrix = extract_feature_matrix(frame.text.to_numpy())
        original_fit = StandardScaler.fit
        scaler_fit_matrices: list[np.ndarray] = []

        def recording_fit(scaler, values, y=None, sample_weight=None):
            scaler_fit_matrices.append(np.asarray(values).copy())
            return original_fit(scaler, values, y=y, sample_weight=sample_weight)

        monkeypatch.setattr(StandardScaler, "fit", recording_fit)
        original_predict_proba = LogisticRegression.predict_proba
        raw_probabilities_by_fold: list[tuple[np.ndarray, np.ndarray]] = []

        def recording_predict_proba(classifier, values):
            result = original_predict_proba(classifier, values)
            raw_probabilities_by_fold.append(
                (np.asarray(classifier.classes_).copy(), np.asarray(result).copy())
            )
            return result

        monkeypatch.setattr(
            LogisticRegression, "predict_proba", recording_predict_proba
        )
        texts_seen: list[list[str]] = []
        original_extract = experiment_006.extract_feature_matrix

        def recording_extract(texts):
            received = list(texts)
            texts_seen.append(received)
            return original_extract(received)

        monkeypatch.setattr(experiment_006, "extract_feature_matrix", recording_extract)
        oof, metrics = run_experiment_006(frame, fold_path)

        assert texts_seen == [frame.text.tolist()]
        assert len(scaler_fit_matrices) == 5
        assert len(raw_probabilities_by_fold) == 5
        for fold_number, (train_idx, valid_idx) in enumerate(splits):
            np.testing.assert_array_equal(
                scaler_fit_matrices[fold_number], feature_matrix[train_idx]
            )
            assert set(frame.iloc[train_idx].prompt_id).isdisjoint(
                set(frame.iloc[valid_idx].prompt_id)
            )
            assert set(frame.iloc[train_idx].model) == set(TARGET_LABELS)
            assert set(frame.iloc[valid_idx].model) == set(TARGET_LABELS)

        assert fold_path.read_bytes() == original_fold_bytes
        assert len(oof) == len(frame)
        assert oof.id.tolist() == frame.id.tolist()
        assert oof.id.is_unique and oof.y_pred.notna().all()
        assert oof.fold.tolist() == assignments.sort_values("row_index").fold.tolist()
        probability_columns = [f"prob__{label}" for label in TARGET_LABELS]
        probabilities = oof[probability_columns].to_numpy()
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        for fold_number, (_, valid_idx) in enumerate(splits):
            fitted_classes, raw_probabilities = raw_probabilities_by_fold[fold_number]
            expected_aligned = np.zeros((len(valid_idx), len(TARGET_LABELS)))
            class_to_column = {
                label: column for column, label in enumerate(TARGET_LABELS)
            }
            for source_column, label in enumerate(fitted_classes):
                expected_aligned[:, class_to_column[label]] = raw_probabilities[
                    :, source_column
                ]
            np.testing.assert_allclose(
                oof.loc[valid_idx, probability_columns].to_numpy(), expected_aligned
            )
        assert metrics["validation"]["class_order"] == list(TARGET_LABELS)
        assert metrics["configuration"]["feature_names"] == list(FEATURE_NAMES)
        assert len(metrics["fold_metrics"]) == 5
        assert len(metrics["overall_oof"]["per_class_recall"]) == 18
        assert len(metrics["overall_oof"]["confusion_matrix"]) == 18
        expected = calculate_metrics(frame.model, oof.y_pred, labels=TARGET_LABELS)
        assert metrics["overall_oof"]["balanced_accuracy"] == pytest.approx(
            expected["balanced_accuracy"]
        )
        assert metrics["overall_oof"]["macro_f1"] == pytest.approx(
            expected["macro_f1"]
        )

        oof_path, metrics_path = save_artifacts(oof, metrics, temp_path / "out")
        assert len(pd.read_csv(oof_path)) == len(frame)
        assert json.loads(metrics_path.read_text(encoding="utf-8"))["experiment_id"] == "EXP-006"


def test_run_fails_closed_on_fold_provenance_mismatch() -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as folder:
        fold_path = make_fold_artifacts(frame, Path(folder))
        metadata_path = fold_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["source_data_fingerprint"] = "invalid"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(ValueError, match="fold provenance metadata mismatch"):
            run_experiment_006(frame, fold_path)


def test_run_fails_closed_on_group_overlap_in_saved_assignments() -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as folder:
        fold_path = make_fold_artifacts(frame, Path(folder))
        assignments = pd.read_csv(fold_path)
        assignments.loc[0, "fold"] = (int(assignments.loc[0, "fold"]) + 1) % 5
        assignments.to_csv(fold_path, index=False)
        metadata_path = fold_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["fold_csv_sha256"] = hashlib.sha256(fold_path.read_bytes()).hexdigest()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(ValueError, match="prompt overlap"):
            run_experiment_006(frame, fold_path)
