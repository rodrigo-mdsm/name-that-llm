from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm import experiment_007  # noqa: E402
from name_that_llm.experiment_005 import CONFIGS, config_metadata  # noqa: E402
from name_that_llm.experiment_007 import (  # noqa: E402
    build_pipeline,
    run_experiment_007,
    save_artifacts,
)
from name_that_llm.stylometry import FEATURE_NAMES, extract_feature_matrix  # noqa: E402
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


def write_reference_artifacts(
    frame: pd.DataFrame,
    fold_path: Path,
    folder: Path,
    *,
    name: str,
    predictions: np.ndarray | None = None,
) -> Path:
    assignments, _ = load_fold_assignments(fold_path, frame)
    fold_ids = assignments.sort_values("row_index", kind="stable").fold.to_numpy()
    y_true = frame.model.to_numpy()
    if predictions is None:
        predictions = y_true.copy()
    oof = pd.DataFrame(
        {
            "id": frame.id.to_numpy(),
            "prompt_id": frame.prompt_id.to_numpy(),
            "fold": fold_ids,
            "y_true": y_true,
            "y_pred": predictions,
        }
    )
    score_prefix = "prob__" if name == "EXP-006" else "decision__"
    scores = np.zeros((len(frame), len(TARGET_LABELS)), dtype=np.float64)
    for row, prediction in enumerate(predictions):
        scores[row, TARGET_LABELS.index(prediction)] = 1.0
    for column, label in enumerate(TARGET_LABELS):
        oof[f"{score_prefix}{label}"] = scores[:, column]

    metrics = _reference_metrics(frame, predictions, fold_ids)
    metadata = json.loads(fold_path.with_suffix(".json").read_text(encoding="utf-8"))
    metrics.update(
        {
            "experiment_id": name,
            "configuration": (
                config_metadata(CONFIGS["word_min_df_1"])
                if name == "EXP-005"
                else {}
            ),
            "validation": {
                "fold_csv_sha256": metadata["fold_csv_sha256"],
                "source_data_fingerprint": metadata["source_data_fingerprint"],
            },
        }
    )
    if name == "EXP-005":
        metrics["configuration"] = config_metadata(CONFIGS["word_min_df_1"])
    folder.mkdir(parents=True, exist_ok=True)
    oof_path = folder / "oof_predictions.csv"
    oof.to_csv(oof_path, index=False)
    (folder / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return oof_path


def _reference_metrics(
    frame: pd.DataFrame, predictions: np.ndarray, fold_ids: np.ndarray
) -> dict[str, object]:
    overall = calculate_metrics(frame.model.to_numpy(), predictions, labels=TARGET_LABELS)
    fold_metrics = [
        calculate_metrics(
            frame.loc[fold_ids == fold, "model"].to_numpy(),
            predictions[fold_ids == fold],
            labels=TARGET_LABELS,
        )
        for fold in range(5)
    ]
    scores = [metric["balanced_accuracy"] for metric in fold_metrics]
    overall_json = {
        **overall,
        "confusion_matrix": np.asarray(overall["confusion_matrix"]).tolist(),
        "labels": list(overall["labels"]),
    }
    return {
        "fold_metrics": [
            {"balanced_accuracy": metric["balanced_accuracy"]}
            for metric in fold_metrics
        ],
        "mean_fold_balanced_accuracy": float(np.mean(scores)),
        "std_fold_balanced_accuracy_sample": float(np.std(scores, ddof=1)),
        "overall_oof": overall_json,
    }


def test_pipeline_uses_exact_exp005_candidate_and_sparse_equal_norm_branches() -> None:
    pipeline = build_pipeline()
    assert isinstance(pipeline.named_steps["classifier"], LinearSVC)
    params = pipeline.named_steps["classifier"].get_params()
    selected = CONFIGS["word_min_df_1"]
    assert selected.word_min_df == 1
    assert params["C"] == selected.c == 1.0
    assert params["class_weight"] == selected.class_weight == "balanced"
    assert params["penalty"] == "l2"
    assert params["loss"] == "squared_hinge"
    assert params["dual"] is True
    assert params["tol"] == 1e-4
    assert params["multi_class"] == "ovr"
    assert params["fit_intercept"] is True
    assert params["intercept_scaling"] == 1.0
    assert params["max_iter"] == 10_000
    assert params["random_state"] == 42

    feature_union = pipeline.named_steps["features"]
    branches = dict(feature_union.transformer_list)
    assert feature_union.transformer_weights is None
    char, word = branches["char"], branches["word"]
    assert isinstance(char, TfidfVectorizer)
    assert char.analyzer == "char" and char.ngram_range == selected.char_ngram_range
    assert char.lowercase is False and char.strip_accents is None
    assert char.sublinear_tf is True and char.norm == "l2"
    assert char.min_df == 1 and char.max_features == selected.char_max_features
    assert isinstance(word, TfidfVectorizer)
    assert word.analyzer == "word" and word.ngram_range == selected.word_ngram_range
    assert word.lowercase is False and word.strip_accents is None
    assert word.min_df == selected.word_min_df == 1
    assert word.sublinear_tf is True and word.norm == "l2"

    numeric = branches["stylometry"]
    assert isinstance(numeric, Pipeline)
    assert isinstance(numeric.named_steps["extract"], FunctionTransformer)
    assert numeric.named_steps["extract"].func is extract_feature_matrix
    assert isinstance(numeric.named_steps["scale"], StandardScaler)
    assert numeric.named_steps["scale"].with_mean is True
    assert numeric.named_steps["scale"].with_std is True
    assert isinstance(numeric.named_steps["normalize"], Normalizer)
    assert numeric.named_steps["normalize"].norm == "l2"

    texts = synthetic_training_frame().text.to_numpy()
    numeric_matrix = numeric.fit_transform(texts)
    assert sparse.issparse(numeric_matrix)
    numeric_norms = np.sqrt(
        np.asarray(numeric_matrix.multiply(numeric_matrix).sum(axis=1)).ravel()
    )
    np.testing.assert_allclose(numeric_norms, 1.0, atol=1e-6)
    combined = pipeline[:-1].fit_transform(texts)
    assert sparse.issparse(combined)
    combined_norms = np.sqrt(
        np.asarray(combined.multiply(combined).sum(axis=1)).ravel()
    )
    np.testing.assert_allclose(combined_norms, 1.0, atol=1e-6)


def test_run_fits_vectorizers_and_scalers_in_each_training_fold_and_saves_oof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as temp:
        root = Path(temp)
        fold_path = make_fold_artifacts(frame, root / "folds")
        fold_bytes = fold_path.read_bytes()
        _, splits = load_fold_assignments(fold_path, frame)
        reference_paths = {
            name: write_reference_artifacts(
                frame,
                fold_path,
                root / name,
                name=name,
            )
            for name in ("EXP-004", "EXP-005", "EXP-006")
        }

        original_vectorizer_fit = TfidfVectorizer.fit_transform
        vectorizer_fit_calls: list[tuple[str, list[str]]] = []

        def recording_vectorizer_fit(vectorizer, documents, y=None):
            observed = list(documents)
            vectorizer_fit_calls.append((vectorizer.analyzer, observed))
            return original_vectorizer_fit(vectorizer, observed, y)

        monkeypatch.setattr(
            TfidfVectorizer, "fit_transform", recording_vectorizer_fit
        )
        original_scaler_fit = StandardScaler.fit
        scaler_fit_matrices: list[np.ndarray] = []

        def recording_scaler_fit(scaler, values, y=None, sample_weight=None):
            scaler_fit_matrices.append(np.asarray(values).copy())
            return original_scaler_fit(
                scaler, values, y=y, sample_weight=sample_weight
            )

        monkeypatch.setattr(StandardScaler, "fit", recording_scaler_fit)
        feature_matrix = extract_feature_matrix(frame.text.to_numpy())
        oof, metrics = run_experiment_007(
            frame,
            fold_path,
            reference_paths["EXP-005"],
            exp004_oof_path=reference_paths["EXP-004"],
            exp006_oof_path=reference_paths["EXP-006"],
        )

        assert len(vectorizer_fit_calls) == 10
        assert len(scaler_fit_matrices) == 5
        for fold, (train_idx, valid_idx) in enumerate(splits):
            branch_calls = vectorizer_fit_calls[fold * 2 : fold * 2 + 2]
            assert [analyzer for analyzer, _ in branch_calls] == ["char", "word"]
            for _, fit_texts in branch_calls:
                assert set(fit_texts) == set(frame.iloc[train_idx].text)
                assert set(fit_texts).isdisjoint(set(frame.iloc[valid_idx].text))
            np.testing.assert_array_equal(
                scaler_fit_matrices[fold], feature_matrix[train_idx]
            )
            assert set(frame.iloc[train_idx].prompt_id).isdisjoint(
                set(frame.iloc[valid_idx].prompt_id)
            )
            assert set(frame.iloc[train_idx].model) == set(TARGET_LABELS)
            assert set(frame.iloc[valid_idx].model) == set(TARGET_LABELS)

        assert fold_path.read_bytes() == fold_bytes
        assert len(oof) == len(frame)
        assert oof.id.tolist() == frame.id.tolist() and oof.id.is_unique
        assert oof.prompt_id.tolist() == frame.prompt_id.tolist()
        assert oof.y_true.tolist() == frame.model.tolist()
        assert oof.fold.tolist() == load_fold_assignments(fold_path, frame)[0].sort_values(
            "row_index", kind="stable"
        ).fold.tolist()
        assert oof.exp005_y_pred.tolist() == frame.model.tolist()
        score_columns = [f"decision__{label}" for label in TARGET_LABELS]
        scores = oof[score_columns].to_numpy()
        assert scores.shape == (len(frame), len(TARGET_LABELS))
        assert np.isfinite(scores).all()
        np.testing.assert_array_equal(
            np.asarray(TARGET_LABELS)[scores.argmax(axis=1)], oof.y_pred.to_numpy()
        )
        comparison = metrics["comparison_to_exp005"]
        assert comparison["corrected_exp005_errors"] == 0
        assert comparison["regressed_exp005_correct"] == int(
            (oof.y_pred != oof.y_true).sum()
        )
        assert metrics["configuration"]["stylometry"]["feature_names"] == list(
            FEATURE_NAMES
        )
        assert len(metrics["fold_metrics"]) == 5
        assert len(metrics["overall_oof"]["per_class_recall"]) == 18
        assert metrics["validation"]["class_order"] == list(TARGET_LABELS)

        oof_path, metrics_path = save_artifacts(oof, metrics, root / "artifacts")
        saved_oof = pd.read_csv(oof_path)
        saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert len(saved_oof) == len(frame)
        assert saved_metrics["experiment_id"] == "EXP-007"


def test_run_fails_if_exp005_reference_oof_does_not_match_canonical_folds() -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as temp:
        root = Path(temp)
        fold_path = make_fold_artifacts(frame, root / "folds")
        refs = {
            name: write_reference_artifacts(frame, fold_path, root / name, name=name)
            for name in ("EXP-004", "EXP-005", "EXP-006")
        }
        bad_oof = pd.read_csv(refs["EXP-005"])
        bad_oof.loc[0, "fold"] = (int(bad_oof.loc[0, "fold"]) + 1) % 5
        bad_oof.to_csv(refs["EXP-005"], index=False)
        with pytest.raises(ValueError, match="fold assignments do not match"):
            run_experiment_007(
                frame,
                fold_path,
                refs["EXP-005"],
                exp004_oof_path=refs["EXP-004"],
                exp006_oof_path=refs["EXP-006"],
            )
