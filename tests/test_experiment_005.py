from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace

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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from name_that_llm import experiment_005  # noqa: E402
from name_that_llm.experiment_005 import (  # noqa: E402
    CONFIGS,
    CONFIG_ORDER,
    REFERENCE_CONFIG,
    build_pipeline,
    config_metadata,
    run_configuration,
    save_artifacts,
)
from name_that_llm.validation import (  # noqa: E402
    TARGET_LABELS,
    build_fold_assignments,
    load_fold_assignments,
    save_fold_assignments,
    write_fold_metadata,
)
import run_experiment_005 as runner  # noqa: E402


def synthetic_training_frame() -> pd.DataFrame:
    rows = []
    for prompt_number in range(5):
        for label_number, label in enumerate(TARGET_LABELS):
            rows.append(
                {
                    "id": f"id-{prompt_number}-{label_number}",
                    "prompt_id": f"prompt-{prompt_number}",
                    "text": (
                        f"unique_author_style_{label} example={prompt_number} "
                        f"class={label_number} unicode—punctuation"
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


def test_ablation_registry_changes_one_factor_at_a_time() -> None:
    assert len(CONFIG_ORDER) == 10
    assert CONFIG_ORDER[0] == REFERENCE_CONFIG
    ref = CONFIGS[REFERENCE_CONFIG]
    changed = {
        "svc_c_0p1": "LinearSVC.C",
        "svc_c_10": "LinearSVC.C",
        "char_ngram_2_4": "character ngram_range",
        "char_ngram_3_5": "character ngram_range",
        "word_ngram_1_1": "word ngram_range",
        "word_min_df_1": "word min_df",
        "word_min_df_3": "word min_df",
        "char_max_features_100k": "character max_features",
        "svc_unweighted": "LinearSVC.class_weight",
    }
    for name, factor in changed.items():
        config = CONFIGS[name]
        assert config_metadata(config)["changed_factor"] == factor
        differences = [
            field
            for field in (
                "c",
                "char_ngram_range",
                "word_ngram_range",
                "word_min_df",
                "char_max_features",
                "class_weight",
            )
            if getattr(config, field) != getattr(ref, field)
        ]
        assert len(differences) == 1
    assert CONFIGS["char_max_features_100k"].char_max_features == 100_000


@pytest.mark.parametrize("name", CONFIG_ORDER)
def test_pipeline_preserves_approved_base_settings_and_sparse_output(name: str) -> None:
    config = CONFIGS[name]
    pipeline = build_pipeline(config)
    branches = dict(pipeline.named_steps["features"].transformer_list)
    char, word = branches["char"], branches["word"]
    svc = pipeline.named_steps["classifier"]

    assert pipeline.named_steps["features"].transformer_weights is None
    assert char.analyzer == "char"
    assert char.ngram_range == config.char_ngram_range
    assert char.lowercase is False and char.strip_accents is None
    assert char.sublinear_tf is True and char.norm == "l2"
    assert char.max_features == config.char_max_features
    assert word.analyzer == "word"
    assert word.ngram_range == config.word_ngram_range
    assert word.lowercase is False and word.strip_accents is None
    assert word.tokenizer is None
    assert word.token_pattern == TfidfVectorizer().token_pattern
    assert word.min_df == config.word_min_df and word.max_features is None
    assert word.sublinear_tf is True and word.norm == "l2"
    assert pipeline.named_steps["normalize"].norm == "l2"
    params = svc.get_params()
    assert params["C"] == config.c
    assert params["class_weight"] == config.class_weight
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
    features = pipeline[:-1].fit_transform(frame.text.to_numpy(), frame.model.to_numpy())
    assert sparse.issparse(features)
    norms = np.sqrt(np.asarray(features.multiply(features).sum(axis=1)).ravel())
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_fold_local_fit_oof_metrics_and_artifact_round_trip() -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as folder:
        directory = Path(folder)
        fold_path = make_fold_artifacts(frame, directory)
        assignments, splits = load_fold_assignments(fold_path, frame)
        original_fit = TfidfVectorizer.fit_transform
        fit_calls: list[tuple[str, list[str]]] = []

        def recording_fit(vectorizer, documents, y=None):
            texts = list(documents)
            fit_calls.append((vectorizer.analyzer, texts))
            return original_fit(vectorizer, texts, y)

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(TfidfVectorizer, "fit_transform", recording_fit)
            oof, metrics = run_configuration(
                frame, fold_path, CONFIGS[REFERENCE_CONFIG]
            )

        assert len(fit_calls) == len(splits) * 2
        for fold, (train_idx, valid_idx) in enumerate(splits):
            branch_calls = fit_calls[fold * 2 : fold * 2 + 2]
            assert [analyzer for analyzer, _ in branch_calls] == ["char", "word"]
            expected_train = set(frame.iloc[train_idx].text)
            held_out = set(frame.iloc[valid_idx].text)
            for _, fit_texts in branch_calls:
                assert set(fit_texts) == expected_train
                assert set(fit_texts).isdisjoint(held_out)

        assert len(oof) == len(frame)
        assert oof.id.tolist() == frame.id.tolist() and oof.id.is_unique
        assert oof.prompt_id.tolist() == frame.prompt_id.tolist()
        assert oof.y_true.tolist() == frame.model.tolist()
        np.testing.assert_array_equal(
            oof.fold.to_numpy(), assignments.sort_values("row_index").fold.to_numpy()
        )
        assert set(oof.y_pred).issubset(set(TARGET_LABELS))
        score_columns = [f"decision__{label}" for label in TARGET_LABELS]
        assert [c for c in oof if c.startswith("decision__")] == score_columns
        assert not any(c.startswith("prob__") for c in oof)
        scores = oof[score_columns].to_numpy()
        assert scores.shape == (len(frame), 18) and np.isfinite(scores).all()
        np.testing.assert_array_equal(
            np.asarray(TARGET_LABELS)[scores.argmax(axis=1)], oof.y_pred.to_numpy()
        )

        oof_path, metrics_path = save_artifacts(oof, metrics, directory / "artifacts")
        loaded_oof = pd.read_csv(oof_path)
        loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        y_true, y_pred = loaded_oof.y_true, loaded_oof.y_pred
        overall = loaded_metrics["overall_oof"]
        recalls = recall_score(
            y_true, y_pred, labels=TARGET_LABELS, average=None, zero_division=0
        )
        assert overall["balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(y_true, y_pred)
        )
        assert overall["macro_f1"] == pytest.approx(
            f1_score(y_true, y_pred, labels=TARGET_LABELS, average="macro", zero_division=0)
        )
        assert overall["per_class_recall"] == pytest.approx(
            dict(zip(TARGET_LABELS, recalls.tolist()))
        )
        np.testing.assert_array_equal(
            overall["confusion_matrix"],
            confusion_matrix(y_true, y_pred, labels=TARGET_LABELS),
        )
        fold_scores = []
        for fold_number, fold_metric in enumerate(loaded_metrics["fold_metrics"]):
            mask = loaded_oof.fold == fold_number
            fold_ba = balanced_accuracy_score(y_true[mask], y_pred[mask])
            fold_scores.append(fold_ba)
            assert fold_metric["balanced_accuracy"] == pytest.approx(fold_ba)
            fold_recalls = recall_score(
                y_true[mask],
                y_pred[mask],
                labels=TARGET_LABELS,
                average=None,
                zero_division=0,
            )
            assert fold_metric["macro_f1"] == pytest.approx(
                f1_score(
                    y_true[mask],
                    y_pred[mask],
                    labels=TARGET_LABELS,
                    average="macro",
                    zero_division=0,
                )
            )
            assert fold_metric["per_class_recall"] == pytest.approx(
                dict(zip(TARGET_LABELS, fold_recalls.tolist()))
            )
            np.testing.assert_array_equal(
                fold_metric["confusion_matrix"],
                confusion_matrix(
                    y_true[mask], y_pred[mask], labels=TARGET_LABELS
                ),
            )
        assert loaded_metrics["mean_fold_balanced_accuracy"] == pytest.approx(
            np.mean(fold_scores)
        )
        assert loaded_metrics["std_fold_balanced_accuracy_sample"] == pytest.approx(
            np.std(fold_scores, ddof=1)
        )
        assert loaded_metrics["configuration"]["configuration_id"] == REFERENCE_CONFIG


def test_convergence_warning_capture_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as folder:
        fold_path = make_fold_artifacts(frame, Path(folder))
        original_fit = experiment_005.LinearSVC.fit
        calls = 0

        def warn_once(classifier, features, labels):
            nonlocal calls
            result = original_fit(classifier, features, labels)
            calls += 1
            if calls == 1:
                warnings.warn("synthetic convergence warning", ConvergenceWarning)
            return result

        monkeypatch.setattr(experiment_005.LinearSVC, "fit", warn_once)
        _, metrics = run_configuration(frame, fold_path, CONFIGS[REFERENCE_CONFIG])
        assert metrics["convergence"]["warning_count"] == 1
        assert metrics["convergence"]["warning_folds"] == [0]
        assert metrics["fold_metrics"][0]["convergence_warnings"] == [
            "synthetic convergence warning"
        ]
        assert all("n_iter" in item for item in metrics["fold_metrics"])


def test_process_tree_sampler_includes_descendants() -> None:
    class FakeProcess:
        def __init__(self, pid, rss, descendants=()):
            self.pid = pid
            self._rss = rss
            self._descendants = list(descendants)

        def children(self, recursive):
            assert recursive is True
            return self._descendants

        def memory_info(self):
            return SimpleNamespace(wset=self._rss, peak_wset=self._rss + 1_000)

        def is_running(self):
            return True

        def status(self):
            return "running"

    child = FakeProcess(2, 2_000)
    grandchild = FakeProcess(3, 3_000)
    child._descendants = [grandchild]
    root = FakeProcess(1, 1_000, [child, grandchild])

    fake_psutil = SimpleNamespace(
        Process=lambda pid: root,
        NoSuchProcess=type("NoSuchProcess", (Exception,), {}),
        AccessDenied=type("AccessDenied", (Exception,), {}),
        STATUS_ZOMBIE="zombie",
    )
    peaks: dict[int, int] = {}
    rss, count, errors = runner._tree_working_set_sample(1, fake_psutil, process_peak_working_sets=peaks)
    assert rss == 6_000
    assert count == 3
    assert errors == []
    assert sum(peaks.values()) == 9_000


def test_reference_gate_checks_saved_metrics_and_oof() -> None:
    frame = synthetic_training_frame()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as folder:
        temp_path = Path(folder)
        fold_path = make_fold_artifacts(frame, temp_path / "folds")
        oof, metrics = run_configuration(frame, fold_path, CONFIGS[REFERENCE_CONFIG])
        rerun_dir, saved_dir = temp_path / "rerun", temp_path / "saved"
        save_artifacts(oof, metrics, rerun_dir)

        branch_metrics = metrics["configuration"]
        reference_metrics = json.loads(json.dumps(metrics))
        reference_metrics["configuration"] = {
            "feature_union": {
                "branches": {
                    "char": branch_metrics["character_tfidf"],
                    "word": branch_metrics["word_tfidf"],
                },
                "transformer_weights": None,
            },
            "combined_normalizer": branch_metrics["combined_normalizer"],
            "linear_svc": branch_metrics["linear_svc"],
        }
        save_artifacts(oof, reference_metrics, saved_dir)

        result = runner._assert_reference_matches(saved_dir, rerun_dir)
        assert result["status"] == "verified"
        assert result["identity_prediction_fold_match"] is True
        assert result["reported_metric_values_match"] is True

        altered = pd.read_csv(rerun_dir / "oof_predictions.csv")
        altered.loc[0, "y_pred"] = TARGET_LABELS[1]
        altered.to_csv(rerun_dir / "oof_predictions.csv", index=False)
        with pytest.raises(ValueError, match="OOF identity/predictions differ"):
            runner._assert_reference_matches(saved_dir, rerun_dir)


def test_saving_exp005_artifacts_preserves_other_experiment_and_fold_files() -> None:
    import hashlib

    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as folder:
        root = Path(folder)
        protected = [
            root / "outputs" / f"exp00{number}" / "metrics.json"
            for number in range(1, 5)
        ] + [root / "reports" / "canonical_folds.csv", root / "reports" / "canonical_folds.json"]
        for path in protected:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"protected:{path.name}\n", encoding="utf-8")
        before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected
        }
        frame = synthetic_training_frame()
        fold_path = make_fold_artifacts(frame, root / "folds")
        oof, metrics = run_configuration(
            frame, fold_path, CONFIGS[REFERENCE_CONFIG]
        )
        save_artifacts(oof, metrics, root / "outputs" / "exp005" / "ref_exp004")
        after = {
            path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected
        }
        assert after == before
