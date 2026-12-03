"""Build docs/ERROR_ANALYSIS.md from already generated OOF artifacts (no fitting)."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from name_that_llm.error_analysis import (  # noqa: E402
    align_oof,
    class_metrics,
    normalized_confusion,
    paired_outcomes,
    transition_counts,
)
from name_that_llm.validation import TARGET_LABELS  # noqa: E402


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float) -> str:
    return f"{value:.4f}"


def class_table(a: pd.DataFrame, b: pd.DataFrame, pred_a: str, pred_b: str, labels: list[str]) -> pd.DataFrame:
    ma = class_metrics(a.y_true, a[pred_a], labels)
    mb = class_metrics(b.y_true, b[pred_b], labels)
    out = pd.DataFrame(index=labels)
    for metric in ("precision", "recall", "f1"):
        out[f"{metric}_base"] = ma[metric]
        out[f"{metric}_stylo"] = mb[metric]
        out[f"{metric}_delta"] = mb[metric] - ma[metric]
    out["support"] = ma.support.astype(int)
    return out


def markdown_class_table(table: pd.DataFrame, include_precision: bool = True) -> str:
    fields = ["precision_base", "precision_stylo", "recall_base", "recall_stylo", "recall_delta",
              "f1_base", "f1_stylo", "f1_delta", "support"]
    if not include_precision:
        fields = [f for f in fields if not f.startswith("precision")]
    headers = ["Class"] + fields
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] + ["---:"] * len(fields)) + "|"]
    for label, row in table.iterrows():
        vals = [fmt(float(row[f])) if f != "support" else str(int(row[f])) for f in fields]
        lines.append("| " + " | ".join([label] + vals) + " |")
    return "\n".join(lines)


def confusion_markdown(frame: pd.DataFrame) -> str:
    # Compact matrix: columns are short numeric class indexes, legend below.
    labels = list(frame.index)
    headers = "| Real\\Pred | " + " | ".join(str(i) for i in range(len(labels))) + " |"
    sep = "|---|" + "|".join(["---:"] * len(labels)) + "|"
    rows = [headers, sep]
    for i, label in enumerate(labels):
        rows.append("| " + str(i) + " | " + " | ".join(fmt(float(v)) for v in frame.loc[label]) + " |")
    legend = "\n\nIndex → class: " + "; ".join(f"{i}={label}" for i, label in enumerate(labels))
    return "\n".join(rows) + legend


def top_pairs(matrix: pd.DataFrame, limit: int = 8) -> list[tuple[str, str, float]]:
    work = matrix.copy()
    np.fill_diagonal(work.values, 0)
    return [(str(i), str(j), float(work.loc[i, j])) for i, j in
            sorted(((i, j) for i in work.index for j in work.columns), key=lambda pair: work.loc[pair[0], pair[1]], reverse=True)[:limit]
            if work.loc[i, j] > 0]


def transitions_table(transitions: pd.DataFrame, limit: int = 12) -> str:
    errors = transitions[transitions.before != transitions.y_true]
    errors = errors[errors.after != errors.y_true]
    errors = errors[errors.before != errors.after]
    grouped = errors.groupby(["y_true", "before", "after"], as_index=False)["count"].sum()
    grouped = grouped.sort_values("count", ascending=False).head(limit)
    return "\n".join([
        "| True class | Before | After | Rows |",
        "|---|---|---|---:|",
        *[f"| {r.y_true} | {r.before} | {r.after} | {r['count']} |" for _, r in grouped.iterrows()],
    ])


def verify_fold_file(oof: pd.DataFrame, folds_path: Path, expected_seed: int) -> None:
    sidecar = read_json(folds_path.with_suffix(".json"))
    digest = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    if digest != sidecar["fold_csv_sha256"]:
        raise ValueError(f"fold checksum does not match {folds_path.with_suffix('.json')}")
    splitter = sidecar["splitter"]
    if (splitter.get("name") != "StratifiedGroupKFold" or splitter.get("n_splits") != 5
            or splitter.get("random_state") != expected_seed
            or sidecar.get("target_column") != "model"
            or sidecar.get("grouping_column") != "prompt_id"):
        raise ValueError(f"fold protocol metadata is unexpected in {folds_path.with_suffix('.json')}")
    folds = pd.read_csv(folds_path, dtype={"id": str, "prompt_id": str})
    merged = oof.merge(folds[["id", "prompt_id", "fold"]], on="id", suffixes=("", "_saved"), validate="one_to_one")
    if len(merged) != len(oof) or not (merged.prompt_id == merged.prompt_id_saved).all() or not (merged.fold == merged.fold_saved).all():
        raise ValueError(f"OOF folds do not match {folds_path}")


def run() -> None:
    labels = list(TARGET_LABELS)
    baseline = pd.read_csv(ROOT / "outputs/exp004/oof_predictions.csv", dtype={"id": str, "prompt_id": str})
    candidate = pd.read_csv(ROOT / "outputs/exp007/oof_predictions.csv", dtype={"id": str, "prompt_id": str})
    a, b = align_oof(baseline, candidate, labels)
    exp008 = pd.read_csv(ROOT / "outputs/exp008/oof_predictions.csv", dtype={"id": str, "prompt_id": str})
    c, d = align_oof(
        exp008.assign(y_pred=exp008.text_only_y_pred),
        exp008.assign(y_pred=exp008.text_plus_stylometry_y_pred),
        labels,
    )
    if not a.id.equals(c.id) or not a.y_true.equals(c.y_true) or not a.prompt_id.equals(c.prompt_id) or not a.fold.equals(c.fold):
        raise ValueError("EXP-008 paired artifacts do not match canonical EXP-004/007 coverage")
    train = pd.read_csv(ROOT / "data/train.csv", dtype={"id": str, "prompt_id": str})
    if len(train) != len(a) or train.id.duplicated().any():
        raise ValueError("training IDs do not provide exact unique OOF coverage")
    train_rows = train.set_index("id").loc[a.id]
    if not train_rows.prompt_id.reset_index(drop=True).equals(a.prompt_id.reset_index(drop=True)) or not train_rows.model.reset_index(drop=True).equals(a.y_true.reset_index(drop=True)):
        raise ValueError("OOF prompt IDs or true labels differ from source training data")
    verify_fold_file(a, ROOT / "reports/validation_folds_5_seed42.csv", expected_seed=42)
    canonical_metrics = {
        exp: read_json(ROOT / f"outputs/{exp}/metrics.json")
        for exp in ("exp004", "exp007")
    }
    paired_metrics = read_json(ROOT / "outputs/exp008/metrics.json")
    for exp, metrics in canonical_metrics.items():
        pred = a.y_pred if exp == "exp004" else b.y_pred
        if metrics["experiment_id"].upper() not in ("EXP-004", "EXP-007"):
            raise ValueError(f"unexpected metrics provenance for {exp}")
        if metrics["validation"]["fold_csv_sha256"] != read_json(ROOT / "reports/validation_folds_5_seed42.json")["fold_csv_sha256"]:
            raise ValueError(f"{exp} metrics refer to different canonical folds")
        if not np.isclose(balanced_accuracy_score(a.y_true, pred), metrics["overall_oof"]["balanced_accuracy"], atol=1e-12):
            raise ValueError(f"{exp} OOF predictions disagree with saved metrics")
    verify_fold_file(c, ROOT / "reports/validation_folds_5_seed42.csv", expected_seed=42)
    for key, pred in (("text_only", c.y_pred), ("text_plus_stylometry", d.y_pred)):
        if not np.isclose(balanced_accuracy_score(c.y_true, pred), paired_metrics["candidates"][key]["overall_oof"]["balanced_accuracy"], atol=1e-12):
            raise ValueError(f"EXP-008 {key} OOF predictions disagree with saved metrics")

    ctab = class_table(a, b, "y_pred", "y_pred", labels)
    ctab_paired = class_table(c, d, "y_pred", "y_pred", labels)
    conf_a = normalized_confusion(c.y_true, c.y_pred, labels)
    conf_b = normalized_confusion(d.y_true, d.y_pred, labels)
    pair_delta = conf_b - conf_a
    canonical_pair = paired_outcomes(c.y_true, c.y_pred, d.y_pred)
    canonical_transitions = transition_counts(c.y_true, c.y_pred, d.y_pred)
    corrected_by_class = (c.assign(corrected=(c.y_pred != c.y_true) & (d.y_pred == d.y_true))
                          .groupby("y_true").corrected.sum())
    regressed_by_class = (c.assign(regressed=(c.y_pred == c.y_true) & (d.y_pred != d.y_true))
                          .groupby("y_true").regressed.sum())

    seed_root = ROOT / "outputs/robustness_evaluation_provenance_rerun"
    summary = read_json(seed_root / "summary.json")
    seed_reports: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    seed_ctabs = []
    seed_f1_deltas = []
    seed_precision_deltas = []
    for entry in summary["per_seed"]:
        seed = int(entry["seed"])
        folder = seed_root / f"seed_{seed}"
        raw = pd.read_csv(folder / "oof_predictions.csv", dtype={"id": str, "prompt_id": str})
        left, right = align_oof(raw.assign(y_pred=raw.text_only_y_pred), raw.assign(y_pred=raw.text_plus_stylometry_y_pred), labels)
        if set(left.id) != set(a.id) or len(left) != len(a):
            raise ValueError(f"seed {seed} OOF IDs differ from canonical source coverage")
        seed_truth = train.set_index("id").loc[left.id, "model"].reset_index(drop=True)
        if not seed_truth.equals(left.y_true.reset_index(drop=True)):
            raise ValueError(f"seed {seed} OOF labels differ from source training data")
        folds_path = ROOT / f"reports/robustness_folds_5_seed{seed}.csv"
        verify_fold_file(left, folds_path, expected_seed=seed)
        pred_cols = class_table(left, right, "y_pred", "y_pred", labels)
        seed_reports[seed] = (left, right, pred_cols)
        seed_ctabs.append(pred_cols["recall_delta"].rename(seed))
        seed_f1_deltas.append(pred_cols["f1_delta"].rename(seed))
        seed_precision_deltas.append(pred_cols["precision_delta"].rename(seed))
    seed_delta = pd.concat(seed_ctabs, axis=1)
    seed_f1_delta = pd.concat(seed_f1_deltas, axis=1)
    seed_precision_delta = pd.concat(seed_precision_deltas, axis=1)
    seed_pair_rows = []
    fold_delta_rows = []
    prompt_counts = []
    seed_weighted = []
    for seed, (left, right, perclass) in seed_reports.items():
        seed_pair_rows.append((seed, paired_outcomes(left.y_true, left.y_pred, right.y_pred)))
        seed_weighted.append((seed, balanced_accuracy_score(left.y_true, right.y_pred)-balanced_accuracy_score(left.y_true, left.y_pred)))
        for fold in sorted(left.fold.unique()):
            m1, m2 = left.fold.eq(fold), right.fold.eq(fold)
            fold_delta_rows.append((seed, int(fold), balanced_accuracy_score(left.loc[m1, "y_true"], right.loc[m2, "y_pred"])-balanced_accuracy_score(left.loc[m1, "y_true"], left.loc[m1, "y_pred"]), int(m1.sum()), int(left.loc[m1, "prompt_id"].nunique())))
        prompt_counts.append((seed, int(left.prompt_id.nunique()), int(left.groupby("prompt_id").size().min()), int(left.groupby("prompt_id").size().max())))

    pool_seed_corrected = sum(x[1]["corrected"] for x in seed_pair_rows)
    pool_seed_regressed = sum(x[1]["regressed"] for x in seed_pair_rows)
    robust_delta = pd.Series({seed: d for seed, d in seed_weighted})
    out = [
        "# Consolidated OOF Error Analysis",
        "",
        "## 1. Executive summary",
        "",
        f"On the canonical validation, the controlled EXP-008 pair contains {len(c):,} unique IDs with matching true labels, prompts, and folds. Adding stylometry corrected **{canonical_pair['corrected']}** text-only errors and regressed **{canonical_pair['regressed']}** correct predictions. The aggregate gain is positive, but losses are concentrated in specific classes. EXP-007 remains the leading measured candidate by mean balanced accuracy; EXP-004 remains the reference.",
        f"Across EXP-009's five additional seeds, stylometry improves pooled OOF balanced accuracy in {int((robust_delta > 0).sum())}/5 seeds. The unweighted mean of per-seed pooled BA deltas is **{robust_delta.mean():+.6f}** (min {robust_delta.min():+.6f}, max {robust_delta.max():+.6f}). Across the paired evaluations (the same 2,699 rows reused for each seed), there were {pool_seed_corrected} corrections and {pool_seed_regressed} regressions. These are descriptive counts, not 13,495 independent examples.",
        "",
        "## 2. Artifacts and methodology",
        "",
        "| Comparison | Predictions and metrics | Protocol / alignment |",
        "|---|---|---|",
        "| Canonical candidates | `outputs/exp004/{oof_predictions.csv,metrics.json}`; `outputs/exp007/{oof_predictions.csv,metrics.json}` | 2,699 IDs; seed-42 folds; assignments `reports/validation_folds_5_seed42.csv`; SHA-256 checked against sidecar and metrics. Unique and equal IDs, `prompt_id`, `fold`, and `y_true`. |",
        "| EXP-008 controlled pair | `outputs/exp008/{oof_predictions.csv,metrics.json}` | Same `word_min_df_1` text pipeline with and without 30 stylometric features; five seed-42 folds. IDs, prompts, folds and truth aligned; saved metrics checked. Used for confusion and error-transition attribution. |",
        "| EXP-009 | `outputs/robustness_evaluation_provenance_rerun/seed_{7,21,84,123,2026}/{oof_predictions.csv,metrics.json}`; `summary.json`; `run_manifest.json` | 5 seeds × 5 folds; text (`EXP-005 word_min_df_1`) vs text + stylometry (`EXP-007`). Each OOF artifact was compared with `reports/robustness_folds_5_seed{seed}.csv`; IDs, prompts, folds and truth were aligned. |",
        "",
        "EXP-004 and EXP-007 also differ in text configuration (`word_min_df`), so they are compared as candidate pipelines rather than as an isolated stylometry effect. EXP-008 isolates stylometry using an unchanged text pipeline. Precision/recall/F1 use all OOF `y_true` and `y_pred` values per assignment. Pooled OOF balanced accuracy differs from the unweighted mean of five fold scores. Across seeds, each row is re-evaluated under five partitions; these are summarized by seed/fold and are not treated as independent observations. No model was trained in this analysis and no test data was read.",
        "",
        "## 3. Per-class performance — EXP-004 vs EXP-007 (canonical)",
        "",
        f"Mean fold BA: {canonical_metrics['exp004']['mean_fold_balanced_accuracy']:.6f} → {canonical_metrics['exp007']['mean_fold_balanced_accuracy']:.6f}; pooled OOF: {canonical_metrics['exp004']['overall_oof']['balanced_accuracy']:.6f} → {canonical_metrics['exp007']['overall_oof']['balanced_accuracy']:.6f}. The table shows precision, recall, F1 and their deltas (stylometry − baseline).",
        "",
        markdown_class_table(ctab),
        "",
        "Because the text configuration also differs from EXP-004, the following table gives the isolated EXP-008 change: text-only vs the same text pipeline with stylometry.",
        "",
        markdown_class_table(ctab_paired),
        "",
        "## 4. Per-class normalized confusion matrices",
        "",
        "The matrices below use the controlled EXP-008 pair. Each cell is the fraction of a true class assigned to a predicted class; rows follow the official class order. Indices and the legend keep the matrices readable.",
        "",
        "### EXP-008 — text only",
        "",
        confusion_markdown(conf_a),
        "",
        "### EXP-008 — text + stylometry",
        "",
        confusion_markdown(conf_b),
        "",
        "### Largest directional changes (percentage points of the true-class row)",
        "",
        "| True class | Predicted class | Δ stylometry − text only |",
        "|---|---|---:|",
        *[f"| {i} | {j} | {v*100:+.1f} pp |" for i, j, v in sorted(((i,j,float(pair_delta.loc[i,j])) for i in labels for j in labels if i!=j),key=lambda x: abs(x[2]),reverse=True)[:12]],
        "",
        "Largest off-diagonal confusions by model: text only — " + "; ".join(f"{i}→{j}: {v:.3f}" for i,j,v in top_pairs(conf_a, 5)) + ". Text + stylometry — " + "; ".join(f"{i}→{j}: {v:.3f}" for i,j,v in top_pairs(conf_b, 5)) + ".",
        "",
        "## 5. Corrected and introduced errors",
        "",
        f"| Paired outcome | Rows |\n|---|---:|\n| Text-only wrong → stylometry correct | {canonical_pair['corrected']} |\n| Text-only correct → stylometry wrong | {canonical_pair['regressed']} |\n| Both wrong | {canonical_pair['wrong_both']} |\n| Both correct | {canonical_pair['correct_both']} |",
        "",
        "Error transitions that remained wrong in both models but changed predicted class:",
        "",
        transitions_table(canonical_transitions),
        "",
        "Corrections and regressions by true class:",
        "",
        "| True class | Corrected | Regressions | Net |",
        "|---|---:|---:|---:|",
        *[f"| {label} | {int(corrected_by_class[label])} | {int(regressed_by_class[label])} | {int(corrected_by_class[label]-regressed_by_class[label]):+d} |" for label in labels],
        "",
        "Corrections/regressions are paired on identical IDs. Counts do not establish per-example causality because adding the feature branch also changes the classifier's decision margins.",
        "",
        "## 6. Model complementarity",
        "",
        f"In the controlled EXP-008 pair, {canonical_pair['baseline_only_correct']} examples were correct only in the text model and {canonical_pair['candidate_only_correct']} only in text + stylometry; {canonical_pair['wrong_both']} errors persist in both. This shows observed complementary errors, but does not establish that an ensemble improves BA: hard predictions have no directly combinable score scale, and the candidate's net correction is {canonical_pair['corrected']-canonical_pair['regressed']} rows. EXP-009 repeats complementary errors across partitions but does not evaluate a combiner.",
        f"Summed descriptively over EXP-009's five seeds: {pool_seed_regressed} text-only-only correct cases vs {pool_seed_corrected} stylometry-only correct cases. The same rows are duplicated across seeds, so these totals are not unique examples.",
        "",
        "## 7. Stability by seed and fold",
        "",
        "### Per-class deltas in EXP-009",
        "",
        "Delta = text + stylometry − text only; each recall is calculated over the 2,699 OOF rows for one seed.",
        "",
        "| Class | Support | Mean Δ precision | Mean Δ recall | Recall +/− | Mean Δ F1 | F1 +/− | Recall min–max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in seed_delta.iterrows():
        f1row = seed_f1_delta.loc[label]
        prow = seed_precision_delta.loc[label]
        support = int((seed_reports[7][0].y_true == label).sum())
        out.append(f"| {label} | {support} | {prow.mean():+.4f} | {row.mean():+.4f} | {(row>0).sum()}/{(row<0).sum()} | {f1row.mean():+.4f} | {(f1row>0).sum()}/{(f1row<0).sum()} | {row.min():+.4f}…{row.max():+.4f} |")
    fold_frame = pd.DataFrame(fold_delta_rows, columns=["seed", "fold", "delta", "rows", "prompts"])
    fold_mean_by_seed = fold_frame.groupby("seed").delta.mean()
    class_fold_deltas = []
    for seed, (left, right, _) in seed_reports.items():
        for fold in sorted(left.fold.unique()):
            x, y = left[left.fold.eq(fold)], right[right.fold.eq(fold)]
            mx = class_metrics(x.y_true, x.y_pred, labels)
            my = class_metrics(y.y_true, y.y_pred, labels)
            for label in labels:
                class_fold_deltas.append((label, seed, int(fold), float(my.loc[label, "recall"] - mx.loc[label, "recall"])))
    class_fold_frame = pd.DataFrame(class_fold_deltas, columns=["label", "seed", "fold", "delta"])
    out += [
        "",
        "### Effects by seed and fold",
        "",
        "Per-class recall stability across 25 paired seed-fold results:",
        "",
        "| Class | Mean Δ recall | Positive / 25 | Negative / 25 | Minimum Δ | Maximum Δ |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {label} | {g.delta.mean():+.4f} | {(g.delta>0).sum()} | {(g.delta<0).sum()} | {g.delta.min():+.4f} | {g.delta.max():+.4f} |" for label, g in class_fold_frame.groupby("label", sort=False)],
        "",
        "| Seed | Pooled OOF Δ BA | Mean Δ BA across 5 folds | Corrections | Regressions |",
        "|---:|---:|---:|---:|---:|",
        *[f"| {seed} | {delta:+.6f} | {fold_mean_by_seed[seed]:+.6f} | {pair['corrected']} | {pair['regressed']} |" for (seed, pair), (_, delta) in zip(seed_pair_rows, seed_weighted)],
        "",
        f"Mean per-seed mean-fold BA delta: **{fold_mean_by_seed.mean():+.6f}** (sample SD {fold_mean_by_seed.std(ddof=1):.6f}); mean per-seed pooled BA delta: **{robust_delta.mean():+.6f}**. These are distinct aggregates: pooled scores reflect observed class support, while the fold mean weights folds and seeds equally.",
        "",
        f"Fold-level BA delta was positive in **{int((fold_frame.delta>0).sum())}/25** folds; minimum {fold_frame.delta.min():+.6f} (seed {int(fold_frame.loc[fold_frame.delta.idxmin(),'seed'])}, fold {int(fold_frame.loc[fold_frame.delta.idxmin(),'fold'])}) and maximum {fold_frame.delta.max():+.6f}. Folds share training rows/prompts across configurations; no fold-independence test is used.",
        "",
        "The operational definition of a ‘consistent’ sign is improvement or decline in 5/5 seeds. Results in 3/5 or 4/5 seeds are favorable but variable; 2/5 or fewer is unstable/unfavorable. The table preserves the observed counts.",
        "",
        "### Prompt distribution",
        "",
        "Each seed partitions the same 150 prompts into five disjoint validation groups; each fold contains about 539–540 rows. Fold BA changes should be interpreted alongside the different held-out prompts, not as independent replications. The available evidence does not justify attributing errors to a specific prompt without further prompt-level analysis.",
        "",
        "## 8. Main findings",
        "",
        "- The aggregate stylometry gain is descriptively robust: EXP-009 improves pooled OOF BA in all five seeds and mean fold BA in all five seeds, according to saved results.",
        "- Average gains are not universal by class. See EXP-009's per-class table for 5/5 versus variable signs; low canonical recalls remain for `gpt-5.6-sol`, `claude-fable-5`, and `glm-5.3`.",
        "- Errors are complementary, but hard predictions alone do not justify an ensemble. The candidate's net gain and class-level losses support keeping EXP-007 as the leading experimental candidate and EXP-004 as the stable reference.",
        "",
        "## 9. Limitations",
        "",
        "- The five seeds reuse the same 2,699 rows and 150 prompts; they assess partition sensitivity, not five independent samples or formal significance.",
        "- EXP-005/007 were selected after earlier comparisons on canonical folds; selection bias remains and EXP-009 does not remove it.",
        "- The report does not identify causal mechanisms for stylometric signals and does not evaluate new models, ensembles, calibration, or test data.",
        "- Normalized confusion highlights recall but hides support differences; support and per-class metrics are included in the tables.",
        "",
        "## 10. Recommendation",
        "",
        "Keep EXP-007 as the leading experimental candidate and EXP-004 as the reference; do not close Phase 3 automatically. The next step is a paired OOF-combiner experiment only after reviewing this analysis, comparing calibration/scale methods for decision scores and requiring per-seed BA gains without concentrated declines in weak classes. Do not fit combiner weights on an OOF set and then claim an independent evaluation on that same set; weight fitting must be nested by prompt/fold or evaluated on a held-out partition. If that is not simple, continue with stylometry-family ablations before entering the Phase 4 ensemble track.",
        "",
        "## Reproducibility",
        "",
        "Generate this document from the repository root with `python scripts/analyze_oof_errors.py`. It reads only the OOF CSV/JSON artifacts listed above and fold files under `reports/`; it does not call training pipelines or access test files.",
    ]
    (ROOT / "docs/ERROR_ANALYSIS.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
