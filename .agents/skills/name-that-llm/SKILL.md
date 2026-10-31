---
name: name-that-llm
description: Develop, evaluate, debug, or submit the Kaggle Name That LLM authorship classifier. Use for dataset inspection, prompt-grouped validation, text-feature experiments, model selection, and Kaggle submission checks.
---

# Name That LLM workflow

Use this skill for substantive competition work. The repository `AGENTS.md` defines non-negotiable project rules and exact labels. Do not repeat its full contents here.

## Route to the relevant project context

- Read `docs/PROJECT_BRIEF.md` when checking competition facts, dataset schema, metric, paths or constraints.
- Read `docs/EXPERIMENT_PLAN.md` before starting or reprioritizing model experiments.
- Read `docs/EXPERIMENT_LOG.md` before comparing models or changing the selected baseline.
- Read `docs/DEVELOPMENT_AUDIT.md` before making a material methodological, data-source, validation or architecture decision.
- Read the relevant source code, notebook and tests before implementation. Avoid loading unrelated docs for narrow fixes.

## Workflow

1. **Inspect before assuming.** Verify the actual files, columns, dtypes, labels, missing values, duplicates, text lengths and prompt structure. Fail clearly when required fields are absent or labels are unexpected.
2. **Establish the evaluation protocol.** Use prompt-disjoint folds and verify zero group overlap. Prefer stratified group folds where valid. Save fold assignments so comparable experiments reuse the same splits.
3. **Reproduce the baseline.** Start with sparse word- and character-level TF-IDF plus a linear classifier. Compare logistic regression and linear SVM under the same folds. Fit vectorizers only on each fold's training partition.
4. **Add one feature family at a time.** Test stylometric/numeric features, alternative n-gram settings, other linear classifiers or pretrained representations as controlled experiments. Preserve a raw-text branch. Do not assume a more complex method is better.
5. **Evaluate and record.** Use balanced accuracy as the primary metric; include fold scores, mean and standard deviation, per-class recall, confusion analysis, runtime, memory and package versions as appropriate. Store model experiment details in `EXPERIMENT_LOG.md` and material decisions in `DEVELOPMENT_AUDIT.md`.
6. **Combine models only with evidence.** Use OOF predictions from identical folds. Document score alignment/calibration and demonstrate a stable improvement before adopting an ensemble.
7. **Check external resources before use.** Verify the data/model's exact identity, provenance, license, competition-rule compatibility and offline availability. Record source, version, license evidence and inclusion decision in the audit. Never download during the scored run.
8. **Prepare the scored artifact.** Refit the selected pipeline on all labeled training rows, predict every test row, write `submission.parquet`, read it back, and run all checks from `AGENTS.md`.

## Output for each completed task

Report only what is useful to assess the work:

- files created or changed;
- experiment ID and hypothesis, when applicable;
- exact validation strategy and measured metrics;
- tests/commands actually executed and their results;
- runtime/memory and offline constraints checked, where relevant;
- unresolved risks or next decision.

Do not claim an experiment, test, offline run, or Kaggle submission succeeded without direct evidence. Stop at the requested scope; do not automatically begin the next modeling phase.
