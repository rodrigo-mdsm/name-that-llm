# Reusable Codex prompts — Name That LLM

Use these as task starters. Keep each task limited to one objective. The root `AGENTS.md` and the `name-that-llm` skill already contain persistent project constraints; do not paste them into every prompt.

## 1. Read-only repository and data audit

```text
Use the $name-that-llm skill. Perform a read-only audit of the repository and the competition data currently available. Inspect existing notebooks, source files, tests, dependencies, schemas, labels, prompt structure and Git working-tree state. Compare the live repository with docs/PROJECT_BRIEF.md, docs/EXPERIMENT_PLAN.md and docs/DEVELOPMENT_AUDIT.md. Do not modify files or train models. Report verified facts, discrepancies, risks and a prioritized next step. Do not infer results from plans.
```

## 2. Plan one experiment

```text
Use the $name-that-llm skill. Read the relevant experiment plan, current baseline and audit entries. Propose one controlled experiment answering this hypothesis: [INSERT HYPOTHESIS]. Keep the existing prompt-grouped folds fixed. Before implementation, state the files to change, configuration, metrics, expected cost and acceptance criteria. Do not implement until I approve the plan.
```

## 3. Implement an approved experiment

```text
Implement only the approved experiment [EXP-ID / DESCRIPTION]. Reuse the saved prompt-grouped folds. Fit every learned preprocessing step inside each training fold. Do not change unrelated code or the established baseline. Run the experiment, save OOF predictions and metrics, update docs/EXPERIMENT_LOG.md, and add a factual entry to docs/DEVELOPMENT_AUDIT.md for any material decision. Report actual commands, results, runtime, memory and limitations. Do not start the next experiment.
```

## 4. Review for leakage and correctness

```text
Review the latest changes for prompt leakage, fold overlap, preprocessing leakage, label/probability-column misalignment, metric errors, test-distribution assumptions, reproducibility and Kaggle offline compatibility. First report findings with severity and file/line references. Do not modify files until I approve the proposed fixes.
```

## 5. Compare experiments and select a candidate

```text
Compare the candidate experiments in docs/EXPERIMENT_LOG.md using only comparable prompt-grouped OOF results. Inspect per-class recall, fold dispersion, error overlap, runtime and memory. Do not use public leaderboard movement as the sole selection criterion. Recommend whether to keep the current baseline or promote a candidate, and record the decision in docs/DEVELOPMENT_AUDIT.md after approval.
```

## 6. Prepare and verify Kaggle submission

```text
Use the $name-that-llm skill. Inspect the final notebook and all files it requires. Verify that the scored path uses only Kaggle inputs/local attached artifacts, makes no network calls, refits the selected model on all labeled training data, predicts every test row, writes /kaggle/working/submission.parquet and validates exact columns, ID coverage/uniqueness, nulls and allowed labels. Run the strongest available offline end-to-end check and distinguish a small interactive smoke test from a full hidden-test runtime measurement. Do not submit to Kaggle or push to GitHub unless I explicitly ask.
```

## 7. Update project documentation after a milestone

```text
Update only the documentation that is materially affected by the completed work. Keep AGENTS.md concise and stable. Put measured scores in docs/EXPERIMENT_LOG.md, durable decisions and rationale in docs/DEVELOPMENT_AUDIT.md, and proposed future work in docs/EXPERIMENT_PLAN.md. Do not rewrite historical results or mark unverified work as completed. Show the diff summary and run git diff --check.
```
