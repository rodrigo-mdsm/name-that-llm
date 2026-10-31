# Experiment log — Name That LLM

This file stores **measured experiment results**, not hypotheses or undocumented estimates.

## Rules

- Assign a unique ID (`EXP-001`, `EXP-002`, ...).
- Record the code/configuration version or Git commit when available.
- State the exact split definition. Comparable experiments should reuse the same saved prompt-grouped folds.
- Include all fold scores, mean and standard deviation; include per-class recall or a path to the saved report.
- Record runtime, approximate peak memory, package versions and hardware when measured.
- Identify whether scores are OOF, single-fold, public leaderboard or private leaderboard. Never mix them.
- Record failed and negative experiments too.
- Do not write a score unless the run actually produced it.

## Experiment index

| ID | Date | Hypothesis / change | Validation | Mean BA | Fold BA | Runtime | Status | Artifacts |
|---|---|---|---|---:|---|---|---|---|
| — | — | No model experiment recorded yet | — | — | — | — | Not started | — |

## Experiment record template

Copy this block for each experiment.

### EXP-XXX — Short name

- **Date/time:**
- **Status:** proposed / running / completed / failed / rejected
- **Hypothesis:**
- **Baseline being compared:**
- **Data source and scope:** official only / external source(s)
- **Feature representation:**
- **Classifier / architecture:**
- **Hyperparameters:**
- **Preprocessing:** state what is fit inside each fold
- **Validation:** splitter, number of folds, group field, seed, fold artifact/path
- **Metrics:** mean balanced accuracy, each fold's balanced accuracy, standard deviation, per-class recall, macro F1 (secondary)
- **Error analysis:** main confusion pairs and weakest classes
- **Runtime / memory / hardware:**
- **Package versions:**
- **Artifacts:** OOF predictions, model, config, plots, logs
- **Result:** measured outcome only
- **Decision:** keep / reject / repeat / investigate
- **Related audit entry:** `AUD-XXX` or `DEC-XXX`
- **Limitations / next experiment:**

## Current baseline

No baseline score is recorded yet. The first baseline must be run and evidenced before this section is populated.
