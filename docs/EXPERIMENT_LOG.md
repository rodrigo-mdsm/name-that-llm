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
| EXP-001 | 2026-10-31 | Character TF-IDF + Logistic Regression baseline | 5-fold StratifiedGroupKFold, prompt-disjoint, seed 42 | 0.300766 | 0.289017, 0.316667, 0.294444, 0.309259, 0.294444 | 70.65 s | Completed | `outputs/exp001/metrics.json`; `outputs/exp001/oof_predictions.csv` |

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

### EXP-001 — Character TF-IDF + Logistic Regression

- **Date/time:** 2026-10-31; local execution environment.
- **Status:** completed.
- **Hypothesis:** Character n-grams preserving case, punctuation, whitespace and Unicode provide useful authorship features for a compact sparse linear baseline.
- **Baseline being compared:** None; this is the first measured classifier.
- **Data source and scope:** Official local training data only (`data/train.csv`), 2,699 rows. Competition test data was not read by the runner.
- **Feature representation:** `TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, strip_accents=None, sublinear_tf=True, norm="l2")`; sparse matrix output.
- **Classifier / architecture:** `LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", class_weight="balanced")`.
- **Preprocessing:** A fresh scikit-learn `Pipeline` fitted separately per fold. The TF-IDF vocabulary and IDF values were learned from that fold's training texts only.
- **Validation:** Reused `reports/validation_folds_5_seed42.csv` and its metadata sidecar. Five-fold `StratifiedGroupKFold`, `model` target, `prompt_id` group, seed 42. Each fold was verified to contain all 18 classes in both train and validation, with zero prompt overlap. A separately generated temporary fold CSV matched all 2,699 persisted assignments exactly; the persisted CSV was not overwritten.
- **Metrics:**
  - Fold balanced accuracy: 0.289017, 0.316667, 0.294444, 0.309259, 0.294444.
  - Mean fold balanced accuracy: **0.300766**; sample standard deviation: **0.011651**.
  - Overall OOF balanced accuracy: **0.300768**.
  - Overall OOF macro F1: **0.284974**.
  - Per-class recall: `gpt-5.5` 0.226667; `gpt-5.6-luna` 0.286667; `gpt-5.6-sol` 0.146667; `gpt-5.6-terra` 0.166667; `gpt-6-astra` 0.486667; `gemini-3.1-pro-preview` 0.633333; `gemini-3.6-flash` 0.366667; `gemini-3.7-flash` 0.466667; `gemini-3.8-flash` 0.273333; `claude-fable-5` 0.073826; `claude-opus-4-6` 0.360000; `claude-opus-4-8` 0.193333; `claude-opus-5` 0.700000; `claude-sonnet-5` 0.240000; `qwen3.8-max` 0.266667; `glm-5.3` 0.126667; `glm-5.3-flash` 0.093333; `kimi-k3` 0.306667.
  - Confusion matrix: all 18 rows/columns in canonical class order are saved in `outputs/exp001/metrics.json` under `overall_oof.confusion_matrix`.
- **Runtime / memory / hardware:** 70.654 seconds for the final OOF run; peak memory was not measured. Windows 11, Python 3.12.8, Intel processor (12 logical CPUs reported).
- **Package versions:** NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0. Clean temporary environment also installed PyArrow 26.0.0 and pytest 9.1.1.
- **Artifacts:** `outputs/exp001/oof_predictions.csv` (2,699 unique IDs, one OOF prediction per row, 18 aligned probability columns) and `outputs/exp001/metrics.json`. Both paths are ignored by Git under `/outputs/`.
- **Result:** The run completed. OOF coverage, ID order/uniqueness, finite probabilities, canonical probability-column alignment and row probability sums were checked. No class was missing from any training or validation fold.
- **Decision:** Keep this as the first measured reference. No competing experiment exists, so this result alone does not establish that the configuration is optimal.
- **Related audit entry:** AUD-007.
- **Limitations / next experiment:** Performance varies across classes; `claude-fable-5` recall was low in this run. The result is a local grouped-validation measurement, not a leaderboard score or Kaggle runtime measurement. Do not change the model configuration without a separately recorded experiment.
