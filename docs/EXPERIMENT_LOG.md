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
| EXP-002 | 2026-11-01 | Word TF-IDF + Logistic Regression | Same five saved StratifiedGroupKFold folds, prompt-disjoint, seed 42 | 0.270779 | 0.263155, 0.261111, 0.279630, 0.290741, 0.259259 | 10.05 s | Completed | `outputs/exp002/metrics.json`; `outputs/exp002/oof_predictions.csv` |
| EXP-003 | 2026-11-01 | Character + word TF-IDF + Logistic Regression | Same five saved StratifiedGroupKFold folds, prompt-disjoint, seed 42 | 0.296679438 | 0.285249, 0.309259, 0.283333, 0.305556, 0.300000 | 85.648 s | Completed | `outputs/exp003/metrics.json`; `outputs/exp003/oof_predictions.csv` |
| EXP-004 | 2026-11-01 | Character + word TF-IDF + LinearSVC | Same five saved StratifiedGroupKFold folds, prompt-disjoint, seed 42 | 0.313346105 | 0.301916, 0.311111, 0.316667, 0.322222, 0.314815 | 50.809 s | Completed | `outputs/exp004/metrics.json`; `outputs/exp004/oof_predictions.csv` |
| EXP-005 | 2026-11-02 | Controlled TF-IDF and LinearSVC ablations (EXP-004 reference + 9 variants) | Same five saved StratifiedGroupKFold folds, prompt-disjoint, seed 42 | Best candidate: 0.317420179 (`word_min_df_1`) | See EXP-005 record | 514.520 s batch wall time | Completed; independently reviewed | `outputs/exp005/run_manifest.json`; per-configuration OOF and metrics under `outputs/exp005/` |
| EXP-006 | 2026-11-04 | Numeric stylometric features + Logistic Regression | Same five saved StratifiedGroupKFold folds, prompt-disjoint, seed 42 | 0.250383142 | 0.246360, 0.270370, 0.270370, 0.212963, 0.251852 | 1.978 s evaluation | Completed | `outputs/exp006/metrics.json`; `outputs/exp006/oof_predictions.csv` |
| EXP-007 | 2026-11-04 | Selected EXP-005 TF-IDF + 30 stylometric features + LinearSVC | Same five saved StratifiedGroupKFold folds, prompt-disjoint, seed 42 | 0.338927203 | 0.352043, 0.333333, 0.342593, 0.324074, 0.342593 | 63.509 s evaluation | Completed | `outputs/exp007/metrics.json`; `outputs/exp007/oof_predictions.csv` |
| EXP-008 | 2026-11-10 | Paired rerun: EXP-005 word_min_df_1 vs. same text features + stylometry | Same five saved StratifiedGroupKFold folds, prompt-disjoint, seed 42 | Text: 0.317420179; + stylometry: 0.338927203 | Paired deltas: +0.053831, +0.011111, +0.016667, +0.001852, +0.024074 | 113.530 s evaluation | Completed | `outputs/exp008/metrics.json`; `outputs/exp008/oof_predictions.csv` |
| EXP-009 | 2026-11-10 | Independent-seed robustness: EXP-005 text candidate vs. EXP-007 stylometry | Five additional 5-fold StratifiedGroupKFold assignments; seeds 7, 21, 84, 123, 2026 | Mean across seeds: text 0.308623; + stylometry 0.335142; delta +0.026519 | Positive mean-fold delta in 5/5 seeds; see record | 766.627 s seed loops | Completed | `reports/robustness_folds_5_seed*.csv`; per-seed OOF/metrics and `outputs/robustness_evaluation/summary.json` |
| EXP-010 | 2026-12-02–03 | Leave-one-feature-group-out ablation; selected individual LOFO follow-up interrupted | Same canonical seed-42 folds and five EXP-009 fold assignments | Group stage complete; valid individual LOFO results unavailable | Group runtime 3,869.767 s; feature batch interrupted | **Partially executed; not complete** | `outputs/exp010/`; `docs/ABLATION_ANALYSIS.md` |

### EXP-008 — Paired stylometry ablation rerun

- **Date/time:** 2026-11-10; local Windows execution environment.
- **Status:** completed.
- **Hypothesis:** Adding the same 30 deterministic stylometric features used by EXP-007 improves the EXP-005 `word_min_df_1` text-only candidate on the saved canonical folds.
- **Baseline being compared:** EXP-005 `word_min_df_1` versus its exact EXP-007 text-plus-stylometry configuration. Both candidates were refit and evaluated from scratch in this run; historical OOF results were used only for post-run equivalence checks.
- **Data source and scope:** Official local training data, `data/train.csv` (2,699 rows); no test data or external resources were loaded.
- **Feature representation and classifier:** Text-only arm reuses `CONFIGS["word_min_df_1"]` from EXP-005: character TF-IDF (2,5), word TF-IDF (1,2), word `min_df=1`, followed by L2 normalization and balanced LinearSVC. Stylometry arm reuses the EXP-007 pipeline and adds its fixed 30 text-only features; the two TF-IDF vectorizers and stylometry `StandardScaler` are fitted within each fold's training partition. Both arms use the same LinearSVC settings (`C=1.0`, balanced class weights, squared-hinge, OVR, `max_iter=10000`, seed 42).
- **Validation:** Reused `reports/validation_folds_5_seed42.csv` and its provenance sidecar unchanged: five-fold `StratifiedGroupKFold`, target `model`, groups `prompt_id`, seed 42. The fold checksum is `8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de`; source fingerprint is `c4c2ef0ac11bf655ede2a7ef00bdf58a18c5b5f1b656a0f2c46c94b945f2dbc5`. Each validation fold had all 18 labels and zero prompt overlap.
- **Metrics:**
  - Text-only fold BA: 0.298212005, 0.322222222, 0.325925926, 0.322222222, 0.318518519; mean **0.317420179**, sample SD **0.011052457**; pooled OOF BA **0.317432264**; macro F1 **0.301315168**.
  - Text plus stylometry fold BA: 0.352043423, 0.333333333, 0.342592593, 0.324074074, 0.342592593; mean **0.338927203**, sample SD **0.010616169**; pooled OOF BA **0.338913746**; macro F1 **0.309542886**.
  - Stylometry-minus-text mean fold BA delta **+0.021507024**, pooled OOF BA delta **+0.021481481**, macro F1 delta **+0.008227718**; all five folds improved. Across aligned OOF rows, 320 text-only errors were corrected and 262 text-only correct predictions regressed.
  - Recall changes were mixed. The largest declines were `gemini-3.6-flash` (-0.093333), `gpt-5.6-terra` (-0.080000), `gpt-5.6-sol` (-0.073333), `claude-opus-4-8` (-0.073333), `glm-5.3` (-0.073333), and `gpt-5.6-luna` (-0.066667). `claude-fable-5` recall remained 0.067114 in both arms. Full 18-class recalls and confusion matrices are in `outputs/exp008/metrics.json`.
  - Largest stylometry-arm OOF confusions include `gemini-3.8-flash`→`gemini-3.7-flash` (42), `gemini-3.7-flash`→`gemini-3.8-flash` (36), `gemini-3.6-flash`→`gemini-3.1-pro-preview` (35), `gemini-3.6-flash`→`gemini-3.7-flash` (34), and `glm-5.3`→`claude-opus-5` (34).
- **Runtime / memory / hardware:** Evaluation interval **113.530 seconds** total (text-only 54.122 s; stylometry 59.332 s), excluding input loading and artifact serialization. Sampled peak current-process RSS was **426.7 MiB** from 954 samples at 0.1-second intervals; this may miss brief peaks and is not total system or process-tree memory. Windows 11, Intel processor, 12 logical CPUs.
- **Convergence and versions:** Zero convergence warnings across ten fits. Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0, SciPy 1.18.0, psutil 7.2.2.
- **Artifact verification:** The saved OOF file contains 2,699 unique IDs, no nulls, valid labels and finite aligned decision scores. Both arms' OOF predictions and decision scores matched their previous EXP-005/EXP-007 artifacts (predictions exact; scores `rtol=1e-10`, `atol=1e-12`). The runner checked that the canonical fold CSV did not change during execution.
- **Result and decision:** The controlled paired rerun reproduces EXP-007's gains over EXP-005 `word_min_df_1` on the canonical seed-42 folds. This confirms the earlier result is reproducible under the same fixed assignment, not that it generalizes across independent split seeds or hidden prompts. Keep EXP-004 as the reference baseline; do not claim significance or hidden-test improvement based on this experiment.
- **Limitations:** Same-fold confirmation is not independent-seed robustness testing and inherits the earlier selection bias. Per-class regressions remain material. The local run does not establish Kaggle offline runtime, peak system memory, leaderboard performance, or hidden-test accuracy. No subsequent experiment was started.
- **Command:** `python scripts/run_experiment_008.py`.
- **Related audit entry:** AUD-010.

### EXP-009 — Independent-seed robustness evaluation

- **Date/time:** 2026-11-10; local Windows execution environment.
- **Status:** completed.
- **Hypothesis:** The EXP-007 stylometry gain over the EXP-005 `word_min_df_1` text-only pipeline persists across independently seeded prompt-grouped partitions.
- **Baseline being compared:** The exact EXP-005 `word_min_df_1` text-only pipeline and the exact EXP-007 text-plus-stylometry pipeline. Both were refit on every fold; prior OOF outputs were not used to generate these scores.
- **Data source and scope:** `data/train.csv`, 2,699 official training rows across 150 prompts; test data and external resources were not loaded.
- **Feature representation / preprocessing:** Text candidate uses `CONFIGS["word_min_df_1"]`. Stylometry candidate reuses `name_that_llm.experiment_007.build_pipeline` with the same fixed 30 text-only features. Both preserve raw text, Unicode punctuation and casing. Every TF-IDF vocabulary/IDF and stylometry `StandardScaler` was fitted inside the training partition for the corresponding fold.
- **Validation:** Five additional `StratifiedGroupKFold` assignments, each with five folds, `shuffle=True`, `model` target and `prompt_id` groups. Seeds were predeclared as 7, 21, 84, 123 and 2026. Each fold CSV and JSON provenance sidecar is saved under `reports/robustness_folds_5_seed{seed}.csv` and `.json`. All five assignments passed source-fingerprint, deterministic-generation, complete-class-coverage and zero-prompt-overlap checks. The canonical seed-42 fold CSV remained unchanged (SHA-256 `8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de`). No seed or model configuration was selected based on scores.
- **Results (mean fold balanced accuracy):**

  | Seed | Text only | Text + stylometry | Delta | Pooled OOF BA delta | OOF macro F1 delta | Folds improved |
  |---:|---:|---:|---:|---:|---:|---:|
  | 7 | 0.315581 | 0.330013 | +0.014432 | +0.014439 | +0.001959 | 4/5 |
  | 21 | 0.310051 | 0.335632 | +0.025581 | +0.025563 | +0.016274 | 4/5 |
  | 84 | 0.308186 | 0.338186 | +0.030000 | +0.029993 | +0.017778 | 4/5 |
  | 123 | 0.298914 | 0.336679 | +0.037765 | +0.037768 | +0.026600 | 5/5 |
  | 2026 | 0.310383 | 0.335198 | +0.024815 | +0.024802 | +0.013844 | 4/5 |

  - Mean paired fold BA delta across seeds: **+0.026519**, sample SD **0.008492**; stylometry was better in **5/5 seeds** and **21/25 folds**.
  - Mean seed-level scores: text-only mean-fold BA **0.308623** (across-seed sample SD **0.006083**); text-plus-stylometry **0.335142** (SD **0.003090**). Mean pooled OOF BA was 0.308624 vs. 0.335137; mean OOF macro F1 was 0.293360 vs. 0.308651.
  - The largest consistent recall gains were `claude-opus-4-6` (+0.205333 average), `gpt-6-astra` (+0.138667), and `gpt-5.5` (+0.125333). Recall declined in **all five seeds** for `gpt-5.6-luna` (-0.068000 average), `gpt-5.6-sol` (-0.073333), `gpt-5.6-terra` (-0.030667), `gemini-3.6-flash` (-0.041333), `claude-opus-4-8` (-0.033333), `claude-opus-5` (-0.037333), and `glm-5.3` (-0.073333). Full per-seed class recalls and confusion matrices are saved in the per-seed metrics files.
- **Runtime / memory / hardware:** **766.627 seconds** (12m 46.6s) for the five seed loops, including 50 candidate-fold fits, predictions, metrics and per-seed OOF/metrics writes; excludes input loading and fold generation, and final cross-seed aggregation/summary writing. Sampled peak process RSS **381.9 MiB** (6,373 samples at 0.1-second intervals). Sampling may miss brief peaks and does not represent system or process-tree memory. Windows 11, Intel processor, 12 logical CPUs.
- **Convergence and versions:** Zero convergence warnings across 50 fits. Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0, SciPy 1.18.0, psutil 7.2.2.
- **Artifact verification:** Each per-seed OOF file was read back: 2,699 unique IDs, no nulls, aligned IDs/prompts/labels/folds, valid prediction labels and finite decision scores. Recalculated pooled balanced accuracy and per-class recall matched each saved metrics file. All fold assignments reloaded through the provenance-aware loader. The seed-42 canonical fold checksum remained unchanged.
- **Result and decision:** Stylometry's aggregate balanced-accuracy gain persisted in all five predeclared additional seeds, supporting EXP-007 as the leading candidate for further evaluation. Keep EXP-004 as the established reference baseline pending the final-model decision; class-level regressions are consistent and material.
- **Limitations:** Five seeds are descriptive robustness evidence, not a formal significance test. All assignments repartition the same 150 prompts; this does not establish performance on hidden prompts. The prior EXP-005/EXP-007 model choices were influenced by seed-42 results, so selection bias remains. Local runtime and RSS do not certify Kaggle's offline runtime or memory budget. No subsequent experiment was started.
- **Command:** `python scripts/robustness_evaluation.py --help`; `python scripts/robustness_evaluation.py`.
- **Artifacts:** Fold CSV/JSON pairs under `reports/robustness_folds_5_seed{7,21,84,123,2026}.*`; per-seed OOF and metrics under `outputs/robustness_evaluation/seed_{seed}/`; aggregate summary at `outputs/robustness_evaluation/summary.json` and execution manifest at `outputs/robustness_evaluation/run_manifest.json`.
- **Provenance/path-handling follow-up:** Re-ran using `python scripts/robustness_evaluation.py --output outputs/robustness_evaluation_provenance_rerun` after adding source hashes and support for input/output paths outside the repository. The rerun reproduced the five per-seed metric results above. It completed in **745.243 seconds** for the same measured scope, with sampled peak RSS **381.9 MiB** (6,027 samples); OOF outputs again contained 2,699 unique, non-null, fully predicted rows per seed. The aggregate summary and execution manifest bind this run to Git commit `267ed895dec92018fdfa74b722039312c964ef6e` and SHA-256 hashes of the runner and model/preprocessing/validation modules. Working tree was not clean, so the commit alone is not a complete source identifier. Files are under `outputs/robustness_evaluation_provenance_rerun/`.
- **Related audit entry:** AUD-011.

### EXP-010 — Controlled stylometric feature ablation

- **Date/time:** 2026-12-02–03; local Windows execution environment.
- **Status:** partially executed; process intentionally terminated before the individual-feature stage completed. EXP-010 completion criteria are not met.
- **Hypothesis:** The 30 stylometric features contain groups and individual features with different class-level effects; a smaller subset may preserve robust balanced accuracy while reducing complexity.
- **Baseline being compared:** The paired EXP-008 text-only (`EXP-005 word_min_df_1`) and full text-plus-30-feature (`EXP-007`) pipelines on canonical seed 42; EXP-009's same text/full pair on five predeclared additional seeds.
- **Data source and scope:** Official local training data `data/train.csv`; no test data or external resources. Five groups are defined as lexical, punctuation/symbols, capitalization, sentence/paragraph structure, and numbers/formatting from the actual 30 implemented feature names.
- **Method:** Leave one whole group out at a time. All text vectorizers, feature-branch architecture, LinearSVC settings and fold-local scaling remain those in EXP-007/008. A group is removed from the selected numeric branch and every learned preprocessing step is fitted within each training fold. Subsequent individual leave-one-feature-out variants will be limited to groups selected from group-level results; this selection makes them exploratory.
- **Validation:** Five canonical `StratifiedGroupKFold` folds, seed 42, plus the five existing saved assignments for seeds 7, 21, 84, 123 and 2026. The existing fold CSVs and sidecars are loaded through the provenance-aware validation loader and are not changed. `prompt_id` is grouping-only.
- **Artifacts:** Group OOF predictions and metrics are under ignored `outputs/exp010/group_drop_*/`; group manifests are `groups_seeds_42_manifest.json` and `groups_seeds_7_21_84_123_2026_manifest.json`. Feature-stage partial/invalid artifacts are also under `outputs/exp010/`. The report is `docs/ABLATION_ANALYSIS.md`.
- **Valid group-stage result:** All five Leave-One-Group-Out variants completed on seed 42 and the five additional EXP-009 configurations (30 variant-by-seed runs; 150 fold fits). Mean-fold BA changes (removed minus full) were: lexical −0.005926 canonical; additional-seed mean −0.002973 (sample SD 0.004670); punctuation/symbols −0.019234 canonical, additional mean −0.026368 (SD 0.005806); capitalization −0.001852 canonical, additional mean −0.001484 (SD 0.001576); sentence/paragraph structure −0.012963 canonical, additional mean −0.010598 (SD 0.002119); numbers/formatting 0.000000 canonical, additional mean +0.001413 (SD 0.001666). Punctuation/symbols and sentence/paragraph structure show the clearest consistent positive contribution; numbers/formatting appears least useful in aggregate, with mixed per-class effects. Full fold and class metrics are in `docs/ABLATION_ANALYSIS.md` and per-run JSON/OOF artifacts.
- **Runtime:** The seed-42 group command took 820.706 seconds; the five additional seeds took 3,049.061 seconds; combined observed runtime 3,869.767 seconds. Peak memory was not measured.
- **Individual-stage status and correction:** Nine features were selected for LOFO. An implementation defect caused `retained_feature_names(drop_group=..., drop_feature=...)` to remove the entire parent group instead of only the requested feature. Therefore the completed feature-stage artifacts are repeated group-removal runs, not valid individual LOFO evidence, and must not be interpreted as per-feature results. The batch was terminated while processing `feature_drop_period_frequency`, after seed 84 folds 0 and 1 had run; seeds 123 and 2026 for that variant were not started. The first eight variants finished for all six seeds but are invalid as LOFO (they duplicate their respective group removals). No valid individual-feature conclusion is reported.
- **Corrective change / verification:** Fixed `retained_feature_names` so that when both arguments are supplied it removes only `drop_feature`, and added a regression test asserting exactly one feature is removed and that it belongs to the stated group. Targeted tests passed: **10 passed** (`tests/test_experiment_010.py`, `tests/test_error_analysis.py`); `py_compile` passed. The corrected LOFO stage has not been run. Use a fresh output directory because the runner refuses to overwrite artifacts: `python scripts/run_experiment_010.py --stage features --output outputs/exp010_lofo_corrected --features lowercase_ratio uppercase_ratio digit_ratio list_marker_count multiple_consecutive_whitespace_ratio average_paragraph_length hapax_ratio long_word_ratio period_frequency --seeds 42 7 21 84 123 2026`.
- **Command:** Group stages: `python scripts/run_experiment_010.py --stage groups --seeds 42` and `python scripts/run_experiment_010.py --stage groups --seeds 7 21 84 123 2026`. The interrupted individual command used the nine features and six seeds listed above. Report generation: `python scripts/summarize_experiment_010.py`.
- **Limitations:** Additional seeds reuse the same rows/prompts and are not independent samples. The selected features were chosen after inspecting group results, so any corrected LOFO analysis remains exploratory and subject to selection bias. Group effects are not additive, and group-level evidence does not establish feature-level redundancy. Individual feature class effects, the final candidate balance, and EXP-010 completion remain unresolved. No Phase 4 model family is in scope or was started.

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

### EXP-002 — Word TF-IDF + Logistic Regression

- **Date/time:** 2026-11-01; local execution environment.
- **Status:** completed.
- **Hypothesis:** Word unigrams and bigrams provide useful lexical authorship signals on the same prompt-disjoint evaluation used for the character baseline.
- **Baseline being compared:** EXP-001, character TF-IDF + Logistic Regression.
- **Data source and scope:** Official local training data only (`data/train.csv`), 2,699 rows. Competition test data was not read by the runner.
- **Feature representation:** `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, strip_accents=None, min_df=2, max_features=None, sublinear_tf=True, norm="l2")`, sparse output, default scikit-learn word token pattern `(?u)\b\w\w+\b`.
- **Classifier / architecture:** `LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", class_weight="balanced")`.
- **Preprocessing:** A fresh `Pipeline` was fitted separately per fold. The word vocabulary and IDF values were learned from that fold's training texts only. The canonical fold loader checked the saved CSV and provenance against the current training data.
- **Validation:** Reused `reports/validation_folds_5_seed42.csv` unchanged. Five-fold `StratifiedGroupKFold`, `model` target, `prompt_id` group, seed 42. The saved fold CSV SHA-256 remained `8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de`; each validation fold held out 30 prompts and had zero group overlap.
- **Metrics:**
  - Fold balanced accuracy: 0.263155, 0.261111, 0.279630, 0.290741, 0.259259.
  - Mean fold balanced accuracy: **0.270779**; sample standard deviation: **0.013794**.
  - Overall OOF balanced accuracy: **0.270758**.
  - Overall OOF macro F1: **0.248961**.
  - Per-class OOF recall: `gpt-5.5` 0.200000; `gpt-5.6-luna` 0.206667; `gpt-5.6-sol` 0.100000; `gpt-5.6-terra` 0.186667; `gpt-6-astra` 0.406667; `gemini-3.1-pro-preview` 0.653333; `gemini-3.6-flash` 0.466667; `gemini-3.7-flash` 0.413333; `gemini-3.8-flash` 0.326667; `claude-fable-5` 0.046980; `claude-opus-4-6` 0.233333; `claude-opus-4-8` 0.146667; `claude-opus-5` 0.700000; `claude-sonnet-5` 0.206667; `qwen3.8-max` 0.173333; `glm-5.3` 0.093333; `glm-5.3-flash` 0.060000; `kimi-k3` 0.253333.
  - The complete ordered confusion matrix and per-fold recalls are saved in `outputs/exp002/metrics.json`.
- **Runtime / memory / hardware:** 10.047 seconds for the five-fold OOF run, as recorded by the runner. Peak memory was not measured. The run was local; this is not a Kaggle runtime measurement.
- **Vocabulary sizes:** 40,610; 40,536; 40,166; 40,425; and 40,570 features for folds 0–4 respectively, recorded from each fitted fold vectorizer.
- **Package versions:** Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0.
- **Artifacts:** `outputs/exp002/oof_predictions.csv` (2,699 rows, one OOF prediction per ID and 18 aligned probability columns) and `outputs/exp002/metrics.json`. Both paths are ignored by Git under `/outputs/`.
- **Result:** The run completed with finite, canonically aligned OOF probabilities and one OOF assignment per row. EXP-002 underperformed EXP-001 in standalone validation: mean fold balanced accuracy was 0.270779 versus 0.300766, pooled OOF balanced accuracy was 0.270758 versus 0.300768, and macro F1 was 0.248961 versus 0.284974. Some individual class recalls improved, including `gemini-3.6-flash` (0.366667 to 0.466667), `gemini-3.8-flash` (0.273333 to 0.326667), `gemini-3.1-pro-preview` (0.633333 to 0.653333), and `gpt-5.6-terra` (0.166667 to 0.186667); other class recalls declined. No leaderboard or hidden-test result is available.
- **Decision:** Retain EXP-002 as a measured comparison. Do not replace EXP-001 based on this result.
- **Related audit entry:** No separate durable methodological decision was made; EXP-002 followed the approved plan.
- **Limitations / next experiment:** Default word tokenization does not represent punctuation and drops one-character tokens; the character baseline remains the comparison for those patterns. Local runtime and unmeasured memory do not establish Kaggle resource use.

### EXP-003 — Character + Word TF-IDF + Logistic Regression

- **Date/time:** 2026-11-01; local execution environment.
- **Status:** completed.
- **Hypothesis:** Character and word n-grams may capture complementary authorship signals and improve classification over either representation alone.
- **Baselines being compared:** EXP-001 character TF-IDF and EXP-002 word TF-IDF, both with Logistic Regression.
- **Data source and scope:** Official local training data only (`data/train.csv`), 2,699 rows. Competition test data was not read by the runner.
- **Feature representation:** Sparse `FeatureUnion` with two raw-text branches. Character: `TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, strip_accents=None, sublinear_tf=True, norm="l2")`. Word: `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, strip_accents=None, min_df=2, max_features=None, sublinear_tf=True, norm="l2")`, using default scikit-learn word tokenization. `transformer_weights=None`; an overall row-wise `Normalizer(norm="l2")` followed the concatenation.
- **Classifier / architecture:** `LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", class_weight="balanced")`.
- **Preprocessing:** A fresh pipeline was fitted separately per fold. Both vectorizers learned their vocabularies and IDF values from that fold's training texts only. Each branch normalized its own TF-IDF rows; the final stateless row normalizer returned the concatenated representation to unit L2 norm without changing the equal relative branch scale.
- **Validation:** Reused `reports/validation_folds_5_seed42.csv` and its provenance sidecar unchanged. Five-fold `StratifiedGroupKFold`, `model` target, `prompt_id` group, seed 42. Each validation fold held out 30 prompts, contained all 18 labels, and had zero group overlap. The provenance loader checked the fold CSV checksum and source fingerprint recorded in `reports/validation_folds_5_seed42.json`; this checksum and fingerprint are maintained in that separate sidecar, not duplicated in `outputs/exp003/metrics.json`.
- **Metrics:**
  - Fold balanced accuracy: 0.285249042, 0.309259259, 0.283333333, 0.305555556, 0.300000000.
  - Mean fold balanced accuracy: **0.296679438**; sample standard deviation: **0.011798686**.
  - Overall OOF balanced accuracy: **0.296684067**.
  - Overall OOF macro F1: **0.275808130**.
  - Per-class OOF recall: `gpt-5.5` 0.200000; `gpt-5.6-luna` 0.293333; `gpt-5.6-sol` 0.126667; `gpt-5.6-terra` 0.180000; `gpt-6-astra` 0.466667; `gemini-3.1-pro-preview` 0.680000; `gemini-3.6-flash` 0.393333; `gemini-3.7-flash` 0.453333; `gemini-3.8-flash` 0.253333; `claude-fable-5` 0.046980; `claude-opus-4-6` 0.353333; `claude-opus-4-8` 0.160000; `claude-opus-5` 0.760000; `claude-sonnet-5` 0.213333; `qwen3.8-max` 0.246667; `glm-5.3` 0.120000; `glm-5.3-flash` 0.066667; `kimi-k3` 0.326667.
  - The complete per-fold and pooled confusion matrices are saved in `outputs/exp003/metrics.json`.
- **Error overlap:** Against EXP-001, EXP-003 correctly classified 123 rows EXP-001 missed, while it missed 134 rows EXP-001 classified correctly. Against EXP-002, it corrected 195 rows EXP-002 missed and missed 125 rows EXP-002 classified correctly. These are OOF row counts, aligned by ID and fold; earlier predictions were not used as training features.
- **Runtime / memory / hardware:** **85.648 seconds** for the experiment evaluation interval recorded by the runner. The timer starts after training-data and fold loading and stops before OOF DataFrame construction and artifact serialization; this is not end-to-end CLI runtime. Peak memory was not measured. This local runtime is not a Kaggle runtime measurement.
- **Vocabulary sizes by fold:** Fold 0 char 171,854 / word 40,610; fold 1 char 172,209 / word 40,536; fold 2 char 171,567 / word 40,166; fold 3 char 170,530 / word 40,425; fold 4 char 172,700 / word 40,570.
- **Package versions:** Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0.
- **Artifacts:** `outputs/exp003/oof_predictions.csv` (2,699 aligned rows and 18 probability columns) and `outputs/exp003/metrics.json`. Both are ignored by Git under `/outputs/`.
- **Result:** EXP-003 underperformed EXP-001 in standalone validation: mean fold balanced accuracy 0.296679438 versus 0.300766284, pooled OOF balanced accuracy 0.296684067 versus 0.300768084, and macro F1 0.275808130 versus 0.284974099. It outperformed EXP-002 on these three metrics (mean fold balanced accuracy 0.270779055, pooled OOF balanced accuracy 0.270758141, macro F1 0.248961378). Some class recalls improved relative to EXP-001, including `claude-opus-5` (0.700000 to 0.760000), `gemini-3.1-pro-preview` (0.633333 to 0.680000), and `kimi-k3` (0.306667 to 0.326667); other recalls declined. The observed row-level error corrections were not enough to exceed EXP-001's aggregate balanced accuracy. No leaderboard or hidden-test performance is claimed.
- **Independent review:** Approved with minor issues. The review found no critical, high, or medium severity issues. It confirmed the reported metrics, OOF alignment, error-overlap counts, and repository integrity. The two low-severity reproducibility clarifications are recorded above: runtime interval scope and separately maintained fold provenance.
- **Decision:** Retain EXP-003 as a measured complementary-feature comparison. EXP-001 remains the best standalone experiment by mean fold balanced accuracy.
- **Related audit entry:** No separate durable decision was made; the normalization and branch configuration were experiment-specific and followed the approved plan.
- **Limitations / next experiment:** Peak memory was not measured. The local run does not establish offline Kaggle resource use. EXP-003 does not replace EXP-001 on grouped-validation evidence.

### EXP-004 — Character + Word TF-IDF + LinearSVC

- **Date/time:** 2026-11-01; local execution environment.
- **Status:** completed.
- **Hypothesis:** Replacing Logistic Regression with a linear support vector classifier on the combined sparse character and word representation may improve prompt-disjoint authorship attribution.
- **Baselines being compared:** EXP-001 character TF-IDF + Logistic Regression, EXP-002 word TF-IDF + Logistic Regression, and EXP-003 combined TF-IDF + Logistic Regression.
- **Data source and scope:** Official local training data only (`data/train.csv`), 2,699 rows. Competition test data was not read or used.
- **Feature representation:** Sparse `FeatureUnion`, with no branch weights, followed by row-wise `Normalizer(norm="l2")`. Character branch matches EXP-001 (`analyzer="char"`, `(2, 5)`, `lowercase=False`, `strip_accents=None`, `sublinear_tf=True`, `norm="l2"`). Word branch matches EXP-002 (`analyzer="word"`, `(1, 2)`, `lowercase=False`, `strip_accents=None`, `min_df=2`, `max_features=None`, `sublinear_tf=True`, `norm="l2"`, default tokenization). The final combined representation remained sparse.
- **Classifier / architecture:** `LinearSVC(C=1.0, class_weight="balanced", penalty="l2", loss="squared_hinge", dual=True, tol=1e-4, multi_class="ovr", fit_intercept=True, intercept_scaling=1.0, max_iter=10000, random_state=42)`.
- **Preprocessing:** A fresh pipeline was fitted separately per fold using only that fold's training texts. Both TF-IDF vocabulary and IDF were fit within the fold. No text preprocessing was added. OOF outputs contain raw, uncalibrated `decision__{label}` scores, not probabilities; columns follow the canonical 18-label order and predictions are aligned to IDs and saved folds.
- **Validation:** Reused `reports/validation_folds_5_seed42.csv` unchanged through the provenance-checking loader, with the separate provenance sidecar `reports/validation_folds_5_seed42.json`. Five-fold `StratifiedGroupKFold`, `model` target, `prompt_id` grouping, seed 42; each fold was prompt-disjoint and represented the expected 18 classes. The fold CSV and sidecar were not modified.
- **Metrics:**
  - Fold balanced accuracy: 0.301915709, 0.311111111, 0.316666667, 0.322222222, 0.314814815.
  - Mean fold balanced accuracy: **0.313346105**; sample standard deviation: **0.007543505**.
  - Overall OOF balanced accuracy: **0.313353219**.
  - Overall OOF macro F1: **0.297933130**.
  - Per-class OOF recall and pooled confusion matrix are saved in `outputs/exp004/metrics.json`.
- **Convergence:** `n_iter_` was 24 for each of the five folds. The runner captured and reported convergence warnings; there were **zero warnings**. No hyperparameters were changed during execution.
- **Error overlap:** Against EXP-001, EXP-004 corrected 206 rows that EXP-001 missed and missed 172 rows EXP-001 classified correctly. Against EXP-002, it corrected 241 rows that EXP-002 missed and missed 126 rows EXP-002 classified correctly. Against EXP-003, it corrected 154 rows EXP-003 missed and missed 109 rows EXP-003 classified correctly. Row comparisons were aligned by ID, true label, and fold.
- **Runtime / memory / hardware:** **50.809 seconds** for the experiment evaluation interval, excluding initial data/fold loading and artifact serialization; this is not end-to-end CLI runtime. Peak memory was not measured. This local runtime does not establish Kaggle runtime.
- **Vocabulary sizes by fold:** Fold 0 char 171,854 / word 40,610; fold 1 char 172,209 / word 40,536; fold 2 char 171,567 / word 40,166; fold 3 char 170,530 / word 40,425; fold 4 char 172,700 / word 40,570.
- **Package versions:** Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0.
- **Artifacts:** `outputs/exp004/oof_predictions.csv` (2,699 rows with predictions and 18 canonically ordered decision-score columns) and `outputs/exp004/metrics.json`. The OOF schema stores decision scores rather than probabilities because `LinearSVC` does not provide probabilities. Fold provenance checksum and source fingerprint are maintained in the separate validation sidecar and checked by the provenance loader; `metrics.json` does not independently contain the full provenance information.
- **Result:** EXP-004 achieved higher mean fold balanced accuracy than EXP-001 (0.313346105 vs. 0.300766284), EXP-002 (0.270779055), and EXP-003 (0.296679438) on the shared grouped folds. Pooled OOF balanced accuracy was 0.313353219 and macro F1 was 0.297933130. This is measured validation evidence only; it does not establish statistical significance, leaderboard performance, or hidden-test performance.
- **Decision:** Retain EXP-004 as the strongest measured candidate by mean fold balanced accuracy so far; keep EXP-001 as the single-branch character baseline/reference.
- **Related audit entry:** No separate durable methodological decision was made; EXP-004 followed the approved experiment plan.
- **Limitations / next experiment:** Peak memory was not measured. Decision scores are uncalibrated and must not be treated as probabilities. Local runtime does not establish offline Kaggle resource use. Continue with planned controlled ablations; do not infer test performance from this validation run.

### EXP-005 — Controlled TF-IDF and LinearSVC ablations

- **Date/time:** 2026-11-02; local Windows execution environment.
- **Status:** completed; independent review verdict **APPROVED WITH MINOR ISSUES**. The reviewer found no critical, high, or medium severity issues.
- **Hypothesis:** Controlled changes to LinearSVC regularization, character/word n-grams, word `min_df`, character vocabulary cap, and class weighting may improve the EXP-004 combined sparse-text reference.
- **Baseline being compared:** Exact EXP-004 combined character + word TF-IDF with LinearSVC rerun first as `ref_exp004`.
- **Data source and scope:** `data/train.csv` (2,699 training rows) only. Competition test data was not loaded. All ten configurations used the canonical persisted five folds and the provenance-checking loader.
- **Shared configuration:** Sparse `FeatureUnion` of character and word TF-IDF, no branch weights, row-wise final L2 normalization, then `LinearSVC`. The unchanged EXP-004 branches use character `(2, 5)` and word `(1, 2)` with `min_df=2`; the classifier is `C=1.0`, `class_weight="balanced"`, `penalty="l2"`, `loss="squared_hinge"`, `dual=True`, `tol=1e-4`, `multi_class="ovr"`, `fit_intercept=True`, `intercept_scaling=1.0`, `max_iter=10000`, `random_state=42`. Each candidate changes only its named factor:

  | Configuration | Single change from reference |
  |---|---|
  | `ref_exp004` | No change; exact EXP-004 configuration |
  | `svc_c_0p1` | `LinearSVC(C=0.1)` |
  | `svc_c_10` | `LinearSVC(C=10.0)` |
  | `char_ngram_2_4` | Character `ngram_range=(2, 4)` |
  | `char_ngram_3_5` | Character `ngram_range=(3, 5)` |
  | `word_ngram_1_1` | Word `ngram_range=(1, 1)` |
  | `word_min_df_1` | Word `min_df=1` |
  | `word_min_df_3` | Word `min_df=3` |
  | `char_max_features_100k` | Character `max_features=100000` |
  | `svc_unweighted` | `LinearSVC(class_weight=None)` |

- **Preprocessing and OOF:** A fresh pipeline and both vectorizers were fit inside each fold using that fold's training texts only. The outputs contain one row per training ID and fold-aligned `decision__{label}` scores in canonical label order. Scores are uncalibrated decision values, not probabilities.
- **Validation:** Five-fold `StratifiedGroupKFold`, `model` target, `prompt_id` groups, seed 42. The same saved assignments and provenance sidecar used by EXP-001–004 were reused without regeneration. The runner's EXP-004 reference gate passed: 2,699 row identities, true labels, predictions and fold assignments matched; decision scores matched with `rtol=1e-10`, `atol=1e-12`; recorded metrics matched. Independent review confirmed the reference decision-score maximum absolute difference was 0.0.
- **Metrics:** The table reports fold balanced accuracy in fold order 0–4, mean fold balanced accuracy, sample standard deviation, pooled OOF balanced accuracy and pooled OOF macro F1. These values were independently recalculated from saved OOF predictions and matched `metrics.json`.

  | Configuration | Fold balanced accuracy (0–4) | Mean | Sample SD | Pooled OOF BA | OOF Macro F1 |
  |---|---|---:|---:|---:|---:|
  | `ref_exp004` | 0.301915709, 0.311111111, 0.316666667, 0.322222222, 0.314814815 | 0.313346105 | 0.007543505 | 0.313353219 | 0.297933130 |
  | `svc_c_0p1` | 0.296360153, 0.309259259, 0.294444444, 0.311111111, 0.283333333 | 0.298901660 | 0.011456978 | 0.298901317 | 0.276055573 |
  | `svc_c_10` | 0.289016603, 0.305555556, 0.311111111, 0.312962963, 0.316666667 | 0.307062580 | 0.010855552 | 0.307059408 | 0.294919091 |
  | `char_ngram_2_4` | 0.313026820, 0.324074074, 0.316666667, 0.307407407, 0.309259259 | 0.314086845 | 0.006622770 | 0.314101417 | 0.300629523 |
  | `char_ngram_3_5` | 0.296360153, 0.301851852, 0.303703704, 0.309259259, 0.311111111 | 0.304457216 | 0.005921403 | 0.304461844 | 0.288969143 |
  | `word_ngram_1_1` | 0.303767561, 0.311111111, 0.320370370, 0.301851852, 0.320370370 | 0.311494253 | 0.008809021 | 0.311508824 | 0.299157739 |
  | `word_min_df_1` | 0.298212005, 0.322222222, 0.325925926, 0.322222222, 0.318518519 | **0.317420179** | 0.011052457 | **0.317432264** | **0.301315168** |
  | `word_min_df_3` | 0.294508301, 0.303703704, 0.307407407, 0.309259259, 0.316666667 | 0.306309068 | 0.008112272 | 0.306311211 | 0.291949145 |
  | `char_max_features_100k` | 0.303767561, 0.311111111, 0.316666667, 0.312962963, 0.320370370 | 0.312975734 | 0.006256418 | 0.312985334 | 0.297894592 |
  | `svc_unweighted` | 0.301915709, 0.311111111, 0.316666667, 0.322222222, 0.314814815 | 0.313346105 | 0.007543505 | 0.313353219 | 0.297912742 |

- **Per-class recall and confusion:** Each configuration's canonical 18-class pooled and fold recalls and confusion matrices are recorded in its `metrics.json`. The independent review recalculated pooled per-class recall and confusion matrices from OOF predictions and confirmed agreement. No class distribution correction was applied.
- **Runtime and memory:** The successful batch manifest reports 514.520 seconds total wall time for the ten sequential configuration workers, under the approved 30-minute budget. `evaluation_seconds` below is the measured model-evaluation interval for each worker, not end-to-end CLI time. Process memory was measured by the Windows supervisor using `psutil==7.2.2`: it samples the Python worker and live descendants' aggregate current working set (`wset`) every 100 ms. “Peak sampled WSS” is the maximum sampled aggregate in MiB. “Peak sum upper bound” is the sum of each observed process's OS-reported `peak_wset` values in MiB; it is not a simultaneous aggregate peak. These are process-tree working-set measurements, not total system memory consumption.

  | Configuration | Evaluation seconds | Peak sampled WSS (MiB) | Sum of individual process peaks upper bound (MiB) |
  |---|---:|---:|---:|
  | `ref_exp004` | 43.311 | 409.016 | 413.918 |
  | `svc_c_0p1` | 40.078 | 407.754 | 420.297 |
  | `svc_c_10` | 62.261 | 405.355 | 410.672 |
  | `char_ngram_2_4` | 36.176 | 310.535 | 318.719 |
  | `char_ngram_3_5` | 50.893 | 391.703 | 393.836 |
  | `word_ngram_1_1` | 48.845 | 379.441 | 386.758 |
  | `word_min_df_1` | 53.527 | 467.914 | 469.559 |
  | `word_min_df_3` | 47.666 | 399.000 | 406.656 |
  | `char_max_features_100k` | 51.091 | 373.078 | 395.547 |
  | `svc_unweighted` | 54.601 | 409.184 | 414.500 |

- **Convergence and iterations:** No convergence warnings were captured in any fold (0 total across 50 fits). `n_iter_` by folds 0–4: `ref_exp004` 24,24,24,24,24; `svc_c_0p1` 11,11,11,11,11; `svc_c_10` 41,42,42,41,41; `char_ngram_2_4` 26,26,25,25,26; `char_ngram_3_5` 24,24,24,24,24; `word_ngram_1_1` 26,26,26,26,26; `word_min_df_1` 22,22,22,22,22; `word_min_df_3` 26,25,25,25,25; `char_max_features_100k` 25,24,25,24,25; `svc_unweighted` 24,24,24,24,24.
- **Independent review and metric verification:** Verdict **APPROVED WITH MINOR ISSUES**. No critical, high, or medium severity issues were found. The review independently checked OOF coverage, label and fold alignment, finite decision scores, metrics, EXP-004 reference equivalence and configuration comparisons. One `svc_unweighted` row has a changed wrong prediction versus the reference; correctness, balanced accuracy and per-class recall are unchanged, while macro F1 differs slightly. The review identified low-severity test gaps around full supervisor subprocess/timeout integration and actual Windows memory sampling; details are recorded in the audit.
- **Result and comparison:** `word_min_df_1` is the best measured candidate so far by mean fold balanced accuracy (0.317420179) and also has the best pooled OOF balanced accuracy (0.317432264) and macro F1 (0.301315168) among this batch. It exceeds the EXP-004 reference's mean fold BA 0.313346105 on these shared validation folds. This is not a claim of statistical significance or hidden-test improvement. Nine variants were compared on the same folds, so selection bias is a limitation; one fold for `word_min_df_1` is below reference, and per-class recall changes are mixed. EXP-004 remains the reference baseline; `word_min_df_1` is a candidate, not the definitive competition model.
- **First attempt:** An earlier supervisor attempt stopped after a bookkeeping `TypeError` after the reference worker completed. It is recorded separately under `outputs/exp005_attempt1/`; the successful run used the approved configuration and all ten configurations completed. The first attempt did not contribute to the successful result table.
- **Package versions:** Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0, psutil 7.2.2.
- **Artifacts:** `outputs/exp005/run_manifest.json`, `outputs/exp005/comparison_summary.json`, and each configuration's `oof_predictions.csv` and `metrics.json` under `outputs/exp005/{configuration_id}/`. The manifest records all ten configurations completed, the reference check verified, batch wall time, memory metadata, and no convergence warnings. Outputs are ignored by Git.
- **Decision:** Close the Phase 2 sparse-text baseline and controlled-ablation work. Keep EXP-004 as the reference baseline and `word_min_df_1` as the current best measured candidate for later assessment. Do not declare a final competition model or make a statistical-significance or hidden-test claim.
- **Related audit entry:** AUD-008.
- **Limitations / next experiment:** All comparisons share one five-fold validation protocol; trying nine configurations creates selection bias and does not support significance claims. The measured memory scope is sampled aggregate process working set and may miss transient peaks; it is not total system memory. Tests do not exercise the entire supervisor/Windows sampling lifecycle. Local runtime and memory do not establish Kaggle offline resource use. Proceed to Phase 3 as a planned next stage; retain the baseline and candidate distinctions.

### EXP-006 — Numeric stylometric features + Logistic Regression

- **Date/time:** 2026-11-04 21:16 America/Sao_Paulo; local Windows execution environment.
- **Status:** completed.
- **Hypothesis:** The 30 deterministic numeric stylometric features may contain enough authorship signal to classify the 18 labels without a TF-IDF or raw-text predictive branch.
- **Baseline being compared:** EXP-004 combined TF-IDF + LinearSVC reference and EXP-005 `word_min_df_1` candidate; this is a standalone numeric-feature assessment, not a tuned comparison.
- **Data source and scope:** Official local training data only (`data/train.csv`), 2,699 rows. The runner reads the train path only; competition test data was not loaded.
- **Feature representation:** `name_that_llm.stylometry.extract_feature_matrix` applied to the `text` column only; all 30 existing features in `FEATURE_NAMES` order, dense `float64`. No IDs, prompt IDs, labels, external NLP resources, feature selection, or dimensionality reduction were used to construct features.
- **Classifier / architecture:** scikit-learn `Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(...))])`.
- **Hyperparameters:** `StandardScaler()` defaults (`with_mean=True`, `with_std=True`); `LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", class_weight="balanced")`.
- **Preprocessing:** Feature extraction is a deterministic passage-only transform and is computed once. The learned scaler is fitted independently by the pipeline inside each fold using that fold's training rows. No hyperparameter tuning or alternative classifiers were evaluated. Zero convergence warnings were observed.
- **Validation:** Reused `reports/validation_folds_5_seed42.csv` with its provenance sidecar unchanged. Five-fold `StratifiedGroupKFold`, target `model`, groups `prompt_id`, seed 42. The existing provenance loader verified the fold file, source fingerprint, five folds, complete class representation and zero prompt overlap. Each training row received exactly one OOF prediction. Fold CSV SHA-256 before/after matched the canonical hash `8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de`.
- **Metrics:**
  - Fold balanced accuracy (0–4): 0.246360153, 0.270370370, 0.270370370, 0.212962963, 0.251851852.
  - Mean fold balanced accuracy: **0.250383142**; sample standard deviation: **0.023545647**.
  - Overall pooled OOF balanced accuracy: **0.250385285**.
  - Overall pooled OOF macro F1: **0.231970114**.
  - Per-class OOF recall: `gpt-5.5` 0.326667; `gpt-5.6-luna` 0.100000; `gpt-5.6-sol` 0.053333; `gpt-5.6-terra` 0.073333; `gpt-6-astra` 0.440000; `gemini-3.1-pro-preview` 0.666667; `gemini-3.6-flash` 0.280000; `gemini-3.7-flash` 0.320000; `gemini-3.8-flash` 0.233333; `claude-fable-5` 0.040268; `claude-opus-4-6` 0.360000; `claude-opus-4-8` 0.133333; `claude-opus-5` 0.366667; `claude-sonnet-5` 0.300000; `qwen3.8-max` 0.366667; `glm-5.3` 0.093333; `glm-5.3-flash` 0.166667; `kimi-k3` 0.186667.
  - Confusion matrix, with the canonical 18-class order, is saved in `outputs/exp006/metrics.json` under `overall_oof.confusion_matrix`. Largest off-diagonal counts include `gemini-3.8-flash`→`gemini-3.7-flash` (37), `gemini-3.6-flash`→`gemini-3.7-flash` (35), `gemini-3.7-flash`→`gemini-3.8-flash` (32), and `kimi-k3`→`gpt-5.5` / `glm-5.3`→`claude-opus-5` (29 each).
- **Runtime / memory / hardware:** Evaluation interval **1.978 seconds**, measured from feature extraction through the five-fold evaluation, excluding train CSV/fold loading and artifact serialization. Memory was not measured. Windows 11, Intel processor, 12 logical CPUs reported.
- **Package versions:** Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0.
- **Artifacts:** `outputs/exp006/oof_predictions.csv` and `outputs/exp006/metrics.json`. OOF rows retain the established `id`, `prompt_id`, `fold`, `y_true`, `y_pred` columns followed by canonically ordered `prob__{label}` columns. Outputs are ignored by Git.
- **Result:** EXP-006 completed with valid OOF coverage, finite probabilities, canonical class alignment and metrics. Its mean fold balanced accuracy (0.250383142) is below EXP-004 (0.313346105) and the EXP-005 `word_min_df_1` candidate (0.317420179) on the same persisted folds.
- **Decision:** Record the numeric stylometric branch as a standalone negative result; do not select it as a standalone candidate. This does not rule out a later controlled combination with sparse text.
- **Related audit entry:** None; this executed the already planned Phase 3 numeric-feature candidate without a change to durable validation or data-source policy.
- **Limitations / next experiment:** Results come from one fixed grouped-validation protocol and do not establish statistical significance or hidden-test performance. Several class recalls remain very low; confusion among Gemini Flash siblings is prominent. Memory was not measured. Phase 3 remains open; EXP-007 was pending at the time EXP-006 was completed. A future combined-feature experiment must reuse the same folds and fit any learned preprocessing within each fold.

### EXP-007 — TF-IDF + stylometric features

- **Date/time:** 2026-11-04; local Windows execution environment.
- **Status:** completed.
- **Hypothesis:** Adding the 30 deterministic stylometric features to the selected EXP-005 `word_min_df_1` representation may provide complementary prompt-disjoint classification signal.
- **Baseline being compared:** EXP-005 `CONFIGS["word_min_df_1"]`; EXP-004 remains the reference baseline. EXP-006 provides a standalone numeric comparison.
- **Data source and scope:** Official local training data only (`data/train.csv`), 2,699 rows. The runner does not accept or load competition test data.
- **Feature representation:** The exact EXP-005 `word_min_df_1` character and word `TfidfVectorizer` configurations are used. A third branch extracts the fixed 30 `FEATURE_NAMES` from `text` only. No labels or IDs enter the feature transform.
- **Classifier / architecture:** Three-branch scikit-learn `FeatureUnion` (character TF-IDF, word TF-IDF, stylometry) followed by the selected EXP-005 `LinearSVC` configuration.
- **Hyperparameters:** Character analyzer `char`, n-grams (2,5), `lowercase=False`, `strip_accents=None`, `sublinear_tf=True`, `norm="l2"`, `min_df=1`, no feature cap. Word analyzer `word`, n-grams (1,2), default tokenizer and token pattern `(?u)\b\w\w+\b`, `lowercase=False`, `strip_accents=None`, `sublinear_tf=True`, `norm="l2"`, `min_df=1`, no feature cap. LinearSVC: `C=1.0`, `class_weight="balanced"`, `penalty="l2"`, `loss="squared_hinge"`, `dual=True`, `tol=1e-4`, one-vs-rest, intercept enabled, scaling 1.0, `max_iter=10000`, `random_state=42`.
- **Branch scaling and preprocessing:** Each TF-IDF branch uses its configured per-row L2 normalization. Stylometry is passed through `StandardScaler()` and per-row L2 `Normalizer`, then converted to CSR. The unweighted sparse union gives each nonzero unit-normalized branch one-third of the concatenated squared L2 energy, followed by a final row L2 normalizer. The vectorizers and scaler are fitted within each fold's training partition; the deterministic text-only feature extraction itself is label-independent.
- **Validation:** Five-fold `StratifiedGroupKFold`, target `model`, groups `prompt_id`, seed 42. Reused `reports/validation_folds_5_seed42.csv` and provenance sidecar unchanged. Fold CSV SHA-256 before/after: `8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de`; source data fingerprint: `c4c2ef0ac11bf655ede2a7ef00bdf58a18c5b5f1b656a0f2c46c94b945f2dbc5`. Before fitting, the runner validated matching EXP-005, EXP-004 and EXP-006 OOF references and metrics. IDs, labels, folds and decision-score label order were independently checked after output creation.
- **Metrics:**
  - Fold balanced accuracy (0–4): 0.352043423, 0.333333333, 0.342592593, 0.324074074, 0.342592593.
  - Mean fold balanced accuracy: **0.338927203**; sample standard deviation: **0.010616169**.
  - Overall pooled OOF balanced accuracy: **0.338913746**.
  - Overall pooled OOF macro F1: **0.309542886**.
  - Against EXP-005 `word_min_df_1`, pooled OOF BA delta was **+0.021481481** and pooled OOF macro F1 delta **+0.008227718**. Mean-fold BA delta was **+0.021507024**; all five fold deltas were positive: +0.053831418, +0.011111111, +0.016666667, +0.001851852, +0.024074074.
  - Per-class pooled OOF recall (canonical order): `gpt-5.5` 0.400000; `gpt-5.6-luna` 0.220000; `gpt-5.6-sol` 0.080000; `gpt-5.6-terra` 0.133333; `gpt-6-astra` 0.620000; `gemini-3.1-pro-preview` 0.786667; `gemini-3.6-flash` 0.340000; `gemini-3.7-flash` 0.400000; `gemini-3.8-flash` 0.346667; `claude-fable-5` 0.067114; `claude-opus-4-6` 0.600000; `claude-opus-4-8` 0.146667; `claude-opus-5` 0.686667; `claude-sonnet-5` 0.380000; `qwen3.8-max` 0.400000; `glm-5.3` 0.080000; `glm-5.3-flash` 0.160000; `kimi-k3` 0.253333.
  - The canonical 18-by-18 confusion matrix is saved in `outputs/exp007/metrics.json`. Largest off-diagonal counts include `gemini-3.8-flash`→`gemini-3.7-flash` (42), `gemini-3.7-flash`→`gemini-3.8-flash` (36), `gemini-3.6-flash`→`gemini-3.1-pro-preview` (35), `glm-5.3`→`claude-opus-5` (34), and `gemini-3.6-flash`→`gemini-3.7-flash` (34).
- **Error comparison:** On shared OOF rows versus EXP-005, 320 EXP-005 errors were corrected and 262 previously correct rows regressed. Net pooled performance is higher, but the errors are not uniformly improved: recall fell for several labels, including `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gemini-3.6-flash`, `claude-opus-4-8`, and `glm-5.3`.
- **Runtime / memory / hardware:** Evaluation interval **63.509 seconds** for the five-fold experiment; memory was not measured. Windows 11, Intel processor, 12 logical CPUs reported.
- **Convergence and package versions:** No convergence warnings across five fits; fold `n_iter_`: 26, 27, 27, 27, 28. Python 3.12.8, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0, SciPy 1.18.0.
- **Artifact verification:** Saved OOF artifact has 2,699 unique IDs in training order, aligned labels/folds, finite decision scores in canonical label order, and decision-score argmax predictions matching `y_pred`. Metrics were independently recomputed from OOF rows and matched. Protected fold and EXP-004/005/006 artifacts retained their pre-run hashes. Outputs are ignored by Git.
- **Result and decision:** The combined representation exceeded EXP-005 on mean-fold BA, pooled OOF BA and pooled OOF macro F1; fold BA was higher in all five shared folds. Record this as a promising candidate result; do not promote it as the reference or claim significance or hidden-test benefit. EXP-004 remains the reference and EXP-005 `word_min_df_1` remains a candidate pending broader review. Phase 3 remains in progress.
- **Limitations / next steps:** This is a single fixed-fold comparison with no significance test; EXP-005 was selected from prior same-fold ablations, so inherited selection bias remains. One fold's gain is small, several class recalls remain weak or declined, and memory was not measured. Local Windows timing does not establish Kaggle offline runtime. EXP-007 did not tune relative branch weights, classifier parameters or feature subsets; changing them requires a separate controlled experiment.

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
