# Experiment plan — Name That LLM

**Status:** proposed sequence; adjust only when evidence justifies it.  
**Primary metric:** grouped-validation balanced accuracy.

## Operating principles

1. Freeze and reuse the same prompt-grouped folds when comparing experiments.
2. Establish a reproducible baseline before introducing complexity.
3. Change one meaningful factor at a time where possible.
4. Save OOF predictions for each candidate model using consistent row and class ordering.
5. Record results in `EXPERIMENT_LOG.md`; record material methodological decisions in `DEVELOPMENT_AUDIT.md`.
6. Do not promote an approach based on a single fold or leaderboard movement alone.

## Phase 0 — Repository and data reconnaissance

- Inspect the repository, existing notebooks, scripts, tests, dependency files and Git state.
- Inspect the actual competition files and confirm schema, labels, row counts, class distribution, missing data, duplicates, text lengths and prompt structure.
- Confirm the Kaggle input/output paths and installed package versions.
- Check whether there are existing notebooks or experiments to preserve.
- Record verified facts and unresolved differences in `PROJECT_BRIEF.md` and `DEVELOPMENT_AUDIT.md`.

**Exit criteria:** input schema and repository state documented; no modeling assumptions silently accepted.

## Phase 1 — Validation harness

- Implement prompt-disjoint cross-validation, preferably `StratifiedGroupKFold` with `model` as target and `prompt_id` as group, when the resulting folds are valid.
- Fall back to `GroupKFold` or another defensible grouped method if necessary; document why.
- Verify no `prompt_id` overlap between train and validation in any fold.
- Verify all relevant classes occur in validation folds.
- Persist fold assignments and a deterministic seed.
- Implement balanced accuracy, per-class recall, macro F1 as a secondary metric, and confusion analysis.
- Add tests for group separation, label alignment and metric calculations.

**Exit criteria:** deterministic, tested fold generation and metric reporting.

## Phase 2 — Sparse-text baseline

Run controlled comparisons on identical folds:

1. Character TF-IDF + Logistic Regression. **Completed as EXP-001.**
2. Word TF-IDF + Logistic Regression. **Completed as EXP-002:** mean fold balanced accuracy 0.270779 versus EXP-001's 0.300766; pooled OOF balanced accuracy 0.270758 versus 0.300768; OOF macro F1 0.248961 versus 0.284974. EXP-002 underperformed overall in standalone validation, although some individual class recalls improved (including Gemini 3.1 Pro Preview, Gemini 3.6 Flash, Gemini 3.8 Flash, and GPT 5.6 Terra). See `docs/EXPERIMENT_LOG.md` for exact values and artifacts.
3. Character + word TF-IDF + Logistic Regression. **Completed as EXP-003:** mean fold balanced accuracy 0.296679, pooled OOF balanced accuracy 0.296684, and macro F1 0.275808. It underperformed EXP-001 overall (mean fold BA 0.300766), but outperformed EXP-002 (mean fold BA 0.270779); some class recalls improved over EXP-001. OOF comparison found 123 rows corrected from EXP-001 errors and 134 EXP-001-correct rows missed by EXP-003. EXP-001 remains the strongest standalone baseline by mean fold balanced accuracy. See `docs/EXPERIMENT_LOG.md` for fold scores, per-class recalls, vocabulary sizes, error-overlap counts, runtime, and artifacts.
4. Character + word TF-IDF + LinearSVC. **Completed as EXP-004:** mean fold balanced accuracy 0.313346, pooled OOF balanced accuracy 0.313353, and macro F1 0.297933. It exceeded EXP-001 (mean fold BA 0.300766), EXP-002 (0.270779), and EXP-003 (0.296679) on the shared validation folds. It corrected 206 EXP-001 errors and regressed on 172 EXP-001-correct rows. EXP-004 is the strongest measured candidate by mean fold balanced accuracy so far; EXP-001 remains the single-branch character reference. This is grouped-validation evidence, not a significance or hidden-test claim. See `docs/EXPERIMENT_LOG.md` for exact metrics, per-class recalls, convergence, decision-score OOF schema, runtime, and artifacts.
5. Sensible regularization, n-gram range, `min_df`, feature cap and class-weight ablations. **Completed as EXP-005.** The EXP-004 reference rerun matched its saved OOF predictions and metrics. All nine approved ablations completed and received an independent review (APPROVED WITH MINOR ISSUES). `word_min_df_1` is the current best measured candidate by mean fold balanced accuracy (0.317420179; pooled OOF balanced accuracy 0.317432264; macro F1 0.301315168), compared with EXP-004's 0.313346105 mean fold balanced accuracy. The selected ablation improves the aggregate validation metrics observed here, but this does not establish statistical significance or hidden-test improvement. EXP-004 remains the reference baseline; `word_min_df_1` is not declared the definitive competition model. See `docs/EXPERIMENT_LOG.md` for configurations, fold metrics, runtime, memory, iteration counts and review evidence.

**Phase 2 status: complete.** EXP-001 through EXP-005 were executed on the canonical folds; OOF predictions, fold scores, per-class recall, runtime and memory notes are recorded. The approved EXP-005 batch completed within its 30-minute budget, and memory was measured for each configuration. This status is subject to the documented limitation that memory is a sampled process-tree working-set measurement, not total system memory or a continuous lifetime peak, and to validation-selection bias from comparing nine ablations on the same folds. No significance or hidden-test claim is made. EXP-004 remains the reference baseline and `word_min_df_1` remains a candidate for later assessment.

Keep raw text for at least one branch. Do not globally lowercase or remove Unicode punctuation before measuring its effect. Fit vectorizers inside each training fold.

**Exit criteria:** reproducible baseline with OOF predictions, fold scores, per-class recall, runtime and memory notes.

## Phase 3 — Stylometric features

**Status: in progress.** EXP-006 (numeric stylometric features + Logistic Regression) and EXP-007 (TF-IDF + stylometric features) are complete and logged in `docs/EXPERIMENT_LOG.md`. EXP-007 improved mean fold balanced accuracy over the EXP-005 `word_min_df_1` candidate in all five canonical folds, but it was evaluated on one fixed fold assignment and some per-class recalls declined. Treat it as promising evidence, not a final selection.

Add a compact, interpretable numeric feature branch, for example:
- character, word and sentence counts;
- mean and dispersion of word/sentence lengths;
- lexical diversity and repetition ratios;
- punctuation, quote, apostrophe, dash and Unicode mark frequencies;
- paragraph, list and whitespace patterns;
- optional function-word or part-of-speech frequencies, if the required tokenizer/model is available offline.

Compare features alone and combined with sparse TF-IDF. Use a numeric-model candidate such as Logistic Regression or a tree-based model only when appropriate. Avoid hundreds of unvalidated features.

### EXP-008 — Paired stylometry ablation rerun

**Status: completed on the canonical saved folds.** Per the approved experiment scope, EXP-008 reran the EXP-005 `word_min_df_1` text-only pipeline and the exact EXP-007 text-plus-stylometry pipeline from scratch on the same five seed-42 folds. The stylometry arm improved balanced accuracy on all five folds; mean fold BA was 0.338927 versus 0.317420 for text-only. Per-class recall trade-offs and the full metrics are recorded in `docs/EXPERIMENT_LOG.md` and `outputs/exp008/metrics.json`. This is a paired same-fold reproduction, not an independent-seed robustness check; Phase 3 remains open until the feature's value and class-level trade-offs are sufficiently reviewed.

The previously proposed additional-seed study was not part of the approved EXP-008 execution and was not run. Any change to the canonical validation protocol needs a separate documented approval. No subsequent experiment is started by this update.

**Phase 3 exit criteria:** review stylometry's aggregate gain alongside the material class-level regressions and, if needed, obtain approval for a separately scoped independent-seed robustness study. Closing this phase does not select a final competition model.

### EXP-009 — Independent-seed robustness evaluation

**Status: completed.** The five additional assignments used predeclared seeds **7, 21, 84, 123, and 2026**, each with five `StratifiedGroupKFold` folds, `model` as target and `prompt_id` as group. CSV assignments and provenance sidecars are saved under `reports/`; the canonical seed-42 artifacts remain unchanged. The unchanged EXP-005 `word_min_df_1` text-only pipeline and EXP-007 text-plus-stylometry pipeline were rerun on each seed, with vectorizers and stylometry scaling fit only within each fold's training partition. All splits passed complete-class and zero-group-overlap checks. The stylometry arm improved mean fold balanced accuracy in all five seeds (mean paired delta +0.026519; 21/25 individual folds). See EXP-009 in `docs/EXPERIMENT_LOG.md` for class-level trade-offs, fold metrics, runtime, memory and limitations.

The additional seeds test sensitivity to prompt partitioning. They do not remove all model-selection bias because EXP-005 and EXP-007 were previously compared on seed 42. This study does not authorize any subsequent experiment or final model promotion by itself. No subsequent experiment is started by this update.

**Post-EXP-009 error review:** The paired OOF analysis is complete in `docs/ERROR_ANALYSIS.md`. It found stable aggregate improvement alongside stable per-class regressions, so Phase 3 remains open.

### EXP-010 — Controlled stylometric feature ablation (partial)

**Status: partially executed; not complete.** All five leave-one-group-out variants ran on the canonical seed-42 folds and the five saved EXP-009 assignments. Punctuation/symbols and sentence/paragraph structure showed the clearest aggregate contributions; numbers/formatting was near-neutral or slightly beneficial to remove in aggregate, with mixed class effects. Full fold and class results are in `docs/ABLATION_ANALYSIS.md` and `docs/EXPERIMENT_LOG.md`.

The selected individual-feature stage was stopped at the user's request after the run exposed a selector defect: purported single-feature removals actually removed their full parent groups. Those artifacts are not valid LOFO evidence. The selector was corrected and a regression test passed, but the corrected LOFO stage has not run. EXP-010 therefore does not satisfy its completion criteria, and no reduced feature set is selected. EXP-007 remains the full-feature candidate; a 27-feature variant without `numbers_formatting` is only a tentative Phase 3 candidate pending corrected LOFO and paired confirmation. EXP-004 remains the reference baseline.

**Next Phase 3 work:** rerun the nine prioritized LOFO variants using a fresh output directory, then confirm at most one reduced configuration against the full 30-feature arm on the same six saved fold configurations. Include fold and class metrics, especially for labels that lost recall in EXP-008/009. Do not start Phase 4 before the user scopes that work. The five additional assignments reuse the same source dataset and are not statistically independent.

## Phase 4 — Complementary classifiers

- Evaluate ComplementNB or an NB-SVM-style approach on sparse text if implementation and validation costs are justified.
- Consider LightGBM/CatBoost on numeric stylometric features, not as the default classifier for a huge sparse n-gram matrix.
- Analyze sibling-model confusions and per-class recall before adding specialized classifiers.

**Exit criteria:** at least one candidate provides stable OOF improvement or useful complementary errors.

## Phase 5 — External data and pretrained representations (optional, gated)

Before use, verify:
- exact model names/versions and generation settings where available;
- label provenance and whether labels can be mapped to the competition's 18 classes without guessing;
- licenses, terms, attribution and competition-rule compatibility;
- duplicates or overlap with official data;
- artifact availability as an attached Kaggle input with no download during scoring.

Keep official-data-only results as a separate reference. Do not let a much larger external corpus silently dominate training. Record every source and inclusion/exclusion decision in the audit.

Transformer embeddings or fine-tuning are optional. Test frozen embeddings before full fine-tuning; require evidence of grouped-validation benefit and a measured offline runtime/memory budget. Maintain a sparse baseline fallback.

**Exit criteria:** external/pretrained candidate is traceable, legally usable, available offline and improves robust validation.

## Phase 6 — Ensemble and structured experiments (optional)

- Generate OOF predictions on the same folds for all candidates.
- Confirm probability/score semantics and class-column alignment before combining outputs.
- Test simple averaging or a small weighted blend first; fit blend weights using OOF data only and avoid overfitting a tiny validation set.
- A provider-first hierarchical classifier or pairwise specialist is exploratory only. Compare it with the direct 18-class model and account for cascading errors.
- Do not impose a fixed number of each model in the hidden test.

**Exit criteria:** blend improves grouped OOF performance consistently and does not materially damage weak classes.

## Phase 7 — Final Kaggle notebook

- Refit the selected pipeline on all official labeled training rows (and only approved external data).
- Use only artifacts available in the offline Kaggle environment.
- Predict every test row, even when the interactive test has only three rows.
- Write `/kaggle/working/submission.parquet`.
- Read the Parquet back and verify exact column names/order, number of rows, one unique output per test ID, no nulls, and valid labels.
- Measure the full notebook runtime under the intended offline environment; remain below 9 hours.
- Keep a simple CPU-capable fallback path if the chosen approach depends on GPU or large assets.

**Exit criteria:** a complete offline run meets the artifact contract and runtime limit.

## Experiment prioritization

| Priority | Experiment family | Reason |
|---|---|---|
| P0 | Data audit and grouped validation | Prevents misleading scores and leakage |
| P0 | Character/word TF-IDF + linear models | Strong, inexpensive reference |
| P1 | Stylometric feature ablations | Adds potentially complementary style signals |
| P1 | OOF error analysis and simple ensemble | Targets observed model confusion |
| P2 | NB-SVM / ComplementNB / tree models on numeric features | Alternative inductive biases |
| P2 | External data and frozen transformer embeddings | Potential scale/representation gains, with provenance and offline costs |
| P3 | Fine-tuning, contrastive learning, hierarchical/pairwise models | Higher complexity; attempt only with evidence and budget |

Priorities are an order of investigation, not a promise of performance.
