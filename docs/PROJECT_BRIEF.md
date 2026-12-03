# Project brief — Name That LLM

**Status:** working brief; verify live competition details before final submission.  
**Last reviewed:** 2026-12-03.

## 1. Objective

Build a classifier that maps each short, unlabeled passage to exactly one of 18 candidate language models in Kaggle's **Name That LLM** competition.

Official sources:
- Competition overview: https://www.kaggle.com/competitions/name-that-llm/overview/description
- Competition data and schema: https://www.kaggle.com/competitions/name-that-llm/data
- Competition rules: https://www.kaggle.com/competitions/name-that-llm/rules

## 2. Evaluation target

The official metric is **balanced accuracy**: the arithmetic mean of per-class recall across the 18 classes. Therefore, optimize per-class recognition rather than ordinary accuracy alone.

The hidden test set contains prompts not present in the training set. Validation must therefore hold out complete `prompt_id` groups. See `AGENTS.md` for the mandatory validation rules and exact class names.

## 3. Dataset facts

The Kaggle data page reports:
- `train.csv`: 2,699 passages associated with 150 prompts.
- Interactive `test.csv`: a very small smoke-test sample. The competition overview supplied for this project says one row, while the current Kaggle data page reports three; inspect the actual file and support arbitrary small row counts. The scored rerun contains approximately 4,000 hidden passages.
- Training schema: `id`, `prompt_id`, `text`, `model`.
- Test schema: `id`, `text`.
- `sample_submission.parquet`: `id`, `model`.
- Dataset license shown on the competition data page: CC BY-SA 4.0.

These are competition-page facts, not a substitute for inspecting the files mounted in a particular Kaggle session. Re-check current schema, paths, rules and license before submission or redistribution.

## 4. Operational constraints

- Competition input directory: `/kaggle/input/competitions/name-that-llm/`.
- Expected output: `/kaggle/working/submission.parquet`.
- Output columns, in order: `id`, `model`.
- No runtime internet access.
- Maximum notebook runtime: 9 hours on CPU or GPU.
- Public/free external data and pretrained models may be considered only after checking competition rules, identity, provenance, license/terms and whether the exact artifact is available offline as a Kaggle input.

## 5. Initial methodological hypothesis

The initial working hypothesis is that short-text authorship signals can be learned from a combination of:
- character n-grams, including punctuation and Unicode patterns;
- word n-grams and recurring lexical constructions;
- compact stylometric features such as length, sentence structure and punctuation frequencies;
- optionally, pretrained text representations if validation proves they add value.

This is a hypothesis to test, not a claim that any feature family will improve the leaderboard score.

## 6. Non-goals and prohibited shortcuts

- Do not train a language model from scratch for this small labeled dataset.
- Do not use `prompt_id` as a predictive feature.
- Do not rely on topic vocabulary or length alone.
- Do not force test labels to match training class frequencies or an assumed one-of-each-model prompt structure.
- Do not treat leaderboard probing as a replacement for grouped validation.
- Do not add external data just because it is large. Confirm exact model identity and provenance first.

## 7. Current state (2026-12-03)

- The local data audit and reproducible five-fold prompt-grouped validation harness are complete. The canonical folds use `StratifiedGroupKFold`, `model` as the target, `prompt_id` as the grouping key, and seed 42; their provenance is checked against the source data.
- EXP-001 through EXP-009 have completed local out-of-fold evaluation. EXP-007 (character and word TF-IDF plus 30 stylometric features with LinearSVC) has the highest recorded mean fold balanced accuracy so far: 0.338927203, with pooled OOF balanced accuracy 0.338913746. It exceeded the EXP-005 `word_min_df_1` candidate on all five canonical folds; EXP-008 reproduced that paired comparison, and EXP-009 found a positive mean-fold delta across five additional seeds, with class-level trade-offs.
- EXP-004 remains the project's reference baseline; EXP-005 `word_min_df_1` remains a candidate. EXP-007 is a promising candidate, not a final model. These results are from one fixed local validation protocol and do not establish statistical significance or hidden-test performance.
- The consolidated OOF error review is complete: EXP-004/EXP-007 predictions align on the canonical folds, and EXP-009 artifacts align on all five additional seeds. Stylometry's aggregate gain persists across seeds, alongside consistent class-level trade-offs. See `docs/ERROR_ANALYSIS.md`.
- EXP-010's five group ablations completed on the canonical and five additional saved fold configurations. Punctuation/symbols and sentence/paragraph structure showed the strongest aggregate contribution; removing numbers/formatting was near-neutral or slightly positive in aggregate, with mixed class effects. See `docs/ABLATION_ANALYSIS.md`.
- EXP-010 remains incomplete: the individual-feature run was terminated after discovering a selector defect that made purported LOFO outputs remove whole groups. The selector has been corrected and tested, but no corrected LOFO run has been performed. Do not infer individual-feature effects from those artifacts. Phase 3 remains open; EXP-007 remains the full-feature candidate and EXP-004 remains the reference. A reduced 27-feature configuration without numbers/formatting is tentative only. Phase 4 has not started.
- No final Kaggle notebook, full offline Kaggle run, or verified competition submission is documented yet. Local runtime measurements do not establish compliance with the nine-hour Kaggle limit.

The local training data inspected in the audit contained 2,699 rows across 150 prompts, with all 18 classes represented. The local interactive test file contained three rows. Reinspect the actual mounted files in Kaggle; neither local test size nor competition-page counts substitute for that check.

Use `docs/EXPERIMENT_PLAN.md` for the roadmap, `docs/EXPERIMENT_LOG.md` for measured results, and `docs/DEVELOPMENT_AUDIT.md` for the decision history and evidence.
