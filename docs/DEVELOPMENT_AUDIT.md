# Development audit — Name That LLM

**Purpose:** maintain a traceable record of material decisions made while developing the competition solution: data choices, methods, validation, architecture, dependencies, licensing, runtime, submission design and changes to project instructions.

This is a decision and process audit. It complements (does not replace) `EXPERIMENT_LOG.md`, which owns measured experiment configurations and metrics.

## Audit rules

1. Record a material decision before or immediately after implementation.
2. Every entry must have an ID (`AUD-001`, `AUD-002`, ...), date, category and status.
3. Distinguish clearly between:
   - **Fact/evidence:** directly inspected or measured;
   - **Decision:** chosen approach;
   - **Hypothesis:** idea not yet tested;
   - **Inference:** interpretation of evidence.
4. Use these statuses: `proposed`, `approved`, `executed`, `rejected`, `superseded`.
5. Never mark a decision `executed` merely because code was written. Record execution and verification evidence separately.
6. Link experiments by ID. Put scores in `EXPERIMENT_LOG.md`; do not duplicate or invent metrics here.
7. Preserve old entries. If a choice changes, add a new entry that supersedes the previous one; do not rewrite history.
8. Record external datasets/models with exact name, version, URL, provenance, license/terms, attribution requirements, offline availability and decision.
9. Record material limitations, negative results and unresolved risks, not every trivial edit or harmless command failure.
10. The agent may append factual records for work it performed, but must not silently change an approved project policy. Ask for approval when a new decision changes scope, validation protocol, data provenance, licensing, submission behavior or core architecture.

## Entry index

| ID | Date | Category | Decision / change | Status | Evidence / related artifact |
|---|---|---|---|---|---|
| AUD-001 | 2026-10-31 | Documentation review | Reviewed and consolidated the supplied root `AGENTS.md` and competition `SKILL.md`; retained their core constraints and separated permanent rules from procedural workflow | executed | Supplied files `AGENTS(2).md` and `SKILL(1).md`; see review summary below |
| AUD-002 | 2026-10-31 | Project governance | Introduced this audit record and separated decision history from numeric experiment results | approved | This file and `docs/EXPERIMENT_LOG.md` |
| AUD-003 | 2026-10-31 | Validation policy | Retained prompt-disjoint validation as the primary evaluation requirement; `prompt_id` is a grouping key, never a predictive feature | approved | Existing `AGENTS.md` and `SKILL.md`; no new model run was performed during this documentation task |
| AUD-004 | 2026-10-31 | Repository and data audit | Recorded current checkout structure, local data properties, implementation gaps and documentation/code audit limits | executed | Read-only repository listing and local CSV inspection; details below |
| AUD-005 | 2026-10-31 | Validation | Implemented reusable five-fold prompt-grouped split generation, persistence, validation checks and classification metrics | executed | `src/name_that_llm/validation.py`, `reports/validation_folds_5_seed42.csv`, `docs/VALIDATION.md`; 7 automated tests passed |
| AUD-006 | 2026-10-31 | Validation / dependencies / repository hygiene | Verified the saved assignments, added content-bound fold provenance, pinned direct dependencies and expanded generated-file exclusions | executed | Temporary fold comparison, sidecar fingerprint/checksum, clean temporary venv and tests; details below |
| AUD-007 | 2026-10-31 | Model / experiment | Executed the approved character TF-IDF + Logistic Regression OOF baseline | executed | `EXP-001` in `docs/EXPERIMENT_LOG.md`; runner and ignored OOF/metrics artifacts |
| AUD-009 | 2026-11-04 | Model / features / validation | Executed EXP-007 as an unweighted three-branch union with fold-local learned preprocessing | executed | `EXP-007`; verified OOF/metrics artifacts under ignored `outputs/exp007/`; shared-fold and reference hashes unchanged |
| AUD-010 | 2026-11-10 | Model / experiment / validation | Executed EXP-008 as a paired rerun of the text-only candidate and its stylometry extension on the canonical saved folds | executed | `EXP-008` in `docs/EXPERIMENT_LOG.md`; both OOF outputs reproduced prior EXP-005/EXP-007 predictions and scores |
| AUD-011 | 2026-11-10 | Validation / experiment | Executed EXP-009 on five predeclared additional prompt-grouped seeds | executed | `EXP-009` in `docs/EXPERIMENT_LOG.md`; all fold and OOF artifacts verified |
| AUD-012 | 2026-12-02 | OOF error analysis / experiment planning | Reconciled canonical and five-seed OOF artifacts and documented class-level trade-offs; kept Phase 3 open | executed | `docs/ERROR_ANALYSIS.md`, reusable analysis module/script and tests; no model was trained |
| AUD-013 | 2026-12-03 | Feature ablation / experiment execution | Completed group ablations, discovered an individual-selector defect, corrected and tested the selector, then stopped before corrected LOFO execution | executed | EXP-010 partial results in `docs/EXPERIMENT_LOG.md` and `docs/ABLATION_ANALYSIS.md`; 10 targeted tests passed; Phase 3 remains open |

## Initial source review

### Supplied `AGENTS.md`

**Preserved strengths**
- Defines the competition objective, balanced-accuracy focus and exact 18 target strings.
- Specifies Kaggle input/output expectations and the 9-hour, offline runtime contract.
- Requires inspection of real schemas and group-based validation.
- Explicitly prevents preprocessing leakage, guessed test class balance and unsupported performance claims.
- Includes a clear definition of done.

**Changes in the consolidated version**
- Adds contextual document routing so Codex does not need to read every planning file for every small task.
- Makes audit/log ownership explicit.
- Adds explicit change-control, data-provenance and external-resource recording requirements.
- Retains the rule that paths/schema are expectations to verify against the actual mounted files.
- Does not claim an experiment or score has been run.

### Supplied `SKILL.md`

**Preserved strengths**
- Provides a practical data-inspection, validation, baseline, experiment, refit, submission and reporting workflow.
- Correctly emphasizes prompt-grouped validation and fold-local vectorization.
- Preserves Unicode punctuation and discourages aggressive text normalization.
- Includes explicit final Parquet validation.

**Changes in the consolidated version**
- Moved it to `.agents/skills/name-that-llm/SKILL.md`, the repository skill location used by Codex.
- Shortened and de-duplicated rules already owned by root `AGENTS.md`.
- Added selective links to the project brief, plan, experiment log and this audit.
- Kept the skill procedural rather than turning it into a second project specification.

## Initial known facts and boundaries

- The Kaggle data page reports 2,699 training passages across 150 prompts, three interactive test examples and approximately 4,000 hidden test passages.
- The competition page specifies balanced accuracy and unseen test prompts.
- The competition data page lists CC BY-SA 4.0; re-check the live terms before redistribution.
- The supplied files describe a prompt-grouped validation requirement. The exact CV splitter and fold assignments must still be verified against the live dataset.
- No model training, fold generation, OOF prediction, benchmark, runtime measurement, offline Kaggle run or leaderboard submission is claimed as part of this documentation update.

## AUD-004 — Read-only repository and data audit

- **Date:** 2026-10-31
- **Category:** data / architecture / validation
- **Status:** executed
- **Trigger / question:** Establish the actual state of the checkout and local competition files before implementing grouped validation.
- **Verified facts and evidence:**
  - The root contains `.gitignore`, `AGENTS.md`, `README.md`, `.agents/skills/name-that-llm/SKILL.md`, five files under `docs/`, and `src/`, `notebooks/`, and `reports/` directories. At inspection those three directories contained only `.gitkeep`; no test directory or dependency manifest was present. `data/` contains `train.csv`, `test.csv`, and `sample_submission.parquet`; `models/` and `outputs/` contained no files. Git also listed the documentation pack and instruction files as untracked/ignored before the prior allowlist change; `data/` remains ignored.
  - `data/train.csv` has 2,699 rows and columns `id`, `prompt_id`, `text`, `model`; all four fields have zero nulls. IDs and texts have zero duplicates. There are 150 distinct prompt IDs; prompt group sizes range from 17 to 18 rows.
  - The training labels are exactly the 18 labels in `AGENTS.md`. Seventeen labels have 150 rows each and `claude-fable-5` has 149.
  - `data/test.csv` has 3 rows and columns `id`, `text`; both fields have zero nulls and test IDs have zero duplicates. No test labels are available in that file.
  - No classifier, feature extraction, fold generation, fold persistence, metric reporting, notebook workflow, or automated tests existed at audit time. No experiment or performance result was measured.
  - The project brief, plan, skill, and root instructions consistently prescribe prompt-grouped validation, balanced accuracy, and fold-local learned preprocessing. The plan describes a validation harness as future work; there was no implementation to compare against these requirements.
  - The audit's earlier AUD-001 source references `AGENTS(2).md` and `SKILL(1).md` are not present in the current checkout. Their historical contents cannot be independently verified from this repository listing; this entry does not retroactively validate that provenance.
- **Hypotheses / assumptions:** None used to characterize local data. Competition-page facts in the brief (including hidden test size and current rules/license) were not independently re-verified as part of this local audit.
- **Decision:** Preserve the current source state and add validation infrastructure as a separate implementation phase. Keep local competition data out of version control under the existing ignore rules.
- **Alternatives considered:** Infer implementation from the plan or prior audit narrative; rejected because no source implementation or experiment artifacts were found.
- **Validation / verification:** Read-only file listing, Git status/ignore inspection and CSV schema/count/null/duplicate/class/prompt inspection. No training or experiment was run.
- **Risks / limitations:** Local mounted data may differ from the Kaggle scoring environment. The competition facts and licensing statements need live verification before submission or redistribution. Absence of code in this checkout does not establish what may exist in an external or prior workspace.
- **Owner / approval:** User approved the read-only audit and subsequent grouped validation infrastructure.
- **Related entries:** AUD-003; Phase 2 validation implementation to be recorded separately below.

## AUD-005 — Grouped validation infrastructure

- **Date:** 2026-10-31
- **Category:** validation / architecture
- **Status:** executed
- **Trigger / question:** Provide a reusable, leakage-aware prompt-disjoint validation artifact before implementing any classifier.
- **Verified facts and evidence:**
  - `src/name_that_llm/validation.py` uses scikit-learn `StratifiedGroupKFold` with `model` as the target and `prompt_id` as groups; canonical defaults are five folds, shuffle enabled, seed 42.
  - Generation and loading check row partition integrity, prompt disjointness, exact target labels, validation label coverage, saved row order, IDs, prompt IDs and contiguous fold values. Generation raises an explicit error naming missing validation labels and does not select a fallback splitter.
  - `reports/validation_folds_5_seed42.csv` contains 2,699 assignments. Fold sizes are 539, 540, 540, 540 and 540 rows. Each fold holds out 30 distinct prompts and includes all 18 labels; the loader verified zero group overlap.
  - `calculate_metrics` returns balanced accuracy (mean of per-class recalls in the specified label order), macro F1, per-class recall and an ordered confusion matrix.
  - Seven automated tests passed with `python -m pytest -q`. They cover group integrity/class coverage, deterministic generation, persistence round-trip and source alignment, the class-coverage failure path, known metric values and unknown-label rejection.
  - Runtime data used to create folds was not transformed and no classifier, learned preprocessing, model prediction, experiment score or Kaggle submission was produced.
  - The implementation environment reported scikit-learn 1.9.0, pandas 2.3.3 and NumPy 2.4.6.
- **Hypothesis or inference:** Five stratified group folds appear feasible on this local data because all 18 labels were present in each held-out fold. This establishes fold feasibility for this file and seed, not robustness to later data changes or transfer to a different mounted dataset.
- **Decision:** Reuse the saved assignment artifact for subsequent comparable experiments. Any change to folds, seed or splitter requires an explicit documented validation-protocol decision. Each future estimator must contain its learned preprocessing and be fitted only on training rows within the fold.
- **Alternatives considered:** GroupKFold fallback; not used because the requested StratifiedGroupKFold produced valid folds with complete class coverage. Global preprocessing before splitting; disallowed because it risks leakage.
- **Implementation impact:** Added `src/name_that_llm/validation.py`, `src/name_that_llm/__init__.py`, `scripts/generate_validation_folds.py`, `tests/test_validation.py`, `docs/VALIDATION.md`, and the persisted report CSV.
- **Validation / verification:** `python scripts/generate_validation_folds.py`; `python -m pytest -q` (7 passed); loaded the generated CSV against the source frame and checked row/fold counts, 30 held-out prompts per fold, 18 classes per fold, and label set equality; `git diff --check` reported no whitespace errors.
- **Result:** The canonical fold artifact was generated and read back successfully. This is validation-infrastructure verification, not a model experiment; no entry was added to the experiment log.
- **Risks / limitations:** Validation module requires NumPy, pandas and scikit-learn. The repository still has no dependency manifest. The module documents the fold-local preprocessing contract, but that training loop is intentionally not implemented until a classifier experiment is approved. Reusing the artifact requires unchanged row ordering and matching IDs/prompt IDs; the loader checks these conditions.
- **Owner / approval:** User approved this phase and specified five folds, fixed seed, StratifiedGroupKFold, coverage checks, metrics, persistence and tests.
- **Supersedes / related entries:** Implements the validation infrastructure planned in `docs/EXPERIMENT_PLAN.md`; does not supersede that plan's future modeling phases.

## AUD-006 — Validation provenance and dependency reproducibility

- **Date:** 2026-10-31
- **Category:** validation / architecture / dependencies / governance
- **Status:** executed
- **Trigger / question:** Verify the saved folds before training, bind them to the complete current source data, record provenance, and establish a clean dependency installation.
- **Verified facts and evidence:**
  - `id` is a unique, non-null string key in the current training data. The saved fold CSV has 2,699 rows, and its row order, IDs and prompt IDs match the training CSV.
  - A fresh five-fold generation was written to a temporary directory under `reports/` and compared row-for-row with the persisted assignments; all 2,699 rows matched. Each fold has all 18 labels in both training and validation, zero prompt overlap, and validation row counts 539/540/540/540/540.
  - The persisted CSV was not overwritten. Its SHA-256 is `8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de`.
  - `reports/validation_folds_5_seed42.json` records the splitter/settings, target/group columns, source fingerprint, CSV SHA-256, source row count, official labels, and Python/scikit-learn/pandas versions. The loader now fails if the source fingerprint, fold checksum, row count, settings, class list, IDs or prompt IDs disagree.
  - The source fingerprint covers ordered `id`, `prompt_id`, `text`, and `model` values, schema names/dtypes, and row count. Since the original fold CSV did not carry a source fingerprint, this sidecar establishes a verified binding from this audit onward; it cannot independently prove the historical text contents at the time the CSV was first created. The temporary regeneration verifies the current labels/groups reproduce the same assignments.
  - The current Git ignore rules exclude local competition data, `/outputs/`, caches, virtual environments, OOF-named CSV/Parquet files, and common temporary/backup files. Source code, tests, requirements and documentation remain addable; the fold CSV/JSON under `reports/` are intentionally not ignored.
  - `requirements.txt` pins NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0, PyArrow 26.0.0, and pytest 9.1.1. A temporary Python 3.12.8 environment installed these dependencies. The 13 tests passed both in the existing environment and in that clean environment; a PyArrow Parquet round-trip smoke check passed.
- **Decision:** Use the sidecar as mandatory provenance for loading persisted folds. Preserve the verified fold CSV and refuse automatic replacement when regenerated assignments differ. Use the pinned direct requirements as the reproducibility environment; keep OOF outputs under ignored `outputs/`.
- **Alternatives considered:** Trust row IDs and prompt IDs alone; rejected because unchanged identifiers do not detect changed passage text or labels. Overwrite the canonical folds during the audit; rejected because the existing assignments reproduced exactly.
- **Implementation impact:** Updated `src/name_that_llm/validation.py` and `scripts/generate_validation_folds.py`; added `reports/validation_folds_5_seed42.json` and `requirements.txt`; updated `.gitignore` and validation documentation.
- **Validation / verification:** Temporary fold CSV compared to canonical CSV; canonical loader validated after sidecar creation; `python -m pytest -q` passed 13 tests in both environments; clean-environment Parquet round-trip; `git diff --check`.
- **Result:** The persisted fold CSV remains byte-for-byte unchanged. The sidecar and loader detect source and artifact changes from the recorded baseline onward.
- **Risks / limitations:** The sidecar is a local provenance record, not a cryptographic signature. It captures source integrity as of this audit and cannot reconstruct source text history predating the fingerprint. The pinned dependency resolution was verified on Windows/Python 3.12.8; Kaggle's offline environment still requires a separate compatibility check.
- **Owner / approval:** User approved provenance sidecar, class coverage checks, dependency installation and ignore-rule inspection.
- **Supersedes / related entries:** Extends AUD-005 without changing its splitter, seed, fold count, target or grouping variable.

## AUD-007 — Experiment 001 execution

- **Date:** 2026-10-31
- **Category:** model / validation
- **Status:** executed
- **Trigger / question:** Establish the first measured classifier baseline using the approved character TF-IDF and Logistic Regression configuration.
- **Verified facts and evidence:** `scripts/run_experiment_001.py` completed five-fold OOF evaluation from the official local training CSV and provenance-checked persisted folds. The runner explicitly checked that all 18 labels were present in each training and validation partition, did not read the test file, fit vectorization only on each training fold, and aligned `predict_proba` columns to `TARGET_LABELS`. Artifact coverage and probability checks passed. All measured scores and runtime are recorded once in `docs/EXPERIMENT_LOG.md` under EXP-001.
- **Hypothesis or inference:** Character n-grams may capture model-specific writing patterns; EXP-001 is a measured reference and does not establish superiority to any alternative.
- **Decision:** Retain EXP-001 as the initial baseline. Do not promote it as final until comparable candidates have been evaluated on the same folds.
- **Alternatives considered:** Train on all data before validation; rejected because it would leak validation information. Read or use competition test rows for model selection; not done.
- **Implementation impact:** Added `src/name_that_llm/experiment_001.py` and `scripts/run_experiment_001.py`; saved OOF predictions and metrics under ignored `outputs/exp001/`; updated the experiment log and README.
- **Validation / verification:** 13 automated tests passed in local and clean environments; OOF output readback verified exact row coverage, unique IDs, 18 ordered probability columns, finite values and row sums of one.
- **Result:** See EXP-001 for the measured fold scores, OOF metrics, class recalls, runtime, configuration, versions and artifact paths. No leaderboard result, Kaggle run, or hidden-test performance is claimed.
- **Risks / limitations:** This local Windows runtime is not a Kaggle offline runtime measurement. Memory was not measured. Per-class recall is uneven; further modeling decisions require controlled experiments.
- **Owner / approval:** User approved execution of the implementation plan and the additional train/validation class coverage requirement.
- **Supersedes / related entries:** EXP-001; AUD-003 and AUD-006.

## AUD-008 — EXP-005 controlled ablations and supervisor dependency

- **Date:** 2026-11-02
- **Category:** model / validation / runtime / dependencies / governance
- **Status:** executed
- **Trigger / question:** Complete the approved controlled sparse-text ablations, independently verify the outputs, and declare the EXP-005 supervisor's process-monitoring dependency.
- **Verified facts and evidence:**
  - The successful `outputs/exp005/run_manifest.json` reports all ten configurations (the EXP-004 reference rerun plus nine approved ablations) completed in 514.520 seconds, below the 30-minute budget. Its EXP-004 reference check is `verified`; OOF identity, predictions and folds matched, decision scores matched at the configured tolerance, and metrics matched.
  - All configurations used the same persisted five-fold grouped assignments. Independently recalculated fold balanced accuracy, mean and sample standard deviation, pooled OOF balanced accuracy, macro F1, per-class recalls and confusion matrices agree with their saved `metrics.json` files. The independent review verdict was **APPROVED WITH MINOR ISSUES**, with no critical, high or medium severity issue found.
  - All 50 fold fits recorded zero convergence warnings. Per-fold LinearSVC iteration counts are preserved in EXP-005's metrics artifacts and summarized in `docs/EXPERIMENT_LOG.md`.
  - Every configuration has a successful sampled process-tree working-set record. The Windows supervisor uses `psutil==7.2.2` to sample the worker and live descendants' aggregate `wset` at 100 ms intervals, and stores the sum of observed processes' OS-maintained `peak_wset` counters as a separate upper-bound estimate. The measurements describe process working set, not total system memory.
  - The EXP-005 review found a low-severity test-coverage gap: automated tests do not exercise the full real subprocess supervisor lifecycle, including timeout/termination and actual Windows sampler behavior. It also noted that 100 ms sampling can miss short-lived peaks and process IDs are tracked without creation-time identity, leaving a theoretical PID-reuse ambiguity. These are reviewer observations; no implementation change is made in this record.
  - `requirements.txt` now declares `psutil==7.2.2`, matching the successful run's recorded version and the project's exact-version pin convention. Importing psutil and the EXP-005 runner succeeded; the focused suite passed 16 tests and the full suite passed 41 tests after the declaration.
  - `python -m pip install --dry-run --no-index -r requirements.txt` parsed the declaration and reported the installed psutil version satisfied, but could not resolve the complete requirements set because `pyarrow==26.0.0` was unavailable from the local package index. A clean full dependency installation was therefore not verified by this check.
- **Hypothesis or inference:** `word_min_df_1` (mean fold balanced accuracy 0.317420179) is the strongest measured candidate in the EXP-005 comparison batch, above the EXP-004 reference mean 0.313346105 on identical folds. This is an observed validation comparison only. The nine shared-fold comparisons create selection bias; the result does not establish statistical significance or hidden-test improvement.
- **Decision:** Record EXP-005 as complete and the Phase 2 exit criteria as satisfied: comparable OOF outputs, fold metrics, per-class recall/confusion analysis, runtime and memory notes are available, and the approved batch completed within budget with successful memory sampling. Retain EXP-004 as the reference baseline and `word_min_df_1` as a candidate rather than a definitive competition model. Proceed to Phase 3 planning.
- **Alternatives considered:** Promote the highest-scoring ablation as final; rejected because it is one validation selection among nine comparisons on the same folds. Treat sampled process working set as system memory; rejected because it does not include total system usage and can miss transient process peaks. Claim clean dependency installation; rejected because offline full resolution stopped at unavailable PyArrow.
- **Rationale and trade-offs:** Closing this experimental phase reflects completion of its approved sparse-text comparison criteria, not completion of model selection or the Kaggle deliverable. Sampled memory records are useful for relative run observations but are not continuous or system-wide memory measurements. Exact dependency pinning improves reproducibility but a full clean install still needs verification where all required wheels are available.
- **Implementation impact:** EXP-005 source, runner and tests were already present. This documentation records results and limitations; `requirements.txt` declares `psutil==7.2.2`. No EXP-001–004 implementation or artifacts, canonical folds, or EXP-005 output artifacts were changed for this documentation task.
- **Validation / verification:** Independent review of saved OOF and metrics artifacts; `python -m pytest -q tests/test_experiment_005.py` (16 passed); `python -m pytest -q` (41 passed); psutil and runner import check; offline pip dry-run as described above. No model experiment was rerun during documentation finalization.
- **Result:** EXP-005's successful artifacts remain the source of measured results. See `docs/EXPERIMENT_LOG.md` for all configuration metrics, runtime, memory, vocabulary, iteration and review details.
- **Risks / limitations:** Shared-fold selection bias; no significance or hidden-test conclusion; low-severity supervisor integration-test gap; sampled process memory may miss transient peaks and is not total system memory; full offline dependency installation remains unverified because the local package index lacked `pyarrow==26.0.0`; local measurements do not certify Kaggle offline resource use.
- **Owner / approval:** User approved the EXP-005 nine-ablation design and memory-monitoring clarification; user requested documentation finalization after independent review.
- **Supersedes / related entries:** Completes Phase 2 in `docs/EXPERIMENT_PLAN.md`; related to EXP-004 and EXP-005.

## AUD-009 — EXP-007 TF-IDF and stylometric combination

- **Date:** 2026-11-04
- **Category:** model / features / validation
- **Status:** executed
- **Trigger / question:** Test whether adding the existing fixed 30 numeric stylometric features improves the selected EXP-005 `word_min_df_1` representation on the approved prompt-disjoint folds.
- **Verified facts and evidence:** The implementation loaded `CONFIGS["word_min_df_1"]` directly and recorded the resulting vectorizer and LinearSVC settings in `outputs/exp007/metrics.json`. It required and validated the prior EXP-004, EXP-005 and EXP-006 OOF references. The same provenance-checked five folds were used, with SHA-256 `8a50846bdc558ff49dffa4a0138ca9d92871df6237dd873f7d26aeacd11864de`; source data fingerprint was `c4c2ef0ac11bf655ede2a7ef00bdf58a18c5b5f1b656a0f2c46c94b945f2dbc5`. Fold fit pipelines learned both vectorizer vocabularies/IDF and stylometry scaling from training partition only. OOF rows, finite canonical class-aligned decision scores, predictions, metrics and error comparisons were independently rechecked. Protected validation and historical result artifact hashes did not change. The runner used training data only; competition test data was not loaded.
- **Hypothesis or inference:** The measured output exceeded the EXP-005 candidate's balanced accuracy and macro F1 on these shared folds. This is evidence of a promising complementary feature branch for this configuration, not statistical significance or hidden-test improvement.
- **Decision:** Preserve the result as EXP-007 and keep the EXP-004 reference / EXP-005 candidate distinctions unchanged. Do not close Phase 3 or promote EXP-007 to a new baseline from a single shared-fold comparison. Any branch reweighting or tuning is a distinct future experiment.
- **Alternatives considered:** Reconstructing EXP-005 settings manually; rejected in favor of importing `CONFIGS["word_min_df_1"]`. Fitting scaling or vectorization globally; rejected to prevent leakage. Introducing branch weights or parameter tuning; excluded to isolate addition of stylometry. Loading competition test data; not needed for OOF experiment and not done.
- **Rationale and trade-offs:** The feature union has three branches with no explicit transformer weights. Each nonzero branch is unit-row-normalized before concatenation, so each contributes one-third of squared L2 energy before final normalization. This is a clear, deterministic default, but branch energy is an implicit weighting choice. Sparse conversion preserves compatibility with the large n-gram matrices. Restricting features to the existing 30-column extractor keeps the comparison interpretable and avoids new linguistic dependencies.
- **Implementation impact:** Added `src/name_that_llm/experiment_007.py`, `scripts/run_experiment_007.py` and `tests/test_experiment_007.py`; appended measured results in `docs/EXPERIMENT_LOG.md`; updated Phase 3 status in `docs/EXPERIMENT_PLAN.md`. No dependencies, validation folds, prior experiment code/results, or competition test data were changed.
- **Validation / verification:** `python -m pytest -q tests/test_experiment_007.py` passed (3 tests); `python -m pytest -q` passed (76 tests); `git diff --check` passed. The experiment runner completed five folds with no convergence warnings. OOF metrics were independently recalculated and matched; protected artifact hashes were checked unchanged.
- **Result:** See EXP-007 in `docs/EXPERIMENT_LOG.md` for exact scores, recalls, confusion analysis, runtime and limitations.
- **Risks / limitations:** Single shared-fold run and inherited EXP-005 model-selection bias; no statistical significance test; several per-class recalls declined; memory was not measured; local runtime does not certify Kaggle runtime. Stylometric branch has implicit equal branch-energy weighting. Phase 3 remains open.
- **Owner / approval:** User explicitly authorized implementation and execution of EXP-007 under the approved protocol.
- **Supersedes / related entries:** Related to EXP-004, EXP-005, EXP-006 and AUD-008; does not supersede EXP-004 as reference.

## AUD-010 — EXP-008 paired same-fold rerun

- **Date:** 2026-11-10
- **Category:** model / experiment / validation
- **Status:** executed
- **Trigger / question:** Determine whether EXP-007's stylometry gain over the EXP-005 `word_min_df_1` candidate reproduces when both configurations are rerun under the same saved prompt-grouped folds.
- **Verified facts and evidence:** The user approved EXP-008 and specified reuse of the saved prompt-grouped folds. The new runner fit both configurations from scratch on all five canonical folds; no alternate split was generated and no prior model configuration or reference artifact was changed. All TF-IDF vectorizers and the stylometry scaler were fitted within each fold's training partition. The fold loader verified the saved artifact and source fingerprint, and the run checked zero prompt overlap and complete 18-class coverage in each partition. The 2,699-row OOF artifact has unique IDs, no nulls, valid labels, and finite scores. Text-only OOF predictions and decision scores match the prior EXP-005 artifact; stylometry predictions and scores match prior EXP-007. No convergence warnings were captured. Measured metrics, runtime, sampled RSS, package versions and hardware are in `docs/EXPERIMENT_LOG.md` and `outputs/exp008/metrics.json`.
- **Hypothesis or inference:** The stylometry extension reproduces an aggregate balanced-accuracy improvement on the canonical seed-42 folds. This does not establish independent-split robustness, significance, or hidden-test improvement.
- **Decision:** Keep the canonical five-fold seed-42 assignment unchanged and retain EXP-004 as the reference baseline. Record EXP-008 as a completed paired rerun only. The additional-seed study previously described as a proposal was outside the user's approved EXP-008 scope and was not run.
- **Alternatives considered:** Generate new prompt-grouped folds; not done because the user explicitly required reusing saved folds. Load historical OOF outputs instead of rerunning; not done because a fresh paired run permits runtime and memory measurement and validates the pipeline behavior.
- **Rationale and trade-offs:** Rerunning both arms controls the comparison to the same fold assignment and confirms the historic OOF outputs are reproducible. It does not answer whether performance is stable across different prompt partitions, and it retains same-fold model-selection limitations.
- **Implementation impact:** Added `src/name_that_llm/experiment_008.py` and `scripts/run_experiment_008.py`; wrote ignored artifacts to `outputs/exp008/`; updated the experiment log and plan. No prior source, baseline, folds, dependencies, or Kaggle submission artifacts were modified.
- **Validation / verification:** Executed `python scripts/run_experiment_008.py`. The runner checked folds, prompts, class coverage, OOF assignment, score finiteness and fold-artifact integrity. Post-run comparison confirmed exact prediction equality to historical EXP-005/EXP-007 OOF and decision-score equality within `rtol=1e-10`, `atol=1e-12`. No automated test suite was run for this task.
- **Result:** See EXP-008 in `docs/EXPERIMENT_LOG.md`; do not infer performance outside the measured local grouped validation.
- **Risks / limitations:** Sampled current-process RSS can miss short peaks and is not system-wide/process-tree memory. The experiment does not measure Kaggle offline runtime or hidden-test performance. Same-fold confirmation is not independent-seed robustness testing. No next experiment was started.
- **Owner / approval:** The user explicitly authorized EXP-008 and required use of saved grouped folds.
- **Supersedes / related entries:** Refines the scope of the earlier proposed EXP-008 robustness study in `docs/EXPERIMENT_PLAN.md`; related to EXP-005, EXP-007 and AUD-009. Does not supersede EXP-004 as reference.

## AUD-011 — EXP-009 additional-seed robustness protocol

- **Date:** 2026-11-10
- **Category:** validation / experiment
- **Status:** executed
- **Trigger / question:** The user requested the next robustness evaluation and approved generating additional prompt-grouped splits after confirming the repository contains only the canonical seed-42 assignment.
- **Verified facts and evidence:** The repository had one canonical saved fold assignment, `reports/validation_folds_5_seed42.csv`, with five prompt-disjoint folds. EXP-008 reran both candidate pipelines on those same folds and did not test independent seeds. EXP-009 generated, saved and provenance-validated five additional fold assignments with seeds 7, 21, 84, 123 and 2026. All assignments had zero prompt overlap and all 18 labels in each train and validation partition. Each seed's 2,699-row OOF file was read back and checked for unique IDs, no nulls, aligned labels/folds, valid prediction classes and finite decision scores; saved pooled metrics matched recalculation. The canonical seed-42 CSV SHA-256 remained unchanged. No convergence warnings occurred across the 50 candidate-fold fits. Exact measured outcomes are recorded in `docs/EXPERIMENT_LOG.md`.
- **Decision:** Execute EXP-009 with the five predeclared additional five-fold `StratifiedGroupKFold` assignments, `model` as target, and `prompt_id` as group. Preserve seed 42 and its artifacts unchanged. Compare the exact EXP-005 `word_min_df_1` and EXP-007 stylometry pipelines without tuning or seed selection based on scores. Require complete label coverage and group separation in all partitions; fail closed if any requested split is invalid. Keep EXP-004 as the established reference baseline; EXP-009 supports the stylometry candidate for further consideration but does not certify a final model.
- **Experiment outcome:** The stylometry arm had higher mean fold balanced accuracy in all five seeds; the average paired mean-fold gain was +0.026519 (sample SD 0.008492), with 21 of 25 individual folds improved. This same-dataset robustness evidence is not a formal significance test or hidden-test estimate. Per-class decreases remained consistent for several labels; see EXP-009 for details.
- **Alternatives considered:** Reuse seed 42 only; rejected for this robustness objective because it would repeat EXP-008's partition and provide no independent-seed evidence. Search over seeds and retain only high-scoring splits; rejected as outcome-driven split selection.
- **Rationale and trade-offs:** Multiple predeclared assignments provide a check on sensitivity to which prompts are held out, while costing additional model fits. This does not erase the earlier same-fold candidate selection bias or establish hidden-test performance.
- **Implementation impact:** Added `scripts/robustness_evaluation.py`, saved five fold assignments/sidecars under `reports/`, and per-seed OOF and metrics under ignored `outputs/robustness_evaluation/`. The established baseline and canonical seed-42 folds remain unchanged. The follow-up review fix made recorded paths work for both inside- and outside-repository inputs/outputs and added Git/source SHA-256 provenance to the run manifest and summary. It also added `notebooks/name_that_llm_submission.ipynb` as an offline-oriented Kaggle scoring workflow; this is not a claim that it has run successfully on Kaggle.
- **Validation / verification:** Ran `python scripts/robustness_evaluation.py --help`, the original `python scripts/robustness_evaluation.py` run, and the provenance follow-up `python scripts/robustness_evaluation.py --output outputs/robustness_evaluation_provenance_rerun`. The follow-up reproduced all per-seed scores; its output records the commit and hashes of the runner and model/preprocessing/validation modules. OOF files were read back and checked for 2,699 unique IDs and complete non-null predictions. The notebook JSON parsed and every code cell compiled, but the notebook was not executed in Kaggle. No automated test suite was run.
- **Result:** See EXP-009 in `docs/EXPERIMENT_LOG.md` for the measured results, command, runtime, memory, versions and hardware.
- **Risks / limitations:** Additional seeds are still draws from the same 150-prompt source dataset. Five seeds are descriptive robustness evidence, not a formal significance test or hidden-test estimate. Local measurements do not certify Kaggle runtime or system-wide memory. The new notebook still requires a full internet-disabled Kaggle run to verify actual mounted paths, installed package compatibility, output writing and the nine-hour limit.
- **Owner / approval:** User approved additional saved prompt-grouped seeds for this experiment.
- **Supersedes / related entries:** Implements the separately scoped follow-up described after EXP-008; related to EXP-005, EXP-007, EXP-008 and AUD-010. Does not supersede EXP-004 as reference.

## AUD-012 — Consolidated paired OOF error analysis

- **Date:** 2026-12-02
- **Category:** experiment analysis / validation / planning
- **Status:** executed
- **Trigger / question:** Determine which classes and transitions account for the EXP-007 stylometry gain and loss, and whether the OOF differences establish a useful basis for model combination.
- **Verified facts and evidence:** Canonical EXP-004 and EXP-007 OOF outputs align over 2,699 unique IDs, with identical labels, prompt IDs and seed-42 folds. Each EXP-009 seed output aligns over the same 2,699 IDs with its saved fold CSV; sidecar checksums and protocol metadata were checked. OOF labels and prompt IDs were checked against `data/train.csv`. `docs/ERROR_ANALYSIS.md` contains per-class precision/recall/F1/support, normalized confusion, paired corrections/regressions and seed/fold stability. The analysis runner only reads saved artifacts and does not fit models or load test data.
- **Hypothesis or inference:** Stable cross-seed class gains and losses suggest investigating the stylometry branch/families before investing in complementary classifiers. Hard-prediction complementarity alone does not establish that an ensemble can improve balanced accuracy.
- **Decision:** Keep EXP-007 as the leading experimental candidate and EXP-004 as reference; leave Phase 3 open. Propose a controlled Phase 3 stylometry ablation as the next experiment. Do not begin Phase 4 in this task.
- **Alternatives considered:** Promote EXP-007 as final; move immediately to an ensemble or specialist classifier; close Phase 3 based only on aggregate gain. These were not selected because class losses persist and no combination strategy has been validated.
- **Rationale and trade-offs:** Repeated prompt-grouped evaluations show aggregate improvement, but five seeds reuse the same source rows/prompts and are not independent samples. A targeted ablation is a smaller follow-up than a new classifier family and can test whether the stable harmed classes can be protected while retaining aggregate signal.
- **Implementation impact:** Added `src/name_that_llm/error_analysis.py`, `scripts/analyze_oof_errors.py`, `tests/test_error_analysis.py`, and `docs/ERROR_ANALYSIS.md`; updated README, project brief and experiment plan to reflect the analysis and proposed next step. No historical experiment results or OOF artifacts were changed.
- **Validation / verification:** `python scripts/analyze_oof_errors.py` completed after ID/label/prompt/fold, fold-sidecar checksum/protocol and saved-metric checks. `PYTHONPATH=src python -m pytest -q` (79 passed). The analysis was not a model experiment; no new model result, test-set use or Kaggle execution is claimed.
- **Result:** See `docs/ERROR_ANALYSIS.md` for observed metrics and limitations; no scores are duplicated here.
- **Risks / limitations:** Five validation seeds share the same 150 prompts and data; model-selection bias from earlier shared-fold ablations remains. Error complementarity is descriptive and does not prove ensemble utility.
- **Owner / approval:** User requested the analysis and documentation updates; the follow-up experiment remains proposed and was not run.
- **Supersedes / related entries:** Extends AUD-009 through AUD-011; does not supersede EXP-004 as reference or mark Phase 3 complete.

## AUD-013 — Partial EXP-010 feature ablation and LOFO selector correction

- **Date:** 2026-12-03
- **Category:** features / validation / experiment
- **Status:** executed (partial experiment; corrected LOFO remains unexecuted)
- **Trigger / question:** The user requested controlled leave-one-group-out ablations followed by selected leave-one-feature-out analyses, reusing the saved EXP-008/009 prompt-grouped folds, and asked that the work be stopped and documented when runtime became excessive.
- **Verified facts and evidence:** All five group-removal variants ran on canonical seed 42 and seeds 7, 21, 84, 123 and 2026 (30 variant/seed runs, 150 fold fits). Mean-fold balanced-accuracy deltas (removed minus full) are recorded in EXP-010. Punctuation/symbols and sentence/paragraph structure had the strongest consistent aggregate contributions; numbers/formatting was near-neutral or slightly helpful to remove in aggregate. No test data was read, and saved fold files were not modified. The initial individual stage mistakenly removed the entire parent feature group whenever both `drop_group` and `drop_feature` were set. The first eight feature variants completed on all six seeds and `period_frequency` completed on seeds 42, 7 and 21, but all these saved predictions correspond to whole-group removal. The process was terminated during seed 84 of `period_frequency`, after folds 0 and 1; further folds/seeds were not run. These outputs are not valid LOFO evidence.
- **Hypothesis or inference:** The group results suggest that punctuation/symbol and sentence/paragraph features contribute most to the full pipeline, while numbers/formatting may offer a low-cost simplification. This remains exploratory and does not establish class-safe simplification; the additional seeds reuse the same source prompts.
- **Decision:** Preserve EXP-007 as the full-feature candidate and EXP-004 as the reference. Mark EXP-010 as partially executed, not complete. Do not use feature-stage artifacts as single-feature results. Keep a 27-feature model without `numbers_formatting` only as a tentative Phase 3 candidate pending a corrected individual ablation and paired confirmation. Do not start Phase 4.
- **Alternatives considered:** Treat completed feature-stage results as LOFO; rejected because the saved retained-feature lists show entire groups were removed. Complete the long individual batch immediately; not done after the user explicitly requested that execution be terminated and progress documented.
- **Rationale and trade-offs:** Correctly labeling the erroneous artifacts prevents feature-level claims from being inferred from group-level results. Reusing the current output tree would conflict with the runner's no-overwrite safety check, so any corrected run must use a new output directory.
- **Implementation impact:** Added `src/name_that_llm/experiment_010.py`, `scripts/run_experiment_010.py`, `scripts/summarize_experiment_010.py`, `tests/test_experiment_010.py`, and `docs/ABLATION_ANALYSIS.md`; updated EXP-010 records and project status. Fixed `retained_feature_names` so combined group/feature arguments remove only the named feature, and added a regression test for exact single-feature removal. Existing EXP-010 group outputs and historical experiment outputs were not modified.
- **Validation / verification:** Group commands completed successfully with 820.706 seconds for seed 42 and 3,049.061 seconds for the five additional seeds. The corrected selector passed targeted tests (`10 passed` across `test_experiment_010.py` and `test_error_analysis.py`); `py_compile` and `scripts/summarize_experiment_010.py` passed. Peak memory was not measured. The corrected LOFO stage has not been run.
- **Result:** See EXP-010 in `docs/EXPERIMENT_LOG.md` and the partial report in `docs/ABLATION_ANALYSIS.md`; do not infer individual-feature effects or a definitive reduced feature set.
- **Risks / limitations:** EXP-010's requested individual analysis, final candidate balance and completion criteria remain outstanding. Additional seeds are partition-sensitivity checks on the same dataset, not independent samples. Selection of individual features after observing group-level OOF results introduces selection bias. Local timing does not establish Kaggle runtime.
- **Owner / approval:** The user explicitly requested EXP-010 and later explicitly requested stopping the long run and documenting the partial status.
- **Supersedes / related entries:** Adds an execution status to the proposed Phase 3 follow-up in AUD-012; does not supersede EXP-004 or promote/demote EXP-007.

## Decision record template

Copy for each material choice.

### AUD-XXX — Short decision title

- **Date:**
- **Category:** data / features / model / validation / ensemble / external resource / licensing / runtime / submission / architecture / governance
- **Status:** proposed / approved / executed / rejected / superseded
- **Trigger / question:**
- **Verified facts and evidence:**
- **Hypothesis or inference (if any):**
- **Decision:**
- **Alternatives considered:**
- **Rationale and trade-offs:**
- **Implementation impact:** files, modules, notebooks, dependencies
- **Validation / verification:** exact tests, commands, metrics or inspection performed
- **Result:** observed facts only; link to `EXP-XXX` for measured model results
- **Risks / limitations:**
- **Owner / approval:** human approval required? by whom?
- **Supersedes / related entries:**

## Periodic review checklist

At major milestones, review whether:
- the selected model still has the best supported grouped-validation performance;
- the current fold files and metrics are reproducible;
- any external resource has documented identity, provenance, terms and offline availability;
- dependencies and model artifacts fit the Kaggle runtime and storage constraints;
- the notebook still generates and verifies the exact submission contract;
- project instructions still describe the implementation accurately.
