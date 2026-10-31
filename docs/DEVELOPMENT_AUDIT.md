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
