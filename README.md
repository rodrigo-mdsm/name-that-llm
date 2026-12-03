# Name That LLM

Repository for developing a reproducible solution to Kaggle's **Name That LLM** authorship-classification competition.

## Current status

- Prompt-grouped validation infrastructure and five canonical folds are implemented and documented in [`docs/VALIDATION.md`](docs/VALIDATION.md).
- EXP-001–EXP-009 and the partial EXP-010 group-ablation results are recorded in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).
- EXP-004 remains the reference baseline. EXP-005's `word_min_df_1` is a candidate, and EXP-007 currently has the highest recorded mean fold balanced accuracy (0.338927). EXP-007 is promising, not a final model; its comparison uses the same fixed folds and inherits selection limitations.
- The consolidated canonical and five-seed error analysis is in [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md). The partial EXP-010 group ablation is in [`docs/ABLATION_ANALYSIS.md`](docs/ABLATION_ANALYSIS.md); its individual-feature stage was stopped after a selector defect was found. The selector is fixed and tested, but corrected LOFO runs remain outstanding. Phase 3 remains open; EXP-007 is still the full-feature candidate and EXP-004 is still the reference.
- No final Kaggle notebook or verified full offline submission run is documented yet.

## Project documents

| File | Purpose |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Durable project rules, labels, data contract and completion criteria |
| [`.agents/skills/name-that-llm/SKILL.md`](.agents/skills/name-that-llm/SKILL.md) | Workflow for data inspection, modeling, validation and submission |
| [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md) | Competition facts, data expectations and current project state |
| [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) | Modeling roadmap and proposed next work |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Measured experiment configurations and results |
| [`docs/DEVELOPMENT_AUDIT.md`](docs/DEVELOPMENT_AUDIT.md) | Durable decisions, rationale, evidence and limitations |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | Canonical prompt-disjoint folds, provenance and metric definitions |

Consult the relevant documents for a task; the root `AGENTS.md` routes work so contributors do not need to load every document for every change.

## Local development

Install the pinned dependencies into an isolated environment and run the test suite:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The canonical fold assignment is `reports/validation_folds_5_seed42.csv`; provenance is in `reports/validation_folds_5_seed42.json`. The generator and loader validate the fold artifact against the source training data. Do not silently replace it when comparing experiments.

Experiment runners are under `scripts/`, with reusable implementations under `src/name_that_llm/`. For example, run EXP-007 with:

```powershell
python scripts/run_experiment_007.py
```

Runners write generated OOF predictions and metrics under ignored `outputs/` directories. Their measured summaries belong in `docs/EXPERIMENT_LOG.md`.

## Evaluation and competition constraints

The primary metric is balanced accuracy on prompt-disjoint validation. Never use `prompt_id` as a predictive feature, fit learned preprocessing outside a fold's training partition, or infer test class frequencies. Preserve at least one raw-text feature branch. The scored notebook must run offline and write a verified `/kaggle/working/submission.parquet` with columns `id`, `model` in that order. See `AGENTS.md` for the full contract and safety rules.

Local validation is not evidence of hidden-test performance or a full Kaggle runtime. Do not claim either without the corresponding run and verification.
