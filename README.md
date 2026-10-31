# Name That LLM — Codex project documentation pack

This pack consolidates the supplied `AGENTS.md` and `SKILL.md`, then adds the project reference documents needed to guide and audit development.

## Install into the project

Copy the contents of this folder into the root of the existing `name-that-llm` repository. Merge carefully; do not overwrite unrelated project files.

Final recommended layout:

```text
name-that-llm/
├── AGENTS.md
├── .agents/
│   └── skills/
│       └── name-that-llm/
│           └── SKILL.md
├── docs/
│   ├── PROJECT_BRIEF.md
│   ├── EXPERIMENT_PLAN.md
│   ├── EXPERIMENT_LOG.md
│   ├── DEVELOPMENT_AUDIT.md
│   └── PROMPTS.md
├── src/
├── notebooks/
├── tests/
└── ...
```

If the repository already has an `AGENTS.md`, compare and merge rather than blindly replacing it. This pack was prepared from the two supplied files, not from a complete checkout of the user's repository.

## Which files should Codex consult?

| File | Purpose | When to read |
|---|---|---|
| `AGENTS.md` | Stable repository rules, exact labels, safety and submission contract | Codex reads applicable AGENTS instructions as repository guidance |
| `.agents/skills/name-that-llm/SKILL.md` | Reusable competition workflow | For dataset/model/validation/submission work; invoke with `$name-that-llm` when useful |
| `docs/PROJECT_BRIEF.md` | Verified competition context and constraints | When project facts, schemas, labels, paths or rules matter |
| `docs/EXPERIMENT_PLAN.md` | Proposed experiment sequence | Before starting or reprioritizing experiments |
| `docs/EXPERIMENT_LOG.md` | Measured model experiment results | Before comparing or replacing a baseline |
| `docs/DEVELOPMENT_AUDIT.md` | Decisions, rationale, techniques, changes and evidence | Before material methodological/architectural/data decisions; update after them |
| `docs/PROMPTS.md` | Copyable task prompts for the developer | When starting a familiar Codex task |

Do **not** ask Codex to read every document on every edit. The root instructions route the agent to the relevant reference only; this is deliberate context/token control.

## GitHub policy

Recommended to commit all files in this pack:
- `AGENTS.md`
- `.agents/skills/name-that-llm/SKILL.md`
- all five files under `docs/`
- this `README.md`

They are project instructions and development records, not the competition dataset itself. They make the workflow reproducible for future contributors.

Do not commit competition CSVs, `data.zip`, private notebooks/outputs, generated OOF arrays, caches, large model checkpoints, credentials or API tokens by default. Check Kaggle rules and third-party licenses before redistributing external datasets or model artifacts. The competition data page lists CC BY-SA 4.0; that does not cover unrelated resources.

## How to start

1. Inspect the existing repository and merge these files into the layout above.
2. Review `AGENTS.md` and `docs/PROJECT_BRIEF.md`.
3. Open Codex at the repository root.
4. Start with the read-only audit prompt in `docs/PROMPTS.md`.
5. Review the diagnosis before authorizing code changes.
6. Execute one approved experiment at a time. Record metrics in `EXPERIMENT_LOG.md` and durable decisions in `DEVELOPMENT_AUDIT.md`.

## Important distinction

- `EXPERIMENT_LOG.md` answers: **What did we run, with which configuration, and what measured result did it produce?**
- `DEVELOPMENT_AUDIT.md` answers: **Why did we choose this approach, what alternatives did we consider, what changed, who approved it, and what evidence supports the choice?**

Never use the audit or plan as proof that code ran. Only measured logs, artifacts and executed verification support that claim.

## Local development

Install the pinned runtime and test dependencies into an isolated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The canonical validation assignment is stored at
`reports/validation_folds_5_seed42.csv`; its provenance sidecar is
`reports/validation_folds_5_seed42.json`. The fold generator verifies an
existing assignment and refuses to replace it when the split differs.

Run Experiment 001 with:

```powershell
python scripts/run_experiment_001.py
```

The runner reads only the labeled training file and saved folds. It writes OOF
predictions and metrics beneath `outputs/exp001/`, which is excluded from Git.
Measured summary results belong in `docs/EXPERIMENT_LOG.md`.
