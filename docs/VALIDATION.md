# Prompt-grouped validation

This project uses a fixed, prompt-disjoint split for all model comparisons. The
canonical assignment is `reports/validation_folds_5_seed42.csv`, with
provenance in `reports/validation_folds_5_seed42.json`. The CSV contains the
source row index, `id`, `prompt_id`, and validation fold number. Fold numbers
are zero-based. The assignment has one validation fold per training row, so each
row is held out exactly once across the five folds.

## Generate or load the folds

Generate the canonical assignment from the local training CSV:

```powershell
python scripts/generate_validation_folds.py
```

The defaults are five folds and seed 42, using scikit-learn
`StratifiedGroupKFold(shuffle=True, random_state=42)`, with `model` as `y` and
`prompt_id` as groups. To regenerate with other settings, pass `--folds`,
`--seed`, `--train`, and/or `--output`. Do not change the canonical settings
when comparing experiments. A changed split is a new validation protocol and
must be documented before using its results.

The generator refuses to overwrite an existing CSV when its assignments differ
from newly generated folds. If assignments match, it leaves the CSV unchanged.
It creates a missing sidecar, but if a sidecar already exists it validates it
and refuses to refresh mismatched provenance. Experiments should read the saved
CSV and sidecar through `name_that_llm.validation.load_fold_assignments`. The loader
verifies the source-data fingerprint, fold CSV SHA-256, source row count,
splitter settings, target/group columns, and official class labels. It also
checks row order, IDs and prompt IDs, contiguous fold values, train/validation
prompt disjointness, and presence of all 18 labels in both partitions of every
fold. It returns the validated assignments and the `(train_indices,
validation_indices)` pairs. Never silently regenerate or substitute folds
during an experiment.

The source fingerprint covers ordered `id`, `prompt_id`, `text`, and `model`
values, their column names and dtypes, and row count. Unique `id` values are
used as the row key; the fingerprint additionally detects changed passage
content or labels when an ID is unchanged.

The generator and loader fail with the fold number and missing label names if
the requested stratified group split does not put every required label in both
the training and validation partitions. They do not silently change the
splitter, fold count, or seed.
In that case, record the limitation and seek an explicit decision about an
alternative protocol before proceeding.

## Metrics

`name_that_llm.validation.calculate_metrics` returns:

- balanced accuracy, computed as the mean recall over the supplied class order;
- macro F1 as a secondary metric;
- per-class recall keyed by label;
- a confusion matrix whose rows and columns follow that same class order.

Use the canonical `TARGET_LABELS` order for competition reports and align any
prediction score columns to it explicitly.

## Leakage boundary

This module creates splits and computes metrics; it does not fit a model or
preprocessor. For every fold, fit the entire estimator only on that fold's
training rows. Any learned transformation (including vectorizers, scalers,
feature selection, encoders, calibration, or imputation) must live inside a
scikit-learn `Pipeline` or equivalent estimator passed to a fold-local training
loop. Transform/predict validation rows only after fitting on training rows.
Never use `prompt_id` as an input feature. Keep `id` and `prompt_id` only for
row alignment, grouping, and audit checks.
