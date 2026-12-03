# Consolidated OOF Error Analysis

## 1. Executive summary

On the canonical validation, the controlled EXP-008 pair contains 2,699 unique IDs with matching true labels, prompts, and folds. Adding stylometry corrected **320** text-only errors and regressed **262** correct predictions. The aggregate gain is positive, but losses are concentrated in specific classes. EXP-007 remains the leading measured candidate by mean balanced accuracy; EXP-004 remains the reference.
Across EXP-009's five additional seeds, stylometry improves pooled OOF balanced accuracy in 5/5 seeds. The unweighted mean of per-seed pooled BA deltas is **+0.026513** (min +0.014439, max +0.037768). Across the paired evaluations (the same 2,699 rows reused for each seed), there were 1656 corrections and 1298 regressions. These are descriptive counts, not 13,495 independent examples.

## 2. Artifacts and methodology

| Comparison | Predictions and metrics | Protocol / alignment |
|---|---|---|
| Canonical candidates | `outputs/exp004/{oof_predictions.csv,metrics.json}`; `outputs/exp007/{oof_predictions.csv,metrics.json}` | 2,699 IDs; seed-42 folds; assignments `reports/validation_folds_5_seed42.csv`; SHA-256 checked against sidecar and metrics. Unique and equal IDs, `prompt_id`, `fold`, and `y_true`. |
| EXP-008 controlled pair | `outputs/exp008/{oof_predictions.csv,metrics.json}` | Same `word_min_df_1` text pipeline with and without 30 stylometric features; five seed-42 folds. IDs, prompts, folds and truth aligned; saved metrics checked. Used for confusion and error-transition attribution. |
| EXP-009 | `outputs/robustness_evaluation_provenance_rerun/seed_{7,21,84,123,2026}/{oof_predictions.csv,metrics.json}`; `summary.json`; `run_manifest.json` | 5 seeds × 5 folds; text (`EXP-005 word_min_df_1`) vs text + stylometry (`EXP-007`). Each OOF artifact was compared with `reports/robustness_folds_5_seed{seed}.csv`; IDs, prompts, folds and truth were aligned. |

EXP-004 and EXP-007 also differ in text configuration (`word_min_df`), so they are compared as candidate pipelines rather than as an isolated stylometry effect. EXP-008 isolates stylometry using an unchanged text pipeline. Precision/recall/F1 use all OOF `y_true` and `y_pred` values per assignment. Pooled OOF balanced accuracy differs from the unweighted mean of five fold scores. Across seeds, each row is re-evaluated under five partitions; these are summarized by seed/fold and are not treated as independent observations. No model was trained in this analysis and no test data was read.

## 3. Per-class performance — EXP-004 vs EXP-007 (canonical)

Mean fold BA: 0.313346 → 0.338927; pooled OOF: 0.313353 → 0.338914. The table shows precision, recall, F1 and their deltas (stylometry − baseline).

| Class | precision_base | precision_stylo | recall_base | recall_stylo | recall_delta | f1_base | f1_stylo | f1_delta | support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-5.5 | 0.2246 | 0.3261 | 0.2067 | 0.4000 | 0.1933 | 0.2153 | 0.3593 | 0.1440 | 150 |
| gpt-5.6-luna | 0.2396 | 0.2538 | 0.3067 | 0.2200 | -0.0867 | 0.2690 | 0.2357 | -0.0333 | 150 |
| gpt-5.6-sol | 0.2299 | 0.2449 | 0.1333 | 0.0800 | -0.0533 | 0.1688 | 0.1206 | -0.0482 | 150 |
| gpt-5.6-terra | 0.2340 | 0.2410 | 0.2200 | 0.1333 | -0.0867 | 0.2268 | 0.1717 | -0.0551 | 150 |
| gpt-6-astra | 0.3515 | 0.3796 | 0.4733 | 0.6200 | 0.1467 | 0.4034 | 0.4709 | 0.0675 | 150 |
| gemini-3.1-pro-preview | 0.4953 | 0.4683 | 0.7067 | 0.7867 | 0.0800 | 0.5824 | 0.5871 | 0.0046 | 150 |
| gemini-3.6-flash | 0.4037 | 0.4048 | 0.4333 | 0.3400 | -0.0933 | 0.4180 | 0.3696 | -0.0484 | 150 |
| gemini-3.7-flash | 0.3468 | 0.3593 | 0.4000 | 0.4000 | 0.0000 | 0.3715 | 0.3785 | 0.0070 | 150 |
| gemini-3.8-flash | 0.3141 | 0.3210 | 0.3267 | 0.3467 | 0.0200 | 0.3203 | 0.3333 | 0.0131 | 150 |
| claude-fable-5 | 0.1111 | 0.1961 | 0.0537 | 0.0671 | 0.0134 | 0.0724 | 0.1000 | 0.0276 | 149 |
| claude-opus-4-6 | 0.4769 | 0.3448 | 0.4133 | 0.6000 | 0.1867 | 0.4429 | 0.4380 | -0.0049 | 150 |
| claude-opus-4-8 | 0.2871 | 0.4231 | 0.1933 | 0.1467 | -0.0467 | 0.2311 | 0.2178 | -0.0133 | 150 |
| claude-opus-5 | 0.3584 | 0.3902 | 0.6667 | 0.6867 | 0.0200 | 0.4662 | 0.4976 | 0.0314 | 150 |
| claude-sonnet-5 | 0.3360 | 0.3677 | 0.2800 | 0.3800 | 0.1000 | 0.3055 | 0.3738 | 0.0683 | 150 |
| qwen3.8-max | 0.3874 | 0.3571 | 0.2867 | 0.4000 | 0.1133 | 0.3295 | 0.3774 | 0.0479 | 150 |
| glm-5.3 | 0.2150 | 0.1290 | 0.1533 | 0.0800 | -0.0733 | 0.1790 | 0.0988 | -0.0802 | 150 |
| glm-5.3-flash | 0.1376 | 0.2051 | 0.1000 | 0.1600 | 0.0600 | 0.1158 | 0.1798 | 0.0639 | 150 |
| kimi-k3 | 0.2139 | 0.2714 | 0.2867 | 0.2533 | -0.0333 | 0.2450 | 0.2621 | 0.0171 | 150 |

Because the text configuration also differs from EXP-004, the following table gives the isolated EXP-008 change: text-only vs the same text pipeline with stylometry.

| Class | precision_base | precision_stylo | recall_base | recall_stylo | recall_delta | f1_base | f1_stylo | f1_delta | support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-5.5 | 0.2282 | 0.3261 | 0.2267 | 0.4000 | 0.1733 | 0.2274 | 0.3593 | 0.1319 | 150 |
| gpt-5.6-luna | 0.2350 | 0.2538 | 0.2867 | 0.2200 | -0.0667 | 0.2583 | 0.2357 | -0.0225 | 150 |
| gpt-5.6-sol | 0.2644 | 0.2449 | 0.1533 | 0.0800 | -0.0733 | 0.1941 | 0.1206 | -0.0735 | 150 |
| gpt-5.6-terra | 0.2406 | 0.2410 | 0.2133 | 0.1333 | -0.0800 | 0.2261 | 0.1717 | -0.0545 | 150 |
| gpt-6-astra | 0.3442 | 0.3796 | 0.4933 | 0.6200 | 0.1267 | 0.4055 | 0.4709 | 0.0654 | 150 |
| gemini-3.1-pro-preview | 0.4802 | 0.4683 | 0.7267 | 0.7867 | 0.0600 | 0.5782 | 0.5871 | 0.0088 | 150 |
| gemini-3.6-flash | 0.4221 | 0.4048 | 0.4333 | 0.3400 | -0.0933 | 0.4276 | 0.3696 | -0.0581 | 150 |
| gemini-3.7-flash | 0.3466 | 0.3593 | 0.4067 | 0.4000 | -0.0067 | 0.3742 | 0.3785 | 0.0043 | 150 |
| gemini-3.8-flash | 0.2792 | 0.3210 | 0.2867 | 0.3467 | 0.0600 | 0.2829 | 0.3333 | 0.0504 | 150 |
| claude-fable-5 | 0.1370 | 0.1961 | 0.0671 | 0.0671 | 0.0000 | 0.0901 | 0.1000 | 0.0099 | 149 |
| claude-opus-4-6 | 0.4783 | 0.3448 | 0.4400 | 0.6000 | 0.1600 | 0.4583 | 0.4380 | -0.0204 | 150 |
| claude-opus-4-8 | 0.2973 | 0.4231 | 0.2200 | 0.1467 | -0.0733 | 0.2529 | 0.2178 | -0.0351 | 150 |
| claude-opus-5 | 0.3480 | 0.3902 | 0.6867 | 0.6867 | 0.0000 | 0.4619 | 0.4976 | 0.0357 | 150 |
| claude-sonnet-5 | 0.3551 | 0.3677 | 0.2533 | 0.3800 | 0.1267 | 0.2957 | 0.3738 | 0.0781 | 150 |
| qwen3.8-max | 0.4071 | 0.3571 | 0.3067 | 0.4000 | 0.0933 | 0.3498 | 0.3774 | 0.0275 | 150 |
| glm-5.3 | 0.2150 | 0.1290 | 0.1533 | 0.0800 | -0.0733 | 0.1790 | 0.0988 | -0.0802 | 150 |
| glm-5.3-flash | 0.1389 | 0.2051 | 0.1000 | 0.1600 | 0.0600 | 0.1163 | 0.1798 | 0.0635 | 150 |
| kimi-k3 | 0.2321 | 0.2714 | 0.2600 | 0.2533 | -0.0067 | 0.2453 | 0.2621 | 0.0168 | 150 |

## 4. Per-class normalized confusion matrices

The matrices below use the controlled EXP-008 pair. Each cell is the fraction of a true class assigned to a predicted class; rows follow the official class order. Indices and the legend keep the matrices readable.

### EXP-008 — text only

| Real\Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.2267 | 0.0933 | 0.0600 | 0.1133 | 0.0867 | 0.0000 | 0.0067 | 0.0133 | 0.0067 | 0.0067 | 0.0000 | 0.0200 | 0.0733 | 0.0067 | 0.1067 | 0.0067 | 0.0067 | 0.1667 |
| 1 | 0.0867 | 0.2867 | 0.1000 | 0.1267 | 0.1867 | 0.0067 | 0.0067 | 0.0133 | 0.0067 | 0.0000 | 0.0200 | 0.0133 | 0.0133 | 0.0067 | 0.0467 | 0.0000 | 0.0200 | 0.0600 |
| 2 | 0.1000 | 0.2067 | 0.1533 | 0.1733 | 0.1467 | 0.0067 | 0.0133 | 0.0000 | 0.0333 | 0.0000 | 0.0000 | 0.0000 | 0.0267 | 0.0067 | 0.0333 | 0.0133 | 0.0000 | 0.0867 |
| 3 | 0.1267 | 0.1533 | 0.0867 | 0.2133 | 0.2000 | 0.0067 | 0.0067 | 0.0000 | 0.0133 | 0.0133 | 0.0067 | 0.0067 | 0.0333 | 0.0067 | 0.0467 | 0.0067 | 0.0133 | 0.0600 |
| 4 | 0.0600 | 0.1467 | 0.0333 | 0.0733 | 0.4933 | 0.0067 | 0.0067 | 0.0000 | 0.0067 | 0.0067 | 0.0133 | 0.0133 | 0.0333 | 0.0067 | 0.0067 | 0.0067 | 0.0200 | 0.0667 |
| 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7267 | 0.0800 | 0.0733 | 0.0800 | 0.0000 | 0.0133 | 0.0067 | 0.0133 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0067 |
| 6 | 0.0067 | 0.0133 | 0.0000 | 0.0000 | 0.0067 | 0.2133 | 0.4333 | 0.1800 | 0.1133 | 0.0067 | 0.0067 | 0.0000 | 0.0000 | 0.0000 | 0.0133 | 0.0000 | 0.0067 | 0.0000 |
| 7 | 0.0000 | 0.0067 | 0.0000 | 0.0000 | 0.0000 | 0.1733 | 0.1733 | 0.4067 | 0.2133 | 0.0000 | 0.0000 | 0.0133 | 0.0133 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0067 | 0.1267 | 0.1867 | 0.3067 | 0.2867 | 0.0067 | 0.0067 | 0.0133 | 0.0267 | 0.0000 | 0.0067 | 0.0067 | 0.0000 | 0.0200 |
| 9 | 0.0268 | 0.0336 | 0.0067 | 0.0134 | 0.0268 | 0.0336 | 0.0201 | 0.0201 | 0.0268 | 0.0671 | 0.0738 | 0.1074 | 0.2013 | 0.0537 | 0.0067 | 0.0872 | 0.1342 | 0.0604 |
| 10 | 0.0067 | 0.0067 | 0.0000 | 0.0000 | 0.0333 | 0.0400 | 0.0067 | 0.0133 | 0.0867 | 0.0333 | 0.4400 | 0.0467 | 0.1000 | 0.0667 | 0.0200 | 0.0267 | 0.0400 | 0.0333 |
| 11 | 0.0133 | 0.0200 | 0.0133 | 0.0200 | 0.0200 | 0.0600 | 0.0200 | 0.0200 | 0.0533 | 0.0733 | 0.0800 | 0.2200 | 0.1467 | 0.0733 | 0.0267 | 0.0667 | 0.0600 | 0.0133 |
| 12 | 0.0000 | 0.0067 | 0.0067 | 0.0133 | 0.0333 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0400 | 0.0133 | 0.0600 | 0.6867 | 0.0200 | 0.0067 | 0.0467 | 0.0267 | 0.0400 |
| 13 | 0.0200 | 0.0333 | 0.0200 | 0.0000 | 0.0067 | 0.0200 | 0.0133 | 0.0667 | 0.0467 | 0.0333 | 0.0867 | 0.0667 | 0.0933 | 0.2533 | 0.0400 | 0.0467 | 0.0800 | 0.0733 |
| 14 | 0.0800 | 0.1000 | 0.0533 | 0.0867 | 0.0733 | 0.0133 | 0.0267 | 0.0267 | 0.0133 | 0.0067 | 0.0267 | 0.0267 | 0.0333 | 0.0200 | 0.3067 | 0.0200 | 0.0200 | 0.0667 |
| 15 | 0.0267 | 0.0333 | 0.0200 | 0.0067 | 0.0267 | 0.0267 | 0.0133 | 0.0133 | 0.0200 | 0.0733 | 0.0467 | 0.0467 | 0.2133 | 0.0733 | 0.0133 | 0.1533 | 0.1400 | 0.0533 |
| 16 | 0.0267 | 0.0267 | 0.0133 | 0.0067 | 0.0400 | 0.0467 | 0.0067 | 0.0067 | 0.0133 | 0.0867 | 0.0667 | 0.0533 | 0.1600 | 0.0933 | 0.0333 | 0.1667 | 0.1000 | 0.0533 |
| 17 | 0.1867 | 0.0533 | 0.0133 | 0.0400 | 0.0467 | 0.0067 | 0.0067 | 0.0133 | 0.0067 | 0.0333 | 0.0200 | 0.0267 | 0.1067 | 0.0267 | 0.0400 | 0.0600 | 0.0533 | 0.2600 |

Index → class: 0=gpt-5.5; 1=gpt-5.6-luna; 2=gpt-5.6-sol; 3=gpt-5.6-terra; 4=gpt-6-astra; 5=gemini-3.1-pro-preview; 6=gemini-3.6-flash; 7=gemini-3.7-flash; 8=gemini-3.8-flash; 9=claude-fable-5; 10=claude-opus-4-6; 11=claude-opus-4-8; 12=claude-opus-5; 13=claude-sonnet-5; 14=qwen3.8-max; 15=glm-5.3; 16=glm-5.3-flash; 17=kimi-k3

### EXP-008 — text + stylometry

| Real\Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.4000 | 0.0333 | 0.0400 | 0.0667 | 0.0733 | 0.0133 | 0.0067 | 0.0000 | 0.0067 | 0.0133 | 0.0333 | 0.0067 | 0.0467 | 0.0200 | 0.0933 | 0.0000 | 0.0067 | 0.1400 |
| 1 | 0.0933 | 0.2200 | 0.0467 | 0.0800 | 0.2067 | 0.0067 | 0.0067 | 0.0200 | 0.0133 | 0.0133 | 0.0533 | 0.0067 | 0.0133 | 0.0000 | 0.0800 | 0.0333 | 0.0200 | 0.0867 |
| 2 | 0.1200 | 0.1467 | 0.0800 | 0.1000 | 0.1400 | 0.0067 | 0.0133 | 0.0067 | 0.0267 | 0.0000 | 0.0267 | 0.0000 | 0.0467 | 0.0200 | 0.1267 | 0.0200 | 0.0333 | 0.0867 |
| 3 | 0.1600 | 0.1600 | 0.0600 | 0.1333 | 0.1133 | 0.0133 | 0.0133 | 0.0000 | 0.0067 | 0.0267 | 0.0600 | 0.0000 | 0.0333 | 0.0333 | 0.1000 | 0.0200 | 0.0200 | 0.0467 |
| 4 | 0.0333 | 0.0733 | 0.0067 | 0.0400 | 0.6200 | 0.0533 | 0.0133 | 0.0067 | 0.0000 | 0.0067 | 0.0200 | 0.0000 | 0.0467 | 0.0067 | 0.0200 | 0.0000 | 0.0200 | 0.0333 |
| 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0133 | 0.7867 | 0.0667 | 0.0533 | 0.0600 | 0.0000 | 0.0067 | 0.0000 | 0.0133 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 6 | 0.0000 | 0.0067 | 0.0000 | 0.0067 | 0.0000 | 0.2333 | 0.3400 | 0.2267 | 0.1467 | 0.0000 | 0.0133 | 0.0000 | 0.0000 | 0.0067 | 0.0067 | 0.0067 | 0.0067 | 0.0000 |
| 7 | 0.0000 | 0.0067 | 0.0000 | 0.0000 | 0.0200 | 0.1533 | 0.1200 | 0.4000 | 0.2400 | 0.0000 | 0.0333 | 0.0000 | 0.0000 | 0.0067 | 0.0200 | 0.0000 | 0.0000 | 0.0000 |
| 8 | 0.0000 | 0.0000 | 0.0067 | 0.0000 | 0.0200 | 0.1533 | 0.1200 | 0.2800 | 0.3467 | 0.0000 | 0.0467 | 0.0067 | 0.0067 | 0.0000 | 0.0067 | 0.0000 | 0.0000 | 0.0067 |
| 9 | 0.0201 | 0.0403 | 0.0067 | 0.0134 | 0.0604 | 0.0336 | 0.0134 | 0.0134 | 0.0403 | 0.0671 | 0.1208 | 0.0336 | 0.1544 | 0.1342 | 0.0336 | 0.0872 | 0.0872 | 0.0403 |
| 10 | 0.0000 | 0.0067 | 0.0000 | 0.0000 | 0.0400 | 0.0400 | 0.0200 | 0.0200 | 0.0533 | 0.0133 | 0.6000 | 0.0267 | 0.0533 | 0.0667 | 0.0067 | 0.0267 | 0.0200 | 0.0067 |
| 11 | 0.0267 | 0.0067 | 0.0000 | 0.0000 | 0.0333 | 0.0467 | 0.0267 | 0.0200 | 0.0400 | 0.0267 | 0.1867 | 0.1467 | 0.1400 | 0.1133 | 0.0467 | 0.0867 | 0.0400 | 0.0133 |
| 12 | 0.0133 | 0.0067 | 0.0000 | 0.0133 | 0.0467 | 0.0133 | 0.0000 | 0.0000 | 0.0000 | 0.0200 | 0.0467 | 0.0200 | 0.6867 | 0.0333 | 0.0067 | 0.0333 | 0.0467 | 0.0133 |
| 13 | 0.0267 | 0.0133 | 0.0067 | 0.0000 | 0.0000 | 0.0200 | 0.0067 | 0.0200 | 0.0267 | 0.0400 | 0.2133 | 0.0267 | 0.0400 | 0.3800 | 0.0467 | 0.0267 | 0.0733 | 0.0333 |
| 14 | 0.0933 | 0.0467 | 0.0133 | 0.0400 | 0.0867 | 0.0400 | 0.0400 | 0.0333 | 0.0400 | 0.0000 | 0.0467 | 0.0133 | 0.0133 | 0.0067 | 0.4000 | 0.0133 | 0.0267 | 0.0467 |
| 15 | 0.0333 | 0.0533 | 0.0133 | 0.0133 | 0.0133 | 0.0400 | 0.0067 | 0.0000 | 0.0200 | 0.0533 | 0.0800 | 0.0133 | 0.2267 | 0.0800 | 0.0333 | 0.0800 | 0.1800 | 0.0600 |
| 16 | 0.0200 | 0.0267 | 0.0067 | 0.0000 | 0.0533 | 0.0267 | 0.0200 | 0.0133 | 0.0133 | 0.0533 | 0.0867 | 0.0400 | 0.1467 | 0.0933 | 0.0200 | 0.1533 | 0.1600 | 0.0667 |
| 17 | 0.1867 | 0.0200 | 0.0400 | 0.0467 | 0.0933 | 0.0000 | 0.0067 | 0.0000 | 0.0000 | 0.0067 | 0.0667 | 0.0067 | 0.0933 | 0.0333 | 0.0733 | 0.0333 | 0.0400 | 0.2533 |

Index → class: 0=gpt-5.5; 1=gpt-5.6-luna; 2=gpt-5.6-sol; 3=gpt-5.6-terra; 4=gpt-6-astra; 5=gemini-3.1-pro-preview; 6=gemini-3.6-flash; 7=gemini-3.7-flash; 8=gemini-3.8-flash; 9=claude-fable-5; 10=claude-opus-4-6; 11=claude-opus-4-8; 12=claude-opus-5; 13=claude-sonnet-5; 14=qwen3.8-max; 15=glm-5.3; 16=glm-5.3-flash; 17=kimi-k3

### Largest directional changes (percentage points of the true-class row)

| True class | Predicted class | Δ stylometry − text only |
|---|---|---:|
| claude-sonnet-5 | claude-opus-4-6 | +12.7 pp |
| claude-opus-4-8 | claude-opus-4-6 | +10.7 pp |
| gpt-5.6-sol | qwen3.8-max | +9.3 pp |
| gpt-5.6-terra | gpt-6-astra | -8.7 pp |
| claude-fable-5 | claude-sonnet-5 | +8.1 pp |
| claude-fable-5 | claude-opus-4-8 | -7.4 pp |
| gpt-5.6-sol | gpt-5.6-terra | -7.3 pp |
| gpt-6-astra | gpt-5.6-luna | -7.3 pp |
| gemini-3.8-flash | gemini-3.6-flash | -6.7 pp |
| gpt-5.5 | gpt-5.6-luna | -6.0 pp |
| gpt-5.6-sol | gpt-5.6-luna | -6.0 pp |
| gemini-3.7-flash | gemini-3.6-flash | -5.3 pp |

Largest off-diagonal confusions by model: text only — gemini-3.8-flash→gemini-3.7-flash: 0.307; gemini-3.6-flash→gemini-3.1-pro-preview: 0.213; gemini-3.7-flash→gemini-3.8-flash: 0.213; glm-5.3→claude-opus-5: 0.213; gpt-5.6-sol→gpt-5.6-luna: 0.207. Text + stylometry — gemini-3.8-flash→gemini-3.7-flash: 0.280; gemini-3.7-flash→gemini-3.8-flash: 0.240; gemini-3.6-flash→gemini-3.1-pro-preview: 0.233; gemini-3.6-flash→gemini-3.7-flash: 0.227; glm-5.3→claude-opus-5: 0.227.

## 5. Corrected and introduced errors

| Paired outcome | Rows |
|---|---:|
| Text-only wrong → stylometry correct | 320 |
| Text-only correct → stylometry wrong | 262 |
| Both wrong | 1522 |
| Both correct | 595 |

Error transitions that remained wrong in both models but changed predicted class:

| True class | Before | After | Rows |
|---|---|---|---:|
| gpt-5.6-terra | gpt-6-astra | qwen3.8-max | 8 |
| gemini-3.8-flash | gemini-3.7-flash | gemini-3.1-pro-preview | 7 |
| gemini-3.6-flash | gemini-3.1-pro-preview | gemini-3.7-flash | 7 |
| gpt-5.6-luna | gpt-5.6-sol | gpt-6-astra | 6 |
| gemini-3.7-flash | gemini-3.1-pro-preview | gemini-3.8-flash | 6 |
| gemini-3.7-flash | gemini-3.6-flash | gemini-3.8-flash | 5 |
| claude-fable-5 | glm-5.3-flash | claude-opus-4-6 | 5 |
| gpt-5.6-terra | gpt-6-astra | gpt-5.5 | 5 |
| gemini-3.8-flash | gemini-3.1-pro-preview | gemini-3.6-flash | 4 |
| claude-opus-4-8 | claude-sonnet-5 | claude-opus-4-6 | 4 |
| claude-sonnet-5 | gemini-3.7-flash | claude-opus-4-6 | 4 |
| gemini-3.7-flash | gemini-3.6-flash | gemini-3.1-pro-preview | 4 |

Corrections and regressions by true class:

| True class | Corrected | Regressions | Net |
|---|---:|---:|---:|
| gpt-5.5 | 33 | 7 | +26 |
| gpt-5.6-luna | 11 | 21 | -10 |
| gpt-5.6-sol | 7 | 18 | -11 |
| gpt-5.6-terra | 5 | 17 | -12 |
| gpt-6-astra | 34 | 15 | +19 |
| gemini-3.1-pro-preview | 22 | 13 | +9 |
| gemini-3.6-flash | 14 | 28 | -14 |
| gemini-3.7-flash | 17 | 18 | -1 |
| gemini-3.8-flash | 18 | 9 | +9 |
| claude-fable-5 | 4 | 4 | +0 |
| claude-opus-4-6 | 34 | 10 | +24 |
| claude-opus-4-8 | 6 | 17 | -11 |
| claude-opus-5 | 16 | 16 | +0 |
| claude-sonnet-5 | 28 | 9 | +19 |
| qwen3.8-max | 34 | 20 | +14 |
| glm-5.3 | 5 | 16 | -11 |
| glm-5.3-flash | 17 | 8 | +9 |
| kimi-k3 | 15 | 16 | -1 |

Corrections/regressions are paired on identical IDs. Counts do not establish per-example causality because adding the feature branch also changes the classifier's decision margins.

## 6. Model complementarity

In the controlled EXP-008 pair, 262 examples were correct only in the text model and 320 only in text + stylometry; 1522 errors persist in both. This shows observed complementary errors, but does not establish that an ensemble improves BA: hard predictions have no directly combinable score scale, and the candidate's net correction is 58 rows. EXP-009 repeats complementary errors across partitions but does not evaluate a combiner.
Summed descriptively over EXP-009's five seeds: 1298 text-only-only correct cases vs 1656 stylometry-only correct cases. The same rows are duplicated across seeds, so these totals are not unique examples.

## 7. Stability by seed and fold

### Per-class deltas in EXP-009

Delta = text + stylometry − text only; each recall is calculated over the 2,699 OOF rows for one seed.

| Class | Support | Mean Δ precision | Mean Δ recall | Recall +/− | Mean Δ F1 | F1 +/− | Recall min–max |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-5.5 | 150 | +0.0566 | +0.1253 | 5/0 | +0.0872 | 5/0 | +0.1000…+0.1533 |
| gpt-5.6-luna | 150 | +0.0348 | -0.0680 | 0/5 | -0.0127 | 1/4 | -0.0867…-0.0533 |
| gpt-5.6-sol | 150 | -0.0213 | -0.0733 | 0/5 | -0.0707 | 0/5 | -0.1000…-0.0467 |
| gpt-5.6-terra | 150 | +0.0473 | -0.0307 | 0/5 | -0.0018 | 3/2 | -0.0467…-0.0200 |
| gpt-6-astra | 150 | +0.0321 | +0.1387 | 5/0 | +0.0679 | 5/0 | +0.1067…+0.1667 |
| gemini-3.1-pro-preview | 150 | -0.0263 | +0.0627 | 5/0 | +0.0006 | 3/2 | +0.0333…+0.0867 |
| gemini-3.6-flash | 150 | +0.0194 | -0.0413 | 0/5 | -0.0111 | 2/3 | -0.0800…-0.0067 |
| gemini-3.7-flash | 150 | +0.0341 | +0.0240 | 4/1 | +0.0299 | 5/0 | -0.0133…+0.0533 |
| gemini-3.8-flash | 150 | +0.0200 | +0.0307 | 5/0 | +0.0253 | 5/0 | +0.0067…+0.0733 |
| claude-fable-5 | 149 | +0.0487 | -0.0148 | 1/4 | -0.0038 | 1/4 | -0.0336…+0.0201 |
| claude-opus-4-6 | 150 | -0.0887 | +0.2053 | 5/0 | +0.0309 | 5/0 | +0.1867…+0.2333 |
| claude-opus-4-8 | 150 | +0.1155 | -0.0333 | 0/5 | -0.0056 | 3/2 | -0.0600…-0.0133 |
| claude-opus-5 | 150 | +0.0277 | -0.0373 | 0/5 | +0.0136 | 3/2 | -0.0667…-0.0067 |
| claude-sonnet-5 | 150 | +0.0186 | +0.0933 | 5/0 | +0.0601 | 5/0 | +0.0733…+0.1067 |
| qwen3.8-max | 150 | +0.0018 | +0.1053 | 5/0 | +0.0575 | 5/0 | +0.0600…+0.1533 |
| glm-5.3 | 150 | -0.0715 | -0.0733 | 0/5 | -0.0746 | 0/5 | -0.1067…-0.0533 |
| glm-5.3-flash | 150 | +0.0689 | +0.0600 | 5/0 | +0.0655 | 5/0 | +0.0400…+0.0733 |
| kimi-k3 | 150 | +0.0303 | +0.0040 | 2/2 | +0.0173 | 2/3 | -0.0200…+0.0267 |

### Effects by seed and fold

Per-class recall stability across 25 paired seed-fold results:

| Class | Mean Δ recall | Positive / 25 | Negative / 25 | Minimum Δ | Maximum Δ |
|---|---:|---:|---:|---:|---:|
| gpt-5.5 | +0.1253 | 22 | 1 | -0.0667 | +0.2667 |
| gpt-5.6-luna | -0.0680 | 4 | 21 | -0.1667 | +0.1333 |
| gpt-5.6-sol | -0.0733 | 4 | 20 | -0.2000 | +0.0333 |
| gpt-5.6-terra | -0.0307 | 4 | 19 | -0.1333 | +0.0667 |
| gpt-6-astra | +0.1387 | 22 | 3 | -0.0667 | +0.4000 |
| gemini-3.1-pro-preview | +0.0627 | 19 | 3 | -0.1333 | +0.2333 |
| gemini-3.6-flash | -0.0413 | 6 | 18 | -0.2667 | +0.2000 |
| gemini-3.7-flash | +0.0240 | 13 | 7 | -0.1667 | +0.2333 |
| gemini-3.8-flash | +0.0307 | 16 | 7 | -0.1333 | +0.1667 |
| claude-fable-5 | -0.0147 | 7 | 13 | -0.1000 | +0.0690 |
| claude-opus-4-6 | +0.2053 | 25 | 0 | +0.0667 | +0.4000 |
| claude-opus-4-8 | -0.0333 | 5 | 15 | -0.2333 | +0.1000 |
| claude-opus-5 | -0.0373 | 9 | 14 | -0.2667 | +0.1000 |
| claude-sonnet-5 | +0.0933 | 20 | 1 | -0.0333 | +0.2333 |
| qwen3.8-max | +0.1053 | 19 | 2 | -0.0667 | +0.3000 |
| glm-5.3 | -0.0733 | 2 | 19 | -0.3000 | +0.0667 |
| glm-5.3-flash | +0.0600 | 19 | 3 | -0.0667 | +0.2000 |
| kimi-k3 | +0.0040 | 13 | 7 | -0.2667 | +0.1333 |

| Seed | Pooled OOF Δ BA | Mean Δ BA across 5 folds | Corrections | Regressions |
|---:|---:|---:|---:|---:|
| 7 | +0.014439 | +0.014432 | 332 | 293 |
| 21 | +0.025563 | +0.025581 | 321 | 252 |
| 84 | +0.029993 | +0.030000 | 336 | 255 |
| 123 | +0.037768 | +0.037765 | 338 | 236 |
| 2026 | +0.024802 | +0.024815 | 329 | 262 |

Mean per-seed mean-fold BA delta: **+0.026519** (sample SD 0.008492); mean per-seed pooled BA delta: **+0.026513**. These are distinct aggregates: pooled scores reflect observed class support, while the fold mean weights folds and seeds equally.

Fold-level BA delta was positive in **21/25** folds; minimum -0.012963 (seed 2026, fold 4) and maximum +0.066667. Folds share training rows/prompts across configurations; no fold-independence test is used.

The operational definition of a ‘consistent’ sign is improvement or decline in 5/5 seeds. Results in 3/5 or 4/5 seeds are favorable but variable; 2/5 or fewer is unstable/unfavorable. The table preserves the observed counts.

### Prompt distribution

Each seed partitions the same 150 prompts into five disjoint validation groups; each fold contains about 539–540 rows. Fold BA changes should be interpreted alongside the different held-out prompts, not as independent replications. The available evidence does not justify attributing errors to a specific prompt without further prompt-level analysis.

## 8. Main findings

- The aggregate stylometry gain is descriptively robust: EXP-009 improves pooled OOF BA in all five seeds and mean fold BA in all five seeds, according to saved results.
- Average gains are not universal by class. See EXP-009's per-class table for 5/5 versus variable signs; low canonical recalls remain for `gpt-5.6-sol`, `claude-fable-5`, and `glm-5.3`.
- Errors are complementary, but hard predictions alone do not justify an ensemble. The candidate's net gain and class-level losses support keeping EXP-007 as the leading experimental candidate and EXP-004 as the stable reference.

## 9. Limitations

- The five seeds reuse the same 2,699 rows and 150 prompts; they assess partition sensitivity, not five independent samples or formal significance.
- EXP-005/007 were selected after earlier comparisons on canonical folds; selection bias remains and EXP-009 does not remove it.
- The report does not identify causal mechanisms for stylometric signals and does not evaluate new models, ensembles, calibration, or test data.
- Normalized confusion highlights recall but hides support differences; support and per-class metrics are included in the tables.

## 10. Recommendation

Keep EXP-007 as the leading experimental candidate and EXP-004 as the reference; do not close Phase 3 automatically. The next step is a paired OOF-combiner experiment only after reviewing this analysis, comparing calibration/scale methods for decision scores and requiring per-seed BA gains without concentrated declines in weak classes. Do not fit combiner weights on an OOF set and then claim an independent evaluation on that same set; weight fitting must be nested by prompt/fold or evaluated on a held-out partition. If that is not simple, continue with stylometry-family ablations before entering the Phase 4 ensemble track.

## Reproducibility

Generate this document from the repository root with `python scripts/analyze_oof_errors.py`. It reads only the OOF CSV/JSON artifacts listed above and fold files under `reports/`; it does not call training pipelines or access test files.
