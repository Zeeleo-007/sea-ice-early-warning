# Local rerun of the main computed results (31 December 2026)

This folder holds the outputs of one rerun on a Windows computer, using the scripts in `code/`. It covers the article's main computed tables
(Tables VI to IX: forecast skill, event warning, pre-training, event rule), the event catalogue and Figures 2 to 5. It does not cover every check related to the
article; see [What was not run or checked](#what-was-not-run-or-checked) and [What the records cannot prove](#what-the-records-cannot-prove).

- **These are not the article's primary numbers.** Those come from the original cloud run, which is kept unchanged in `results/`. The article reports
  this rerun separately, in Section IV-F, and compares the two runs in Table X.
- **The two runs are not identical.** The event catalogue and the saved table rows for the four baselines (persistence, linear regression,
  Isolation Forest, wind-speed threshold) match at the saved precision. The trained-model rows differ, and the cause has not been established.
- **This is a rerun of a retrospective study**, not an independent validation or a real-time (prospective) test.

Do not combine values from the two folders in one table.

## What ran

| Step | Script | Finished (UTC+5) | Evidence | Outcome |
|---|---|---|---|---|
| Preparation | `code/prepare_data.py` | 22:28:48 | [Log](logs/prepare.log), `event_catalogue.csv` | Both analytic strain tests passed. 118 tracks; 79 of 94 gridded buoys kept; 620 input and 677 label triangles; 14 thermistor chains; 59 events (24 training, 2 validation, 30 test, 3 after) |
| Training | `code/sidnet.py` | 22:34:48 to 23:10:25 | [5 logs](logs/README.md), 20 prediction files | 20 of 20 planned runs recorded |
| Evaluation | `code/evaluate.py` | 23:34:39 | [Log, redacted](logs/evaluate.redacted.log), 4 tables, `summary_numbers.json` | 30 test events, 600 test steps |
| Figures | `code/make_figures.py` | 23:34:49 | [Log, redacted](logs/make_figures.redacted.log), 4 PNG files | Figures 2 to 5 redrawn |

The logs contain no error messages. Exit codes were not recorded. All eight logs are in [logs/](logs/README.md); in the evaluation
and figure logs the private project folder path is replaced by `<project>`, and nothing else is changed.

## Environment

**Found after the run:** the project's virtual environment has Python 3.12.10, numpy 2.6.0, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0,
matplotlib 3.11.2 and PyTorch 2.16.0 (CPU build). The logs record no versions, so this is not proof of what each step used.

**Evidence left by the run itself:**

| Step | Evidence | What it shows | What it does not show |
|---|---|---|---|
| Evaluation | `sidnet.cpython-312.pyc`, written at 23:34:03, 36 seconds before the result tables | Python 3.12 imported `sidnet.py` just before the results were saved, consistent with the evaluation step | The patch version, or any package version |
| Figures | Version text stored in the four PNG files | Matplotlib 3.11.2 | The Python version, or other packages |
| Preparation and training | None found | Nothing directly. PyTorch's install folder is dated 22:23, before training began | The Python and package versions used |

**Cloud run, for comparison:** the notebook header lists Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1,
matplotlib 3.11.2 and PyTorch 2.16.0. A warning saved in its output also shows a Python 3.13 path.

## The 20 training runs

These are new local runs. Their configurations and seeds correspond to the settings reported in the article; they are not the original cloud runs.

`W` is wind only, `WS` is wind and strain (the reference model) and `WST` adds ice temperature (the full model).
Every log record shows 35,036 training windows and 21,302 quiet windows. The parameter counts are 33,512 (`W`), 54,776 (`WS`) and 76,184 (`WST`).

"Val. loss" is the best validation loss in the log; the cloud value comes from the output saved in the notebook. "Test NLL" is the local value in
`table_pretraining_ablation.csv`. SHA-256 is the first 16 characters for the prediction file, which is not in the repository.

| # | Model | Pre-trained | Seed | Val. loss, local | Val. loss, cloud | Time (s) | Finished | Test NLL, local | Prediction file | SHA-256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | WS | yes | 0 | 0.3531 | 0.3515 | 259 | 22:34:48 | 1.7605 | `pred_WS_pre_s0.npz` | `aa2cd222a624c406` |
| 2 | WS | yes | 1 | 0.3575 | 0.3227 | 275 | 22:39:24 | 1.6284 | `pred_WS_pre_s1.npz` | `fd2b864d09471960` |
| 3 | WS | yes | 2 | 0.3350 | 0.3281 | 279 | 22:44:03 | 1.6396 | `pred_WS_pre_s2.npz` | `2d7e83dda8ac9f74` |
| 4 | WS | yes | 3 | 0.3771 | 0.3835 | 288 | 22:48:51 | 1.7569 | `pred_WS_pre_s3.npz` | `bd5db85ed275b1f5` |
| 5 | WS | yes | 4 | 0.3798 | 0.3591 | 234 | 22:52:45 | 1.6919 | `pred_WS_pre_s4.npz` | `54026732ec18612e` |
| 6 | W | yes | 0 | 0.7815 | 0.8004 | 150 | 22:36:16 | not saved | `pred_W_pre_s0.npz` | `c404be1bc877fd67` |
| 7 | W | yes | 1 | 0.9292 | 0.8714 | 171 | 22:39:08 | not saved | `pred_W_pre_s1.npz` | `06be6bb84d91d382` |
| 8 | W | yes | 2 | 0.8865 | 0.8853 | 149 | 22:41:36 | not saved | `pred_W_pre_s2.npz` | `25bb454655051127` |
| 9 | W | yes | 3 | 1.0729 | 0.9765 | 151 | 22:44:08 | not saved | `pred_W_pre_s3.npz` | `e1e1ddcab35273ca` |
| 10 | W | yes | 4 | 0.8354 | 0.8551 | 171 | 22:46:59 | not saved | `pred_W_pre_s4.npz` | `41436aab01695234` |
| 11 | WST | yes | 0 | 0.3121 | 0.3321 | 405 | 22:40:38 | 1.7124 | `pred_WST_pre_s0.npz` | `1201eab6128c1568` |
| 12 | WST | yes | 1 | 0.3802 | 0.3830 | 494 | 22:48:52 | 1.7252 | `pred_WST_pre_s1.npz` | `dda5f5238caf0cc4` |
| 13 | WST | yes | 2 | 0.3393 | 0.3668 | 287 | 22:53:40 | 1.7216 | `pred_WST_pre_s2.npz` | `78003eead861e244` |
| 14 | WST | yes | 3 | 0.3232 | 0.3306 | 245 | 22:57:45 | 1.7475 | `pred_WST_pre_s3.npz` | `c1bc1bf3b7cc1848` |
| 15 | WST | yes | 4 | 0.3451 | 0.3668 | 224 | 23:01:29 | 1.8509 | `pred_WST_pre_s4.npz` | `f40bb12a9a9af7a2` |
| 16 | WST | no | 0 | 0.3674 | 0.3676 | 172 | 23:04:52 | 1.6575 | `pred_WST_nopre_s0.npz` | `b54d9e12116a0185` |
| 17 | WST | no | 1 | 0.3446 | 0.3446 | 182 | 23:07:55 | 1.6661 | `pred_WST_nopre_s1.npz` | `f50682f1b2b43055` |
| 18 | WST | no | 2 | 0.3330 | 0.3347 | 150 | 23:10:25 | 1.7185 | `pred_WST_nopre_s2.npz` | `10fdf04642e53a1b` |
| 19 | WS | no | 0 | 0.3482 | 0.3493 | 136 | 23:04:14 | 1.6790 | `pred_WS_nopre_s0.npz` | `f9922c8a1f1f2fb0` |
| 20 | WS | no | 2 | 0.3364 | 0.3360 | 149 | 23:06:43 | 1.6810 | `pred_WS_nopre_s2.npz` | `477e6715cb91315b` |

Within each configuration, the gap between file times matches the logged run time to about a second. The times also show that up to three
configurations ran at once, so they should not be used as single-run speeds. `WS` without pre-training, seed 1, was not run: the article reports
two seeds for that model, and the cloud run has no result for seed 1.

## Comparison with the cloud run

**Identical at the saved precision:** the event catalogue; every saved table row for persistence, linear regression, Isolation Forest and the
wind-speed threshold, including their chance levels; and the temperature ranges, median deformation and exceedance rates in
`summary_numbers.json`. Intermediate files were not shown to be identical.

**Different:** every trained-model row. Main values, at a budget of eight false alarms per month:

| Quantity | Cloud (`results/`) | Local (this folder) |
|---|---|---|
| Reference model: events warned; chance mean, 95th percentile | 0.267; 0.231, 0.333 | 0.300; 0.241, 0.333 |
| Full model: events warned; chance mean, 95th percentile | 0.233; 0.220, 0.333 | 0.233; 0.215, 0.300 |
| Wind-only model: events warned; chance mean, 95th percentile | 0.167; 0.089, 0.167 | **0.233; 0.104, 0.200** |
| Full minus reference, events warned (95% interval) | -0.03 (-0.20 to 0.10) | -0.07 (-0.20 to 0.07) |
| Full minus reference, NLL (95% interval) | 0.073 (0.035 to 0.110) | 0.048 (0.007 to 0.088) |
| Reference model, NLL at 12 h (linear regression: 1.746) | 1.743 | **1.752** |
| Reference model, correlation at 3 h and 24 h | 0.60, 0.35 | 0.59, 0.34 |
| Full model, pre-trained minus not, NLL, seeds 0, 1, 2 | 0.034, 0.083, 0.075 | 0.055, 0.059, 0.003 |

**Same in both runs:** no gain from ice temperature was detected, and pre-training did not improve the full model on any of the three paired seeds.

**Not the same in both runs:**

- In the article's primary results, no method exceeds the 95th percentile of its own shifted alarms. Locally the wind-only model is above it
  (7 of 30 events). This is not good evidence of warning skill: the threshold was chosen on the test period, several methods were compared, and the
  model's AUROC for warning windows is 0.48, where 0.5 is chance.
- In the article's Table VI, the reference model has the lowest negative log-likelihood at 12 hours. Locally linear regression is slightly better.

**Possible cause, not tested:** small rounding differences between software and hardware can grow during training. Validation loss differed by at most
0.002 in the five runs without pre-training and by up to 0.096 in the fifteen with it. Neither run was repeated on its own machine, so the normal
variation is unknown.

## What was not run or checked

- **No repeat run** to measure variation, and no run with the cloud run's package versions.
- **Notebook diagnostics not in the scripts:** position noise by buoy type, the median strain error (0.003 per day in the article) and the timing test.
- **Not recomputed because they are hand-written:** Figure 1, the descriptive tables and all numbers typed into the article.
- **Checks the article itself lists as not done:** cross-validation over the season, a synthetic injection test, a Transformer encoder,
  wind fields and satellite confirmation of events.
- **Figure style is approximate**, because the original style helper is not in this repository. The images are not pixel-identical.

## Limits of the method, shared by both runs

The article describes these steps in Section III-I.

- **Some inputs use later measurements.** Buoy positions are interpolated between the fixes before and after each grid time, ice-interface positions
  use a centred nine-point median, and buoys and triangles were screened on the whole season. The wind is a reanalysis. The effect on the results
  has not been measured.
- **Alarm thresholds were selected on the test period**, so the warning rates are best cases at a fixed false-alarm budget, not expected real-time rates.
- The test set is one spring with 30 events.

## What the records cannot prove

- **The exact commands and script versions.** The logs do not contain them. The model, pre-training flag and seed are known from the run tag that
  `sidnet.py` writes to both the log and the file name.
- **The full environment during the run.** Most versions were read from the installed environment afterwards. Direct evidence is limited to the two
  items under [Environment](#environment).
- **Training behaviour by epoch.** Only one summary line per run was saved, so early stopping cannot be reviewed.
- **That each prediction file gives its reported score.** Names, times and table rows agree, but scores were not independently recomputed.
  For the five wind-only runs only the five-seed average was saved.
- **That the model inputs equal the cloud run's byte for byte.** The checks above agree at the printed precision only.

Raw data, model inputs and prediction files are not included here. The raw data sources are listed in the main README.
