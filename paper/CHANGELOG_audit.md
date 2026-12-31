# Change log: working paper audit draft

Prepared 31 December 2026. Nothing was pushed or published, and no project code was run.
The earlier working paper is untouched in `original_before_audit/`. The revised sources and PDF
are in `working_paper_audit_draft/`. `paper_changes.diff` shows every changed line.

## Ground rules followed

- All tables and figures in the paper still hold the **cloud run** values. No cloud table row,
  figure or interval was replaced.
- The local rerun appears in one place only: the new Section IV-F and its Table X, both labelled
  as a separate rerun. No local value is used in the abstract, in Tables VI to IX, in the figures
  or in the conclusion.
- Each claim was checked against the cloud result files (`results/*.csv`, `summary_numbers.json`)
  and the printed output in the recorded notebook.

## A. Claims corrected because the cloud tables did not support them

| # | Where | Before | After | Evidence |
|---|---|---|---|---|
| 1 | Abstract; Conclusion (3); Limitations | "No method warned of more events than its chance level" | "...than the 95th percentile of its chance level" | Cloud `table_event_warning.csv`: six of seven methods are above the *mean* of their shifted alarms (for example persistence 0.667 against 0.620, Isolation Forest 0.267 against 0.187). None is above the 95th percentile. |
| 2 | Section IV-C | "No method exceeded the 95th percentile of its own shifted alarms." | Same sentence, plus: every method except the wind-speed threshold is above its chance mean, and the wind-only model equals its 95th percentile (17%, five events, no false alarm). | Same file: wind-only warned 0.1667, rand95 0.1667, false alarms 0.0. |
| 3 | Abstract | Persistence and linear regression "matched" the forecasts up to 6 hours | "were better" | Cloud `table_forecast_skill.csv`: correlation at 3 h 0.685 and 0.690 against 0.604; at 6 h 0.536 and 0.541 against 0.503. |
| 4 | Section IV-B | Reference model "no better" at 3 and 6 h; "best likelihood of all methods" at 12 and 24 h, "which is where a learned model should help" | "below" at 3 and 6 h; lowest likelihood *in Table VI* at 12 and 24 h, with the note that the 12 h margin over linear regression is 0.003 (seed spread 0.07) and that the full model without pre-training is lower still at 24 h (1.76) | Same file: 12 h 1.7431 against 1.7456; 24 h 1.7845 against 1.7585 for "Full, no pre-training". |
| 5 | Table VI | Reference TCN, likelihood at 24 h: 1.79 | 1.78 | Saved value 1.7845. |
| 6 | Conclusion (2) | "a small cross-modal TCN was the best forecaster at 12 and 24 hours, while persistence and linear regression were as good or better up to 6 hours" | "the reference TCN had the lowest negative log-likelihood at 12 and 24 hours by small margins, while persistence and linear regression were better up to 6 hours" | As items 3 and 4. |
| 7 | Section IV-D | The loss of the pre-trained full model "comes from the combination of the thermal stream with pre-training and not from the thermal stream alone" | "is associated with" that combination; cause cannot be established with so few runs | Three and two paired seeds only (`table_pretraining_ablation.csv`). |
| 8 | Discussion | "The ranking is the same" as in Hoffman et al. | The learned model is again ahead at the longest horizon, but persistence and linear regression change places | Paper's own 24 h values: 0.31 (persistence), 0.30 (linear regression), 0.35 (TCN). |
| 9 | Section III-F | "one run takes two to five minutes" | "one and a half to five minutes" | Run logs: 89 to 296 seconds. |
| 10 | Abstract | "on a held-out spring period" | "on a later spring period" | Thresholds were selected on that period, so "held-out" overstated it. |
| 11 | Abstract | "Pre-training did not improve the forecasts." | "Pre-training gave no gain." | Wording only; same evidence. |

## B. Disclosure added

| # | Where | Change |
|---|---|---|
| 12 | Section III, first paragraph | Removed: "every model sees only information that was available before the time it forecasts, apart from the caveat on reanalysis wind". Replaced by what is true (training windows, scaling and event level use earlier data only) and a pointer to the new subsection. |
| 13 | New Section III-I, "Retrospective Steps in Processing and Evaluation" | Lists: (i) interpolation between the fix before and after each grid time, and a spike filter that looks at the next fix; (ii) centred nine-profile median and forward/backward filling of interface positions; (iii) noise screen and 30-day triangle rule applied to the whole season; (iv) event rule chosen with all periods in view and alarm thresholds selected on the test period. States that the size of these effects was not measured and that the results are not an estimate of skill on a prospective holdout. Source: code in the recorded notebook (cells 2, 5, 6, 7, 16). |
| 14 | Abstract | Added: "The evaluation is retrospective: some preprocessing uses later observations, and alarm thresholds were selected on the test period." |
| 15 | Limitations | Added pointers to Sections III-I and IV-F. |

## C. Local rerun added as a separate, labelled comparison

| # | Where | Change |
|---|---|---|
| 16 | New Section IV-F and Table X (`rerun.tex`) | An account of the local rerun under six labelled headings: machine and software (cloud: Linux, two-core Xeon, Python 3.13.18, PyTorch 2.16.0 and package versions from the cloud lock file; local: Windows CPU, Python 3.12.10 and PyTorch 2.16.0 CPU build as checked after the run, with the statement that exact hardware and run-time package versions were not recorded independently); data evaluated (118 tracks, 79 of 94 buoys, 620 and 677 triangles, 14 chains, 59 events as 24/2/30/3, 600 test steps, catalogue equal line for line); training (20 records and 20 prediction files, the same set of configurations and seeds, with the statement that logs alone do not prove command lines, exit codes or every prediction-to-score link); evaluation and figures (counterpart tables, summary and four figures exist, kept apart, not shown; three cloud-only checks named); results after training (what was and was not reproduced, cause not established, three statements that do not carry over). Table X keeps the two runs in separate columns. |
| 17 | Sources of the local facts | The local counts, environment and the limits of the logs are as you reported them from the audit. The local result values are from the six files you uploaded. I did not see the local logs, scripts or prediction files. |

To remove this section, delete the line `\input{rerun.tex}` in `results.tex` and the last sentence
added to the Limitations paragraph.

## D. Abstract length

To stay within 250 to 300 words (now 299), three phrases were cut: the last sentence listing the
contributions (they are in the Introduction), "(correlation 0.60 at 3 hours)", and "the rate at
which the ice deforms" became "the deformation rate".

## E. Checked and left as they are (supported by the cloud record)

- Counts: 118 tracks, 94 on the grid, 79 kept, 620 and 677 triangles, 14 chains, 59 events
  (24/2/30/3); 13, 11 and 9 events in March, April and May.
- Median side about 16 km; median total deformation 0.022 per day; **median strain error 0.003
  per day** (notebook output: 0.0028 input set, 0.0027 label set). This rests on the cloud run
  only; the local rerun did not repeat it.
- Event levels 0.196 and 0.233 per day; chain within 40 km at every step, median 4.5 km.
- Warning windows cover 35% of 600 test steps; median deformation 0.020 to 0.031 per day.
- Table VII (all rows), Table VIII (all rows), Table IX (all rows), the AUROC values and
  intervals, the paired pre-training differences, "detected at onset 10% for both".
- Median buoy noise 27 m and the 75 m cut-off.

## F. Open points that I could not settle

1. **Likelihood difference.** The text gives 0.073 (0.035 to 0.110), which is the value in
   `summary_numbers.json`. The difference of the two table means is 1.7632 − 1.6868 = 0.076.
   The two were computed differently in the evaluation cell (the first inside the block
   bootstrap). I left 0.073 and did not re-run the code to reconcile them.
2. **Values from Hoffman et al.** (0.69, 0.78, 0.81) were not re-checked against the paper in
   this pass.
3. **"The 5% rule was chosen before any model was evaluated."** The run log order supports it
   (rule in cell 6, first model in cell 9). No other record exists.
4. **Cause of the cloud/local difference.** Not investigated here; no code was run.
5. **Page 10 layout.** Table X sits in the left column under Fig. 5; check that you are happy
   with its place.

## G. What the local rerun would change if it ever replaced the cloud results

Not applied. Listed so the decision can be made after the audit. Full list of 350 values (186
differ) in `local_rerun_comparison/cloud_vs_local_all_values.csv`.

Identical in both runs: event catalogue (59 rows; the local file only has Windows line endings),
all rows for persistence, linear regression, Isolation Forest and the wind-speed threshold,
`fig_overview.png` content, panel b of `fig_scores.png`.

| Paper item | Cloud (in the paper) | Local rerun |
|---|---|---|
| Abstract / Conclusion: full minus reference, warned | −0.03 (−0.20, 0.10) | −0.07 (−0.20, 0.07) |
| Abstract: reference warned against chance | 27% against 23% | 30% against 24% |
| Sec. IV-C: AUC10 difference | −0.04 (−0.15, 0.08) | −0.05 (−0.13, 0.04) |
| Sec. IV-B: likelihood difference | 0.073 (0.035, 0.110) | 0.048 (0.007, 0.088) |
| Sec. IV-C: detected at onset, full; reference | 10%; 10% | 7%; 3% |
| Sec. IV-C: AUROC warning window, full | 0.51 (0.45, 0.60) | 0.49 (0.42, 0.59) |
| Sec. IV-C: AUROC warning window, reference | 0.46 (0.40, 0.54) | 0.45 (0.39, 0.52) |
| Sec. IV-C: AUROC detection, reference; full | 0.55; 0.52 | 0.54; 0.53 |
| Table VI, wind-only (NLL 3/6/12/24 h; r) | 2.19 2.19 2.22 2.12; 0.08 0.07 0.06 0.04 | 2.15 2.15 2.19 2.07; 0.09 0.08 0.07 0.04 |
| Table VI, reference | 1.55 1.67 1.74 1.78; 0.60 0.50 0.41 0.35 | 1.56 1.67 1.75 1.79; 0.59 0.49 0.40 0.34 |
| Table VI, full | 1.65 1.76 1.80 1.84; 0.55 0.46 0.38 0.31 | 1.65 1.75 1.79 1.82; 0.55 0.46 0.38 0.32 |
| Table VI, bold marks | reference best at 12 h (NLL, r) | linear regression lowest NLL at 12 h (1.746 against 1.752); persistence highest r at 12 h |
| Table VII, wind-only (AUC10, warned, chance, FA, lead, AUROC) | 0.17, 0.17, 0.09; 0.17, 0.0, 15.0, 0.47 | 0.23, 0.23, 0.10; 0.20, 0.0, 18.0, 0.48 |
| Table VII, reference | 0.23, 0.27, 0.23; 0.33, 2.4, 15.0, 0.46 | 0.25, 0.30, 0.24; 0.33, 2.4, 18.0, 0.45 |
| Table VII, full | 0.21, 0.23, 0.22; 0.33, 2.4, 21.0, 0.51 | 0.20, 0.23, 0.21; 0.30, 2.0, 21.0, 0.49 |
| Table VIII, reference pre-trained | 1.687 (0.071), 0.60, 0.35 | 1.695 (0.063), 0.59, 0.34 |
| Table VIII, reference no pre-training | 1.682 (0.001), 0.58, 0.36 | 1.680 (0.001), 0.58, 0.36 |
| Table VIII, full pre-trained | 1.763 (0.051), 0.55, 0.31 | 1.752 (0.057), 0.55, 0.32 |
| Table VIII, full no pre-training | 1.683 (0.028), 0.59, 0.36 | 1.681 (0.033), 0.59, 0.36 |
| Sec. IV-D: paired differences, full | +0.03, +0.08, +0.08 | +0.05, +0.06, +0.00 |
| Sec. IV-D: paired differences, reference | +0.04, −0.04 | +0.08, −0.04 |
| Table IX, >2%: reference; full; difference | 0.20 (0.20; 0.30); 0.23 (0.24; 0.33); +0.03 (−0.17, 0.23) | 0.23 (0.24; 0.33); 0.20 (0.21; 0.30); −0.03 (−0.20, 0.13) |
| Table IX, >5%: reference; full; difference | 0.27 (0.23; 0.33); 0.23 (0.22; 0.33); −0.03 (−0.20, 0.10) | 0.30 (0.24; 0.33); 0.23 (0.22; 0.30); −0.07 (−0.20, 0.07) |
| Table IX, >10%: reference; full; difference | 0.26 (0.20; 0.30); 0.17 (0.22; 0.35); −0.09 (−0.35, 0.17) | 0.26 (0.24; 0.35); 0.17 (0.21; 0.30); −0.09 (−0.22, 0.00) |
| Fig. 3 (`fig_skill.png`) | cloud curves | reference and full TCN points shift by up to 0.01; wind-only slightly higher |
| Fig. 4 (`fig_warned.png`) | reference at 0.27, wind-only at 0.17 on the end of its chance bar | reference at 0.30; wind-only at 0.23, beyond its chance bar (0.20); full-model chance bar ends at 0.30 |
| Fig. 5 (`fig_scores.png`) | cloud risk traces | panel a traces differ in detail; panel b unchanged |
| Fig. 2 (`fig_overview.png`) | cloud | same content (image size differs by 32 pixels) |

Statements that would need rewording, not only new numbers:

1. "No method exceeded the 95th percentile of its own shifted alarms": false in the rerun for
   the wind-only TCN (23% against 20%).
2. "Detected at onset was 10% for both models": 7% and 3%.
3. "At 12 and 24 hours [the reference model] has the lowest likelihood": at 12 h linear
   regression is lower in the rerun.
4. "For the reference model the two paired seeds disagree in sign (+0.04 and −0.04)": still
   opposite signs, values +0.08 and −0.04.
5. Table IX: with the 2% rule the sign of the difference changes; with the 10% rule the upper
   end of the interval is 0.00.

Unchanged in substance: the full-minus-reference intervals for the fraction warned and AUC10
include zero in both runs; the full model's likelihood is worse in both; persistence is the best
onset detector in both.

Note: figure comparisons for Figs. 3 to 5 are by eye and from the tables. The uploaded images
have a different pixel size from the cloud images, so I could not compare them pixel by pixel.
