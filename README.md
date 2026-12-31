# Early warning of Arctic sea ice deformation from MOSAiC buoy data

Supporting code and results for the research article
"Self-Supervised Cross-Modal Temporal Convolutional Forecasting for Early Warning of Arctic Sea Ice Deformation Events from In-Ice Buoy Data"
(Zeeshan Ali, F2026MSAI005).

## Contents

| Path | What it is |
|---|---|
| `code/sea_ice_analysis.ipynb` | Every analysis step in run order, with recorded outputs: loading, cleaning, strain rates, event catalogue, features, baselines, evaluation, figures |
| `code/prepare_data.py` | Notebook sections 1 to 6 as a script: strain rates, event catalogue, model dataset |
| `code/sidnet.py` | Model and training module (per-stream TCN encoders, cross-attention fusion, masked pre-training, Gaussian forecast head) |
| `code/evaluate.py` | Notebook sections 9 and 10 as a script: baselines, evaluation, result tables |
| `code/make_figures.py` | Notebook section 11 as a script: Figures 2 to 5 |
| `results/event_catalogue.csv` | The 59 network-scale deformation events (onset time, share of label triangles, split) |
| `results/table_forecast_skill.csv` | Test NLL and correlation by horizon (Table VI of the article) |
| `results/table_event_warning.csv` | Event-wise warning, chance level, AUROC (Table VII) |
| `results/table_pretraining_ablation.csv` | Pre-training ablation per seed (Table VIII) |
| `results/table_sensitivity_event_rule.csv` | Sensitivity to the event rule (Table IX) |
| `results/summary_numbers.json` | Bootstrap intervals and other numbers quoted in the text |
| `results/fig_*.png` | Figures 2 to 5 |
| `local-reproduction/` | Outputs and [run record](local-reproduction/README.md) of a separate local rerun of the main computed tables and figures; not the source of the article's primary numbers. Table X of the article compares the two runs |
| `paper/` | The article: LaTeX source (IEEEtran), PDF and [change log](paper/CHANGELOG_audit.md). Its primary numbers are the cloud run in `results/`. Section III-I lists the retrospective steps; Section IV-F and Table X describe the separate local rerun |

## Data (all open, not redistributed here)

1. MOSAiC Distributed Network buoy tracks: NSF Arctic Data Center, doi:10.18739/A2KP7TS83 (118 track CSV files).
2. SIMBA thermistor-chain temperature records and derived interface positions: PANGAEA, one record per buoy
   (for example doi:10.1594/PANGAEA.938128 and doi:10.1594/PANGAEA.973370). Buoys used: 2019T56, T57, T58, T59, T62 to T70, T72.
3. ERA5 hourly wind speed and direction, sea-level pressure and 2 m temperature at the network centre,
   retrieved through the Open-Meteo archive API (`models=era5`) in 5-day segments along the drift.

The code reads two bundles of these downloads, `data/mosaic_dn_buoys.txt.gz` and `data/mosaic_simba_era5.txt.gz`,
each a concatenation of the original files separated by `#FILE <name>` lines.

## How to run

The original cloud run, recorded in the notebook, used Python 3.13 on CPU. `requirements.txt` takes its package versions as minimums; it is not a
lock file, so `python -m pip install -r requirements.txt` may install later versions. The local rerun used a different environment, described in
[its run record](local-reproduction/README.md#environment).

Suggested reproduction commands, from the repository root. They are not an exact or sequential history of either run:

```
python code/prepare_data.py
python code/sidnet.py .cache WS 0,1,2,3,4 1
python code/sidnet.py .cache W 0,1,2,3,4 1
python code/sidnet.py .cache WST 0,1,2,3,4 1
python code/sidnet.py .cache WST 0,1,2 0
python code/sidnet.py .cache WS 0,2 0
python code/evaluate.py
python code/make_figures.py
```

`sidnet.py` takes the cache folder, the variant (`WS` reference, `W` wind only, `WST` full), the seeds, and `1` or `0`
for with or without pre-training. These 20 configurations correspond to the settings reported in the article; running them creates new runs, not
the original ones. The reference model without pre-training has two seeds (0 and 2). `evaluate.py` stops and lists any missing file.

Intermediate files go to `.cache/` and new tables and figures to `reproduced/`, so the published files in `results/`
are not overwritten. Compare them with:

```
git diff --no-index --ignore-space-at-eol --stat results reproduced
```

A local rerun covered the main computed tables and figures, not every check related to the article. Its event catalogue and baseline table rows match
the saved cloud results at the saved precision; its trained-model results differ, and the cause has not been established.
See [local-reproduction/README.md](local-reproduction/README.md) for the run-by-run record, differences, omissions and unproven items.
The figures use an approximation of the original plotting style, so the image files will not be identical.

The notebook is the record of the original run and depends on paths and helpers of the machine it ran on.
Use the scripts to rerun the main computed results; trained-model values may differ on a rerun.

Random seeds: buoy split 20261231, triangle sample 7, model seeds 0 to 4.

## Known limits

One drift season, winter training and spring testing, 118 of the network's tracks, single-point reanalysis wind,
TCN encoder only, no satellite confirmation of events, no synthetic injection test. See the article's Conclusion.
