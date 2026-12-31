# Early warning of Arctic sea ice deformation from MOSAiC buoy data

Supporting code and results for the research article
"Self-Supervised Cross-Modal Temporal Convolutional Forecasting for Early Warning of Arctic Sea Ice Deformation Events from In-Ice Buoy Data"
(Zeeshan Ali, F2026MSAI005).

## Contents

| Path | What it is |
|---|---|
| `code/sea_ice_analysis.ipynb` | Every analysis step in run order, with recorded outputs: loading, cleaning, strain rates, event catalogue, features, baselines, evaluation, figures |
| `code/sidnet.py` | Model and training module (per-stream TCN encoders, cross-attention fusion, masked pre-training, Gaussian forecast head) |
| `results/event_catalogue.csv` | The 59 network-scale deformation events (onset time, share of label triangles, split) |
| `results/table_forecast_skill.csv` | Test NLL and correlation by horizon (Table V of the article) |
| `results/table_event_warning.csv` | Event-wise warning, chance level, AUROC (Table VI) |
| `results/table_pretraining_ablation.csv` | Pre-training ablation per seed (Table VII) |
| `results/table_sensitivity_event_rule.csv` | Sensitivity to the event rule (Table VIII) |
| `results/summary_numbers.json` | Bootstrap intervals and other numbers quoted in the text |
| `results/fig_*.png` | Figures 2 to 5 |
| `paper/` | LaTeX source of the article (IEEEtran) |

## Data (all open, not redistributed here)

1. MOSAiC Distributed Network buoy tracks: NSF Arctic Data Center, doi:10.18739/A2KP7TS83 (118 track CSV files).
2. SIMBA thermistor-chain temperature records and derived interface positions: PANGAEA, one record per buoy
   (for example doi:10.1594/PANGAEA.938128 and doi:10.1594/PANGAEA.973370). Buoys used: 2019T56, T57, T58, T59, T62 to T70, T72.
3. ERA5 hourly wind speed and direction, sea-level pressure and 2 m temperature at the network centre,
   retrieved through the Open-Meteo archive API (`models=era5`) in 5-day segments along the drift.

The notebook reads two bundles of these downloads (`mosaic_dn_buoys.txt.gz`, `mosaic_simba_era5.txt.gz`),
each a concatenation of the original files separated by `#FILE <name>` lines.

## How to run

Python 3.10 or later with numpy, pandas, scipy, scikit-learn, matplotlib and PyTorch (CPU is enough).

1. Run notebook sections 1 to 6 to build `dataset.npz`.
2. Train: `python sidnet.py <cache_dir> WS 0,1,2,3,4 1` (reference), `W` (wind only), `WST` (full); last argument `0` disables pre-training.
3. Run notebook sections 9 to 11 for evaluation and figures.

Random seeds: buoy split 20261231, triangle sample 7, model seeds 0 to 4.

## Known limits

One drift season, winter training and spring testing, 118 of the network's tracks, single-point reanalysis wind,
TCN encoder only, no satellite confirmation of events, no synthetic injection test. See the article's Conclusion.
