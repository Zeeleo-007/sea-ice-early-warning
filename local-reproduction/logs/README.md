# Logs of the local rerun

Logs from the local rerun described in [the run record](../README.md). Six are unedited, byte-for-byte copies; two are redacted copies, marked
`.redacted.log`.
They are **not** logs of the cloud run behind the article. The files are UTF-16 text, as PowerShell saved them.

| Log | Bytes | Content |
|---|---|---|
| [prepare.log](prepare.log) | 1,608 | Data preparation: strain tests, buoy, triangle and event counts |
| [train_WS_pre.log](train_WS_pre.log) | 1,114 | Wind and strain, pre-trained, seeds 0 to 4 |
| [train_W_pre.log](train_W_pre.log) | 1,102 | Wind only, pre-trained, seeds 0 to 4 |
| [train_WST_pre.log](train_WST_pre.log) | 1,126 | Wind, strain and ice temperature, pre-trained, seeds 0 to 4 |
| [train_WST_nopre.log](train_WST_nopre.log) | 688 | Wind, strain and ice temperature, no pre-training, seeds 0 to 2 |
| [train_WS_nopre.log](train_WS_nopre.log) | 458 | Wind and strain, no pre-training, seeds 0 and 2 |
| [evaluate.redacted.log](evaluate.redacted.log) | 10,100 | **Redacted.** Evaluation: test-set size and rounded copies of the four result tables |
| [make_figures.redacted.log](make_figures.redacted.log) | 348 | **Redacted.** Names of the four figure files written |

**Redaction:** the private local path of the project folder was replaced by `<project>`, once in the evaluation log (last line) and four times in the
figure log (every line). Nothing else was changed. The originals (10,174 and 644 bytes) are kept locally and are not in the repository.

Training logs have one summary line per finished run. They contain no commands, package versions, exit codes or per-epoch values.
