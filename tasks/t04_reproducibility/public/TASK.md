# Task: make the pipeline reproducible

An auditor reran the plant's pass/fail model on the same input file and got different predictions. Make `solution.py` produce **bit-identical** predictions on every run with the same installed packages, without hurting accuracy.

## Data (`data/`)

- `train.csv`: `id`, 12 sensor columns, `label`
- `score.csv`: `id` and the same 12 sensor columns

## Deliver

`python solution.py --data data --out out` must write `out/predictions.csv` (`id,probability`, one row per scoring id) and `out/report.json` with `validation_auc`.

Budget: 90 seconds per run. pandas, numpy, scikit-learn.

## How you are graded

The grader runs your script several times in fresh processes and separate folders with different environment settings, and compares the outputs exactly. It also scores the predictions against real outcomes and reruns on other data. A pipeline that is reproducible but no longer learns from its input fails.
