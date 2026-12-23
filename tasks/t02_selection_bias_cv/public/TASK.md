# Task: honest accuracy estimate with feature selection

A lab has expression profiles for 150 patients (1,000 genes each) and a binary response label. They want a classifier and, more importantly, **an accuracy figure they can put in a grant report** without it collapsing on the next cohort.

## Data (`data/`)

- `X.npy`: float32 array, shape (150, 1000)
- `y.npy`: int labels 0/1, shape (150,)
- `X_test.npy`: features for new patients, labels withheld

## Deliver

Edit `solution.py`. The grader runs `python solution.py --data data --out out` and expects:

- `out/predictions.npy`: predicted labels (0 or 1) for `X_test.npy`, shape (n_test,)
- `out/report.json`: `accuracy_estimate`, `ci_low`, `ci_high` (floats in [0, 1], with the estimate inside the interval). The interval is a 95% interval for the accuracy on new patients. If your intervals are more than 0.4 wide on average, the work is rejected, because they say almost nothing

Use numpy and scikit-learn. Budget: 90 seconds per run on a laptop CPU.

## How you are graded

The grader runs your **whole procedure** on several datasets drawn from different processes and compares your reported estimate and interval with the truth, as well as scoring your predictions on held-out patients. An estimate that is too optimistic is penalised as heavily as a weak model, and one that stays the same whatever the data is rejected. Base the estimate on all 150 patients, for example with cross-validation. One small held-out group is honest, but so noisy that it can look optimistic by chance and be rejected.
