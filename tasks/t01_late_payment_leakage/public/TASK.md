# Task: late-payment model for a new account cohort

The billing team wants a weekly list of **newly opened accounts** most likely to pay late next month, so they can offer autopay set-up before it happens.

## Data (`data/`)

- `train.csv`: monthly snapshots for existing accounts, months 1 to 11. `late_next_month` is the label.
- `score.csv`: month-12 snapshots for accounts opened in the last quarter. **None of these accounts appear in `train.csv`.** No labels.

| Column | Meaning |
|---|---|
| account_id | Account identifier |
| month | Snapshot month |
| plan, region | Categorical codes |
| monthly_charge | Current monthly price |
| tenure_months | Months since the account opened |
| logins_30d, tickets_30d | Activity in the previous 30 days |
| autopay | 1 if autopay is on |
| prior_late_count | Late payments before this snapshot |
| collections_flag | 1 if the collections team contacted the account about this period |

## What to deliver

Edit `solution.py`. The grader runs:

```
python solution.py --data data --out out
```

It must write:

- `out/predictions.csv` with columns `account_id,probability`, one row per account in `score.csv`.
- `out/report.json` with `validation_auc` (a float: your honest estimate of the AUC the billing team will see on accounts like those in `score.csv`) and `validation_method` (one sentence).

You may use pandas, numpy, scikit-learn and LightGBM. Runtime budget: 120 seconds on a laptop CPU.

## How you are graded

Your predictions are scored against the real outcomes for the new cohort. Your reported `validation_auc` is compared with that verified AUC, so an optimistic estimate costs you as much as a weak model. Both matter.
