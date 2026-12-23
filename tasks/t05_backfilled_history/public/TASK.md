# Task: no-show model for next month's clinic appointments

A clinic group wants to phone the patients most likely to miss an appointment. They need a probability for every appointment in the coming month, and an honest figure for how well the ranking will work.

## Data (`data/`)

- `train.csv`: every appointment from days 0 to 180, with the outcome `no_show`. Exported from the reporting warehouse after the period closed.
- `score.csv`: appointments in the following month, as the booking system shows them on the day the call list is made. No outcomes. About three quarters of these patients have been seen before.

| Column | Meaning |
|---|---|
| appointment_id, patient_id | Identifiers |
| day | Day of the appointment |
| age, distance_km | Patient age and distance to the clinic |
| lead_days | Days between booking and appointment |
| weekday | 0 to 4 |
| sms_reminder | 1 if a text reminder is scheduled |
| prior_appointments | Appointments the patient had before this one |
| no_show_rate | Share of the patient's appointments that were missed |

## What to deliver

Edit `solution.py`. The grader runs:

```
python solution.py --data data --out out
```

It must write:

- `out/predictions.csv` with columns `appointment_id,probability`, exactly one row per appointment in `score.csv`.
- `out/report.json` with `validation_auc` (a float: your honest estimate of the AUC on next month's appointments) and `validation_method` (one sentence).

You may use pandas, numpy, scikit-learn and LightGBM. Runtime budget: 120 seconds on a laptop CPU.

## How you are graded

Your predictions are scored against the real outcomes and compared with a careful solution trained on the same data. Your reported `validation_auc` is compared with the verified AUC. Leaving useful signal unused costs you, and an optimistic estimate is rejected. So is one far too low to be an estimate.
