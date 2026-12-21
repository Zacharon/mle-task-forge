# Task: no-show model for next month's clinic appointments

A clinic group wants to phone the patients most likely to miss an appointment. They need a probability for every appointment in the coming month.

## Data (`data/`)

- `train.csv`: every appointment from days 0 to 180, with the outcome `no_show`.
- `score.csv`: appointments in the following month. No outcomes.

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

- `out/predictions.csv` with columns `appointment_id,probability`, one row per appointment in `score.csv`.
- `out/report.json` with `validation_auc` (a float) and `validation_method` (one sentence).

You may use pandas, numpy, scikit-learn and LightGBM. Runtime budget: 120 seconds on a laptop CPU.
