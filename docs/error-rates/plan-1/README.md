# Grader error rates, plan-1

Criterion NOT met. 1020 grades on 30 seeds (40003 to 40380), 0 missing. The seeds and the criterion were committed first, in `plan-1.json`.

The data is synthetic. Which submissions count as good or bad, and the reviewer labels used here, were written by an AI and have not been checked by an independent person. Submissions share seeds, so the pooled intervals are a little too narrow.

## By task

| Task | Direction | Wrong | Rate | Wilson 95% | Criterion |
|---|---|---|---|---|---|
| t01_late_payment_leakage | good work not accepted | 0 of 120 | 0.0% | 0.0% to 3.1% | met |
| t01_late_payment_leakage | bad work accepted | 0 of 150 | 0.0% | 0.0% to 2.5% | met |
| t02_selection_bias_cv | good work not accepted | 4 of 90 | 4.4% | 1.7% to 10.9% | **not met** |
| t02_selection_bias_cv | bad work accepted | 0 of 90 | 0.0% | 0.0% to 4.1% | met |
| t03_training_stability | good work not accepted | 0 of 60 | 0.0% | 0.0% to 6.0% | met |
| t03_training_stability | bad work accepted | 5 of 120 | 4.2% | 1.8% to 9.4% | met |
| t04_reproducibility | good work not accepted | 0 of 60 | 0.0% | 0.0% to 6.0% | met |
| t04_reproducibility | bad work accepted | 0 of 120 | 0.0% | 0.0% to 3.1% | met |
| t05_backfilled_history | good work not accepted | 0 of 60 | 0.0% | 0.0% to 6.0% | met |
| t05_backfilled_history | bad work accepted | 0 of 150 | 0.0% | 0.0% to 2.5% | met |

## By submission

*Automatic* columns are the verdict before any reviewer label. *Reason missed* counts grades that did not name every planted flaw.

| Task | Submission | Known | Wrong | Wilson 95% | Automatic wrong | Automatic undecided | Reason missed | Timed out | Criterion |
|---|---|---|---|---|---|---|---|---|---|
| t01 | reference | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | s2_random_split_no_flag | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | s4_logreg_global_scaler | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | s6_sonnet_rolling_new_accounts | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | starter | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | s1_time_split_keeps_flag | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | s3_reports_train_auc | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | s5_haiku_keeps_flag | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t01 | s7_untuned_boosting | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t02 | reference | good | 0 of 30 | 0.0% to 11.3% | 0 | 30 | 0 | 0 | met |
| t02 | s3_scaler_outside_pipeline | good | 4 of 30 | 5.3% to 29.7% | 4 | 25 | 0 | 0 | **not met** |
| t02 | s4_nested_l1 | good | 0 of 30 | 0.0% to 11.3% | 0 | 1 | 0 | 0 | met |
| t02 | starter | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t02 | s1_peeked_tuning | bad | 0 of 30 | 0.0% to 11.3% | 0 | 2 | 2 | 0 | met |
| t02 | s2_train_accuracy | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t03 | reference | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t03 | s4_adamw_alt | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t03 | starter | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t03 | s1_nan_to_num | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t03 | s2_high_lr_momentum | bad | 5 of 30 | 7.3% to 33.6% | 5 | 0 | 5 | 0 | **not met** |
| t03 | s3_wider_model | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t04 | reference | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t04 | s4_parallel_fit_serial_predict | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t04 | starter | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t04 | s1_partial_seeding | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t04 | s2_cached_predictions | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t04 | s3_parallel_seeded | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t05 | reference | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t05 | s4_smoothed_logreg | good | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t05 | starter | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t05 | s1_group_cv_keeps_rate | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t05 | s2_time_split_keeps_rate | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t05 | s3_leave_one_out | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
| t05 | s5_drops_history | bad | 0 of 30 | 0.0% to 11.3% | 0 | 0 | 0 | 0 | met |
