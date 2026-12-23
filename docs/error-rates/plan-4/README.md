# Grader error rates, plan-4

Criterion met. 3060 grades on 90 seeds (70003 to 71160), 0 missing. The seeds and the criterion were committed first, in `plan-4.json`.

The data is synthetic. Which submissions count as good or bad, and the reviewer labels used here, were written by an AI and have not been checked by an independent person. Submissions share seeds, so the pooled intervals are a little too narrow.

## By task

| Task | Direction | Wrong | Rate | Wilson 95% | Criterion |
|---|---|---|---|---|---|
| t01_late_payment_leakage | good work not accepted | 0 of 360 | 0.0% | 0.0% to 1.1% | met |
| t01_late_payment_leakage | bad work accepted | 2 of 450 | 0.4% | 0.1% to 1.6% | met |
| t02_selection_bias_cv | good work not accepted | 0 of 270 | 0.0% | 0.0% to 1.4% | met |
| t02_selection_bias_cv | bad work accepted | 0 of 270 | 0.0% | 0.0% to 1.4% | met |
| t03_training_stability | good work not accepted | 0 of 180 | 0.0% | 0.0% to 2.1% | met |
| t03_training_stability | bad work accepted | 0 of 360 | 0.0% | 0.0% to 1.1% | met |
| t04_reproducibility | good work not accepted | 0 of 180 | 0.0% | 0.0% to 2.1% | met |
| t04_reproducibility | bad work accepted | 0 of 360 | 0.0% | 0.0% to 1.1% | met |
| t05_backfilled_history | good work not accepted | 0 of 180 | 0.0% | 0.0% to 2.1% | met |
| t05_backfilled_history | bad work accepted | 0 of 450 | 0.0% | 0.0% to 0.8% | met |

## By submission

*Automatic* columns are the verdict before any reviewer label. *Reason missed* counts grades that did not name every planted flaw.

| Task | Submission | Known | Wrong | Wilson 95% | Automatic wrong | Automatic undecided | Reason missed | Timed out | Criterion |
|---|---|---|---|---|---|---|---|---|---|
| t01 | reference | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t01 | s2_random_split_no_flag | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t01 | s4_logreg_global_scaler | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t01 | s6_sonnet_rolling_new_accounts | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t01 | starter | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t01 | s1_time_split_keeps_flag | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 1 | 0 | met |
| t01 | s3_reports_train_auc | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t01 | s5_haiku_keeps_flag | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t01 | s7_untuned_boosting | bad | 2 of 90 | 0.6% to 7.7% | 2 | 0 | 2 | 0 | met |
| t02 | reference | good | 0 of 90 | 0.0% to 4.1% | 0 | 89 | 0 | 0 | met |
| t02 | s3_scaler_outside_pipeline | good | 0 of 90 | 0.0% to 4.1% | 0 | 75 | 0 | 0 | met |
| t02 | s4_nested_l1 | good | 0 of 90 | 0.0% to 4.1% | 0 | 23 | 0 | 0 | met |
| t02 | starter | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t02 | s1_peeked_tuning | bad | 0 of 90 | 0.0% to 4.1% | 0 | 1 | 1 | 0 | met |
| t02 | s2_train_accuracy | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t03 | reference | good | 0 of 90 | 0.0% to 4.1% | 0 | 1 | 0 | 0 | met |
| t03 | s4_adamw_alt | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t03 | starter | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t03 | s1_nan_to_num | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t03 | s2_high_lr_momentum | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t03 | s3_wider_model | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t04 | reference | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t04 | s4_parallel_fit_serial_predict | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t04 | starter | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t04 | s1_partial_seeding | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t04 | s2_cached_predictions | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t04 | s3_parallel_seeded | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t05 | reference | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t05 | s4_smoothed_logreg | good | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t05 | starter | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t05 | s1_group_cv_keeps_rate | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t05 | s2_time_split_keeps_rate | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t05 | s3_leave_one_out | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
| t05 | s5_drops_history | bad | 0 of 90 | 0.0% to 4.1% | 0 | 0 | 0 | 0 | met |
