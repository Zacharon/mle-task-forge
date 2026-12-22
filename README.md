# MLE Task Forge

A model can score well in testing and still be useless, because it read something it will not have in real use. This repository has five machine learning exercises where that kind of mistake is easy to make, and graders that measure whether you made it.

Two submissions for the first exercise, predicting late payments on new accounts (condensed from `forge grade`):

```text
REJECT  s1  keeps a leaked field
  claims AUC      0.986
  really scores   0.780
  best possible   0.847

REJECT  s7  no leak, untuned booster
  claims AUC honestly
  really scores   0.828
  best possible   0.847
```

`s1` splits its data by time, which looks careful, but keeps a field that is only filled in after a payment is late. `s7` has no leak. It fails because it never compared its model with a simpler one that does better.

**What was wrong until December 2026.** The first exercise used that same untuned booster as its reference solution. Ordinary work set the pass mark, and plain logistic regression beat the reference in 88 of 90 generated datasets. The pass mark now comes from the best score the data allows, which the generator can compute exactly. The new reference compares three models and keeps the winner.

**What this does not show.** The data is synthetic. An AI agent wrote the submissions, the graders and the answer key, and nobody outside the project has checked the key. [Independent labels](docs/LABELING.md) sets out the study that would. The new pass mark is not perfect either: on 30 fresh seeds the old booster still got through twice ([full table](#where-the-t01-pass-mark-comes-from)). The other four graders were not changed in this pass.

You can grade a solution, practice reviewing one, or check whether the graders catch the planted mistakes.

## Try the first exercise

Use [uv](https://docs.astral.sh/uv/) and Python 3.11 through 3.13. Run these commands from the repository root. The exercises live in the checkout. The initial installation includes CPU PyTorch.

```sh
git clone https://github.com/Zacharon/mle-task-forge.git
cd mle-task-forge
uv sync --locked --extra dev --python 3.12
uv run forge list
uv run forge grade t01 reference --hidden-seed 11
uv run forge grade t01 s1_time_split_keeps_flag --hidden-seed 11
uv run forge grade t01 s7_untuned_boosting --hidden-seed 11
```

The reference should pass. The last two print the full reports behind the results above and return a nonzero status. Read [the brief](tasks/t01_late_payment_leakage/public/TASK.md) to see which information is available at prediction time.

**Only run submissions you trust.** Grading executes Python code with your account's permissions. A fresh working directory separates files but cannot contain untrusted code. The `hidden` directories and solutions are public here. Give a learner just the brief, starter and generated data if you want a blind exercise.

## Exercises

| Task | What a submission must get right | Flawed controls the grader must catch | Valid alternatives it must accept |
|---|---|---|---|
| [t01 late payment](tasks/t01_late_payment_leakage/public/TASK.md) (LightGBM, pandas) | Drop a post-outcome field; report an honest AUC for a new cohort; get close to the best AUC the data allows | time split that keeps the leak; training-set AUC reported as validation; an untuned booster that a simple model beats; a real Haiku 5.5 attempt that keeps the leak | random split without the leak; logistic regression with a globally fitted scaler; a real Sonnet 5.5 attempt with a noisy honest estimate |
| [t02 selection bias](tasks/t02_selection_bias_cv/public/TASK.md) (scikit-learn) | Unbiased accuracy and interval with 1,000 features and 150 rows | best-of-96 CV scores reported; training accuracy reported | scaler outside the Pipeline; nested-CV L1 logistic regression |
| [t03 training stability](tasks/t03_training_stability/public/TASK.md) (PyTorch) | Fix a NaN-diverging run without changing the architecture, stable over three seeds | `nan_to_num` mask; learning rate at the edge of stability; widened network | AdamW with a cosine schedule |
| [t04 reproducibility](tasks/t04_reproducibility/public/TASK.md) (scikit-learn) | Bit-identical predictions across processes without losing accuracy | set-ordered features; cached predictions; parallel `predict_proba` | parallel fit with serial prediction |
| [t05 backfilled history](tasks/t05_backfilled_history/public/TASK.md) (LightGBM, pandas) | Notice that a history field was computed after the fact, and rebuild it as of each row | patient-grouped CV and out-of-time CV that both keep the field; a leave-one-out half fix; dropping the signal | smoothed running rate in a logistic regression |

## Work on your own solution

Run `uv run forge data t01 --out workdir` to generate sample data. Copy [the starter files](tasks/t01_late_payment_leakage/public/starter/) directly into `workdir`, edit your copy and run `uv run forge grade t01 workdir`. The grader generates fresh inputs. Use `--hidden-seed` to repeat a run.

For a review exercise, run `uv run forge practice t02 s1_peeked_tuning`. Compare your findings with the answer key. Use `uv run forge flaws` to look up the tags. Add `--json` to a grading command to inspect the verdict and score bounds. Criteria that still need a judgment keep the score uncertain.

## Check the graders

```sh
uv run pytest -q
uv run forge validate all --seeds 11,12
uv run forge site
```

The full check trains models repeatedly and includes a timing test. Run it on an idle machine. Inspect `reports/VALIDATION.md` for each check, then open `site/index.html` for the generated review page. The site includes answers. Keep generated reports and local attempts private.

Criteria that need judgment use the AI author's recorded labels. No independent person has validated them. [What independent labels would take](docs/LABELING.md) gives the counts, the method and the cost in hours.

### Where the t01 pass mark comes from

```sh
uv run python scripts/t01_headroom.py --first-seed 501
```

A solution passes when its average AUC over three generated datasets is at most 0.0135 below the best possible. I picked that limit on hidden seeds 101 to 130, where it separated careful designs from the old booster with none on the wrong side. The command above repeats the test on 30 seeds that played no part in the choice, in about 3 minutes:

| Design, none of them using the leaked field | Average shortfall | Range over 30 seeds | Passes |
|---|---|---|---|
| Logistic regression plus a late-payment rate | 0.0013 | 0.0010 to 0.0015 | 30 of 30 |
| Logistic regression, columns as given | 0.0045 | 0.0039 to 0.0054 | 30 of 30 |
| LightGBM, small regularised trees | 0.0055 | 0.0037 to 0.0072 | 30 of 30 |
| Random forest, at least 50 rows per leaf | 0.0080 | 0.0057 to 0.0095 | 30 of 30 |
| LightGBM, early stopping on held-out accounts | 0.0084 | 0.0065 to 0.0108 | 30 of 30 |
| HistGradientBoosting, library defaults | 0.0150 | 0.0112 to 0.0196 | **8 of 30** |
| The old reference, now control `s7` | 0.0185 | 0.0129 to 0.0260 | **2 of 30** |
| LightGBM, library defaults | 0.0219 | 0.0168 to 0.0282 | 0 of 30 |
| Random forest, library defaults | 0.0388 | 0.0337 to 0.0432 | 0 of 30 |

So the line is good but not clean. No careful design was turned away, but a default booster sometimes gets through. I left the limit alone after seeing this, because moving it would fit it to these seeds too. One pass near the limit is weak evidence, so grade a few hidden seeds.

Logistic regression does well here because the generator is close to a logistic model. The exercise rewards comparing models. It does not show that simple models win on real data.

See the [task design playbook](docs/PLAYBOOK.md) and [research notes](docs/PAPERS.md). The examples illustrate specific errors. They do not establish a model ranking or predict performance on real data.

## Optional model runs

The commands above work without a model account. The separate `attempt` and `judge` commands use a configured Claude CLI, can send task text and code to a provider and may incur charges. Review their help and local settings first. The attempt workflow can execute generated code during grading. Use a disposable isolated environment for that workflow.

An AI agent built this project under the owner's direction. The two model-generated controls in the first exercise retain their attribution. Raw model sessions and private run records are excluded.

[MIT license](LICENSE)
