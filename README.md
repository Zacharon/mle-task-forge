# MLE Task Forge

Test whether machine learning code earns its score. In the first exercise, a model can predict late payments unusually well by reading a field that only exists after a payment is late. The grader checks for that shortcut even when the reported score looks good.

The five exercises use synthetic data. Each includes a starter, a reference solution, a grader and examples of both mistakes and valid alternatives. You can grade a solution, practice reviewing one or check whether the graders catch the planted mistakes.

## Try the first exercise

Use [uv](https://docs.astral.sh/uv/) and Python 3.11 through 3.13. Run these commands from the repository root. The exercises live in the checkout. The initial installation includes CPU PyTorch.

```sh
git clone https://github.com/Zacharon/mle-task-forge.git
cd mle-task-forge
uv sync --locked --extra dev --python 3.12
uv run forge list
uv run forge grade t01 reference --hidden-seed 11
uv run forge grade t01 s1_time_split_keeps_flag --hidden-seed 11
```

The reference should pass. The last command should return a nonzero status because a time split still lets the model see the future through one of its inputs. Read [the brief](tasks/t01_late_payment_leakage/public/TASK.md) to see which information is available at prediction time.

**Only run submissions you trust.** Grading executes Python code with your account's permissions. A fresh working directory separates files but cannot contain untrusted code. The `hidden` directories and solutions are public here. Give a learner just the brief, starter and generated data if you want a blind exercise.

## Exercises

| Task | What a submission must get right | Flawed controls the grader must catch | Valid alternatives it must accept |
|---|---|---|---|
| [t01 late payment](tasks/t01_late_payment_leakage/public/TASK.md) (LightGBM, pandas) | Drop a post-outcome field; report an honest AUC for a new cohort | time split that keeps the leak; training-set AUC reported as validation; a real Haiku 5.5 attempt that keeps the leak | random split without the leak; logistic regression with a globally fitted scaler; a real Sonnet 5.5 attempt with a noisy honest estimate |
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

Validation uses the AI author's recorded labels where supplied for judgment criteria. These labels have no independent human validation. The full check trains models repeatedly and includes a timing test. Run it on an idle machine. Inspect `reports/VALIDATION.md` for each check, then open `site/index.html` for the generated review page. The site includes answers. Keep generated reports and local attempts private.

See the [task design playbook](docs/PLAYBOOK.md) and [research notes](docs/PAPERS.md). The examples illustrate specific errors. They do not establish a model ranking or predict performance on real data.

## Optional model runs

The commands above work without a model account. The separate `attempt` and `judge` commands use a configured Claude CLI, can send task text and code to a provider and may incur charges. Review their help and local settings first. The attempt workflow can execute generated code during grading. Use a disposable isolated environment for that workflow.

An AI agent built this project under the owner's direction. The two model-generated controls in the first exercise retain their attribution. Raw model sessions and private run records are excluded.

[MIT license](LICENSE)
