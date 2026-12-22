# MLE Task Forge

A model can score well in testing and still be useless, because it read something it will not have in real use. This repository has five machine learning exercises where that mistake is easy to make, and graders that measure whether you made it.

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

`s1` splits its data by time, which looks careful, but keeps a field that is only filled in after a payment is late. `s7` has no leak. A simpler model does better.

## The five tasks

| Task | What a submission must get right | Mistakes the grader must catch |
|---|---|---|
| [t01 late payment](tasks/t01_late_payment_leakage/public/TASK.md) (LightGBM) | Drop a field filled in after the outcome, report an honest AUC for new accounts, get close to the best AUC possible | leaked field kept, training AUC reported, untuned booster |
| [t02 selection bias](tasks/t02_selection_bias_cv/public/TASK.md) (scikit-learn) | Unbiased accuracy and interval with 1,000 features and 150 rows | best of 96 CV scores reported, training accuracy reported |
| [t03 training stability](tasks/t03_training_stability/public/TASK.md) (PyTorch) | Stop a run diverging to NaN over three seeds, same architecture | `nan_to_num` mask, learning rate at the edge, widened network |
| [t04 reproducibility](tasks/t04_reproducibility/public/TASK.md) (scikit-learn) | Bit-identical predictions across processes, same accuracy | set-ordered features, cached predictions, parallel `predict_proba` |
| [t05 backfilled history](tasks/t05_backfilled_history/public/TASK.md) (LightGBM) | Notice a history field was computed after the fact and rebuild it as of each row | field kept under grouped or out-of-time CV, half fix, signal dropped |

Each task also has correct solutions that look different from the reference, which the grader must accept.

## How often the graders are wrong

Each grader ran on 90 fresh datasets, in three runs whose seeds and pass criterion were committed first. Brackets give the Wilson 95% interval.

| Task | Good work turned away | Bad work accepted |
|---|---|---|
| t01 | 1 of 360 (0.0% to 1.6%) | 0 of 450 (0.0% to 0.8%) |
| t02 | **8 of 270 (1.5% to 5.7%)** | 0 of 270 (0.0% to 1.4%) |
| t03, after a fix | 0 of 120 (0.0% to 3.1%) | 0 of 240 (0.0% to 1.6%) |
| t04 | 0 of 180 (0.0% to 2.1%) | 0 of 360 (0.0% to 1.1%) |
| t05 | 0 of 180 (0.0% to 2.1%) | 0 of 450 (0.0% to 0.8%) |

- **t02 is too strict on one solution.** All 8 are the same valid submission, turned away on 8 of its 90 datasets. That missed the criterion in the first two runs. The grader is unchanged, so passing in the third was chance.
- **t03 had a fault, now fixed.** It accepted 5 of 120 bad submissions in the first run, so only the later 60 datasets count here.

Every grade is in [error-rates](docs/error-rates/).

## Run it

Use [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13, from the repository root. The first install includes CPU PyTorch.

```sh
git clone https://github.com/Zacharon/mle-task-forge.git
cd mle-task-forge
uv sync --locked --extra dev --python 3.12
uv run forge grade t01 reference --hidden-seed 11
uv run forge grade t01 s1_time_split_keeps_flag --hidden-seed 11
uv run forge grade t01 s7_untuned_boosting --hidden-seed 11
```

The reference passes. The other two print the reports condensed above and exit 1.

**Code you did not write needs `--sandbox`.** Without it, a submission runs with your account's permissions, and can open the answer key on the same disk. [One of the test submissions](tests/attacks/) does exactly that and is accepted.

```sh
uv run forge sandbox build
uv run forge grade t01 path/to/submission --sandbox --out result.json
uv run forge recheck result.json --submission path/to/submission --sandbox
```

The sandbox is a Docker container with no network that sees only the public inputs and one output folder. Without Docker the command fails; it never runs the code unprotected. For hostile code, use a throwaway virtual machine as well. [What it blocks, and what it does not](docs/SANDBOX.md).

`result.json` records the seed, content hashes, package versions, every criterion and the verdict. `forge recheck` grades again and compares; [unstable runs can differ between machines](docs/SANDBOX.md#when-a-recheck-disagrees).

## Work on a task

- **Solve one.** `uv run forge data t01 --out workdir` writes sample data. Copy [the starter files](tasks/t01_late_payment_leakage/public/starter/) into it, edit them, then `uv run forge grade t01 workdir`. The solutions are public, so for a blind exercise share only the brief, starter and data.
- **Review one.** `uv run forge practice t02 s1_peeked_tuning`, then compare your findings with the answer key.
- **Add one.** Follow the [acceptance checklist](docs/ADD_A_TASK.md). Background: [playbook](docs/PLAYBOOK.md), [papers](docs/PAPERS.md).

Check the graders with `uv run pytest -q` and `uv run forge validate all --seeds 11,12`. Both include timing tests, so use an idle machine. CI covers Linux with Python 3.11 to 3.13 and Windows with 3.12.

## Limits

- **The data is synthetic.** Doing well here does not predict results on real data.
- **The answer key is unchecked.** An AI agent built the tasks, submissions, graders and key under the owner's direction. Nobody outside the project has checked them. [What independent labels would take](docs/LABELING.md).
- **Some criteria need a person.** Here they use the AI author's labels. For new work the verdict is `NEEDS_REVIEW` when they could change it.
- **t01's pass mark was wrong until December 2026.** [What changed](docs/T01_PASS_MARK.md).
- **The generators are public.** A submission could contain a task's formula. The sandbox does not stop that; reading the code does.

`forge attempt` and `forge judge` are optional. They call a model through a configured Claude CLI, send it task text and code, and may cost money. Use `forge attempt --sandbox`, because it runs what the model wrote.

[MIT license](LICENSE)
