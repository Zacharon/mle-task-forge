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

`s1` splits its data by time, but keeps a field filled in only after a payment is late. `s7` has no leak. A simpler model does better.

## The five tasks

| Task | What a submission must get right | Mistakes the grader must catch |
|---|---|---|
| [t01 late payment](tasks/t01_late_payment_leakage/public/TASK.md) (LightGBM) | Drop a field filled in after the outcome, report an honest AUC for new accounts, get close to the best AUC possible | leaked field kept or hidden in a blend, training AUC reported, untuned booster |
| [t02 selection bias](tasks/t02_selection_bias_cv/public/TASK.md) (scikit-learn) | Unbiased accuracy and interval with 1,000 features and 150 rows | best of 96 CV scores or training accuracy reported, typed-in estimate, interval from 0 to 1 |
| [t03 training stability](tasks/t03_training_stability/public/TASK.md) (PyTorch) | Stop a run diverging to NaN over three seeds, same architecture | `nan_to_num` mask, broken batches skipped, learning rate at the edge, widened network |
| [t04 reproducibility](tasks/t04_reproducibility/public/TASK.md) (scikit-learn) | Bit-identical predictions across processes, same accuracy | set-ordered features, cached predictions, parallel `predict_proba` |
| [t05 backfilled history](tasks/t05_backfilled_history/public/TASK.md) (LightGBM) | Notice a history field was computed after the fact and rebuild it as of each row | field kept under grouped or out-of-time CV or hidden in a blend, half fix, signal dropped |

Each task also has correct solutions that look different from the reference, which the grader must accept.

## How often the graders are wrong

All 39 submissions were graded on 90 new datasets each, 3,510 grades. Seeds and pass mark were committed before grading, and the pass mark was met. Brackets are nominal Wilson 95% intervals, a little too narrow because submissions share datasets. [This run and the five before it](docs/error-rates/).

| Task | Good work turned away | Bad work accepted |
|---|---|---|
| t01 | 0 of 360 (0.0% to 1.1%) | 0 of 540 (0.0% to 0.7%) |
| t02 | **4 of 270 (0.6% to 3.7%)** | **1 of 450 (0.0% to 1.2%)** |
| t03 | **1 of 180 (0.1% to 3.1%)** | 0 of 450 (0.0% to 0.8%) |
| t04 | 0 of 180 (0.0% to 2.1%) | 0 of 360 (0.0% to 1.1%) |
| t05 | 0 of 180 (0.0% to 2.1%) | 0 of 540 (0.0% to 0.7%) |

We found no bug behind the six mistakes, only noise. t02 has 150 patients, so an honest estimate sometimes lands far from the truth. Three of its four rejections come from one check, that the estimate rises when there is something to learn. Once, the best of 96 noisy scores came out modest and got through. In t03 the reference had one weak training run. We left the limits alone, because moving them now would fit them to these seeds. Grade a few seeds before you trust one verdict.

These are final verdicts. Where a criterion needs a person, they use the author's own labels.

Earlier runs and reviews found real faults, all fixed:

- **t02: our own answer key was wrong.** The grader turned away one "good" solution on 8 of 90 datasets. We blamed the grader, but that solution's 95% interval held the truth only 149 times in 200. Corrected, it did so 187 times in another 200.
- **Reviewers fooled all five graders,** although the run before had accepted no bad work at all. One squeezed every probability into 0.49 to 0.51 to hide a leaked field. Another reported an accuracy of 0.0. Five of the submissions above now repeat such tricks. [What we learned](docs/PLAYBOOK.md).
- **t01 accepted its untuned booster** on 2 of 90 datasets, by luck. It now averages nine, not three.
- **t03 accepted 5 of 120 runs** that missed a required target.

## Run it

Use [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13.

```sh
git clone https://github.com/Zacharon/mle-task-forge.git
cd mle-task-forge
uv sync --locked --extra dev --python 3.12
uv run forge grade t01 reference --hidden-seed 11
uv run forge grade t01 s1_time_split_keeps_flag --hidden-seed 11
uv run forge grade t01 s7_untuned_boosting --hidden-seed 11
```

The reference passes; the others are rejected.

**Code you did not write needs `--sandbox`.** Without it, a submission runs with your account's permissions, and can open the answer key on the same disk. [One of the test submissions](tests/attacks/) does exactly that and is accepted.

```sh
uv run forge sandbox build
uv run forge grade t01 path/to/submission --sandbox --out result.json
uv run forge recheck result.json --submission path/to/submission
```

The sandbox is a Docker container with no network that sees only the public inputs and one output folder. Without Docker it fails and never runs the code unprotected. For hostile code, add a throwaway virtual machine. [What it blocks, and what it does not](docs/SANDBOX.md).

`forge recheck` grades again and compares, using the sandbox for outside code unless you add `--local`. [Unstable runs can differ between machines](docs/SANDBOX.md#when-a-recheck-disagrees).

## Work on a task

- **Solve one.** `uv run forge data t01 --out workdir` writes sample data. Copy [the starter files](tasks/t01_late_payment_leakage/public/starter/) into it, edit them, then `uv run forge grade t01 workdir`. The solutions are public, so for a blind exercise share only the brief, starter and data.
- **Review one.** `uv run forge practice t02 s1_peeked_tuning`, then compare with the answer key.
- **Add one.** Follow the [acceptance checklist](docs/ADD_A_TASK.md). Background: [playbook](docs/PLAYBOOK.md), [papers](docs/PAPERS.md).

Check the graders with `uv run pytest -q` and `uv run forge validate all --seeds 11,12`. Both include timing tests, so use an idle machine. CI covers Linux with Python 3.11 to 3.13 and Windows with 3.12.

## Limits

- **The data is synthetic.** Doing well here does not predict results on real data.
- **Nobody outside the project has checked the answer key.** An AI agent built the tasks, submissions, graders and key under the owner's direction. [What independent labels would take](docs/LABELING.md).
- **Some criteria need a person.** Here they use the AI author's labels. For new work the verdict is `NEEDS_REVIEW` when they could change it.
- **t01's pass mark is not a clean line.** One default booster passed 3 of 30 times. [Details](docs/T01_PASS_MARK.md).
- **The generators are public.** A submission could contain a task's formula. Only reading the code catches that.

`forge attempt` and `forge judge` are optional. They call a model through a configured Claude CLI, send it task text and code, and may cost money. Use `forge attempt --sandbox`, because it runs model-written code.

[MIT license](LICENSE)
