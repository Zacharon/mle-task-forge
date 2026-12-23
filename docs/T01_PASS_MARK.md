# Where the t01 pass mark comes from

```sh
uv run python scripts/t01_headroom.py --first-seed 600001
```

A solution passes when its average AUC over nine generated datasets is at most 0.0135 below the best possible, which the generator can compute exactly. The command above tests that on 30 hidden seeds that played no part in any choice described here:

| Design, none of them using the leaked field | Average shortfall | Range over 30 seeds | Passes |
|---|---|---|---|
| Logistic regression plus a late-payment rate | 0.0012 | 0.0011 to 0.0014 | 30 of 30 |
| Logistic regression, columns as given | 0.0044 | 0.0039 to 0.0050 | 30 of 30 |
| LightGBM, small regularised trees | 0.0055 | 0.0044 to 0.0067 | 30 of 30 |
| Random forest, at least 50 rows per leaf | 0.0079 | 0.0070 to 0.0086 | 30 of 30 |
| LightGBM, early stopping on held-out accounts | 0.0089 | 0.0070 to 0.0105 | 30 of 30 |
| HistGradientBoosting, library defaults | 0.0149 | 0.0118 to 0.0171 | **3 of 30** |
| The old reference, now control `s7` | 0.0184 | 0.0151 to 0.0232 | 0 of 30 |
| LightGBM, library defaults | 0.0216 | 0.0172 to 0.0258 | 0 of 30 |
| Random forest, library defaults | 0.0384 | 0.0348 to 0.0433 | 0 of 30 |

So the line is good but not clean. No careful design was turned away, but one default booster sometimes gets through. One pass near the limit is weak evidence, so grade a few hidden seeds.

Logistic regression does well here because the generator is close to a logistic model. The exercise rewards comparing models. It does not show that simple models win on real data.

## What has changed

**The reference was ordinary work, until December 2026.** The first version used the untuned booster, now `s7`, as its reference solution. Ordinary work set the pass mark, and plain logistic regression beat the reference in 88 of 90 generated datasets. The new reference compares three models and keeps the winner.

**Three datasets were too few.** The limit of 0.0135 was chosen on hidden seeds 101 to 130 with an average of three datasets. On seeds 501 to 530 the old booster still passed 2 of 30 (add `--worlds 3 --first-seed 501` to repeat that), and the fourth error-rate run accepted it on 2 of 90. On 360 other datasets its shortfall averaged 0.0192 with a standard deviation of 0.0056. If shortfalls were normally distributed, an average of three would land under the limit by luck about 3.9% of the time, and an average of nine about 0.1%. (`plan-5.json` says 1.6% and 0.01%. That calculation was not kept and can't be repeated, so use the figures here.) The grader now uses nine. The limit has not moved, because moving it would fit it to the seeds that showed the problem.
