# Where the t01 pass mark comes from

```sh
uv run python scripts/t01_headroom.py --first-seed 501
```

A solution passes when its average AUC over three generated datasets is at most 0.0135 below the best possible, which the generator can compute exactly. The limit was chosen on hidden seeds 101 to 130, where it separated careful designs from the old booster with none on the wrong side. The command above repeats the test on 30 seeds that played no part in the choice, in about 3 minutes:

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

So the line is good but not clean. No careful design was turned away, but a default booster sometimes gets through. The limit was left alone after this, because moving it would fit it to these seeds too. One pass near the limit is weak evidence, so grade a few hidden seeds.

Logistic regression does well here because the generator is close to a logistic model. The exercise rewards comparing models. It does not show that simple models win on real data.

**What was wrong until December 2026.** The first version used the untuned booster, now `s7`, as its reference solution. Ordinary work set the pass mark, and plain logistic regression beat the reference in 88 of 90 generated datasets. The new reference compares three models and keeps the winner.
