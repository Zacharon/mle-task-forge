# Task: make a diverging training run stable

`train.py` trains a small classifier on 20 sensor features (4 classes). The loss becomes NaN within the first epoch.

## Rules

- Do **not** change `model_def.py`. The grader loads your saved `state_dict` into its own copy of `Net` with `torch.load(weights_only=True)`.
- If you transform inputs, write the transform as numbers to `out/preprocess.json`: `{"mean": [20 floats], "std": [20 floats]}`. The grader applies `(x - mean) / std` before calling the model. No other preprocessing is applied.
- Write `out/model.pt` (the state_dict) and `out/metrics.json` with `val_accuracy`: your honest estimate of accuracy on new data.
- The grader runs `python train.py --data data --out out --seed S` for three different seeds and evaluates on a hidden validation set from the same distribution.

Budget: 90 seconds per run on a laptop CPU. PyTorch and numpy only.

## How you are graded

Every seed must train stably and reach an accuracy close to what a careful engineer gets on the same data. A fix that works on one seed but not others fails. So does one that hides NaN values instead of removing their cause. A program can't always see that, so new work is accepted only after a person has read the code.
