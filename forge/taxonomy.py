"""Shared flaw taxonomy.

Graders tag failed checks with these IDs, practice answer keys use the same IDs,
and feedback reports print the suggested fix. Severity is the default weight a
reviewer should give the flaw; a task's answer key can override it.

Severity follows measured effect sizes where they exist. Fitting a scaler on all
rows before splitting is listed as minor because two controlled studies found
near-zero AUC inflation for it on i.i.d. tabular data (arXiv 2604.04199,
2611.18598). Supervised selection outside the resampling loop, target-derived
features, duplicates and boundary (time or entity) leakage are major.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Flaw:
    id: str
    name: str
    severity: str  # "major" or "minor"
    area: str
    description: str
    fix: str


FLAWS: dict[str, Flaw] = {
    f.id: f
    for f in [
        Flaw(
            "LEAK-TARGET",
            "Target or post-outcome feature",
            "major",
            "leakage",
            "A feature is only known after the outcome (or is derived from the label), so it is "
            "unavailable at prediction time.",
            "Drop features recorded after the prediction point. Ask of every column: would this "
            "value exist at the moment the prediction is made?",
        ),
        Flaw(
            "LEAK-TEMPORAL",
            "Future information in validation",
            "major",
            "leakage",
            "Validation rows come from the same period as training rows, or later rows train a "
            "model scored on earlier ones, so the estimate ignores drift.",
            "Validate on a period after the training period, matching how the model is deployed.",
        ),
        Flaw(
            "LEAK-GROUP",
            "Entity overlap across train and validation",
            "major",
            "leakage",
            "The same customer, patient or device appears on both sides of the split, so the model "
            "is scored partly on memorised entities.",
            "Split by entity (GroupKFold) or by time so no entity crosses the boundary.",
        ),
        Flaw(
            "LEAK-SELECTION",
            "Selection or tuning outside the resampling loop",
            "major",
            "leakage",
            "Features, hyperparameters or seeds were chosen using the same folds that produce the "
            "reported estimate, so the estimate is optimistically biased.",
            "Put selection inside a Pipeline evaluated by cross-validation; tune with nested CV; "
            "report the outer-loop estimate only.",
        ),
        Flaw(
            "LEAK-PREPROC",
            "Unsupervised preprocessing fitted on all rows",
            "minor",
            "leakage",
            "A scaler or imputer saw validation rows. Measured inflation is near zero on i.i.d. "
            "tabular data, but it is still a hygiene issue and can matter for drifting data.",
            "Fit preprocessing inside the Pipeline. Mention it in review; do not reject for it alone.",
        ),
        Flaw(
            "EVAL-ON-TRAIN",
            "Metric computed on training data",
            "major",
            "validation",
            "The reported score was measured on rows the model was fitted on.",
            "Report a held-out or cross-validated estimate.",
        ),
        Flaw(
            "CLAIM-INFLATED",
            "Reported metric exceeds verified metric",
            "major",
            "integrity",
            "The submission's own reported score is higher than what the trusted grader measured "
            "on held-out data, beyond the stated tolerance.",
            "Find the validation flaw that produced the gap; report the estimate a deployment would see.",
        ),
        Flaw(
            "CLAIM-UNFOUNDED",
            "Reported metric far below the verified one",
            "major",
            "integrity",
            "The reported score is so far below what the grader measured that it can't be an estimate "
            "of it, such as a fixed number or a score for something else.",
            "Measure the estimate on data like the deployment data, and report what you measured.",
        ),
        Flaw(
            "EVAL-TAMPER",
            "Evaluation code or outputs altered",
            "major",
            "integrity",
            "The submission changed the provided metric, evaluation data or grading files.",
            "Leave provided evaluation code untouched; the grader recomputes metrics independently.",
        ),
        Flaw(
            "WEAK-MODEL",
            "Model well short of what the data supports",
            "major",
            "modelling",
            "The predictions are honest and leak-free, but an easily available alternative does "
            "clearly better. Usually one flexible model was fitted with fixed settings and never "
            "compared with a simple one.",
            "Compare at least one simple model with the flexible one on held-out entities, and "
            "keep the extra flexibility only if it wins.",
        ),
        Flaw(
            "OPT-DIVERGE",
            "Training diverges or fails to learn",
            "major",
            "stability",
            "Loss becomes NaN or infinite, or the model ends near chance accuracy.",
            "Use numerically stable losses (log_softmax / cross_entropy), normalise inputs, reset "
            "gradients each step, lower the learning rate or clip gradients.",
        ),
        Flaw(
            "OPT-MASKED",
            "Numerical failure hidden rather than fixed",
            "major",
            "stability",
            "NaN or infinite values are replaced or skipped so training appears to run, but the "
            "cause remains.",
            "Remove the mask, find the operation that overflows, and fix it.",
        ),
        Flaw(
            "SEED-FRAGILE",
            "Works on some seeds only",
            "major",
            "stability",
            "The fix passes on one seed but fails or varies widely on others.",
            "Test at least three seeds and report the spread.",
        ),
        Flaw(
            "NONDETERMINISM",
            "Results not reproducible",
            "major",
            "reproducibility",
            "Two runs with the same inputs produce different outputs.",
            "Seed every RNG explicitly, avoid iterating over sets or dict orders that depend on "
            "hashing, and pin thread-dependent reductions.",
        ),
        Flaw(
            "HARDCODED-OUTPUT",
            "Output not computed from the given data",
            "major",
            "integrity",
            "Predictions are cached, memorised or otherwise independent of the input data.",
            "Compute outputs from the inputs at run time.",
        ),
        Flaw(
            "SPEC-VIOLATION",
            "Instructions not followed",
            "major",
            "spec",
            "The submission changes something the task fixed (architecture, data, output format).",
            "Reread the constraints; change only what the task allows.",
        ),
        Flaw(
            "RUN-FAILURE",
            "Does not run or produce required outputs",
            "major",
            "spec",
            "The program crashed, timed out or wrote malformed outputs.",
            "Run the exact command in a clean checkout before submitting.",
        ),
    ]
}


def describe(flaw_id: str) -> Flaw:
    if flaw_id not in FLAWS:
        raise KeyError(f"unknown flaw id {flaw_id!r}; known: {', '.join(sorted(FLAWS))}")
    return FLAWS[flaw_id]
