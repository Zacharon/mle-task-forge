# Playbook: authoring and reviewing ML engineering tasks

This is the working method behind the repository (for a short acceptance checklist see [ADD_A_TASK.md](ADD_A_TASK.md)), written so a person (or an agent) can do the AI-trainer loop well: write a task, prove its grader, review model-written work, and give feedback that names causes. Each step points at the code that does it and the paper it borrows from. Paper details are in [PAPERS.md](PAPERS.md).

## 1. The loop

| Step | Question | In this repo |
|---|---|---|
| Author | Does success on this task require the skill, and only the skill? | `tasks/<id>/public/TASK.md`, `hidden/world.py` |
| Prove the grader | Does the reference pass, the starter fail, every planted flaw get caught and named, and every valid alternative pass? | `forge validate` ([validate.py](../forge/validate.py)) |
| Evaluate | What did the trusted grader measure, as opposed to what the submission claims? | `forge grade` ([core.py](../forge/core.py)) |
| Review | What caused each failure, and how serious is it? | `forge practice` ([practice.py](../forge/practice.py)) |
| Feed back | Can the author act on it without asking a follow-up question? | [feedback.py](../forge/feedback.py) |

## 2. Writing a task

Use this checklist before writing any grader code. Items marked ABC are from the Agentic Benchmark Checklist (arXiv 2507.02825).

1. **State the deployment.** "Predict late payment for *new* accounts" fixes the validation design; "predict late payment" does not. Most leakage arguments are settled by this sentence.
2. **Pin tools and versions** (ABC T.1). scikit-learn 1.10 removed `LogisticRegression(penalty=...)`; a model trained on older code writes it anyway and crashes. Our own s4 submission in t02 hit exactly this during authoring.
3. **Generate data from a seed drawn at grading time.** Then memorised answers fail, and a recorded seed still replays the exact run.
4. **Keep labels out of the workspace** (ABC T.5). The grader holds them in its own process and passes the submission only public files. Grading code never runs inside the submission's process (SplitBench, arXiv 2611.27860). A separate process is not enough for code you do not trust: it can still open the answer files on the same disk. [SANDBOX.md](SANDBOX.md) shows a submission that does exactly that and is accepted, and the container that stops it.
5. **Recompute every metric.** Treat the submission's report as a *claim* and compare it with what you measured (RewardHackingAgents, arXiv 2603.11337). The claim gap is often the single most diagnostic number.
6. **Anchor thresholds in the same world.** Score the submission between a baseline and the best result the data allows. If you wrote the generator, compute that ceiling from it; do not train a model and call it the oracle. t01 did that until December 2026: its oracle was an untuned booster, so ordinary work set its own pass mark and plain logistic regression beat it. A fixed threshold either fails good work on hard seeds or passes weak work on easy ones.
7. **Write the controls with the task:** a reference solution (oracle, ABC T.9), the starter, at least one planted-flaw submission per failure mode you care about, and at least one *different but valid* solution. Benchmarks' Last Exam (arXiv 2611.27622) found that 71.7% of confirmed defects withhold credit from compliant work, so over-strict graders are the common failure, not the rare one.
8. **Budget is part of the spec** (Terminal-Bench 2.1, arXiv 2611.08417). Record it, and require the reference to finish well inside it.

## 3. Proving the grader

`forge validate <task>` runs every control on several hidden seeds and fails if any of these breaks:

- V1 reference accepted on every seed
- V2 starter not accepted
- V3 every flawed submission rejected **and** each expected flaw named
- V4 every valid alternative accepted
- V5 same hidden seed, same grade
- V6 no grader file outside `hidden/`; no label column in public scoring files
- V7 reference uses at most a third of the budget
- V8 reference beats starter on the primary metric on every seed. Pick a metric the task is about: t04 teaches reproducibility but was compared on AUC, where its starter beat the reference by luck in 5 of 20 runs, so the check failed at random. It now compares the largest difference between runs

Treat a V4 failure as evidence about your answer key before you treat it as a grader bug. In t04, a submission predicting with `n_jobs=-1` was first filed as a valid alternative and a "reviewer trap". V4 rejected it. A direct test showed identical fitted trees and prediction differences of about 2e-16 between runs, from threads summing tree outputs in completion order. The key was wrong, and the record of that is kept in the submission's `meta.json`.

It happened again in t02. The grader kept turning away `s3_scaler_outside_pipeline`, a known-good solution, because its interval missed the truth, and we first blamed the grader for being too strict. On 200 fresh pure-noise datasets that 95% interval held the truth 149 times. It treated the folds of one cross-validation as independent. With the spread over 25 folds, corrected for the rows they share, it held the truth 187 times on another 200. `scripts/t02_interval_coverage.py` repeats this. For anything a submission claims, check the claim before you label it good.

The same grader had the opposite fault too. It counted how often an interval held the truth, and never how wide it was, so an interval from 0 to 1 earned full marks. A reviewer found that by trying it. When you reward a property, submit the laziest thing that has it.

Then ask someone else to fool the graders. One afternoon of that found what 9,180 measured grades had not: a leaked field hidden by squeezing every probability into 0.49 to 0.51, estimates of 0.0 that nobody had measured, a NaN among the predictions, a changed model file, and a loop that skipped its broken batches. Error rates cover only the submissions you thought of. Four of those are now known-bad submissions.

**Then measure the false-reject rate.** Two seeds cannot show that a tolerance rejects honest work one time in ten. Run the honest designs you can think of over 30 or more worlds, look at the spread, and set the limit between that spread and the smallest flawed gap. If they overlap, remove luck instead of moving the limit: average more worlds, and where you know each row's true probability, score against that and not one draw of outcomes. In t01 the second step separated designs that three worlds alone had left overlapping, but not far enough: a weak model still passed on 2 of 90 fresh seeds, and t01 now averages nine. t01 and t05 record the measured numbers beside each tolerance. `forge error-rates` measures every grader in both directions on seeds and a criterion committed beforehand; the results are in [error-rates](error-rates/). The first run found that t03 counted its accuracy target only as part of a weighted score, so a run that missed the target could still pass. If the brief says a result is required, make it a gate.

**Then run real models.** `forge attempt --sandbox` grades their code in the container. Read every rejection before counting it, because some are grader faults. Near-total acceptance means the task is saturated: keep it as a regression check and write a harder one.

## 4. Reviewing model-written ML code

The automated grader sees symptoms. The reviewer names causes. For each area, ask these questions in order.

**Leakage**
- For every feature: would this value exist at the moment of prediction? (Post-outcome fields such as a collections contact are the classic case; check whether the scoring file has them blank or constant.)
- For every aggregate or history field: was it computed as of the row, or over the finished table? Two quick tests: is it filled in where no history exists, and is it constant within an entity? Grouped and out-of-time validation both miss this (t05).
- Is any supervised step fitted before the split? That includes feature selection, target encoding, choosing k, choosing the best seed, and choosing the best of several CV runs.
- Does the same entity appear on both sides of the split while the deployment target is new entities?
- Calibrate severity with evidence. Unsupervised scaling fitted on all rows produced near-zero inflation in two controlled studies (arXiv 2604.04199, 2611.18598); supervised selection, target encoding and duplicates were the large effects. Mention scaler leakage; do not reject a sound solution for it alone. t01/s4 and t02/s3 exist to train this judgement.

**Validation**
- Is the reported number measured on rows the model was fitted on?
- Is `GridSearchCV.best_score_` reported as the generalisation estimate? It is a maximum over noisy estimates. Nest the search.
- Does the interval mean anything? A binomial interval around a training accuracy of 1.0 has zero width.
- A useful probe: run the procedure on data with random labels. Any estimate well above chance is optimism from the procedure (t02's null worlds).

**Training stability**
- Is the loss computed stably (`cross_entropy` on logits, not `log(softmax)`)?
- Are gradients reset each step? Are inputs on comparable scales?
- Was a NaN removed or hidden? `nan_to_num` on a loss, or skipping NaN batches, leaves the cause in place.
- How many seeds were tried? A recipe tuned on one seed near the edge of stability can look fine and fail on the next run (t03/s2: 0.77, 0.62, 0.76, 0.71 across four seeds).
- Was the fixed part of the task changed to buy accuracy, such as a wider network?

**Reproducibility**
- Every RNG seeded explicitly, from one seed, with no time-based seeding?
- Any iteration over a `set` of strings, or a dict built from one? String hashing is salted per process.
- Any parallel floating-point reduction (predict with `n_jobs>1`, multi-threaded sums)? These can differ in the last bit.
- Is determinism achieved by not computing anything (cached outputs)? Rerun on different data.

**Performance** (not yet a task here): measure before optimising; check numerical equivalence after vectorising; report variance across runs, not a single timing.

## 5. Feedback that gets acted on

One finding per cause, in this shape:

```
[MAJOR] LEAK-TARGET  solution.py:19
What:  collections_flag stays in the feature list.
Why:   collections contact is recorded after a late payment; score.csv has it at 0 for every account.
Effect: reported AUC 0.99, verified 0.78 on the new cohort (hidden seed 11).
Fix:   drop the field; re-validate with accounts held out (GroupKFold by account_id).
```

Separate *must fix* from *note*. Say what the measurement was, not only the opinion. When a check is inconclusive, say so; `forge grade` prints a score range when judge leaves are unlabelled rather than pretending they passed.

## 6. Judges

Judge leaves (`kind: judge`) stay `unknown` until labels are supplied, and the score is shown as a range. `forge judge` runs model judges blind: they see one criterion, the brief and comment-stripped code. Use disagreement to audit the labels and the criterion first. Report the agreement from before any correction, since a score computed after fixing labels is circular. Check a judge against human labels before trusting it. Recent meta-evaluations report that rubric verification by LLM judges is noisy (RuVerBench, arXiv 2606.29920), that LLM-written rubrics skew toward high scores (arXiv 2607.12835), and that most agentic-evaluation papers report no usable inter-rater statistic (arXiv 2608.00794). Until a judge has an agreement number on this task, its labels are drafts. [LABELING.md](LABELING.md) sets out the study that would provide one.

## 7. Practising

```powershell
forge practice t01 s1_time_split_keeps_flag            # read, then type findings
forge practice t02 s3_scaler_outside_pipeline --show-only
forge practice t04 s3_parallel_seeded --answers my_review.json --json
```

The scorer weights major findings double, rewards pointing at the right lines, charges for flags not in the key, and charges for calling a minor issue a reason to reject. Eight of the 23 practice subjects should be accepted, so a reviewer who rejects everything scores poorly.
