# What independent labels would take

No person outside this project has labelled anything here. This page counts what rests on the author's word and sets out the smallest study that would change that. The study has not been run.

## What is labelled by the author today

| Labels | Count | Used for |
|---|---|---|
| Pass or fail on a judged criterion, one criterion per task | 39 | the part of a grade no program can check |
| Accept or reject, one per practice submission | 28 | the practice answer key and the V3 and V4 checks |
| Named flaws with lines and severity | 35 | the practice answer key |

An AI agent wrote the submissions, the criteria and the labels. One author did all three, so agreement between them proves little. The measured checks do not depend on these labels: AUC against the best possible, claimed against verified score, the shuffle probe, repeat runs and runtime.

## The smallest useful study

**Who.** Two people who review machine learning code at work and have not seen this repository. A third settles disagreements. The owner and any AI model are out: the owner directed the build, and a model is what the labels are meant to check.

**What each rater gets.** For every submission: the task brief, the code and the output of one run. Nothing else.

- Rename submissions to neutral codes. Names such as `s1_nan_to_num` give the answer away.
- Remove comments and docstrings, `meta.json`, the grader's verdict and the list of flaws in this repository.
- Shuffle the order for each rater. Tell them that some submissions are sound, but not how many.

**What each rater records,** alone, before any discussion:

1. The judged criterion: pass, fail or cannot tell, with one sentence of evidence.
2. Accept or reject for the stated deployment.
3. Each problem: line, major or minor, and what it does to the result. Free text first, matched to flaw tags afterwards by someone who has not seen the key.

**Pilot first.** Three submissions from one task. Fix unclear wording in the criteria, then discard the pilot labels.

## What to report

- Raw agreement and Cohen's kappa between the two raters, from before any discussion.
- Agreement of the settled labels with the author's labels, with every disagreement listed.
- Flaws the raters found that the key lacks. A key with a missing flaw marks good reviewers down.
- Cases where both raters reject something the key accepts. That is a fault in the key until shown otherwise.

Agree the bar before starting. A reasonable one: raters agree with each other at kappa 0.7 or higher, and every disagreement between the settled labels and the key is either corrected or explained in the submission's `meta.json`.

**The sample is small.** If raters matched the author on 36 of 39 criteria, the 95% interval would still run from 80% to 97%. The study can expose bad labels. It cannot establish that a model judge is reliable. For that, plan on about 100 new submissions, where 90 matches would give 83% to 94%, and have someone other than the author write them.

## Effort

There are 39 programs to read, counting the five starters and five reference solutions. At a guess of 10 to 15 minutes each, that is 6.5 to 10 hours for each rater, 2 to 3 hours to settle disagreements and half a day to prepare the blinded files. The guess is not based on a timed run. Time the pilot and replace it.

People at that level will expect to be paid, so the cost is roughly 20 hours at their rate. Recruiting them needs the owner's decision.
