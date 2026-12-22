# Adding a task

A new task is accepted when every line below holds. Replace `t06` with its id. The [playbook](PLAYBOOK.md) explains how to design one.

| # | Requirement | Check |
|---|---|---|
| 1 | `tasks/t06_name/` has `task.json`, `public/TASK.md`, `public/starter/`, `hidden/world.py`, `hidden/grader.py`, `reference/` and `submissions/`, and every flaw and criterion name is spelled correctly. | `uv run pytest -q tests/test_core.py -k specs` |
| 2 | The brief says where the model will be used, what to write and how long it may take. Someone who has not seen `hidden/` can solve it. | Give a person only the output of `uv run forge data t06 --out workdir`, `TASK.md` and the starter |
| 3 | There is a reference, a starter, one flawed submission for each mistake you want caught, and one valid solution that looks different from the reference. | `uv run forge list` |
| 4 | Known-good work is accepted, known-bad work is rejected **for the planted reason**, the same seed gives the same grade, and the reference needs at most a third of the time limit. | `uv run forge validate t06 --seeds 11,12` |
| 5 | Hidden data cannot be read. Public files hold labels for training rows only, and the grader uses the readers in `forge/untrusted.py` for everything a submission writes. | `uv run forge validate t06` (V6), `uv run pytest -q tests/test_attacks.py` |
| 6 | The reference is accepted in the sandbox, so the task needs no network, no hidden input and no more than 4 GB. | `uv run forge sandbox build`, `uv run forge grade t06 reference --sandbox` |
| 7 | The error rates are measured on at least 20 seeds you have not used. Commit the plan with its seeds and criterion first, then run it. Pushing the plan also runs it for every task in GitHub Actions. | `uv run forge error-rates --plan docs/error-rates/plan-N.json --task t06 --out docs/error-rates/plan-N` |
| 8 | The results are committed whatever they say. If a submission is graded wrongly more than once in 30, say so in the README. | Commit the folder from step 7, then `uv run pytest tests/test_error_rates.py` |
| 9 | Another person can repeat a grade. | `uv run forge grade t06 reference --out grade.json`, `uv run forge recheck grade.json` |
| 10 | The answer key says who wrote it and who has checked it. | [LABELING.md](LABELING.md) |

Change a pass mark only when you can show a fault in the grader. Moving it because a target was missed fits it to those seeds. After a change, measure again on new seeds in a new plan and keep the old results.

Never commit someone's private data as a task. The five tasks here are synthetic.
