"""How often each grader is wrong, measured on seeds chosen before the run.

A plan file (``docs/error-rates/plan-N.json``) fixes the seeds and the pass
criterion. Every submission whose right answer is known is graded on every seed:
a known-good one is graded wrongly when it is not accepted, a known-bad one when
it is. One row per grade goes to ``rows.jsonl`` as soon as it is finished, so a
stopped run carries on where it was. A row is reused only for the same seeds, and
while the task, the harness and the submission are unchanged.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .core import NOT_CODE, all_tasks, grade, load_task
from .record import provenance

GOOD, BAD = ("reference", "valid-alt"), ("starter", "flawed")
HASHES = ("task_sha256", "harness_sha256", "submission_sha256")


def wilson(wrong: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p, d = wrong / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / d), min(1.0, (mid + half) / d)


def is_wrong(known: str, verdict: str) -> bool:
    return (verdict != "ACCEPT") if known == "good" else (verdict == "ACCEPT")


def jobs(plan: dict[str, Any], only: str | None = None) -> list[dict[str, Any]]:
    """Every grade the plan asks for, seed by seed so an unfinished run is balanced."""
    out = []
    tasks = [load_task(only)] if only else all_tasks()
    subjects = [(t, s, {k: v for k, v in provenance(t.dir, s.path, NOT_CODE).items() if k in HASHES})
                for t in tasks for s in t.subjects().values() if s.kind in GOOD + BAD]
    public = plan.get("run_seeds")  # seeds the submissions are shown; plans 1 to 3 had none
    for i, seed in enumerate(plan["seeds"]):
        shown = {"run_seed": public[i]} if public else {}
        for t, s, hashes in subjects:
            out.append({"task": t.id, "subject": s.name, "kind": s.kind, "known": "good" if s.kind in GOOD else "bad", "seed": seed, **shown, **hashes})
    return out


def key(row: dict[str, Any]) -> tuple:
    return tuple(row.get(k) for k in ("task", "subject", "seed", "run_seed", *HASHES))


def run_one(job: dict[str, Any]) -> dict[str, Any]:
    """Grade one submission once. A crash in the grader is reported, never counted as a verdict."""
    try:
        t = load_task(job["task"])
        s = t.subjects()[job["subject"]]
        g = grade(t, s, job["seed"], judgments=s.meta.get("judgments"), run_seed=job.get("run_seed"))
    except Exception as e:  # noqa: BLE001
        return {**job, "error": f"{type(e).__name__}: {e}"}
    drawn = {} if "run_seed" in job else {"drawn_run_seed": g["run_seed"]}  # the plan left it open, so it doesn't name the row
    return {
        **job, **drawn, **{k: g[k] for k in ("verdict", "verdict_automatic", "score_lower", "score_upper", "gates_failed", "flaws",
                                    "primary_value", "seconds", "environment")},
        "missed_flaws": sorted(set(s.meta.get("expected_flaws", [])) - set(g["flaws"])),
        "timed_out": any(r["timed_out"] for r in g["runs"]),
    }


def load_rows(paths: list[Path]) -> dict[tuple, dict[str, Any]]:
    rows = {}
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # the line being written when the run was stopped
            if "error" not in row:
                rows[key(row)] = row
    return rows


def _tally(rows: list[dict[str, Any]], known: str) -> dict[str, Any]:
    n, wrong = len(rows), sum(is_wrong(known, r["verdict"]) for r in rows)
    auto = sum(r["verdict_automatic"] == ("REJECT" if known == "good" else "ACCEPT") for r in rows)
    low, high = wilson(wrong, n)
    return {"n": n, "wrong": wrong, "rate": round(wrong / n, 4) if n else None, "wilson95": [round(low, 4), round(high, 4)],
            "automatic_wrong": auto, "automatic_undecided": sum(r["verdict_automatic"] == "NEEDS_REVIEW" for r in rows),
            "timed_out": sum(r["timed_out"] for r in rows), "missed_flaw": sum(bool(r["missed_flaws"]) for r in rows),
            "wrong_seeds": sorted(r["seed"] for r in rows if is_wrong(known, r["verdict"]))}


def summarise(plan: dict[str, Any], wanted: list[dict[str, Any]], rows: dict[tuple, dict[str, Any]]) -> dict[str, Any]:
    have = [rows[key(j)] for j in wanted if key(j) in rows]
    crit = plan["criterion"]
    submissions, pooled = [], []
    for task in dict.fromkeys(j["task"] for j in wanted):
        for known in ("good", "bad"):
            group = [r for r in have if (r["task"], r["known"]) == (task, known)]
            t = _tally(group, known)
            pooled.append({"task": task, "known": known, **t, "met": t["wilson95"][1] <= crit["max_pooled_wilson_upper"]})
            for name in dict.fromkeys(j["subject"] for j in wanted if (j["task"], j["known"]) == (task, known)):
                t = _tally([r for r in group if r["subject"] == name], known)
                submissions.append({"task": task, "subject": name, "known": known, **t, "met": t["wrong"] <= crit["max_wrong_per_submission"]})
    complete = len(have) == len(wanted)
    return {
        "schema": {"name": "mle-task-forge/error-rates", "version": 1},
        "plan": plan["name"], "seeds": plan["seeds"], "criterion": crit,
        "complete": complete, "grades": len(have), "grades_missing": len(wanted) - len(have),
        "criterion_met": all(x["met"] for x in submissions + pooled) if complete else None,
        "task_sha256": {j["task"]: j["task_sha256"] for j in wanted},
        "harness_sha256": sorted({j["harness_sha256"] for j in wanted}),
        "environments": [json.loads(e) for e in sorted({json.dumps(r["environment"], sort_keys=True) for r in have})],
        "pooled": pooled, "submissions": submissions,
    }


def markdown(s: dict[str, Any]) -> str:
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    span = lambda p: " to ".join(map(pct, wilson(p["wrong"], p["n"])))  # noqa: E731  # the stored ends are already rounded
    seeds = s["seeds"]
    state = {True: "met", False: "NOT met", None: "not decided, the run is unfinished"}[s["criterion_met"]]
    lines = [
        f"# Grader error rates, {s['plan']}", "",
        f"Criterion {state}. {s['grades']} grades on {len(seeds)} seeds ({seeds[0]} to {seeds[-1]}), {s['grades_missing']} missing. "
        f"The seeds and the criterion were committed first, in `{s['plan']}.json`.", "",
        "The data is synthetic. Which submissions count as good or bad, and the reviewer labels used here, were written by an AI "
        "and have not been checked by an independent person. Submissions share seeds, so the pooled intervals are a little too narrow.", "",
        "## By task", "",
        "| Task | Direction | Wrong | Rate | Wilson 95% | Criterion |", "|---|---|---|---|---|---|"]
    word = {"good": "good work not accepted", "bad": "bad work accepted"}
    for p in s["pooled"]:
        if p["n"]:
            lines.append(f"| {p['task']} | {word[p['known']]} | {p['wrong']} of {p['n']} | {pct(p['wrong'] / p['n'])} | "
                         f"{span(p)} | {'met' if p['met'] else '**not met**'} |")
    lines += ["", "## By submission", "",
              "*Automatic* columns are the verdict before any reviewer label. *Reason missed* counts grades that did not name every planted flaw.", "",
              "| Task | Submission | Known | Wrong | Wilson 95% | Automatic wrong | Automatic undecided | Reason missed | Timed out | Criterion |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for p in s["submissions"]:
        if p["n"]:
            lines.append(f"| {p['task'][:3]} | {p['subject']} | {p['known']} | {p['wrong']} of {p['n']} | {span(p)} | "
                         f"{p['automatic_wrong']} | {p['automatic_undecided']} | {p['missed_flaw']} | {p['timed_out']} | {'met' if p['met'] else '**not met**'} |")
    return "\n".join(lines) + "\n"


def _run(todo: list[dict[str, Any]], workers: int) -> Iterator[dict[str, Any]]:
    """Rows as they finish. Processes, not threads: graders seed the libraries' global generators."""
    if workers == 1:
        yield from map(run_one, todo)
        return
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "2")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for done in as_completed([pool.submit(run_one, j) for j in todo]):
            yield done.result()


def measure(plan: dict[str, Any], out: Path, workers: int = 2, only: str | None = None, shard: tuple[int, int] = (1, 1),
            limit: int | None = None, extra_rows: list[Path] | None = None, log=print) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run what is missing and write rows.jsonl, summary.json and README.md. Returns (summary, errors)."""
    out.mkdir(parents=True, exist_ok=True)
    rows_file = out / "rows.jsonl"
    wanted = jobs(plan, only)
    rows = load_rows([rows_file, *(extra_rows or [])])
    tmp = rows_file.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8", newline="\n")
    tmp.replace(rows_file)
    todo = [j for i, j in enumerate(wanted) if i % shard[1] == shard[0] - 1 and key(j) not in rows][:limit]
    log(f"{len(wanted)} grades in the plan, {sum(key(j) in rows for j in wanted)} already done, {len(todo)} to run now")
    errors = []
    if todo:
        with rows_file.open("a", encoding="utf-8", newline="\n") as f:
            for n, r in enumerate(_run(todo, workers), 1):
                if "error" in r:
                    errors.append(r)
                else:
                    rows[key(r)] = r
                    f.write(json.dumps(r) + "\n")
                    f.flush()  # a stopped run loses only the grades in progress
                log(f"[{n}/{len(todo)}] {r['task'][:3]} {r['subject']} seed {r['seed']}: {r.get('error') or r['verdict']} ({r.get('seconds', 0)}s)")
    s = summarise(plan, wanted, rows)
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8", newline="\n")
    (out / "README.md").write_text(markdown(s), encoding="utf-8", newline="\n")
    return s, errors
