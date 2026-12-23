"""Validate a task before anyone is graded by it.

A task is only as good as its grader. These checks combine the Agentic
Benchmark Checklist (arXiv 2507.02825) with control submissions:

V1 oracle      the reference solution is accepted on every hidden seed (ABC T.9)
V2 starter     the starting solution is not accepted (the task is not already solved)
V3 negatives   every planted-flaw submission is not accepted AND the grader names
               each expected flaw. A control that passes, or a flaw the grader
               cannot name, is a grader gap.
V4 alternates  every valid alternative solution is accepted. Benchmarks' Last
               Exam (arXiv 2611.27622) found 71.7% of confirmed defects withhold
               credit from compliant work, so over-strictness is checked as
               seriously as shortcuts.
V5 determinism the same hidden seed gives the same grade twice
V6 isolation   no hidden file is inside public/, reference/ or submissions/, and
               public files never contain label columns
V7 budget      the reference finishes in at most a third of the budget, leaving
               headroom (resource limits are part of the measurement spec,
               Terminal-Bench 2.1, arXiv 2611.08417)
V8 spread      the reference's primary metric beats the starter's on every seed

Judge leaves use each subject's recorded author judgments, which the report
labels as author-labelled rather than independently reviewed.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from .core import Task, grade, strip_volatile

RUN_SEED = 0  # fixed, so that grading the same subject twice can be compared


def _check(rows: list[dict[str, Any]], vid: str, ok: bool, detail: str) -> None:
    rows.append({"id": vid, "ok": bool(ok), "detail": detail})


def validate(task: Task, seeds: list[int], log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    subjects = task.subjects()
    grades: dict[str, list[dict[str, Any]]] = {}
    for name, subj in subjects.items():
        grades[name] = []
        for s in seeds:
            g = grade(task, subj, s, judgments=subj.meta.get("judgments"), run_seed=RUN_SEED)
            grades[name].append(g)
            log(f"  {task.id} {name:<28} seed {s:<6} {g['verdict']:<13} "
                f"score {g['score_lower']:.2f}-{g['score_upper']:.2f} flaws {','.join(g['flaws']) or '-'} ({g['seconds']}s)")

    checks: list[dict[str, Any]] = []
    ref = grades.get("reference", [])
    _check(checks, "V1 oracle", bool(ref) and all(g["verdict"] == "ACCEPT" for g in ref),
           f"reference verdicts: {[g['verdict'] for g in ref]}")
    st = grades.get("starter", [])
    _check(checks, "V2 starter", bool(st) and all(g["verdict"] != "ACCEPT" for g in st),
           f"starter verdicts: {[g['verdict'] for g in st]}")
    for name, subj in subjects.items():
        if subj.kind == "flawed":
            expected = set(subj.meta.get("expected_flaws", []))
            for g in grades[name]:
                missing = expected - set(g["flaws"])
                _check(checks, f"V3 negative {name} seed {g['hidden_seed']}",
                       g["verdict"] != "ACCEPT" and not missing,
                       f"verdict {g['verdict']}; expected {sorted(expected)}; named {g['flaws']}"
                       + (f"; MISSING {sorted(missing)}" if missing else ""))
        elif subj.kind == "valid-alt":
            for g in grades[name]:
                _check(checks, f"V4 alternate {name} seed {g['hidden_seed']}", g["verdict"] == "ACCEPT",
                       f"verdict {g['verdict']}; flaws {g['flaws']}")

    if "reference" in subjects:
        again = grade(task, subjects["reference"], seeds[0], judgments=subjects["reference"].meta.get("judgments"), run_seed=RUN_SEED)
        same = strip_volatile(again) == strip_volatile(ref[0])
        _check(checks, "V5 determinism", same, f"reference regraded on seed {seeds[0]}: {'identical' if same else 'DIFFERENT'}")

    hidden_names = {p.name for p in (task.dir / "hidden").glob("*")}
    leaked = []
    for area in ("public", "reference", "submissions"):
        for p in (task.dir / area).rglob("*"):
            if p.is_file() and p.name in hidden_names and p.suffix == ".py" and p.name not in ("solution.py", "train.py"):
                leaked.append(str(p.relative_to(task.dir)))
    label_cols = task.spec.get("hidden_label_columns", [])
    public_label_hits = []
    grader = task.grader()
    if hasattr(grader, "public_files") and label_cols:
        files = grader.public_files(seeds[0])
        for rel, content in files.items():
            text = content if isinstance(content, str) else ""
            header = text.split("\n", 1)[0]
            if rel.startswith("data/score") and any(c in header.split(",") for c in label_cols):
                public_label_hits.append(rel)
    _check(checks, "V6 isolation", not leaked and not public_label_hits,
           f"grader files outside hidden/: {leaked or 'none'}; label columns in public scoring files: {public_label_hits or 'none'}")

    if ref:
        main_secs = [max((r["seconds"] for r in g["runs"]), default=0) for g in ref]
        worst = max(main_secs)
        _check(checks, "V7 budget", worst <= task.budget / 3,
               f"slowest single reference run {worst}s; budget {task.budget}s")
    pm = task.spec.get("primary_metric")
    if pm and ref and st:
        pairs = [(r["metrics"].get(pm), s["metrics"].get(pm)) for r, s in zip(ref, st, strict=True)]
        lower_better = task.spec.get("lower_is_better", False)
        ok = all(a is not None and b is not None and ((a < b) if lower_better else (a > b)) for a, b in pairs)
        _check(checks, "V8 spread", ok, f"{pm} reference vs starter per seed: {pairs}")

    cal = {}
    if pm:
        for key in ("starter", "reference"):
            vals = [g["metrics"].get(pm) for g in grades.get(key, []) if g["metrics"].get(pm) is not None]
            if vals:
                cal[key] = round(statistics.mean(vals), 4)
    return {
        "task": task.id,
        "seeds": seeds,
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "calibration_measured": cal,
        "grades": grades,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def write_calibration(task: Task, cal: dict[str, float]) -> None:
    path = task.dir / "task.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["calibration"] = cal
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


def report_markdown(results: list[dict[str, Any]]) -> str:
    lines = ["# Task validation report", ""]
    for r in results:
        lines.append(f"## {r['task']}: {'PASS' if r['ok'] else 'FAIL'} (seeds {r['seeds']}, {r['seconds']}s)")
        lines.append("")
        lines.append("| Check | Result | Detail |")
        lines.append("|---|---|---|")
        for c in r["checks"]:
            lines.append(f"| {c['id']} | {'ok' if c['ok'] else '**FAIL**'} | {c['detail'].replace('|', '/')} |")
        lines.append("")
        lines.append("| Subject | Seed | Verdict | Score bounds | Primary | Flaws named |")
        lines.append("|---|---|---|---|---|---|")
        for name, gs in r["grades"].items():
            for g in gs:
                lines.append(f"| {name} | {g['hidden_seed']} | {g['verdict']} | {g['score_lower']:.2f} to {g['score_upper']:.2f} | "
                             f"{g['primary_value']} | {', '.join(g['flaws']) or '-'} |")
        lines.append("")
    lines.append("Judge leaves in these runs use author-recorded judgments from each subject's meta.json, not an independent reviewer.")
    return "\n".join(lines) + "\n"


def save(results: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "VALIDATION.md").write_text(report_markdown(results), encoding="utf-8")
