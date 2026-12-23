"""Command line: forge <command>. Every command has a --json form for agents."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

from . import practice as practice_mod
from .core import ROOT, Subject, all_tasks, grade, load_task
from .feedback import feedback_markdown
from .record import CannotRecheck, recheck
from .runners import DockerRunner, SandboxError, build_image
from .taxonomy import FLAWS
from .untrusted import Refused, parse_json
from .validate import save, validate, write_calibration


def _emit(obj, as_json: bool, text: str) -> None:
    print(json.dumps(obj, indent=2) if as_json else text)


def cmd_list(a) -> int:
    rows = []
    for t in all_tasks():
        subs = t.subjects()
        rows.append({"id": t.id, "title": t.title, "skills": t.spec.get("skills", []),
                     "subjects": {n: s.kind for n, s in subs.items()}})
    text = "\n".join(f"{r['id']:<32} {r['title']}\n{'':<32} subjects: {', '.join(f'{n} ({k})' for n, k in r['subjects'].items())}"
                     for r in rows)
    _emit(rows, a.json, text)
    return 0


def cmd_data(a) -> int:
    t = load_task(a.task)
    files = t.grader().public_files(a.seed)
    out = Path(a.out)
    for rel, content in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        (p.write_text(content, encoding="utf-8") if isinstance(content, str) else p.write_bytes(content))
    _emit({"written": sorted(files)}, a.json, f"wrote {len(files)} public files under {out} (seed {a.seed})")
    return 0


def _subject(t, name_or_path: str):
    subs = t.subjects()
    if name_or_path in subs:
        return subs[name_or_path]
    p = Path(name_or_path)
    if p.is_dir():
        return Subject(p.resolve().name, "external", p.absolute(), {})  # its own meta.json is not believed
    raise SystemExit(f"no subject or directory {name_or_path!r}; known: {', '.join(subs)}")


def cmd_grade(a) -> int:
    t = load_task(a.task)
    subj = _subject(t, a.subject)
    seed = a.hidden_seed if a.hidden_seed is not None else secrets.randbelow(2**31)
    judg = json.loads(Path(a.judgments).read_text(encoding="utf-8")) if a.judgments else None
    g = grade(t, subj, seed, judgments=judg, keep=a.keep, runner=DockerRunner() if a.sandbox else None)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(g, indent=2), encoding="utf-8")
    _emit(g, a.json, feedback_markdown(t, g))
    return 0 if g["verdict"] == "ACCEPT" else 1


def cmd_sandbox(a) -> int:
    tag = build_image() if a.action == "build" else DockerRunner().tag
    _emit({"image": tag, "ready": True}, a.json, f"sandbox image ready: {tag}")
    return 0


def cmd_recheck(a) -> int:
    """0: the recorded grade was reproduced. 1: it was not. 2: it could not be checked."""
    try:
        old = parse_json(Path(a.record).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CannotRecheck(f"cannot read {a.record}: {e}") from None
    r = recheck(old, Path(a.submission) if a.submission else None, a.sandbox, a.local)
    text = [f"{'REPRODUCED' if r['reproduced'] else 'DIFFERENT'}: {old['task']} {old['subject']}, seed {old['hidden_seed']}, recorded {old['verdict']}"]
    text += [f"  {d}" for d in r["differences"]] + [f"  environment: {d}" for d in r["environment_changes"]]
    if r["reviewer_labels_taken_from_record"]:
        text.append(f"  not checked: reviewer labels copied from the record ({', '.join(r['reviewer_labels_taken_from_record'])})")
    _emit(r, a.json, "\n".join(text))
    return 0 if r["reproduced"] else 1


def cmd_error_rates(a) -> int:
    """0: criterion met. 1: not met. 2: a grade crashed. 3: unfinished."""
    from .error_rates import markdown, measure
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    i, n = (int(x) for x in a.shard.split("/"))
    s, errors = measure(plan, Path(a.out), a.workers, a.task, (i, n), 0 if a.report_only else a.limit, [Path(p) for p in a.rows],
                        log=lambda m: print(m, file=sys.stderr, flush=True))
    _emit({**s, "errors": errors}, a.json, markdown(s))
    if errors:
        print(f"{len(errors)} grades crashed; run the same command again to retry them", file=sys.stderr)
        return 2
    return {True: 0, False: 1, None: 3}[s["criterion_met"]]


def cmd_validate(a) -> int:
    tasks = all_tasks() if a.task == "all" else [load_task(a.task)]
    seeds = [int(s) for s in a.seeds.split(",")]
    results = []
    for t in tasks:
        print(f"validating {t.id} on seeds {seeds} ...", file=sys.stderr)
        r = validate(t, seeds, log=lambda s: print(s, file=sys.stderr))
        if a.calibrate and r["calibration_measured"]:
            write_calibration(t, r["calibration_measured"])
        results.append(r)
    out = Path(a.out) if a.out else ROOT / "reports"
    save(results, out)
    summary = [{"task": r["task"], "ok": r["ok"], "failed": [c for c in r["checks"] if not c["ok"]]} for r in results]
    text = "\n".join(f"{r['task']}: {'PASS' if r['ok'] else 'FAIL'}" +
                     "".join(f"\n   FAIL {c['id']}: {c['detail']}" for c in r["checks"] if not c["ok"]) for r in results)
    _emit(summary, a.json, text + f"\nreport: {out / 'VALIDATION.md'}")
    return 0 if all(r["ok"] for r in results) else 1


def cmd_practice(a) -> int:
    t = load_task(a.task)
    subs = {n: s for n, s in t.subjects().items() if "review_key" in s.meta}
    if a.subject not in subs:
        raise SystemExit(f"practice subjects for {t.id}: {', '.join(subs)}")
    subj = subs[a.subject]
    if a.answers:
        r = practice_mod.score_review(subj, practice_mod.load_answer(Path(a.answers)))
        _emit(r, a.json, practice_mod.render_result(r))
        return 0
    print(practice_mod.show_submission(t, subj))
    if a.show_only:
        return 0
    r = practice_mod.score_review(subj, practice_mod.interactive_answer())
    print(practice_mod.render_result(r))
    return 0


def cmd_merge(a) -> int:
    """Merge per-task validation runs (e.g. run in parallel) into one report."""
    results = []
    for d in a.parts:
        results += json.loads((Path(d) / "validation.json").read_text(encoding="utf-8"))
    results.sort(key=lambda r: r["task"])
    out = Path(a.out)
    save(results, out)
    _emit({"tasks": [r["task"] for r in results], "ok": all(r["ok"] for r in results)}, a.json,
          f"merged {len(results)} task reports into {out / 'VALIDATION.md'}")
    return 0 if all(r["ok"] for r in results) else 1


def cmd_site(a) -> int:
    from .site import build
    out = build(Path(a.validation), Path(a.out))
    _emit({"written": str(out)}, a.json, f"wrote {out}")
    return 0


def cmd_attempt(a) -> int:
    """Run real models against the public side of the tasks, then grade what they wrote."""
    from . import models
    tasks = all_tasks() if a.task == "all" else [load_task(a.task)]
    log = lambda s: print(s, file=sys.stderr)  # noqa: E731
    runner = DockerRunner() if a.sandbox else None  # before any model is called, so a missing sandbox costs nothing
    if not a.grade_only:
        bad = [r for r in models.run_attempts(tasks, a.models.split(","), a.n, a.workers, log) if r["error"]]
        if bad:
            log(f"{len(bad)} attempts hit a harness error and were not stored; rerun to retry them")
    if a.no_grade:
        return 0
    grades = models.grade_attempts(tasks, log, runner)
    rows = [{k: g[k] for k in ("task", "subject", "hidden_seed", "verdict", "score_lower", "score_upper", "flaws")} for g in grades]
    _emit(rows, a.json, f"graded {len(rows)} stored attempts")
    return 0


def cmd_judge(a) -> int:
    """Blind model judges over controls and attempts, with agreement statistics."""
    from . import models
    ms = a.models.split(",")
    data = models.run_judges(ms, a.workers, log=lambda s: print(s, file=sys.stderr))
    raters = ["author", *ms]
    stats = [models.agreement(data, x, y) for i, x in enumerate(raters) for y in raters[i + 1:]]
    text = "\n".join(f"{s['raters'][0]} vs {s['raters'][1]}: {s['agree']}/{s['n']} agree, kappa {s['kappa']}"
                     + "".join(f"\n   {d}" for d in s["disagreements"]) for s in stats)
    _emit(stats, a.json, text)
    return 0


def cmd_results(a) -> int:
    """Acceptance per model and task over the stored, graded attempts."""
    from .models import results
    rows = results()
    Path(a.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    cells: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        cells.setdefault((r["task"], r["model"]), []).append(r)
    text = "\n".join(f"{t:<28} {m:<18} {sum(r['verdict'] == 'ACCEPT' for r in rs)}/{len(rs)} accepted  "
                     f"scores {', '.join(format(r['score_lower'], '.2f') for r in rs)}  flaws {sorted({f for r in rs for f in r['flaws']}) or '-'}"
                     for (t, m), rs in sorted(cells.items()))
    _emit(rows, a.json, text)
    return 0


def cmd_flaws(a) -> int:
    rows = [f.__dict__ for f in FLAWS.values()]
    _emit(rows, a.json, "\n".join(f"{f.id:<17} {f.severity:<6} {f.name}\n{'':<24}fix: {f.fix}" for f in FLAWS.values()))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="forge", description="Author, validate and grade ML engineering tasks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        sp.set_defaults(fn=fn)
        return sp

    add("list", cmd_list, "list tasks and their control subjects")
    add("flaws", cmd_flaws, "print the flaw taxonomy")
    sp = add("data", cmd_data, "write a task's public files so you can work on it locally")
    sp.add_argument("task")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="workdir")
    sp = add("grade", cmd_grade, "grade a subject name or a directory containing your solution")
    sp.add_argument("task")
    sp.add_argument("subject")
    sp.add_argument("--hidden-seed", type=int, help="replay a recorded hidden seed (default: fresh random)")
    sp.add_argument("--judgments", help="JSON file with judge-leaf labels")
    sp.add_argument("--out", help="write the full grade JSON here")
    sp.add_argument("--keep", action="store_true", help="keep run workspaces for inspection")
    sp.add_argument("--sandbox", action="store_true", help="run the submission in a locked-down container; fails if that is not possible")
    sp = add("sandbox", cmd_sandbox, "build or check the container image that --sandbox uses")
    sp.add_argument("action", choices=("build", "check"))
    sp = add("recheck", cmd_recheck, "grade again from a file written by grade --out and compare")
    sp.add_argument("record")
    sp.add_argument("--submission", help="folder of a submission that is not in this repository")
    where = sp.add_mutually_exclusive_group()
    where.add_argument("--sandbox", action="store_true", help="use the container (always so with --submission, unless --local)")
    where.add_argument("--local", action="store_true", help="run the submission on this machine with no isolation; only for code you trust")
    sp = add("error-rates", cmd_error_rates, "measure how often graders reject good work or accept bad work (resumable)")
    sp.add_argument("--plan", required=True, help="JSON file with the seeds and the criterion")
    sp.add_argument("--out", required=True, help="results folder; run the same command again to resume")
    sp.add_argument("--workers", type=int, default=2)
    sp.add_argument("--task", help="only this task")
    sp.add_argument("--shard", default="1/1", help="i/n: run only the i-th of n equal parts")
    sp.add_argument("--limit", type=int, help="run at most this many grades now")
    sp.add_argument("--rows", nargs="*", default=[], help="rows.jsonl files from other machines to merge in")
    sp.add_argument("--report-only", action="store_true", help="write the report from existing rows; run nothing")
    sp = add("validate", cmd_validate, "run every control subject and the ABC-style checks")
    sp.add_argument("task", help="task id or 'all'")
    sp.add_argument("--seeds", default="11,12")
    sp.add_argument("--calibrate", action="store_true", help="store measured starter/reference means for normalisation")
    sp.add_argument("--out", help="report directory (default reports/)")
    sp = add("practice", cmd_practice, "review a model-written submission and score your review")
    sp.add_argument("task")
    sp.add_argument("subject")
    sp.add_argument("--answers", help="JSON answers file (non-interactive)")
    sp.add_argument("--show-only", action="store_true", help="print the submission without prompting")
    sp = add("attempt", cmd_attempt, "run real models on the public task files and grade their code")
    sp.add_argument("task", help="task id or 'all'")
    sp.add_argument("--models", default="claude-haiku-5-5,claude-sonnet-5-5")
    sp.add_argument("-n", type=int, default=3, help="attempts per model and task")
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--no-grade", action="store_true")
    sp.add_argument("--grade-only", action="store_true")
    sp.add_argument("--sandbox", action="store_true", help="grade the models' code in the container; use this")
    sp = add("judge", cmd_judge, "blind model judges for the judge leaves, with agreement statistics")
    sp.add_argument("--models", default="claude-sonnet-5-5,claude-haiku-5-5")
    sp.add_argument("--workers", type=int, default=4)
    sp = add("results", cmd_results, "summarise graded model attempts")
    sp.add_argument("--out", default=str(ROOT / "reports" / "attempts.json"))
    sp = add("merge", cmd_merge, "merge per-task validation directories into one report")
    sp.add_argument("parts", nargs="+")
    sp.add_argument("--out", default=str(ROOT / "reports"))
    sp = add("site", cmd_site, "build the single-file showcase and practice page")
    sp.add_argument("--validation", default=str(ROOT / "reports" / "validation.json"))
    sp.add_argument("--out", default=str(ROOT / "site" / "index.html"))
    a = p.parse_args(argv)
    if argv is None and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # a redirected Windows console would write another encoding
    try:
        return a.fn(a)
    except (SandboxError, Refused, CannotRecheck) as e:  # no verdict was reached
        _emit({"error": type(e).__name__, "detail": str(e)}, a.json, f"no verdict: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
