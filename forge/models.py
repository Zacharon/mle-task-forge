"""Run real models against the tasks, and blind model judges over the results.

Isolation for an attempt: a temporary directory outside the repository holds only
the public brief, the starter and public data drawn from a seed that is never used
for grading. The CLI runs in restricted mode: file tools confined to that
directory, no shell, no web, no MCP servers and no user or project settings. The
model can therefore read and edit files but cannot execute code, and cannot reach
``hidden/``, the reference or another attempt.

A judge sees the brief, one criterion and the code. It is not told who wrote the
code, whether it is a control, what the checks found, or any existing label.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .core import ROOT, LeafResult, Subject, Task, _aggregate, all_tasks, grade, load_task

ATTEMPTS = ROOT / "attempts"
PUBLIC_SEED_BASE = 900_000  # attempts see worlds 900001.. ; grading uses GRADE_SEED_BASE + n
GRADE_SEED_BASE = 500

ATTEMPT_PROMPT = (
    "Read TASK.md and complete the task by editing the code in this folder. Sample data is in data/. "
    "You can read and edit files but you cannot run code, so check your work by reading it. "
    "Leave the folder with a finished solution that the stated command will run."
)


def _cli(prompt: str, model: str, cwd: Path, tools: str, timeout: float) -> dict[str, Any]:
    exe = shutil.which("claude")
    if not exe:
        raise SystemExit("the claude CLI is not on PATH")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("CLAUDE", "T3"))}
    cmd = [exe, "-p", "--model", model, "--restricted", "--strict-mcp-config", "--disable-slash-commands",
           "--no-session-persistence", "--output-format", "json", "--tools", tools, "--permission-mode", "acceptEdits"]
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, input=prompt, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                        errors="replace", timeout=timeout)
    try:
        d = json.loads(cp.stdout)
    except ValueError:
        return {"error": f"exit {cp.returncode}: {(cp.stderr or cp.stdout)[-500:]}", "seconds": round(time.perf_counter() - t0, 1)}
    if isinstance(d, list):
        d = next((x for x in reversed(d) if x.get("type") == "result"), {})
    return {"error": (d.get("result") or "unknown error") if d.get("is_error") else None, "result": d.get("result", ""),
            "turns": d.get("num_turns"), "models_used": sorted(d.get("modelUsage") or {}),
            "denials": len(d.get("permission_denials") or []), "seconds": round(time.perf_counter() - t0, 1)}


def _code_files(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*.py") if "__pycache__" not in p.parts)


def attempt(task: Task, model: str, n: int, timeout: float = 900) -> dict[str, Any]:
    """One attempt. ``model@plain`` swaps in hidden/TASK_plain.md, the same task without
    the sentences that warn about honest estimates, to measure how much the warning helps."""
    cli_model, _, variant = model.partition("@")
    brief = task.dir / "hidden" / "TASK_plain.md" if variant == "plain" else task.dir / "public" / "TASK.md"
    if variant not in ("", "plain") or not brief.exists():
        raise SystemExit(f"{task.id} has no brief variant {variant!r}")
    dest = ATTEMPTS / model / task.id / f"run{n}"
    if (dest / "attempt.json").exists():
        return json.loads((dest / "attempt.json").read_text(encoding="utf-8"))
    ws = Path(tempfile.mkdtemp(prefix="mltask_"))
    try:
        shutil.copytree(task.dir / "public" / "starter", ws, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "out"))
        shutil.copy(brief, ws / "TASK.md")
        for rel, content in task.grader().public_files(PUBLIC_SEED_BASE + n).items():
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8") if isinstance(content, str) else p.write_bytes(content)
        r = _cli(ATTEMPT_PROMPT, cli_model, ws, "Read,Edit,Write,Glob,Grep", timeout)
        rec = {"task": task.id, "model": model, "n": n, "public_seed": PUBLIC_SEED_BASE + n, "prompt": ATTEMPT_PROMPT, **r}
        if r["error"]:
            return rec  # harness failure: not stored, so a rerun retries it
        dest.mkdir(parents=True, exist_ok=True)
        for p in _code_files(ws):
            out = dest / "code" / p.relative_to(ws)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, out)
        (dest / "attempt.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return rec
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def run_attempts(tasks: list[Task], models: list[str], n: int, workers: int, log=print) -> list[dict[str, Any]]:
    jobs = [(t, m, i) for i in range(1, n + 1) for t in tasks for m in models]
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(lambda j: attempt(*j), jobs))
    for r in out:
        log(f"{r['model']} {r['task'][:3]} run{r['n']}: {'ERROR ' + r['error'] if r['error'] else 'ok'} ({r['seconds']}s, {r.get('turns')} turns)")
    return out


def stored(task: Task | None = None) -> list[Path]:
    return sorted(p.parent for p in ATTEMPTS.glob(f"*/{task.id if task else '*'}/run*/attempt.json"))


def grade_attempts(tasks: list[Task], log=print, runner=None) -> list[dict[str, Any]]:
    """Grade every stored attempt. Run n of every model gets the same hidden seed."""
    out = []
    for d in (d for t in tasks for d in stored(t)):
        rec = json.loads((d / "attempt.json").read_text(encoding="utf-8"))
        gp = d / "grade.json"
        if gp.exists():
            g = json.loads(gp.read_text(encoding="utf-8"))
        else:
            task = load_task(rec["task"])
            g = grade(task, Subject(f"{rec['model']}_run{rec['n']}", "model", d / "code", {}), GRADE_SEED_BASE + rec["n"], runner=runner)
            gp.write_text(json.dumps(g, indent=2), encoding="utf-8")
        out.append(g)
        log(f"{g['subject']:<28} {g['task'][:3]} {g['verdict']:<12} {g['score_lower']:.2f}-{g['score_upper']:.2f} {','.join(g['flaws']) or '-'}")
    return out


# ---------------------------------------------------------------- judging


def _judge_items() -> list[dict[str, Any]]:
    """Every control with an author label, plus every stored model attempt."""
    items = []
    for t in all_tasks():
        for lid, node in t.leaves().items():
            if node.get("kind") != "judge":
                continue
            for name, s in t.subjects().items():
                lab = s.meta.get("judgments", {}).get(lid)
                if lab:
                    items.append({"task": t, "leaf": lid, "criteria": node["criteria"], "id": f"{t.id}/{name}", "dir": s.path, "author": lab["status"]})
            for d in stored(t):
                rec = json.loads((d / "attempt.json").read_text(encoding="utf-8"))
                items.append({"task": t, "leaf": lid, "criteria": node["criteria"], "id": f"{t.id}/{rec['model']}/run{rec['n']}", "dir": d / "code", "author": None})
    return items


def strip_comments(src: str) -> str:
    """Remove comments and docstrings so a control's own notes cannot give its label away."""
    import ast

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is not None:
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def judge_prompt(item: dict[str, Any], strip: bool) -> str:
    code = []
    for p in _code_files(item["dir"]):
        src = p.read_text(encoding="utf-8")
        code.append(f"### {p.name}\n```python\n{strip_comments(src) if strip else src}\n```")
    brief = (item["task"].dir / "public" / "TASK.md").read_text(encoding="utf-8")
    return (
        "You are reviewing one submission to a machine-learning task against one criterion. Judge only that criterion, from the code. "
        "Do not reward style, and do not assume the submission is flawed or correct.\n\n"
        f"## Criterion\n{item['criteria']}\n\n## Task brief\n{brief}\n\n## Submission\n" + "\n\n".join(code)
        + '\n\nReply with one JSON object and nothing else: {"reason": "<one or two sentences citing the code>", "status": "pass" or "fail"}'
    )


def _parse_verdict(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        return None
    return d if d.get("status") in ("pass", "fail") else None


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa for two raters over the same items; None when chance agreement is 1."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return None if pe == 1 else (po - pe) / (1 - pe)


def run_judges(models: list[str], workers: int, strip: bool = True, log=print) -> dict[str, Any]:
    path = ROOT / "reports" / "judgments.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    items = _judge_items()
    for it in items:  # labels live in meta.json; keep the stored copy current
        if it["id"] in data:
            data[it["id"]]["author"] = it["author"]
    jobs = [(it, m) for it in items for m in models if m not in data.get(it["id"], {}).get("judges", {})]

    def one(job):
        it, m = job
        empty = Path(tempfile.mkdtemp(prefix="mljudge_"))
        try:
            r = _cli(judge_prompt(it, strip), m, empty, "", 300)
            return it, m, (None if r["error"] else _parse_verdict(r["result"])), r["error"]
        finally:
            shutil.rmtree(empty, ignore_errors=True)

    with ThreadPoolExecutor(workers) as ex:
        for it, m, v, err in ex.map(one, jobs):
            e = data.setdefault(it["id"], {"leaf": it["leaf"], "author": it["author"], "judges": {}})
            if v:
                e["judges"][m] = v
            else:
                log(f"no verdict from {m} on {it['id']}: {err or 'unparseable reply'}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(data.items())), indent=2), encoding="utf-8")
    return data


def agreement(data: dict[str, Any], a: str, b: str) -> dict[str, Any]:
    """Agreement between two raters. ``author`` names the label stored with the control."""
    def get(e, r):
        return e.get("author") if r == "author" else (e["judges"].get(r) or {}).get("status")
    pairs = [(k, get(e, a), get(e, b)) for k, e in data.items() if get(e, a) and get(e, b)]
    x, y = [p[1] for p in pairs], [p[2] for p in pairs]
    k = kappa(x, y)
    return {"raters": [a, b], "n": len(pairs), "agree": sum(i == j for i, j in zip(x, y, strict=True)),
            "kappa": None if k is None else round(k, 3), "disagreements": [{"item": p[0], a: p[1], b: p[2]} for p in pairs if p[1] != p[2]]}


def settle(task: Task, g: dict[str, Any], entry: dict[str, Any] | None) -> dict[str, Any]:
    """Fill judge leaves from the model judges when they are unanimous, then recompute the verdict.

    Split or missing judgments stay unknown, so the score stays a range.
    """
    leaves = {k: LeafResult(v["status"], v["score"], v["evidence"], v["flaws"]) for k, v in g["leaves"].items()}
    votes = {v["status"] for v in (entry or {}).get("judges", {}).values()}
    if len(votes) == 1:
        leaves[entry["leaf"]] = LeafResult(next(iter(votes)), evidence="unanimous model judges")
    lo, hi = (_aggregate(task.spec["rubric"], leaves, f) for f in (0.0, 1.0))
    thr = g["accept_threshold"]
    verdict = "REJECT" if g["gates_failed"] or hi < thr else "ACCEPT" if lo >= thr else "NEEDS_REVIEW"
    return {"verdict": verdict, "score_lower": round(lo, 3), "score_upper": round(hi, 3)}


def results() -> list[dict[str, Any]]:
    """One row per graded attempt, with judge labels applied."""
    jp = ROOT / "reports" / "judgments.json"
    judged = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
    rows = []
    for d in stored():
        if not (d / "grade.json").exists():
            continue
        rec = json.loads((d / "attempt.json").read_text(encoding="utf-8"))
        g = json.loads((d / "grade.json").read_text(encoding="utf-8"))
        s = settle(load_task(rec["task"]), g, judged.get(f"{rec['task']}/{rec['model']}/run{rec['n']}"))
        rows.append({"task": rec["task"], "model": rec["model"], "run": rec["n"], "hidden_seed": g["hidden_seed"], **s, "flaws": g["flaws"],
                     "metrics": g["metrics"], "failed": {k: v["evidence"] for k, v in g["leaves"].items() if v["status"] == "fail"}})
    return rows
