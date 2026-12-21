"""Task loading, isolated runs, rubric aggregation and verdicts.

Design choices and where they come from:

* Rubric trees with weighted leaves (PaperBench, arXiv 2504.01848). Leaves are
  either executable ``check`` leaves scored by the task's grader, or ``judge``
  leaves that need a person (or a calibrated model judge) and stay ``unknown``
  until someone labels them.
* Unknown leaves are never silently counted or dropped. The score is reported as
  a lower/upper bound (evidence-supported bounds, arXiv 2605.10448).
* Gate leaves reject regardless of score, so a high metric cannot buy back an
  integrity failure.
* Normalised score: 0 = starting solution, 1 = reference solution, clipped at 0
  (RE-Bench, arXiv 2411.15114).
* Privilege separation: the submission runs in a fresh workspace that holds only
  public files. Hidden labels stay in the grader process and are never written
  where the submission can read them; the grader recomputes every metric rather
  than trusting the submission's report (SplitBench, arXiv 2611.27860;
  RewardHackingAgents, arXiv 2603.11337). This is process-level separation on
  one machine, not a security sandbox.
* Every rerun gets a new workspace so no state carries over (ABC check T.4,
  arXiv 2507.02825).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .taxonomy import FLAWS

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "tasks"

_GRADER_LOCK = threading.Lock()
STATUSES = ("pass", "fail", "unknown")


# ---------------------------------------------------------------- results


@dataclass
class LeafResult:
    status: str  # pass | fail | unknown
    score: float | None = None  # 0..1; defaults to 1/0 from status
    evidence: str = ""
    flaws: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"bad status {self.status!r}")
        for f in self.flaws:
            if f not in FLAWS:
                raise ValueError(f"unknown flaw tag {f!r}")
        if self.score is None and self.status != "unknown":
            self.score = 1.0 if self.status == "pass" else 0.0


def passed(evidence: str, score: float | None = None) -> LeafResult:
    return LeafResult("pass", score, evidence)


def failed(evidence: str, *flaws: str, score: float | None = None) -> LeafResult:
    return LeafResult("fail", score, evidence, list(flaws))


def unknown(evidence: str) -> LeafResult:
    return LeafResult("unknown", None, evidence)


@dataclass
class RunRecord:
    label: str
    returncode: int | None
    seconds: float
    timed_out: bool
    stdout_tail: str
    stderr_tail: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


# ---------------------------------------------------------------- tasks


@dataclass
class Subject:
    name: str
    kind: str  # starter | reference | flawed | valid-alt
    path: Path
    meta: dict[str, Any]


@dataclass
class Task:
    id: str
    dir: Path
    spec: dict[str, Any]

    @property
    def title(self) -> str:
        return self.spec["title"]

    @property
    def budget(self) -> float:
        return float(self.spec.get("budget_seconds", 120))

    def grader(self):
        """Load hidden/grader.py once, with that task's own ``world`` module.

        Every task calls its generator world.py, so a cached ``world`` from another
        task has to be dropped first or the grader would grade the wrong world.
        """
        mod_name = f"forge_grader_{self.id}"
        with _GRADER_LOCK:
            if mod_name in sys.modules:
                return sys.modules[mod_name]
            spec = importlib.util.spec_from_file_location(mod_name, self.dir / "hidden" / "grader.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules.pop("world", None)
            spec.loader.exec_module(mod)
            sys.modules.pop("world", None)
            sys.modules[mod_name] = mod
            return mod

    def subjects(self) -> dict[str, Subject]:
        out: dict[str, Subject] = {}
        for name, info in self.spec.get("subjects", {}).items():
            out[name] = Subject(name, info["kind"], self.dir / info["path"], info)
        sub_root = self.dir / "submissions"
        if sub_root.exists():
            for d in sorted(p for p in sub_root.iterdir() if p.is_dir()):
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                out[d.name] = Subject(d.name, meta["kind"], d, meta)
        return out

    def leaves(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}

        def walk(node: dict[str, Any]) -> None:
            kids = node.get("children")
            if kids:
                for k in kids:
                    walk(k)
            else:
                found[node["id"]] = node

        walk(self.spec["rubric"])
        return found


def load_task(task_id: str) -> Task:
    matches = [d for d in TASKS_DIR.iterdir() if d.is_dir() and (d.name == task_id or d.name.startswith(task_id + "_"))]
    if len(matches) != 1:
        known = ", ".join(sorted(d.name for d in TASKS_DIR.iterdir() if d.is_dir()))
        raise SystemExit(f"task {task_id!r} not found (or ambiguous). Known: {known}")
    d = matches[0]
    return Task(d.name, d, json.loads((d / "task.json").read_text(encoding="utf-8")))


def all_tasks() -> list[Task]:
    return [load_task(d.name) for d in sorted(TASKS_DIR.iterdir()) if (d / "task.json").exists()]


# ---------------------------------------------------------------- context


class GradeContext:
    """What a task grader may use. Created per grading run."""

    def __init__(self, task: Task, subject: Subject, hidden_seed: int, run_root: Path):
        self.task = task
        self.subject = subject
        self.hidden_seed = hidden_seed
        self.run_root = run_root
        self.runs: list[RunRecord] = []
        self.metrics: dict[str, float] = {}
        self.notes: list[str] = []
        self._n = 0

    # Workspaces ---------------------------------------------------------
    def new_workspace(self, label: str, files: dict[str, bytes | str] | None = None) -> Path:
        """Fresh copy of the submission plus the given public files."""
        self._n += 1
        ws = self.run_root / f"ws{self._n:02d}_{label}"
        shutil.copytree(self.subject.path, ws, ignore=shutil.ignore_patterns("meta.json", "__pycache__", "out"))
        for rel, content in (files or {}).items():
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, str):
                p.write_text(content, encoding="utf-8")
            else:
                p.write_bytes(content)
        (ws / "out").mkdir(exist_ok=True)
        return ws

    def run(
        self,
        ws: Path,
        args: list[str],
        label: str,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> RunRecord:
        """Run ``python <args>`` inside the workspace with a minimal environment."""
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA", "WINDIR", "COMSPEC", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}
        }
        base_env.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
        base_env.update(env or {})
        t0 = time.perf_counter()
        timed_out = False
        try:
            cp = subprocess.run(
                [sys.executable, *args],
                cwd=ws,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=timeout or self.task.budget,
            )
            rc, so, se = cp.returncode, cp.stdout, cp.stderr
        except subprocess.TimeoutExpired as e:
            timed_out, rc = True, None
            so = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            se = (e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        so, se = (t.replace(str(Path.home()), "~") for t in (so or "", se or ""))  # keep user paths out of saved reports
        rec = RunRecord(label, rc, round(time.perf_counter() - t0, 2), timed_out, so[-1500:], se[-1500:])
        self.runs.append(rec)
        return rec

    # Reporting ----------------------------------------------------------
    def metric(self, name: str, value: float) -> None:
        self.metrics[name] = float(value)

    def note(self, text: str) -> None:
        self.notes.append(text)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def run_failure(rec: RunRecord) -> LeafResult:
    why = "timed out" if rec.timed_out else f"exit code {rec.returncode}"
    return failed(f"run '{rec.label}' {why}. stderr tail: {rec.stderr_tail[-400:]}", "RUN-FAILURE")


# ---------------------------------------------------------------- aggregation


def _aggregate(node: dict[str, Any], leaves: dict[str, LeafResult], fill: float) -> float:
    kids = node.get("children")
    if not kids:
        r = leaves[node["id"]]
        return fill if r.status == "unknown" else float(r.score or 0.0)
    total = sum(float(k.get("weight", 1)) for k in kids)
    return sum(float(k.get("weight", 1)) * _aggregate(k, leaves, fill) for k in kids) / total


def normalise(task: Task, value: float | None) -> float | None:
    cal = task.spec.get("calibration") or {}
    ys, yr = cal.get("starter"), cal.get("reference")
    if value is None or ys is None or yr is None or yr == ys:
        return None
    return round(max(0.0, (value - ys) / (yr - ys)), 3)


def grade(
    task: Task,
    subject: Subject,
    hidden_seed: int,
    judgments: dict[str, Any] | None = None,
    keep: bool = False,
) -> dict[str, Any]:
    """Grade one subject once. Returns a JSON-serialisable result."""
    run_root = Path(tempfile.mkdtemp(prefix=f"forge_{task.id[:12]}_{subject.name[:12]}_"))
    ctx = GradeContext(task, subject, hidden_seed, run_root)
    t0 = time.perf_counter()
    try:
        results: dict[str, LeafResult] = task.grader().grade(ctx)
    finally:
        if not keep:
            shutil.rmtree(run_root, ignore_errors=True)
    leaves_spec = task.leaves()
    judgments = judgments or {}
    for lid, node in leaves_spec.items():
        if node.get("kind") == "judge":
            j = judgments.get(lid)
            if j is None:
                results[lid] = unknown("needs a reviewer: " + node.get("criteria", ""))
            else:
                results[lid] = LeafResult(j["status"], j.get("score"), "reviewer: " + j.get("note", ""), list(j.get("flaws", [])))
        elif lid not in results:
            raise RuntimeError(f"grader for {task.id} returned no result for check leaf {lid!r}")

    lower = _aggregate(task.spec["rubric"], results, 0.0)
    upper = _aggregate(task.spec["rubric"], results, 1.0)
    gate_failed = [lid for lid, n in leaves_spec.items() if n.get("gate") and results[lid].status == "fail"]
    thr = float(task.spec.get("accept_threshold", 0.8))
    if gate_failed:
        verdict = "REJECT"
    elif lower >= thr:
        verdict = "ACCEPT"
    elif upper < thr:
        verdict = "REJECT"
    else:
        verdict = "NEEDS_REVIEW"
    flaws = sorted({f for r in results.values() if r.status == "fail" for f in r.flaws})
    primary = task.spec.get("primary_metric")
    pv = ctx.metrics.get(primary) if primary else None
    return {
        "task": task.id,
        "subject": subject.name,
        "kind": subject.kind,
        "hidden_seed": hidden_seed,
        "verdict": verdict,
        "score_lower": round(lower, 4),
        "score_upper": round(upper, 4),
        "accept_threshold": thr,
        "gates_failed": gate_failed,
        "flaws": flaws,
        "primary_metric": primary,
        "primary_value": None if pv is None else round(pv, 4),
        "normalised_score": normalise(task, pv),
        "metrics": {k: round(v, 4) for k, v in ctx.metrics.items()},
        "leaves": {k: asdict(v) for k, v in sorted(results.items())},
        "runs": [asdict(r) for r in ctx.runs],
        "notes": ctx.notes,
        "seconds": round(time.perf_counter() - t0, 2),
        "workspace": str(run_root) if keep else None,
    }


def strip_volatile(result: dict[str, Any]) -> dict[str, Any]:
    """Drop timings and paths so two grades can be compared for determinism."""
    r = json.loads(json.dumps(result))
    for k in ("seconds", "workspace", "runs"):
        r.pop(k, None)
    return r


GraderFn = Callable[[GradeContext], dict[str, LeafResult]]
