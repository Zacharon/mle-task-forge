"""Build a single-file showcase page from tasks, answer keys and validation results.

The page has three parts: what each task tests, the validation evidence (which
controls were caught and how), and a practice mode where a visitor picks flaw
tags for a submission and compares them with the key. No network, no
dependencies; the data is embedded as JSON.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .core import ROOT, all_tasks
from .taxonomy import FLAWS


def collect(validation_path: Path) -> dict[str, Any]:
    val = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else []
    by_task = {v["task"]: v for v in val}
    tasks = []
    for t in all_tasks():
        v = by_task.get(t.id)
        subjects = []
        for name, s in t.subjects().items():
            files = {p.name: p.read_text(encoding="utf-8") for p in sorted(s.path.glob("*.py"))}
            grades = []
            if v:
                for g in v["grades"].get(name, []):
                    grades.append({k: g[k] for k in ("hidden_seed", "verdict", "score_lower", "score_upper", "flaws", "primary_value", "normalised_score")}
                                  | {"evidence": {lid: leaf["evidence"] for lid, leaf in g["leaves"].items() if leaf["status"] == "fail"}})
            subjects.append({"name": name, "kind": s.kind, "summary": s.meta.get("summary", ""),
                             "expected_flaws": s.meta.get("expected_flaws", []), "review_key": s.meta.get("review_key"),
                             "history": s.meta.get("history"), "files": files, "grades": grades})
        tasks.append({"id": t.id, "title": t.title, "summary": t.spec.get("summary", ""), "skills": t.spec.get("skills", []),
                      "task_md": (t.dir / "public" / "TASK.md").read_text(encoding="utf-8"),
                      "rubric": t.spec["rubric"], "papers": t.spec.get("papers", []),
                      "checks": v["checks"] if v else [], "ok": v["ok"] if v else None,
                      "seeds": v["seeds"] if v else [], "subjects": subjects})
    ap, jp = ROOT / "reports" / "attempts.json", ROOT / "reports" / "judgments_round1.json"
    attempts = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else []
    judging = None
    if jp.exists():
        from .models import agreement
        data = json.loads(jp.read_text(encoding="utf-8"))
        judging = agreement(data, "author", "claude-sonnet-5-5")
    return {"attempts": [{k: r[k] for k in ("task", "model", "run", "verdict", "score_lower", "flaws", "metrics")} for r in attempts],
            "judging": judging, "tasks": tasks, "flaws": {k: f.__dict__ for k, f in FLAWS.items()}}


def build(validation_path: Path, out: Path) -> Path:
    data = collect(validation_path)
    template = (ROOT / "forge" / "site_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data).replace("</", "<\\/")
    page = template.replace("/*__DATA__*/null", payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def _escape(s: str) -> str:
    return html.escape(s, quote=True)
