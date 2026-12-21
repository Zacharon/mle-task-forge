"""Structured reviewer feedback from a grade result."""

from __future__ import annotations

from typing import Any

from .core import Task
from .taxonomy import FLAWS


def feedback_markdown(task: Task, g: dict[str, Any]) -> str:
    leaves = task.leaves()
    out = [
        f"# Review: {task.title}",
        "",
        f"Subject `{g['subject']}` · hidden seed {g['hidden_seed']} · **{g['verdict']}**",
        "",
        f"- Rubric score: {g['score_lower']:.2f} to {g['score_upper']:.2f} (accept at {g['accept_threshold']}; "
        "the range is the effect of leaves no one has judged yet)",
    ]
    if g.get("primary_metric"):
        norm = g.get("normalised_score")
        out.append(f"- {g['primary_metric']}: {g['primary_value']}"
                   + (f" (normalised {norm}: 0 = starting solution, 1 = reference)" if norm is not None else ""))
    if g["gates_failed"]:
        out.append(f"- Gates failed: {', '.join(g['gates_failed'])}. A gate failure rejects regardless of score.")
    out += ["", "## Findings", ""]
    fails = [(k, v) for k, v in g["leaves"].items() if v["status"] == "fail"]
    if not fails:
        out.append("No automated check failed.")
    for lid, v in fails:
        out.append(f"### {lid} ({leaves.get(lid, {}).get('desc', '')})")
        out.append("")
        out.append(f"Evidence: {v['evidence']}")
        for f in v["flaws"]:
            fl = FLAWS[f]
            out.append("")
            out.append(f"- **{f}: {fl.name}** ({fl.severity}). {fl.description}")
            out.append(f"  Fix: {fl.fix}")
        out.append("")
    pend = [(k, v) for k, v in g["leaves"].items() if v["status"] == "unknown"]
    if pend:
        out += ["## Needs a reviewer", ""]
        for lid, v in pend:
            out.append(f"- `{lid}`: {leaves.get(lid, {}).get('criteria', v['evidence'])}")
        out.append("")
    good = [(k, v) for k, v in g["leaves"].items() if v["status"] == "pass"]
    if good:
        out += ["## Passed", ""]
        out += [f"- `{k}`: {v['evidence']}" for k, v in good]
        out.append("")
    return "\n".join(out)
