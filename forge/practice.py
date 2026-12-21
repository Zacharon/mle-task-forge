"""Reviewer practice: find the flaws in a model-written submission, then see the key.

The answer key lists what a careful reviewer should report, which can go beyond
what the automated grader can detect: the grader sees a claim gap, the reviewer
names the cause. Scoring:

* recall      share of key findings whose tag you reported (major ones weigh 2,
              minor 1)
* line hits   of those, how many you pointed at within 3 lines of the key
* false flags tags you reported that the key does not contain. Calling a minor
              issue a reason to reject also counts as an error, because the
              cost of over-strict review is real (arXiv 2611.27622).
* verdict     accept or reject, matched against the key

Answers can come from an interactive prompt or a JSON file, so a person and an
agent use the same scorer:

{"verdict": "reject", "findings": [{"tag": "LEAK-TARGET", "line": 22, "severity": "major"}]}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .core import Subject, Task
from .taxonomy import FLAWS

WEIGHT = {"major": 2.0, "minor": 1.0}


def show_submission(task: Task, subj: Subject) -> str:
    lines = [f"# {task.title}", "", (task.dir / "public" / "TASK.md").read_text(encoding="utf-8"), "",
             f"# Submission under review: {subj.name}", ""]
    for p in sorted(subj.path.glob("*.py")):
        lines.append(f"--- {p.name} ---")
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            lines.append(f"{i:4d}  {line}")
        lines.append("")
    lines.append("Flaw tags you can use:")
    for f in FLAWS.values():
        lines.append(f"  {f.id:<17} {f.name}")
    return "\n".join(lines)


def score_review(subj: Subject, answer: dict[str, Any]) -> dict[str, Any]:
    key = subj.meta["review_key"]
    key_findings = key["findings"]
    given = answer.get("findings", [])
    given_tags = {f["tag"] for f in given}
    total = sum(WEIGHT[k["severity"]] for k in key_findings) or 1.0
    got, line_hits, rows = 0.0, 0, []
    for k in key_findings:
        hit = k["tag"] in given_tags
        near = False
        if hit:
            got += WEIGHT[k["severity"]]
            lines = [f.get("line") for f in given if f["tag"] == k["tag"] and isinstance(f.get("line"), int)]
            near = any(abs(a - b) <= 3 for a in lines for b in k.get("lines", []))
            line_hits += int(near)
        rows.append({"tag": k["tag"], "severity": k["severity"], "found": hit, "line_hit": near,
                     "explanation": k["explanation"]})
    key_tags = {k["tag"]: k["severity"] for k in key_findings}
    false_flags = sorted(given_tags - set(key_tags))
    over_strict = sorted(f["tag"] for f in given if key_tags.get(f["tag"]) == "minor" and f.get("severity") == "major")
    verdict_ok = answer.get("verdict") == key["verdict"]
    recall = got / total
    composite = max(0.0, 0.6 * recall + 0.3 * float(verdict_ok) + 0.1 * (line_hits / max(1, len(key_findings)))
                    - 0.1 * len(false_flags) - 0.05 * len(over_strict))
    return {
        "subject": subj.name,
        "verdict_expected": key["verdict"],
        "verdict_given": answer.get("verdict"),
        "verdict_ok": verdict_ok,
        "weighted_recall": round(recall, 3),
        "line_hits": line_hits,
        "false_flags": false_flags,
        "over_strict": over_strict,
        "score": round(min(1.0, composite), 3),
        "key": rows,
    }


def interactive_answer() -> dict[str, Any]:
    print("\nYour review. Enter findings as TAG[,line[,major|minor]], blank line to finish.")
    findings = []
    while True:
        raw = input("finding> ").strip()
        if not raw:
            break
        parts = [p.strip() for p in raw.split(",")]
        tag = parts[0].upper()
        if tag not in FLAWS:
            print(f"  unknown tag {tag}; see the list above")
            continue
        f: dict[str, Any] = {"tag": tag}
        if len(parts) > 1 and parts[1].isdigit():
            f["line"] = int(parts[1])
        f["severity"] = parts[2] if len(parts) > 2 and parts[2] in WEIGHT else FLAWS[tag].severity
        findings.append(f)
    verdict = ""
    while verdict not in ("accept", "reject"):
        verdict = input("verdict (accept/reject)> ").strip().lower()
    return {"verdict": verdict, "findings": findings}


def render_result(r: dict[str, Any]) -> str:
    out = [f"\nScore {r['score']:.2f}  ·  verdict {'right' if r['verdict_ok'] else 'WRONG'} "
           f"(expected {r['verdict_expected']})  ·  weighted recall {r['weighted_recall']:.2f}  ·  "
           f"line hits {r['line_hits']}"]
    if r["false_flags"]:
        out.append(f"Flags not in the key: {', '.join(r['false_flags'])}")
    if r["over_strict"]:
        out.append(f"Treated as major but the key calls minor: {', '.join(r['over_strict'])}")
    out.append("\nAnswer key:")
    for k in r["key"]:
        mark = "found" if k["found"] else "MISSED"
        out.append(f"- [{mark}] {k['tag']} ({k['severity']}): {k['explanation']}")
    return "\n".join(out)


def load_answer(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
