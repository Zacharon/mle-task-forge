"""What a grade was made from, and how to check it again.

Every grade carries a schema version, hashes of the task, the harness and the
submission, the hidden seed, the package versions, and how the submission was
isolated. ``recheck`` grades the same submission again and compares.
"""

from __future__ import annotations

import hashlib
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

SCHEMA = {"name": "mle-task-forge/grade", "version": 1}
PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "torch")
METRIC_TOL = 0.02  # another platform or library build may move a trained model slightly
_FORGE = Path(__file__).resolve().parent
HARNESS = [_FORGE / f for f in ("core.py", "untrusted.py", "runners.py", "taxonomy.py")] + [
    _FORGE.parent / f for f in ("sandbox/Dockerfile", "pyproject.toml", "uv.lock")]


def tree_hash(base: Path, paths: list[Path], skip: tuple[str, ...] = ("__pycache__",)) -> str:
    """SHA-256 over relative names and contents. Line endings are normalised so a
    Windows checkout and a Linux one agree."""
    files = {}
    for p in paths:
        for f in (p.rglob("*") if p.is_dir() else [p]):
            rel = f.relative_to(base)
            if f.is_file() and not any(part in skip for part in rel.parts):
                files[rel.as_posix()] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return hashlib.sha256("".join(f"{k}\0{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()


def provenance(task_dir: Path, submission: Path, not_code: tuple[str, ...]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "task_sha256": tree_hash(task_dir, [task_dir / "task.json", task_dir / "public", task_dir / "hidden"]),
        "harness_sha256": tree_hash(_FORGE.parent, HARNESS),
        "submission_sha256": tree_hash(submission, [submission], not_code),
        "environment": {
            "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            "packages": {p: metadata.version(p) for p in PACKAGES},
        },
    }


def compare(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Differences that matter between two grades of the same submission."""
    out = [f"{k}: recorded {old[k]}, now {new[k]}" for k in ("verdict", "verdict_automatic", "gates_failed", "flaws") if old[k] != new[k]]
    for name in sorted(old["leaves"].keys() | new["leaves"].keys()):
        a, b = (g["leaves"].get(name, {}).get("status") for g in (old, new))
        if a != b:
            out.append(f"criterion {name}: recorded {a}, now {b}")
    for name in sorted(old["metrics"].keys() | new["metrics"].keys()):
        a, b = old["metrics"].get(name), new["metrics"].get(name)
        if a is None or b is None or abs(a - b) > METRIC_TOL:
            out.append(f"metric {name}: recorded {a}, now {b}")
    return out


class CannotRecheck(ValueError):
    """The record does not describe the files at hand."""


def recheck(old: dict[str, Any], submission: Path | None = None, sandbox: bool = False) -> dict[str, Any]:
    from .core import NOT_CODE, Subject, grade, load_task
    from .runners import DockerRunner, LocalRunner

    if old.get("schema") != SCHEMA:
        raise CannotRecheck(f"expected schema {SCHEMA}, found {old.get('schema')}")
    task = load_task(old["task"])
    known = task.subjects().get(old["subject"])
    if submission is not None:
        subject = Subject(old["subject"], old["kind"], submission.resolve(), {})
    elif known is not None and old["kind"] == known.kind:
        subject = known
    else:
        raise CannotRecheck(f"{old['subject']!r} is not part of this repository; pass its folder with --submission")
    here = provenance(task.dir, subject.path, NOT_CODE)
    changed = [k for k in ("task_sha256", "harness_sha256", "submission_sha256") if here[k] != old[k]]
    if changed:
        raise CannotRecheck(f"{', '.join(changed)} differ from the record, so this is not the same grade to repeat")
    docker = sandbox or old["sandbox"]["mode"] == "docker"
    new = grade(task, subject, old["hidden_seed"], judgments=old["judgments"], runner=DockerRunner() if docker else LocalRunner())
    differences = compare(old, new)
    a, b = old["environment"], new["environment"]
    return {
        "reproduced": not differences,
        "differences": differences,
        "environment_changes": sorted(
            [f"{k}: {a[k]} then, {b[k]} now" for k in ("python", "system", "machine") if a[k] != b[k]]
            + [f"{k}: {a['packages'].get(k)} then, {v} now" for k, v in b["packages"].items() if a["packages"].get(k) != v]
            + ([f"sandbox: {old['sandbox']['mode']} then, {new['sandbox']['mode']} now"] if old["sandbox"]["mode"] != new["sandbox"]["mode"] else [])),
        "reviewer_labels_taken_from_record": sorted(old["judgments"]),
        "grade": new,
    }
