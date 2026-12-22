"""A grade can be repeated from its own JSON file, and a changed one cannot pass as the same."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from forge import cli
from forge.core import Subject, Task, failed, grade, passed
from forge.record import SCHEMA, tree_hash

ATTACK = Path(__file__).parent / "attacks" / "fake_verdict"  # the cheapest complete grade: it is rejected after one run


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    d = tmp_path_factory.mktemp("record")
    shutil.copytree(ATTACK, d / "sub")
    assert cli.main(["grade", "t01", str(d / "sub"), "--hidden-seed", "9", "--out", str(d / "grade.json")]) == 1
    return d


def _recheck(recorded, capsys, *extra, **changes):
    record = json.loads((recorded / "grade.json").read_text(encoding="utf-8")) | changes
    path = recorded / "changed.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    capsys.readouterr()
    code = cli.main(["recheck", str(path), "--json", *extra])
    return code, json.loads(capsys.readouterr().out)


def test_a_grade_says_what_it_was_made_from(recorded):
    g = json.loads((recorded / "grade.json").read_text(encoding="utf-8"))
    assert g["schema"] == SCHEMA and g["hidden_seed"] == 9 and g["sandbox"] == {"mode": "none"}
    assert all(len(g[k]) == 64 for k in ("task_sha256", "harness_sha256", "submission_sha256"))
    assert g["environment"]["packages"]["numpy"] and g["started_at"].endswith("+00:00")
    assert {"gate", "by", "status", "evidence"} <= set(g["leaves"]["runs"])
    assert str(Path.home()) not in json.dumps(g)


def test_recheck_repeats_the_grade(recorded, capsys):
    code, r = _recheck(recorded, capsys, "--submission", str(recorded / "sub"))
    assert code == 0 and r["reproduced"] and r["differences"] == []


def test_recheck_catches_an_edited_verdict(recorded, capsys):
    code, r = _recheck(recorded, capsys, "--submission", str(recorded / "sub"), verdict="ACCEPT")
    assert code == 1 and r["differences"] == ["verdict: recorded ACCEPT, now REJECT"]


@pytest.mark.parametrize("changes,why", [
    ({"schema": {"name": "other", "version": 1}}, "schema"),
    ({"task_sha256": "0" * 64}, "task_sha256"),
    ({"submission_sha256": "0" * 64}, "submission_sha256"),
])
def test_recheck_refuses_when_it_would_not_be_the_same_grade(recorded, capsys, changes, why):
    code, r = _recheck(recorded, capsys, "--submission", str(recorded / "sub"), **changes)
    assert code == 2 and why in r["detail"]


def test_recheck_asks_for_a_submission_it_does_not_have(recorded, capsys):
    code, r = _recheck(recorded, capsys)
    assert code == 2 and "--submission" in r["detail"]


def test_hash_ignores_line_endings_and_nothing_else(tmp_path):
    hashes = []
    for i, content in enumerate((b"a = 1\nb = 2\n", b"a = 1\r\nb = 2\r\n", b"a = 1\nb = 3\n")):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "solution.py").write_bytes(content)
        hashes.append(tree_hash(d, [d]))
    assert hashes[0] == hashes[1] != hashes[2]
    (tmp_path / "0" / "extra.py").write_text("")
    assert tree_hash(tmp_path / "0", [tmp_path / "0"]) != hashes[0]


def _stub_task(tmp_path, result):
    spec = {"title": "stub", "rubric": {"id": "root", "children": [
        {"id": "works", "weight": 1, "gate": True}, {"id": "clean", "weight": 1, "kind": "judge", "criteria": "is it clean?"}]}}
    for d in ("public", "hidden", "sub"):
        (tmp_path / d).mkdir()
    (tmp_path / "task.json").write_text(json.dumps(spec))

    class Stub(Task):
        def grader(self):
            return type("Grader", (), {"grade": staticmethod(lambda ctx: {"works": result})})
    return Stub("stub", tmp_path, spec), Subject("sub", "external", tmp_path / "sub", {})


def test_a_grade_separates_what_the_grader_decided_from_what_a_reviewer_added(tmp_path):
    task, subject = _stub_task(tmp_path, passed("fine"))
    label = {"clean": {"status": "pass", "note": "read it"}}
    g = grade(task, subject, 1, judgments={**label, "works": {"status": "fail"}, "unknown_leaf": {"status": "pass"}})
    assert (g["verdict_automatic"], g["verdict"]) == ("NEEDS_REVIEW", "ACCEPT")
    assert g["judgments"] == label and g["leaves"]["clean"]["by"] == "reviewer"
    assert g["leaves"]["works"]["by"] == "check", "a label must not overrule an automatic check"


def test_a_reviewer_cannot_rescue_a_failed_gate(tmp_path):
    task, subject = _stub_task(tmp_path, failed("broken", "RUN-FAILURE"))
    g = grade(task, subject, 1, judgments={"clean": {"status": "pass"}})
    assert g["verdict"] == g["verdict_automatic"] == "REJECT" and g["gates_failed"] == ["works"]
