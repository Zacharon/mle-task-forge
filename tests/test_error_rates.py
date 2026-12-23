"""The error-rate command: the arithmetic, resuming, splitting, and what counts as wrong."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forge import error_rates as er
from forge.core import all_tasks

RESULTS = Path(__file__).parent.parent / "docs" / "error-rates"
PLAN = {"name": "test", "seeds": [1, 2, 3], "criterion": {"max_wrong_per_submission": 0, "max_pooled_wilson_upper": 0.9}}


@pytest.mark.parametrize("wrong,n,low,high", [(0, 30, 0.0, 0.1135), (8, 30, 0.1418, 0.4445), (30, 30, 0.8865, 1.0), (0, 0, 0.0, 1.0)])
def test_wilson(wrong, n, low, high):
    assert er.wilson(wrong, n) == pytest.approx((low, high), abs=1e-4)


def test_what_counts_as_wrong():
    assert [er.is_wrong("good", v) for v in ("ACCEPT", "NEEDS_REVIEW", "REJECT")] == [False, True, True]
    assert [er.is_wrong("bad", v) for v in ("ACCEPT", "NEEDS_REVIEW", "REJECT")] == [True, False, False]


@pytest.fixture
def fake(monkeypatch):
    """Two submissions, three seeds, no real grading. ``calls`` records what ran."""
    calls, state = [], {"task_sha256": "t1", "wrong": set(), "crash": set()}

    def jobs(plan, only=None):
        return [{"task": "t01_x", "subject": s, "kind": k, "known": known, "seed": seed, "task_sha256": state["task_sha256"],
                 "harness_sha256": "h", "submission_sha256": s}
                for seed in plan["seeds"] for s, k, known in (("ref", "reference", "good"), ("bad", "flawed", "bad"))]

    def run_one(job):
        ident = (job["subject"], job["seed"])
        calls.append(ident)
        if ident in state["crash"]:
            return {**job, "error": "boom"}
        right, wrong = ("ACCEPT", "REJECT") if job["known"] == "good" else ("REJECT", "ACCEPT")
        v = wrong if ident in state["wrong"] else right
        return {**job, "verdict": v, "verdict_automatic": v, "timed_out": False, "missed_flaws": [], "environment": {"python": "3"}, "seconds": 1}
    monkeypatch.setattr(er, "jobs", jobs)
    monkeypatch.setattr(er, "run_one", run_one)
    return calls, state


def _measure(tmp_path, **kw):
    return er.measure(PLAN, tmp_path, workers=1, log=lambda _: None, **kw)


def test_a_stopped_run_continues_where_it_was(fake, tmp_path):
    calls, _ = fake
    s, _ = _measure(tmp_path, limit=4)
    assert (s["grades"], s["grades_missing"], s["criterion_met"]) == (4, 2, None), "an unfinished run decides nothing"
    with (tmp_path / "rows.jsonl").open("a") as f:
        f.write('{"task": "t01_x", "subj')  # stopped in the middle of a line
    s, _ = _measure(tmp_path)
    assert len(calls) == len(set(calls)) == 6 and s["criterion_met"] is True
    assert len((tmp_path / "rows.jsonl").read_text().splitlines()) == 6


def test_old_rows_are_not_reused_after_a_grader_changes(fake, tmp_path):
    calls, state = fake
    _measure(tmp_path)
    state["task_sha256"] = "t2"
    _measure(tmp_path)
    assert len(calls) == 12


def test_rows_of_another_public_seed_are_not_reused():
    """A report used to call a plan finished with rows graded on other training seeds than the plan names."""
    mine, other = ({"seeds": [1], "run_seeds": [s]} for s in (7, 8))
    a, b = er.jobs(mine, "t03")[0], er.jobs(other, "t03")[0]
    assert er.key(a) != er.key(b) and er.key(a) == er.key({**a, "verdict": "ACCEPT"})


def test_a_crash_is_not_a_verdict_and_is_retried(fake, tmp_path):
    calls, state = fake
    state["crash"] = {("ref", 2)}
    s, errors = _measure(tmp_path)
    assert len(errors) == 1 and s["grades"] == 5 and s["criterion_met"] is None
    state["crash"] = set()
    s, errors = _measure(tmp_path)
    assert not errors and s["complete"] and calls.count(("ref", 2)) == 2


def test_parts_cover_the_plan_once_and_merge(fake, tmp_path):
    calls, _ = fake
    for i in (1, 2, 3, 4):
        _measure(tmp_path / str(i), shard=(i, 4))
    assert len(calls) == len(set(calls)) == 6
    s, _ = _measure(tmp_path / "all", limit=0, extra_rows=[tmp_path / str(i) / "rows.jsonl" for i in (1, 2, 3, 4)])
    assert s["complete"] and len(calls) == 6


def test_wrong_grades_are_counted_and_fail_the_criterion(fake, tmp_path):
    _, state = fake
    state["wrong"] = {("ref", 2), ("bad", 1), ("bad", 3)}
    s, _ = _measure(tmp_path)
    assert {(p["known"], p["wrong"]) for p in s["pooled"]} == {("good", 1), ("bad", 2)}
    assert [x["wrong_seeds"] for x in s["submissions"]] == [[2], [1, 3]]
    assert s["criterion_met"] is False and "NOT met" in (tmp_path / "README.md").read_text()


def test_every_known_submission_is_in_the_plan():
    wanted = er.jobs({"seeds": [1]})
    assert len(wanted) == sum(len(t.subjects()) for t in all_tasks()) == 39
    assert {(j["known"]) for j in wanted if j["kind"] in ("starter", "flawed")} == {"bad"}


@pytest.mark.parametrize("path", sorted(RESULTS.glob("plan-*.json")), ids=lambda p: p.stem)
def test_plan_seeds_were_not_used_in_development(path):
    seeds = json.loads(path.read_text(encoding="utf-8"))["seeds"]
    worlds = {s + 1000 * i for s in seeds for i in range(9)}  # t01 grades nine worlds per seed
    used = {s + 1000 * i for s in (5, 9, 11, 12, 77, 78, 79, *range(101, 131), *range(501, 531)) for i in range(9)}
    assert len(set(seeds)) == len(seeds) >= 20 and not worlds & used
    earlier = [p for p in RESULTS.glob("plan-*.json") if int(p.stem[5:]) < int(path.stem[5:])]
    assert not worlds & {s + 1000 * i for p in earlier for s in json.loads(p.read_text(encoding="utf-8"))["seeds"] for i in range(9)}


@pytest.mark.parametrize("submission_limit,pooled_limit,met", [(1, 1.0, True), (0, 1.0, False), (1, 0.1, False)])
def test_both_halves_of_the_criterion_count(fake, tmp_path, submission_limit, pooled_limit, met):
    fake[1]["wrong"] = {("ref", 2)}
    plan = {**PLAN, "criterion": {"max_wrong_per_submission": submission_limit, "max_pooled_wilson_upper": pooled_limit}}
    assert er.measure(plan, tmp_path, workers=1, log=lambda _: None)[0]["criterion_met"] is met


@pytest.mark.parametrize("folder", sorted(p.parent for p in RESULTS.glob("*/rows.jsonl")), ids=lambda p: p.name)
def test_published_results_follow_from_their_rows_and_plan(folder):
    plan = json.loads((RESULTS / f"{folder.name}.json").read_text(encoding="utf-8"))
    rows = er.load_rows([folder / "rows.jsonl"])
    published = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert {r["seed"] for r in rows.values()} == set(plan["seeds"])
    order = [j["subject"] for j in published["submissions"]]
    again = er.summarise(plan, sorted(rows.values(), key=lambda r: (plan["seeds"].index(r["seed"]), r["task"], order.index(r["subject"]))), rows)
    assert again == published
    assert er.markdown(again) == (folder / "README.md").read_text(encoding="utf-8")


def test_every_submission_was_measured_as_it_is_now():
    """A new or changed task or submission needs a measurement (docs/ADD_A_TASK.md)."""
    def ident(r):
        return r["task"], r["subject"], r["task_sha256"], r["submission_sha256"]
    measured = {ident(r) for r in er.load_rows(list(RESULTS.glob("*/rows.jsonl"))).values()}
    assert {ident(j) for j in er.jobs({"seeds": [0]})} - measured == set()
