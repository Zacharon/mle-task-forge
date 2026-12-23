"""Fast unit tests for the harness. Full task validation is `forge validate all`."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from forge import practice
from forge.core import ROOT, LeafResult, Subject, Task, _aggregate, all_tasks, decide, load_task, normalise
from forge.taxonomy import FLAWS

TREE = {"id": "root", "children": [
    {"id": "a", "weight": 3, "children": [{"id": "x"}]},
    {"id": "b", "weight": 1, "children": [{"id": "y"}, {"id": "z"}]},
]}


def test_aggregate_bounds_unknown_leaf():
    leaves = {"x": LeafResult("pass"), "y": LeafResult("fail"), "z": LeafResult("unknown")}
    assert _aggregate(TREE, leaves, 0.0) == pytest.approx((3 * 1 + 1 * 0.0) / 4)
    assert _aggregate(TREE, leaves, 1.0) == pytest.approx((3 * 1 + 1 * 0.5) / 4)


def test_partial_scores_respected():
    leaves = {"x": LeafResult("pass", 0.5), "y": LeafResult("pass"), "z": LeafResult("pass")}
    assert _aggregate(TREE, leaves, 0.0) == pytest.approx((3 * 0.5 + 1) / 4)


def test_leaf_rejects_unknown_flaw_tag():
    with pytest.raises(ValueError):
        LeafResult("fail", flaws=["NOT-A-FLAW"])


def test_normalise_both_directions(tmp_path):
    t = Task("t", tmp_path, {"calibration": {"starter": 0.6, "reference": 0.8}})
    assert normalise(t, 0.8) == 1.0
    assert normalise(t, 0.5) == 0.0  # worse than starter clips to 0
    t2 = Task("t", tmp_path, {"calibration": {"starter": 0.3, "reference": 0.0}})  # lower is better
    assert normalise(t2, 0.15) == 0.5


def _subject(findings, verdict="reject"):
    return Subject("s", "flawed", None, {"review_key": {"verdict": verdict, "findings": findings}})


def test_practice_scoring_rewards_recall_lines_and_verdict():
    subj = _subject([
        {"tag": "LEAK-TARGET", "lines": [22], "severity": "major", "explanation": ""},
        {"tag": "LEAK-GROUP", "lines": [25], "severity": "minor", "explanation": ""},
    ])
    perfect = practice.score_review(subj, {"verdict": "reject", "findings": [
        {"tag": "LEAK-TARGET", "line": 21}, {"tag": "LEAK-GROUP", "line": 25, "severity": "minor"}]})
    assert perfect["score"] == 1.0 and perfect["line_hits"] == 2
    partial = practice.score_review(subj, {"verdict": "accept", "findings": [{"tag": "LEAK-GROUP", "severity": "major"}]})
    assert partial["weighted_recall"] == pytest.approx(1 / 3, abs=1e-3)
    assert partial["over_strict"] == ["LEAK-GROUP"]
    assert not partial["verdict_ok"]


def test_practice_false_flags_cost_points():
    subj = _subject([], verdict="accept")
    r = practice.score_review(subj, {"verdict": "accept", "findings": [{"tag": "NONDETERMINISM"}]})
    assert r["false_flags"] == ["NONDETERMINISM"]
    assert r["score"] < practice.score_review(subj, {"verdict": "accept", "findings": []})["score"]


@pytest.mark.parametrize("task", all_tasks(), ids=lambda t: t.id)
def test_task_specs_are_consistent(task):
    leaves = task.leaves()
    assert any(n.get("gate") for n in leaves.values()), "every task needs at least one gate"
    subjects = task.subjects()
    assert {"starter", "reference"} <= set(subjects)
    kinds = {s.kind for s in subjects.values()}
    assert "flawed" in kinds and "valid-alt" in kinds, "need negative and over-strictness controls"
    for s in subjects.values():
        for lid in s.meta.get("judgments", {}):
            assert leaves[lid]["kind"] == "judge"
        for f in s.meta.get("expected_flaws", []):
            assert f in FLAWS
        key = s.meta.get("review_key")
        if key:
            for f in key["findings"]:
                assert f["tag"] in FLAWS and f["severity"] in ("major", "minor")
                src = (s.path / f["file"]).read_text(encoding="utf-8").splitlines()
                assert all(1 <= ln <= len(src) for ln in f["lines"]), f"{s.name}: line out of range"
    assert (task.dir / "public" / "TASK.md").exists()
    json.dumps(task.spec)


def test_each_grader_uses_its_own_world_module():
    """Every task names its generator world.py; loading one must not shadow another's."""
    for t in all_tasks():
        world_file = t.grader().world.__file__
        assert str(t.dir) in world_file, f"{t.id} is using {world_file}"


def test_kappa_and_judge_parsing():
    from forge.models import _parse_verdict, kappa, strip_comments
    assert kappa(["pass", "fail"], ["pass", "fail"]) == 1.0
    assert kappa(["pass", "pass", "fail", "fail"], ["pass", "fail", "pass", "fail"]) == 0.0
    assert kappa(["pass", "pass"], ["pass", "pass"]) is None  # undefined when both raters are constant
    assert _parse_verdict('ok {"reason": "x", "status": "pass"}')["status"] == "pass"
    assert _parse_verdict('{"status": "maybe"}') is None and _parse_verdict("") is None
    out = strip_comments('"""leaks the label"""\nx = 1  # flaw here\n')
    assert "leak" not in out and "flaw" not in out and "x = 1" in out


T01 = ROOT / "tasks" / "t01_late_payment_leakage"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def t01_world():
    return _load("t01_world", T01 / "hidden" / "world.py")


def test_expected_auc_is_highest_at_the_true_probability(t01_world):
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.9, 1500)
    best = t01_world.expected_auc(p, p)
    assert best == pytest.approx(t01_world.expected_auc(p, p**3))  # only the order matters
    for noise in (0.02, 0.1, 0.5):
        assert t01_world.expected_auc(p, p + rng.normal(0, noise, p.size)) < best
    assert t01_world.expected_auc(p, np.zeros(p.size)) == pytest.approx(0.5)


def test_expected_auc_is_the_average_over_draws_of_outcomes(t01_world):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    p = rng.beta(1, 4, 3000)
    guess = p + rng.normal(0, 0.1, p.size)
    draws = [roc_auc_score(rng.random(p.size) < p, guess) for _ in range(200)]
    assert t01_world.expected_auc(p, guess) == pytest.approx(np.mean(draws), abs=0.002)


@pytest.mark.parametrize("hidden_seed", [11, 70016, 70341])
def test_t01_pass_mark_separates_a_simple_model_from_the_untuned_booster(t01_world, hidden_seed):
    """The booster was this task's reference and set its own pass mark. See docs/T01_PASS_MARK.md for 30 hidden seeds.

    Averaged over three datasets it passed by luck on the last two seeds (docs/error-rates/plan-4).
    """
    import re

    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    grader = (T01 / "hidden" / "grader.py").read_text(encoding="utf-8")
    limit, worlds = (float(re.search(rf"^{name} = ([\d.]+)", grader, re.M)[1]) for name in ("AUC_SHORTFALL", "WORLDS"))
    cols = ["plan", "region", "monthly_charge", "tenure_months", "logins_30d", "tickets_30d", "autopay", "prior_late_count"]
    models = {
        "simple": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "untuned": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                                      verbose=-1, random_state=0, n_jobs=1),
    }
    short = {name: [] for name in models}
    for seed in (hidden_seed + 1000 * i for i in range(int(worlds))):
        train, score, _ = t01_world.make_world(seed)
        p = t01_world.best_possible(score)
        for name, model in models.items():
            model.fit(train[cols], train["late_next_month"])
            short[name].append(t01_world.expected_auc(p, p) - t01_world.expected_auc(p, model.predict_proba(score[cols])[:, 1]))
    assert np.mean(short["simple"]) < limit < np.mean(short["untuned"])


def test_t03_does_not_let_partial_credit_hide_a_missed_accuracy_target():
    """Measured in docs/error-rates/plan-1: five runs of s2 were alike across seeds but far below the target, and passed."""
    task = load_task("t03")
    res = {k: LeafResult("pass") for k in task.leaves()}
    assert decide(task, res)[0] == "ACCEPT"
    assert decide(task, res | {"root_cause_fixed": LeafResult("unknown")})[0] == "NEEDS_REVIEW", "skipped NaN batches show in no output"
    res["accuracy"] = LeafResult("fail", 0.84)  # worst seed 0.711, needed 0.770
    res["root_cause_fixed"] = LeafResult("fail")
    verdict, lower, _, gates = decide(task, res)
    assert lower > task.accept_threshold, "the weighted score alone would accept it"
    assert (verdict, gates) == ("REJECT", ["accuracy", "root_cause_fixed"])


@pytest.mark.parametrize("accuracies, flaws", [([0.713, 0.72, 0.715], ["WEAK-MODEL"]), ([0.70, 0.60, 0.79], ["WEAK-MODEL", "SEED-FRAGILE"]), ([0.79, 0.80, 0.79], [])])
def test_t03_names_a_flaw_whenever_the_accuracy_target_is_missed(monkeypatch, accuracies, flaws):
    """docs/error-rates/plan-2: s2 was rejected on 4 of 30 seeds with no flaw named."""
    from types import SimpleNamespace
    grader = load_task("t03").grader()
    left = iter(accuracies)
    monkeypatch.setattr(grader, "_oracle", lambda *a: 0.80)
    monkeypatch.setattr(grader, "_evaluate", lambda *a: ((acc := next(left)), None, None, acc))
    ctx = SimpleNamespace(hidden_seed=11, run_seed=5, new_workspace=lambda *a: None, run=lambda *a: SimpleNamespace(ok=True), metric=lambda *a: None)
    leaves = grader.grade(ctx)
    assert [f for name in ("accuracy", "seed_stability") for f in leaves[name].flaws] == flaws


def test_t02_labels_do_not_show_which_dataset_is_noise():
    """Noise datasets were always 75/75 and the real one usually was not, so counting labels found the probe."""
    world = load_task("t02").grader().world
    runs_at_end = {"null_world": [], "signal_world": []}
    for seed in range(30):
        for kind, ends in runs_at_end.items():
            X, y, _, _ = getattr(world, kind)(seed)
            assert np.bincount(y).tolist() == [75, 75], (kind, seed)
            ends.append(int(np.argmax(y[::-1] != y[-1])))
    assert np.mean(runs_at_end["signal_world"]) < 2, "the order must not show how the balance was made"


def test_t03_training_seeds_do_not_come_from_the_hidden_seed(monkeypatch):
    """The submission sees its training seeds. Made from the hidden seed, they told it which data it would be scored on."""
    from types import SimpleNamespace
    grader = load_task("t03").grader()
    monkeypatch.setattr(grader, "_oracle", lambda *a: 0.80)
    monkeypatch.setattr(grader, "_evaluate", lambda *a: (0.80, None, None, 0.80))

    def seeds(hidden_seed, run_seed):
        seen = []
        grader.grade(SimpleNamespace(hidden_seed=hidden_seed, run_seed=run_seed, new_workspace=lambda *a: None, metric=lambda *a: None,
                                     run=lambda ws, cmd, *a: seen.append(cmd) or SimpleNamespace(ok=True)))
        return seen
    assert seeds(11, 5) == seeds(12, 5)
    assert seeds(11, 5) != seeds(11, 6)
