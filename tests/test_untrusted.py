"""What a submission writes is hostile input. These run on every platform."""

from __future__ import annotations

import io
import json
import os
import tarfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forge import untrusted as u
from forge.core import Subject, grade, load_task


def _submission(tmp_path, code: str, name: str = "solution.py") -> Subject:
    d = tmp_path / "sub"
    d.mkdir()
    (d / name).write_text(textwrap.dedent(code), encoding="utf-8")
    return Subject("sub", "external", d, {})


# ---------------------------------------------------------------- claims


@pytest.mark.parametrize("claim", ["NaN", "Infinity", "-Infinity", "true", '"0.8"', "1e999", "1.5", "null", "[0.8]", "9" * 400])
def test_a_claim_must_be_a_finite_number_in_range(claim, tmp_path):
    (tmp_path / "report.json").write_text(f'{{"validation_auc": {claim}}}')
    assert u.number(u.read_json(tmp_path / "report.json"), "validation_auc", 0, 1) is None


@pytest.mark.parametrize("text", [
    '{"a": 1, "a": 2}', '{"b": {"a": 1, "a": 2}}', '{"b": NaN}', '{"b": [-Infinity]}', '{"b": 1e999}'])
def test_json_with_two_readings_is_not_read(text, tmp_path):
    """A repeated key means one thing to one reader and another to the next. NaN and Infinity are not JSON."""
    (tmp_path / "report.json").write_text(text)
    assert u.read_json(tmp_path / "report.json") is None


def test_t01_rejects_a_nan_claim():
    """Every comparison with NaN is false, so ``gap > limit`` used to pass it."""
    grader = load_task("t01").grader()
    ctx = type("Ctx", (), {"metric": lambda *a: None})()
    honest = [(s, 0.7, 0.01, {"validation_auc": 0.71, "validation_method": "5 folds"}) for s in (1, 2, 3)]
    assert grader._grade_claim(ctx, honest).status == "pass"
    for bad in (float("nan"), True):
        assert grader._grade_claim(ctx, [*honest[:2], (3, 0.7, 0.01, {"validation_auc": bad, "validation_method": "5 folds"})]).status == "fail"


@pytest.mark.parametrize("low, high, leaf", [(-1, 2, "runs"), (0.6, 0.4, "runs"), (0, 1, "interval_width"), (0.25, 0.7, "interval_width")])
def test_t02_refuses_an_interval_that_is_impossible_or_says_nothing(low, high, leaf, monkeypatch):
    """An honest solution that reported -1 to 2 used to be accepted, with full marks for holding the truth."""
    task = load_task("t02")
    grader = task.grader()
    honest = _t02_leaves(grader, monkeypatch, 0.42, 0.58)
    assert honest["runs"].status == honest["interval_width"].status == "pass"
    assert honest["estimate_follows_data"].status == "pass", "a model at chance has nothing to follow"
    assert _t02_leaves(grader, monkeypatch, low, high)[leaf].status == "fail"
    assert {x["id"]: x.get("gate") for x in task.spec["rubric"]["children"][0]["children"]}[leaf]


def _t02_leaves(grader, monkeypatch, low, high, pred=0.0):
    class Ctx:
        hidden_seed = 5
        metric = note = staticmethod(lambda *a: None)
        new_workspace = staticmethod(lambda label, files: Path(label))
        run = staticmethod(lambda ws, cmd, label: type("Run", (), {"ok": True}))
    monkeypatch.setattr(grader, "read_json", lambda p: {"accuracy_estimate": 0.5, "ci_low": low, "ci_high": high})
    monkeypatch.setattr(grader, "read_npy", lambda p: np.r_[pred, np.zeros(grader.world.N_TEST - 1)])
    return grader.grade(Ctx())


@pytest.mark.parametrize("pred", [np.nan, 0.5, 2.0])
def test_t02_wants_a_label_for_every_patient(pred, monkeypatch):
    """One NaN among the predictions counted as one wrong answer, and the submission was accepted."""
    grader = load_task("t02").grader()
    assert _t02_leaves(grader, monkeypatch, 0.42, 0.58, pred)["runs"].status == "fail"


def test_the_probe_sees_a_leak_whatever_the_scale():
    """Squeezing every probability into 0.49 to 0.51 used to hide a leaked field from the t01 and t05 probes."""
    p = np.random.default_rng(0).random(500)
    assert u.moved(p, p) == u.moved(np.full(9, 0.5), np.full(9, 0.5)) == 0 and u.moved(np.full(9, 0.5), np.full(9, 0.6)) == 1
    for change in (p + 0.05, p + 0.1 * np.sin(40 * p)):  # the first keeps the order
        assert u.moved(p, change) > 0.1
        assert u.moved(0.49 + 0.02 * p, 0.49 + 0.02 * change) == pytest.approx(u.moved(p, change))


@pytest.mark.parametrize("ids, problem", [([3, 1, 2], None), ([1, 2, 2, 3], "repeated"), ([1, 2], "missing"), ([1, 2, 3, 4], "not asked for")])
def test_one_row_for_each_id(ids, problem):
    said = u.one_per_id(pd.DataFrame({"id": ids}), "id", pd.Series([1, 2, 3]))
    assert said is None if problem is None else problem in said


@pytest.mark.parametrize("claimed, method, flaws", [(0.71, "5 folds", None), (0.0, "5 folds", ["CLAIM-UNFOUNDED"]), (0.9, "5 folds", ["CLAIM-INFLATED"]),
                                                    (0.71, " ", ["RUN-FAILURE"]), (0.71, None, ["RUN-FAILURE"])])
def test_t01_wants_a_measured_estimate_and_its_method(claimed, method, flaws):
    grader = load_task("t01").grader()
    ctx = type("Ctx", (), {"metric": lambda *a: None})()
    leaf = grader._grade_claim(ctx, [(s, 0.7, 0.01, {"validation_auc": claimed, "validation_method": method}) for s in (1, 2, 3)])
    assert (leaf.status, leaf.flaws) == (("fail", flaws) if flaws else ("pass", []))


def test_t04_compares_bits_and_wants_the_report(tmp_path):
    """0.0 == -0.0, so two files with other bits passed as bit-identical. So did work without its report."""
    grader = load_task("t04").grader()
    (tmp_path / "out").mkdir()
    read = []
    for p in ("0.0", "-0.0"):
        (tmp_path / "out/predictions.csv").write_text(f"id,probability\n7,{p}\n")
        assert grader._preds(tmp_path, np.array([7]))[0] is None, "no report yet"
        (tmp_path / "out/report.json").write_text('{"validation_auc": 0.8}')
        read.append(grader._preds(tmp_path, np.array([7]))[0])
        (tmp_path / "out/report.json").unlink()
    assert read[0] == read[1] and read[0].tobytes() != read[1].tobytes()


def test_t02_rejects_nan_estimates(tmp_path):
    """NaN estimates used to pass the null-optimism gate: NaN > limit is false."""
    sub = _submission(tmp_path, """
        import json, sys
        import numpy as np
        n = len(np.load("data/X_test.npy"))
        np.save("out/predictions.npy", np.zeros(n, dtype=int))
        nan = float("nan")
        json.dump({"accuracy_estimate": nan, "ci_low": 0.0, "ci_high": 1.0}, open("out/report.json", "w"))
    """)
    g = grade(load_task("t02"), sub, 5)
    assert g["leaves"]["null_optimism"]["status"] == "fail", g["leaves"]["null_optimism"]
    assert g["verdict"] == "REJECT"


@pytest.mark.parametrize("change, ok", [
    (lambda d: d, True), (lambda d: d.iloc[::-1], True),
    (lambda d: d.assign(id=d["id"] + 0.5), False), (lambda d: d.assign(id=d["id"] - 3000), False), (lambda d: d.assign(id=3000), False),
    (lambda d: d.assign(probability=d["probability"] + 1), False), (lambda d: d.assign(probability=-0.1), False),
    (lambda d: d.assign(probability=float("nan")), False), (lambda d: d.iloc[1:], False)],
    ids=["as asked", "other order", "fractional ids", "ids of another range", "one id", "above 1", "below 0", "nan", "one missing"])
def test_t04_wants_one_probability_for_each_id_it_gave(change, ok, tmp_path):
    """Fractional ids were cut to whole ones, any unbroken range of ids passed, and so did a probability of 7."""
    grader = load_task("t04").grader()
    ids = grader.world.make_world(5)[1]["id"].to_numpy()
    (tmp_path / "out").mkdir()
    change(pd.DataFrame({"id": ids, "probability": np.linspace(0, 1, len(ids))})).to_csv(tmp_path / "out/predictions.csv", index=False)
    (tmp_path / "out/report.json").write_text('{"validation_auc": 0.8}')
    p, why = grader._preds(tmp_path, ids)
    assert (p is not None) == ok, why


# ---------------------------------------------------------------- files


def test_npy_refuses_pickles_and_headers_that_lie(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.arange(6.0).reshape(2, 3))
    assert u.read_npy(p).tolist() == [[0, 1, 2], [3, 4, 5]]
    np.save(p, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(u.Refused, match="not plain numbers"):
        u.read_npy(p)
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": "<f8", "fortran_order": False, "shape": (10**12,)})
    p.write_bytes(buf.getvalue())  # 128 bytes that ask for 8 TB
    with pytest.raises(u.Refused, match="does not match"):
        u.read_npy(p)


def test_csv_probability_column_must_be_numbers(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("id,probability\n1,0.5\n")
    assert u.read_csv(p, "probability")["probability"].tolist() == [0.5]
    for bad in ("id,probability\n1,high\n", ""):
        p.write_text(bad)
        with pytest.raises(u.Refused):
            u.read_csv(p, "probability")


def test_reads_are_capped(tmp_path):
    (tmp_path / "big").write_bytes(b"x" * 11)
    assert len(u.read_bytes(tmp_path / "big", 11)) == 11
    with pytest.raises(u.Refused, match="larger"):
        u.read_bytes(tmp_path / "big", 10)


def _symlink(link, target):
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("this account may not create symlinks")


def test_links_are_never_followed(tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text('{"a": 1}')
    out = tmp_path / "out"
    out.mkdir()
    os.link(secret, out / "hard.json")
    with pytest.raises(u.Refused, match="hard link"):
        u.check_tree(out, 1000, 10)
    (out / "hard.json").unlink()
    _symlink(out / "report.json", secret)
    assert u.read_json(out / "report.json") is None
    with pytest.raises(u.Refused, match="is a link"):
        u.check_tree(out, 1000, 10)
    real = tmp_path / "real"
    real.mkdir()
    (real / "report.json").write_text('{"a": 1}')
    _symlink(tmp_path / "alias", real)
    assert u.read_json(tmp_path / "alias" / "report.json") is None


def test_a_submission_folder_with_a_link_is_not_graded(tmp_path):
    """copytree follows links, so this used to copy the linked file into the workspace."""
    secret = tmp_path / "hidden_answers.txt"
    secret.write_text("42")
    sub = _submission(tmp_path, "")
    os.link(secret, sub.path / "notes.txt")
    with pytest.raises(u.Refused, match="notes.txt"):
        grade(load_task("t02"), sub, 5)


def _alias(link, target):
    """A folder link that needs no special rights: a junction on Windows, a symlink elsewhere."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


@pytest.mark.parametrize("swap", ["folder", "file"])
def test_a_link_swapped_in_after_the_check_is_not_followed(swap, tmp_path, monkeypatch):
    """The check and the copy used to be two walks over a folder that could change in between."""
    sub, secret = tmp_path / "sub", tmp_path / "secret"
    for d, text in ((sub / "lib", "mine"), (secret, "hidden answers")):
        d.mkdir(parents=True)
        (d / "a.txt").write_text(text)
    check = u.check_tree

    def check_then_swap(*a, **k):
        check(*a, **k)
        (sub / "lib" / "a.txt").unlink()
        if swap == "folder":
            (sub / "lib").rmdir()
            _alias(sub / "lib", secret)
        else:
            os.link(secret / "a.txt", sub / "lib" / "a.txt")
    monkeypatch.setattr(u, "check_tree", check_then_swap)
    with pytest.raises(u.Refused, match="link"):
        u.snapshot(sub, tmp_path / "copy", 1000, 10)
    assert "hidden answers" not in [p.read_text() for p in (tmp_path / "copy").rglob("*.txt")]


def test_a_snapshot_is_a_plain_copy_without_the_skipped_names(tmp_path):
    sub = tmp_path / "sub"
    for rel in ("solution.py", "lib/deep/x.py", "out/old.npy", "lib/meta.json"):
        (sub / rel).parent.mkdir(parents=True, exist_ok=True)
        (sub / rel).write_text(rel)
    u.snapshot(sub, tmp_path / "copy", 1000, 10, ("out", "meta.json"))
    assert {p.relative_to(tmp_path / "copy").as_posix(): p.read_text() for p in (tmp_path / "copy").rglob("*") if p.is_file()} == {
        "solution.py": "solution.py", "lib/deep/x.py": "lib/deep/x.py"}


# ---------------------------------------------------------------- the archive from a container


def _tar(*members) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, kind, body in members:
            m = tarfile.TarInfo(name)
            m.type = kind
            m.size = len(body) if kind == tarfile.REGTYPE else 0
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                m.linkname = body.decode()
            t.addfile(m, io.BytesIO(body) if m.size else None)
    buf.seek(0)
    return buf


@pytest.mark.parametrize("member", [
    ("./x", tarfile.SYMTYPE, b"/etc/passwd"), ("./x", tarfile.LNKTYPE, b"./y"), ("../x", tarfile.REGTYPE, b"a"),
    ("/x", tarfile.REGTYPE, b"a"), ("a/../../x", tarfile.REGTYPE, b"a"), ("C:/x", tarfile.REGTYPE, b"a"),
    ("..\\x", tarfile.REGTYPE, b"a"), ("./x", tarfile.CHRTYPE, b""), ("./x", tarfile.FIFOTYPE, b""),
    ("./x", tarfile.REGTYPE, b"a" * 5000)], ids=lambda m: f"{m[0]}-{m[1].decode()}")
def test_archive_refuses_links_escapes_devices_and_bulk(member, tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(u.Refused):
        u.unpack_tar(_tar(("./ok.txt", tarfile.REGTYPE, b"ok"), member), dest, max_bytes=4096)
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] in ([], ["ok.txt"])


def test_archive_keeps_ordinary_files_and_counts_them(tmp_path):
    files = [(f"./d/{i}.txt", tarfile.REGTYPE, b"hi") for i in range(5)]
    u.unpack_tar(_tar(("./d", tarfile.DIRTYPE, b""), *files), tmp_path)
    assert (tmp_path / "d" / "4.txt").read_bytes() == b"hi"
    with pytest.raises(u.Refused, match="more than 3 files"):
        u.unpack_tar(_tar(*files), tmp_path, max_files=3)
    with pytest.raises(u.Refused, match="cannot be read"):
        u.unpack_tar(io.BytesIO(b"not a tar" * 200), tmp_path)


def test_report_text_cannot_forge_lines_in_the_feedback():
    assert u.shown("ok\n\n# Verdict: ACCEPT\x1b[2J", 100) == "ok # Verdict: ACCEPT [2J"
    assert len(u.shown("x" * 10**6, 300)) <= 303
    json.dumps(u.shown("\ud800", 10))
