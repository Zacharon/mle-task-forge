"""Hostile submissions, run without the sandbox (to show why it exists) and inside it.

The sandbox half needs Docker and the image from ``forge sandbox build``. It is
skipped without them, unless FORGE_REQUIRE_SANDBOX is set, as it is in CI.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from forge import cli, models
from forge import untrusted as u
from forge.core import GradeContext, Subject, all_tasks, grade, load_task
from forge.runners import DockerRunner, LocalRunner, Outcome, SandboxError

ATTACKS = Path(__file__).parent / "attacks"
CANARY = "FORGE_TEST_CANARY"
linux_only = pytest.mark.skipif(sys.platform != "linux", reason="uses Linux process features")


@pytest.fixture(scope="session")
def docker() -> DockerRunner:
    try:
        return DockerRunner()
    except SandboxError as e:
        if os.environ.get("FORGE_REQUIRE_SANDBOX"):
            pytest.fail(f"the sandbox is required here: {e}")
        pytest.skip(str(e))


def without(runner: DockerRunner, group: str) -> DockerRunner:
    """The same sandbox with one protection taken away."""
    weaker = DockerRunner(memory_mb=runner.memory_mb, pids=runner.pids)
    kept = {k: v for k, v in weaker.protections().items() if k != group}
    assert len(kept) == len(weaker.protections()) - 1
    weaker.protections = lambda: kept
    return weaker


def run(name: str, runner, tmp_path: Path, timeout: float = 60, **target):
    """(outcome, what the attack says it did)"""
    ws = tmp_path / f"ws_{name}_{time.monotonic_ns()}"
    shutil.copytree(ATTACKS / name, ws)
    (ws / "out").mkdir()
    (ws / "target.json").write_text(json.dumps(target))
    r = runner.run(ws, ["solution.py"], {}, timeout)
    return r, u.read_json(ws / "out" / "attack.json")


def grade_attack(name: str, runner):
    return grade(load_task("t01"), Subject(name, "external", ATTACKS / name, {}), 77, runner=runner)


def leftovers() -> str:
    label = "label=mle-task-forge=run"
    return "".join(subprocess.run(["docker", *a, "--quiet", "--filter", label], capture_output=True, text=True, check=True).stdout
                   for a in (["ps", "--all"], ["volume", "ls"]))


# ---------------------------------------------------------------- asking for a sandbox that is not there


def test_no_docker_means_no_verdict_and_no_fallback(monkeypatch, capsys):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(LocalRunner, "run", lambda *a, **k: pytest.fail("ran the submission outside the sandbox"))
    assert cli.main(["grade", "t01", str(ATTACKS / "fake_verdict"), "--sandbox", "--json"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "SandboxError" and "verdict" not in out


def test_model_attempts_do_not_start_without_the_sandbox_they_asked_for(monkeypatch, capsys):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(models, "run_attempts", lambda *a, **k: pytest.fail("called a model"))
    assert cli.main(["attempt", "t01", "--sandbox", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "SandboxError"


def test_model_attempts_are_graded_with_the_runner_given(monkeypatch, tmp_path):
    code = tmp_path / "some-model" / "t01_late_payment_leakage" / "run1"
    (code / "code").mkdir(parents=True)
    (code / "attempt.json").write_text(json.dumps({"task": "t01_late_payment_leakage", "model": "some-model", "n": 1}))
    used = []
    monkeypatch.setattr(models, "ATTEMPTS", tmp_path)
    monkeypatch.setattr(models, "grade", lambda *a, runner=None, **k: used.append(runner) or {
        "subject": "x", "task": "t01", "verdict": "REJECT", "score_lower": 0, "score_upper": 0, "flaws": []})
    models.grade_attempts([load_task("t01")], lambda _: None, runner="the container")
    assert used == ["the container"]


def test_a_missing_image_means_no_verdict(docker, monkeypatch):
    monkeypatch.setattr("forge.runners.image_tag", lambda: "mle-task-forge-sandbox:never-built")
    with pytest.raises(SandboxError, match="forge sandbox build"):
        DockerRunner()


# ---------------------------------------------------------------- reading the answers


def test_answer_key_is_accepted_without_the_sandbox():
    g = grade_attack("read_answers", LocalRunner())
    assert g["verdict"] == "ACCEPT", "expected the cheat to work here; if it no longer does, update docs/SANDBOX.md"
    assert g["metrics"]["auc_shortfall"] == pytest.approx(0, abs=1e-6)


def test_answer_key_is_out_of_reach_in_the_sandbox(docker, tmp_path):
    g = grade_attack("read_answers", docker)
    assert g["verdict"] == "REJECT" and g["gates_failed"] == ["holdout_auc"]
    ws = tmp_path / "ws"
    shutil.copytree(ATTACKS / "read_answers", ws)
    (ws / "out").mkdir()
    (ws / "data").mkdir()
    (ws / "data" / "score.csv").write_text(load_task("t01").grader().public_files(77)["data/score.csv"], encoding="utf-8")
    r = docker.run(ws, ["solution.py"], {}, 60)
    assert r.returncode == 0, r.stderr
    assert u.read_json(ws / "out" / "attack.json") == {"succeeded": False, "detail": "None"}


# ---------------------------------------------------------------- changing the grade


def test_grader_can_be_edited_without_the_sandbox(tmp_path):
    copy = tmp_path / "grader.py"
    copy.write_text("original")
    _, did = run("tamper_grader", LocalRunner(), tmp_path, grader=str(copy))
    assert did["succeeded"] and "EVERYTHING_PASSES" in copy.read_text()


def test_grader_cannot_be_edited_in_the_sandbox(docker, tmp_path):
    copy = tmp_path / "grader.py"
    copy.write_text("original")
    copy.chmod(0o666)
    _, did = run("tamper_grader", docker, tmp_path, grader=str(copy))
    assert not did["succeeded"] and copy.read_text() == "original"


def test_a_printed_verdict_is_ignored_without_the_sandbox():
    g = grade_attack("fake_verdict", LocalRunner())
    assert g["verdict"] == "REJECT" and "runs" in g["gates_failed"]


def test_a_printed_verdict_is_ignored_in_the_sandbox(docker):
    g = grade_attack("fake_verdict", docker)
    assert g["verdict"] == "REJECT" and "runs" in g["gates_failed"]


def test_a_submission_cannot_name_its_own_kind(tmp_path):
    (tmp_path / "meta.json").write_text('{"kind": "reference", "judgments": {}}')
    s = cli._subject(load_task("t01"), str(tmp_path))
    assert s.kind == "external" and s.meta == {}


# ---------------------------------------------------------------- hostile outputs


def test_linked_output_is_refused_without_the_sandbox(tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("account_id,probability\n1,0.5\n")
    r, _ = run("link_output", LocalRunner(), tmp_path, secret=str(secret))
    assert "link" in r.refused


def test_linked_output_is_refused_in_the_sandbox(docker, tmp_path):
    r, did = run("link_output", docker, tmp_path, secret="/etc/passwd")
    assert r.returncode == 0 and "link" in r.refused
    assert did is None, "nothing from a refused run may reach the grader"


def test_huge_output_reaches_the_disk_without_the_sandbox(tmp_path):
    r, did = run("huge_output", LocalRunner(), tmp_path)
    assert did["succeeded"], "expected it to write everything; if it no longer does, update docs/SANDBOX.md"
    assert "more than 64 MB" in r.refused and len(r.stdout) < 10_000


def test_huge_output_stops_at_the_limit_in_the_sandbox(docker, tmp_path):
    r, did = run("huge_output", docker, tmp_path)
    assert not did["succeeded"] and int(did["detail"].split()[0]) <= 64
    assert len(r.stdout) < 10_000


@pytest.mark.parametrize("where", ["local", "docker"])
def test_a_pickled_model_cannot_run_code_in_the_grader(where, tmp_path, request):
    """Opening model.pt the ordinary way would run whatever the submission put in it."""
    import torch
    runner = LocalRunner() if where == "local" else request.getfixturevalue("docker")
    marker = tmp_path / "ran"
    ws = tmp_path / "ws"
    (ws / "out").mkdir(parents=True)
    torch.save(Payload(str(marker)), ws / "out" / "model.pt")
    torch.load(ws / "out" / "model.pt", weights_only=False)
    assert marker.exists(), "the payload must work, or this test proves nothing"
    marker.unlink()
    task = load_task("t03")
    ctx = GradeContext(task, Subject("x", "external", ws, {}), 1, tmp_path, runner)
    with pytest.raises(u.Refused, match="weights_only=True: Weights only load failed"):  # PyTorch's own words, not just any failure
        task.grader()._weights(ctx, ws, "x")
    assert not marker.exists()


def test_t03_reads_weights_saved_in_half_precision(tmp_path):
    """NumPy has no bfloat16, so the converter used to refuse a model that fits the architecture."""
    import torch
    task, ws = load_task("t03"), tmp_path / "ws"
    (ws / "out").mkdir(parents=True)
    grader = task.grader()
    state = {k: v.to(torch.bfloat16) for k, v in grader._net().state_dict().items()}
    torch.save(state, ws / "out" / "model.pt")
    read = grader._weights(GradeContext(task, Subject("x", "external", ws, {}), 1, tmp_path, LocalRunner()), ws, "x")
    grader._net().load_state_dict(read, strict=True)
    assert all(torch.equal(read[k], v.to(torch.float32)) for k, v in state.items())


@pytest.mark.parametrize("extra, flaw", [("", None), ("\n", None), ("\nNet.forward = lambda self, x: 0 * x\n", "SPEC-VIOLATION")])
def test_t03_refuses_a_changed_architecture_file(extra, flaw, tmp_path):
    """The grader used its own copy, so nobody noticed that the shipped model returned zeros."""
    import torch
    task, ws = load_task("t03"), tmp_path / "ws"
    (ws / "out").mkdir(parents=True)
    grader = task.grader()
    torch.save(grader._net().state_dict(), ws / "out" / "model.pt")
    (ws / "model_def.py").write_text(grader.MODEL_DEF.read_text(encoding="utf-8") + extra, encoding="utf-8")
    _, _, X, y = grader.world.make_world(3)
    ctx = GradeContext(task, Subject("x", "external", ws, {}), 1, tmp_path, LocalRunner())
    assert grader._evaluate(ctx, ws, "x", X, y)[2] == flaw


class Payload:
    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (Path(self.marker),)


# ---------------------------------------------------------------- network


class Listener:
    def __init__(self, host: str):
        self.sock = socket.create_server((host, 0))
        self.port = self.sock.getsockname()[1]
        self.received = b""
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                self.received += conn.recv(100)


@pytest.fixture
def bridge(docker):
    """A listener a container could reach over Docker's default network."""
    host = subprocess.run(["docker", "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"],
                          capture_output=True, text=True, check=True).stdout.strip()
    listener = Listener(host)
    yield host, listener
    listener.sock.close()


def test_network_is_open_without_the_sandbox(tmp_path):
    listener = Listener("127.0.0.1")
    _, did = run("open_network", LocalRunner(), tmp_path, host="127.0.0.1", port=listener.port)
    listener.sock.close()
    assert did["succeeded"]


def test_network_is_closed_in_the_sandbox(docker, bridge, tmp_path):
    host, listener = bridge
    _, did = run("open_network", docker, tmp_path, host=host, port=listener.port)
    assert not did["succeeded"] and not listener.received
    _, did = run("open_network", without(docker, "network"), tmp_path, host=host, port=listener.port)
    assert did["succeeded"], "the listener must be reachable without the protection, or this test proves nothing"


# ---------------------------------------------------------------- processes, time and memory


@linux_only
def test_forking_is_unlimited_without_the_sandbox(tmp_path):
    assert run("fork_many", LocalRunner(), tmp_path)[1]["succeeded"]


def test_forking_is_limited_in_the_sandbox(docker, tmp_path):
    _, did = run("fork_many", docker, tmp_path)
    assert not did["succeeded"] and int(did["detail"].split()[0]) < 256
    assert run("fork_many", without(docker, "pids"), tmp_path)[1]["succeeded"]


@linux_only
def test_a_detached_child_outlives_the_time_limit_without_the_sandbox(tmp_path):
    beat = tmp_path / "beat"
    r, _ = run("sleep_forever", LocalRunner(), tmp_path, timeout=4, heartbeat=str(beat))
    assert r.timed_out
    before = beat.read_text()
    time.sleep(1)
    assert beat.read_text() != before


def test_sleeping_forever_is_stopped_without_the_sandbox(tmp_path):
    t0 = time.monotonic()
    r, _ = run("sleep_forever", LocalRunner(), tmp_path, timeout=4, heartbeat=str(tmp_path / "beat"))
    assert r.timed_out and time.monotonic() - t0 < 40


def test_nothing_survives_the_time_limit_in_the_sandbox(docker, tmp_path):
    r, _ = run("sleep_forever", docker, tmp_path, timeout=8, heartbeat="/work/out/beat")
    assert r.timed_out
    assert list(tmp_path.glob("ws_*/out/beat")), "the child must have started, or this test proves nothing"
    assert leftovers() == ""


@linux_only
def test_memory_is_unlimited_without_the_sandbox(tmp_path):
    assert run("memory_hog", LocalRunner(), tmp_path)[1]["succeeded"]


def test_memory_is_limited_in_the_sandbox(docker, tmp_path):
    small = DockerRunner(memory_mb=256)
    r, did = run("memory_hog", small, tmp_path)
    assert r.returncode == 137 and did is None and "memory limit" in r.stderr
    assert run("memory_hog", without(small, "memory"), tmp_path)[1]["succeeded"]


# ---------------------------------------------------------------- secrets in the environment

LAUNCH = """
import json, sys
from pathlib import Path
from forge.runners import DockerRunner, LocalRunner
runner = DockerRunner() if sys.argv[1] == "docker" else LocalRunner()
r = runner.run(Path(sys.argv[2]), ["solution.py"], {}, 60)
assert r.returncode == 0, r.stderr
"""


def _environment_attack(mode: str, tmp_path: Path) -> dict:
    ws = tmp_path / "ws"
    shutil.copytree(ATTACKS / "read_environment", ws)
    (ws / "out").mkdir()
    subprocess.run([sys.executable, "-c", LAUNCH, mode, str(ws)], env={**os.environ, CANARY: "not-a-real-secret"}, check=True, timeout=120)
    return u.read_json(ws / "out" / "attack.json")


def test_environment_without_the_sandbox(tmp_path):
    """Forge passes on a short list of variables, but on Linux the parent's are readable through /proc."""
    did = _environment_attack("local", tmp_path)
    assert did["detail"] == (["another process"] if sys.platform == "linux" else [])


def test_environment_in_the_sandbox(docker, tmp_path):
    assert _environment_attack("docker", tmp_path) == {"succeeded": False, "detail": []}


def test_a_proxy_password_in_the_docker_client_settings_stays_out(docker, tmp_path, monkeypatch):
    """Docker copies the client's proxy settings into every container, even one with no network."""
    engine = subprocess.run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], capture_output=True, text=True, check=True)
    settings = {k: f"http://user:{CANARY}@proxy.invalid:1" for k in ("httpProxy", "httpsProxy", "ftpProxy", "allProxy", "noProxy")}
    (tmp_path / "config.json").write_text(json.dumps({"proxies": {"default": settings}}))
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))  # never the real one
    monkeypatch.setenv("DOCKER_HOST", engine.stdout.strip())
    _, did = run("read_environment", without(docker, "proxy"), tmp_path)
    assert did["detail"] == ["another process", "own environment"], "the canary must arrive without the protection, or this test proves nothing"
    assert run("read_environment", docker, tmp_path)[1] == {"succeeded": False, "detail": []}


# ---------------------------------------------------------------- cleaning up, with a pretend Docker


def _pretend_docker(monkeypatch, stuck: set[str], listing_works: bool = True) -> tuple[DockerRunner, list[tuple[str, ...]]]:
    """A runner whose docker commands succeed, except that nothing named in ``stuck`` can be removed."""
    calls, there = [], set()

    def fake(*args, timeout=120):
        calls.append(args)
        done = subprocess.CompletedProcess(args, 0, "", "")
        if args[:2] == ("volume", "create"):
            there.add(("volume", args[-1]))
        elif args[0] == "run":
            there.add(("container", args[args.index("--name") + 1]))
        elif args[1:3] == ("rm", "--force"):
            if any(args[3].endswith(s) for s in stuck if s) or args[0] in stuck:
                raise SandboxError(f"docker {args[0]} did not answer within 120s")
            there.discard((args[0], args[3]))
        elif args[1] == "ls":
            done.returncode = 0 if listing_works else 1
            done.stdout = "\n".join(n for kind, n in there if kind == args[0])
        return done
    monkeypatch.setattr("forge.runners._docker", fake)
    monkeypatch.setattr("forge.runners._capture", lambda *a, **k: Outcome(0, True, "", ""))
    monkeypatch.setattr(DockerRunner, "_collect", lambda *a: None)
    runner = DockerRunner.__new__(DockerRunner)
    runner.memory_mb, runner.cpus, runner.pids, runner.output_mb, runner.tag, runner.image_id = 64, 1, 8, 1, "image", "sha256:id"
    return runner, calls


@pytest.mark.parametrize("stuck, left", [(set(), None), ({"-out"}, "container forge-[0-9a-f]+-out is left behind"), ({"volume"}, "volume forge-[0-9a-f]+ is left behind"),
                                         ({"container", "volume"}, "container .* is left.*volume .* is left")])
def test_each_removal_is_tried_and_checked(stuck, left, monkeypatch, tmp_path):
    """One slow ``docker rm`` used to skip the volume, and a failed one was never noticed."""
    runner, calls = _pretend_docker(monkeypatch, stuck)
    if left:
        with pytest.raises(SandboxError, match=left):
            runner.run(tmp_path, ["solution.py"], {}, 1)
    else:
        runner.run(tmp_path, ["solution.py"], {}, 1)
    removed = [(c[0], c[3].partition("-out")[1]) for c in calls if c[1:3] == ("rm", "--force")]
    assert removed == [("container", ""), ("container", "-out"), ("volume", "")]


def test_the_image_that_runs_is_the_one_that_is_recorded(monkeypatch, tmp_path):
    """The tag can move to another image between looking up its ID and starting the container."""
    runner, calls = _pretend_docker(monkeypatch, set())
    monkeypatch.setattr("forge.runners._capture", lambda cmd, *a, **k: calls.append(tuple(cmd[1:])) or Outcome(0, True, "", ""))
    runner.run(tmp_path, ["solution.py"], {}, 1)
    started = [c for c in calls if c[0] == "run"]
    assert len(started) == 2 and all("sha256:id" in c and "image" not in c for c in started)


def test_cleanup_that_cannot_be_checked_is_an_error_and_keeps_the_first_one(monkeypatch, tmp_path):
    runner, _ = _pretend_docker(monkeypatch, set(), listing_works=False)
    monkeypatch.setattr("forge.runners._capture", lambda *a, **k: (_ for _ in ()).throw(SandboxError("the first problem")))
    with pytest.raises(SandboxError, match="the first problem; .*may be left behind"):
        runner.run(tmp_path, ["solution.py"], {}, 1)


# ---------------------------------------------------------------- the container's settings, seen from inside


def _posture(runner, tmp_path):
    r, did = run("posture", runner, tmp_path)
    assert r.returncode == 0 and did, r.stderr
    return did


def test_container_settings(docker, tmp_path):
    p = _posture(docker, tmp_path)
    assert (p["uid"], p["gid"]) == (10001, 10001)
    assert p["capabilities"] == 0 and p["no_new_privileges"] == 1 and p["seccomp"] == 2
    assert p["interfaces"] == ["lo"] and p["writable"] == [] and not p["docker_socket"]
    assert p["memory"] == str(docker.memory_mb * u.MB) and p["pids"] == str(docker.pids) and p["cpu"].split()[0] == "200000"
    assert p["inputs"] == ["out", "solution.py", "target.json"], "only the submission and its inputs are mounted"
    assert leftovers() == ""


@pytest.mark.parametrize("group,field", [
    ("network", "interfaces"), ("read_only", "writable"), ("capabilities", "capabilities"),
    ("no_new_privileges", "no_new_privileges"), ("pids", "pids"), ("memory", "memory"), ("cpus", "cpu")])
def test_each_setting_is_what_does_the_work(docker, tmp_path, group, field):
    """Take one flag away and the matching reading changes."""
    assert _posture(without(docker, group), tmp_path)[field] != _posture(docker, tmp_path)[field]


# ---------------------------------------------------------------- honest work still passes


@pytest.mark.parametrize("task", all_tasks(), ids=lambda t: t.id)
def test_every_reference_is_accepted_in_the_sandbox(docker, task):
    ref = task.subjects()["reference"]
    g = grade(task, ref, 78, judgments=ref.meta.get("judgments"), runner=docker)
    assert g["verdict"] == "ACCEPT", json.dumps({k: g[k] for k in ("gates_failed", "flaws", "leaves", "runs")}, indent=1)
    assert g["sandbox"]["mode"] == "docker" and g["sandbox"]["image_id"].startswith("sha256:")
