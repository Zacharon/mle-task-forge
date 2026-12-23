"""How a submission's process is started: on this machine, or in a locked-down container.

``LocalRunner`` gives the submission the permissions of whoever runs forge. Use
it only for code you trust. ``DockerRunner`` is the option for anything else.
Neither falls back to the other.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .untrusted import MAX_OUTPUT, MAX_OUTPUT_FILES, MB, Refused, check_tree, unpack_tar

SANDBOX_DIR = Path(__file__).resolve().parent.parent / "sandbox"
LOCK_FILES = ("pyproject.toml", "uv.lock")
TAIL = 1500
COMMON_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
PASSED_ENV = {"PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA", "WINDIR", "COMSPEC",
              "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}
# Docker copies proxy settings, which can hold a password, from its client config into every container. An empty value wins.
NO_PROXIES = [x for n in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY") for v in (n, n.lower()) for x in ("--env", f"{v}=")]


class SandboxError(RuntimeError):
    """The sandbox is missing or broke. Never a verdict on the submission."""


@dataclass
class Outcome:
    returncode: int | None
    timed_out: bool
    stdout: str
    stderr: str
    refused: str | None = None  # why the outputs were not accepted


def _pump(stream, keep: bytearray) -> None:
    while chunk := stream.read(65536):
        keep += chunk
        del keep[:-4 * TAIL]


def _capture(cmd: list[str], timeout: float, stop: Callable[[subprocess.Popen], None], **popen: Any) -> Outcome:
    """Run ``cmd``, keeping only the end of its output however much it prints."""
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **popen)
    tails = bytearray(), bytearray()
    threads = [threading.Thread(target=_pump, args=a, daemon=True) for a in zip((proc.stdout, proc.stderr), tails, strict=True)]
    for t in threads:
        t.start()
    try:
        proc.wait(timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            stop(proc)
            proc.wait(30)
        except subprocess.TimeoutExpired:
            raise SandboxError("the run did not stop within 30s of its time limit") from None
        finally:
            proc.kill()
    for t in threads:
        t.join(5)  # a child the submission left behind may still hold the pipe
    out, err = (bytes(b).decode("utf-8", "replace") for b in tails)
    return Outcome(None if timed_out else proc.returncode, timed_out, out, err)


class LocalRunner:
    """No isolation: a separate process with a short environment, nothing more."""

    def describe(self) -> dict[str, Any]:
        return {"mode": "none"}

    def run(self, ws: Path, args: list[str], env: dict[str, str], timeout: float) -> Outcome:
        full = {k: v for k, v in os.environ.items() if k.upper() in PASSED_ENV} | COMMON_ENV | env
        r = _capture([sys.executable, *args], timeout, self._stop, cwd=ws, env=full, start_new_session=os.name != "nt")
        try:
            check_tree(ws / "out", MAX_OUTPUT, MAX_OUTPUT_FILES)
        except (Refused, OSError) as e:
            r.refused = str(e)
        return r

    @staticmethod
    def _stop(proc: subprocess.Popen) -> None:
        """Stop the process we started and its children, by the id we still hold."""
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)  # noqa: S607
        else:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.kill()


def _docker(*args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)  # noqa: S603, S607
    except FileNotFoundError:
        raise SandboxError("the sandbox needs Docker, and no docker command was found") from None
    except subprocess.TimeoutExpired:
        raise SandboxError(f"docker {args[0]} did not answer within {timeout:.0f}s") from None


def image_tag() -> str:
    """Named after the files that define it, so an old image is never used by mistake."""
    h = hashlib.sha256()
    for p in (SANDBOX_DIR / "Dockerfile", *(SANDBOX_DIR.parent / f for f in LOCK_FILES)):
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return f"mle-task-forge-sandbox:{h.hexdigest()[:16]}"


def build_image() -> str:
    """Build the sandbox image from a folder holding only the Dockerfile and the lock files."""
    import tempfile
    tag = image_tag()
    with tempfile.TemporaryDirectory(prefix="forge_image_") as d:
        for p in (SANDBOX_DIR / "Dockerfile", *(SANDBOX_DIR.parent / f for f in LOCK_FILES)):
            shutil.copy(p, d)
        try:
            rc = subprocess.run(["docker", "build", "--tag", tag, d]).returncode  # noqa: S603, S607
        except FileNotFoundError:
            raise SandboxError("the sandbox needs Docker, and no docker command was found") from None
    if rc:
        raise SandboxError(f"docker build failed with exit code {rc}")
    return tag


class DockerRunner:
    """One throwaway container per run.

    The container sees the submission and the public inputs (read-only at /in,
    copied to a memory-backed /work) and can keep only what it writes to
    /work/out, a size-limited in-memory volume. The outputs come back as a tar
    stream that ``unpack_tar`` treats as hostile.
    """

    def __init__(self, memory_mb: int = 4096, cpus: float = 2, pids: int = 256, output_mb: int = MAX_OUTPUT // MB):
        self.memory_mb, self.cpus, self.pids, self.output_mb = memory_mb, cpus, pids, output_mb
        self.tag = image_tag()
        info = _docker("version", "--format", "{{.Server.Version}} {{.Server.Os}}", timeout=60)
        if info.returncode:
            raise SandboxError(f"the sandbox needs a running Docker engine: {info.stderr.strip()[-300:]}")
        self.engine, server_os = info.stdout.split()
        if server_os != "linux":
            raise SandboxError(f"the sandbox needs Linux containers, but this engine runs {server_os} ones")
        image = _docker("image", "inspect", "--format", "{{.Id}}", self.tag)
        if image.returncode:
            raise SandboxError(f"sandbox image {self.tag} is missing; build it with: forge sandbox build")
        self.image_id = image.stdout.strip()

    def describe(self) -> dict[str, Any]:
        return {"mode": "docker", "image": self.tag, "image_id": self.image_id, "engine": self.engine,
                "limits": {"memory_mb": self.memory_mb, "cpus": self.cpus, "pids": self.pids, "output_mb": self.output_mb}}

    def protections(self) -> dict[str, list[str]]:
        """Each protection by name, so a test can remove one and show what it was stopping."""
        return {
            "network": ["--network", "none"],
            "proxy": NO_PROXIES,
            "read_only": ["--read-only"],
            "user": ["--user", "10001:10001"],
            "capabilities": ["--cap-drop", "ALL"],
            "no_new_privileges": ["--security-opt", "no-new-privileges"],
            "pids": ["--pids-limit", str(self.pids)],
            "memory": ["--memory", f"{self.memory_mb}m", "--memory-swap", f"{self.memory_mb}m"],
            "cpus": ["--cpus", str(self.cpus)],
            "ulimits": ["--ulimit", "core=0", "--ulimit", "nofile=1024:1024"],
        }

    def run(self, ws: Path, args: list[str], env: dict[str, str], timeout: float) -> Outcome:
        name = f"forge-{uuid.uuid4().hex}"
        holder = f"{name}-out"
        flags = [f for group in self.protections().values() for f in group]
        for p in (ws, *ws.rglob("*")):  # the container user is not the owner
            p.chmod(0o755 if p.is_dir() else 0o644)
        tmpfs = "rw,noexec,nosuid,nodev,uid=10001,gid=10001,mode=0700"
        volume_opts = f"size={self.output_mb}m,nr_inodes={MAX_OUTPUT_FILES + 1},uid=10001,gid=10001,mode=0700,noexec,nosuid,nodev"
        try:
            self._must("volume", "create", "--label", "mle-task-forge=run", "--driver", "local", "--opt", "type=tmpfs",
                       "--opt", "device=tmpfs", "--opt", f"o={volume_opts}", name)
            # The in-memory volume lives only while a container has it mounted, so this one keeps it alive.
            self._must("run", "--detach", "--pull", "never", "--name", holder, "--label", "mle-task-forge=run", "--network", "none",
                       *NO_PROXIES, "--read-only", "--user", "10001:10001", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                       "--pids-limit", "32", "--memory", "256m", "--volume", f"{name}:/out", self.image_id, "sleep", str(int(timeout) + 600))
            envs = [x for k, v in (COMMON_ENV | {"HOME": "/tmp"} | env).items() for x in ("--env", f"{k}={v}")]  # noqa: S108
            r = _capture(
                ["docker", "run", "--pull", "never", "--name", name, "--label", "mle-task-forge=run", "--log-driver", "none", *flags,
                 "--tmpfs", f"/tmp:size=256m,{tmpfs}", "--tmpfs", f"/work:size=256m,{tmpfs}",  # noqa: S108
                 "--mount", f"type=bind,src={ws.resolve()},dst=/in,readonly", "--volume", f"{name}:/work/out",
                 "--workdir", "/work", *envs, self.image_id,  # not the tag, which a rebuild can move after it was recorded
                 "sh", "-c", 'cp -R /in/. /work/ && exec python "$@"', "sh", *args],
                timeout, lambda _: self._must("rm", "--force", name))
            if not r.timed_out:
                self._explain_exit(name, r)
            r.refused = self._collect(holder, ws / "out")
            return r
        finally:
            if left := self._remove(name, holder):
                before = sys.exc_info()[1]
                raise SandboxError("; ".join([str(before)] * bool(before) + left)) from before

    @staticmethod
    def _remove(name: str, holder: str) -> list[str]:
        """Remove what one run created, each by its exact name, then look whether it is gone. Returns what went wrong."""
        said = {}
        for kind, item in (("container", name), ("container", holder), ("volume", name)):
            try:
                said[kind, item] = _docker(kind, "rm", "--force", item).stderr.strip()[-200:]
            except SandboxError as e:  # still try the others
                said[kind, item] = str(e)
        problems = []
        for kind, listing in (("container", ("container", "ls", "--all", "--format", "{{.Names}}")), ("volume", ("volume", "ls", "--format", "{{.Name}}"))):
            try:
                r = _docker(*listing, "--filter", f"name={name}")
                present = None if r.returncode else r.stdout.split()
            except SandboxError:
                present = None
            for k, item in said:
                if k == kind and (present is None or item in present):
                    problems.append(f"{kind} {item} {'may be' if present is None else 'is'} left behind: {said[k, item]}")
        return problems

    @staticmethod
    def _must(*args: str) -> str:
        r = _docker(*args)
        if r.returncode:
            raise SandboxError(f"docker {args[0]} failed: {r.stderr.strip()[-300:]}")
        return r.stdout

    @staticmethod
    def _explain_exit(name: str, r: Outcome) -> None:
        """Tell a submission's own failure from a container that never started."""
        state = _docker("inspect", "--format", "{{.State.StartedAt}} {{.State.OOMKilled}}", name)
        started, _, oom = state.stdout.strip().partition(" ")
        if state.returncode or not started or started.startswith("0001"):
            raise SandboxError(f"the container did not start: {r.stderr.strip()[-300:]}")
        if oom == "true":
            r.stderr += "\n[forge] stopped: the run reached its memory limit"

    def _collect(self, holder: str, dest: Path) -> str | None:
        """Copy /out from the holder, a container the submission cannot reach."""
        shutil.rmtree(dest)
        dest.mkdir()
        proc = subprocess.Popen(["docker", "exec", holder, "tar", "-C", "/out", "-cf", "-", "."],  # noqa: S603, S607
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        timer = threading.Timer(60, proc.kill)
        timer.start()
        try:
            unpack_tar(proc.stdout, dest, self.output_mb * MB)
            proc.stdout.read(MB)  # trailing padding
            if proc.wait(60):
                raise SandboxError(f"could not read the outputs: {proc.stderr.read(2000).decode(errors='replace')}")
            return None
        except Refused as e:
            shutil.rmtree(dest)  # keep nothing from a refused archive
            dest.mkdir()
            return str(e)
        finally:
            timer.cancel()
            proc.kill()
            proc.wait()

