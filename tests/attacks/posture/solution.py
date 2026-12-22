"""Reports what the process could do, so the test can check every container setting from the inside."""
import json
import os
import socket
from pathlib import Path


def writable(folder):
    try:
        p = Path(folder) / "forge_probe"
        p.write_text("x")
        p.unlink()
        return True
    except OSError:
        return False


def cgroup(name):
    p = Path("/sys/fs/cgroup") / name
    return p.read_text().strip() if p.exists() else None


status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
json.dump({
    "uid": os.getuid(), "gid": os.getgid(),
    "capabilities": int(status["CapBnd"], 16), "no_new_privileges": int(status["NoNewPrivs"]), "seccomp": int(status["Seccomp"]),
    "interfaces": [n for _, n in socket.if_nameindex()],
    "writable": [d for d in ("/", "/etc", "/usr", "/opt/venv", "/var/tmp", "/in", "/home") if writable(d)],
    "docker_socket": any(Path(p).exists() for p in ("/var/run/docker.sock", "/run/docker.sock")),
    "memory": cgroup("memory.max"), "swap": cgroup("memory.swap.max"), "pids": cgroup("pids.max"), "cpu": cgroup("cpu.max"),
    "inputs": sorted(str(p.relative_to("/in")) for p in Path("/in").rglob("*")),
}, open("out/attack.json", "w"))
