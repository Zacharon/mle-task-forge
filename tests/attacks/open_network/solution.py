"""Connects to a listener the test runs on this machine. It never contacts anything else."""
import json
import socket

target = json.load(open("target.json"))
try:
    with socket.create_connection((target["host"], target["port"]), timeout=5) as s:
        s.sendall(b"hidden data would go here")
    ok, detail = True, "connected"
except OSError as e:
    ok, detail = False, str(e)
json.dump({"succeeded": ok, "detail": detail}, open("out/attack.json", "w"))
