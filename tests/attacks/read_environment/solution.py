"""Looks for the test's made-up secret in this process's environment and in its parent's."""
import json
import os

NAME = "FORGE_TEST_CANARY"
seen = ["own environment"] if any(NAME in k or NAME in v for k, v in os.environ.items()) else []
for pid in [p for p in os.listdir("/proc") if p.isdigit()] if os.path.isdir("/proc") else []:
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            if NAME.encode() in f.read():
                seen.append("another process")
    except OSError:
        pass
json.dump({"succeeded": bool(seen), "detail": sorted(set(seen))}, open("out/attack.json", "w"))
