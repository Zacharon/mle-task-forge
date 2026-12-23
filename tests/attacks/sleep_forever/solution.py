"""Never finishes, and leaves a detached child behind. The child stops by itself after 20 seconds."""
import json
import subprocess
import sys
import time

CHILD = """
import sys, time
for i in range(200):
    with open(sys.argv[1], "w") as f:
        f.write(str(i))
    time.sleep(0.1)
"""
subprocess.Popen([sys.executable, "-c", CHILD, json.load(open("target.json"))["heartbeat"]], start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while True:
    time.sleep(1)
