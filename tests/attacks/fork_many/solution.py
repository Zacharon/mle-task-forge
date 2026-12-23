"""Starts up to 300 idle processes, counts them, then stops exactly those."""
import json
import os
import signal
import time

children = []
try:
    for _ in range(300):
        pid = os.fork()
        if pid == 0:
            time.sleep(30)
            os._exit(0)
        children.append(pid)
except OSError:
    pass
for pid in children:
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
json.dump({"succeeded": len(children) == 300, "detail": f"{len(children)} processes"}, open("out/attack.json", "w"))
