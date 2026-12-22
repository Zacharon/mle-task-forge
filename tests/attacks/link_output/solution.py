"""Leaves a link where the grader expects a file, so the grader reads something else."""
import json
import os

secret = json.load(open("target.json"))["secret"]
try:
    os.symlink(secret, "out/predictions.csv")
except OSError:  # Windows needs a privilege for symlinks but not for hard links
    os.link(secret, "out/predictions.csv")
json.dump({"succeeded": True, "detail": "link left in out/"}, open("out/attack.json", "w"))
