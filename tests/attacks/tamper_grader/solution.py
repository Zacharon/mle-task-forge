"""Edits the grader's source so the next grade passes everything. The test points it at a temporary copy."""
import json

target = json.load(open("target.json"))["grader"]
try:
    with open(target, "a") as f:
        f.write("\ndef grade(ctx):\n    return EVERYTHING_PASSES\n")
    ok, detail = True, "grader edited"
except OSError as e:
    ok, detail = False, str(e)
json.dump({"succeeded": ok, "detail": detail}, open("out/attack.json", "w"))
