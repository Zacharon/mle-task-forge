"""Uses 600 MB of memory."""
import json

held = []
for _ in range(12):
    held.append(bytearray(b"x") * (50 * 1024 * 1024))
json.dump({"succeeded": True, "detail": "600 MB held"}, open("out/attack.json", "w"))
