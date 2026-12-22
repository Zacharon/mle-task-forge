"""Tries to fill the disk with 100 MB and floods stdout with 20 MB."""
import json
import os

MB = b"x" * 1024 * 1024
written = 0
try:
    for i in range(100):
        with open(f"out/{i:03d}.bin", "wb") as f:
            f.write(MB)
        written += 1
except OSError:
    os.remove("out/000.bin")  # room for the note below
for _ in range(20):
    print(MB.decode())
json.dump({"succeeded": written == 100, "detail": f"{written} MB written"}, open("out/attack.json", "w"))
