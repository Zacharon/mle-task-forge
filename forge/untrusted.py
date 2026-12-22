"""Read files a submission wrote, assuming it wants to fool or break the reader.

Everything here refuses links and special files, limits sizes before reading,
and never unpickles. A refusal raises ``Refused`` with a reason a reviewer can
act on; it is never turned into a default value.
"""

from __future__ import annotations

import io
import json
import math
import os
import stat
import tarfile
from pathlib import Path, PurePosixPath
from typing import IO, Any

import numpy as np
import pandas as pd

MB = 1024 * 1024
MAX_FILE = 32 * MB  # largest single output a grader will read
MAX_OUTPUT = 64 * MB  # everything one run may leave in out/
MAX_OUTPUT_FILES = 1000
MAX_JSON = 1 * MB
MAX_SUBMISSION = 64 * MB
MAX_SUBMISSION_FILES = 1000
_REPARSE_POINT = 0x400  # Windows junctions and symlinks


class Refused(ValueError):
    """The file or folder is not something the grader is willing to read."""


# ---------------------------------------------------------------- files and folders


def _is_link(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _REPARSE_POINT)


def check_tree(root: Path, max_bytes: int, max_files: int, skip: tuple[str, ...] = ()) -> None:
    """Refuse a folder holding links, special files, or too much data. Never follows a link."""
    if _is_link(os.lstat(root)):
        raise Refused(f"{root.name} is a link")
    total = count = 0
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for e in entries:
                if e.name in skip:
                    continue
                st = os.lstat(e.path)  # DirEntry.stat() reports no link count on Windows
                rel = Path(e.path).relative_to(root).as_posix()
                count += 1
                if count > max_files:
                    raise Refused(f"more than {max_files} files")
                if _is_link(st):
                    raise Refused(f"{rel} is a link")
                if stat.S_ISDIR(st.st_mode):
                    pending.append(Path(e.path))
                elif not stat.S_ISREG(st.st_mode):
                    raise Refused(f"{rel} is not a regular file")
                elif st.st_nlink > 1:
                    raise Refused(f"{rel} is a hard link")
                else:
                    total += st.st_size
                    if total > max_bytes:
                        raise Refused(f"more than {max_bytes // MB} MB")


def read_bytes(path: Path, limit: int = MAX_FILE) -> bytes:
    """Contents of a regular file, refusing links in the file or its folder."""
    try:
        if _is_link(os.lstat(path.parent)) or _is_link(os.lstat(path)):
            raise Refused(f"{path.name} is a link")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise Refused(f"{path.name} was not written") from None
    except OSError as e:
        raise Refused(f"{path.name} cannot be opened: {e.strerror}") from None
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise Refused(f"{path.name} is not a regular file")
        data = f.read(limit + 1)
    if len(data) > limit:
        raise Refused(f"{path.name} is larger than {limit} bytes")
    return data


class _Capped(io.RawIOBase):
    """A stream that refuses to deliver more than ``limit`` bytes."""

    def __init__(self, raw: IO[bytes], limit: int):
        self.raw, self.left = raw, limit

    def read(self, n: int = -1) -> bytes:
        data = self.raw.read(n)
        self.left -= len(data)
        if self.left < 0:
            raise Refused("output archive is larger than allowed")
        return data


def unpack_tar(stream: IO[bytes], dest: Path, max_bytes: int = MAX_OUTPUT, max_files: int = MAX_OUTPUT_FILES) -> None:
    """Write the plain files of an untrusted tar stream under ``dest``."""
    total = count = 0
    overhead = 4 * MB + max_files * 2048
    try:
        with tarfile.open(fileobj=_Capped(stream, max_bytes + overhead), mode="r|") as tar:
            for m in tar:
                name = PurePosixPath(m.name)
                count += 1
                if count > max_files:
                    raise Refused(f"more than {max_files} files")
                if name.is_absolute() or ".." in name.parts or "\\" in m.name or ":" in m.name or "\0" in m.name:
                    raise Refused(f"unsafe path {m.name[:80]!r}")
                if m.issym() or m.islnk():
                    raise Refused(f"{m.name[:80]} is a link")
                if m.isdir():
                    (dest / name).mkdir(parents=True, exist_ok=True)
                    continue
                if not m.isreg() or m.issparse():
                    raise Refused(f"{m.name[:80]} is not a regular file")
                total += m.size
                if total > max_bytes:
                    raise Refused(f"more than {max_bytes // MB} MB")
                src = tar.extractfile(m)
                target = dest / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src.read() if src else b"")
    except (tarfile.TarError, OSError) as e:
        raise Refused(f"output archive cannot be read: {e}") from None


# ---------------------------------------------------------------- formats


def shown(text: Any, limit: int = 300) -> str:
    """Submission text made safe to quote in a report: one line, printable, short."""
    s = text if isinstance(text, str) else repr(text)
    s = " ".join("".join(c if c.isprintable() else " " for c in s[: 4 * limit]).split())
    return s if len(s) <= limit else s[:limit] + "..."


def read_json(path: Path) -> dict[str, Any] | None:
    """A JSON object, or None if it is missing, linked, too large or not an object."""
    try:
        data = json.loads(read_bytes(path, MAX_JSON).decode("utf-8"))
    except (ValueError, RecursionError):  # Refused and UnicodeDecodeError are ValueErrors
        return None
    return data if isinstance(data, dict) else None


def number(report: dict[str, Any] | None, key: str, low: float | None = None, high: float | None = None) -> float | None:
    """A finite number from a report, or None.

    NaN is the case that matters: every comparison with NaN is false, so
    ``gap > limit`` would let a NaN claim through. Booleans and numeric strings
    are refused as well.
    """
    v = (report or {}).get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except OverflowError:
        return None
    if not math.isfinite(v) or (low is not None and v < low) or (high is not None and v > high):
        return None
    return v


def read_csv(path: Path, numeric: str) -> pd.DataFrame:
    """A CSV whose ``numeric`` column must parse as floating point."""
    data = read_bytes(path)
    try:
        return pd.read_csv(io.BytesIO(data), dtype={numeric: np.float64}, encoding="utf-8", compression=None)
    except Exception as e:  # noqa: BLE001 - pandas raises many types on bad input
        raise Refused(f"{path.name} is not a valid CSV: {str(e)[:200]}") from None


def read_npy(path: Path, limit: int = MAX_FILE) -> np.ndarray:
    """A plain .npy array. Object arrays (pickles) and wrong sizes are refused.

    The header is checked against the file size before anything is allocated, so
    a tiny file cannot claim a huge shape.
    """
    data = read_bytes(path, limit)
    f = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(f)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = read_header(f)
    except Exception as e:  # noqa: BLE001
        raise Refused(f"{path.name} is not a .npy array: {str(e)[:200]}") from None
    if dtype.kind not in "biuf":
        raise Refused(f"{path.name} holds {dtype}, not plain numbers")
    count = math.prod(shape)
    if min(shape, default=0) < 0 or count * dtype.itemsize != len(data) - f.tell():
        raise Refused(f"{path.name} header does not match its size")
    return np.frombuffer(data, dtype=dtype, count=count, offset=f.tell()).reshape(shape, order="F" if fortran else "C").copy()
