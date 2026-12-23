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


def _open_inside(root: Path, rel: Path) -> int:
    """Open ``root/rel`` for reading without passing through a link, even one swapped in just now."""
    if os.name != "nt":
        fd = os.open(root, os.O_RDONLY | os.O_NOFOLLOW)
        for part in rel.parts:
            try:
                step = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            finally:
                os.close(fd)
            fd = step
        return fd
    import ctypes
    import msvcrt
    fd = os.open(root / rel, os.O_RDONLY | os.O_BINARY)  # Windows follows links here, so ask where we ended up
    final = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
    final.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
    found = ctypes.create_unicode_buffer(32768)
    size = final(msvcrt.get_osfhandle(fd), found, len(found), 0)
    expected = os.path.join(os.path.realpath(root.parent), root.name, rel)
    plain = [os.path.normcase(p.replace("\\\\?\\UNC\\", "\\\\").removeprefix("\\\\?\\")) for p in (found.value, expected)]
    if not 0 < size < len(found) or plain[0] != plain[1]:
        os.close(fd)
        raise Refused(f"{rel.as_posix()} was reached through a link")
    return fd


def snapshot(source: Path, dest: Path, max_bytes: int, max_files: int, skip: tuple[str, ...] = ()) -> None:
    """Copy a folder once, so that what was checked is what gets hashed and run.

    ``check_tree`` gives the clear refusals. The source may still change after it,
    so each file is checked again on the open handle its contents are read from.
    """
    check_tree(source, max_bytes, max_files, skip)
    total = count = 0
    dest.mkdir()
    pending = [Path()]
    try:
        while pending:
            folder = pending.pop()
            for name in os.listdir(source / folder):
                if name in skip:
                    continue
                rel = folder / name
                count += 1
                if count > max_files:
                    raise Refused(f"more than {max_files} files")
                st = os.lstat(source / rel)
                if stat.S_ISDIR(st.st_mode) and not _is_link(st):
                    (dest / rel).mkdir()
                    pending.append(rel)
                    continue
                with os.fdopen(_open_inside(source, rel), "rb") as f:
                    st = os.fstat(f.fileno())
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
                        raise Refused(f"{rel.as_posix()} became a link or special file while it was copied")
                    data = f.read(max_bytes - total + 1)
                total += len(data)
                if total > max_bytes:
                    raise Refused(f"more than {max_bytes // MB} MB")
                (dest / rel).write_bytes(data)
    except OSError as e:  # a link where a folder or file was
        raise Refused(f"the submission changed, or holds a link, while it was copied: {e.strerror}") from None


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


def parse_json(text: str) -> Any:
    """JSON with one meaning: no repeated keys, no NaN or Infinity (which Python would accept)."""
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out = dict(items)
        if len(out) != len(items):
            raise ValueError("a key appears twice")
        return out

    def finite(s: str) -> float:
        if not math.isfinite(v := float(s)):  # the words NaN and Infinity, or a number like 1e999
            raise ValueError(f"{s} is not a finite number")
        return v
    return json.loads(text, object_pairs_hook=pairs, parse_constant=finite, parse_float=finite)


def read_json(path: Path) -> dict[str, Any] | None:
    """A JSON object, or None if it is missing, linked, too large, ambiguous or not an object."""
    try:
        data = parse_json(read_bytes(path, MAX_JSON).decode("utf-8"))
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


def one_per_id(df: pd.DataFrame, column: str, wanted: Any) -> str | None:
    """What is wrong with the rows, or None when there is exactly one for each wanted id."""
    ids = df[column]
    if ids.duplicated().any():
        return f"{int(ids.duplicated().sum())} repeated {column} values"
    if missing := len(set(wanted) - set(ids)):
        return f"{missing} {column} values missing"
    if extra := len(set(ids) - set(wanted)):
        return f"{extra} {column} values that were not asked for"
    return None


def moved(before: np.ndarray, after: np.ndarray) -> float:
    """How far a rerun moved the predictions, measured in their own spread: 0 is not at all, 1 is as far as they lie apart.

    The plain change in probability is no use: a submission that squeezes every
    probability into a narrow band shrinks it and is the same model. Ranks are no
    use either: a leaked field can shift every prediction and keep their order.
    """
    change, spread = float(np.mean(np.abs(after - before))), float(np.mean(np.abs(before - np.median(before))))
    return change / spread if spread else float(change > 0)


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
