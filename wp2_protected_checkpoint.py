"""Crash-visible JSON checkpointing for protected WP2 campaigns."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from threading import RLock
from time import sleep
from typing import Any, Callable, Iterator


_LOCAL_LOCK = RLock()


def strict_json(value: Any) -> Any:
    """Replace non-finite floats so checkpoint JSON remains standards-compliant."""

    if isinstance(value, dict):
        return {key: strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _replace_file(source: Path, destination: Path) -> None:
    os.replace(source, destination)


@contextmanager
def _path_lock(path: Path) -> Iterator[None]:
    """Serialize cooperating readers and replacement on one small lock file."""

    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCAL_LOCK:
        with lock_path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _read_bytes_shared_delete(path: Path) -> bytes:
    """Read on Windows without blocking another process from replacing the file."""

    if os.name != "nt":
        return path.read_bytes()

    import ctypes
    from ctypes import wintypes
    import msvcrt

    create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    handle = create_file(
        str(path),
        0x80000000,  # GENERIC_READ
        0x00000001 | 0x00000002 | 0x00000004,  # SHARE_READ|WRITE|DELETE
        None,
        3,  # OPEN_EXISTING
        0x00000080,  # FILE_ATTRIBUTE_NORMAL
        None,
    )
    invalid_handle = wintypes.HANDLE(-1).value
    if handle == invalid_handle:
        error = ctypes.get_last_error()
        raise OSError(error, ctypes.FormatError(error), str(path))
    try:
        descriptor = msvcrt.open_osfhandle(int(handle), os.O_RDONLY)
    except BaseException:
        ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(handle)
        raise
    with os.fdopen(descriptor, "rb") as stream:
        return stream.read()


def atomic_json(
    path: Path,
    payload: Any,
    *,
    replace_attempts: int = 80,
    initial_retry_seconds: float = 0.005,
    maximum_retry_seconds: float = 0.1,
    replace: Callable[[Path, Path], None] = _replace_file,
) -> None:
    """Durably stage JSON and tolerate transient Windows sharing conflicts.

    A persistent replacement failure remains fatal and leaves the complete
    ``.tmp`` checkpoint in place for incident forensics. Simulation is never
    retried here; only the filesystem commit is retried.
    """

    if replace_attempts < 1:
        raise ValueError("replace_attempts must be positive")
    if initial_retry_seconds < 0.0 or maximum_retry_seconds < 0.0:
        raise ValueError("retry delays must be non-negative")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = (
        json.dumps(strict_json(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())

    with _path_lock(path):
        delay = initial_retry_seconds
        for attempt in range(replace_attempts):
            try:
                replace(temporary, path)
                return
            except PermissionError:
                if attempt + 1 == replace_attempts:
                    raise
                sleep(delay)
                delay = min(
                    maximum_retry_seconds,
                    max(initial_retry_seconds, 2.0 * delay),
                )


def read_json_snapshot(
    path: Path,
    *,
    attempts: int = 20,
    retry_seconds: float = 0.002,
) -> Any:
    """Read a complete committed snapshot despite a concurrent replacement."""

    if attempts < 1:
        raise ValueError("attempts must be positive")
    last_error: OSError | json.JSONDecodeError | None = None
    for attempt in range(attempts):
        try:
            with _path_lock(path):
                raw = _read_bytes_shared_delete(path)
            return json.loads(raw.decode("utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            last_error = error
            if attempt + 1 < attempts:
                sleep(retry_seconds)
    assert last_error is not None
    raise last_error
