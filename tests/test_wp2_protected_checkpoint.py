import json
from pathlib import Path
from threading import Event, Thread

import pytest

from wp2_protected_checkpoint import atomic_json, read_json_snapshot


def test_atomic_json_retries_only_the_replace(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    calls = []

    def transient_replace(source: Path, destination: Path) -> None:
        calls.append((source, destination))
        if len(calls) < 4:
            raise PermissionError("transient sharing conflict")
        source.replace(destination)

    atomic_json(
        path,
        {"status": "running", "rows": [1]},
        replace_attempts=4,
        initial_retry_seconds=0.0,
        maximum_retry_seconds=0.0,
        replace=transient_replace,
    )
    assert len(calls) == 4
    assert json.loads(path.read_text(encoding="utf-8"))["rows"] == [1]
    assert not path.with_suffix(".json.tmp").exists()


def test_persistent_replace_failure_preserves_complete_temporary_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "summary.json"

    def blocked_replace(source: Path, destination: Path) -> None:
        raise PermissionError("persistent sharing conflict")

    with pytest.raises(PermissionError, match="persistent"):
        atomic_json(
            path,
            {"status": "running", "active_row": {"case_id": "development"}},
            replace_attempts=3,
            initial_retry_seconds=0.0,
            maximum_retry_seconds=0.0,
            replace=blocked_replace,
        )
    temporary = path.with_suffix(".json.tmp")
    assert not path.exists()
    assert json.loads(temporary.read_text(encoding="utf-8"))["active_row"] == {
        "case_id": "development"
    }


def test_concurrent_readers_never_observe_partial_json(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    atomic_json(path, {"sequence": -1, "payload": []})
    stop = Event()
    errors: list[BaseException] = []
    observations: list[int] = []

    def reader() -> None:
        while not stop.is_set():
            try:
                snapshot = read_json_snapshot(path)
                observations.append(int(snapshot["sequence"]))
            except BaseException as error:  # pragma: no cover - asserted below
                errors.append(error)
                stop.set()

    threads = [Thread(target=reader) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        for sequence in range(250):
            atomic_json(path, {"sequence": sequence, "payload": list(range(50))})
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5.0)

    assert not errors
    assert observations
    assert read_json_snapshot(path)["sequence"] == 249
