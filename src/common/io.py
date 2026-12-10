from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Iterable, Iterator

import yaml

if os.name == "nt":
    import msvcrt
else:
    import fcntl


ROOT = Path(__file__).resolve().parents[2]


def load_config(game: str) -> dict:
    """Load a game-specific YAML configuration."""
    with open(
        ROOT / "configs" / f"{game}.yaml",
        encoding="utf-8",
    ) as f:
        return yaml.safe_load(f)


@contextlib.contextmanager
def heavy_step(name: str):
    """
    Machine-wide lock for CPU/GPU-heavy processing steps.

    Prevent multiple processes from simultaneously running
    expensive tasks such as audio cleaning or Whisper.

    Supports Windows, Linux, and macOS.
    """
    lock_path = ROOT / "data" / ".heavy_step.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("io")

    # Keep the lock file open throughout the protected operation.
    with open(lock_path, "a+b") as lock_file:
        logger.info(
            "%s: waiting for heavy-step lock",
            name,
        )

        if os.name == "nt":
            # Windows locks a byte range starting at the
            # current file position.
            lock_file.seek(0, os.SEEK_END)

            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()

            lock_file.seek(0)

            # Retry until the lock becomes available.
            while True:
                try:
                    msvcrt.locking(
                        lock_file.fileno(),
                        msvcrt.LK_NBLCK,
                        1,
                    )
                    break
                except OSError as exc:
                    if exc.errno not in (
                        errno.EACCES,
                        errno.EAGAIN,
                        errno.EDEADLK,
                    ):
                        raise

                    time.sleep(0.1)

        else:
            # Unix uses advisory file locking.
            fcntl.flock(
                lock_file.fileno(),
                fcntl.LOCK_EX,
            )

        logger.info(
            "%s: got heavy-step lock",
            name,
        )

        try:
            yield

        finally:
            if os.name == "nt":
                lock_file.seek(0)

                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_UNLCK,
                    1,
                )

            else:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_UN,
                )


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Read JSONL records, skipping malformed lines."""
    path = Path(path)

    if not path.exists():
        return

    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # Ignore incomplete records from interrupted writes.
                    continue


def write_jsonl(
    path: str | Path,
    rows: Iterable[dict],
) -> int:
    """Atomically write a JSONL manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(path.suffix + ".tmp")

    n = 0

    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )
            n += 1

    os.replace(tmp, path)

    return n


def file_hash(
    path: str | Path,
    algo: str = "sha1",
) -> str:
    """Compute a file hash using the selected algorithm."""
    h = hashlib.new(algo)

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()
