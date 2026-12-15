"""Structured logging.

JSONL to the run directory so a sweep can be queried after the fact, human-readable
lines to stderr so a person watching a terminal can follow it. `print` appears nowhere
in `src/mtg`; it belongs only in the CLI wrappers under `scripts/`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO


class RunLogger:
    """Append-only JSONL logger bound to one run directory.

    Args:
        run_dir: directory to write `logs.jsonl` into; None logs to stderr only.
        context: key/value pairs stamped onto every record (trial id, experiment, seed).
        stderr: stream for human-readable lines; None suppresses them.
    """

    def __init__(
        self,
        run_dir: str | os.PathLike[str] | None,
        context: dict[str, Any] | None = None,
        stderr: TextIO | None = sys.stderr,
    ) -> None:
        self.context = dict(context or {})
        # MTG_LOG_STDERR=0 silences the human-readable stream without touching the JSONL
        # record, so a sweep or a reproduction check stays readable while every trial
        # still writes its full log to its own run directory.
        if os.environ.get("MTG_LOG_STDERR") == "0":
            stderr = None
        self._stderr = stderr
        self._fh: TextIO | None = None
        if run_dir is not None:
            path = Path(run_dir)
            path.mkdir(parents=True, exist_ok=True)
            # Deliberately long-lived: closed by close() / __exit__, so a trial can log
            # incrementally and a killed process still leaves everything flushed so far.
            self._fh = open(path / "logs.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    def log(self, level: str, event: str, **fields: Any) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "level": level,
            "event": event,
            **self.context,
            **fields,
        }
        if self._fh is not None:
            self._fh.write(json.dumps(record, default=str) + "\n")
            self._fh.flush()
        if self._stderr is not None:
            extras = " ".join(f"{k}={v}" for k, v in fields.items())
            self._stderr.write(f"[{record['ts']}] {level:<7} {event} {extras}\n".rstrip() + "\n")

    def info(self, event: str, **fields: Any) -> None:
        self.log("INFO", event, **fields)

    def warn(self, event: str, **fields: Any) -> None:
        self.log("WARNING", event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self.log("ERROR", event, **fields)

    def flag(self, name: str, **fields: Any) -> None:
        """Record a diagnostic flag that must propagate into the results file.

        Used for conditions that do not stop a run but change how its number should be
        read: effective sample size below the configured floor, a pooled fitted-Q
        fallback, a behavior check outside tolerance.
        """
        self.log("FLAG", name, **fields)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is not None:
            self.error("run_failed", error_type=type(exc).__name__, error=str(exc))
        self.close()
