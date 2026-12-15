"""The run registry.

One row per trial in SQLite, mirrored to an append-only JSONL for git-friendly diffs.
The registry is what lets the harness skip completed work, detect configuration drift
inside an experiment, reclaim leases from killed workers, and build aggregation tables
without walking the filesystem.

A re-run of an existing trial never overwrites: it inserts a second row and writes a
sibling directory, so drift between two runs of the same trial is visible rather than
silently resolved in favour of whichever ran last.
"""
from __future__ import annotations

import calendar
import json
import os
import socket
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mtg.harness.trial import Trial

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
  row_id              INTEGER PRIMARY KEY AUTOINCREMENT,
  trial_id            TEXT    NOT NULL,
  experiment_id       TEXT    NOT NULL,
  variant             TEXT    NOT NULL,
  config_digest       TEXT    NOT NULL,
  data_manifest_hash  TEXT,
  seed                INTEGER NOT NULL,
  split               TEXT    NOT NULL,
  n                   INTEGER,
  gamma               REAL,
  repeat_index        INTEGER NOT NULL DEFAULT 0,
  commit_sha          TEXT    NOT NULL,
  dirty               INTEGER NOT NULL DEFAULT 0,
  status              TEXT    NOT NULL,
  lease_host          TEXT,
  lease_pid           INTEGER,
  lease_heartbeat_utc TEXT,
  started_utc         TEXT,
  completed_utc       TEXT,
  wall_clock_s        REAL,
  peak_rss_mb         REAL,
  run_dir             TEXT,
  metrics_json        TEXT,
  failure_class       TEXT,
  failure_msg         TEXT,
  attempt             INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_exp    ON trials(experiment_id, status);
CREATE INDEX IF NOT EXISTS ix_trial  ON trials(trial_id);
CREATE INDEX IF NOT EXISTS ix_digest ON trials(experiment_id, config_digest);
"""

DONE = "done"
RUNNING = "running"
FAILED = "failed"
QUARANTINED = "quarantined"
PENDING = "pending"
SUPERSEDED = "superseded"


@dataclass(frozen=True)
class DriftReport:
    """Configuration drift inside a single experiment."""

    experiment_id: str
    digests: dict[str, int]

    @property
    def drifted(self) -> bool:
        return len(self.digests) > 1


class Registry:
    """SQLite-backed trial registry with a JSONL mirror.

    Args:
        path: path to `registry.sqlite`. Its parent is created if needed. The mirror
            is written alongside as `registry.jsonl`.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.path.with_suffix(".jsonl")
        con = sqlite3.connect(self.path, timeout=30.0)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)
            con.commit()
        finally:
            con.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.execute("COMMIT")
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _mirror(self, record: dict[str, Any]) -> None:
        with open(self.jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    # -- claiming -----------------------------------------------------------
    def claim(self, trial: Trial, commit: str, dirty: bool, run_dir: str, lease_timeout_s: int) -> bool:
        """Try to take ownership of a trial. Returns False if someone else owns it.

        A trial is claimable when it has never run, when its last attempt failed and
        retries remain, or when it is marked running but its lease heartbeat has gone
        stale -- which is how a killed worker's trial is recovered without losing more
        than the one trial it was executing.
        """
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as con:
            row = con.execute(
                "SELECT status, lease_heartbeat_utc, attempt FROM trials "
                "WHERE trial_id = ? ORDER BY row_id DESC LIMIT 1",
                (trial.trial_id,),
            ).fetchone()
            attempt = 0
            if row is not None:
                if row["status"] in (DONE, QUARANTINED):
                    return False
                # A superseded row does not block a re-run; that is its purpose.
                if row["status"] == RUNNING:
                    beat = row["lease_heartbeat_utc"]
                    age = _age_seconds(beat)
                    if age is not None and age < lease_timeout_s:
                        return False
                attempt = int(row["attempt"]) + 1
            con.execute(
                "INSERT INTO trials (trial_id, experiment_id, variant, config_digest, seed, split, "
                " n, gamma, repeat_index, commit_sha, dirty, status, lease_host, lease_pid, "
                " lease_heartbeat_utc, started_utc, run_dir, attempt) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    trial.trial_id, trial.experiment_id, trial.variant, trial.config_digest,
                    trial.seed, trial.split, trial.n, trial.gamma, trial.repeat_index,
                    commit, int(dirty), RUNNING, socket.gethostname(), os.getpid(),
                    now, now, run_dir, attempt,
                ),
            )
        self._mirror({"event": "claim", "trial_id": trial.trial_id, "ts": now, "attempt": attempt})
        return True

    def heartbeat(self, trial_id: str) -> None:
        """Refresh the lease so other workers do not reclaim a live trial."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as con:
            con.execute(
                "UPDATE trials SET lease_heartbeat_utc = ? WHERE trial_id = ? AND status = ?",
                (now, trial_id, RUNNING),
            )

    # -- completion ---------------------------------------------------------
    def complete(
        self,
        trial: Trial,
        metrics: dict[str, Any],
        wall_clock_s: float,
        peak_rss_mb: float,
        data_manifest_hash: str | None = None,
    ) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as con:
            con.execute(
                "UPDATE trials SET status = ?, completed_utc = ?, wall_clock_s = ?, "
                " peak_rss_mb = ?, metrics_json = ?, data_manifest_hash = ? "
                "WHERE row_id = (SELECT MAX(row_id) FROM trials WHERE trial_id = ?)",
                (DONE, now, wall_clock_s, peak_rss_mb, json.dumps(metrics, default=str),
                 data_manifest_hash, trial.trial_id),
            )
        self._mirror({"event": "complete", "trial_id": trial.trial_id, "ts": now,
                      "wall_clock_s": wall_clock_s, "metrics": metrics})

    def fail(self, trial: Trial, failure_class: str, message: str) -> None:
        """Record a non-recoverable failure as a row rather than crashing the sweep."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as con:
            con.execute(
                "UPDATE trials SET status = ?, completed_utc = ?, failure_class = ?, failure_msg = ? "
                "WHERE row_id = (SELECT MAX(row_id) FROM trials WHERE trial_id = ?)",
                (FAILED, now, failure_class, message[:2000], trial.trial_id),
            )
        self._mirror({"event": "fail", "trial_id": trial.trial_id, "ts": now,
                      "failure_class": failure_class, "message": message[:2000]})

    def supersede(self, experiment_id: str, reason: str) -> int:
        """Mark an experiment's trials superseded by a code change.

        A trial id is a hash of its tuple and config digest, not of the code, so a fixed
        modelling defect leaves valid-looking rows that would cause a re-run to be skipped.
        Superseding keeps them visible and auditable -- the analysis plan forbids deleting
        results -- while freeing the ids to be recomputed.

        Returns:
            The number of rows superseded.
        """
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as con:
            cur = con.execute(
                "UPDATE trials SET status = ?, failure_class = 'superseded', failure_msg = ? "
                "WHERE experiment_id = ? AND status != ?",
                (SUPERSEDED, reason[:2000], experiment_id, SUPERSEDED),
            )
            n = int(cur.rowcount)
        self._mirror({"event": "supersede", "experiment_id": experiment_id, "ts": now,
                      "reason": reason, "rows": n})
        return n

    def reclaim_stale(self, lease_timeout_s: int = 0) -> int:
        """Release leases whose heartbeat has gone stale, so the trials can be re-claimed.

        A worker killed mid-trial leaves its row marked `running` with a heartbeat that
        stops advancing. `claim` already treats such a row as available once the lease
        expires; this makes that immediate, for the case where a sweep is deliberately
        stopped and restarted rather than crashing.

        Returns:
            The number of rows released.
        """
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        released = 0
        with self._connect() as con:
            rows = con.execute(
                "SELECT row_id, trial_id, lease_heartbeat_utc FROM trials WHERE status = ?",
                (RUNNING,),
            ).fetchall()
            for row in rows:
                age = _age_seconds(row["lease_heartbeat_utc"])
                if age is None or age >= lease_timeout_s:
                    con.execute(
                        "UPDATE trials SET status = ?, failure_class = 'lease_reclaimed', "
                        "failure_msg = 'worker stopped; lease released', completed_utc = ? "
                        "WHERE row_id = ?",
                        (FAILED, now, row["row_id"]),
                    )
                    released += 1
        if released:
            self._mirror({"event": "reclaim_stale", "ts": now, "released": released})
        return released

    def quarantine(self, trial_id: str, reason: str) -> None:
        """Mark every row for a trial as quarantined.

        Used when a repeated run differs beyond `repro.tolerance`. A quarantined trial
        supplies no numbers to the paper and fails `make ci` until it is investigated
        and either fixed or documented with its source of nondeterminism.
        """
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as con:
            con.execute(
                "UPDATE trials SET status = ?, failure_class = 'nondeterminism', failure_msg = ? "
                "WHERE trial_id = ?",
                (QUARANTINED, reason[:2000], trial_id),
            )
        self._mirror({"event": "quarantine", "trial_id": trial_id, "ts": now, "reason": reason})

    # -- queries ------------------------------------------------------------
    def status_of(self, trial_id: str) -> str | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT status FROM trials WHERE trial_id = ? ORDER BY row_id DESC LIMIT 1",
                (trial_id,),
            ).fetchone()
        return None if row is None else str(row["status"])

    def is_done(self, trial_id: str) -> bool:
        return self.status_of(trial_id) == DONE

    def rows(self, experiment_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM trials"
        clauses, params = [], []
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(experiment_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY row_id"
        with self._connect() as con:
            return [dict(r) for r in con.execute(sql, params).fetchall()]

    def drift(self, experiment_id: str) -> DriftReport:
        """Count distinct config digests inside one experiment.

        More than one means the experiment's trials were produced under different
        configurations, and any table built across them is mixed-provenance.

        Superseded rows are excluded. They are retained as evidence about a defect and are
        by definition from an earlier configuration, so counting them would make every
        corrected experiment look permanently drifted and train the reader to ignore the
        warning.
        """
        with self._connect() as con:
            rows = con.execute(
                "SELECT config_digest, COUNT(*) AS c FROM trials "
                "WHERE experiment_id = ? AND status != ? GROUP BY config_digest",
                (experiment_id, SUPERSEDED),
            ).fetchall()
        return DriftReport(experiment_id, {str(r["config_digest"]): int(r["c"]) for r in rows})

    def report(self, experiments: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Per-experiment counts of completed, failed, running and quarantined trials."""
        with self._connect() as con:
            names = (
                [str(r["experiment_id"]) for r in con.execute(
                    "SELECT DISTINCT experiment_id FROM trials ORDER BY experiment_id").fetchall()]
                if experiments is None else list(experiments)
            )
            out = []
            for name in names:
                counts = {
                    str(r["status"]): int(r["c"])
                    for r in con.execute(
                        "SELECT status, COUNT(DISTINCT trial_id) AS c FROM trials "
                        "WHERE experiment_id = ? GROUP BY status", (name,)).fetchall()
                }
                digests = con.execute(
                    "SELECT COUNT(DISTINCT config_digest) AS c FROM trials "
                    "WHERE experiment_id = ? AND status != ?",
                    (name, SUPERSEDED),
                ).fetchone()["c"]
                out.append({
                    "experiment_id": name,
                    "done": counts.get(DONE, 0),
                    "failed": counts.get(FAILED, 0),
                    "running": counts.get(RUNNING, 0),
                    "quarantined": counts.get(QUARANTINED, 0),
                    "superseded": counts.get(SUPERSEDED, 0),
                    "config_digests": int(digests),
                })
        return out


def _age_seconds(stamp: str | None) -> float | None:
    """Seconds since a UTC heartbeat stamp.

    `calendar.timegm` rather than `time.mktime`: the stamps are UTC, and `mktime`
    interprets a struct_time as local time, which made every fresh lease look hours
    stale (or hours in the future) outside UTC.
    """
    if not stamp:
        return None
    try:
        parsed = time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return time.time() - calendar.timegm(parsed)
