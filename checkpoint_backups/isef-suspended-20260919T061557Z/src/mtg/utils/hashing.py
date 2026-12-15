"""Content hashing for provenance.

Every hash in this package is SHA-256 over bytes, never over a Python repr, because a
repr depends on dict ordering and float formatting and therefore is not stable across
interpreter versions.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def file_sha256(path: str | os.PathLike[str], chunk: int = _CHUNK) -> str:
    """SHA-256 of a file's bytes, read incrementally so large parquet files do not
    have to fit in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def bytes_sha256(*blobs: bytes) -> str:
    """SHA-256 over a concatenation of byte blobs, in the order given."""
    h = hashlib.sha256()
    for b in blobs:
        h.update(b)
    return h.hexdigest()


def json_sha256(obj: Any) -> str:
    """SHA-256 of a JSON-serialisable object, canonicalised.

    Keys are sorted and separators fixed, so two dicts that differ only in insertion
    order hash identically.
    """
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def git_commit(repo: str | os.PathLike[str] | None = None) -> str:
    """Current HEAD SHA, or "no-git" outside a repository.

    A run whose manifest records "no-git" cannot be traced to code and is refused by
    `make paper`; see `mtg.utils.manifest.Manifest.traceable`.
    """
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, cwd=repo
        )
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return "no-git"
    return out.decode().strip()


#: Paths whose state determines whether the recorded commit describes the code that ran.
#: Everything else in the tree -- `results/` above all -- is *output*, and a run cannot be
#: made untraceable by the fact that it wrote its own results.
SOURCE_PATHS: tuple[str, ...] = (
    "src", "scripts", "tests", "configs", "Makefile", "pyproject.toml",
    "requirements.lock.txt",
)


def git_dirty(repo: str | os.PathLike[str] | None = None,
              paths: tuple[str, ...] = SOURCE_PATHS) -> bool:
    """True if the worktree has uncommitted changes to tracked **source** files.

    A dirty worktree means the commit SHA does not describe the code that ran, so the
    flag propagates into the manifest and into the registry.

    Scoped to `paths` deliberately. `results/` is tracked, so an unscoped `git status`
    goes dirty the moment the first trial writes its own run directory -- which made
    every trial after the first in every sweep report `traceable = false`, for no reason
    connected to the code. That is how 190 of EXP-01's 300 manifests came to be
    unreproducible: not because anything was edited, but because the sweep observed its
    own output.

    Passing `paths=()` restores the unscoped behaviour, which is what the tests use to
    check both branches.
    """
    cmd = ["git", "status", "--porcelain", "--untracked-files=no"]
    if paths:
        cmd += ["--", *paths]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, cwd=repo)
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return False
    return bool(out.strip())


def git_diff_hash(repo: str | os.PathLike[str] | None = None,
                  paths: tuple[str, ...] = SOURCE_PATHS) -> str | None:
    """SHA-256 of the uncommitted **source** diff, or None on a clean source tree.

    This is what makes a dirty run reproducible in principle: the diff hash identifies
    the exact uncommitted state, even though it cannot recover it.
    """
    cmd = ["git", "diff", "HEAD"]
    if paths:
        cmd += ["--", *paths]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, cwd=repo)
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None
    return bytes_sha256(out) if out.strip() else None


def dir_manifest(root: str | os.PathLike[str], pattern: str = "*") -> dict[str, str]:
    """Map every matching file under `root` to its SHA-256, relative paths, sorted."""
    base = Path(root)
    return {
        str(p.relative_to(base)): file_sha256(p)
        for p in sorted(base.rglob(pattern))
        if p.is_file()
    }
