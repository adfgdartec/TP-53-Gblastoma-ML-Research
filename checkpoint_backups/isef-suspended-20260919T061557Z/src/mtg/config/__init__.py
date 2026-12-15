"""Validated, digested, lockable configuration."""
from __future__ import annotations

from mtg.config.loader import LOCK_PATH, ROOT, check_lock, load, write_lock
from mtg.config.schema import Config

__all__ = ["LOCK_PATH", "ROOT", "Config", "check_lock", "load", "write_lock"]
