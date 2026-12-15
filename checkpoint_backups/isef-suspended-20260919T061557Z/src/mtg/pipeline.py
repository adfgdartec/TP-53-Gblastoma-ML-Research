"""Shared plumbing for the stage scripts in scripts/.

The test-year lock: analyses on the held-out 2017-2022 year groups refuse to run unless
configs/LOCK exists and records the SHA-256 of the exact config files in use. Create the
lock only after the analysis plan is final (scripts/lock_config.py). Changing any config
afterwards breaks the lock, and that event must be disclosed in the paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mtg.utils import load_config

ROOT = Path(__file__).resolve().parents[2]


def base_parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--mock", action="store_true", help="run on tests/mock_mimic.py data (no credentials needed)")
    ap.add_argument("--split", choices=["train", "test", "all"], default="train",
                    help="year groups to analyse; 'test' and 'all' require configs/LOCK")
    return ap


def setup(args) -> tuple[dict, dict, Path]:
    cfg = load_config(args.config)
    itemmap = yaml.safe_load(open(ROOT / cfg["paths"]["itemid_map"]))
    if args.mock:
        import sys

        sys.path.insert(0, str(ROOT / "tests"))
        from mock_mimic import MOCK_CAM, write_mock

        mock_root = Path("/tmp/mtg_mock")
        if not (mock_root / "hosp" / "patients.parquet").exists():
            write_mock(mock_root, n=900)
        cfg["paths"].update(mimic_root=str(mock_root), note_root=str(mock_root), work_dir=str(mock_root / "work"))
        itemmap["cam_icu"]["items"] = [{"itemid": m["itemid"], "role": m["role"]} for m in MOCK_CAM]
        itemmap["workup_tier1"]["eeg"]["procedureevents"]["itemids"] = [950001]
    work = Path(cfg["paths"]["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    return cfg, itemmap, work


def config_digest(cfg_path: str) -> str:
    h = hashlib.sha256()
    for p in (Path(cfg_path), ROOT / "configs/itemids.yaml"):
        h.update(p.read_bytes())
    return h.hexdigest()


def check_lock(args) -> None:
    if args.split == "train" or args.mock:
        return
    lock = ROOT / "configs/LOCK"
    if not lock.exists():
        raise SystemExit("Refusing to touch test years: configs/LOCK is missing. Finalise the plan, then run scripts/lock_config.py.")
    rec = json.loads(lock.read_text())
    if rec["digest"] != config_digest(args.config):
        raise SystemExit("Config changed after locking. Revert, or re-lock and disclose the change in the paper.")


def load_trajectories(work: Path, cfg: dict, split: str):
    static = pd.read_parquet(work / "static.parquet")
    long = pd.read_parquet(work / "long.parquet")
    meta = json.loads((work / "meta.json").read_text())
    if split != "all":
        groups = cfg["split"]["train_year_groups" if split == "train" else "test_year_groups"]
        keep = static["year_group_label"].isin(groups)
        static = static[keep].reset_index(drop=True)
        long = long[long["stay_id"].isin(static["stay_id"])].sort_values(["stay_id", "t"]).reset_index(drop=True)
    return static, long, meta


def feasibility_report(static: pd.DataFrame, long: pd.DataFrame, cfg: dict) -> dict:
    """Numbers the team must see before any modelling. The gate thresholds are
    pre-registered; failing them triggers the pre-specified pivot, not ad hoc tuning."""
    from mtg.eval.compare import mde_risk_difference

    n = len(static)
    p_treat = float(static["a0"].mean()) if n else float("nan")
    base = float(static["y"].mean()) if n else float("nan")
    rep = {
        "n_stays": n,
        "n_early_workup": int(static["a0"].sum()),
        "n_ever_workup": int(static["ever_workup"].sum()),
        "n_never_workup": int((static["ever_workup"] == 0).sum()),
        "event_rate": base,
        "workup_rate_by_block": long[long["at_risk"] == 1].groupby("t")["a"].mean().round(3).to_dict(),
        "missing_rate_by_feature": {c[2:]: float(1 - long[c].mean()) for c in long.columns if c.startswith("m_")},
        "events_by_year_group": static.groupby("year_group_label")[["a0", "y"]].mean().round(3).to_dict(),
        "mde_rd": mde_risk_difference(n, p_treat, base) if 0 < p_treat < 1 else None,
    }
    gate = cfg.get("feasibility_gate", {"min_early": 150, "min_never": 150, "min_events": 200})
    rep["gate"] = {
        "min_early": rep["n_early_workup"] >= gate["min_early"],
        "min_never": rep["n_never_workup"] >= gate["min_never"],
        "min_events": int(static["y"].sum()) >= gate["min_events"],
    }
    rep["gate_passed"] = all(rep["gate"].values())
    return rep


def dump(obj, path: Path) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient="records")
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=conv))
