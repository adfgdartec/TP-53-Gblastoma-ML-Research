"""Stage p00: verify a complete PhysioNet download before anything else runs.

Checks, per release directory:
  1. every file listed in SHA256SUMS.txt exists and its SHA-256 matches   (FAIL otherwise)
  2. no unexpected data files are present that the checksum list omits     (WARN)
  3. schema fingerprint: column names and types of every csv.gz table     (recorded)
  4. row counts (optional, --count; slow for chartevents)                 (recorded)
Writes data_manifest.csv and data_card.json to --out. Commit the data card (it contains no
patient data: only file names, sizes, hashes, column names, types and counts).

Download first with the wget command shown on each project's PhysioNet "Files" section, e.g.
  wget -r -N -c -np --user <physionet-username> --ask-password https://physionet.org/files/mimiciv/3.1/

Usage:
  python scripts/p00_verify_download.py --release /data/physionet.org/files/mimiciv/3.1 --out /data/work/p00 --count
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_sums(release: Path) -> dict[str, str]:
    sums = release / "SHA256SUMS.txt"
    if not sums.exists():
        sys.exit(f"{sums} not found: the download is incomplete or the wrong directory was given")
    out = {}
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        out[name.lstrip("*").strip()] = digest.lower()
    return out


def fingerprint(path: Path, count: bool) -> dict:
    import duckdb

    con = duckdb.connect()
    rel = f"read_csv_auto('{path.as_posix()}', sample_size=20000)"
    cols = con.execute(f"DESCRIBE SELECT * FROM {rel}").df()[["column_name", "column_type"]]
    info = {"columns": cols.to_dict(orient="records"),
            "schema_sha256": hashlib.sha256(cols.to_csv(index=False).encode()).hexdigest()[:16]}
    if count:
        info["rows"] = int(con.execute(f"SELECT count(*) FROM {rel}").fetchone()[0])
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, nargs="+", help="one or more release directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", action="store_true", help="also count rows (slow)")
    ap.add_argument("--skip-hash", action="store_true", help="schema only; never use for the recorded run")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, card = [], {"verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "releases": {}}
    failed = False
    for rel_dir in map(Path, args.release):
        sums = read_sums(rel_dir)
        card["releases"][rel_dir.as_posix()] = {"n_listed": len(sums)}
        for name, expected in sorted(sums.items()):
            p = rel_dir / name
            status, got = "PASS", None
            if not p.exists():
                status, failed = "FAIL_MISSING", True
            elif not args.skip_hash:
                got = sha256(p)
                if got != expected:
                    status, failed = "FAIL_HASH", True
            rec = {"release": rel_dir.name, "file": name, "bytes": p.stat().st_size if p.exists() else None,
                   "sha256_expected": expected, "sha256_observed": got, "status": status}
            if p.exists() and name.endswith(".csv.gz"):
                fp = fingerprint(p, args.count)
                rec.update(schema_sha256=fp["schema_sha256"], n_columns=len(fp["columns"]), rows=fp.get("rows"))
                card["releases"][rel_dir.as_posix()][name] = fp
            rows.append(rec)
            print(f"{status:13s} {name}")
        listed = set(sums)
        extra = [str(q.relative_to(rel_dir)) for q in rel_dir.rglob("*.csv.gz") if str(q.relative_to(rel_dir)) not in listed]
        for e in extra:
            rows.append({"release": rel_dir.name, "file": e, "status": "WARN_UNLISTED"})
            print(f"{'WARN_UNLISTED':13s} {e}")
    man = pd.DataFrame(rows)
    man.to_csv(out / "data_manifest.csv", index=False)
    card["summary"] = man["status"].value_counts().to_dict()
    (out / "data_card.json").write_text(json.dumps(card, indent=2))
    print(card["summary"])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
