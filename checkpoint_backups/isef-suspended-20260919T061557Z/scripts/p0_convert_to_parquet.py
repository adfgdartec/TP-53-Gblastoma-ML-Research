"""Stage p0: convert the credentialed MIMIC-IV / MIMIC-IV-Note csv.gz files to parquet (local only).

  python scripts/p0_convert_to_parquet.py --src /data/physionet/mimiciv/3.1 --dst /data/work/parquet
  python scripts/p0_convert_to_parquet.py --src /data/physionet/mimic-iv-note/2.2 --dst /data/work/parquet
chartevents is large; DuckDB streams it, but expect tens of minutes and plenty of disk.
"""
import argparse
from pathlib import Path

import duckdb

from mtg.data.mimic import TABLES

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
con = duckdb.connect()
con.execute(f"PRAGMA threads={args.threads}")
for mod, tabs in TABLES.items():
    for t in tabs:
        src = Path(args.src) / mod / f"{t}.csv.gz"
        if not src.exists():
            continue
        dst = Path(args.dst) / mod / f"{t}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            print("skip", dst)
            continue
        print("convert", src)
        con.execute(f"COPY (SELECT * FROM read_csv_auto('{src.as_posix()}', sample_size=-1)) "
                    f"TO '{dst.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
