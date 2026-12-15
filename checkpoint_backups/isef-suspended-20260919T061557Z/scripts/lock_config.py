"""Record the config digest in configs/LOCK. Run once, after the analysis plan is final and
pre-registered, and commit the LOCK file. Only then may --split test be used."""
import json
import time

from mtg.pipeline import ROOT, base_parser, config_digest

args = base_parser(__doc__).parse_args()
lock = ROOT / "configs/LOCK"
if lock.exists():
    raise SystemExit("configs/LOCK already exists. Re-locking is a protocol deviation; document it before deleting.")
lock.write_text(json.dumps({"digest": config_digest(args.config), "config": args.config,
                            "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2))
print("locked:", lock.read_text())
