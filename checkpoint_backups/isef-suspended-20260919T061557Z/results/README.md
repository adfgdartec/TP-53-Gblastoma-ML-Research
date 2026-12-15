# Results

## What is tracked here

| Path | Contents |
|---|---|
| `registry.jsonl` | one append-only record per trial event: id, seeds, commit, config digest, metrics, wall clock |
| `aggregate/SUMMARY.csv` | the single tidy file every paper figure reads |
| `aggregate/SUMMARY.meta.json` | row count, estimator list, count of underpowered cells |
| `legacy/` | pre-harness results, preserved unmodified; see below |

## What is not tracked, and why

Per-trial run directories (`EXP-01/<trial_id>/`) are regenerable. Each is a pure
function of its trial tuple, the config digest and the master seed, and R0 bitwise
reproduction is checked in CI on every commit. A 300-trial sweep is 1,800 files and
7.4 MB; the registry carries everything needed to identify, re-run or audit any of them:

```bash
make sweep EXP=EXP-01 SHARD=0/8     # regenerate; completed trials are skipped
make aggregate EXP=EXP-01
```

## Legacy results

`legacy/sim_n1900_10seeds/` and `legacy/sim_n5000_6seeds/` predate the harness and are
kept unmodified because the analysis plan forbids deleting results. **They do not meet
the provenance bar and must not supply numbers to the paper.** Their manifests record
`git_commit: "no-git"`, carry no config digest, no data-manifest hash, no seed list, no
environment fingerprint and no wall clock; they were produced under Python 3.12.3 with
a config (`seeds: 10, ns: [1900]`) that differs from the committed one
(`seeds: 20, ns: [1000, 1900, 5000]`), and the overrides that produced them are recorded
nowhere hashable. They also lack coverage and Monte Carlo error columns, both of which
the analysis plan requires for every reported aggregate.

They are superseded by `aggregate/SUMMARY.csv`, which covers 180 cells at 20 seeds each
with Monte Carlo standard errors.
