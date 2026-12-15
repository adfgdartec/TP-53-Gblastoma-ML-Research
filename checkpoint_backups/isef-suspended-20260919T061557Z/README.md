# ISEF26-27 paused sweep

All nine Python workers and ten sweep launcher shells in process group 88557 were suspended with SIGSTOP. They consume no CPU while suspended. Memory remains allocated. No jobs were killed.

## Resume exactly where paused

Run in Terminal:

```sh
python3 "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research/checkpoint_backups/isef-suspended-20260919T061557Z/resume_exact.py"
```

The helper validates each PID's start time, command, and suspended state before sending SIGCONT. Do not launch another sweep while these workers are suspended. Resume uses the original in-memory code and environment.

## Durable backup and restart after reboot

The results/ folder is a full copy of the saved trial outputs, registry, and temporary trial folders. SQLite integrity_check passed on the copied database. configs/, src/, scripts/, dependency files, sweep logs, original sweep.sh, current Git commit, diff and status were also saved. registry_summary.json contains historical status counts and running trial records. SHA256SUMS.json covers backup files.

This is a disk backup of saved results, NOT a disk checkpoint of live worker memory. The active trial bodies do not save resumable within-trial state. If the processes exit or the Mac reboots, each unfinished trial must restart; completed trials remain saved and are skipped by the runner. Up to nine current trials may require recomputation.

After a reboot, confirm no sweep workers remain. From the unchanged ISEF26-27 repository, using the same Python environment and original results directory, release abandoned leases with:

```sh
cd /Users/aditrajaram/Desktop/ISEF26-27
PYTHONPATH=src /private/tmp/claude-501/-Users-aditrajaram-Desktop-ISEF26-27/ae4289cd-2076-4db6-a6da-3c5693ead610/scratchpad/.venv-mtg/bin/python -c 'from mtg.harness.registry import Registry; print(Registry("results/registry.sqlite").reclaim_stale(0))'
```

Then run the saved logs/sweep.sh using bash. The script traverses all 16 experiments and nine shards; completed trials are skipped. Its --force flag bypasses the budget check only; it does not force rerunning completed trials. The original Python environment lives under /private/tmp and may need recreation from the saved dependency files if removed. Use this backup to recover results/code only if the original files are lost; do not overwrite newer results blindly.
