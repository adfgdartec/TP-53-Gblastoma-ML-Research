#!/bin/bash
cd /Users/aditrajaram/Desktop/ISEF26-27
SP=/private/tmp/claude-501/-Users-aditrajaram-Desktop-ISEF26-27/ae4289cd-2076-4db6-a6da-3c5693ead610/scratchpad
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# EXP-01 first: 190 of its 300 trials were untraceable and it is the headline benchmark.
# Then the beyond-JEPA comparison, the published baselines, the doubly robust families,
# the mechanism test, and finally the re-run of the original bet ladder.
EXPS="EXP-01 EXP-20 EXP-18 EXP-26 EXP-25 EXP-21 EXP-24 EXP-13 EXP-22 EXP-12 EXP-11 EXP-14 EXP-16 EXP-15 EXP-17 EXP-19"
for i in 0 1 2 3 4 5 6 7 8; do
  (
    for e in $EXPS; do
      $SP/.venv-mtg/bin/python scripts/run_trial.py --experiment $e --shard $i/9 \
        --results results --force >> $SP/sweep-$i.log 2>&1
    done
  ) &
done
wait
echo "SWEEP COMPLETE"
