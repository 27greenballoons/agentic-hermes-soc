#!/usr/bin/env bash
# Funded runs, one stage at a time. Prints the commands unless --execute is given; never moves to the next stage
# by itself. Each command has its own cap (about 1.25x the high estimate in funding_plan.py). A quota stop
# (exit 5) or any failure ends the stage; re-running the same stage resumes where it stopped.
#
#   bash funded_queue.sh 0              # print stage 0's commands
#   bash funded_queue.sh 0 --execute    # run them (spends Nous Portal usage / credits)
#   bash funded_queue.sh analyze        # free: score and compare everything that has run
#
# Stages (see FUNDING_PLAN.md): 0 v3 dev check | 1 learning train + freeze | 2 H1 x3 | 3 H5 test
#   4 held-out H1 x3 | 5 held-out H5 | 6 ablations | 7 learning repeats | 8 controls
set -euo pipefail
cd "$(dirname "$0")"
STAGE=${1:?stage number or analyze}
RUN=0; [ "${2:-}" = "--execute" ] && RUN=1
EXT=(cptc2018 excytin ainception guide cptc2019)
LOG=runs/funded_queue.log

go() {  # print, or run and log
  echo "+ $*"
  if [ $RUN = 1 ]; then
    echo "$(date -u +%FT%TZ) stage $STAGE: $*" >> "$LOG"
    "$@" || { rc=$?; echo "stopped (exit $rc): $*" | tee -a "$LOG"; exit $rc; }
  fi
}

case $STAGE in
  0) go python3 batch.py pilot_dev --repeat 3 --execute --cap-usd 6
     echo "then: check revision rounds, raw-alert reads and background lists in runs/pilot_dev-r3, and re-price with"
     echo "      python3 funding_plan.py --rate <measured \$/window> --high <1.5x that>" ;;
  1) go python3 learning.py train --repeat 1 --execute --cap-usd 10
     go python3 learning.py freeze --repeat 1 ;;
  2) for r in 1 2 3; do go python3 batch.py H1_main --repeat $r --execute --cap-usd 30; done ;;
  3) go python3 batch.py learning --repeat 1 --execute --cap-usd 30
     go python3 learning.py check --repeat 1 ;;
  4) for d in "${EXT[@]}"; do for r in 1 2 3; do
       go python3 batch.py H1_main --data-root "$d" --repeat $r --execute --cap-usd 8; done; done ;;
  5) for d in "${EXT[@]}"; do go python3 batch.py learning --data-root "$d" --repeat 1 --execute --cap-usd 8; done
     go python3 learning.py check --repeat 1 ;;
  6) for c in D_noroles D_swapmodels D_samemodel; do go python3 batch.py $c --repeat 1 --execute --cap-usd 15; done
     go python3 batch.py H3_noreview --repeat 1 --execute --cap-usd 4 ;;
  7) for r in 2 3; do
       go python3 learning.py train --repeat $r --execute --cap-usd 10
       go python3 learning.py freeze --repeat $r
       go python3 batch.py learning --repeat $r --execute --cap-usd 30
       for d in "${EXT[@]}"; do go python3 batch.py learning --data-root "$d" --repeat $r --execute --cap-usd 8; done
       go python3 learning.py check --repeat $r
     done ;;
  8) go python3 batch.py fallback_fixed --repeat 1 --execute --cap-usd 15
     go python3 batch.py no_lead --repeat 1 --execute --cap-usd 3 ;;
  analyze)
     RUN=1
     go python3 score_all.py
     go python3 compare.py --runs runs/H1_main-r1,runs/H1_main-r2,runs/H1_main-r3 --split test --windows test_all \
        --against runs/b-time-test runs/b-entity-test runs/b-ace1a-test runs/b-ace1b-test
     go python3 compare.py --runs runs/H1_main-r1,runs/H1_main-r2,runs/H1_main-r3 --split test --windows test_all \
        --equivalence 0.05 --against /data/asoc/runs/eval-v1-4-test,/data/asoc/runs/eval-v1-4-test-rep2,/data/asoc/runs/eval-v1-4-test-rep3
     go python3 compare.py --runs runs/learning-r1 --against runs/H1_main-r1,runs/H1_main-r2,runs/H1_main-r3 \
        --split test --windows test_all --by-overlap
     go python3 agreement.py runs/H1_main-r1 runs/H1_main-r2 runs/H1_main-r3 --split test
     for d in "${EXT[@]}"; do
       HERMES_DATA_DIR=/data/ext_datasets/$d go python3 compare.py \
         --runs runs/H1_main-$d-r1,runs/H1_main-$d-r2,runs/H1_main-$d-r3 --split test \
         --against runs/ext-$d-time-test runs/ext-$d-entity-test runs/ext-$d-ace1a-test runs/ext-$d-ace1b-test
       HERMES_DATA_DIR=/data/ext_datasets/$d go python3 compare.py --runs runs/learning-$d-r1 \
         --against runs/H1_main-$d-r1,runs/H1_main-$d-r2,runs/H1_main-$d-r3 --split test
     done ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
