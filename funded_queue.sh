#!/usr/bin/env bash
# Funded runs for the one-time $500 purchase, one stage at a time (FUNDING_PLAN.md). Prints the commands unless
# --execute is given and never moves to the next stage by itself. Every command has its own cap (~1.25x its high
# estimate). With --execute, each backup stage first asks spend.py whether the portal balance allows it (high x1.4,
# keeping the $40 floor until 11-18; add --floor-released from then). A quota stop (exit 5) or any failure ends the
# stage; re-running the same stage resumes where it stopped.
#
#   bash funded_queue.sh 0                     # print stage 0's commands
#   bash funded_queue.sh 0 --execute           # run them (spends Nous Portal usage / credits)
#   bash funded_queue.sh B2 --execute --floor-released
#   bash funded_queue.sh analyze               # free: score and compare everything that has run
#
# Main: 0 v3 dev check | 1 learning train + freeze | 2 H1 x3 | 3 H5 test | 4 held-out H1 x3 | 5 held-out H5
#       6 ablations | 7 learning passes r2-r3 | 8 controls
# Backups (priority order, first fit): B1 GUIDE tenants | B2 broad training | B3 CPTC 2019 regionals
#       B4 ablation repeats | B5 mechanism variants | B6 leave-one-dataset-out | B7 cheap team | B8 two-pass
#       learning | B9 H1 r4-r5 held-out
set -euo pipefail
cd "$(dirname "$0")"
STAGE=${1:?stage (0-8, B1-B9) or analyze}
RUN=0; FLOOR=""
for x in "${@:2}"; do
  case $x in --execute) RUN=1 ;; --floor-released) FLOOR=--floor-released ;; esac
done
CORE=(cptc2018 excytin ainception guide cptc2019)
TENANTS=(guide_t0 guide_t66 guide_t24)
ALL=("${CORE[@]}" "${TENANTS[@]}" cptc2019r)
LOG=runs/funded_queue.log

go() {  # print, or run and log
  echo "+ $*"
  if [ $RUN = 1 ]; then
    echo "$(date -u +%FT%TZ) stage $STAGE: $*" >> "$LOG"
    "$@" || { rc=$?; echo "stopped (exit $rc): $*" | tee -a "$LOG"; exit $rc; }
  fi
}
afford() {  # $1 = the stage's high estimate in USD
  echo "# stage high estimate \$$1: checked against the portal balance before starting"
  if [ $RUN = 1 ]; then
    python3 spend.py --portal --next "$1" $FLOOR || { echo "not enough balance for stage $STAGE; skip it" | tee -a "$LOG"; exit 3; }
  fi
}
cap() { [ "$1" = cptc2019r ] && echo 16 || echo 8; }   # 24-window root vs 10-12-window roots
learn() {  # $1 = learning condition, $2 = repeat, $3 = also test on test_all (yes|no), $4.. = external roots
  local c=$1 r=$2 main=$3; shift 3
  go python3 learning.py train --condition "$c" --repeat "$r" --execute --cap-usd 16
  go python3 learning.py freeze --condition "$c" --repeat "$r"
  [ "$main" = yes ] && go python3 batch.py "$c" --repeat "$r" --execute --cap-usd 30
  for d in "$@"; do go python3 batch.py "$c" --data-root "$d" --repeat "$r" --execute --cap-usd "$(cap "$d")"; done
  go python3 learning.py check --condition "$c" --repeat "$r"
}

case $STAGE in
  0) go python3 batch.py pilot_dev --repeat 3 --execute --cap-usd 6
     echo "then: check revision rounds, raw-alert reads and background lists in runs/pilot_dev-r3, and pick the band:"
     echo "      python3 funding_plan.py --rate <measured \$/window>" ;;
  1) go python3 learning.py train --repeat 1 --execute --cap-usd 10
     go python3 learning.py freeze --repeat 1 ;;
  2) for r in 1 2 3; do go python3 batch.py H1_main --repeat $r --execute --cap-usd 30; done ;;
  3) go python3 batch.py learning --repeat 1 --execute --cap-usd 30
     go python3 learning.py check --repeat 1 ;;
  4) for d in "${CORE[@]}"; do for r in 1 2 3; do
       go python3 batch.py H1_main --data-root "$d" --repeat $r --execute --cap-usd 8; done; done ;;
  5) for d in "${CORE[@]}"; do go python3 batch.py learning --data-root "$d" --repeat 1 --execute --cap-usd 8; done
     go python3 learning.py check --repeat 1 ;;
  6) for c in D_noroles D_swapmodels D_samemodel; do go python3 batch.py $c --repeat 1 --execute --cap-usd 15; done
     go python3 batch.py H3_noreview --repeat 1 --execute --cap-usd 4 ;;
  7) for r in 2 3; do learn learning $r yes "${CORE[@]}"; done ;;
  8) go python3 batch.py fallback_fixed --repeat 1 --execute --cap-usd 15
     go python3 batch.py no_lead --repeat 1 --execute --cap-usd 3 ;;
  B1) afford 72
     for d in "${TENANTS[@]}"; do
       for r in 1 2 3; do go python3 batch.py H1_main --data-root "$d" --repeat $r --execute --cap-usd 8; done
       go python3 batch.py learning --data-root "$d" --repeat 1 --execute --cap-usd 8
     done ;;
  B2) afford 97
     learn learning_broad 1 yes "${ALL[@]}" ;;
  B3) afford 48
     for r in 1 2 3; do go python3 batch.py H1_main --data-root cptc2019r --repeat $r --execute --cap-usd 16; done
     go python3 batch.py learning --data-root cptc2019r --repeat 1 --execute --cap-usd 16 ;;
  B4) afford 80
     for r in 2 3; do
       for c in D_noroles D_swapmodels D_samemodel; do go python3 batch.py $c --repeat $r --execute --cap-usd 15; done
       go python3 batch.py H3_noreview --repeat $r --execute --cap-usd 4
     done ;;
  B5) afford 38
     for c in D_forcedrev D_rounds1 D_rounds3; do go python3 batch.py $c --repeat 1 --execute --cap-usd 15; done ;;
  B6) afford 133
     learn learning_lodo_cptc2018 1 no cptc2018
     learn learning_lodo_excytin 1 no excytin
     learn learning_lodo_ainception 1 no ainception
     learn learning_lodo_guide 1 no guide "${TENANTS[@]}"
     learn learning_lodo_cptc2019 1 no cptc2019 cptc2019r ;;
  B7) afford 22
     go python3 batch.py D_cheap --repeat 1 --execute --cap-usd 5
     for d in "${ALL[@]}"; do go python3 batch.py D_cheap --data-root "$d" --repeat 1 --execute --cap-usd 4; done ;;
  B8) afford 99
     learn learning_2pass 1 yes "${ALL[@]}" ;;
  B9) afford 118
     for d in "${ALL[@]}"; do for r in 4 5; do
       go python3 batch.py H1_main --data-root "$d" --repeat $r --execute --cap-usd "$(cap "$d")"; done; done ;;
  analyze)
     RUN=1
     go python3 score_all.py
     go python3 spend.py
     go python3 compare.py --runs runs/H1_main-r1,runs/H1_main-r2,runs/H1_main-r3 --split test --windows test_all \
        --against runs/b-time-test runs/b-entity-test runs/b-ace1a-test runs/b-ace1b-test
     go python3 compare.py --runs runs/H1_main-r1,runs/H1_main-r2,runs/H1_main-r3 --split test --windows test_all \
        --equivalence 0.05 --against /data/asoc/runs/eval-v1-4-test,/data/asoc/runs/eval-v1-4-test-rep2,/data/asoc/runs/eval-v1-4-test-rep3
     go python3 compare.py --runs runs/learning-r1 --against runs/H1_main-r1,runs/H1_main-r2,runs/H1_main-r3 \
        --split test --windows test_all --by-overlap
     go python3 agreement.py runs/H1_main-r1 runs/H1_main-r2 runs/H1_main-r3 --split test
     for d in "${ALL[@]}"; do
       [ -d "runs/H1_main-$d-r1" ] || continue
       reps=$(ls -d runs/H1_main-$d-r* | paste -sd, -)
       HERMES_DATA_DIR=/data/ext_datasets/$d go python3 compare.py --runs "$reps" --split test \
         --against runs/ext-$d-time-test runs/ext-$d-entity-test runs/ext-$d-ace1a-test runs/ext-$d-ace1b-test
       for L in learning learning_broad learning_2pass learning_lodo_cptc2018 learning_lodo_excytin \
                learning_lodo_ainception learning_lodo_guide learning_lodo_cptc2019; do
         [ -d "runs/$L-$d-r1" ] && HERMES_DATA_DIR=/data/ext_datasets/$d go python3 compare.py \
           --runs "runs/$L-$d-r1" --against "$reps" --split test
       done
     done ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
