#!/usr/bin/env bash
# One-window live checks for the v4 stages whose code path has never run against a model (autopilot NEEDS_CHECK:
# 1, 5, 6a, 6b). Each runs in a throwaway repeat 9 directory, so no real run folder is touched. Prints the commands
# unless --execute is given. About $0.50-0.80 per check, ~$3 in all. Nothing here creates runs/autopilot/OK_<stage>:
# read each check's output first, then `touch runs/autopilot/OK_<stage>` for the ones that worked.
#
#   bash live_checks.sh              # print
#   bash live_checks.sh --execute    # run all four (needs the Nous login and credits)
#   bash live_checks.sh --execute 6a # run one
set -uo pipefail
cd "$(dirname "$0")"
RUN=0; ONLY=""
for x in "$@"; do case $x in --execute) RUN=1 ;; *) ONLY=$x ;; esac; done
LOG=runs/live_checks.log
check() {  # $1 = stage, rest = command
  local s=$1; shift
  [ -n "$ONLY" ] && [ "$ONLY" != "$s" ] && return 0
  echo "+ [$s] $*"
  if [ $RUN = 1 ]; then
    echo "$(date -u +%FT%TZ) check $s: $*" >> "$LOG"
    "$@" 2>&1 | tee -a "$LOG" | tail -15
    echo "[$s] exit ${PIPESTATUS[0]}" | tee -a "$LOG"
  fi
}
# cap 0.01: both learning.py loops check the cap after each window, so exactly one window runs
check 1  python3 learning.py train --condition learning_native --repeat 9 --execute --cap-usd 0.01
check 5  python3 learning.py stream --condition native_stream --repeat 9 --execute --cap-usd 0.01
check 6a python3 batch.py D_tools --repeat 9 --windows dev-001 --execute --cap-usd 1.5
check 6b python3 batch.py D_selfdirected --repeat 9 --windows dev-001 --execute --cap-usd 1.5 --timeout 2400
# per-call trace (tools/trace_hook.py, added 2026-12-03): every live check must leave trace lines, or context-window
# tracking is silently off for the paid runs. Lists each repeat-9 run home's trace line count per role.
if [ $RUN = 1 ]; then
  for h in runs/*-r9/home runs/*-r9*/home; do
    [ -d "$h/profiles" ] || continue
    for r in lead analyst correlator; do
      n=$(cat "$h/profiles/$r/trace/calls.jsonl" 2>/dev/null | wc -l)
      echo "trace $h $r: $n lines$([ "$n" = 0 ] && echo '  <-- NO TRACE: do not start paid runs until fixed')" | tee -a "$LOG"
    done
  done
fi
[ $RUN = 1 ] && echo "review the output above (cost reported, prediction written, no 402s, trace lines > 0), then touch runs/autopilot/OK_<stage>"
exit 0
