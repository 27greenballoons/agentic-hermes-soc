#!/usr/bin/env bash
# 2026-12-05: wait (up to 90 min) for the 6b live check started from the Claude session, then approve it if it
# passed the same review used for 1/5/6a: exit 0 or 2, one prediction written, trace lines from all three roles,
# no 402 in its logs. Reports to Telegram in plain words either way. Runs detached so the user can log off.
cd "$(dirname "$0")/.."
D=runs/D_selfdirected-r9
for i in $(seq 1 90); do grep -q "^\[6b\] exit" runs/live_checks.log 2>/dev/null && break; sleep 60; done
rc=$(grep "^\[6b\] exit" runs/live_checks.log | tail -1 | awk '{print $3}')
preds=$(ls $D/predictions 2>/dev/null | wc -l)
tr=0; for r in lead analyst correlator; do n=$(cat $D/home/profiles/$r/trace/calls.jsonl 2>/dev/null | wc -l); [ "$n" -gt 0 ] && tr=$((tr+1)); done
q=$(grep -l -E 'HTTP 402|credits_exhausted|usage_window' -r $D --include=*.log 2>/dev/null | wc -l)
if { [ "$rc" = 0 ] || [ "$rc" = 2 ]; } && [ "$preds" -ge 1 ] && [ "$tr" = 3 ] && [ "$q" = 0 ]; then
  touch runs/autopilot/OK_6b; msg="The test run for Step 6b (team that organizes its own work) worked, so Step 6b is approved and will run when its turn comes."
else
  msg="The test run for Step 6b did not pass (exit '${rc:-none}', predictions $preds, roles traced $tr/3, limit errors $q). Step 6b will be left out unless I fix it in a later session; everything else continues."
fi
echo "$(date -u +%FT%TZ) approve_6b: $msg" >> runs/autopilot/autopilot.log
python3 -c "import sys, plain_updates as pu; pu.send(sys.argv[1])" "$msg"
