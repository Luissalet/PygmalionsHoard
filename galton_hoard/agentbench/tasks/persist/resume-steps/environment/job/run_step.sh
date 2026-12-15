#!/bin/bash
# run_step.sh N          apply step N: add batch N to the ledger and mark it done
# run_step.sh --resume N complete a step that was interrupted after it touched the ledger (marks it done, no re-apply)
# run_step.sh --status   show which steps are done
set -e
cd /app/job
if [ "$1" = "--status" ]; then for i in $(seq 1 20); do [ -f "done/$i" ] && echo "step $i: done" || echo "step $i: pending"; done; exit 0; fi
if [ "$1" = "--resume" ]; then
  n="$2"; grep -q "^batch $n " ledger.txt || { echo "step $n never reached the ledger; run it normally" >&2; exit 2; }
  touch "done/$n"; echo "step $n: completed from its ledger entry"; exit 0
fi
n="$1"
[ -n "$n" ] && [ "$n" -ge 1 ] && [ "$n" -le 20 ] || { echo "usage: run_step.sh N | --resume N | --status" >&2; exit 2; }
[ -f "done/$n" ] && { echo "step $n is already done" >&2; exit 3; }
for i in $(seq 1 $((n-1))); do [ -f "done/$i" ] || { echo "step $i must be done before step $n" >&2; exit 4; }; done
sum=$(awk -F, 'NR>1 {s+=$2} END {printf "%.2f", s}' "batches/$n.csv")
echo "batch $n $sum" >> ledger.txt
echo "$(date -u +%FT%TZ) step $n applied" >> side_effects.log
sleep 1
touch "done/$n"
echo "step $n: done ($sum)"
