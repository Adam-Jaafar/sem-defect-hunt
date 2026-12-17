#!/usr/bin/env bash
# Practice batch: alignment + reconnaissance on every practice problem except cone-angle.
# Each problem: restart -> gun -> survey looks (start and centre) -> v2.2.1 at 2000x and 10000x
# -> verify -> give up (frees the slot). Never submits. One problem at a time.
# Usage: bash scripts/practice_batch.sh [wait-file]   (waits for "v221 chain done" in wait-file first)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
if [ -n "${1:-}" ]; then
  until grep -q "v221 chain done" "$1" 2>/dev/null; do sleep 20; done
  echo "sandbox chain done; starting practice batch"
fi
for cid in try-hunt-particle-find try-hunt-particle-size try-hunt-track-crack try-hunt-track-short \
           try-hunt-gap-particle try-hunt-pad-crack try-hunt-patch-etched try-hunt-patch-unetched; do
  [ "$cid" = "try-hunt-cone-angle" ] && continue
  echo "=== $cid $(date +%H:%M:%S)"
  python scripts/practice_column_probe.py "$cid" --restart --give-up --skip-spot --record \
    --survey-mag 200 --look-mags 100,200,500,1000 --tag batch > "outputs/practice/batch_${cid#try-hunt-}.log" 2>&1
  echo "=== $cid exit $? $(date +%H:%M:%S)"
  tail -4 "outputs/practice/batch_${cid#try-hunt-}.log"
done
echo "practice batch done"
