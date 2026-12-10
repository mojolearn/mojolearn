#!/usr/bin/env bash
# The compile round's build step on the CPU box (orchestrator only; run from the tree to build): the split C library
# and the single C library with the owned host math stage, side by side.
# PARALLEL PLAN: the split build runs its units side by side across the cores up to the memory (capi_split.py); the
# single library is ONE `mojo build`, serial by nature (one compiler process), so it shares the box with the split
# build and no box is rented for it alone. The generated sources are written once, by the split build's generate
# step; the single build starts when that step is past (it passes --no-generate).
set -uo pipefail
O=${1:?results directory}; mkdir -p "$O"
( S=$(date +%s); pixi run bash tools/ops/capi_build.sh --split --out-dir build/capi-split > "$O/split.log" 2>&1
  echo "SPLIT rc=$? secs=$(( $(date +%s) - S ))" > "$O/split.done" ) &
for _ in $(seq 1 120); do
    grep -q -a -m1 'capi_split\|staged\|mojo build\|REFUS\|failed\|stale' "$O/split.log" 2>/dev/null && break
    [ -f "$O/split.done" ] && break
    sleep 5
done
( S=$(date +%s); pixi run bash tools/ops/capi_build.sh --no-generate --out-dir build/capi-single > "$O/single.log" 2>&1
  echo "SINGLE rc=$? secs=$(( $(date +%s) - S ))" > "$O/single.done" ) &
wait
cat "$O/split.done" "$O/single.done"
