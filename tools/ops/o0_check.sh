#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# THE LAPTOP'S -O0 COMPILE CHECK OF A LIST OF UNITS (lane w1462, 2027-01-02; AGENTS.md "Local -O0 compile check before the
# GitHub build"; tools/ops/capi_split.py THE LAPTOP'S PART, step 2). Orchestrator only, from the integration worktree:
#
#     bash tools/ops/o0_check.sh [--logs DIR] [--out-dir DIR] <unit>[,<unit>] ...
#
#   --logs     where each unit's build output (<unit>.log) and summary.txt go
#              (default ~/mojolearn-evidence/o0-check/<commit>-<UTC time>)
#   --out-dir  the directory of the -O0 libraries (default build/capi_split/o0-check): a compile check only, never run,
#              never shipped, never the unit store's
#
# It replaces a line typed by hand that counted "error:" in each log and so read two units the memory watcher had ended as
# errors=0. A unit's verdict here is tools/ops/compile_round_summary.py's: the compiler's exit status is 0 and its library
# is there and new, read from the record capi_split.py wrote in this round. capi_split.py's own exit status is not the
# verdict either: one unit built beside no front, or beside older units, ends FAIL although it compiled.
# Exit 0 only when every unit named compiled.
#
# SERIAL BY NATURE: the laptop compiles one unit at a time (16 GiB, and the units peak at several GiB each), and that rule,
# with the memory watcher, is tools/compile_slot.sh's, through which every compile here goes (--slot, --workers 1). No host
# is rented for this check; a rented box builds its units side by side with capi_split.py itself.
set -u
cd "$(dirname "$0")/../.." || exit 2
LOGS="" OUT=build/capi_split/o0-check UNITS=""
while [ $# -gt 0 ]; do
    case $1 in
        --logs) LOGS=${2:?--logs names a directory}; shift 2 ;;
        --out-dir) OUT=${2:?--out-dir names a directory}; shift 2 ;;
        -*) echo "o0_check: unknown option $1" >&2; exit 2 ;;
        *) UNITS="$UNITS ${1//,/ }"; shift ;;
    esac
done
case $UNITS in *[!\ ]*) ;; *) echo "usage: bash tools/ops/o0_check.sh [--logs DIR] [--out-dir DIR] <unit>[,<unit>] ..." >&2; exit 2 ;; esac
SHA=$(git rev-parse --short=10 HEAD) || exit 2
LOGS=${LOGS:-$HOME/mojolearn-evidence/o0-check/$SHA-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$LOGS" "$OUT" || exit 2
bash tools/ops/write_build_sources.sh o0_check > "$LOGS/build-sources.out" 2>&1 \
    || { echo "o0_check: the sources a build writes were not written: $LOGS/build-sources.out" >&2; exit 2; }
FLAGS=$(bash tools/ops/capi_build.sh --target host --mode identical --print-flags) && [ -n "$FLAGS" ] \
    || { echo "o0_check: no flags for the host column (tools/ops/capi_build.sh --print-flags)" >&2; exit 2; }
# only records written from here on count (--since): what an earlier check left in $OUT says nothing of this one
SINCE=$(date +%s)
echo "o0_check: $SHA,$UNITS, one at a time at -O0; logs $LOGS"
for u in $UNITS; do
    python3 tools/ops/capi_split.py build --target host --mode identical --units "$u" --slot --workers 1 \
        --out-dir "$OUT" --flags="$FLAGS -O0" > "$LOGS/$u.log" 2>&1
    rm -f "$LOGS/$u.summary"
    python3 tools/ops/compile_round_summary.py "$OUT" --units "$u" --since "$SINCE" --out "$LOGS/$u.summary" > /dev/null 2>&1
    sed -n 1p "$LOGS/$u.summary" 2>/dev/null || echo "$u: no summary: $LOGS/$u.log"
done
python3 tools/ops/compile_round_summary.py "$OUT" --units "$UNITS" --since "$SINCE" --out "$LOGS/summary.txt"
rc=$?
echo "o0_check: rc=$rc $LOGS/summary.txt"
exit $rc
