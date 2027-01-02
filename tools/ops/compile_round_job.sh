#!/usr/bin/env bash
# The compile round's build step on the CPU box (orchestrator only; run from the tree to build): the split C library,
# then the single C library with the owned host math stage.
# ONE BUILD AT A TIME (lane cicd-eval, 2026-12-10): this job ran the two side by side until `mojo build` segfaulted
# (rc=139) on different units in two builds that ran beside other builds, while a build alone (1,239 s) did not
# (WAITING_ON 0e). The two builds now run one after the other under the box's build lock
# (${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock, tools/ops/build_lock_lib.sh, the lock
# tools/ops/capi_release_build_job.sh and tools/ops/cpu_box_checks_job.sh take), so no other job's compile runs beside
# them either. Audit cicd-eval: the lock is taken ONCE for both builds (was: once per build, so another job could take
# the box between them) and released before the adapters' tests, which compile nothing that needs it (the Mojo
# adapter's smoke links the built library: src/mojo_api/LINKING.md).
# PARALLEL PLAN: the split build runs its units side by side across the cores up to the memory (capi_split.py). The
# single library is ONE `mojo build`, serial by nature (one compiler process): while it runs the box's other cores are
# idle (5,503 s of 31 idle cores on cpc1 after a 1,928 s split), the price of one build at a time until the crash is
# understood. COMPILE_ROUND_BESIDE=1 (audit cicd-eval; the default since audit lane cxb-checks, 2026-12-11, so the box's
# cores are not idle for the single library's 5,503 s; COMPILE_ROUND_BESIDE=0 is the off switch): the single library
# starts first and the split build runs beside it under ONE memory budget, its admission reserving the single
# library's measured peak (`--reserve-gib`, from $CPU_CHECKS_HOME/peaks.tsv `capi-host`, else 100 GiB). The crash was
# seen only beside OTHER JOBS, each of which admitted its compiles against the whole box's memory with no account of
# the other's growth; one budget removes that, so the wall drops to about the single library's time. If it crashes
# alone in that form, the reproducer goes to Modular and the default goes off. The default is on and unproven: THE
# FIRST BOX RUN DECIDES it.
# The generated sources are written once, by the first build's generate step; the second passes --no-generate.
set -uo pipefail
O=${1:?results directory}; mkdir -p "$O"
rm -f "$O/split.done" "$O/single.done"   # (a status an earlier run of this directory left is not this one's)
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=build_lock_lib.sh
. "$HERE/build_lock_lib.sh"
BUILD_LOCK_WHO="compile_round_job $O"
build_lock_take 9 2>> "$O/build-lock.log" || { echo "COMPILE ROUND rc=75: no build lock ($(tail -n 1 "$O/build-lock.log"))"; exit 75; }
if [ "${COMPILE_ROUND_BESIDE:-1}" = 1 ]; then
    peak_kb=$(awk -F'\t' '$1 == "capi-host" && $2 ~ /^[0-9]+$/ {if ($2 > m) m = $2} END {if (m > 0) print m}' \
              "${CPU_CHECKS_HOME:-/root/cpu-checks}/peaks.tsv" 2> /dev/null)
    reserve_gib=$(( ${peak_kb:-104857600} / 1048576 + 4 ))
    echo "COMPILE ROUND beside: the single library first, the split beside it reserving ${reserve_gib} GiB" > "$O/plan.txt"
    ( S=$(date +%s); pixi run bash tools/ops/capi_build.sh --out-dir build/capi-single > "$O/single.log" 2>&1
      echo "SINGLE rc=$? secs=$(( $(date +%s) - S ))" > "$O/single.done" ) 9>&- &
    # the split starts when the single build has staged (its generate step is past: one writer of the generated files)
    for _ in $(seq 1 240); do
        grep -q -a -m1 'capi_build: staged\|did not compile\|REFUS\|failed' "$O/single.log" 2> /dev/null && break
        [ -f "$O/single.done" ] && break
        sleep 5
    done
    ( S=$(date +%s); pixi run bash tools/ops/capi_build.sh --split --no-generate --split-args "--reserve-gib $reserve_gib" \
          --out-dir build/capi-split > "$O/split.log" 2>&1
      echo "SPLIT rc=$? secs=$(( $(date +%s) - S ))" > "$O/split.done" ) 9>&- &
    wait
else
    S=$(date +%s); pixi run bash tools/ops/capi_build.sh --split --out-dir build/capi-split > "$O/split.log" 2>&1 9>&-
    echo "SPLIT rc=$? secs=$(( $(date +%s) - S ))" > "$O/split.done"
    S=$(date +%s); pixi run bash tools/ops/capi_build.sh --no-generate --out-dir build/capi-single > "$O/single.log" 2>&1 9>&-
    echo "SINGLE rc=$? secs=$(( $(date +%s) - S ))" > "$O/single.done"
fi
build_lock_release 9
# THE JOB'S EXIT STATUS IS THE BUILDS' (lane w1462: it was the adapters' line's, or 0 when they were skipped, so a round
# whose split or single build failed, or was killed before it wrote its status, ended 0). Each unit of the split by name:
# tools/ops/compile_round_summary.py, which is red for a unit that was ended or left no library
RC=0
for b in split single; do
    [ -s "$O/$b.done" ] || echo "$(echo "$b" | tr a-z A-Z) rc=none (its build ended before it wrote a status)" > "$O/$b.done"
    grep -q '^[A-Z]* rc=0 ' "$O/$b.done" || RC=1
done
cat "$O/split.done" "$O/single.done"
python3 tools/ops/compile_round_summary.py build/capi-split --out "$O/units.txt" > "$O/units.log" 2>&1 || RC=1
tail -n 2 "$O/units.log"
# THE ADAPTERS' OWN TESTS over the single library (lane cicd-eval; tools/ops/adapter_tests_job.sh: every adapter at once,
# the Mojo smoke among them as a link build plus run; reporting unless AT_BLOCKING=1); COMPILE_ROUND_ADAPTERS=0 skips them
if [ "${COMPILE_ROUND_ADAPTERS:-1}" = 1 ] && grep -q '^SINGLE rc=0 ' "$O/single.done"; then
    MOJOLEARN_RESULTS_DIR="$O/adapters" AT_LIB_DIR="$PWD/build/capi-single" bash tools/ops/adapter_tests_job.sh \
        > "$O/adapters.log" 2>&1
    arc=$?
    echo "ADAPTERS rc=$arc $(sed -n 3p "$O/adapters/SUMMARY.md" 2> /dev/null)"
    [ "$arc" = 0 ] || [ "${AT_BLOCKING:-0}" != 1 ] || RC=1   # (reporting unless AT_BLOCKING=1, as said above)
fi
exit "$RC"
