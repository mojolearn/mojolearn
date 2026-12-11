#!/usr/bin/env bash
# The compile round's build step on the CPU box (orchestrator only; run from the tree to build): the split C library,
# then the single C library with the owned host math stage.
# ONE BUILD AT A TIME (lane cicd-eval, 2026-12-10): this job ran the two side by side until `mojo build` segfaulted
# (rc=139) on different units in two builds that ran beside other builds, while a build alone (1,239 s) did not
# (WAITING_ON 0e). The two builds now run one after the other under the box's build lock
# (${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock, tools/ops/build_lock_lib.sh, the lock
# tools/ops/capi_release_build_job.sh and tools/ops/cpu_box_checks_job.sh take), so no other job's compile runs beside
# them either. Audit cicd-eval: the lock is taken ONCE for both builds (was: once per build, so another job could take
# the box between them) and released before the adapters' tests, or passed to the Mojo adapter smoke's compile when
# that is still running (lane cxa-checks, 2026-12-11: the smoke is compiled under this lock, below; the adapters'
# mojo unit runs its binary and takes no lock).
# PARALLEL PLAN: the split build runs its units side by side across the cores up to the memory (capi_split.py). The
# single library is ONE `mojo build`, serial by nature (one compiler process): while it runs the box's other cores are
# idle (5,503 s of 31 idle cores on cpc1 after a 1,928 s split), the price of one build at a time until the crash is
# understood. COMPILE_ROUND_BESIDE=1 (audit cicd-eval; the default since audit lane cxb-checks, 2026-12-11, so the box's
# cores are not idle for the single library's 5,503 s; COMPILE_ROUND_BESIDE=0 is the off switch): the single library
# starts first and the split build runs beside it under ONE memory budget, its admission reserving the single
# library's measured peak (`--reserve-gib`, from $CPU_CHECKS_HOME/peaks.tsv `capi-host`, else 100 GiB). The crash was
# seen only beside OTHER JOBS, each of which admitted its compiles against the whole box's memory with no account of
# the other's growth; one budget removes that, so the wall drops to about the single library's time. If it crashes
# alone in that form, the reproducer goes to Modular and the default goes off. The Mojo adapter smoke (another single
# compile, one core) runs beside the single library when the budget holds both, else after the builds (below);
# CAPI_MOJO_SMOKE_BESIDE=0 (the switch tools/ops/capi_release_build_job.sh reads, default 1 there too) forces after.
# Both defaults are on and unproven: THE FIRST BOX RUN DECIDES them.
# The generated sources are written once, by the first build's generate step; the second passes --no-generate.
set -uo pipefail
O=${1:?results directory}; mkdir -p "$O"
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=build_lock_lib.sh
. "$HERE/build_lock_lib.sh"
BUILD_LOCK_WHO="compile_round_job $O"
# THE MOJO ADAPTER SMOKE (lane cxa-checks, 2026-12-11; tools/ops/mojo_smoke_lib.sh says why): its one whole-core compile
# (about 90 minutes, one compiler thread, about 56 GB) is a compile of THIS job, under this job's lock: beside the
# single library (one busy core of the box) when the memory holds both, else right after the builds. The adapters'
# tests then run its binary (AT_MOJO_SMOKE_BIN); before, their mojo unit took the lock again after this job released
# it, so another job could take the box between, or wait 90 minutes behind one busy core. When the builds are over and
# the smoke still compiles, the lock passes to it alone (its session keeps descriptor 9; the kernel drops the lock when
# it ends) and the other adapters' tests run beside it.
# shellcheck source=box_cores_lib.sh
. "$HERE/box_cores_lib.sh"
# shellcheck source=mojo_smoke_lib.sh
. "$HERE/mojo_smoke_lib.sh"
GIB=1048576
BUDGET_KB=$(( $(alloc_mem_total_kb) * 85 / 100 ))
SMOKE=0; SMOKE_PID=""; SMOKE_BIN="$PWD/build/mojo-smoke/mojo_api_smoke"; SMOKE_KB=$(mojo_smoke_peak_kb)
LEDGER=${CPU_CHECKS_HOME:-/root/cpu-checks}/ledger
[ "${COMPILE_ROUND_ADAPTERS:-1}" = 1 ] && [[ ",${AT_ADAPTERS:-mojo}," == *,mojo,* ]] && SMOKE=1
smoke_start() {  # <where>: the compile in its own session, keeping the lock's descriptor 9; in the box's memory ledger
    mkdir -p "$(dirname "$SMOKE_BIN")" "$LEDGER" 2> /dev/null
    # an earlier round's binary and .done in this tree would read as this compile's, done (smoke_running, the mojo unit)
    rm -f "$SMOKE_BIN" "$SMOKE_BIN.done" "$SMOKE_BIN.time"
    # $5, this job's pid: the compile stops itself when this job is gone (a cancel reaches only this job's process
    # group, not the compile's session: tools/ops/mojo_smoke_lib.sh)
    setsid -w bash -c 'cd "$2" && . "$1" && mojo_smoke_build "$3" "$5"; rc=$?; mojo_smoke_record_peak "$3"; rm -f "$4"; exit $rc' \
        _ "$HERE/mojo_smoke_lib.sh" "$PWD" "$SMOKE_BIN" "$LEDGER/compile-round-$$-mojo-smoke" "$$" \
        > "$O/mojo-smoke.log" 2>&1 < /dev/null &
    SMOKE_PID=$!
    echo "$SMOKE_PID $SMOKE_KB" > "$LEDGER/compile-round-$$-mojo-smoke" 2> /dev/null
    echo "MOJO SMOKE compile $1 (pid $SMOKE_PID, peak estimate $(( SMOKE_KB / GIB )) GiB of a $(( BUDGET_KB / GIB )) GiB budget)" >> "$O/plan.txt"
}
smoke_running() { [ -n "$SMOKE_PID" ] && [ ! -f "$SMOKE_BIN.done" ] && kill -0 "$SMOKE_PID" 2> /dev/null; }
peak_kb=$(awk -F'\t' '$1 == "capi-host" && $2 ~ /^[0-9]+$/ {if ($2 > m) m = $2} END {if (m > 0) print m}' \
          "${CPU_CHECKS_HOME:-/root/cpu-checks}/peaks.tsv" 2> /dev/null)
SINGLE_KB=${peak_kb:-104857600}
: > "$O/plan.txt"
build_lock_take 9 2>> "$O/build-lock.log" || { echo "COMPILE ROUND rc=75: no build lock ($(tail -n 1 "$O/build-lock.log"))"; exit 75; }
if [ "${COMPILE_ROUND_BESIDE:-1}" = 1 ]; then
    reserve_gib=$(( SINGLE_KB / GIB + 4 ))
    echo "COMPILE ROUND beside: the single library first, the split beside it reserving ${reserve_gib} GiB" >> "$O/plan.txt"
    ( S=$(date +%s); pixi run bash tools/ops/capi_build.sh --out-dir build/capi-single > "$O/single.log" 2>&1
      echo "SINGLE rc=$? secs=$(( $(date +%s) - S ))" > "$O/single.done" ) 9>&- &
    single_pid=$!
    # the split starts when the single build has staged (its generate step is past: one writer of the generated files)
    for _ in $(seq 1 240); do
        grep -q -a -m1 'capi_build: staged\|did not compile\|REFUS\|failed' "$O/single.log" 2> /dev/null && break
        [ -f "$O/single.done" ] && break
        sleep 5
    done
    # the Mojo smoke beside both when the budget holds the single library, the smoke and two 16 GiB split units; the
    # split's admission then reserves the smoke's peak too
    if [ "$SMOKE" = 1 ] && [ "${CAPI_MOJO_SMOKE_BESIDE:-1}" = 1 ] && [ $(( SINGLE_KB + SMOKE_KB + 32 * GIB )) -le "$BUDGET_KB" ]; then
        smoke_start "beside the single library and the split build"
        reserve_gib=$(( reserve_gib + SMOKE_KB / GIB ))
    fi
    ( S=$(date +%s); pixi run bash tools/ops/capi_build.sh --split --no-generate --split-args "--reserve-gib $reserve_gib" \
          --out-dir build/capi-split > "$O/split.log" 2>&1
      echo "SPLIT rc=$? secs=$(( $(date +%s) - S ))" > "$O/split.done" ) 9>&- &
    split_pid=$!
    wait "$single_pid" "$split_pid"   # (not the smoke: it may outlive the builds, holding the lock alone)
else
    S=$(date +%s); pixi run bash tools/ops/capi_build.sh --split --out-dir build/capi-split > "$O/split.log" 2>&1 9>&-
    echo "SPLIT rc=$? secs=$(( $(date +%s) - S ))" > "$O/split.done"
    # the single library is one compile on one core: the Mojo smoke (another) beside it when the memory holds both
    if [ "$SMOKE" = 1 ] && [ "${CAPI_MOJO_SMOKE_BESIDE:-1}" = 1 ] && grep -q '^SPLIT rc=0 ' "$O/split.done" && [ $(( SINGLE_KB + SMOKE_KB )) -le "$BUDGET_KB" ]; then
        smoke_start "beside the single library"
    fi
    S=$(date +%s); pixi run bash tools/ops/capi_build.sh --no-generate --out-dir build/capi-single > "$O/single.log" 2>&1 9>&-
    echo "SINGLE rc=$? secs=$(( $(date +%s) - S ))" > "$O/single.done"
fi
if [ "$SMOKE" = 1 ]; then
    if ! grep -q '^SINGLE rc=0 ' "$O/single.done"; then
        # no single library, so no adapters' tests to run the smoke: its compile is not worth the lock (stopped by its
        # session: GNU timeout inside it leads a process group of its own)
        # (and waited for, so the lock released below is not released under a compile that is still going)
        if smoke_running; then
            pkill -TERM -s "$SMOKE_PID" 2> /dev/null; wait "$SMOKE_PID" 2> /dev/null
            echo "MOJO SMOKE not run: its compile was stopped, the single library did not build" >> "$O/plan.txt"
        fi
        SMOKE_PID=""
        echo "MOJO SMOKE not run: the single library did not build, so no adapters' tests run it"
    elif [ -z "$SMOKE_PID" ]; then
        smoke_start "after the builds (the budget did not hold it beside them)"
    fi
fi
if smoke_running; then
    # the lock passes to the smoke's compile (an `flock -u` here would unlock it for the compile too)
    echo "pid $SMOKE_PID the Mojo smoke compile of compile_round_job $O since $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$BUILD_LOCK.holder"
    exec 9>&-
else
    build_lock_release 9
fi
cat "$O/split.done" "$O/single.done"
# THE ADAPTERS' OWN TESTS over the single library (lane cicd-eval; tools/ops/adapter_tests_job.sh: every adapter at once,
# reporting unless AT_BLOCKING=1); COMPILE_ROUND_ADAPTERS=0 skips them. The mojo unit runs the smoke compiled above (it
# waits for its .done), taking no lock.
if [ "${COMPILE_ROUND_ADAPTERS:-1}" = 1 ] && grep -q '^SINGLE rc=0 ' "$O/single.done"; then
    smoke_env=(); [ -n "$SMOKE_PID" ] && smoke_env=(AT_MOJO_SMOKE_BIN="$SMOKE_BIN" AT_MOJO_SMOKE_LOG="$O/mojo-smoke.log"
                                                    AT_MOJO_SMOKE_PID="$SMOKE_PID")
    env ${smoke_env[@]+"${smoke_env[@]}"} MOJOLEARN_RESULTS_DIR="$O/adapters" AT_LIB_DIR="$PWD/build/capi-single" \
        bash tools/ops/adapter_tests_job.sh > "$O/adapters.log" 2>&1
    echo "ADAPTERS rc=$? $(sed -n 3p "$O/adapters/SUMMARY.md" 2> /dev/null)"
fi
if [ -n "$SMOKE_PID" ]; then
    wait "$SMOKE_PID" 2> /dev/null
    # the verdict leads the line: a failed, stopped or timed-out compile is red, never read as passed or skipped
    sdone=$(cat "$SMOKE_BIN.done" 2> /dev/null)
    case "$sdone" in
        "rc=0 "*) sv=green ;;
        "rc=124 "*|"rc=137 "*) sv="red: stopped at its ${MOJO_SMOKE_TIMEOUT:-10800}s deadline (MOJO_SMOKE_TIMEOUT)" ;;
        rc=*) sv="red: did not compile" ;;
        *) sv="red: ended without a result (stopped or killed)" ;;
    esac
    echo "MOJO SMOKE $sv ${sdone:+($sdone) }($O/mojo-smoke.log)"
fi
