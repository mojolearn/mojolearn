# SPDX-License-Identifier: Apache-2.0
# tools/ops/build_lock_lib.sh -- THE BOX'S BUILD LOCK, sourced by the box jobs that compile (audit of lane cicd-eval,
# 2026-12-10): tools/ops/capi_release_build_job.sh, tools/ops/compile_round_job.sh. One build job at a time on the box
# (`mojo build` segfaulted beside other build jobs, WAITING_ON 0e).
#
# The lock is flock(2) on ${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock: the KERNEL drops it when the last process
# holding the descriptor exits, so a job that dies (killed, crashed, the box rebooted) never leaves a stale lock behind;
# the holder is always a live process. What can still stop every later job is a LIVE holder that never ends (a hung
# compile, an orphan that inherited the descriptor). So a waiter does not wait silently or forever: every minute it
# logs who holds the lock (the holder file this library writes, and `fuser` of the lock file), and after
# BUILD_LOCK_WAIT seconds (default 21600, six hours: longer than the longest measured build job, the single library's
# 5,503 s plus the seven-library release build) it gives up with exit 75 and the holder named, instead of deadlocking.
# The jobs close the descriptor in the children they start in the background (`N>&-`), so an orphan does not hold it.
#
#   . tools/ops/build_lock_lib.sh
#   build_lock_take 7 || { echo "no build lock"; exit 75; }    # fd 7 now holds the lock
#   ...
#   build_lock_release 7
#
# THE ORDER OF THE LOCK AND THE MEMORY LEDGER (lane w8-boxlock, 2026-12-12; box cpc1 06:49-08:27 UTC, 32 cores idle for
# 1 h 40 min): a job's units wrote their memory reservations into the ledger and THEN waited in `flock` for this lock,
# while the lock's holder waited for memory those reservations held; neither moved. The one rule, for every job: a unit
# never holds a ledger reservation while it waits for this lock, and the lock is never held while a unit waits for
# memory. A job that schedules units through tools/ops/box_mem_sched.sh marks the units that compile (the fourth field
# of their QUEUE line, `lock`) and never takes this lock itself: the scheduler admits such a unit only when its memory
# fits AND `build_lock_try` gets the lock at once, under the ledger's own lock, so the reservation is written only at
# the moment the lock is granted; a unit that cannot have both writes neither and waits. build_lock_take (a blocking,
# bounded wait) is only for a job that holds no ledger reservation while it waits (tools/ops/compile_round_job.sh).
BUILD_LOCK=${BUILD_LOCK:-${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock}

build_lock_holders() {  # the holder file's line and the processes that have the lock file open
    local who pids
    who=$(cat "$BUILD_LOCK.holder" 2> /dev/null || echo "no holder file")
    pids=$(fuser "$BUILD_LOCK" 2> /dev/null | tr -s ' ' || true)
    echo "holder: $who; open by pids:${pids:- none seen}"
}

build_lock_take() {  # build_lock_take <fd>: 0 with the lock held on <fd>; 75 after BUILD_LOCK_WAIT seconds
    local fd=$1 waited=0 max=${BUILD_LOCK_WAIT:-21600}
    mkdir -p "$(dirname "$BUILD_LOCK")" 2> /dev/null
    eval "exec $fd>> \"\$BUILD_LOCK\""
    while ! flock -w 60 "$fd"; do
        waited=$(( waited + 60 ))
        echo "[$(date -u +%H:%M:%S) build-lock] waited ${waited}s for $BUILD_LOCK: $(build_lock_holders)" >&2
        if [ "$waited" -ge "$max" ]; then
            echo "[$(date -u +%H:%M:%S) build-lock] GIVING UP after ${waited}s (BUILD_LOCK_WAIT=$max): $(build_lock_holders)" >&2
            eval "exec $fd>&-"
            return 75
        fi
    done
    build_lock_mark
}

build_lock_try() {  # build_lock_try <fd>: 0 with the lock held on <fd>, at once; 1 (fd closed) when another holds it
    local fd=$1
    mkdir -p "$(dirname "$BUILD_LOCK")" 2> /dev/null
    eval "exec $fd>> \"\$BUILD_LOCK\""
    if ! flock -n "$fd"; then eval "exec $fd>&-"; return 1; fi
    build_lock_mark
}

build_lock_mark() {  # the holder file every waiter names (build_lock_holders)
    echo "pid $$ ${BUILD_LOCK_WHO:-$0} since $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$BUILD_LOCK.holder"
    return 0
}

build_lock_release() {  # build_lock_release <fd>
    local fd=$1
    : > "$BUILD_LOCK.holder" 2> /dev/null
    flock -u "$fd" 2> /dev/null
    eval "exec $fd>&-"
}
