# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/mojo_smoke_lib.sh -- sourced, never run. THE MOJO ADAPTER SMOKE'S ONE COMPILE (lane cxa-checks, 2026-12-11).
#
# WHY. src/mojo_api/tests/mojo_api_smoke.mojo imports the core, so building it is one whole-core `mojo build`: about
# 90 minutes, one compiler thread (-j 1, AGENTS.md "Compiles"), about 56 GB. tools/ops/adapter_tests_job.sh compiled it
# as its `mojo` unit AFTER the build job that called it had released the box's build lock, and took that lock itself
# for the whole compile: every later build job on the box waited behind one busy core (2026-12-11: job 0077 waited
# over 25 minutes with 1 of 32 cores busy). A build job now compiles the smoke INSIDE its own locked build phase,
# beside its own compiles under one memory budget (tools/ops/capi_release_build_job.sh, tools/ops/compile_round_job.sh),
# and hands the binary to the adapters' tests (AT_MOJO_SMOKE_BIN), which only run it. One build job at a time on the
# box is kept: the smoke is a compile of the job that holds the lock, never of a second job.
#
#   mojo_smoke_build <out binary> [owner pid]
#                                   compile the smoke from the tree in the working directory with the host column's
#                                   flags (tools/ops/capi_build.sh --print-flags), one compiler thread; the CALLER
#                                   holds the build lock. Writes <out binary>.done ("rc=<n> secs=<s>") when it is over,
#                                   and its peak (GNU time) to <out binary>.time when /usr/bin/time exists. Foreground:
#                                   the build jobs start it in the background in a session of its own (setsid) that
#                                   keeps the lock's descriptor, so the lock passes to it when the job's builds end.
#                                   [owner pid]: the job that started it (audit lane cxb-checks, 2026-12-11). A job
#                                   cancelled by tools/box_persist_run.sh gets TERM, then KILL, on ITS process group
#                                   only; the compile's own session is outside that group, so it would go on for up to
#                                   MOJO_SMOKE_TIMEOUT holding the build lock and its memory for a result nobody reads.
#                                   A watcher in the session stops the whole session (pkill -s) once the owner is gone.
#   mojo_smoke_peak_kb [default]    the largest of the last three measured peaks (row `mojo-smoke` of
#                                   ${CPU_CHECKS_HOME:-/root/cpu-checks}/peaks.tsv), else the default (60 GiB)
#   mojo_smoke_record_peak <out binary>  append the measured peak to that peaks.tsv as a `mojo-smoke` row
MOJO_SMOKE_SRC=src/mojo_api/tests/mojo_api_smoke.mojo

mojo_smoke_build() {
    local out=$1 owner=${2:-} s rc flags watch="" sid
    s=$(date +%s)
    rm -f "$out" "$out.done"
    if [ -n "$owner" ]; then
        # this shell's session (the setsid one: every process of the compile, GNU timeout's own group included); the
        # watcher closes the lock's descriptors (7: capi_release_build_job.sh, 9: compile_round_job.sh) so neither it
        # nor its sleep holds the lock after the compile is over
        # (only when this shell LEADS its session, as setsid makes it: never a pkill of the job's own session)
        sid=$(ps -o sid= -p "$$" | tr -d ' ')
        if [[ "$sid" =~ ^[0-9]+$ ]] && [ "$sid" = "$$" ]; then
            ( while kill -0 "$owner" 2> /dev/null; do sleep 15; done
              echo "mojo_smoke_build: the job (pid $owner) that started this compile is gone: stopping session $sid"
              pkill -TERM -s "$sid" ) 7>&- 9>&- &
            watch=$!
        fi
    fi
    if flags=$(bash tools/ops/capi_build.sh --target host --mode identical --print-flags); then
        # $flags is the column's flag line, split into words on purpose (bash). A deadline (MOJO_SMOKE_TIMEOUT, default
        # 10800 s, the adapters' AT_MOJO_TIMEOUT) so a hung compile cannot hold the build lock until the waiters give up
        # shellcheck disable=SC2086
        if [ -x /usr/bin/time ]; then
            /usr/bin/time -v -o "$out.time" timeout -k 30 "${MOJO_SMOKE_TIMEOUT:-10800}" env MOJOLEARN_COMPILE_JOBS=1 \
                pixi run mojo build -j 1 $flags -I src -I . -o "$out" "$MOJO_SMOKE_SRC"
        else
            timeout -k 30 "${MOJO_SMOKE_TIMEOUT:-10800}" env MOJOLEARN_COMPILE_JOBS=1 \
                pixi run mojo build -j 1 $flags -I src -I . -o "$out" "$MOJO_SMOKE_SRC"
        fi
        rc=$?
    else
        echo "mojo_smoke_build: tools/ops/capi_build.sh --print-flags failed"
        rc=2
    fi
    [ -z "$watch" ] || kill "$watch" 2> /dev/null
    echo "rc=$rc secs=$(( $(date +%s) - s ))" > "$out.done"
    return "$rc"
}

mojo_smoke_verdict() {  # <out binary>: "green" or "red: <why>" from its .done (none: stopped or killed before it)
    local d
    d=$(cat "$1.done" 2> /dev/null)
    case "$d" in
        "rc=0 "*) echo "green ($d)" ;;
        "rc=124 "*|"rc=137 "*) echo "red: stopped at its ${MOJO_SMOKE_TIMEOUT:-10800}s deadline, MOJO_SMOKE_TIMEOUT ($d)" ;;
        rc=*) echo "red: did not compile ($d)" ;;
        *) echo "red: ended without a result (stopped or killed)" ;;
    esac
}

mojo_smoke_peak_kb() {
    local v def=${1:-62914560}
    v=$(awk -F'\t' '$1 == "mojo-smoke" && $2 ~ /^[0-9]+$/ {a = b; b = d; d = $2} END {m = a; if (b > m) m = b; if (d > m) m = d; if (m > 0) print m}' \
        "${CPU_CHECKS_HOME:-/root/cpu-checks}/peaks.tsv" 2> /dev/null)
    [[ "$v" =~ ^[0-9]+$ ]] && [ "$v" -gt 0 ] && echo "$v" || echo "$def"
}

mojo_smoke_record_peak() {
    local kb home=${CPU_CHECKS_HOME:-/root/cpu-checks}
    kb=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$1.time" 2> /dev/null)
    [[ "$kb" =~ ^[0-9]+$ ]] || return 0
    mkdir -p "$home" 2> /dev/null || return 0
    ( flock 9; printf 'mojo-smoke\t%s\n' "$kb" >> "$home/peaks.tsv" ) 9> "$home/peaks.lock"
}
