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
#   mojo_smoke_build <out binary>   compile the smoke from the tree in the working directory with the host column's
#                                   flags (tools/ops/capi_build.sh --print-flags), one compiler thread; the CALLER
#                                   holds the build lock. Writes <out binary>.done ("rc=<n> secs=<s>") when it is over,
#                                   and its peak (GNU time) to <out binary>.time when /usr/bin/time exists. Foreground:
#                                   callers start it in the background with the lock's descriptors closed.
#   mojo_smoke_peak_kb [default]    the largest of the last three measured peaks (row `mojo-smoke` of
#                                   ${CPU_CHECKS_HOME:-/root/cpu-checks}/peaks.tsv), else the default (60 GiB)
#   mojo_smoke_record_peak <out binary>  append the measured peak to that peaks.tsv as a `mojo-smoke` row
MOJO_SMOKE_SRC=src/mojo_api/tests/mojo_api_smoke.mojo

mojo_smoke_build() {
    local out=$1 s rc flags
    s=$(date +%s)
    rm -f "$out" "$out.done"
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
    echo "rc=$rc secs=$(( $(date +%s) - s ))" > "$out.done"
    return "$rc"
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
