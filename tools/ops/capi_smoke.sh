#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_smoke.sh -- the plain C test of the core's C library (lane CAPI, 2026-12-05): compiles
# capi/tests/capi_smoke.c with the system C compiler against the library tools/ops/capi_build.sh built (no Python,
# no Mojo in the test) and runs it with an empty environment. It prints `capi_smoke: PASS`.
#
#   tools/ops/capi_smoke.sh [--target host|metal|sm_80|sm_89|gfx942] [--mode identical|fast]
#
# The same arguments as tools/ops/capi_build.sh pick the library (lane CAPI-DEVICES, ABI 7): host (default) is
# build/capi/libmojolearn_core, a GPU column build/capi/libmojolearn_core_<target>_<mode>. The test asks the library
# its column (mojolearn_core_column) and runs every case there: on a GPU column every member it makes runs on the GPU
# (MOJOLEARN_DEVICE_DEFAULT), so a GPU library needs a box with that GPU. It prints each case's fitted digest
# (`capi_smoke: digest <estimator> <hex>`) so the columns' digests of one source can be compared (the release's one
# verification compares them; nothing here compares across columns).
# Parallel: with CAPI_SMOKE_JOBS above 1 (the box) the function smoke runs beside the estimator smoke and the estimator
# smoke runs as its parts, that many processes at a time (THE PARTS SIDE BY SIDE below); unset, one process each.
set -euo pipefail
cd "$(dirname "$0")/../.."
target=host
mode=identical
while [ $# -gt 0 ]; do
    case "$1" in
        --target) target=${2:?--target needs host, metal, sm_80, sm_89 or gfx942}; shift 2 ;;
        --mode) mode=${2:?--mode needs identical or fast}; shift 2 ;;
        *) echo "capi_smoke: unknown argument '$1' (--target T --mode M)" >&2; exit 2 ;;
    esac
done
case "$(uname -s)" in Darwin) ext=dylib ;; *) ext=so ;; esac
if [ "$target" = host ]; then
    name=mojolearn_core
else
    name=mojolearn_core_${target}_$mode
fi
lib="$PWD/build/capi/lib$name.$ext"
[ -f "$lib" ] || { echo "capi_smoke: $lib is missing: run tools/ops/capi_build.sh --target $target --mode $mode first"; exit 1; }
cc -std=c11 -O1 -Wall -Wextra -I src/capi -o "build/capi/capi_smoke_$name" src/capi/tests/capi_smoke.c \
    -L build/capi -l"$name" -Wl,-rpath,"$PWD/build/capi" -lm
# an empty environment (no Python, no Mojo needed at run time); a GPU column keeps the box's driver library path
# (lane AUDIT-CAPIDEV: a CUDA / ROCm driver outside the loader cache is found only through it)
keep=""
if [ "$target" != host ] && [ -n "${LD_LIBRARY_PATH:-}" ]; then
    keep="LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
fi
# lane fnfix: the estimator smoke's failure (or crash) no longer stops the script before the function smoke is
# rebuilt: under `set -e` it did, and a later run of build/capi/function_smoke_<name> ran the binary of an EARLIER
# source (2026-12-06: function_smoke.c of 057ac40fde against an ABI 10 header and 23 generated cases, while the tree
# held ABI 11 and 633 cases). Both programs run; the script's status is the first failure's.
estimator_rc=0
# (rt-classical) CAPI_SMOKE_VERIFY_EACH=1 in the caller's environment is passed in: the verify part runs each lane
# alone first and names it before it runs (a crash of the parallel whole run then names its lane)
if [ -n "${CAPI_SMOKE_VERIFY_EACH:-}" ]; then
    keep="$keep CAPI_SMOKE_VERIFY_EACH=$CAPI_SMOKE_VERIFY_EACH"
fi
# lane thin2-core: both programs READ the one set of cases at startup (capi/tests/conformance.d: its index, then its
# parts; found from the repository root, this script's working directory; the generated conformance.h /
# function_conformance.h are gone). MOJOLEARN_CASES in the caller's environment names another index with its parts beside
# it, or one whole file (the sabotage copy: one expected text altered must fail the run), and is passed in.
if [ -n "${MOJOLEARN_CASES:-}" ]; then
    keep="$keep MOJOLEARN_CASES=$MOJOLEARN_CASES"
fi
# w7-audit: THE STRICT WORD (src/capi/tests/smoke_verify.h `verify_strict`) is passed in: the release run
# (tools/ops/capi_release_build_job.sh, through tools/ops/adapter_tests_job.sh) and the verify smoke export it, and
# `env -i` below dropped it, so the smoke's verify part was lenient (DIFFERS = record owed) even there
if [ -n "${MOJOLEARN_VERIFY_STRICT:-}" ]; then
    keep="$keep MOJOLEARN_VERIFY_STRICT=$MOJOLEARN_VERIFY_STRICT"
fi
# lane w9-test-tiers: THE VERIFY'S SCOPE (src/capi/tests/smoke_verify.h `verify_units`): the affected tier
# (tools/ops/cpu_box_checks_job.sh) names the rebuilt units (a comma list) or none; unset or all is every lane
if [ -n "${MOJOLEARN_VERIFY_UNITS:-}" ]; then
    keep="$keep MOJOLEARN_VERIFY_UNITS=$MOJOLEARN_VERIFY_UNITS"
fi
# 2026-12-15 (job 0008: SCVI.save refused "build/capi/conv_b_nnscvi_model/model.npz already exists"): the member cases
# write their files under {case_dir} (src/capi/tests/member_cases_run.h `mc_case_dir`), which was build/capi itself, so
# a file an earlier run wrote was found again. Each run now starts from its own empty directory; a MOJOLEARN_CASE_DIR
# the caller gives is used as given (never emptied here)
if [ -n "${MOJOLEARN_CASE_DIR:-}" ]; then
    case_dir=$MOJOLEARN_CASE_DIR
else
    case_dir="$PWD/build/capi/case_scratch_$name"
    rm -rf "$case_dir"
    mkdir -p "$case_dir"
fi
# lane w672 (run r6 4d2f5ce6fa: the estimator smoke died of SIGSEGV, rc 139, and the box keeps only a long log's first
# error block, marker lines and last 200 lines, all of them the function smoke's that runs after it, so the crash's
# place was lost): its output (stdout is line-buffered, capi_smoke.c main) is also kept in its own file, and on a
# failure its last lines are printed as CAPI_SMOKE_STOP marker lines, which every kept log holds
est_out="build/capi/capi_smoke_$name.out"
# ABI 9 (lane P3-W1): the function surface's C runner against the same library (capi/tests/function_smoke.c: the
# r2_score / roc_curve fixture, RESULT handles, the X records' cases of the case file); prints
# `function_smoke: PASS`. A binary of an earlier source is removed first, so a failed compile leaves nothing to run.
# (lane w679: compiled before either program runs, so the two can run side by side)
rm -f "build/capi/function_smoke_$name"
function_built=1
cc -std=c11 -O1 -Wall -Wextra -I src/capi -I src/capi/tests -o "build/capi/function_smoke_$name" src/capi/tests/function_smoke.c \
    -L build/capi -l"$name" -Wl,-rpath,"$PWD/build/capi" -lm || function_built=0
function_rc=0
fn_out="build/capi/function_smoke_$name.out"
# THE PARTS SIDE BY SIDE (lane w679; round 6's adapters step: 1,256 s at 1.6 busy cores of 32, both programs one after
# the other and the estimator smoke one process). CAPI_SMOKE_JOBS=N above 1 (tools/ops/adapter_tests_job.sh passes the
# cores it was dealt): the function smoke runs beside the estimator smoke, and the estimator smoke runs as its PARTS
# (`capi_smoke --parts`: every block of the whole run, their union the whole run's, capi_smoke.c main), N processes at a
# time, each with a case directory and a TMPDIR of its own (two parts never meet in a file). As each part ends a part
# that failed prints its last 30 lines at once as CAPI_SMOKE_STOP lines (tools/ops/cpu_box_checks_job.sh puts them in
# the job's own log as they appear); at the end every part's whole output follows in the parts' order, so the log holds
# what the one process printed (the CONFORMANCE line, the member and verify counts the summary and the evidence table
# read). The status is a crashed part's (128 + its signal), else the first failed part's, else the function smoke's.
# CAPI_SMOKE_JOBS unset or 1: the one process of before (the laptop's one-core rule).
jobs=${CAPI_SMOKE_JOBS:-1}
[[ "$jobs" =~ ^[0-9]+$ ]] && [ "$jobs" -ge 1 ] || jobs=1
# (audit w679a) A GPU COLUMN RUNS ONE PROCESS: every part of a GPU library opens the one device, and no part's device
# memory is measured or reserved (tools/ops/adapter_tests_job.sh says the same); only the host column's parts run side by
# side
if [ "$target" != host ] && [ "$jobs" -gt 1 ]; then
    echo "capi_smoke: target $target: the one process (parts side by side only on the host column: one device, its memory unreserved)" >&2
    jobs=1
fi
# EACH UNIT'S VERIFY LANES IN A PROCESS OF THEIR OWN (audit w984a, 2026-12-28). MOJOLEARN_VERIFY_EACH=<comma list of
# units> (the release tier's stale units, tools/ops/cpu_box_checks_job.sh; host column only): beside the program's parts,
# one process a unit of the part `verify_units` (src/capi/tests/smoke_verify.h smoke_verify_units), under the caller's
# strict word. The process opens the libraries that unit's lanes open and no other's, and glibc's LD_DEBUG=files names
# them: the log's line `capi_smoke: verify unit <unit> opened <libraries>` is what the evidence table carries the unit's
# row by (tools/ops/verdict_table.py CARRIED BY WHAT IT OPENED); without a trace there is no line, and the row goes by its
# key. Each unit's lanes and times follow as the whole run's lines (tools/ops/verify_times.py --lane-lines)
each=${MOJOLEARN_VERIFY_EACH:-}
if [ -n "$each" ] && [ "$target" != host ]; then
    echo "capi_smoke: MOJOLEARN_VERIFY_EACH is the host column's (target $target: tools/ops/core_verify_column.sh runs a unit a process)" >&2
    exit 2
fi
parts=""
if [ "$jobs" -gt 1 ] || [ -n "$each" ]; then
    parts=$(env -i PATH=/usr/bin:/bin "build/capi/capi_smoke_$name" --parts 2> /dev/null | tr '\n' ' ') || parts=""
    [ -n "${parts// /}" ] || echo "capi_smoke: the program listed no parts (capi_smoke --parts): the one process runs" >&2
    if [ -n "${parts// /}" ] && [ -n "$each" ]; then
        for u in ${each//,/ }; do parts="$parts verify_units.$u"; done
        # shellcheck source=opened_lib.sh
        . tools/ops/opened_lib.sh   # (the working directory is the repository root: the cd above)
        export -f opened_libraries
    elif [ -n "$each" ]; then
        echo "capi_smoke: MOJOLEARN_VERIFY_EACH=$each: no part list, so no unit could run" >&2
        exit 2
    fi
fi
if [ -n "${parts// /}" ]; then
    pdir="$PWD/build/capi/capi_smoke_parts_$name"
    rm -rf "$pdir"
    mkdir -p "$pdir"
    fn_pid=""
    if [ "$function_built" = 1 ]; then
        mkdir -p "$case_dir/function"
        env -i PATH=/usr/bin:/bin FUNCTION_SMOKE_TRACE=1 $keep MOJOLEARN_CASE_DIR="$case_dir/function" \
            "build/capi/function_smoke_$name" > "$fn_out" 2>&1 &
        fn_pid=$!
    fi
    CAPI_SMOKE_PART_BIN="$PWD/build/capi/capi_smoke_$name" CAPI_SMOKE_PART_DIR=$pdir CAPI_SMOKE_PART_KEEP=$keep \
        CAPI_SMOKE_PART_CASES=$case_dir
    export CAPI_SMOKE_PART_BIN CAPI_SMOKE_PART_DIR CAPI_SMOKE_PART_KEEP CAPI_SMOKE_PART_CASES
    capi_smoke_part() {  # <part>: one part in its own process; its status and, when it failed, its stop lines
        local p=$1 d="$CAPI_SMOKE_PART_DIR/$1" rc=0 name=$1 u="" opened="" more=()
        case "$p" in
            verify_units.*)   # (EACH UNIT'S VERIFY LANES above; after the caller's words, so this unit is the scope)
                name=verify_units; u=${p#verify_units.}
                more=(MOJOLEARN_VERIFY_UNITS="$u" CAPI_SMOKE_VERIFY_OUT="$d.json")
                [ "$(uname -s)" != Linux ] || more+=(LD_DEBUG=files LD_DEBUG_OUTPUT="$d.trace") ;;
        esac
        mkdir -p "$CAPI_SMOKE_PART_CASES/part_$p" "$d.tmp"
        # shellcheck disable=SC2086
        env -i PATH=/usr/bin:/bin CAPI_SMOKE_TRACE=1 $CAPI_SMOKE_PART_KEEP MOJOLEARN_CASE_DIR="$CAPI_SMOKE_PART_CASES/part_$p" \
            TMPDIR="$d.tmp" ${more[@]+"${more[@]}"} "$CAPI_SMOKE_PART_BIN" "$name" > "$d.out" 2>&1 || rc=$?
        if [ -n "$u" ]; then
            opened=$(opened_libraries "$d.trace" "${CAPI_SMOKE_PART_BIN##*/}")
            rm -f "$d.trace".*
            [ -z "$opened" ] || echo "capi_smoke: verify unit $u opened $opened" >> "$d.out"
        fi
        echo "$rc" > "$d.rc"
        if [ "$rc" -ne 0 ]; then
            { echo "CAPI_SMOKE_STOP: part $p exited $rc: its last 30 lines before it stopped (all of them: $d.out)"
              tail -n 30 "$d.out" | sed "s/^/CAPI_SMOKE_STOP: [$p] /"; } > "$d.stop"
            cat "$d.stop" >&2
        fi
        return 0
    }
    export -f capi_smoke_part
    # shellcheck disable=SC2086
    printf '%s\n' $parts | xargs -P "$jobs" -I '{}' bash -c 'capi_smoke_part "$1"' _ '{}' \
        || echo "capi_smoke: the parts' runner ended rc $? (a part without its .rc counts as failed, rc 2)" >&2
    [ -z "$fn_pid" ] || wait "$fn_pid" || function_rc=$?
    : > "$est_out"
    crash=0; first=0; stopped=""
    for p in $parts; do
        rc=$(cat "$pdir/$p.rc" 2> /dev/null || echo 2)
        echo "capi_smoke: part $p exited $rc" >> "$est_out"
        cat "$pdir/$p.out" >> "$est_out" 2> /dev/null
        [ "$rc" = 0 ] && continue
        stopped="$stopped $p"
        [ "$first" != 0 ] || first=$rc
        [ "$crash" != 0 ] || [ "$rc" -le 128 ] || crash=$rc
    done
    if [ -n "$each" ]; then   # (one reading of every unit's answer; a record, never the verdict)
        python3 tools/ops/verify_times.py --lane-lines "$pdir"/verify_units.*.json >> "$est_out" 2>&1 \
            || echo "capi_smoke: the units' lane times were not read (tools/ops/verify_times.py --lane-lines)" >> "$est_out"
    fi
    cat "$est_out"
    estimator_rc=$first; [ "$crash" = 0 ] || estimator_rc=$crash
    [ "$estimator_rc" = 0 ] && echo "capi_smoke: PASS (every part of the whole run, $jobs at a time)"
    [ "$function_built" = 1 ] && cat "$fn_out"
    [ "$function_built" = 1 ] || function_rc=1
    if [ "$estimator_rc" -ne 0 ]; then
        echo "capi_smoke: the estimator smoke's parts that failed:$stopped (exit $estimator_rc; function_smoke exited $function_rc)" >&2
        echo "CAPI_SMOKE_STOP: the parts that stopped:$stopped (each one's last lines above, all of them in $pdir)" >&2
        exit "$estimator_rc"
    fi
    exit "$function_rc"
fi
keep="$keep MOJOLEARN_CASE_DIR=$case_dir"
# CAPI_SMOKE_TRACE=1: each member case named before it runs (capi/tests/member_cases_run.h `mc_trace`)
env -i PATH=/usr/bin:/bin CAPI_SMOKE_TRACE=1 $keep "build/capi/capi_smoke_$name" 2>&1 | tee "$est_out" \
    || estimator_rc=${PIPESTATUS[0]}
[ "$function_built" = 1 ] || { echo "capi_smoke: function_smoke did not compile" >&2; function_rc=1; }
# (rt-classical) FUNCTION_SMOKE_TRACE=1: each generated case's index and function printed (line-buffered) before it
# runs, so a crash names its case (cfcc7709c5's segfault left only the last FAIL line, case 511 of 810, to go on)
[ "$function_built" = 0 ] || env -i PATH=/usr/bin:/bin FUNCTION_SMOKE_TRACE=1 $keep "build/capi/function_smoke_$name" \
    || function_rc=$?
if [ "$estimator_rc" -ne 0 ]; then
    echo "capi_smoke: the estimator smoke exited $estimator_rc (function_smoke exited $function_rc)" >&2
    echo "CAPI_SMOKE_STOP: the estimator smoke's last 30 lines before it stopped (all of them: $est_out)" >&2
    tail -n 30 "$est_out" | sed 's/^/CAPI_SMOKE_STOP: /' >&2 || true
    exit "$estimator_rc"
fi
exit "$function_rc"
