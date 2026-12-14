#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tests/xlang_identity/box_job.sh -- THE CROSS-LANGUAGE IDENTITY RUN ON A RENTED GPU BOX (lane xlang-identity). Ad hoc:
# no release step, gate or CI runs it. It builds the box's GPU column of the core C library in `identical` mode (and,
# by default, the CPU column beside it), each at ONE compiler thread (MOJOLEARN_COMPILE_JOBS=1: AGENTS.md "One compiler
# thread per unit"; the wrong-constants compiler fault, ~/mojolearn-evidence/CAPI_LIBRARY_WRONG_CONSTANTS_2026-12-06.md),
# then `tools/ops/xlang_identity.py run` for the languages installed there (at least c and python; a missing
# toolchain is a recorded skip). The run directories land under $MOJOLEARN_RESULTS_DIR/xlang/, which
# tools/box_persist_run.sh uploads (rows.jsonl, box.json and the logs; the raw outputs and binaries are not sent).
#
#   tools/nvidia_central.sh submit <lane> --cap 90 --results box-out/xlang-<sha12> \
#       --env XLANG_DEVICE=sm_89 tests/xlang_identity/box_job.sh
#   (AMD: tools/do_amd_steward.sh run ... with XLANG_DEVICE=gfx942)
#
# Then, on the Mac: fetch the results (tools/box_persist.py fetch --tag <tag>), copy each xlang/<host>-<device>/ run
# directory beside the local ones, and `python3 tools/ops/xlang_identity.py compare <dirs...>` (it overwrites the one
# record, verification/records/cross_language_identity/latest; never a dated directory).
#
# Environment: XLANG_DEVICE (sm_80 | sm_89 | gfx942; default: read from nvidia-smi / rocminfo), XLANG_LANGS (the
# driver's --langs; default every language; c and python are always required), XLANG_WITH_CPU (1, the default: also the
# CPU column, whose failed build fails the job; 0: the GPU column only), XLANG_PY (the Python that runs the driver and
# the Python runner; default the repository's pixi environment's python, else python3). MOJOLEARN_LIB_DIR is set to
# the build/capi/ this job writes.
#
# PARALLEL PLAN: the units are the column libraries (one compile each, serial by nature at one compiler thread) and,
# inside each run, the languages (the driver runs them side by side, workers = min(cores, languages); the Mojo runner's
# compile is the longest unit). The GPU and CPU columns build and run side by side. The job is small (minutes of
# compile, seconds of fits): it cannot fill a large box and does not try; it records busy cores of the allocation
# (logs/busy.log, sampled every 15 s) and prints the peak, as the rented-CPU rule asks of every report.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
RES="${MOJOLEARN_RESULTS_DIR:?MOJOLEARN_RESULTS_DIR is not set (tools/box_persist_run.sh sets it)}"
# the libraries this job builds, and no other: capi_build.sh writes build/capi/; a MOJOLEARN_LIB_DIR left in the box's
# environment would point every adapter at another directory's (older, or CPU) library
export MOJOLEARN_LIB_DIR="$REPO/build/capi"
mkdir -p "$RES/xlang" "$RES/logs"

device="${XLANG_DEVICE:-}"
if [ -z "$device" ] && command -v nvidia-smi > /dev/null 2>&1; then
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -n 1 | tr -d ' .')
    [ -n "$cap" ] && device="sm_$cap"
fi
if [ -z "$device" ] && command -v rocminfo > /dev/null 2>&1; then
    device=$(rocminfo 2> /dev/null | grep -o -m 1 'gfx[0-9a-f]*')
fi
case "$device" in
    sm_80|sm_89|gfx942) ;;
    *) echo "XLANG FAIL device '$device' is not sm_80, sm_89 or gfx942 (set XLANG_DEVICE)"; exit 4 ;;
esac

cores=$(nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)
( while :; do echo "$(date +%s) $(cut -d' ' -f1 /proc/loadavg 2> /dev/null)" >> "$RES/logs/busy.log"; sleep 15; done ) &
sampler=$!
trap 'kill $sampler 2> /dev/null' EXIT

echo "XLANG device=$device cores=$cores commit=$(git rev-parse --short=10 HEAD)"
export MOJOLEARN_COMPILE_JOBS=1
MOJOLEARN_COMPILE_JOBS=1 bash tools/ops/capi_build.sh --target "$device" --mode identical > "$RES/logs/capi_build_$device.log" 2>&1 &
gpu_build=$!
cpu_rc=0
if [ "${XLANG_WITH_CPU:-1}" = 1 ]; then
    MOJOLEARN_COMPILE_JOBS=1 bash tools/ops/capi_build.sh --target host --mode identical > "$RES/logs/capi_build_cpu.log" 2>&1
    cpu_rc=$?
fi
wait "$gpu_build"
gpu_rc=$?
echo "XLANG build gpu rc=$gpu_rc cpu rc=$cpu_rc"
# a column whose library did not build FAILS the job (never a silently absent column): its first error is printed
[ "$cpu_rc" -eq 0 ] || grep -m 5 -B 2 -A 8 'error' "$RES/logs/capi_build_cpu.log"
[ "$gpu_rc" -eq 0 ] || { grep -m 5 -B 2 -A 8 'error' "$RES/logs/capi_build_$device.log"; exit 1; }

# the driver's Python (and the Python runner's: the same interpreter): the repository's pixi environment, which has
# numpy (capi_build.sh's `pixi run` has made it by now), else python3
if [ -n "${XLANG_PY:-}" ]; then
    PY=$XLANG_PY
elif [ -x "$REPO/.pixi/envs/default/bin/python" ]; then
    PY=$REPO/.pixi/envs/default/bin/python
else
    PY=python3
fi
host=$(hostname)
# c and python must RUN here (a skip of either fails the job: the driver's --require); the others run when installed
langs_arg=(--require c,python)
[ -n "${XLANG_LANGS:-}" ] && langs_arg+=(--langs "$XLANG_LANGS")
"$PY" tools/ops/xlang_identity.py run --device "$device" "${langs_arg[@]}" --out "$RES/xlang/$host-$device" \
    > "$RES/logs/xlang_$device.log" 2>&1 &
gpu_run=$!
run_rc_cpu=0
if [ "${XLANG_WITH_CPU:-1}" = 1 ]; then
    if [ "$cpu_rc" -eq 0 ]; then
        "$PY" tools/ops/xlang_identity.py run --device cpu "${langs_arg[@]}" --out "$RES/xlang/$host-cpu" \
            > "$RES/logs/xlang_cpu.log" 2>&1
        run_rc_cpu=$?
    else
        run_rc_cpu=$cpu_rc
    fi
fi
wait "$gpu_run"
run_rc_gpu=$?
grep -h '^xlang_identity:' "$RES/logs/xlang_$device.log" "$RES/logs/xlang_cpu.log" 2> /dev/null
peak=$(sort -k2 -n -r "$RES/logs/busy.log" 2> /dev/null | head -n 1 | cut -d' ' -f2)
echo "XLANG busy cores (peak 1-minute load) ${peak:-?} of $cores"
echo "XLANG done gpu_run rc=$run_rc_gpu cpu_run rc=$run_rc_cpu (cpu build rc=$cpu_rc) results=$RES/xlang"
[ "$run_rc_gpu" -eq 0 ] && [ "$run_rc_cpu" -eq 0 ]
