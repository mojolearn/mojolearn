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
# One small test program, serial by nature (its cases share one library load).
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
# lane thin2-core: both programs READ the one case file at startup (capi/tests/conformance.cases, found from the
# repository root, this script's working directory; the generated conformance.h / function_conformance.h are gone).
# MOJOLEARN_CASES in the caller's environment names another copy (the sabotage copy: one expected text altered must
# fail the run) and is passed in.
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
keep="$keep MOJOLEARN_CASE_DIR=$case_dir"
# lane w672 (run r6 4d2f5ce6fa: the estimator smoke died of SIGSEGV, rc 139, and the box keeps only a long log's first
# error block, marker lines and last 200 lines, all of them the function smoke's that runs after it, so the crash's
# place was lost): its output (stdout is line-buffered, capi_smoke.c main) is also kept in its own file, and on a
# failure its last lines are printed at the end as CAPI_SMOKE_STOP marker lines, which every kept log holds
est_out="build/capi/capi_smoke_$name.out"
# CAPI_SMOKE_TRACE=1: each member case named before it runs (capi/tests/member_cases_run.h `mc_trace`)
env -i PATH=/usr/bin:/bin CAPI_SMOKE_TRACE=1 $keep "build/capi/capi_smoke_$name" 2>&1 | tee "$est_out" \
    || estimator_rc=${PIPESTATUS[0]}
# ABI 9 (lane P3-W1): the function surface's C runner against the same library (capi/tests/function_smoke.c: the
# r2_score / roc_curve fixture, RESULT handles, the X records' cases of the case file); prints
# `function_smoke: PASS`. A binary of an earlier source is removed first, so a failed compile leaves nothing to run.
rm -f "build/capi/function_smoke_$name"
cc -std=c11 -O1 -Wall -Wextra -I src/capi -I src/capi/tests -o "build/capi/function_smoke_$name" src/capi/tests/function_smoke.c \
    -L build/capi -l"$name" -Wl,-rpath,"$PWD/build/capi" -lm
function_rc=0
# (rt-classical) FUNCTION_SMOKE_TRACE=1: each generated case's index and function printed (line-buffered) before it
# runs, so a crash names its case (cfcc7709c5's segfault left only the last FAIL line, case 511 of 810, to go on)
env -i PATH=/usr/bin:/bin FUNCTION_SMOKE_TRACE=1 $keep "build/capi/function_smoke_$name" || function_rc=$?
if [ "$estimator_rc" -ne 0 ]; then
    echo "capi_smoke: the estimator smoke exited $estimator_rc (function_smoke exited $function_rc)" >&2
    echo "CAPI_SMOKE_STOP: the estimator smoke's last 30 lines before it stopped (all of them: $est_out)" >&2
    tail -n 30 "$est_out" | sed 's/^/CAPI_SMOKE_STOP: /' >&2 || true
    exit "$estimator_rc"
fi
exit "$function_rc"
