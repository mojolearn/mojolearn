#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/core_verify_column.sh -- ONE DEVICE COLUMN OF THE CORE VERIFY (lane verify-in-core, 2026-12-08; Andrew:
# "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only
# code is not used"). The release's one verification is the core verify on each device: this runs it on one column's
# C library and writes its evidence. Nothing of the old Python package or its harness runs here.
#
#   tools/ops/core_verify_column.sh [--target host|metal|sm_80|sm_89|gfx942] [--mode identical|fast]
#                                   [--lib-dir DIR] [--slow MS] [--allow-owed] OUT
# --allow-owed: lanes with no recorded reference (exit 5, NO REFERENCE) do not fail the column: the CPU column's run
# that the references are then recorded from
#
# The library: DIR/lib<name>.<so|dylib> (default DIR build/capi, as tools/ops/capi_build.sh writes it), <name>
# mojolearn_core on the host column, mojolearn_core_<target>_<mode> on a GPU column (the capi_smoke.sh rule). The
# runner is the generated Python adapter over that library (python_capi/mojolearn_capi, from this tree; test tooling
# may drive the product through an adapter, AGENTS.md): it hands the core the request and writes what the core
# answers. Every lane, fixture, digest, comparison and verdict is the core's (core/core_verify.mojo,
# core/verify_documents.mojo).
#
# Writes under OUT:
#   core-verify.json    THE COLUMN: the core's evidence document (format mojolearn.core-verify-evidence.v1:
#                       provenance with the column, vendor and mode, one cell per lane with its outcome, digest,
#                       reference and wall time `ns`, the counts, the verdict, the exit code)
#   core-verify.log     the core's printed report (one line per lane that did not match, counts, time, verdict)
#   tamper.log          `verify --tamper-test`: the core's own check that a moved input word moves the digest
#   catalog.log/.json   tools/ops/core_verify_catalog.py: every catalog model the adapter ships (MNIST) run by the
#                       core's models.verify_catalog_entry against its recorded digest
#   slow.log            tools/ops/verify_fixture_cost.py --times core-verify.json --slow MS (default 2000): a lane over
#                       the budget is a failing check (shrink its fixture, never drop the lane)
#   SUMMARY.txt         one line per step with its exit code, then `column rc=<n>`
# The last line of stdout: CORECOLUMN <name> verify_rc=<n> tamper_rc=<n> slow_rc=<n>
#
# Recording: the CPU column's core-verify.json is what `tools/ops/gen_verify_table.py --record` takes (references
# from the CPU column first, AGENTS.md "The CPU column is required"); every GPU column's run is then checked by the
# core against those references (MATCHED, or DIFFERS: a bug to fix in code). Two columns' documents are compared cell
# by cell by the core's own `python -m mojolearn_capi verify --compare A B`.
#
# Parallel plan: the core verify runs its independent lanes across the host's cores itself (core/core_verify.mojo
# PARALLEL PLAN: worker count from the host); this script starts one process per step, serially, because the steps
# share one library load's device and the tamper and slow steps read the column run's output.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
target=host
mode=identical
libdir="$ROOT/build/capi"
slow=2000
allow_owed=0
out=""
while [ $# -gt 0 ]; do
    case "$1" in
        --target) target=${2:?--target needs host, metal, sm_80, sm_89 or gfx942}; shift 2 ;;
        --mode) mode=${2:?--mode needs identical or fast}; shift 2 ;;
        --lib-dir) libdir=${2:?--lib-dir needs a directory}; shift 2 ;;
        --slow) slow=${2:?--slow needs milliseconds}; shift 2 ;;
        --allow-owed) allow_owed=1; shift ;;
        -*) echo "core_verify_column: unknown argument '$1'" >&2; exit 2 ;;
        *) out=$1; shift ;;
    esac
done
[ -n "$out" ] || { echo "usage: core_verify_column.sh [--target T] [--mode M] [--lib-dir DIR] [--slow MS] OUT" >&2; exit 2; }
if [ "$target" = host ]; then
    name=mojolearn_core
else
    name=mojolearn_core_${target}_$mode
fi
case "$(uname -s)" in Darwin) ext=dylib ;; *) ext=so ;; esac
[ -f "$libdir/lib$name.$ext" ] || { echo "core_verify_column: $libdir/lib$name.$ext is missing (tools/ops/capi_build.sh --target $target --mode $mode)" >&2; exit 2; }
mkdir -p "$out"
out=$(cd "$out" && pwd)
PY=${PYTHON:-python3}
: > "$out/SUMMARY.txt"
run() {  # run <step> <log> <command...>: the command's output to <log>, its exit code on one SUMMARY line
    local step=$1 log=$2
    shift 2
    # (MOJOLEARN_RUNTIME_LIB_DIR, when the caller sets it, is inherited)
    ( cd "$out" && env PYTHONPATH="$ROOT/python_capi" MOJOLEARN_LIB_DIR="$libdir" MOJOLEARN_LIB_NAME="$name" "$@" ) \
        > "$out/$log" 2>&1
    local rc=$?
    echo "$step rc=$rc $log" >> "$out/SUMMARY.txt"
    return $rc
}
run verify core-verify.log "$PY" -m mojolearn_capi verify --json-out "$out/core-verify.json"
verify_rc=$?
run tamper tamper.log "$PY" -m mojolearn_capi verify --tamper-test
tamper_rc=$?
# round 2: the shipped catalog models (mojolearn_capi/models/*.onnx, MNIST) run by the core's verify_catalog_entry
run catalog catalog.log "$PY" "$ROOT/tools/ops/core_verify_catalog.py" --out "$out/catalog.json"
catalog_rc=$?
slow_rc=2
if [ -s "$out/core-verify.json" ]; then
    run slow slow.log "$PY" "$ROOT/tools/ops/verify_fixture_cost.py" --times "$out/core-verify.json" --slow "$slow"
    slow_rc=$?
    # the fixture flags (bit 1) are the static budget's, reported by the same tool; the column's check is bit 4
    slow_rc=$(( slow_rc & 4 ))
fi
rc=0
# the verify's exit codes (core/verify_documents.mojo): 0 VERIFIED, 1 MISMATCH, 2 usage, 3 refused (a fast library),
# 4 cannot run, 5 NO REFERENCE (lanes OWED). 5 passes only with --allow-owed: the CPU column's run before its record.
if [ "$verify_rc" -eq 5 ] && [ "$allow_owed" = 1 ]; then
    :
elif [ "$verify_rc" -ne 0 ]; then
    rc=1
fi
[ "$tamper_rc" -eq 0 ] || rc=1
[ "$catalog_rc" -eq 0 ] || rc=1
[ "$slow_rc" -eq 0 ] || rc=1
echo "column rc=$rc" >> "$out/SUMMARY.txt"
tail -n 3 "$out/core-verify.log"
echo "CORECOLUMN $name verify_rc=$verify_rc tamper_rc=$tamper_rc catalog_rc=$catalog_rc slow_rc=$slow_rc"
exit $rc
