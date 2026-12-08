#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/core_verify_column.sh -- ONE DEVICE COLUMN OF THE CORE VERIFY (lane verify-in-core, 2026-12-08; Andrew:
# "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only
# code is not used"). The release's one verification is the core verify on each device: this runs it on one column's
# C library and writes its evidence. Nothing of the old Python package or its harness runs here.
#
#   tools/ops/core_verify_column.sh [--target host|metal|sm_80|sm_89|gfx942] [--mode identical|fast]
#                                   [--lib-dir DIR] [--slow MS] [--allow-owed]
#                                   [--poison-lib-dir DIR [--poison-expect pass|fail]] OUT
# --allow-owed: lanes with no recorded reference (exit 5, NO REFERENCE) do not fail the column: the CPU column's run
# that the references are then recorded from
# --poison-lib-dir DIR: THE MAMBA POISON CHECK (tools/mamba_poison_gate.sh, deleted in round 2 by f751762bc6, moved
# here; lane verify-in-core round 3, sub-lane S3). DIR holds the same column's and mode's library built with every
# Mamba scratch buffer filled with the canonical quiet NaN and a NaN guard band past each one:
#     tools/ops/capi_build.sh --target T --mode M --define MOJOLEARN_MAMBA_POISON=1 --out-dir DIR
# (mamba/impl/modeling/modeling_mamba.mojo THE GUARD BAND). Every Mamba lane of this column's run (each cell of
# core-verify.json whose lane names Mamba: the blocks, states, decode sessions, backward lanes and the G15 fixture and
# refusal lanes of core/schema/verify_lanes.d/G15.json) is run on that library and must give the clean library's digest
# (the core's own `verify --compare`): a kernel that reads a device element nobody wrote turns its digest into a NaN
# digest or trips the NaN-in-state refusal. The step refuses a poison library byte-equal to the clean one (the define
# did not reach the build), as the old gate did.
# --poison-expect fail: the old gate's sabotage arms, a poison library also built with -D MOJOLEARN_MAMBA_2712_UNBOUNDED=1
# (the X_d read past T restored) or -D MOJOLEARN_MAMBA_POISON_OVERREAD=1 (a planted read past a buffer's end): the step
# passes only when a Mamba lane DIFFERS or is refused. (-D MOJOLEARN_MAMBA_POISON_OVERREAD=1 with
# -D MOJOLEARN_MAMBA_POISON_NOBAND=1 is the control: --poison-expect pass, the band is what catches the read.)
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
#   poison.json/.log    (--poison-lib-dir) the Mamba lanes' evidence on the poison library
#   poison-compare.log  (--poison-lib-dir) `verify --compare poison.json core-verify.json`: AGREE or DIFFER per lane
#   SUMMARY.txt         one line per step with its exit code, then `column rc=<n>`
# The last line of stdout: CORECOLUMN <name> verify_rc=<n> tamper_rc=<n> catalog_rc=<n> slow_rc=<n> poison_rc=<n|->
# (poison_rc - : no --poison-lib-dir given)
#
# Recording: the CPU column's core-verify.json is what `tools/ops/gen_verify_table.py --record` takes (references
# from the CPU column first, AGENTS.md "The CPU column is required"); every GPU column's run is then checked by the
# core against those references (MATCHED, or DIFFERS: a bug to fix in code). Two columns' documents are compared cell
# by cell by the core's own `python -m mojolearn_capi verify --compare A B`.
#
# Parallel plan: the core verify runs its independent lanes across the host's cores itself (core/core_verify.mojo
# PARALLEL PLAN: worker count from the host); this script starts one process per step, serially, because the steps
# share one library load's device and the tamper and slow steps read the column run's output. The poison step is two
# more processes after the column run (it reads that run's lanes and digests), its lanes spread over the cores by the
# core verify as above.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
target=host
mode=identical
libdir="$ROOT/build/capi"
slow=2000
allow_owed=0
poison_dir=""
poison_expect=pass
out=""
while [ $# -gt 0 ]; do
    case "$1" in
        --target) target=${2:?--target needs host, metal, sm_80, sm_89 or gfx942}; shift 2 ;;
        --mode) mode=${2:?--mode needs identical or fast}; shift 2 ;;
        --lib-dir) libdir=${2:?--lib-dir needs a directory}; shift 2 ;;
        --slow) slow=${2:?--slow needs milliseconds}; shift 2 ;;
        --allow-owed) allow_owed=1; shift ;;
        --poison-lib-dir) poison_dir=${2:?--poison-lib-dir needs a directory}; shift 2 ;;
        --poison-expect)
            poison_expect=${2:?--poison-expect needs pass or fail}; shift 2
            case "$poison_expect" in pass|fail) ;; *) echo "core_verify_column: --poison-expect is pass or fail, got '$poison_expect'" >&2; exit 2 ;; esac ;;
        -*) echo "core_verify_column: unknown argument '$1'" >&2; exit 2 ;;
        *) out=$1; shift ;;
    esac
done
[ -n "$out" ] || { echo "usage: core_verify_column.sh [--target T] [--mode M] [--lib-dir DIR] [--slow MS] [--allow-owed] [--poison-lib-dir DIR [--poison-expect pass|fail]] OUT" >&2; exit 2; }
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
# THE MAMBA POISON CHECK (--poison-lib-dir; header): the Mamba lanes of this run on the poison library, then the core's
# own comparison of their digests with this run's. A setup refusal (no library, a byte-equal library, no Mamba lane,
# a usage error) is rc 2: never a pass, and never a caught over-read under --poison-expect fail.
poison_rc=-
note() { echo "poison-check rc=$poison_rc $1" >> "$out/SUMMARY.txt"; }
if [ -n "$poison_dir" ]; then
    if [ ! -f "$poison_dir/lib$name.$ext" ]; then
        poison_rc=2; note "$poison_dir/lib$name.$ext is missing (tools/ops/capi_build.sh --target $target --mode $mode --define MOJOLEARN_MAMBA_POISON=1 --out-dir $poison_dir)"
    elif cmp -s "$poison_dir/lib$name.$ext" "$libdir/lib$name.$ext"; then
        poison_rc=2; note "the poison library is byte-equal to the clean one: -D MOJOLEARN_MAMBA_POISON=1 did not reach the build"
    elif [ ! -s "$out/core-verify.json" ]; then
        poison_rc=2; note "the column run wrote no core-verify.json: no clean digests to hold the poison run to"
    else
        # every lane of the clean run whose name names Mamba, once, comma-joined (the core verify's --lanes form)
        poison_lanes=$(grep -oE '"lane"[[:space:]]*:[[:space:]]*"[^"]*[Mm]amba[^"]*"' "$out/core-verify.json" \
                       | sed -E 's/^.*"([^"]*)"$/\1/' | sort -u | paste -sd, -)
        if [ -z "$poison_lanes" ]; then
            poison_rc=2; note "core-verify.json holds no Mamba lane"
        else
            run poison poison.log env MOJOLEARN_LIB_DIR="$poison_dir" "$PY" -m mojolearn_capi verify \
                --lanes "$poison_lanes" --json-out "$out/poison.json"
            prc=$?
            crc=2
            if [ -s "$out/poison.json" ]; then
                run poison-compare poison-compare.log "$PY" -m mojolearn_capi verify --compare "$out/poison.json" \
                    "$out/core-verify.json"
                crc=$?
            fi
            # the poison run's own verdict, as the column's: 0, or 5 (OWED) with --allow-owed
            if [ "$prc" -eq 0 ] || { [ "$prc" -eq 5 ] && [ "$allow_owed" = 1 ]; }; then run_ok=1; else run_ok=0; fi
            if [ "$poison_expect" = pass ]; then
                if [ "$run_ok" = 1 ] && [ "$crc" -eq 0 ]; then poison_rc=0; else poison_rc=1; fi
                note "expect pass: $(echo "$poison_lanes" | tr ',' '\n' | wc -l | tr -d ' ') Mamba lanes, poison run exit $prc, compare exit $crc"
            else
                # caught: a lane DIFFERS from its reference (1) or is refused (4: the NaN-in-state refusal), or its
                # digest differs from the clean run's (compare 1); a usage error or a missing document is not
                if [ "$prc" -eq 1 ] || [ "$prc" -eq 4 ] || [ "$crc" -eq 1 ]; then poison_rc=0; else poison_rc=1; fi
                note "expect fail (a sabotage arm): poison run exit $prc, compare exit $crc"
            fi
        fi
    fi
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
[ "$poison_rc" = - ] || [ "$poison_rc" -eq 0 ] || rc=1
echo "column rc=$rc" >> "$out/SUMMARY.txt"
tail -n 3 "$out/core-verify.log"
echo "CORECOLUMN $name verify_rc=$verify_rc tamper_rc=$tamper_rc catalog_rc=$catalog_rc slow_rc=$slow_rc poison_rc=$poison_rc"
exit $rc
