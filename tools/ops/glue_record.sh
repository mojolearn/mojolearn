#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/glue_record.sh -- MAKE THE RECORD the adapter glue tests replay (lane w120-glue-tests, 2026-12-14;
# docs/ADAPTERS_GLUE_TESTS.md "THE RECORD"). The C runner (src/capi/tests/capi_smoke.c and function_smoke.c: the one
# real end-to-end replay of every conformance case at the C interface, unchanged) is built against the RECORDER
# (tools/ops/glue_build.sh record) instead of the real library and run; the recorder forwards every call to the real
# library and writes each call with its answer. Two records, one per index base: base 0 for the 0-based adapters
# (python, cpp, go, rust, lean, mojo), base 1 for the 1-based ones (julia, r, matlab: the recorder sets the base on
# every state the C runner makes and on every named function call, as those adapters do; the C runner's own
# expectations then fail where positions are compared, and that run's status is not read: its answers are the base-1
# library's answers, which is what the record needs).
#
#   GLUE_REAL_DIR=<dir of the real libmojolearn_core> bash tools/ops/glue_record.sh
#
#   env GLUE_REAL_DIR      the real library's directory (default <tree>/build/capi, where tools/ops/capi_build.sh
#                          writes the CPU column's)
#       GLUE_DIR          the build directory (default <tree>/build/glue); the records go to $GLUE_DIR/records/
#                          (capi_smoke.b0.rec, function_smoke.b0.rec, capi_smoke.b1.rec, function_smoke.b1.rec), the
#                          runs' output to $GLUE_DIR/logs/record-<program>.b<base>.log
#       GLUE_RUNTIME_DIR   the Mojo runtime's library directory (default AT_RUNTIME_LIB_DIR, else <tree>/.pixi/envs/default/lib)
#       CC                 the C compiler (default cc)
#
# A record is a BUILD PRODUCT of the C runner's run (never committed, never evidence): it is made again whenever a glue
# test is to run on a box whose record is missing or older than the library and the C runner it came from. The verify
# lanes are not run in the record (MOJOLEARN_VERIFY_UNITS=none: the core verify is no adapter's glue).
# Linux only for now: the recorder opens the real library by its path beside a library of the same name, which
# glibc keeps apart by file identity (macOS dyld is not relied on). Exit 0 when the base-0 runs recorded (each run's
# record ends with the C runner's last call), 2 when the recorder or a runner did not build, 1 when a base-0 run
# crashed.
# PARALLEL PLAN: the four runs (two programs x two bases) at once, one process each; the C runner inside is its own
# (its verify part, not run here, is the only part that splits across cores).
set -u
TREE=$(cd "$(dirname "$0")/../.." && pwd)
cd "$TREE" || exit 2
OUT=${GLUE_DIR:-$TREE/build/glue}
REAL_DIR=${GLUE_REAL_DIR:-$TREE/build/capi}
CC=${CC:-cc}
say() { echo "[glue-record] $*"; }
mkdir -p "$OUT/records" "$OUT/logs" "$OUT/runners"
OUT=$(cd "$OUT" && pwd)
case "$(uname -s)" in
    Darwin) EXT=dylib ;;
    *) EXT=so ;;
esac
REAL="$REAL_DIR/libmojolearn_core.$EXT"
[ -f "$REAL" ] || { say "no real library at $REAL (GLUE_REAL_DIR; tools/ops/capi_build.sh builds it)"; exit 2; }
REAL=$(cd "$(dirname "$REAL")" && pwd)/$(basename "$REAL")
# THE MOJO RUNTIME'S DIRECTORY (first recording on the box, 2026-12-14: "cannot open ... libKGENCompilerRTShared.so").
# The plain C smoke's runner is linked against the real library, so the loader resolves the runtime from the library's
# own directory or the tree's .pixi; here the recorder opens the real library by path from a tree that may have no
# .pixi, so the runtime's directory is named: GLUE_RUNTIME_DIR, else AT_RUNTIME_LIB_DIR (tools/ops/adapter_tests_job.sh),
# else this tree's .pixi. It goes into the recording runs' LD_LIBRARY_PATH and nowhere else.
RT_DIR=${GLUE_RUNTIME_DIR:-${AT_RUNTIME_LIB_DIR:-$TREE/.pixi/envs/default/lib}}
[ -d "$RT_DIR" ] && RT_DIR=$(cd "$RT_DIR" && pwd) || RT_DIR=
# (audit w120a) the records of an earlier run go first: a recorder or runner that does not build leaves NO record (a
# glue test then finds none and is red), never an older one it would replay as this source's
rm -f "$OUT"/records/*.rec
GLUE_DIR=$OUT bash tools/ops/glue_build.sh record || exit 2
for prog in capi_smoke function_smoke; do
    if ! "$CC" -std=c11 -O1 -Wall -I src/capi -I src/capi/tests -o "$OUT/runners/$prog" "src/capi/tests/$prog.c" \
        -L "$OUT/record" -lmojolearn_core -Wl,-rpath,"$OUT/record" -lm > "$OUT/logs/runner-$prog.log" 2>&1; then
        say "the C runner $prog did not build against the recorder (logs/runner-$prog.log):"
        grep -m 5 -B 2 -A 6 'error' "$OUT/logs/runner-$prog.log"
        exit 2
    fi
done
START=$(date +%s)
pids=(); names=()
sym=1
for base in 0 1; do
    # (audit w120a) THE CASE DIRECTORY of each base (a member case's "{case_dir}": the files and caches it writes): the
    # two bases' runs and the plain C smoke (tools/ops/capi_smoke.sh, run beside this by tools/ops/adapter_tests_job.sh)
    # wrote the same build/capi files at once. The text is relative to the tree and the same on every box, because it is
    # inside the recorded arguments: tools/ops/glue_tests.sh hands the glue tests the same text
    # (MOJOLEARN_GLUE_CASE_DIR) for their "{case_dir}"
    case_dir="build/glue-cases/b$base"
    mkdir -p "$case_dir"
    for prog in capi_smoke function_smoke; do
        rec="$OUT/records/$prog.b$base.rec"
        rm -f "$rec"
        (
            # the runner's rpath finds the recorder; LD_LIBRARY_PATH names only the Mojo runtime's directory (above)
            env -i PATH=/usr/bin:/bin ${RT_DIR:+LD_LIBRARY_PATH="$RT_DIR"} \
                MOJOLEARN_GLUE_REAL="$REAL" MOJOLEARN_GLUE_RECORD_OUT="$rec" \
                MOJOLEARN_GLUE_SYMBOL_BASE=$(( sym * 1000000000 )) MOJOLEARN_GLUE_INDEX_BASE=$base \
                MOJOLEARN_CASE_DIR="$case_dir" \
                MOJOLEARN_VERIFY_UNITS=none ${MOJOLEARN_CASES:+MOJOLEARN_CASES="$MOJOLEARN_CASES"} \
                "$OUT/runners/$prog"
            echo "rc $?"
        ) > "$OUT/logs/record-$prog.b$base.log" 2>&1 &
        pids+=($!); names+=("$prog.b$base")
        sym=$(( sym + 1 ))
    done
done
say "PARALLEL PLAN: ${#pids[@]} recording runs at once on $(getconf _NPROCESSORS_ONLN 2> /dev/null || echo '?') cores"
for p in "${pids[@]}"; do wait "$p"; done
RED=0
for n in "${names[@]}"; do
    rc=$(tail -n 1 "$OUT/logs/record-$n.log" | sed -n 's/^rc //p')
    # (audit w120a: `grep -c ... || echo 0` printed "0" twice for a record of no call, and the test below then failed
    # as no number, so an EMPTY base-0 record was reported recorded)
    lines=$(grep -c '^E	' "$OUT/records/$n.rec" 2> /dev/null)
    lines=${lines:-0}
    case "$n" in
        *.b0)
            # a base-0 run is the reference's own: a crash (128 + signal) leaves its record cut short
            if [ "${rc:-none}" -ge 128 ] 2> /dev/null || [ "$lines" -eq 0 ]; then
                RED=1; say "$n: rc ${rc:-none}, $lines calls recorded: the record is incomplete (logs/record-$n.log)"
            else
                say "$n: rc $rc, $lines calls recorded"
            fi ;;
        *) say "$n: $lines calls recorded (rc ${rc:-none}: a base-1 run's own expectations are not read)" ;;
    esac
done
say "wall $(( $(date +%s) - START ))s; records in $OUT/records"
exit "$RED"
