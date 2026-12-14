#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/glue_build.sh -- BUILD THE GLUE LIBRARIES (lane w120-glue-tests, 2026-12-14; docs/ADAPTERS_GLUE_TESTS.md):
# the RECORDER and the STAND-IN, each a plain C shared library named libmojolearn_core in a directory of its own, from
# src/capi/tests/glue/glue_runtime.c and the wrappers tools/ops/gen_glue_lib.py writes from the header (into the build
# directory, never checked in). No Mojo toolchain; about two seconds with cc.
#
#   bash tools/ops/glue_build.sh [record|standin|both]     (default both)
#
#   env GLUE_DIR   the build directory (default <tree>/build/glue): record/ and standin/ hold the libraries, src/ the
#                  generated wrappers, logs/build.log the compiler's output
#       CC         the C compiler (default cc)
#
# The stand-in directory also holds empty stand-ins for the Mojo runtime's two libraries, which the adapters' loaders
# open before the core (as tools/ops/adapter_forms.sh does for the stub): the stand-in needs neither.
# Exit 0 when the asked libraries built, 2 otherwise (the first error quoted).
# PARALLEL PLAN: the two libraries compile side by side (two cc processes); each is one translation unit pair, serial
# by nature (seconds).
set -u
TREE=$(cd "$(dirname "$0")/../.." && pwd)
cd "$TREE" || exit 2
WHAT=${1:-both}
OUT=${GLUE_DIR:-$TREE/build/glue}
CC=${CC:-cc}
mkdir -p "$OUT/src" "$OUT/logs" "$OUT/record" "$OUT/standin"
OUT=$(cd "$OUT" && pwd)
say() { echo "[glue-build] $*"; }
case "$(uname -s)" in
    Darwin) EXT=dylib; SHARED=(-dynamiclib -install_name "@rpath/libmojolearn_core.dylib"); LIBS=(-lpthread -lm) ;;
    *) EXT=so; SHARED=(-shared -Wl,-soname,libmojolearn_core.so); LIBS=(-ldl -lpthread -lm) ;;
esac
command -v python3 > /dev/null || { say "python3 is needed to generate the wrappers from the header"; exit 2; }
if ! python3 tools/ops/gen_glue_lib.py --out "$OUT/src/glue_wrappers_generated.c" > "$OUT/logs/build.log" 2>&1; then
    say "the wrappers did not generate (logs/build.log):"
    grep -m 5 -A 6 -i 'error\|differ\|gen_glue_lib' "$OUT/logs/build.log"
    exit 2
fi
build_one() {  # <record|standin>
    local kind=$1 def=()
    [ "$kind" = record ] && def=(-DGLUE_RECORDER)
    "$CC" -std=c11 -O1 -g -Wall -fPIC ${def[@]+"${def[@]}"} -I src/capi -I src/capi/tests/glue "${SHARED[@]}" \
        -o "$OUT/$kind/libmojolearn_core.$EXT" src/capi/tests/glue/glue_runtime.c "$OUT/src/glue_wrappers_generated.c" \
        "${LIBS[@]}" > "$OUT/logs/$kind.log" 2>&1
}
pids=(); kinds=()
for k in record standin; do
    if [ "$WHAT" = both ] || [ "$WHAT" = "$k" ]; then
        build_one "$k" & pids+=($!); kinds+=("$k")
    fi
done
rc=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        say "the ${kinds[$i]} library did not build (logs/${kinds[$i]}.log):"
        grep -m 5 -B 2 -A 6 'error' "$OUT/logs/${kinds[$i]}.log"
        rc=2
    fi
done
[ "$rc" -eq 0 ] || exit "$rc"
if [ "$WHAT" != record ]; then
    # the Mojo runtime's two libraries, which the loaders open before the core: empty stand-ins
    echo 'int mojolearn_glue_runtime_stand_in;' > "$OUT/src/stand_in.c"
    for rt in libKGENCompilerRTShared libAsyncRTMojoBindings; do
        "$CC" -fPIC "${SHARED[@]/libmojolearn_core/$rt}" -o "$OUT/standin/$rt.$EXT" "$OUT/src/stand_in.c" \
            >> "$OUT/logs/standin.log" 2>&1 || { say "the runtime stand-in $rt did not build"; exit 2; }
    done
fi
say "built ($WHAT): $(head -n 1 "$OUT/logs/build.log"); libraries in $OUT/record and $OUT/standin"
