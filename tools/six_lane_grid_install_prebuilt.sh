#!/bin/bash
# tools/six_lane_grid_install_prebuilt.sh <tree> <nvidia|amd> <defines-csv|-> <builds-csv|-> [store]
#
# Installs a PREBUILT IDENTICAL arm (the core C library built with the line's defines by `tools/six_lane_ab.py
# compile --output <store>`, through tools/ops/capi_arms.sh) into <tree>/build/grid-arm, with its arm.env
# (MOJOLEARN_LIB_DIR, MOJOLEARN_LIB_NAME, MOJOLEARN_RUNTIME_LIB_DIR), instead of compiling it on the GPU box;
# tools/six_lane_grid_bb.py loads it from there (lane old-python-core r3 S, 2026-12-08: the old binding shards this
# installed went with the old package).
#   <defines-csv>  the line's MOJOLEARN_BUILD_DEFINES value (comma list, no spaces); "-" or "" = no defines (arm B)
#   <builds-csv>   the line's BUILDS= value: ignored (kept so box_job.sh's call is unchanged; an arm is one library)
#   [store]        default $LQ_PREBUILT, else /root/grid-prebuilt; the store holds <vendor>/lookup.tsv + the libraries
# Exit 0: the arm was installed and its sha256 verified ("PREBUILT installed ..." line).
# Exit 2: cannot serve the line (no store, store built from another commit, a define set the store lacks, a corrupt
#         library): tools/six_lane_grid_bb.py builds the arm itself.
# Exit 1: usage.
set -u
[ $# -ge 4 ] || { echo "usage: $0 <tree> <nvidia|amd> <defines-csv|-> <builds-csv|-> [store]" >&2; exit 1; }
T=$1; V=$2; DEFS=$3; STORE=${5:-${LQ_PREBUILT:-/root/grid-prebuilt}}
case $V in nvidia|amd) ;; *) echo "vendor must be nvidia or amd" >&2; exit 1;; esac
sha256() { if command -v sha256sum > /dev/null 2>&1; then sha256sum "$@" | cut -d' ' -f1; else shasum -a 256 "$@" | cut -d' ' -f1; fi; }
L=$STORE/$V/lookup.tsv
[ -f "$L" ] || { echo "PREBUILT none: no $L"; exit 2; }
src=$(head -1 "$L" | sed -n 's/.*source_sha=\([0-9a-f]*\).*/\1/p')
head=$(git -C "$T" rev-parse HEAD 2>/dev/null)
[ -n "$src" ] && [ "$src" = "$head" ] || { echo "PREBUILT skip: store source=${src:-?} tree=${head:-?}"; exit 2; }
[ "$DEFS" = - ] && DEFS=
# the same key as tools/six_lane_ab.py defines_sha: NAME alone = NAME=1, the mode define dropped, sorted unique, one
# per line
dsha=$( { [ -n "$DEFS" ] && printf '%s' "$DEFS" | tr ',' '\n' | sed '/^$/d; /^MOJOLEARN_NUMERIC_IDENTICAL\(=.*\)\{0,1\}$/d; /=/!s/$/=1/' | LC_ALL=C sort -u; } | sha256)
row=$(awk -F'\t' -v s="$dsha" '$1==s {print; exit}' "$L")
[ -n "$row" ] || { echo "PREBUILT skip: no arm for defines-sha=${dsha:0:16} in $L"; exit 2; }
rel=$(printf '%s' "$row" | cut -f2); want=$(printf '%s' "$row" | cut -f3); name=$(printf '%s' "$row" | cut -f4)
[ -f "$STORE/$rel" ] || { echo "PREBUILT skip: missing $STORE/$rel"; exit 2; }
D=$T/build/grid-arm
rm -rf "$D" && mkdir -p "$D" || exit 2
lib=$D/$(basename "$rel")
cp "$STORE/$rel" "$lib.tmp" || { echo "PREBUILT skip: copy failed"; rm -rf "$D"; exit 2; }
got=$(sha256 "$lib.tmp")
[ "$got" = "$want" ] || { echo "PREBUILT skip: sha mismatch ($got != $want)"; rm -rf "$D"; exit 2; }
mv -f "$lib.tmp" "$lib" || exit 2
{ echo "MOJOLEARN_LIB_DIR=$D"; echo "MOJOLEARN_LIB_NAME=$name"
  [ -f "$T/.pixi/envs/default/lib/libKGENCompilerRTShared.so" ] && echo "MOJOLEARN_RUNTIME_LIB_DIR=$T/.pixi/envs/default/lib"; } > "$D/arm.env"
echo "PREBUILT installed $name -> $lib sha=${got:0:16} defines-sha=${dsha:0:16}"
echo "PREBUILT ok $V n=1 source=${src:0:12}"
exit 0
