#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/contraction_census_job.sh <sha> -- THE CONTRACTION CENSUS of the core's C library on the rented CPU box
# (tools/cpu_central.sh census; lane w77-census, 2026-12-14; docs/CONTRACTION.md). tools/ops/contraction_census.py
# builds the assembly of every unit of the split library (tools/ops/capi_units.json: the front and its family units)
# twice, with the compiler's default contraction and with `--fp-mode contract=off`, and names every function or
# kernel whose fused multiply-adds differ (and every PTX plain mul->add pair the shipped .rn pin leaves): the static
# check of "IDENTICAL arithmetic does not depend on the contraction mode". A tool run, not a gate of any round: the
# orchestrator queues it when IDENTICAL arithmetic changed or a GPU column disagreed with the host column.
#
#   env CENSUS_SHA      the 40-hex source commit (tools/cpu_central.sh census seeds it into $BASE/src); the commit
#                       must hold tools/ops/contraction_census.py: the census stages the tree it lives in
#       CENSUS_TARGETS  comma list of host, sm_80, sm_89, gfx942 (default host,sm_89: the box's own CPU column,
#                       x86-64-v3, and the NVIDIA native column; every target is the identical library)
#       CENSUS_ONLY     comma list of units (default: every unit, the front included)
#       CENSUS_DEBUG    1: also the line-table builds and `locate` (the source lines of each site; twice the compiles)
#       CENSUS_KEEP     1: keep the assembly in $BASE/census/<tag> after the compare (default: removed; it is build
#                       output, not a cache, and several GB)
#
# 1. one worktree of the sha, `pixi install`, the generated sources written once (tools/ops/write_build_sources.sh);
# 2. under the box's build lock (tools/ops/build_lock_lib.sh build_lock_take: this job holds no ledger reservation while
#    it waits, as tools/ops/compile_round_job.sh), ONE census build of every target x {default, off} x unit;
# 3. one compare per target (and `locate` with CENSUS_DEBUG=1) into the results;
# 4. SUMMARY.md.
#
# PARALLEL PLAN (AGENTS.md hard rules). The units are the (target, contraction mode, library unit) compiles: 52 per
# target for the 26 units, independent compiles of one compiler thread each (-j 1, AGENTS.md "One compiler thread per
# unit, units side by side"), all in ONE pool inside contraction_census.py: as many side by side as the allocation's
# cores (--workers from alloc_cores) and the memory admit (capi_split.MemoryGate, re-read at every admission), the
# longest first by this target's measured compiler seconds. Planned from the box's measured peaks
# ($BASE/split-peaks/<target>_identical.tsv, written by tools/ops/capi_release_build_job.sh), else capi_split's
# module estimate. Measured unit times of the libraries (job cpc1-0010, host, 32 cores: 26 units, 8,338 s of
# compiles, the longest nnrt 1,023 s, peaks 58.7 GiB in all; job nvc1-0002, sm_89: 7,999 s, nnrt 1,039 s): about
# 20 minutes per target on 32 cores for both modes (the two nnrt compiles bound it), about 35 minutes for host and
# sm_89 together, memory-bound beyond that. Staging, the compares and the summary are serial by nature (file copies
# and text scans, seconds to a minute).
#
# Results ($MOJOLEARN_RESULTS_DIR): SUMMARY.md (line 3: targets: N clean: N sites: N red: N; line 4: result: clean |
# sites | red: ...; then the sites per unit and the busy cores of total), compare-<t>.txt and .json, locate-<t>.txt and
# .json (CENSUS_DEBUG=1), census-<t>-<mode>.json (each unit's compile: rc, seconds, peak, files), logs/,
# busy_cores.txt. Exit 0 clean, 1 sites or red, 2 setup failure.
set -u
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
TOOLS="$(cd "$(dirname "$SELF")/../.." && pwd)"
BASE=${CPU_CHECKS_HOME:-/root/cpu-checks}
SRC=$BASE/src
SHA=${1:-${CENSUS_SHA:-}}
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "usage: contraction_census_job.sh <40-hex sha> (or CENSUS_SHA)" >&2; exit 2; }
TARGETS=${CENSUS_TARGETS:-host,sm_89}
IFS=, read -ra TS <<< "$TARGETS"
[ ${#TS[@]} -gt 0 ] || { echo "CENSUS_TARGETS is empty" >&2; exit 2; }
for t in "${TS[@]}"; do
    case "$t" in host|sm_80|sm_89|gfx942) ;; *) echo "unknown target $t (host, sm_80, sm_89, gfx942)" >&2; exit 2 ;; esac
done
ONLY=${CENSUS_ONLY:-}
[[ -z "$ONLY" || "$ONLY" =~ ^[a-z,]+$ ]] || { echo "CENSUS_ONLY is a comma list of unit names, got '$ONLY'" >&2; exit 2; }
DEBUG=${CENSUS_DEBUG:-0}
export PATH="/root/.pixi/bin:$PATH"

. "$TOOLS/tools/ops/box_cores_lib.sh"
. "$TOOLS/tools/ops/build_lock_lib.sh"
RES=${MOJOLEARN_RESULTS_DIR:?contraction_census_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
mkdir -p "$RES" && RES="$(cd "$RES" && pwd)"
mkdir -p "$RES/logs" "$BASE/wt" "$BASE/census"
TAG=$(basename "$RES")
say() { echo "[$(date -u +%H:%M:%S) contraction-census] $*"; }
CORES=$(alloc_cores)
TOTAL_KB=$(alloc_mem_total_kb)
GIB=1048576
START=$(date +%s)
say "sha $SHA targets $TARGETS on $(hostname): $CORES cores, $(( TOTAL_KB / GIB )) GiB"
[ -x /usr/bin/time ] || apt-get install -y -q time > "$RES/logs/apt-time.log" 2>&1 || say "/usr/bin/time unavailable: peaks not measured"

WT=$BASE/wt/$TAG
( flock 9; git -C "$SRC" worktree prune; git -C "$SRC" worktree add -q --detach --force "$WT" "$SHA" ) 9> "$BASE/src.lock" \
    > "$RES/logs/worktree.log" 2>&1 || { say "worktree of $SHA failed: $(tail -n 3 "$RES/logs/worktree.log")"; exit 2; }
cd "$WT" || exit 2
[ -f tools/ops/contraction_census.py ] \
    || { say "REFUSING: $SHA has no tools/ops/contraction_census.py (the census stages the tree it lives in)"; exit 2; }
pixi install --locked -e default > "$RES/logs/pixi-install.log" 2>&1 \
    || { say "pixi install failed: $(tail -n 5 "$RES/logs/pixi-install.log")"; exit 2; }
ENV_DIR="$WT/.pixi/envs/default"
[ -x "$ENV_DIR/bin/python3" ] && export PATH="$ENV_DIR/bin:$PATH"
bash tools/ops/write_build_sources.sh contraction_census_job > "$RES/logs/generate.log" 2>&1 \
    || { say "generated sources failed: $(tail -n 5 "$RES/logs/generate.log")"; exit 2; }

OUT=$BASE/census/$TAG
PEAKS=()
for t in "${TS[@]}"; do
    [ -s "$BASE/split-peaks/${t}_identical.tsv" ] && PEAKS+=(--peaks "$t=$BASE/split-peaks/${t}_identical.tsv")
done
census() {  # [--debug]: one census build of every target x mode x unit
    pixi run --manifest-path "$WT/pixi.toml" python3 tools/ops/contraction_census.py build --out "$OUT" \
        --target "$TARGETS" --mode default,off --workers "$CORES" ${ONLY:+--only "$ONLY"} ${PEAKS[@]+"${PEAKS[@]}"} "$@"
}
SAMPLER=$(busy_sampler "$RES/busy_cores.txt" 60)
say "PARALLEL PLAN: ${#TS[@]} target(s) x 2 contraction modes x every unit, one compiler thread each, side by side on" \
    "the $CORES cores as memory admits (capi_split.MemoryGate)$([ "$DEBUG" = 1 ] && echo ', then the line-table builds'); then the compares"
BUILD_LOCK_WHO="contraction_census_job $TAG"
LOCK_RC=0
build_lock_take 9 2>> "$RES/logs/build-lock.log" || LOCK_RC=$?
BUILD_RC=none
DEBUG_RC=none
if [ "$LOCK_RC" = 0 ]; then
    ulimit -s unlimited 2> /dev/null   # the GPU targets' compiles need it (tools/ops/capi_release_build_job.sh)
    census > "$RES/logs/build.log" 2>&1 9>&- < /dev/null; BUILD_RC=$?
    if [ "$DEBUG" = 1 ]; then
        census --debug > "$RES/logs/build-g.log" 2>&1 9>&- < /dev/null; DEBUG_RC=$?
    fi
    build_lock_release 9
else
    say "no build lock (rc $LOCK_RC): $(tail -n 1 "$RES/logs/build-lock.log")"
fi
kill "$SAMPLER" 2> /dev/null

CLEAN=0; SITES=0; RED=0; RESULT=(); TABLE=()
for t in "${TS[@]}"; do
    for m in default off; do
        [ -f "$OUT/$t/$m/census.json" ] && cp -p "$OUT/$t/$m/census.json" "$RES/census-$t-$m.json"
    done
    if [ "$BUILD_RC" != 0 ]; then
        RED=$(( RED + 1 ))
        why=$(grep -m 3 -E 'REFUSING|FAILED|the unit map' "$RES/logs/build.log" 2> /dev/null | tr '\n' ' ' | cut -c1-300)
        lockwhy=""; [ "$LOCK_RC" = 0 ] || lockwhy=" (no build lock, rc $LOCK_RC: logs/build-lock.log)"
        RESULT+=("$t: build rc $BUILD_RC$lockwhy ${why:-(logs/build.log)}")
        continue
    fi
    python3 tools/ops/contraction_census.py compare "$OUT/$t/default" "$OUT/$t/off" --json "$RES/compare-$t.json" \
        > "$RES/compare-$t.txt" 2>&1
    rc=$?
    case "$rc" in
        0) CLEAN=$(( CLEAN + 1 )) ;;
        1) SITES=$(( SITES + 1 )); RESULT+=("$t: $(grep -m 1 '^verdict:' "$RES/compare-$t.txt")") ;;
        *) RED=$(( RED + 1 )); RESULT+=("$t: compare rc $rc ($(tail -n 1 "$RES/compare-$t.txt"))") ;;
    esac
    while IFS= read -r line; do TABLE+=("| $t | ${line#UNIT }"); done < <(grep '^UNIT ' "$RES/compare-$t.txt")
    # locate runs on the units whose line-table builds succeeded (it reads only files both builds hold): box job
    # cpc1-0018: the meta unit crashed the compiler under the line-table flag on every target (rc 139 in 13 s) and
    # the other 25 units' source lines were thrown away with it
    if [ "$DEBUG" = 1 ]; then
        python3 tools/ops/contraction_census.py locate "$OUT/$t/default-g" "$OUT/$t/off-g" --json "$RES/locate-$t.json" \
            > "$RES/locate-$t.txt" 2>&1
    fi
done
[ "$DEBUG" = 1 ] && [ "$DEBUG_RC" != 0 ] && RESULT+=("line-table builds rc $DEBUG_RC (logs/build-g.log): locate covers the units that built; not located: $(grep -o 'FAILED [a-z0-9_]*/[a-z]*/[a-z0-9_]*' "$RES/logs/build-g.log" | awk -F/ '{print $3}' | sort -u | tr '\n' ' ')")
if [ "$RED" -gt 0 ]; then
    VERDICT="red: ${RESULT[*]}"
elif [ "$SITES" -gt 0 ]; then
    VERDICT="sites: ${RESULT[*]}"
else
    VERDICT="clean"
fi
{
    echo "# contraction census ${SHA:0:10}"
    echo "targets $TARGETS; $(hostname), $CORES cores, $(( TOTAL_KB / GIB )) GiB; wall $(( $(date +%s) - START )) s"
    echo "targets: ${#TS[@]} clean: $CLEAN sites: $SITES red: $RED"
    echo "result: $VERDICT"
    echo
    echo "busy cores $(busy_of "$RES/busy_cores.txt") of $CORES (sampled every 60 s while the compiles ran)"
    echo
    echo "## sites per unit (units with a site, an allowed site or a FAST-only kernel; the others are clean)"
    echo
    echo "| target | unit and counts |"
    echo "|---|---|"
    if [ ${#TABLE[@]} -gt 0 ]; then printf '%s |\n' "${TABLE[@]}"; else echo "| - | none |"; fi
    echo
    echo "## the build"
    echo
    grep -m 1 '^contraction_census: wall=' "$RES/logs/build.log" 2> /dev/null || echo "no build line (logs/build.log)"
    grep -E '^contraction_census: (FAILED|REFUSING)' "$RES/logs/build.log" 2> /dev/null | head -n 20
    echo
    echo "Each SITE line of compare-<target>.txt names the unit's file and the function or kernel; fix it in the source"
    echo "(an explicit fma, or the pinned product of src/checks/numerics.mojo), or list it with its reason in"
    echo "tools/ops/contraction_census_allow.tsv. docs/CONTRACTION.md."
} > "$RES/SUMMARY.md"
[ "${CENSUS_KEEP:-0}" = 1 ] || rm -rf "$OUT"
( flock 9; git -C "$SRC" worktree remove --force "$WT" ) 9> "$BASE/src.lock" > /dev/null 2>&1 || true
say "$(sed -n 3p "$RES/SUMMARY.md"); $(sed -n 4p "$RES/SUMMARY.md" | cut -c1-300)"
[ "$LOCK_RC" = 0 ] || exit 1
[ "$VERDICT" = clean ] && exit 0
exit 1
