#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ONE INTEGRATION ROUND ON THIS MACHINE (lane w755, 2026-12-23; the committed form of the round script each round had
# copied by hand under ~/mojolearn-evidence/first-runs-092/local-units-r<N>/run.sh). Orchestrator only (AGENTS.md
# "Lanes": no lane runs anything). Run from the integration worktree, its generated files written and committed:
#
#     bash tools/ops/local_round.sh <round name> [--from DIR] [--home DIR] [--explain]
#
#   1 sources, build  the sources a build writes (tools/ops/write_build_sources.sh, as capi_build.sh runs it: git does
#                     not hold them all, so a stale one would be compiled and keyed as it is), then the 30 host libraries
#                     (identical). Every library whose key equals the one the last round's directory holds is taken
#                     from it, the rest compiled (tools/ops/capi_split.py build --reuse-from, tools/ops/unit_reuse.py:
#                     any doubt compiles). A build that fails ends the round there.
#                     ON THE LAPTOP (no --from) every round takes from and puts into the laptop's one unit store
#                     (tools/ops/unit_store.py ONE KEY, ANY CHECKOUT, ANY COMMENT): a committed tree through the release's
#                     own host step, tools/ops/apple_release_build.sh --only host:identical HEAD, so what a round
#                     compiles the release takes byte for byte; a tree with uncommitted edits is built where it stands,
#                     with the same store, flags and environment.
#   2 C test groups   every part capi_smoke lists, never fewer because a library was reused
#   3 function smoke
#   4 tool tests      tools/tests and the three beside it
#
#   --from DIR   the out directory to take libraries from (default: the newest <home>/local-units-*/out that holds a
#                unit_keys.tsv written in THIS checkout, a stopped round's included: another checkout's libraries name
#                its runtime directory and are never taken; none: the newest of any, for its planning tables only, and
#                everything compiles)
#   --home DIR   where the rounds live (default $MOJOLEARN_ROUNDS_HOME, else ~/mojolearn-evidence/local-rounds)
#   --explain    print which libraries this tree would compile and the files that cause it; build and test nothing
#
# <home>/local-units-<round name>/SUMMARY.txt is the round: HEAD, `REUSE built=N reused=M of K (...)`, the CAUSE lines
# (each changed file and the libraries it rebuilt; all of them in out/logs/rebuild-causes.txt), the failures, a
# `SECONDS <stage>` line per stage, `BUSY` cores of the allocation where the machine counts them, and last ROUND RESULT.
# Exit 0 only when every stage passed.
#
# PARALLEL PLAN. The laptop (macOS): one compile at a time through tools/compile_slot.sh, which owns that rule, and at
# most four test processes. A rented Linux box: units side by side, as many as its cores and each unit's measured peak
# allow (capi_split.py MemoryGate, the peaks carried from the last round's tables); test groups over the allocation's
# cores, bounded by the memory available over the largest group's peak measured in the last round (4 GiB a group until a
# round has measured one); the tool tests over its cores.
set -u
# as tools/ops/apple_release_build.sh does, and before the first command that reads them (git, cc and python3 of /usr/bin
# are xcrun shims there): the libraries' minimum macOS is the flags', and what the linker and the compiler driver read is
# in no store key, so neither is this shell's
if [ "$(uname -s)" = Darwin ]; then
    unset MACOSX_DEPLOYMENT_TARGET SDKROOT TOOLCHAINS LIBRARY_PATH COMPILER_PATH
fi
cd "$(dirname "$0")/../.." || exit 2
W=$(pwd -P)
NAME="" FROM="" EXPLAIN=0 ROUNDS=${MOJOLEARN_ROUNDS_HOME:-$HOME/mojolearn-evidence/local-rounds}
while [ $# -gt 0 ]; do
    case $1 in
        --from) FROM=${2:?--from names a directory}; shift 2 ;;
        --home) ROUNDS=${2:?--home names a directory}; shift 2 ;;
        --explain) EXPLAIN=1; shift ;;
        -*) echo "local_round: unknown option $1" >&2; exit 2 ;;
        *) NAME=$1; shift ;;
    esac
done
case $NAME in
    ""|*[!A-Za-z0-9._-]*) echo "usage: bash tools/ops/local_round.sh <round name> [--from DIR] [--home DIR] [--explain]" >&2; exit 2 ;;
esac
# (2026-12-23: rounds r28 to r32 were given --from <the round's directory>, whose keys are in its out/: every key was
# "missing" and all 30 libraries compiled each time, with nothing said. A round directory is taken as its out/, and a
# directory that holds no keys at all stops the round before anything compiles.)
if [ -n "$FROM" ] && [ ! -f "$FROM/unit_keys.tsv" ]; then
    if [ -f "$FROM/out/unit_keys.tsv" ]; then
        FROM=$FROM/out
    else
        echo "local_round: --from $FROM holds no unit_keys.tsv (nor does its out/): nothing could be reused; name a round's out directory, or leave --from out" >&2
        exit 2
    fi
fi
D=$ROUNDS/local-units-$NAME S=$ROUNDS/local-units-$NAME/SUMMARY.txt
GIVEN=$FROM
if [ -z "$FROM" ]; then
    # (ls -t: newest first; this round's own directory too, so a round started again under its name goes on from it)
    # (audit w755a: the newest round of THIS checkout: with the newest of any, a round run from another worktree in
    # between made every key differ, by the runtime directory, and all 30 libraries compiled)
    NEWEST=""
    while IFS= read -r keys; do
        [ -n "$keys" ] || continue
        [ -n "$NEWEST" ] || NEWEST=${keys%/unit_keys.tsv}
        if grep -qF "\"$W/.pixi/envs/default/lib\\\"" "${keys%/unit_keys.tsv}/unit_inputs.json" 2>/dev/null; then
            FROM=${keys%/unit_keys.tsv}
            break
        fi
    done <<ROUNDS_FOUND
$(ls -t "$ROUNDS"/local-units-*/out/unit_keys.tsv 2>/dev/null)
ROUNDS_FOUND
    [ -n "$FROM" ] || FROM=$NEWEST
fi
[ -n "$FROM" ] || FROM=$ROUNDS/none
# the staging directory is one path in every round: the compiler writes it into the front (capi_split.py stage_directory)
export MOJOLEARN_STAGE_HOME=${MOJOLEARN_STAGE_HOME:-$ROUNDS/stage}
mkdir -p "$MOJOLEARN_STAGE_HOME" "$ROUNDS" || exit 2
if [ "$(uname -s)" = Darwin ]; then
    CORES=4 GROUPS_AT_ONCE=4 BUILD_ARGS="--slot --workers 1" TIMED="/usr/bin/time -l"
else
    CORES=$(python3 -I tools/ops/allocation.py cores 2>/dev/null) BUILD_ARGS="" TIMED="/usr/bin/time -v"
    case $CORES in ""|0|*[!0-9]*) CORES=$(nproc) ;; esac
    # every core, less only what memory forces: the largest group's measured peak, 4 GiB until a round measured one
    GROUPS_AT_ONCE=$CORES
    PEAK_KB=$(cat "$(dirname "$FROM")/group-peak-kb" 2>/dev/null)
    AVAIL_KB=$(python3 -I tools/ops/allocation.py mem-kb 2>/dev/null)
    case $PEAK_KB in ""|0|*[!0-9]*) PEAK_KB=4194304 ;; esac
    case $AVAIL_KB in ""|0|*[!0-9]*) ;; *) GROUPS_AT_ONCE=$((AVAIL_KB / PEAK_KB)) ;; esac
    [ "$GROUPS_AT_ONCE" -gt "$CORES" ] && GROUPS_AT_ONCE=$CORES
    [ "$GROUPS_AT_ONCE" -ge 1 ] || GROUPS_AT_ONCE=1
fi
[ -x /usr/bin/time ] || TIMED=""
SOURCES_LOG=$ROUNDS/build-sources-$NAME.log
bash tools/ops/write_build_sources.sh local_round > "$SOURCES_LOG" 2>&1
SOURCES_RC=$?
if [ "$EXPLAIN" = 1 ] && [ "$SOURCES_RC" != 0 ]; then
    echo "local_round: the sources a build writes were not written: $SOURCES_LOG" >&2
    exit 1
fi
# THE LAPTOP'S ONE STORE (header, step 1): decided after the sources are written, so a tracked one they changed counts
STORED=0 CLEAN=0 STORE=${APPLE_UNIT_STORE:-$HOME/mojolearn-evidence/unit-store-apple}
if [ "$(uname -s)" = Darwin ] && [ -z "$GIVEN" ]; then
    STORED=1
    [ -n "$(git status --porcelain --untracked-files=no 2>&1)" ] || CLEAN=1
fi
# (as apple_release_build.sh runs it: the staging directory, which the compiler writes into the front, is the release's)
store_tool() {
    env -u MOJOLEARN_UNIT_STORE_URLS \
        MOJOLEARN_UNIT_STORE="$STORE" MOJOLEARN_STAGE_HOME="${APPLE_STAGE_HOME:-$HOME/mojolearn-evidence/apple-stage}" \
        pixi run python3 tools/ops/unit_store.py "$@" --target host --mode identical
}
if [ "$EXPLAIN" = 1 ] && [ "$STORED" = 1 ]; then
    store_tool held || exit 1
    # and the files that cause it, for a committed tree: against the last commit whose host libraries the store holds
    [ "$CLEAN" = 1 ] && [ -s "$STORE/last-host-identical.sha" ] || exit 0
    exec python3 tools/ops/rebuild_sets.py --target host --mode identical --since "$(cat "$STORE/last-host-identical.sha")"
fi
if [ "$EXPLAIN" = 1 ]; then
    exec python3 tools/ops/capi_split.py build --target host --mode identical --reuse-from "$FROM" --explain
fi
mkdir -p "$D/parts" "$D/scratch/fn" "$D/tmp" || exit 2
# (out is the round's libraries: a directory of this tree's build, or a link to the store build's libs; never one written
# through the other when a round is started again under its name)
[ ! -L "$D/out" ] || rm "$D/out"
if [ "$CLEAN" = 1 ]; then
    [ ! -d "$D/out" ] || mv "$D/out" "$D/out.before-$(date +%s)" || exit 2
    ln -s apple/libs "$D/out" || exit 2
else
    mkdir -p "$D/out" || exit 2
fi
rm -f "$D"/parts/*.rc "$D"/parts/*.out "$D"/parts/*.time
RED=0
say() { echo "$*" >> "$S"; }
usage_now() { python3 -I tools/ops/allocation.py usage 2>/dev/null; }
stage_begin() { T0=$(date +%s) U0=$(usage_now); }
stage_end() {
    say "SECONDS $1 $(($(date +%s) - T0))"
    # "<wall us> <cpu us> <source>" on Linux, "none" on macOS
    set -- "$1" $U0 -- $(usage_now)
    case "${2:-x}${3:-x}" in *[!0-9]*) return ;; esac
    local wall0=$2 cpu0=$3
    while [ $# -gt 0 ] && [ "$1" != -- ]; do shift; done
    [ $# -ge 3 ] && [ "$2" -gt "$wall0" ] && say "BUSY $((($3 - cpu0) / ($2 - wall0))) of $CORES cores"
}

echo "START $(date)" > "$S"
say "HEAD $(git rev-parse --short=10 HEAD) dirty=$(git status --short | wc -l | tr -d ' ')"
if [ "$STORED" = 1 ]; then say "REUSE FROM the laptop's unit store $STORE"; else say "REUSE FROM $FROM"; fi
if [ "$SOURCES_RC" != 0 ]; then
    tail -n 3 "$SOURCES_LOG" | cut -c1-300 >> "$S"
    say "ROUND RESULT: FAIL (the sources a build writes; nothing was built: $SOURCES_LOG)"
    exit 1
fi

# ---- 1. the libraries
stage_begin
if [ "$CLEAN" = 1 ]; then
    bash tools/ops/apple_release_build.sh --only host:identical HEAD "$D/apple" > "$D/apple.log" 2>&1
    BUILD_RC=$?
    # (the build's own log, where every check below reads; the tool's words when it stopped before one)
    cat "$D/apple/build-host-identical.log" > "$D/build.log" 2>/dev/null || cp "$D/apple.log" "$D/build.log"
    grep -h '^apple_release_build: \(mojolearn_core: units: \|another \)' "$D/apple.log" | cut -d' ' -f2- | cut -c1-300 >> "$S"
elif [ "$STORED" = 1 ]; then
    mkdir -p "$STORE" "${APPLE_STAGE_HOME:-$HOME/mojolearn-evidence/apple-stage}"
    store_tool build --out-dir "$D/out" --no-generate --split-args "$BUILD_ARGS" > "$D/build.log" 2>&1
    BUILD_RC=$?
    grep '^unit_store: host identical: ' "$D/build.log" | tail -n 1 | cut -c1-300 >> "$S"
else
    # shellcheck disable=SC2086  (the build's own words)
    TMPDIR=$D/tmp python3 tools/ops/capi_split.py build --target host --mode identical $BUILD_ARGS \
        --out-dir "$D/out" --reuse-from "$FROM" > "$D/build.log" 2>&1
    BUILD_RC=$?
fi
say "BUILD rc=$BUILD_RC $(date)"
grep '^capi_split: \(REUSE built=\|NO REUSE\|CAUSE \)' "$D/build.log" | cut -d' ' -f2- | cut -c1-400 >> "$S"
# (each unit that did not compile with its kind, then the counts: a unit that was ended has no error line of its own)
grep '^capi_split: [a-z0-9_]* *rc=' "$D/build.log" | grep -v ' rc=0 ' | cut -c1-200 >> "$S"
grep '^capi_split: COMPILES built=' "$D/build.log" | cut -d' ' -f2- | cut -c1-400 >> "$S"
# (a library that compiled and failed a check of its own is named by one of these lines, not by its rc)
grep '^capi_split: \(REFUSING\|.* links Python$\|.* does not export \|.* exports mojolearn_\|.* is not exported by the front\)' \
    "$D/build.log" | cut -c1-300 | head -n 20 >> "$S"
for f in "$D"/out/logs/*.log; do
    [ -f "$f" ] || continue
    if grep -q 'error: ' "$f"; then
        say "COMPILE ERRORS $(basename "$f")"
        grep 'error: ' "$f" | grep -v 'function instantiation failed\|failed to parse\|pass manager' \
            | sed 's#/[^ ]*/host_identical/##' | sort -u | head -n 8 | cut -c1-280 >> "$S"
    fi
done
stage_end build
if [ "$BUILD_RC" != 0 ]; then
    say "ROUND RESULT: FAIL (the build; no test ran. What compiled is recorded and the next round takes it)"
    exit 1
fi

# ---- 2. every C test group
stage_begin
for program in capi_smoke function_smoke; do
    cc -std=c11 -O1 -I src/capi -I src/capi/tests -o "$D/$program" "src/capi/tests/$program.c" -L "$D/out" \
        -lmojolearn_core -Wl,-rpath,"$D/out" -lm > "$D/cc-$program.log" 2>&1
    rc=$?
    say "CC $program rc=$rc"
    [ "$rc" = 0 ] || { RED=1; grep 'error' "$D/cc-$program.log" | head -n 5 | cut -c1-240 >> "$S"; }
done
M=$W/python_capi/mojolearn_capi/models
parts=$(env -i PATH=/usr/bin:/bin "$D/capi_smoke" --parts 2>/dev/null | tr ' ,' '\n\n' | grep -v '^$')
count=$(echo "$parts" | grep -c .)
say "PARTS $count, $GROUPS_AT_ONCE at once"
run_part() {
    local p=$1 D=$2 M=$3
    mkdir -p "$D/scratch/$p" "$D/tmp/$p"
    # shellcheck disable=SC2086  (TIMED is a command and its flag; it writes the group's peak memory)
    ${TIMED:+$TIMED -o "$D/parts/$p.time"} env -i PATH=/usr/bin:/bin TMPDIR="$D/tmp/$p" CAPI_SMOKE_TRACE=1 \
        MOJOLEARN_MODELS_DIR="$M" MOJOLEARN_CASE_DIR="$D/scratch/$p" "$D/capi_smoke" "$p" > "$D/parts/$p.out" 2>&1
    echo "$p rc=$? fails=$(grep -c FAIL "$D/parts/$p.out")" > "$D/parts/$p.rc"
}
export -f run_part
export TIMED
echo "$parts" | xargs -P "$GROUPS_AT_ONCE" -I{} bash -c 'run_part "$@"' _ {} "$D" "$M"
cat "$D"/parts/*.rc 2>/dev/null | grep -v 'rc=0 fails=0' | sort >> "$S"
clean=$(cat "$D"/parts/*.rc 2>/dev/null | grep -c 'rc=0 fails=0')
say "PARTS clean=$clean of $count"
[ "$count" -gt 0 ] && [ "$clean" = "$count" ] || RED=1
grep -h 'CONFORMANCE replayed' "$D/parts/member.out" 2>/dev/null | tail -n 1 >> "$S"
# the largest group's peak, for the next round on a box: kbytes on Linux, bytes on macOS
{ sed -n 's/^.*Maximum resident set size (kbytes): \([0-9]*\)$/\1/p' "$D"/parts/*.time
  sed -n 's/^ *\([0-9]*\)[0-9][0-9][0-9]  *maximum resident set size$/\1/p' "$D"/parts/*.time; } 2>/dev/null \
    | sort -n | tail -n 1 > "$D/group-peak-kb"
stage_end groups

# ---- 3. the function smoke
stage_begin
env -i PATH=/usr/bin:/bin FUNCTION_SMOKE_TRACE=1 MOJOLEARN_MODELS_DIR="$M" MOJOLEARN_CASE_DIR="$D/scratch/fn" \
    "$D/function_smoke" > "$D/fn.out" 2>&1
rc=$?
say "FUNCTION SMOKE rc=$rc $(grep 'CONFORMANCE' "$D/fn.out" | tail -n 1)"
grep 'FAIL' "$D/fn.out" | cut -c1-300 | head -n 30 >> "$S"
[ "$rc" = 0 ] || RED=1
stage_end function_smoke

# ---- 4. the tools' own tests
stage_begin
MOJOLEARN_TEST_WORKERS=$CORES .pixi/envs/test/bin/python -m pytest -q -p no:cacheprovider -n "$CORES" tools/tests \
    tools/test_measurement_coverage.py tools/test_cpu_central.py tools/test_native_checks_ci.py > "$D/tooltests.log" 2>&1
rc=$?
say "TOOL TESTS rc=$rc $(tail -n 1 "$D/tooltests.log" | cut -c1-160)"
grep '^FAILED' "$D/tooltests.log" | cut -c1-200 >> "$S"
[ "$rc" = 0 ] || RED=1
stage_end tool_tests

if [ "$RED" = 0 ]; then say "ROUND RESULT: PASS $(date)"; else say "ROUND RESULT: FAIL $(date)"; fi
exit "$RED"
