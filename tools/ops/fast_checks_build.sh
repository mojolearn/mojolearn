#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/fast_checks_build.sh <target> -- THE FAST CHECKS' PROGRAMS of one fast GPU target (sm_80, gfx942): the cover
# of the code only a `fast` build compiles (tools/ops/check_tiers.py THE FAST CHECKS) compiled on the CPU box and packed
# for the GPUs that run them (lane w503, 2026-12-18). ONE implementation for the two jobs that compile them:
#   tools/ops/cpu_box_checks_job.sh       units fastchecks-<target> of the CPU check tiers, BEFORE a freeze: `release`
#                                         always, `affected` and `main` when the change reaches a fast program
#                                         (check_tiers.py fast --sha --since), any tier with CPU_CHECK_FAST_PASS=1
#   tools/ops/capi_release_build_job.sh   units fastchecks-<target> of the release's Linux build (CAPI_FAST_CHECKS)
# WHY (0.9.1): the `release` tier was green at a commit whose fast program gbdt_ordered_ctr_host_check did not compile
# for sm_80 or gfx942 (`len(String)` in a function only a fast build compiles); the release's build found it after the
# freeze. Now the tier that runs before the freeze is red when a fast program does not compile, and a later build of
# the same program inputs (the release build of that commit, or of a re-freeze that changed no input of the programs)
# takes the set that tier packed (tools/ops/fast_check_sets.py: keyed by every cover check's program inputs, the
# machinery that compiles them, the target, the cover, the flags and the compiler; never by the commit, audit w503a) and
# compiles nothing again ("FAST CHECKS <target>: reused the set"); its `commit` member is stamped with FC_SHA.
#
# Run from the commit's worktree with the build's generated sources already written (the callers run
# tools/ops/write_build_sources.sh or the same generators first: NC_TS_PREPARED=1 below, two builds side by side in one
# tree must not write them at once). Environment:
#   FC_SHA       the worktree's 40-hex commit (refused when HEAD is another)
#   FC_LIST      the cover's names (tools/ops/check_tiers.py fast: fast-run.txt); empty is refused (an empty filter file
#                is no filter: it would build every check of the column)
#   FC_OUT       the directory of the packed set: fast-checks-<target>.tar.gz (commit, fast-run.txt, ts/, tsg/), what
#                tools/ops/capi_gpu_gate_job.sh and tools/ops/fast_pass.sh unpack; the build's results and logs go to
#                FC_OUT/<target>/ (results/<check>.txt: a check that did not compile has its first errors there)
#   FC_LIB_DIR   the fast library's build directory the unit front is planned against (MOJOLEARN_LIB_DIR; the library
#                need not be there: NC_TS_LIB_LATER=1, the GPU places the programs beside its own)
#   FC_BIN       the programs' directory (default ./bin-fast-<target>; outside the results: the programs leave the box
#                in the pack and, each by its key, through the program cache's R2 map)
#   NC_TS_URLS, NC_TS_UPLOADS   the program cache's R2 map and this job's upload record (tools/ops/native_testsuite_cache.py
#                level 2), passed through: each program taken from R2 by its key, each compiled one put
#   FC_SETS      the box's store of packed sets (default $CPU_CHECKS_HOME/fast-check-sets; empty: no store)
#   FC_JOB       this job's tag, recorded with a set it stores
#   NC_TS_CACHE  the box's program cache (tools/ops/native_testsuite_cache.py; default $CPU_CHECKS_HOME/ts-cache): across
#                commits each program is still reused by its own content key
# Prints `FAST CHECKS <target>: reused ...` or `FAST CHECKS <target>: compiled ...`; on a program that did not compile
# the line `fast checks with no program for <target>: <names>` and one `fast check <name> (<target>): <first error>` each.
# Exit 0 green; 1 a check has no program; 2 a setup refusal; 3 the pack could not be written.
# SHELL DISCIPLINE: `set -u -o pipefail`, not -e: every step's status is read where it is decided (the build's rc, the
# missing programs, the pack), so a red step is never skipped past and never ends the script before its lines are said.
#
# PARALLEL PLAN (AGENTS.md hard rules): the programs compile side by side through tools/ops/native_testsuite.sh build
# (native_testsuite_groups.py compile: up to the allocation's cores, each admitted by its measured peak within the box's
# ledger, `-j 1` each; busy cores of total every minute in FC_OUT/<target>/logs). The callers run the two targets as two
# units at once (their scheduler admits both by memory). The key, the store and the pack are serial by nature (one key,
# one tarball, seconds).
set -u -o pipefail
t=${1:-}
case "$t" in
    sm_80|gfx942) ;;
    *) echo "usage: fast_checks_build.sh sm_80|gfx942 (FC_SHA, FC_LIST, FC_OUT, FC_LIB_DIR in the environment)" >&2; exit 2 ;;
esac
say() { echo "[$(date -u +%H:%M:%S) fast-checks $t] $*"; }
SHA=${FC_SHA:-}
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { say "REFUSED: FC_SHA is the worktree's 40-hex commit, not '$SHA'"; exit 2; }
head=$(git rev-parse HEAD 2> /dev/null || true)
[ "$head" = "$SHA" ] || { say "REFUSED: this tree is at ${head:-no commit}, not FC_SHA $SHA: a set is packed and stamped for the commit of the tree it is keyed in"; exit 2; }
LIST=${FC_LIST:-}
[ -n "$LIST" ] && [ -f "$LIST" ] || { say "REFUSED: no cover at FC_LIST='$LIST' (tools/ops/check_tiers.py fast --out DIR: DIR/fast-run.txt)"; exit 2; }
grep -q . "$LIST" || { say "REFUSED: the cover $LIST names no check (an empty filter file would build every check of the column)"; exit 2; }
OUT=${FC_OUT:-}
[ -n "$OUT" ] || { say "REFUSED: no FC_OUT (the directory of the packed set)"; exit 2; }
LIBDIR=${FC_LIB_DIR:-}
[ -n "$LIBDIR" ] || { say "REFUSED: no FC_LIB_DIR (the fast library's build directory the unit front is planned against)"; exit 2; }
BIN=${FC_BIN:-$PWD/bin-fast-$t}
SETS=${FC_SETS-${CPU_CHECKS_HOME:-/root/cpu-checks}/fast-check-sets}
mkdir -p "$OUT/$t/logs" || { say "REFUSED: cannot write $OUT/$t"; exit 2; }
PACK="$OUT/fast-checks-$t.tar.gz"
rm -f "$PACK" "$PACK.part"
n=$(grep -c . "$LIST")
# the GPU targets' compile needs it (2026-12-08 handoff)
ulimit -s unlimited 2> /dev/null

# ---- THE SET'S KEY (tools/ops/fast_check_sets.py THE KEY): the flags exactly as the build passes them ----
key=""
if [ -n "$SETS" ]; then
    flags=$(NC_MODE=fast NC_LIB_TARGET="$t" bash tools/ops/native_testsuite.sh flags gpu 2> "$OUT/$t/logs/set-flags.log") || flags=""
    if [ -z "$flags" ]; then
        say "no set key: the fast flags of $t could not be read ($OUT/$t/logs/set-flags.log): the programs compile"
    elif ! key=$(python3 tools/ops/fast_check_sets.py key --target "$t" --list "$LIST" --flags "$flags" \
            --fields "$OUT/$t/logs/set-key.json" 2> "$OUT/$t/logs/set-key.log"); then
        key=""
        say "no set key ($(tail -n 1 "$OUT/$t/logs/set-key.log" | cut -c1-200)): the programs compile"
    fi
fi

# ---- a set of the same program inputs packed by an earlier job on this box: taken (its `commit` member stamped with
# this commit), nothing compiled ----
if [ -n "$key" ]; then
    if python3 tools/ops/fast_check_sets.py get --store "$SETS" --key "$key" --sha "$SHA" --dest "$PACK" \
            > "$OUT/$t/logs/set-get.log" 2>&1; then
        say "FAST CHECKS $t: reused the set of $n programs ($(sed -n 's/^fast_check_sets get: taken: //p' "$OUT/$t/logs/set-get.log" | head -n 1); key ${key:0:12}): nothing compiled"
        exit 0
    fi
    say "no stored set: $(sed -n 's/^fast_check_sets get: miss: //p' "$OUT/$t/logs/set-get.log" | head -n 1)"
fi

# ---- the compile: the device column's build step in the fast mode (native_testsuite.sh THE FAST MODE), the unit
# front without its library (NC_TS_LIB_LATER=1: the GPU places the programs beside its own). EACH PROGRAM BY ITS KEY
# (lane w679): a program a store holds is taken, not compiled: the box's program cache (NC_TS_CACHE) and, since this
# lane, R2 through the caller's map (NC_TS_URLS; each program compiled here is put into this job's inbox and recorded in
# NC_TS_UPLOADS for the Mac's promote), as every CPU check program is. Round 6 compiled the 26 fast programs of the two
# targets on a new box from nothing; the set store above is the box's own and a new box has none. A program's key holds
# its members' sources, its driver, the fast flags and the target, the compiler and the box it is linked on
# (native_testsuite_cache.py THE KEY), so a program taken from R2 is the bytes this build would compile ----
say "compiling the $n fast check programs of $t$([ -n "$key" ] && echo " (set key ${key:0:12})")"
# (a program left in FC_BIN by an earlier build is never counted as this build's: the check below reads FC_BIN/ts)
rm -rf "$BIN/ts" "$BIN/tsg" "$BIN/commit" "$BIN/fast-run.txt"
env NC_MODE=fast NC_LIB_TARGET="$t" NC_TS_PREPARED=1 NC_TS_FORM=front NC_TS_LIB_LATER=1 NC_LINK_BUILD_LIB=0 \
    NC_LINK_IN_BUILD=0 IN_FILTER='*' IN_FILTER_FILE="$LIST" \
    NC_TS_CACHE="${NC_TS_CACHE-${CPU_CHECKS_HOME:-/root/cpu-checks}/ts-cache}" NC_TS_URLS="${NC_TS_URLS-}" \
    NC_TS_UPLOADS="${NC_TS_UPLOADS-}" \
    MOJOLEARN_LIB_DIR="$LIBDIR" bash tools/ops/native_testsuite.sh build gpu "$BIN" "$OUT/$t"
rc=$?
[ "$rc" = 0 ] || say "the build step ended rc $rc"
lost=$(while IFS= read -r c; do [ -z "$c" ] || [ -x "$BIN/ts/$c" ] || printf '%s ' "$c"; done < "$LIST")
if [ -n "$lost" ]; then
    # (the line the release build's summary reads, verbatim)
    echo "fast checks with no program for $t: $lost"
    for c in $lost; do
        # the compiler's first `<file>:<line>:<col>: error:` line, else the first line naming an error
        e=$(grep -m 1 -E ':[0-9]+:[0-9]+: error:' "$OUT/$t/results/$c.txt" 2> /dev/null | cut -c1-240)
        [ -n "$e" ] || e=$(grep -m 1 -iE 'error' "$OUT/$t/results/$c.txt" 2> /dev/null | cut -c1-240)
        echo "fast check $c ($t): ${e:-no compile error recorded ($OUT/$t/results/$c.txt)}"
    done
    [ "$rc" != 0 ] || rc=1
fi
if [ "$rc" = 0 ]; then
    # (not tsu/: the run directories link into this box's library; native_testsuite.sh place makes them on the GPU)
    { cp "$LIST" "$BIN/fast-run.txt" && echo "$SHA" > "$BIN/commit" \
        && tar -C "$BIN" -czf "$PACK.part" commit fast-run.txt ts tsg && mv -f "$PACK.part" "$PACK"; } || rc=3
    [ "$rc" = 0 ] || { rm -f "$PACK.part"; say "the pack $PACK could not be written"; }
fi
if [ "$rc" = 0 ]; then
    say "FAST CHECKS $t: compiled the $n programs, packed $(du -h "$PACK" | cut -f1) ($PACK)"
    if [ -n "$key" ]; then
        python3 tools/ops/fast_check_sets.py put --store "$SETS" --key "$key" --sha "$SHA" --src "$PACK" \
            --job "${FC_JOB:-}" --fields "$OUT/$t/logs/set-key.json" 2>&1 | while IFS= read -r l; do say "$l"; done
    fi
fi
exit "$rc"
