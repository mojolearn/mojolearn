#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/apple_release_build.sh -- THE APPLE LIBRARIES OF A COMMIT, ON THIS MAC (lane w504, 2026-12-18; was the
# session script ~/mojolearn-evidence/release/0.9.1/apple/build.sh, which rebuilt every unit and re-ran every lane of the
# Mac GPU check on each freeze: about 1.8 hours even when the commit changed no library source).
#
#   tools/ops/apple_release_build.sh [--only host:identical[,metal:identical[,metal:fast]]] <commit> <out dir>
#
# ONE COMMAND FOR DEVELOPMENT AND RELEASE (lane w976, 2026-12-28). `--only host:identical` IS the development build of
# the laptop: step 1 and the named libraries of step 2, no Mac GPU check, no macos-libs.txt (status `built ...`, never
# `done`: a part is not what build-macos packs). Same tree, same flags, same compiler line, same store as the release,
# so what one compiles the other takes. Measured before: at 93047bca7d `capi_split.py build --target host --units <all>`
# in the join tree compiled the 79 host libraries (5,464 CPU seconds) and this tool compiled the same 79 again 35
# minutes later. Two reasons, each enough by itself: (1) capi_split.py build puts what it compiles in no store (only
# tools/ops/unit_store.py build does; capi_split.py is in every library's key and gets no hook); (2) the key then held
# the checkout's path. It does not now (audit w976a; tools/ops/unit_store.py ONE KEY, ANY CHECKOUT, ANY COMMENT): a library
# compiled in any worktree of this Mac is taken here, its run path (LC_RPATH) pointed at this tree. The build of a commit
# still runs in this one tree, so what it compiles needs no such rewrite and ships as the linker wrote it. The flags of
# the two commands were the same (capi_build.sh --print-flags, -j 1, --slot --workers 1).
#
# THE CALLER'S SHELL DECIDES NO BYTE: the variables Apple's linker and compiler driver read are in no store
# key, so the script unsets them before its first command (the Metal kernels' minimum macOS is not the shell's:
# tools/compile_slot.sh sets it for each Metal compile, inside this environment, and the Metal keys hold it), and the
# staging directory, which the compiler writes into the front, is one path for every run ($APPLE_STAGE_HOME,
# default ~/mojolearn-evidence/apple-stage), not the shell's TMPDIR.
#
# THE LOCAL MAC ONLY. No Apple machine is rented, created or extended by this tool or anything it calls (AGENTS.md hard
# rule, 2026-09-27); it refuses to run off macOS. The laptop rules hold: one heavy job at a time (a lock: a second run
# is refused while the first lives), one compiler worker (`--split-args "--slot --workers 1"`: every compile through
# tools/compile_slot.sh, which decides the slots and the laptop's -j 1), and nothing under /tmp or /private/tmp.
#
# What it does, in order (status in <out>/status, one line a step in <out>/builds.txt, each step's log beside them):
#   1. a CLEAN WORKTREE OF THE COMMIT: the tool's own worktree ($APPLE_RELEASE_TREE, default ~/mojolearn-wt/apple-release,
#      marked by the untracked file .apple-release-build-tree; a directory there without the mark is refused, never
#      touched) is moved to the commit (checkout --force of the tool's own tree, untracked non-ignored files removed;
#      ignored ones, the pixi environment and caches, kept) and refused unless HEAD is the commit with no tracked change;
#      then `pixi install`.
#   2. THE LIBRARIES, one target and mode at a time: host identical, metal identical, metal fast (the host library
#      first: a metal library loads it from its own directory for every device='cpu' request, the check's included), each by
#      tools/ops/unit_store.py build into <out>/libs with ONE STORE ACROSS COMMITS ($APPLE_UNIT_STORE, default
#      ~/mojolearn-evidence/unit-store-apple: the unit store's directory form, as the Linux box keeps its own): every
#      front and unit whose store key the store holds is copied, only the rest compiled, and what compiled is put. Per
#      library the line `<library>: units: N reused, M compiled`.
#   3. THE MAC GPU CHECK, right after metal identical (before the next build: one heavy job at a time): the core verify
#      of the metal column (tools/ops/core_verify_column.sh --target metal --allow-owed) under the Metal lock
#      (tools/mac_slot.py metal), with the priors `tools/column_records.py priors --column metal` names (this Mac's
#      records of the column, the tree's last release: the same lookup as a box's). A unit is taken only by THE ONE
#      DECISION (tools/release_changed.py decide: keys bound to these bytes, the same bytes and key as a passed whole
#      record, same harness; across a version only on the version probe's fact, as on every column): units whose
#      libraries did not change since a GREEN check are not run again; every other unit runs. Only a green check's
#      record is stored for the next run (column_records.py store); a red, owed or interrupted check stores none. The
#      line `verify metal: N taken, M run (lanes a taken,
#      b run)`. A red check is red: the build continues to the remaining libraries (they are needed for the wheel and
#      their own build tells its own state), and the tool exits non-zero at the end.
#   <out>/macos-libs.txt then names the directory tools/release_capi.py build-macos packs (--macos-libs).
#   (audit w505a) APPLE_RELEASE_CHECK=0 leaves step 3 out: tools/release_capi.py build-macos sets it, because the
#   release's one Metal verify is smoke-macos's over the bytes the macOS wheel ships (the pack strips and re-signs each
#   library, so a check of these bytes is not that evidence and would only verify every lane twice per freeze).
#
# THE FRONT LIBRARY ACROSS COMMITS (audit w505a, measured 2026-12-18): the 0.9.1 session script rebuilt the split library
# whole at every freeze, and two builds of identical library sources gave byte-identical units but a front
# (libmojolearn_core_metal_identical.dylib) different in 133 bytes at the same size (a relink: LC_UUID and the ad hoc
# signature), so every shipped macOS front of 0.9.1 differed (and a carry key over it could never match). Here the front
# is a library of the unit store like every unit (tools/ops/unit_store.py Keys.names: "front" first): its key unchanged,
# its stored bytes are copied, never linked again, so an unchanged set gives the same front (as on the Linux box, whose
# "29 reused" are the 28 units AND the front: the 0.9.1 Linux fronts were byte-equal across freezes). A library this
# tree built is not touched when it is taken again; one another worktree built gets this tree's run path and a new ad
# hoc signature, the same bytes at every fetch (check_tiers.repoint_macos). The pack's strip and ad hoc signature are functions of their input:
# libMojolearnMath and the selector, compiled afresh at each freeze, shipped byte-equal in all four 0.9.1 macOS wheels.
#
# Environment (tests set them): APPLE_RELEASE_TREE, APPLE_UNIT_STORE, APPLE_RELEASE_LOCK (default
# ~/mojolearn-evidence/apple-release-build.lock), APPLE_BUILD_PIXI (default pixi), APPLE_RELEASE_BUILD_ANY_OS=1 (the
# tool's own tests only: the macOS check is skipped; nothing else changes).
#
# PARALLEL PLAN (AGENTS.md hard rules): SERIAL BY THE LAPTOP RULE, said here as the rules ask. The laptop compiles with
# one compiler worker (2026-11-29, after crashes; a full library does not fit the laptop's memory twice) and runs one
# heavy job at a time, so the three libraries and the check run one after another. The work that is not repeated is the
# gain: a unit whose key the store holds is copied (seconds), and a verify unit taken from a passed record is not run.
# Inside the check the units run side by side over the cores (core_verify_column.sh THE COLUMN IN PARTS); the store's
# fetches run side by side (unit_store.py).
#
# INTERRUPTED (audit w504a): the lock is released on every exit (the EXIT trap; TERM, INT and HUP end the script through
# it), the unit store is never deleted, and a run that did not reach its end leaves `FAILED: interrupted ...` in status,
# never `done`: the status is `started` from the first moment and macos-libs.txt is written only at the end. A rerun of
# the same commit resumes: the store holds every unit already built (copied, not compiled again), and the check takes
# only what a GREEN record covers (a red or interrupted check stores no record).
set -euo pipefail
# (header THE CALLER'S SHELL DECIDES NO BYTE. Before any other command: git, cc and python3 of /usr/bin are xcrun shims
# that read SDKROOT and TOOLCHAINS, so with another SDK named the first git call failed. DEVELOPER_DIR and CC stay: the
# store's key holds the developer directory and the C compiler)
unset MACOSX_DEPLOYMENT_TARGET SDKROOT TOOLCHAINS LIBRARY_PATH COMPILER_PATH
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
say() { echo "apple_release_build: $*"; }
die() { echo "apple_release_build: $*" >&2; exit "${2:-2}"; }
USAGE="usage: tools/ops/apple_release_build.sh [--only host:identical[,metal:identical[,metal:fast]]] <commit> <out dir>"
ONLY=""
if [ "${1:-}" = --only ]; then
    ONLY=${2:-}
    [ -n "$ONLY" ] || die "$USAGE"
    shift 2
    for x in ${ONLY//,/ }; do
        case $x in host:identical|metal:identical|metal:fast) ;; *) die "--only $x: not a library of this build; $USAGE" ;; esac
    done
fi
[ $# -eq 2 ] || die "$USAGE"
commit=$1; out=$2
if [ "$(uname -s)" != Darwin ] && [ "${APPLE_RELEASE_BUILD_ANY_OS:-0}" != 1 ]; then
    die "this builds the Apple libraries on this Mac only (no Apple machine is ever rented for it); $(uname -s) is not macOS"
fi
no_tmp() {  # <path> <what>: refused under /tmp or /private/tmp (wiped on reboot; AGENTS.md "Nothing in /private/tmp")
    case "$1/" in /tmp/*|/private/tmp/*) die "$2 $1 is under /tmp: it is wiped on reboot (use ~/mojolearn-evidence)" ;; esac
}
no_tmp "$out" "the out dir"
mkdir -p "$out" || die "cannot make the out dir $out"
out=$(cd "$out" && pwd -P)
no_tmp "$out" "the out dir"
sha=$(git -C "$ROOT" rev-parse --verify -q "$commit^{commit}") || die "no commit $commit in $ROOT (fetch it first)"
TREE=${APPLE_RELEASE_TREE:-$HOME/mojolearn-wt/apple-release}
STORE=${APPLE_UNIT_STORE:-$HOME/mojolearn-evidence/unit-store-apple}
LOCK=${APPLE_RELEASE_LOCK:-$HOME/mojolearn-evidence/apple-release-build.lock}
PIXI=${APPLE_BUILD_PIXI:-pixi}
no_tmp "$TREE" "the build tree"
no_tmp "$STORE" "the unit store"
STAGE=${APPLE_STAGE_HOME:-$HOME/mojolearn-evidence/apple-stage}
no_tmp "$STAGE" "the staging home"
MARK=.apple-release-build-tree
LIBS=$out/libs

# ---- one heavy job at a time: the lock (a dead holder's lock is taken over)
mkdir -p "$(dirname "$LOCK")"
if ! mkdir "$LOCK" 2> /dev/null; then
    holder=$(cat "$LOCK/pid" 2> /dev/null || true)
    # (taken this moment: its owner writes the pid next)
    [ -n "$holder" ] || { sleep 2; holder=$(cat "$LOCK/pid" 2> /dev/null || true); }
    # (lane w943, 2026-12-26: the laptop crashed inside a build and left the lock; after a restart its process number can
    # belong to another program, and the resume was then refused. A lock made before this machine started whose process
    # is no apple_release_build.sh is dead. Both are asked: macOS moves its start time when the clock is set)
    boot=$(/usr/sbin/sysctl -n kern.boottime 2> /dev/null | sed -n 's/^{ sec = \([0-9]*\),.*/\1/p' || true)
    made=""
    [ -z "$boot" ] || made=$(/usr/bin/stat -f %m "$LOCK" 2> /dev/null || true)
    if [ -n "$holder" ] && kill -0 "$holder" 2> /dev/null; then
        owner=apple_release_build
        if [ -n "$made" ] && [ "$made" -lt "$boot" ]; then owner=$(ps -o command= -p "$holder" 2> /dev/null || true); fi
        case $owner in *apple_release_build*)
            die "another Apple build (pid $holder) holds $LOCK: one heavy job at a time on this Mac" 3 ;;
        esac
        say "the lock $LOCK was left by a build that ended with the machine's last run (pid $holder is another program now): taken over"
    fi
    rm -rf "$LOCK"; mkdir "$LOCK" 2> /dev/null || die "cannot take $LOCK" 3
fi
echo $$ > "$LOCK/pid"
step="the start"; finished=0
status() { echo "$*" > "$out/status"; }
on_exit() {  # the lock goes (only the lock: the store and the tree stay); an unfinished run never reads as done
    local rc=$?
    if [ "$finished" != 1 ] && ! grep -q '^FAILED' "$out/status" 2> /dev/null; then
        status "FAILED: interrupted during $step (rc $rc)"
        echo "FAILED interrupted during $step (rc $rc)" >> "$out/builds.txt" 2> /dev/null || true
    fi
    rm -rf "$LOCK"
}
trap on_exit EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
rm -f "$out/macos-libs.txt"
status "started $(date -u +%H:%M)Z"
: > "$out/builds.txt"
fail() { status "FAILED: $1"; echo "FAILED $1" >> "$out/builds.txt"; die "$1" "${2:-1}"; }

# ---- 1. the clean worktree of the commit
step="the worktree of ${sha:0:12}"
if [ -e "$TREE" ]; then
    [ -f "$TREE/$MARK" ] || fail "$TREE exists and is not this tool's tree (no $MARK): it is never touched; set APPLE_RELEASE_TREE" 2
    common_root=$(cd "$ROOT" && cd "$(git rev-parse --git-common-dir)" && pwd -P) || fail "cannot read the git dir of $ROOT" 2
    common_tree=$(cd "$TREE" && cd "$(git rev-parse --git-common-dir)" 2> /dev/null && pwd -P) || common_tree=''
    [ "$common_root" = "$common_tree" ] || fail "$TREE is not a worktree of $ROOT" 2
    git -C "$TREE" checkout -q --force --detach "$sha" > "$out/tree.log" 2>&1 || fail "cannot move $TREE to $sha ($out/tree.log)"
    # untracked AND ignored files go too (-x: a generated or built file of another commit inside the tree could be
    # staged into a unit's closure); only the pixi environment and the tool's mark stay (the unit store is outside)
    git -C "$TREE" clean -ffdxq -e /.pixi/ -e "/$MARK" >> "$out/tree.log" 2>&1 || fail "cannot clean $TREE ($out/tree.log)"
else
    mkdir -p "$(dirname "$TREE")"
    git -C "$ROOT" worktree prune > "$out/tree.log" 2>&1 || true
    git -C "$ROOT" worktree add -q --detach "$TREE" "$sha" >> "$out/tree.log" 2>&1 || fail "cannot add the worktree $TREE ($out/tree.log)"
    : > "$TREE/$MARK"
fi
head=$(git -C "$TREE" rev-parse HEAD 2> /dev/null || true)
dirty=$(git -C "$TREE" status --porcelain --untracked-files=no 2> /dev/null || echo "unreadable")
[ "$head" = "$sha" ] && [ -z "$dirty" ] || fail "$TREE is at ${head:0:12}${dirty:+ with changes}, not exactly $sha" 2
echo "$sha" > "$out/build-source.sha"
# libraries of another commit in this out dir are not this build's (the store keeps every unit by key across commits)
if [ -f "$out/libs.sha" ] && [ "$(cat "$out/libs.sha")" != "$sha" ]; then rm -rf "$LIBS"; fi
mkdir -p "$LIBS"; echo "$sha" > "$out/libs.sha"
say "commit ${sha:0:12} in $TREE; libraries into $LIBS; unit store $STORE"
status "pixi install"
(cd "$TREE" && "$PIXI" install) > "$out/pixi-install.log" 2>&1 || fail "pixi install failed ($out/pixi-install.log)"
ENV_DIR=$TREE/.pixi/envs/default
PY=$ENV_DIR/bin/python3
[ -x "$PY" ] || fail "no python in $ENV_DIR after pixi install"

library_of() {  # <target> <mode>: the front library's name (tools/release_core_columns.py COLUMNS; capi_build.sh)
    if [ "$1" = host ]; then echo mojolearn_core; else echo "mojolearn_core_$1_$2"; fi
}
tree_at_commit() {  # the tree is still exactly the commit (nothing else moves it: the lock; checked before each step)
    local h d
    h=$(git -C "$TREE" rev-parse HEAD 2> /dev/null || true)
    d=$(git -C "$TREE" status --porcelain --untracked-files=no 2> /dev/null || echo "unreadable")
    [ "$h" = "$sha" ] && [ -z "$d" ] || fail "$TREE moved to ${h:0:12}${d:+ with changes} before $step: not built" 2
}
units_line() {  # <target> <mode> <log>: `units: N reused, M compiled` from unit_store.py's summary line
    local line f b why
    line=$(grep -E "^unit_store: $1 $2: libraries [0-9]+: fetched [0-9]+ " "$3" 2> /dev/null | tail -n 1 || true)
    if [ -z "$line" ]; then
        # (lane w506, 2026-12-19) the store's own words for a build it did not serve, so the summary says WHY every
        # unit compiled: the second build of a0bed0ba0e07 took 2178 s, 3275 s and 2204 s and printed only "not
        # counted"; its log held "--split-args '--slot --workers 1': no store ... building as before" (that commit's
        # unit_store.py predates the fix that takes the schedule arguments; this tool builds with the built commit's
        # own tools, so a commit with the fix reuses)
        why=$(grep -E "^unit_store: .*(no store|building as before|WARNING)" "$3" 2> /dev/null | tail -n 1 || true)
        if [ -n "$why" ]; then
            echo "units: every unit compiled, the store was not used: ${why#unit_store: }"
        else
            echo "units: not counted (no unit_store summary line in $3)"
        fi
        return
    fi
    f=$(printf '%s' "$line" | sed -E 's/.*: fetched ([0-9]+) .*/\1/')
    b=$(printf '%s' "$line" | sed -E 's/.*, built ([0-9]+) .*/\1/')
    echo "units: $f reused, $b compiled"
}
verify_line() {  # <column OUT>: `verify metal: N taken, M run (...)` from the column's reuse-plan.json
    "$PY" - "$1/reuse-plan.json" << 'PY' 2> /dev/null || echo "verify metal: not counted (no reuse-plan.json in $1)"
import json, sys
p = json.load(open(sys.argv[1]))
print("verify metal: %d taken, %d run (lanes %d taken, %d run)" % (
    len(p.get("unchanged") or []), len(p.get("changed") or []), p.get("lanes_unchanged") or 0,
    p.get("lanes_changed") or 0))
PY
}

# ---- 2. and 3. the libraries, and the Mac GPU check after metal identical
# THE HOST LIBRARY FIRST (2026-12-20). A metal identical library serves every device='cpu' request by loading the CPU
# library from its own directory (libmojolearn_core.dylib), and the verify has lanes that ask for it. Built second,
# the host library was not there yet when the Mac GPU check ran: 19 lanes were refused with "device='cpu' runs in the
# CPU library ..., which this metal identical library loads from its own directory". The order is BUILD_ORDER, one
# heavy job at a time as before; the check still runs right after metal identical.
BUILD_ORDER=("host identical" "metal identical" "metal fast")
check_rc=0
mkdir -p "$STORE" "$STAGE"
for tm in "${BUILD_ORDER[@]}"; do
    case ",${ONLY:-${tm/ /:}}," in *",${tm/ /:},"*) ;; *) continue ;; esac
    t=${tm% *}; m=${tm#* }; lib=$(library_of "$t" "$m"); log="$out/build-$t-$m.log"
    step="the $t $m build"
    tree_at_commit
    status "building $t $m since $(date -u +%H:%M)Z"
    s=$(date +%s)
    # the store's directory form only (no R2 map on this Mac), one compiler worker through the slot script
    rc=0
    (cd "$TREE" && env -u MOJOLEARN_UNIT_STORE_URLS MOJOLEARN_INTEG_BUILD=1 \
        MOJOLEARN_UNIT_STORE="$STORE" MOJOLEARN_STAGE_HOME="$STAGE" \
        "$PIXI" run python3 tools/ops/unit_store.py build --target "$t" --mode "$m" --out-dir "$LIBS" \
        --split-args "--slot --workers 1") > "$log" 2>&1 || rc=$?
    line="$lib: $(units_line "$t" "$m" "$log")"
    echo "$t $m rc=$rc seconds=$(( $(date +%s) - s )) $line" >> "$out/builds.txt"
    say "$line"
    [ $rc = 0 ] || fail "$t $m rc=$rc ($log)" "$rc"
    # the commit whose libraries of this column the store now holds whole (tools/ops/local_round.sh --explain reads it)
    echo "$sha" > "$STORE/last-$t-$m.sha"
    if [ -n "$ONLY" ]; then
        :   # (a development build: the libraries alone)
    elif [ "$t $m" = "metal identical" ] && [ "${APPLE_RELEASE_CHECK:-1}" = 0 ]; then
        # (audit w505a) THE RELEASE'S ONE METAL VERIFY is smoke-macos's (tools/release_capi.py): it verifies the bytes
        # the macOS wheel SHIPS (stripped and re-signed by the pack, so not these), and it is the Apple column's evidence.
        # A check here over the unstripped bytes would verify the same lanes a second time per freeze and could never
        # stand for the shipped bytes, so build-macos starts this tool with APPLE_RELEASE_CHECK=0; by hand it checks
        echo "verify metal: not run here (APPLE_RELEASE_CHECK=0: the release's smoke-macos verifies the shipped bytes)" >> "$out/builds.txt"
        say "verify metal: not run here (APPLE_RELEASE_CHECK=0)"
    elif [ "$t $m" = "metal identical" ]; then
        # the CPU library the metal library loads must be beside it before a lane asks for device='cpu'
        [ -f "$LIBS/libmojolearn_core.dylib" ] || fail "the Mac GPU check needs libmojolearn_core.dylib beside the metal library in $LIBS (the host build comes first: BUILD_ORDER)" 1
        O=$out/pre-gate/metal
        step="the Mac GPU check"
        tree_at_commit
        rm -rf "$O"; mkdir -p "$O"
        status "verifying on the Mac GPU since $(date -u +%H:%M)Z"
        reuse=()
        # this Mac's records of the column and the tree's last release (tools/column_records.py priors: the same lookup
        # as a box's; no R2 map here, so CORE_RECORDS_R2 is unset for it)
        while IFS= read -r p; do [ -n "$p" ] && reuse+=(--reuse-unchanged "$p"); done \
            < <(cd "$TREE" && env -u CORE_RECORDS_R2 "$PY" tools/column_records.py priors --column metal 2> "$out/priors-metal.log" || true)
        s=$(date +%s)
        # (perl's alarm: a whole-check bound of an hour, as the session script had; each unit has its own timeout)
        check_rc=0
        (cd "$TREE" && env -u CORE_RECORDS_R2 PYTHON="$PY" MOJOLEARN_RUNTIME_LIB_DIR="$ENV_DIR/lib" \
            perl -e 'alarm shift; exec @ARGV' 3600 \
            "$PY" tools/mac_slot.py --wait-timeout 3600 metal -- \
            bash tools/ops/core_verify_column.sh --target metal --mode identical --lib-dir "$LIBS" --allow-owed \
            ${reuse[@]+"${reuse[@]}"} "$O") > "$O.log" 2>&1 || check_rc=$?
        # ONLY A GREEN CHECK IS STORED (audit w504a): a red, owed or interrupted check leaves no record, so the next
        # run takes units only from a green check (and runs every unit when there is none)
        if [ "$check_rc" = 0 ]; then
            (cd "$TREE" && env -u CORE_RECORDS_R2 "$PY" tools/column_records.py store "$O" --column metal --rc 0) >> "$O.log" 2>&1 \
                || say "WARNING: the green check's record could not be stored ($O.log): the next run runs every unit"
        fi
        vline=$(verify_line "$O")
        echo "verify rc=$check_rc seconds=$(( $(date +%s) - s )) $vline; $(tail -n 1 "$out/priors-metal.log" 2> /dev/null)" >> "$out/builds.txt"
        say "$vline (rc $check_rc; $O/SUMMARY.txt)"
    fi
done
step="the end"
if [ -n "$ONLY" ]; then
    tree_at_commit
    finished=1
    status "built $ONLY of ${sha:0:12} $(date -u +%H:%M)Z: $LIBS"
    say "built $ONLY: $LIBS"
    exit 0
fi
missing=""
for f in libmojolearn_core.dylib libmojolearn_core_metal_identical.dylib libmojolearn_core_metal_fast.dylib mojolearn_select; do
    [ -e "$LIBS/$f" ] || missing="$missing $f"
done
# (audit w504a: was a WARNING followed by `done`, so build-macos would have packed an incomplete directory)
[ -z "$missing" ] || fail "$LIBS lacks${missing}: tools/release_capi.py build-macos needs them" 1
if [ "$check_rc" != 0 ]; then
    status "FAILED: the Mac GPU check (rc $check_rc: $out/pre-gate/metal/SUMMARY.txt); libraries built in $LIBS"
    say "the Mac GPU check is red (rc $check_rc): $out/pre-gate/metal/SUMMARY.txt"
    exit 1
fi
tree_at_commit
echo "$LIBS" > "$out/macos-libs.txt"
finished=1
status "done ${sha:0:12} $(date -u +%H:%M)Z: $LIBS"
say "done: $LIBS (--macos-libs)"
exit 0
