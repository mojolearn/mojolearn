#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE JOINT AMD + NVIDIA TEST (two GPUs of DIFFERENT vendors, AT THE SAME TIME, training ONE model).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-vendor-training.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-19 and 2026-12-23.)
# ============================================================================================================
# tools/ops/cross_vendor_once_job.sh -- THE ONE-TIME CROSS-VENDOR TEST, ONE MACHINE'S PART (lane w507, 2026-12-19; lane
# w604, 2026-12-21; Andrew: "a MULTI VENDOR GPU check one time ad hoc not rerun on every release with evidence stored",
# "it should be for transformer training"). A box job: it is submitted by tools/ops/cross_vendor_once.sh through
# tools/nvidia_central.sh submit (NVIDIA) or tools/do_amd_steward.sh run (AMD), so its results persist to R2 from the
# box (tools/box_persist_run.sh); `cross_vendor_once.sh rehearse` runs it on one machine (XV_COLUMN gpu or cpu). It rents
# nothing, starts no other machine and computes nothing itself: every role is the core's
# (src/core/multi_gpu_evidence.mojo, through the library's C function, started by tests/native/cross_vendor_once.mojo).
# Never run by a release. docs/verification/CROSS_VENDOR_ONCE.md is the procedure.
#
#   env XV_STEP     prepare | roles | compare
#       XV_COMMIT   the commit under test: the tree must be it (tools/ops/tree_commit.sh)
#       XV_COLUMN   gpu (default: this machine's NVIDIA or AMD GPU library; on macOS the Apple GPU's Metal library, for the
#                   rehearsal) | cpu (the CPU library: a rehearsal of the DistributedProgram cases only)
#   prepare: this machine's identical C library of its column (on gpu NC_LIB_TARGET: sm_89 on the L40S, gfx942 on the
#            MI300X, metal on macOS; built when missing on a box, tools/ops/native_testsuite.sh link_prepare with
#            NC_LINK_BUILD_LIB=1, its units side by side over the allocation's cores; on macOS never built here: the
#            last Apple build's in MOJOLEARN_LIB_DIR) and the program (native_testsuite.sh program) into
#            build/cross-vendor/<column>/ of the tree (outside the results), with the commit it was built at beside it
#            (roles and compare refuse a program of another); the GPU model and driver into gpu.txt.
#            XV_URL (a box): the download base of the GitHub release of the commit's packages: the library is then the
#            released archives' own (NATIVE-SHA256SUMS checked, the headers the commit's), and none is built
#   roles:   XV_ROLES, a comma list of this machine's roles, each `coordinator`, `worker:<I>` or `reference:<R>`;
#            XV_CASES (a comma list of the core's cases, multi_gpu_evidence.mojo `_case_names`: the driver names them), XV_PORT (case C
#            takes ports XV_PORT + 2C and XV_PORT + 2C + 1: the transformer's two Coordinator sessions), XV_WORKERS (2),
#            XV_TIMEOUT (seconds, default 1800: the two machines start at different moments), XV_ADDRESS (the
#            Coordinator's host as a worker here reaches it, default 127.0.0.1: the driver's ssh tunnel). For each case in
#            order, this machine's coordinator and worker roles start together and are waited for (the first that fails
#            stops the others of the case at once, and no later case is started); then its references. Each role's
#            document lands in $MOJOLEARN_RESULTS_DIR/docs/ beside the record path record.json (an earlier attempt's
#            documents there are removed first); every role process ends with the job (trap)
#   compare: XV_DOCS (a directory holding every role's documents of both machines: the driver staged the other
#            machine's there), XV_REFERENCES (2), XV_PLACEMENT, XV_DATE, XV_CROSS (vendors, the default, or rehearsal),
#            XV_TAMPER (yes: worker 1's final digest moved, the compare must FAIL): the core's compare writes
#            $MOJOLEARN_RESULTS_DIR/record.json, the document tools/ops/cross_vendor_once.sh record commits
#
# PARALLEL PLAN: the roles of one case run together (they wait on each other's sockets) and each is serial inside (one
# case on the calling thread: the core verify's rule for lanes that make other states); the cases run one after the
# other because each needs every worker of both machines. The library build in `prepare` spreads its units over the
# allocation's cores (tools/ops/capi_split.py). Nothing else here does work worth splitting.
set -u
RES=${MOJOLEARN_RESULTS_DIR:?cross_vendor_once_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
STEP=${XV_STEP:?XV_STEP is prepare, roles or compare}
COMMIT=${XV_COMMIT:?XV_COMMIT (the commit under test)}
COLUMN=${XV_COLUMN:-gpu}
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TREE" || exit 2
export PATH="/root/.pixi/bin:$PATH"
mkdir -p "$RES/docs" "$RES/logs"
say() { echo "[$(date -u +%H:%M:%S) cross-vendor] $*"; }
command -v sha256sum > /dev/null 2>&1 || sha256sum() { shasum -a 256 "$@"; }
say "job start on $(hostname): $STEP"   # (the command waits for these words: the job runs from here on)
# NO STALE DOCUMENT, whatever stops this step early: a role that dies before writing its document must read as missing to
# the compare, never as the passing document of an earlier attempt in the same results directory
[ "$STEP" != roles ] || { rm -f "$RES/docs"/record.json.joined*.json; rm -rf "$RES/docs"/record.json.checkpoints-worker-*; }
. "$TREE/tools/ops/tree_commit.sh"
. "$TREE/tools/ops/once_packages.sh"
here=$(tree_commit .)
[ -n "$here" ] && [ "$here" = "$COMMIT" ] || { say "the tree holds ${here:-unknown}, not $COMMIT"; exit 2; }
# this machine's column: its GPU's identical library, or the CPU library of a rehearsal
case "$COLUMN" in
    gpu)
        if [ "$(uname -s)" = Darwin ]; then
            # the rehearsal on the orchestrator's laptop: its Apple GPU's Metal library (tools/ops/native_testsuite.sh
            # lib_target: metal on macOS); the real run's compare refuses a vendor other than NVIDIA and AMD
            export NC_LIB_TARGET=${NC_LIB_TARGET:-metal}
        elif command -v nvidia-smi > /dev/null 2>&1; then
            export NC_LIB_TARGET=${NC_LIB_TARGET:-sm_89}
        elif command -v rocm-smi > /dev/null 2>&1; then
            export NC_LIB_TARGET=${NC_LIB_TARGET:-gfx942}
        else
            say "no NVIDIA or AMD GPU on this machine (nvidia-smi, rocm-smi): the cross-vendor test runs on one of each"; exit 2
        fi ;;
    cpu) ;;
    *) say "XV_COLUMN is gpu or cpu, not $COLUMN"; exit 2 ;;
esac
BIN="$TREE/build/cross-vendor/$COLUMN"
PROGRAM="$BIN/cross_vendor_once"
# the program is of the commit it was built at (prepare writes the word beside it), never of an earlier prepare
built() {
    [ -x "$PROGRAM" ] && [ "$(cat "$PROGRAM.commit" 2> /dev/null)" = "$COMMIT" ] && return 0
    say "no $PROGRAM of $COMMIT (it is of $(cat "$PROGRAM.commit" 2> /dev/null || echo 'no commit')): run XV_STEP=prepare for it first"
    return 1
}
word() { printf '%s' "$1" | sed 's/^ *//; s/ *$//; s/[^A-Za-z0-9._-]\{1,\}/_/g'; }
probe() {  # gpu.txt: `gpu <model word>` and `driver <driver word>` (spaces and punctuation as `_`)
    local m="" d=""
    if [ "$COLUMN" = cpu ]; then
        m=none; d=none
    elif [ "$(uname -s)" = Darwin ]; then
        m=$(sysctl -n machdep.cpu.brand_string 2> /dev/null); d="macOS_$(sw_vers -productVersion 2> /dev/null)"
    elif command -v nvidia-smi > /dev/null 2>&1; then
        IFS=, read -r m d < <(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -n 1)
    else
        m=$(rocm-smi --showproductname 2> /dev/null | sed -n 's/.*Card [Ss]eries:[[:space:]]*//p' | head -n 1)
        d=$(cat /sys/module/amdgpu/version 2> /dev/null \
            || rocm-smi --showdriverversion 2> /dev/null | sed -n 's/.*[Dd]river version:[[:space:]]*//p' | head -n 1)
    fi
    printf 'gpu %s\ndriver %s\nhost %s\n' "$(word "${m:-unknown}")" "$(word "${d:-unknown}")" "$(hostname)" > "$RES/gpu.txt"
}
gpu_of() { sed -n 's/^gpu //p' "$RES/gpu.txt"; }
driver_of() { sed -n 's/^driver //p' "$RES/gpu.txt"; }
probe
case "$STEP" in
prepare)
    mkdir -p "$BIN"; rm -f "$PROGRAM" "$PROGRAM.commit"
    # the library is built when missing on a box only: the laptop links the last Apple build's (MOJOLEARN_LIB_DIR) and
    # never starts a whole-library build (its memory does not hold one)
    build_lib=1
    [ "$(uname -s)" != Darwin ] || build_lib=0
    if [ -n "${XV_URL:-}" ]; then
        # THE RELEASED LIBRARY (XV_URL, the header): the core archive and the GPU's vendor archive over it
        [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { say "XV_URL is for the Linux x86-64 boxes"; exit 2; }
        once_url_of_commit "$XV_URL" "$COMMIT" && once_download "$XV_URL" NATIVE-SHA256SUMS manylinux "$BIN/archives" || exit 2
        rm -rf "$BIN/released" && mkdir -p "$BIN/released" || exit 2
        for a in "$BIN"/archives/mojolearn-*.tar.gz; do
            tar -C "$BIN/released" --strip-components=1 -xzf "$a" || { say "$(basename "$a") did not unpack"; exit 2; }
        done
        once_headers "$BIN/released" "$TREE" || exit 2
        rm -rf "$BIN/archives"
        # (the Mojo runtime a program needs stays its compiler's, .pixi, as tools/ops/install_checks.sh unit_mojo links it)
        export MOJOLEARN_LIB_DIR="$BIN/released/lib"
        build_lib=0
    elif [ "$(uname -s)" != Darwin ]; then
        # a directory of this commit's own: a library is built where none is, so one directory for every commit would
        # link an earlier commit's library
        export MOJOLEARN_LIB_DIR=${MOJOLEARN_LIB_DIR:-$BIN/lib-$(printf '%s' "$COMMIT" | cut -c1-12)}
        mkdir -p "$MOJOLEARN_LIB_DIR"
    fi
    NC_LINK_BUILD_LIB=$build_lib bash tools/ops/native_testsuite.sh program "$COLUMN" tests/native/cross_vendor_once.mojo "$PROGRAM" \
        > "$RES/logs/prepare.log" 2>&1
    rc=$?
    [ $rc != 0 ] || printf '%s\n' "$COMMIT" > "$PROGRAM.commit"
    say "prepare ($COLUMN): rc $rc ($(tail -n 1 "$RES/logs/prepare.log")); $(tr '\n' ' ' < "$RES/gpu.txt")"
    exit $rc ;;
roles)
    built || exit 2
    ROLES=${XV_ROLES:?XV_ROLES (coordinator, worker:<I>, reference:<R>)}
    CASES=${XV_CASES:?"XV_CASES (the core's cases, named by tools/ops/cross_vendor_once.sh)"}
    PORT=${XV_PORT:?XV_PORT}
    WORKERS=${XV_WORKERS:-2}
    TIMEOUT=${XV_TIMEOUT:-1800}
    ADDRESS=${XV_ADDRESS:-127.0.0.1}
    case "$TIMEOUT" in ''|*[!0-9]*) say "XV_TIMEOUT is a number of seconds, not $TIMEOUT"; exit 2 ;; esac
    where="gpu=$(gpu_of) driver=$(driver_of)"
    fail=0
    one() {  # <log> <mode words>: the program once, its document beside record.json
        MOJOLEARN_XV_OUT="$RES/docs/record.json" MOJOLEARN_XV_MODE="$2" "$PROGRAM" > "$RES/logs/$1.log" 2>&1
    }
    start() {  # <log> <mode words>: the program once in the background; its pid joins `live` (the subshell execs the
        # program, so the pid IS the program's and a kill reaches it)
        ( export MOJOLEARN_XV_OUT="$RES/docs/record.json" MOJOLEARN_XV_MODE="$2"; exec "$PROGRAM" > "$RES/logs/$1.log" 2>&1 ) &
        live="$live$! "
    }
    # THE ROLES THIS JOB STARTED stop with it on every exit (a cancelled or killed job leaves no role process behind)
    live=" "
    stop_roles() { for p in $live; do kill "$p" 2> /dev/null; done; return 0; }
    trap stop_roles EXIT
    trap 'exit 2' INT TERM HUP
    for case_ in ${CASES//,/ }; do   # one after another: each needs every worker of both machines
        if [ $fail != 0 ]; then
            # the run has failed (the transformer case is the first and required one): this machine starts no later
            # case, so neither machine waits a join timeout for it; the other machine's roles of it end on theirs
            say "case $case_: not started (an earlier case failed on this machine)"
            continue
        fi
        port=$(( PORT + 2 * case_ ))
        live=" "
        for r in ${ROLES//,/ }; do
            case "$r" in
                coordinator) start "case$case_-coordinator" "coordinator case=$case_ port=$port workers=$WORKERS timeout=$TIMEOUT" ;;
                worker:*) start "case$case_-worker-${r#worker:}" "worker case=$case_ port=$port worker=${r#worker:} workers=$WORKERS device=0 address=$ADDRESS timeout=$TIMEOUT $where" ;;
                reference:*) ;;
                *) say "unknown role $r"; exit 2 ;;
            esac
        done
        casefail=0
        # THE WAIT (bash 3.2 has no `wait -n`): every 2 s each role still listed is checked; one that ended is reaped
        # (`wait` returns its status), and the first that FAILED stops this machine's other roles of the case at once
        # (a worker that refused would otherwise leave its Coordinator waiting its whole join timeout)
        while [ -n "${live// /}" ]; do
            for p in $live; do
                if ! kill -0 "$p" 2> /dev/null; then
                    wait "$p" || casefail=1
                    live=${live/ $p / }
                fi
            done
            if [ $casefail != 0 ]; then
                for p in $live; do kill "$p" 2> /dev/null; done
            fi
            [ -z "${live// /}" ] || sleep 2
        done
        [ $casefail = 0 ] || fail=1
        say "case $case_: $( [ $casefail = 0 ] && echo done || echo 'a role failed, the others of this machine were stopped (logs/)')"
    done
    live=" "
    for r in ${ROLES//,/ }; do
        case "$r" in
            reference:*) for case_ in ${CASES//,/ }; do
                    one "case$case_-reference-${r#reference:}" "reference case=$case_ index=${r#reference:} $where" || fail=1
                done ;;
        esac
    done
    exit $fail ;;
compare)
    built || exit 2
    DOCS=${XV_DOCS:?"XV_DOCS (every role's documents of both machines)"}
    CROSS=${XV_CROSS:-vendors}
    case "$CROSS" in vendors|rehearsal) ;; *) say "XV_CROSS is vendors or rehearsal, not $CROSS"; exit 2 ;; esac
    TAMPER=""
    case "${XV_TAMPER:-}" in yes) TAMPER=" tamper=yes" ;; '') ;; *) say "XV_TAMPER is yes or unset"; exit 2 ;; esac
    # the role documents only (each worker's checkpoint directory, record.json.checkpoints-worker-<I>, stays where it is),
    # over none of an earlier compare in the same results directory
    rm -f "$RES/docs"/record.json.joined*.json "$RES/docs/record.json" "$RES/record.json"
    cp "$DOCS"/record.json.joined*.json "$RES/docs/" 2> /dev/null || { say "no role documents in $DOCS"; exit 2; }
    MOJOLEARN_XV_OUT="$RES/docs/record.json" MOJOLEARN_XV_MODE="compare workers=${XV_WORKERS:-2} references=${XV_REFERENCES:-2} cross=$CROSS$TAMPER placement=${XV_PLACEMENT:-unnamed} commit=$COMMIT date=${XV_DATE:-$(date -u +%Y-%m-%dT%H:%MZ)}" \
        "$PROGRAM" > "$RES/logs/compare.log" 2>&1
    rc=$?
    cp "$RES/docs/record.json" "$RES/record.json" 2> /dev/null
    say "compare ($CROSS${TAMPER:+, tampered}): rc $rc; $(grep -o '"status": "[A-Z]*"' "$RES/record.json" 2> /dev/null | tail -n 1)"
    exit $rc ;;
*) say "XV_STEP is prepare, roles or compare, not $STEP"; exit 2 ;;
esac
