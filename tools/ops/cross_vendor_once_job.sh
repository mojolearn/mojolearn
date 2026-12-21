#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/cross_vendor_once_job.sh -- THE ONE-TIME CROSS-VENDOR TEST, ONE MACHINE'S PART (lane w507, 2026-12-19; lane
# w604, 2026-12-21; Andrew: "a MULTI VENDOR GPU check one time ad hoc not rerun on every release with evidence stored",
# "it should be for transformer training"). A box job: it is submitted by tools/ops/cross_vendor_once.sh through
# tools/nvidia_central.sh submit (NVIDIA) or tools/do_amd_steward.sh run (AMD), so its results persist to R2 from the
# box (tools/box_persist_run.sh); `cross_vendor_once.sh rehearse` runs it on one machine with XV_COLUMN=cpu. It rents
# nothing, starts no other machine and computes nothing itself: every role is the core's
# (src/core/multi_gpu_evidence.mojo, through the library's C function, started by tests/native/cross_vendor_once.mojo).
# Never run by a release. docs/verification/CROSS_VENDOR_ONCE.md is the procedure.
#
#   env XV_STEP     prepare | roles | compare
#       XV_COMMIT   the commit under test: the tree must be it (tools/ops/tree_commit.sh)
#       XV_COLUMN   gpu (default: this machine's NVIDIA or AMD GPU library) | cpu (the CPU library: the rehearsal)
#   prepare: this machine's identical C library of its column (on gpu NC_LIB_TARGET: sm_89 on the L40S, gfx942 on the
#            MI300X; built when missing, tools/ops/native_testsuite.sh link_prepare with NC_LINK_BUILD_LIB=1, its units
#            side by side over the allocation's cores) and the program (native_testsuite.sh program) into
#            build/cross-vendor/<column>/ of the tree (outside the results); the GPU model and driver into gpu.txt
#   roles:   XV_ROLES, a comma list of this machine's roles, each `coordinator`, `worker:<I>` or `reference:<R>`;
#            XV_CASES (a comma list of the core's cases, multi_gpu_evidence.mojo `_case_names`: the driver names them), XV_PORT (case C
#            takes ports XV_PORT + 2C and XV_PORT + 2C + 1: the transformer's two Coordinator sessions), XV_WORKERS (2),
#            XV_TIMEOUT (seconds, default 1800: the two machines start at different moments), XV_ADDRESS (the
#            Coordinator's host as a worker here reaches it, default 127.0.0.1: the driver's ssh tunnel). For each case in
#            order, this machine's coordinator and worker roles start together and are waited for; then its references.
#            Each role's document lands in $MOJOLEARN_RESULTS_DIR/docs/ beside the record path record.json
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
. "$TREE/tools/ops/tree_commit.sh"
here=$(tree_commit .)
[ "${here#"$COMMIT"}" != "$here" ] || [ "${COMMIT#"$here"}" != "$COMMIT" ] \
    || { say "the tree holds ${here:-unknown}, not $COMMIT"; exit 2; }
# this machine's column: its GPU's identical library, or the CPU library of a rehearsal
case "$COLUMN" in
    gpu)
        if command -v nvidia-smi > /dev/null 2>&1; then
            export NC_LIB_TARGET=${NC_LIB_TARGET:-sm_89}
        elif command -v rocm-smi > /dev/null 2>&1; then
            export NC_LIB_TARGET=${NC_LIB_TARGET:-gfx942}
        else
            say "no NVIDIA or AMD GPU on this machine (nvidia-smi, rocm-smi): the cross-vendor test runs on one of each (XV_COLUMN=cpu is the rehearsal)"; exit 2
        fi ;;
    cpu) ;;
    *) say "XV_COLUMN is gpu or cpu, not $COLUMN"; exit 2 ;;
esac
BIN="$TREE/build/cross-vendor/$COLUMN"
PROGRAM="$BIN/cross_vendor_once"
word() { printf '%s' "$1" | sed 's/^ *//; s/ *$//; s/[^A-Za-z0-9._-]\{1,\}/_/g'; }
probe() {  # gpu.txt: `gpu <model word>` and `driver <driver word>` (spaces and punctuation as `_`)
    local m="" d=""
    if [ "$COLUMN" = cpu ]; then
        m=none; d=none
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
    mkdir -p "$BIN"
    NC_LINK_BUILD_LIB=1 bash tools/ops/native_testsuite.sh program "$COLUMN" tests/native/cross_vendor_once.mojo "$PROGRAM" \
        > "$RES/logs/prepare.log" 2>&1
    rc=$?
    say "prepare ($COLUMN): rc $rc ($(tail -n 1 "$RES/logs/prepare.log")); $(tr '\n' ' ' < "$RES/gpu.txt")"
    exit $rc ;;
roles)
    [ -x "$PROGRAM" ] || { say "no $PROGRAM: run XV_STEP=prepare for $COMMIT first"; exit 2; }
    ROLES=${XV_ROLES:?XV_ROLES (coordinator, worker:<I>, reference:<R>)}
    CASES=${XV_CASES:?XV_CASES (the core's cases, named by tools/ops/cross_vendor_once.sh)}
    PORT=${XV_PORT:?XV_PORT}
    WORKERS=${XV_WORKERS:-2}
    TIMEOUT=${XV_TIMEOUT:-1800}
    ADDRESS=${XV_ADDRESS:-127.0.0.1}
    where="gpu=$(gpu_of) driver=$(driver_of)"
    fail=0
    one() {  # <log> <mode words>: the program once, its document beside record.json
        MOJOLEARN_XV_OUT="$RES/docs/record.json" MOJOLEARN_XV_MODE="$2" "$PROGRAM" > "$RES/logs/$1.log" 2>&1
    }
    for case_ in ${CASES//,/ }; do   # one after another: each needs every worker of both machines
        port=$(( PORT + 2 * case_ ))
        pids=()
        for r in ${ROLES//,/ }; do
            case "$r" in
                coordinator) one "case$case_-coordinator" "coordinator case=$case_ port=$port workers=$WORKERS timeout=$TIMEOUT" & pids+=($!) ;;
                worker:*) one "case$case_-worker-${r#worker:}" "worker case=$case_ port=$port worker=${r#worker:} workers=$WORKERS device=0 address=$ADDRESS timeout=$TIMEOUT $where" & pids+=($!) ;;
                reference:*) ;;
                *) say "unknown role $r"; exit 2 ;;
            esac
        done
        casefail=0
        # (the bash 3.2 form of an array that may be empty under set -u: a references-only machine starts none here)
        for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || casefail=1; done
        [ $casefail = 0 ] || fail=1
        say "case $case_: $( [ $casefail = 0 ] && echo done || echo 'a role failed (logs/)')"
    done
    for r in ${ROLES//,/ }; do
        case "$r" in
            reference:*) for case_ in ${CASES//,/ }; do
                    one "case$case_-reference-${r#reference:}" "reference case=$case_ index=${r#reference:} $where" || fail=1
                done ;;
        esac
    done
    exit $fail ;;
compare)
    [ -x "$PROGRAM" ] || { say "no $PROGRAM: run XV_STEP=prepare for $COMMIT first"; exit 2; }
    DOCS=${XV_DOCS:?XV_DOCS (every role's documents of both machines)}
    CROSS=${XV_CROSS:-vendors}
    case "$CROSS" in vendors|rehearsal) ;; *) say "XV_CROSS is vendors or rehearsal, not $CROSS"; exit 2 ;; esac
    TAMPER=""
    case "${XV_TAMPER:-}" in yes) TAMPER=" tamper=yes" ;; '') ;; *) say "XV_TAMPER is yes or unset"; exit 2 ;; esac
    # the role documents only (each worker's checkpoint directory, record.json.checkpoints-worker-<I>, stays where it is)
    cp "$DOCS"/record.json.joined*.json "$RES/docs/" 2> /dev/null || { say "no role documents in $DOCS"; exit 2; }
    MOJOLEARN_XV_OUT="$RES/docs/record.json" MOJOLEARN_XV_MODE="compare workers=${XV_WORKERS:-2} references=${XV_REFERENCES:-2} cross=$CROSS$TAMPER placement=${XV_PLACEMENT:-unnamed} commit=$COMMIT date=${XV_DATE:-$(date -u +%Y-%m-%dT%H:%MZ)}" \
        "$PROGRAM" > "$RES/logs/compare.log" 2>&1
    rc=$?
    cp "$RES/docs/record.json" "$RES/record.json" 2> /dev/null
    say "compare ($CROSS${TAMPER:+, tampered}): rc $rc; $(grep -o '"status": "[A-Z]*"' "$RES/record.json" 2> /dev/null | tail -n 1)"
    exit $rc ;;
*) say "XV_STEP is prepare, roles or compare, not $STEP"; exit 2 ;;
esac
