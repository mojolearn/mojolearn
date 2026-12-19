#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/cross_vendor_once.sh -- THE ONE-TIME CROSS-VENDOR TEST, the orchestrator's command (lane w507, 2026-12-19;
# Andrew: "a MULTI VENDOR GPU check one time ad hoc not rerun on every release with evidence stored"). One model is
# trained by a worker on an NVIDIA GPU and a worker on an AMD GPU AT THE SAME TIME, joined over the network to one
# Coordinator, and every worker's state, and each machine's one-process run, must equal the one-device, one-process run
# bit for bit (`identical`). Every role and the verdict are the core's (src/core/multi_gpu_evidence.mojo, through the C
# function, started by tests/native/cross_vendor_once.mojo); this script only starts the box jobs, holds the ssh tunnel
# that joins the two machines, moves the role documents and copies the core's record into the repository. It is run
# on request, never by a release. Procedure and the record: docs/verification/CROSS_VENDOR_ONCE.md.
#
# IT RENTS NOTHING. The two machines are the ones the box tools already hold: the shared NVIDIA pod
# (tools/nvidia_central.sh; `up` is the orchestrator's, MOJOLEARN_ORCHESTRATOR=1) and the AMD droplet
# (tools/do_amd_steward.sh up). A missing one is said with the command that brings it up, and this script stops.
# No Apple machine is used or created.
#
#   cross_vendor_once.sh plan                                  what each step does, nothing run
#   cross_vendor_once.sh prepare <commit> <worktree> [--lane L]
#       the NVIDIA pod's lane tree synced to <worktree> (a clean checkout of <commit>), the droplet updated to <commit>
#       (pushed); on each a box job builds that machine's identical library (when missing) and the program. Prints the
#       two job ids and ends (the builds take a while: run `train` when both are green)
#   cross_vendor_once.sh train <commit> [--lane L] [--port P] [--wait-min M]
#       the tunnel (this Mac forwards the pod's Coordinator ports P and P+1 to the droplet's 127.0.0.1), then at once:
#       on the pod the Coordinator and worker 0 and reference 0, on the droplet worker 1 and reference 1; waits for both
#       (at most M minutes, default 90), closes the tunnel, stages the droplet's role documents on the pod, and submits
#       the compare on the pod. Prints its job id
#   cross_vendor_once.sh record <commit> --tag <compare job tag>
#       the compare's record fetched and copied, unchanged, to docs/verification/cross-vendor-training.json of this
#       checkout (refused unless it is the core's cross-vendor record of <commit> with status PASS: the repository holds
#       passing evidence only); the orchestrator commits it
#
# PARALLEL PLAN: the two machines work at the same time (that is the test); each machine's job runs its roles as its own
# PARALLEL PLAN says (tools/ops/cross_vendor_once_job.sh). This script waits on them and does no work of its own.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
LANE=xvendor
PORT=47310
WAIT_MIN=90
JOB=tools/ops/cross_vendor_once_job.sh
EV="${MOJOLEARN_EVIDENCE:-$HOME/mojolearn-evidence}/cross-vendor"
RECORD=docs/verification/cross-vendor-training.json
die() { echo "cross_vendor_once: $*" >&2; exit 2; }
say() { echo "[$(date -u +%H:%M:%S) cross-vendor] $*"; }
cmd=${1:-plan}; shift || true
commit=""; worktree=""; tag=""
pos=()
while [ $# -gt 0 ]; do
    case "$1" in
        --lane) LANE=${2:?--lane L}; shift 2 ;;
        --port) PORT=${2:?--port P}; shift 2 ;;
        --wait-min) WAIT_MIN=${2:?--wait-min M}; shift 2 ;;
        --tag) tag=${2:?--tag T}; shift 2 ;;
        -*) die "unknown option $1" ;;
        *) pos+=("$1"); shift ;;
    esac
done
commit=${pos[0]:-}; worktree=${pos[1]:-}
case "$PORT" in ''|*[!0-9]*) die "--port is a number" ;; esac
full() { git rev-parse "$1^{commit}" 2> /dev/null || die "no commit $1 here"; }
machines() {  # the two machines' ssh words, or stop naming the command that brings one up (this script rents nothing)
    NV=$(bash tools/nvidia_central.sh ssh-target "$LANE" 2> /dev/null) \
        || die "no NVIDIA pod for lane $LANE: the orchestrator brings one up (MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up) and syncs the lane (prepare)"
    AMD=$(bash tools/do_amd_steward.sh ssh-target 2> /dev/null) \
        || die "no AMD droplet: the orchestrator brings it up (tools/do_amd_steward.sh up)"
}
nv_job() {  # <results dir> <env words...>: one job on the pod; prints its id
    local res=$1; shift
    local args=()
    for e in "$@"; do args+=(--env "$e"); done
    bash tools/nvidia_central.sh submit "$LANE" --note "cross-vendor once" --results "$res" "${args[@]}" "$JOB" 2>&1 \
        | tee -a "$EV/$C12/submit.log" | grep -o -m 1 '\bnvc[0-9]*-[0-9]*\b'
}
case "$cmd" in
plan)
    sed -n '/^#   cross_vendor_once.sh plan/,/^# PARALLEL PLAN/p' "$0" | sed 's/^# \{0,1\}//'
    exit 0 ;;
prepare)
    [ -n "$commit" ] && [ -n "$worktree" ] || die "prepare <commit> <worktree>"
    C=$(full "$commit"); C12=${C:0:12}; mkdir -p "$EV/$C12"
    [ "$(git -C "$worktree" rev-parse HEAD 2> /dev/null)" = "$C" ] && [ -z "$(git -C "$worktree" status --porcelain --untracked-files=no)" ] \
        || die "$worktree is not a clean checkout of $C12"
    git branch -r --contains "$C" 2> /dev/null | grep -q . || die "$C12 is on no pushed branch (the droplet updates to a pushed commit)"
    machines
    bash tools/nvidia_central.sh sync "$LANE" "$worktree" > "$EV/$C12/sync.log" 2>&1 || die "the pod's sync failed ($EV/$C12/sync.log)"
    bash tools/do_amd_steward.sh update "$C" > "$EV/$C12/update.log" 2>&1 || die "the droplet's update failed ($EV/$C12/update.log)"
    nvid=$(nv_job "box-out/xv-prepare-$C12" "XV_STEP=prepare" "XV_COMMIT=$C") || die "the pod's prepare job was not queued ($EV/$C12/submit.log)"
    say "NVIDIA prepare job $nvid queued"
    bash tools/do_amd_steward.sh run "xv-prepare-$C12" "box-out/xv-prepare-$C12" \
        "XV_STEP=prepare XV_COMMIT=$C bash $JOB" > "$EV/$C12/amd-prepare.log" 2>&1 &
    say "AMD prepare started (its run holds the ssh to its end: $EV/$C12/amd-prepare.log); run train when both are green"
    exit 0 ;;
train)
    [ -n "$commit" ] || die "train <commit>"
    C=$(full "$commit"); C12=${C:0:12}; mkdir -p "$EV/$C12"
    machines
    # THE TUNNEL: the droplet's 127.0.0.1:P and P+1 reach the pod's Coordinator through this Mac (neither machine opens
    # a port to the internet); closed on every exit
    tunnels=()
    for p in "$PORT" "$(( PORT + 1 ))"; do
        # shellcheck disable=SC2086
        ssh $NV -o ExitOnForwardFailure=yes -N -L "$p:127.0.0.1:$p" > "$EV/$C12/tunnel-nv-$p.log" 2>&1 & tunnels+=($!)
        # shellcheck disable=SC2086
        ssh $AMD -o ExitOnForwardFailure=yes -N -R "$p:127.0.0.1:$p" > "$EV/$C12/tunnel-amd-$p.log" 2>&1 & tunnels+=($!)
    done
    trap 'kill "${tunnels[@]}" 2> /dev/null' EXIT
    sleep 5
    for t in "${tunnels[@]}"; do kill -0 "$t" 2> /dev/null || die "a tunnel did not open ($EV/$C12/tunnel-*.log)"; done
    nvres="box-out/xv-roles-$C12"
    nvid=$(nv_job "$nvres" "XV_STEP=roles" "XV_COMMIT=$C" "XV_ROLES=coordinator,worker:0,reference:0" "XV_PORT=$PORT") \
        || die "the pod's roles job was not queued ($EV/$C12/submit.log)"
    say "NVIDIA roles job $nvid queued"
    bash tools/do_amd_steward.sh run "xv-roles-$C12" "box-out/xv-roles-$C12" \
        "XV_STEP=roles XV_COMMIT=$C XV_ROLES=worker:1,reference:1 XV_PORT=$PORT bash $JOB" \
        > "$EV/$C12/amd-roles.log" 2>&1 & amd=$!
    deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
    while kill -0 "$amd" 2> /dev/null || bash tools/nvidia_central.sh status "$nvid" 2> /dev/null | grep -q -i 'queued\|running\|starting'; do
        [ "$(date +%s)" -lt "$deadline" ] || die "the roles did not end within $WAIT_MIN minutes (nvidia $nvid, $EV/$C12/amd-roles.log)"
        sleep 30
    done
    kill "${tunnels[@]}" 2> /dev/null
    say "both machines' roles ended: $(bash tools/nvidia_central.sh status "$nvid" 2> /dev/null | tail -n 1); AMD: $(tail -n 1 "$EV/$C12/amd-roles.log")"
    # the droplet's role documents onto the pod, beside the pod's own, for the compare
    amdtag=$(ls -1t "${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}" 2> /dev/null | grep -m 1 "^xv-roles-$C12") \
        || die "no persisted AMD roles job xv-roles-$C12"
    rm -rf "$EV/$C12/amd-roles"
    python3 tools/box_persist.py fetch --tag "$amdtag" --dest "$EV/$C12/amd-roles" --extract > "$EV/$C12/amd-fetch.log" 2>&1 \
        || die "the AMD roles' results did not fetch ($EV/$C12/amd-fetch.log)"
    docs=$(find "$EV/$C12/amd-roles" -type d -name docs | head -n 1)
    [ -n "$docs" ] || die "the AMD roles left no docs/ ($EV/$C12/amd-roles)"
    stage="/root/mojolearn-$LANE/box-out/xv-docs-$C12"
    # shellcheck disable=SC2086
    tar -C "$docs" -cf - . | ssh $NV "rm -rf $stage && mkdir -p $stage && tar -C $stage -xf - && cp /root/mojolearn-$LANE/$nvres/docs/record.json.joined* $stage/" \
        || die "the role documents could not be staged on the pod"
    cmpid=$(nv_job "box-out/xv-compare-$C12" "XV_STEP=compare" "XV_COMMIT=$C" "XV_DOCS=$stage" "XV_PLACEMENT=nvidia-$LANE+amd-droplet" \
        "XV_DATE=$(date -u +%Y-%m-%d)") || die "the compare was not queued ($EV/$C12/submit.log)"
    say "compare job $cmpid queued; when it ends: tools/ops/cross_vendor_once.sh record $C12 --tag <its tag>"
    exit 0 ;;
record)
    [ -n "$commit" ] && [ -n "$tag" ] || die "record <commit> --tag <compare job tag>"
    C=$(full "$commit"); C12=${C:0:12}; mkdir -p "$EV/$C12"
    rm -rf "$EV/$C12/compare"
    python3 tools/box_persist.py fetch --tag "$tag" --dest "$EV/$C12/compare" --extract > "$EV/$C12/compare-fetch.log" 2>&1 \
        || die "the compare's results did not fetch ($EV/$C12/compare-fetch.log)"
    rec=$(find "$EV/$C12/compare" -name record.json -not -path '*/docs/*' | head -n 1)
    [ -n "$rec" ] || die "the compare left no record.json ($EV/$C12/compare)"
    grep -q '"format": "mojolearn-cross-vendor-training/1"' "$rec" || die "$rec is not the core's cross-vendor record"
    grep -q '"form": "cross-vendor"' "$rec" || die "$rec is not of the cross-vendor form (cross=vendors)"
    grep -q "\"commit\": \"$C\"" "$rec" || die "$rec is not of commit $C12"
    [ "$(grep -o '"status": "[A-Z]*"' "$rec" | tail -n 1)" = '"status": "PASS"' ] \
        || die "$rec does not say PASS: its cases name why; the repository holds passing evidence only (kept in $EV/$C12)"
    mkdir -p "$(dirname "$RECORD")"
    cp "$rec" "$RECORD"
    say "$RECORD written from $tag (the core's record, unchanged); commit it"
    exit 0 ;;
*) die "plan | prepare <commit> <worktree> | train <commit> | record <commit> --tag T" ;;
esac
