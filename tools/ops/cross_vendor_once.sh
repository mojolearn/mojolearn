#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE JOINT AMD + NVIDIA TEST (two GPUs of DIFFERENT vendors, AT THE SAME TIME, training ONE model).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-vendor-training.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-19 and 2026-12-23.)
# ============================================================================================================
# tools/ops/cross_vendor_once.sh -- THE ONE-TIME CROSS-VENDOR TEST, the orchestrator's command (lane w507, 2026-12-19;
# lane w604, 2026-12-21; Andrew: "a MULTI VENDOR GPU check one time ad hoc not rerun on every release with evidence
# stored", "for running amd and nvidia at same time", "it should be for transformer training"). One causal transformer
# language model is trained by a worker on an NVIDIA GPU and a worker on an AMD GPU AT THE SAME TIME, joined over the
# network to one Coordinator, and after every step and at the end both workers' states and each machine's one-process
# run must be equal bit for bit (`identical`); the compare checks the two vendors (NVIDIA and AMD, as each library
# reports the vendor it was compiled for) and, on the Coordinator's own clock, that every round received both workers
# (at the same time: the two machines' clocks are never compared with each other). Every role and the verdict are the
# core's (src/core/multi_gpu_evidence.mojo and src/core/multi_gpu_verdict.mojo, through the C function, started by
# tests/native/cross_vendor_once.mojo); this script only starts the jobs, holds the ssh tunnel that joins the two
# machines, moves the role documents and copies the core's record into the repository. It is run on request, never by
# a release, a verify lane, a box tier or CI. Procedure and the record: docs/verification/CROSS_VENDOR_ONCE.md.
#
# IT RENTS NOTHING. The two machines are the ones the box tools already hold: the shared NVIDIA pod
# (tools/nvidia_central.sh; `up` is the orchestrator's, MOJOLEARN_ORCHESTRATOR=1) and the AMD droplet
# (tools/do_amd_steward.sh up). A missing one is said with the command that brings it up, and this script stops.
# No Apple machine is used or created.
#
#   cross_vendor_once.sh plan                                  what each step does, nothing run
#   cross_vendor_once.sh rehearse [--column cpu|gpu] [--port P] [--timeout S]
#       THIS machine, rents nothing: the program built against this tree's library of the column (MOJOLEARN_LIB_DIR;
#       built when missing except on macOS, where it is the last Apple build's), then the Coordinator, both workers
#       (two processes on the one device 0) and both references of every case as separate processes over 127.0.0.1,
#       then the compare with cross=rehearsal (equal vendors accepted) and once more with tamper=yes, which must FAIL.
#       THE REQUIRED REHEARSAL IS --column gpu (the default): the transformer's training session is GPU code, so only
#       a GPU rehearses it, and the rehearsal passes only when the transformer case is a MATCH.
#       On the orchestrator's laptop that is its Apple GPU, the Metal library:
#         MOJOLEARN_LIB_DIR=<the Apple build's library directory> tools/ops/cross_vendor_once.sh rehearse
#       --column cpu rehearses the DistributedProgram cases only (the transformer reads NOT_ON_COLUMN) and ends with
#       status 3: it is never sufficient before the rented run. Writes no repository record; its results are in
#       $MOJOLEARN_RESULTS_DIR or ~/mojolearn-evidence/cross-vendor/rehearsal-<commit>/
#   cross_vendor_once.sh prepare <commit> <worktree> [--url U] [--lane L]
#       the NVIDIA pod's lane tree synced to <worktree> (a clean checkout of <commit>), the droplet updated to <commit>
#       (pushed); on each a box job takes that machine's identical library and builds the program against it. The library:
#       with --url (the download base of the GitHub release of <commit>'s packages, as cross_language_once.sh run takes
#       it) the released archives' own, minutes; without it, built there from source (its units from the unit store on
#       the pod, all of them on the droplet: hours). Prints the pod's job id and ends: run `train` when both are green
#   cross_vendor_once.sh train <commit> [--lane L] [--port P] [--wait-min M] [--timeout S]
#       the tunnel (this Mac forwards the pod's Coordinator ports P .. P+5, two per case, to the droplet's 127.0.0.1),
#       then the pod's job (the Coordinator, worker 0, reference 0) and, the moment the pod runs it (not while it is
#       queued behind another job), the droplet's (worker 1, reference 1): the two GPUs train together. Each role's
#       join timeout is S seconds (default 1800): a machine whose peer failed or never joined stops on it, and the
#       compare says why. Waits for both (at most M minutes, default 90), closes the tunnel, stages the droplet's role
#       documents on the pod, and submits the compare on the pod. Prints its job id
#   cross_vendor_once.sh record <commit> --tag <compare job tag>
#       the compare's record fetched and copied, unchanged, to docs/verification/cross-vendor-training.json of this
#       checkout (refused unless it is the core's cross-vendor record of <commit> with its transformer case a MATCH and
#       status PASS: the repository holds passing evidence only); the orchestrator commits it
#
# PARALLEL PLAN: the two machines work at the same time (that is the test); each machine's job runs its roles as its own
# PARALLEL PLAN says (tools/ops/cross_vendor_once_job.sh). This script waits on them and does no work of its own.
set -u
CALLER=$PWD   # (a relative worktree on the command line is the caller's, not the checkout's)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
. tools/ops/once_packages.sh
. tools/ops/once_driver.sh
LANE=xvendor
PORT=47310
WAIT_MIN=90
COLUMN=gpu
TIMEOUT=""
JOB=tools/ops/cross_vendor_once_job.sh
# the core's cases, in its `case=` order (src/core/multi_gpu_evidence.mojo `_case_names`: the transformer, then the two
# DistributedProgram lanes), a comma list (a box job's --env value has no spaces); each takes two ports from P + 2 * case
CASES="0,1,2"
NPORTS=6
EV="${MOJOLEARN_EVIDENCE:-$HOME/mojolearn-evidence}/cross-vendor"
RECORD=docs/verification/cross-vendor-training.json
die() { echo "cross_vendor_once: $*" >&2; exit 2; }
say() { echo "[$(date -u +%H:%M:%S) cross-vendor] $*"; }
cmd=${1:-plan}; shift || true
commit=""; worktree=""; tag=""; url=""
pos=()
while [ $# -gt 0 ]; do
    case "$1" in
        --lane) LANE=${2:?--lane L}; shift 2 ;;
        --port) PORT=${2:?--port P}; shift 2 ;;
        --wait-min) WAIT_MIN=${2:?--wait-min M}; shift 2 ;;
        --tag) tag=${2:?--tag T}; shift 2 ;;
        --column) COLUMN=${2:?--column cpu|gpu}; shift 2 ;;
        --timeout) TIMEOUT=${2:?--timeout S}; shift 2 ;;
        --url) url=${2:?--url U}; shift 2 ;;
        -*) die "unknown option $1" ;;
        *) pos+=("$1"); shift ;;
    esac
done
commit=${pos[0]:-}; worktree=${pos[1]:-}
case "$worktree" in ''|/*) ;; *) worktree="$CALLER/$worktree" ;; esac
case "$url" in ''|https://*) ;; *) die "--url is the https download base of a GitHub release" ;; esac
case "$PORT" in ''|*[!0-9]*) die "--port is a number" ;; esac
[ "$PORT" -ge 1024 ] && [ "$PORT" -le $(( 65535 - NPORTS )) ] || die "--port is 1024 .. $(( 65535 - NPORTS )) (the cases take $NPORTS ports from it)"
case "$WAIT_MIN" in ''|*[!0-9]*) die "--wait-min is a number of minutes" ;; esac
case "$COLUMN" in cpu|gpu) ;; *) die "--column is cpu or gpu" ;; esac
case "$TIMEOUT" in '') ;; *[!0-9]*) die "--timeout is a number of seconds" ;; *) [ "$TIMEOUT" -ge 60 ] || die "--timeout is 60 seconds or more" ;; esac
first_verdict() {  # <record.json>: the verdict of its first case (the transformer: `_case_names` order), or "none"
    local v
    v=$(grep -o '"verdict": "[A-Z_]*"' "$1" 2> /dev/null | head -n 1 | sed 's/.*: "//; s/"//')
    echo "${v:-none}"
}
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
    # (the id is the submit's last line; its progress lines before it name other things)
    bash tools/nvidia_central.sh submit "$LANE" --note "cross-vendor once" --results "$res" "${args[@]}" "$JOB" \
        > "$EV/$C12/submit.log" 2>&1 || return 1
    grep -E '^nvc[0-9]+-[0-9]+$' "$EV/$C12/submit.log" | tail -n 1 | grep .
}
status_of() {  # <record.json>: its last status word, or "none"
    local s
    s=$(grep -o '"status": "[A-Z]*"' "$1" 2> /dev/null | tail -n 1 | sed 's/.*: "//; s/"//')
    echo "${s:-none}"
}
case "$cmd" in
plan)
    sed -n '/^#   cross_vendor_once.sh plan/,/^# PARALLEL PLAN/p' "$0" | sed 's/^# \{0,1\}//'
    exit 0 ;;
rehearse)
    # ONE machine, now: every role a separate process over 127.0.0.1, the compare with cross=rehearsal; no box, no tunnel
    # and no repository record. The roles' own join timeout (--timeout, 600 s here) ends any role whose peer failed.
    rt=${TIMEOUT:-600}
    . tools/ops/tree_commit.sh
    C=$(tree_commit .)
    [ -n "$C" ] || die "rehearse runs in a git tree (its commit is the record's)"
    C12=${C:0:12}
    R="${MOJOLEARN_RESULTS_DIR:-$EV/rehearsal-$C12}"
    rm -rf "$R/prepare" "$R/roles" "$R/compare" "$R/tamper"
    mkdir -p "$R" || die "cannot make $R"
    job() {  # <results dir> <env words...>: this machine's part, the box job's own script
        local dir=$1; shift
        env MOJOLEARN_RESULTS_DIR="$dir" XV_COMMIT="$C" XV_COLUMN="$COLUMN" "$@" bash "$JOB"
    }
    say "rehearsal of $C12 on $(hostname), the $COLUMN library, ports $PORT .. $(( PORT + NPORTS - 1 )); results $R"
    job "$R/prepare" XV_STEP=prepare > "$R/prepare.out" 2>&1 \
        || die "the program did not build ($R/prepare.out, $R/prepare/logs/prepare.log)"
    job "$R/roles" XV_STEP=roles XV_CASES="$CASES" XV_PORT="$PORT" XV_TIMEOUT="$rt" \
        XV_ROLES=coordinator,worker:0,worker:1,reference:0,reference:1 > "$R/roles.out" 2>&1
    roles_rc=$?
    say "roles: rc $roles_rc ($(tail -n 1 "$R/roles.out"))"
    job "$R/compare" XV_STEP=compare XV_DOCS="$R/roles/docs" XV_CROSS=rehearsal XV_PLACEMENT="rehearsal-$COLUMN" \
        > "$R/compare.out" 2>&1
    job "$R/tamper" XV_STEP=compare XV_DOCS="$R/roles/docs" XV_CROSS=rehearsal XV_TAMPER=yes \
        XV_PLACEMENT="rehearsal-$COLUMN" > "$R/tamper.out" 2>&1
    plain=$(status_of "$R/compare/record.json"); tampered=$(status_of "$R/tamper/record.json")
    say "compare: $plain ($(grep -o '"verdict": "[A-Z_]*"' "$R/compare/record.json" 2> /dev/null | sed 's/.*: //' | tr -d '"' | tr '\n' ' ')); tampered compare: $tampered"
    [ "$plain" = PASS ] || die "the rehearsal's compare says $plain: its cases name why ($R/compare/record.json, logs in $R/roles/logs)"
    [ "$tampered" = FAIL ] || die "the tampered compare says $tampered, not FAIL: the compare cannot see a changed digest ($R/tamper/record.json)"
    lm=$(first_verdict "$R/compare/record.json")
    if [ "$COLUMN" = cpu ]; then
        # the transformer's training session is GPU code: a CPU rehearsal never ran it (NOT_ON_COLUMN)
        say "CPU rehearsal: the DistributedProgram cases, the roles, the sockets, the digests and the same-time check work; the transformer case is $lm (not run). NOT SUFFICIENT before the rented run: rehearse --column gpu (the transformer case must be a MATCH)"
        exit 3
    fi
    [ "$lm" = MATCH ] || die "the transformer case is $lm, not MATCH, on this GPU: the rented run would not pass ($R/compare/record.json, logs in $R/roles/logs)"
    say "rehearsal PASS on this GPU: the transformer case and the DistributedProgram cases MATCH; the roles, the sockets, the digests, the checkpoint and continue, and the same-time check work; no repository record is written"
    exit 0 ;;
prepare)
    [ -n "$commit" ] && [ -n "$worktree" ] || die "prepare <commit> <worktree>"
    C=$(full "$commit") || exit 2   # (`full`'s die ends only its command substitution)
    C12=${C:0:12}; mkdir -p "$EV/$C12"
    [ "$(git -C "$worktree" rev-parse HEAD 2> /dev/null)" = "$C" ] && [ -z "$(git -C "$worktree" status --porcelain --untracked-files=no)" ] \
        || die "$worktree is not a clean checkout of $C12"
    git branch -r --contains "$C" 2> /dev/null | grep -q . || die "$C12 is on no pushed branch (the droplet updates to a pushed commit)"
    [ -z "$url" ] || once_url_of_commit "$url" "$C" || die "$url is not the download base of $C12's packages"
    bash tools/do_amd_steward.sh ssh-target > /dev/null 2>&1 || die "no AMD droplet: the orchestrator brings it up (tools/do_amd_steward.sh up)"
    # (the sync is what gives the lane its pod, so no question about the lane's pod comes before it)
    bash tools/nvidia_central.sh sync "$LANE" "$worktree" > "$EV/$C12/sync.log" 2>&1 \
        || die "the pod's sync failed ($EV/$C12/sync.log: $(tail -n 1 "$EV/$C12/sync.log")); with no pod up the orchestrator brings one up (MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up)"
    bash tools/do_amd_steward.sh update "$C" > "$EV/$C12/update.log" 2>&1 || die "the droplet's update failed ($EV/$C12/update.log)"
    nvid=$(nv_job "box-out/xv-prepare-$C12" "XV_STEP=prepare" "XV_COMMIT=$C" ${url:+"XV_URL=$url"}) \
        || die "the pod's prepare job was not queued ($EV/$C12/submit.log: $(tail -n 1 "$EV/$C12/submit.log"))"
    say "NVIDIA prepare job $nvid queued: tools/nvidia_central.sh status $nvid"
    # (the droplet's prepare holds its ssh to its end; it is left to finish: a build interrupted is a build lost.
    # nohup, and the wait for its first words: until then this Mac is still staging it)
    nohup bash tools/do_amd_steward.sh run "xv-prepare-$C12" "box-out/xv-prepare-$C12" \
        "XV_STEP=prepare XV_COMMIT=$C${url:+ XV_URL=$url} bash $JOB" > "$EV/$C12/amd-prepare.log" 2>&1 < /dev/null &
    once_started "$EV/$C12/amd-prepare.log" $! "job start on" \
        || die "the AMD prepare did not start ($EV/$C12/amd-prepare.log: $(tail -n 1 "$EV/$C12/amd-prepare.log"))"
    say "AMD prepare runs ($EV/$C12/amd-prepare.log); train when both end with 'prepare (gpu): rc 0'"
    exit 0 ;;
train)
    [ -n "$commit" ] || die "train <commit>"
    C=$(full "$commit") || exit 2   # (`full`'s die ends only its command substitution)
    C12=${C:0:12}; mkdir -p "$EV/$C12"
    machines
    # THE TUNNEL: the droplet's 127.0.0.1:P .. P+5 reach the pod's Coordinator through this Mac (neither machine opens a
    # port to the internet): one ssh to each machine carrying every port. CLOSED ON EVERY EXIT, with the local process
    # that holds the droplet's roles job (the roles on both machines end by their own join timeout, XV_TIMEOUT)
    tunnels=(); amd=""
    close_all() {
        for t in ${tunnels[@]+"${tunnels[@]}"}; do kill "$t" 2> /dev/null; done
        [ -z "$amd" ] || kill "$amd" 2> /dev/null
        return 0
    }
    trap close_all EXIT
    trap 'exit 2' INT TERM HUP
    fwd=(); rev=()
    p=$PORT
    while [ "$p" -lt $(( PORT + NPORTS )) ]; do
        fwd+=(-L "$p:127.0.0.1:$p"); rev+=(-R "$p:127.0.0.1:$p")
        p=$(( p + 1 ))
    done
    # shellcheck disable=SC2086
    ssh $NV -o ExitOnForwardFailure=yes -N "${fwd[@]}" > "$EV/$C12/tunnel-nv.log" 2>&1 & tunnels+=($!)
    # shellcheck disable=SC2086
    ssh $AMD -o ExitOnForwardFailure=yes -N "${rev[@]}" > "$EV/$C12/tunnel-amd.log" 2>&1 & tunnels+=($!)
    sleep 5
    for t in "${tunnels[@]}"; do kill -0 "$t" 2> /dev/null || die "a tunnel did not open ($EV/$C12/tunnel-*.log)"; done
    xt=${TIMEOUT:-1800}
    nvres="box-out/xv-roles-$C12"
    nvid=$(nv_job "$nvres" "XV_STEP=roles" "XV_COMMIT=$C" "XV_ROLES=coordinator,worker:0,reference:0" "XV_PORT=$PORT" \
        "XV_CASES=$CASES" "XV_TIMEOUT=$xt") || die "the pod's roles job was not queued ($EV/$C12/submit.log)"
    say "NVIDIA roles job $nvid queued"
    deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
    # AT THE SAME TIME: the droplet's job starts the moment the pod RUNS its job, never while the pod's job waits in
    # its queue behind another (the droplet's worker would spend its join timeout on a Coordinator not yet started)
    while :; do
        st=$(once_nv_state "$nvid")
        case "$st" in
            running|starting) break ;;
            queued|unknown) ;;
            *) die "the pod's roles job $nvid is '$st', not queued or running (tools/nvidia_central.sh log $nvid): nothing was started on the droplet" ;;
        esac
        [ "$(date +%s)" -lt "$deadline" ] || die "the pod's roles job $nvid did not start within $WAIT_MIN minutes: nothing was started on the droplet"
        sleep 10
    done
    say "NVIDIA roles job $nvid runs: the droplet's roles start now"
    before=$(once_newest_tag "xv-roles-$C12")   # (an earlier attempt's documents are never read as this one's)
    bash tools/do_amd_steward.sh run "xv-roles-$C12" "box-out/xv-roles-$C12" \
        "XV_STEP=roles XV_COMMIT=$C XV_ROLES=worker:1,reference:1 XV_PORT=$PORT XV_CASES=$CASES XV_TIMEOUT=$xt bash $JOB" \
        > "$EV/$C12/amd-roles.log" 2>&1 & amd=$!
    while kill -0 "$amd" 2> /dev/null || once_nv_live "$nvid"; do
        [ "$(date +%s)" -lt "$deadline" ] || die "the roles did not end within $WAIT_MIN minutes (nvidia $nvid, $EV/$C12/amd-roles.log)"
        sleep 30
    done
    amd=""
    close_all; tunnels=()
    say "both machines' roles ended: NVIDIA $(once_nv_state "$nvid"); AMD: $(tail -n 1 "$EV/$C12/amd-roles.log")"
    # the droplet's role documents onto the pod, beside the pod's own, for the compare
    amdtag=$(once_newest_tag "xv-roles-$C12")
    [ -n "$amdtag" ] && [ "$amdtag" != "$before" ] || die "the AMD roles job left no results of this attempt ($EV/$C12/amd-roles.log)"
    rm -rf "$EV/$C12/amd-roles"
    python3 tools/box_persist.py fetch --tag "$amdtag" --dest "$EV/$C12/amd-roles" --extract > "$EV/$C12/amd-fetch.log" 2>&1 \
        || die "the AMD roles' results did not fetch ($EV/$C12/amd-fetch.log)"
    docs=$(find "$EV/$C12/amd-roles" -type d -name docs | head -n 1)
    [ -n "$docs" ] || die "the AMD roles left no docs/ ($EV/$C12/amd-roles)"
    stage="/root/mojolearn-$LANE/box-out/xv-docs-$C12"
    # (COPYFILE_DISABLE: the Mac's tar adds no ._ AppleDouble files or extended headers to the pod's copy)
    # shellcheck disable=SC2086
    COPYFILE_DISABLE=1 tar -C "$docs" -cf - . | ssh $NV "rm -rf $stage && mkdir -p $stage && tar -C $stage -xf - && cp /root/mojolearn-$LANE/$nvres/docs/record.json.joined*.json $stage/" \
        || die "the role documents could not be staged on the pod"
    cmpid=$(nv_job "box-out/xv-compare-$C12" "XV_STEP=compare" "XV_COMMIT=$C" "XV_DOCS=$stage" "XV_CROSS=vendors" \
        "XV_PLACEMENT=nvidia-$LANE+amd-droplet" "XV_DATE=$(date -u +%Y-%m-%d)") || die "the compare was not queued ($EV/$C12/submit.log)"
    say "compare job $cmpid queued; when it ends (tools/nvidia_central.sh status $cmpid): tools/ops/cross_vendor_once.sh record $C12 --tag $(once_tag_of_job "$cmpid")"
    exit 0 ;;
record)
    [ -n "$commit" ] && [ -n "$tag" ] || die "record <commit> --tag <compare job tag>"
    C=$(full "$commit") || exit 2   # (`full`'s die ends only its command substitution)
    C12=${C:0:12}; mkdir -p "$EV/$C12"
    rm -rf "$EV/$C12/compare"
    python3 tools/box_persist.py fetch --tag "$tag" --dest "$EV/$C12/compare" --extract > "$EV/$C12/compare-fetch.log" 2>&1 \
        || die "the compare's results did not fetch ($EV/$C12/compare-fetch.log)"
    rec=$(find "$EV/$C12/compare" -name record.json -not -path '*/docs/*' | head -n 1)
    [ -n "$rec" ] || die "the compare left no record.json ($EV/$C12/compare)"
    grep -q '"format": "mojolearn-cross-vendor-training/1"' "$rec" || die "$rec is not the core's cross-vendor record"
    grep -q '"form": "cross-vendor"' "$rec" || die "$rec is not of the cross-vendor form (cross=vendors; a rehearsal is never recorded)"
    grep -q "\"commit\": \"$C\"" "$rec" || die "$rec is not of commit $C12"
    grep -q '"case": "cross_vendor.transformer"' "$rec" || die "$rec holds no transformer case (the test's first, required case)"
    [ "$(first_verdict "$rec")" = MATCH ] \
        || die "$rec: the transformer case is $(first_verdict "$rec"), not MATCH (kept in $EV/$C12)"
    [ "$(status_of "$rec")" = PASS ] \
        || die "$rec does not say PASS: its cases name why; the repository holds passing evidence only (kept in $EV/$C12)"
    # every case of the run, none cut out and none passed over (the core's one "verdict" per case)
    matched=$(grep -o '"verdict": "MATCH"' "$rec" | grep -c .); wanted=$(printf '%s\n' "$CASES" | tr ',' '\n' | grep -c .)
    [ "$matched" = "$wanted" ] && [ "$(grep -o '"verdict": "' "$rec" | grep -c .)" = "$wanted" ] \
        || die "$rec holds $matched MATCH of the $wanted cases: a partial run is never recorded (kept in $EV/$C12)"
    mkdir -p "$(dirname "$RECORD")"
    cp "$rec" "$RECORD"
    say "$RECORD written from $tag (the core's record, unchanged); commit it"
    exit 0 ;;
*) die "plan | rehearse | prepare <commit> <worktree> | train <commit> | record <commit> --tag T" ;;
esac
