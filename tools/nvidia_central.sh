#!/bin/bash
# tools/nvidia_central.sh -- THE SHARED NVIDIA PODS (2026-09-28): one or two
# shared RunPod pods, never one per lane.
#
# THE ONLY WAY A LANE USES NVIDIA. At most NVC_MAX_PODS (3, the account cap in
# tools/dev_pod.sh) shared RunPod pods, by default one L40S each (the paper's
# NVIDIA device; NVIDIA_MEASURE_GPUS in tools/runpod_nvidia_sm89.env), keyed nvc1,
# nvc2, nvc3 in the dev_pod state. Every lane's GPU work goes through the
# pod's FIFO queue (tools/gpu_queue_box.sh, the same queue as the central AMD
# box), one job per GPU slot, in the lane's own tree /root/mojolearn-<lane>.
# A lane never runs `tools/dev_pod.sh up` for NVIDIA (dev_pod refuses it).
# ONLY THE ORCHESTRATOR PROVISIONS MACHINES (2026-09-28): `up`,
# `install` and `down` refuse without MOJOLEARN_ORCHESTRATOR=1; a lane that
# finds no pod up says so to the orchestrator and waits.
#
#   tools/nvidia_central.sh up [--pods N | N]          ORCHESTRATOR ONLY (MOJOLEARN_ORCHESTRATOR=1). RENTS.
#                                                      Brings the shared set to N pods (default NVC_PODS=1, at
#                                                      most 3). Idempotent: never more than N. A measurement
#                                                      needs one pod (2026-11-12: the old default 2 rented an
#                                                      unused second L40S for the measurement).
#   tools/nvidia_central.sh sync   <lane> <worktree>   patch-sync to /root/mojolearn-<lane> on the lane's pod
#                                                      (a lane is assigned to one pod at its first sync)
#   tools/nvidia_central.sh submit <lane> [--gpus N] [--cap MIN] [--note TEXT] [--results DIR] [--env K=V]... [--records-r2 FILE] [--no-persist] [--no-preflight] <script-on-box>
#                                                      First a PREFLIGHT on the pod (tools/ops/job_preflight.sh: the
#                                                      script parses, --env paths exist, the script's own --preflight
#                                                      when it declares one); a FAIL queues nothing.
#                                                      THE WAY TO RUN A GATE: enqueue; prints the job id
#                                                      (<pod>-<n>, e.g. nvc1-0003). Default and max cap 240 min.
#                                                      The job runs under tools/box_persist_run.sh: DIR (relative to
#                                                      the lane tree; default box-out/<tag>, the script sees it as
#                                                      $MOJOLEARN_RESULTS_DIR) and the script's output persist to R2
#                                                      from the pod every NVC_PERSIST_EVERY_MIN and on any exit
#                                                      (tools/box_persist.py fetch --tag <tag>, printed on stderr).
#                                                      --no-persist refuses unless MOJOLEARN_ALLOW_UNPERSISTED=1.
#                                                      --env K=V (repeatable; K upper case, V plain characters) sets
#                                                      an environment variable for the persisted job, e.g. the
#                                                      lane scope the old tools/reference_refresh.sh passed
#                                                      (SCOPE=all; deleted, at 838ad63a2e).
#   tools/nvidia_central.sh fast-pass <commit> --cpu-job <id>|--cpu-tag TAG
#                                                      ORCHESTRATOR ONLY. THE PRE-FREEZE GPU PASS (lane w503): the fast
#                                                      checks' part of the release gate, alone, on the pod that is up,
#                                                      over the programs that CPU job compiled for <commit>
#                                                      (tools/ops/fast_pass.sh submit nvidia; read it with fast_pass.sh
#                                                      read nvidia <id>); never a verify column or an admit row
#   tools/nvidia_central.sh evidence <id> | --run DIR [--dest DIR]
#                                                      after a device-column job (tools/ops/native_checks_gpu_job.sh;
#                                                      --run: an AMD or Apple run's results on the Mac): its table into
#                                                      the Mac's copy (staged by the next submit), then
#                                                      docs/tests/latest/verdicts-<column>.tsv and logs/<column>/
#                                                      written only all green (tools/ops/verdict_table.py write)
#   tools/nvidia_central.sh stock                      READ-ONLY: is one of NVC_GPUS in stock on RunPod now (exit 0/3)
#   tools/nvidia_central.sh queue                      every pod's queued/running jobs, last finished, slots, lease
#   tools/nvidia_central.sh status [<id>]              no id: pods, lanes, queues; id: that job
#   tools/nvidia_central.sh log    <id> [N]            last N (default 40) lines of the job's log
#   tools/nvidia_central.sh cancel <lane> <id>         cancel the lane's OWN job (queued or running)
#   tools/nvidia_central.sh run    <lane> [--gpus N] [--wait MIN] <command>
#                                                      SHORT interactive GPU command on N free slots
#                                                      (yields to queued jobs; exit 75 if no slot came)
#   tools/nvidia_central.sh ssh-target <lane>          prints "<ssh flags> <target>" of the lane's pod (for
#                                                      tools/dataset_store.sh stage)
#   tools/nvidia_central.sh sh     <lane> <command>    NO GPU (CUDA_VISIBLE_DEVICES=-1): builds, pixi, tail, git
#   tools/nvidia_central.sh fetch  <lane> <path> <local dir>   tar a box path back to the Mac
#   tools/nvidia_central.sh install <pod>              ORCHESTRATOR ONLY (up does this) install/upgrade queue + lease
#   tools/nvidia_central.sh down   <pod>|--all [--force]   ORCHESTRATOR ONLY: delete shared pods (refuses while
#                                                      jobs are queued/running; they go down idle by themselves)
#   tools/nvidia_central.sh watch  <pod>               (internal) (re)start the Mac watcher of a pod
#
# THE LEASE IS THE QUEUE. A pod is busy while any job is queued, starting or
# running, a `run` holds a slot, or an `sh` command runs. It is DELETED by
# itself 60 idle minutes after it was last busy (IDLE_MIN), through the RunPod
# API from the pod; a backstop process on the pod deletes it 15 minutes later
# if the dispatcher did not; and the Mac watcher (below) deletes it when the
# pod's backstop is dead or the pod stops answering. So nothing idles for
# hours and nothing depends on an agent session staying alive. The fixed
# runpod_guard.sh watchdog dev_pod armed at the create is retired once this
# lease is proven alive; `dev_pod.sh extend/down nvc<N>` refuse (the queue owns
# the lease).
#
# THE MAC WATCHER replaces dev_pod's Mac dead-man for a shared pod: a nohup
# loop in the pod's state dir that asks the pod `lease-check` every
# NVC_WATCH_SECONDS (300). Pod gone per the API: it retires the state and
# exits. Backstop dead: it runs `ensure` once, then deletes the pod if the
# lease is still not OK. Three unanswered checks in a row: it deletes the pod.
#
# LANES AND PODS. A lane's tree, pixi env and Mojo cache live on ONE pod (the
# live pod with the fewest lanes per GPU when it first syncs); its jobs run
# there. ~/mojolearn-evidence/nvidia_central/lanes/<lane>/pod names it. When a
# pod goes down idle, the lane's next sync picks a live pod (and its first
# `pixi install` there links from that pod's package cache).
#
# LIBRARY MODE (lane fx-cpu-box-checks, 2026-11-19): sourced (`. tools/nvidia_central.sh`), this file defines its
# functions (the lease install, the Mac watcher, reconcile, submit, ...) and returns before the command dispatch.
# tools/cpu_central.sh, the CPU check box, sources it so the lease, dead-man and persistence code has one copy; it
# sets MOJOLEARN_NVC_HOME / MOJOLEARN_NVC_CONF first and overrides pod_keys, queue_slots, QUEUE_VENDOR, say and die.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE_ROOT="${MOJOLEARN_DEVPOD_STATE:-$HOME/mojolearn-evidence/devpods}"
NVC_HOME="${MOJOLEARN_NVC_HOME:-$HOME/mojolearn-evidence/nvidia_central}"
CONF="${MOJOLEARN_NVC_CONF:-$HOME/mojolearn-evidence/nvidia_central.env}"
# shellcheck disable=SC1090
[ ! -f "$CONF" ] || . "$CONF"
NVC_MAX_PODS=3                                        # the account cap (tools/dev_pod.sh MAX_RUNPOD_PODS)
NVC_PODS=${NVC_PODS:-1}                               # `up` with no N brings the set to this many
# The GPU types and counts live in tools/runpod_nvidia_sm89.env (one constant file).
# shellcheck disable=SC1091
. "$ROOT/tools/runpod_nvidia_sm89.env"
NVC_GPU_COUNTS=${NVC_GPU_COUNTS:-$NVIDIA_MEASURE_GPU_COUNTS}  # GPUs per pod, tried in order (1 = the plain dev_pod fallback)
# L40S ONLY BY DEFAULT (2026-11-13): this `up` brings up the measurement box, and the paper's NVIDIA device is the
# L40S ("compare on the same device"; AMD: MI300X). The old default, the sm_89 walk (4090, L40S, RTX 6000 Ada, L4),
# rented a 2x RTX 6000 Ada when the L40S was out of stock. Another list only explicitly: MOJOLEARN_NVC_GPUS, else
# MOJOLEARN_DEVPOD_GPUS (ignored here before; the orchestrator's L40S-only rent loop set it in vain). Only sm_89 /
# sm_90 types belong in either: an sm_86 pod (RTX A6000, A40) runs our arm on nothing (2026-09-29).
NVC_GPUS=${MOJOLEARN_NVC_GPUS:-${MOJOLEARN_DEVPOD_GPUS:-$NVIDIA_MEASURE_GPUS}}
# ONE GPU PER POD (2026-11-13): at 17:35 ET an inherited multi-GPU count list rented a 4x L40S at $4.36/h for a
# one-GPU timed board. `up` rents one GPU per pod; another count only with MOJOLEARN_NVC_ALLOW_MULTI_GPU=1.
# Another GPU type than the paper's L40S only with PC_ALLOW_HW_DIFF=1 (the rows are then flagged HW-DIFF).
nvc_check_request() {
    if [ "${MOJOLEARN_NVC_ALLOW_MULTI_GPU:-0}" != 1 ] && [ "$NVC_GPU_COUNTS" != 1 ]; then
        echo "NVC_GPU_COUNTS='$NVC_GPU_COUNTS' refused: one GPU per pod (MOJOLEARN_NVC_ALLOW_MULTI_GPU=1 to override)"; return 3
    fi
    if [ "${PC_ALLOW_HW_DIFF:-0}" != 1 ] && [ "$NVC_GPUS" != "$NVIDIA_MEASURE_GPUS" ]; then
        echo "GPU list '$NVC_GPUS' refused: the measurement pod is '$NVIDIA_MEASURE_GPUS' only (PC_ALLOW_HW_DIFF=1 to override)"; return 3
    fi
}
NVC_STOCK_WAIT=${NVC_STOCK_WAIT:-5}                   # minutes of out-of-stock retry per multi-GPU count
NVC_STOCK_WAIT_1=${NVC_STOCK_WAIT_1:-30}              # ... and for the 1-GPU fallback
NVC_MIN_BALANCE=${NVC_MIN_BALANCE:-10}                # `up` refuses below this RunPod balance (USD)
NVC_IDLE_MIN=${NVC_IDLE_MIN:-60}
NVC_GRACE_MIN=${NVC_GRACE_MIN:-15}
NVC_CAP_MIN=${NVC_CAP_MIN:-240}                       # a job's default AND maximum wall-clock cap
NVC_WATCH_SECONDS=${NVC_WATCH_SECONDS:-300}
NVC_PERSIST_SLOTS=${NVC_PERSIST_SLOTS:-2}             # submit: R2 ring slots per job (tools/box_persist.py)
NVC_PERSIST_EVERY_MIN=${NVC_PERSIST_EVERY_MIN:-30}    # ... a results upload every this many minutes
NVC_PERSIST_DAYS=${NVC_PERSIST_DAYS:-2}               # ... the upload URLs' lifetime (queue wait + cap)
DEVPOD="${MOJOLEARN_NVC_DEVPOD:-$ROOT/tools/dev_pod.sh}"
NO_API="${MOJOLEARN_NVC_NO_API:-0}"                   # tests only: no RunPod API calls (reconcile, balance)
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o BatchMode=yes"
QD=/root/gpu-queue
NVQ=$QD/bin/nvq
LOCKD=/var/lock/mojolearn-central
BOX_PATH='export PATH=/root/.pixi/bin:/usr/local/cuda/bin:$PATH'

die() { echo "nvidia_central: $*" >&2; exit 1; }
say() { echo "nvidia_central: $*"; }
sq() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }
TMPD="$(mktemp -d "${TMPDIR:-/tmp}/nvc.XXXXXX")"; trap 'rm -rf "$TMPD"' EXIT
CURLRC="$TMPD/curlrc"
. "$ROOT/tools/runpod_pod_lib.sh"
. "$ROOT/tools/deadman_lib.sh"   # the list of live rentals tools/deadman.sh shows (a shared pod's lease is its queue)
. "$ROOT/tools/box_persist_lib.sh"
mkdir -p "$NVC_HOME/lanes"

pod_keys() { local i; for i in $(seq 1 $NVC_MAX_PODS); do echo nvc$i; done; }
QUEUE_VENDOR=nvidia                                   # the queue's vendor file (tools/gpu_queue_box.sh)
queue_slots() {  # <key>: the queue's slots on that pod (here: its GPUs)
    BOX_TIMEOUT=120 box "nvidia-smi -L 2>/dev/null | grep -c '^GPU '" < /dev/null | tr -dc 0-9
}
live_pods() { local k; for k in $(pod_keys); do [ ! -f "$STATE_ROOT/$k/state.env" ] || echo $k; done; }
pod_env() {  # <key>: SSH_TARGET POD_ID GPU GPU_COUNT COST_HR
    [ -f "$STATE_ROOT/$1/state.env" ] || die "shared pod $1 is not up"
    SSH_TARGET=$(. "$STATE_ROOT/$1/state.env"; printf '%s' "$SSH_TARGET")
    POD_ID=$(. "$STATE_ROOT/$1/state.env"; printf '%s' "$POD_ID")
    GPU=$(. "$STATE_ROOT/$1/state.env"; printf '%s' "$GPU")
    GPU_COUNT=$(. "$STATE_ROOT/$1/state.env"; printf '%s' "${GPU_COUNT:-1}")
    COST_HR=$(. "$STATE_ROOT/$1/state.env"; printf '%s' "${COST_HR:-?}")
}
# shellcheck disable=SC2086
box() { with_timeout "${BOX_TIMEOUT:-900}" ssh $SSH_OPTS $SSH_TARGET "$1"; }
lane_ok() { [[ "${1:-}" =~ ^[a-z0-9-]{1,24}$ ]] || die "lane must be [a-z0-9-]{1,24}"; }
lane_pod() {  # <lane>: its live pod, or nothing
    local k; k=$(cat "$NVC_HOME/lanes/$1/pod" 2>/dev/null || true)
    [ -n "$k" ] && [ -f "$STATE_ROOT/$k/state.env" ] && echo "$k" || true
}
need_lane_pod() {
    LANE_POD=$(lane_pod "$1")
    [ -n "$LANE_POD" ] || die "lane $1 has no live shared pod; run: tools/nvidia_central.sh sync $1 <worktree>"
    pod_env "$LANE_POD"
}
split_id() {  # <pod>-<n> | <n> -> JOB_POD JOB_N
    case "$1" in
        [a-z][a-z][a-z][0-9]-[0-9]*) JOB_POD=${1%%-*}; JOB_N=${1#*-} ;;
        [0-9]*) JOB_N=$1; JOB_POD=$(live_pods)
                [ "$(echo "$JOB_POD" | grep -c .)" = 1 ] || die "several pods are up: name the job as <pod>-$1 (e.g. nvc1-$1)" ;;
        *) die "a job id is <pod>-<n>, e.g. nvc1-0003" ;;
    esac
    [[ "$JOB_N" =~ ^[0-9]{4,}$ ]] || die "a job id is <pod>-<n>, e.g. nvc1-0003"
}

# Pods the API says are gone: the watcher stopped, the state retired, lanes unassigned.
reconcile() {
    [ "$NO_API" != 1 ] || return 0
    load_key || return 0
    local k
    for k in $(live_pods); do
        pod_env $k
        rp_call GET "$RP/pods/$POD_ID"
        # the v1 host unreachable (000) is not an answer: ask the v2 host (see api_gone in the watcher, 2026-11-20);
        # rp_call itself answers through GraphQL when REST is unreachable (tools/runpod_graphql.py)
        [ "$RP_CODE" = 404 ] || [ "$RP_CODE" = 200 ] || rp_call GET "$RP_V2/pods/$POD_ID"
        if [ "$RP_CODE" = 404 ] || [ "$(rp_py status)" = TERMINATED ]; then
            # a GraphQL answer retires only when the complete listing also lacks the pod (verify_gone's rule)
            if [ "$RP_VIA" = graphql ]; then
                rp_call GET "$RP_V2/pods"
                { [ "$RP_CODE" = 200 ] && [ "$(rp_py listingvalid)" = yes ] && [ "$(rp_py hasid "$POD_ID")" = no ]; } || continue
            fi
            retire $k "gone per the RunPod API"
        fi
    done
}
retire() {  # <key> <why>
    local d="$STATE_ROOT/$1" p
    p=$(cat "$d/deadman.pid" 2>/dev/null || true)
    [ -z "$p" ] || { pkill -P "$p" 2>/dev/null || true; kill "$p" 2>/dev/null || true; }
    deadman_clear "$1"   # out of the list tools/deadman.sh shows
    echo "$(date -u +%FT%TZ) $2 (found by reconcile on the Mac)" > "$d/GONE"   # read by cpu_central.sh status / summary
    mv "$d" "$d.down-$(date -u +%Y%m%dT%H%M%SZ)"
    say "shared pod $1 retired ($2)"
}
balance() {
    if [ -n "${MOJOLEARN_NVC_TEST_BALANCE:-}" ]; then echo "$MOJOLEARN_NVC_TEST_BALANCE"; return; fi
    curl -s -m 20 -K "$CURLRC" -H 'Content-Type: application/json' https://api.runpod.io/graphql \
        -d '{"query":"query { myself { clientBalance } }"}' \
        | python3 -c 'import sys,json; print(json.load(sys.stdin)["data"]["myself"]["clientBalance"])' 2>/dev/null
}
up_lock() {
    local t0; t0=$(date +%s)
    until mkdir "$NVC_HOME/up.lock" 2>/dev/null; do
        [ $(( $(date +%s) - $(stat -c %Y "$NVC_HOME/up.lock" 2>/dev/null || stat -f %m "$NVC_HOME/up.lock" 2>/dev/null || echo 0) )) -lt 7200 ] \
            || { rm -rf "$NVC_HOME/up.lock"; continue; }
        [ $(( $(date +%s) - t0 )) -lt 60 ] || die "another nvidia_central.sh up holds $NVC_HOME/up.lock; it is bringing the pods up (wait for it, then status)"
        sleep 2
    done
    trap 'rm -rf "$NVC_HOME/up.lock" "$TMPD"' EXIT
}

# The Mac watcher: a self-contained script in the pod's state dir (a running
# script is never rewritten under it), started with nohup; its pid replaces
# dev_pod's Mac dead-man in deadman.pid (dev_pod down stops it).
start_watch() {  # <key>
    local k=$1 d="$STATE_ROOT/$1" w old pid
    pod_env $k
    w="$d/watch-$(date +%s)"; mkdir -p "$w"
    ( umask 077; if [ -s "$d/deadman/curlrc" ]; then cp "$d/deadman/curlrc" "$w/curlrc"; elif [ -s "$CURLRC" ]; then cp "$CURLRC" "$w/curlrc"; else : > "$w/curlrc"; fi )
    cp "$ROOT/tools/runpod_graphql.py" "$w/runpod_graphql.py" || die "cannot copy the GraphQL fallback beside the watcher"
    cat > "$w/watch.sh" <<'WATCH'
#!/bin/bash
# tools/nvidia_central.sh's Mac watcher for one shared NVIDIA pod.
set -u
W="$(cd "$(dirname "$0")" && pwd)"
log() { echo "$(date -u +%FT%TZ) $*" >> "$W/watch.log"; }
tmo() { perl -e 'alarm shift @ARGV; exec @ARGV or exit 127' "$@"; }
api_gone() {
    [ "@NO_API@" = 1 ] && return 1
    # Both API hosts are asked (2026-11-20: rest.runpod.io answered 000 from this Mac for hours while the v2 host said
    # 404; a deleted pod then stayed "up" in the state and `up` rented nothing). 404 or TERMINATED from either = gone.
    local c u answered=0
    for u in "@RP@/pods/@POD@" "@RPV2@/pods/@POD@"; do
        c=$(curl -s -m 30 -K "$W/curlrc" -o "$W/pod.json" -w '%{http_code}' "$u")
        [ "$c" = 404 ] && return 0
        [ "$c" = 200 ] && grep -q -E '"(desiredStatus|status)": *"TERMINATED"' "$W/pod.json" && return 0
        case "$c" in 2*|4*) answered=1 ;; esac
    done
    [ "$answered" = 0 ] && python3 "$W/runpod_graphql.py" decide GET 000 6 "@RPV2@/pods/@POD@" 2>> "$W/watch.log" || return 1
    # Neither REST host answered (2026-12-04: rest.runpod.io NXDOMAIN): ask GraphQL through the copy of
    # tools/runpod_graphql.py beside this script. Gone there needs BOTH the pod read null/TERMINATED AND the pod
    # absent from a valid complete listing, the rule tools/runpod_pod_lib.sh verify_gone applies.
    c=$(python3 "$W/runpod_graphql.py" --curlrc "$W/curlrc" rest GET "@RPV2@/pods/@POD@" "$W/pod.json" 2>> "$W/watch.log") || c=000
    if [ "$c" = 404 ] || { [ "$c" = 200 ] && grep -q -E '"(desiredStatus|status)": *"TERMINATED"' "$W/pod.json"; }; then
        c=$(python3 "$W/runpod_graphql.py" --curlrc "$W/curlrc" rest GET "@RPV2@/pods" "$W/pods.json" 2>> "$W/watch.log") || c=000
        [ "$c" = 200 ] && python3 -c 'import json, sys
d = json.load(open(sys.argv[1])); pods = d.get("pods")
ok = isinstance(pods, list) and (d.get("pagination") or {}).get("hasNextPage") is False
sys.exit(0 if ok and all(p.get("id") != sys.argv[2] for p in pods) else 1)' "$W/pods.json" "@POD@" && return 0
    fi
    return 1
}
# the reason is logged and written to GONE BEFORE the state dir moves (lane w52-lease: the log line written after the
# move went nowhere, so cpc1's end on 2026-12-13 left no reason); GONE and last_lease.txt (the pod's last lease-check
# answer: its deadline and the jobs it had) are what `cpu_central.sh status` / `summary` print for a lost box
retire() { log "state retired: $1"; [ -d "@D@" ] && { echo "$(date -u +%FT%TZ) $1" > "@D@/GONE"; mv "@D@" "@D@.down-$(date -u +%Y%m%dT%H%M%SZ)"; }; exit 0; }
delete_pod() {
    log "DELETING @POD@: $1"
    if [ "@FAKE@" = 1 ]; then log "FAKE DELETE @POD@"; exit 0; fi
    for u in "@RP@/pods/@POD@" "@RPV2@/pods/@POD@"; do
        c=$(curl -s -m 60 -K "$W/curlrc" -o /dev/null -w '%{http_code}' -X DELETE "$u"); log "DELETE $u -> $c"
        case "$c" in 2*|404) break ;; esac
    done
    case "$c" in
        2*|4*) ;;
        *)  # no REST host answered: terminate through GraphQL (tools/runpod_graphql.py, copied beside this script)
            if python3 "$W/runpod_graphql.py" decide DELETE 000 6 "@RPV2@/pods/@POD@" 2>> "$W/watch.log"; then
                c=$(python3 "$W/runpod_graphql.py" --curlrc "$W/curlrc" rest DELETE "@RPV2@/pods/@POD@" "$W/delete.json" 2>> "$W/watch.log") || c=000
                log "DELETE @POD@ through GraphQL -> $c"
            fi ;;
    esac
    for i in 1 2 3 4 5 6 7 8; do api_gone && retire "deleted by the watcher ($1)"; sleep 10; done
    log "@POD@ NOT CONFIRMED GONE after the delete; retrying next round"
}
check() { tmo 90 ssh @SSH_OPTS@ @TARGET@ "@NVQ@ lease-check" 2>> "$W/watch.log" | tail -1; }
log "watcher up for @POD@ (@KEY@), every @SECS@s"
fails=0; bad=0
# the jobs a lease-check answer names (gpu_queue_box.sh busy_jobs): empty when none
jobs_of() { local j; j=$(sed -n 's/.* jobs=\([^ ]*\).*/\1/p' <<< "$1"); [ "$j" = - ] || printf '%s' "$j"; }
last() { case "$1" in "LEASE "*) echo "$(date -u +%FT%TZ) $1" > "$W/last_lease.txt" ;; esac; }
while :; do
    sleep @SECS@
    api_gone && retire "gone per the RunPod API (not deleted by this watcher; the pod's own lease writes DELETED into its R2 queue archive; last lease answer: $(cat "$W/last_lease.txt" 2>/dev/null || echo none))"
    out=$(check); last "$out"
    case "$out" in
    "LEASE OK"*) fails=0; bad=0 ;;
    "LEASE BAD"*)
        log "$out; running ensure once"
        tmo 90 ssh @SSH_OPTS@ @TARGET@ "@NVQ@ ensure" >> "$W/watch.log" 2>&1
        out=$(check); last "$out"
        case "$out" in
        "LEASE OK"*) fails=0; bad=0; log "lease OK after ensure" ;;
        *)  # lane w52-lease: never delete a pod that answers with work in its queue; only after @BADMAX@ rounds of it
            bad=$((bad + 1)); j=$(jobs_of "$out")
            if [ -n "$j" ] && [ $bad -lt @BADMAX@ ]; then log "lease not OK ($bad/@BADMAX@) but the queue has work ($j): not deleting; ensure again next round"
            else delete_pod "lease not OK: $out"; fi ;;
        esac ;;
    *)
        fails=$((fails + 1)); log "no lease answer ($fails/3): ${out:-nothing}"
        [ $fails -lt 3 ] || delete_pod "the pod did not answer 3 checks in a row (last lease answer: $(cat "$W/last_lease.txt" 2>/dev/null || echo none))" ;;
    esac
done
WATCH
    sed -i.bak -e "s|@RP@|$RP|g" -e "s|@RPV2@|$RP_V2|g" -e "s|@POD@|$POD_ID|g" -e "s|@KEY@|$k|g" -e "s|@D@|$d|g" \
        -e "s|@SECS@|$NVC_WATCH_SECONDS|g" -e "s|@BADMAX@|${NVC_WATCH_BAD_MAX:-12}|g" -e "s|@NVQ@|$NVQ|g" -e "s|@SSH_OPTS@|$SSH_OPTS|g" -e "s|@TARGET@|$SSH_TARGET|g" \
        -e "s|@NO_API@|$NO_API|g" -e "s|@FAKE@|${MOJOLEARN_NVC_WATCH_FAKE_DELETE:-0}|g" "$w/watch.sh"
    rm -f "$w/watch.sh.bak"
    ! grep -q '@[A-Z_]*@' "$w/watch.sh" && bash -n "$w/watch.sh" || die "the watcher did not compose ($w/watch.sh)"
    nohup bash -c 'trap "" HUP INT; exec bash "$0"' "$w/watch.sh" > /dev/null 2>&1 < /dev/null &
    pid=$!; sleep 1; kill -0 $pid 2>/dev/null || die "the Mac watcher of $k did not start; the old dead-man stays armed"
    old=$(cat "$d/deadman.pid" 2>/dev/null || true)
    echo $pid > "$d/deadman.pid"
    if [ -n "$old" ] && [ "$old" != "$pid" ]; then pkill -P "$old" 2>/dev/null || true; kill "$old" 2>/dev/null || true; fi
    # in the list tools/deadman.sh shows (tools/deadman_lib.sh): this pod has no deadline, its lease is its job
    # queue, and nothing moves it from the Mac (the marker says so in place of the deadline dev_pod armed it with)
    mkdir -p "$d/deadman"
    echo "its lease is its job queue: the pod deletes itself after $NVC_IDLE_MIN idle minutes, and this Mac's watcher deletes it when it stops answering" > "$d/deadman/NO_DEADLINE"
    deadman_register "$k" runpod "$d" "the job queue's idle lease on the pod deletes it ($NVC_IDLE_MIN idle minutes)" "" || true
    say "$k: Mac watcher pid $pid ($w/watch.log) replaces dead-man ${old:-none}"
}

# Install or upgrade the queue and its lease on one pod, retire the fixed
# runpod_guard watchdog once the lease is proven alive, start the Mac watcher.
install_pod() {  # <key>
    local k=$1 n out
    pod_env $k
    n=$(queue_slots "$k")
    [ -n "$n" ] && [ "$n" -ge 1 ] || die "$k: no queue slots (nvidia-smi shows no GPU)"
    [ "$QUEUE_VENDOR" != nvidia ] || [ "$n" = "$GPU_COUNT" ] || say "$k: nvidia-smi shows $n GPUs (state says $GPU_COUNT); the queue uses $n"
    # torch and its CUDA wheels from the PyTorch CDN (runpod_pod_lib.sh pod_pip_conf_script: the extra index only
    # adds a source; PyPI stays the index and every pin is unchanged)
    out=$(BOX_TIMEOUT=60 box "$(pod_pip_conf_script)" < /dev/null 2>&1 | tail -1) || true
    say "$k: ${out:-POD_PIP_CONF not written (no answer)}"
    BOX_TIMEOUT=120 box "set -e; command -v flock setsid > /dev/null
[ -s /tmp/mojolearn-lease.curlrc ] || { echo 'no RunPod key on the pod (/tmp/mojolearn-lease.curlrc); the queue lease could not delete it' >&2; exit 3; }
mkdir -p $QD/bin $LOCKD && cat > $NVQ.new && chmod 755 $NVQ.new && mv -f $NVQ.new $NVQ
cd $QD && echo $n > slots && echo $QUEUE_VENDOR > vendor && echo plain > mode && echo - > service && echo $NVC_CAP_MIN > default_cap && echo $NVC_CAP_MIN > max_cap
printf 'POD_ID=%s\nIDLE_MIN=%s\nGRACE_MIN=%s\nCURLRC=/tmp/mojolearn-lease.curlrc\n' $(sq "$POD_ID") $NVC_IDLE_MIN $NVC_GRACE_MIN > lease.conf
[ -s lease.last_busy ] || date +%s > lease.last_busy
export GQ_DIR=$QD GQ_LOCKD=$LOCKD GQ_UNIT=nvq; $NVQ ensure; sleep 7; $NVQ lease-check" < "$ROOT/tools/gpu_queue_box.sh" > "$TMPD/install.out" 2>&1 \
        || { cat "$TMPD/install.out" >&2; die "$k: queue install failed"; }
    cat "$TMPD/install.out"
    out=$(tail -1 "$TMPD/install.out")
    case "$out" in "LEASE OK"*) ;; *) die "$k: the queue lease is not OK after install ($out); the fixed watchdog stays armed" ;; esac
    # the fixed-deadline runpod_guard watchdog would delete the pod under running jobs; the queue lease replaces it
    BOX_TIMEOUT=60 box "p=\$(cat /tmp/mojolearn-lease.pid 2>/dev/null); [ -z \"\$p\" ] || kill \$p 2>/dev/null; rm -f /tmp/mojolearn-lease.pid; echo 'retired by nvidia_central.sh install: the queue lease ($NVQ lease-check) owns this pod' >> /tmp/mojolearn-lease.out; true" < /dev/null
    echo "the queue lease ($NVQ, idle $NVC_IDLE_MIN min) owns this pod since $(date -u +%FT%TZ)" > "$STATE_ROOT/$k/QUEUE_LEASE"
    # the pod's own R2 archive: before the lease deletes the pod it flushes every box-persisted job and uploads the
    # queue dir (every job's log and record) with these URLs (7 days, the presign limit; `install` re-mints them)
    if bp_prepare "nvc-pod-$k" nvidia_central-pod "$TMPD/podpersist.sh" --slots 1 --every-min 60 --days 7; then
        out=$({ cat "$TMPD/podpersist.sh"; printf 'echo %s > %s/pod_persist\n' "$(sq "$BP_JSON")" "$QD"; } | BOX_TIMEOUT=120 box "bash -s") || true
        grep -q '^BOX_PERSIST_STAGED ' <<< "$out" && say "$k: the queue dir goes to R2 ($BP_TAG) before any lease delete" \
            || say "$k: WARNING: the pod archive did not stage; jobs still persist one by one"
    else
        say "$k: WARNING: could not mint the pod archive; jobs still persist one by one"
    fi
    start_watch $k
    say "$k: queue up, $n GPU slots, pod $POD_ID deletes itself $NVC_IDLE_MIN idle minutes after its last job"
}

pick_pod() {  # the live pod with the fewest assigned lanes per GPU
    local k best='' bestv='' c l v
    for k in $(live_pods); do
        pod_env $k; c=$GPU_COUNT; l=0
        for f in "$NVC_HOME"/lanes/*/pod; do [ -f "$f" ] && [ "$(cat "$f")" = $k ] && l=$((l + 1)); done
        v=$(( l * 1000 / c ))
        if [ -z "$best" ] || [ $v -lt $bestv ]; then best=$k; bestv=$v; fi
    done
    echo "$best"
}

env_kv_ok() {  # an --env K=V the box job line can carry unquoted: K upper case, V plain characters. `%` is plain
    # (the glob star of a check filter: tools/cpu_central.sh check --filter writes `*` as `%`, the job reads it back;
    # lane fx-leftovers item 6, 2026-11-21: `%` was missing here, so every filter with `*` was refused); `,` separates
    # a filter's globs. `*`, spaces and quotes stay refused (the job line is word-split and globbed on the box).
    [[ "$1" =~ ^[A-Z_][A-Z0-9_]*=[A-Za-z0-9_.,:/@+=%-]*$ ]]
}

central_submit() {  # the `submit` command (a function so tools/cpu_central.sh check runs the same code)
    lane="${1:-}"; lane_ok "$lane"; shift; n=1; cap=$NVC_CAP_MIN; note=''; results=''; persist=1; jobenv=''; preflight=1
    recmap=''
    while [ $# -gt 0 ]; do
        case "$1" in
            # THE COLUMN RECORDS IN R2 (lane w504, audit w504a; tools/column_records.py): FILE is the 0600 map of
            # presigned links `column_records.py r2-map --out FILE` wrote on this Mac. It is staged beside job.sh as a
            # 0600 file over ssh stdin, like the unit store's map, and the job gets only its PATH (CORE_RECORDS_R2):
            # never a link in an argument, the job line, an environment value or the results
            --records-r2)
                recmap="${2:?--records-r2 FILE}"
                [ -f "$recmap" ] || die "--records-r2 $recmap: no such map file (tools/column_records.py r2-map --out)"
                shift 2 ;;
            --gpus) n="${2:?--gpus N}"; shift 2 ;;
            --cap) cap="${2:?--cap MIN}"; shift 2 ;;
            --note) note="${2:?--note TEXT}"; shift 2 ;;
            --results) results="${2:?--results DIR}"; shift 2 ;;
            --no-persist) persist=0; shift ;;
            --no-preflight) preflight=0; shift ;;
            --env)
                kv="${2:?--env K=V}"
                env_kv_ok "$kv" \
                    || die "--env $kv: K must be upper case and V plain characters (no spaces or quotes)"
                case "$kv" in CORE_RECORDS_R2=*) die "--env CORE_RECORDS_R2: pass the map file as --records-r2 FILE (a link in the job line is in every process list)" ;; esac
                jobenv="$jobenv $kv"; shift 2 ;;
            *) break ;;
        esac
    done
    [ $# -eq 1 ] || die "submit <lane> [--gpus N] [--cap MIN] [--note TEXT] [--results DIR] [--env K=V]... [--records-r2 FILE] [--no-persist] [--no-preflight] <script-on-box> (one script path; put arguments inside the script)"
    [ -z "$jobenv" ] || [ "$persist" = 1 ] || die "--env applies to a persisted job only (drop --no-persist)"
    [ -z "$recmap" ] || [ "$persist" = 1 ] || die "--records-r2 applies to a persisted job only (drop --no-persist)"
    need_lane_pod "$lane"
    script=$1
    # SUBMIT-TIME PREFLIGHT (lane fx-pod-job, 2026-11-18: a call-profile job failed three times in 90 s on inputs that
    # were wrong when it was submitted, after 2 h 37 min in the queue): tools/ops/job_preflight.sh, streamed from this
    # checkout, runs on the lane's pod before anything is queued: the script parses, every --env path exists there,
    # and a script that declares `# job-preflight:` checks its own inputs (`<script> --preflight`, read only). Any
    # FAIL refuses the submit. --no-preflight skips it.
    if [ "$preflight" = 1 ]; then
        ptree=/root/mojolearn-$lane
        case "$script" in /*) pabs=$script ;; *) pabs=$ptree/$script ;; esac
        pres=''
        if [ -n "$results" ]; then case "$results" in /*) pres=$results ;; *) pres=$ptree/$results ;; esac; fi
        # --env values are checked plain above, so they need no quoting here
        prc=0
        pf=$(BOX_TIMEOUT=300 box "bash -s -- $(sq "$ptree") $(sq "$pabs") $(sq "$pres")$jobenv" < "$ROOT/tools/ops/job_preflight.sh") || prc=$?
        printf '%s\n' "$pf" | grep '^PREFLIGHT' | head -n 60 >&2 || true
        [ "$prc" -eq 0 ] || die "the preflight refused $script (rc $prc); nothing was queued (fix the inputs above, or --no-preflight)"
    fi
    # THE RELEASE CHECKS' FILES ON THE BOX (job cpc1-0011, 2026-12-16: release_pretrained_check failed on six absent
    # models/custom_models/*.onnx): a job that runs the release checks (tests/native/release_*_check.mojo, marked
    # `release`) gets every file they read staged from the dataset store first (tools/dataset_store.sh stage-release:
    # the keys from the checks' own tables, fetched in parallel by the box from presigned URLs minted here, so no
    # credential reaches the box, each checked by its pinned SHA-256 and kept on the box between jobs). Those jobs: the
    # CPU box's release tier and its recording run (cpu_box_checks_job.sh with CPU_CHECK_TIER=release or
    # MOJOLEARN_RELEASE_RECORD=1), every device job (native_checks_gpu_job.sh: device jobs run at the release) and the
    # release's GPU gate (release_core_columns.py, whose fast checks may be release checks). A failed staging refuses
    # the submit: the checks would only fail on the absent files. Which jobs is the one rule of tools/dataset_store.sh
    # release-job (also tools/do_amd_steward.sh run's): every other submit stages nothing (a job filtered to other
    # checks, NC_FILTER, or one that only keys them, NC_KEYS_ONLY=1, included). --env words are plain (env_kv_ok).
    # shellcheck disable=SC2086
    if sh "$ROOT/tools/dataset_store.sh" release-job "$(basename "$script")" $jobenv; then
        mkdir -p "$TMPD"
        sh "$ROOT/tools/dataset_store.sh" stage-release "$SSH_OPTS $SSH_TARGET" > "$TMPD/stage-release.log" 2>&1 \
            || { # the cause is the log's first lines (w496: "no .../manifest.tsv; run 'manifest' first", from a lean
                 # worktree, matched none of the words below and was lost with $TMPD); later failure lines after it
                 sed -n '1,12p' "$TMPD/stage-release.log" | sed 's/^/  stage-release: /' >&2 || true
                 sed -n '13,$p' "$TMPD/stage-release.log" | grep -m 8 -i 'fail\|no pin\|could not\|manifest' \
                     | sed 's/^/  stage-release: /' >&2 || true
                 die "the release checks' files could not be staged on $lane (tools/dataset_store.sh stage-release: its lines above); nothing was queued"; }
        say "$(tail -n 1 "$TMPD/stage-release.log") (the release checks' files)" >&2
    fi
    if [ "$persist" = 1 ]; then
        # the queued script is a job.sh that runs <script> under tools/box_persist_run.sh (results to R2 from the pod)
        bp_prepare "nvc-$lane" nvidia_central "$TMPD/persist.sh" --slots "$NVC_PERSIST_SLOTS" \
            --every-min "$NVC_PERSIST_EVERY_MIN" --days "$NVC_PERSIST_DAYS" || die "$BP_MINT_FAILED"
        tree=/root/mojolearn-$lane
        case "$script" in /*) abs=$script ;; *) abs=$tree/$script ;; esac
        res=${results:-box-out/$BP_TAG}; case "$res" in /*) ;; *) res=$tree/$res ;; esac
        jobsh=$BP_BOX_ROOT/jobs/$BP_TAG/job.sh
        # THE NATIVE-CHECK PROGRAM CACHE IN R2 (2026-11-26, tools/ops/native_testsuite_cache.py): for the two jobs that
        # build the native checks, a URL map of namespace "ts" (GET the programs any box built, PUT into this job's
        # inbox), minted here with this Mac's credentials and staged as a 0600 file beside job.sh; the job reads it
        # through NC_TS_URLS, and tools/box_persist.py fetch promotes what it uploaded. No credentials or a failed
        # listing: the job runs without it and compiles what its box has not.
        tsmap=''
        # (audit w679a: the release build too, whose GPU-target fast programs were taken only as whole sets from its
        # box's own store: each is now taken from R2 by its key and each one it compiles put, as the CPU tiers do; a
        # program's key holds its sources, flags, target, compiler and the box it is linked on, and a fetched program
        # is placed only when every byte matches, native_testsuite_cache.py)
        case "$(basename "$1")" in
            cpu_box_checks_job.sh|capi_release_build_job.sh) tscol=cpu ;;
            native_checks_gpu_job.sh) tscol=gpu ;;
            *) tscol='' ;;
        esac
        if [ -n "$tscol" ] && [ "${NC_TS_R2:-1}" = 1 ]; then
            if sh "$ROOT/tools/bincache_leg.sh" plan --namespace ts --partition "$tscol/linux" \
                    --image "nvidia_central:$lane" --leg-id "$BP_TAG" --slots "${NC_TS_SLOTS:-400}" \
                    --expires "${NC_TS_EXPIRES:-86400}" > "$TMPD/tsmap.tsv" 2> "$TMPD/tsmap.err" \
                    && grep -q '^#namespace	ts$' "$TMPD/tsmap.tsv"; then
                tsmap=$BP_BOX_ROOT/jobs/$BP_TAG/ts-urls.tsv
                jobenv="$jobenv NC_TS_URLS=$tsmap"
                say "native-check programs in R2: $(grep -c '^get' "$TMPD/tsmap.tsv") to reuse, map staged with the job" >&2
            else
                say "native-check programs in R2: off for this job ($(tail -n 1 "$TMPD/tsmap.err" 2> /dev/null | cut -c1-160)); its box's own cache still applies" >&2
            fi
        fi
        # THE UNIT STORE IN R2 (tools/ops/unit_store.py; the map: tools/ops/unit_store_mint.sh): the jobs that build the
        # split C library fetch its stored units and put what they build
        . "$ROOT/tools/ops/unit_store_mint.sh"
        unit_store_plan "$(basename "$1")" "$TMPD"
        [ -z "$LSMAP" ] || jobenv="$jobenv MOJOLEARN_UNIT_STORE_URLS=$LSMAP"
        # THE COLUMN RECORDS IN R2 (--records-r2 above): the map's copy in this submit's scratch, staged below
        rcmap=''
        if [ -n "$recmap" ]; then
            rcmap=$BP_BOX_ROOT/jobs/$BP_TAG/records-urls.tsv
            (umask 077; cp "$recmap" "$TMPD/records-urls.tsv") || die "cannot read the map file $recmap"
            jobenv="$jobenv CORE_RECORDS_R2=$rcmap"
            say "column records in R2: $(grep -c '^get	' "$TMPD/records-urls.tsv") to reuse, map staged with the job (CORE_RECORDS_R2)" >&2
        fi
        # THE DEVICE COLUMN'S EVIDENCE TABLE (lane w100-gpu-evidence; tools/ops/native_checks_gpu_job.sh header): the
        # Mac's copy of the column's table ($NVC_HOME/tables/<column>/table, which `evidence` and `verdict_table.py
        # import` leave) goes with the job beside job.sh, so a new pod carries by key what an earlier pod proved (pods are
        # deleted; the job's own copy goes to R2 with its results). The job merges it into the pod's table, row by row
        # the later run. No copy, or a failed staging: the job starts from the pod's table and the repository's copy.
        if [ "$tscol" = gpu ]; then
            # shellcheck disable=SC2086
            dcol=$(printf '%s\n' $jobenv | sed -n 's/^NC_LIB_TARGET=//p' | tail -n 1); dcol=${dcol:-sm_89}
            # a fast job's column is <target>_fast (native_checks_gpu_job.sh THE FAST COLUMN; lane w503): before, a
            # native_checks_gpu_job.sh job with NC_MODE=fast was staged the sm_80 (identical) table, which its
            # `verdict_table.py merge --column sm_80_fast` refused, so such a job carried nothing from the Mac's copy.
            # (Audit w503a: the 0.9.1 release gates were not touched by it: they are capi_gpu_gate_job.sh jobs, tscol
            # '', staged no table at all; their fast part carried only from the pod's own table and the repository's
            # copy. The gate's seed is NC_FAST_TABLE_SEED below.) Both directions are refused by the merge's --column
            # in any case: an identical table never seeds a fast column, nor a fast table an identical one
            # (tools/tests/test_fast_checks_early.py)
            # shellcheck disable=SC2086
            [ "$(printf '%s\n' $jobenv | sed -n 's/^NC_MODE=//p' | tail -n 1)" != fast ] || dcol=${dcol}_fast
            seedsrc=$NVC_HOME/tables/$dcol
            if [ -f "$seedsrc/table/verdicts.tsv" ]; then
                seed=$BP_BOX_ROOT/jobs/$BP_TAG/table-seed
                # (COPYFILE_DISABLE: macOS tar adds no ._ AppleDouble file of each, which the pod would unpack as files)
                if COPYFILE_DISABLE=1 tar -C "$seedsrc" -czf - table | BOX_TIMEOUT=300 box "mkdir -p $(sq "$seed") && tar -C $(sq "$seed") -xzf -"; then
                    jobenv="$jobenv NC_TABLE_SEED=$seed/table"
                    say "evidence table of $dcol: the Mac's copy ($(( $(grep -c . "$seedsrc/table/verdicts.tsv") - 2 )) rows, $seedsrc/table) staged with the job" >&2
                else
                    say "evidence table of $dcol: the Mac's copy could not be staged; the job starts from the pod's table and the repository's copy" >&2
                fi
            fi
        fi
        # THE PRE-FREEZE GPU PASS's rows for the release gate (lane w503; tools/ops/fast_pass.sh): a gate job (its
        # environment names CAPI_FAST_CHECKS: tools/release_capi.py gate-nvidia) gets the Mac's copy of NVIDIA's fast
        # column's table (sm_80_fast: tools/ops/check_tiers.py FAST_TARGETS, NVIDIA's one fast library) beside job.sh as
        # NC_FAST_TABLE_SEED, which the gate's fast part (tools/ops/native_checks_gpu_job.sh, NC_MODE=fast) merges, so a
        # fresh pod carries every row the pass proved at the same key ("reused: N") instead of running it again
        # (lane w505) not when the release carries no row into the gate's fast checks (CAPI_FAST_CARRY=0: the pass's
        # library bytes are not shown to be the release build's): nothing is staged and every fast check runs
        case "$jobenv " in
            *" CAPI_FAST_CARRY=0 "*) say "evidence table of sm_80_fast: not staged (CAPI_FAST_CARRY=0: the gate's fast checks carry no row)" >&2 ;;
            *" CAPI_FAST_CHECKS="*)
                fsrc=${NVC_FAST_SEED:-$NVC_HOME/tables/sm_80_fast}
                if [ -f "$fsrc/table/verdicts.tsv" ]; then
                    fseed=$BP_BOX_ROOT/jobs/$BP_TAG/fast-table-seed
                    if COPYFILE_DISABLE=1 tar -C "$fsrc" -czf - table | BOX_TIMEOUT=300 box "mkdir -p $(sq "$fseed") && tar -C $(sq "$fseed") -xzf -"; then
                        jobenv="$jobenv NC_FAST_TABLE_SEED=$fseed/table"
                        say "evidence table of sm_80_fast: the Mac's copy ($fsrc/table) staged with the gate job" >&2
                    else
                        say "evidence table of sm_80_fast: the Mac's copy could not be staged; the gate's fast part starts from the pod's table and the repository's copy" >&2
                    fi
                fi ;;
        esac
        {
            printf '[ -f %s ] || { echo "nvidia_central: no script %s on the box" >&2; exit 4; }\n' "$(sq "$abs")" "$abs"
            cat "$TMPD/persist.sh"
            if [ -n "$tsmap" ]; then
                printf '(umask 077; mkdir -p %s && cat > %s) <<'"'"'TS_MAP_EOF'"'"'\n' "$(sq "$(dirname "$tsmap")")" "$(sq "$tsmap")"
                cat "$TMPD/tsmap.tsv"
                printf 'TS_MAP_EOF\n'
            fi
            unit_store_stage "$TMPD"
            if [ -n "$rcmap" ]; then
                printf '(umask 077; mkdir -p %s && cat > %s) <<'"'"'RECORDS_MAP_EOF'"'"'\n' "$(sq "$(dirname "$rcmap")")" "$(sq "$rcmap")"
                cat "$TMPD/records-urls.tsv"
                printf 'RECORDS_MAP_EOF\n'
            fi
            printf "cat > %s <<'BOX_PERSIST_JOB_EOF'\n" "$(sq "$jobsh")"
            printf '#!/bin/bash\n# tools/nvidia_central.sh submit: %s under tools/box_persist_run.sh (results persist to R2 from the box)\n' "$abs"
            # --env values are checked plain above, so they need no quoting here
            printf 'exec env%s bash %s %s %s -- bash %s\n' "$jobenv" "$(sq "$BP_BOX_ROOT/bin/box_persist_run.sh")" "$(sq "$BP_JSON")" "$(sq "$res")" "$(sq "$abs")"
            printf 'BOX_PERSIST_JOB_EOF\nchmod 700 %s\n' "$(sq "$jobsh")"
        } > "$TMPD/stage.sh"
        staged=$(BOX_TIMEOUT=120 box "bash -s" < "$TMPD/stage.sh") || true
        grep -q '^BOX_PERSIST_STAGED ' <<< "$staged" || die "could not stage the job's persistence on $LANE_POD; nothing was queued"
        note="${note:+$note }[persist $BP_TAG: $script -> $res]"
        script=$jobsh
    else
        bp_opt_out nvidia_central "submit $lane $script" || exit 1
    fi
    id=$(box "$NVQ ensure > /dev/null && $NVQ submit $(sq "$lane") $(sq "$n") $(sq "$cap") $(sq "$script") $(sq "$note")" < /dev/null) || exit 1
    if [ "$persist" = 1 ]; then
        bp_note_job "$(printf '%s\t%s\t%s\t%s' "$LANE_POD-$id" "$lane" "$1" "$res")"
    fi
    echo "$LANE_POD-$id"
}

# sourced: the functions above only (tools/cpu_central.sh)
[ "${BASH_SOURCE[0]}" = "$0" ] || return 0
cmd="${1:-}"; shift || true
case "$cmd" in up|install|down)
    [ "${MOJOLEARN_ORCHESTRATOR:-0}" = 1 ] || die "only the orchestrator provisions machines: '$cmd' needs MOJOLEARN_ORCHESTRATOR=1. A lane reports that it needs NVIDIA and waits." ;;
esac
case "$cmd" in
up)
    want=$NVC_PODS
    case "${1:-}" in
        --pods) want=${2:-}; shift 2 || true ;;
        --pods=*) want=${1#--pods=}; shift ;;
        '') ;;
        *) want=$1; shift ;;
    esac
    [ $# -eq 0 ] || die "up [--pods N | N]: unexpected '$*'"
    [[ "$want" =~ ^[1-9]$ ]] && [ "$want" -le $NVC_MAX_PODS ] || die "up [--pods N | N]: N is 1..$NVC_MAX_PODS"
    _req=$(nvc_check_request) || die "$_req; nothing rented"
    if [ "${MOJOLEARN_NVC_PRINT_REQUEST:-0}" = 1 ]; then echo "request: counts=$NVC_GPU_COUNTS gpus=$NVC_GPUS"; exit 0; fi
    [ "$NO_API" = 1 ] || load_key || die "no RunPod key (~/.mojolearn_runpod_key, mode 600)"
    # the account cap before any provider call (tools/rent_guard.sh counts every pod on the shared account, the
    # Mambik pods included); tools/dev_pod.sh checks it again before each create attempt
    [ "$NO_API" = 1 ] || bash "$ROOT/tools/rent_guard.sh" --own-cap="$NVC_MAX_PODS" || die "tools/rent_guard.sh refused (above); nothing rented"
    up_lock
    reconcile
    have=$(live_pods | grep -c . || true)
    [ "$have" -lt "$want" ] || { say "$have shared pod(s) already up ($(live_pods | tr '\n' ' ')); nothing rented"; exit 0; }
    bal=$(balance); [ -n "$bal" ] || die "could not read the RunPod balance; nothing rented"
    awk -v b="$bal" -v m="$NVC_MIN_BALANCE" 'BEGIN{exit !(b >= m)}' \
        || die "RunPod balance is \$$bal, under \$$NVC_MIN_BALANCE (NVC_MIN_BALANCE); nothing rented. Fund the account first."
    say "RunPod balance \$$bal; bringing the shared set from $have to $want pod(s)"
    # the container disk is sized from the release gate's disk plan (dev_pod.sh DISK_GB, tools/ops/gate_disk_plan.py:
    # the gate job's measured footprint + 20 GB headroom; 0.8.66 run t filled an 80 GB pod); the release gate job
    # itself refuses a pod with less free than its GATE_DISK_NEED_GB
    export MOJOLEARN_DEVPOD_DISK_GB="${MOJOLEARN_DEVPOD_DISK_GB:-$(python3 "$ROOT/tools/ops/gate_disk_plan.py" pod-gb 2>/dev/null || echo 80)}"
    say "container disk ${MOJOLEARN_DEVPOD_DISK_GB} GB per pod (tools/ops/gate_disk_plan.py pod-gb)"
    for k in $(pod_keys); do
        [ "$(live_pods | grep -c . || true)" -lt "$want" ] || break
        [ ! -f "$STATE_ROOT/$k/state.env" ] || continue
        made=0
        for c in $NVC_GPU_COUNTS; do
            w=$NVC_STOCK_WAIT; [ "$c" != 1 ] || w=$NVC_STOCK_WAIT_1
            say "$k: asking RunPod for ${c}x of: $NVC_GPUS (out-of-stock retry $w min)"
            # the exact create line, printed before it runs (2026-11-13: an `up` rented twice past the account cap
            # with nothing in its output naming the create); dev_pod.sh runs tools/rent_guard.sh before the create
            say "$k: CREATE: MOJOLEARN_DEVPOD_VIA_CENTRAL=1 MOJOLEARN_DEVPOD_GPU_COUNT=$c MOJOLEARN_DEVPOD_GPUS=$(sq "$NVC_GPUS")" \
                "MOJOLEARN_DEVPOD_RETRY_MINUTES=$w MOJOLEARN_DEVPOD_DISK_GB=$MOJOLEARN_DEVPOD_DISK_GB $DEVPOD up $k 60"
            if MOJOLEARN_DEVPOD_VIA_CENTRAL=1 MOJOLEARN_DEVPOD_GPU_COUNT=$c MOJOLEARN_DEVPOD_GPUS="$NVC_GPUS" \
                    MOJOLEARN_DEVPOD_RETRY_MINUTES=$w "$DEVPOD" up $k 60 2>&1 | tee "$TMPD/up-$k-$c.log"; then
                made=1; break
            fi
            grep -q 'out of stock' "$TMPD/up-$k-$c.log" || die "$k: dev_pod up failed, and not for stock (log above); stopping"
        done
        [ $made = 1 ] || die "$k: RunPod had none of $NVC_GPUS at any of ($NVC_GPU_COUNTS) GPUs; nothing more rented"
        ( install_pod $k ) || { say "$k: install failed; deleting it"; MOJOLEARN_NVC_DOWN=1 "$DEVPOD" down $k; exit 1; }
    done
    say "shared NVIDIA pods up: $(live_pods | tr '\n' ' ')"
    ;;
install) k="${1:?install <pod>}"; [ "$NO_API" = 1 ] || load_key || true; install_pod "$k" ;;
watch) k="${1:?watch <pod>}"; [ "$NO_API" = 1 ] || load_key || true; start_watch "$k" ;;
sync)
    lane="${1:-}"; lane_ok "$lane"; wt="${2:?sync <lane> <worktree>}"
    reconcile
    k=$(lane_pod "$lane"); [ -n "$k" ] || k=$(pick_pod)
    [ -n "$k" ] || die "no shared NVIDIA pod is up. Only the orchestrator brings them up (tools/nvidia_central.sh up); report it and wait"
    pod_env $k
    BOX_TIMEOUT=120 box "$NVQ ensure" < /dev/null || die "$k's queue is not accepting work (above); tools/nvidia_central.sh status"
    mkdir -p "$NVC_HOME/lanes/$lane/$lane"
    prev=$(cat "$NVC_HOME/lanes/$lane/pod" 2>/dev/null || true); echo $k > "$NVC_HOME/lanes/$lane/pod"
    [ -z "$prev" ] || [ "$prev" = "$k" ] || say "lane $lane moves from $prev (down) to $k; run 'sh $lane \"pixi install\"' there first"
    # dev_pod.sh's patch sync, pointed at /root/mojolearn-<lane> on the lane's pod
    grep -v '^BOX_DIR=\|^BOX_ENV=\|^PROVIDER=' "$STATE_ROOT/$k/state.env" > "$NVC_HOME/lanes/$lane/$lane/state.env"
    printf 'PROVIDER=central\nBOX_DIR=/root/mojolearn-%s\nBOX_ENV=\n' "$lane" >> "$NVC_HOME/lanes/$lane/$lane/state.env"
    MOJOLEARN_DEVPOD_STATE="$NVC_HOME/lanes/$lane" MOJOLEARN_DEVPOD_ALLOW_SELF=1 "$ROOT/tools/dev_pod.sh" sync "$lane" "$wt"
    BOX_TIMEOUT=60 box "$NVQ hold true" < /dev/null || true
    say "lane $lane is on $k ($GPU_COUNT GPU slots, $GPU); submit with: tools/nvidia_central.sh submit $lane <script>"
    ;;
submit) central_submit "$@" ;;
fast-pass)
    # THE PRE-FREEZE GPU PASS on the held NVIDIA pod (lane w503; tools/ops/fast_pass.sh, orchestrator only)
    # (not exec: this script's EXIT trap removes its scratch directory)
    rc=0; bash "$ROOT/tools/ops/fast_pass.sh" submit nvidia "$@" || rc=$?
    exit "$rc" ;;
stock)
    # READ-ONLY (lane release-family-1, 2026-11-28; the old graph's tools/release.py step box-stock, a by-hand check now): whether RunPod has one of
    # NVC_GPUS (the L40S by default) in stock for NVC_GPU_COUNTS' first count RIGHT NOW. One GraphQL GET of the GPU
    # types' stockStatus (tools/pick_box.sh's query); creates nothing, takes no lock, needs no orchestrator. Prints
    # `STOCK nvidia <gpu> <status>` and exits 0, or `NO-STOCK nvidia: ...` and exits 3. A snapshot: `up` still walks.
    load_key || die "no RunPod key (~/.mojolearn_runpod_key, mode 600)"
    count=${NVC_GPU_COUNTS%% *}
    curl -s -m 30 -K "$CURLRC" -H 'Content-Type: application/json' https://api.runpod.io/graphql \
        -d "{\"query\":\"query { gpuTypes { id lowestPrice(input:{gpuCount:${count:-1}}) { stockStatus } } }\"}" \
        > "$TMPD/stock.json" || die "the RunPod GPU types query failed"
    pick=$(NVC_GPUS="$NVC_GPUS" python3 -c '
import json, os, sys
d = json.load(open(sys.argv[1]))["data"]["gpuTypes"]
stock = {g["id"]: (g.get("lowestPrice") or {}).get("stockStatus") for g in d}
for gpu in [x.strip() for x in os.environ["NVC_GPUS"].split(",") if x.strip()]:
    if stock.get(gpu):
        print("%s|%s" % (gpu, stock[gpu])); break
' "$TMPD/stock.json" 2>/dev/null) || die "unreadable RunPod GPU types answer ($TMPD/stock.json)"
    if [ -n "$pick" ]; then echo "STOCK nvidia ${pick%%|*}: ${pick#*|} (${count:-1}x)"; exit 0; fi
    echo "NO-STOCK nvidia: none of $NVC_GPUS is in stock on RunPod for ${count:-1} GPU(s)"
    exit 3
    ;;
queue)
    for k in $(live_pods); do
        pod_env $k; echo "== $k: pod $POD_ID, $GPU_COUNT GPU ($GPU), \$$COST_HR/hr"
        BOX_TIMEOUT=120 box "$NVQ queue" < /dev/null || echo "(no answer from $k)"
    done
    [ -n "$(live_pods)" ] || echo "no shared NVIDIA pod is up (only the orchestrator brings them up: tools/nvidia_central.sh up)"
    ;;
status)
    if [ -n "${1:-}" ]; then split_id "$1"; pod_env $JOB_POD; box "$NVQ status $(sq "$JOB_N")" < /dev/null; exit; fi
    reconcile
    for k in $(live_pods); do
        pod_env $k
        echo "== $k: pod $POD_ID, $GPU_COUNT GPU ($GPU), \$$COST_HR/hr, ssh ${SSH_TARGET}"
        echo "lanes: $(for f in "$NVC_HOME"/lanes/*/pod; do [ -f "$f" ] && [ "$(cat "$f")" = $k ] && basename "$(dirname "$f")"; done | tr '\n' ' ')"
        echo "watcher: $(tail -1 "$(ls -d "$STATE_ROOT/$k"/watch-* 2>/dev/null | tail -1)/watch.log" 2>/dev/null || echo none)"
        BOX_TIMEOUT=120 box "$NVQ lease-check; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null; echo; $NVQ queue" < /dev/null || echo "(no answer from $k)"
    done
    [ -n "$(live_pods)" ] || echo "no shared NVIDIA pod is up (only the orchestrator brings them up: tools/nvidia_central.sh up)"
    ;;
log)
    split_id "${1:?log <id> [N]}"; nl="${2:-40}"; [[ "$nl" =~ ^[0-9]+$ ]] || die "N is a line count"
    pod_env $JOB_POD; box "tail -n $nl $QD/$JOB_N/log" < /dev/null
    ;;
cancel)
    lane="${1:-}"; lane_ok "$lane"; split_id "${2:?cancel <lane> <id>}"
    pod_env $JOB_POD; box "$NVQ cancel $(sq "$lane") $(sq "$JOB_N")" < /dev/null
    ;;
run)
    lane="${1:-}"; lane_ok "$lane"; shift; n=1; wait_min=120
    while [ $# -gt 0 ]; do
        case "$1" in
            --gpus) n="${2:?--gpus N}"; shift 2 ;;
            --wait) wait_min="${2:?--wait MIN}"; shift 2 ;;
            *) break ;;
        esac
    done
    [ $# -gt 0 ] || die "run needs a command"
    need_lane_pod "$lane"
    [[ "$n" =~ ^[1-9][0-9]*$ ]] && [ "$n" -le "$GPU_COUNT" ] || die "--gpus must be 1..$GPU_COUNT on $LANE_POD"
    user_cmd="$*"
    remote="set -u; $NVQ ensure > /dev/null || exit 1; mkdir -p $LOCKD; N=$n; T=\$(cat $QD/slots); deadline=\$(( \$(date +%s) + $wait_min * 60 )); said=0
while :; do
    got=''; fds=''
    pend=\$(cat $QD/pending 2>/dev/null || echo 0)
    [ \"\$pend\" -gt 0 ] 2>/dev/null && T0=0 || T0=\$T
    for g in \$(seq 0 \$((T0 - 1))); do
        exec {fd}>$LOCKD/gpu\$g.lock
        if flock -n \$fd; then got=\"\$got \$g\"; fds=\"\$fds \$fd\"; [ \$(echo \$got | wc -w) -ge \$N ] && break
        else exec {fd}>&-; fi
    done
    [ \$(echo \$got | wc -w) -ge \$N ] && break
    for f in \$fds; do exec {f}>&-; done
    [ \$(date +%s) -lt \$deadline ] || { echo 'nvidia_central: no free GPU slot within $wait_min min' >&2; exit 75; }
    [ \$said = 1 ] || { echo 'nvidia_central: waiting for '\$N' free GPU slot(s) (queued jobs go first; use submit to hold a place in line)...' >&2; said=1; }
    sleep 5
done
for g in \$got; do printf 'lane=%s pid=%s utc=%s cmd=%s\n' $(sq "$lane") \$\$ \$(date -u +%FT%TZ) $(sq "${user_cmd:0:160}") > $LOCKD/gpu\$g.owner; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=\$(echo \$got | tr ' ' ,)
echo \"nvidia_central: $lane on GPU(s) \$CUDA_VISIBLE_DEVICES of $LANE_POD ($POD_ID)\" >&2
$BOX_PATH; cd /root/mojolearn-$lane && bash -c $(sq "$user_cmd")"
    BOX_TIMEOUT=$(( (wait_min + 240) * 60 )) box "$remote"
    ;;
sh)
    lane="${1:-}"; lane_ok "$lane"; shift; [ $# -gt 0 ] || die "sh needs a command"
    need_lane_pod "$lane"
    # every GPU hidden (an invalid index shows no device); `hold` keeps the pod's lease busy while it runs
    inner="mkdir -p /root/mojolearn-$lane; export CUDA_VISIBLE_DEVICES=-1; $BOX_PATH; cd /root/mojolearn-$lane && bash -c $(sq "$*")"
    BOX_TIMEOUT=14400 box "$NVQ hold $(sq "$inner")"
    ;;
ssh-target)
    # the "<ssh flags+target>" of the lane's pod, for tools/dataset_store.sh stage (tools/ops/measure_candidate.py)
    lane="${1:-}"; lane_ok "$lane"; need_lane_pod "$lane"
    echo "$SSH_OPTS $SSH_TARGET"
    ;;
fetch)
    lane="${1:-}"; lane_ok "$lane"; p="${2:?fetch <lane> <path> <local dir>}"; out="${3:?local dir}"
    need_lane_pod "$lane"; mkdir -p "$out"
    case "$p" in /*) dir=$(dirname "$p"); base=$(basename "$p") ;; *) dir=/root/mojolearn-$lane/$(dirname "$p"); base=$(basename "$p") ;; esac
    box "tar -C $(sq "$dir") -czf - $(sq "$base")" < /dev/null | tar -C "$out" -xzf - || die "fetch of $p failed"
    say "fetched $p -> $out/$base"
    ;;
down)
    [ "$NO_API" = 1 ] || load_key || die "no RunPod key"
    force=0; keys=''
    for a in "$@"; do case "$a" in --force) force=1 ;; --all) keys=$(live_pods) ;; nvc[0-9]) keys="$keys $a" ;; *) die "down <pod>|--all [--force]" ;; esac; done
    [ -n "$keys" ] || die "down <pod>|--all [--force]"
    for k in $keys; do
        pod_env $k
        # queued counted from the job records, not $QD/pending: the dispatcher writes that file once a pass, so a job
        # submitted since its last pass was missing and down deleted the pod under it
        busy=$(BOX_TIMEOUT=60 box "grep -lx queued $QD/[0-9]*/status 2>/dev/null | wc -l; grep -lE '^(starting|running)\$' $QD/[0-9]*/status 2>/dev/null | wc -l" < /dev/null | tr '\n' ' ' || true)
        set -- $busy
        if [ "${1:-0}" != 0 ] || [ "${2:-0}" != 0 ]; then
            [ $force = 1 ] || die "$k has ${1:-0} queued and ${2:-0} running job(s); it goes down by itself $NVC_IDLE_MIN min after they finish (or pass --force)"
        fi
        MOJOLEARN_NVC_DOWN=1 "$DEVPOD" down $k
        for f in "$NVC_HOME"/lanes/*/pod; do [ -f "$f" ] && [ "$(cat "$f")" = $k ] && rm -f "$f"; done
    done
    # box-job uploads expire after 30 days unless pinned (AGENTS.md "What a run keeps"): once per down, never a watcher
    python3 "$ROOT/tools/box_persist.py" expire --days 30 --apply || say "WARNING: box_persist.py expire failed; the next down retries"
    ;;
evidence)
    # THE DEVICE COLUMN'S REPOSITORY COPY (lane w100-gpu-evidence; tools/ops/verdict_table.py THE DEVICE COLUMNS), the
    # mirror of tools/cpu_central.sh evidence: a finished device job's results (fetched from R2 by its id, or a results
    # directory already on the Mac: an AMD steward run, the laptop's Apple run) are merged into the Mac's copy of the
    # column's table first ($NVC_HOME/tables/<column>/table, red rows included: what the next submit stages), then
    # docs/tests/latest/verdicts-<column>.tsv and logs/<column>/ are written in THIS checkout, only when every planned row
    # of that sha on that column is present, of its key and passed, and the job was not filtered; otherwise nothing is
    # written and every such row is named (exit 1). The CPU column's files are kept.
    src=''; dest=''; id=''
    while [ $# -gt 0 ]; do
        case "$1" in
            --run) src=${2:?--run DIR}; shift 2 ;;
            --dest) dest=${2:?--dest DIR}; shift 2 ;;
            -*) die "evidence <id> | --run DIR [--dest DIR]: unexpected '$1'" ;;
            *) [ -z "$id" ] || die "evidence <id> | --run DIR: one id"; id=$1; shift ;;
        esac
    done
    if [ -z "$src" ]; then
        [ -n "$id" ] || die "evidence <id> | --run DIR [--dest DIR]"
        # the whole id at the start of a record line (`<pod>-<n><TAB>...`, bp_note_job): `0001` alone, or nvc1-0001
        # inside xnvc1-0001, never picks another pod's job (audit w100a-gpu-evidence)
        [[ "$id" =~ ^[A-Za-z0-9._]+-[0-9]+$ ]] || die "evidence <id>: an id is <pod>-<n> as submit printed it (e.g. nvc1c-0001), not '$id'"
        hits=$(grep -l "^$id"$'\t' "${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}"/*/job.txt 2> /dev/null || true)
        [ -n "$hits" ] || die "no persisted job record names $id (its R2 tag is unknown)"
        # shellcheck disable=SC2086
        tag=$(basename "$(dirname "$(ls -t $hits | sed -n 1p)")")
        src=${dest:-$HOME/mojolearn-evidence/verdict-runs/$tag}
        python3 "$ROOT/tools/box_persist.py" fetch --tag "$tag" --dest "$src" --extract > "$TMPD/evidence-fetch.log" 2>&1 \
            || { tail -n 5 "$TMPD/evidence-fetch.log" >&2; die "could not fetch $tag into $src"; }
    fi
    # --device: a CPU column job's results are refused here (their write is tools/cpu_central.sh evidence, which
    # first requires the job's summary green)
    python3 "$ROOT/tools/ops/verdict_table.py" --repo "$ROOT" write --run "$src" --device --table-copy "$NVC_HOME/tables"
    ;;
*) sed -n 2,33p "$0"; exit 2 ;;
esac
