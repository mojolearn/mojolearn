#!/bin/bash
# tools/do_amd_steward.sh -- THE SHARED AMD STEWARD on one DigitalOcean GPU
# droplet ("treat AMD like Apple", 2026-09-27). Lanes that hold no AMD box of
# their own submit AMD identity checks to it with tools/apple_steward.py
# (steward `do-amd`), exactly as they submit to the cloud Macs; it works its
# queue one request at a time on its one GPU (the old tools/algos_lane_check.sh
# requests are gone with it, at 838ad63a2e; an AMD column is the core verify,
# tools/ops/core_verify_column.sh).
#
#   tools/do_amd_steward.sh up [minutes]    RENTS the droplet (one GPU droplet per
#                                           account: takes /tmp/mojolearn-do-gpu.lock and
#                                           holds it for the droplet's life), bootstraps
#                                           git, pixi, the repo at origin/main, and starts
#                                           the steward as a systemd service
#   tools/do_amd_steward.sh extend [minutes]   the heartbeat: moves BOTH deadlines (on-droplet
#                                           self-destruct and Mac dead-man) to now + minutes
#   tools/do_amd_steward.sh update [sha]    the droplet's tree to origin/main (or a pushed sha), steward restarted
#                                           (drains: claims nothing new, waits for the running work; the queue never moves)
#   tools/do_amd_steward.sh run [--no-persist] [--records-r2 FILE] <tag> <results-dir> <command>
#                                           THE WAY TO LAUNCH A DROPLET JOB: <command> in /root/mojolearn as root,
#                                           under tools/box_persist_run.sh, so <results-dir> (relative to the tree)
#                                           persists to R2 from the droplet (measurements/box-jobs/<date>/<tag>-..)
#                                           every 10 min and on any exit, also when the droplet self-destructs
#   tools/do_amd_steward.sh fast-pass <commit> --cpu-job <id>|--cpu-tag TAG
#                                           ORCHESTRATOR ONLY. THE PRE-FREEZE GPU PASS (lane w503): the gate's fast
#                                           checks alone, before a freeze (tools/ops/fast_pass.sh submit amd)
#   tools/do_amd_steward.sh ssh <command>   one command on the droplet, as root (status and housekeeping only)
#   tools/do_amd_steward.sh ssh-target      prints "<ssh flags> root@<ip>" (for tools/dataset_store.sh stage)
#   tools/do_amd_steward.sh status          droplet, deadlines, service, queue
#   tools/do_amd_steward.sh stock           READ-ONLY: is one of the sizes in stock in a region now (exit 0/3);
#                                           the same check `up` makes, with no lock and no droplet
#   tools/do_amd_steward.sh down            DELETE, verify 404, disarm, release the lock
#
# THE LEASE. Both dead-men read a DEADLINE FILE instead of sleeping a fixed
# time, so `extend` is one atomic write on each side and two extends can
# never leave a stale timer behind. On the droplet the self-destruct is a
# MOJOLEARN_STEWARD_PROVISION_ONLY=1 stops after state and fixed lease guards;
# it requires MOJOLEARN_RENTAL_OWNER and MOJOLEARN_RENTAL_TASK, and starts no
# bootstrap or steward queue service. The default keeps the existing flow.
#
# systemd service (Restart=always, so it survives a reboot) that DELETEs its
# own droplet when the deadline passes or its deadline file is missing or
# unreadable (fail safe). On the Mac a nohup'd loop DELETEs the droplet by
# id and by name when the Mac deadline (droplet deadline + 10 min) passes.
# The allocator (~/mojolearn-evidence/devpods/amd_allocator.sh) calls
# `extend 120` hourly; a steward nobody renews ends by itself.
#
# SIZE. gpu-mi300x1-192gb when DigitalOcean has it in a region, else
# gpu-mi325x1-256gb (also gfx942, CDNA3: the same codegen target). Override:
# MOJOLEARN_STEWARD_DO_SIZES (comma list, in order), _DO_REGIONS.
# On AMD compare NUMBERS, never .so digests: gfx942 codegen from a cold Mojo
# cache varies run to run (tools/dev_pod.sh header).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
S="${MOJOLEARN_STEWARD_DO_STATE:-$HOME/mojolearn-evidence/do-amd-steward}"
DO_API=https://api.digitalocean.com/v2
DO_TOKFILE="${MOJOLEARN_DO_TOKEN_FILE:-$HOME/.mojolearn_do_token}"
DO_GPU_LOCK="${MOJOLEARN_DO_GPU_LOCK:-/tmp/mojolearn-do-gpu.lock}"
DO_SIZES="${MOJOLEARN_STEWARD_DO_SIZES:-gpu-mi300x1-192gb,gpu-mi325x1-256gb}"
DO_REGIONS="${MOJOLEARN_STEWARD_DO_REGIONS:-}"      # empty: any region the size lists
DO_IMAGE="${MOJOLEARN_STEWARD_DO_IMAGE:-188571990}"  # ROCm 6.4.1 on Ubuntu 24.04
DO_SSH_KEY_FP="df:f7:6b:0c:56:da:48:a5:6f:6d:ae:44:af:de:f3:0b"   # ~/.ssh/id_ed25519
# Provision-only campaigns can use the same single-GPU rental/retention
# machinery with an explicit image/size and an accurately named owned box.
DO_TAG="${MOJOLEARN_STEWARD_DO_TAG:-mojolearn-steward}"
NAME="${MOJOLEARN_STEWARD_DO_NAME:-mojolearn-steward-do-amd}"
case "$DO_TAG:$NAME" in *[!A-Za-z0-9:-]*|:*|*:) echo "invalid rental name/tag" >&2; exit 2 ;; esac
REPO_URL="${MOJOLEARN_DEVPOD_REPO_URL:-https://github.com/mojolearn/mojolearn.git}"
G=/root/.mojolearn-steward-guard
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o BatchMode=yes -i $HOME/.ssh/id_ed25519 -o IdentitiesOnly=yes"

die() { echo "do-amd-steward: $*" >&2; exit 1; }
say() { echo "do-amd-steward: $*"; }
now() { date +%s; }
TMPD="$(mktemp -d "${TMPDIR:-/tmp}/do-steward.XXXXXX")"
trap 'rm -rf "$TMPD"' EXIT
. "$ROOT/tools/box_persist_lib.sh"

load_token() {
    [ -f "$DO_TOKFILE" ] || die "no DigitalOcean token ($DO_TOKFILE)"
    _t=""; IFS= read -r _t < "$DO_TOKFILE" || [ -n "$_t" ] || die "empty token file"
    _t="${_t//[$'\t\r\n ']/}"
    ( umask 077; printf 'header = "Authorization: Bearer %s"\nsilent\nshow-error\n' "$_t" > "$TMPD/curlrc" )
    _t=""
}
do_call() {  # METHOD PATH [json]; DO_CODE, body in $TMPD/do.body
    if [ -n "${3:-}" ]; then
        DO_CODE=$(curl -K "$TMPD/curlrc" --max-time 120 -o "$TMPD/do.body" -w '%{http_code}' -X "$1" \
            -H 'Content-Type: application/json' --data-binary "@$3" "$DO_API/$2") || DO_CODE=000
    else
        DO_CODE=$(curl -K "$TMPD/curlrc" --max-time 120 -o "$TMPD/do.body" -w '%{http_code}' -X "$1" "$DO_API/$2") || DO_CODE=000
    fi
}
jq_py() { python3 -c "import json,sys; d=json.load(open('$TMPD/do.body')); $1" 2>/dev/null || true; }
bx() {  # seconds command; as root on the droplet
    # shellcheck disable=SC2086
    perl -e 'alarm shift; exec @ARGV' "$1" ssh $SSH_OPTS "root@$IP" "$2"
}
load_state() { [ -f "$S/state.env" ] || die "no steward droplet ($S/state.env); run: $0 up"; . "$S/state.env"; }

arm_mac_deadman() {  # writes the Mac deadman once; it reads $S/mac_deadline
    ( umask 077; mkdir -p "$S/deadman"; cp "$TMPD/curlrc" "$S/deadman/curlrc" )
    cat > "$S/deadman/deadman.sh" <<DM
#!/bin/sh
# tools/do_amd_steward.sh's Mac dead-man: DELETEs the steward droplet (by id
# and by name under tag $DO_TAG) once $S/mac_deadline passes.
set -u
trap '' HUP INT
while :; do
    d=\$(cat '$S/mac_deadline' 2>/dev/null); case "\$d" in ''|*[!0-9]*) d=0 ;; esac
    [ "\$(date +%s)" -ge "\$d" ] && break
    [ -d '$S' ] || exit 0
    sleep 30
done
L='$S/deadman/deadman.log'
echo "\$(date -u +%FT%TZ) dead-man firing" >> "\$L"
ids="\$(cat '$S/droplet_id' 2>/dev/null)"
curl -K '$S/deadman/curlrc' --max-time 60 -o '$S/deadman/list.json' '$DO_API/droplets?tag_name=$DO_TAG&per_page=200' >> "\$L" 2>&1
ids="\$ids \$(python3 -c 'import json,sys; print(" ".join(str(x["id"]) for x in json.load(open(sys.argv[1])).get("droplets", []) if x.get("name") == sys.argv[2]))' '$S/deadman/list.json' '$NAME' 2>/dev/null)"
for id in \$ids; do
    c=\$(curl -K '$S/deadman/curlrc' --max-time 60 -o /dev/null -w '%{http_code}' -X DELETE "$DO_API/droplets/\$id" 2>> "\$L")
    echo "\$(date -u +%FT%TZ) DELETE \$id -> \$c" >> "\$L"
done
DM
    sh -n "$S/deadman/deadman.sh" || die "the Mac dead-man did not compose"
    nohup sh -c 'trap "" HUP INT; exec sh "$0"' "$S/deadman/deadman.sh" > /dev/null 2>&1 < /dev/null &
    echo $! > "$S/deadman.pid"; sleep 1
    kill -0 "$(cat "$S/deadman.pid")" 2>/dev/null || die "the Mac dead-man did not start"
}
set_mac_deadline() { printf '%s\n' "$1" > "$S/mac_deadline.tmp" && mv "$S/mac_deadline.tmp" "$S/mac_deadline"; }

selfkill_unit() {  # droplet id -> the on-droplet script + unit, on stdout as a shell installer
    cat <<INST
set -e
umask 077; mkdir -p $G
cat > $G/selfkill.sh <<'SK'
#!/bin/sh
# tools/do_amd_steward.sh's ON-DROPLET self-destruct: DELETEs droplet $1 when
# $G/deadline passes, or when that file is missing or unreadable.
set -u
while :; do
    d=\$(cat $G/deadline 2>/dev/null); case "\$d" in ''|*[!0-9]*) d=0 ;; esac
    [ "\$(date +%s)" -ge "\$d" ] && break
    sleep 20
done
# every box-persisted job's results to R2 before the delete (tools/box_persist_run.sh; bounded at 120 s)
[ ! -f /root/box-persist/bin/box_persist_run.sh ] || bash /root/box-persist/bin/box_persist_run.sh --flush-all 120 >> $G/selfkill.out 2>&1 || true
n=1
while [ \$n -le 40 ]; do
    c=\$(curl -K $G/curlrc --max-time 60 -o $G/selfkill.body -w '%{http_code}' -X DELETE '$DO_API/droplets/$1')
    echo "\$(date -u +%FT%TZ) DELETE $1 attempt \$n -> \$c" >> $G/selfkill.out
    case "\$c" in 2*|404) sleep 3600 ;; esac
    sleep 15; n=\$((n + 1))
done
SK
chmod 700 $G/selfkill.sh
cat > /etc/systemd/system/mojolearn-selfkill.service <<'UNIT'
[Unit]
Description=mojolearn steward self-destruct (DELETE this droplet at $G/deadline)
After=network-online.target
[Service]
ExecStart=/bin/sh $G/selfkill.sh
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now mojolearn-selfkill.service
sleep 2; systemctl is-active mojolearn-selfkill.service
INST
}
set_box_deadline() {  # epoch
    bx 60 "printf '%s\n' $1 > $G/deadline.tmp && mv $G/deadline.tmp $G/deadline && cat $G/deadline && systemctl is-active mojolearn-selfkill.service" < /dev/null
}

steward_unit() {
    cat <<'INST'
set -e
cat > /etc/systemd/system/mojolearn-steward.service <<'UNIT'
[Unit]
Description=mojolearn AMD steward (tools/apple_steward.py work --steward do-amd)
After=network-online.target
[Service]
WorkingDirectory=/root/mojolearn
Environment=HOME=/root
Environment=PATH=/root/.pixi/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
Environment=MOJOLEARN_STEWARD_REPO=/root/mojolearn
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/python3 /root/mojolearn/tools/apple_steward.py work --steward do-amd
Restart=always
RestartSec=30
# a job process the kernel OOM-kills must not stop the service (and kill every
# other job with it): the job fails by itself (2026-09-29, a 157 GB DBSCAN arm)
OOMPolicy=continue
StandardOutput=append:/root/mojolearn-steward.log
StandardError=append:/root/mojolearn-steward.log
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable mojolearn-steward.service
systemctl restart mojolearn-steward.service
sleep 3; systemctl is-active mojolearn-steward.service
INST
}
# THE SYSTEM PYTHON'S PACKAGES (lane w492, 2026-12-18). The release's GPU gate on the droplet runs Python with the
# system python3 where the tree has no pixi environment: tools/ops/capi_wheel.py smoke makes its venv with
# `python3 -m venv` and tools/release_core_columns.py runs the column's catalog step (tools/ops/core_verify_catalog.py,
# numpy's default_rng) with the interpreter it runs under. The image (Ubuntu 24.04) ships neither the venv module
# (python3-venv: `ensurepip is not available`) nor numpy: the 0.9.1 gate's smoke failed on `python3 -m venv` and the
# catalog read "No module named 'numpy'" (catalog_rc=1 under a VERIFIED verify;
# ~/mojolearn-evidence/release/0.9.1/70f9a2d20f23/gate-amd/final/core-verify/hip/catalog.log). Installed by `up` and
# checked by every `update` (a droplet booted before this line gets them at its next update), idempotent: apt runs
# only when one is missing. The catalog itself runs with the package's own dependencies (the venv the gate builds);
# numpy here is for the interpreter that makes that venv and for any tool run with the system python.
box_packages() {
    bx 900 'export DEBIAN_FRONTEND=noninteractive
python3 -c "import ensurepip, numpy" > /dev/null 2>&1 || {
    for i in $(seq 1 60); do fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1 || break; sleep 5; done
    apt-get -o DPkg::Lock::Timeout=300 update -qq && apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-venv python3-numpy
} > /root/box-packages.log 2>&1 || { echo "apt failed (/root/box-packages.log on the droplet), its last lines:"; tail -n 8 /root/box-packages.log; }
python3 -c "import ensurepip, numpy; print(\"PYOK numpy\", numpy.__version__)"' < /dev/null 2>&1 | tee "$TMPD/py.out"
    grep -q '^PYOK ' "$TMPD/py.out" || die "the droplet's python3 has no venv module or no numpy (apt python3-venv python3-numpy failed)"
}
tree_to() {  # sha: /root/mojolearn (a shallow git tree) checked out at sha
    bx 1800 "set -e; mkdir -p /root/mojolearn && cd /root/mojolearn
[ -d .git ] || { git init -q . && git remote add origin $REPO_URL; }
git config --global --add safe.directory '*' 2>/dev/null || true
git fetch -q --depth=1 origin $1
git checkout -q --detach -f $1
echo HEAD=\$(git rev-parse HEAD)" < /dev/null | tee "$TMPD/tree.out"
    grep -qx "HEAD=$1" "$TMPD/tree.out" || die "the droplet's tree is not at $1"
}

stock_pick() {  # after `do_call GET sizes`: "<size> <regions> <price>" of the first of DO_SIZES in stock, or nothing
    # A listing that did not answer 200 is NOT a stock answer (lane verify-strength-1, 2026-11-28): it used to
    # return nothing here, which `up` read as "none in stock". Every caller checks DO_CODE and dies before calling
    # this; this refusal (status 2, a line on stderr) is the backstop for a caller that does not.
    if [ "$DO_CODE" != 200 ]; then
        echo "stock_pick: the DigitalOcean sizes listing answered HTTP $DO_CODE; that is an error, not an empty stock" >&2
        return 2
    fi
    jq_py "
want=[x for x in '$DO_SIZES'.split(',') if x]; regs=[x for x in '$DO_REGIONS'.split(',') if x]
sz={s['slug']:s for s in d['sizes']}
for w in want:
    s=sz.get(w)
    if not s or not s.get('available'): continue
    r=[x for x in s.get('regions') or [] if not regs or x in regs]
    if r: print(w, ','.join(r), s['price_hourly']); break"
}

cmd="${1:-}"; shift || true
case "$cmd" in
stock)
    # READ-ONLY (lane release-family-1, 2026-11-28; tools/release.py step box-stock): the stock check `up` makes,
    # alone: one GET of the sizes, no lock, no droplet, no deadline. 0.9.0 found no MI300X 80 minutes in, after the
    # L40S was rented. Prints `STOCK amd <size> <regions> $<price>/h` (exit 0) or `NO-STOCK amd: ...` (exit 3).
    load_token
    do_call GET "sizes?per_page=200"
    [ "$DO_CODE" = 200 ] || die "the DigitalOcean sizes listing answered HTTP $DO_CODE"
    pick=$(stock_pick) || die "the stock pick failed on the sizes listing"
    if [ -n "$pick" ]; then read -r SIZE REGS PRICE <<< "$pick"; echo "STOCK amd $SIZE $REGS \$$PRICE/h"; exit 0; fi
    echo "NO-STOCK amd: none of $DO_SIZES is in stock in a region${DO_REGIONS:+ of $DO_REGIONS}"
    exit 3
    ;;
up)
    minutes="${1:-240}"
    # An explicitly owned release run needs the fixed rental guards, but no
    # persistent queue service, source bootstrap or compiler environment.
    if [ "${MOJOLEARN_STEWARD_PROVISION_ONLY:-0}" = 1 ]; then
        [ -n "${MOJOLEARN_RENTAL_OWNER:-}" ] && [ -n "${MOJOLEARN_RENTAL_TASK:-}" ] \
            || die "provision-only requires MOJOLEARN_RENTAL_OWNER and MOJOLEARN_RENTAL_TASK"
    fi
    mkdir -p "$S"; load_token
    if [ -f "$S/state.env" ]; then
        # A RECORDED DROPLET THAT IS GONE (lane w506, 2026-12-19). On 2026-12-19 the droplet of the day before had
        # destroyed itself at its deadline; its state.env stayed, `up` refused ("down it first"), `down` had nothing to
        # take down, and the 0.9.1 AMD gate waited on a hand cleanup. The provider is asked for the recorded droplet:
        # only its own answer "no such droplet" (HTTP 404) sets the record aside; a droplet that exists, or any other
        # answer, refuses as before. Nothing is deleted at the provider here and the record is kept under another name.
        _gone_id=$(awk -F= '$1 == "DROPLET_ID" { print $2; exit }' "$S/state.env")
        case "$_gone_id" in ''|*[!0-9]*) die "a steward droplet exists ($S/state.env); down it first" ;; esac
        do_call GET "droplets/$_gone_id"
        [ "$DO_CODE" = 404 ] || die "a steward droplet exists ($S/state.env; the provider answers HTTP $DO_CODE for droplet $_gone_id); down it first"
        say "the recorded droplet $_gone_id is gone at the provider (HTTP 404); its record is set aside and a new droplet is brought up"
        _p=$(cat "$S/deadman.pid" 2>/dev/null || true); [ -z "$_p" ] || kill "$_p" 2>/dev/null || true
        mv "$S/state.env" "$S/state.env.gone.$(date -u +%Y%m%dT%H%M%SZ)"
        # the account's one-GPU lock that rental took (its owner file names this script): released with it
        if [ -f "$DO_GPU_LOCK/owner" ] && grep -q '^lane=do-amd-steward$' "$DO_GPU_LOCK/owner"; then rm -rf "$DO_GPU_LOCK"; fi
    fi
    mkdir "$DO_GPU_LOCK" 2>/dev/null || die "$DO_GPU_LOCK is held (one GPU droplet per account): $(tr '\n' ' ' < "$DO_GPU_LOCK/owner" 2>/dev/null)"
    { echo "lane=do-amd-steward"; echo "script=tools/do_amd_steward.sh"; echo "pid=$$"; echo "utc=$(date -u +%FT%TZ)"; } > "$DO_GPU_LOCK/owner"
    do_call GET "droplets?per_page=200"
    [ "$DO_CODE" = 200 ] || die "droplet listing HTTP $DO_CODE"
    [ "$(jq_py 'print("yes" if any(str(x.get("size_slug","")).startswith("gpu-") for x in d["droplets"]) else "no")')" = no ] \
        || die "a GPU droplet already runs on the account (one allowed)"
    do_call GET "sizes?per_page=200"
    # an error from the listing is an error, never "none in stock" (lane verify-strength-1, 2026-11-28)
    [ "$DO_CODE" = 200 ] || { rm -rf "$DO_GPU_LOCK"; die "the DigitalOcean sizes listing answered HTTP $DO_CODE (an API error, not a stock answer); nothing was rented"; }
    pick=$(stock_pick) || { rm -rf "$DO_GPU_LOCK"; die "the stock pick failed on the sizes listing; nothing was rented"; }
    [ -n "$pick" ] || { rm -rf "$DO_GPU_LOCK"; die "none of $DO_SIZES is in stock in a region"; }
    read -r SIZE REGS PRICE <<< "$pick"
    say "size $SIZE at \$$PRICE/h, regions $REGS"
    set_mac_deadline $(( $(now) + 1800 + minutes * 60 + 600 ))
    arm_mac_deadman
    DROPLET_ID=""
    for REGION in ${REGS//,/ }; do
        printf '{"name":"%s","region":"%s","size":"%s","image":%s,"ssh_keys":["%s"],"tags":["%s"]}\n' \
            "$NAME" "$REGION" "$SIZE" "$DO_IMAGE" "$DO_SSH_KEY_FP" "$DO_TAG" > "$TMPD/create.json"
        say "creating $NAME ($SIZE) in $REGION. THE BILL STARTS HERE."
        # the exact create call, printed before it runs (2026-11-13; the request body carries no secret)
        say "CREATE: POST $DO_API/droplets $(cat "$TMPD/create.json")"
        do_call POST droplets "$TMPD/create.json"
        DROPLET_ID=$(jq_py 'print(d["droplet"]["id"])')
        [ -n "$DROPLET_ID" ] && break
        say "create in $REGION refused (HTTP $DO_CODE): $(head -c 300 "$TMPD/do.body")"
    done
    if [ -z "$DROPLET_ID" ]; then
        sleep 10; do_call GET "droplets?tag_name=$DO_TAG&per_page=200"
        [ -z "$(jq_py 'print(" ".join(str(x["id"]) for x in d["droplets"]))')" ] || die "no id parsed but a tagged droplet exists; the Mac dead-man stays armed"
        kill "$(cat "$S/deadman.pid")" 2>/dev/null || true; rm -rf "$S" "$DO_GPU_LOCK"
        die "nothing was created"
    fi
    echo "$DROPLET_ID" > "$S/droplet_id"
    IP=""; t0=$(now)
    while [ $(( $(now) - t0 )) -lt 900 ]; do
        do_call GET "droplets/$DROPLET_ID"
        IP=$(jq_py 'x=d["droplet"]; print(next((n["ip_address"] for n in x["networks"]["v4"] if n["type"]=="public"),"") if x["status"]=="active" else "")')
        # capture then test, never `| grep -q` under pipefail: grep's early exit can SIGPIPE the writer and read a
        # reachable droplet as unreachable (tools/ops/check_pipefail_pipes.py); the ssh must still succeed
        if [ -n "$IP" ] && _ssh_out=$(bx 30 'echo SSH-OK' < /dev/null 2>/dev/null) && grep -q SSH-OK <<< "$_ssh_out"; then break; fi
        IP=""; sleep 10
    done
    printf 'DROPLET_ID=%q\nIP=%q\nSIZE=%q\nREGION=%q\nPRICE=%q\nCREATED=%q\n' "$DROPLET_ID" "$IP" "$SIZE" "$REGION" "$PRICE" "$(date -u +%FT%TZ)" > "$S/state.env"
    [ -n "$IP" ] || die "no ssh after 900s; the Mac dead-man stays armed (run: $0 down)"
    say "droplet $DROPLET_ID at $IP"
    # the self-destruct BEFORE any work
    bx 60 "umask 077; mkdir -p $G && cat > $G/curlrc" < "$TMPD/curlrc" || die "could not deliver the token"
    bx 60 "printf '%s\n' $(( $(now) + minutes * 60 )) > $G/deadline" < /dev/null
    selfkill_unit "$DROPLET_ID" > "$TMPD/sk.sh"
    bx 120 'bash -s' < "$TMPD/sk.sh" | tee "$TMPD/sk.out"
    grep -qx active "$TMPD/sk.out" || die "the on-droplet self-destruct is not active; run: $0 down"
    set_mac_deadline $(( $(now) + minutes * 60 + 600 ))
    say "self-destruct active on the droplet; lease ${minutes} min"
    if [ "${MOJOLEARN_STEWARD_PROVISION_ONLY:-0}" = 1 ]; then
        printf 'RENTAL_OWNER=%q\nRENTAL_TASK=%q\nPROVISION_ONLY=1\n' \
            "$MOJOLEARN_RENTAL_OWNER" "$MOJOLEARN_RENTAL_TASK" >> "$S/state.env"
        say "provisioned owned droplet $DROPLET_ID; bootstrap and steward service deferred"
        exit 0
    fi
    bx 900 'export DEBIAN_FRONTEND=noninteractive; for i in $(seq 1 60); do fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1 || break; sleep 5; done
command -v git > /dev/null || { apt-get -o DPkg::Lock::Timeout=300 update -qq && apt-get -o DPkg::Lock::Timeout=300 install -y -qq git; } > /dev/null
[ -x /root/.pixi/bin/pixi ] || curl -fsSL https://pixi.sh/install.sh | bash > /dev/null 2>&1
/root/.pixi/bin/pixi --version; rocminfo | grep -m1 -o "gfx[0-9a-f]*"' < /dev/null | tee "$TMPD/boot.out"
    grep -q '^gfx942' "$TMPD/boot.out" || die "rocminfo does not read gfx942"
    box_packages
    tree_to "$(git -C "$ROOT" rev-parse origin/main)"
    # the last line captured (tail reads all its input), then tested: never `| grep -qx` under pipefail
    steward_unit > "$TMPD/st.sh"
    { _st_last=$(bx 120 'bash -s' < "$TMPD/st.sh" | tail -1) && grep -qx active <<< "$_st_last"; } || die "the steward service is not active"
    say "LIVE: steward do-amd on $IP ($SIZE, \$$PRICE/h); submit with tools/apple_steward.py submit (it targets do-amd while $S/state.env exists)"
    ;;
extend)
    load_state; minutes="${1:-120}"; load_token
    # The Mac dead-man's deadline moves FIRST (audit of lane pipefail-scripts, 2026-12-09). The droplet's deadline is
    # written on the droplet before its self-destruct is checked, so any failure after that write (the check, a
    # dropped connection) used to die with the droplet extended and the Mac dead-man still at the OLD deadline, which
    # then deleted the droplet under the work the extend was for. Now the Mac dead-man is never earlier than any
    # deadline the droplet may hold: when the droplet's part fails it still fires, at the new deadline + 10 min.
    set_mac_deadline $(( $(now) + minutes * 60 + 600 ))
    if ! kill -0 "$(cat "$S/deadman.pid" 2>/dev/null || echo 0)" 2>/dev/null; then arm_mac_deadman; say "Mac dead-man re-armed"; fi
    out=$(set_box_deadline $(( $(now) + minutes * 60 ))) \
        || die "could not reach the droplet or its self-destruct is not active (its own deadline may be the old one; the Mac dead-man's has moved): $out"
    grep -qx active <<< "$out" || die "the on-droplet self-destruct is not active (the Mac dead-man's deadline has moved): $out"
    say "extended droplet $DROPLET_ID by ${minutes} min (on-droplet self-destruct and Mac dead-man)"
    ;;
update)
    # Never restart under a running request (a killed check leaves its
    # request stranded in working/ and possibly a sabotage applied), and never
    # move the queue: queued requests that left queue/ vanished from `status`
    # and from coalescing, lanes resubmitted them, and they came back as
    # duplicates (a hold loop left running on the box by an interrupted update
    # kept hiding every new submission for hours). The steward DRAINS instead:
    # $Qd/drain makes it claim nothing new, and it writes $Qd/drained once
    # nothing of its own runs; the wait is a laptop-side poll, and an
    # interrupted update removes the drain file, so nothing is left behind.
    load_state
    Qd=/root/mojolearn-evidence/apple-steward
    sha="$(git -C "$ROOT" rev-parse "${1:-origin/main}^{commit}")"
    # an earlier update's leftovers: its on-box hold loop, and requests it held
    # (the pattern and the path are spelled so this command's own line matches neither)
    bx 60 "pkill -f 'queue/hel[d]/' || true; H=$Qd/queue/hel
for f in \${H}d/[0-9]*.json; do [ -f \"\$f\" ] && mv \"\$f\" $Qd/queue/ && echo \"released \$f\"; done
rmdir \${H}d 2>/dev/null; true" < /dev/null
    if bx 60 "grep -q DRAIN_FILE /root/mojolearn/tools/apple_steward.py" < /dev/null; then
        trap 'bx 60 "rm -f $Qd/drain" < /dev/null || true; rm -rf "$TMPD"' EXIT
        bx 60 "rm -f $Qd/drained; touch $Qd/drain" < /dev/null
        say "draining (the queue stays visible); waiting for the running work to finish"
        until bx 60 "test -f $Qd/drained" < /dev/null 2> /dev/null; do sleep 20; done
    else
        # a steward from before the drain file: STOP it between requests. It
        # claims only from queue/, so the laptop polls for a moment with no
        # request in working/ and stops the service then; the queue never moves.
        say "the running steward predates the drain file: stopping it the first moment nothing runs"
        # A request claimed in the instant before the stop goes back to queue/
        # under its own name (it had only begun its checkout).
        # capture, show, then test (not `| tee /dev/stderr | grep -qx STOPPED`: under pipefail grep's early exit
        # can SIGPIPE tee and read a STOPPED as not stopped); the ssh must still succeed and print STOPPED
        until { _stop_out=$(bx 60 "ls $Qd/working/[0-9]*.json > /dev/null 2>&1 || { systemctl stop mojolearn-steward.service
  for f in $Qd/working/[0-9]*.json; do [ -f \"\$f\" ] || continue; b=\$(basename \"\$f\"); mv \"\$f\" $Qd/queue/\${b%%.*}.json; echo \"requeued \$b\"; done
  echo STOPPED; }" < /dev/null 2> /dev/null); _stop_rc=$?
                [ -z "$_stop_out" ] || printf '%s\n' "$_stop_out" >&2
                [ "$_stop_rc" = 0 ] && grep -qx STOPPED <<< "$_stop_out"; }; do sleep 5; done
    fi
    box_packages
    tree_to "$sha"
    bx 60 "systemctl restart mojolearn-steward.service; rm -f $Qd/drain; sleep 3; systemctl is-active mojolearn-steward.service" < /dev/null
    trap 'rm -rf "$TMPD"' EXIT
    ;;
run)
    load_state
    persist=1; recmap=''
    while [ $# -gt 0 ]; do
        case "$1" in
            --no-persist) persist=0; shift ;;
            # THE COLUMN RECORDS IN R2 (lane w504, audit w504a; tools/column_records.py): FILE is the 0600 map of
            # presigned links `column_records.py r2-map --out FILE` wrote on this Mac; it is staged on the droplet as a
            # 0600 file over ssh stdin and the command gets only its path (CORE_RECORDS_R2), never a link
            --records-r2)
                recmap="${2:?--records-r2 FILE}"
                [ -f "$recmap" ] || die "--records-r2 $recmap: no such map file (tools/column_records.py r2-map --out)"
                shift 2 ;;
            *) break ;;
        esac
    done
    tag="${1:?run [--no-persist] [--records-r2 FILE] <tag> <results-dir> <command>}"; res="${2:?run <tag> <results-dir> <command>}"; shift 2
    [ $# -gt 0 ] || die "run needs a command"
    cmd="$*"
    case "$cmd" in *CORE_RECORDS_R2=*) die "run: CORE_RECORDS_R2 in the command: pass the map file as --records-r2 FILE (a link on the command line is in every process list)" ;; esac
    [ -z "$recmap" ] || [ "$persist" = 1 ] || die "--records-r2 applies to a persisted job only (drop --no-persist)"
    # THE RELEASE CHECKS' FILES (as tools/nvidia_central.sh central_submit stages them for the same jobs): a device job
    # or the release's GPU gate runs the release checks, which read files kept outside the repository. Which commands
    # is tools/dataset_store.sh release-job's one rule (its words: the command's, NC_FILTER and NC_KEYS_ONLY among them)
    if sh "$ROOT/tools/dataset_store.sh" release-job "$cmd"; then
        sh "$ROOT/tools/dataset_store.sh" stage-release "$SSH_OPTS root@$IP" > "$TMPD/stage-release.log" 2>&1 \
            || { # the cause is the log's first lines (w496: "no .../manifest.tsv; run 'manifest' first", from a lean
                 # worktree, matched none of the words below and was lost with $TMPD); later failure lines after it
                 sed -n '1,12p' "$TMPD/stage-release.log" | sed 's/^/  stage-release: /' >&2 || true
                 sed -n '13,$p' "$TMPD/stage-release.log" | grep -m 8 -i 'fail\|no pin\|could not\|manifest' \
                     | sed 's/^/  stage-release: /' >&2 || true
                 die "the release checks' files could not be staged on the droplet (tools/dataset_store.sh stage-release: its lines above); nothing ran"; }
        say "$(tail -n 1 "$TMPD/stage-release.log") (the release checks' files)" >&2
    fi
    if [ "$persist" = 1 ]; then
        bp_prepare "$tag" do_amd_steward "$TMPD/persist.sh" --slots 2 --every-min 30 --days 3 || die "$BP_MINT_FAILED"
        staged=$(bx 120 'bash -s' < "$TMPD/persist.sh") || true
        grep -q '^BOX_PERSIST_STAGED ' <<< "$staged" || die "could not stage the job's persistence on the droplet; nothing ran"
        if [ -n "$recmap" ]; then
            rcmap=$BP_BOX_ROOT/jobs/$BP_TAG/records-urls.tsv
            bx 60 "umask 077; mkdir -p $(bp_sq "$(dirname "$rcmap")") && cat > $(bp_sq "$rcmap")" < "$recmap" \
                || die "could not stage the column records' map on the droplet; nothing ran"
            say "column records in R2: $(grep -c '^get	' "$recmap") to reuse, map staged with the job (CORE_RECORDS_R2)" >&2
            cmd="export CORE_RECORDS_R2=$(bp_sq "$rcmap"); $cmd"
        fi
        cmd=$(bp_wrap "$res" "$cmd")
    else
        bp_opt_out do_amd_steward "run $tag $res $*" || exit 1
    fi
    # shellcheck disable=SC2086
    ssh $SSH_OPTS "root@$IP" "export PATH=/root/.pixi/bin:/opt/rocm/bin:\$PATH; cd /root/mojolearn && $cmd"
    ;;
fast-pass)
    # THE PRE-FREEZE GPU PASS on the droplet that is up (lane w503; tools/ops/fast_pass.sh, orchestrator only): the
    # gate's fast-check part alone, over the programs a CPU check job compiled for <commit>; never a verify column
    # (not exec: this script's EXIT trap removes its scratch directory)
    rc=0; bash "$ROOT/tools/ops/fast_pass.sh" submit amd "$@" || rc=$?
    exit "$rc" ;;
ssh-target)
    # the "<ssh flags+target>" of the droplet, for tools/dataset_store.sh stage (tools/ops/measure_candidate.py)
    load_state; echo "$SSH_OPTS root@$IP"
    ;;
ssh)
    load_state; [ $# -gt 0 ] || die "ssh needs a command"
    # shellcheck disable=SC2086
    ssh $SSH_OPTS "root@$IP" "export PATH=/root/.pixi/bin:/opt/rocm/bin:\$PATH; $*"
    ;;
status)
    load_state
    echo "droplet $DROPLET_ID $IP $SIZE \$$PRICE/h created $CREATED"
    echo "mac deadline in $(( $(cat "$S/mac_deadline") - $(now) ))s; Mac dead-man pid $(cat "$S/deadman.pid") $(kill -0 "$(cat "$S/deadman.pid")" 2>/dev/null && echo alive || echo DEAD)"
    bx 60 "echo box deadline in \$(( \$(cat $G/deadline) - \$(date +%s) ))s; systemctl is-active mojolearn-selfkill.service mojolearn-steward.service; cd ~/mojolearn && echo \"tree at \$(git log -1 --format=%h)\"; [ -f ~/mojolearn-evidence/apple-steward/drain ] && echo DRAINING; ls ~/mojolearn-evidence/apple-steward/queue ~/mojolearn-evidence/apple-steward/working 2>/dev/null; tail -5 /root/mojolearn-steward.log" < /dev/null
    ;;
down)
    load_state; load_token
    # logs and results go home and to R2 before the delete; a reachable droplet that fails to archive is not deleted
    # (MOJOLEARN_DOWN_NO_ARCHIVE=1 skips, for a droplet whose results are already home)
    if [ "${MOJOLEARN_DOWN_NO_ARCHIVE:-0}" != 1 ]; then
        _arc=0; bash "$ROOT/tools/box_archive.sh" "do-amd-$DROPLET_ID" "root@$IP" || _arc=$?
        [ "$_arc" = 0 ] || [ "$_arc" = 3 ] || die "droplet $DROPLET_ID: archive failed (box_archive.sh rc=$_arc); not deleting. MOJOLEARN_DOWN_NO_ARCHIVE=1 overrides"
    fi
    for i in 1 2 3 4; do
        do_call DELETE "droplets/$DROPLET_ID"; say "DELETE $DROPLET_ID -> HTTP $DO_CODE"
        case "$DO_CODE" in 2*|404) break ;; esac; sleep 10
    done
    gone=0
    for i in $(seq 1 30); do do_call GET "droplets/$DROPLET_ID"; [ "$DO_CODE" = 404 ] && { gone=1; break; }; sleep 10; done
    [ "$gone" = 1 ] || die "droplet $DROPLET_ID NOT CONFIRMED GONE (GET $DO_CODE); the dead-men stay armed"
    _p=$(cat "$S/deadman.pid" 2>/dev/null || true); [ -z "$_p" ] || kill "$_p" 2>/dev/null || true
    grep -q 'do-amd-steward' "$DO_GPU_LOCK/owner" 2>/dev/null && rm -rf "$DO_GPU_LOCK"
    mv "$S" "$S.down-$(date -u +%Y%m%dT%H%M%SZ)"
    say "droplet $DROPLET_ID verified gone (GET 404)"
    # box-job uploads expire after 30 days unless pinned (AGENTS.md "What a run keeps"): once per down, never a watcher
    python3 "$ROOT/tools/box_persist.py" expire --days 30 --apply || say "WARNING: box_persist.py expire failed; the next down retries"
    ;;
*) sed -n 2,25p "$0"; exit 2 ;;
esac
