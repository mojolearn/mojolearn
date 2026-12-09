#!/bin/bash
# tools/hotaisle_amd.sh -- ONE Hot Aisle 1x MI300X VM as the release's AMD box (lane hotaisle-restore-1, 2026-12-01;
# Andrew: "lets restore hot aisle. don't know why we got rid of that."). The same commands as
# tools/do_amd_steward.sh, so tools/release.py (gate-boxes, gate-amd, boxes-down, the box keeper) drives either
# provider the same way (the old release gate job that also drove it is deleted, lane verify-in-core round 3):
#
#   tools/hotaisle_amd.sh stock            READ-ONLY: one GET of teams/<team>/virtual_machines/available/. Prints
#                                          `STOCK amd 1x-MI300X-VM <where> $<price>/h min-billed=<m>min ...` (exit 0)
#                                          or `NO-STOCK amd: hotaisle: <why>` (exit 3); an API error exits 1 (an
#                                          error is never "no stock"). Any GPU model but a 1x MI300X is refused.
#   tools/hotaisle_amd.sh up [minutes]     RENTS (MOJOLEARN_ORCHESTRATOR=1, MOJOLEARN_RENTAL_OWNER and _TASK required):
#                                          the checks, the price against the cap, the Mac dead-man, the create, the
#                                          description, ssh, root ssh, the on-box watchdog, gfx942 + MI300X read on
#                                          the box, then git, pixi and the repo at origin/main in /root/mojolearn.
#                                          Any failure after the create deletes the VM unused (verified).
#   tools/hotaisle_amd.sh extend [minutes] moves BOTH deadlines (on-box watchdog and Mac dead-man) to now + minutes
#   tools/hotaisle_amd.sh run [--no-persist] <tag> <results-dir> <command>
#                                          <command> in /root/mojolearn as root under tools/box_persist_run.sh, so
#                                          <results-dir> persists to R2 from the box (as do_amd_steward.sh run)
#   tools/hotaisle_amd.sh ssh <command>    one command on the box as root
#   tools/hotaisle_amd.sh ssh-target       "<ssh flags> root@<ip>"
#   tools/hotaisle_amd.sh status           VM, deadlines, watchdog
#   tools/hotaisle_amd.sh down             ARCHIVE FIRST (tools/box_archive.sh; a reachable box whose archive fails
#                                          is not deleted), then DELETE ?force=true, verify gone, disarm, retire state
#
# STATE: ${MOJOLEARN_HOTAISLE_STATE:-~/mojolearn-evidence/devpods/hotaisle-amd}/state.env (PROVIDER=hotaisle,
# SSH_TARGET, so tools/ops/archive_all_boxes.sh finds and archives it). Its existence is the one-VM lock.
# BILLING: Hot Aisle bills a VM from the create by the minute at OnDemandPrice, with the offering's
# MinimumReservationMinutes as the minimum (stated in the stock line; 480 minutes assumed when an offering does not
# state one, the bare-metal minimum). A force DELETE refunds nothing of a minimum already billed.
# The guards are tools/hotaisle_vm_lib.sh's header. Nothing here prints the key.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
S="${MOJOLEARN_HOTAISLE_STATE:-${MOJOLEARN_DEVPOD_STATE:-$HOME/mojolearn-evidence/devpods}/hotaisle-amd}"
REPO_URL="${MOJOLEARN_DEVPOD_REPO_URL:-https://github.com/mojolearn/mojolearn.git}"
ARCHIVE="${MOJOLEARN_HOTAISLE_BOX_ARCHIVE:-$ROOT/tools/box_archive.sh}"
G=/root/.mojolearn-hotaisle-guard

die() { echo "hotaisle-amd: $*" >&2; exit 1; }
say() { echo "hotaisle-amd: $*"; }
now() { date +%s; }
TMPD="$(mktemp -d "${TMPDIR:-/tmp}/hotaisle-amd.XXXXXX")"
CLEANUP='rm -rf "$TMPD"'
trap 'eval "$CLEANUP"' EXIT
. "$ROOT/tools/hotaisle_vm_lib.sh"
. "$ROOT/tools/box_persist_lib.sh"

load_state() {
    [ -f "$S/state.env" ] || die "no Hot Aisle VM ($S/state.env); run: $0 up"
    # shellcheck disable=SC1091
    . "$S/state.env"
    SSH_OPTS="$HA_SSH_OPTS -i $HA_SSH_KEY -o IdentitiesOnly=yes -p $PORT"
}
bx() {  # seconds command; as root on the VM
    # shellcheck disable=SC2086
    perl -e 'alarm shift; exec @ARGV' "$1" ssh $SSH_OPTS "root@$IP" "$2"
}
key_or_die() { _w=$(ha_load_key) || die "no usable Hot Aisle key: $_w"; ha_load_key > /dev/null; }

cmd="${1:-}"; shift || true
case "$cmd" in
stock)
    key_or_die
    ha_call GET "teams/$HA_TEAM/$HA_RES/available/"
    [ "$HA_CODE" = 200 ] || die "the Hot Aisle availability listing answered HTTP $HA_CODE (an API error, not a stock answer)"
    rc=0; python3 "$HA_TOOLS/hotaisle_api.py" stock "$TMPD/ha.body" || rc=$?
    exit "$rc"
    ;;
up)
    minutes="${1:-240}"
    case "$minutes" in ''|*[!0-9]*) die "minutes must be a number" ;; esac
    [ "${MOJOLEARN_ORCHESTRATOR:-}" = 1 ] || die "up rents a machine: ORCHESTRATOR ONLY (MOJOLEARN_ORCHESTRATOR=1)"
    OWNER="${MOJOLEARN_RENTAL_OWNER:-}"; TASK="${MOJOLEARN_RENTAL_TASK:-}"
    [ -n "$OWNER" ] && [ -n "$TASK" ] || die "up requires MOJOLEARN_RENTAL_OWNER and MOJOLEARN_RENTAL_TASK (the VM's labels)"
    case "$OWNER:$TASK" in *[!A-Za-z0-9_.:-]*) die "owner and task: letters, digits and _.- only" ;; esac
    [ ! -e "$S/state.env" ] || die "a Hot Aisle VM is recorded ($S/state.env); down it first"
    mkdir -p "$(dirname "$S")"
    # the state dir is the one-VM lock, taken atomically
    mkdir "$S" 2>/dev/null || die "$S exists (another up is running, or a failed one left it): read it, then remove it"
    # NOTHING CREATED YET: every refusal below removes the state dir and the dead-man and exits 1
    MADE=0; UP_OK=0; DESC=""; VM_REF=""; VM_NAME=""
    refuse() { [ -f "$S/deadman.pid" ] && kill "$(cat "$S/deadman.pid")" 2>/dev/null; rm -rf "$S"; die "REFUSED, nothing was created: $*"; }
    on_exit() {
        if [ "$MADE" = 1 ] && [ "$UP_OK" != 1 ]; then
            say "up failed after the create: deleting the VM unused"
            if [ -z "$VM_REF" ]; then
                ha_call GET "teams/$HA_TEAM/$HA_RES/"
                # `sed -n 1p` reads all its input: a `head -1` that SIGPIPEs the writer aborts this trap under set -e +
                # pipefail before the delete (tools/ops/check_pipefail_pipes.py)
                [ "$HA_CODE" = 200 ] && VM_REF=$(ha_new_ids "$S/pre_ids" | sed -n 1p | cut -d' ' -f1)
            fi
            if [ -n "$VM_REF" ] && ha_delete_verify "$VM_REF" "$VM_NAME" "$DESC"; then
                say "$HA_GONE_LINE"
                kill "$(cat "$S/deadman.pid" 2>/dev/null || echo 0)" 2>/dev/null || true
                mv "$S" "$S.failed-$(date -u +%Y%m%dT%H%M%SZ)"
            else
                echo "  ############################################################" >&2
                echo "  # HOT AISLE VM ${VM_REF:-<unknown>} MAY STILL BE BILLING (${HA_GONE_LINE:-no ref})." >&2
                echo "  # The Mac dead-man and the on-box watchdog stay armed. End it: $0 down" >&2
                echo "  ############################################################" >&2
            fi
        fi
        rm -rf "$TMPD"
    }
    CLEANUP=on_exit
    _w=$(ha_load_key) || refuse "no usable Hot Aisle key: $_w"; ha_load_key > /dev/null
    ha_call GET "teams/"
    [ "$HA_CODE" = 200 ] || refuse "GET teams/ -> HTTP $HA_CODE"
    read -r op team_max <<< "$(ha_q teams "$HA_TEAM")"
    [ "$op" = yes ] || refuse "the key lacks the operator role on $HA_TEAM (create and DELETE need it)"
    ha_call GET "teams/$HA_TEAM/balance/"; bal=$(ha_q balance); bal=${bal:--1}
    ha_call GET "user/ssh_keys/"
    [ "$HA_CODE" = 200 ] && [ "$(ha_q sshkey "$HA_SSH_KEY_FP")" = yes ] \
        || refuse "the ssh key $HA_SSH_KEY_FP is not registered on the account (HTTP $HA_CODE)"
    ha_call GET "teams/$HA_TEAM/$HA_RES/"
    [ "$HA_CODE" = 200 ] || refuse "the team's VM listing answered HTTP $HA_CODE"
    [ "$(ha_q count)" = 0 ] || refuse "the team already runs $(ha_q count) VM(s) (one AMD box at a time; limit $team_max)"
    ha_q ids | awk '{print $1}' > "$S/pre_ids"
    ha_call GET "teams/$HA_TEAM/$HA_RES/available/"
    [ "$HA_CODE" = 200 ] || refuse "the availability listing answered HTTP $HA_CODE (an API error, not a stock answer)"
    cp "$TMPD/ha.body" "$S/offering.json"
    pickline=$(ha_q pick "$TMPD/create.json")
    read -r found price minres cores where_ <<< "$pickline"
    [ "$found" = found ] || refuse "no stock: ${pickline#none }"
    case "$price" in ''|*[!0-9]*|0) refuse "the 1x MI300X offering shows no OnDemandPrice" ;; esac
    horizon=$(( minutes + HA_READY_SECONDS / 60 + 10 ))
    bill=$horizon; [ "$minres" -gt "$bill" ] && bill=$minres
    cost=$(( (price * bill + 59) / 60 ))
    cap=$(( HA_CAP_DOLLARS * 100 ))
    [ "$cost" -le "$cap" ] || refuse "the 1x MI300X VM for up to $bill min at $(ha_dollars "$price")/h is up to $(ha_dollars "$cost"), above the cap $(ha_dollars "$cap") (MOJOLEARN_HOTAISLE_CAP_DOLLARS)"
    say "1x MI300X VM ($cores cores, $where_) at $(ha_dollars "$price")/h, minimum billed $minres min; at most $(ha_dollars "$cost") for $bill min; balance $(ha_dollars "$bal")"
    # the Mac dead-man, BEFORE the create
    DESC="mojolearn:$OWNER:$TASK:$(date -u +%Y%m%dT%H%M%SZ)"
    printf '%s\n' "$DESC" > "$S/desc"
    ha_set_deadline "$S/mac_deadline" $(( $(now) + horizon * 60 + 600 ))
    ha_arm_deadman "$S" || refuse "the Mac dead-man did not start"
    say "Mac dead-man ARMED before the create (pid $(cat "$S/deadman.pid"))"
    cp "$TMPD/create.json" "$S/create_request.json"
    say "creating the Hot Aisle 1x MI300X VM. THE BILL STARTS HERE. CREATE: POST $HA_API/teams/$HA_TEAM/$HA_RES/ $(cat "$TMPD/create.json")"
    MADE=1
    ha_call POST "teams/$HA_TEAM/$HA_RES/" "$TMPD/create.json" 300
    cc=$HA_CODE
    cp "$TMPD/ha.body" "$S/create_response.json"; ha_redact "$S/create_response.json"
    IFS=$'\t' read -r VM_NAME VM_REF _ip _port <<< "$(ha_q vm)"
    [ "$VM_NAME" = - ] && VM_NAME=""; [ "$VM_REF" = - ] && VM_REF=""
    case "$cc" in 2*) ;; *) VM_REF="" ;; esac
    if [ -z "$VM_REF" ]; then
        for _i in $(seq 1 18); do
            sleep "$HA_POLL"; ha_call GET "teams/$HA_TEAM/$HA_RES/"
            [ "$HA_CODE" = 200 ] || continue
            new=$(ha_new_ids "$S/pre_ids")
            if [ -z "$new" ] && [ "$_i" -ge 2 ]; then
                case "$cc" in 4*) MADE=0; refuse "the create was refused by the API (HTTP $cc: $(head -c 200 "$S/create_response.json")) and the listing shows no new VM" ;; esac
            fi
            [ "$(printf '%s\n' "$new" | grep -c .)" = 1 ] && { VM_REF=${new%% *}; VM_NAME=${new#* }; break; }
        done
        [ -n "$VM_REF" ] || die "the create answered HTTP $cc with no deployment_id and no single new VM appeared"
        say "ADOPTED $VM_REF by listing diff after an unreadable create (HTTP $cc)"
    fi
    case "$VM_REF" in *[!A-Za-z0-9_.-]*) die "the VM ref '$VM_REF' has unexpected characters" ;; esac
    printf '%s\n' "$VM_REF" > "$S/vm_ref"
    # the labels: the description, read back
    printf '{"description":"%s"}\n' "$DESC" > "$TMPD/patch.json"
    tagged=0
    for _i in 1 2 3 4 5; do
        ha_call PATCH "$(ha_vm_path "$VM_REF")" "$TMPD/patch.json"
        ha_call GET "$(ha_vm_path "$VM_REF")"
        if [ "$HA_CODE" = 200 ] && [ "$(ha_q desc)" = "$DESC" ]; then tagged=1; break; fi
        sleep "$HA_POLL"
    done
    [ "$tagged" = 1 ] || die "the description PATCH never landed"
    say "VM $VM_NAME deployment_id $VM_REF, description $DESC"
    # running, then ssh (three consecutive), passwordless sudo, root ssh
    t0=$(now); st=unknown
    while [ $(( $(now) - t0 )) -lt "$HA_READY_SECONDS" ]; do
        ha_call GET "$(ha_vm_path "$VM_REF")state/"
        [ "$HA_CODE" = 200 ] && st=$(ha_q state)
        [ "$st" = running ] && break
        sleep "$HA_POLL"
    done
    [ "$st" = running ] || die "the VM never reached running (last state $st)"
    ha_call GET "$(ha_vm_path "$VM_REF")"
    cp "$TMPD/ha.body" "$S/vm.json"; ha_redact "$S/vm.json"
    IFS=$'\t' read -r _n _id IP PORT <<< "$(ha_q vm)"
    [ -n "$IP" ] && [ "$IP" != - ] || die "the VM has no ssh address"
    case "$PORT" in ''|*[!0-9]*) PORT=22 ;; esac
    SSH_OPTS="$HA_SSH_OPTS -i $HA_SSH_KEY -o IdentitiesOnly=yes -p $PORT"
    ok=0; user=""
    while [ $(( $(now) - t0 )) -lt "$HA_READY_SECONDS" ]; do
        for u in $HA_SSH_USERS; do
            # shellcheck disable=SC2086
            if perl -e 'alarm shift; exec @ARGV' 40 ssh $SSH_OPTS "$u@$IP" true < /dev/null 2>/dev/null; then ok=$((ok + 1)); user=$u; break; fi
            ok=0
        done
        [ "$ok" -ge 3 ] && break
        sleep "$HA_POLL"
    done
    [ "$ok" -ge 3 ] || die "ssh never settled on $IP:$PORT"
    # root over ssh, so tools/box_archive.sh, box_persist and the gate's /root paths work as on DigitalOcean
    # ROOT LOGIN BY KEY (2026-12-01: two real rents ended "root@...: Permission denied (publickey,password)" after
    # root's keys were set, the second with a sshd_config.d drop-in: the image's own configuration still won). The
    # remote script below runs as root through the login user's passwordless sudo: it writes root's keys from the
    # login user's, puts `PermitRootLogin prohibit-password` FIRST in sshd_config (sshd takes the first value it
    # reads, before any Include), adds root to an AllowUsers line if the image has one, RESTARTS sshd, and prints
    # sshd's EFFECTIVE settings, so a third refusal is diagnosed from the log, not guessed.
    cat > "$TMPD/root_login.sh" <<'ROOTEOF'
set -u
install -d -m 700 /root/.ssh
cat "$1" > /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys; chown root:root /root/.ssh /root/.ssh/authorized_keys
c=/etc/ssh/sshd_config
grep -q '^PermitRootLogin prohibit-password # mojolearn' $c || sed -i '1i PermitRootLogin prohibit-password # mojolearn\nPubkeyAuthentication yes # mojolearn' $c
grep -rl '^[[:space:]]*AllowUsers' $c /etc/ssh/sshd_config.d 2>/dev/null | while read -r f; do grep -q '^[[:space:]]*AllowUsers.*\broot\b' "$f" || sed -i 's/^\([[:space:]]*AllowUsers.*\)$/\1 root/' "$f"; done
sshd -t && { systemctl restart ssh 2>/dev/null || systemctl restart sshd 2>/dev/null || service ssh restart; }
echo "SSHD_EFFECTIVE $(sshd -T 2>/dev/null | grep -i -E '^(permitrootlogin|pubkeyauthentication|allowusers|allowgroups|authorizedkeysfile|denyusers) ' | tr '\n' ';')"
echo "SSHD_DROPINS $(ls /etc/ssh/sshd_config.d 2>/dev/null | tr '\n' ' ')"
echo "ROOT_KEYS $(wc -l < /root/.ssh/authorized_keys) line(s)"
echo ROOT_KEYS_OK
ROOTEOF
    # shellcheck disable=SC2086
    perl -e 'alarm shift; exec @ARGV' 90 ssh $SSH_OPTS "$user@$IP" \
        "sudo -n -H bash -s -- \"\$(getent passwd $user | cut -d: -f6)/.ssh/authorized_keys\"" < "$TMPD/root_login.sh" > "$TMPD/root_login.out" 2>&1 || true
    grep -E '^(SSHD_|ROOT_KEYS)' "$TMPD/root_login.out" | while read -r line; do say "$line"; done
    grep -q ROOT_KEYS_OK "$TMPD/root_login.out" \
        || die "passwordless sudo for $user is not available, or root's keys could not be set: $(tail -n 3 "$TMPD/root_login.out" | tr '\n' ' ')"
    sleep 5; bx 40 true < /dev/null || { sleep 15; bx 40 true < /dev/null; } \
        || die "root ssh does not answer on $IP:$PORT after the restart (the SSHD_EFFECTIVE line above is sshd's own view)"
    printf 'PROVIDER=hotaisle\nVM_REF=%q\nVM_NAME=%q\nIP=%q\nPORT=%q\nSSH_TARGET=%q\nPOD_ID=%q\nGPU=%q\nSIZE=%q\nPRICE=%q\nCOST_HR=%q\nMIN_BILLED_MIN=%q\nDESC=%q\nRENTAL_OWNER=%q\nRENTAL_TASK=%q\nCREATED=%q\n' \
        "$VM_REF" "$VM_NAME" "$IP" "$PORT" "-p $PORT root@$IP" "$VM_REF" "1x MI300X (Hot Aisle VM)" "1x-MI300X-VM" \
        "$(( price / 100 )).$(printf '%02d' $(( price % 100 )))" "$(( price / 100 )).$(printf '%02d' $(( price % 100 )))" \
        "$minres" "$DESC" "$OWNER" "$TASK" "$(date -u +%FT%TZ)" > "$S/state.env"
    # the on-box watchdog, BEFORE any work
    bx 60 "umask 077; mkdir -p $G && cat > $G/curlrc" < "$HA_CURLRC" || die "could not deliver the key for the watchdog"
    bx 60 "printf '%s\n' $(( $(now) + minutes * 60 )) > $G/deadline" < /dev/null || die "could not write the box deadline"
    ha_watchdog_installer "$VM_REF" "$G" > "$TMPD/wd.sh"
    bx 120 'bash -s' < "$TMPD/wd.sh" > "$S/watchdog_check.txt" 2>&1 || true
    grep -qx 'ACTIVE=active' "$S/watchdog_check.txt" && grep -q '^REF_BAKED_IN=[1-9]' "$S/watchdog_check.txt" \
        && grep -qx 'TOKEN_GET_HTTP=200' "$S/watchdog_check.txt" && grep -qxF "DESC=$DESC" "$S/watchdog_check.txt" \
        || die "THE ON-BOX WATCHDOG COULD NOT BE VERIFIED ($S/watchdog_check.txt)"
    ha_set_deadline "$S/mac_deadline" $(( $(now) + minutes * 60 + 600 ))
    say "on-box watchdog active and verified; lease $minutes min"
    # the device: /dev/kfd, gfx942 only, an MI300X; any other model is refused (and the VM deleted unused)
    bx 120 'export PATH=/opt/rocm/bin:$PATH; test -e /dev/kfd && echo KFD_PRESENT; rocminfo 2>/dev/null | awk '"'"'$1 == "Name:" && $2 ~ /^gfx[0-9a-f]+$/ {print "GFX=" $2}'"'"'; rocm-smi --showproductname 2>&1 | grep -i -E "card (series|model)" | head -4' \
        < /dev/null > "$S/device.txt" 2>&1 || true
    grep -q '^KFD_PRESENT' "$S/device.txt" || die "/dev/kfd is absent on the VM"
    gfx=$(sed -n 's/^GFX=//p' "$S/device.txt" | sort -u | tr '\n' ' ' | sed 's/ $//')
    [ "$gfx" = gfx942 ] || die "the VM reads '$gfx' from rocminfo, not gfx942 alone"
    grep -q 'MI300X' "$S/device.txt" || die "rocm-smi does not name an MI300X ($(grep -i card "$S/device.txt" | head -1))"
    # git, pixi and the repo at origin/main (as tools/do_amd_steward.sh up)
    bx 900 'export DEBIAN_FRONTEND=noninteractive; for i in $(seq 1 60); do fuser /var/lib/dpkg/lock-frontend > /dev/null 2>&1 || break; sleep 5; done
command -v git > /dev/null || { apt-get -o DPkg::Lock::Timeout=300 update -qq && apt-get -o DPkg::Lock::Timeout=300 install -y -qq git; } > /dev/null
[ -x /root/.pixi/bin/pixi ] || curl -fsSL https://pixi.sh/install.sh | bash > /dev/null 2>&1
/root/.pixi/bin/pixi --version' < /dev/null > "$S/boot.txt" 2>&1 || die "the bootstrap failed ($S/boot.txt)"
    sha=$(git -C "$ROOT" rev-parse origin/main)
    bx 1800 "set -e; mkdir -p /root/mojolearn && cd /root/mojolearn
[ -d .git ] || { git init -q . && git remote add origin $REPO_URL; }
git config --global --add safe.directory '*' 2>/dev/null || true
git fetch -q --depth=1 origin $sha
git checkout -q --detach -f $sha
echo HEAD=\$(git rev-parse HEAD)" < /dev/null > "$S/tree.txt" 2>&1 || true
    grep -qx "HEAD=$sha" "$S/tree.txt" || die "the VM's tree is not at $sha ($S/tree.txt)"
    UP_OK=1
    say "LIVE: Hot Aisle VM $VM_REF at $IP:$PORT (1x MI300X, gfx942, \$$(( price / 100 )).$(printf '%02d' $(( price % 100 )))/h, minimum billed $minres min); lease $minutes min"
    ;;
extend)
    load_state; minutes="${1:-120}"; key_or_die
    case "$minutes" in ''|*[!0-9]*) die "minutes must be a number" ;; esac
    # The Mac dead-man's deadline moves FIRST (audit of lane pipefail-scripts, 2026-12-09): the VM's deadline is
    # written before its watchdog is checked (and `systemctl is-active` fails the ssh when it is not active), so a
    # failure after that write used to die with the VM extended and the Mac dead-man at the OLD deadline, which then
    # deleted the VM under the work. Now the Mac dead-man is never earlier than any deadline the VM may hold.
    ha_set_deadline "$S/mac_deadline" $(( $(now) + minutes * 60 + 600 ))
    if ! kill -0 "$(cat "$S/deadman.pid" 2>/dev/null || echo 0)" 2>/dev/null; then ha_arm_deadman "$S" && say "Mac dead-man re-armed"; fi
    out=$(bx 60 "printf '%s\n' $(( $(now) + minutes * 60 )) > $G/deadline.tmp && mv $G/deadline.tmp $G/deadline && systemctl is-active mojolearn-selfkill.service" < /dev/null) \
        || die "could not reach the VM or its watchdog is not active (its own deadline may be the old one; the Mac dead-man's has moved): $out"
    grep -qx active <<< "$out" || die "the on-box watchdog is not active (the Mac dead-man's deadline has moved): $out"
    say "extended VM $VM_REF by $minutes min (on-box watchdog and Mac dead-man)"
    ;;
run)
    load_state
    persist=1; [ "${1:-}" != --no-persist ] || { persist=0; shift; }
    tag="${1:?run [--no-persist] <tag> <results-dir> <command>}"; res="${2:?run <tag> <results-dir> <command>}"; shift 2
    [ $# -gt 0 ] || die "run needs a command"
    rcmd="$*"
    if [ "$persist" = 1 ]; then
        bp_prepare "$tag" hotaisle_amd "$TMPD/persist.sh" --slots 2 --every-min 30 --days 3 || die "$BP_MINT_FAILED"
        staged=$(bx 120 'bash -s' < "$TMPD/persist.sh") || true
        grep -q '^BOX_PERSIST_STAGED ' <<< "$staged" || die "could not stage the job's persistence on the VM; nothing ran"
        rcmd=$(bp_wrap "$res" "$rcmd")
    else
        bp_opt_out hotaisle_amd "run $tag $res $*" || exit 1
    fi
    # shellcheck disable=SC2086
    ssh $SSH_OPTS "root@$IP" "export PATH=/root/.pixi/bin:/opt/rocm/bin:\$PATH; cd /root/mojolearn && $rcmd"
    ;;
ssh-target)
    load_state; echo "$SSH_OPTS root@$IP"
    ;;
ssh)
    load_state; [ $# -gt 0 ] || die "ssh needs a command"
    # shellcheck disable=SC2086
    ssh $SSH_OPTS "root@$IP" "export PATH=/root/.pixi/bin:/opt/rocm/bin:\$PATH; $*"
    ;;
status)
    load_state
    echo "VM $VM_REF ($VM_NAME) $IP:$PORT $SIZE \$$PRICE/h, minimum billed $MIN_BILLED_MIN min, created $CREATED, $DESC"
    echo "mac deadline in $(( $(cat "$S/mac_deadline") - $(now) ))s; Mac dead-man pid $(cat "$S/deadman.pid") $(kill -0 "$(cat "$S/deadman.pid")" 2>/dev/null && echo alive || echo DEAD)"
    bx 60 "echo box deadline in \$(( \$(cat $G/deadline) - \$(date +%s) ))s; systemctl is-active mojolearn-selfkill.service; cd /root/mojolearn 2>/dev/null && echo \"tree at \$(git log -1 --format=%h)\"" < /dev/null || echo "(no answer from the VM)"
    ;;
down)
    load_state; key_or_die
    # whose box: a caller that names an owner takes down only that owner's VM
    if [ -n "${MOJOLEARN_RENTAL_OWNER:-}" ] && [ "$MOJOLEARN_RENTAL_OWNER" != "${RENTAL_OWNER:-}" ]; then
        die "VM $VM_REF belongs to '${RENTAL_OWNER:-?}', not '$MOJOLEARN_RENTAL_OWNER'; not taking it down"
    fi
    # ARCHIVE FIRST: logs and results home and to R2 before the delete; a reachable VM that fails to archive is not
    # deleted (MOJOLEARN_DOWN_NO_ARCHIVE=1 skips, for a VM whose results are already home)
    if [ "${MOJOLEARN_DOWN_NO_ARCHIVE:-0}" != 1 ]; then
        arc=0; bash "$ARCHIVE" "hotaisle-amd-$VM_REF" -p "$PORT" "root@$IP" || arc=$?
        [ "$arc" = 0 ] || [ "$arc" = 3 ] || die "VM $VM_REF: archive failed (box_archive.sh rc=$arc); not deleting. MOJOLEARN_DOWN_NO_ARCHIVE=1 overrides"
        say "archived (box_archive.sh rc=$arc)"
    fi
    rc=0; ha_delete_verify "$VM_REF" "$VM_NAME" "$DESC" || rc=$?
    say "${HA_GONE_LINE:-}"
    [ "$rc" = 0 ] || die "VM $VM_REF NOT CONFIRMED GONE (rc $rc); the dead-men stay armed and $S stays"
    p=$(cat "$S/deadman.pid" 2>/dev/null || true); [ -z "$p" ] || kill "$p" 2>/dev/null || true
    mv "$S" "$S.down-$(date -u +%Y%m%dT%H%M%SZ)"
    say "VM $VM_REF verified gone"
    ;;
*) sed -n 2,32p "$0"; exit 2 ;;
esac
