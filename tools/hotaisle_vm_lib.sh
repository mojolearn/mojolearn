# tools/hotaisle_vm_lib.sh -- sourced, never run. The guarded Hot Aisle MI300X VM for tools/hotaisle_amd.sh.
#
# RESTORED 2026-12-01 (lane hotaisle-restore-1; Andrew: "lets restore hot aisle. don't know why we got rid of
# that."): no MI300X was in stock on DigitalOcean for three days. Adapted from the library removed 2026-11-18
# (recoverable at 7c1aad6561, tools/hotaisle_vm_lib.sh) to today's tree: VIRTUAL MACHINES ONLY (the shared
# bare-metal host mode is not restored), ONE VM per team at a time (the DigitalOcean steward's one-droplet rule; no
# Mac slot directories), and the DEADLINE-FILE dead-men of tools/do_amd_steward.sh so `extend` moves both deadlines.
#
# The guards (the DigitalOcean steward's, plus Hot Aisle's own):
#   a. owner + task labels: the VM's description is mojolearn:<owner>:<task>:<utc>, PATCHed right after the create
#      and read back; a delete (by hand, by the Mac dead-man, by `down`) refuses a VM wearing another description.
#   b. priced before the create: OnDemandPrice (cents/h) x max(the whole horizon, the offering's minimum
#      reservation) must be under the cap (MOJOLEARN_HOTAISLE_CAP_DOLLARS, default 40); otherwise nothing is created.
#   c. the Mac dead-man is armed BEFORE the create; it reads <state>/mac_deadline and DELETEs by the ref it finds in
#      <state>/vm_ref once that passes.
#   d. the on-box watchdog (a systemd unit, Restart=always) is armed before any work: it reads its deadline file,
#      flushes every box-persisted job to R2 (tools/box_persist_run.sh --flush-all) and DELETEs its own VM. Verified
#      active, the ref baked in, and a GET of its own VM with the key answering 200 with this VM's description.
#   e. the teardown archives first (tools/box_archive.sh; a reachable box whose archive fails is not deleted), then
#      DELETE ?force=true and verify: GET 404, or absent from a 200 team listing. Only then the Mac dead-man is
#      cancelled and the state retired. Unverified: the dead-men stay armed and the state stays.
# The key is read by the builtin `read`, written by `printf` into a 0600 curl config read with `curl -K`, reaches the
# VM on ssh stdin and is in no argv. Nothing here prints it.
#
# The caller sets TMPD (a private temp dir) and defines die() and say(). MOJOLEARN_HOTAISLE_API, _TEAM, _KEY_FILE,
# _SSH_KEY, _SSH_KEY_FP, _POLL_SECONDS and _VERIFY_SECONDS exist for tools/test_hotaisle_amd.py (a local stand-in for
# the API); a real run leaves them unset.
HA_TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HA_API=${MOJOLEARN_HOTAISLE_API:-https://admin.hotaisle.app/api}
HA_TEAM=${MOJOLEARN_HOTAISLE_TEAM:-andrews-team}
HA_KEYFILE=${MOJOLEARN_HOTAISLE_KEY_FILE:-$HOME/.mojolearn_hotaisle_key}
HA_SSH_KEY=${MOJOLEARN_HOTAISLE_SSH_KEY:-$HOME/.ssh/id_ed25519}
HA_SSH_KEY_FP=${MOJOLEARN_HOTAISLE_SSH_KEY_FP:-SHA256:pqDQ15Jijc636E5M3/2IvTGR7YKL11+JzQwGYtBvtQU}
HA_POLL=${MOJOLEARN_HOTAISLE_POLL_SECONDS:-5}
HA_VERIFY_SECONDS=${MOJOLEARN_HOTAISLE_VERIFY_SECONDS:-600}
HA_READY_SECONDS=${MOJOLEARN_HOTAISLE_READY_SECONDS:-900}
HA_CAP_DOLLARS=${MOJOLEARN_HOTAISLE_CAP_DOLLARS:-40}
HA_RES=virtual_machines
HA_SSH_USERS=${MOJOLEARN_HOTAISLE_SSH_USERS:-hotaisle ubuntu}
HA_SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o BatchMode=yes"
HA_CURLRC=""; HA_TOKPAT=""; HA_CODE=""

ha_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
ha_dollars() { [ "$1" -ge 0 ] 2>/dev/null && printf '$%d.%02d' $(( $1 / 100 )) $(( $1 % 100 )) || printf 'unknown'; }
ha_q() { python3 "$HA_TOOLS/hotaisle_api.py" "$1" "$TMPD/ha.body" "${@:2}" 2>/dev/null || true; }
ha_sq() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

# ---------------------------------------------------------------- the key and the API
ha_key_hygiene() {  # a reason on stdout and 1 when the key file must not be used
    [ -f "$HA_KEYFILE" ] || { echo "key file $HA_KEYFILE does not exist"; return 1; }
    _p=$(stat -c '%a' "$HA_KEYFILE" 2>/dev/null || stat -f '%OLp' "$HA_KEYFILE" 2>/dev/null || echo '?')
    [ "$_p" = 600 ] || { echo "key file $HA_KEYFILE is mode $_p, must be 600"; return 1; }
    case "$(cd "$(dirname "$HA_KEYFILE")" && pwd)/" in "${ROOT:-/nonexistent}"/*) echo "key file $HA_KEYFILE is INSIDE the repository"; return 1 ;; esac
    return 0
}
ha_load_key() {  # read by a builtin, written by a builtin: no process sees the key
    _why=$(ha_key_hygiene) || { echo "$_why"; return 1; }
    _k=""
    IFS= read -r _k < "$HA_KEYFILE" || [ -n "$_k" ] || { echo "key file $HA_KEYFILE is empty"; return 1; }
    _k="${_k//[$'\t\r\n ']/}"
    case "$_k" in ''|*[!A-Za-z0-9._-]*) _k=""; echo "key file $HA_KEYFILE is malformed"; return 1 ;; esac
    HA_CURLRC="$TMPD/ha.curlrc"; HA_TOKPAT="$TMPD/ha.key.pattern"
    ( umask 077
      printf 'header = "Authorization: Token %s"\nsilent\nshow-error\n' "$_k" > "$HA_CURLRC"
      printf '%s\n' "$_k" > "$HA_TOKPAT" )
    _k=""
    return 0
}
ha_call() {  # METHOD PATH-under-/api/ [json file] [max-time]; sets HA_CODE, body in $TMPD/ha.body
    : > "$TMPD/ha.body"
    if [ -n "${3:-}" ]; then
        HA_CODE=$(curl -K "$HA_CURLRC" --max-time "${4:-60}" -o "$TMPD/ha.body" -w '%{http_code}' -X "$1" \
            -H 'Content-Type: application/json' --data-binary "@$3" "$HA_API/$2" 2>>"$TMPD/curl.err") || HA_CODE=000
    else
        HA_CODE=$(curl -K "$HA_CURLRC" --max-time "${4:-60}" -o "$TMPD/ha.body" -w '%{http_code}' -X "$1" "$HA_API/$2" 2>>"$TMPD/curl.err") || HA_CODE=000
    fi
    HA_CODE=${HA_CODE:-000}
}
ha_redact() {  # <file>: replace any occurrence of the key
    [ -f "$1" ] && [ -n "$HA_TOKPAT" ] && [ -f "$HA_TOKPAT" ] || return 0
    python3 - "$HA_TOKPAT" "$1" <<'PY'
import sys
tok = open(sys.argv[1]).read().strip()
p = sys.argv[2]
data = open(p, encoding="utf-8", errors="replace").read()
if tok and tok in data:
    open(p, "w").write(data.replace(tok, "<redacted>"))
PY
}
ha_vm_path() { printf 'teams/%s/%s/%s/' "$HA_TEAM" "$HA_RES" "$1"; }

# ---------------------------------------------------------------- gone, delete
ha_gone() {  # <ref> [<name>]: prints the reading; 0 when gone (GET 404, or absent from a 200 listing)
    ha_call GET "$(ha_vm_path "$1")"; _g=$HA_CODE
    ha_call GET "teams/$HA_TEAM/$HA_RES/"; _l=$HA_CODE
    _in=unknown; [ "$_l" = 200 ] && _in=$(ha_q inlist "$1" "${2:-}")
    if [ "$_g" = 404 ] || { [ "$_l" = 200 ] && [ "$_in" = no ]; }; then printf 'yes get=%s list=%s listed=%s' "$_g" "$_l" "$_in"; return 0; fi
    printf 'no get=%s list=%s listed=%s' "$_g" "$_l" "$_in"; return 1
}
ha_delete_verify() {  # <ref> <name> <description it must wear>; 0 gone, 1 unverified, 2 refused (not ours)
    HA_GONE_LINE=""
    if _line=$(ha_gone "$1" "$2"); then
        HA_GONE_LINE="verified_gone ref=$1 $_line utc=$(ha_utc) (already gone, no DELETE sent)"; return 0
    fi
    ha_call GET "$(ha_vm_path "$1")"
    if [ "$HA_CODE" = 200 ]; then
        _d=$(ha_q desc)
        if [ -n "$_d" ] && [ "$_d" != "$3" ]; then   # an untagged VM is ours (the PATCH may not have landed)
            HA_GONE_LINE="delete REFUSED ref=$1: description '$_d' is not '$3'"; return 2
        fi
    fi
    for _i in 1 2 3 4; do
        ha_call DELETE "$(ha_vm_path "$1")?force=true" "" 900
        say "DELETE $1 ?force=true -> HTTP $HA_CODE"
        case "$HA_CODE" in 2*|404) break ;; esac
        sleep "$HA_POLL"
    done
    _t0=$(date +%s)
    while :; do
        if _line=$(ha_gone "$1" "$2"); then
            HA_GONE_LINE="verified_gone ref=$1 $_line utc=$(ha_utc) after=$(( $(date +%s) - _t0 ))s"; return 0
        fi
        [ $(( $(date +%s) - _t0 )) -lt "$HA_VERIFY_SECONDS" ] || break
        sleep "$HA_POLL"
    done
    HA_GONE_LINE="NOT_VERIFIED ref=$1 $_line utc=$(ha_utc)"
    return 1
}
ha_new_ids() {  # the VM ids of a 200 listing (last body) absent from <pre-create ids file>
    ha_q ids | while read -r _id _nm; do
        if [ -n "$_id" ] && ! grep -qx "$_id" "$1" 2>/dev/null; then echo "$_id $_nm"; fi
    done
    return 0
}

# ---------------------------------------------------------------- the dead-men (deadline files, as tools/do_amd_steward.sh)
ha_write_deadman() {  # <state dir>: <state>/deadman/deadman.sh, which reads <state>/mac_deadline; composed and checked
    ( umask 077; mkdir -p "$1/deadman"; cp "$HA_CURLRC" "$1/deadman/curlrc" )
    cat > "$1/deadman/deadman.sh" <<DM_EOF
#!/bin/sh
# tools/hotaisle_vm_lib.sh's Mac dead-man: DELETEs the Hot Aisle VM named in $1/vm_ref once $1/mac_deadline
# passes, refused when the VM wears another description than $1/desc. The key is in the 0600 curl config here.
set -u
trap '' HUP INT
S='$1'
while :; do
    d=\$(cat "\$S/mac_deadline" 2>/dev/null); case "\$d" in ''|*[!0-9]*) d=0 ;; esac
    [ "\$(date +%s)" -ge "\$d" ] && break
    [ -d "\$S" ] || exit 0
    sleep 30
done
L="\$S/deadman/deadman.log"
echo "\$(date -u +%FT%TZ) dead-man firing" >> "\$L"
ref=\$(cat "\$S/vm_ref" 2>/dev/null)
[ -n "\$ref" ] || { echo "no VM ref recorded" >> "\$L"; exit 0; }
want=\$(cat "\$S/desc" 2>/dev/null)
c=\$(curl -K "\$S/deadman/curlrc" --max-time 60 -o "\$S/deadman/vm.json" -w '%{http_code}' '$HA_API/teams/$HA_TEAM/$HA_RES/'"\$ref/" 2>> "\$L")
if [ "\$c" = 200 ]; then
    d=\$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("description") or "")' "\$S/deadman/vm.json" 2>/dev/null)
    if [ -n "\$d" ] && [ "\$d" != "\$want" ]; then echo "REFUSED ref=\$ref: description '\$d' is not '\$want'" >> "\$L"; exit 0; fi
    n=1
    while [ "\$n" -le 6 ]; do
        c=\$(curl -K "\$S/deadman/curlrc" --max-time 900 -o /dev/null -w '%{http_code}' -X DELETE '$HA_API/teams/$HA_TEAM/$HA_RES/'"\$ref/?force=true" 2>> "\$L")
        echo "\$(date -u +%FT%TZ) DELETE \$ref attempt \$n -> \$c" >> "\$L"
        case "\$c" in 2*|404) break ;; esac
        sleep 15; n=\$((n + 1))
    done
fi
DM_EOF
    sh -n "$1/deadman/deadman.sh"
}
ha_arm_deadman() {  # <state dir>: starts the dead-man detached; its pid in <state>/deadman.pid
    ha_write_deadman "$1" || return 1
    nohup sh -c 'trap "" HUP INT; exec sh "$0"' "$1/deadman/deadman.sh" > /dev/null 2>&1 < /dev/null &
    echo $! > "$1/deadman.pid"; sleep 1
    kill -0 "$(cat "$1/deadman.pid")" 2>/dev/null
}
ha_set_deadline() { printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1"; }   # <file> <epoch>, atomically
ha_watchdog_installer() {  # <ref> <guard dir on the box>: the on-box watchdog's installer, on stdout
    cat <<INST
set -e
umask 077; mkdir -p $2
cat > $2/selfkill.sh <<'SK'
#!/bin/sh
# tools/hotaisle_vm_lib.sh's ON-BOX watchdog: DELETEs Hot Aisle VM $1 when $2/deadline passes, or when that file is
# missing or unreadable (fail safe). Every box-persisted job's results go to R2 first.
set -u
while :; do
    d=\$(cat $2/deadline 2>/dev/null); case "\$d" in ''|*[!0-9]*) d=0 ;; esac
    [ "\$(date +%s)" -ge "\$d" ] && break
    sleep 20
done
[ ! -f /root/box-persist/bin/box_persist_run.sh ] || bash /root/box-persist/bin/box_persist_run.sh --flush-all 120 >> $2/selfkill.out 2>&1 || true
n=1
while [ \$n -le 40 ]; do
    c=\$(curl -K $2/curlrc --max-time 900 -o $2/selfkill.body -w '%{http_code}' -X DELETE '$HA_API/teams/$HA_TEAM/$HA_RES/$1/?force=true')
    echo "\$(date -u +%FT%TZ) DELETE $1 attempt \$n -> \$c" >> $2/selfkill.out
    case "\$c" in 2*|404) sleep 3600 ;; esac
    sleep 15; n=\$((n + 1))
done
SK
chmod 700 $2/selfkill.sh
cat > /etc/systemd/system/mojolearn-selfkill.service <<'UNIT'
[Unit]
Description=mojolearn Hot Aisle self-destruct (DELETE this VM at $2/deadline)
After=network-online.target
[Service]
ExecStart=/bin/sh $2/selfkill.sh
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now mojolearn-selfkill.service
sleep 2
echo ACTIVE=\$(systemctl is-active mojolearn-selfkill.service)
echo REF_BAKED_IN=\$(grep -c '$HA_RES/$1/?force=true' $2/selfkill.sh)
echo TOKEN_GET_HTTP=\$(curl -K $2/curlrc --max-time 30 -o $2/self.json -w '%{http_code}' '$HA_API/teams/$HA_TEAM/$HA_RES/$1/')
python3 -c 'import json,sys; print("DESC=" + (json.load(open(sys.argv[1])).get("description") or ""))' $2/self.json 2>/dev/null || echo DESC=
INST
}
