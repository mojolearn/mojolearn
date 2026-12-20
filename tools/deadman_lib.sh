# tools/deadman_lib.sh -- sourced, never run. THE ONE DEAD-MAN of every rented box (Andrew, 2026-12-19: "when we
# launch things is deadman a toggle that we can easily turn on and off or are you doing lots of things manually?").
#
# Until 2026-12-19 each rent tool composed its own: tools/dev_pod.sh, tools/do_amd_steward.sh,
# tools/hotaisle_vm_lib.sh, tools/do_extra_leg.sh and tools/runpod_cpu_leg.sh each had their own timer loop or
# `sleep`, their own way to start it detached, their own pid handling, and two of them their own copy of the on-box
# self-destruct unit; nothing listed the live rentals in one place, and a deadline was moved by a different command
# per tool. This file is the one copy of all of that. The command over it is tools/deadman.sh (status, extend, off,
# on).
#
# TWO LINES OF DEFENCE, as before, on every provider:
#   1. ON THE BOX (the one that matters: the laptop is the thing that goes away). The box ends its own rental at its
#      deadline, laptop or no laptop: a systemd unit that DELETEs the rental through the provider's API when the
#      deadline file passes, or is missing or unreadable (deadman_box_unit: DigitalOcean droplets, Hot Aisle VMs);
#      on RunPod, where a container cannot hold a systemd unit, tools/runpod_guard.sh's watchdog (a dev pod, a CPU
#      leg) or the job queue's own idle lease (the shared nvc and cpc pods, tools/nvidia_central.sh). The provider's
#      key reaches the box on ssh stdin into a 0600 curl config and is in no argv.
#   2. ON THE MAC (the second line; it sleeps when the laptop sleeps and fires when it wakes): ONE timer per box
#      (deadman_arm). It reads the box's deadline FILE every 30 seconds, so a deadline is moved by writing the file
#      (deadman_set): nothing is killed and restarted to extend. At the deadline it runs the box's KILL SCRIPT, which
#      is the provider's part and stays with the tool that knows the provider (delete by id and by name, verify).
#
# ARMED BY DEFAULT: every tool arms the Mac timer BEFORE its create call and the box's own deadline before any work,
# and refuses to go on when either does not start. There is no flag that rents without them.
#
# THE REGISTRY: $DEADMAN_HOME/<box>.env (~/mojolearn-evidence/deadman; "WHERE THE LIST IS" below), written by deadman_arm and
# deadman_register, removed by deadman_clear: the box, its provider, the tool that owns it, its state directory, what
# ends it on the box, and the command that moves both deadlines. tools/deadman.sh reads nothing else.
#
# A state directory <S> holds, for every tool (the names the tools already used):
#   <S>/mac_deadline          the Mac timer's deadline, epoch seconds (written whole, then renamed)
#   <S>/deadman.pid           the Mac timer's pid
#   <S>/deadman/timer.sh      the timer; <S>/deadman/timer.log its one line when it fires
#   <S>/deadman/HELD          present while `deadman.sh off` holds the box (its text: until when)
# The timer ends without firing when <S> is gone (the tool's own teardown removed it).
#
# Serial by nature: one small process per rented box.

DEADMAN_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
# WHERE THE LIST IS. ~/mojolearn-evidence/deadman, or MOJOLEARN_DEADMAN_HOME. A tool run with its state directory
# moved by its own variable (a test, a second account: MOJOLEARN_DEVPOD_STATE, MOJOLEARN_STEWARD_DO_STATE,
# MOJOLEARN_HOTAISLE_STATE) keeps its list beside that state, in <its parent>/deadman, so a test never writes into
# the real list; `MOJOLEARN_DEADMAN_HOME=<that directory> tools/deadman.sh status` shows such a list.
_dm_state="${MOJOLEARN_DEVPOD_STATE:-${MOJOLEARN_STEWARD_DO_STATE:-${MOJOLEARN_HOTAISLE_STATE:-}}}"
if [ -n "${MOJOLEARN_DEADMAN_HOME:-}" ]; then DEADMAN_HOME="$MOJOLEARN_DEADMAN_HOME"
elif [ -n "$_dm_state" ]; then DEADMAN_HOME="$(dirname "$_dm_state")/deadman"
else DEADMAN_HOME="$HOME/mojolearn-evidence/deadman"; fi
#: how often the Mac timer reads its deadline file, seconds (tests shorten it)
DEADMAN_POLL="${MOJOLEARN_DEADMAN_POLL:-30}"

# deadman_start SCRIPT PIDFILE: SCRIPT started in its own session (tools/deadman_session.py: a client that cleans up
# its process group after the launcher exits must not take the timer with it), its pid in PIDFILE; 1 when it is not
# alive a second later. The one way a Mac-side timer starts.
deadman_start() {
    python3 "$DEADMAN_LIB_DIR/deadman_session.py" "$1" > "$2" || return 1
    sleep 1
    _dm_p=$(cat "$2" 2>/dev/null || true)
    case "$_dm_p" in ''|*[!0-9]*|0) return 1 ;; esac   # (never `kill -0 0`: see deadman_alive)
    kill -0 "$_dm_p" 2>/dev/null
}

# deadman_stop PIDFILE: the timer of PIDFILE and its children stopped; the pid file removed. Nothing when there is none.
deadman_stop() {
    _dm_p=$(cat "$1" 2>/dev/null || true)
    case "$_dm_p" in ''|*[!0-9]*|0) ;; *) pkill -P "$_dm_p" 2>/dev/null || true; kill "$_dm_p" 2>/dev/null || true ;; esac
    rm -f "$1"
}

# deadman_alive STATE_DIR: 0 when the Mac timer of STATE_DIR runs.
deadman_alive() {
    # a missing pid file is "not running": never `kill -0 0`, which signals this shell's own process group and so
    # always answers yes (the form the tools' own tests had: `kill -0 "$(cat pid || echo 0)"`)
    _dm_p=$(cat "$1/deadman.pid" 2>/dev/null || true)
    case "$_dm_p" in ''|*[!0-9]*|0) return 1 ;; esac
    kill -0 "$_dm_p" 2>/dev/null
}

# deadman_set STATE_DIR EPOCH: the Mac timer's deadline, written whole and renamed (the timer never reads half a file).
deadman_set() {
    case "$2" in ''|*[!0-9]*) return 1 ;; esac
    printf '%s\n' "$2" > "$1/mac_deadline.tmp" && mv "$1/mac_deadline.tmp" "$1/mac_deadline"
}

# deadman_timer STATE_DIR KILL_SCRIPT: writes STATE_DIR/deadman/timer.sh, the one timer loop: it waits until
# STATE_DIR/mac_deadline passes (a missing or unreadable deadline counts as passed: fail safe), ends silently when
# STATE_DIR is gone, and then becomes KILL_SCRIPT. Checked with `sh -n`.
deadman_timer() {
    ( umask 077; mkdir -p "$1/deadman" ) || return 1
    sed -e "s|@S@|$(_dm_sub "$1")|g" -e "s|@KILL@|$(_dm_sub "$2")|g" -e "s|@POLL@|$DEADMAN_POLL|g" \
        > "$1/deadman/timer.sh" <<'DEADMAN_TIMER'
#!/bin/sh
# tools/deadman_lib.sh's Mac timer (the second line of defence; the box ends its own rental first). Waits for
# @S@/mac_deadline, then runs the provider's kill script.
set -u
trap '' HUP INT
S='@S@'
while :; do
    [ -d "$S" ] || exit 0
    d=$(cat "$S/mac_deadline" 2>/dev/null); case "$d" in ''|*[!0-9]*) d=0 ;; esac
    [ "$(date +%s)" -ge "$d" ] && break
    sleep @POLL@
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) dead-man firing (deadline $d)" >> "$S/deadman/timer.log"
exec sh '@KILL@'
DEADMAN_TIMER
    sh -n "$1/deadman/timer.sh"
}

# deadman_arm BOX PROVIDER STATE_DIR KILL_SCRIPT EPOCH [BOX_SIDE] [EXTEND_CMD]: the Mac timer of BOX armed to fire at
# EPOCH and BOX entered in the registry. An earlier timer of the same state directory is stopped first (one timer
# per box). BOX_SIDE says in plain words what ends the box on the box; EXTEND_CMD is the command that moves BOTH
# deadlines, with %MIN% where the minutes go ("" for a box whose deadline is fixed at launch). 1 when the timer did
# not compose or start: the caller creates nothing then.
deadman_arm() {
    deadman_set "$3" "$5" || return 1
    deadman_timer "$3" "$4" || return 1
    deadman_stop "$3/deadman.pid"
    deadman_start "$3/deadman/timer.sh" "$3/deadman.pid" || return 1
    deadman_register "$1" "$2" "$3" "${6:-}" "${7:-}"
}

# deadman_register BOX PROVIDER STATE_DIR [BOX_SIDE] [EXTEND_CMD]: BOX in the registry (deadman_arm does it; a tool
# whose Mac side is not a deadline timer, the shared pods' queue watcher, calls it alone). Values are written quoted,
# so the file can be sourced.
deadman_register() {
    case "$1" in ''|*[!A-Za-z0-9._-]*) return 1 ;; esac
    ( umask 077; mkdir -p "$DEADMAN_HOME" ) || return 1
    {
        printf 'BOX=%s\n' "$(_dm_quote "$1")"
        printf 'PROVIDER=%s\n' "$(_dm_quote "$2")"
        printf 'STATE_DIR=%s\n' "$(_dm_quote "$3")"
        printf 'BOX_SIDE=%s\n' "$(_dm_quote "${4:-}")"
        printf 'EXTEND_CMD=%s\n' "$(_dm_quote "${5:-}")"
        printf 'TOOL=%s\n' "$(_dm_quote "${0##*/}")"
        printf 'ARMED_AT=%s\n' "$(_dm_quote "$(date -u +%Y-%m-%dT%H:%M:%SZ)")"
    } > "$DEADMAN_HOME/$1.env.tmp" && mv "$DEADMAN_HOME/$1.env.tmp" "$DEADMAN_HOME/$1.env"
}

# deadman_clear BOX [STATE_DIR]: after the rental is VERIFIED gone: the Mac timer of STATE_DIR stopped (when given)
# and BOX out of the registry. A tool that could not verify calls nothing and leaves both armed.
deadman_clear() {
    [ -z "${2:-}" ] || deadman_stop "$2/deadman.pid"
    case "$1" in ''|*[!A-Za-z0-9._-]*) return 0 ;; esac
    rm -f "$DEADMAN_HOME/$1.env"
}

# deadman_box_unit GUARD_DIR DELETE_URL MAX_TIME WHAT: on stdout, the shell that installs THE ON-BOX SELF-DESTRUCT on
# a rented machine with systemd (run it there as root, after the provider's key is in GUARD_DIR/curlrc, 0600). The
# unit DELETEs DELETE_URL when GUARD_DIR/deadline passes, or when that file is missing or unreadable (fail safe),
# after every box-persisted job's results went to R2 (tools/box_persist_run.sh --flush-all, bounded at 120 s); it
# retries the DELETE forty times and systemd restarts it for ever. The deadline is moved by writing the file
# (deadman_box_set). The caller appends its own report lines (is the unit active, does the key answer).
deadman_box_unit() {
    sed -e "s|@G@|$(_dm_sub "$1")|g" -e "s|@URL@|$(_dm_sub "$2")|g" -e "s|@MAX@|$(_dm_sub "$3")|g" \
        -e "s|@WHAT@|$(_dm_sub "$4")|g" <<'DEADMAN_BOX'
set -e
umask 077; mkdir -p @G@
cat > @G@/selfkill.sh <<'SK'
#!/bin/sh
# tools/deadman_lib.sh's ON-BOX self-destruct: DELETEs @WHAT@ when @G@/deadline passes, or when that file is missing
# or unreadable (fail safe). Every box-persisted job's results go to R2 first.
set -u
while :; do
    d=$(cat @G@/deadline 2>/dev/null); case "$d" in ''|*[!0-9]*) d=0 ;; esac
    [ "$(date +%s)" -ge "$d" ] && break
    sleep 20
done
[ ! -f /root/box-persist/bin/box_persist_run.sh ] || bash /root/box-persist/bin/box_persist_run.sh --flush-all 120 >> @G@/selfkill.out 2>&1 || true
n=1
while [ $n -le 40 ]; do
    c=$(curl -K @G@/curlrc --max-time @MAX@ -o @G@/selfkill.body -w '%{http_code}' -X DELETE '@URL@')
    echo "$(date -u +%FT%TZ) DELETE @WHAT@ attempt $n -> $c" >> @G@/selfkill.out
    case "$c" in 2*|404) sleep 3600 ;; esac
    sleep 15; n=$((n + 1))
done
SK
chmod 700 @G@/selfkill.sh
cat > /etc/systemd/system/mojolearn-selfkill.service <<'UNIT'
[Unit]
Description=mojolearn self-destruct (DELETE @WHAT@ at @G@/deadline)
After=network-online.target
[Service]
ExecStart=/bin/sh @G@/selfkill.sh
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now mojolearn-selfkill.service
sleep 2
DEADMAN_BOX
}

# deadman_box_set GUARD_DIR EPOCH: on stdout, the command that moves the on-box deadline (run on the box): the file
# written whole and renamed, read back, and the unit's state on the last line ("active").
deadman_box_set() {
    printf "printf '%%s\\\\n' %s > %s/deadline.tmp && mv %s/deadline.tmp %s/deadline && cat %s/deadline && systemctl is-active mojolearn-selfkill.service" \
        "$2" "$1" "$1" "$1" "$1"
}

# a value made safe as the replacement of a sed `s|..|..|` (backslash, ampersand and the delimiter escaped)
_dm_sub() { printf '%s' "$1" | sed -e 's/[\\&|]/\\&/g'; }
# a value in single quotes for a file that is sourced
_dm_quote() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }
