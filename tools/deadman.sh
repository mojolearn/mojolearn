#!/bin/bash
# tools/deadman.sh -- SEE AND MOVE THE DEAD-MAN OF EVERY RENTED BOX, in one place (Andrew, 2026-12-19; the mechanism
# is tools/deadman_lib.sh, which every rent tool calls).
#
#   tools/deadman.sh status                 every live rental: its box, provider, deadline (and how long that is
#                                           from now), whether the Mac timer runs, what ends it on the box, and
#                                           whether it is held. Exit 1 when a box has no running Mac timer.
#   tools/deadman.sh extend <box> <minutes> both deadlines (on the box and on the Mac) to now + minutes
#   tools/deadman.sh off <box>              HOLD the box: both deadlines to now + $MOJOLEARN_DEADMAN_OFF_MIN (default
#                                           1440, one day), and the box shown as HELD until then
#   tools/deadman.sh on <box> <minutes>     end the hold: both deadlines to now + minutes
#
# OFF IS A HOLD WITH AN END, NEVER NO DEAD-MAN. A box with no deadline at all is the one failure this exists to
# prevent (a session ends and the box bills until someone notices), and the laptop that would switch it back on is
# the thing that goes away. So `off` moves both deadlines a day out and says so in `status`; after that day the box
# ends itself as any other. A longer job: `off` again, or `extend`.
#
# EXTEND GOES THROUGH THE TOOL THAT OWNS THE BOX (the registry's EXTEND_CMD: dev_pod.sh extend, do_amd_steward.sh
# extend, hotaisle_amd.sh extend), because moving the deadline ON THE BOX is the provider's part (an ssh to a
# droplet's deadline file, a new watchdog on a RunPod pod). Each of them moves the Mac deadline first, so the Mac
# timer is never earlier than a deadline the box may hold. A box whose deadline is fixed at launch (a one-shot leg)
# or whose lease is its job queue (the shared nvc and cpc pods) says so and is not moved.
#
# It rents nothing and deletes nothing. Ending a box is its own tool's `down`.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/tools/deadman_lib.sh"
OFF_MIN="${MOJOLEARN_DEADMAN_OFF_MIN:-1440}"

die() { echo "deadman: $*" >&2; exit 1; }
now() { date +%s; }
utc() { date -u -r "$1" +%Y-%m-%dT%H:%MZ 2>/dev/null || date -u -d "@$1" +%Y-%m-%dT%H:%MZ; }

entries() {  # the registry's boxes, one per line
    local f
    for f in "$DEADMAN_HOME"/*.env; do [ -f "$f" ] && basename "$f" .env; done
    return 0
}
load() {  # <box>: its entry's fields into BOX PROVIDER STATE_DIR BOX_SIDE EXTEND_CMD TOOL ARMED_AT
    case "$1" in ''|*[!A-Za-z0-9._-]*) die "no such box name: $1" ;; esac
    [ -f "$DEADMAN_HOME/$1.env" ] || die "no rented box named $1 in $DEADMAN_HOME (tools/deadman.sh status lists them)"
    BOX=""; PROVIDER=""; STATE_DIR=""; BOX_SIDE=""; EXTEND_CMD=""; TOOL=""; ARMED_AT=""
    # shellcheck disable=SC1090
    . "$DEADMAN_HOME/$1.env"
}

status() {
    local box d left line bad=0 any=0 timer held
    for box in $(entries); do
        load "$box"
        if [ ! -d "$STATE_DIR" ]; then
            # the tool's own teardown removed the state: the rental ended; the entry goes with it
            rm -f "$DEADMAN_HOME/$box.env"
            echo "$box  ENDED (its state $STATE_DIR is gone); removed from the list"
            continue
        fi
        any=1
        if deadman_alive "$STATE_DIR"; then timer="Mac timer running"; else timer="MAC TIMER NOT RUNNING"; bad=1; fi
        d=$(cat "$STATE_DIR/mac_deadline" 2>/dev/null || true)
        # a box whose lease is not a deadline (a shared pod: its job queue) says so in this marker
        [ ! -f "$STATE_DIR/deadman/NO_DEADLINE" ] || d=""
        case "$d" in
            ''|*[!0-9]*) line="no deadline file: its lease is ${BOX_SIDE:-not recorded}" ;;
            *) left=$(( (d - $(now)) / 60 ))
               line="deadline $(utc "$d") (in $left min)"
               [ "$left" -ge 0 ] || line="deadline $(utc "$d") PASSED $(( -left )) min ago" ;;
        esac
        held=""
        [ ! -f "$STATE_DIR/deadman/HELD" ] || held="  HELD OFF $(cat "$STATE_DIR/deadman/HELD")"
        echo "$box  $PROVIDER  $line  $timer  on the box: ${BOX_SIDE:-not recorded}$held  (${TOOL:-?}, armed $ARMED_AT)"
    done
    [ "$any" = 1 ] || echo "no rented box is listed in $DEADMAN_HOME"
    return "$bad"
}

move() {  # <box> <minutes> [hold]: both deadlines through the owning tool
    local box=$1 minutes=$2 cmd cap=()
    case "$minutes" in ''|*[!0-9]*|0) die "minutes is a positive whole number, not '$minutes'" ;; esac
    load "$box"
    [ -d "$STATE_DIR" ] || die "$box: its state $STATE_DIR is gone (the rental ended)"
    [ -n "$EXTEND_CMD" ] || die "$box: its deadline is not moved from here (on the box: ${BOX_SIDE:-not recorded}); a one-shot leg's deadline is fixed at launch, and a shared pod's lease is its job queue"
    cmd=${EXTEND_CMD//%MIN%/$minutes}
    echo "deadman: $box: $cmd"
    # a hold is longer than tools/dev_pod.sh allows one lease to be (its cap, 240 min): the cap is raised for the
    # hold's own call and for nothing else (a plain extend keeps the cap)
    [ "${3:-}" != hold ] || cap=(env "MOJOLEARN_DEVPOD_MAX_LEASE_MIN=$minutes")
    ( cd "$ROOT" && ${cap[@]+"${cap[@]}"} bash -c "$cmd" ) \
        || die "$box: the extend did not succeed; read its lines above (the Mac deadline may have moved, the box's may not)"
    deadman_alive "$STATE_DIR" || die "$box: extended, but its Mac timer is NOT running: run the owning tool's extend again, or end the box"
}

cmd="${1:-}"; [ $# -eq 0 ] || shift
case "$cmd" in
status) status ;;
extend)
    [ $# -eq 2 ] || die "usage: tools/deadman.sh extend <box> <minutes>"
    move "$1" "$2"
    rm -f "$STATE_DIR/deadman/HELD"
    echo "deadman: $1 extended by $2 min" ;;
off)
    [ $# -eq 1 ] || die "usage: tools/deadman.sh off <box>"
    move "$1" "$OFF_MIN" hold
    mkdir -p "$STATE_DIR/deadman"
    echo "until $(utc $(( $(now) + OFF_MIN * 60 ))) (tools/deadman.sh on $1 <minutes> ends the hold)" > "$STATE_DIR/deadman/HELD"
    echo "deadman: $1 is HELD: it ends itself in $OFF_MIN min unless it is held again; nothing else will end it before" ;;
on)
    [ $# -eq 2 ] || die "usage: tools/deadman.sh on <box> <minutes>"
    move "$1" "$2"
    rm -f "$STATE_DIR/deadman/HELD"
    echo "deadman: $1 is armed again: it ends itself in $2 min" ;;
*)  sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; [ "$cmd" = "" ] || [ "$cmd" = help ] || exit 2 ;;
esac
