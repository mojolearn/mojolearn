# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/once_driver.sh -- sourced (bash 3.2 or later) on the orchestrator's Mac, never run. What the two one-time
# tests' commands (tools/ops/cross_language_once.sh, tools/ops/cross_vendor_once.sh) ask of the box tools, written once.
# Run from the checkout's root. It rents nothing and starts nothing of its own.
#
#   once_nv_state <pod job id>       the queue's word for the job: queued, starting, running, done, failed, timeout,
#                                    cancelled, ...; `unknown` when three questions got no answer. The word is the
#                                    status answer's first line (`job <n>: <word>`); the lines after it are the job's
#                                    record and the end of its log, which may hold any of these words
#   once_nv_live <pod job id>        0 while the job is queued, starting or running, or the pod does not answer (no
#                                    answer never reads as an ended job)
#   once_tag_of_job <pod job id>     the job's results tag (tools/box_persist_lib.sh bp_note_job wrote it at the submit)
#   once_newest_tag <tag prefix>     the newest results tag that starts with it, or nothing
#   once_started <log> <pid> <words> [seconds]
#                                    waits (default 600 s) until the process <pid>, which holds a droplet job's ssh, has
#                                    <words> in its log (the job runs on the droplet, and from then on without this
#                                    Mac); 1 when it ended before that or the time passed

ONCE_TAGS="${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}"

once_nv_state() {
    local n=0 word
    while [ "$n" -lt 3 ]; do
        word=$(bash tools/nvidia_central.sh status "$1" 2> /dev/null | sed -n 's/^job [0-9]*: *\([a-z]*\).*/\1/p' | head -n 1)
        [ -z "$word" ] || { echo "$word"; return 0; }
        n=$(( n + 1 )); sleep "${ONCE_ASK_AGAIN:-10}"
    done
    echo unknown
}

once_nv_live() {
    case "$(once_nv_state "$1")" in queued|starting|running|unknown) return 0 ;; esac
    return 1
}

once_tag_of_job() {
    local f
    f=$(grep -l "^$1	" "$ONCE_TAGS"/*/job.txt 2> /dev/null | tail -n 1)
    [ -z "$f" ] || basename "$(dirname "$f")"
}

once_newest_tag() { ls -1t "$ONCE_TAGS" 2> /dev/null | grep -m 1 "^$1-[0-9]"; }

once_started() {
    local left=${4:-600}
    while [ "$left" -gt 0 ]; do
        grep -q "$3" "$1" 2> /dev/null && return 0
        kill -0 "$2" 2> /dev/null || return 1
        sleep 2; left=$(( left - 2 ))
    done
    return 1
}
