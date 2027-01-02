#!/bin/bash
# Owner 2026-10-22: dedicated Apple fast build work is stopped.
# Refuse before taking a slot; existing controllers can continue to identical.
# 2026-10-23 (Andrew: "that may not be a rule we want to follow now"): integration and release builds may compile
# the FAST set (MOJOLEARN_INTEG_BUILD=1); dedicated Apple FAST lane work stays paused.
if [ "${MOJOLEARN_NUMERIC_MODE:-}" = fast ] && [ "${MOJOLEARN_INTEG_BUILD:-0}" != 1 ]; then
  echo "REFUSED: Apple fast builds are paused by owner instruction 2026-10-22 (integration builds set MOJOLEARN_INTEG_BUILD=1); continue identical." >&2
  exit 78
fi
# compile_slot.sh <command...>: (versioned copy; origin ~/mojolearn-evidence/compile_slot.sh, now a shim that execs this file)
# compile_slot.sh <command...>: run a compile holding one of N machine-wide slots (mkdir locks),
# N = MOJOLEARN_COMPILE_SLOTS (default 2; Andrew 2026-10-28: protect the Mac). Every lane subagent
# wraps its mojo builds in this so at most N compile at once.
# The laptop's compile rule (AGENTS.md: -j 1 and MOJOLEARN_COMPILE_JOBS=1) lives here and only here: on macOS an
# unset MOJOLEARN_COMPILE_JOBS becomes 1. Elsewhere it is left unset and tools/ops/capi_build.sh gives 1 as well
# (one compiler thread per unit everywhere, Andrew 2026-12-06); a rented box fills its cores with units side by side.
if [ "$(uname -s)" = Darwin ] && [ -z "${MOJOLEARN_COMPILE_JOBS:-}" ]; then
  export MOJOLEARN_COMPILE_JOBS=1
fi
# THE METAL KERNELS' MINIMUM MACOS (lane w943, 2026-12-26). `--target-accelerator apple-m1` is a Metal 3.2 / AIR 2.7
# target, but the compiler hands each kernel to Apple's `metal` with no version, and that tool then takes the newest
# macOS of the installed SDK: every payload of the 2026-12-26 build came out as AIR 2.8 for macOS 26. (Read from the
# files, lane w943a; no build has proved it yet. The payloads say Metal 3.2, which the compiler pairs with macOS 15, so
# the 26 is not the compiler's; Apple's tool holds the words "overriding the module target triple" and this variable's
# name; the payloads of 0.9.1, built with the variable unset too, all say 26. The payload check decides.) It reads
# MACOSX_DEPLOYMENT_TARGET, so the compile of a Metal target gets the one stated minimum (tools/ops/macos_floor.py
# METAL_MINIMUM_MACOS). Set here, for a compile line that names a Metal target, because capi_build.sh unsets the
# variable for its links (their minimum is in the flags) and because an edit of capi_build.sh or capi_split.py moves
# every library's key, the CPU ones included. The store keys the value for Metal libraries (tools/ops/unit_store.py
# fields_of) and the build refuses a payload of another macOS (macos_floor.py target_problems). A `-metal4` target is
# macOS 26 by its own name and is left alone; so is every other compile.
accel="" prev="" unit=""
for a in "$@"; do
  [ "$prev" = --target-accelerator ] && accel=$a
  [ "$prev" = -o ] && unit=${a##*/}   # (what this compile writes: its name in THE MEMORY WATCHER'S line below)
  case $a in --target-accelerator=*) accel=${a#*=} ;; esac
  prev=$a
done
case $accel in
  *metal4*) ;;
  apple-*|metal:*)
    MACOSX_DEPLOYMENT_TARGET=$(python3 "$(dirname "$0")/ops/macos_floor.py" --metal-minimum) \
      && [ -n "$MACOSX_DEPLOYMENT_TARGET" ] \
      || { echo "compile_slot: no Metal minimum macOS from tools/ops/macos_floor.py: not compiled" >&2; exit 2; }
    export MACOSX_DEPLOYMENT_TARGET ;;
esac
# A COMPILE THE MEMORY WATCHER ENDED (lane w1462, 2027-01-02: units meta and nnimport were ended by it, came back as exit
# 143 with no library, and a round's summary that counted error lines read them as compiled). This script then prints
# one line on stderr, `COMPILE_GUARD ended reason=.. limit=.. seen=.. tree_gib=.. record=.. exit=<the command's own
# status> seconds=.. unit=<the -o file, else the command>`, and exits with GUARD_STATUS, which no compiler, no signal
# (128 and up) and no other refusal here uses. tools/ops/compile_outcome.py reads both (GUARD_RC, the same number).
# Otherwise the exit status is the command's own, as before.
GUARD_STATUS=97
GUARD_WAIT_S=30
MARKS=$HOME/mojolearn-evidence/compile-guard
S=$HOME/mojolearn-evidence/compile-slots; mkdir -p $S
N=${MOJOLEARN_COMPILE_SLOTS:-2}
case $N in ""|*[!0-9]*|0) echo "compile_slot: MOJOLEARN_COMPILE_SLOTS must be a positive integer" >&2; exit 2 ;; esac
while :; do
  for i in $(seq 1 "$N"); do
    if mkdir $S/slot$i 2>/dev/null; then
      echo $$ > $S/slot$i/pid
      trap "rm -rf $S/slot$i" EXIT INT TERM
      # The laptop's memory limit for a compile (2026-12-26, two panics from Apple's air-lld growing past 20 GiB on
      # one kernel): a watcher ends this compile's processes before the machine runs out; the limits and the reason
      # are in tools/ops/compile_memory_guard.sh. MOJOLEARN_COMPILE_GUARD=0 turns it off.
      guard="" mark=$MARKS/ended.$$
      if [ "$(uname -s)" = Darwin ] && [ "${MOJOLEARN_COMPILE_GUARD:-1}" != 0 ]; then
        mkdir -p "$MARKS"; rm -f "$mark"
        bash "$(dirname "$0")/ops/compile_memory_guard.sh" $$ "$MARKS" "$mark" &
        guard=$!
        trap "kill $guard 2>/dev/null; rm -rf $S/slot$i; rm -f $mark $mark.part" EXIT INT TERM
      fi
      started=$(date +%s)
      nice -n 19 "$@"; rc=$?
      if [ -n "$guard" ] && [ -f "$mark" ]; then
        # (the watcher is let finish: it kills, two seconds after its TERM, what of the compile ignored it. Before, this
        # script's end stopped it first. At most GUARD_WAIT_S seconds: a watcher that hangs never holds the slot)
        waited=0
        while kill -0 "$guard" 2>/dev/null && [ "$waited" -lt "$GUARD_WAIT_S" ]; do sleep 1; waited=$((waited + 1)); done
        unit=$(printf '%s' "${unit:-$*}" | tr -c 'A-Za-z0-9._/:+-' '_' | cut -c1-200)
        echo "$(cat "$mark") exit=$rc seconds=$(($(date +%s) - started)) unit=$unit" >&2
        rm -f "$mark"
        exit $GUARD_STATUS
      fi
      exit $rc
    fi
    # reclaim a slot whose holder died, or one taken before this machine started (a crash leaves it: its process number
    # can belong to another program now, or its pid file never reached the disk). The time alone does not decide: macOS
    # moves its start time when the clock is set, so a slot whose process is a compile_slot.sh is never taken over
    p=$(cat $S/slot$i/pid 2>/dev/null)
    if [ -n "$p" ] && ! kill -0 $p 2>/dev/null; then
      rm -rf $S/slot$i
    elif [ "$(uname -s)" = Darwin ]; then
      boot=$(/usr/sbin/sysctl -n kern.boottime 2>/dev/null | sed -n 's/^{ sec = \([0-9]*\),.*/\1/p')
      made=$(/usr/bin/stat -f %m $S/slot$i 2>/dev/null)
      if [ -n "$boot" ] && [ -n "$made" ] && [ "$made" -lt "$boot" ]; then
        owner=""; [ -z "$p" ] || owner=$(/bin/ps -o command= -p $p 2>/dev/null)
        case $owner in *compile_slot*) ;; *) rm -rf $S/slot$i ;; esac
      fi
    fi
  done
  sleep 15
done
