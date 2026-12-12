# shellcheck shell=bash
# tools/ops/box_mem_sched.sh -- sourced (bash), never run. The memory-admitted unit scheduler of a rented box job,
# shared by every job on the box through one ledger (lane fx-cpu-box-wait, 2026-11-20).
#
# WHY. On 2026-11-20 the CPU check box (32 vCPU / 64 GB) ran job cpc1-0001 while six more checks were queued. Each of
# them ended within a minute with every unit "no result" and `failed 1`: the scheduler loop died on its first minute
# report (`${!PID[*]}` of an empty associative array under `set -u`, cpu_box_checks_job.sh:219 at fde1016eb2) while its
# units were still waiting for memory that cpc1-0001 held. A unit that does not fit now WAITS; the job ends only when
# every unit has run, or was refused as "cannot fit: needs N GiB of M" (its estimate is above the whole allocation).
#
# ADMISSION. Every job on the box shares $SCHED_HOME/ledger (one file per running unit: "<unit pid> <estimate kB>";
# a dead pid's entry is dropped) under $SCHED_HOME/ledger.lock. A unit starts when
#     reserved (every live ledger entry) + held (reservations ahead of it) + its estimate <= BUDGET_KB
# A unit larger than BUDGET_KB (but within TOTAL_KB) starts only when nothing is reserved and nothing is held ahead.
# FAIRNESS, so a large unit is never starved by smaller ones backfilling from other jobs: a job's oldest waiting unit
# that has waited SCHED_RESERVE_S (300 s; at once for a unit larger than the budget) writes a reservation
# $SCHED_HOME/reserve/<tag>-<name> ("<job pid> <estimate kB> <epoch>"). Reservations count against every unit except
# those of OLDER reservations, so the oldest one always progresses as running units finish (no deadlock): one per job.
#
#
# THE BUILD LOCK (lane w8-boxlock, 2026-12-12; the rule is in tools/ops/build_lock_lib.sh's header). A unit whose QUEUE
# line carries a fourth field `lock` compiles, so it runs only while this job holds the box's build lock
# ($SCHED_HOME/build.lock). It is admitted when its memory fits AND the lock is this job's or free at that moment
# (`build_lock_try`, never a wait), both decided under the ledger's lock, so its ledger entry is written only when the
# lock is granted. The job holds the lock (fd SCHED_LOCK_FD, 7) while any of its lock units runs, and releases it when
# the last one ends. A lock unit that cannot have the lock writes no reservation (and drops one it held); one that
# waited BUILD_LOCK_WAIT seconds (21600) for the lock ends rc 75 with the holder named. On cpc1 (2026-12-12) one job's
# compile units held 37.5 GiB of ledger entries while they waited in `flock` for the lock, and the lock's holder waited
# for that memory: 1 h 40 min with 32 idle cores.
#
# DEADLOCK (same lane). Each job writes $SCHED_HOME/state/<tag> ("<job pid> <stalled since, epoch or 0> <queued>"). A job
# is stalled while it has queued units and none running. When it has been stalled SCHED_DEADLOCK_S (600 s) and another
# live job on the box has too (and no third process holds the build lock they may wait on: a stalled scheduler job
# never holds it), its minute report prints a DEADLOCK line naming both jobs, the build lock's holder and
# every ledger entry and reservation, and the job whose stall began later ends its waiting units with rc
# SCHED_DEADLOCK_RC (76) and the line as their reason, so the queue reads red instead of idle; the other keeps waiting.
#
# UNIT MEMORY THAT GROWS. A unit is started with SCHED_LEDGER_ENTRY (its ledger file) and SCHED_BUDGET_KB exported: a
# unit that runs its own memory gate (tools/ops/capi_split.py build, through capi_build.sh --split) admits its compiles
# within the box's budget less every other entry and reservation, and rewrites its entry to what it runs (never below the
# estimate it was admitted with), so the other jobs see its real reservation.
#
# LIBRARY FIRST (lane w38-tools, 2026-12-12; tools/ops/native_testsuite_groups.py module note). A library build that is a
# unit (tools/ops/check_tiers.py lib) also writes $SCHED_HOME/claim/<its entry's name> ("<pid> <kB> <its entry>": the
# peaks of its units not yet compiled). The check programs' compiles leave that memory, beyond the library's own entry,
# so a waiting library unit is never passed by a check compile. Only those compiles read claims; this scheduler does not.
#
# The caller sets SCHED_HOME, SCHED_TAG (unique per job), RES, BUDGET_KB, TOTAL_KB, CORES, BUSY_FILE (the busy_sampler
# file of tools/ops/box_cores_lib.sh) and QUEUE (array of "name<TAB>class<TAB>estimate kB[<TAB>lock]" in start order),
# and defines
#   say <text>                 a log line
#   run_unit <name>            starts the unit in the background FROM THIS SHELL with fds 7, 8 and 9 closed, sets
#                              UNIT_PID (empty when it cannot start); the unit writes $RES/rc/<name> when it is over
#   sched_on_done <name> <rc>  optional: called once per finished unit; may queue more units with sched_front
#   sched_pending_note         optional: prints why more work is still to come (e.g. "check slices wait for the build")
#   sched_on_tick              optional: called once per loop turn before admission; may queue more units with
#                              sched_front (the box checks job deals the checks whose programs are already built)
# Optional: SCHED_TICK (2 s), SCHED_REPORT_S (60 s), SCHED_RESERVE_S (300 s), SCHED_DEADLOCK_S (600 s).
# Results: $RES/rc/<name> (by the units; 75 or 76 by the scheduler for a unit it ended unstarted), $RES/notrun/<name>
# (the reason a unit never started). SCHED_DEADLOCK is 1 after the loop when this job ended units on a deadlock.

SCHED_GIB=1048576
declare -gA SCHED_PID=() SCHED_SINCE=() SCHED_LOCKED=() SCHED_LOCKWAIT=()
SCHED_MY_RESERVE=''
SCHED_LOCK_FD=${SCHED_LOCK_FD:-7}
SCHED_LOCK_HELD=0
SCHED_STALL_SINCE=0
SCHED_DEADLOCK=0
SCHED_DEADLOCK_SAID=''
SCHED_DEADLOCK_RC=76
# shellcheck source=build_lock_lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/build_lock_lib.sh"

sched_front() { QUEUE=("$@" ${QUEUE[@]+"${QUEUE[@]}"}); }
sched_gib() { awk -v k="$1" 'BEGIN {printf "%.1f", k / 1048576}'; }

sched_ledger_sum() {  # kB reserved by every running unit of every job on the box (dead entries dropped)
    local s=0 f p kb
    for f in "$SCHED_HOME"/ledger/*; do
        [ -f "$f" ] || continue
        read -r p kb < "$f" 2> /dev/null || continue
        if [[ "$p" =~ ^[0-9]+$ ]] && [[ "$kb" =~ ^[0-9]+$ ]] && kill -0 "$p" 2> /dev/null; then s=$(( s + kb )); else rm -f "$f"; fi
    done
    echo "$s"
}

sched_held_ahead() {  # <my reservation file or ''>: kB held by live reservations ahead of me (all of them if I hold none)
    local mine=$1 s=0 f p kb t mt=''
    if [ -n "$mine" ] && [ -f "$mine" ]; then read -r p kb mt < "$mine" 2> /dev/null || mt=''; fi
    for f in "$SCHED_HOME"/reserve/*; do
        [ -f "$f" ] && [ "$f" != "$mine" ] || continue
        read -r p kb t < "$f" 2> /dev/null || continue
        if ! [[ "$p" =~ ^[0-9]+$ ]] || ! kill -0 "$p" 2> /dev/null; then rm -f "$f"; continue; fi
        if [[ "$mt" =~ ^[0-9]+$ ]] && [[ "$t" =~ ^[0-9]+$ ]]; then
            # only reservations older than mine (ties by name) hold memory ahead of me
            if [ "$t" -gt "$mt" ] || { [ "$t" -eq "$mt" ] && [[ "$f" > "$mine" ]]; }; then continue; fi
        fi
        [[ "$kb" =~ ^[0-9]+$ ]] && s=$(( s + kb ))
    done
    echo "$s"
}

sched_running_names() { local n out=''; for n in "${!SCHED_PID[@]}"; do out="$out $n"; done; echo "${out# }"; }

sched_holders() {  # every live ledger entry and reservation on the box (the DEADLOCK line names them)
    local f p kb out=''
    for f in "$SCHED_HOME"/ledger/* "$SCHED_HOME"/reserve/*; do
        [ -f "$f" ] || continue
        read -r p kb _ < "$f" 2> /dev/null || continue
        [[ "$kb" =~ ^[0-9]+$ ]] || continue
        out="$out ${f#"$SCHED_HOME"/} $(sched_gib "$kb") GiB (pid $p);"
    done
    echo "memory held:${out:- none}"
}

# THE ONE ORDER OF MEMORY AND THE BUILD LOCK (header): these three are the only places the scheduler touches the lock
sched_lock_get() {  # 0 when this job holds the build lock, taken now and at once if it was free; never a wait
    [ "$SCHED_LOCK_HELD" = 1 ] && return 0
    build_lock_try "$SCHED_LOCK_FD" || return 1
    SCHED_LOCK_HELD=1
}
sched_lock_free() {  # 0 when this job holds the build lock or nobody does (probed in a subshell, not kept)
    [ "$SCHED_LOCK_HELD" = 1 ] && return 0
    ( exec 6>> "$BUILD_LOCK" && flock -n 6 ) 2> /dev/null
}
sched_lock_drop() {  # releases the build lock when no running unit of this job needs it
    [ "$SCHED_LOCK_HELD" = 1 ] && [ ${#SCHED_LOCKED[@]} -eq 0 ] || return 0
    build_lock_release "$SCHED_LOCK_FD"; SCHED_LOCK_HELD=0
}

sched_state() {  # this job's line for the other jobs' DEADLOCK check
    echo "$$ $SCHED_STALL_SINCE ${#QUEUE[@]}" > "$SCHED_HOME/state/$SCHED_TAG"
}

sched_deadlock_check() {  # (header: DEADLOCK) from the minute report only
    local after=${SCHED_DEADLOCK_S:-600} now f p since peer='' psince=0 what line name
    [ "$SCHED_STALL_SINCE" != 0 ] || return 0
    now=$(date +%s)
    [ $(( now - SCHED_STALL_SINCE )) -ge "$after" ] || return 0
    for f in "$SCHED_HOME"/state/*; do
        [ -f "$f" ] && [ "${f##*/}" != "$SCHED_TAG" ] || continue
        read -r p since _ < "$f" 2> /dev/null || continue
        if ! [[ "$p" =~ ^[0-9]+$ ]] || ! kill -0 "$p" 2> /dev/null; then rm -f "$f"; continue; fi
        [[ "$since" =~ ^[0-9]+$ ]] && [ "$since" -gt 0 ] && [ $(( now - since )) -ge "$after" ] || continue
        peer=${f##*/}; psince=$since; break
    done
    [ -n "$peer" ] || return 0
    # a stalled scheduler job never holds the build lock (it holds it only while a unit of its own runs), so a lock held
    # now is a third process's (tools/ops/compile_round_job.sh's build): both wait on it, bounded by BUILD_LOCK_WAIT
    sched_lock_free || return 0
    what="DEADLOCK: job $SCHED_TAG (no running unit, nothing started for $(( now - SCHED_STALL_SINCE )) s, ${#QUEUE[@]} queued) and job $peer (the same for $(( now - psince )) s) wait on each other; build lock $(build_lock_holders); $(sched_holders)"
    # the job whose stall began later (a tie: the later tag) ends its waiting units, so the other can move
    if [ "$SCHED_STALL_SINCE" -gt "$psince" ] || { [ "$SCHED_STALL_SINCE" -eq "$psince" ] && [[ "$SCHED_TAG" > "$peer" ]]; }; then
        say "$what; this job ends its ${#QUEUE[@]} waiting unit(s) with rc $SCHED_DEADLOCK_RC"
        for line in ${QUEUE[@]+"${QUEUE[@]}"}; do
            IFS=$'\t' read -r name _ <<< "$line"
            echo "$what" > "$RES/notrun/$name"; echo "$SCHED_DEADLOCK_RC" > "$RES/rc/$name"
        done
        QUEUE=(); SCHED_DEADLOCK=1
        [ -z "$SCHED_MY_RESERVE" ] || { rm -f "$SCHED_MY_RESERVE"; SCHED_MY_RESERVE=''; }
    elif [ "$SCHED_DEADLOCK_SAID" != "$peer" ]; then
        SCHED_DEADLOCK_SAID=$peer
        say "$what; job $peer began waiting later and ends its waiting units; this job keeps waiting"
    fi
}

sched_loop() {
    local name class est needs line rc now used held ok why rest started_any min_need lockwait last_report busy mine note
    local tick=${SCHED_TICK:-2} every=${SCHED_REPORT_S:-60} reserve_after=${SCHED_RESERVE_S:-300}
    local lock_wait=${BUILD_LOCK_WAIT:-21600}
    BUILD_LOCK=${SCHED_BUILD_LOCK:-$SCHED_HOME/build.lock}; BUILD_LOCK_WHO=${BUILD_LOCK_WHO:-"box job $SCHED_TAG"}
    mkdir -p "$SCHED_HOME/ledger" "$SCHED_HOME/reserve" "$SCHED_HOME/state" "$RES/rc" "$RES/notrun"
    last_report=$(date +%s); used=0; held=0; min_need=0; started_any=0; lockwait=0
    SCHED_STALL_SINCE=0; SCHED_DEADLOCK=0; sched_state
    while [ ${#QUEUE[@]} -gt 0 ] || [ ${#SCHED_PID[@]} -gt 0 ]; do
        # reap
        for name in "${!SCHED_PID[@]}"; do
            if [ -f "$RES/rc/$name" ] || ! kill -0 "${SCHED_PID[$name]}" 2> /dev/null; then
                wait "${SCHED_PID[$name]}" 2> /dev/null
                rm -f "$SCHED_HOME/ledger/$SCHED_TAG-$name"
                rc=$(cat "$RES/rc/$name" 2> /dev/null || echo none)
                unset "SCHED_PID[$name]"
                if [ -n "${SCHED_LOCKED[$name]:-}" ]; then unset "SCHED_LOCKED[$name]"; sched_lock_drop; fi
                say "done $name rc=$rc"
                if declare -F sched_on_done > /dev/null; then sched_on_done "$name" "$rc"; fi
            fi
        done
        if declare -F sched_on_tick > /dev/null; then sched_on_tick; fi
        # admit every queued unit that fits now (a smaller unit may pass a larger one, within the reservations); a lock
        # unit only with the build lock taken in the same decision (header: THE BUILD LOCK)
        rest=(); started_any=0; min_need=0; lockwait=0; now=$(date +%s)
        exec 8> "$SCHED_HOME/ledger.lock"; flock 8
        used=$(sched_ledger_sum)
        for line in ${QUEUE[@]+"${QUEUE[@]}"}; do
            needs=''
            IFS=$'\t' read -r name class est needs <<< "$line"
            [ -n "${SCHED_SINCE[$name]:-}" ] || SCHED_SINCE[$name]=$now
            if [ "$est" -gt "$TOTAL_KB" ]; then
                echo "cannot fit: needs $(sched_gib "$est") GiB of $(sched_gib "$TOTAL_KB") (the whole allocation; estimate from $class)" > "$RES/notrun/$name"
                say "NOT RUN $name: $(cat "$RES/notrun/$name")"
                continue
            fi
            mine="$SCHED_HOME/reserve/$SCHED_TAG-$name"
            held=$(sched_held_ahead "$mine")
            ok=0; why=memory
            if [ "$est" -le "$BUDGET_KB" ]; then [ $(( used + held + est )) -le "$BUDGET_KB" ] && ok=1
            else [ "$used" -eq 0 ] && [ "$held" -eq 0 ] && ok=1; fi
            if [ "$ok" = 1 ] && [ "$needs" = lock ] && ! sched_lock_get; then ok=0; why=lock; fi
            if [ "$ok" = 1 ]; then
                UNIT_PID=''
                # the unit's own memory gate keeps its entry (header: UNIT MEMORY THAT GROWS)
                export SCHED_LEDGER_ENTRY="$SCHED_HOME/ledger/$SCHED_TAG-$name" SCHED_BUDGET_KB="$BUDGET_KB"
                run_unit "$name" || UNIT_PID=''
                export -n SCHED_LEDGER_ENTRY SCHED_BUDGET_KB
                rm -f "$mine"; [ "$SCHED_MY_RESERVE" != "$mine" ] || SCHED_MY_RESERVE=''
                if [ -z "$UNIT_PID" ]; then
                    echo "could not start (see the job log)" > "$RES/notrun/$name"; say "NOT RUN $name: could not start"
                    sched_lock_drop
                    continue
                fi
                echo "$UNIT_PID $est" > "$SCHED_HOME/ledger/$SCHED_TAG-$name"
                SCHED_PID[$name]=$UNIT_PID; started_any=1
                [ "$needs" = lock ] && { SCHED_LOCKED[$name]=1; unset "SCHED_LOCKWAIT[$name]"; }
                used=$(( used + est ))
                say "start $name (estimate $(sched_gib "$est") GiB$([ "$needs" = lock ] && echo ', with the build lock'), waited $(( now - ${SCHED_SINCE[$name]} )) s; reserved now $(sched_gib "$used") of $(sched_gib "$BUDGET_KB") GiB)"
                continue
            fi
            if [ "$needs" = lock ] && { [ "$why" = lock ] || ! sched_lock_free; }; then
                # waiting for the build lock: no reservation is held meanwhile (one held is dropped)
                if [ "$SCHED_MY_RESERVE" = "$mine" ]; then
                    rm -f "$mine"; SCHED_MY_RESERVE=''
                    say "drop the reservation of $name: another job holds the build lock ($(build_lock_holders))"
                fi
                [ -n "${SCHED_LOCKWAIT[$name]:-}" ] || SCHED_LOCKWAIT[$name]=$now
                if [ $(( now - ${SCHED_LOCKWAIT[$name]} )) -ge "$lock_wait" ]; then
                    echo "no build lock after $(( now - ${SCHED_LOCKWAIT[$name]} )) s (BUILD_LOCK_WAIT=$lock_wait): $(build_lock_holders)" > "$RES/notrun/$name"
                    echo 75 > "$RES/rc/$name"
                    say "NOT RUN $name (rc 75): $(cat "$RES/notrun/$name")"
                else
                    rest+=("$line"); lockwait=$(( lockwait + 1 ))
                fi
                continue
            fi
            rest+=("$line")
            [ "$min_need" -ne 0 ] && [ "$min_need" -le "$est" ] || min_need=$est
            # this job's oldest waiting unit reserves after SCHED_RESERVE_S (a unit above the budget at once)
            if [ -z "$SCHED_MY_RESERVE" ] && { [ $(( now - ${SCHED_SINCE[$name]} )) -ge "$reserve_after" ] || [ "$est" -gt "$BUDGET_KB" ]; }; then
                echo "$$ $est $now" > "$mine"; SCHED_MY_RESERVE=$mine
                say "reserve $(sched_gib "$est") GiB for $name (waiting $(( now - ${SCHED_SINCE[$name]} )) s on memory; later units on the box wait behind it)"
            fi
        done
        flock -u 8; exec 8>&-
        QUEUE=(${rest[@]+"${rest[@]}"})
        # stalled: units queued and none running (header: DEADLOCK)
        if [ ${#SCHED_PID[@]} -eq 0 ] && [ ${#QUEUE[@]} -gt 0 ]; then
            [ "$SCHED_STALL_SINCE" != 0 ] || { SCHED_STALL_SINCE=$now; sched_state; }
        elif [ "$SCHED_STALL_SINCE" != 0 ]; then
            SCHED_STALL_SINCE=0; sched_state
        fi
        now=$(date +%s)
        if [ $(( now - last_report )) -ge "$every" ]; then
            last_report=$now
            sched_state
            busy=$(tail -n 1 "$BUSY_FILE" 2> /dev/null); [ -n "$busy" ] || busy='?'
            say "BUSY $busy of $CORES cores; running ${#SCHED_PID[@]} ($(sched_running_names)); queued ${#QUEUE[@]}; reserved $(sched_gib "$used") of $(sched_gib "$BUDGET_KB") GiB on the box"
            if [[ "$busy" =~ ^[0-9.]+$ ]] && awk -v b="$busy" -v c="$CORES" 'BEGIN {exit !(b < 0.8 * c)}'; then
                if [ ${#QUEUE[@]} -gt 0 ] && [ "$started_any" = 0 ]; then
                    [ "$lockwait" = 0 ] || say "BELOW 80%: waiting on the build lock: $lockwait unit(s), no memory reserved for them; $(build_lock_holders)"
                    [ "$lockwait" -ge ${#QUEUE[@]} ] || say "BELOW 80%: waiting on memory: $(( ${#QUEUE[@]} - lockwait )) unit(s) queued, the smallest needs $(sched_gib "$min_need") GiB; $(sched_gib "$used") GiB reserved by running units on the box, $(sched_gib "$(sched_held_ahead '')") GiB held for waiting units, budget $(sched_gib "$BUDGET_KB") GiB"
                elif [ ${#QUEUE[@]} -eq 0 ]; then
                    note=''; declare -F sched_pending_note > /dev/null && note=$(sched_pending_note)
                    say "BELOW 80%: nothing left to start in this job${note:+ ($note)}; its ${#SCHED_PID[@]} running unit(s) use fewer cores than the box"
                else
                    say "BELOW 80%: units were just admitted; ${#QUEUE[@]} still queued"
                fi
            fi
            sched_deadlock_check
        fi
        sleep "$tick"
    done
    [ -z "$SCHED_MY_RESERVE" ] || rm -f "$SCHED_MY_RESERVE"
    SCHED_MY_RESERVE=''
    SCHED_LOCKED=(); sched_lock_drop
    rm -f "$SCHED_HOME/state/$SCHED_TAG"
}
