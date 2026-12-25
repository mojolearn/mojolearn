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
# THE CORES OF A UNIT (lane w670, 2026-12-23; ONE TOTAL by audit w670a; AGENTS.md hard rules: 100 percent of rented CPU,
# every report states busy cores of total). Round 6 (main tier, one 32-vCPU box): build-cpu and the two
# fastchecks-<target> units each ran up to the box's cores of compilers beside the library's, link-cpu reserved 32
# linked compiles' memory as ONE estimate (32 x 3000 MB = 93.8 GiB, the default per compile), and the lane's first
# answer, cores dealt per unit in two tiers, still let the units of the low tier and those of the normal tier add up
# past the cores. Now there is ONE TOTAL (tools/ops/compile_sched.py ONE TOTAL OF COMPILERS AND TESTS ON THE BOX):
# every compile of a library or a check program holds one of the box's compile cores ($SCHED_SLOTS_DIR, in the order of
# work: the host library, the CPU check programs, the GPU-target libraries, the GPU-target fast check programs), and
# this scheduler deals its other units the cores no compile holds. A QUEUE line may say, in any field after the
# estimate (beside `lock`), how many of the box's cores the unit runs:
#   (none)    1 core
#   jobs=N    N cores, fixed. jobs=0: a unit whose compiles each hold one of the box's compile cores (a library build,
#             build-cpu, fastchecks-<target>): those cores are counted where they are held, never here
#   each=N    up to N cores AND N times its estimate, which is ONE job's measured peak (a linked compile, a tool test
#             file): dealt n = min(N, the free cores, the jobs whose memory fits beside the reservations and the holds
#             ahead), reserved n x estimate. It waits only until ONE job fits, so while it waits it holds one job's
#             memory, never N
# THE FREE CORES at a decision: CORES less the compiles holding one of the box's compile cores now ($SCHED_SLOTS_DIR/
# run) less the cores dealt to the live units on the box ($SCHED_HOME/jobs/<tag>-<name>, "<pid> <cores>", every job's,
# under the ledger's lock; the compile cores' waiters count these as held). A unit waiting for cores posts what it needs
# ($SCHED_SLOTS_DIR/want/<tag>, "<pid> <cores>", every turn): every compile waiter but the host library's leaves that
# many free, so a test slice is dealt the next free core before a new check-program compile takes it. A fixed unit
# larger than the free cores runs when no core is held or dealt; a unit waiting for cores holds no reservation
# (FAIRNESS is about memory). (Removed 2026-12-23, audit w670a: the `upto=N` cores dealt once for a unit's life and the
# `low` tier, with sched_jobs_live and the job's sched_unit_live: the compile cores decide those units' cores now.)
#
# BACKFILL (lane w670, 2026-12-23). Round 6, an hour into the main tier: `BUSY 9.5 of 32 cores; running 3 (fastchecks-
# gfx942 fastchecks-sm_80 build-cpu); queued 4; reserved 114.4 of 202.7 GiB` and `waiting on memory: 4 unit(s) queued,
# the smallest needs 2.0 GiB; 114.4 GiB reserved by running units on the box, 93.8 GiB held for waiting units`:
# 114.4 + 93.8 > 202.7, so four 2.0 GiB check slices waited although 88 GiB were free of running reservations, and 22
# of 32 cores were idle. A reservation (FAIRNESS) stays a hold: its unit starts as soon as its memory is free, and no
# unit takes memory a held unit could use NOW. A unit that does not fit beside the holds ahead of it starts NOW
# (`BACKFILL`) when all three hold:
#   1. it fits the memory free of RUNNING reservations (reserved + its estimate <= BUDGET_KB);
#   2. no held unit can start now (reserved + the smallest hold ahead of it > BUDGET_KB): the held memory cannot be
#      used by anybody until running units end;
#   3. its recorded seconds (sched_unit_seconds: the longest of its class's last runs on the box) end before the
#      earliest expected end of a unit of this job running now (its start + the SHORTEST of its class's last runs; a
#      unit past that counts as ending now; backfilled units are not counted). The held memory cannot be used before a
#      running unit ends, so the backfilled unit is gone by then and the held unit starts when it would have started.
# Unknown seconds (the unit's own, or any running unit's, or a live entry of another job on the box): no backfill, the
# memory beyond the holds only (the rule before). A backfilled unit that runs past its recorded seconds, or a running
# unit that ends before its shortest recorded run, can delay the held unit by that difference at most. An `each` unit
# never backfills: it already waits for one job only.
#
# WHY EACH UNIT WAITS. At the minute report below 80 percent busy, after the summary lines, one line per waiting unit
# (the first 12, then how many more): `BELOW 80%: <unit> waits: <reason>`, with the numbers of its own decision (memory:
# reserved, held and for which units, which BACKFILL condition failed; cores: held or dealt of total, the compiles
# holding the box's compile cores; the build lock: its holder). The decision and its words are
# tools/ops/box_sched_decide.sh (POSIX sh, sourced below). Every minute report also appends `<epoch> <busy> <cause> <detail>` (tab separated) to
# SCHED_BUSY_LOG (default $RES/busy_reasons.tsv); sched_busy_report reads it and the busy samples once, at the end:
# mean and minimum busy cores of total, the longest stretch below 80 percent and its cause; sched_idle_report sums the
# idle core minutes of every report by cause.
#
# The caller sets SCHED_HOME, SCHED_TAG (unique per job), RES, BUDGET_KB, TOTAL_KB, CORES, BUSY_FILE (the busy_sampler
# file of tools/ops/box_cores_lib.sh) and QUEUE (array of "name<TAB>class<TAB>estimate kB[<TAB>lock][<TAB>jobs=N |
# each=N]" in start order), and defines
#   say <text>                 a log line
#   run_unit <name>            starts the unit in the background FROM THIS SHELL with fds 7, 8 and 9 closed, sets
#                              UNIT_PID (empty when it cannot start); the unit writes $RES/rc/<name> when it is over.
#                              SCHED_UNIT_JOBS holds the cores the unit was dealt (THE CORES OF A UNIT)
#   sched_on_done <name> <rc>  optional: called once per finished unit; may queue more units with sched_front
#   sched_pending_note         optional: prints why more work is still to come (e.g. "check slices wait for the build")
#   sched_pending_cause        optional: a word when no unit is queued but compiles inside a running unit wait (e.g.
#                              compile-memory: round r41's 25 minutes at 3 busy cores with 14 check programs waiting for
#                              62 GiB each read "nothing-left"); empty: nothing is left
#   sched_on_tick              optional: called once per loop turn before admission; may queue more units with
#                              sched_front (the box checks job deals the checks whose programs are already built)
#   sched_unit_seconds <name> <class>  optional (BACKFILL): sets SCHED_SECS (the longest recorded seconds) and
#                              SCHED_SECS_MIN (the shortest), or leaves them empty; called once per unit
# Optional: SCHED_TICK (2 s), SCHED_REPORT_S (60 s), SCHED_RESERVE_S (300 s), SCHED_DEADLOCK_S (600 s), SCHED_SLOTS_DIR
# (the box's compile cores: THE FREE CORES), SCHED_BUSY_LOG.
# Results: $RES/rc/<name> (by the units; 75 or 76 by the scheduler for a unit it ended unstarted), $RES/notrun/<name>
# (the reason a unit never started), $RES/dealt/<name> (the cores it was dealt). SCHED_DEADLOCK is 1 after the loop when
# this job ended units on a deadlock.

SCHED_GIB=1048576
declare -gA SCHED_PID=() SCHED_SINCE=() SCHED_LOCKED=() SCHED_LOCKWAIT=()
# THE CORES OF A UNIT and BACKFILL (header): per running unit the cores dealt, its expected end (epoch, '' unknown),
# whether it was backfilled; per unit seen its recorded seconds (longest and shortest, '' unknown: sched_unit_seconds,
# asked once); per waiting unit why it waits (the minute report's lines, written only on a report turn)
declare -gA SCHED_JOBS=() SCHED_END=() SCHED_BACKFILL=()
declare -gA SCHED_SECS_OF=() SCHED_SECS_MIN_OF=() SCHED_WHY=()
SCHED_UNIT_JOBS=1
SCHED_USED=0; SCHED_FOREIGN=0; SCHED_HELD=0; SCHED_HMIN=0; SCHED_HWHO=''
SCHED_CORES_USED=0; SCHED_SLOT_COMPILES=0; SCHED_TFREE=''
SCHED_MY_RESERVE=''
SCHED_LOCK_FD=${SCHED_LOCK_FD:-7}
SCHED_LOCK_HELD=0
SCHED_STALL_SINCE=0
SCHED_DEADLOCK=0
SCHED_DEADLOCK_SAID=''
SCHED_DEADLOCK_RC=76
# shellcheck source=build_lock_lib.sh
. "$(dirname "${BASH_SOURCE[0]}")/build_lock_lib.sh"
# THE ADMISSION OF ONE WAITING UNIT and its words (sched_decide, sched_g, sched_why_text): POSIX sh, its own file
# shellcheck source=box_sched_decide.sh
. "$(dirname "${BASH_SOURCE[0]}")/box_sched_decide.sh"

sched_front() { QUEUE=("$@" ${QUEUE[@]+"${QUEUE[@]}"}); }
sched_gib() { awk -v k="$1" 'BEGIN {printf "%.1f", k / 1048576}'; }

sched_ledger_scan() {  # SCHED_USED: kB reserved by every running unit of every job on the box (dead entries dropped);
    # SCHED_FOREIGN: 1 when a live entry is another job's (BACKFILL: its end is not known here). No fork
    local f p kb
    SCHED_USED=0; SCHED_FOREIGN=0
    for f in "$SCHED_HOME"/ledger/*; do
        [ -f "$f" ] || continue
        read -r p kb _ < "$f" 2> /dev/null || continue
        if [[ "$p" =~ ^[0-9]+$ ]] && [[ "$kb" =~ ^[0-9]+$ ]] && kill -0 "$p" 2> /dev/null; then
            SCHED_USED=$(( SCHED_USED + kb ))
            [[ "${f##*/}" == "$SCHED_TAG-"* ]] || SCHED_FOREIGN=1
        else
            rm -f "$f"
        fi
    done
}
sched_ledger_sum() { sched_ledger_scan; echo "$SCHED_USED"; }   # kB reserved by every running unit on the box

sched_hold_scan() {  # <my reservation file or ''>: SCHED_HELD, kB held by live reservations ahead of me (all of them if I
    # hold none); SCHED_HMIN, the smallest of them; SCHED_HWHO, their names (BACKFILL 2). No fork
    local mine=$1 f p kb t mt=''
    SCHED_HELD=0; SCHED_HMIN=0; SCHED_HWHO=''
    if [ -n "$mine" ] && [ -f "$mine" ]; then read -r p kb mt < "$mine" 2> /dev/null || mt=''; fi
    for f in "$SCHED_HOME"/reserve/*; do
        [ -f "$f" ] && [ "$f" != "$mine" ] || continue
        read -r p kb t < "$f" 2> /dev/null || continue
        if ! [[ "$p" =~ ^[0-9]+$ ]] || ! kill -0 "$p" 2> /dev/null; then rm -f "$f"; continue; fi
        if [[ "$mt" =~ ^[0-9]+$ ]] && [[ "$t" =~ ^[0-9]+$ ]]; then
            # only reservations older than mine (ties by name) hold memory ahead of me
            if [ "$t" -gt "$mt" ] || { [ "$t" -eq "$mt" ] && [[ "$f" > "$mine" ]]; }; then continue; fi
        fi
        [[ "$kb" =~ ^[0-9]+$ ]] || continue
        SCHED_HELD=$(( SCHED_HELD + kb ))
        { [ "$SCHED_HMIN" -eq 0 ] || [ "$kb" -lt "$SCHED_HMIN" ]; } && SCHED_HMIN=$kb
        SCHED_HWHO="$SCHED_HWHO ${f##*/}"
    done
    SCHED_HWHO=${SCHED_HWHO# }
}
sched_held_ahead() { sched_hold_scan "$1"; echo "$SCHED_HELD"; }   # kB held ahead of <my reservation file or ''>

sched_cores_scan() {  # THE FREE CORES (header): SCHED_SLOT_COMPILES (the compiles holding one of the box's compile
    # cores: libraries and check programs), SCHED_CORES_USED (those + the cores dealt to the live units on the box).
    # Dead entries dropped (a slot entry is compile_sched.py's: only read). No fork
    local f p n
    SCHED_SLOT_COMPILES=0
    if [ -n "${SCHED_SLOTS_DIR:-}" ]; then
        for f in "$SCHED_SLOTS_DIR"/run/*; do
            [ -f "$f" ] || continue
            p=${f##*/}
            [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2> /dev/null && SCHED_SLOT_COMPILES=$(( SCHED_SLOT_COMPILES + 1 ))
        done
    fi
    SCHED_CORES_USED=$SCHED_SLOT_COMPILES
    for f in "$SCHED_HOME"/jobs/*; do
        [ -f "$f" ] || continue
        read -r p n _ < "$f" 2> /dev/null || continue
        if [[ "$p" =~ ^[0-9]+$ ]] && [[ "$n" =~ ^[0-9]+$ ]] && kill -0 "$p" 2> /dev/null; then
            SCHED_CORES_USED=$(( SCHED_CORES_USED + n ))
        else
            rm -f "$f"
        fi
    done
}

sched_want() {  # <cores>: THE FREE CORES' post: the cores this job's units waiting for cores need, read by every waiter
    # for one of the box's compile cores but the host library's (tools/ops/compile_sched.py ONE TOTAL); rewritten only
    # when it moves, removed at 0 (a file write when it moves, nothing otherwise)
    [ -n "${SCHED_SLOTS_DIR:-}" ] || return 0
    [ "$1" != "${SCHED_WANT_SAID:-0}" ] || return 0
    SCHED_WANT_SAID=$1
    if [ "$1" -gt 0 ]; then
        mkdir -p "$SCHED_SLOTS_DIR/want"; echo "$$ $1" > "$SCHED_SLOTS_DIR/want/$SCHED_TAG"
    else
        rm -f "$SCHED_SLOTS_DIR/want/$SCHED_TAG"
    fi
}

sched_earliest_end() {  # <now>: SCHED_TFREE, seconds from now to the earliest expected end of a unit of this job running
    # now that was not backfilled (0 when one is past it), or '' when that is not known (BACKFILL 3)
    local name e min=''
    SCHED_TFREE=''
    [ "$SCHED_FOREIGN" = 0 ] || return 0
    for name in "${!SCHED_PID[@]}"; do
        [ -z "${SCHED_BACKFILL[$name]:-}" ] || continue
        e=${SCHED_END[$name]:-}
        [ -n "$e" ] || return 0
        { [ -z "$min" ] || [ "$e" -lt "$min" ]; } && min=$e
    done
    [ -n "$min" ] || return 0
    if [ "$min" -gt "$1" ]; then SCHED_TFREE=$(( min - $1 )); else SCHED_TFREE=0; fi
}

sched_busy_report() {  # <busy samples file> <busy log (SCHED_BUSY_LOG)> <cores>: the job's one line (header: WHY EACH
    # UNIT WAITS): busy cores of total, mean and minimum; the longest stretch of minute reports below 80 percent, with
    # the cause most of its reports gave. Read once, at the end
    local samples run best b0 b1 low cause detail floor
    samples=$(awk -v c="$3" '$1 ~ /^[0-9.]+$/ {s += $1; if (n == 0 || $1 < m) m = $1; n++}
        END {if (n) printf "mean %.1f, min %.1f of %d (%d samples)", s / n, m, c, n}' "$1" 2> /dev/null)
    floor=$(awk -v c="$3" 'BEGIN {printf "%.1f", 0.8 * c}')
    # (each report stands for the SCHED_REPORT_S seconds after it; awk prints the stretch's numbers, the shell its clock)
    run=$(awk -F'\t' -v c="$3" -v step="${SCHED_REPORT_S:-60}" '
        function close_run(   x, k) {
            if (n > 0 && t1 - t0 + step > best) {
                best = t1 - t0 + step; b0 = t0; b1 = t1 + step; bmin = mn; k = 0
                for (x in cnt) if (cnt[x] > k) { k = cnt[x]; bcause = x }
                bdetail = det[bcause] }
            n = 0; split("", cnt); split("", det) }
        $1 ~ /^[0-9]+$/ {
            if ($2 ~ /^[0-9.]+$/ && $2 < 0.8 * c) {
                if (n == 0) { t0 = $1; mn = $2 }
                t1 = $1; n++; if ($2 < mn) mn = $2
                cnt[$3]++; det[$3] = $4
            } else close_run() }
        END { close_run(); if (best > 0) printf "%d\t%d\t%d\t%s\t%s\t%s\n", best, b0, b1, bmin, bcause, bdetail }' "$2" 2> /dev/null)
    if [ -z "$run" ]; then
        echo "busy cores ${samples:-not sampled}; no stretch below 80% ($floor of $3) in the minute reports"
        return 0
    fi
    IFS=$'\t' read -r best b0 b1 low cause detail <<< "$run"
    echo "busy cores ${samples:-not sampled}; longest stretch below 80% ($floor of $3): $(( best / 60 )) min," \
         "$(date -u -d "@$b0" +%H:%M 2> /dev/null || echo "$b0") to $(date -u -d "@$b1" +%H:%M 2> /dev/null || echo "$b1") UTC," \
         "lowest $low, cause: $cause${detail:+ ($detail)}"
}

sched_idle_report() {  # <busy log (SCHED_BUSY_LOG)> <cores> <seconds before the first unit>: THE IDLE CORE MINUTES BY CAUSE
    # (lane w873): of the job's core minutes, those that stood idle, summed by the cause each minute report gave (header:
    # WHY EACH UNIT WAITS), the most first; the reports at 80 percent and above are one line, and the time before the
    # first unit (the keys, the plans: no report yet) counts whole, an upper bound. Read once, at the end
    awk -F'\t' -v c="$2" -v step="${SCHED_REPORT_S:-60}" -v before="$3" '
        function add(why, m) { if (m > 0) { sum[why] += m; idle += m } }
        $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9.]+$/ {
            total += c * step / 60
            add($2 < 0.8 * c ? $3 : "at 80% busy or more", (c - $2) * step / 60) }
        END {
            total += c * before / 60; add("before the first unit (at most)", c * before / 60)
            printf "idle core minutes by cause: %d of %d", idle + 0.5, total + 0.5
            for (;;) {
                best = 0
                for (w in sum) if (sum[w] > best) { best = sum[w]; why = w }
                if (best <= 0) break
                printf "%s %s %d", (n++ ? "," : ":"), why, best + 0.5
                delete sum[why]
            }
            printf "\n" }' "$1" 2> /dev/null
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
    local kind count extra f reporting corewait memwait cause detail shown n want
    local -a fields
    local tick=${SCHED_TICK:-2} every=${SCHED_REPORT_S:-60} reserve_after=${SCHED_RESERVE_S:-300}
    local lock_wait=${BUILD_LOCK_WAIT:-21600}
    local busy_log=${SCHED_BUSY_LOG:-$RES/busy_reasons.tsv}
    BUILD_LOCK=${SCHED_BUILD_LOCK:-$SCHED_HOME/build.lock}; BUILD_LOCK_WHO=${BUILD_LOCK_WHO:-"box job $SCHED_TAG"}
    mkdir -p "$SCHED_HOME/ledger" "$SCHED_HOME/reserve" "$SCHED_HOME/state" "$SCHED_HOME/jobs" "$RES/rc" "$RES/notrun" \
        "$RES/dealt"
    last_report=$(date +%s); used=0; held=0; min_need=0; started_any=0; lockwait=0; corewait=0; memwait=0
    SCHED_STALL_SINCE=0; SCHED_DEADLOCK=0; sched_state
    while [ ${#QUEUE[@]} -gt 0 ] || [ ${#SCHED_PID[@]} -gt 0 ]; do
        # reap
        for name in "${!SCHED_PID[@]}"; do
            if [ -f "$RES/rc/$name" ] || ! kill -0 "${SCHED_PID[$name]}" 2> /dev/null; then
                wait "${SCHED_PID[$name]}" 2> /dev/null
                rm -f "$SCHED_HOME/ledger/$SCHED_TAG-$name" "$SCHED_HOME/jobs/$SCHED_TAG-$name"
                unset "SCHED_JOBS[$name]" "SCHED_END[$name]" "SCHED_BACKFILL[$name]"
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
        rest=(); started_any=0; min_need=0; lockwait=0; corewait=0; memwait=0; want=0; now=$(date +%s)
        reporting=0; [ $(( now - last_report )) -lt "$every" ] || { reporting=1; SCHED_WHY=(); }
        exec 8> "$SCHED_HOME/ledger.lock"; flock 8
        sched_ledger_scan; used=$SCHED_USED
        # THE CORES OF A UNIT and BACKFILL 3 (header): the cores held and dealt on the box, and when a running unit ends
        sched_cores_scan; sched_earliest_end "$now"
        for line in ${QUEUE[@]+"${QUEUE[@]}"}; do
            # name, class, estimate, then `lock` and the cores (jobs= each=) in any order (header)
            IFS=$'\t' read -r -a fields <<< "$line"
            name=${fields[0]}; class=${fields[1]:-}; est=${fields[2]:-0}
            needs=''; kind=fixed; count=1
            for extra in "${fields[@]:3}"; do
                case "$extra" in
                    lock) needs=lock ;;
                    jobs=*) kind=fixed; count=${extra#jobs=} ;;
                    each=*) kind=each; count=${extra#each=} ;;
                esac
            done
            [[ "$count" =~ ^[0-9]+$ ]] || count=1
            [ "$kind" = fixed ] || [ "$count" -ge 1 ] || count=1
            if [ -z "${SCHED_SINCE[$name]:-}" ]; then
                SCHED_SINCE[$name]=$now
                # BACKFILL 3: the unit's recorded seconds, asked once
                SCHED_SECS=''; SCHED_SECS_MIN=''
                if declare -F sched_unit_seconds > /dev/null; then sched_unit_seconds "$name" "$class"; fi
                [[ "$SCHED_SECS" =~ ^[0-9]+$ ]] || SCHED_SECS=''
                [[ "$SCHED_SECS_MIN" =~ ^[0-9]+$ ]] || SCHED_SECS_MIN=$SCHED_SECS
                SCHED_SECS_OF[$name]=$SCHED_SECS; SCHED_SECS_MIN_OF[$name]=$SCHED_SECS_MIN
            fi
            if [ "$est" -gt "$TOTAL_KB" ]; then
                echo "cannot fit: needs $(sched_gib "$est") GiB of $(sched_gib "$TOTAL_KB") (the whole allocation; estimate from $class)" > "$RES/notrun/$name"
                say "NOT RUN $name: $(cat "$RES/notrun/$name")"
                continue
            fi
            mine="$SCHED_HOME/reserve/$SCHED_TAG-$name"
            sched_hold_scan "$mine"; held=$SCHED_HELD
            SCHED_D_KIND=$kind; SCHED_D_N=$count; SCHED_D_EST=$est; SCHED_D_RESERVED=$used; SCHED_D_HELD=$held
            SCHED_D_HMIN=$SCHED_HMIN; SCHED_D_BUDGET=$BUDGET_KB; SCHED_D_CORES=$CORES; SCHED_D_CORES_USED=$SCHED_CORES_USED
            SCHED_D_SECS=${SCHED_SECS_OF[$name]}; SCHED_D_TFREE=$SCHED_TFREE
            sched_decide
            ok=$SCHED_D_OK; why=${SCHED_D_WAIT:-memory}
            if [ "$ok" = 1 ] && [ "$needs" = lock ] && ! sched_lock_get; then ok=0; why=lock; fi
            if [ "$ok" = 1 ]; then
                UNIT_PID=''
                n=$SCHED_D_JOBS_N; est=$SCHED_D_RES; SCHED_UNIT_JOBS=$n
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
                # THE CORES OF A UNIT: its cores on the box; BACKFILL 3: its expected end (its shortest recorded run)
                SCHED_JOBS[$name]=$n; echo "$n" > "$RES/dealt/$name"
                if [ "$n" -gt 0 ]; then
                    echo "$UNIT_PID $n" > "$SCHED_HOME/jobs/$SCHED_TAG-$name"
                    SCHED_CORES_USED=$(( SCHED_CORES_USED + n ))
                fi
                SCHED_END[$name]=''
                [ -z "${SCHED_SECS_MIN_OF[$name]}" ] || SCHED_END[$name]=$(( now + ${SCHED_SECS_MIN_OF[$name]} ))
                note=''
                if [ "$SCHED_D_HOW" = backfill ]; then
                    SCHED_BACKFILL[$name]=1
                    sched_g "$held"
                    note="; BACKFILL: it runs ${SCHED_D_SECS} s (recorded) and the earliest running unit ends in ${SCHED_TFREE} s, before which the $SCHED_G GiB held (${SCHED_HWHO:-?}) cannot be used"
                else
                    sched_earliest_end "$now"   # (a unit started this turn is a running unit for the units after it)
                fi
                say "start $name (estimate $(sched_gib "$est") GiB$([ "$needs" = lock ] && echo ', with the build lock'), waited $(( now - ${SCHED_SINCE[$name]} )) s; reserved now $(sched_gib "$used") of $(sched_gib "$BUDGET_KB") GiB; $n core(s) dealt ($kind $count); cores held or dealt on the box now: $SCHED_CORES_USED of $CORES ($SCHED_SLOT_COMPILES compiles holding the box's compile cores)$note)"
                continue
            fi
            # why it waits, in words, on a report turn only (WHY EACH UNIT WAITS)
            if [ "$reporting" = 1 ]; then
                if [ "$why" = lock ]; then SCHED_WHY[$name]="the build lock: $(build_lock_holders)"
                else sched_why_text "$SCHED_HWHO"; SCHED_WHY[$name]=$SCHED_WHY_TEXT; fi
            fi
            if [ "$why" = cores ]; then
                # waiting for cores: no reservation is held meanwhile (FAIRNESS is about memory); its need is posted
                # for the box's compile cores (sched_want, after the turn)
                rest+=("$line"); corewait=$(( corewait + 1 )); want=$(( want + SCHED_D_WANT ))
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
            rest+=("$line"); memwait=$(( memwait + 1 ))
            # (an each= unit's need is one job: est is one job's estimate)
            [ "$min_need" -ne 0 ] && [ "$min_need" -le "$est" ] || min_need=$est
            # this job's oldest waiting unit reserves after SCHED_RESERVE_S (a unit above the budget at once)
            if [ -z "$SCHED_MY_RESERVE" ] && { [ $(( now - ${SCHED_SINCE[$name]} )) -ge "$reserve_after" ] || [ "$est" -gt "$BUDGET_KB" ]; }; then
                echo "$$ $est $now" > "$mine"; SCHED_MY_RESERVE=$mine
                say "reserve $(sched_gib "$est") GiB for $name (waiting $(( now - ${SCHED_SINCE[$name]} )) s on memory; later units on the box wait behind it)"
            fi
        done
        flock -u 8; exec 8>&-
        sched_want "$want"   # THE FREE CORES: what this job's units waiting for cores need, for the compile cores
        QUEUE=(${rest[@]+"${rest[@]}"})
        # stalled: units queued and none running (header: DEADLOCK)
        if [ ${#SCHED_PID[@]} -eq 0 ] && [ ${#QUEUE[@]} -gt 0 ]; then
            [ "$SCHED_STALL_SINCE" != 0 ] || { SCHED_STALL_SINCE=$now; sched_state; }
        elif [ "$SCHED_STALL_SINCE" != 0 ]; then
            SCHED_STALL_SINCE=0; sched_state
        fi
        if [ "$reporting" = 1 ]; then
            last_report=$(date +%s)
            sched_state
            busy=$(tail -n 1 "$BUSY_FILE" 2> /dev/null); [ -n "$busy" ] || busy='?'
            say "BUSY $busy of $CORES cores; running ${#SCHED_PID[@]} ($(sched_running_names)); queued ${#QUEUE[@]}; reserved $(sched_gib "$used") of $(sched_gib "$BUDGET_KB") GiB on the box; $SCHED_CORES_USED cores held or dealt ($SCHED_SLOT_COMPILES compiles holding the box's compile cores)"
            cause='-'; detail=''
            if [[ "$busy" =~ ^[0-9.]+$ ]] && awk -v b="$busy" -v c="$CORES" 'BEGIN {exit !(b < 0.8 * c)}'; then
                if [ ${#QUEUE[@]} -gt 0 ] && [ "$started_any" = 0 ]; then
                    [ "$lockwait" = 0 ] || { cause=lock; say "BELOW 80%: waiting on the build lock: $lockwait unit(s), no memory reserved for them; $(build_lock_holders)"; }
                    [ "$corewait" = 0 ] || { cause=cores; say "BELOW 80%: waiting for cores: $corewait unit(s), no memory reserved for them; $SCHED_CORES_USED of $CORES cores held or dealt on the box ($SCHED_SLOT_COMPILES compiles holding the box's compile cores; $want posted for these units)"; }
                    [ "$memwait" = 0 ] || { cause=memory; say "BELOW 80%: waiting on memory: $memwait unit(s) queued, the smallest needs $(sched_gib "$min_need") GiB; $(sched_gib "$used") GiB reserved by running units on the box, $(sched_gib "$(sched_held_ahead '')") GiB held for waiting units, budget $(sched_gib "$BUDGET_KB") GiB"; }
                    # WHY EACH UNIT WAITS (header): each waiting unit's own decision, the first 12
                    shown=0
                    for line in "${QUEUE[@]}"; do
                        name=${line%%	*}
                        if [ "$shown" -ge 12 ]; then say "BELOW 80%: ... and $(( ${#QUEUE[@]} - shown )) more waiting unit(s)"; break; fi
                        say "BELOW 80%: $name waits: ${SCHED_WHY[$name]:-?}"
                        [ "$shown" != 0 ] || detail="$name: ${SCHED_WHY[$name]:-?}"
                        shown=$(( shown + 1 ))
                    done
                elif [ ${#QUEUE[@]} -eq 0 ]; then
                    note=''; declare -F sched_pending_note > /dev/null && note=$(sched_pending_note)
                    cause=nothing-left; detail=$note
                    # (a running unit's own compiles that wait are work left: the job names their cause)
                    if declare -F sched_pending_cause > /dev/null; then cause=$(sched_pending_cause); cause=${cause:-nothing-left}; fi
                    if [ "$cause" = nothing-left ]; then say "BELOW 80%: nothing left to start in this job${note:+ ($note)}; its ${#SCHED_PID[@]} running unit(s) use fewer cores than the box"
                    else say "BELOW 80%: $cause: no unit is queued, and compiles inside the running units wait${note:+ ($note)}"; fi
                else
                    cause=admitted
                    say "BELOW 80%: units were just admitted; ${#QUEUE[@]} still queued"
                fi
            fi
            # the minute's record for the job's summary (sched_busy_report); one line, no tab inside a field
            detail=${detail//	/ }; detail=${detail//$'\n'/ }
            printf '%s\t%s\t%s\t%s\n' "$last_report" "$busy" "$cause" "${detail:0:240}" >> "$busy_log"
            sched_deadlock_check
        fi
        sleep "$tick"
    done
    [ -z "$SCHED_MY_RESERVE" ] || rm -f "$SCHED_MY_RESERVE"
    SCHED_MY_RESERVE=''
    sched_want 0
    SCHED_LOCKED=(); sched_lock_drop
    rm -f "$SCHED_HOME/state/$SCHED_TAG"
}
