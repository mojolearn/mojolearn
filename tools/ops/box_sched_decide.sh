# shellcheck shell=sh
# tools/ops/box_sched_decide.sh -- sourced, never run. THE ADMISSION OF ONE WAITING UNIT of the rented box's scheduler
# (tools/ops/box_mem_sched.sh, which sources this file; its header holds THE CORES OF A UNIT, THE FREE CORES and
# BACKFILL, the rules these functions decide). Split out by audit w670a (2026-12-23) so the decision runs under any
# POSIX shell: the scheduler itself is bash 4 (associative arrays) and flock, which the laptop (macOS: bash 3.2, no
# flock) lacks, so its tests of the decision were skipped exactly where the orchestrator runs the tool tests. Here is
# arithmetic and `case` only: no fork, no array, no bash extension (tools/tests/test_box_backfill.py runs it with
# /bin/sh). SERIAL BY NATURE: one decision is a few integer comparisons.
#
# sched_decide. In:
#   SCHED_D_KIND fixed|each  SCHED_D_N (its count)  SCHED_D_EST (kB; one job's for `each`)  SCHED_D_RESERVED (kB of the
#   running units on the box)  SCHED_D_HELD, SCHED_D_HMIN (kB held ahead of it, the smallest hold)  SCHED_D_BUDGET
#   SCHED_D_CORES  SCHED_D_CORES_USED (THE FREE CORES: the box's compile cores held + the cores dealt to running units)
#   SCHED_D_SECS (its longest recorded seconds or '')  SCHED_D_TFREE (sched_earliest_end, or '')
# Out: SCHED_D_OK (1: start now)  SCHED_D_JOBS_N (the cores it is dealt)  SCHED_D_RES (kB its ledger entry reserves)
#   SCHED_D_HOW fit|alone|backfill  SCHED_D_WAIT memory|cores (when it waits)  SCHED_D_CODE (which condition decided)
#   SCHED_D_WANT (the cores it needs, posted for the box's compile cores when it waits for cores)
sched_decide() {
    sd_free=$(( SCHED_D_CORES - SCHED_D_CORES_USED )); sd_n=$SCHED_D_N
    [ "$sd_free" -ge 0 ] || sd_free=0
    SCHED_D_OK=0; SCHED_D_HOW=''; SCHED_D_WAIT=''; SCHED_D_CODE=''; SCHED_D_WANT=0
    if [ "$SCHED_D_KIND" = each ]; then
        # up to N cores AND N times one job's memory: the free cores, then the jobs whose memory fits beside the
        # running reservations and the holds ahead
        [ "$sd_n" -le "$sd_free" ] || sd_n=$sd_free
        sd_room=$(( SCHED_D_BUDGET - SCHED_D_RESERVED - SCHED_D_HELD )); sd_m=0
        if [ "$SCHED_D_EST" -le 0 ]; then sd_m=$sd_n; elif [ "$sd_room" -gt 0 ]; then sd_m=$(( sd_room / SCHED_D_EST )); fi
        [ "$sd_n" -le "$sd_m" ] || sd_n=$sd_m
        SCHED_D_RES=$(( sd_n * SCHED_D_EST ))
    else
        SCHED_D_RES=$SCHED_D_EST
    fi
    SCHED_D_JOBS_N=$sd_n
    # the cores: a fixed unit larger than the free cores runs when no core is held or dealt. An `each` unit is dealt
    # its jobs once, at its start (NC_LINK_JOBS, the tool test workers), so it waits until a quarter of N is free (at
    # least 1; 1 when nothing is held or dealt): started on the one core a compile just left it would run its whole
    # life on one. What it waits for is posted (SCHED_D_WANT), and the box's compile cores leave that many free for it
    # (tools/ops/compile_sched.py ONE TOTAL), so the quarter gathers as compiles end
    if [ "$SCHED_D_KIND" = fixed ]; then
        if [ "$sd_n" -gt 0 ] && [ "$SCHED_D_CORES_USED" -gt 0 ] && [ $(( SCHED_D_CORES_USED + sd_n )) -gt "$SCHED_D_CORES" ]; then
            SCHED_D_WAIT=cores; SCHED_D_CODE=cores; SCHED_D_WANT=$sd_n; return 0
        fi
    else
        sd_least=$(( (SCHED_D_N + 3) / 4 )); [ "$sd_least" -ge 1 ] || sd_least=1
        [ "$SCHED_D_CORES_USED" -gt 0 ] || sd_least=1
        if [ "$sd_free" -lt "$sd_least" ]; then SCHED_D_WAIT=cores; SCHED_D_CODE=cores; SCHED_D_WANT=$sd_least; return 0; fi
        if [ "$sd_n" -lt 1 ]; then SCHED_D_WAIT=memory; SCHED_D_CODE=onejob; return 0; fi   # no job's memory fits
    fi
    # the memory (beside the running reservations and the holds ahead; above the budget: alone)
    if [ "$SCHED_D_RES" -gt "$SCHED_D_BUDGET" ]; then
        if [ "$SCHED_D_RESERVED" -eq 0 ] && [ "$SCHED_D_HELD" -eq 0 ]; then SCHED_D_OK=1; SCHED_D_HOW=alone; return 0; fi
        SCHED_D_WAIT=memory; SCHED_D_CODE=alone; return 0
    fi
    if [ $(( SCHED_D_RESERVED + SCHED_D_HELD + SCHED_D_RES )) -le "$SCHED_D_BUDGET" ]; then
        SCHED_D_OK=1; SCHED_D_HOW=fit; return 0
    fi
    SCHED_D_WAIT=memory
    # BACKFILL (box_mem_sched.sh header): 1. free of running reservations, 2. no held unit can start now, 3. it ends
    # before the earliest running unit
    if [ $(( SCHED_D_RESERVED + SCHED_D_RES )) -gt "$SCHED_D_BUDGET" ]; then SCHED_D_CODE=short
    elif [ "$SCHED_D_KIND" = each ]; then SCHED_D_CODE=each
    elif [ $(( SCHED_D_RESERVED + SCHED_D_HMIN )) -le "$SCHED_D_BUDGET" ]; then SCHED_D_CODE=heldfits
    elif [ -z "$SCHED_D_SECS" ]; then SCHED_D_CODE=nosecs
    elif [ -z "$SCHED_D_TFREE" ]; then SCHED_D_CODE=noend
    elif [ "$SCHED_D_SECS" -gt "$SCHED_D_TFREE" ]; then SCHED_D_CODE=late
    else SCHED_D_OK=1; SCHED_D_HOW=backfill; SCHED_D_WAIT=''; SCHED_D_CODE=backfill
    fi
}

sched_g() {  # <kB>: SCHED_G, GiB with one decimal (arithmetic only: the reasons are built without a fork)
    sd_t=$(( ($1 * 10 + 524288) / 1048576 ))
    SCHED_G="$(( sd_t / 10 )).$(( sd_t % 10 ))"
}

sched_why_text() {  # <held units>: SCHED_WHY_TEXT, the reason of the last sched_decide in words (its own numbers);
    # SCHED_SLOT_COMPILES: the box's compile cores held (box_mem_sched.sh sched_cores_scan)
    sched_g "$SCHED_D_RESERVED"; sd_r=$SCHED_G; sched_g "$SCHED_D_HELD"; sd_h=$SCHED_G; sched_g "$SCHED_D_BUDGET"; sd_b=$SCHED_G
    sched_g "$SCHED_D_RES"; sd_e=$SCHED_G; sched_g "$SCHED_D_HMIN"; sd_hm=$SCHED_G
    sd_who=''; [ -z "$1" ] || sd_who=" ($1)"
    sd_mem="needs $sd_e GiB: $sd_r GiB reserved by running units + $sd_h GiB held for waiting units$sd_who + $sd_e > budget $sd_b GiB"
    case "$SCHED_D_CODE" in
        cores) SCHED_WHY_TEXT="cores: $SCHED_D_CORES_USED of $SCHED_D_CORES cores held or dealt (${SCHED_SLOT_COMPILES:-0} compiles holding the box's compile cores), it needs $SCHED_D_WANT" ;;
        onejob) sched_g "$SCHED_D_EST"; SCHED_WHY_TEXT="memory: not one job of $SCHED_G GiB fits beside $sd_r GiB reserved and $sd_h GiB held$sd_who in $sd_b GiB" ;;
        alone) SCHED_WHY_TEXT="memory: needs $sd_e GiB, above the budget $sd_b GiB: it runs alone, when nothing is reserved ($sd_r GiB) or held ($sd_h GiB)" ;;
        short) sched_g $(( SCHED_D_BUDGET - SCHED_D_RESERVED )); SCHED_WHY_TEXT="memory: $sd_mem; only $SCHED_G GiB are free of running reservations" ;;
        each) SCHED_WHY_TEXT="memory: $sd_mem (an each= unit never backfills)" ;;
        heldfits) SCHED_WHY_TEXT="memory: $sd_mem; no backfill: a held unit ($sd_hm GiB) can start now and goes first" ;;
        nosecs) SCHED_WHY_TEXT="memory: $sd_mem; no backfill: its recorded seconds are unknown (only the memory beyond the holds)" ;;
        noend) SCHED_WHY_TEXT="memory: $sd_mem; no backfill: the running units' ends are not known (a unit with no recorded seconds, or another job's unit on the box)" ;;
        late) SCHED_WHY_TEXT="memory: $sd_mem; no backfill: it runs ${SCHED_D_SECS} s (recorded), past the earliest end of a running unit in ${SCHED_D_TFREE} s" ;;
        *) SCHED_WHY_TEXT="$SCHED_D_CODE" ;;
    esac
}
