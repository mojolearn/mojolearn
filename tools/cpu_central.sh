#!/bin/bash
# tools/cpu_central.sh -- THE CPU CHECK BOX (lane fx-cpu-box-checks, 2026-11-19). Andrew: "why are we waiting on
# things? we use runpod?": with six lanes checking at once a native-checks run waited 40 minutes for free GitHub
# runners. One rented RunPod CPU pod (no GPU, key cpc1) runs the same checks for any pushed commit in minutes, every
# group at once across its cores (tools/ops/cpu_box_checks_job.sh).
#
#   tools/cpu_central.sh up [minutes]          ORCHESTRATOR ONLY (MOJOLEARN_ORCHESTRATOR=1). RENTS one CPU pod: the
#                                              instance with the most vCPUs for the price from RunPod's CPU catalog (at
#                                              least CPC_MIN_VCPU=32 vCPU and CPC_MIN_RAM_PER_VCPU=8 GB a vCPU; model and
#                                              price in the log; a pinned MOJOLEARN_CPC_VCPU outside a flavor's catalog
#                                              range is refused before any provider call), refused when tools/rent_guard.sh (the account cap the
#                                              other tools use) refuses or the balance is under CPC_MIN_BALANCE. The
#                                              fixed watchdog covers [minutes] (default 120) until the queue's lease
#                                              takes over: the pod deletes itself CPC_IDLE_MIN (120) idle minutes after
#                                              its last job; the Mac watcher deletes it when the pod stops answering.
#                                              Installs pixi and seeds the tools tree (/root/mojolearn) at CPC_TOOLS_REF
#                                              (default: this checkout's HEAD; it must be pushed).
#   tools/cpu_central.sh check <sha> compile   THE COMPILE TIER (lane w590): the library units only (host identical; the
#                                              fast GPU libraries beside it as `main` builds them, stopped when a host
#                                              unit fails), every unit's
#                                              compiler log kept (lib/<target>-<mode>/<unit>.log), then stop: no check
#                                              program, no adapter, no verify smoke. What a red integration branch gets;
#                                              its summary lists every failed unit with its first error
#   tools/cpu_central.sh check <sha> [affected|main|release [--all]|compile|native|tools|all] [--since SHA] [--filter GLOBS] [--cap MIN] [--timeout S] [--record-references] [--fast-pass] [--targets T,..]
#                                              (--targets host,sm_80,gfx942: the libraries this job builds, ONE BOX PER
#                                              TARGET; without host only the compile tier. THE CAP FROM THE PLAN, lane
#                                              w645: without --cap the job's cap is the plan's, from the box's recorded
#                                              compile seconds of every unit of the libraries the tier builds over its
#                                              cores, + staging, x 1.5, + 20 min (tools/ops/compile_sched.py plan, its
#                                              PLAN lines printed here); the job raises it by its evidence plan's test
#                                              seconds; --cap MIN overrides; no plan: the fixed CPC_CAP_MIN, said)
#                                              (--record-references: ORCHESTRATOR ONLY, with `native --filter`: the
#                                              release checks' CPU-column recording run, MOJOLEARN_RELEASE_RECORD=1;
#                                              each writes native/logs/<check>.kept/<name>.tsv and ends red, RECORDED)
#                                              THE TIERS (lane w9-test-tiers; tools/ops/check_tiers.py), each over THE
#                                              EVIDENCE TABLE (lane w26-evidence; tools/ops/verdict_table.py: a row whose
#                                              key is unchanged is carried, never rerun; the job prints its plan first:
#                                              rows really run, carried, the estimated wall time):
#                                                affected  per change, the DEFAULT: what the diff since the box's last
#                                                          release run (or --since) reaches: the checks whose closure or
#                                                          data changed less the rows carried, the changed library
#                                                          units only, the changed adapters (a core change: the C
#                                                          runner alone), the verify smoke when its key moved; every
#                                                          check not run is listed with the sha it last really ran at
#                                                main      THE GATE FOR MERGING TO MAIN: exactly the rows (native
#                                                          checks, adapter suites, the verify smoke: one unit's verify
#                                                          lanes, the refusals and the tamper check) whose key is stale
#                                                          or missing for <sha>; then `evidence <id>`
#                                                release   ORCHESTRATOR ONLY, once on the frozen source: `main` with
#                                                          every unit's verify lanes in place of the smoke, strictly
#                                                          (MOJOLEARN_VERIFY_STRICT=1); recorded as the next <since>;
#                                                          --all carries nothing and rebuilds every unit (verification
#                                                          is recorded once, at the release: tools/ops/verdict_table.py)
#                                                native|tools|all  one suite exactly as before (no selection, no reuse)
#                                              Every tier also compiles THE FAST CHECKS' PROGRAMS for sm_80 and gfx942
#                                              (release always; affected and main when the change reaches one; lane
#                                              w503: tools/ops/cpu_box_checks_job.sh) and is red when one does not
#                                              compile. --fast-pass (a tier): compile them whatever the change, and
#                                              also pack this box's fast libraries with the CPU library beside them
#                                              (fast-checks/fast-lib-<target>.tar.gz), for THE PRE-FREEZE GPU PASS of
#                                              that commit (tools/ops/fast_pass.sh submit ... --cpu-job <id>)
#   tools/cpu_central.sh evidence <id> [--dest DIR]
#                                              after a green `main` or `release` job: fetches its results (R2) and
#                                              writes docs/tests/latest/ (tools/ops/verdict_table.py write) for the
#                                              orchestrator to commit with the merge; refused, with every row named,
#                                              unless every row of that sha is present, of its key and passed
#                                              seeds <sha> on the box (from GitHub; shipped from this checkout when
#                                              GitHub refuses the box) and queues tools/ops/cpu_box_checks_job.sh under
#                                              tools/box_persist_run.sh; prints the job id (cpc1-NNNN) and its R2 tag.
#                                              Several checks run at once (slots from the box's memory, below; the units
#                                              of all of them share one memory ledger on the box and WAIT for memory,
#                                              never skipped). Lanes may call this on a box that is up. With two boxes
#                                              up it goes to the one with fewer active checks per slot (CPC_BOX pins).
#   tools/cpu_central.sh build <sha> [--targets T,..] [--modes M,..] [--version V] [--no-pack] [--full-verify] [--strict] [--record-all] [--records-r2 FILE] [--single] [--runtime-as-supplied] [--cap MIN]
#                                              ORCHESTRATOR ONLY. THE RELEASE BUILD (lane old-python-release, 2026-12-08):
#                                              seeds <sha> and queues tools/ops/capi_release_build_job.sh (every Linux
#                                              column x mode of the C library, then the Python adapter's wheels packed,
#                                              audited and smoked); prints the job id; `summary <id>` reads it. The
#                                              split library by default (lane reuse-probe); --single the one-compile
#                                              library, for comparison only. Lenient by default (a stale verify
#                                              reference is record owed); --strict, the release's word, fails on it.
#                                              --runtime-as-supplied: an experiment build, never released: the wheels
#                                              hold the runtime libraries unchanged (tools/ops/runtime_supplied.py);
#                                              --runtime-as-supplied=release: the same in a release (the release tool)
#   tools/cpu_central.sh census <sha> [--targets T,..] [--only U,..] [--debug] [--keep] [--cap MIN]
#                                              ORCHESTRATOR ONLY. THE CONTRACTION CENSUS (lane w77-census; docs/CONTRACTION.md):
#                                              seeds <sha> and queues tools/ops/contraction_census_job.sh (every unit of
#                                              the split library built as assembly with and without contraction, per
#                                              target, default host,sm_89; compared per function and kernel); prints the
#                                              job id; `summary <id>` reads its SUMMARY.md (result: clean | sites | red)
#   tools/cpu_central.sh status [<id>]         the pods, their leases and queues; or one job. A box that is gone says
#                                              when and why, and what its queue held at the last lease answer; with a job
#                                              (status, log, summary, cancel): "lost: box deleted <utc> while job <id> was
#                                              <state>" (exit 1), or that it had ended (exit 2; its results are in R2)
#   tools/cpu_central.sh log <id> [N]          last N lines (default 40) of a job's log
#   tools/cpu_central.sh summary <id>          the job's SUMMARY.md on the box (the same lines tools/box_persist.py fetch gets),
#                                              then each part's verdict on its own line, so a compile result reads
#                                              apart from red tool tests (compile = build-cpu; the parse groups of the
#                                              old Python package's bindings went with them, old-python-core r3):
#                                                COMPILE <id> <sha> <suite>: green (N) | red: ... | not in this suite
#                                                NATIVE  <id> <sha> <suite>: ...
#                                                TOOLS   <id> <sha> <suite>: ...
#                                                ADAPTERS <id> <sha> <suite>: ... (a tier's adapters unit)
#                                              then ONE line a lane decides on:
#                                                RESULT <id> <sha> <suite>: green | red: ... | pending (<status>)
#                                              exit 0 only when green (every check ran and passed), 1 red, 2 pending or
#                                              no summary. The job's own end decides (lane w590): its wrapper's
#                                              recorded exit (persist.log EXIT rc) or R2's final manifest, not only the
#                                              queue's word (which waits for every process the job started)
#   tools/cpu_central.sh wait <id> [--max-minutes M]
#                                              the orchestrator's one watcher: `summary` once a minute (CPC_WAIT_SECONDS)
#                                              until it is not pending, then its output once and its exit code. Without
#                                              --max-minutes it gives up 30 minutes after THE JOB'S OWN CAP (read from
#                                              the box every 10 minutes: the submit cap, raised by the job's plan; 720
#                                              when the box does not answer), so it never gives up before the job
#   tools/cpu_central.sh cancel <id>           cancel a queued or running check
#   tools/cpu_central.sh sh <command>          a command on the box (keeps the lease busy while it runs)
#   tools/cpu_central.sh tools <sha>           ORCHESTRATOR ONLY: move the box's tools tree to <sha>
#   tools/cpu_central.sh restore [--dry-run]   ORCHESTRATOR ONLY (up does it): the evidence table, the last release record
#                                              the measured peaks and the library units' compile history (their measured
#                                              peaks, lane w590) from the newest persisted jobs (R2) onto the box
#   tools/cpu_central.sh down [--force]        ORCHESTRATOR ONLY: archive the box home and to R2, then delete it
#                                              (refuses while checks are queued or running unless --force)
#
# ONE COPY OF THE MACHINERY. This file SOURCES tools/nvidia_central.sh (its library mode) for the queue install and
# lease, the Mac watcher, reconcile, the balance read and submit, and calls tools/dev_pod.sh (up --vendor cpu, seed,
# down) for the dead-man, the create, the on-pod watchdog, the git seeding, the archive and the verified delete.
# NEVER AN APPLE MACHINE (AGENTS.md hard rule): only RunPod Linux CPU flavors are accepted (runpod_gpu_request.py cpu).
#
# UP TO THREE BOXES (lane w645, 2026-12-23: RunPod's CPU flavors stop at 32 vCPU, so a full rebuild of the three
# libraries runs on one box per target). `--box cpcN` (before the command or right after it) or CPC_BOX=cpcN names the
# box a command acts on (`up`, `check`, `build`, `census`, `wait`, `summary`, `log`, `status`, `cancel`, `sh`, `tools`,
# `restore`, `down`), cpc1 (default) .. cpc3; a job id cpcN-NNNN names its own box. Each box has its own state dir
# ($MOJOLEARN_DEVPOD_STATE/cpcN), dead-man, Mac watcher, queue lease, lane tree (cpuchk on cpc1, cpuchkN on cpcN) and
# rent guard check: nothing here rents by itself, only the orchestrator's explicit `up` of a named box does, and never
# an Apple machine (refuse_apple). The boxes share R2's unit store (tools/ops/unit_store.py THE STORES): what one box
# built is fetched by the others' jobs submitted after its results were fetched (tools/box_persist.py fetch promotes).
#   one box:   MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh up 120
#              id=$(tools/cpu_central.sh check <sha> compile); tools/cpu_central.sh wait "$id"
#   three:     for b in cpc1 cpc2 cpc3; do MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh --box $b up 120; done
#              a=$(tools/cpu_central.sh --box cpc1 check <sha> compile --targets host)
#              b=$(tools/cpu_central.sh --box cpc2 check <sha> compile --targets sm_80)
#              c=$(tools/cpu_central.sh --box cpc3 check <sha> compile --targets gfx942)
#              tools/cpu_central.sh wait "$a" & tools/cpu_central.sh wait "$b" & tools/cpu_central.sh wait "$c" & wait
#              (then `main` on cpc1 with --targets host; each box goes down by itself on its lease, or
#              MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh --box cpcN down)
#   which:     one box unless its plan says otherwise (audit w645a). The plan (`check` prints its PLAN lines) is the
#              schedule of every unit on the box's cores, longest first: on the round-4 history (host 11,664 compiler
#              seconds, sm_80 14,183, gfx942 15,038, longest unit 1,412 s) the three libraries take about 25 minutes of
#              compiles on one 32-core box and about 24 on three (each box then waits on its longest unit), so the
#              second and third box are rented only when one box's planned compile wall is well past its longest unit
#              (a cold history, a much larger unit map). Every box rented is reported with its busy cores of total.
#              Audit w670a: the plan also counts the check programs (the box's record of their compiles; a tier's job
#              raises its cap as each set's own plan is written) and prints `PLAN boxes:` one, two (cpc2: the compile
#              tier of the GPU-target libraries) and three boxes' walls with the recommended count; the check programs,
#              the fast ones included, stay with the tier on cpc1.
#
# Parallel plan: one box of >= 32 vCPU at CPC_MIN_RAM_PER_VCPU=8 GB a vCPU (2026-11-20: on 32 vCPU / 64 GB the
# memory-admitted parse groups, 5-15 GiB each, kept 3.5 of 32 cores busy). Check jobs at once (queue slots) = the box's
# memory budget (85 percent) / CPC_GIB_PER_SLOT (64 GiB, one job's build plus a few parse groups), at least 1; CPC_SLOTS
# pins it. Inside a job the checks build, the check slices and the tool tests start as memory allows
# (measured peaks per group, $CPU_CHECKS_HOME/peaks.tsv on the box), each multi-threaded on every core; units of all
# jobs share one ledger and wait for memory. Each job's log states busy cores of total every minute with the reason
# when below 80 percent, and its SUMMARY.md the busy cores of total.
#
# Tests (no rental): tools/test_cpu_central.sh.
set -euo pipefail
_CPC_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MOJOLEARN_NVC_HOME="${MOJOLEARN_CPC_HOME:-$HOME/mojolearn-evidence/cpu_central}"
export MOJOLEARN_NVC_CONF="${MOJOLEARN_CPC_CONF:-/dev/null}"   # the NVIDIA pods' settings file does not apply here
CPC_IDLE_MIN=${CPC_IDLE_MIN:-120}
export NVC_IDLE_MIN=$CPC_IDLE_MIN                     # the queue's lease: deleted this many idle minutes after its last job
export NVC_CAP_MIN=${CPC_CAP_MIN:-180}                # a check job's default and maximum wall-clock cap at submit; a main
                                                      # or release job raises its own from its evidence plan, up to the
                                                      # queue's plan_max_cap (720 min; tools/gpu_queue_box.sh THE CAP FROM
                                                      # THE PLAN, tools/ops/cpu_box_checks_job.sh)
# shellcheck source=tools/nvidia_central.sh
. "$_CPC_ROOT/tools/nvidia_central.sh"
ROOT=$_CPC_ROOT
# every RunPod call for the CPU box is API v2 (api.runpod.io/v2): dev_pod.sh creates through it, and reconcile and the
# Mac watcher read and delete through it (v1's host rest.runpod.io stopped resolving 2026-11-20, lane fx-cpu-pod-v2)
rp_select_api 2
die() { echo "cpu_central: $*" >&2; exit 1; }
say() { echo "cpu_central: $*"; }
CPC_MAX_BOXES=3   # ONE BOX PER TARGET (lane w645): the host library, sm_80 fast and gfx942 fast on three boxes at once
set_box() {  # <cpcN>: CPC_KEY and its queue lane (cpc1: cpuchk, tree /root/mojolearn-cpuchk -> /root/mojolearn; cpcN: cpuchkN)
    [[ "$1" =~ ^cpc([1-9])$ ]] && [ "${BASH_REMATCH[1]}" -le "$CPC_MAX_BOXES" ] || die "a CPU check box is cpc1..cpc$CPC_MAX_BOXES, not '$1'"
    CPC_KEY=$1; CPC_LANE=cpuchk; [ "$1" = cpc1 ] || CPC_LANE=cpuchk${1#cpc}
}
# THE BOX A COMMAND ACTS ON (lane w645): `--box cpcN` before the command or right after it (`cpu_central.sh --box cpc2
# up 120`, `cpu_central.sh up --box cpc2 120`, `check --box cpc3 <sha> compile --targets gfx942`) is CPC_BOX=cpcN for
# that command, so the orchestrator runs several boxes at once by name; every per-box rule (the dead-man, the queue's
# lease, the Mac watcher, archive before delete, the rent guard) is the box's own, as for CPC_BOX
if [ "${1:-}" = --box ]; then CPC_BOX=${2:?--box cpcN}; shift 2; fi
if [ "${2:-}" = --box ]; then CPC_BOX=${3:?--box cpcN}; set -- "$1" "${@:4}"; fi
set_box "${CPC_BOX:-cpc1}"
CPC_SLOTS=${CPC_SLOTS:-}                              # empty: from the box's memory (slots_for_kb)
CPC_GIB_PER_SLOT=${CPC_GIB_PER_SLOT:-64}
CPC_MIN_VCPU=${CPC_MIN_VCPU:-32}
CPC_MIN_RAM_PER_VCPU=${CPC_MIN_RAM_PER_VCPU:-8}
CPC_MIN_BALANCE=${CPC_MIN_BALANCE:-10}
CPC_DISK_GB=${CPC_DISK_GB:-150}
CPC_HOME_BOX=/root/cpu-checks
pod_keys() { local i; for i in $(seq 1 "$CPC_MAX_BOXES"); do echo "cpc$i"; done; }
QUEUE_VENDOR=cpu
slots_for_kb() {  # <MemTotal kB>: check jobs at once = 85 percent of the memory / CPC_GIB_PER_SLOT, at least 1
    [ -z "$CPC_SLOTS" ] || { echo "$CPC_SLOTS"; return; }
    awk -v kb="$1" -v g="$CPC_GIB_PER_SLOT" 'BEGIN {n = int(kb * 0.85 / 1048576 / g); if (n < 1) n = 1; if (n > 16) n = 16; print n}'
}
queue_slots() {  # <key>: from the box's memory (the same allocation the job reads: MemTotal capped by the cgroup)
    local kb
    kb=$(BOX_TIMEOUT=120 box "kb=\$(awk '/MemTotal/ {print \$2}' /proc/meminfo); m=\$(cat /sys/fs/cgroup/memory.max 2> /dev/null || echo max); [ \"\$m\" = max ] || [ \$(( m / 1024 )) -ge \$kb ] || kb=\$(( m / 1024 )); echo \$kb" < /dev/null | tr -dc 0-9)
    [ -n "$kb" ] || [ -n "$CPC_SLOTS" ] || { echo 1; return; }
    slots_for_kb "${kb:-0}"
}

# Nothing Apple, from any input (the provider is RunPod Linux only; runpod_gpu_request.py cpu refuses again).
refuse_apple() {
    local v
    for v in "$@"; do
        if grep -qiE 'apple|macos|darwin|osx' <<< "$v"; then
            die "refused: '$v' names an Apple machine. Never an Apple machine without Andrew's express permission (AGENTS.md hard rule); nothing rented"
        fi
    done
}
refuse_apple "${MOJOLEARN_CPC_FLAVORS:-}" "${MOJOLEARN_DEVPOD_CPU_IMAGE:-}" "${CPC_PROVIDER:-runpod}"
[ "${CPC_PROVIDER:-runpod}" = runpod ] || die "CPC_PROVIDER must be runpod (the only CPU box provider); nothing rented"
[ -z "$CPC_SLOTS" ] || [[ "$CPC_SLOTS" =~ ^[1-9][0-9]?$ ]] || die "CPC_SLOTS must be 1..99"
[[ "$CPC_GIB_PER_SLOT" =~ ^[1-9][0-9]*$ ]] || die "CPC_GIB_PER_SLOT must be a whole number of GiB"

# A LOST BOX SAYS WHAT IT WAS DOING (lane w52-lease, 2026-12-13: cpc1 went with job 0106 queued and `status` / `summary`
# said only "not up"). The Mac keeps, in the box's retired state dir ($STATE_ROOT/cpcN.down-<utc>): GONE (when and
# why it was retired: the watcher's "gone per the RunPod API" or its own delete, reconcile, or `down`) and the watcher's
# last_lease.txt (the pod's last lease-check answer, at most NVC_WATCH_SECONDS old: its deadline and its queued,
# starting and running jobs); each submitted job's record is <persist home>/<tag>/job.txt (bp_note_job). lost_box
# prints them; with a job: the job's state at the last answer (a job submitted after it was queued), its R2 tag, and a
# RESULT line: exit 1 when the job was queued, starting or running (lost), 2 otherwise (its results are in R2).
job_tag() {  # <job n>: the R2 tag of $CPC_KEY-<n> (the newest persisted job record naming it), or nothing
    local hits
    hits=$(grep -lF "$CPC_KEY-$1	$CPC_LANE	" "${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}"/*/job.txt 2> /dev/null || true)
    # shellcheck disable=SC2086
    [ -z "$hits" ] || basename "$(dirname "$(ls -t $hits | sed -n 1p)")"
}
# THE JOB'S OWN END DECIDES (lane w590, 2026-12-21). R2's FINAL manifest of a job is written by the job's own wrapper
# (tools/box_persist_run.sh) after its command ended: its exit is the job's. r2_final <job n> <tag> <why>: when that
# manifest exists, prints the job's RESULT line and exits (0 green, 1 red); else returns 1 and prints nothing.
r2_final() {
    local man ex
    [ -n "$2" ] || return 1
    man=$(python3 "$ROOT/tools/box_persist.py" fetch --tag "$2" --list 2> /dev/null | sed -n 's/^MANIFEST //p' | sed -n 1p) || man=''
    grep -q 'state=final' <<< "$man" || return 1
    ex=$(sed -n 's/.*exit=\([0-9]*\).*/\1/p' <<< "$man")
    if [ "$ex" = 0 ]; then echo "RESULT $CPC_KEY-$1 ?: green (job done; from R2's final manifest of $2, $3)"; exit 0; fi
    echo "RESULT $CPC_KEY-$1 ?: red (job exit ${ex:-?}; from R2's final manifest of $2, $3)"; exit 1
}
utc_of() { date -u -r "$1" +%FT%TZ 2> /dev/null || date -u -d "@$1" +%FT%TZ 2> /dev/null || echo "@$1"; }
lost_box() {  # [<job n>]: only when $CPC_KEY has no live state and a retired one exists; exits
    local d gone ll at dl jobs st hits tag sub man ex
    # first lines by `sed -n 1p` (reads all its input), never `head`: under set -e + pipefail a SIGPIPE'd ls ends the script
    d=$(ls -1td "$STATE_ROOT/$CPC_KEY".down-* 2> /dev/null | sed -n 1p) || d=''
    [ -n "$d" ] || return 0
    gone=$(cat "$d/GONE" 2> /dev/null) \
        || gone="${d##*.down-} retired, reason not recorded (a watcher from before lane w52-lease; the pod's R2 queue archive names its deleter)"
    ll=$(cat "$(ls -1td "$d"/watch-* 2> /dev/null | sed -n 1p)/last_lease.txt" 2> /dev/null) || ll=''
    echo "box $CPC_KEY is not up: deleted ${gone%% *} (${gone#* })"
    if [ -n "$ll" ]; then
        at=${ll%% *}; dl=$(sed -n 's/.* deadline=\([0-9]*\).*/\1/p' <<< "$ll"); jobs=$(sed -n 's/.* jobs=\([^ ]*\).*/\1/p' <<< "$ll")
        [ "$jobs" != - ] || jobs=''
        echo "its last lease answer, $at: ${ll#* }"
        echo "  idle deadline then $(utc_of "${dl:-0}"); work in its queue then: ${jobs:-none}"
    else
        at=''; jobs=''
        echo "no lease answer recorded for it (a watcher from before lane w52-lease)"
    fi
    [ -n "${1:-}" ] || exit 2
    st=$(tr ',' '\n' <<< "$jobs" | sed -n "s/^$1:\(.*\)/\1/p" | sed -n 1p)
    [ -z "$st" ] || st="$st (state at $at)"
    hits=$(grep -lF "$CPC_KEY-$1	$CPC_LANE	" "${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}"/*/job.txt 2> /dev/null || true)
    tag=''
    # shellcheck disable=SC2086
    [ -z "$hits" ] || tag=$(basename "$(dirname "$(ls -t $hits | sed -n 1p)")")
    if [ -z "$st" ] && [ -n "$tag" ]; then
        # the submit time from the tag (nvc-<lane>-YYYYmmddTHHMMSSZ-<hex>), ISO for a string compare with the answer
        sub=$(sed -n 's/.*-\([0-9]\{4\}\)\([0-9]\{2\}\)\([0-9]\{2\}\)T\([0-9]\{2\}\)\([0-9]\{2\}\)\([0-9]\{2\}\)Z-[0-9a-f]*$/\1-\2-\3T\4:\5:\6Z/p' <<< "$tag")
        if [ -n "$sub" ] && { [ -z "$at" ] || [[ "$sub" > "$at" ]]; }; then st="queued (submitted $sub, after the last lease answer)"; fi
    fi
    if [ -n "$tag" ]; then echo "job $CPC_KEY-$1: results tag $tag (tools/box_persist.py fetch --tag $tag)"
    else echo "job $CPC_KEY-$1: no submit record on this Mac"; fi
    # The Mac's last lease answer can be older than the job's end (2026-12-20: the connection dropped for nine hours
    # at "0003:running"; the job ended green five minutes later, its final upload landed in R2, the box deleted
    # itself on its lease, and summary said "lost", so `evidence` refused a green run). R2's manifest decides: a
    # final upload is the job's own end and its exit is the job's (0 only when every check passed).
    r2_final "$1" "$tag" "the box is deleted" || true
    case "$st" in
        queued*|starting*|running*)
            echo "RESULT $CPC_KEY-$1 ?: lost: box $CPC_KEY deleted ${gone%% *} while job $CPC_KEY-$1 was $st"; exit 1 ;;
        *)  echo "RESULT $CPC_KEY-$1 ?: box $CPC_KEY deleted ${gone%% *}; the job was not in its queue${at:+ at $at} (it had ended: read its results from R2)"; exit 2 ;;
    esac
}
need_box() {  # [--lost [<job n>]] the box is up, its lane file names it; --lost: a deleted box says what it was doing
    reconcile
    [ "${1:-}" != --lost ] || [ -f "$STATE_ROOT/$CPC_KEY/state.env" ] || lost_box "${2:-}"
    [ -f "$STATE_ROOT/$CPC_KEY/state.env" ] || die "the CPU check box is not up ($CPC_KEY). Only the orchestrator brings it up (tools/cpu_central.sh up); a lane reports that and uses the GitHub runners"
    mkdir -p "$NVC_HOME/lanes/$CPC_LANE"; echo "$CPC_KEY" > "$NVC_HOME/lanes/$CPC_LANE/pod"
    pod_env "$CPC_KEY"
}
# A CHECK WAITS FOR THE BOX'S RECORDS (lane w976, 2026-12-28). `up` brings the measured seconds and peaks back to a new
# box as its last step, minutes after the box takes jobs. Round r50's check was queued at 16:41 and `up` ended at 16:49:
# the job planned at 16:48:35 with no history on the box, so it counted 72 libraries as never measured (a cap of 520
# minutes, each library and 28 check programs reserved at 10 GiB). `up` names itself in $NVC_HOME/restoring/<box> until
# the records are there; a `check` of that box waits while that process lives, 30 minutes at most, then says it goes on
wait_restored() {
    local f=$NVC_HOME/restoring/$CPC_KEY p t0; t0=$(date +%s)
    p=$(cat "$f" 2> /dev/null) || return 0
    [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2> /dev/null || return 0
    say "$CPC_KEY: \`up\` (pid $p) is still bringing the box's records back from R2: the check is queued when they are there (its plan reads them)"
    while [ -f "$f" ] && kill -0 "$p" 2> /dev/null; do
        [ $(( $(date +%s) - t0 )) -lt "${CPC_RESTORE_WAIT_S:-1800}" ] || { say "WARNING: $CPC_KEY: the records did not come within ${CPC_RESTORE_WAIT_S:-1800} s: queued without them (every library counts as never measured)"; return 0; }
        sleep 2
    done
}
job_id() {  # <id>: cpcN-NNNN (that box) or NNNN (CPC_BOX, default cpc1) -> JOB_N, CPC_KEY
    case "$1" in
        cpc[1-9]-[0-9]*)
            [ -z "${CPC_BOX:-}" ] || [ "$CPC_BOX" = "${1%%-*}" ] || die "job $1 is on ${1%%-*}, not CPC_BOX=$CPC_BOX"
            set_box "${1%%-*}"; JOB_N=${1#*-} ;;
        [0-9]*) JOB_N=$1 ;;
        *) die "a job id is $CPC_KEY-<n>, e.g. $CPC_KEY-0003" ;;
    esac
    [[ "$JOB_N" =~ ^[0-9]{4,}$ ]] || die "a job id is $CPC_KEY-<n>, e.g. $CPC_KEY-0003"
}
choose_box() {  # `check` without CPC_BOX: the live box with the fewest queued and running checks per slot
    local k best='' bestv='' v
    [ -z "${CPC_BOX:-}" ] || return 0
    reconcile
    for k in $(live_pods); do
        pod_env "$k"
        v=$(BOX_TIMEOUT=60 box "a=\$(grep -lE '^(queued|starting|running)\$' $QD/[0-9]*/status 2> /dev/null | wc -l); s=\$(cat $QD/slots 2> /dev/null || echo 1); echo \$(( a * 1000 / (s > 0 ? s : 1) ))" < /dev/null | tr -dc 0-9) || v=''
        [ -n "$v" ] || continue
        if [ -z "$best" ] || [ "$v" -lt "$bestv" ]; then best=$k; bestv=$v; fi
    done
    [ -z "$best" ] || set_box "$best"
}
pick_instance() {  # -> PICK_FLAVORS PICK_VCPU, from the catalog (GraphQL cpuFlavors) or the fallback order
    local cat="$TMPD/cpu_catalog.json"
    if [ -n "${MOJOLEARN_CPC_CATALOG:-}" ]; then cp "$MOJOLEARN_CPC_CATALOG" "$cat"
    elif [ "$NO_API" != 1 ]; then
        curl -s -m 30 -K "$CURLRC" -H 'Content-Type: application/json' https://api.runpod.io/graphql \
            -d '{"query":"query { cpuFlavors { id groupId displayName minVcpu maxVcpu ramMultiplier } }"}' > "$cat" 2> /dev/null || : > "$cat"
    else : > "$cat"; fi
    cp "$cat" "$NVC_HOME/cpu_catalog-$(date -u +%Y%m%dT%H%M%SZ).json" 2> /dev/null || true
    # the pins (MOJOLEARN_CPC_FLAVORS, MOJOLEARN_CPC_VCPU) replace the pick and are refused here, before any provider
    # call, when a flavor's catalog range does not take the vCPU count (cpu5m: 2..32)
    local out; out=$(python3 "$ROOT/tools/runpod_gpu_request.py" cpu-pick "$cat" "$CPC_MIN_VCPU" "$CPC_MIN_RAM_PER_VCPU" \
        "${MOJOLEARN_CPC_FLAVORS:--}" "${MOJOLEARN_CPC_VCPU:--}") || die "nothing rented (above)"
    PICK_FLAVORS=${out% *}; PICK_VCPU=${out#* }
    [[ "$PICK_VCPU" =~ ^[0-9]+$ ]] && [ "$PICK_VCPU" -ge "$CPC_MIN_VCPU" ] || die "vCPU count '$PICK_VCPU' is under CPC_MIN_VCPU=$CPC_MIN_VCPU; nothing rented"
    if [ -s "$cat" ] && grep -q cpuFlavors "$cat"; then PICK_FROM="RunPod's CPU catalog"; else PICK_FROM="the fallback order (no catalog)"; fi
}

# WHAT A LOST BOX TAKES WITH IT, AND WHAT `up` BRINGS BACK (lane w52-lease, 2026-12-13). The box disk holds, under
# $CPC_HOME_BOX: the source repo and job trees (reseeded per job from git), each job worktree's pixi environment
# (reinstalled per job), the tiers' library store lib/host-identical and lib/sm_89-* (NOT persisted anywhere: the first
# job on a new box rebuilds every unit, lib-cpu "units to build: all"), ts-cache/ (the box's copy of the compiled check
# programs; every job also GETs any box's programs from R2 by key, NC_TS_URLS, so these come back per job, not cold),
# peaks.tsv (the measured unit peaks), and tiers/ (table/: the evidence table; last-release.json: the affected tier's
# <since>). Every job's results carry a copy of the last three (peaks.tsv, verdict-table/table/, and a release job's
# tiers/last-release.json) to R2; restore_pick finds the newest of each among this lane's newest CPC_RESTORE_JOBS (12)
# persisted jobs (fetched once into $NVC_HOME/restore/<tag>) and `up` ships them to the new box before any job, so a
# new box carries rows by key instead of re-running them and starts from measured peaks. A restored table is safe: a
# row is carried only while its key is unchanged (tools/ops/verdict_table.py).
restore_pick() {  # prints "<what> <path>" for table, release and peaks (each the newest found); fetches what it lacks
    local ph=${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist} j tag d p tbl='' rel='' pk='' hist='' stg='' costs=''
    mkdir -p "$NVC_HOME/restore"
    for j in $(ls -t "$ph"/nvc-"$CPC_LANE"-*/job.txt 2> /dev/null | sed -n "1,${CPC_RESTORE_JOBS:-12}p"); do
        tag=$(basename "$(dirname "$j")"); d=$NVC_HOME/restore/$tag
        if [ ! -d "$d" ]; then
            if ! python3 "$ROOT/tools/box_persist.py" fetch --tag "$tag" --dest "$d" --extract > "$d.log" 2>&1; then
                rm -rf "$d"; continue
            fi
        fi
        if [ -z "$tbl" ]; then p=$(ls -d "$d"/*/verdict-table/table 2> /dev/null | sed -n 1p) || p=''; [ ! -f "$p/verdicts.tsv" ] || tbl=$p; fi
        if [ -z "$rel" ]; then p=$(ls "$d"/*/tiers/last-release.json 2> /dev/null | sed -n 1p) || p=''; [ ! -s "$p" ] || rel=$p; fi
        if [ -z "$pk" ]; then p=$(ls "$d"/*/peaks.tsv 2> /dev/null | sed -n 1p) || p=''; [ ! -s "$p" ] || pk=$p; fi
        # the library units' compile history (lane w590: their measured peaks and seconds, tools/ops/compile_sched.py;
        # tools/ops/cpu_box_checks_job.sh MOJOLEARN_COMPILE_HISTORY)
        if [ -z "$hist" ]; then p=$(ls "$d"/*/compile_history.tsv 2> /dev/null | sed -n 1p) || p=''; [ ! -s "$p" ] || hist=$p; fi
        # the staging the plan counts (audit w645a; tools/ops/cpu_box_checks_job.sh THE STAGING THE PLAN COUNTS): taken
        # from the jobs read for the four above, never a reason to fetch one more (a job before it carries none)
        if [ -z "$stg" ]; then p=$(ls "$d"/*/plan_staging_s 2> /dev/null | sed -n 1p) || p=''; [ ! -s "$p" ] || stg=$p; fi
        # the record of the check programs' compiles (audit w670a; tools/ops/cpu_box_checks_job.sh keep_records): their
        # measured seconds and peaks, from which the next plan sizes and reserves them and keeps their dealing (and so
        # their cache keys: native_testsuite_groups.py THE DEALING HOLDS); taken from the jobs read for the others
        if [ -z "$costs" ]; then p=$(ls "$d"/*/compile-costs.tsv 2> /dev/null | sed -n 1p) || p=''; [ ! -s "$p" ] || costs=$p; fi
        [ -z "$tbl" ] || [ -z "$rel" ] || [ -z "$pk" ] || [ -z "$hist" ] || [ -z "$costs" ] || break
    done
    # ONE BOX PER TARGET (lane w645): a box whose lane has no job yet (cpc2, cpc3 at their first `up`) takes the compile
    # history of the newest job of ANY CPU box lane: its rows are keyed by target, mode and unit (tools/ops/
    # compile_sched.py THE HISTORY), so they order and plan this box's builds and decide nothing else. The evidence
    # table, the release record and the peaks stay the box's own lane's
    if [ -z "$hist" ]; then
        for j in $(ls -t "$ph"/nvc-cpuchk*-*/job.txt 2> /dev/null | sed -n "1,${CPC_RESTORE_JOBS:-12}p"); do
            tag=$(basename "$(dirname "$j")"); d=$NVC_HOME/restore/$tag
            if [ ! -d "$d" ]; then
                python3 "$ROOT/tools/box_persist.py" fetch --tag "$tag" --dest "$d" --extract > "$d.log" 2>&1 || { rm -rf "$d"; continue; }
            fi
            p=$(ls "$d"/*/compile_history.tsv 2> /dev/null | sed -n 1p) || p=''
            if [ -s "$p" ]; then
                hist=$p
                if [ -z "$stg" ]; then p=$(ls "$d"/*/plan_staging_s 2> /dev/null | sed -n 1p) || p=''; [ ! -s "$p" ] || stg=$p; fi
                break
            fi
        done
    fi
    echo "table ${tbl:--}"; echo "release ${rel:--}"; echo "peaks ${pk:--}"; echo "history ${hist:--}"; echo "staging ${stg:--}"
    echo "costs ${costs:--}"
}
restore_ship() {  # the box is up (pod_env): the restore_pick files into $CPC_HOME_BOX; one line of what came back
    local what p got=''
    while read -r what p; do
        [ "$p" != - ] || continue
        case "$what" in
            table) tar -C "$(dirname "$p")" -cf - table | BOX_TIMEOUT=300 box "mkdir -p $CPC_HOME_BOX/tiers && rm -rf $CPC_HOME_BOX/tiers/table && tar -C $CPC_HOME_BOX/tiers -xf -" \
                       && got="$got evidence table ($(grep -c . "$p/verdicts.tsv") rows, $p)," ;;
            release) BOX_TIMEOUT=120 box "mkdir -p $CPC_HOME_BOX/tiers && cat > $CPC_HOME_BOX/tiers/last-release.json" < "$p" \
                       && got="$got last release record ($p)," ;;
            peaks) BOX_TIMEOUT=120 box "mkdir -p $CPC_HOME_BOX && cat > $CPC_HOME_BOX/peaks.tsv" < "$p" && got="$got unit peaks ($p)," ;;
            history) BOX_TIMEOUT=120 box "mkdir -p $CPC_HOME_BOX && cat > $CPC_HOME_BOX/compile_history.tsv" < "$p" \
                         && got="$got library compile history ($p)," ;;
            staging) BOX_TIMEOUT=120 box "mkdir -p $CPC_HOME_BOX && cat > $CPC_HOME_BOX/plan_staging_s" < "$p" \
                         && got="$got measured staging ($p)," ;;
            # (the job's NC_TS_CACHE default: $CPU_CHECKS_HOME/ts-cache, tools/ops/cpu_box_checks_job.sh TSC)
            costs) BOX_TIMEOUT=120 box "mkdir -p $CPC_HOME_BOX/ts-cache && cat > $CPC_HOME_BOX/ts-cache/compile-costs.tsv" < "$p" \
                       && got="$got check-program compile record ($(grep -c . "$p") rows, $p),"
                   # (lane w873: the checks' shapes that record was planned at, the same job's file beside it:
                   # tools/ops/native_testsuite_groups.py THE CHECKS' SHAPES; none: the rows are taken as they are)
                   if [ -s "$p.shapes" ]; then
                       BOX_TIMEOUT=120 box "cat > $CPC_HOME_BOX/ts-cache/compile-costs.tsv.shapes" < "$p.shapes" && got="$got the checks' shapes,"
                   fi ;;
        esac
    done < <(restore_pick)
    say "restored from R2:${got:- nothing (no persisted job of lane $CPC_LANE carried them)}; cold: the library store (every unit rebuilt by the first job), the pixi environments, the tools seed; per job from R2: the compiled check programs (NC_TS_URLS)"
}

# THE CAP FROM THE PLAN AT SUBMIT (lane w645, 2026-12-23). Round 5's compile job was cut by the fixed 180-minute cap
# (NVC_CAP_MIN) with 7 of 75 libraries built. plan_cap <sha> <tier> <targets> <fast_pass> (the box is up: pod_env):
# the libraries the tier builds (as tools/ops/cpu_box_checks_job.sh queues them: host identical for every tier but the
# suite, which then plans nothing; sm_80 and gfx942 fast for compile, main and --fast-pass; each kept to --targets),
# every unit of each from the sha's unit map, their compile seconds from the box's own history
# ($CPC_HOME_BOX/compile_history.tsv, which `up` restores), the box's cores as its jobs count them
# (tools/ops/box_cores_lib.sh alloc_cores, else the flavor's vCPU), through tools/ops/compile_sched.py plan; sets
# PLAN_CAP (minutes, '' when no plan) and prints the plan's lines. One ssh read of the box and one local Python run.
plan_cap() {
    local sha=$1 tier=$2 targets=$3 fast=$4 builds=() t n out
    PLAN_CAP=''
    [ "$tier" != suite ] || return 0
    if [ -z "$targets" ] || [[ ",$targets," == *,host,* ]]; then builds+=(--build host:identical:0); fi
    if [ "$tier" = compile ] || [ "$tier" = main ] || [ "$fast" = 1 ]; then
        for t in sm_80 gfx942; do
            if [ -z "$targets" ] || [[ ",$targets," == *",$t,"* ]]; then builds+=(--build "$t:fast:2"); fi
        done
    fi
    [ ${#builds[@]} -gt 0 ] || return 0
    git -C "$ROOT" show "$sha:tools/ops/capi_units.json" > "$TMPD/plan-units.json" 2> /dev/null \
        || { say "no plan of the library builds (no tools/ops/capi_units.json at ${sha:0:10}): the cap stays $NVC_CAP_MIN min"; return 0; }
    # (line 1 the cores, line 2 the box's measured staging "<before the job's plan> <after it>" or nothing, then the
    # history; audit w645a: the submit counts both parts of the staging, the job adds what it already spent itself)
    BOX_TIMEOUT=120 box "(. /root/mojolearn/tools/ops/box_cores_lib.sh && alloc_cores) 2> /dev/null || nproc; echo \"\$(cat $CPC_HOME_BOX/plan_staging_s 2> /dev/null)\"; cat $CPC_HOME_BOX/compile_history.tsv 2> /dev/null" \
        < /dev/null > "$TMPD/plan-box.txt" 2> /dev/null || : > "$TMPD/plan-box.txt"
    n=$(sed -n 1p "$TMPD/plan-box.txt" | tr -dc 0-9)
    [ -n "$n" ] || n=$(printf '%s' "${GPU:-}" | sed -n 's/.* \([0-9][0-9]*\) vCPU.*/\1/p')
    [[ "${n:-}" =~ ^[1-9][0-9]*$ ]] || { say "no plan of the library builds (the box's cores unknown): the cap stays $NVC_CAP_MIN min"; return 0; }
    local stg pre post staging=()
    stg=$(sed -n 2p "$TMPD/plan-box.txt")
    read -r pre post _ <<< "$stg" || true
    if [[ "${pre:-}" =~ ^[0-9]+$ ]] && [[ "${post:-}" =~ ^[0-9]+$ ]]; then staging=(--staging-s "$(( pre + post ))"); fi
    sed 1,2d "$TMPD/plan-box.txt" > "$TMPD/plan-history.tsv"
    # THE CHECK PROGRAMS IN THE PLAN (audit w670a; tools/ops/compile_sched.py): a tier that compiles check programs
    # counts them from the box's record of program compiles (restored by `up`); none recorded: said in the PLAN lines,
    # and the job raises its cap when each set's plan is written. With THE BOXES: one, two or three boxes, recommended
    local record=()
    case "$tier" in
        compile) ;;
        *) BOX_TIMEOUT=120 box "cat $CPC_HOME_BOX/ts-cache/compile-costs.tsv 2> /dev/null" < /dev/null > "$TMPD/plan-costs.tsv" 2> /dev/null \
               || : > "$TMPD/plan-costs.tsv"
           record=(--record "$TMPD/plan-costs.tsv") ;;
    esac
    if ! out=$(python3 "$ROOT/tools/ops/compile_sched.py" plan --only --history "$TMPD/plan-history.tsv" \
            --units-map "$TMPD/plan-units.json" --cores "$n" ${staging[@]+"${staging[@]}"} "${builds[@]}" \
            ${record[@]+"${record[@]}"} 2>&1); then
        say "no plan of the library builds ($(printf '%s\n' "$out" | tail -n 1 | cut -c1-200)): the cap stays $NVC_CAP_MIN min"
        return 0
    fi
    printf '%s\n' "$out" | sed -n 's/^PLAN /plan: /p' | while IFS= read -r l; do say "$l"; done
    PLAN_CAP=$(printf '%s\n' "$out" | sed -n 's/^CAP \([0-9][0-9]*\)$/\1/p' | tail -n 1)
    [ -z "$PLAN_CAP" ] || say "the job's cap: $PLAN_CAP min from the plan (the job raises it by its evidence plan; --cap MIN overrides)"
}
# THE JOB'S OWN CAP (lane w645; `wait`): the minutes its queue gives it now, the submit cap (job.env CAP_MIN) raised by
# the job's own plan (cap_min, never past the queue's plan_max_cap): what the runner's deadline follows
# (tools/gpu_queue_box.sh THE CAP FROM THE PLAN), and the seconds since the job started (the runner's <job dir>/started,
# from which its deadline counts), "-" while the job is queued (audit w645a: a job queued behind another started after
# the wait did, so a limit counted from the wait's start could end before the job's deadline). Prints "<cap> <seconds
# or ->", nothing when the box does not answer.
job_cap_min() {  # <job n>
    BOX_TIMEOUT=60 box "d=$QD/$1; c=\$( (. \$d/job.env && printf '%s' \"\$CAP_MIN\") 2> /dev/null | tr -dc 0-9); r=\$(tr -dc 0-9 < \$d/cap_min 2> /dev/null); p=\$(tr -dc 0-9 < $QD/plan_max_cap 2> /dev/null); p=\${p:-720}; if [ -n \"\$r\" ] && [ \"\$r\" -gt \"\$p\" ]; then r=\$p; fi; if [ -n \"\$r\" ] && [ \"\$r\" -gt \"\${c:-0}\" ]; then c=\$r; fi; s=\$(date -d \"\$(cat \$d/started 2> /dev/null)\" +%s 2> /dev/null) && [ -s \$d/started ] && e=\$(( \$(date +%s) - s )) || e=-; echo \"\$c \$e\"" \
        < /dev/null 2> /dev/null | tr -dc '0-9 -' || true
}

summary_verdict() {  # <id> <summary output>: prints the RESULT line; exit 0 green, 1 red, 2 pending or no summary
    local id=$1 f=$2 st head res
    # first match by `sed -n 1p` (reads all its input), never `head -n 1`: under set -e + pipefail a SIGPIPE'd writer
    # would end the script with 141 and no RESULT line (tools/ops/check_pipefail_pipes.py)
    st=$(sed -n 's/^JOBSTATUS //p' "$f" | tail -n 1)
    head=$(sed -n 's/^# CPU box checks \([0-9a-f]*\) suite \([a-z]*\).*/\1 \2/p' "$f" | sed -n 1p)
    res=$(sed -n 's/^result: //p' "$f" | sed -n 1p)
    # THE JOB'S OWN END DECIDES (lane w590; r2_final): the queue marks a job ended only when every process of it has
    # exited (tools/gpu_queue_box.sh runner), while the job's wrapper records its command's exit at once
    # (<results>/persist.log `EXIT rc=N`, sent here as JOBEND once its final upload to R2 has been tried: `UPLOADED
    # ... label=final`, or `KEPT-ACTIVE` when it did not land and the box retries it; at once when the job persists
    # nothing, PERSIST-DISABLED). An EXIT so recorded is the job's end whatever the queue's word: done when it exited 0,
    # else failed; with no SUMMARY.md (the job stopped before it) summary says "no summary (job ...)", never
    # pending (audit w590a: the lane kept such a job pending, and `wait` with it, until the queue's word). (cpc1-0001,
    # 2026-12-21: `summary` said pending (running) for two hours after the job's end.)
    local endrc
    endrc=$(sed -n 's/^JOBEND \([0-9][0-9]*\)$/\1/p' "$f" | tail -n 1)
    case "${st:-unknown}" in
        queued|starting|running|unknown|'')
            if [ -n "$endrc" ]; then
                if [ "$endrc" = 0 ]; then st=done; else st=failed; fi
            fi ;;
    esac
    case "${st:-unknown}" in
        queued|starting|running|unknown|'') echo "RESULT $id ${head:-?}: pending (${st:-no answer from the box})"; exit 2 ;;
    esac
    local part label v
    for part in compile native tools adapters; do
        case "$part" in compile) label="COMPILE" ;; native) label="NATIVE " ;; tools) label="TOOLS  " ;; adapters) label="ADAPTERS" ;; esac
        v=$(sed -n "s/^verdict $part: //p" "$f" | sed -n 1p)
        echo "$label $id ${head:-?}: ${v:-not in this summary (a job script from before the per-part verdicts; read the parts above)}"
    done
    if [ -z "$res" ]; then
        # a summary from before the not-run line (or none): green only if line 3 says 0 failed and 0 missing/not run
        if grep -qE '^checks: [1-9][0-9]* +passed: [0-9]+ +failed: 0( +not run: 0)? *$' "$f" && [ "$st" = done ]; then res=green
        elif grep -q '^checks: ' "$f"; then res="red: $(grep -m 1 '^checks: ' "$f")"
        else echo "RESULT $id ${head:-?}: no summary (job $st)"; exit 2; fi
    fi
    case "$res" in
        green) [ "$st" = done ] || res="red: job $st although its summary says green" ;;
    esac
    echo "RESULT $id ${head:-?}: $res (job $st)"
    [ "$res" = green ]
    exit $?
}

cmd="${1:-}"; shift || true
case "$cmd" in up|tools|down|restore)
    [ "${MOJOLEARN_ORCHESTRATOR:-0}" = 1 ] || die "only the orchestrator provisions or changes the box: '$cmd' needs MOJOLEARN_ORCHESTRATOR=1. A lane may only 'check' on a box that is up." ;;
esac
case "$cmd" in
up)
    minutes=${1:-120}; [ $# -le 1 ] || die "up [minutes]: unexpected '$*'"
    [[ "$minutes" =~ ^[1-9][0-9]*$ ]] && [ "$minutes" -le 240 ] || die "up [minutes]: 1..240 (the fixed watchdog until the queue's lease takes over)"
    tools_sha=$(git -C "$ROOT" rev-parse --verify "${CPC_TOOLS_REF:-HEAD}^{commit}") || die "no commit ${CPC_TOOLS_REF:-HEAD} for the tools tree"
    [ -n "$(git -C "$ROOT" branch -r --contains "$tools_sha" 2> /dev/null | head -n 1)" ] || [ "${CPC_ALLOW_UNPUSHED:-0}" = 1 ] \
        || die "the tools tree $tools_sha is not on any pushed branch (push it, or CPC_TOOLS_REF=<pushed sha>); nothing rented"
    [ "$NO_API" = 1 ] || load_key || die "no RunPod key (~/.mojolearn_runpod_key, mode 600)"
    # the account cap (tools/rent_guard.sh, every pod on the shared account) before any provider call; dev_pod.sh
    # checks it again before each create attempt
    if [ "$NO_API" != 1 ] || [ -n "${MOJOLEARN_RENT_GUARD_TEST_PODS:-}" ]; then
        bash "$ROOT/tools/rent_guard.sh" || die "tools/rent_guard.sh refused (above); nothing rented"
    fi
    up_lock
    reconcile
    [ ! -f "$STATE_ROOT/$CPC_KEY/state.env" ] || { pod_env "$CPC_KEY"; say "the CPU check box is already up ($POD_ID, $GPU, \$$COST_HR/hr); nothing rented"; exit 0; }
    pick_instance
    say "instance: $PICK_VCPU vCPU of flavors $PICK_FLAVORS (first is preferred), from $PICK_FROM; at least $CPC_MIN_VCPU vCPU and $CPC_MIN_RAM_PER_VCPU GB a vCPU"
    if [ "${MOJOLEARN_CPC_PRINT_REQUEST:-0}" = 1 ]; then
        python3 "$ROOT/tools/runpod_gpu_request.py" cpu "$TMPD/req.json" "mojolearn-dev-$CPC_KEY-print" \
            "${MOJOLEARN_DEVPOD_CPU_IMAGE:-runpod/base:1.3.1-ubuntu2204}" "$PICK_FLAVORS" "$PICK_VCPU" "$CPC_DISK_GB" || exit 1
        echo "request: $(tr -d '\n ' < "$TMPD/req.json")"; exit 0
    fi
    bal=$(balance); [ -n "$bal" ] || die "could not read the RunPod balance; nothing rented"
    awk -v b="$bal" -v m="$CPC_MIN_BALANCE" 'BEGIN{exit !(b >= m)}' \
        || die "RunPod balance is \$$bal, under \$$CPC_MIN_BALANCE (CPC_MIN_BALANCE); nothing rented"
    say "RunPod balance \$$bal; CREATE: MOJOLEARN_DEVPOD_VIA_CENTRAL=1 MOJOLEARN_DEVPOD_CPU_FLAVORS=$PICK_FLAVORS MOJOLEARN_DEVPOD_CPU_VCPU=$PICK_VCPU" \
        "MOJOLEARN_DEVPOD_DISK_GB=$CPC_DISK_GB $DEVPOD up $CPC_KEY $minutes --vendor cpu --base ${tools_sha:0:10}"
    mkdir -p "$NVC_HOME/restoring"; echo $$ > "$NVC_HOME/restoring/$CPC_KEY"   # (wait_restored: before a check can see the box)
    MOJOLEARN_DEVPOD_VIA_CENTRAL=1 MOJOLEARN_DEVPOD_CPU_FLAVORS="$PICK_FLAVORS" MOJOLEARN_DEVPOD_CPU_VCPU="$PICK_VCPU" \
        MOJOLEARN_DEVPOD_DISK_GB="$CPC_DISK_GB" "$DEVPOD" up "$CPC_KEY" "$minutes" --vendor cpu --base "$tools_sha" \
        || die "dev_pod up --vendor cpu failed (above)"
    # the queue (CPC_SLOTS concurrent checks) and its idle lease, the Mac watcher: nvidia_central.sh's install
    ( install_pod "$CPC_KEY" ) || { say "install failed; deleting the box"; MOJOLEARN_NVC_DOWN=1 "$DEVPOD" down "$CPC_KEY"; exit 1; }
    pod_env "$CPC_KEY"
    # dev_pod up seeds the tools tree's index only (a sync checks a lane's tree out); the box runs the job from files
    "$DEVPOD" seed "$CPC_KEY" "$tools_sha" /root/mojolearn --checkout || die "could not check the tools tree out at $tools_sha"
    BOX_TIMEOUT=900 box "set -e; mkdir -p $CPC_HOME_BOX; ln -sfn /root/mojolearn /root/mojolearn-$CPC_LANE
command -v /usr/bin/time > /dev/null || { export DEBIAN_FRONTEND=noninteractive; apt-get update -qq > /dev/null && apt-get install -y -qq time > /dev/null; }
git config --global --add safe.directory '*'
echo BOX nproc=\$(nproc) mem_gib=\$(awk '/MemTotal/ {print int(\$2/1048576)}' /proc/meminfo) cpu=\"\$(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')\"" \
        < /dev/null > "$TMPD/box.txt" 2>&1 || { cat "$TMPD/box.txt" >&2; die "box setup failed; the box is up (tools/cpu_central.sh down to delete it)"; }
    mkdir -p "$NVC_HOME/lanes/$CPC_LANE"; echo "$CPC_KEY" > "$NVC_HOME/lanes/$CPC_LANE/pod"
    restore_ship || say "restore from R2 failed (above); the box starts cold"   # WHAT A LOST BOX TAKES WITH IT
    rm -f "$NVC_HOME/restoring/$CPC_KEY"
    boxline=$(grep '^BOX ' "$TMPD/box.txt" | tail -n 1)
    per=$(awk -v c="$COST_HR" -v n="$(printf '%s' "$boxline" | sed -n 's/.*nproc=\([0-9]*\).*/\1/p')" 'BEGIN{if (c+0 > 0 && n+0 > 0) printf "%.4f", c/n; else print "?"}')
    slots=$(BOX_TIMEOUT=60 box "cat $QD/slots" < /dev/null 2> /dev/null | tr -dc 0-9 || true)
    say "UP: $CPC_KEY pod $POD_ID: $GPU, \$$COST_HR/hr (\$$per per vCPU-hour); ${boxline#BOX }; ${slots:-?} check slots (85 percent of memory / $CPC_GIB_PER_SLOT GiB${CPC_SLOTS:+; pinned CPC_SLOTS=$CPC_SLOTS}); deletes itself $CPC_IDLE_MIN idle minutes after its last check"
    say "check a commit: tools/cpu_central.sh check <sha> [affected (default)|native|tools|all]; then tools/cpu_central.sh summary <id> (exit 0 = green)"
    ;;
check)
    sha_in=${1:?check <sha> [affected|main|release [--all]|compile|native|tools|all] [--since SHA] [--filter GLOBS] [--cap MIN] [--timeout S] [--record-references] [--fast-pass]}; shift
    suite=all; tier=affected
    case "${1:-}" in
        native|tools|all) suite=$1; tier=suite; shift ;;
        affected|main|release) tier=$1; shift ;;
        # THE STAGE ORDER (tools/ops/cpu_box_checks_job.sh, lane w590): the library units only, then stop
        compile) tier=compile; shift ;;
    esac
    [ "$tier" != release ] || [ "${MOJOLEARN_ORCHESTRATOR:-0}" = 1 ] \
        || die "check <sha> release is the release's one strict run: MOJOLEARN_ORCHESTRATOR=1 (AGENTS.md RELEASE-ONLY WORK)"
    jenv=(--env "CPU_CHECK_TIER=$tier"); cap=$NVC_CAP_MIN; cap_given=0; recording=0; filtered=0; targets=''; fast_pass=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --targets)
                # ONE BOX PER TARGET (tools/ops/cpu_box_checks_job.sh CPU_CHECK_TARGETS): the libraries this job builds
                [[ "${2:-}" =~ ^(host|sm_80|gfx942)(,(host|sm_80|gfx942))*$ ]] || die "--targets host,sm_80,gfx942 (any of them, comma separated)"
                [[ ",$2," == *,host,* ]] || [ "$tier" = compile ] || die "--targets $2 has no host: only the compile tier builds GPU-target libraries alone (the checks need the host library)"
                [ "$tier" != suite ] || die "--targets is for a tier (compile, affected, main or release)"
                targets=$2; jenv+=(--env "CPU_CHECK_TARGETS=$2"); shift 2 ;;
            --since)
                [ "$tier" = affected ] || die "--since is for the affected tier"
                s=$(git -C "$ROOT" rev-parse --verify -q "${2:?--since SHA}^{commit}") || die "no commit $2 in this checkout"
                jenv+=(--env "CPU_CHECK_SINCE=$s"); shift 2 ;;
            --filter)
                # comma separated globs over check names; `*` travels as `%` (tools/ops/native_checks_report.py
                # `select` reads it back). Checked here with the submit's own rule, before any box is touched.
                f="${2:?--filter GLOBS}"; f="NC_FILTER=${f//\*/%}"
                env_kv_ok "$f" || die "--filter ${2}: globs of letters, digits and _ . , : / @ + = - * only (no spaces or quotes)"
                filtered=1; jenv+=(--env "$f"); shift 2 ;;
            --timeout) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--timeout S"; jenv+=(--env "NC_TIMEOUT=$2"); shift 2 ;;
            --record-references)
                # THE RECORDED REFERENCE of the release checks (tests/native/release_common.mojo): the CPU column's
                # recording run, MOJOLEARN_RELEASE_RECORD=1 in the job's environment; each named check writes its
                # reference into its results (native/logs/<check>.kept/<name>.tsv) and ends red, "RECORDED"
                recording=1; jenv+=(--env "MOJOLEARN_RELEASE_RECORD=1"); shift ;;
            --cap) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--cap MIN"; cap=$2; cap_given=1; shift 2 ;;
            --all)
                # the operator's word that the release carries nothing (every row really runs, every unit rebuilt)
                [ "$tier" = release ] || die "--all is for the release tier"
                jenv+=(--env "CPU_CHECK_ALL=1"); shift ;;
            --fast-pass)
                # THE PRE-FREEZE GPU PASS's inputs (lane w503; tools/ops/cpu_box_checks_job.sh THE FAST CHECKS'
                # PROGRAMS): the fast programs compiled whatever the change, the fast and CPU libraries packed
                [ "$tier" != suite ] && [ "$tier" != compile ] || die "--fast-pass is for a tier (affected, main or release)"
                fast_pass=1; jenv+=(--env "CPU_CHECK_FAST_PASS=1"); shift ;;
            *) die "check <sha> [affected|main|release [--all]|compile|native|tools|all] [--since SHA] [--filter GLOBS] [--cap MIN] [--timeout S] [--record-references] [--fast-pass] [--targets T,..]: unexpected '$1'" ;;
        esac
    done
    # a recording run is the orchestrator's, of the native suite, for the checks it names: never a tier's run (the
    # release tier compares and records nothing; a tier would write its rows into the evidence table)
    [ "$recording" = 0 ] || { [ "${MOJOLEARN_ORCHESTRATOR:-0}" = 1 ] && [ "$tier" = suite ] && [ "$suite" = native ] \
        && [ "$filtered" = 1 ]; } \
        || die "--record-references: MOJOLEARN_ORCHESTRATOR=1 check <sha> native --filter <release checks> --record-references"
    [ "$tier" != compile ] || [ "$filtered" = 0 ] || die "--filter is for checks; the compile tier compiles the library units only"
    sha=$(git -C "$ROOT" rev-parse --verify -q "$sha_in^{commit}") || die "no commit $sha_in in this checkout (fetch it first)"
    choose_box
    need_box
    wait_restored
    # the flavor the box was rented as (its state's GPU field, `cpu cpu3m 32 vCPU 256 GB`), for the job's SUMMARY
    # (tools/ops/cpu_box_checks_job.sh: the picker's fallback flavor runs the same job slower); spaces as `_` so the job
    # line carries it (env_kv_ok)
    jenv+=(--env "CPU_BOX_FLAVOR=$(printf '%s' "${GPU:-}" | tr -c 'A-Za-z0-9_.,:/@+=%-' '_')")
    # THE CAP FROM THE PLAN (lane w645): never the fixed CPC_CAP_MIN for a library rebuild; --cap MIN overrides
    if [ "$cap_given" = 0 ]; then
        plan_cap "$sha" "$tier" "$targets" "$fast_pass"
        [ -z "$PLAN_CAP" ] || cap=$PLAN_CAP
    fi
    # the commit into the box's source repo (dev_pod.sh seed: GitHub first, else shipped from this checkout); one seed
    # at a time, the repo's index is shared
    t0=$(date +%s)
    until mkdir "$NVC_HOME/seed.lock" 2> /dev/null; do
        [ $(( $(date +%s) - t0 )) -lt 600 ] || die "another check holds $NVC_HOME/seed.lock for 10 minutes"
        sleep 2
    done
    trap 'rmdir "$NVC_HOME/seed.lock" 2> /dev/null || true; rm -rf "$TMPD"' EXIT
    "$DEVPOD" seed "$CPC_KEY" "$sha" "$CPC_HOME_BOX/src" > "$TMPD/seed.log" 2>&1 || { cat "$TMPD/seed.log" >&2; die "could not seed $sha on the box"; }
    rmdir "$NVC_HOME/seed.lock" 2> /dev/null || true
    id=$(central_submit "$CPC_LANE" --cap "$cap" --note "check ${sha:0:10} $suite $tier" --env "CPU_CHECK_SHA=$sha" \
        --env "CPU_CHECK_SUITE=$suite" ${jenv[@]+"${jenv[@]}"} tools/ops/cpu_box_checks_job.sh)
    # the job's R2 tag: the newest persisted job record naming this id (box_persist_lib.sh bp_note_job)
    tag=''
    hits=$(grep -lF "$id	$CPC_LANE	" "${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}"/*/job.txt 2> /dev/null || true)
    # shellcheck disable=SC2086
    [ -z "$hits" ] || tag=$(basename "$(dirname "$(ls -t $hits | head -n 1)")")
    echo "$id"
    say "queued $id on $CPC_KEY: ${sha:0:10} $suite tier $tier${tag:+; results tag $tag (tools/box_persist.py fetch --tag $tag)}; decide on: tools/cpu_central.sh summary $id (its last line RESULT ...; exit 0 only when green)"
    case "$tier" in main|release) say "its evidence plan (rows really run, carried, the estimated wall time) is the job log's EVIDENCE lines: tools/cpu_central.sh log $id; green, tools/cpu_central.sh evidence $id writes docs/tests/latest/" ;; esac
    ;;
evidence)
    # THE REPOSITORY COPY of a green main or release job (lane w26-evidence; tools/ops/verdict_table.py write): the job
    # must be green (summary exit 0), its results are fetched from R2, and docs/tests/latest/ is written only when every
    # row of its sha is present, of its key and passed; otherwise nothing is written and every such row is named
    id=${1:?evidence <id> [--dest DIR]}; shift
    dest=""
    while [ $# -gt 0 ]; do
        case "$1" in --dest) dest=${2:?--dest DIR}; shift 2 ;; *) die "evidence <id> [--dest DIR]: unexpected '$1'" ;; esac
    done
    job_id "$id"
    bash "$0" summary "$CPC_KEY-$JOB_N" > "$TMPD/evidence-summary.out" 2>&1 \
        || { tail -n 3 "$TMPD/evidence-summary.out" >&2; die "$CPC_KEY-$JOB_N is not green: docs/tests/latest/ is not written"; }
    # a green compile tier is a compiled library, never a passed check (AGENTS.md "Compiles"; audit w590a): no row
    ! grep -q '^# CPU box checks [0-9a-f]* suite [a-z]* tier compile' "$TMPD/evidence-summary.out" \
        || die "$CPC_KEY-$JOB_N is a compile tier job: it ran no check, so it records no evidence (docs/tests/latest/ is not written)"
    hits=$(grep -lF "$CPC_KEY-$JOB_N	$CPC_LANE	" "${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}"/*/job.txt 2> /dev/null || true)
    # shellcheck disable=SC2086
    [ -n "$hits" ] || die "no persisted job record names $CPC_KEY-$JOB_N (its R2 tag is unknown)"
    tag=$(basename "$(dirname "$(ls -t $hits | head -n 1)")")
    dest=${dest:-$HOME/mojolearn-evidence/verdict-runs/$tag}
    python3 "$ROOT/tools/box_persist.py" fetch --tag "$tag" --dest "$dest" --extract > "$TMPD/evidence-fetch.log" 2>&1 \
        || { tail -n 5 "$TMPD/evidence-fetch.log" >&2; die "could not fetch $tag into $dest"; }
    python3 "$ROOT/tools/ops/verdict_table.py" --repo "$ROOT" write --run "$dest"
    ;;
build)
    # THE RELEASE BUILD of the C library and the Python adapter's Linux wheels (lane old-python-release, 2026-12-08):
    # tools/ops/capi_release_build_job.sh on the box, persisted to R2 like a check. ORCHESTRATOR ONLY (it is the
    # release's build: tools/release_capi.py build calls it).
    [ "${MOJOLEARN_ORCHESTRATOR:-0}" = 1 ] || die "build is the release's: MOJOLEARN_ORCHESTRATOR=1 (tools/release_capi.py build)"
    sha_in=${1:?build <sha> [--targets T,..] [--modes M,..] [--version V] [--no-pack] [--full-verify] [--strict] [--record-all] [--records-r2 FILE] [--single] [--runtime-as-supplied] [--cap MIN]}; shift
    jenv=(); cap=$NVC_CAP_MIN
    while [ $# -gt 0 ]; do
        case "$1" in
            --targets) [[ "${2:-}" =~ ^[a-z0-9_,]+$ ]] || die "--targets host,sm_80,sm_89,gfx942"; jenv+=(--env "CAPI_TARGETS=$2"); shift 2 ;;
            --modes) [[ "${2:-}" =~ ^[a-z,]+$ ]] || die "--modes identical,fast"; jenv+=(--env "CAPI_MODES=$2"); shift 2 ;;
            --version) [[ "${2:-}" =~ ^[0-9A-Za-z.]+$ ]] || die "--version X.Y.Z"; jenv+=(--env "CAPI_VERSION=$2"); shift 2 ;;
            --no-pack) jenv+=(--env "CAPI_PACK=0"); shift ;;
            --full-verify) jenv+=(--env "CAPI_VERIFY=full"); shift ;;
            # lane w19-core: the release's strict verify word (MOJOLEARN_VERIFY_STRICT=1 in the job); without it the
            # build is lenient (a stale reference is record owed, never a failure). tools/release_capi.py passes it
            --strict) jenv+=(--env "CAPI_VERIFY_STRICT=1"); shift ;;
            # lane changed-only: the CPU column takes no unit from a prior record (tools/release_capi.py --record-all)
            --record-all) jenv+=(--env "CAPI_RECORD_ALL=1"); shift ;;
            # lane w504 (audit w504a): the CPU column's records of this version in R2. FILE is the 0600 map file
            # `tools/column_records.py r2-map --version V --column cpu --out FILE` wrote on this Mac; central_submit
            # stages it beside the job (0600, over ssh stdin) and the job gets only its path (CORE_RECORDS_R2): no
            # presigned link is ever in an argument, a job line or an environment value
            --records-r2) [ -f "${2:-}" ] || die "--records-r2 FILE (the map file tools/column_records.py r2-map wrote)"
                          jenv+=(--records-r2 "$2"); shift 2 ;;
            # lane reuse-probe: the one-compile library of before, for comparison only (the job refuses it with
            # --full-verify: a release ships the split library)
            --single) jenv+=(--env "CAPI_FORM=single"); shift ;;
            # an experiment build, never released: the runtime libraries as supplied (tools/ops/runtime_supplied.py)
            --runtime-as-supplied) jenv+=(--env "CAPI_RUNTIME_AS_SUPPLIED=1"); shift ;;
            # the same files in a release's wheels: the release tool passes it when its own switch says so
            --runtime-as-supplied=release) jenv+=(--env "CAPI_RUNTIME_AS_SUPPLIED=release"); shift ;;
            --cap) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--cap MIN"; cap=$2; shift 2 ;;
            *) die "build <sha> [--targets T,..] [--modes M,..] [--version V] [--no-pack] [--full-verify] [--strict] [--record-all] [--records-r2 FILE] [--single] [--runtime-as-supplied] [--cap MIN]: unexpected '$1'" ;;
        esac
    done
    sha=$(git -C "$ROOT" rev-parse --verify -q "$sha_in^{commit}") || die "no commit $sha_in in this checkout (fetch it first)"
    choose_box
    need_box
    t0=$(date +%s)
    until mkdir "$NVC_HOME/seed.lock" 2> /dev/null; do
        [ $(( $(date +%s) - t0 )) -lt 600 ] || die "another job holds $NVC_HOME/seed.lock for 10 minutes"
        sleep 2
    done
    trap 'rmdir "$NVC_HOME/seed.lock" 2> /dev/null || true; rm -rf "$TMPD"' EXIT
    "$DEVPOD" seed "$CPC_KEY" "$sha" "$CPC_HOME_BOX/src" > "$TMPD/seed.log" 2>&1 || { cat "$TMPD/seed.log" >&2; die "could not seed $sha on the box"; }
    rmdir "$NVC_HOME/seed.lock" 2> /dev/null || true
    id=$(central_submit "$CPC_LANE" --cap "$cap" --note "capi build ${sha:0:10}" --env "CAPI_SHA=$sha" \
        ${jenv[@]+"${jenv[@]}"} tools/ops/capi_release_build_job.sh)
    tag=''
    hits=$(grep -lF "$id	$CPC_LANE	" "${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}"/*/job.txt 2> /dev/null || true)
    # shellcheck disable=SC2086
    [ -z "$hits" ] || tag=$(basename "$(dirname "$(ls -t $hits | head -n 1)")")
    echo "$id"
    say "queued $id on $CPC_KEY: capi build ${sha:0:10}${tag:+; results tag $tag (tools/box_persist.py fetch --tag $tag)}; decide on: tools/cpu_central.sh summary $id"
    ;;
census)
    # THE CONTRACTION CENSUS (lane w77-census, 2026-12-14): tools/ops/contraction_census_job.sh on the box, persisted to
    # R2 like a check; a tool run the orchestrator asks for, never a gate of a round. The job runs the census from the
    # seeded commit's own tree (it stages the tree it lives in), so <sha> must hold tools/ops/contraction_census.py;
    # the job script itself runs from the box's tools tree (`tools <sha>` moves it).
    [ "${MOJOLEARN_ORCHESTRATOR:-0}" = 1 ] || die "census is the orchestrator's: MOJOLEARN_ORCHESTRATOR=1"
    sha_in=${1:?census <sha> [--targets T,..] [--only U,..] [--debug] [--keep] [--cap MIN]}; shift
    jenv=(); cap=$NVC_CAP_MIN
    while [ $# -gt 0 ]; do
        case "$1" in
            --targets) [[ "${2:-}" =~ ^[a-z0-9_,]+$ ]] || die "--targets host,sm_80,sm_89,gfx942"; jenv+=(--env "CENSUS_TARGETS=$2"); shift 2 ;;
            --only) [[ "${2:-}" =~ ^[a-z,]+$ ]] || die "--only unit,unit"; jenv+=(--env "CENSUS_ONLY=$2"); shift 2 ;;
            --debug) jenv+=(--env "CENSUS_DEBUG=1"); shift ;;
            --keep) jenv+=(--env "CENSUS_KEEP=1"); shift ;;
            --cap) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--cap MIN"; cap=$2; shift 2 ;;
            *) die "census <sha> [--targets T,..] [--only U,..] [--debug] [--keep] [--cap MIN]: unexpected '$1'" ;;
        esac
    done
    sha=$(git -C "$ROOT" rev-parse --verify -q "$sha_in^{commit}") || die "no commit $sha_in in this checkout (fetch it first)"
    git -C "$ROOT" cat-file -e "$sha:tools/ops/contraction_census.py" 2> /dev/null \
        || die "$sha_in has no tools/ops/contraction_census.py (the census runs from the commit's own tree)"
    choose_box
    need_box
    t0=$(date +%s)
    until mkdir "$NVC_HOME/seed.lock" 2> /dev/null; do
        [ $(( $(date +%s) - t0 )) -lt 600 ] || die "another job holds $NVC_HOME/seed.lock for 10 minutes"
        sleep 2
    done
    trap 'rmdir "$NVC_HOME/seed.lock" 2> /dev/null || true; rm -rf "$TMPD"' EXIT
    "$DEVPOD" seed "$CPC_KEY" "$sha" "$CPC_HOME_BOX/src" > "$TMPD/seed.log" 2>&1 || { cat "$TMPD/seed.log" >&2; die "could not seed $sha on the box"; }
    rmdir "$NVC_HOME/seed.lock" 2> /dev/null || true
    id=$(central_submit "$CPC_LANE" --cap "$cap" --note "contraction census ${sha:0:10}" --env "CENSUS_SHA=$sha" \
        ${jenv[@]+"${jenv[@]}"} tools/ops/contraction_census_job.sh)
    echo "$id"
    say "queued $id on $CPC_KEY: contraction census ${sha:0:10}; decide on: tools/cpu_central.sh summary $id"
    ;;
status)
    if [ -n "${1:-}" ]; then job_id "$1"; need_box --lost "$JOB_N"; box "$NVQ status $(sq "$JOB_N")" < /dev/null; exit; fi
    boxes=$CPC_KEY
    if [ -z "${CPC_BOX:-}" ]; then reconcile; boxes=$(live_pods | tr '\n' ' '); [ -n "${boxes// /}" ] || boxes=$CPC_KEY; fi
    for k in $boxes; do
        set_box "$k"; need_box --lost
        echo "== $CPC_KEY: pod $POD_ID, $GPU, \$$COST_HR/hr, ssh $SSH_TARGET"
        echo "watcher: $(tail -1 "$(ls -d "$STATE_ROOT/$CPC_KEY"/watch-* 2>/dev/null | tail -1)/watch.log" 2>/dev/null || echo none)"
        BOX_TIMEOUT=120 box "$NVQ lease-check; echo nproc=\$(nproc) load=\$(cut -d' ' -f1-3 /proc/loadavg) mem_avail_gib=\$(awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo) slots=\$(cat $QD/slots 2> /dev/null); $NVQ queue" < /dev/null || echo "(no answer from $CPC_KEY)"
        # each running job's current busy line and why its waiting units wait (lane w670: AGENTS.md "every report states
        # busy cores of total"; tools/ops/box_mem_sched.sh WHY EACH UNIT WAITS): its log's last BUSY line, and the
        # BELOW 80% lines of that same minute
        cat > "$TMPD/busy.sh" <<'BUSY_EOF'
for j in "$1"/*/; do
    [ "$(cat "$j/status" 2> /dev/null)" = running ] && [ -f "$j/log" ] || continue
    line=$(grep -a -n ' BUSY [0-9.?]* of [0-9]* cores' "$j/log" | tail -n 1)
    [ -n "$line" ] || { echo "job $(basename "$j"): no BUSY line yet"; continue; }
    echo "job $(basename "$j"): ${line#*:}" | cut -c1-300
    tail -n +"${line%%:*}" "$j/log" | grep -a 'BELOW 80%' | head -n 14 | cut -c1-300 | sed 's/^/    /'
done
BUSY_EOF
        BOX_TIMEOUT=120 box "bash -s -- $(sq "$QD")" < "$TMPD/busy.sh" 2> /dev/null || echo "(no busy line from $CPC_KEY)"
    done
    ;;
log)
    job_id "${1:?log <id> [N]}"; nl="${2:-40}"; [[ "$nl" =~ ^[0-9]+$ ]] || die "N is a line count"
    need_box --lost "$JOB_N"; box "tail -n $nl $QD/$JOB_N/log" < /dev/null
    ;;
summary)
    job_id "${1:?summary <id>}"; need_box --lost "$JOB_N"
    # the job's results dir is named in its note ([persist <tag>: <script> -> <dir>], job.env written with %q)
    cat > "$TMPD/summary.sh" <<'SUMMARY_EOF'
j=$1/$2
d=$( (. "$j/job.env"; printf '%s\n' "$NOTE") | sed -n 's/.*-> \(.*\)\]$/\1/p' | head -n 1)
st=$(cat "$j/status" 2> /dev/null)
if [ -n "$d" ] && [ -f "$d/SUMMARY.md" ]; then cat "$d/SUMMARY.md"
else echo "no SUMMARY.md yet in ${d:-?} (job ${st:-?})"; tail -n 5 "$j/log"; fi
echo "JOBSTATUS ${st:-unknown}"
[ -z "$d" ] || awk '/ PERSIST-DISABLED /{off=1} / EXIT rc=[0-9]+$/{rc=$NF; sub(/^rc=/, "", rc); up=0; next}
    rc != "" && (/ UPLOADED .*label=final( |$)/ || / KEPT-ACTIVE /){up=1}
    END{if (rc != "" && (up || off)) print "JOBEND " rc}' "$d/persist.log" 2> /dev/null
SUMMARY_EOF
    box "bash -s -- $(sq "$QD") $(sq "$JOB_N")" < "$TMPD/summary.sh" > "$TMPD/summary.out" 2>&1 || true
    grep -v -E '^JOB(STATUS|END) ' "$TMPD/summary.out" || true
    # no end seen on the box (no answer, or the queue and the wrapper both still say running): R2's final manifest,
    # the job's own end, decides when it is there (r2_final); otherwise summary_verdict says pending
    st_now=$(sed -n 's/^JOBSTATUS //p' "$TMPD/summary.out" | tail -n 1)
    if ! grep -q '^JOBEND ' "$TMPD/summary.out"; then
        case "${st_now:-unknown}" in
            queued|starting|running|unknown) r2_final "$JOB_N" "$(job_tag "$JOB_N")" "the box's queue says ${st_now:-nothing}" || true ;;
        esac
        # WHAT A KILLED JOB KEEPS (audit w670a): round 6's job wrote its red SUMMARY.md on TERM, `wait` ended on it at
        # once, and the results were fetched and the box deleted (08:13-08:14Z) before the persist wrapper's final
        # upload had landed: the fetch took the 07:53 periodic bundle (manifest state=running), with build-cpu's last
        # 20 minutes and every record of the box missing. The box answered with a summary and no final upload yet: said
        # here, and `wait` goes on until it lands (CPC_WAIT_FINAL_S)
        if grep -q '^result: ' "$TMPD/summary.out"; then
            echo "FINAL-UPLOAD pending: the job's summary is written, its final upload has not landed yet (persist.log); wait goes on for it, fetch and down after it"
        fi
    fi
    summary_verdict "$CPC_KEY-$JOB_N" "$TMPD/summary.out"
    ;;
wait)
    # THE ORCHESTRATOR'S ONE WATCHER (lane w590, 2026-12-21): blocks until the job's verdict is final, with one cheap
    # check a minute (CPC_WAIT_SECONDS: one `summary`, which is one ssh read of the box, the RunPod GET of `reconcile`
    # and, while no end is seen there, one R2 listing; nothing that rents or bills), then prints summary's whole output
    # once and exits with summary's code. It goes on only while summary says PENDING (its RESULT line `: pending (`);
    # any other answer ends it: green 0, red 1, a job ended with no summary or a deleted box whose job had left its
    # queue 2 (lost_box), a box that is gone or not up 1 (audit w590a: the lane went on at every exit 2, so a deleted box
    # whose job had ended without a final manifest in R2 was polled for 12 hours). `--max-minutes M` (default: the job's
    # own cap + 30, below) ends it with exit 2 and the last pending line.
    # THE WATCHER FOLLOWS THE JOB'S CAP (lane w645, 2026-12-23): round 5's first watcher gave up while the compile still
    # ran. Without --max-minutes the limit is 30 minutes past the job's own cap (job_cap_min: the submit cap raised by
    # the job's plan), read when the wait starts and every 10 minutes (one more ssh read), counted from THE JOB'S START
    # (job_cap_min's seconds since the runner started it; audit w645a: was the wait's start, which is after the job's
    # only while the job is not queued behind another), and from now while it is still queued (read again until it
    # starts): the watcher ends after the job's deadline, never before it. A box that does not answer: 720 minutes from
    # the wait's start (the queue's plan_max_cap).
    job_id "${1:?wait <id> [--max-minutes M]}"; shift
    maxm=''
    case "${1:-}" in --max-minutes) [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--max-minutes M"; maxm=$2 ;; '') ;; *) die "wait <id> [--max-minutes M]" ;; esac
    every=${CPC_WAIT_SECONDS:-60}; t0=$(date +%s); follow=0; read_at=0
    if [ -z "$maxm" ]; then follow=1; maxm=720; fi
    end_at=$(( t0 + maxm * 60 ))
    while :; do
        if [ "$follow" = 1 ] && [ $(( $(date +%s) - read_at )) -ge "${CPC_WAIT_CAP_READ_S:-600}" ]; then
            read_at=$(date +%s)
            jc=$( (need_box > /dev/null 2>&1 && job_cap_min "$JOB_N") 2> /dev/null || true)
            # shellcheck disable=SC2086
            set -- $jc
            if [[ "${1:-}" =~ ^[1-9][0-9]*$ ]]; then
                ran=${2:--}; [[ "$ran" =~ ^[0-9]+$ ]] || ran=0   # queued: its deadline counts from no earlier than now
                new_end=$(( read_at - ran + ( $1 + 30 ) * 60 ))
                [ "$new_end" = "$end_at" ] || say "wait: the job's cap is $1 min$([ "${2:-}" = - ] && echo " (queued)"): waiting until $(utc_of "$new_end")"
                end_at=$new_end
            fi
        fi
        rc=0; bash "$ROOT/tools/cpu_central.sh" summary "$CPC_KEY-$JOB_N" > "$TMPD/wait.out" 2>&1 || rc=$?
        if [ "$rc" != 2 ] || ! grep -q '^RESULT .*: pending (' "$TMPD/wait.out" \
                || [ "$(date +%s)" -ge "$end_at" ]; then
            # (audit w670a, summary's FINAL-UPLOAD line: a verdict whose final upload has not landed waits for it, at
            # most CPC_WAIT_FINAL_S, 600 s: the persist wrapper's final put is bounded at 300 s)
            if grep -q '^FINAL-UPLOAD pending' "$TMPD/wait.out"; then
                final_t0=${final_t0:-$(date +%s)}
                if [ $(( $(date +%s) - final_t0 )) -lt "${CPC_WAIT_FINAL_S:-600}" ]; then sleep "$every"; continue; fi
                say "wait: the final upload did not land within ${CPC_WAIT_FINAL_S:-600} s: fetch reads the newest periodic bundle; take the box down only with --force after reading it"
            fi
            cat "$TMPD/wait.out"; exit "$rc"
        fi
        sleep "$every"
    done
    ;;
cancel)
    job_id "${1:?cancel <id>}"; need_box --lost "$JOB_N"; box "$NVQ cancel $(sq "$CPC_LANE") $(sq "$JOB_N")" < /dev/null
    ;;
sh)
    [ $# -gt 0 ] || die "sh needs a command"
    need_box
    BOX_TIMEOUT=14400 box "$NVQ hold $(sq "export PATH=/root/.pixi/bin:\$PATH; cd /root/mojolearn && bash -c $(sq "$*")")"
    ;;
restore)
    # what `up` ships to a new box from R2 (WHAT A LOST BOX TAKES WITH IT); --dry-run: the pick only, no box
    case "${1:-}" in --dry-run) restore_pick; exit 0 ;; '') ;; *) die "restore [--dry-run]" ;; esac
    need_box; restore_ship
    ;;
tools)
    sha=$(git -C "$ROOT" rev-parse --verify -q "${1:?tools <sha>}^{commit}") || die "no commit $1 in this checkout"
    need_box
    "$DEVPOD" seed "$CPC_KEY" "$sha" /root/mojolearn --checkout
    ;;
down)
    force=0; for a in "$@"; do case "$a" in --force) force=1 ;; *) die "down [--force]" ;; esac; done
    [ "$NO_API" = 1 ] || load_key || die "no RunPod key"
    need_box
    busy=$(BOX_TIMEOUT=60 box "grep -lx queued $QD/[0-9]*/status 2>/dev/null | wc -l; grep -lE '^(starting|running)\$' $QD/[0-9]*/status 2>/dev/null | wc -l" < /dev/null | tr '\n' ' ' || true)
    set -- $busy
    if [ "${1:-0}" != 0 ] || [ "${2:-0}" != 0 ]; then
        [ $force = 1 ] || die "$CPC_KEY has ${1:-0} queued and ${2:-0} running check(s); it goes down by itself $CPC_IDLE_MIN min after they finish (or pass --force)"
    fi
    # WHAT A KILLED JOB KEEPS (audit w670a): every job still registered with the persist wrapper (its final upload not
    # landed: round 6's was deleted under it) uploads its final bundle first, bounded at 300 s, as the dead-man's own
    # teardown does (tools/deadman_lib.sh); a job whose final landed is not registered and costs nothing here
    BOX_TIMEOUT=420 box "[ ! -f /root/box-persist/bin/box_persist_run.sh ] || bash /root/box-persist/bin/box_persist_run.sh --flush-all 300" \
        < /dev/null 2>&1 | tail -n 3 || say "the final uploads could not be flushed (no answer from $CPC_KEY): the archive below still runs"
    # dev_pod.sh down: the logs and results home and to R2 first (tools/box_archive.sh), then the verified delete
    MOJOLEARN_NVC_DOWN=1 "$DEVPOD" down "$CPC_KEY"
    rm -f "$NVC_HOME/lanes/$CPC_LANE/pod"
    ;;
*) sed -n '2,/^# Tests (no rental)/p' "$0"; exit 2 ;;
esac
