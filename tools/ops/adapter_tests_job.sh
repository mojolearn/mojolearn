#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/adapter_tests_job.sh -- THE ADAPTERS' OWN TESTS over a built C library, on the box (lane cicd-eval,
# 2026-12-10). Until this script no gate ran any adapter's tests: the first run by hand (2026-12-10, round 5,
# ~/mojolearn-evidence/briefs-20261210/round5/adapters/) found seven adapters failing on first contact (C++ under
# -Werror, Python, Go's case reader, Rust's library path and abi10 deadlock, Julia's precompile, R's eval, Lean's
# comment). Run from the checkout under test (its working directory is the tree whose library was built):
#
#   MOJOLEARN_RESULTS_DIR=<dir> bash tools/ops/adapter_tests_job.sh
#
# THE ONE REPLAY (2026-12-14; Andrew: the forms test is the adapter test, and the Mojo adapter is treated as every
# other): this job runs the C program's replay of the conformance cases over the built library (c). Every language's
# end-to-end suite, the Mojo adapter's included, is deleted: each language adapter is tested by its forms test over
# the stub library (tools/ops/adapter_forms.sh, the laptop's), recorded as the forms rows of the evidence table
# (tools/ops/verdict_table.py forms).
#
#   env AT_ADAPTERS         comma list (default c): c
#       AT_LIB_DIR          the directory of libmojolearn_core.so (default <tree>/build/capi, where capi_build.sh writes)
#       AT_RUNTIME_LIB_DIR  the Mojo runtime libraries (default <tree>/.pixi/envs/default/lib)
#       AT_LIB_NAME         the column (default mojolearn_core, the CPU column; a GPU column on a GPU box)
#       AT_TOOLCHAINS       where the toolchains are installed ONCE and kept (default /root/.cache/mojolearn-toolchains;
#                           AGENTS.md "Keep caches"): Go, Rust (rustup), Julia, Lean (elan), each adapter's own
#                           package caches; R, Octave, CMake and the C++ compiler come from apt once
#       AT_TIMEOUT          seconds per adapter (default 3600); the adapter's whole process group is stopped after it
#       AT_BLOCKING         0 (default): THE GATE REPORTS. Each adapter's verdict is in SUMMARY.md and the job exits 0
#                           whatever the adapters did (red adapters are known on 2026-12-10). 1: any red adapter makes
#                           the job exit 1. HOW IT BECOMES BLOCKING: once a run shows every adapter green, the
#                           orchestrator sets AT_BLOCKING=1 where the job is called (tools/ops/capi_release_build_job.sh
#                           passes CAPI_ADAPTER_BLOCKING through), and later flips this default to 1 in the same
#                           commit that says so.
#       MOJOLEARN_VERIFY_UNITS  THE VERIFY'S SCOPE in the C smoke (src/capi/tests/smoke_verify.h; the Lean suite that
#                           read it too went 2026-12-14): unset or `all` every lane (the release, with
#                           MOJOLEARN_VERIFY_STRICT=1); a comma list of library units (tools/ops/capi_units.json) only
#                           their lanes; `none` no lane; the tamper check runs in every scope (lane w9-test-tiers: the
#                           affected tier passes the units it rebuilt, tools/ops/cpu_box_checks_job.sh)
#       MOJOLEARN_VERIFY_EACH   a comma list of units whose lanes the C smoke runs in a process of their own, recording
#                           which built libraries each opened (tools/ops/capi_smoke.sh; the release tier's stale units)
#       AT_CASES_DIR        THE CASE SCOPE (the affected tier, lane w11-release-gate: tools/ops/check_tiers.py cases):
#                           an adapter with <dir>/<adapter>.cases replays that copy of the case file (its MOJOLEARN_CASES,
#                           which every runner reads) and its scope is <dir>/scope.tsv's line; unset, or no file for an
#                           adapter: every case (`cases all`, the release's and the GitHub workflow's)
#       MOJOLEARN_RESULTS_DIR  results: SUMMARY.md (line 3 `adapters: N green: N red: N skipped: N`, line 4 `result:`;
#                           one line per adapter naming its case scope, `cases all` or `cases N of M records: why`),
#                           logs/<adapter>.log, rc/<adapter>, seconds/<adapter>, cases/<adapter>, toolchains.log,
#                           busy_cores.txt
#
# THE ADAPTERS AND WHAT EACH RUNS (the core's variables MOJOLEARN_CAPI_DIR / MOJOLEARN_LIB_DIR /
# MOJOLEARN_RUNTIME_LIB_DIR / MOJOLEARN_LIB_NAME exported to both):
#   c       tools/ops/capi_smoke.sh (the plain C smoke; it reads build/capi, so it is skipped for another AT_LIB_DIR)
#           (2026-12-14: the mojo unit is deleted: the C program's is the ONE replay of the conformance cases)
#
# PARALLEL PLAN (AGENTS.md hard rules). The unit is the one replay, in its own process group (GNU timeout leads it).
# The C smoke runs its two programs over the case file side by side, the estimator smoke as its parts, CAPI_SMOKE_JOBS
# processes at a time (tools/ops/capi_smoke.sh THE PARTS SIDE BY SIDE; lane w679: round 6's replay took 1,256 s at 1.6
# busy cores of 32). Busy cores of total are sampled into busy_cores.txt. No unit takes the box's build lock or a
# memory-ledger entry: none compiles the core.
set -u
TREE=$(pwd)
RES=${MOJOLEARN_RESULTS_DIR:?adapter_tests_job.sh needs MOJOLEARN_RESULTS_DIR (tools/box_persist_run.sh sets it)}
mkdir -p "$RES/logs" "$RES/rc" "$RES/seconds" "$RES/cases" && RES=$(cd "$RES" && pwd)
CASES_DIR=${AT_CASES_DIR:-}
[ -z "$CASES_DIR" ] || CASES_DIR=$(cd "$CASES_DIR" && pwd)
ADAPTERS=${AT_ADAPTERS:-c}
LIB_DIR=${AT_LIB_DIR:-$TREE/build/capi}
RT_DIR=${AT_RUNTIME_LIB_DIR:-$TREE/.pixi/envs/default/lib}
LIB_NAME=${AT_LIB_NAME:-mojolearn_core}
TIMEOUT=${AT_TIMEOUT:-3600}
BLOCKING=${AT_BLOCKING:-0}
# THE TOOLCHAINS (tools/ops/adapter_toolchains.sh, one copy with the forms tier; lane w32-tools-audit): TC, the pinned
# Go, Julia and Rust versions (audit cicd-eval, 2026-12-10: CACHED BY VERSION, each in a directory named by its version)
# shellcheck source=adapter_toolchains.sh
. "$(dirname "$0")/adapter_toolchains.sh"
at_toolchains_env
say() { echo "[$(date -u +%H:%M:%S) adapter-tests] $*"; }
[ -f "$TREE/src/capi/mojolearn_core.h" ] || { say "run from the checkout under test (no src/capi/mojolearn_core.h in $TREE)"; exit 2; }
[ -f "$LIB_DIR/lib$LIB_NAME.so" ] || [ -f "$LIB_DIR/lib$LIB_NAME.dylib" ] \
    || { say "no lib$LIB_NAME in $LIB_DIR (AT_LIB_DIR): build the library first"; exit 2; }
LIB_DIR=$(cd "$LIB_DIR" && pwd)
[ -d "$RT_DIR" ] && RT_DIR=$(cd "$RT_DIR" && pwd)
if [ -f "$TREE/tools/ops/box_cores_lib.sh" ] && [ -r /proc/meminfo ]; then
    # shellcheck source=box_cores_lib.sh
    . "$TREE/tools/ops/box_cores_lib.sh"
    CORES=$(alloc_cores)
else
    CORES=$(getconf _NPROCESSORS_ONLN 2> /dev/null || echo 1)
fi
START=$(date +%s)
# THE C REPLAY'S PARTS SIDE BY SIDE (lane w679; tools/ops/capi_smoke.sh CAPI_SMOKE_JOBS): as many part processes at once as
# the caller dealt this job (tools/ops/cpu_box_checks_job.sh passes its scheduler's count), else the allocation's cores;
# the laptop one (its one-heavy-job rule). A GPU COLUMN ONE (audit w679a): every part process of a GPU library opens the
# same device, and nothing measures a part's device memory, so N parts at once on one GPU are N device contexts and N
# working sets nobody reserved (and the dist_train part takes the devices it is given); the GPU replay is the release's,
# on a GPU box whose cores are not what it waits on. capi_smoke.sh refuses side-by-side parts for any target but host
# too, whatever the caller passes
case "$(uname -s)" in Darwin) smoke_jobs=1 ;; *) smoke_jobs=$CORES ;; esac
[ "$LIB_NAME" = mojolearn_core ] || smoke_jobs=1
export CAPI_SMOKE_JOBS=${CAPI_SMOKE_JOBS:-$smoke_jobs}
[ "$LIB_NAME" = mojolearn_core ] || CAPI_SMOKE_JOBS=1
mkdir -p "$TC"
export MOJOLEARN_CAPI_DIR="$TREE/src/capi" MOJOLEARN_LIB_DIR="$LIB_DIR" MOJOLEARN_RUNTIME_LIB_DIR="$RT_DIR"
export MOJOLEARN_LIB_NAME="$LIB_NAME"
wanted() { case ",$ADAPTERS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
say "tree $TREE ($(git -C "$TREE" rev-parse --short=12 HEAD 2> /dev/null)); library $LIB_DIR/lib$LIB_NAME; $CORES cores;" \
    "adapters $ADAPTERS; toolchains $TC; $([ "$BLOCKING" = 1 ] && echo BLOCKING || echo 'reporting (AT_BLOCKING=0)')"

# ---- toolchains, once (kept in $TC; a present toolchain is not installed again) ----
TCLOG="$RES/toolchains.log"
at_toolchains_install "$ADAPTERS" "$TCLOG"
say "toolchains ready in $(( $(date +%s) - START ))s (toolchains.log)"

# ---- the units ----
W="$RES.work"   # build trees outside the results (only logs and verdicts are persisted)
mkdir -p "$W"
unit_cmd() {  # <adapter>: the unit's shell command, run with cwd = the tree
    case "$1" in
        c)
            [ "$LIB_DIR" = "$TREE/build/capi" ] || { echo "echo 'SKIPPED: tools/ops/capi_smoke.sh reads build/capi, not $LIB_DIR'; exit 77"; return; }
            echo "bash tools/ops/capi_smoke.sh" ;;
        # (2026-12-14: the python, cpp, go, rust, julia, r, lean and matlab units, each language's end-to-end suite over
        # the built library, are deleted: their adapters' test is the forms test, tools/ops/adapter_forms.sh)
        # (2026-12-14, Andrew: the mojo unit, the Mojo adapter's replay over the built library
        # (src/mojo_api/tests/mojo_api_smoke.mojo), is deleted too: the Mojo adapter's test is its forms test, and the
        # C program's is the one replay of the conformance cases)
        *) echo "echo 'unknown adapter $1'; exit 2" ;;
    esac
}
SAMPLER=""
declare -F busy_sampler > /dev/null && SAMPLER=$(busy_sampler "$RES/busy_cores.txt" 30)
pids=()
IFS=, read -ra AS <<< "$ADAPTERS"
for a in "${AS[@]}"; do
    cmd=$(unit_cmd "$a")
    # the adapter's case scope (AT_CASES_DIR): its scoped copy of the case file, else every case
    cases_file=""; echo all > "$RES/cases/$a"
    if [ -n "$CASES_DIR" ] && [ -f "$CASES_DIR/$a.cases" ]; then
        cases_file="$CASES_DIR/$a.cases"
        awk -F '\t' -v a="$a" '$1 == a {print $2; exit}' "$CASES_DIR/scope.tsv" > "$RES/cases/$a" 2> /dev/null
        [ -s "$RES/cases/$a" ] || echo "a scoped copy ($cases_file)" > "$RES/cases/$a"
    fi
    (
        s=$(date +%s)
        [ -z "$cases_file" ] || export MOJOLEARN_CASES="$cases_file"
        # GNU timeout makes itself the leader of a new process group and stops the whole group at the deadline
        timeout -k 30 "$TIMEOUT" bash -c "$cmd" < /dev/null
        echo $? > "$RES/rc/$a"
        echo $(( $(date +%s) - s )) > "$RES/seconds/$a"
    ) > "$RES/logs/$a.log" 2>&1 &
    pids+=($!)
done
say "PARALLEL PLAN: ${#AS[@]} adapters at once, each its own process group; $CORES cores"
for p in "${pids[@]}"; do wait "$p"; done
[ -z "$SAMPLER" ] || kill "$SAMPLER" 2> /dev/null

# ONE COMPARABLE UNIT FOR EVERY ADAPTER (lane w50-tools): each runner process prints, at its end, one line
#   CONFORMANCE replayed <R> failed <F>
# for the shared conformance cases (member, function and estimator records of the one case file) it replayed on this
# column (a case of another column or a skipped one is not replayed) and how many of those failed (wave50-cross.md
# names the line each runner owes). The summary sums the lines over the C smoke's two programs (function_smoke,
# capi_smoke); a log that holds none is named as owing it. A part that failed has its last 30 lines in the log a second
# time, as CAPI_SMOKE_STOP lines (tools/ops/capi_smoke.sh): those copies are not counted (lane w1154: 3 failures of
# 22,902 cases were reported as 6 of 32,605).
replay_of() {  # <log>
    awk '!/^CAPI_SMOKE_STOP: / && match($0, /CONFORMANCE replayed [0-9]+ failed [0-9]+/) {
             split(substr($0, RSTART, RLENGTH), w, " "); r += w[3]; f += w[5]; n++ }
         END { if (n) printf "replayed %d failed %d", r, f; else printf "replayed ? (no CONFORMANCE line: the runner owes it)" }' "$1" 2> /dev/null
}
# ... and beside it the C program's own counts, one per program (function_smoke's, capi_smoke's)
framework_of() {  # <adapter> <log>
    case "$1" in
        c) grep -a -v '^CAPI_SMOKE_STOP: ' "$2" | grep -a -o -E '(function_smoke|capi_smoke): (replayed [0-9]+ [a-z]+ cases|member cases: [0-9]+ replayed)' | paste -sd ';' - ;;
    esac
}
GREEN=0; RED=0; SKIPPED=0; LINES=()
for a in "${AS[@]}"; do
    rc=$(cat "$RES/rc/$a" 2> /dev/null || echo none); secs=$(cat "$RES/seconds/$a" 2> /dev/null || echo ?)
    # the shared unit and the framework's own count, green or red (a runner that crashed, was stopped or never linked
    # prints none: "no CONFORMANCE line" / "no count line", never a count read as passed)
    fw=$(framework_of "$a" "$RES/logs/$a.log")
    count="; cases $(replay_of "$RES/logs/$a.log"); framework: ${fw:-no count line}"
    # its case scope on its line (the evidence table, tools/ops/verdict_table.py, records a pass only with `cases all`,
    # and its release gate passes an adapter only so)
    count="$count; cases $(cat "$RES/cases/$a" 2> /dev/null || echo all)"
    case "$rc" in
        0) GREEN=$(( GREEN + 1 )); LINES+=("- $a: green (${secs}s$count)") ;;
        77) SKIPPED=$(( SKIPPED + 1 )); LINES+=("- $a: skipped (${count#; }): $(grep -m 1 SKIPPED "$RES/logs/$a.log" | cut -c1-200)") ;;
        124|137) RED=$(( RED + 1 )); LINES+=("- $a: red: stopped at the ${TIMEOUT}s deadline (a hang or a deadlock$count; logs/$a.log)") ;;
        # 128 + a signal 1..31 (a crash: 139 is SIGSEGV; 124/137 above are the deadline's) leaves no error line to quote: name it
        129|1[3-5][0-9]) RED=$(( RED + 1 )); LINES+=("- $a: red: crashed (rc $rc, signal $(( rc - 128 )), ${secs}s$count; logs/$a.log)") ;;
        # the reason quoted (lane w49-adapters, job 0104: the first line holding error / fail quoted a refusal the C
        # smoke expected, never the failure): first the failing CASE, the line the C program prints naming it
        # ("capi_smoke: FAIL member case <case> call N" / "(the make)", src/capi/tests/member_cases_run.h); then the C
        # program's own failure line ("capi_smoke: FAIL" / "function_smoke: FAIL", the shell's "smoke exited N"); else
        # the first line holding error / fail. (2026-12-14: the other runners' patterns, julia's @error, rust's list,
        # go's "--- FAIL", R's testthat, pytest's ERROR and the mojo link build's FAILED line, went with their units.)
        *) RED=$(( RED + 1 )); LINES+=("- $a: red (rc $rc, ${secs}s$count): $( { grep -m 1 -a -E 'FAIL member case ' "$RES/logs/$a.log" \
               || grep -m 1 -a -E '^(capi_smoke|function_smoke): FAIL|smoke exited [1-9]' "$RES/logs/$a.log" \
               || grep -m 1 -a -i -E 'error|fail|panic' "$RES/logs/$a.log"; } | cut -c1-200)") ;;
    esac
done
RESULT=green; [ "$RED" -gt 0 ] && RESULT="red: $RED adapter(s)"
BUSY=$( { declare -F busy_of > /dev/null && busy_of "$RES/busy_cores.txt"; } || echo "not sampled")
{
    echo "# adapter tests $(git -C "$TREE" rev-parse HEAD 2> /dev/null) column $LIB_NAME"
    echo
    echo "adapters: ${#AS[@]} green: $GREEN red: $RED skipped: $SKIPPED"
    echo "result: $RESULT$([ "$BLOCKING" = 1 ] || echo ' (reporting: AT_BLOCKING=0)')"
    echo
    printf '%s\n' "${LINES[@]}"
    echo
    echo "- $(hostname): busy cores of $CORES: $BUSY; wall $(( $(date +%s) - START ))s"
} > "$RES/SUMMARY.md"
# every adapter's log is kept whole (lane w49-adapters, 2026-12-12: box_persist keeps a long log's 200-line tail unless
# pinned, which left R's 930 failures unnamed in job 0104). This pins them when this job is the box job itself; a job
# that runs it in a subdirectory pins <subdir>/logs/* in its own list (cpu_box_checks_job.sh, capi_release_build_job.sh)
printf '%s\n' 'SUMMARY.md' 'logs/*' >> "$RES/persist-keep.txt"
cat "$RES/SUMMARY.md"
[ "$BLOCKING" = 1 ] && [ "$RED" -gt 0 ] && exit 1
exit 0
