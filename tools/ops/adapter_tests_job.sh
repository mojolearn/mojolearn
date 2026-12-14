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
#   env AT_ADAPTERS         comma list (default every one): c, python, cpp, go, rust, julia, r, lean, matlab, mojo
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
#                           passes CAPI_ADAPTER_BLOCKING through, and .github/workflows/adapter-tests.yml its input
#                           `blocking`), and later flips this default to 1 in the same commit that says so.
#       MOJOLEARN_VERIFY_UNITS  THE VERIFY'S SCOPE in the adapters that run it (the C smoke, src/capi/tests/smoke_verify.h;
#                           Lean, lean/Tests/Main.lean testVerify): unset or `all` every lane (the release, with
#                           MOJOLEARN_VERIFY_STRICT=1); a comma list of library units (tools/ops/capi_units.json) only
#                           their lanes; `none` no lane; the tamper check runs in every scope (lane w9-test-tiers: the
#                           affected tier passes the units it rebuilt, tools/ops/cpu_box_checks_job.sh)
#       AT_CASES_DIR        THE CASE SCOPE (the affected tier, lane w11-release-gate: tools/ops/check_tiers.py cases):
#                           an adapter with <dir>/<adapter>.cases replays that copy of the case file (its MOJOLEARN_CASES,
#                           which every runner reads) and its scope is <dir>/scope.tsv's line; unset, or no file for an
#                           adapter: every case (`cases all`, the release's and the GitHub workflow's)
#       MOJOLEARN_RESULTS_DIR  results: SUMMARY.md (line 3 `adapters: N green: N red: N skipped: N`, line 4 `result:`;
#                           one line per adapter naming its case scope, `cases all` or `cases N of M records: why`),
#                           logs/<adapter>.log, rc/<adapter>, seconds/<adapter>, cases/<adapter>, toolchains.log,
#                           busy_cores.txt
#
# THE ADAPTERS AND WHAT EACH RUNS (each README's own test command; the core's variables MOJOLEARN_CAPI_DIR /
# MOJOLEARN_LIB_DIR / MOJOLEARN_RUNTIME_LIB_DIR / MOJOLEARN_LIB_NAME exported to all):
#   c       tools/ops/capi_smoke.sh (the plain C smoke; it reads build/capi, so it is skipped for another AT_LIB_DIR)
#   python  pixi run -e test test-python (python_capi/tests on every core, pytest-xdist)
#   cpp     cmake -S cpp; cmake --build -j cores; ctest -j cores (the README's -Werror build: a parameter taken and not
#           sent fails it)
#   go      THE GLUE TEST (lane w120-glue-tests; docs/ADAPTERS_GLUE_TESTS.md): tools/ops/glue_tests.sh go over the
#           stand-in library and the record this job makes first (tools/ops/glue_record.sh: the C runner against the
#           recorder, from $AT_LIB_DIR's CPU library); go vet of the package, then go test -tags mojolearn_glue. No fit
#           runs. (Its end-to-end replay, conformance_test.go / conformance_cases_test.go / member_cases_test.go /
#           runtime_test.go, is deleted: recoverable at 145f8439d1.) GLUE_ADAPTERS below lists the adapters so run.
#   rust    rust/README.md's gate: cargo build; cargo test --features conformance (default threads: the multi-threaded
#           abi10 test is the point); cargo clippy --all-targets --features conformance -- -D warnings; cargo test
#           --features ndarray (toolchain AT_RUST_VERSION, default 1.83.0, with clippy)
#   julia   julia --project=julia/Mojolearn.jl -e 'using Pkg; Pkg.test()'
#   r       R CMD INSTALL r/mojolearn into a library of this job; testthat::test_dir(r/mojolearn/tests/testthat)
#   lean    cd lean; lake test (the toolchain of lean/lean-toolchain, through elan)
#   matlab  octave: run_tests() of matlab/mojolearn/tests (MATLAB itself is not on a box)
#   mojo    src/mojo_api/LINKING.md's build: mojo_api_smoke.mojo linked against lib$AT_LIB_NAME in AT_LIB_DIR (one compiler
#           thread; the adapter only, about a minute: the core is the library), then run: the typed API checks and the
#           shared conformance cases, one PASS/FAIL line per case and a count line (in SUMMARY.md), exit 1 on any FAIL
#
# PARALLEL PLAN (AGENTS.md hard rules). The units are the adapters: independent processes, all started at once, each in
# its own process group (GNU timeout leads one), so one adapter's crash, hang or deadlock never hides another's. Inside
# a unit the adapter's own runner uses the cores (pytest -n, ctest -j, cargo's test threads, go test's packages, Lake's
# jobs; Julia's runtests.jl one shard process per core, as many as the free memory holds at the measured peak per
# shard, MOJOLEARN_JL_PEAKS); R, Octave and the Mojo runner are serial inside by their runners (one process over the case file; the
# Mojo unit's link build is one compiler thread by the -j 1 rule, a minute of one core beside the others). The
# toolchain installs before them are serial by nature where they share apt's lock (one apt-get for every package) and
# run side by side otherwise (Go, Rust, Julia, Lean downloads). Busy cores of total are sampled into busy_cores.txt.
# No unit takes the box's build lock or a memory-ledger entry: none compiles the core.
set -u
TREE=$(pwd)
RES=${MOJOLEARN_RESULTS_DIR:?adapter_tests_job.sh needs MOJOLEARN_RESULTS_DIR (tools/box_persist_run.sh sets it)}
mkdir -p "$RES/logs" "$RES/rc" "$RES/seconds" "$RES/cases" && RES=$(cd "$RES" && pwd)
CASES_DIR=${AT_CASES_DIR:-}
[ -z "$CASES_DIR" ] || CASES_DIR=$(cd "$CASES_DIR" && pwd)
ADAPTERS=${AT_ADAPTERS:-c,python,cpp,go,rust,julia,r,lean,matlab,mojo}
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
mkdir -p "$TC"
export MOJOLEARN_CAPI_DIR="$TREE/src/capi" MOJOLEARN_LIB_DIR="$LIB_DIR" MOJOLEARN_RUNTIME_LIB_DIR="$RT_DIR"
export MOJOLEARN_LIB_NAME="$LIB_NAME"
# the Julia tests' measured peak per worker process, kept with the toolchains for the next run's worker count
# (julia/Mojolearn.jl/test/runtests.jl; lane w8-boxlock: was an assumed 2 GB)
export MOJOLEARN_JL_PEAKS="${MOJOLEARN_JL_PEAKS:-$TC/julia-worker-peaks.txt}"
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
        python) echo "pixi run -e test test-python" ;;
        cpp) echo "cmake -S cpp -B '$W/cpp' && cmake --build '$W/cpp' -j $CORES && ctest --test-dir '$W/cpp' -j $CORES --output-on-failure" ;;
        # lane w120-glue-tests: the glue test over the stand-in and the record made below (GLUE_ADAPTERS, glue_wait)
        go) glue_wait go ;;
        # (audit cicd-eval: rust/README.md's whole gate; was the conformance tests alone, without its build, its
        # clippy -D warnings and its ndarray tests)
        rust) echo "cd rust && export LD_LIBRARY_PATH='$LIB_DIR:$RT_DIR'\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH} CARGO_TARGET_DIR='$W/rust' && cargo build && cargo test --features conformance" \
                   "&& cargo clippy --all-targets --features conformance -- -D warnings && cargo test --features ndarray" ;;
        # (lane w9-test-tiers: WHERE JULIA'S 1414 s WENT, cpc1-0084 julia.log's Test Summary: one process (the shards of
        # de12d02ca9 came after it); 22m45s of testsets, of which the estimator constructs 3m35, the unknown-keyword
        # set 2m53, the function cases 7m35 and the member cases 7m28, while the C runner replays the same cases with
        # every verify lane in 101 s: the time is Julia's own, compiling each generated wrapper (22,000 generated
        # lines: a method per estimator, function and keyword form) the first and only time it is called. -O0 compiles
        # that run-once code without LLVM's optimisation passes (the library does every computation; Julia's -O0
        # changes no float semantics); Base.julia_cmd() carries it to every shard of test/runtests.jl, which run on
        # every core. A box run must show the julia unit's seconds against 1414.)
        julia) echo "julia --project=julia/Mojolearn.jl -e 'using Pkg; Pkg.instantiate(); Pkg.test(julia_args = [\"-O0\"])'" ;;
        r) echo "mkdir -p '$W/rlib' && R_LIBS='$W/rlib' R CMD INSTALL --preclean --library='$W/rlib' r/mojolearn && TESTTHAT_MAX_FAILS=Inf R_LIBS='$W/rlib' Rscript -e 'testthat::test_dir(\"r/mojolearn/tests/testthat\", package = \"mojolearn\", load_package = \"installed\", stop_on_failure = TRUE)'" ;;
        lean) echo "cd lean && lake test" ;;
        matlab) echo "octave --no-gui --quiet --eval \"addpath('matlab/mojolearn/tests'); exit(run_tests())\"" ;;
        # src/mojo_api/LINKING.md: the adapter linked against the library under test, no core define, no core compile.
        # A failed link says so (the summary's reason); the run also names both directories in LD_LIBRARY_PATH like the
        # rust unit (LINKING.md: the same as the rpaths), since ld's default DT_RUNPATH does not serve the library's own
        # dependency on the Mojo runtime
        mojo) echo "mkdir -p '$W/mojo' && { pixi run mojo build -j 1 -I src -o '$W/mojo/mojo_api_smoke'" \
                   "-Xlinker -L'$LIB_DIR' -Xlinker -l'$LIB_NAME' -Xlinker -rpath -Xlinker '$LIB_DIR' -Xlinker -rpath -Xlinker '$RT_DIR'" \
                   "src/mojo_api/tests/mojo_api_smoke.mojo || { rc=\$?; echo \"FAILED: the mojo link build (rc \$rc)\"; exit \$rc; }; }" \
                   "&& LD_LIBRARY_PATH='$LIB_DIR:$RT_DIR'\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH} '$W/mojo/mojo_api_smoke'" ;;
        *) echo "echo 'unknown adapter $1'; exit 2" ;;
    esac
}
# THE GLUE ADAPTERS (lane w120-glue-tests; tools/ops/check_tiers.py GLUE_ADAPTERS, tools/ops/glue_tests.sh): their unit
# is the glue test over the stand-in, which replays the C runner's record. The record is made ONCE per job when any of
# them is selected (tools/ops/glue_record.sh: four runs of the C runner side by side against the recorder, from the
# CPU library in $AT_LIB_DIR; a minute or two), into $W/glue/records, started here beside the other units; a glue unit
# waits for it ($W/glue/record.rc) and finds no record when it failed (red, naming it).
GLUE_ADAPTERS=go
glue_selected=0
for a in ${GLUE_ADAPTERS//,/ }; do wanted "$a" && glue_selected=1; done
glue_wait() {  # the glue unit's command: wait for the record, then the glue test
    # (audit w120a: the record's status is read; was: a failed record (a crashed base-0 run, its record cut short) was
    # replayed as if whole, and the unit's red named the mismatches, not the record)
    echo "while [ ! -f '$W/glue/record.rc' ]; do sleep 2; done;" \
         "rrc=\$(cat '$W/glue/record.rc'); [ \"\$rrc\" = 0 ] || { echo \"the glue record failed (rc \$rrc):" \
         "logs/glue-record.log\"; exit 2; };" \
         "GLUE_DIR='$W/glue' bash tools/ops/glue_tests.sh $1"
}
RECORD_PID=""
if [ "$glue_selected" = 1 ]; then
    mkdir -p "$W/glue"
    rm -f "$W/glue/record.rc"
    say "the glue record: tools/ops/glue_record.sh from $LIB_DIR (logs/glue-record.log), beside the units"
    ( GLUE_DIR="$W/glue" GLUE_REAL_DIR="$LIB_DIR" bash tools/ops/glue_record.sh > "$RES/logs/glue-record.log" 2>&1
      echo $? > "$W/glue/record.rc" ) &
    RECORD_PID=$!
    printf '%s\n' 'logs/glue-record.log' >> "$RES/persist-keep.txt"
fi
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
# names the line each runner owes). The summary sums the lines over the runner's processes (julia's shards, ctest's
# tests, the C smoke's two programs) wherever a logger prefixes them; a runner that prints none is named as owing it.
replay_of() {  # <log>
    awk 'match($0, /CONFORMANCE replayed [0-9]+ failed [0-9]+/) {
             split(substr($0, RSTART, RLENGTH), w, " "); r += w[3]; f += w[5]; n++ }
         END { if (n) printf "replayed %d failed %d", r, f; else printf "replayed ? (no CONFORMANCE line: the runner owes it)" }' "$1" 2> /dev/null
}
# ... and beside it the framework's own count (its own words: tests, testsets, assertions), one line, summed over its
# processes where it prints one per process (rust's test binaries, julia's shards, go's packages)
framework_of() {  # <adapter> <log>
    case "$1" in
        python) grep -a -E '^=+ .*[0-9]+ (passed|failed)' "$2" | tail -n 1 | sed -E 's/^=+ //; s/ in [0-9.]+s.*$//; s/ =+$//' ;;
        cpp) grep -a -o -E '[0-9]+% tests passed, [0-9]+ tests failed out of [0-9]+' "$2" | tail -n 1 ;;
        lean) grep -a -o -E 'passed [0-9]+ failed [0-9]+' "$2" | tail -n 1 ;;
        matlab) grep -a -o -E 'MATLAB tests: passed [0-9]+ failed [0-9]+ skipped [0-9]+' "$2" | tail -n 1 ;;
        r) grep -a -o -E '\[ FAIL [0-9]+ \| WARN [0-9]+ \| SKIP [0-9]+ \| PASS [0-9]+ \]' "$2" | tail -n 1 ;;
        c) grep -a -o -E '(function_smoke|capi_smoke): (replayed [0-9]+ [a-z]+ cases|member cases: [0-9]+ replayed)' "$2" | paste -sd ';' - ;;
        mojo) grep -a -m 1 -o '[0-9][0-9]* of [0-9][0-9]* cases passed, [0-9][0-9]* failed' "$2" ;;
        rust) awk 'match($0, /test result: [A-Za-z]+\. [0-9]+ passed; [0-9]+ failed/) {
                       split(substr($0, RSTART, RLENGTH), w, " "); p += w[4]; f += w[6]; n++ }
                   END { if (n) printf "cargo test: %d passed, %d failed in %d test binaries", p, f, n }' "$2" ;;
        julia) awk 'match($0, /Some tests did not pass: [0-9]+ passed, [0-9]+ failed, [0-9]+ errored/) {
                        split(substr($0, RSTART, RLENGTH), w, " "); p += w[6]; f += w[8]; e += w[10]; n++ }
                    /Testing [A-Za-z.]+ tests passed/ { ok = 1 }
                    END { if (n) printf "Pkg.test: %d failed, %d errored, %d passed in the %d red shards", f, e, p, n
                          else if (ok) printf "Pkg.test: tests passed" }' "$2" ;;
        go) awk '/^ok[ \t]/ { ok++ } /^FAIL[ \t]/ { bad++ } /^--- FAIL: / { t++ }
                 END { if (ok + bad) printf "go test: %d packages ok, %d FAIL (%d top-level tests failed)", ok, bad, t }' "$2" ;;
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
        # the reason quoted: the mojo link build's FAILED line, else each runner's own failure line (lane w49-adapters, job
        # 0104: the first line holding error / fail quoted an Info's TypeError text for julia, a refusal the C smoke
        # expected, R's gcc command, a passing rust test and a SKIP line, never the failure), else that first line.
        # Lane w50-tools, each pattern read against job 0104's ten logs: first a failing CASE, the line every runner
        # prints naming it (cpp/lean/matlab/mojo/go "FAIL member case", the C smoke "capi_smoke: FAIL member case",
        # julia's @error "Error: member case", rust's list "member case ... call N"); then the runner's own failure line
        # (the C smoke's "capi_smoke: FAIL" / "function_smoke: FAIL" were not matched; R's testthat prints
        # "── Failure (" not at the line start; "[ FAIL 0 |" is no failure; pytest's "ERROR tests/x.py")
        *) RED=$(( RED + 1 )); LINES+=("- $a: red (rc $rc, ${secs}s$count): $( { grep -m 1 -a -E '^FAILED: ' "$RES/logs/$a.log" \
               || grep -m 1 -a -E 'FAIL member case |Error: member case |^member case [^ ]+ (call [0-9]+|\(the make\))' "$RES/logs/$a.log" \
               || grep -m 1 -a -E '^(FAILED|FAIL|--- FAIL)[ :]|^(capi_smoke|function_smoke): FAIL|── ([0-9]+\. )?(Failure|Error) \(|^(Failure|Error) \(|^ERROR [^ :]+\.py|Some tests did not pass|^test result: FAILED|^\[ FAIL [1-9]|tests failed out of|smoke exited [1-9]|failing case' "$RES/logs/$a.log" \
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
