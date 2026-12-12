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
#   go      . go/mojolearn/mojolearn_env.sh; go vet ./...; go test ./...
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
TC=${AT_TOOLCHAINS:-/root/.cache/mojolearn-toolchains}
TIMEOUT=${AT_TIMEOUT:-3600}
BLOCKING=${AT_BLOCKING:-0}
GO_VERSION=${AT_GO_VERSION:-1.23.4}
JULIA_VERSION=${AT_JULIA_VERSION:-1.11.2}
# audit cicd-eval (2026-12-10): CACHED BY VERSION. Go and Julia were installed into $TC/go and $TC/julia and kept when
# present, so a changed AT_GO_VERSION / AT_JULIA_VERSION (or a GitHub cache restored by prefix) silently ran the OLD
# toolchain; Rust installed whatever `stable` was on the day of the first install. Each now lives in a directory named
# by its version, and Rust is pinned (rust/Cargo.toml rust-version is 1.77, the floor; this is the version tested).
RUST_VERSION=${AT_RUST_VERSION:-1.83.0}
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
export RUSTUP_HOME="$TC/rustup" CARGO_HOME="$TC/cargo" ELAN_HOME="$TC/elan" JULIA_DEPOT_PATH="$TC/julia-depot"
export GOPATH="$TC/gopath" GOMODCACHE="$TC/gopath/pkg/mod" GOCACHE="$TC/gocache"
export RUSTUP_TOOLCHAIN="$RUST_VERSION"   # cargo / rustc through rustup run the pinned toolchain
export PATH="$TC/go-$GO_VERSION/bin:$CARGO_HOME/bin:$ELAN_HOME/bin:$TC/julia-$JULIA_VERSION/bin:$PATH"
pkgs=()
{ wanted cpp || wanted c; } && { command -v cmake > /dev/null || pkgs+=(cmake); command -v g++ > /dev/null || pkgs+=(g++); }
wanted r && { command -v Rscript > /dev/null || pkgs+=(r-base r-base-dev); Rscript -e 'quit(status = !requireNamespace("testthat", quietly = TRUE))' > /dev/null 2>&1 || pkgs+=(r-cran-testthat); }
wanted matlab && { command -v octave > /dev/null && command -v mkoctfile > /dev/null || pkgs+=(octave liboctave-dev); }
SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"   # the box runs as root; a GitHub runner has passwordless sudo
if [ "${#pkgs[@]}" -gt 0 ]; then
    say "apt: ${pkgs[*]}"
    { $SUDO env DEBIAN_FRONTEND=noninteractive apt-get update -qq \
        && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${pkgs[@]}"; } >> "$TCLOG" 2>&1 \
        || say "apt-get install ${pkgs[*]} failed (toolchains.log): those adapters will report it"
fi
tc_pids=()
if wanted go && ! "$TC/go-$GO_VERSION/bin/go" version > /dev/null 2>&1; then
    ( curl -fsSL "https://go.dev/dl/go$GO_VERSION.linux-amd64.tar.gz" -o "$TC/go-$GO_VERSION.tgz" \
        && rm -rf "$TC/go-$GO_VERSION" "$TC/go-$GO_VERSION.x" && mkdir -p "$TC/go-$GO_VERSION.x" \
        && tar -C "$TC/go-$GO_VERSION.x" -xzf "$TC/go-$GO_VERSION.tgz" && mv "$TC/go-$GO_VERSION.x/go" "$TC/go-$GO_VERSION" \
        && rm -rf "$TC/go-$GO_VERSION.x" "$TC/go-$GO_VERSION.tgz" ) >> "$TCLOG.go" 2>&1 & tc_pids+=($!)
fi
if wanted rust && ! "$CARGO_HOME/bin/rustup" run "$RUST_VERSION" cargo clippy --version > /dev/null 2>&1; then
    # rustup once (no default toolchain), then the pinned toolchain with clippy (the README's gate runs clippy)
    ( { "$CARGO_HOME/bin/rustup" --version > /dev/null 2>&1 \
          || curl -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none; } \
      && "$CARGO_HOME/bin/rustup" toolchain install "$RUST_VERSION" --profile minimal -c clippy ) >> "$TCLOG.rust" 2>&1 & tc_pids+=($!)
fi
if wanted julia && ! "$TC/julia-$JULIA_VERSION/bin/julia" --version > /dev/null 2>&1; then
    ( curl -fsSL "https://julialang-s3.julialang.org/bin/linux/x64/${JULIA_VERSION%.*}/julia-$JULIA_VERSION-linux-x86_64.tar.gz" \
        -o "$TC/julia-$JULIA_VERSION.tgz" && rm -rf "$TC/julia-$JULIA_VERSION" && mkdir -p "$TC/julia-$JULIA_VERSION" \
        && tar -C "$TC/julia-$JULIA_VERSION" --strip-components=1 -xzf "$TC/julia-$JULIA_VERSION.tgz" \
        && rm -f "$TC/julia-$JULIA_VERSION.tgz" ) >> "$TCLOG.julia" 2>&1 & tc_pids+=($!)
fi
if wanted lean && ! "$ELAN_HOME/bin/elan" --version > /dev/null 2>&1; then
    ( curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
        | sh -s -- -y --no-modify-path --default-toolchain none ) >> "$TCLOG.lean" 2>&1 & tc_pids+=($!)
fi
for p in ${tc_pids[@]+"${tc_pids[@]}"}; do wait "$p"; done
for f in "$TCLOG".*; do [ -f "$f" ] && { echo "== $f"; cat "$f"; } >> "$TCLOG" && rm -f "$f"; done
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
        go) echo ". go/mojolearn/mojolearn_env.sh && cd go/mojolearn && go vet ./... && go test ./..." ;;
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
        r) echo "mkdir -p '$W/rlib' && R_LIBS='$W/rlib' R CMD INSTALL --preclean --library='$W/rlib' r/mojolearn && R_LIBS='$W/rlib' Rscript -e 'testthat::test_dir(\"r/mojolearn/tests/testthat\", package = \"mojolearn\", load_package = \"installed\", stop_on_failure = TRUE)'" ;;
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

GREEN=0; RED=0; SKIPPED=0; LINES=()
for a in "${AS[@]}"; do
    rc=$(cat "$RES/rc/$a" 2> /dev/null || echo none); secs=$(cat "$RES/seconds/$a" 2> /dev/null || echo ?)
    # the Mojo smoke's count line ("<n> of <m> cases passed, <f> failed"), green or red; none: it did not link or run
    # (a smoke that crashed, was stopped or never linked prints none: "no count line", never a count read as passed)
    count=""; [ "$a" = mojo ] && count="; $(grep -a -m 1 -o '[0-9][0-9]* of [0-9][0-9]* cases passed, [0-9][0-9]* failed' "$RES/logs/$a.log" || echo 'no count line')"
    # its case scope on its line (the evidence table, tools/ops/verdict_table.py, records a pass only with `cases all`,
    # and its release gate passes an adapter only so)
    count="$count; cases $(cat "$RES/cases/$a" 2> /dev/null || echo all)"
    case "$rc" in
        0) GREEN=$(( GREEN + 1 )); LINES+=("- $a: green (${secs}s$count)") ;;
        77) SKIPPED=$(( SKIPPED + 1 )); LINES+=("- $a: skipped (${count#; }): $(grep -m 1 SKIPPED "$RES/logs/$a.log" | cut -c1-200)") ;;
        124|137) RED=$(( RED + 1 )); LINES+=("- $a: red: stopped at the ${TIMEOUT}s deadline (a hang or a deadlock$count; logs/$a.log)") ;;
        # 128 + a signal 1..31 (a crash: 139 is SIGSEGV; 124/137 above are the deadline's) leaves no error line to quote: name it
        129|1[3-5][0-9]) RED=$(( RED + 1 )); LINES+=("- $a: red: crashed (rc $rc, signal $(( rc - 128 )), ${secs}s$count; logs/$a.log)") ;;
        *) RED=$(( RED + 1 )); LINES+=("- $a: red (rc $rc, ${secs}s$count): $(grep -m 1 -a -E '^FAILED: ' "$RES/logs/$a.log" || grep -m 1 -a -i -E 'error|fail|panic' "$RES/logs/$a.log" | cut -c1-200)") ;;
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
cat "$RES/SUMMARY.md"
[ "$BLOCKING" = 1 ] && [ "$RED" -gt 0 ] && exit 1
exit 0
