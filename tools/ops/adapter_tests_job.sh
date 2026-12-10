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
#       MOJOLEARN_RESULTS_DIR  results: SUMMARY.md (line 3 `adapters: N green: N red: N skipped: N`, line 4 `result:`),
#                           logs/<adapter>.log, rc/<adapter>, seconds/<adapter>, toolchains.log, busy_cores.txt
#
# THE ADAPTERS AND WHAT EACH RUNS (each README's own test command; the core's variables MOJOLEARN_CAPI_DIR /
# MOJOLEARN_LIB_DIR / MOJOLEARN_RUNTIME_LIB_DIR / MOJOLEARN_LIB_NAME exported to all):
#   c       tools/ops/capi_smoke.sh (the plain C smoke; it reads build/capi, so it is skipped for another AT_LIB_DIR)
#   python  pixi run -e test test-python (python_capi/tests on every core, pytest-xdist)
#   cpp     cmake -S cpp; cmake --build -j cores; ctest -j cores (the README's -Werror build: a parameter taken and not
#           sent fails it)
#   go      . go/mojolearn/mojolearn_env.sh; go vet ./...; go test ./...
#   rust    cargo test --features conformance (default threads: the multi-threaded abi10 test is the point)
#   julia   julia --project=julia/Mojolearn.jl -e 'using Pkg; Pkg.test()'
#   r       R CMD INSTALL r/mojolearn into a library of this job; testthat::test_dir(r/mojolearn/tests/testthat)
#   lean    cd lean; lake test (the toolchain of lean/lean-toolchain, through elan)
#   matlab  octave: run_tests() of matlab/mojolearn/tests (MATLAB itself is not on a box)
#   mojo    src/mojo_api/tests/conformance_runner.mojo compiled with the column's flags (capi_build.sh --print-flags),
#           then run: the Mojo adapter over the one case file. It compiles the core: it takes the box's build lock
#           (${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock, one build at a time on the box) and one compiler thread
#
# PARALLEL PLAN (AGENTS.md hard rules). The units are the adapters: independent processes, all started at once, each in
# its own process group (GNU timeout leads one), so one adapter's crash, hang or deadlock never hides another's. Inside
# a unit the adapter's own runner uses the cores (pytest -n, ctest -j, cargo's test threads, go test's packages, Lake's
# jobs); Julia, R, Octave and the Mojo runner are serial inside by their runners (one process over the case file). The
# toolchain installs before them are serial by nature where they share apt's lock (one apt-get for every package) and
# run side by side otherwise (Go, Rust, Julia, Lean downloads). Busy cores of total are sampled into busy_cores.txt.
set -u
TREE=$(pwd)
RES=${MOJOLEARN_RESULTS_DIR:?adapter_tests_job.sh needs MOJOLEARN_RESULTS_DIR (tools/box_persist_run.sh sets it)}
mkdir -p "$RES/logs" "$RES/rc" "$RES/seconds" && RES=$(cd "$RES" && pwd)
ADAPTERS=${AT_ADAPTERS:-c,python,cpp,go,rust,julia,r,lean,matlab,mojo}
LIB_DIR=${AT_LIB_DIR:-$TREE/build/capi}
RT_DIR=${AT_RUNTIME_LIB_DIR:-$TREE/.pixi/envs/default/lib}
LIB_NAME=${AT_LIB_NAME:-mojolearn_core}
TC=${AT_TOOLCHAINS:-/root/.cache/mojolearn-toolchains}
TIMEOUT=${AT_TIMEOUT:-3600}
BLOCKING=${AT_BLOCKING:-0}
GO_VERSION=${AT_GO_VERSION:-1.23.4}
JULIA_VERSION=${AT_JULIA_VERSION:-1.11.2}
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
wanted() { case ",$ADAPTERS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
say "tree $TREE ($(git -C "$TREE" rev-parse --short=12 HEAD 2> /dev/null)); library $LIB_DIR/lib$LIB_NAME; $CORES cores;" \
    "adapters $ADAPTERS; toolchains $TC; $([ "$BLOCKING" = 1 ] && echo BLOCKING || echo 'reporting (AT_BLOCKING=0)')"

# ---- toolchains, once (kept in $TC; a present toolchain is not installed again) ----
TCLOG="$RES/toolchains.log"
export RUSTUP_HOME="$TC/rustup" CARGO_HOME="$TC/cargo" ELAN_HOME="$TC/elan" JULIA_DEPOT_PATH="$TC/julia-depot"
export GOPATH="$TC/gopath" GOMODCACHE="$TC/gopath/pkg/mod" GOCACHE="$TC/gocache"
export PATH="$TC/go/bin:$CARGO_HOME/bin:$ELAN_HOME/bin:$TC/julia/bin:$PATH"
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
if wanted go && ! "$TC/go/bin/go" version > /dev/null 2>&1; then
    ( curl -fsSL "https://go.dev/dl/go$GO_VERSION.linux-amd64.tar.gz" -o "$TC/go.tgz" && rm -rf "$TC/go" \
        && tar -C "$TC" -xzf "$TC/go.tgz" && rm -f "$TC/go.tgz" ) >> "$TCLOG.go" 2>&1 & tc_pids+=($!)
fi
if wanted rust && ! "$CARGO_HOME/bin/cargo" --version > /dev/null 2>&1; then
    ( curl -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal ) >> "$TCLOG.rust" 2>&1 & tc_pids+=($!)
fi
if wanted julia && ! "$TC/julia/bin/julia" --version > /dev/null 2>&1; then
    ( curl -fsSL "https://julialang-s3.julialang.org/bin/linux/x64/${JULIA_VERSION%.*}/julia-$JULIA_VERSION-linux-x86_64.tar.gz" \
        -o "$TC/julia.tgz" && rm -rf "$TC/julia" && mkdir -p "$TC/julia" \
        && tar -C "$TC/julia" --strip-components=1 -xzf "$TC/julia.tgz" && rm -f "$TC/julia.tgz" ) >> "$TCLOG.julia" 2>&1 & tc_pids+=($!)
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
LOCK=${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock
unit_cmd() {  # <adapter>: the unit's shell command, run with cwd = the tree
    case "$1" in
        c)
            [ "$LIB_DIR" = "$TREE/build/capi" ] || { echo "echo 'SKIPPED: tools/ops/capi_smoke.sh reads build/capi, not $LIB_DIR'; exit 77"; return; }
            echo "bash tools/ops/capi_smoke.sh" ;;
        python) echo "pixi run -e test test-python" ;;
        cpp) echo "cmake -S cpp -B '$W/cpp' && cmake --build '$W/cpp' -j $CORES && ctest --test-dir '$W/cpp' -j $CORES --output-on-failure" ;;
        go) echo ". go/mojolearn/mojolearn_env.sh && cd go/mojolearn && go vet ./... && go test ./..." ;;
        rust) echo "cd rust && CARGO_TARGET_DIR='$W/rust' cargo test --features conformance" ;;
        julia) echo "julia --project=julia/Mojolearn.jl -e 'using Pkg; Pkg.instantiate(); Pkg.test()'" ;;
        r) echo "mkdir -p '$W/rlib' && R_LIBS='$W/rlib' R CMD INSTALL --library='$W/rlib' r/mojolearn && R_LIBS='$W/rlib' Rscript -e 'testthat::test_dir(\"r/mojolearn/tests/testthat\", package = \"mojolearn\", load_package = \"installed\", stop_on_failure = TRUE)'" ;;
        lean) echo "cd lean && lake test" ;;
        matlab) echo "octave --no-gui --quiet --eval \"addpath('matlab/mojolearn/tests'); exit(run_tests())\"" ;;
        mojo)
            echo "flags=\$(bash tools/ops/capi_build.sh --target host --mode identical --print-flags) || exit 2;" \
                 "flock '$LOCK' env MOJOLEARN_COMPILE_JOBS=1 pixi run mojo build -j 1 \$flags -I src -I . -o '$W/mojo_conformance_runner'" \
                 "src/mojo_api/tests/conformance_runner.mojo && '$W/mojo_conformance_runner'" ;;
        *) echo "echo 'unknown adapter $1'; exit 2" ;;
    esac
}
mkdir -p "$(dirname "$LOCK")" 2> /dev/null
SAMPLER=""
declare -F busy_sampler > /dev/null && SAMPLER=$(busy_sampler "$RES/busy_cores.txt" 30)
pids=()
IFS=, read -ra AS <<< "$ADAPTERS"
for a in "${AS[@]}"; do
    cmd=$(unit_cmd "$a")
    (
        s=$(date +%s)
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
    case "$rc" in
        0) GREEN=$(( GREEN + 1 )); LINES+=("- $a: green (${secs}s)") ;;
        77) SKIPPED=$(( SKIPPED + 1 )); LINES+=("- $a: skipped: $(grep -m 1 SKIPPED "$RES/logs/$a.log" | cut -c1-200)") ;;
        124|137) RED=$(( RED + 1 )); LINES+=("- $a: red: stopped at the ${TIMEOUT}s deadline (a hang or a deadlock; logs/$a.log)") ;;
        *) RED=$(( RED + 1 )); LINES+=("- $a: red (rc $rc, ${secs}s): $(grep -m 1 -a -i -E 'error|fail|panic' "$RES/logs/$a.log" | cut -c1-200)") ;;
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
