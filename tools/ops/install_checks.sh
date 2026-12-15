#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/install_checks.sh -- THE INSTALL CHECK OF EVERY LANGUAGE, once at the release (AGENTS.md part 2 "One install
# check per language at the release"; the publish gate, tools/ops/verdict_table.py install_gate, wants its rows).
#
#   INSTALL_DIST=<the release's Linux dist/> MOJOLEARN_RESULTS_DIR=<dir> bash tools/ops/install_checks.sh [lang,lang]
#
# Run from the checkout of the release's commit (its adapters' sources and the programs below are read from it). For
# each language: what a user does to install the released package for that language, into a FRESH directory of this
# run, then the language's own small program, kept beside its adapter, from the INSTALLED package, over the REAL core
# library of the release's core wheel (never the stand-in): KMeans, 2 clusters, seed 0, the same 6 rows in every
# program. A program passes when it exits 0, printed the library's version, vendor and schema hash
# (runtime_report: the `INSTALL_CHECK report` line) and its column (`INSTALL_CHECK column`), and predicted one label
# per row (`INSTALL_CHECK rows 6`). The fit is the same everywhere only so it is one thing to maintain: nothing
# compares the languages with each other.
#
#   python  a fresh venv: `pip install --no-index --find-links <dist> mojolearn` (the release's wheels), numpy from the
#           index; python_capi/install_check/install_check.py run with `python -I` from the work directory, no library
#           variable set (the package loads its own lib/)
#   go      a fresh module requiring mojolearn.org/go/mojolearn, replaced by the checkout's go/mojolearn;
#           go/mojolearn/mojolearn_env.sh; go/install_check/main.go built and run
#   rust    a fresh Cargo project depending on the checkout's rust/mojolearn by path; rust/install_check/main.rs
#   cpp     a fresh CMake project: add_subdirectory(<checkout>/cpp), cpp/install_check/install_check.cpp
#   julia   a fresh project environment: Pkg.develop(path = <checkout>/julia/Mojolearn.jl);
#           julia/install_check/install_check.jl
#   r       `R CMD build` of a copy of r/mojolearn, `R CMD INSTALL --library=<fresh>` of that tarball;
#           r/install_check/install_check.R with that library
#   matlab  a copy of matlab/mojolearn, `build_mojolearn` there (GNU Octave; MATLAB where `matlab` is on the PATH);
#           matlab/install_check/install_check.m
#   lean    a fresh Lake package requiring mojolearn from <checkout>/lean; lean/install_check/Main.lean
#   mojo    `mojo build -I <checkout>/src` linked as src/mojo_api/LINKING.md says; src/mojo_api/install_check/
#           install_check.mojo
# Every language but Python takes the core library, its units and its runtime closure from the core wheel's
# mojolearn/lib/ (unpacked once: MOJOLEARN_LIB_DIR = MOJOLEARN_RUNTIME_LIB_DIR) and the header from the checkout's
# src/capi/ (the release ships no header or library archive of its own yet; the per-language packages the release does
# not build yet are listed in each program's header).
#
#   env INSTALL_DIST     (required) the release's Linux wheels and their SHA256SUMS (tools/ops/capi_release_build_job.sh
#                        dist/); every file is checked against SHA256SUMS before anything is installed
#       INSTALL_PYTHON   the Python of the venv (default python3; 3.10 or later)
#       INSTALL_TIMEOUT  seconds per language (default 1800); the language's whole process group is stopped after it
#       AT_TOOLCHAINS    where the toolchains are installed once and kept (tools/ops/adapter_toolchains.sh)
#       MOJOLEARN_RESULTS_DIR  results: rc/<lang>, seconds/<lang>, logs/<lang>.log, detail/<lang> (the version, the
#                        schema hash, the vendor and the column the program printed), artifacts.sha256 (the sha256 of
#                        SHA256SUMS: the install rows' key holds it), toolchains.log, SUMMARY.md, busy_cores.txt
# The rows: `python3 tools/ops/verdict_table.py install --run <MOJOLEARN_RESULTS_DIR>` (tools/release_capi.py does it
# after the release's Linux build). A missing toolchain is RED, naming it, never skipped.
#
# PARALLEL PLAN (AGENTS.md hard rules). The units are the nine languages, independent (each its own fresh directory,
# log and exit word), run side by side, as many at once as the allocation has cores (at most nine); inside a unit the
# builds use every core (cargo's and Lake's defaults, `cmake --build -j <cores>`, go's), except `mojo build -j 1`
# (one compiler thread per unit, AGENTS.md). Busy cores of total are sampled into busy_cores.txt. Exit status: 0 when
# every language passed, 1 when one did not, 2 when the inputs are not there.
set -u
TREE=$(pwd)
say() { echo "[$(date -u +%H:%M:%S) install-checks] $*"; }
RES=${MOJOLEARN_RESULTS_DIR:?install_checks.sh needs MOJOLEARN_RESULTS_DIR (the results directory)}
DIST=${INSTALL_DIST:?install_checks.sh needs INSTALL_DIST (the release dist/ with the wheels and SHA256SUMS)}
ALL=python,go,rust,cpp,julia,r,matlab,lean,mojo
LANGS=${1:-${INSTALL_LANGS:-$ALL}}
PY=${INSTALL_PYTHON:-python3}
TIMEOUT=${INSTALL_TIMEOUT:-1800}
LIB_NAME=mojolearn_core
[ -f "$TREE/src/capi/mojolearn_core.h" ] || { say "run from the checkout of the release (no src/capi/mojolearn_core.h in $TREE)"; exit 2; }
[ -f "$DIST/SHA256SUMS" ] || { say "no SHA256SUMS in $DIST (INSTALL_DIST)"; exit 2; }
DIST=$(cd "$DIST" && pwd)
mkdir -p "$RES/logs" "$RES/rc" "$RES/seconds" "$RES/detail" && RES=$(cd "$RES" && pwd)
W="$RES.work"   # the fresh install directories, outside the results (only logs and verdicts leave the box)
rm -rf "$W" && mkdir -p "$W"
if [ -f "$TREE/tools/ops/box_cores_lib.sh" ] && [ -r /proc/meminfo ]; then
    # shellcheck source=box_cores_lib.sh
    . "$TREE/tools/ops/box_cores_lib.sh"
    CORES=$(alloc_cores)
else
    CORES=$(getconf _NPROCESSORS_ONLN 2> /dev/null || echo 1)
fi
START=$(date +%s)

# ---- the release's artifacts: every file of SHA256SUMS as listed, then the core wheel's library unpacked once
( cd "$DIST" && sha256sum -c --quiet SHA256SUMS ) > "$RES/logs/sha256sums.log" 2>&1 \
    || { say "the wheels in $DIST do not match their SHA256SUMS (logs/sha256sums.log)"; exit 2; }
sha256sum "$DIST/SHA256SUMS" | cut -d' ' -f1 > "$RES/artifacts.sha256"
CORE_WHEEL=$(ls "$DIST"/mojolearn_core-*.whl 2> /dev/null | head -n 1)
[ -n "$CORE_WHEEL" ] || { say "no mojolearn_core-*.whl in $DIST"; exit 2; }
"$PY" -m zipfile -e "$CORE_WHEEL" "$W/core" > "$RES/logs/unpack.log" 2>&1 \
    || { say "the core wheel did not unpack (logs/unpack.log)"; exit 2; }
LIB="$W/core/mojolearn/lib"
[ -f "$LIB/lib$LIB_NAME.so" ] || [ -f "$LIB/lib$LIB_NAME.dylib" ] || { say "no lib$LIB_NAME in the core wheel's mojolearn/lib/"; exit 2; }
PIXI_LIB="$TREE/.pixi/envs/default/lib"   # the Mojo toolchain's own runtime, for the Mojo program (its compiler's)
export MOJOLEARN_CAPI_DIR="$TREE/src/capi" MOJOLEARN_LIB_DIR="$LIB" MOJOLEARN_RUNTIME_LIB_DIR="$LIB"
export MOJOLEARN_LIB_NAME="$LIB_NAME"
say "tree $TREE ($(git -C "$TREE" rev-parse --short=12 HEAD 2> /dev/null)); wheels $DIST ($(cut -c1-12 "$RES/artifacts.sha256"));" \
    "library $LIB; $CORES cores; languages $LANGS"

# ---- toolchains, once (kept: tools/ops/adapter_toolchains.sh)
# shellcheck source=adapter_toolchains.sh
. "$TREE/tools/ops/adapter_toolchains.sh"
at_toolchains_env
at_toolchains_install "$LANGS" "$RES/toolchains.log"

# ---- the units: each prints its install commands' output and the program's, then exits with the program's status
need() {  # <command>...: every one on PATH, else the unit is red naming the missing ones
    local missing=() c
    for c in "$@"; do command -v "$c" > /dev/null 2>&1 || missing+=("$c"); done
    [ ${#missing[@]} -eq 0 ] && return 0
    echo "INSTALL_CHECK error: toolchain missing: ${missing[*]} (tools/ops/adapter_toolchains.sh)"
    return 1
}
unit_python() {
    need "$PY" || return 1
    "$PY" -m venv "$W/python/venv" && "$W/python/venv/bin/python" -m pip install -q --no-index --find-links "$DIST" mojolearn \
        && "$W/python/venv/bin/python" -m pip install -q numpy || return 1
    # the installed package loads its own lib/: no library variable, run from outside the checkout
    cd "$W/python" && env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME \
        -u PYTHONPATH "$W/python/venv/bin/python" -I "$TREE/python_capi/install_check/install_check.py"
}
unit_go() {
    need go cc || return 1
    mkdir -p "$W/go" && cp "$TREE/go/install_check/main.go" "$W/go/" || return 1
    printf 'module mojolearn.org/install_check\n\ngo 1.21\n\nrequire mojolearn.org/go/mojolearn v0.0.0\n\nreplace mojolearn.org/go/mojolearn => %s\n' \
        "$TREE/go/mojolearn" > "$W/go/go.mod"
    # shellcheck source=../../go/mojolearn/mojolearn_env.sh
    . "$TREE/go/mojolearn/mojolearn_env.sh" || return 1
    cd "$W/go" && go build -o install_check . && ./install_check
}
unit_rust() {
    need cargo cc || return 1
    mkdir -p "$W/rust/src" && cp "$TREE/rust/install_check/main.rs" "$W/rust/src/main.rs" || return 1
    printf '[package]\nname = "install_check"\nversion = "0.1.0"\nedition = "2021"\npublish = false\n\n[dependencies]\nmojolearn = { path = "%s" }\n\n[workspace]\n' \
        "$TREE/rust/mojolearn" > "$W/rust/Cargo.toml"
    cd "$W/rust" && LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CARGO_TARGET_DIR="$W/rust/target" cargo run -q
}
unit_cpp() {
    need cmake c++ || return 1
    mkdir -p "$W/cpp" && cp "$TREE/cpp/install_check/install_check.cpp" "$W/cpp/" || return 1
    printf 'cmake_minimum_required(VERSION 3.20)\nproject(mojolearn_install_check LANGUAGES CXX)\nadd_subdirectory("%s" mojolearn_cpp)\nadd_executable(install_check install_check.cpp)\ntarget_link_libraries(install_check PRIVATE mojolearn::cpp)\n' \
        "$TREE/cpp" > "$W/cpp/CMakeLists.txt"
    cmake -S "$W/cpp" -B "$W/cpp/build" && cmake --build "$W/cpp/build" -j "$CORES" && "$W/cpp/build/install_check"
}
unit_julia() {
    need julia || return 1
    mkdir -p "$W/julia/env" || return 1
    ML_JL="$TREE/julia/Mojolearn.jl" julia --project="$W/julia/env" -e 'using Pkg; Pkg.develop(path = ENV["ML_JL"]); Pkg.instantiate()' \
        && julia --project="$W/julia/env" "$TREE/julia/install_check/install_check.jl"
}
unit_r() {
    need R Rscript cc || return 1
    mkdir -p "$W/r/lib" && cp -R "$TREE/r/mojolearn" "$W/r/src" || return 1
    ( cd "$W/r" && R CMD build --no-build-vignettes --no-manual "$W/r/src" ) || return 1
    local tarball; tarball=$(ls "$W"/r/mojolearn_*.tar.gz 2> /dev/null | head -n 1)
    [ -n "$tarball" ] || { echo "INSTALL_CHECK error: R CMD build left no mojolearn_*.tar.gz"; return 1; }
    R CMD INSTALL --library="$W/r/lib" "$tarball" && cd "$W/r" && R_LIBS="$W/r/lib" Rscript "$TREE/r/install_check/install_check.R"
}
unit_matlab() {
    local prog=octave args=(--no-gui --quiet --eval)
    if command -v matlab > /dev/null 2>&1; then prog=matlab; args=(-batch); else need octave mkoctfile || return 1; fi
    mkdir -p "$W/matlab" && cp -R "$TREE/matlab/mojolearn" "$W/matlab/mojolearn" \
        && cp "$TREE/matlab/install_check/install_check.m" "$W/matlab/" || return 1
    cd "$W/matlab" && "$prog" "${args[@]}" "addpath('$W/matlab/mojolearn'); build_mojolearn; install_check"
}
unit_lean() {
    need lake cc || return 1
    mkdir -p "$W/lean" && cp "$TREE/lean/install_check/Main.lean" "$W/lean/" && cp "$TREE/lean/lean-toolchain" "$W/lean/" || return 1
    printf 'import Lake\nopen Lake DSL System\n\npackage install_check where\n  moreLinkArgs := if System.Platform.isOSX then #[] else #["-ldl", "-lpthread"]\n\nrequire mojolearn from "%s"\n\n@[default_target]\nlean_exe install_check where\n  root := `Main\n' \
        "$TREE/lean" > "$W/lean/lakefile.lean"
    cd "$W/lean" && lake build install_check && lake exe install_check
}
unit_mojo() {
    need pixi || return 1
    mkdir -p "$W/mojo" || return 1
    # src/mojo_api/LINKING.md: the program and the Mojo API compiled (-j 1), the release's library linked; the program's
    # own Mojo runtime comes from the toolchain that compiled it
    ( cd "$TREE" && pixi run mojo build -j 1 -I "$TREE/src" -o "$W/mojo/install_check" \
        -Xlinker -L"$LIB" -Xlinker -l"$LIB_NAME" -Xlinker -rpath -Xlinker "$LIB" -Xlinker -rpath -Xlinker "$PIXI_LIB" \
        "$TREE/src/mojo_api/install_check/install_check.mojo" ) || return 1
    LD_LIBRARY_PATH="$LIB:$PIXI_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$W/mojo/install_check"
}

SAMPLER=""
declare -F busy_sampler > /dev/null && SAMPLER=$(busy_sampler "$RES/busy_cores.txt" 30)
IFS=, read -ra US <<< "$LANGS"
for u in "${US[@]}"; do
    declare -F "unit_$u" > /dev/null || { say "unknown language $u ($ALL)"; exit 2; }
    rm -f "$RES/rc/$u" "$RES/detail/$u"
done
JOBS=$CORES; [ "$JOBS" -gt ${#US[@]} ] && JOBS=${#US[@]}; [ "$JOBS" -ge 1 ] || JOBS=1
say "PARALLEL PLAN: ${#US[@]} languages, $JOBS at once (the allocation's $CORES cores), each in its own process group and fresh directory"
export -f need unit_python unit_go unit_rust unit_cpp unit_julia unit_r unit_matlab unit_lean unit_mojo
export TREE W DIST LIB LIB_NAME PIXI_LIB PY CORES
pids=()
running_units() {  # how many of the started units are still running
    local n=0 p
    for p in ${pids[@]+"${pids[@]}"}; do kill -0 "$p" 2> /dev/null && n=$(( n + 1 )); done
    echo "$n"
}
for u in "${US[@]}"; do
    # (never a bare `wait`: the busy-core sampler is a background job of this shell that never ends)
    while [ "$(running_units)" -ge "$JOBS" ]; do sleep 2; done
    (
        s=$(date +%s)
        # GNU timeout leads a new process group and stops the whole of it at the deadline
        timeout -k 30 "$TIMEOUT" bash -c "unit_$u" < /dev/null
        echo $? > "$RES/rc/$u"
        echo $(( $(date +%s) - s )) > "$RES/seconds/$u"
    ) > "$RES/logs/$u.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
[ -z "$SAMPLER" ] || kill "$SAMPLER" 2> /dev/null

# ---- the verdict of each language: its exit 0 AND the three lines its program prints; the detail its row carries
GREEN=0; RED=0; LINES=()
for u in "${US[@]}"; do
    log="$RES/logs/$u.log"; rc=$(cat "$RES/rc/$u" 2> /dev/null || echo none); secs=$(cat "$RES/seconds/$u" 2> /dev/null || echo ?)
    report=$(grep -a -m 1 '^INSTALL_CHECK report ' "$log" | cut -c22-)
    version=$(printf '%s' "$report" | grep -a -o -m 1 '"version": *"[^"]*"' | sed 's/.*: *"//; s/"$//')
    schema=$(printf '%s' "$report" | grep -a -o -m 1 '"schema_hash": *"\{0,1\}-\{0,1\}[0-9]*' | sed 's/.*: *"\{0,1\}//')
    vendor=$(printf '%s' "$report" | grep -a -o -m 1 '"vendor": *"[^"]*"' | sed 's/.*: *"//; s/"$//')
    column=$(grep -a -m 1 '^INSTALL_CHECK column ' "$log" | cut -c22- | tr -s ' \t' ' ' | cut -c1-120)
    rows=$(grep -a -m 1 '^INSTALL_CHECK rows ' "$log" | cut -d' ' -f3)
    why=""
    if [ "$rc" != 0 ]; then
        case "$rc" in
            124|137) why="stopped at the ${TIMEOUT}s deadline" ;;
            none) why="not run" ;;
            *) why="rc $rc: $( { grep -a -m 1 '^INSTALL_CHECK error' "$log" || grep -a -m 1 -i -E 'error|fail' "$log"; } | cut -c1-200)" ;;
        esac
    elif [ -z "$version" ] || [ -z "$schema" ]; then why="the program printed no library version and schema hash (runtime_report)"
    elif [ -z "$column" ]; then why="the program printed no column"
    elif [ "$rows" != 6 ]; then why="predicted ${rows:-no} labels for 6 rows"
    fi
    if [ -z "$why" ]; then
        GREEN=$(( GREEN + 1 ))
        echo "version $version, schema hash $schema, vendor $vendor; column $column; 6 rows predicted (${secs}s)" > "$RES/detail/$u"
        LINES+=("- $u: green: $(cat "$RES/detail/$u")")
    else
        RED=$(( RED + 1 ))
        # a program that exited 0 but did not print what it owes is red too: its rc word says so for the rows' writer
        [ "$rc" = 0 ] && echo 3 > "$RES/rc/$u"
        LINES+=("- $u: red: $why (logs/$u.log)")
    fi
done
RESULT=green; [ "$RED" -gt 0 ] && RESULT="red: $RED language(s)"
BUSY=$( { declare -F busy_of > /dev/null && busy_of "$RES/busy_cores.txt"; } || echo "not sampled")
{
    echo "# install checks $(git -C "$TREE" rev-parse HEAD 2> /dev/null) wheels $(cat "$RES/artifacts.sha256")"
    echo
    echo "languages: ${#US[@]} green: $GREEN red: $RED"
    echo "result: $RESULT"
    echo
    printf '%s\n' "${LINES[@]}"
    echo
    echo "- $(hostname): busy cores of $CORES: $BUSY; wall $(( $(date +%s) - START ))s"
} > "$RES/SUMMARY.md"
printf '%s\n' 'SUMMARY.md' 'artifacts.sha256' 'logs/*' 'rc/*' 'seconds/*' 'detail/*' >> "$RES/persist-keep.txt"
cat "$RES/SUMMARY.md"
[ "$RED" -eq 0 ] && exit 0 || exit 1
