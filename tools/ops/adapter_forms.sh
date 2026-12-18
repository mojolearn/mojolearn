#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/adapter_forms.sh -- THE LIGHT ADAPTER TIER (lane w18-stub, 2026-12-12). Andrew: "do we have super light tests
# on the adapters... not end to end just within the adapter down to c level?" Every adapter test before this one needed
# the real built core library (a 25 to 45 minute build on a rented box). This script needs no Mojo toolchain and no core:
#
#   1. builds the STAND-IN core library (src/capi/tests/stand_in/, written in Mojo: tools/ops/stand_in_build.sh, about
#      10 s, one compiler thread) as libmojolearn_core in a directory of its own, its tables and the refusals of every
#      other header function generated at build time (tools/ops/gen_stand_in.py); the loaders get the pixi
#      environment's real Mojo runtime;
#   2. runs each adapter's FORMS test over it, all adapters at once, one line per adapter:
#        python  python_capi/tests/test_stub_forms.py, test_stub_forms_typed.py (pytest; MOJOLEARN_STUB_FORMS=1)
#        go      go/mojolearn/stub_forms_test.go, stub_forms_typed_test.go (go vet, go test -tags mojolearn_stub_forms,mojolearn_env)
#        rust    rust/mojolearn/tests/stub_forms.rs, stub_forms_typed.rs and src/runtime.rs stub_forms_handles
#        cpp     cpp/tests/stub_forms.cpp, stub_forms_typed.cpp (c++ against the header-only adapter, two programs)
#        julia   julia/Mojolearn.jl/test/stub_forms.jl, stub_forms_typed.jl
#        r       r/mojolearn/tests/stub_forms.R, stub_forms_typed.R (the package installed into a library of this run;
#                it opens the stub when it loads, from MOJOLEARN_LIB_DIR, r/mojolearn/R/library.R)
#        matlab  matlab/mojolearn/tests/run_stub_forms.m with run_stub_forms_typed.m (GNU Octave; MATLAB where
#                `matlab` is on the PATH)
#        lean    lean/StubForms.lean, StubFormsTyped.lean (lake build Mojolearn:shared, then lean --run with that
#                library loaded)
#        mojo    src/mojo_api/tests/stub_forms.mojo, stub_forms_typed.mojo (needs `mojo` or `pixi`: skipped, saying
#                so, where absent)
#      The *_typed files are GENERATED (tools/ops/gen_adapters.py): every case of src/capi/tests/stand_in/
#      expected_calls.json (tools/ops/gen_expected_calls.py, from the schema alone), called with plain values, the
#      stand-in's record of each call checked against that file's lines. The stand-in answers every schema function
#      of that file with canned values.
#   3. the rows: `python3 tools/ops/verdict_table.py forms --run <ADAPTER_FORMS_DIR>` writes docs/tests/latest's
#      adapter row kind `forms`, one row per language keyed by the adapter's files, the stub, the header and the
#      schema (it refuses a red or skipped language and a dirty checkout).
#
#   bash tools/ops/adapter_forms.sh [adapter,adapter,...]      (default: every one)
#
#   env ADAPTER_FORMS_DIR   where the stub, the logs and the build trees go (default <tree>/build/adapter_forms; never
#                           /private/tmp). logs/<adapter>.log holds each adapter's whole output.
#       ADAPTER_FORMS_RUST_TARGET  the rust unit's cargo target directory (default <ADAPTER_FORMS_DIR>/work/rust): a box
#                           keeps ONE across its jobs (warm builds; cargo locks it), while each job's own stub, logs and
#                           work trees stay in its own ADAPTER_FORMS_DIR, so jobs side by side never share them
#       ADAPTER_FORMS_TIMEOUT  seconds per adapter (default 1800), where `timeout` / `gtimeout` exists
#       CC, CXX             the C and C++ compilers (default cc, c++)
#       ADAPTER_FORMS_TOOLCHAINS  a box's kept toolchains (default AT_TOOLCHAINS, else /root/.cache/mojolearn-toolchains
#                           when it exists): its Go, Rust, Julia and Lean put on the PATH
#
# Exit status: 0 when no adapter is red (a skipped adapter, whose toolchain is absent, is RED, naming what was
# missing, unless ADAPTER_FORMS_SKIP_RED=0), 1 when one is, 2 when the stub itself did not build.
#       ADAPTER_FORMS_INSTALL=1  install the selected adapters' missing toolchains first (tools/ops/adapter_toolchains.sh)
#       ADAPTER_FORMS_SKIP_RED=0 a skipped adapter is only named, not red (setting up a machine; the default is 1)
#
# WHAT IT CHECKS: that each adapter SENDS every form right (each dtype, rank 0 to 3, row- and column-major, strided
# views, text labels, every named value kind; read back from the stub's record of the call) and READS every form the
# core answers (each dtype, DST / scalar / absent / zero-width outputs, CSR, nested and dotted RESULTs, byte strings,
# label forms, state handles, warnings, every error class word and its fields, a refused set_params leaving the state).
# Also: the sizing call's real rank, shape and element dtype per array; a keyword absent against empty; a setting
# written 2 (INT) against 2.0 (FLOAT); NaN and -0.0 bits; numeric dict keys and all-number dict values; y [n,1]
# against [n]; a model loaded from bytes and from a path; a function's state handle above 2^53 read exactly; a handle
# freed exactly once; a freed or unknown handle refused; calls from threads where the language has them.
# WHAT IT CANNOT CATCH: anything the core computes or decides (numbers, refusal words and order, admission, routes, the
# verify, the real tables' threads): those are the core's, replayed over the real library by the C program
# (src/capi/tests) and the Mojo adapter, and checked by verify.
#
# EXPECTED WALL TIME (the slowest unit decides; units run side by side): the stand-in's one Mojo build first (its wall time is in logs/stub.log); python, go, cpp, r ~10-60 s each
# (go and cpp compile the adapter, r installs the package without byte-compiling); rust ~1-3 min cold, seconds warm (its
# target directory is kept here); julia ~2-5 min cold (the package's precompile; kept in the depot after), lean the
# longest cold (lake builds the generated modules once, kept in lean/.lake after), mojo ~1 min where present (plus
# the whole package's `mojo precompile` before it, not yet timed here: the release's archive step runs the same command). Warm runs:
# under a minute or two.
#
# PARALLEL PLAN (AGENTS.md hard rules): the units are the adapters, independent processes started at once, each with its
# own log and exit word; inside a unit the adapter's own tool uses the cores (cargo's jobs, lake's jobs, go's packages).
# The stand-in build is one `mojo build` of one library (tools/ops/stand_in_build.sh; its compiler threads are
# MOJOLEARN_COMPILE_JOBS, the host's cores on a rented host), before the units that load it.
set -u
TREE=$(cd "$(dirname "$0")/../.." && pwd)
cd "$TREE" || exit 2
OUT=${ADAPTER_FORMS_DIR:-$TREE/build/adapter_forms}
ALL=python,go,rust,cpp,julia,r,matlab,lean,mojo
ADAPTERS=${1:-$ALL}
CC=${CC:-cc}
CXX=${CXX:-c++}
TIMEOUT=${ADAPTER_FORMS_TIMEOUT:-1800}
mkdir -p "$OUT/stub" "$OUT/logs" "$OUT/rc" "$OUT/seconds" "$OUT/work"
OUT=$(cd "$OUT" && pwd)
STUB=$OUT/stub
W=$OUT/work
RUST_TARGET=${ADAPTER_FORMS_RUST_TARGET:-$W/rust}
say() { echo "[adapter-forms] $*"; }

# ---- 1. the stand-in library ---------------------------------------------------------------------------------------
case "$(uname -s)" in
    Darwin) EXT=dylib; RPATH="-Wl,-rpath,$STUB" ;;
    *) EXT=so; RPATH="-Wl,-rpath,$STUB" ;;
esac
command -v python3 > /dev/null || { say "python3 is needed to generate the stand-in's tables"; exit 2; }
# THE STAND-IN LIBRARY (src/capi/tests/stand_in/: one library written in Mojo, the record engine over the core's RESULT
# store, its answers data: canned.json and the schema's expected_calls.json), built once by tools/ops/stand_in_build.sh
# into $STUB as libmojolearn_core. It links the REAL Mojo runtime (libKGENCompilerRTShared, libAsyncRTMojoBindings) of
# the pixi environment: every loader is pointed at that directory (MOJOLEARN_RUNTIME_LIB_DIR, and the system loader's
# path), so no empty runtime stand-in is built any more.
# (2026-12-14: the old C stub, src/capi/tests/stub/mojolearn_stub.c with tools/ops/gen_capi_stub.py and the two empty
# runtime stand-ins it needed, is deleted: the Mojo stand-in passed every language and the deliberate-mistake check)
RT_DIR=""
# the stand-in is built only for a selection naming at least one adapter of $ALL: an unknown name is reported red
# below without a library (agent task w281: the Mojo stand-in needs pixi, which a bare PATH has not, so a selection of
# only unknown names stopped at the build with rc 2 instead of naming them)
IFS=, read -ra AS <<< "$ADAPTERS"
KNOWN=0
for a in "${AS[@]}"; do case ",$ALL," in *",$a,"*) KNOWN=1 ;; esac; done
if [ "$KNOWN" = 0 ]; then
    echo "no adapter of $ALL selected: no stand-in built" > "$OUT/logs/stub.log"
    say "stand-in: not built (no adapter of $ALL selected in '$ADAPTERS')"
elif [ -n "${ADAPTER_FORMS_STAND_IN:-}" ] && [ -f "$ADAPTER_FORMS_STAND_IN/libmojolearn_core.$EXT" ]; then
    # a stand-in built once for several runs (tools/ops/stand_in_sabotage.py): copied, not rebuilt
    cp "$ADAPTER_FORMS_STAND_IN/libmojolearn_core.$EXT" "$STUB/" && echo "prebuilt: $ADAPTER_FORMS_STAND_IN" > "$OUT/logs/stub.log"
    RT_DIR=$(pixi run bash -c 'echo "$CONDA_PREFIX/lib"' 2> /dev/null | tail -n 1)
else
    if ! bash tools/ops/stand_in_build.sh --out-dir "$STUB" > "$OUT/logs/stub.log" 2>&1; then
        say "the stand-in library did not build (logs/stub.log; the compiler's whole output: $STUB/build.log):"
        grep -E -m 12 '^stand_in_build:|error' "$OUT/logs/stub.log"
        exit 2
    fi
    RT_DIR=$(pixi run bash -c 'echo "$CONDA_PREFIX/lib"' 2> /dev/null | tail -n 1)
    [ -d "$RT_DIR" ] || { say "the pixi environment's Mojo runtime directory was not found (got '$RT_DIR')"; exit 2; }
fi
if [ "$KNOWN" = 1 ]; then
    say "stand-in: $STUB/libmojolearn_core.$EXT ($(grep -m 1 -o '[0-9]* header functions.*answered' "$OUT/logs/stub.log"); runtime $RT_DIR)"
fi

# THE TOOLCHAINS a box keeps (tools/ops/adapter_toolchains.sh, the same copy tools/ops/adapter_tests_job.sh uses;
# AGENTS.md "Keep caches"). Lane w32-tools-audit, 2026-12-12 (box job cpc1-0101: forms rc=1 on the box, green on the
# laptop): this script set the homes but not the pinned Rust toolchain unless AT_RUST_VERSION was exported (rustup was
# installed with no default toolchain, so cargo refused), and found Go, Julia and Lean only where the adapters job had
# installed them before, reading "skipped" otherwise. Now: the same environment as the adapters job when the toolchain
# directory exists; ADAPTER_FORMS_INSTALL=1 installs what the selected adapters lack first; ADAPTER_FORMS_SKIP_RED=1
# makes a skipped adapter RED, naming what was missing (where every toolchain is installable a skip is a defect, never a
# silent pass). The box job set both until 2026-12-14; no box job runs this script now (the forms run on the laptop
# before every push, AGENTS.md part 5; lane w131-tools-off-box removed the box's forms unit).
TC=${ADAPTER_FORMS_TOOLCHAINS:-${AT_TOOLCHAINS:-/root/.cache/mojolearn-toolchains}}
# (2026-12-14: a skip is red by default: a skipped adapter reads as green and tests nothing; =0 only to list what is
# missing on a machine being set up)
SKIP_RED=${ADAPTER_FORMS_SKIP_RED:-1}
# shellcheck source=adapter_toolchains.sh
. "$TREE/tools/ops/adapter_toolchains.sh"
if [ "${ADAPTER_FORMS_INSTALL:-0}" = 1 ] || [ -d "$TC" ]; then
    AT_TOOLCHAINS=$TC at_toolchains_env
    if [ "${ADAPTER_FORMS_INSTALL:-0}" = 1 ]; then
        say "toolchains: installing what $ADAPTERS lack into $TC (logs/toolchains.log)"
        at_toolchains_install "$ADAPTERS" "$OUT/logs/toolchains.log"
    fi
fi

export MOJOLEARN_CAPI_DIR="$TREE/src/capi" MOJOLEARN_LIB_DIR="$STUB" MOJOLEARN_RUNTIME_LIB_DIR="$RT_DIR"
export MOJOLEARN_LIB_NAME=mojolearn_core MOJOLEARN_STUB_FORMS=1
if [ "$EXT" = so ]; then export LD_LIBRARY_PATH="$STUB:$RT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
if [ "$EXT" = dylib ]; then export DYLD_FALLBACK_LIBRARY_PATH="$STUB:$RT_DIR${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"; fi
RPATH="$RPATH -Wl,-rpath,$RT_DIR"
TO=""
if command -v timeout > /dev/null; then TO="timeout -k 30 $TIMEOUT"; elif command -v gtimeout > /dev/null; then TO="gtimeout -k 30 $TIMEOUT"; fi

# ---- 2. the units ----------------------------------------------------------------------------------------------------
have() { command -v "$1" > /dev/null 2>&1; }
# the Python with every package the Python forms test imports (FORMS_PY_IMPORTS: numpy and pytest, and the data-frame,
# Arrow, PyTorch and scikit-learn lines of python_capi/tests/test_stub_forms.py, which are red, never skipped, without
# them), found the way tools/run_tool_tests.sh finds it: MOJOLEARN_TEST_PY, else the pixi `test` environment of this
# checkout or of the main checkout this worktree belongs to (pixi.toml [feature.test] has them all), else python3 (on
# the free runner, .github/workflows/light-checks.yml installs tools/ops/adapter_forms_requirements.txt into it).
# (lane w483: was `import numpy, pytest` only, so a python3 with those two was taken before the pixi `test`
# environment that had the rest.) One probe per candidate, once per run.
# (audit w483a) Where no Python has them all and there is no pixi, the unit FAILS, naming the interpreter it tried and
# each package it lacks: never a skip (ADAPTER_FORMS_SKIP_RED=0 would make a skip only named) and never a partial run
# whose red is nine import errors among the passes. A MOJOLEARN_TEST_PY the caller names is probed the same way and
# fails the same way (it is the caller's choice, so nothing else is tried in its place).
FORMS_PY_IMPORTS="numpy, pytest, pandas, pyarrow, polars, torch, sklearn"
forms_py() {
    local main c
    if [ -n "${MOJOLEARN_TEST_PY:-}" ]; then
        if "$MOJOLEARN_TEST_PY" -c "import $FORMS_PY_IMPORTS" > /dev/null 2>&1; then echo "$MOJOLEARN_TEST_PY"; fi
        return
    fi
    main=$(cd "$(git rev-parse --git-common-dir 2> /dev/null || echo .git)/.." 2> /dev/null && pwd)
    for c in "$TREE/.pixi/envs/test/bin/python" "${main:-$TREE}/.pixi/envs/test/bin/python" "$(command -v python3)"; do
        if [ -x "$c" ] && "$c" -c "import $FORMS_PY_IMPORTS" > /dev/null 2>&1; then echo "$c"; return; fi
    done
}
# the packages of FORMS_PY_IMPORTS that interpreter $1 cannot import (one probe each; only on the failing path)
forms_py_missing() {
    local m out=""
    for m in ${FORMS_PY_IMPORTS//,/}; do
        "$1" -c "import $m" > /dev/null 2>&1 || out="$out $m"
    done
    echo "${out# }"
}
# one unit's command, or "SKIP <why>" when its toolchain is absent
unit_cmd() {
    case "$1" in
        python)
            # BOX FIX (lane w30-groups, 2026-12-12): on the CPU box the job's worktree has no installed `test`
            # environment (the tools unit installs it, beside or never), so this read "skipped: no Python with numpy
            # and pytest" while pixi was there. Without an installed one, the pixi `test` environment through pixi
            # itself, as tools/ops/adapter_tests_job.sh's python unit runs it (`pixi run -e test`; pixi installs the
            # locked environment first); where there is no pixi either, the unit fails naming what is missing (audit
            # w483a: was a skip)
            local py why py3
            local install="install them: pixi install -e test, or pip install -r tools/ops/adapter_forms_requirements.txt"
            py=$(forms_py)
            if [ -n "$py" ]; then  # (forms_py probed it for every package)
                echo "'$py' -m pytest -q -p no:cacheprovider python_capi/tests/test_stub_forms.py python_capi/tests/test_stub_forms_typed.py"
                return
            elif [ -n "${MOJOLEARN_TEST_PY:-}" ]; then
                why="MOJOLEARN_TEST_PY=$MOJOLEARN_TEST_PY cannot import: $(forms_py_missing "$MOJOLEARN_TEST_PY")"
            elif have pixi && [ -f pixi.toml ]; then
                echo "pixi run --locked -e test python -m pytest -q -p no:cacheprovider python_capi/tests/test_stub_forms.py python_capi/tests/test_stub_forms_typed.py"
                return
            else
                py3=$(command -v python3 || true)
                why="no Python imports all of $FORMS_PY_IMPORTS and there is no pixi (python3: ${py3:-absent}${py3:+, which cannot import: $(forms_py_missing "$py3")})"
            fi
            # (audit w483a: was a run of a python3 with numpy and pytest only, red at nine imports, else a SKIP)
            echo "echo 'FAILED python forms: $why; $install' >&2; exit 1" ;;
        go)
            have go || { echo "SKIP no go"; return; }
            # (every test of the package: the forms tests, the generated typed entries and the runtime's own tests that
            # need no library, runtime_forms_test.go and runtime_table_test.go; the suites over the built library went
            # 2026-12-14); mojolearn_env with it: a -tags on the command line replaces the tag mojolearn_env.sh puts in
            # GOFLAGS, which keeps runtime_library.go's default places (Homebrew, /opt/mojolearn) out of the stub's link
            echo ". go/mojolearn/mojolearn_env.sh && cd go/mojolearn && go vet -tags mojolearn_stub_forms,mojolearn_env ./... && go test -count=1 -tags mojolearn_stub_forms,mojolearn_env ./..." ;;
        rust)
            have cargo || { echo "SKIP no cargo"; return; }
            # the forms test, the typed entries (generated) and the crate's own handle case (runtime.rs
            # stub_forms_handles); one test thread: the stub keeps ONE record of the last call per process
            echo "cd rust && RUSTFLAGS='--cfg mojolearn_stub_forms' CARGO_TARGET_DIR='$RUST_TARGET' cargo test -p mojolearn --test stub_forms --test stub_forms_typed -- --test-threads=1" \
                 "&& RUSTFLAGS='--cfg mojolearn_stub_forms' CARGO_TARGET_DIR='$RUST_TARGET' cargo test -p mojolearn --lib stub_forms_ -- --test-threads=1" ;;
        cpp)
            have "$CXX" || { echo "SKIP no $CXX"; return; }
            # the forms test and the typed entries (generated: cpp/tests/stub_forms_typed.cpp), two programs
            echo "'$CXX' -std=c++17 -O0 -pthread -I cpp/include -I src/capi cpp/tests/stub_forms.cpp -L'$STUB' -lmojolearn_core $RPATH -o '$W/cpp_stub_forms' && '$W/cpp_stub_forms'" \
                 "&& '$CXX' -std=c++17 -O0 -pthread -I cpp/include -I src/capi cpp/tests/stub_forms_typed.cpp -L'$STUB' -lmojolearn_core $RPATH -o '$W/cpp_stub_forms_typed' && '$W/cpp_stub_forms_typed'" ;;
        julia)
            have julia || { echo "SKIP no julia"; return; }
            # A PROJECT ENVIRONMENT OF THIS RUN (2026-12-15: the unit went red in a worktree whose package directory held
            # an old ignored Manifest.toml from earlier runs, written by `--project=julia/Mojolearn.jl` with the
            # package's dependencies of then). The package is developed into a fresh environment under this run's work
            # directory (its Project.toml and Manifest.toml are written there, re-made every run), and the tests run in
            # that environment: nothing is written into julia/Mojolearn.jl, and a leftover Manifest there decides
            # nothing. The depot stays the user's (its registries and precompiled caches are kept: AGENTS.md "Keep
            # caches"); Test comes from the standard library on the default load path, as with --project before
            echo "rm -rf '$W/julia_env' && mkdir -p '$W/julia_env'" \
                 "&& julia --project='$W/julia_env' -O0 -e 'using Pkg; Pkg.develop(path = ARGS[1]); Pkg.instantiate()' '$TREE/julia/Mojolearn.jl'" \
                 "&& julia --project='$W/julia_env' -O0 julia/Mojolearn.jl/test/stub_forms.jl" \
                 "&& julia --project='$W/julia_env' -O0 julia/Mojolearn.jl/test/stub_forms_typed.jl" ;;
        r)
            { have R && have Rscript; } || { echo "SKIP no R"; return; }
            Rscript -e 'quit(status = !requireNamespace("testthat", quietly = TRUE))' > /dev/null 2>&1 \
                || { echo "SKIP R has no testthat"; return; }
            echo "rm -rf '$W/rlib' && mkdir -p '$W/rlib' && R CMD INSTALL --preclean --no-byte-compile --no-docs --no-multiarch --library='$W/rlib' r/mojolearn && R_LIBS='$W/rlib' Rscript r/mojolearn/tests/stub_forms.R && R_LIBS='$W/rlib' Rscript r/mojolearn/tests/stub_forms_typed.R" ;;
        matlab)
            if have octave && have mkoctfile; then
                echo "octave --no-gui --quiet --eval \"addpath('matlab/mojolearn/tests'); exit(run_stub_forms())\""
            elif have matlab; then
                echo "matlab -batch \"addpath('matlab/mojolearn/tests'); exit(run_stub_forms())\""
            else
                echo "SKIP no octave (with mkoctfile) or matlab"
            fi ;;
        lean)
            have lake || { echo "SKIP no lake (elan)"; return; }
            echo "cd lean && lake build Mojolearn:shared && lib=\$(ls .lake/build/lib/*Mojolearn*.$EXT 2> /dev/null | head -n 1) && [ -n \"\$lib\" ] && lake env lean --load-dynlib=\"\$lib\" --run StubForms.lean && lake env lean --load-dynlib=\"\$lib\" --run StubFormsTyped.lean" ;;
        mojo)
            # BOX FIX (lane w30-groups, 2026-12-12): a bare `mojo` was taken first, and on the box that is the pixi
            # environment's binary on the PATH without the environment's activation: "unable to locate module 'std'".
            # The compile now goes through pixi as src/mojo_api/LINKING.md's build (`pixi run mojo build -j 1 -I src
            # ...`), a bare mojo only where there is no pixi. The run puts
            # the REAL Mojo runtime ($CONDA_PREFIX/lib inside pixi) before this run's stand-in directory on the loader
            # path (the stand-in links the same runtime, step 1); the core it links is the stand-in's (the only one there).
            # FIRST the whole package (2026-12-15, AGENTS.md part 6: `mojo build` of a program type-checks only what the
            # program uses; the generated Mojo adapter held two functions that did not compile until `mojo precompile`
            # of the whole package ran in the release's archive step): the release's own precompile of src/mojo_api
            # (tools/ops/native_archive.py mojo, the one command; its package into $W, never shipped from here), so a
            # function no program calls fails here, per change, not at the release. Each of the three compiles (the
            # precompile and the two program builds) holds a compile slot (tools/compile_slot.sh: the laptop's slot
            # count and its one compiler thread, like every Mojo compile there; on a box the same lock costs nothing,
            # this unit being its only Mojo compile). Nothing is written into the checkout's tracked files: the package,
            # its stage and the programs go under $W (ADAPTER_FORMS_DIR, build/adapter_forms by default, ignored), and
            # the precompile's pixi run is --frozen (pixi.lock is not rewritten).
            if have pixi && [ -f pixi.toml ] && pixi run mojo --version > /dev/null 2>&1; then
                echo "bash tools/compile_slot.sh python3 -B tools/ops/native_archive.py mojo --out '$W/mojo_api_package'" \
                     "&& bash tools/compile_slot.sh pixi run mojo build -j 1 -I src -o '$W/mojo_stub_forms' -Xlinker -L'$STUB' -Xlinker -lmojolearn_core -Xlinker -rpath -Xlinker '$STUB' src/mojo_api/tests/stub_forms.mojo" \
                     "&& pixi run bash -c 'LD_LIBRARY_PATH=\"\$CONDA_PREFIX/lib:\$0\" exec \"\$1\"' '$STUB' '$W/mojo_stub_forms'" \
                     "&& bash tools/compile_slot.sh pixi run mojo build -j 1 -I src -o '$W/mojo_stub_forms_typed' -Xlinker -L'$STUB' -Xlinker -lmojolearn_core -Xlinker -rpath -Xlinker '$STUB' src/mojo_api/tests/stub_forms_typed.mojo" \
                     "&& pixi run bash -c 'LD_LIBRARY_PATH=\"\$CONDA_PREFIX/lib:\$0\" exec \"\$1\"' '$STUB' '$W/mojo_stub_forms_typed'"
            elif have mojo; then
                echo "bash tools/compile_slot.sh python3 -B tools/ops/native_archive.py mojo --out '$W/mojo_api_package' --mojo mojo" \
                     "&& bash tools/compile_slot.sh mojo build -j 1 -I src -o '$W/mojo_stub_forms' -Xlinker -L'$STUB' -Xlinker -lmojolearn_core -Xlinker -rpath -Xlinker '$STUB' src/mojo_api/tests/stub_forms.mojo && '$W/mojo_stub_forms'" \
                     "&& bash tools/compile_slot.sh mojo build -j 1 -I src -o '$W/mojo_stub_forms_typed' -Xlinker -L'$STUB' -Xlinker -lmojolearn_core -Xlinker -rpath -Xlinker '$STUB' src/mojo_api/tests/stub_forms_typed.mojo && '$W/mojo_stub_forms_typed'"
            else
                echo "SKIP no Mojo toolchain (the light tier needs none; this one unit does)"
            fi ;;
        *) echo "SKIP unknown adapter $1 (adapters: $ALL)" ;;
    esac
}
START=$(date +%s)
pids=()
for a in "${AS[@]}"; do
    cmd=$(unit_cmd "$a")
    rm -f "$OUT/rc/$a" "$OUT/seconds/$a"
    if [ "${cmd#SKIP }" != "$cmd" ]; then
        echo "${cmd#SKIP }" > "$OUT/logs/$a.log"
        echo skip > "$OUT/rc/$a"
        echo 0 > "$OUT/seconds/$a"
        continue
    fi
    (
        s=$(date +%s)
        echo "\$ $cmd"
        $TO bash -c "$cmd" < /dev/null
        echo $? > "$OUT/rc/$a"
        echo $(( $(date +%s) - s )) > "$OUT/seconds/$a"
    ) > "$OUT/logs/$a.log" 2>&1 &
    pids+=($!)
done
say "PARALLEL PLAN: ${#pids[@]} adapter units at once on $(getconf _NPROCESSORS_ONLN 2> /dev/null || echo '?') cores"
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done

RED=0
for a in "${AS[@]}"; do
    rc=$(cat "$OUT/rc/$a" 2> /dev/null || echo none)
    secs=$(cat "$OUT/seconds/$a" 2> /dev/null || echo '?')
    case "$rc" in
        0) echo "$a: green (${secs}s)" ;;
        skip)
            if [ "$SKIP_RED" = 1 ]; then
                RED=$((RED + 1)); echo "$a: red: skipped (a skipped adapter tests nothing): $(head -n 1 "$OUT/logs/$a.log") (logs/toolchains.log)"
            else
                echo "$a: skipped: $(head -n 1 "$OUT/logs/$a.log")"
            fi ;;
        124|137) RED=$((RED + 1)); echo "$a: red: stopped at the ${TIMEOUT}s deadline (logs/$a.log)" ;;
        *) RED=$((RED + 1))
           echo "$a: red (rc $rc, ${secs}s): $(grep -m 1 -a -E 'FAIL|Error|error|panicked|Failed' "$OUT/logs/$a.log" | cut -c1-200)" ;;
    esac
done
say "wall $(( $(date +%s) - START ))s; logs in $OUT/logs"
# each change of the generated Go package leaves a 430 MB archive in Go's build cache: the old ones of this package go
case ",$ADAPTERS," in *go*) python3 tools/ops/go_cache_trim.py || say "go_cache_trim failed (nothing depends on it)" ;; esac
# ---- 3. THE DELIBERATE-MISTAKE CHECK (tools/ops/stand_in_sabotage.py): after a green run of EVERY language, every kind
# of mistake in every language's adapter must turn its forms test red (about 5 minutes on the laptop: the stand-in is
# built once, the nine languages side by side, the kinds of one language one after another; the tree is restored and
# compared byte for byte). Not run by the check itself (it calls this script with ADAPTER_FORMS_STAND_IN set), nor for a
# subset of languages; ADAPTER_FORMS_SABOTAGE=0 leaves it out for a quick local run (the release freeze runs it always).
if [ "$RED" -eq 0 ] && [ -z "${ADAPTER_FORMS_STAND_IN:-}" ] && [ "$ADAPTERS" = "$ALL" ] && [ "${ADAPTER_FORMS_SABOTAGE:-1}" != 0 ]; then
    # --reuse: a language whose stored result (kind `sabotage` in docs/tests/latest/verdicts-forms.tsv) passed at the
    # key its files have now is reused, every other one executed (tools/ops/verdict_table.py, THE DELIBERATE-MISTAKE
    # ROWS); the release freeze runs them all
    sab_rc=0
    python3 tools/ops/stand_in_sabotage.py --reuse --out "$OUT/sabotage" > "$OUT/logs/sabotage.log" 2>&1 || sab_rc=$?
    grep -E '^stand_in_sabotage: [a-z]+ (executed|reused)' "$OUT/logs/sabotage.log" | sed 's/^stand_in_sabotage: /[adapter-forms] deliberate mistakes: /'
    if [ "$sab_rc" -eq 0 ]; then
        say "deliberate mistakes: every kind of every language caught (logs/sabotage.log)"
    else
        RED=$((RED + 1))
        say "deliberate mistakes: NOT PROVEN (logs/sabotage.log):"
        grep -E 'GREEN|ERROR|differs|NOT PROVEN' "$OUT/logs/sabotage.log" | head -n 20
    fi
fi
[ "$RED" -eq 0 ]
