#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/install_checks.sh -- THE INSTALL CHECK OF EVERY LANGUAGE, once at the release (AGENTS.md part 2 "One install
# check per language at the release"; the publish gate, tools/ops/verdict_table.py install_gate, wants its rows).
#
#   INSTALL_DIST=<the release's Linux dist/> [INSTALL_NATIVE=<its native/>] MOJOLEARN_RESULTS_DIR=<dir> \
#       bash tools/ops/install_checks.sh [lang,lang]
#
# Run from the checkout of the release's commit (its adapters' sources and the programs below are read from it). For
# each language: what a user does to install the released package for that language, into a FRESH directory of this
# run, then the language's own small program, kept beside its adapter, from the INSTALLED package, over the REAL core
# library of the release (never the stand-in): KMeans, 2 clusters, seed 0, the same 6 rows in every
# program. A program passes when it exits 0, printed the library's version, vendor and schema hash
# (runtime_report: the `INSTALL_CHECK report` line) and its column (`INSTALL_CHECK column`), and predicted one label
# per row (`INSTALL_CHECK rows 6`). The fit is the same everywhere only so it is one thing to maintain: nothing
# compares the languages with each other.
#
#   python  a fresh venv: `pip install --no-index --find-links <dist> mojolearn` (the release's wheels), numpy from the
#           index; python_capi/install_check/install_check.py run with `python -I` from the work directory, no library
#           variable set (the package loads its own lib/); then `mojolearn unpack --check`: the packed GPU
#           sets (tools/ops/packed_sets.py) unpacked from the installed wheels and every file checked
#   go      a fresh module requiring github.com/mojolearn/mojolearn/go/mojolearn at the release's version, fetched as
#           `go get` fetches it from a module proxy directory made of the commit's go/mojolearn (GOPROXY=file://, no
#           replace, fresh module cache, offline from the real GitHub); the core archive unpacked into /opt/mojolearn,
#           where the package looks with nothing set (go/mojolearn/runtime_library.go); go/install_check/main.go built and run with no MOJOLEARN_*,
#           CGO_* or library path variable (docs/release/GO.md)
#   rust    the crates as the release publishes them: the commit's rust/ (git archive) packed and verified by
#           `cargo publish --dry-run --workspace` (each .crate under crates.io's 10 MiB, its version the library's);
#           a fresh Cargo project outside the repository depending on `mojolearn = "=<version>"`, crates.io replaced
#           by a directory source of those two .crate files, built offline with an empty CARGO_HOME and only
#           MOJOLEARN_LIB_DIR (the archive's lib/) set; the two crates' documentation built as docs.rs does, with no
#           library; rust/install_check/main.rs (and its build.rs, the README's rpath lines) run with nothing set
#   cpp     a fresh CMake project outside the checkout over the core archive ALONE: find_package(mojolearn <version>)
#           with CMAKE_PREFIX_PATH at the unpacked archive (its include/mojolearn/ headers and lib/cmake/mojolearn/
#           package, tools/ops/native_archive.py; no add_subdirectory, no MOJOLEARN_* variable: the library is the one
#           lib/mojolearn_select chooses); cpp/install_check/install_check.cpp
#   julia   a CLEAN depot and environment: the commit's julia/Mojolearn.jl as a git package of its own, `Pkg.add` (as
#           General installs it), its Artifacts.toml naming the release's native archives (tools/ops/julia_artifacts.jl,
#           file:// URLs; INSTALL_JULIA_ARTIFACTS=committed: the commit's own file and its GitHub URLs); with no
#           MOJOLEARN_* variable: julia/install_check/install_check.jl (its library under the depot), then
#           Pkg.test("Mojolearn") (julia/Mojolearn.jl/test/runtests.jl)
#   r       `R CMD build` of a copy of r/mojolearn as it is (the package carries no record of a release), `R CMD check
#           --as-cran` of that tarball with no library (zero ERROR and WARNING; every NOTE printed; 00check.log kept
#           as logs/r-00check.log), `R CMD INSTALL --library=<fresh>`; r/install_check/install_check.R with that
#           library and NO MOJOLEARN_* variable: it runs install_mojolearn(from = file://<a directory of this run with
#           the release's manifest, tools/ops/native_archive.py manifest, and its archives>) into a fresh user data
#           directory (the release matched to the package, every sha256 checked before unpacking; a wrong pinned
#           sha256 and a release the package does not work with both refused), then fits and predicts with the
#           library it installed
#   matlab  a copy of matlab/mojolearn, `build_mojolearn` there (GNU Octave; MATLAB where `matlab` is on the PATH);
#           matlab/install_check/install_check.m
#   lean    the commit's committed lean/ at lean/ of a git repository of this run tagged v<version>
#           (docs/release/LEAN4.md); a fresh Lake project outside the checkout requiring it as a user requires it from
#           this repository (`require ... from git "file://..." @ "v<version>" / "lean"`), built with only
#           MOJOLEARN_LIB_DIR set (the core archive unpacked in a user directory); lean/install_check/Main.lean run with
#           NO variable set, its library required to be that directory's
#   mojo    the core archive ALONE: `mojo build -I <archive>/lib/mojo` (the Mojo API's precompiled package
#           mojo_api.mojoc, tools/ops/native_archive.py mojo) linked as src/mojo_api/LINKING.md says, the library the
#           one lib/mojolearn_select chooses, by the checkout's pinned Mojo (a user's own toolchain; no source of the
#           checkout on the import path); src/mojo_api/install_check/install_check.mojo, copied out of the checkout
#   brew    the release's Homebrew formula (tools/ops/native_archive.py formula from packaging/homebrew/mojolearn.rb.in,
#           its URL the core archive's file here) in a LOCAL tap (a git directory of this run), `brew install`, `brew
#           test` (the formula's own test: a C program compiled against the installed header and library, its library
#           version and C interface version checked); then uninstalled and untapped. ON macOS arm64 ONLY: its row is
#           the macOS release leg's (tools/release_capi.py smoke-macos runs `install_checks.sh brew` on the Mac over
#           dist/macos and native/macos; tools/ops/verdict_table.py brew writes the row, the publish gate requires it).
#           Anywhere else (the Linux release build, where the box runs as root and has no Homebrew) the unit is not
#           run: its rc word is `elsewhere` and its SUMMARY line says "not on this machine", never green, never red
#   c       INSTALL_PROGRAM=cross_language only (the one-time cross-language identity test's C row, never a release row):
#           src/capi/tests/cross_language/cross_language.c compiled by cc against the core archive's include/ and the library
#           its lib/mojolearn_select chooses (rpath), run with no variable set
#   env INSTALL_PROGRAM  install_check (default) | cross_language: which program every unit builds and runs from
#                        <its directory>/<program>/ (below, where PROG is set). With cross_language each unit installs its
#                        language as a user of this machine does, its GPU's library included (R: gpu = "nvidia" / "amd";
#                        Lean: the vendor archive; Go: mojolearn_env.sh over the unpacked archive), and leaves out what
#                        only judges the package itself and is the release's, run once there: R CMD check, Pkg.test,
#                        the docs.rs build, `mojolearn unpack --check`
# Every language but Python, Go, brew, Julia, R (whose package installs the archive itself, install_mojolearn(), as
# a user's does), Lean 4 (its own unpacked copy of the archive, one variable at build time), C++ and Mojo (the archive
# alone, with no variable) takes the core library, its units and its runtime closure (MOJOLEARN_LIB_DIR =
# MOJOLEARN_RUNTIME_LIB_DIR) and the headers (MOJOLEARN_CAPI_DIR) from the release's NATIVE ARCHIVE (INSTALL_NATIVE: the
# core wheel's library files byte for byte with the commit's headers, the C++ adapter's CMake package and the Mojo
# API's package, tools/ops/native_archive.py archive; unpacked once), what a user of those languages downloads; the
# per-language packages the release does not build yet are listed in each program's header. So Python, Go, Rust, brew,
# Julia, Lean 4, C++, Mojo and the archive install what a user installs (Go's module zip is made here from the commit,
# as the module proxy makes it from the release's tag; Rust's are the .crate files cargo packs for crates.io; Lean 4's
# package is the commit's lean/ required by tag with subDir, as from the release's tag; C++'s and Mojo's are in the
# archive); every other language installs its adapter's SOURCE from the checkout over the archive, and its row says
# so: each unit prints `INSTALL_CHECK from <what it installed>`, which its detail line and its row carry.
#
# NETWORK. The checks download only what installing that language needs, and nothing of ours: python numpy from PyPI
# (the package's numpy extra); julia the General registry into its clean depot (the adapter's own dependencies are
# standard libraries; its artifacts are the local archives, file://, unless INSTALL_JULIA_ARTIFACTS=committed); lean
# the toolchain of lean/lean-toolchain through elan when absent; rust's packing step (`cargo publish --dry-run`) reads
# the crates.io index (the optional ndarray's entries: a crate's Cargo.lock resolves every feature) and uploads nothing,
# and its consumer is built offline from the packed crates. Go (GOPROXY=file:// of a directory, GOTOOLCHAIN=local) is
# run offline: the adapter has no third-party dependency, so a download there would be a defect. The go unit writes
# /opt/mojolearn (the box runs as root; it refuses a /opt/mojolearn it did not make, and removes its own after). R,
# C++, MATLAB/Octave and Mojo need none. The toolchains themselves come from
# tools/ops/adapter_toolchains.sh (apt, go.dev, rustup, julialang, elan; kept in AT_TOOLCHAINS); brew is the Mac's own
# Homebrew and downloads nothing of ours (the archive is a local file). A red language whose
# log shows a failed download is the network's, not ours: its SUMMARY line names what that unit downloads; run it again
# alone (`... install_checks.sh <lang>`).
#
#   env INSTALL_DIST     (required) the release's wheels of this machine's platform and their SHA256SUMS (Linux:
#                        tools/ops/capi_release_build_job.sh dist/; the Mac, brew only: the release's dist/macos); every
#                        file is checked against SHA256SUMS before anything is installed
#       INSTALL_NATIVE   the release's native archives and their NATIVE-SHA256SUMS (default: native/ beside INSTALL_DIST,
#                        as tools/ops/capi_release_build_job.sh writes them); checked the same way
#       INSTALL_JULIA_ARTIFACTS  generated (default) or committed: where the julia unit's Artifacts.toml comes from (its
#                        unit, below)
#       INSTALL_EXPECT_AUTO  ON A GPU MACHINE (the GPU gates, tools/ops/capi_gpu_gate_job.sh: e.g.
#                        INSTALL_EXPECT_AUTO=mojolearn_core_gfx942_identical bash tools/ops/install_checks.sh): the
#                        library the languages that link the core when a program is built (go, rust, cpp, mojo: the
#                        only languages of such a run, and its default) must take with NO name given. The vendor
#                        archive of INSTALL_NATIVE that holds it is unpacked over the core archive (what a user with
#                        that GPU does); the go unit sources go/mojolearn/mojolearn_env.sh (a plain `go build` runs no
#                        program and links the CPU library); each language is green only when its program reports
#                        that library's vendor. THE ROWS OF SUCH A RUN HAVE THEIR OWN NAMES, <language>-<vendor>
#                        (go-hip, cpp-cuda: rc/, seconds/, logs/ and detail/ carry them), so they are never read as,
#                        or written over, the Linux build's rows of the same languages. On AMD one more row,
#                        bound-hip (THE BOUND ROW, below): the device memory a linked program holds when it is started
#                        with MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE unset, read from the kernel driver. The
#                        linked programs always run with that variable unset: the AMD library sets it itself at its
#                        first use (src/core/process_setup.mojo). With the switch of the linked default on AMD off
#                        (adapters/select/mojolearn_select.c SEL_LINKED_AMD 0) the AMD rows require the CPU library
#                        instead, and there is no bound row
#       INSTALL_PYTHON   the Python of the venv (default python3; 3.10 or later)
#       INSTALL_TIMEOUT  seconds per language (default 1800); the language's whole process group is stopped after it
#       INSTALL_WORK     the fresh install directories (default: a new directory under ${TMPDIR:-/tmp}, never inside
#                        the checkout or the results, removed at the end unless INSTALL_KEEP_WORK=1); given, it must be
#                        new or empty
#       AT_TOOLCHAINS    where the toolchains are installed once and kept (tools/ops/adapter_toolchains.sh)
#       MOJOLEARN_RESULTS_DIR  results: rc/<lang>, seconds/<lang>, logs/<lang>.log, detail/<lang> (the version, the
#                        schema hash, the vendor and the column the program printed, and what it installed from),
#                        artifacts.sha256 (the sha256 of SHA256SUMS: the install rows' key holds it; the native
#                        archives are repackaged from those wheels), native.sha256 (the sha256 of NATIVE-SHA256SUMS), commit (the
#                        checkout's commit: the rows' writer refuses another), toolchains.log, SUMMARY.md, busy_cores.txt
# The rows: `python3 tools/ops/verdict_table.py install --run <MOJOLEARN_RESULTS_DIR>` (tools/release_capi.py does it
# after the release's Linux build). A missing toolchain is RED, naming it, never skipped.
#
# PARALLEL PLAN (AGENTS.md hard rules). The units are the nine languages and brew, independent (each its own fresh
# directory, log and exit word), run side by side, as many at once as the allocation has cores (at most ten; go and brew
# take turns, as both write Homebrew's default prefix or read it: homebrew_prefix_lock); inside a unit the
# builds use every core (cargo's and Lake's defaults, `cmake --build -j <cores>`, go's); `mojo build` compiles one
# program with one compiler thread (AGENTS.md "One compiler thread per unit"). As many units at once also as the
# machine's memory holds: 0.8 of it / INSTALL_UNIT_PEAK_MB (default 4096: an ESTIMATE of one unit's build until a run
# measures it; a 16 GB laptop then runs three, a rented box all of them). Busy cores of total are sampled into busy_cores.txt. Exit status: 0 when
# every language run here passed (a unit not on this machine, brew off the Mac, is neither), 1 when one did not, 2
# when the inputs are not there (SUMMARY.md then says why).
set -u
TREE=$(pwd)
say() { echo "[$(date -u +%H:%M:%S) install-checks] $*"; }
# THE MAC (the brew unit's run, tools/release_capi.py smoke-macos): macOS has no GNU sha256sum or timeout. shasum -a 256
# reads and writes the same "<sha256>  <file>" lines (-c, --quiet); gtimeout (GNU coreutils) is GNU timeout; without it
# perl's alarm stops the unit's shell at the deadline (exit 142, read as the deadline below)
command -v sha256sum > /dev/null 2>&1 || sha256sum() { shasum -a 256 "$@"; }
deadline() {  # <seconds> <command...>: the command, stopped at the deadline
    local secs=$1; shift
    if command -v timeout > /dev/null 2>&1; then timeout -k 30 "$secs" "$@"
    elif command -v gtimeout > /dev/null 2>&1; then gtimeout -k 30 "$secs" "$@"
    else perl -e 'alarm shift @ARGV; exec @ARGV or exit 127' "$secs" "$@"
    fi
}
RES=${MOJOLEARN_RESULTS_DIR:?install_checks.sh needs MOJOLEARN_RESULTS_DIR (the results directory)}
DIST=${INSTALL_DIST:?install_checks.sh needs INSTALL_DIST (the release dist/ with the wheels and SHA256SUMS)}
ALL=python,go,rust,cpp,julia,r,matlab,lean,mojo,brew
LINKED=go,rust,cpp,mojo   # the languages that link the core when a program is built: the GPU machine's rows
# THE PROGRAM EACH UNIT BUILDS AND RUNS (INSTALL_PROGRAM): install_check (the default: the release's install checks,
# <lang>/install_check/) or cross_language, the ONE-TIME CROSS-LANGUAGE IDENTITY TEST's case runners
# (<lang>/cross_language/, generated by tools/ops/gen_adapters.py from tools/ops/cross_language_cases.txt; started only
# by tools/ops/cross_language_once_job.sh, never by a release, a tier or a workflow: docs/verification/
# CROSS_LANGUAGE_ONCE.md). The same install of every language either way; with cross_language the units are the ten
# languages (C instead of brew), every one of them on a GPU machine (each must load that GPU's library), and a program
# passes when it exits 0, printed the library's report and its XLANG_END line (its digests are the test's to judge).
PROG=${INSTALL_PROGRAM:-install_check}
case "$PROG" in
    install_check) ;;
    cross_language) ALL=c,python,go,rust,cpp,julia,r,matlab,lean,mojo; LINKED=$ALL ;;
    *) echo "install_checks.sh: INSTALL_PROGRAM is install_check or cross_language, not '$PROG'" >&2; exit 2 ;;
esac
LANGS=${1:-${INSTALL_LANGS:-$([ -n "${INSTALL_EXPECT_AUTO:-}" ] && echo "$LINKED" || echo "$ALL")}}
PY=${INSTALL_PYTHON:-python3}
TIMEOUT=${INSTALL_TIMEOUT:-1800}
LIB_NAME=mojolearn_core
# the Go package's default directory for the native archive (go/mojolearn/runtime_library.go; the go unit unpacks the
# release's archive there and removes it after)
GO_DEFAULT_DIR=/opt/mojolearn
mkdir -p "$RES/logs" "$RES/rc" "$RES/seconds" "$RES/detail" && RES=$(cd "$RES" && pwd)
printf '%s\n' 'SUMMARY.md' 'artifacts.sha256' 'native.sha256' 'commit' 'toolchains.log' 'busy_cores.txt' 'logs/*' \
    'rc/*' 'seconds/*' 'detail/*' >> "$RES/persist-keep.txt"
setup_fail() {  # <why>: the inputs are not there; SUMMARY.md says so (the rows' writer and the job summary read it)
    say "$1"
    printf '# install checks %s\n\nlanguages: 0 green: 0 red: 0\nresult: red: setup: %s\n' \
        "$(git -C "$TREE" rev-parse HEAD 2> /dev/null)" "$1" > "$RES/SUMMARY.md"
    exit 2
}
[ -f "$TREE/src/capi/mojolearn_core.h" ] || setup_fail "run from the checkout of the release (no src/capi/mojolearn_core.h in $TREE)"
[ -f "$DIST/SHA256SUMS" ] || setup_fail "no SHA256SUMS in $DIST (INSTALL_DIST)"
DIST=$(cd "$DIST" && pwd)
NATIVE=${INSTALL_NATIVE:-$(dirname "$DIST")/native}
[ -f "$NATIVE/NATIVE-SHA256SUMS" ] \
    || setup_fail "no NATIVE-SHA256SUMS in $NATIVE (INSTALL_NATIVE: the release's native archives, tools/ops/native_archive.py archive)"
NATIVE=$(cd "$NATIVE" && pwd)
# the commit the programs and the adapters' sources are read from (tools/ops/verdict_table.py write_install refuses a
# run of another commit than the checkout it writes the rows at)
git -C "$TREE" rev-parse HEAD > "$RES/commit" 2> /dev/null || setup_fail "$TREE is not a git checkout (its commit is the rows')"
# the fresh install directories: never in the checkout, never in the results (the persisted bundle walks the results)
if [ -n "${INSTALL_WORK:-}" ]; then
    W=$INSTALL_WORK
    mkdir -p "$W" && [ -z "$(ls -A "$W")" ] || setup_fail "INSTALL_WORK $W is not a new or empty directory"
    W=$(cd "$W" && pwd)
else
    # TMPDIR ends in "/" on macOS: without the trim the work directory is ".../T//mojolearn-...", and a program that
    # prints the path normalized (Julia's depot) then differs from it by that one character
    _tmp=${TMPDIR:-/tmp}; _tmp=${_tmp%/}
    W=$(mktemp -d "$_tmp/mojolearn-install-checks.XXXXXX") || setup_fail "no work directory under $_tmp"
fi
case "$W/" in "$TREE"/*|"$RES"/*) setup_fail "the work directory $W is inside the checkout or the results" ;; esac
if [ -f "$TREE/tools/ops/box_cores_lib.sh" ] && [ -r /proc/meminfo ]; then
    # shellcheck source=box_cores_lib.sh
    . "$TREE/tools/ops/box_cores_lib.sh"
    CORES=$(alloc_cores)
else
    CORES=$(getconf _NPROCESSORS_ONLN 2> /dev/null || echo 1)
fi
START=$(date +%s)

# ---- the release's artifacts: every file of SHA256SUMS and NATIVE-SHA256SUMS as listed, then the core archive of this
# machine's platform unpacked once (the wheels' tags name it: manylinux_*_x86_64, macosx_*_arm64)
( cd "$DIST" && sha256sum -c --quiet SHA256SUMS ) > "$RES/logs/sha256sums.log" 2>&1 \
    || setup_fail "the wheels in $DIST do not match their SHA256SUMS (logs/sha256sums.log)"
( cd "$NATIVE" && sha256sum -c --quiet NATIVE-SHA256SUMS ) >> "$RES/logs/sha256sums.log" 2>&1 \
    || setup_fail "the archives in $NATIVE do not match their NATIVE-SHA256SUMS (logs/sha256sums.log)"
sha256sum "$DIST/SHA256SUMS" | cut -d' ' -f1 > "$RES/artifacts.sha256"
sha256sum "$NATIVE/NATIVE-SHA256SUMS" | cut -d' ' -f1 > "$RES/native.sha256"
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) NATIVE_TAG="manylinux_*_x86_64"; BREW_PLATFORM=linux-x86_64 ;;
    Darwin-arm64) NATIVE_TAG="macosx_*_arm64"; BREW_PLATFORM=macos-arm64 ;;
    *) setup_fail "no native archive is built for $(uname -s) $(uname -m)" ;;
esac
# the core archive is mojolearn-<version>-<tag>.tar.gz (a vendor's is mojolearn-nvidia-..., mojolearn-amd-...)
NATIVE_CORE=$(ls "$NATIVE"/mojolearn-[0-9]*-$NATIVE_TAG.tar.gz 2> /dev/null | head -n 1)
[ -n "$NATIVE_CORE" ] || setup_fail "no core archive mojolearn-<version>-$NATIVE_TAG.tar.gz in $NATIVE"
mkdir -p "$W/native" && tar -C "$W/native" -xzf "$NATIVE_CORE" > "$RES/logs/unpack.log" 2>&1 \
    || setup_fail "the core archive $(basename "$NATIVE_CORE") did not unpack (logs/unpack.log)"
LIB=$(ls -d "$W"/native/mojolearn-*/lib 2> /dev/null | head -n 1)
INC=$(ls -d "$W"/native/mojolearn-*/include 2> /dev/null | head -n 1)
[ -n "$LIB" ] && { [ -f "$LIB/lib$LIB_NAME.so" ] || [ -f "$LIB/lib$LIB_NAME.dylib" ]; } \
    || setup_fail "no lib/lib$LIB_NAME in the core archive $(basename "$NATIVE_CORE")"
[ -n "$INC" ] && [ -f "$INC/mojolearn_core.h" ] || setup_fail "no include/mojolearn_core.h in the core archive $(basename "$NATIVE_CORE")"
# the library choice as a program (tools/ops/capi_wheel.py SELECT_PROGRAM), which the adapters that link when they are
# built run (Go's mojolearn_env.sh, Rust's build.rs, the C++ package): it must come out of the archive runnable
[ -x "$LIB/mojolearn_select" ] || setup_fail "no runnable lib/mojolearn_select in the core archive $(basename "$NATIVE_CORE")"
# THE NATIVE COMMAND LINE (src/cli/, tools/ops/cli_program.py), which every language's package has beside the library: out
# of the archive runnable, it finds that library with no variable set and says the release's version. An archive whose
# package step made none is checked without it (nothing else here needs it, the verify least of all); a release's wheels
# must hold it by their audit (tools/ops/capi_wheel.py audit --require command-line)
if [ -e "$LIB/mojolearn" ]; then
    [ -x "$LIB/mojolearn" ] || setup_fail "lib/mojolearn is not runnable in the core archive $(basename "$NATIVE_CORE")"
    CLI_SAID=$(env -u MOJOLEARN_LIB_DIR -u MOJOLEARN_LIB_NAME -u MOJOLEARN_LIB -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH \
        "$LIB/mojolearn" --version 2> "$RES/logs/command-line.log") || true
    CLI_WANT="mojolearn $(basename "$(dirname "$LIB")" | sed 's/^mojolearn-//')"
    [ "${CLI_SAID%%$'\n'*}" = "$CLI_WANT" ] || setup_fail "lib/mojolearn --version said '${CLI_SAID:-nothing}', not '$CLI_WANT' (logs/command-line.log)"
else
    say "no native command line in the core archive $(basename "$NATIVE_CORE"): not checked"
fi
# THE ONE SWITCH OF THE LINKED DEFAULT ON AMD (adapters/select/mojolearn_select.c, at main: `#define SEL_LINKED_AMD 1`,
# the AMD library with no name given; 0, the CPU library and a note). The archive's program is built from this commit's
# file, so the line read here is the rule the program has, and the checks below expect the answer it gives: turning
# the default back is that one line, with no edit here.
LINKED_AMD=$(sed -n 's/^#define SEL_LINKED_AMD \([01]\)$/\1/p' "$TREE/adapters/select/mojolearn_select.c" | head -n 1)
[ -n "$LINKED_AMD" ] || setup_fail "no '#define SEL_LINKED_AMD <0|1>' line in adapters/select/mojolearn_select.c (the switch of the linked default on AMD)"
# THE LIBRARY CHOICE ON AN AMD MACHINE, TESTED WITHOUT ONE (Linux, where the AMD probe is: it reads the kernel driver's
# topology files, and the program form's test variable MOJOLEARN_SELECT_KFD_ROOT names another directory of that
# layout, adapters/select/mojolearn_select.c "A TEST VARIABLE"; the program says on stderr that it is set, which the
# log keeps). A directory of this run holds the archive's columns.json with its CPU and AMD libraries as empty
# files (the choice asks only whether a listed file exists; no NVIDIA file, so a GPU of the machine is not probed) and a
# topology of one node of the AMD library's architecture (gfx942 is gfx_target_version 90402: major, minor, stepping
# in hex). With no name given the program must answer the AMD `identical` library where the node is, as it answers
# NVIDIA's (the CPU library with the switch off), and the CPU library where there is no node. A release with no AMD
# library has nothing to test.
if [ "$(uname -s)" = Linux ]; then
    SEL_AMD=$(grep '"vendor": "hip"' "$LIB/columns.json" | grep -m 1 '"numeric_mode": "identical"')
    SEL_AMD_LIB=$(printf '%s' "$SEL_AMD" | sed -n 's/.*"library": "\([^"]*\)".*/\1/p')
    SEL_AMD_ARCH=$(printf '%s' "$SEL_AMD" | sed -n 's/.*"target": "gfx\([0-9a-f]*\)".*/\1/p')
    if [ -n "$SEL_AMD_LIB" ] && [ "${#SEL_AMD_ARCH}" = 3 ]; then
        mkdir -p "$W/select-amd/lib" "$W/select-amd/kfd/1" && cp "$LIB/columns.json" "$W/select-amd/lib/" \
            || setup_fail "no directory for the test of the library choice under $W"
        for f in $(grep -E '"vendor": "(cpu|hip)"' "$LIB/columns.json" | sed -n 's/.*"file": "\([^"]*\)".*/\1/p'); do
            : > "$W/select-amd/lib/$f"
        done
        echo "gfx_target_version $(( ${SEL_AMD_ARCH:0:1} * 10000 + ${SEL_AMD_ARCH:1:1} * 100 + 16#${SEL_AMD_ARCH:2:1} ))" \
            > "$W/select-amd/kfd/1/properties"
        sel_clean=(env -u MOJOLEARN_LIB_NAME -u MOJOLEARN_VENDOR -u MOJOLEARN_NUMERIC_MODE)
        SEL_GOT=$("${sel_clean[@]}" MOJOLEARN_SELECT_KFD_ROOT="$W/select-amd/kfd" "$LIB/mojolearn_select" \
            "$W/select-amd/lib" 2> "$RES/logs/select-amd.log")
        SEL_WANT=$SEL_AMD_LIB; [ "$LINKED_AMD" = 1 ] || SEL_WANT=$LIB_NAME
        [ "$SEL_GOT" = "$SEL_WANT" ] || setup_fail "the library choice on an AMD machine (a $(cat "$W/select-amd/kfd/1/properties") node, no name given, SEL_LINKED_AMD $LINKED_AMD) answered '${SEL_GOT:-nothing}', not $SEL_WANT (logs/select-amd.log; adapters/select/mojolearn_select.c)"
        # a named library is answered as named, whatever the switch
        SEL_GOT=$("${sel_clean[@]}" MOJOLEARN_SELECT_KFD_ROOT="$W/select-amd/kfd" "$LIB/mojolearn_select" \
            "$W/select-amd/lib" "$SEL_AMD_LIB" 2>> "$RES/logs/select-amd.log")
        [ "$SEL_GOT" = "$SEL_AMD_LIB" ] || setup_fail "the library choice with $SEL_AMD_LIB named answered '${SEL_GOT:-nothing}' (logs/select-amd.log)"
        SEL_GOT=$("${sel_clean[@]}" MOJOLEARN_SELECT_KFD_ROOT="$W/select-amd/no-nodes" "$LIB/mojolearn_select" \
            "$W/select-amd/lib" 2>> "$RES/logs/select-amd.log")
        [ "$SEL_GOT" = "$LIB_NAME" ] || setup_fail "the library choice with no AMD node answered '${SEL_GOT:-nothing}', not $LIB_NAME (logs/select-amd.log)"
        say "the library choice (SEL_LINKED_AMD $LINKED_AMD): $SEL_WANT where the kernel driver reports gfx$SEL_AMD_ARCH, $LIB_NAME where it reports no node"
    fi
fi
# THE LIBRARY CHOICE ON AN NVIDIA MACHINE, TESTED WITHOUT ONE (2026-12-16): the program form's test variable
# MOJOLEARN_SELECT_CUDA_CC stands for the driver's compute capability (adapters/select/mojolearn_select.c "A TEST
# VARIABLE"; the program says on stderr that it is set, which the log keeps). Over the archive's columns.json with its
# CPU and NVIDIA libraries as empty files: every card of 8.0 or newer asking `fast` gets the sm_80 fast library (the
# release ships no sm_89 fast one: tools/ops/release_targets.py TARGETS, so a release that shipped it again fails here),
# an sm_89 card asking `identical` the sm_89 one and other cards of 8.0 or newer the sm_80 one; an sm_75 card gets the
# sm_75 PTX libraries (lane w521, 2026-12-20: the PTX library of the highest target at or below the card's capability);
# an sm_61 card, below every PTX target, gets the CPU library and its `fast` is refused. A release with no NVIDIA
# library has nothing to test (tools/tests/test_select_choice.py tests the rule itself over a made-up directory). THE
# CASES ARE THE LIST'S: a row added to or taken from release_targets.py TARGETS changes them here, on purpose.
if grep -q '"vendor": "cuda"' "$LIB/columns.json"; then
    mkdir -p "$W/select-nvidia/lib" && cp "$LIB/columns.json" "$W/select-nvidia/lib/" \
        || setup_fail "no directory for the test of the NVIDIA library choice under $W"
    for f in $(grep -E '"vendor": "(cpu|cuda)"' "$LIB/columns.json" | sed -n 's/.*"file": "\([^"]*\)".*/\1/p'); do
        : > "$W/select-nvidia/lib/$f"
    done
    sel_nv=(env -u MOJOLEARN_LIB_NAME -u MOJOLEARN_VENDOR -u MOJOLEARN_SELECT_KFD_ROOT)
    for case_line in "80 identical mojolearn_core_sm_80_identical" "80 fast mojolearn_core_sm_80_fast" \
            "86 identical mojolearn_core_sm_80_identical" "86 fast mojolearn_core_sm_80_fast" \
            "89 identical mojolearn_core_sm_89_identical" "89 fast mojolearn_core_sm_80_fast" \
            "90 identical mojolearn_core_sm_80_identical" "90 fast mojolearn_core_sm_80_fast" \
            "120 identical mojolearn_core_sm_80_identical" "120 fast mojolearn_core_sm_80_fast" \
            "75 identical mojolearn_core_sm_75_identical" "75 fast mojolearn_core_sm_75_fast" \
            "61 identical $LIB_NAME"; do
        read -r sel_cc sel_mode sel_want <<< "$case_line"
        SEL_GOT=$("${sel_nv[@]}" MOJOLEARN_SELECT_CUDA_CC="$sel_cc" MOJOLEARN_NUMERIC_MODE="$sel_mode" \
            "$LIB/mojolearn_select" "$W/select-nvidia/lib" 2>> "$RES/logs/select-nvidia.log")
        [ "$SEL_GOT" = "$sel_want" ] || setup_fail "the library choice on an NVIDIA card of compute capability $sel_cc asking $sel_mode answered '${SEL_GOT:-nothing}', not $sel_want (logs/select-nvidia.log; adapters/select/mojolearn_select.c)"
    done
    if SEL_GOT=$("${sel_nv[@]}" MOJOLEARN_SELECT_CUDA_CC=61 MOJOLEARN_NUMERIC_MODE=fast "$LIB/mojolearn_select" \
            "$W/select-nvidia/lib" 2>> "$RES/logs/select-nvidia.log"); then
        setup_fail "the library choice on an sm_61 card asking fast answered '$SEL_GOT', not a refusal (logs/select-nvidia.log)"
    fi
    say "the NVIDIA library choice: sm_80 fast on every card of 8.0 or newer, sm_89 identical on sm_89, sm_80 identical on the others of 8.0 or newer, the sm_75 libraries on sm_75, $LIB_NAME on sm_61 (fast refused there)"
fi
# THE GPU MACHINE'S ROWS (INSTALL_EXPECT_AUTO, the header): the vendor archive that holds the named library, unpacked
# over the core archive as a user of that GPU unpacks it; EXPECT_VENDOR is that library's vendor word in columns.json
# (cuda, hip), which the linked programs' reports must name
# (the machine's GPU). EXPECT_LINKED is the vendor the linked programs must report: that one, or cpu on AMD with the
# switch of the linked default off (LINKED_AMD 0). SUF is the suffix of this run's row names, -<vendor> (the header:
# never the Linux build's row names); empty in a run without INSTALL_EXPECT_AUTO
EXPECT_VENDOR=""; EXPECT_LINKED=""; NATIVE_VENDOR=""; SUF=""
if [ -n "${INSTALL_EXPECT_AUTO:-}" ]; then
    EXPECT_VENDOR=$(grep "\"library\": \"$INSTALL_EXPECT_AUTO\"" "$LIB/columns.json" | sed -n 's/.*"vendor": "\([^"]*\)".*/\1/p' | head -n 1)
    [ -n "$EXPECT_VENDOR" ] || setup_fail "INSTALL_EXPECT_AUTO=$INSTALL_EXPECT_AUTO is no library of the core archive's columns.json"
    EXPECT_LINKED=$EXPECT_VENDOR; [ "$EXPECT_VENDOR" = hip ] && [ "$LINKED_AMD" = 0 ] && EXPECT_LINKED=cpu
    SUF="-$EXPECT_VENDOR"
    for u in ${LANGS//,/ }; do
        case ",$LINKED," in *",$u,"*) ;; *) setup_fail "INSTALL_EXPECT_AUTO is for the languages that link the core when a program is built ($LINKED), not '$u'" ;; esac
    done
    for a in "$NATIVE"/mojolearn-[a-z]*-[0-9]*-$NATIVE_TAG.tar.gz; do
        [ -f "$a" ] && tar -tzf "$a" 2> /dev/null | grep -q "/lib/lib$INSTALL_EXPECT_AUTO\.so\$" && { NATIVE_VENDOR=$a; break; }
    done
    [ -n "$NATIVE_VENDOR" ] || setup_fail "no vendor archive in $NATIVE holds lib$INSTALL_EXPECT_AUTO.so (INSTALL_EXPECT_AUTO)"
    tar -C "$W/native" -xzf "$NATIVE_VENDOR" >> "$RES/logs/unpack.log" 2>&1 && [ -f "$LIB/lib$INSTALL_EXPECT_AUTO.so" ] \
        || setup_fail "the vendor archive $(basename "$NATIVE_VENDOR") did not unpack over the core archive (logs/unpack.log)"
fi
PIXI_LIB="$TREE/.pixi/envs/default/lib"   # the Mojo toolchain's own runtime, for the Mojo program (its compiler's)
export MOJOLEARN_CAPI_DIR="$INC" MOJOLEARN_LIB_DIR="$LIB" MOJOLEARN_RUNTIME_LIB_DIR="$LIB"
export MOJOLEARN_LIB_NAME="$LIB_NAME"
say "tree $TREE ($(cut -c1-12 "$RES/commit")); wheels $DIST ($(cut -c1-12 "$RES/artifacts.sha256")); archive" \
    "$(basename "$NATIVE_CORE"); library $LIB; work $W; $CORES cores; languages $LANGS"

IFS=, read -ra US <<< "$LANGS"
for u in "${US[@]}"; do
    case ",$ALL," in *",$u,"*) ;; *) setup_fail "unknown language '$u' (the languages: $ALL)" ;; esac
done

# ---- toolchains, once (kept: tools/ops/adapter_toolchains.sh)
# Rust: the rust unit packs and verifies the two crates together (`cargo publish --dry-run --workspace`: the packed
# mojolearn is built against the packed mojolearn-sys before either is on crates.io), which cargo does from 1.90 on
# (its CHANGELOG, 1.90: multi-package publishing). The adapters' forms and suites keep their own pin (1.83.0,
# adapter_toolchains.sh), which this does not move; INSTALL_RUST_VERSION overrides this one. The crates' own floor
# (rust-version 1.77) is what a USER's compiler needs; this is the release's packing tool.
AT_RUST_VERSION=${INSTALL_RUST_VERSION:-1.90.0}
export AT_RUST_VERSION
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
from() {  # <what>: what this unit installs from (its row's detail carries it: a row never claims more than it did)
    echo "INSTALL_CHECK from $*"
}
# THE GO UNIT AND THE BREW UNIT NEVER RUN THEIR INSTALLS AT THE SAME TIME (the other units run beside both): the brew
# unit installs the formula at Homebrew's default prefix, which the Go package searches BEFORE /opt/mojolearn
# (go/mojolearn/runtime_library.go), so a keg appearing during the go unit's build would be compiled and linked in
# place of the archive the go unit proves, and the brew unit's uninstall could remove it under that link. A directory
# made with mkdir is the lock (portable: macOS has no flock); the unit's process removes it when it exits.
HOMEBREW_PREFIX_LOCK="$W/homebrew-prefix.lock"
homebrew_prefix_lock() {
    until mkdir "$HOMEBREW_PREFIX_LOCK" 2> /dev/null; do sleep 2; done
    trap 'rmdir "$HOMEBREW_PREFIX_LOCK" 2> /dev/null' EXIT
}
unit_python() {
    from "the release's wheels (pip --no-index --find-links dist), numpy from PyPI"
    need "$PY" || return 1
    "$PY" -m venv "$W/python/venv" && "$W/python/venv/bin/python" -m pip install -q --no-index --find-links "$DIST" mojolearn \
        && "$W/python/venv/bin/python" -m pip install -q numpy || return 1
    # the installed package loads its own lib/: no library variable, run from outside the checkout
    cd "$W/python" && env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME \
        -u PYTHONPATH "$W/python/venv/bin/python" -I "$TREE/python_capi/$PROG/$PROG.py" || return 1
    [ "$PROG" = install_check ] || return 0   # (what follows is the release's own check of the package, run once there)
    # THE PACKED SETS (tools/ops/packed_sets.py): the packed GPU sets of the installed wheels unpacked as a user
    # does ahead of time (`mojolearn unpack`, the console script), every unpacked file re-read against its
    # sha256 (--check); nothing packed passes with its line
    env -u MOJOLEARN_LIB_DIR -u MOJOLEARN_UNPACK_DIR -u PYTHONPATH "$W/python/venv/bin/mojolearn" unpack --check
}
unit_go() {
    from "github.com/mojolearn/mojolearn/go/mojolearn fetched by version from a GOPROXY=file:// zip of the commit (no" \
        "replace), the native archive in $([ "$PROG" = cross_language ] && echo "a directory of this run (mojolearn_env.sh)" \
        || echo "$GO_DEFAULT_DIR, no variable set")"
    need go cc git tar || return 1
    local mod=github.com/mojolearn/mojolearn/go/mojolearn proxy="$W/go/proxy" app="$W/go/app" ver gv brewed rc
    local mark="$GO_DEFAULT_DIR/.mojolearn-install-check"
    # the module's version of the release's (tools/release_capi.py go_module_tag: X.Y.Z; a candidate dotted, 0.9.2rc1
    # -> v0.9.2-rc.1; no alpha or beta form), from the archive's VERSION
    ver=$(cat "$(dirname "$LIB")/VERSION" 2> /dev/null)
    if [[ $ver =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)((rc)([0-9]+))?$ ]]; then
        gv="v${BASH_REMATCH[1]}.${BASH_REMATCH[2]}.${BASH_REMATCH[3]}"
        [ -z "${BASH_REMATCH[5]}" ] || gv="$gv-${BASH_REMATCH[5]}.${BASH_REMATCH[6]}"
    else
        echo "INSTALL_CHECK error: the archive's VERSION '$ver' is no Go module version (X.Y.Z or X.Y.ZrcN)"
        return 1
    fi
    # THE MODULE PROXY DIRECTORY (the GOPROXY protocol's files: @v/list, .info, .mod, .zip) of the commit, as the Go
    # module proxy serves the tag go/mojolearn/<version> of github.com/mojolearn/mojolearn (the module path is the
    # repository's own GitHub path, so the proxy and GOPROXY=direct clone the repository with no discovery page): the
    # zip holds the COMMITTED files of go/mojolearn (git archive of that tree, its own LICENSE and NOTICE included)
    # under <module>@<version>/, the module zip's layout. The path is all lower case, so the proxy's case-encoded
    # directory is the path itself
    mkdir -p "$proxy/$mod/@v" "$app" || return 1
    printf '%s\n' "$gv" > "$proxy/$mod/@v/list"
    printf '{"Version":"%s","Time":"%s"}\n' "$gv" "$(git -C "$TREE" log -1 --format=%cI HEAD)" > "$proxy/$mod/@v/$gv.info"
    git -C "$TREE" show HEAD:go/mojolearn/go.mod > "$proxy/$mod/@v/$gv.mod" \
        && git -C "$TREE" archive --format=zip --prefix="$mod@$gv/" -o "$proxy/$mod/@v/$gv.zip" HEAD:go/mojolearn \
        || return 1
    # nothing of the caller's: no MOJOLEARN_* or CGO_* flags, no library path, no go env file, no workspace; a fresh
    # module cache and build cache (cgo does not key its cache on a header outside the package); offline (the proxy is a
    # directory); no checksum database for this one module (it is not published: go.sum is written from the zip);
    # the pinned Go (adapter_toolchains.sh) is newer than go.mod's
    local clean=(env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME
        -u CGO_CFLAGS -u CGO_CPPFLAGS -u CGO_CXXFLAGS -u CGO_LDFLAGS -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH
        -u DYLD_FALLBACK_LIBRARY_PATH -u MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE
        GOENV=off GOWORK=off GOTOOLCHAIN=local GOPROXY="file://$proxy" GONOSUMDB="$mod"
        GOPRIVATE= GONOPROXY= GOFLAGS="-mod=mod -modcacherw" GOMODCACHE="$W/go/modcache" GOCACHE="$W/go/cache"
        CGO_ENABLED=1)
    local build='{ [ -z "$2" ] || . "$2"; } && go build -o install_check . && go list -m "$1" && ./install_check'
    cp "$TREE/go/$PROG/main.go" "$app/" \
        && printf 'module install_check\n\ngo 1.21\n\nrequire %s %s\n' "$mod" "$gv" > "$app/go.mod" || return 1
    if [ "$PROG" = cross_language ]; then
        # THE ARCHIVE IN A DIRECTORY OF ONE'S OWN (go/mojolearn/README.md: MOJOLEARN_LIB_DIR and mojolearn_env.sh): it
        # needs no root (a Mac's /opt), and takes the library lib/mojolearn_select chooses on every column, Apple's
        # included, where a plain `go build` links the CPU library
        ( cd "$app" && "${clean[@]}" MOJOLEARN_LIB_DIR="$LIB" bash -c "$build" _ "$mod" "$TREE/go/mojolearn/mojolearn_env.sh" )
        return
    fi
    # THE LIBRARY where the package looks with nothing set (go/mojolearn/runtime_library.go), as go/mojolearn/README.md
    # tells a user to unpack the archive; never over another install, and never behind a Homebrew one (searched first;
    # the brew unit waits on the same lock until this unit has ended)
    homebrew_prefix_lock
    brewed=/home/linuxbrew/.linuxbrew/opt/mojolearn; [ "$(uname -s)" = Darwin ] && brewed=/opt/homebrew/opt/mojolearn
    if [ -e "$brewed/include/mojolearn_core.h" ]; then
        echo "INSTALL_CHECK error: a Homebrew mojolearn at $brewed is searched before $GO_DEFAULT_DIR (runtime_library.go):" \
            "this check proves the archive's directory; uninstall it or run the check elsewhere"
        return 1
    fi
    if [ -e "$GO_DEFAULT_DIR" ] && [ ! -e "$mark" ]; then
        echo "INSTALL_CHECK error: $GO_DEFAULT_DIR exists and is not this check's; it is left as it is"
        return 1
    fi
    rm -rf "$GO_DEFAULT_DIR" && mkdir -p "$GO_DEFAULT_DIR" && touch "$mark" \
        && tar -C "$GO_DEFAULT_DIR" --strip-components=1 -xzf "$NATIVE_CORE" || {
        echo "INSTALL_CHECK error: the archive was not unpacked into $GO_DEFAULT_DIR (the check needs to write there)"
        return 1
    }
    # THE GPU MACHINE'S ROW (INSTALL_EXPECT_AUTO): the vendor archive beside the core one, and the package's own
    # mojolearn_env.sh sourced with nothing set (go/mojolearn/README.md "A GPU library": it runs
    # $GO_DEFAULT_DIR/lib/mojolearn_select; a plain `go build` runs no program and links the CPU library). The commit's
    # file, the bytes the module zip above holds
    local envsh=""
    if [ -n "${INSTALL_EXPECT_AUTO:-}" ]; then
        tar -C "$GO_DEFAULT_DIR" --strip-components=1 -xzf "$NATIVE_VENDOR" || {
            echo "INSTALL_CHECK error: the vendor archive was not unpacked into $GO_DEFAULT_DIR"
            rm -rf "$GO_DEFAULT_DIR"
            return 1
        }
        envsh="$TREE/go/mojolearn/mojolearn_env.sh"
        echo "INSTALL_CHECK go library chosen by mojolearn_env.sh over $GO_DEFAULT_DIR with $(basename "$NATIVE_VENDOR")"
    fi
    ( cd "$app" && "${clean[@]}" bash -c "$build" _ "$mod" "$envsh" )
    rc=$?
    rm -rf "$GO_DEFAULT_DIR"
    return "$rc"
}
unit_rust() {
    from "the two crates as cargo publish --dry-run packs them, by version from a directory source (offline), the" \
        "release's native archive (library)"
    need cargo cc git tar || return 1
    local src="$W/rust/src" reg="$W/rust/registry" app="$W/rust/app" pkg="$W/rust/package-target/package"
    local f base size sys crate version want
    mkdir -p "$src" "$reg" "$app/src" "$app/.cargo" || return 1
    # 1. PACK AND VERIFY, as the release publishes (docs/release/RUST.md): the commit's rust/ as git holds it (the files
    # cargo reads from a checkout), outside the checkout; `cargo publish --dry-run --workspace` packs both crates (each
    # include list), builds each .crate from scratch (mojolearn against the packed mojolearn-sys, cargo's overlay:
    # cargo 1.90 or later, AT_RUST_VERSION above) and uploads nothing. The workspace's development defaults
    # (rust/.cargo/config.toml: ../build/capi, the pixi runtime) are overridden by the archive's lib/. It reads the
    # crates.io index (the optional ndarray's entry: a crate's Cargo.lock resolves every feature)
    git -C "$TREE" archive --format=tar HEAD rust | tar -x -C "$src" || return 1
    ( cd "$src/rust" && env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_NAME -u RUSTFLAGS MOJOLEARN_LIB_DIR="$LIB" \
        MOJOLEARN_RUNTIME_LIB_DIR="$LIB" CARGO_TARGET_DIR="$W/rust/package-target" cargo publish --dry-run --workspace ) \
        || { echo "INSTALL_CHECK error: cargo publish --dry-run --workspace failed: the crates do not pack and build"; return 1; }
    # 2. THE TWO .crate FILES: one each, each under crates.io's 10 MiB limit, versions the library's (the archive's
    # VERSION in Cargo's semver form: 0.9.2rc1 -> 0.9.2-rc.1, 0.9.2.dev0 -> 0.9.2-dev.0, tools/ops/check_versions.py
    # cargo_version)
    want=$(sed -E 's/^([0-9]+\.[0-9]+\.[0-9]+)\.?(rc|dev)([0-9]+)$/\1-\2.\3/' "$LIB/../VERSION")
    sys=$(ls "$pkg"/mojolearn-sys-[0-9]*.crate 2> /dev/null); crate=$(ls "$pkg"/mojolearn-[0-9]*.crate 2> /dev/null)
    [ "$(printf '%s\n' "$sys" | grep -c .)" = 1 ] && [ "$(printf '%s\n' "$crate" | grep -c .)" = 1 ] \
        || { echo "INSTALL_CHECK error: not one mojolearn-sys and one mojolearn .crate in $pkg: ${sys:-none} ${crate:-none}"; return 1; }
    for f in "$sys" "$crate"; do
        base=$(basename "$f" .crate); size=$(wc -c < "$f" | tr -d ' ')
        echo "INSTALL_CHECK crate $base.crate $size bytes"
        [ "$size" -lt 10485760 ] || { echo "INSTALL_CHECK error: $base.crate is $size bytes, over crates.io's 10 MiB"; return 1; }
        case "$base" in mojolearn-sys-*) version=${base#mojolearn-sys-} ;; *) version=${base#mojolearn-} ;; esac
        [ "$version" = "$want" ] \
            || { echo "INSTALL_CHECK error: $base.crate is not version $want (the library's VERSION $(cat "$LIB/../VERSION"))"; return 1; }
        # the directory source (cargo vendor's layout): the crate unpacked, its checksum file naming the .crate's sha256
        # (shasum on the Mac: the sha256sum shim above is not exported into the units)
        tar -xzf "$f" -C "$reg" \
            && printf '{"files":{},"package":"%s"}\n' "$( { sha256sum "$f" 2> /dev/null || shasum -a 256 "$f"; } | cut -d' ' -f1)" \
            > "$reg/$base/.cargo-checksum.json" || return 1
    done
    # 3. A CLEAN CONSUMER outside the repository: `mojolearn = "=<version>"`, crates.io replaced by that directory, offline,
    # its own empty CARGO_HOME (no cache, no other configuration); build.rs is the README's three lines (the rpaths). The
    # library: MOJOLEARN_LIB_DIR, the one variable for a library outside the default places (the archive is unpacked in
    # this run's directory); no other MOJOLEARN_* variable, no library path variable, here or when the program runs
    # (build.rs, the README's rpath lines, is the install check's for every program)
    cp "$TREE/rust/$PROG/main.rs" "$app/src/main.rs" && cp "$TREE/rust/install_check/build.rs" "$app/build.rs" || return 1
    printf '[package]\nname = "install_check"\nversion = "0.1.0"\nedition = "2021"\npublish = false\n\n[dependencies]\nmojolearn = "=%s"\n\n[workspace]\n' \
        "$version" > "$app/Cargo.toml"
    printf '[source.crates-io]\nreplace-with = "packed"\n\n[source.packed]\ndirectory = "%s"\n\n[net]\noffline = true\n' \
        "$reg" > "$app/.cargo/config.toml"
    local clean=(env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME
                 -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u RUSTFLAGS -u RUSTDOCFLAGS
                 -u CARGO_BUILD_RUSTFLAGS -u CARGO_TARGET_DIR -u MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE
                 CARGO_HOME="$W/rust/cargo-home")
    ( cd "$app" && "${clean[@]}" MOJOLEARN_LIB_DIR="$LIB" cargo build --offline ) || return 1
    if [ "$PROG" != install_check ]; then   # (docs.rs's build is the release's own check of the crates, run once there)
        cd "$W/rust" && "${clean[@]}" "$app/target/debug/install_check"
        return
    fi
    # 4. DOCS.RS's build: the two crates' documentation with no library at all (DOCS_RS, as docs.rs sets it)
    ( cd "$app" && "${clean[@]}" DOCS_RS=1 RUSTDOCFLAGS="--cfg docsrs" CARGO_TARGET_DIR="$W/rust/doc-target" \
        cargo doc --offline --no-deps -p mojolearn-sys -p mojolearn ) \
        || { echo "INSTALL_CHECK error: the documentation does not build without the library (docs.rs)"; return 1; }
    echo "INSTALL_CHECK docs.rs build of mojolearn-sys $version and mojolearn $version without the library passed"
    # 5. the program, from outside the build, with nothing set
    cd "$W/rust" && "${clean[@]}" "$app/target/debug/install_check"
}
unit_cpp() {
    from "the release's native archive alone: its C++ headers and CMake package, find_package(mojolearn) with" \
        "CMAKE_PREFIX_PATH at the unpacked archive (no checkout, no MOJOLEARN_* variable)"
    need cmake c++ || return 1
    # THE PACKAGE AS A USER FINDS IT (cpp/README.md): a project outside the checkout, the unpacked core archive as its
    # prefix, the release's version asked (the version file's check: X.Y.Z of the archive's VERSION); the library is
    # the one the archive's lib/mojolearn_select chooses (the CPU library on a machine with no GPU; on a GPU machine
    # with its vendor archive unpacked, INSTALL_EXPECT_AUTO, that GPU's)
    local prefix ver clean found chosen refused
    prefix=$(dirname "$LIB")
    ver=$(sed -E 's/^([0-9]+\.[0-9]+\.[0-9]+).*$/\1/' "$prefix/VERSION")
    [ -f "$prefix/lib/cmake/mojolearn/mojolearnConfig.cmake" ] && [ -f "$prefix/include/mojolearn/mojolearn.hpp" ] \
        || { echo "INSTALL_CHECK error: the core archive has no C++ package (lib/cmake/mojolearn/, include/mojolearn/)"; return 1; }
    mkdir -p "$W/cpp" && cp "$TREE/cpp/$PROG/$PROG.cpp" "$W/cpp/" || return 1
    printf 'cmake_minimum_required(VERSION 3.20)\nproject(mojolearn_install_check LANGUAGES CXX)\nfind_package(mojolearn %s REQUIRED)\nadd_executable(install_check %s.cpp)\ntarget_link_libraries(install_check PRIVATE mojolearn::cpp)\n' \
        "$ver" "$PROG" > "$W/cpp/CMakeLists.txt"
    clean=(env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME -u CMAKE_PREFIX_PATH
           -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH
           -u MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE)
    ( cd "$W/cpp" && "${clean[@]}" cmake -S "$W/cpp" -B "$W/cpp/build" -DCMAKE_PREFIX_PATH="$prefix" \
        && "${clean[@]}" cmake --build "$W/cpp/build" -j "$CORES" ) || return 1
    # the package CMake found is the archive's (its mojolearn_DIR, compared as real paths)
    found=$(sed -n 's/^mojolearn_DIR:PATH=//p' "$W/cpp/build/CMakeCache.txt")
    [ -n "$found" ] && [ "$(cd "$found" 2> /dev/null && pwd -P)" = "$(cd "$prefix/lib/cmake/mojolearn" && pwd -P)" ] \
        || { echo "INSTALL_CHECK error: find_package took ${found:-no package}, not the archive's $prefix/lib/cmake/mojolearn"; return 1; }
    chosen=$(sed -n 's/^MOJOLEARN_LIB_CHOSEN:INTERNAL=//p' "$W/cpp/build/CMakeCache.txt")
    echo "INSTALL_CHECK cpp package $found, library $chosen"
    cd "$W/cpp" && "${clean[@]}" "$W/cpp/build/install_check" || return 1
    case "$PROG $chosen" in "install_check mojolearn_core_metal_"*) ;; *) return 0 ;; esac
    # THE SAME PROGRAM ON A MAC THAT CANNOT RUN METAL (adapters/select/mojolearn_select.c THE METAL RULE, asked by the linked
    # Metal library itself: src/core/column_forward.mojo): started over a copy of the library directory whose start check
    # says no, it must do the same work on the CPU library beside it and say why once. One linked language: the rule is
    # the library's, the same for Rust, Go, C and Mojo programs
    refused="$W/cpp/refused/lib"
    mkdir -p "$W/cpp/refused" && { cp -cR "$LIB" "$refused" 2> /dev/null || cp -R "$LIB" "$refused"; } || return 1
    rm -f "$refused/mojolearn_select"
    printf '#!/bin/sh\necho "the install check refuses Metal"\nexit 1\n' > "$refused/mojolearn_select" \
        && chmod 755 "$refused/mojolearn_select" || return 1
    "${clean[@]}" DYLD_LIBRARY_PATH="$refused" "$W/cpp/build/install_check" > "$W/cpp/refused.log" 2>&1 \
        && grep -q '^INSTALL_CHECK rows 6$' "$W/cpp/refused.log" \
        && grep -q '^INSTALL_CHECK report .*"vendor": *"cpu"' "$W/cpp/refused.log" \
        && [ "$(grep -c 'cannot run here: .*the install check refuses Metal' "$W/cpp/refused.log")" = 1 ] \
        || { echo "INSTALL_CHECK error: with Metal refused, the linked program did not run on the CPU library with one message:"
             sed 's/^INSTALL_CHECK/refused: /' "$W/cpp/refused.log" | tail -n 20; return 1; }
    echo "INSTALL_CHECK cpp with Metal refused: 6 rows on the CPU library beside it, one message"
}
# julia_assets_are_local <Artifacts.toml>: 0 when every `url = "https://github.com/<owner>/<repo>/releases/download/
# <tag>/<file>"` of the file is an asset whose digest, as GitHub's API states it (`sha256:<hex>`), is the sha256 of
# $NATIVE/<file> on this machine. One line per asset. Anything else (no gh, no digest, another host, a file that is
# not here, other bytes) is said and returns 1: the caller then lets Pkg download. Serial by nature: a few small API
# answers, and each local archive hashed once.
julia_assets_are_local() {
    local file=$1 url rest repo tag name want have n=0
    command -v gh > /dev/null 2>&1 || { echo "INSTALL_CHECK julia: no gh on this machine to read the assets' digests"; return 1; }
    while IFS= read -r url; do
        case "$url" in https://github.com/*/releases/download/*/*) ;; *)
            echo "INSTALL_CHECK julia: $url is not a GitHub release asset"; return 1 ;; esac
        rest=${url#https://github.com/}
        repo=${rest%%/releases/download/*}
        rest=${rest#*/releases/download/}
        tag=${rest%%/*}
        name=${rest#*/}
        [ -f "$NATIVE/$name" ] || { echo "INSTALL_CHECK julia: $name is not in $NATIVE"; return 1; }
        want=$(gh api "repos/$repo/releases/tags/$tag" --jq ".assets[] | select(.name == \"$name\") | .digest" 2> /dev/null) \
            || { echo "INSTALL_CHECK julia: GitHub did not answer for $tag"; return 1; }
        have="sha256:$( { if command -v sha256sum > /dev/null 2>&1; then sha256sum "$NATIVE/$name"; else shasum -a 256 "$NATIVE/$name"; fi; } | cut -d' ' -f1)"
        [ -n "$want" ] && [ "$want" = "$have" ] \
            || { echo "INSTALL_CHECK julia: the published $name is ${want:-without a digest}, the archive here is $have"; return 1; }
        echo "INSTALL_CHECK julia: the published $name is the archive here ($have, GitHub's digest of the asset)"
        n=$((n + 1))
    done < <(sed -n 's/^[[:space:]]*url[[:space:]]*=[[:space:]]*"\(.*\)"[[:space:]]*$/\1/p' "$file")
    [ "$n" -gt 0 ] || { echo "INSTALL_CHECK julia: $file names no address"; return 1; }
}

# julia_local_urls <Artifacts.toml>: every GitHub release address of the file rewritten to file://$NATIVE/<file>, in
# place (the package's copy only; the hashes on the lines beside it are untouched, and Pkg checks them).
julia_local_urls() {
    local file=$1 line name
    : > "$file.local"
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            *url*=*'"https://github.com/'*'/releases/download/'*)
                name=${line##*/}; name=${name%\"*}
                printf '%s\n' "${line%%\"*}\"file://$NATIVE/$name\"" >> "$file.local" ;;
            *) printf '%s\n' "$line" >> "$file.local" ;;
        esac
    done < "$file"
    mv "$file.local" "$file"
    echo "INSTALL_CHECK julia: the package is installed from the archives here (the published addresses were proven above)"
}

# julia_download_seconds: the julia unit's deadline. THE DEADLINE COUNTS WORK, NOT WAITING ON A DOWNLOAD (lane w506):
# with INSTALL_JULIA_ARTIFACTS=committed the unit may download the General registry and, when the archives are not
# proven local, the release's archives; it then gets INSTALL_TIMEOUT_DOWNLOAD (default four times INSTALL_TIMEOUT).
julia_download_seconds() {
    if [ "${INSTALL_JULIA_ARTIFACTS:-generated}" = committed ]; then
        echo "${INSTALL_TIMEOUT_DOWNLOAD:-$((TIMEOUT * 4))}"
    else
        echo "$TIMEOUT"
    fi
}

unit_julia() {
    # THE PACKAGE AS GENERAL WILL INSTALL IT (docs/release/JULIA.md): the commit's julia/Mojolearn.jl alone, as a git
    # package of its own (Pkg.add, as from the registry: installed read-only into the depot, never developed in place),
    # its Artifacts.toml naming the release's native archives, into a CLEAN depot; then the install program and
    # Pkg.test with no MOJOLEARN_* variable set, so the library can come only from the artifact Pkg installed.
    #   INSTALL_JULIA_ARTIFACTS=generated (default; the release's build, before the file is committed): Artifacts.toml
    #     written here by tools/ops/julia_artifacts.jl from the archives of $NATIVE, URLs file://$NATIVE (Pkg downloads
    #     them, checks their sha256 and tree hash and unpacks them as it would from GitHub)
    #   INSTALL_JULIA_ARTIFACTS=committed (after the release commits the file): the commit's own Artifacts.toml as it is,
    #     first checked to name exactly the archives of $NATIVE (julia_artifacts.jl --against: no empty hash, the same
    #     git-tree-sha1 and sha256), then installed from its URLs, the release's GitHub assets (network)
    local J="$W/julia" mode=${INSTALL_JULIA_ARTIFACTS:-generated} committed="$TREE/julia/Mojolearn.jl/Artifacts.toml"
    local pkg="$W/julia/Mojolearn.jl" clean=() v
    case "$mode" in
        generated) from "the commit's julia/Mojolearn.jl added as a git package (Pkg.add) into a clean depot, its" \
                       "Artifacts.toml written by tools/ops/julia_artifacts.jl from the release's native archives" \
                       "(file:// URLs), no MOJOLEARN_* variable" ;;
        committed) from "the commit's julia/Mojolearn.jl with its committed Artifacts.toml (the release's GitHub assets)," \
                       "added as a git package (Pkg.add) into a clean depot, no MOJOLEARN_* variable" ;;
        *) echo "INSTALL_CHECK error: INSTALL_JULIA_ARTIFACTS is generated or committed, not '$mode'"; return 1 ;;
    esac
    need julia git || return 1
    cmp -s "$TREE/LICENSE" "$TREE/julia/Mojolearn.jl/LICENSE" \
        || { echo "INSTALL_CHECK error: julia/Mojolearn.jl/LICENSE is not the repository's LICENSE"; return 1; }
    [ ! -e "$TREE/julia/Mojolearn.jl/deps/build.jl" ] \
        || { echo "INSTALL_CHECK error: julia/Mojolearn.jl/deps/build.jl exists (nothing is built at install)"; return 1; }
    mkdir -p "$J/env" && cp -R "$TREE/julia/Mojolearn.jl" "$pkg" || return 1
    if [ "$mode" = generated ]; then
        rm -f "$pkg/Artifacts.toml"
        julia --startup-file=no -t auto "$TREE/tools/ops/julia_artifacts.jl" --native "$NATIVE" --url-base "file://$NATIVE" \
            --platforms "$BREW_PLATFORM" --out "$pkg/Artifacts.toml" || return 1
    else
        [ -f "$committed" ] || { echo "INSTALL_CHECK error: this commit has no julia/Mojolearn.jl/Artifacts.toml"; return 1; }
        julia --startup-file=no -t auto "$TREE/tools/ops/julia_artifacts.jl" --native "$NATIVE" --url-base "file://$NATIVE" \
            --platforms "$BREW_PLATFORM" --out "$J/generated-Artifacts.toml" --against "$committed" || return 1
        # THE ARCHIVE THAT IS ALREADY HERE (lane w506, 2026-12-19: on a slow line the 278 MB archive did not arrive
        # within the deadline, and the check of 0.9.1 was stopped while it waited on a download). The committed file
        # was just proven to name exactly the archives of $NATIVE (--against: the same sha256 and tree hash). When
        # GitHub's own digest of each published asset the file names is that same sha256, the published address serves
        # the bytes that are here: the package is then installed from the local archives (file:// in the package's
        # COPY of Artifacts.toml, hashes untouched; Pkg still checks sha256 and tree hash) and nothing large is
        # downloaded. An asset GitHub gives no digest for, or another digest, or no gh: the addresses stay as
        # committed and Pkg downloads them (julia_download_seconds gives that its own, longer deadline).
        if julia_assets_are_local "$pkg/Artifacts.toml" > "$J/published-assets.log" 2>&1; then
            cat "$J/published-assets.log"
            julia_local_urls "$pkg/Artifacts.toml" || return 1
        else
            cat "$J/published-assets.log"
            echo "INSTALL_CHECK julia: the archives are downloaded from their published addresses"
        fi
    fi
    if grep -n -E '^[[:space:]]*(git-tree-sha1|sha256|url)[[:space:]]*=[[:space:]]*""' "$pkg/Artifacts.toml"; then
        echo "INSTALL_CHECK error: an empty hash or URL in Artifacts.toml (the lines above)"; return 1
    fi
    ( cd "$pkg" && git init -q && git add -A \
        && git -c user.name=install-check -c user.email=install-check@localhost -c commit.gpgsign=false \
            commit -q -m "julia/Mojolearn.jl of $(git -C "$TREE" rev-parse --short=12 HEAD)" ) || return 1
    # no MOJOLEARN_* variable reaches Julia (the job exports the archive's directories for the other languages); the
    # depot is new: the General registry is downloaded into it, the package and its artifact installed by Pkg
    for v in $(compgen -e); do case "$v" in MOJOLEARN_*) clean+=(-u "$v") ;; esac; done
    cd "$J/env" || return 1
    env ${clean[@]+"${clean[@]}"} JULIA_DEPOT_PATH="$J/depot" ML_PKG="$pkg" \
        julia --startup-file=no --project="$J/env" -e 'using Pkg; Pkg.add(path = ENV["ML_PKG"]); Pkg.instantiate()' \
        || return 1
    env ${clean[@]+"${clean[@]}"} JULIA_DEPOT_PATH="$J/depot" \
        julia --startup-file=no --project="$J/env" "$TREE/julia/$PROG/$PROG.jl" > "$J/program.log" 2>&1
    v=$?
    cat "$J/program.log"
    [ "$v" = 0 ] || return "$v"
    grep -q "^INSTALL_CHECK library $J/depot/" "$J/program.log" \
        || { echo "INSTALL_CHECK error: the library was not loaded from the depot's artifacts ($J/depot/)"; return 1; }
    [ "$PROG" = install_check ] || return 0   # (the package's own test suite is the release's check, run once there)
    env ${clean[@]+"${clean[@]}"} JULIA_DEPOT_PATH="$J/depot" \
        julia --startup-file=no --project="$J/env" -e 'using Pkg; Pkg.test("Mojolearn")'
}
unit_r() {
    from "the source tarball R CMD build made here of the checkout's r/mojolearn (what CRAN and R-universe build: no" \
        "library, no header), R CMD check --as-cran of it, then the library by install_mojolearn() from the release's" \
        "manifest and core native archive, its sha256 checked against the manifest"
    need R Rscript cc "$PY" || return 1
    # the copy keeps the package's own directory name (R CMD build reads DESCRIPTION); built, checked and installed
    # outside the checkout, with no MOJOLEARN_* variable: the package finds the library only through install_mojolearn()
    mkdir -p "$W/r/lib" "$W/r/pkg" "$W/r/check" "$W/r/check-user" "$W/r/user" && cp -R "$TREE/r/mojolearn" "$W/r/pkg/mojolearn" \
        || return 1
    rm -f "$W/r/pkg/mojolearn/src/Makevars" "$W/r/pkg/mojolearn/src/"*.o "$W/r/pkg/mojolearn/src/"*.so
    # THE RELEASE AS install_mojolearn() FINDS IT (docs/release/R.md "The manifest"): a directory of this run holding
    # the release's manifest (NATIVE-ARCHIVES.txt, written here from this release's archives, each checked against
    # NATIVE-SHA256SUMS, by the same command the release publishes it with) and the archives beside it (links: no
    # archive is copied). The package itself is built as it is in the checkout: it carries no record of a release
    mkdir -p "$W/r/release" || return 1
    local archive
    for archive in "$NATIVE"/*.tar.gz; do ln -sf "$archive" "$W/r/release/" || return 1; done
    "$PY" "$TREE/tools/ops/native_archive.py" manifest --native "$NATIVE" --url-base "file://$W/r/release" \
        --out "$W/r/release/NATIVE-ARCHIVES.txt" || return 1
    local plain=(env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME)
    ( cd "$W/r" && "${plain[@]}" R CMD build --no-build-vignettes --no-manual "$W/r/pkg/mojolearn" ) || return 1
    local tarball; tarball=$(ls "$W"/r/mojolearn_*.tar.gz 2> /dev/null | head -n 1)
    [ -n "$tarball" ] || { echo "INSTALL_CHECK error: R CMD build left no mojolearn_*.tar.gz"; return 1; }
    echo "INSTALL_CHECK r tarball $(basename "$tarball") $(wc -c < "$tarball") bytes"
    if [ "$PROG" != install_check ]; then
        # the package installed from the tarball, then the library by install_mojolearn() as a user of THIS machine asks
        # for it: with the GPU's archive on a GPU machine (gpu = "nvidia" or "amd"; without the word it installs the core
        # archive alone, and the program would run on the CPU library). The runner then finds it installed. R CMD check
        # is the release's own check of the package, run once there
        local gpu=none
        case "$EXPECT_VENDOR" in cuda) gpu=nvidia ;; hip) gpu=amd ;; esac
        "${plain[@]}" R CMD INSTALL --library="$W/r/lib" "$tarball" || return 1
        cd "$W/r" && "${plain[@]}" R_LIBS="$W/r/lib" R_USER_DATA_DIR="$W/r/user" Rscript -e \
            "mojolearn::install_mojolearn(gpu = '$gpu', from = 'file://$W/r/release', ask = FALSE)" || return 1
        "${plain[@]}" -u MOJOLEARN_INSTALL_FROM R_LIBS="$W/r/lib" R_USER_DATA_DIR="$W/r/user" Rscript "$TREE/r/$PROG/$PROG.R"
        return
    fi
    # R CMD check --as-cran of the TARBALL, as CRAN checks it: no library (an empty user data directory, no variable),
    # no network (_R_CHECK_CRAN_INCOMING_REMOTE_=false; the clock and file-time checks, which ask a time server, off),
    # no PDF manual (no LaTeX on the box), the Suggests that are not installed here not forced; zero ERROR and zero
    # WARNING, every NOTE printed
    ( cd "$W/r/check" && "${plain[@]}" R_USER_DATA_DIR="$W/r/check-user" _R_CHECK_CRAN_INCOMING_REMOTE_=false \
        _R_CHECK_SYSTEM_CLOCK_=false _R_CHECK_FUTURE_FILE_TIMESTAMPS_=false \
        _R_CHECK_FORCE_SUGGESTS_=false R CMD check --as-cran --no-manual "$tarball" ) > "$W/r/check.log" 2>&1
    local rc=$? log="$W/r/check/mojolearn.Rcheck/00check.log" status ok=0
    [ -f "$log" ] && cp "$log" "$RES/logs/r-00check.log"
    status=$(grep -m 1 '^Status:' "$log" 2> /dev/null)
    echo "INSTALL_CHECK r check rc $rc: ${status:-no Status line (the end of the output of R CMD check is below)}"
    grep -n -A 12 '\.\.\. NOTE$' "$log" 2> /dev/null | head -n 300
    # green: R CMD check exited 0 and its Status line ("OK", or NOTEs only) names no ERROR and no WARNING
    if [ "$rc" = 0 ] && [ -n "$status" ]; then
        case "$status" in *ERROR*|*WARNING*) ;; *) ok=1 ;; esac
    fi
    if [ "$ok" != 1 ]; then
        echo "INSTALL_CHECK error: R CMD check --as-cran: ${status:-it did not finish}"
        grep -n -B 2 -A 25 '\.\.\. \(ERROR\|WARNING\)$' "$log" 2> /dev/null | head -n 300
        [ -f "$log" ] || tail -n 40 "$W/r/check.log"
        return 1
    fi
    # the package installed from the tarball into a fresh library, still with no variable; the program installs the
    # library itself (install_mojolearn(from = <the release's directory>): the manifest read, the release checked to be
    # one the package works with, every archive's sha256 checked before anything is unpacked; then the pinned form and
    # the refusals) into a fresh user data directory, then fits and predicts
    "${plain[@]}" R CMD INSTALL --library="$W/r/lib" "$tarball" || return 1
    cd "$W/r" && "${plain[@]}" R_LIBS="$W/r/lib" R_USER_DATA_DIR="$W/r/user" \
        MOJOLEARN_INSTALL_FROM="file://$W/r/release" Rscript "$TREE/r/$PROG/$PROG.R"
}
unit_matlab() {
    from "a copy of the checkout's matlab/mojolearn, its MEX built here (no toolbox file), the release's native" \
        "archive (library, header)"
    local prog=octave args=(--no-gui --quiet --eval)
    if command -v matlab > /dev/null 2>&1; then prog=matlab; args=(-batch); else need octave mkoctfile || return 1; fi
    mkdir -p "$W/matlab" && cp -R "$TREE/matlab/mojolearn" "$W/matlab/mojolearn" \
        && cp "$TREE/matlab/$PROG/$PROG.m" "$W/matlab/" || return 1
    # (no library named: the MEX asks the library directory's selector, so a GPU machine or a Mac takes its GPU's library)
    cd "$W/matlab" && env -u MOJOLEARN_LIB_NAME "$prog" "${args[@]}" "addpath('$W/matlab/mojolearn'); build_mojolearn; $PROG"
}
unit_lean() {
    # THE PACKAGE AS A USER REQUIRES IT (docs/release/LEAN4.md): from this repository by the release tag with subDir
    # lean (`require mojolearn from git "<url>" @ "v<version>" / "lean"`). Offline, the repository is a local git
    # repository of this run holding the commit's COMMITTED lean/ (git archive: nothing untracked, no .lake) at the
    # same place, lean/, tagged v<version>, required through a file:// URL with the same subDir: Lake checks out one
    # revision and loads the package from its lean/ exactly as from GitHub; only the rest of the repository's tree,
    # which the package never reads, is left out. The library: the release's core archive unpacked into a directory of
    # the user's own (no root, nothing written in the Homebrew prefix or /opt/mojolearn, so no lock), named by
    # MOJOLEARN_LIB_DIR alone when the package is built; the program then runs with NO variable and no library path (the
    # lakefile compiled the directory into the C file), and must load the library from that directory
    local ver repo="$W/lean/repo" app="$W/lean/app" own="$W/lean/home/mojolearn" clean=() v
    ver=$(cat "$(dirname "$LIB")/VERSION" 2> /dev/null)
    from "the commit's lean/ required as a user requires it (git, tag v$ver, subDir lean) from a local git repository" \
        "(file://), the release's native archive in a user directory named by MOJOLEARN_LIB_DIR at build time only"
    need lake git cc tar || return 1
    [ -n "$ver" ] || { echo "INSTALL_CHECK error: the core archive has no VERSION"; return 1; }
    mkdir -p "$repo" && git -C "$TREE" archive --format=tar HEAD lean | tar -C "$repo" -xf - || return 1
    [ -f "$repo/lean/c/mojolearn_core.h" ] \
        || { echo "INSTALL_CHECK error: lean/c/mojolearn_core.h is not committed (python3 tools/ops/gen_adapters.py --lang lean)"; return 1; }
    ( cd "$repo" && git init -q && git add -A \
        && git -c user.name=install-check -c user.email=install-check@localhost -c commit.gpgsign=false \
            commit -q -m "mojolearn $ver ($(git -C "$TREE" rev-parse --short=12 HEAD))" && git tag "v$ver" ) || return 1
    mkdir -p "$own" && tar -C "$own" --strip-components=1 -xzf "$NATIVE_CORE" || return 1
    # (a GPU machine's row, INSTALL_EXPECT_AUTO: that GPU's archive unpacked over the core one, lean/lakefile.lean)
    [ -z "$NATIVE_VENDOR" ] || tar -C "$own" --strip-components=1 -xzf "$NATIVE_VENDOR" || return 1
    own=$(cd "$own/lib" && pwd -P) || return 1
    # the consumer: the package's own toolchain pin; on Linux it names dlopen's and the threads' libraries itself (Lake
    # gives a program its own package's moreLinkArgs only, not a dependency's)
    mkdir -p "$app" && cp "$TREE/lean/$PROG/Main.lean" "$repo/lean/lean-toolchain" "$app/" || return 1
    printf 'import Lake\nopen Lake DSL System\n\npackage install_check where\n  moreLinkArgs := if System.Platform.isOSX then #[] else #["-ldl", "-lpthread"]\n\nrequire mojolearn from git "file://%s" @ "v%s" / "lean"\n\n@[default_target]\nlean_exe install_check where\n  root := `Main\n' \
        "$repo" "$ver" > "$app/lakefile.lean"
    # nothing of the job's: no MOJOLEARN_* variable (the job exports the archive's directories for the other
    # languages), no Homebrew prefix, no library path
    for v in $(compgen -e); do case "$v" in MOJOLEARN_*) clean+=(-u "$v") ;; esac; done
    clean+=(-u HOMEBREW_PREFIX -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH)
    ( cd "$app" && env "${clean[@]}" MOJOLEARN_LIB_DIR="$own" lake update && env "${clean[@]}" MOJOLEARN_LIB_DIR="$own" \
        lake build install_check ) || return 1
    cd "$W/lean" && env "${clean[@]}" "$app/.lake/build/bin/install_check" > "$W/lean/program.log" 2>&1
    v=$?
    cat "$W/lean/program.log"
    [ "$v" = 0 ] || return "$v"
    grep -q "^INSTALL_CHECK library $own/" "$W/lean/program.log" \
        || { echo "INSTALL_CHECK error: the library was not loaded from the directory the package was built with ($own)"; return 1; }
}
unit_mojo() {
    from "the release's native archive alone: the Mojo API's package (-I lib/mojo, mojo_api.mojoc) and the library" \
        "lib/mojolearn_select chooses, built by the pinned Mojo (no source of the checkout on the import path)"
    need pixi || return 1
    # src/mojo_api/LINKING.md "Without a checkout": the program compiled against the archive's precompiled Mojo API
    # (lib/mojo/mojo_api.mojoc), the library linked; the program's own Mojo runtime comes from the toolchain that
    # compiled it (a user's own; here the checkout's, the same pinned version the package was precompiled with). The
    # program is copied out of the checkout and built there, so nothing of src/ can be imported. --frozen: the
    # checkout's environment as locked, never a lock file rewritten. One compiler thread, on every machine (AGENTS.md
    # "One compiler thread per unit": at the compiler's own thread count a program came out with wrong constants)
    [ -f "$LIB/mojo/mojo_api.mojoc" ] \
        || { echo "INSTALL_CHECK error: no lib/mojo/mojo_api.mojoc in the core archive (tools/ops/native_archive.py mojo)"; return 1; }
    mkdir -p "$W/mojo" && cp "$TREE/src/mojo_api/$PROG/$PROG.mojo" "$W/mojo/" || return 1
    local name
    name=$(env -u MOJOLEARN_LIB_NAME "$LIB/mojolearn_select" "$LIB") || return 1
    echo "INSTALL_CHECK mojo package $LIB/mojo/mojo_api.mojoc, library $name"
    ( cd "$W/mojo" && pixi run --frozen --manifest-path "$TREE/pixi.toml" mojo build -j 1 -I "$LIB/mojo" \
        -o "$W/mojo/install_check" -Xlinker -L"$LIB" -Xlinker -l"$name" -Xlinker -rpath -Xlinker "$LIB" \
        -Xlinker -rpath -Xlinker "$PIXI_LIB" "$W/mojo/$PROG.mojo" ) || return 1
    cd "$W/mojo" && env -u MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE \
        LD_LIBRARY_PATH="$LIB:$PIXI_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$W/mojo/install_check"
}
unit_c() {
    # THE C CALLER (INSTALL_PROGRAM=cross_language only: the one-time cross-language identity test's C row; the release's
    # C row is brew's formula test): src/capi/tests/<program>/<program>.c, generated, calls only, compiled against the core
    # archive's header and the library its lib/mojolearn_select chooses, as a user's C program is (no variable set)
    from "the release's native archive alone: include/mojolearn_core.h and the library lib/mojolearn_select chooses"
    need cc || return 1
    [ "$PROG" != install_check ] || { echo "INSTALL_CHECK error: the c unit has no install check (brew's row is the release's C row)"; return 1; }
    local name
    name=$(env -u MOJOLEARN_LIB_NAME "$LIB/mojolearn_select" "$LIB") || return 1
    echo "INSTALL_CHECK c library $name"
    mkdir -p "$W/c" && cp "$TREE/src/capi/tests/$PROG/$PROG.c" "$W/c/" || return 1
    local rpath=(-Wl,-rpath,"$LIB"); [ "$(uname -s)" = Linux ] && rpath=(-Wl,--disable-new-dtags -Wl,-rpath,"$LIB")
    ( cd "$W/c" && cc -std=c11 -O1 -Wall -Wextra -I"$INC" -o "$W/c/$PROG" "$W/c/$PROG.c" -L"$LIB" -l"$name" \
        "${rpath[@]}" -lm ) || return 1
    cd "$W/c" && env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME \
        -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH -u MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE "$W/c/$PROG"
}
unit_brew() {
    from "the release's Homebrew formula (packaging/homebrew/mojolearn.rb.in) in a local tap, its URL the release's" \
        "native archive $(basename "$NATIVE_CORE")"
    need brew git || return 1
    # the formula as the release writes it (tools/ops/native_archive.py formula; docs/release/HOMEBREW.md), for this
    # machine's platform, its URL the archive's own file; the tap a git directory of this run (brew taps it by path)
    local tap="$W/brew/tap" name=mojolearn-install-check/local rc
    mkdir -p "$tap/Formula" "$W/brew/cache" || return 1
    "$PY" "$TREE/tools/ops/native_archive.py" formula --native "$NATIVE" --url-base "file://$NATIVE" \
        --platforms "$BREW_PLATFORM" --out "$tap/Formula/mojolearn.rb" || return 1
    git -C "$tap" init -q && git -C "$tap" add Formula/mojolearn.rb \
        && git -C "$tap" -c user.name=install-check -c user.email=install-check@localhost commit -q -m "the formula" \
        || return 1
    export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_ANALYTICS=1 HOMEBREW_NO_ENV_HINTS=1 HOMEBREW_NO_INSTALL_CLEANUP=1 \
        HOMEBREW_CACHE="$W/brew/cache"
    # the keg stands alone: no library variable of this run points brew's test at the unpacked archive
    unset MOJOLEARN_CAPI_DIR MOJOLEARN_LIB_DIR MOJOLEARN_RUNTIME_LIB_DIR MOJOLEARN_LIB_NAME
    # not while the go unit builds over /opt/mojolearn (homebrew_prefix_lock)
    homebrew_prefix_lock
    # a keg of the same name from another tap (a user's own mojolearn/tap install) shares Homebrew's Cellar/mojolearn:
    # this check never replaces or removes it, it stops and says so
    if ! brew tap 2> /dev/null | grep -qx "$name" && brew list --versions mojolearn > /dev/null 2>&1; then
        echo "INSTALL_CHECK error: a mojolearn keg not of this check is installed ($(brew list --versions mojolearn));" \
            "uninstall it, then run this check again"
        return 1
    fi
    # a keg or tap left by an earlier run of this check goes first (the tap's name is this check's own, never a user's)
    brew uninstall --force "$name/mojolearn" > /dev/null 2>&1; brew untap --force "$name" > /dev/null 2>&1
    brew tap "$name" "$tap" && brew install "$name/mojolearn" && brew test "$name/mojolearn"
    rc=$?
    # the installed keg's VERSION (the archive's): the row's detail
    [ "$rc" = 0 ] && echo "INSTALL_CHECK brew passed version $(cat "$(brew --prefix "$name/mojolearn")/VERSION")"
    brew uninstall --force "$name/mojolearn" > /dev/null 2>&1; brew untap --force "$name" > /dev/null 2>&1
    return "$rc"
}

# THE BOUND ROW (bound-hip): the measurement that decides the linked default on AMD (adapters/select/mojolearn_select.c
# SEL_LINKED_AMD). MAX's device memory manager reserves 90 % of the device's FREE memory in every process unless
# MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE bounds it (src/core/process_setup.mojo: a slow start, and a second process
# on the GPU fails). A program that links the AMD library gets the bound only from the library itself, at its first
# use, AFTER the Mojo runtime library is loaded; whether MAX still honours it then cannot be read from MAX's
# documentation. So: the cpp unit's program of this run (linked against the AMD library with no name given: its row
# is green) is started with the variable UNSET, and the device memory in use is read from the kernel driver
# (/sys/class/drm/card*/device/mem_info_vram_used, the count rocm-smi --showmeminfo vram prints) before the start and
# every 20 ms while it runs. Honoured: the program holds about the bound (BOUND_BYTES, the number of process_setup.mojo
# AMD_MEMORY_MANAGER_BYTES and mojolearn_select.c SEL_AMD_MEMORY_MANAGER_BYTES). Ignored: about 90 % of the device
# (170 GB on an MI300X). The row is
#   red    when the program held more than BOUND_LIMIT (the bound, and three times as much again for what the HIP
#          runtime, the code objects and the driver hold outside the manager);
#   red    ("not decided", never green) when the reading cannot show a reservation at all: the CONTROL, the same
#          program started with the variable exported as BOUND_CONTROL (set before the runtime is loaded, the order
#          that is proven), must hold at least half of (BOUND_CONTROL - BOUND_BYTES) more than the unset run; when it
#          does not, a small reading of the unset run proves nothing; also with no such file on the machine, fewer
#          than three samples, or a program that did not exit 0;
#   green  otherwise. Its detail carries both readings.
# Serial by nature (one device, one reading at a time): it runs alone, after every language of this run has finished.
# A red row: set SEL_LINKED_AMD to 0 (the one switch; these checks follow it).
BOUND_ROW=bound-hip
BOUND_BYTES=1073741824
BOUND_LIMIT=$(( 4 * BOUND_BYTES ))
BOUND_CONTROL=$(( 8 * BOUND_BYTES ))
vram_used() {  # the bytes of device memory in use on the AMD GPUs of this machine, as the kernel driver counts them
    local t=0 v f
    for f in /sys/class/drm/card*/device/mem_info_vram_used; do
        [ -r "$f" ] || continue
        read -r v < "$f" || continue
        case "$v" in ''|*[!0-9]*) continue ;; esac
        t=$(( t + v ))
    done
    echo "$t"
}
vram_peak_of() {  # <log> <command...>: runs it; prints "<bytes in use before> <most in use while it ran> <samples> <rc>"
    local log=$1 before peak n=0 v pid rc
    shift
    before=$(vram_used); peak=$before
    "$@" >> "$log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2> /dev/null; do
        v=$(vram_used); n=$(( n + 1 ))
        [ "$v" -gt "$peak" ] && peak=$v
        sleep 0.02
    done
    wait "$pid"; rc=$?
    echo "$before $peak $n $rc"
}
bound_row() {  # writes rc/, seconds/, detail/ and logs/ of $BOUND_ROW; returns 0 green, 1 red
    local log="$RES/logs/$BOUND_ROW.log" prog="$W/cpp/build/install_check" s why="" var=MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE
    local ub=0 up=0 un=0 urc=none cb=0 cp=0 cn=0 crc=none held=0 control=0 mib=1048576
    local clean=(env -u MOJOLEARN_CAPI_DIR -u MOJOLEARN_LIB_DIR -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_LIB_NAME
                 -u LD_LIBRARY_PATH)
    s=$(date +%s)
    : > "$log"
    if [ "$(cat "$RES/rc/cpp$SUF" 2> /dev/null)" != 0 ] || [ ! -x "$prog" ]; then
        why="not decided: the row runs the cpp row's program, and cpp$SUF is not green in this run"
    elif ! ls /sys/class/drm/card*/device/mem_info_vram_used > /dev/null 2>&1; then
        why="not decided: no /sys/class/drm/card*/device/mem_info_vram_used on this machine (the kernel driver's count of the device memory in use)"
    else
        echo "== $var unset" >> "$log"
        read -r ub up un urc <<< "$(cd "$W/cpp" && vram_peak_of "$log" "${clean[@]}" -u "$var" "$prog")"
        echo "== $var=$BOUND_CONTROL (the control)" >> "$log"
        read -r cb cp cn crc <<< "$(cd "$W/cpp" && vram_peak_of "$log" "${clean[@]}" "$var=$BOUND_CONTROL" "$prog")"
        held=$(( up - ub )); control=$(( cp - cb ))
        echo "== unset: before $ub most $up samples $un rc $urc; control: before $cb most $cp samples $cn rc $crc" >> "$log"
        if [ "$urc" != 0 ] || [ "$crc" != 0 ]; then
            why="not decided: the program exited $urc with $var unset and $crc with it exported"
        elif [ "$un" -lt 3 ] || [ "$cn" -lt 3 ]; then
            why="not decided: $un and $cn readings while the program ran (three are needed)"
        elif [ "$held" -gt "$BOUND_LIMIT" ]; then
            why="THE BOUND IS NOT HONOURED: started with $var unset, the linked program held $(( held / mib )) MiB of device memory, more than the limit of $(( BOUND_LIMIT / mib )) MiB (the library's own setting of $BOUND_BYTES comes too late for MAX); set SEL_LINKED_AMD to 0 in adapters/select/mojolearn_select.c"
        elif [ $(( control - held )) -lt $(( (BOUND_CONTROL - BOUND_BYTES) / 2 )) ]; then
            why="not decided: the program held $(( held / mib )) MiB with $var unset and $(( control / mib )) MiB with it exported as $BOUND_CONTROL: the kernel driver's count does not show the manager's reservation, so the small reading proves nothing"
        fi
    fi
    echo $(( $(date +%s) - s )) > "$RES/seconds/$BOUND_ROW"
    if [ -z "$why" ]; then
        echo "a program linked against $INSTALL_EXPECT_AUTO with no library named, started with $var unset, held" \
            "$(( held / mib )) MiB of device memory at the most ($un readings; the limit $(( BOUND_LIMIT / mib )) MiB);" \
            "the control, $var=$BOUND_CONTROL exported, held $(( control / mib )) MiB ($cn readings); the cpp row's" \
            "program" > "$RES/detail/$BOUND_ROW"
        echo 0 > "$RES/rc/$BOUND_ROW"
        return 0
    fi
    echo "$why" > "$RES/detail/$BOUND_ROW"
    echo 3 > "$RES/rc/$BOUND_ROW"
    return 1
}

SAMPLER=""
declare -F busy_sampler > /dev/null && SAMPLER=$(busy_sampler "$RES/busy_cores.txt" 30)
for u in "${US[@]}"; do rm -f "$RES/rc/$u$SUF" "$RES/detail/$u$SUF"; done
rm -f "$RES/rc/$BOUND_ROW" "$RES/detail/$BOUND_ROW"
MEM_MB=0
if declare -F alloc_mem_total_kb > /dev/null; then MEM_MB=$(( $(alloc_mem_total_kb) / 1024 ))
elif [ "$(uname -s)" = Darwin ]; then MEM_MB=$(( $(sysctl -n hw.memsize 2> /dev/null || echo 0) / 1048576 )); fi
JOBS=$CORES; [ "$JOBS" -gt ${#US[@]} ] && JOBS=${#US[@]}
BY_MEM=$(( MEM_MB * 8 / 10 / ${INSTALL_UNIT_PEAK_MB:-4096} ))
[ "$MEM_MB" -gt 0 ] && [ "$JOBS" -gt "$BY_MEM" ] && JOBS=$BY_MEM
[ "$JOBS" -ge 1 ] || JOBS=1
say "PARALLEL PLAN: ${#US[@]} languages, $JOBS at once (the allocation's $CORES cores, $MEM_MB MB of memory), each in its own process group and fresh directory"
export -f need from homebrew_prefix_lock unit_python unit_go unit_rust unit_cpp unit_julia unit_r unit_matlab unit_lean \
    unit_mojo unit_c unit_brew julia_assets_are_local julia_local_urls
export TREE W DIST LIB INC LIB_NAME PIXI_LIB PY CORES NATIVE NATIVE_CORE NATIVE_VENDOR BREW_PLATFORM GO_DEFAULT_DIR \
    HOMEBREW_PREFIX_LOCK PROG EXPECT_VENDOR
pids=()
running_units() {  # how many of the started units are still running
    local n=0 p
    for p in ${pids[@]+"${pids[@]}"}; do kill -0 "$p" 2> /dev/null && n=$(( n + 1 )); done
    echo "$n"
}
for u in "${US[@]}"; do
    if [ "$u" = brew ] && [ "$BREW_PLATFORM" != macos-arm64 ]; then
        # NOT ON THIS MACHINE: brew's row is the macOS release leg's (the header's `brew`); stated, never run, never red
        echo elsewhere > "$RES/rc/$u"; echo 0 > "$RES/seconds/$u"
        echo "INSTALL_CHECK not on this machine: brew's row is the macOS release leg's (tools/release_capi.py" \
            "smoke-macos runs this unit on the Mac over dist/macos and native/macos)" > "$RES/logs/$u.log"
        continue
    fi
    # (never a bare `wait`: the busy-core sampler is a background job of this shell that never ends)
    while [ "$(running_units)" -ge "$JOBS" ]; do sleep 2; done
    (
        s=$(date +%s)
        # GNU timeout leads a new process group and stops the whole of it at the deadline (deadline above)
        # (the julia unit's deadline counts work, not waiting on a download: julia_download_seconds)
        secs=$TIMEOUT
        [ "$u" != julia ] || secs=$(julia_download_seconds)
        deadline "$secs" bash -c "unit_$u" < /dev/null
        echo $? > "$RES/rc/$u$SUF"
        echo $(( $(date +%s) - s )) > "$RES/seconds/$u$SUF"
    ) > "$RES/logs/$u$SUF.log" 2>&1 &
    pids+=($!)
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
[ -z "$SAMPLER" ] || kill "$SAMPLER" 2> /dev/null

# ---- the verdict of each language: its exit 0 AND the three lines its program prints; the detail its row carries
GREEN=0; RED=0; ELSEWHERE=0; LINES=()
for u in "${US[@]}"; do
    r=$u$SUF   # the row's name: the language, with the vendor's suffix in a GPU machine's run (INSTALL_EXPECT_AUTO)
    log="$RES/logs/$r.log"; rc=$(cat "$RES/rc/$r" 2> /dev/null || echo none); secs=$(cat "$RES/seconds/$r" 2> /dev/null || echo ?)
    if [ "$rc" = elsewhere ]; then
        # not run here, by rule (the launch loop): neither green nor red; its row is written where it is run
        ELSEWHERE=$(( ELSEWHERE + 1 ))
        LINES+=("- $u: not on this machine: $(grep -a -m 1 '^INSTALL_CHECK not on this machine: ' "$log" | cut -c36-)")
        continue
    fi
    report=$(grep -a -m 1 '^INSTALL_CHECK report ' "$log" | cut -c22-)
    version=$(printf '%s' "$report" | grep -a -o -m 1 '"version": *"[^"]*"' | sed 's/.*: *"//; s/"$//')
    schema=$(printf '%s' "$report" | grep -a -o -m 1 '"schema_hash": *"\{0,1\}-\{0,1\}[0-9]*' | sed 's/.*: *"\{0,1\}//')
    vendor=$(printf '%s' "$report" | grep -a -o -m 1 '"vendor": *"[^"]*"' | sed 's/.*: *"//; s/"$//')
    column=$(grep -a -m 1 '^INSTALL_CHECK column ' "$log" | cut -c22- | tr -s ' \t' ' ' | cut -c1-120)
    rows=$(grep -a -m 1 '^INSTALL_CHECK rows ' "$log" | cut -d' ' -f3)
    installed=$(grep -a -m 1 '^INSTALL_CHECK from ' "$log" | cut -c20-)
    # brew: the formula's own test is its program (a C program against the installed header and library, checked by
    # `brew test`); green when brew exited 0 and the unit printed the installed keg's version
    brewed=$(grep -a -m 1 '^INSTALL_CHECK brew passed version ' "$log" | cut -c35-)
    why=""
    if [ "$rc" != 0 ]; then
        case "$rc" in
            124|137|142) why="stopped at the ${TIMEOUT}s deadline" ;;
            none) why="not run" ;;
            *) why="rc $rc: $( { grep -a -m 1 '^INSTALL_CHECK error' "$log" || grep -a -m 1 -i -E 'error|fail' "$log"; } | cut -c1-200)" ;;
        esac
    elif [ "$u" = brew ]; then
        [ -n "$brewed" ] || why="brew install and brew test passed but the installed keg named no VERSION"
    elif [ -z "$version" ] || [ -z "$schema" ]; then why="the program printed no library version and schema hash (runtime_report)"
    elif [ "$PROG" = cross_language ] && ! grep -a -q '^XLANG_END	' "$log"; then
        # the cross-language test's runner: its report and its end line (its digests are the test's verdict's)
        why="the case runner printed no XLANG_END line (it stopped before its last case)"
    elif [ "$PROG" = install_check ] && [ -z "$column" ]; then why="the program printed no column"
    elif [ "$PROG" = install_check ] && [ "$rows" != 6 ]; then why="predicted ${rows:-no} labels for 6 rows"
    elif [ -n "$EXPECT_LINKED" ] && [ "$vendor" != "$EXPECT_LINKED" ]; then
        # THE GPU MACHINE'S ROWS (INSTALL_EXPECT_AUTO; its languages all link the core when the program is built): the
        # program took another library than the rule gives on this machine with no name given
        # (adapters/select/mojolearn_select.c: the GPU's library; on AMD with SEL_LINKED_AMD 0, the CPU library)
        why="the program ran on the ${vendor:-unnamed} library, not the $EXPECT_LINKED library, with no library named (this machine's GPU library: $INSTALL_EXPECT_AUTO; SEL_LINKED_AMD $LINKED_AMD)"
    fi
    if [ -z "$why" ] && [ "$u" = brew ]; then
        GREEN=$(( GREEN + 1 ))
        echo "version $brewed; brew install and brew test of the formula (its C program against the installed header" \
            "and library) (${secs}s); native archives $(cut -c1-12 "$RES/native.sha256"); installed from ${installed:-?}" \
            > "$RES/detail/$u"
        LINES+=("- $u: green: $(cat "$RES/detail/$u")")
    elif [ -z "$why" ]; then
        GREEN=$(( GREEN + 1 ))
        echo "version $version, schema hash $schema, vendor $vendor; column $column;" \
            "$([ "$PROG" = install_check ] && echo "6 rows predicted" || echo "every case run (XLANG_END)") (${secs}s);" \
            "installed from ${installed:-?}" > "$RES/detail/$r"
        LINES+=("- $r: green: $(cat "$RES/detail/$r")")
    else
        RED=$(( RED + 1 ))
        # a program that exited 0 but did not print what it owes is red too: its rc word says so for the rows' writer
        [ "$rc" = 0 ] && echo 3 > "$RES/rc/$r"
        # what this unit downloads (the NETWORK note above): a failed download in its log is the network's, not ours
        case "$u" in
            python) net="downloads numpy from PyPI" ;;
            julia) net="downloads the General registry into its clean depot$([ "${INSTALL_JULIA_ARTIFACTS:-generated}" = committed ] && echo ", and the release's archives from GitHub")" ;;
            lean) net="downloads the Lean toolchain through elan when absent" ;;
            rust) net="reads the crates.io index while packing (cargo publish --dry-run), and the Rust toolchain through rustup when absent" ;;
            brew) net="downloads nothing of ours (the archive is a local file; Homebrew may fetch its own Ruby)" ;;
            *) net="downloads nothing" ;;
        esac
        LINES+=("- $r: red: $why (logs/$r.log; this unit $net)")
    fi
done
# ---- THE BOUND ROW, after every language has finished (nothing else of this run holds the device while it measures)
ROWS=${#US[@]}
if [ "$EXPECT_VENDOR" = hip ] && [ "$LINKED_AMD" = 1 ] && [ "$PROG" = install_check ]; then
    ROWS=$(( ROWS + 1 ))
    if bound_row; then
        GREEN=$(( GREEN + 1 )); LINES+=("- $BOUND_ROW: green: $(cat "$RES/detail/$BOUND_ROW")")
    else
        RED=$(( RED + 1 )); LINES+=("- $BOUND_ROW: red: $(cat "$RES/detail/$BOUND_ROW") (logs/$BOUND_ROW.log)")
    fi
fi
RESULT=green; [ "$RED" -gt 0 ] && RESULT="red: $RED language(s)"
BUSY=$( { declare -F busy_of > /dev/null && busy_of "$RES/busy_cores.txt"; } || echo "not sampled")
{
    echo "# install checks $(cat "$RES/commit") wheels $(cat "$RES/artifacts.sha256")"
    echo
    echo "languages: $ROWS green: $GREEN red: $RED not on this machine: $ELSEWHERE"
    echo "result: $RESULT"
    echo
    printf '%s\n' "${LINES[@]}"
    echo
    echo "- python installs the release's wheels, brew its formula over the release's native archive, go its module" \
        "(a module zip of the commit, fetched as go get fetches it) over that archive in /opt/mojolearn, rust the two" \
        "crates as cargo packs them for crates.io, julia its package with the archives as its artifacts, lean its" \
        "package by tag with subDir lean (a local git repository of the commit's lean/) over that archive in a user" \
        "directory, cpp the archive's CMake package (find_package) and mojo the archive's Mojo package (-I lib/mojo)," \
        "with no checkout; every other language installs its adapter's source from the checkout over that archive's" \
        "library and headers (the release builds no package for them yet); each line says what it installed from"
    echo "- native archives $(cat "$RES/native.sha256") (NATIVE-SHA256SUMS); this machine's: $(basename "$NATIVE_CORE")"
    echo "- $(hostname): busy cores of $CORES: $BUSY; wall $(( $(date +%s) - START ))s"
} > "$RES/SUMMARY.md"
cat "$RES/SUMMARY.md"
# the work directories (venv, build trees, copies) never leave: the logs and verdicts above are the record
if [ "${INSTALL_KEEP_WORK:-0}" = 1 ]; then say "work kept: $W"; else rm -rf "$W"; fi
[ "$RED" -eq 0 ] && exit 0 || exit 1
