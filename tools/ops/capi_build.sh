#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_build.sh -- THE CORE AS A PLAIN C LIBRARY (lane CAPI, 2026-12-05; modelled on
# tools/ops/core_only_build.sh; one library per column and mode: lane CAPI-DEVICES, ABI 7).
#
#   tools/ops/capi_build.sh [--target host|metal|<a GPU target of tools/ops/release_targets.py: sm_75, sm_80, sm_89,
#                           gfx942, ...>] [--mode identical|fast] [--print-flags]
#                           [--compile-check] [--no-generate] [--define NAME[=VALUE]]... [--out-dir DIR]
#
#   target host (default): the CPU column, identical only (-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1),
#       build/capi/libmojolearn_core.{dylib,so}
#   target metal (macOS) | an NVIDIA sm_<NN> or AMD gfx<NNN> target of the list (Linux): one GPU column, in one mode (identical: -D
#       MOJOLEARN_NUMERIC_IDENTICAL=1; fast: no mode define), build/capi/libmojolearn_core_<target>_<mode>.{dylib,so}:
#       the flags the old merged-group build (deleted) gave a GPU tier set (one --target-accelerator; the Linux CPU pinned to
#       x86-64-v3 with its features, so the host bytes do not follow the runner; macOS --target-cpu apple-m1 and
#       --target-accelerator apple-m1, the Metal target whose payloads run on macOS 15 and later, or
#       MOJOLEARN_APPLE_ACCELERATOR).
#   An adapter loads the library of the column and mode it wants (mojolearn_core_column answers which a loaded library
#   is); device='cpu' beside a GPU is the host library loaded beside it (capi/mojolearn_core.h "DEVICE AND NUMERIC
#   MODE").
#
#   1. stages capi/mojolearn_core_capi.mojo's import closure, and nothing else, into a fresh directory
#      (tools/ops/stage.py `sources`, which REFUSES a closure file importing Python or bindings/), so the
#      compile physically sees no bindings/ and no python/;
#   2. builds it there: mojo build --emit shared-lib with the column's and the mode's defines;
#   3. lists the exported mojolearn_* symbols (nm -gU / nm -D --defined-only) and fails when one function
#      capi/mojolearn_core.h declares is not exported; lists the linked libraries (otool -L / ldd) and fails on a
#      libpython.
#   Between 2 and 3 the build gates and stages below (PTX .rn PIN, NATIVE CUBIN, the read-backs and kernel audits, and
#   last OWNED HOST MATH: tools/ops/host_math.py, switch MOJOLEARN_HOST_MATH_OWNED, docs/build/HOST_MATH.md).
# One compile, serial by nature (one root, one link): the compiler parallelizes inside. Several columns and modes
# are independent compiles: run them on different boxes (each GPU column on its own runner), not in this script.
set -euo pipefail
cd "$(dirname "$0")/../.."
target=host
mode=identical
# --compile-check (AGENTS.md "Local -O0 compile check"): the same closure and flags at -O0, to find compile errors
# fast; the image is written inside the staging directory and deleted with it: never loaded, run, smoked or kept.
check=0
# --print-flags: print the column's and the mode's compile flags (one line) and exit, building nothing: THE ONE SOURCE
# of a column's flags for a program that compiles the core into itself (a Mojo runner over the core), so its column
# is the C library's of the same target and mode
print_flags=0
# --no-generate: the caller already wrote the two generated sources below once for this tree (the release's box job,
# tools/ops/capi_release_build_job.sh, builds every column at once in ONE tree: two builds writing the same generated
# file at the same moment could stage a half-written one)
generate=1
# --define NAME[=VALUE] (repeatable) and --out-dir DIR (lane old-python-tools, 2026-12-08): an experiment arm of the C
# library (AGENTS.md "Experiments": every experiment is a -D MOJOLEARN_<AREA>_FAST_<NAME> define, measured by an A/B):
# the arm's defines are added to the column's flags and its library is written to DIR (default build/capi), so two
# arms of one column and mode never overwrite each other. An adapter loads it with MOJOLEARN_LIB_DIR=DIR.
extra_defines=""
out_dir=""
# --split [--split-args "..."] (lane split-build, 2026-12-08; default off): THE SPLIT C LIBRARY, a front library and family
# units behind the same header, exports and library name (core/split_unit.mojo; map tools/ops/capi_units.json): each a
# separate `mojo build --emit shared-lib -j 1`, side by side up to the memory (tools/ops/capi_split.py build, which this
# hands the column's flags, the out directory and --split-args: --units a,b --workers N --reserve-gib G --peaks TSV
# --slot --keep-stage DIR). Without --split this script builds the single library exactly as before.
split=0
split_args=""
while [ $# -gt 0 ]; do
    case "$1" in
        --target) target=${2:?--target needs host, metal or a GPU target of tools/ops/release_targets.py}; shift 2 ;;
        --mode) mode=${2:?--mode needs identical or fast}; shift 2 ;;
        --define)
            d=${2:?--define needs NAME or NAME=VALUE}
            case "$d" in [A-Za-z_]*) ;; *) echo "capi_build: --define '$d' is not a define name" >&2; exit 2 ;; esac
            case "$d" in *[!A-Za-z0-9_=.-]*) echo "capi_build: --define '$d' holds a character a define cannot" >&2; exit 2 ;; esac
            extra_defines="$extra_defines -D $d"; shift 2 ;;
        --out-dir) out_dir=${2:?--out-dir needs a directory}; shift 2 ;;
        --compile-check) check=1; shift ;;
        --print-flags) print_flags=1; shift ;;
        --no-generate) generate=0; shift ;;
        --split) split=1; shift ;;
        --split-args) split_args=${2?--split-args needs a string}; shift 2 ;;
        *) echo "capi_build: unknown argument '$1' (--target T --mode M [--define D]... [--out-dir DIR])" >&2; exit 2 ;;
    esac
done
case "$mode" in identical|fast) ;; *) echo "capi_build: --mode is identical or fast, got '$mode'" >&2; exit 2 ;; esac
root=capi/mojolearn_core_capi.mojo
case "$(uname -s)" in Darwin) ext=dylib; plat=darwin ;; *) ext=so; plat=linux ;; esac
flags=""
case "$target" in
    host)
        [ "$mode" = identical ] || { echo "capi_build: the host column is identical only (as the host wheel set)" >&2; exit 2; }
        flags="-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1"
        # THE HOST CPU IS A TARGET TOO (lane lost-mechanisms, 2026-12-09; the old build scripts' pin, lost with
        # bindings/): `mojo build` defaults --target-cpu to the chip that runs the compiler, so an unpinned host
        # library carries that chip's features (0.3.0's Linux wheel shipped AVX-512 host code and died with SIGILL on
        # a Zen 3 host; an M2/M4 build carries bf16/i8mm/SME an M1 lacks). The same pins as the GPU columns' host code
        # below; the ISA baseline gates after the compile check the result.
        case "$(uname -s)/$(uname -m)" in
            Darwin/*) flags="--target-cpu apple-m1 $flags" ;;
            Linux/x86_64) flags="--target-cpu ${MOJOLEARN_LINUX_CPU:-x86-64-v3} --target-features ${MOJOLEARN_LINUX_CPU_FEATURES:-+avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,+popcnt,+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave} $flags" ;;
            # LINUX ON ARM (lane w521, 2026-12-20: Graviton, Ampere, Jetson Orin, DGX Spark): pinned like every other
            # host, to the Neoverse N1 (ARMv8.2-A: Graviton2, Ampere Altra, and every newer server core), so a build
            # on a Graviton4 does not carry SVE2 a Graviton2 lacks. No aarch64 wheel has been built yet: the first build
            # confirms the name with the pinned compiler (docs/plans/WHEEL_SIZE_AND_DEVICES_2026-12-20.md)
            Linux/aarch64) flags="--target-cpu ${MOJOLEARN_LINUX_ARM_CPU:-neoverse-n1} $flags" ;;
        esac
        name=libmojolearn_core ;;
    metal)
        [ "$plat" = darwin ] || { echo "capi_build: --target metal builds on macOS" >&2; exit 2; }
        # the wheel's Metal target (lane PASS2-WIRE, afam2-a item 4): the Python Metal column compiles at metal:1
        # (bindings/merged_build.sh, the release's MOJOLEARN_APPLE_ACCELERATOR, tools/bincache.py), so the C Metal
        # library is built for the same accelerator unless the caller names another; and the wheel's minimum macOS
        # (merged_build.sh's link flags, MACOS_FLOOR 11.0) instead of the SDK's
        # THE METAL PAYLOADS' MINIMUM MACOS (lane w508, 2026-12-19; corrected by lane w943, 2026-12-26). The Mojo compiler
        # passes each kernel to `xcrun -sdk macosx metal` with no macOS version, and Apple's tool then takes the newest
        # macOS of the installed SDK: 0.9.1 (built for `metal:1`) and the first build for `apple-m1` both carried
        # air64-apple-macosx26.0.0 in every payload, although both names are the same Metal 3.2 / AIR 2.7 target in the
        # libraries. So the name alone does not decide it: tools/compile_slot.sh gives the compile of a Metal target
        # MACOSX_DEPLOYMENT_TARGET = tools/ops/macos_floor.py METAL_MINIMUM_MACOS, which Apple's tool reads. A Metal
        # build therefore runs with --slot; one without it is refused by the payload check below when the SDK is newer.
        # (The unset below is for the links, whose minimum macOS is in the flags.) The name still matters: `apple-m1`
        # is the target without Metal 4 (`apple-m1-metal4` needs macOS 26), core/apple_air.mojo picks the pre-Metal-4
        # simdgroup spelling for it, and it is stated once: tools/ops/macos_floor.py METAL_ACCELERATOR.
        apple_accel=${MOJOLEARN_APPLE_ACCELERATOR-$(python3 "$(dirname "$0")/macos_floor.py" --metal-accelerator)}
        case "$apple_accel" in
            *[!A-Za-z0-9:_.-]*) echo "capi_build: MOJOLEARN_APPLE_ACCELERATOR='$apple_accel': ONE accelerator name (e.g. apple-m1)" >&2; exit 2 ;;
        esac
        flags="--target-cpu apple-m1"
        [ -z "$apple_accel" ] || flags="$flags --target-accelerator $apple_accel"
        unset MACOSX_DEPLOYMENT_TARGET
        sdk=$(xcrun --sdk macosx --show-sdk-version)
        flags="$flags -Xlinker -platform_version -Xlinker macos -Xlinker 11.0 -Xlinker $sdk"
        name=libmojolearn_core_metal_$mode ;;
    sm_[0-9]*|gfx[0-9]*)
        # ANY NVIDIA OR AMD TARGET OF THE ONE LIST (tools/ops/release_targets.py TARGETS; lane w521, 2026-12-20): a new
        # architecture is a row there, and this script builds it with no edit. `device_code` is the form of its device
        # code (ptx, cubin, hip): what decides the NATIVE CUBIN stage below
        [ "$plat" = linux ] || { echo "capi_build: --target $target builds on Linux" >&2; exit 2; }
        device_code=$(python3 "$(dirname "$0")/release_targets.py" code "$target") \
            || { echo "capi_build: --target $target is no GPU target of the release (tools/ops/release_targets.py TARGETS)" >&2; exit 2; }
        case "$(uname -m)" in
            x86_64) flags="--target-cpu ${MOJOLEARN_LINUX_CPU:-x86-64-v3} --target-features ${MOJOLEARN_LINUX_CPU_FEATURES:-+avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,+popcnt,+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave}" ;;
            aarch64) flags="--target-cpu ${MOJOLEARN_LINUX_ARM_CPU:-neoverse-n1}" ;;  # (LINUX ON ARM, the host case above)
            *) flags="" ;;
        esac
        flags="$flags --target-accelerator $target"
        name=libmojolearn_core_${target}_$mode ;;
    *) echo "capi_build: --target is host, metal or a GPU target of tools/ops/release_targets.py ($(python3 "$(dirname "$0")/release_targets.py" list --platform linux 2> /dev/null)), got '$target'" >&2; exit 2 ;;
esac
if [ "$target" = host ] && [ "$plat" = darwin ]; then
    # the host library on macOS: the wheel's minimum macOS too (MACOS_FLOOR, as the deleted merged-group build linked)
    unset MACOSX_DEPLOYMENT_TARGET
    flags="$flags -Xlinker -platform_version -Xlinker macos -Xlinker 11.0 -Xlinker $(xcrun --sdk macosx --show-sdk-version)"
fi
if [ "$plat" = darwin ]; then
    # ROOM FOR THE INSTALL NAMES (the native archive and its Homebrew formula, 2026-12-15): every macOS library is
    # linked with the most header space ld64 can leave, so tools/ops/capi_wheel.py pack (LC_RPATH @loader_path, install
    # name @rpath/<file>) and Homebrew, which renames every library of the formula's keg to its own path when it
    # installs it, can rewrite the load commands; without it a longer name than the build tree's does not fit and the
    # rewrite fails. Link layout only: no code, no section and no export changes
    flags="$flags -Xlinker -headerpad_max_install_names"
fi
if [ "$target" != host ] && [ "$mode" = identical ]; then
    flags="$flags -D MOJOLEARN_NUMERIC_IDENTICAL=1"
fi
flags="$flags$extra_defines"
if [ "$print_flags" = 1 ]; then
    printf '%s\n' "$flags"
    exit 0
fi
if [ -n "$out_dir" ]; then
    mkdir -p "$out_dir"
    out_dir=$(cd "$out_dir" && pwd)
else
    out_dir="$PWD/build/capi"
fi
out="$out_dir/$name.$ext"
# THE VERIFY REUSE KEYS OF THIS LIBRARY (audit cicd-eval, 2026-12-10): tools/ops/capi_split.py keys from THIS tree and
# the flags this build compiled with, written beside the library as $out_dir/$name.unit-keys.json with the sha256 of
# the files it describes. tools/ops/core_verify_column.sh --reuse-unchanged reuses a unit's verdict only through these
# keys (before, it keyed the verifier's own checkout, which need not be the tree, the flags or the defines the library
# in --lib-dir was built from). A split build of chosen units (--split-args --units) leaves a directory whose units
# come from different builds: it gets NO keys file (and loses an older one), so nothing in it is reused. A failure to
# write the keys never fails the build: the library is only not reusable. Serial by nature (one stage and import walk,
# seconds to a minute); after the library is complete.
write_unit_keys() {  # write_unit_keys split|single
    local keys="$out_dir/$name.unit-keys.json" libs
    rm -f "$keys"
    if [ "$1" = split ]; then
        case " $split_args " in *" --units "*|*" --units="*)
            echo "capi_build: no reuse keys for a build of chosen units ($out_dir holds units of other builds)"; return 0 ;;
        esac
        libs=(--library "$out" --library "$out_dir/units.json")
    else
        libs=(--library "$out")
    fi
    [ -f "$out_dir/libMojolearnMath.$ext" ] && libs+=(--library "$out_dir/libMojolearnMath.$ext")
    python3 tools/ops/capi_split.py keys --target "$target" --mode "$mode" --flags="$flags" "${libs[@]}" \
        --json "$keys.tmp" > /dev/null 2>&1 && mv "$keys.tmp" "$keys" \
        && echo "capi_build: verify reuse keys -> $keys" \
        || { rm -f "$keys.tmp"; echo "capi_build: WARNING: no verify reuse keys written (tools/ops/capi_split.py keys); this library is not reusable"; }
}
# the AMD identical machine-code audit (below, and per unit in capi_split.py) needs an LLVM disassembler that knows
# amdgcn: refused BEFORE the compile, as the old build_sets.sh did (lane lost-mechanisms)
if [ "$check" = 0 ] && [ "$mode" = identical ]; then
    case "$target" in gfx*)
        python3 tools/ops/hip_contract.py find-disassembler > /dev/null \
            || { echo "capi_build: REFUSING: no llvm-objdump with the amdgcn target for the AMD identical audit (set MOJOLEARN_LLVM_OBJDUMP)" >&2; exit 2; } ;;
        metal)
        python3 tools/ops/air_contract.py find-disassembler > /dev/null \
            || { echo "capi_build: REFUSING: no llvm-dis for the Metal identical AIR audit (set MOJOLEARN_LLVM_DIS; brew install llvm)" >&2; exit 2; } ;;
    esac
fi
# the OWNED HOST MATH stage's rename needs LIEF (a build tool: pixi.toml [feature.pkg.pypi-dependencies]): the Python
# that has it is found (or the pkg environment installed once) BEFORE the compile, and an identical build without it is
# refused here, not after hours of compiling. The -O0 compile check (--compile-check) builds no library and needs none.
hm_py=python3
if [ "$check" = 0 ] && [ "$mode" = identical ]; then
    hm_py=$(python3 tools/ops/host_math.py require) \
        || { echo "capi_build: REFUSING: no Python with LIEF for the OWNED HOST MATH stage (pixi install --locked -e pkg; or MOJOLEARN_HOST_MATH_PYTHON; tools/ops/host_math.py)" >&2; exit 2; }
fi
# The generated sources the closure imports, written before staging (lanes lm3 / lm3b, wired by wire-gen2): one copy,
# tools/ops/write_build_sources.sh (2026-12-13: the box job's evidence keys need them too, before any build).
if [ "$generate" = 1 ]; then
    bash tools/ops/write_build_sources.sh capi_build || exit 1
fi
if [ "$split" = 1 ]; then
    [ "$check" = 0 ] || { echo "capi_build: --split builds the libraries; the -O0 check is the single library's (--compile-check)" >&2; exit 2; }
    # $split_args is word-split on purpose (bash)
    # shellcheck disable=SC2086
    # Activate the pinned compiler and its standard library once for all split workers.
    pixi run --manifest-path "$PWD/pixi.toml" python3 tools/ops/capi_split.py build --target "$target" --mode "$mode" --out-dir "$out_dir" --flags="$flags" \
        $split_args || { echo "capi_build: the split library did not build ($target $mode): $out_dir/peaks.tsv, $out_dir/logs"; exit 1; }
    # macOS: the selector's install name is @rpath/<file> from the link (as tools/ops/capi_wheel.py pack would set it)
    # and its header has room for Homebrew's rename of it to the keg's path (ROOM FOR THE INSTALL NAMES above); its
    # minimum macOS is the set's 11.0 (THE SELECTOR'S MINIMUM MACOS, below)
    sel_flags="-shared -fPIC"
    prog_flags=""
    [ "$ext" = dylib ] && sel_flags="-dynamiclib -mmacosx-version-min=11.0 -Wl,-install_name,@rpath/libmojolearn_select.dylib -Wl,-headerpad_max_install_names"
    [ "$ext" = dylib ] && prog_flags="-mmacosx-version-min=11.0"
    # the library choice and the columns file beside the front, as for the single library (below); the program form
    # ships in the core wheel and the native archive too (tools/ops/capi_wheel.py SELECT_PROGRAM), so it gets the set's
    # macOS minimum as the library does (THE SELECTOR'S MINIMUM MACOS, below)
    # shellcheck disable=SC2086
    ${CC:-cc} -O2 $sel_flags -o "$out_dir/libmojolearn_select.$ext" adapters/select/mojolearn_select.c -ldl \
        && ${CC:-cc} -O2 $prog_flags -DMOJOLEARN_SELECT_MAIN -o "$out_dir/mojolearn_select" adapters/select/mojolearn_select.c -ldl \
        && python3 tools/ops/host_math.py audit "$out_dir/libmojolearn_select.$ext" > "$out_dir/libmojolearn_select.hostmath.json" \
        && python3 tools/ops/capi_wheel.py columns "$out_dir" || { echo "capi_build: the selector (its OWNED HOST MATH audit included) or columns.json beside the split library failed"; exit 1; }
    write_unit_keys split
    echo "capi_build: PASS (split: $out_dir/libmojolearn_core*.$ext and its units, $out_dir/units.json)"
    exit 0
fi
stage_dir=$(mktemp -d)
trap 'rm -rf "$stage_dir"' EXIT
python3 - "$stage_dir" "$root" <<'PY'
import shutil
import sys
from pathlib import Path
sys.path.insert(0, "tools/ops")
import stage  # noqa: E402

# the Mojo import root (2026-12-09, the move under src/): the closure is staged import-root-relative, so the stage's
# `-I .` is the import root as before
root = Path("src").resolve()
dest = Path(sys.argv[1])
repo = root.parent  # bench/ stays at the repository root: a second import root, staged beside core/ as before
paths = stage.sources(root, sys.argv[2:], adapter_tops=set(stage.ADAPTER_TOPS) - {"capi"}, also=(repo,))
for p in paths:
    rel = stage.rel_of(p, (root, repo))
    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest / rel)
print("capi_build: staged %d files; no adapter and no Python import in the closure" % len(paths))
PY
mkdir -p "$out_dir"
echo "capi_build: $target $mode -> $out (flags: $flags; 1 unit, ${MOJOLEARN_COMPILE_JOBS:-1} compiler thread(s))"
# ONE COMPILER THREAD (-j 1) BY DEFAULT (2026-12-06). Built with all threads (mojo build's default), this library
# came out with WRONG CONSTANTS in if-chains: x_decomp `xd_schema` answered other operations' rows, core
# `linear_fit_check_spans` exchanged its counts, four naive Bayes classes and AffinityPropagation crashed; the same
# source built with -j 1 has none of it (168 smoke parts: 8 crashed and a dozen wrong-count refusals at -j all, 0
# and 0 at -j 1). Evidence and the open ask for Modular: ~/mojolearn-evidence/CAPI_LIBRARY_WRONG_CONSTANTS_2026-12-06.md.
# The macOS wheel has always been built with one compiler worker per unit. MOJOLEARN_COMPILE_JOBS overrides.
# $4 (the flags) is word-split on purpose: bash, as AGENTS.md asks (zsh would not split it)
# COMPILED MEANS EXIT 0 AND A NEW FILE (lane w1462; tools/ops/compile_outcome.py THE RULE): the library of an earlier build
# is removed before the compile, and an exit 0 that left none is a failure; the exit status is said, so a compile that was
# ended (128 and up, 97: tools/compile_slot.sh) is not read as one with errors
compiled() {  # compiled <exit status> <file> <words>
    [ "$1" = 0 ] && [ -s "$2" ] && return 0
    if [ "$1" = 0 ]; then echo "capi_build: $root did not compile $3: exit 0 and no library at $2"
    else echo "capi_build: $root did not compile $3: exit $1"; fi
    return 1
}
rc=0
if [ "$check" = 1 ]; then
    pixi run bash -c 'cd "$1" && mojo build -O0 -j "$5" --emit shared-lib $4 -I . -o "$1/compile_check.out" "$3"' \
        _ "$stage_dir" "$out" "$root" "$flags" "${MOJOLEARN_COMPILE_JOBS:-1}" || rc=$?
    compiled "$rc" "$stage_dir/compile_check.out" "at -O0 ($target $mode)" || exit 1
    echo "capi_build: compile check passed at -O0 ($target $mode); no image kept"
    exit 0
fi
rm -f "$out"
pixi run bash -c 'cd "$1" && mojo build -j "$5" --emit shared-lib $4 -I . -o "$2" "$3"' \
    _ "$stage_dir" "$out" "$root" "$flags" "${MOJOLEARN_COMPILE_JOBS:-1}" || rc=$?
compiled "$rc" "$out" "($target $mode)" || exit 1
# STAGE "PTX .rn PIN" (switch MOJOLEARN_PTX_RN_PIN, default 1 = on, as the old build had it; lane lost-mechanisms,
# 2026-12-09; the old build_sets.sh pass): the driver JIT compiles the library's PTX with fmad on and may fuse a plain
# mul feeding a plain add; tools/ops/ptx_contract.py gives every plain f32/f64 mul/add/sub its `.rn` spelling in place
# (length-preserving; ptxas never contracts it), then refuses a library that still carries a plain float op or an
# approximate instruction. Andrew, 2026-12-09: "we need to ship ptx and we need everything to be bitwise identical so
# do what is needed": this stage is part of the build (docs/NVIDIA_PTX_IDENTITY.md). With MOJOLEARN_PTX_RN_PIN=0 nothing is
# rewritten and the AUDIT alone runs: an `identical` NVIDIA library whose PTX carries a contractable op then FAILS the
# build here, never ships unprotected. `fast` libraries are never rewritten. The split build runs the same stage per
# library in tools/ops/capi_split.py.
if [ "${target#sm_}" != "$target" ]; then  # every NVIDIA target (ptx_contract.pinned)
    if [ "$mode" = identical ]; then
        if [ "${MOJOLEARN_PTX_RN_PIN:-1}" != 0 ]; then ptx_step=pin; else ptx_step=audit; fi  # on unless 0, as ptx_contract.py and capi_split.py read it
        python3 tools/ops/ptx_contract.py "$ptx_step" --defines="$flags" "$out" > "$out_dir/$name.ptx.json" \
            || { echo "capi_build: REFUSING $out: identical PTX not pinned (stage PTX .rn PIN, step $ptx_step; tools/ops/ptx_contract.py; $out_dir/$name.ptx.json)"; exit 1; }
    fi
fi
# ARCHITECTURE READ-BACK and CPU ISA BASELINE (lane lost-mechanisms; the old build_sets.sh gates, lost with bindings/):
# a GPU library must carry device code for its own target (2026-08-30: a set built on an H100 carried sm_90a only and
# failed 27 of 29 lanes on an A40 with CUDA_ERROR_NO_BINARY_FOR_GPU), and Linux x86-64 host code must stay at the
# pinned x86-64-v3 (0.3.0 shipped AVX-512 host code that died with SIGILL on a Zen 3 host)
case "$target" in sm_*|gfx*)
    # read from the DEVICE CODE's own markers (audit of lane lost-mechanisms): the PTX `.target sm_NN` line and the
    # AMD code object's triple (`amdgpu9.42-amd-amdhsa-unknown-gfx942`, or the older `amdgcn-amd-amdhsa--gfxNNN`), not any `sm_` / `gfx` word (the core's own refusal texts
    # name sm_80, sm_89 and gfx942, so a bare-word read passed a library with no device code for its target); and, as
    # the old build_sets.sh required, exactly ONE architecture, the target
    archs=$({ strings -a "$out" 2>/dev/null || tr -c '[:print:]' '\n' < "$out"; } \
        | grep -oE '(\.target[[:space:]]+sm_[0-9]+[a-z]*|amd(gcn|gpu[0-9a-f.]*)-amd-amdhsa-[a-z]*-gfx[0-9a-f]+)' \
        | grep -oE '(sm_[0-9]+[a-z]*|gfx[0-9a-f]+)$' | sort -u | tr '\n' ',' | sed 's/,$//' || true)
    [ "$archs" = "$target" ] || {
        echo "capi_build: REFUSING $out: device code for '${archs:-none}', the target is $target (one architecture per library)"; exit 1; } ;;
esac
# STAGE "NATIVE CUBIN" (audit of lane lost-mechanisms, item P1; the old build_sets.sh:865-911 pass of every native
# CUDA set, MOJOLEARN_CUDA_CODE_FORMAT=native its default): the `.rn` PTX above is still compiled by the USER's driver
# (the Mojo runtime hands the embedded bytes to cuModuleLoadDataEx); tools/ops/cubin_contract.py compiles every module
# HERE with the pinned ptxas 12.5.82 (--fmad=false), writes a compressed fatbin over the PTX in place (or into freed
# padding with its lea references repointed, each cross-checked by objdump), and audits that the driver has nothing
# left to JIT. Only the `identical` library of a target whose device code is `cubin` in the one list
# (tools/ops/release_targets.py: sm_89; the PTX targets ship their pinned PTX, as tools/ops/cubin_contract.py `pinned`
# decides for the split build); AFTER the read-back above, which reads the PTX's target.
if [ "${device_code:-}" = cubin ] && [ "$mode" = identical ]; then
    cuda_tools=$(python3 tools/ops/cubin_contract.py tools) \
        || { echo "capi_build: REFUSING $out: the pinned CUDA tools (ptxas + fatbinary 12.5.82) are not available (tools/ops/cubin_contract.py tools)"; exit 1; }
    python3 tools/ops/cubin_contract.py patch --arch "$target" --ptxas "$cuda_tools/bin/ptxas" \
        --fatbinary "$cuda_tools/bin/fatbinary" --diagnostics-dir "$out_dir/cubin-failures" "$out" > "$out_dir/$name.cubin.jsonl" \
        || { echo "capi_build: REFUSING $out: an identical module could not be given its fatbin (\"unplaced\" in $out_dir/$name.cubin.jsonl)"; exit 1; }
    python3 tools/ops/cubin_contract.py audit --arch "$target" "$out" > "$out_dir/$name.cubin_audit.jsonl" \
        || { echo "capi_build: REFUSING $out: identical CUDA code the driver would still JIT ($out_dir/$name.cubin_audit.jsonl)"; exit 1; }
fi
# THE HOST ISA BASELINE needs objdump: a skipped check on the column recorded first is refused, not warned (audit of
# lane lost-mechanisms; the box bootstrap installs binutils). The -O0 compile check exited above and runs none of this.
if [ "$plat" = linux ] && [ "$(uname -m)" = x86_64 ]; then
    command -v objdump > /dev/null 2>&1 \
        || { echo "capi_build: REFUSING $out: no objdump on this box for the x86-64-v3 CPU baseline (install binutils)"; exit 1; }
    python3 tools/ops/isa_baseline_linux.py "$out" --json "$out_dir/$name.isa.json" > "$out_dir/$name.isa.txt" 2>&1 \
        || { echo "capi_build: REFUSING $out: above the x86-64-v3 CPU baseline ($out_dir/$name.isa.txt)"; grep -m 6 -E '^  FAIL|first' "$out_dir/$name.isa.txt"; exit 1; }
fi
if [ "$target" = metal ]; then
    # the Metal library embeds its AIR (the old check_gpu_embedded.py), and an identical one carries fast math off and
    # no approximate intrinsic (tools/ops/air_contract.py, the old Apple half of the kernel audits; lane lost-mechanisms)
    python3 tools/ops/air_contract.py embedded "$out" \
        || { echo "capi_build: REFUSING $out: no Metal kernel in it"; exit 1; }
    # every kernel compiled for the one minimum macOS the package states (tools/ops/macos_floor.py METAL_MINIMUM_MACOS)
    python3 tools/ops/macos_floor.py --check-target "$out" \
        || { echo "capi_build: REFUSING $out: Metal kernels for another macOS than the stated minimum"; exit 1; }
    if [ "$mode" = identical ]; then
        python3 tools/ops/air_contract.py audit --defines="$flags" "$out" > "$out_dir/$name.air.json" \
            || { echo "capi_build: REFUSING $out: identical AIR not clean (tools/ops/air_contract.py; $out_dir/$name.air.json)"; exit 1; }
    fi
fi
if [ "$plat" = darwin ]; then
    # the Apple silicon baseline (M1): no bf16 / i8mm / SME instruction (tools/ops/isa_baseline_macos.py, otool)
    python3 tools/ops/isa_baseline_macos.py "$out" > "$out_dir/$name.isa.txt" 2>&1 \
        || { echo "capi_build: REFUSING $out: above the Apple M1 baseline ($out_dir/$name.isa.txt)"; grep -m 6 -E '^FAIL|^BROKEN|SELFTEST' "$out_dir/$name.isa.txt"; exit 1; }
fi
# IDENTICAL AMD MACHINE CODE, NO APPROXIMATE INSTRUCTION (the old build_sets.sh hip_contract.py audit): every code
# object disassembled, one worker per object on every core
case "$target" in gfx*)
    if [ "$mode" = identical ]; then
        python3 tools/ops/hip_contract.py audit --mcpu "$target" --defines="$flags" "$out" > "$out_dir/$name.hip.json" \
            || { echo "capi_build: REFUSING $out: identical AMD kernels carry an approximate instruction (tools/ops/hip_contract.py; $out_dir/$name.hip.json)"; exit 1; }
    fi ;;
esac
# STAGE "OWNED HOST MATH" (switch MOJOLEARN_HOST_MATH_OWNED, default 1 = on, as the old build ran it; lane host-math,
# 2026-12-09; the old bindings/portable_math/stage.py): the CPU column's bits must not depend on the user's libm, so
# libMojolearnMath (tools/ops/portable_math/portable_math.c) is built beside the library and every libm import of an
# identical library is renamed to its owned entry point (tools/ops/host_math.py pin; a direct call, no wrapper), then
# audited: an identical library that still imports a C99 math function, or depends on libm, FAILS here, with every
# (library, symbol) pair named. It rewrites compiler output, which AGENTS.md "Wait for Mojo and Modular" otherwise
# forbids: an authorized exception like the PTX .rn pin (docs/build/HOST_MATH.md). With MOJOLEARN_HOST_MATH_OWNED=0
# nothing is built or renamed and the AUDIT alone runs. LAST of the gates: LIEF may move the dynamic tables, so every
# byte-level pass above has run on the compiler's layout. `fast` libraries are neither renamed nor refused (the old
# rule); tools/ops/capi_wheel.py pack renames the bundled Mojo runtime libraries the same way.
if [ "$mode" = identical ]; then
    if [ "${MOJOLEARN_HOST_MATH_OWNED:-1}" != 0 ]; then
        "$hm_py" tools/ops/host_math.py helper "$out_dir" > "$out_dir/$name.libMojolearnMath.json" \
            || { echo "capi_build: REFUSING $out: libMojolearnMath did not build (tools/ops/host_math.py helper; a C compiler: \$CC or cc)"; exit 1; }
    fi
    "$hm_py" tools/ops/host_math.py pin "$out" > "$out_dir/$name.hostmath.json" \
        || { echo "capi_build: REFUSING $out: identical host code imports the platform's math (stage OWNED HOST MATH; tools/ops/host_math.py; $out_dir/$name.hostmath.json and the (library: symbol) pairs above)"; exit 1; }
fi
if [ "$ext" = dylib ]; then
    syms=$(nm -gU "$out" | awk '{print $NF}' | sed 's/^_//' | grep '^mojolearn_' | sort -u)
    libs=$(otool -L "$out")
else
    syms=$(nm -D --defined-only "$out" | awk '{print $NF}' | grep '^mojolearn_' | sort -u)
    libs=$(ldd "$out" 2> /dev/null || true)
fi
echo "capi_build: $out exports:"
printf '  %s\n' $syms
echo "capi_build: linked libraries:"
printf '%s\n' "$libs"
status=0
for f in $(sed -n 's/^int64_t[ \t]*\(mojolearn_[a-z_]*\)[ \t]*(.*/\1/p' src/capi/mojolearn_core.h); do
    # a here-string, not `printf | grep -q`: under pipefail grep -q's early exit can SIGPIPE printf and read as "not
    # found" (the single library of 17b5d89640 built for 114 minutes and was failed here with the symbol exported)
    grep -qx -- "$f" <<< "$syms" || { echo "capi_build: $f (capi/mojolearn_core.h) is not exported"; status=1; }
done
if grep -qi python <<< "$libs"; then
    echo "capi_build: $out links Python:"; printf '%s\n' "$libs" | grep -i python; status=1
fi
if [ $status = 0 ]; then
    # THE LIBRARY CHOICE beside the core libraries (adapters/select/mojolearn_select.c, a few hundred lines of C, built
    # in a second: serial by nature, no cores rented for it), and the columns file it reads, rewritten from every core
    # library build/capi now holds (tools/ops/capi_wheel.py columns); a checkout's adapters then choose as an
    # installed package does
    # macOS: the selector's install name is @rpath/<file> from the link (as tools/ops/capi_wheel.py pack would set it)
    # and its header has room for Homebrew's rename of it to the keg's path (ROOM FOR THE INSTALL NAMES above).
    # THE SELECTOR'S MINIMUM MACOS (2026-12-15): 11.0, the one every other library of the set is linked with (the
    # -platform_version flags above, tools/ops/host_math.py). Without it cc took the build machine's own macOS
    # (MACOSX_DEPLOYMENT_TARGET is unset above): the laptop's Apple build of 2026-12-14 shipped libmojolearn_select.dylib
    # with minos 26.0, the only library of the CPU set above 11.0 (its macos_floor.json), so the CPU library could not
    # load on an older macOS.
    sel_flags="-shared -fPIC"
    [ "$ext" = dylib ] && sel_flags="-dynamiclib -mmacosx-version-min=11.0 -Wl,-install_name,@rpath/libmojolearn_select.dylib -Wl,-headerpad_max_install_names"
    # shellcheck disable=SC2086
    ${CC:-cc} -O2 $sel_flags -o "build/capi/libmojolearn_select.$ext" adapters/select/mojolearn_select.c -ldl \
        || { echo "capi_build: adapters/select/mojolearn_select.c did not build"; status=1; }
    # the selector ships beside every column: the OWNED HOST MATH audit (no C99 math import; pure Python, no LIEF)
    python3 tools/ops/host_math.py audit "build/capi/libmojolearn_select.$ext" > "build/capi/libmojolearn_select.hostmath.json" \
        || { echo "capi_build: build/capi/libmojolearn_select.$ext imports the platform's math (tools/ops/host_math.py)"; status=1; }
    # and the program form, run by the adapters that link the core when they are built (Rust build.rs, Go's
    # environment script, C++'s CMake): `mojolearn_select <libdir>` prints the library to link. It ships in the core
    # wheel and the native archive beside the library (tools/ops/capi_wheel.py SELECT_PROGRAM), so on macOS it takes the
    # set's minimum macOS too (the wheel's tag is the highest minimum of what it ships, tools/ops/macos_floor.py)
    prog_flags=""
    [ "$ext" = dylib ] && prog_flags="-mmacosx-version-min=11.0"
    # shellcheck disable=SC2086
    ${CC:-cc} -O2 $prog_flags -DMOJOLEARN_SELECT_MAIN -o build/capi/mojolearn_select adapters/select/mojolearn_select.c -ldl \
        || { echo "capi_build: the mojolearn_select program did not build"; status=1; }
    # the columns file needs tomllib only for pack; `columns` reads nothing but the directory
    python3 tools/ops/capi_wheel.py columns build/capi || { echo "capi_build: build/capi/columns.json not written"; status=1; }
fi
[ $status = 0 ] && write_unit_keys single
[ $status = 0 ] && echo "capi_build: PASS ($out)"
exit $status
