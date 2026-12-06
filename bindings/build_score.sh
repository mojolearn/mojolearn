#!/bin/sh
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/build_defines.sh"  # MOJOLEARN_BUILD_DEFINES -> $MOJOLEARN_BUILD_DEFINE_FLAGS (compile line)
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/compile_jobs.sh"  # MOJOLEARN_COMPILE_JOBS or 1 -> $MOJOLEARN_COMPILE_JOBS_RESOLVED (compile line -j; one thread per unit)
# Build the estimators' score CPython extension (the R^2 and accuracy entries
# and the native R^2 table) into bindings/mojolearn/_mojolearn_score.so. Run from
# anywhere; requires pixi.
#
# lane metrics-split-1 (2026-11-28): the score part of `build_metrics.sh`'s
# extension, as its own binding (release family shared). This script is
# `build_spectral.sh` (itself that one's) with the binding name and the smoke
# rows changed: the same flags (`--target-accelerator metal:1`, the CPU
# baselines, the tier define), the same minos check, a lower AIR blob floor
# (below). The numbered notes (1) and (2) and the reasons for every flag are
# written out in `build_metrics.sh`; read them there before changing anything
# here.
#
#   metrics/   accuracy (and weighted), r2 (and weighted) and the regression
#              errors of the R^2 table: the metrics binding's kernels, compiled
#              from the same sources (metrics/score_estimator.mojo,
#              metrics/r2_entry_device.mojo).
#
# A green build of this script says the kernels COMPILED AND LAUNCHED on this
# machine. It says nothing about the lane's cross-vendor status.
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$here"

mkdir -p bindings/mojolearn

# Keep the linker floor aligned with bindings/build.sh. The wheel platform
# separately includes every shipped native/Metal deployment minimum and the
# supported Mojo runtime floor; bindings/macos/compatibility.py checks it.
MACOS_FLOOR="11.0"

# NOT EXPORTED, DELIBERATELY -- see (1) above. Unset it if the caller had it
# set, because inheriting it from an outer shell reproduces the bug silently.
unset MACOSX_DEPLOYMENT_TARGET

if [ "$(uname)" = "Darwin" ]; then
    MACOS_SDK=$(xcrun --sdk macosx --show-sdk-version)
else
    MACOS_SDK=""  # linux arm (E1): no Mach-O, no Metal SDK
fi
LINK_FLAGS="-Xlinker -platform_version -Xlinker macos -Xlinker $MACOS_FLOOR -Xlinker $MACOS_SDK"
[ "$(uname)" = "Darwin" ] || LINK_FLAGS=""

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/mojolearn-score.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT INT TERM
out="$tmpdir/_mojolearn_score.so"

# `--target-cpu apple-m1` is the oldest Apple silicon: `mojo build` otherwise
# defaults to whatever chip ran the compiler, and a host-built wheel SIGILLs
# on older Macs at the instruction, inside the extension, with no diagnostic a
# user can act on. arm64 Mach-O `cpusubtype` stays ARM64_ALL whatever -mcpu
# was, so such a wheel LOOKS portable to any header-reading check.
#
# `--target-accelerator metal:1` is kept from build_estimators.sh's
# invocation, which is the script this one is modelled on. NOTE THE
# DISAGREEMENT WITH bindings/build.sh, which measured that passing
# --target-accelerator AT ALL gives 0 blobs and therefore passes none; two
# sibling scripts have disagreed about this flag since 2026-08-22 and both
# currently produce working artifacts. If the blob count printed at the end
# of this script is 0, DROP THIS FLAG FIRST.
# THE LINUX x86-64 CPU BASELINE. Without it `mojo build` targets WHATEVER
# CHIP THE BUILD BOX HAS, and on 2026-08-30 that shipped a 0.3.0 wheel whose
# HOST code used AVX-512. It died with SIGILL on an L40 whose host was an AMD
# EPYC 7773X, a Zen 3 part with no AVX-512, inside `cluster::estimator::
# kmeans_fit`, on
#
#     vandps 0x6d7ee(%rip){1to4},%xmm2,%xmm2
#
# where `{1to4}` is an EVEX embedded broadcast. There is no `cpuid` dispatch
# anywhere in these binaries, so it is unconditional. That breaks every AMD
# Zen 1, 2 and 3 host, most Intel consumer parts and every Xeon before
# Skylake-SP, which together are a large share of GPU servers. The GPU was
# never involved; the selector had correctly chosen sm_80 for that sm_89
# device.
#
# macOS has pinned `--target-cpu apple-m1` since 0.1.0 AND gates the result
# with `bindings/isa_baseline.py`. Linux had NEITHER. That is the whole bug.
#
# x86-64-v3 is AVX2, FMA, BMI2 and SSE4.2, so Haswell 2013 and Zen 1 2017
# onward, and it EXCLUDES AVX-512. Anything modern enough to hold a supported
# GPU clears it.
#
# aarch64 Linux keeps the empty flags it always had, because an x86 CPU name
# is meaningless there and its host CPU is not the variable that broke.
TARGET_FLAGS="--target-cpu apple-m1 --target-accelerator metal:1"
if [ "$(uname)" != "Darwin" ]; then
    case "$(uname -m)" in
        x86_64) TARGET_FLAGS="--target-cpu ${MOJOLEARN_LINUX_CPU:-x86-64-v3} --target-features ${MOJOLEARN_LINUX_CPU_FEATURES:-+avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,+popcnt,+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave}" ;;
        *)      TARGET_FLAGS="" ;;   # linux arm: host cpu + its GPU
    esac
fi
# MOJOLEARN_GPU_ARCHS: ONE GPU architecture a LINUX set is compiled for
# (sm_80, gfx942, ...). Until 2026-08-30 ONLY bindings/build.sh read this
# variable, so a leg that set it built ONE binding for the asked-for
# architecture and every other binding for the build box's own device (the
# A40 leg's 27-sm_86 read-back, bench/results/wheels/LEGS_2026-08-30.md).
# The compiler takes EXACTLY ONE name (a comma list is rejected);
# bindings/linux/build_sets.sh reads the architecture back out of every
# binary and refuses a set that disagrees with what was asked.
if [ -n "${MOJOLEARN_GPU_ARCHS:-}" ] && [ "$(uname)" != "Darwin" ]; then
    case "$MOJOLEARN_GPU_ARCHS" in *,*)
        echo "MOJOLEARN_GPU_ARCHS='$MOJOLEARN_GPU_ARCHS': the compiler takes EXACTLY ONE architecture (measured 2026-08-30); run one build per architecture" >&2
        exit 2 ;;
    esac
    TARGET_FLAGS="$TARGET_FLAGS --target-accelerator $MOJOLEARN_GPU_ARCHS"
    echo "!! MOJOLEARN_GPU_ARCHS=$MOJOLEARN_GPU_ARCHS (--target-accelerator); read the architecture back out of the built .so"
fi
# Explicit kernel-matrix column: MOJOLEARN_TARGET_COLUMN=apple|nvidia|amd|amd_rdna
COLUMN_DEFINE=""
# THE NUMERIC MODE IS A BUILD DEFINE, NOT A SOURCE FLIP (2026-08-23).
# MOJOLEARN_NUMERIC_MODE=identical compiles with -D MOJOLEARN_NUMERIC_IDENTICAL=1
# (checks/numerics.mojo reads it through is_defined, the same shape as the
# column define) and lands the binary under bindings/mojolearn/identical/, where
# bindings/mojolearn/_metrics_impl.py picks it up when the env var
# MOJOLEARN_NUMERIC_MODE=identical is set at import. Default is identical and the
# default location. The build-time smoke gates import the FAST package, so
# they are skipped for an identical build.
# TWO TIERS (2026-09-25, reversing DEVIATION 2490 for classical ML): this
# binding builds IDENTICAL (the default, bitwise across vendors) or FAST
# (per-vendor speed, same quality, no bit promise).
MODE_DEFINE=""
OUTDIR="bindings/mojolearn"
if [ "${MOJOLEARN_NUMERIC_MODE:-identical}" = "identical" ]; then
    MODE_DEFINE="-D MOJOLEARN_NUMERIC_IDENTICAL=1"
    OUTDIR="bindings/mojolearn/identical"
    mkdir -p "$OUTDIR"
    export MOJOLEARN_SKIP_BUILD_GATE=1
elif [ "${MOJOLEARN_NUMERIC_MODE:-identical}" != "fast" ]; then
    echo "MOJOLEARN_NUMERIC_MODE must be fast or identical, got '$MOJOLEARN_NUMERIC_MODE'" >&2
    exit 2
fi
if [ -n "${MOJOLEARN_TARGET_COLUMN:-}" ]; then
    COLUMN_DEFINE="-D MOJOLEARN_COLUMN_$(printf %s "$MOJOLEARN_TARGET_COLUMN" | tr '[:lower:]' '[:upper:]')"
fi

# Two include paths, both required. `-I .` is the mojolearn package root, so
# `metrics.estimator` and `metrics.r2_entry_device` resolve. `-I bindings` is this
# directory, so a capability module placed beside the entry point resolves as
# a top-level import.
# shellcheck disable=SC2086
# compiles the entry build/entry/entry__mojolearn_score.mojo (tools/merged_bindings.py entry writes it at build time, below), which imports the module body bindings/_mojolearn_score.mojo
python3 tools/merged_bindings.py entry --name "_mojolearn_score" >/dev/null
pixi run mojo build -j "$MOJOLEARN_COMPILE_JOBS_RESOLVED" --emit shared-lib ${MOJOLEARN_MOJO_BUILD_FLAGS:-} ${MOJOLEARN_BUILD_DEFINE_FLAGS:-} \
    $TARGET_FLAGS $COLUMN_DEFINE $MODE_DEFINE \
    $LINK_FLAGS \
    -I . -I bindings \
    build/entry/entry__mojolearn_score.mojo \
    -o "$out"

# `_gpu_shared_mem` is a prefix the compiler puts on the blob symbol; it is
# not part of the Metal function name.
air_blobs() {
    strings -a "$1" \
        | grep -oE '[0-9A-Za-z_]+_[0-9a-f]{16}(air|llvm[.]|[0-9]+[.][0-9]+air64)' \
        | sed -E -e 's/(air|llvm[.]|[0-9]+[.][0-9]+air64)$//' \
        | sed -e 's/^_gpu_shared_mem//' -e 's/^0//' \
        | sort -u
}

# The gates below import the WHOLE python package, so during a from-scratch
# multi-binding build (a fresh linux box, E1) they fail on the siblings'
# not-yet-built .so files; and the AIR/otool checks are Mach-O-only. The
# caller that sets this owns end-to-end verification.
# THE BINARY CHECKS RUN EVEN WHEN THE SMOKE CANNOT (2026-09-19).
#
# This script used to `export MOJOLEARN_SKIP_BUILD_GATE=1` for itself on the
# identical tier, and the skip below then turned off ALL
# THREE checks. So the gate that exists because a ZERO-KERNEL ARTIFACT
# shipped for hours ran only on `fast` builds -- never on the identical ones
# whose cross-vendor claim is the entire product.
#
# Only the kernel-launch smoke needs the rest of the package (it imports
# mojolearn, which during a multi-binding build reaches siblings that are not
# built yet). The AIR blob floor is `strings` on the artifact and the minos
# check is `otool`; neither imports anything, both cost milliseconds, and
# both catch exactly the failure that shipped. They run here unconditionally
# on Darwin, and only the smoke is skipped.
if [ "$(uname)" = "Darwin" ]; then

    # ============================================================================
    # A FLOOR, NOT A PROOF, AND A DELIBERATELY UNAMBITIOUS ONE.
    # ============================================================================
    # The failure this guards against is an artifact with ZERO kernels; the
    # failure run_smoke guards against is an artifact that imports and dies at the
    # first launch.
    #
    # 4, NOT THE SIBLING'S 10 (lane metrics-split-1): this module carries four of
    # the metrics binding's kernel families only (accuracy, weighted accuracy, r2
    # and weighted r2, plus the regression errors of the R^2 table), so the
    # sibling's floor could FALSE-FAIL a good artifact. NOT A MEASURED NUMBER:
    # this module was written without ever being built.
    #
    # THE FOLLOW-UP THE OPERATOR OWNS: this script prints the real count and the
    # per-prefix breakdown below. Read them once on a cold cache and raise this
    # floor to a measured number, and add per-prefix floors in the shape of
    # bindings/build.sh's `for _pair in cluster:15 neighbors:3 core:1` loop. Note
    # WHY that has to be measured rather than guessed: build.sh records a
    # known-broken artifact that kept exactly 1 of 85 `gbdt_` blobs and PASSED a
    # presence-of-one check, so a per-prefix floor of 1 would be theatre.
    AIR_FLOOR=4

    count=$(air_blobs "$out" | wc -l | tr -d ' ')
    if [ "$count" -lt "$AIR_FLOOR" ]; then
        printf 'FAILED: %s AIR blobs, want at least %s.\n' "$count" "$AIR_FLOOR" >&2
        printf 'If this is 0, check MACOSX_DEPLOYMENT_TARGET in the environment,\n' >&2
        printf 'then drop --target-accelerator from TARGET_FLAGS (bindings/build.sh\n' >&2
        printf 'measured that flag at 0 blobs), and then look in\n' >&2
        printf '$MODULAR_HOME/cache/.mojo_cache for empty 134-byte metallibs --\n' >&2
        printf 'one poisoned build serves them to every later one. Find them with\n' >&2
        printf '  find "$MODULAR_HOME/cache/.mojo_cache" -type f -size -200c \\\n' >&2
        printf '    -exec sh -c '"'"'head -c4 "$1" | grep -q MTLB && echo "$1"'"'"' _ {} \\;\n' >&2
        exit 1
    fi

    echo "  AIR blobs by prefix (READ THIS ONCE AND RAISE AIR_FLOOR TO A MEASURED NUMBER):"
    air_blobs "$out" | sed -e 's/_[0-9a-f]\{16\}air$//' -e 's/_.*$//' \
        | sort | uniq -c | sed 's/^/    /'

    # THE MACH-O FLOOR IS READ BACK, NOT ASSUMED. The linker flag is the only
    # thing setting it, and a silently dropped `-Xlinker` would publish a wheel
    # whose tag and binary disagree.
    got=$(otool -l "$out" | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}')
    if [ "$got" != "$MACOS_FLOOR" ]; then
        printf 'FAILED: minos is %s, want %s.\n' "$got" "$MACOS_FLOOR" >&2
        exit 1
    fi

    # ============================================================================
    # THE REAL GATE: import and LAUNCH from EACH KERNEL GROUP IN THIS EXTENSION.
    # ============================================================================
    # Every broken build in this bug's history imported fine. This module has no
    # Python wrapper of its own (an estimator's score reaches it through the
    # compiled doors), so the smoke loads the artifact alone and calls its four
    # entries with the contract written in bindings/score_entries_pack.mojo:
    # two (or three) buffer addresses and `params = [n]`. Kept small -- 96 rows.
fi

if [ -n "${MOJOLEARN_SKIP_BUILD_GATE:-}" ] || [ "$(uname)" != "Darwin" ]; then
    mv "$out" "$OUTDIR/_mojolearn_score.so"
    echo "built $OUTDIR/_mojolearn_score.so (kernel-launch smoke skipped; binary checks ran)"
    exit 0
fi

MOJOLEARN_SMOKE_SO="$out" "${MOJOLEARN_PYTHON:-python3}" - <<'PY'
import importlib.util, os
import numpy as np

spec = importlib.util.spec_from_file_location("_mojolearn_score", os.environ["MOJOLEARN_SMOKE_SO"])
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

rng = np.random.default_rng(0)
n = 96
y = rng.random(n, dtype=np.float32)
w = np.ones(n, dtype=np.float32)
lt = (np.arange(n) * 7919 % 4).astype(np.int32)

# ONE LAUNCH FROM EACH KERNEL GROUP IN THIS EXTENSION. Against a zero-kernel
# artifact every one of these raises "Failed to create Metal function".
assert S.accuracy_score(lt.ctypes.data, lt.ctypes.data, [n]) == 1.0
assert S.accuracy_score_weighted(lt.ctypes.data, lt.ctypes.data, w.ctypes.data, [n]) == 1.0
assert S.r2_score(y.ctypes.data, y.ctypes.data, [n]) == 1.0
assert S.r2_score_weighted(y.ctypes.data, y.ctypes.data, w.ctypes.data, [n]) == 1.0
assert int(S.score_numeric_mode()) in (0, 1)
print("  smoke: score entries launched (accuracy, weighted accuracy, r2, weighted r2)")
PY

mv "$out" "$OUTDIR/_mojolearn_score.so"
echo "built $OUTDIR/_mojolearn_score.so ($count AIR blobs, minos $MACOS_FLOOR)"
