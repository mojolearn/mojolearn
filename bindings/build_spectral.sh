#!/bin/sh
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/build_defines.sh"  # MOJOLEARN_BUILD_DEFINES -> $MOJOLEARN_BUILD_DEFINE_FLAGS (compile line)
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/compile_jobs.sh"  # MOJOLEARN_COMPILE_JOBS or 1 -> $MOJOLEARN_COMPILE_JOBS_RESOLVED (compile line -j; one thread per unit)
# Build the SpectralClustering / SpectralEmbedding CPython extension into
# bindings/mojolearn/_mojolearn_spectral.so. Run from anywhere; requires pixi.
#
# lane binding-split-3 (2026-11-28): the spectral half of `build_metrics.sh`'s
# extension, as its own binding (release family cluster). This script is that
# one's with the binding name and the smoke rows changed: the same flags
# (`--target-accelerator metal:1`, the CPU baselines, the tier define), the
# same AIR blob floor and minos check. The numbered notes (1) and (2) and the
# reasons for every flag are written out in `build_metrics.sh`; read them
# there before changing anything here.
#
#   spectral/  SpectralClustering, both cuVS overloads, and SpectralEmbedding.
#              HAS RUN ON ONE APPLE M4 AND NOWHERE ELSE
#              (IDENTICAL_SPECTRAL_CONTRACT.md section 10: "no cross-vendor
#              result of any kind").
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

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/mojolearn-spectral.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT INT TERM
out="$tmpdir/_mojolearn_spectral.so"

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
# `metrics.estimator` and `spectral.estimator` resolve. `-I bindings` is this
# directory, so a capability module placed beside the entry point resolves as
# a top-level import.
# shellcheck disable=SC2086
# compiles the entry build/entry/entry__mojolearn_spectral.mojo (tools/merged_bindings.py entry writes it at build time, below), which imports the module body bindings/_mojolearn_spectral.mojo
python3 tools/merged_bindings.py entry --name "_mojolearn_spectral" >/dev/null
pixi run mojo build -j "$MOJOLEARN_COMPILE_JOBS_RESOLVED" --emit shared-lib ${MOJOLEARN_MOJO_BUILD_FLAGS:-} ${MOJOLEARN_BUILD_DEFINE_FLAGS:-} \
    $TARGET_FLAGS $COLUMN_DEFINE $MODE_DEFINE \
    $LINK_FLAGS \
    -I . -I bindings \
    build/entry/entry__mojolearn_spectral.mojo \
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
    # 10 IS THE SIBLING'S NUMBER, NOT A MEASURED ONE FOR THIS MODULE, and it is
    # set that way on purpose. This module was written without ever being built
    # (the author of these files does not run builds), so any per-lane threshold
    # invented here would be a guess that can FALSE-FAIL a good artifact, which is
    # worse than a weak filter. bindings/build_estimators.sh proved 10 safe for a
    # module with a comparable set of kernel families, and this one carries
    # strictly more of them (metrics groups A-D, spectral's Laplacian/SpMV/Lanczos,
    # plus the imported cluster k-means, core row-norm, gemm and neighbors kernels
    # both lanes call).
    #
    # THE FOLLOW-UP THE OPERATOR OWNS: this script prints the real count and the
    # per-prefix breakdown below. Read them once on a cold cache and raise this
    # floor to a measured number, and add per-prefix floors in the shape of
    # bindings/build.sh's `for _pair in cluster:15 neighbors:3 core:1` loop. Note
    # WHY that has to be measured rather than guessed: build.sh records a
    # known-broken artifact that kept exactly 1 of 85 `gbdt_` blobs and PASSED a
    # presence-of-one check, so a per-prefix floor of 1 would be theatre.
    AIR_FLOOR=10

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
    # THE REAL GATE: import and LAUNCH from BOTH LANES IN THIS EXTENSION.
    # ============================================================================
    # Every broken build in this bug's history imported fine. These calls are
    # THROUGH THE PYTHON WRAPPERS, not the raw bindings, because the extension's
    # entry points take bare addresses plus a packed `params` list and a
    # hand-rolled call here would encode that ABI a second time and drift from it.
    #
    # `_metrics_impl` and `_spectral_impl` are imported as submodules rather than
    # through the package's export list, exactly as build_estimators.sh does, so
    # this gate does not depend on `mojolearn/__init__.py` having been wired yet.
    # WHEN THE OPERATOR WIRES `mojolearn.metrics` AND `mojolearn.cluster.
    # SpectralClustering`, SWITCH THESE IMPORTS TO THE PUBLIC NAMES.
    #
    # Kept small -- 96 rows -- because this runs on every build and the GPU is
    # shared. The spectral fit is the expensive one (a thick-restart Lanczos with
    # max_iterations = 10n).
fi

if [ -n "${MOJOLEARN_SKIP_BUILD_GATE:-}" ] || [ "$(uname)" != "Darwin" ]; then
    mv "$out" "$OUTDIR/_mojolearn_spectral.so"
    echo "built $OUTDIR/_mojolearn_spectral.so (kernel-launch smoke skipped; binary checks ran)"
    exit 0
fi

MOJOLEARN_SMOKE_SO="$out" "${MOJOLEARN_PYTHON:-python3}" - <<'PY'
import os, shutil, sys, tempfile
tmp = tempfile.mkdtemp()
pkg = os.path.join(tmp, "mojolearn")
shutil.copytree("bindings/mojolearn", pkg,
                ignore=shutil.ignore_patterns("__pycache__"))
shutil.copyfile(os.environ["MOJOLEARN_SMOKE_SO"],
                os.path.join(pkg, "_mojolearn_spectral.so"))
sys.path.insert(0, tmp)
import numpy as np

from mojolearn import _spectral_impl as S

rng = np.random.default_rng(0)
n = 96
X = rng.random((n, 3), dtype=np.float32)

# The spectral row of build_metrics.sh's smoke, as it stood (lane binding-split-3).
# spectral: the kNN graph, the Laplacian, the Lanczos and the k-means, on the
# dataset path. A FAILURE HERE IS A REAL FINDING, not flakiness -- a restart
# breakdown or a disconnected graph is refused BY NAME by the Mojo code, so
# a raise names what went wrong.
sc = S.SpectralClustering(n_clusters=3, n_neighbors=10, random_state=0).fit(X)
assert sc.labels_.shape == (n,), sc.labels_.shape
print("  smoke: spectral clustering launched (%d columns of embedding)"
      % sc.embedding_.shape[1])
shutil.rmtree(tmp, ignore_errors=True)
PY

mv "$out" "$OUTDIR/_mojolearn_spectral.so"
echo "built $OUTDIR/_mojolearn_spectral.so ($count AIR blobs, minos $MACOS_FLOOR)"

