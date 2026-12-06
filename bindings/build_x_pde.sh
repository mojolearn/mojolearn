#!/bin/sh
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/build_defines.sh"  # MOJOLEARN_BUILD_DEFINES -> $MOJOLEARN_BUILD_DEFINE_FLAGS (compile line)
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/compile_jobs.sh"  # MOJOLEARN_COMPILE_JOBS or 1 -> $MOJOLEARN_COMPILE_JOBS_RESOLVED (compile line -j; one thread per unit)
# The PDE family's GPU binding: mojolearn.pde (pde/, lane nf-pde, 2026-12-01). Lands as bindings/build_x_pde.sh
# (pde/REGISTRATION.md). Its gate below runs one heat step on this machine.
set -eu
MACOS_FLOOR="11.0"
cd "$(dirname "$0")/.."
if [ "${MOJOLEARN_BUILD_LOCK_HELD:-}" != 1 ]; then
    exec tools/with_build_lock.sh sh bindings/build_x_pde.sh "$@"
fi
# Match existing bindings: environment deployment target disables Metal AOT.
unset MACOSX_DEPLOYMENT_TARGET
# TWO TIERS (2026-09-25, reversing DEVIATION 2490 for classical ML): this
# binding builds IDENTICAL (the default, bitwise across vendors) or FAST
# (per-vendor speed, same quality, no bit promise).
mode=${MOJOLEARN_NUMERIC_MODE:-identical}
mode_flags=""
outdir=bindings/mojolearn
case "$mode" in
    fast) expected=0 ;;
    identical) expected=1; mode_flags="-D MOJOLEARN_NUMERIC_IDENTICAL=1"; outdir=$outdir/identical ;;
    *) echo "invalid numeric mode: $mode" >&2; exit 2 ;;
esac
link_flags=""
target_flags=""
if [ "$(uname)" = Darwin ]; then
    sdk=$(xcrun --sdk macosx --show-sdk-version)
    link_flags="-Xlinker -platform_version -Xlinker macos -Xlinker $MACOS_FLOOR -Xlinker $sdk"
    target_flags="--target-cpu apple-m1 --target-accelerator metal:1"
else
    case "$(uname -m)" in
        x86_64) target_flags="--target-cpu ${MOJOLEARN_LINUX_CPU:-x86-64-v3} --target-features ${MOJOLEARN_LINUX_CPU_FEATURES:-+avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,+popcnt,+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave}" ;;
    esac
    if [ -n "${MOJOLEARN_GPU_ARCHS:-}" ]; then
        case "$MOJOLEARN_GPU_ARCHS" in *,*) echo "one GPU architecture required" >&2; exit 2 ;; esac
        target_flags="$target_flags --target-accelerator $MOJOLEARN_GPU_ARCHS"
    fi
fi
column_flags=""
if [ -n "${MOJOLEARN_TARGET_COLUMN:-}" ]; then
    column_flags="-D MOJOLEARN_COLUMN_$(printf %s "$MOJOLEARN_TARGET_COLUMN" | tr '[:lower:]' '[:upper:]')"
fi
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/mojolearn-x-pde.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT INT TERM
out=$tmpdir/_mojolearn_x_pde.so
# Intentionally split compiler option lists, consistent with existing builders.
# compiles the entry build/entry/entry__mojolearn_x_pde.mojo (tools/merged_bindings.py entry writes it at build time, below), which imports the module body bindings/_mojolearn_x_pde.mojo
python3 tools/merged_bindings.py entry --name "_mojolearn_x_pde" >/dev/null
pixi run mojo build -j "$MOJOLEARN_COMPILE_JOBS_RESOLVED" --emit shared-lib ${MOJOLEARN_MOJO_BUILD_FLAGS:-} ${MOJOLEARN_BUILD_DEFINE_FLAGS:-} \
    $target_flags $link_flags $mode_flags $column_flags -I . -I bindings \
    build/entry/entry__mojolearn_x_pde.mojo -o "$out"
# The gate below needs NumPy in the gating interpreter, which a fresh Linux
# build box does not have; the caller that sets MOJOLEARN_SKIP_BUILD_GATE
# (build_sets.sh, build_release_wheel.sh) owns end-to-end verification, the
# same contract as build_metrics.sh and build_svm.sh. First seen on the AMD
# 0.8.0 release leg: this script was the one binding of 22 that did not build.
if [ -n "${MOJOLEARN_SKIP_BUILD_GATE:-}" ] || [ "$(uname)" != "Darwin" ]; then
    mkdir -p "$outdir"
    mv "$out" "$outdir/_mojolearn_x_pde.so"
    echo "built $outdir/_mojolearn_x_pde.so (gate skipped: non-Darwin or MOJOLEARN_SKIP_BUILD_GATE)"
    exit 0
fi
"${MOJOLEARN_PYTHON:-python3}" - "$out" "$expected" <<'PY'
import importlib.util
import sys
import numpy as np
spec = importlib.util.spec_from_file_location('_mojolearn_x_pde', sys.argv[1])
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
assert b.x_pde_numeric_mode() == int(sys.argv[2])
# One request through RUN (the door needs the package context): one explicit heat step of a periodic 5-point line,
# r = 0.25, against u + r (left + right - 2 u) (pde/pde_plan.mojo has the 32 words).
x = np.array([0.0, 1.0, 4.0, 9.0, 16.0], dtype=np.float32)
y = np.zeros(5, dtype=np.float32)
words = np.zeros(32, dtype=np.int64)
words[0:9] = [1, 1, 1, 1, 5, 0, 1, 0, 0]
words[9] = x.ctypes.data
words[12] = y.ctypes.data
words[16 + 2] = 0x3E800000
failure = b.x_pde_run(words.ctypes.data, words.size)
assert failure is None, failure
want = x + np.float32(0.25) * (np.roll(x, 1) + np.roll(x, -1) - 2 * x)
assert np.allclose(y, want, rtol=1e-6, atol=1e-6), (y, want)
assert callable(b.pde_native_api_v1)  # audit lane A1 wave 5: the typed table another image's door runs
print('PASS x_pde native ABI', b.x_pde_numeric_mode(), b.x_pde_vendor())
PY
mkdir -p "$outdir"
mv "$out" "$outdir/_mojolearn_x_pde.so"
echo "built $outdir/_mojolearn_x_pde.so"
