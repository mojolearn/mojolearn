#!/bin/sh
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/build_defines.sh"  # MOJOLEARN_BUILD_DEFINES -> $MOJOLEARN_BUILD_DEFINE_FLAGS (compile line)
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/compile_jobs.sh"  # MOJOLEARN_COMPILE_JOBS or 1 -> $MOJOLEARN_COMPILE_JOBS_RESOLVED (compile line -j; one thread per unit)
# Compile the KX unit of the nonlinear mixed-effects family (the extended width MKX: FO / FOCE / FOCEI / SAEM fits,
# predict, simulate; lane nlme-light-1, nlme/unit_abi.mojo). IDENTICAL only: any other MOJOLEARN_NUMERIC_MODE exits
# 2 (bindings/mojolearn/_backend.py `_IDENTICAL_ONLY`). The flags are bindings/build_nlme.sh's.
set -eu
MACOS_FLOOR="11.0"
cd "$(dirname "$0")/.."
if [ "${MOJOLEARN_BUILD_LOCK_HELD:-}" != 1 ]; then
    exec tools/with_build_lock.sh sh bindings/build_nlme_ext.sh "$@"
fi
# Match existing bindings: environment deployment target disables Metal AOT.
unset MACOSX_DEPLOYMENT_TARGET
mode=${MOJOLEARN_NUMERIC_MODE:-identical}
case "$mode" in
    identical) mode_flags="-D MOJOLEARN_NUMERIC_IDENTICAL=1"; outdir=bindings/mojolearn/identical ;;
    *) echo "the nlme ext binding builds IDENTICAL only, not: $mode" >&2; exit 2 ;;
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
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/mojolearn-nlme-ext.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT INT TERM
out=$tmpdir/_mojolearn_nlme_ext.so
# compiles the entry build/entry/entry__mojolearn_nlme_ext.mojo (tools/merged_bindings.py entry writes it at build time, below), which imports the module body bindings/_mojolearn_nlme_ext.mojo
python3 tools/merged_bindings.py entry --name "_mojolearn_nlme_ext" >/dev/null
pixi run mojo build -j "$MOJOLEARN_COMPILE_JOBS_RESOLVED" --emit shared-lib ${MOJOLEARN_MOJO_BUILD_FLAGS:-} ${MOJOLEARN_BUILD_DEFINE_FLAGS:-} \
    $target_flags $link_flags $mode_flags $column_flags ${MOJOLEARN_EXTRA_DEFINES:-} -I . -I bindings \
    build/entry/entry__mojolearn_nlme_ext.mojo -o "$out"
mkdir -p "$outdir"
mv "$out" "$outdir/_mojolearn_nlme_ext.so"
echo "built $outdir/_mojolearn_nlme_ext.so"
