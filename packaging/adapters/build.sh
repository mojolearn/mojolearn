#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# THE FRAMEWORK ADAPTERS OF ONE RELEASE SET, built beside its bindings.
#
#   bash packaging/adapters/build.sh OUT LOGDIR VENDOR ARCH
#
#   VENDOR ARCH   cuda sm_NN | hip gfxNNN   on a Linux release leg (packaging/linux/build_sets.sh)
#                 metal apple               on the macOS release build (packaging/macos/build_release_wheel.sh)
#
# OUT receives exactly the shipped files and one build record:
#   libmojolearn_adapter.so   the native adapter library (adapters/native/c_api.mojo), compiled
#                             with the IDENTICAL tier's flags for this set's target, the same
#                             kernels the set's bindings run
#   mojolearn_ops.mojoc       the MAX custom-operation package (adapters/max_ops): the
#                             whole-model training ops mojolearn_train and mojolearn_train_resume
#   adapters-build.json       commands, toolchain and source provenance; turned into the
#                             shipped adapters.json by `manifest.py finalize` once the files are
#                             staged (RUNPATH / install names rewritten, signatures redone)
# LOGDIR keeps the compiler logs and the exact commands.
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: the C++20
# compile of the Torch registration (mojolearn_torch.so) against the fetched, pinned Torch wheel (fetch_torch.py;
# 6.2 GB on the hip leg) went with it; code recoverable at 1c4c1c3b4b.
# Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
# Guard: the registration must not come back (checked below, before anything builds).
#
# Build glue only. The caller bounds the time (build_sets.sh: with_binding_timeout).
# Nothing here runs a GPU, imports torch or max, or installs anything.
set -euo pipefail
OUT=${1:?OUT}
LOGDIR=${2:?LOGDIR}
VENDOR=${3:?VENDOR cuda|hip|metal}
ARCH=${4:?ARCH}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
PY=${MOJOLEARN_ADAPTER_PYTHON:-python3}
say() { echo "[$(date +%T) adapters] $*"; }
die() { echo "[$(date +%T) adapters] REFUSED: $*" >&2; exit 2; }

# The forced host-staging route is a qualification artifact only; a shipped
# adapter never carries it (adapters/PACKAGING_HANDOFF_20261023.txt).
[[ -z "${MOJOLEARN_ADAPTER_TEST_HOST_STAGING:-}" ]] || die 'MOJOLEARN_ADAPTER_TEST_HOST_STAGING is a test-only route'
case "$(uname -s):$VENDOR" in
  Linux:cuda) [[ "$ARCH" =~ ^sm_[0-9]+a?$ ]] || die "cuda needs an sm_NN architecture, got $ARCH"; PLATFORM=linux ;;
  Linux:hip)  [[ "$ARCH" =~ ^gfx[0-9a-f]+$ ]] || die "hip needs a gfxNNN architecture, got $ARCH"; PLATFORM=linux ;;
  Darwin:metal) [[ "$ARCH" = apple ]] || die "metal builds use ARCH apple"; PLATFORM=macos ;;
  *) die "unsupported host/vendor $(uname -s):$VENDOR" ;;
esac
# The removed Torch registration must not return (docs/TOMBSTONES.md "torch.ops.mojolearn.train").
if [[ -e adapters/torch ]] || grep -rqs "TORCH_LIBRARY(mojolearn" adapters; then
  die "the registered PyTorch operator torch.ops.mojolearn.train was removed (docs/TOMBSTONES.md); do not rebuild it"
fi
mkdir -p "$OUT" "$LOGDIR"
OUT=$(cd "$OUT" && pwd)
LOGDIR=$(cd "$LOGDIR" && pwd)
[[ -z $(ls -A "$OUT") ]] || die "$OUT is not empty"
NATIVE="$OUT/libmojolearn_adapter.so"
MOJOC="$OUT/mojolearn_ops.mojoc"

# ------------------------------------------------ 1. the native adapter library
# THE IDENTICAL TIER'S FLAGS, as bindings/merged_build.sh composes them: the
# pinned host CPU, ONE accelerator target on Linux, none on macOS (a forced
# --target-accelerator there omits the embedded Metal AIR; bindings/build.sh),
# the identical define and the leg's kernel column.
mojo_flags=(--emit shared-lib -j "${MOJOLEARN_COMPILE_JOBS:-2}" -D MOJOLEARN_NUMERIC_IDENTICAL=1)
link_flags=()
if [[ "$PLATFORM" = linux ]]; then
  mojo_flags+=(--target-cpu "${MOJOLEARN_LINUX_CPU:-x86-64-v3}" --target-features "${MOJOLEARN_LINUX_CPU_FEATURES:-+avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,+popcnt,+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave}" --target-accelerator "$ARCH")
else
  unset MACOSX_DEPLOYMENT_TARGET
  sdk=$(xcrun --sdk macosx --show-sdk-version)
  mojo_flags+=(--target-cpu apple-m1)
  # the floor every macOS binding links with (bindings/build.sh MACOS_FLOOR)
  link_flags=(-Xlinker -platform_version -Xlinker macos -Xlinker 11.0 -Xlinker "$sdk")
fi
if [[ -n "${MOJOLEARN_TARGET_COLUMN:-}" ]]; then
  [[ "$MOJOLEARN_TARGET_COLUMN" =~ ^[a-z]+$ ]] || die "MOJOLEARN_TARGET_COLUMN=$MOJOLEARN_TARGET_COLUMN"
  mojo_flags+=(-D "MOJOLEARN_COLUMN_$(printf %s "$MOJOLEARN_TARGET_COLUMN" | tr '[:lower:]' '[:upper:]')")
fi
native_cmd=(pixi run mojo build "${mojo_flags[@]}" "${link_flags[@]}" -I . -I bindings
            adapters/native/c_api.mojo -o "$NATIVE")
"$PY" packaging/adapters/manifest.py command "$LOGDIR/native-command.json" -- "${native_cmd[@]}"
say "native library: ${native_cmd[*]}"
"${native_cmd[@]}" > "$LOGDIR/native-build.log" 2>&1 || {
  grep -m 3 -B 2 -A 8 'error' "$LOGDIR/native-build.log" | cut -c1-240 >&2 || true
  die "the native adapter library did not build (log $LOGDIR/native-build.log)"; }
if [[ "$PLATFORM" = macos ]]; then
  # The MAX package dlopens the library by its installed path; the install name
  # names it beside itself. A load-command change voids the ad-hoc signature;
  # sign again (packaging/macos/stage_dylibs.py).
  install_name_tool -id @loader_path/libmojolearn_adapter.so "$NATIVE"
  codesign --force --sign - "$NATIVE"
  otool -L "$NATIVE" > "$LOGDIR/native-libraries.txt"
  nm -g "$NATIVE" > "$LOGDIR/native-symbols.txt"
else
  readelf -d "$NATIVE" > "$LOGDIR/native-libraries.txt"
  nm -D "$NATIVE" > "$LOGDIR/native-symbols.txt"
  # The architecture read back from the bytes, the rule build_sets.sh applies
  # to every binding: exactly this set's target.
  got=$({ strings -a "$NATIVE" 2>/dev/null || true; } | grep -oE '\b(sm_[0-9]+[a-z]*|gfx[0-9a-f]+)\b' | sort -u | tr '\n' ',' | sed 's/,$//')
  [[ "$got" = "$ARCH" ]] || die "the native adapter library carries '$got', the set is $ARCH"
fi
for sym in mojolearn_adapter_abi mojolearn_adapter_train; do
  grep -Eq "[[:space:]]T _?$sym\$" "$LOGDIR/native-symbols.txt" || die "the native adapter library does not export $sym"
done
# Whole-model only (Andrew, 2026-10-24): the per-operation entries were removed and must not come back.
for sym in mojolearn_adapter_operation mojolearn_adapter_operation_host_buffers; do
  if grep -Eq "[[:space:]]T _?$sym\$" "$LOGDIR/native-symbols.txt"; then die "the native adapter library exports the removed per-operation entry $sym"; fi
done
# A standalone C ABI library: no interpreter dependency.
if grep -Eq 'libpython|[[:space:]]U _?Py[A-Za-z_]' "$LOGDIR/native-libraries.txt" "$LOGDIR/native-symbols.txt"; then
  die 'the native adapter library depends on CPython'
fi

# ------------------------------------------------ 2. the MAX custom-operation package
# A .mojoc holds non-elaborated Mojo: MAX compiles it for the device at graph
# load, against the max release the `max` extra pins (pins.json).
max_cmd=(pixi run mojo precompile adapters/max_ops -o "$MOJOC")
"$PY" packaging/adapters/manifest.py command "$LOGDIR/max-command.json" -- "${max_cmd[@]}"
say "MAX package: ${max_cmd[*]}"
"${max_cmd[@]}" > "$LOGDIR/max-build.log" 2>&1 || {
  grep -m 3 -B 2 -A 8 'error' "$LOGDIR/max-build.log" | cut -c1-240 >&2 || true
  die "the MAX package did not build (log $LOGDIR/max-build.log)"; }

# ------------------------------------------------ 3. the build record
"$PY" packaging/adapters/manifest.py record "$OUT" --vendor "$VENDOR" --arch "$ARCH" --platform "$PLATFORM" \
  --logs "$LOGDIR" \
  --pixi-prefix "$ROOT/.pixi/envs/${MOJOLEARN_BUILD_PIXI_ENV:-default}" \
  --mojo-version "$(pixi run mojo --version 2>/dev/null | tail -1)" \
  --source-commit "${MOJOLEARN_COMMIT:-$(git rev-parse HEAD 2>/dev/null || cat commit.txt)}"
say "built $(ls "$OUT" | tr '\n' ' ')"
