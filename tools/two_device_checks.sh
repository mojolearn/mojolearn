#!/bin/bash
# tools/two_device_checks.sh -- THE TWO-DEVICE GATE (owner, 2026-11-03), run ON a
# box with two or more GPUs through tools/nvidia_central.sh submit --gpus 2
# (so it persists to R2 from the box under tools/box_persist_run.sh).
#
# Multi-GPU VERIFICATION was retired 2026-10-31 (docs/TOMBSTONES.md,
# MOJOLEARN_PAR_VERIFY): the reference table is one-device only. This gate is
# the comparison that remains: every training/checks/*_parallel_check.mojo
# fits on one device and on two and compares the bits, then the core's
# multi-GPU parts (the release check tests/native/release_multi_gpu_check.mojo,
# on the C library tools/ops/capi_build.sh builds; it replaced
# tools/ops/multi_gpu_evidence.py on 2026-12-15, which had replaced the old
# tools/multi_gpu/verify_distributed.py, deleted in lane verify-in-core). Run it after any change under a family's multi_gpu.mojo, the
# device plan (core/device_plan.mojo) or a shard owner.
#
# Output: $MOJOLEARN_RESULTS_DIR (box_persist_run sets it; default
# box-out/two-device): one log per phase, status.tsv (phase<TAB>rc) appended
# as each phase ends so an interrupted run keeps every finished phase, and
# summary.txt at the end.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 2
OUT=${MOJOLEARN_RESULTS_DIR:-$ROOT/box-out/two-device}
mkdir -p "$OUT"
export PATH="$HOME/.pixi/bin:$PATH"
export MOJOLEARN_NUMERIC_MODE=identical MOJOLEARN_TARGET_COLUMN=nvidia PYTHONUNBUFFERED=1
export MOJOLEARN_SKIP_BUILD_GATE=1 PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
# (old-python-core r3 L, 2026-12-08: the binding builds' unit sizing (BUILD_UNITS, tools/build_sizing.py) went with
# the old binding build scripts, bindings/build*.sh; the one build left is the C library's, tools/ops/capi_build.sh)
# The checks refuse to run off a RunPod box (`RUNPOD_POD_ID` empty); the queue
# job's environment does not carry the pod's variable, so name the pod here.
export RUNPOD_POD_ID=${RUNPOD_POD_ID:-$(hostname)}
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv > "$OUT/gpu.txt" 2>&1 || { echo "no nvidia-smi" >&2; exit 2; }
n_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
[ "$n_gpu" -ge 2 ] || { echo "two-device gate needs 2 GPUs, found $n_gpu" | tee "$OUT/summary.txt" >&2; exit 2; }
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')
case "$cap" in 9.0) ARCH=sm_90a ;; *) ARCH=sm_$(printf '%s' "$cap" | tr -d '.') ;; esac
export MOJOLEARN_GPU_ARCHS=$ARCH
git rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null
[ -s "$OUT/status.tsv" ] || : > "$OUT/status.tsv"
done_phase() { grep -q "^$1	0$" "$OUT/status.tsv" 2>/dev/null; }
phase() {  # <name> <command...>: skip a phase that already passed (resume after an interruption)
    name=$1; shift
    if done_phase "$name"; then echo "skip $name (passed earlier)"; return 0; fi
    echo "$(date -u +%FT%TZ) start $name"
    "$@" > "$OUT/$name.log" 2>&1
    code=$?
    printf '%s\t%s\n' "$name" "$code" >> "$OUT/status.tsv"
    echo "$(date -u +%FT%TZ) end $name rc=$code"
    return "$code"
}
phase install pixi install || exit $?

# 1. The Mojo two-device checks: one device vs two, same bits.
for c in src/training/checks/*_parallel_check.mojo; do
    name=$(basename "$c" .mojo)
    phase "$name" pixi run mojo run -j 1 --target-accelerator "$ARCH" -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I src -I . "$c"
done

# 2. The core's multi-GPU evidence. (old-python-core r3 L, 2026-12-08: the old binding builds that fed the
# Python-sharded drivers, bindings/build*.sh, went with the old package; the loop over them is gone.)
# (lane verify-in-core, 2026-12-08: tools/multi_gpu/verify_distributed.py, the old package's sharded-driver check, is
# deleted; the core's multi-GPU evidence runs on the sm_89 identical C library, built here)
phase capi-build bash tools/ops/capi_build.sh --target sm_89 --mode identical
# (2026-12-15: the multi-GPU evidence tool, tools/ops/multi_gpu_evidence.py, is the release check
# tests/native/release_multi_gpu_check.mojo: the same core parts through the same C function, on this machine's GPUs;
# NC_LINK_BUILD_LIB=1 builds the CPU column's library beside the sm_89 one when it is absent)
phase multi-gpu-release-check env NC_LIB_TARGET=sm_89 NC_LINK_BUILD_LIB=1 NC_ONE_DIR="$OUT/multi-gpu" \
    bash tools/ops/native_testsuite.sh one gpu release_multi_gpu_check

# 3. Summary.
{
    echo "two-device gate at $(cat "$OUT/commit.txt") on $(head -n 2 "$OUT/gpu.txt" | tail -n 1)"
    # the LAST row of each phase counts (a resumed run appends a new row)
    awk -F'\t' '{ rc[$1] = $2; if (!($1 in seen)) { seen[$1] = 1; order[++n] = $1 } }
        END { for (i = 1; i <= n; i++) { if (rc[order[i]] == 0) p++; else { f++; bad = bad " " order[i] } }
              printf "phases %d passed, %d failed:%s\n", p, f, bad }' "$OUT/status.tsv"
} | tee "$OUT/summary.txt"
grep -q ' 0 failed:' "$OUT/summary.txt" && exit 0
exit 1
