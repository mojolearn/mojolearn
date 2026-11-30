#!/usr/bin/env bash
# External qualification controller for an owned rented GPU; never product code.
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: the Torch
# registration build, training, host-staging and fault phases went with it; run_torch is the torch phase now.
# Code recoverable at 1c4c1c3b4b. Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch.
set -euo pipefail
out=${1:?absolute retained result directory}
python=${2:?test venv python}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p "$out"
phase() {
  local name=$1 budget=$2 rc
  shift 2
  set +e
  timeout --signal=TERM --kill-after=15 "$budget" "$@" > "$out/$name.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$out/$name.rc"
  echo "$name: exit $rc"
  return "$rc"
}
phase run-torch 600 "$python" tools/check_native_adapters.py --out "$out/run-torch"
phase training-abi 120 "$python" tools/check_training_adapter_abi.py --native-library "$out/native/libmojolearn_adapter.so" --out "$out/training-abi"
phase max-training 600 pixi run python tools/check_max_training_adapters.py --library "$out/mojolearn_ops.mojoc" --native-library "$out/native/libmojolearn_adapter.so" --out "$out/max-training"
phase max-training-fault 600 pixi run python tools/check_max_training_fault.py --library "$out/mojolearn_ops.mojoc" --native-library "$out/native/libmojolearn_adapter.so" --out "$out/max-training-fault"
