#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Probe (lane metal-long-process, 2026-12-02): one Metal process recording the byte-LM driver lanes and the lanes
# after them, the sequence that broke the Apple neural record of 669a8529a4 (one process: garbage refusals from
# psd-byte-lm-worker/denormal on, then rc 139 at sequence-rnn-weighted-steps/base; four processes:
# psd-byte-lm-corpus/denormal..negative refused "document cutter returned 0 offsets" / "infinity in
# input_layernorm.weight"). Every one of those lanes passes alone. Cause (read from the code): the byte-LM replica,
# layer-pool, model-pool and offload schedules opened a new DeviceContext (a new Metal command queue) at every
# trainer open; ~35 opens in one process and Metal stopped executing new contexts' enqueues. Fixed by
# core/neural_context.mojo process_device_ctx. The lane list below opens ~100 byte-LM trainers in ONE process.
#
#   bash tools/ops/metal_long_process_probe.sh <python with the built Apple wheel> <source tree> <out dir>
#
# Laptop, ONE process, nothing else heavy running (the laptop rule). PASS: rc 0, no REFUSED cell, no errors file
# entry. Control arm: the same command with the 669a8529a4 wheel's python must FAIL (it reproduces the bug).
# Testing tool on an installed wheel, not product execution.
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "usage: $0 <python> <source tree> <out dir>" >&2
  exit 2
fi
PY=$1
SRC=$2
OUT=$3
mkdir -p "$OUT"
LANES=psd-byte-lm,psd-byte-lm-worker,psd-byte-lm-model-pool,psd-byte-lm-offload,psd-byte-lm-corpus
LANES=$LANES,psd-neural-trainer-ckpt,psd-causal-lm,psd-causal-lm-text,sequence-blocks-projected-lstm
LANES=$LANES,public-cnn-layer-fit,public-cnn-classifier-predict,public-theta-variants,public-residual-dropout
LANES=$LANES,sequence-rnn-weighted-steps
echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ) py=$PY src=$SRC" > "$OUT/state"
set +e
(cd "$SRC" && MOJOLEARN_RELEASE_MODES=identical "$PY" -u tools/identity_break.py --side gpu --lanes "$LANES" \
  --json "$OUT/probe.json" > "$OUT/probe.log" 2>&1)
rc=$?
set -e
refused=$(grep -c '^# CELL .* REFUSED' "$OUT/probe.log" || true)
cells=$(grep -c '^# CELL ' "$OUT/probe.log" || true)
errs=0
for e in "$OUT"/*.errors.txt; do
  if [ -f "$e" ]; then errs=$((errs + $(grep -c '^=====' "$e" || true))); fi
done
verdict=PASS
if [ "$rc" -ne 0 ] || [ "$refused" -ne 0 ] || [ "$errs" -ne 0 ]; then
  verdict=FAIL
fi
echo "METAL_LONG_PROCESS verdict=$verdict rc=$rc cells=$cells refused=$refused errors=$errs log=$OUT/probe.log" \
  | tee -a "$OUT/state"
cat "$OUT"/*.errors.txt 2>/dev/null | grep -m 5 -A 1 '^=====' | cut -c1-240 || true
[ "$verdict" = PASS ]
