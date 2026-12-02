#!/usr/bin/env bash
# r17 probes (2026-12-01): on the NVIDIA pod, with the f2929bd12ddd Linux wheels the release gate uploaded,
# run the three column-split probes of HANDOFF_2026-12-01_NIGHT_TO_OPUS.md step 1: IVFPQ gpu vs cpu fields,
# DiffusionMap cpu vs gpu (+ trace), cnn trainer NaN words on `wide`, and the x86 half of the gbdt saved-model
# probe. Testing tools on installed wheels. Results in $MOJOLEARN_RESULTS_DIR (persisted to R2 by the wrapper).
# The four probes are independent: they run at once (the field probe fans out over every core itself).
set -u
cd "$(dirname "$0")/../.."
OUT="${MOJOLEARN_RESULTS_DIR:-box-out/r17-probes}"
mkdir -p "$OUT"
WHL_DIR="${R17_WHEEL_DIR:-/root/release-gate/0.9.1.dev0+f2929bd12ddd/nvidia/c58715c242e35221519d-release-light-v1/in}"
PYBASE="${R17_PY:-/root/mojolearn-release-gate/.pixi/envs/default/bin/python}"
[ -x "$PYBASE" ] || PYBASE="$(command -v python3.13 || command -v python3.12 || command -v python3)"
V="$PWD/.r17-venv"
echo "host $(hostname) cores $(nproc); wheels $WHL_DIR" | tee "$OUT/box.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> "$OUT/box.txt" 2>&1
ls "$WHL_DIR"/*.whl | tee -a "$OUT/box.txt"
if [ ! -x "$V/bin/python" ]; then
  "$PYBASE" -m venv "$V" > "$OUT/venv.log" 2>&1 || { echo "venv FAILED"; tail -5 "$OUT/venv.log"; exit 2; }
fi
whl=(); for w in "$WHL_DIR"/mojolearn-*.whl "$WHL_DIR"/mojolearn_core-*.whl "$WHL_DIR"/mojolearn_nvidia-*.whl; do
  [ -f "$w" ] && whl+=("$w"); done
# the meta wheel `mojolearn` requires every vendor wheel; this box needs core + nvidia only: --no-deps
{ "$V/bin/python" -m pip install -q --no-cache-dir numpy && "$V/bin/python" -m pip install -q --no-cache-dir --no-deps "${whl[@]}"; } >> "$OUT/venv.log" 2>&1 \
  || { echo "pip install FAILED"; tail -8 "$OUT/venv.log"; exit 2; }
"$V/bin/python" -I -c 'import mojolearn, sys; print("mojolearn", mojolearn.__version__)' | tee -a "$OUT/box.txt"
PY="$V/bin/python"
( "$PY" tools/ops/r17_field_diff_probe.py run "$OUT/field" ivfpq gbdt > "$OUT/field.log" 2>&1; echo "field rc=$?" >> "$OUT/field.log" ) &
( MOJOLEARN_IDENTITY_TRACE="$OUT/diffmap_gpu_trace.txt" "$PY" -I tools/ops/diffmap_wide_cpu_gpu_probe.py "$OUT/diffmap" > "$OUT/diffmap.log" 2>&1; echo "diffmap rc=$?" >> "$OUT/diffmap.log" ) &
( "$PY" -I tools/ops/cnn_wide_nan_probe.py "$OUT/cnn" > "$OUT/cnn.log" 2>&1; echo "cnn rc=$?" >> "$OUT/cnn.log" ) &
wait
for l in field diffmap cnn; do echo "== $l"; tail -n 25 "$OUT/$l.log"; done
if [ -d "$OUT/field/ivfpq-gpu" ] && [ -d "$OUT/field/ivfpq-cpu" ]; then
  echo "== ivfpq gpu vs cpu"; "$PY" tools/ops/r17_field_diff_probe.py diff "$OUT/field/ivfpq-gpu" "$OUT/field/ivfpq-cpu" 60 > "$OUT/ivfpq-diff.txt" 2>&1
  head -n 60 "$OUT/ivfpq-diff.txt"
fi
echo "r17 probes done"
