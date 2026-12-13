#!/bin/bash
# tools/ops/nlme_side_diff_job.sh -- box job: install a build's two wheels in a fresh venv and run
# tools/ops/nlme_side_diff.py (NLME device column against the host column, word by word). Orchestrator only:
#   bash tools/nvidia_central.sh submit <lane> --cap 20 --results box-out/nlme-diff-<sha12> \
#       --env GS_WHEEL_DIR=/root/pc-in/<sha12>/nvidia tools/ops/nlme_side_diff_job.sh
# Parallel plan: the script's own process pool over its cases (GPU-memory bound); the install is serial (pip).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "${1:-}" = --preflight ]; then
    n=$(ls "${GS_WHEEL_DIR:-/nonexistent}"/mojolearn_core-*.whl "${GS_WHEEL_DIR:-/nonexistent}"/mojolearn_nvidia-*.whl 2> /dev/null | grep -c .)
    [ "$n" -eq 2 ] && { echo "PREFLIGHT ok wheels in $GS_WHEEL_DIR"; exit 0; }
    echo "PREFLIGHT FAILED: GS_WHEEL_DIR ${GS_WHEEL_DIR:-unset} holds $n of the 2 wheels"; exit 1
fi
RES="${MOJOLEARN_RESULTS_DIR:?needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}"
mkdir -p "$RES" && RES="$(cd "$RES" && pwd)"
SCRATCH="$(mktemp -d "${TMPDIR:-/root}/nlmediff-XXXXXX")"; trap 'rm -rf "$SCRATCH"' EXIT
python3 -m venv "$SCRATCH/venv" > "$RES/install.log" 2>&1 \
  && "$SCRATCH/venv/bin/python" -m pip install --disable-pip-version-check --no-input -q --no-cache-dir \
       "$GS_WHEEL_DIR"/mojolearn_core-*.whl "$GS_WHEEL_DIR"/mojolearn_nvidia-*.whl numpy >> "$RES/install.log" 2>&1 \
  || { echo "NLMEDIFF install failed (install.log)"; exit 3; }
cd "$SCRATCH" || exit 3
"$SCRATCH/venv/bin/python" -I "$HERE/nlme_side_diff.py" > "$RES/nlme_side_diff.txt" 2> "$RES/nlme_side_diff.err"
rc=$?
echo "NLMEDIFF rc=$rc lines=$(wc -l < "$RES/nlme_side_diff.txt") differing=$(grep -c '@' "$RES/nlme_side_diff.txt")"
exit $rc
