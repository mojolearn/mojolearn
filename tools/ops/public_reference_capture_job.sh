#!/bin/bash
# tools/ops/public_reference_capture_job.sh -- the public tape / endpoint reference captures of ONE column from the
# exact release wheels (lane admit-tamper-owed, 2026-12-02). Diagnostic-free: it times nothing and decides nothing;
# tools/admit_public_references.py admits the captures at identity-admit, fail closed.
#
# Inputs, all in this script's own directory (IN): the column's release wheels (*.whl; NVIDIA: mojolearn_core +
# mojolearn_nvidia, AMD: mojolearn_core + mojolearn_amd, from release/<v>/<commit12>/linux/final/), SHA256SUMS
# (`shasum -a 256 *.whl` on the Mac; checked here before anything installs) and public_reference_capture.py (the
# tool, copied beside it). One argument: the column (nvidia | amd | apple | cpu).
#
# On a box it runs persisted (results to R2 from the box), through the supported wrappers:
#   tools/nvidia_central.sh submit release-gate --cap 60 --note <tag> --results <res> <in>/public_reference_capture_job.sh
#       (the column is read from <in>/COLUMN when no argument is given; nvidia_central passes none)
#   tools/do_amd_steward.sh run <tag> <res> bash <in>/public_reference_capture_job.sh amd
# On the laptop (apple) it runs as is with MOJOLEARN_RESULTS_DIR set to a local directory.
# Output: $MOJOLEARN_RESULTS_DIR/out/public-references/<column>/ (tape.json, tape-cpu.json, endpoints.json,
# endpoints-cpu.json, capture.json and one log per unit), which the Mac places under
# release/<v>/<commit12>/identity-wheels/public-references/<column>-<tag>/.
# PARALLEL: the capture tool runs its four units (two on cpu) at once in separate processes; the venv install is
# network bound. Busy cores and the units' seconds are in the job log.
set -euo pipefail
IN="$(cd "$(dirname "$0")" && pwd)"
RES="${MOJOLEARN_RESULTS_DIR:?public_reference_capture_job.sh runs under tools/box_persist_run.sh or with MOJOLEARN_RESULTS_DIR set}"
COLUMN="${1:-$(cat "$IN/COLUMN" 2>/dev/null || true)}"
case "$COLUMN" in nvidia|amd|apple|cpu) ;; *) echo "public-reference-job: column must be nvidia|amd|apple|cpu, not '$COLUMN'" >&2; exit 2;; esac
mkdir -p "$RES/out" "$RES/job"
LOG="$RES/job/job.log"
exec > >(tee -a "$LOG") 2>&1
echo "public-reference-job column=$COLUMN in=$IN cores=$(getconf _NPROCESSORS_ONLN) start=$(date -u +%FT%TZ)"
cd "$IN"
ls ./*.whl > /dev/null
if command -v sha256sum > /dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
PY=${PYTHON:-python3}
VENV="$IN/venv"
# the AMD droplet's python3 has no venv support ("ensurepip is not available", 0.9.0): install python<X.Y>-venv
# first, as tools/ops/release_gate_job.sh does (Linux only)
if [ "$(uname -s)" = Linux ] && ! "$PY" -c 'import ensurepip, venv' 2>/dev/null; then
    echo "public-reference-job: $PY lacks venv support; installing it"
    export DEBIAN_FRONTEND=noninteractive
    pyv=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"
    { $SUDO apt-get -o DPkg::Lock::Timeout=300 update -qq \
        && $SUDO apt-get -o DPkg::Lock::Timeout=300 install -y -qq "python$pyv-venv"; } > "$RES/job/apt.log" 2>&1 \
        || { tail -n 20 "$RES/job/apt.log"; exit 1; }
fi
"$PY" -m venv --clear "$VENV"
"$VENV/bin/python" -m pip install --disable-pip-version-check --no-input -q --no-cache-dir ./*.whl numpy \
    > "$RES/job/install.log" 2>&1 || { tail -n 20 "$RES/job/install.log"; exit 1; }
"$VENV/bin/python" -m pip list --disable-pip-version-check --format=freeze | grep -i -E '^mojolearn|^numpy'
EMPTY=$(mktemp -d)
cd "$EMPTY"
rc=0
env -u PYTHONPATH MOJOLEARN_NUMERIC_MODE=identical "$VENV/bin/python" -I "$IN/public_reference_capture.py" \
    --column "$COLUMN" --out "$RES/out" || rc=$?
cd "$IN"; rm -rf "$EMPTY"
echo "public-reference-job column=$COLUMN rc=$rc end=$(date -u +%FT%TZ)"
exit $rc
