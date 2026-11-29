#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/e2e/imaging/job.sh -- THE IMAGING END-TO-END RUN of a built wheel on the L40S pod (lane imaging-e2e-1,
# 2026-11-29), in the form of tools/ops/gpu_smoke_job.sh: install the build's two NVIDIA wheels (core + nvidia) in a
# fresh venv with NumPy (vendor() must be cuda), then tools/e2e/imaging/run_mojolearn.py on the staged reference
# directory (tools/e2e/imaging/export_reference.py's output: MODELS.json, the ONNX files, inputs, torch outputs) on
# device='cpu' and device='gpu', and the report e2e_imaging_report.md under the results dir, so it persists from the
# box (tools/box_persist_run.sh uploads $MOJOLEARN_RESULTS_DIR). Test tooling: it compares Mojolearn with PyTorch
# and the two devices' bytes; it records no reference and is not the identity verification. No torch is installed.
#
#   T=$(bash tools/nvidia_central.sh ssh-target imaging-e2e-1)
#   tar -C ~/mojolearn-evidence/imaging-e2e-20261129 -cf - ref | ssh $T 'mkdir -p /root/pc-in/imaging-e2e && tar -C /root/pc-in/imaging-e2e -xf -'
#   bash tools/nvidia_central.sh sync imaging-e2e-1 ~/mojolearn-wt/imaging-e2e-1
#   bash tools/nvidia_central.sh submit imaging-e2e-1 --cap 120 --results box-out/imaging-e2e-<sha12> \
#       --env IE_WHEEL_DIR=/root/pc-in/<sha12>/nvidia --env IE_REF_DIR=/root/pc-in/imaging-e2e/ref tools/e2e/imaging/job.sh
# IE_WHEEL_DIR holds exactly the build's two wheels (one mojolearn_core-*.whl, one mojolearn_nvidia-*.whl), as
# `tools/ops/measure_candidate.py stage nvidia` leaves them. Optional: IE_MODELS (comma list), IE_TIMEOUT (seconds a
# unit, default 3600), IE_SERIAL=1 (the CPU lane, then the GPU lane, when host memory cannot hold one model each).
#
# PARALLEL PLAN (AGENTS.md hard rules): run_mojolearn.py runs two lanes at once, the device='cpu' units (each
# Mojolearn host run spreads over every core of the allocation) and the device='gpu' units (each fills the GPU), each
# lane's units one after another; every unit is its own process. This job prints busy cores of the allocation (15 s
# sampler) and the GPU's peak memory and mean utilisation (logs/gpu.log), so the next run can see whether the CPU lane
# kept the cores busy; a host at one busy core for ten minutes is a defect to report, not to wait on.
#
# ESTIMATE (unmeasured; the first run's per-unit seconds replace it): 12 models x 2 devices. GPU lane: imports a few
# seconds each, the largest runs (mirai_full, totalseg_3d single patch and its 8-window sliding window, Sybil) seconds
# to a minute: about 10 minutes. CPU lane: the host column at full cores, mirai_full (4 x 2048 x 1664 ResNet-18) and
# totalseg_3d (128^3 U-Net, 8 windows) dominate: about 20 to 40 minutes. --cap 120 leaves room.
#
# Output: $MOJOLEARN_RESULTS_DIR/imaging/ (e2e_imaging_report.md, e2e_imaging_rows.json, rows/, logs/, the
# <name>.ours_<device>*.npy arrays), and lines `IMAGING ...` on stdout. Exit: run_mojolearn.py's (0 only when every
# model imported, every comparison is within its tolerance and every cpu/gpu pair has the same bytes); 4 when the
# inputs are refused before anything ran.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
. "$REPO/tools/ops/tree_commit.sh"

# job-preflight: `job.sh --preflight` checks the job's inputs at SUBMIT time, reading only (tools/ops/job_preflight.sh):
# IE_WHEEL_DIR holds one core and one nvidia wheel and nothing else, their local version names this tree's commit,
# IE_REF_DIR holds MODELS.json, the harness is in the tree, nvidia-smi answers, MOJOLEARN_RESULTS_DIR is set.
ie_wheels() { ls "${IE_WHEEL_DIR:-/nonexistent}"/mojolearn_core-*.whl "${IE_WHEEL_DIR:-/nonexistent}"/mojolearn_nvidia-*.whl 2> /dev/null; }
ie_preflight() {   # PREFLIGHT lines; 0 when the job would start, 4 otherwise
    local fails=0 n
    pf_fail() { echo "PREFLIGHT FAIL $*"; fails=$(( fails + 1 )); }
    if [ -z "${IE_WHEEL_DIR:-}" ]; then pf_fail "IE_WHEEL_DIR is not set (the staged wheel dir of the build, /root/pc-in/<sha12>/nvidia)"
    elif [ ! -d "$IE_WHEEL_DIR" ]; then pf_fail "IE_WHEEL_DIR $IE_WHEEL_DIR: no such directory on the box (stage the build first)"
    else
        n=$(ie_wheels | grep -c .)
        if [ "$n" -eq 2 ] && [ "$(ls "$IE_WHEEL_DIR"/*.whl 2> /dev/null | grep -c .)" -eq 2 ]; then
            echo "PREFLIGHT ok wheels in $IE_WHEEL_DIR: $(ie_wheels | xargs -n 1 basename | tr '\n' ' ')"
        else
            pf_fail "IE_WHEEL_DIR $IE_WHEEL_DIR holds $n of the 2 wheels (one mojolearn_core, one mojolearn_nvidia, nothing else)"
        fi
        while read -r verdict rest; do
            if [ "$verdict" = MATCH ]; then echo "PREFLIGHT ok wheel $rest"
            else pf_fail "$rest (sync the lane tree to the build's commit)"; fi
        done < <(wheels_match_tree "$REPO" $(ie_wheels))
    fi
    if [ -z "${IE_REF_DIR:-}" ]; then pf_fail "IE_REF_DIR is not set (the staged reference dir, /root/pc-in/imaging-e2e/ref)"
    elif [ ! -f "$IE_REF_DIR/MODELS.json" ]; then pf_fail "IE_REF_DIR $IE_REF_DIR has no MODELS.json (stage export_reference.py's output)"
    else echo "PREFLIGHT ok reference $IE_REF_DIR ($(ls "$IE_REF_DIR"/*.onnx 2> /dev/null | grep -c .) onnx files)"; fi
    [ -f "$HERE/run_mojolearn.py" ] && [ -f "$HERE/imaging_report.py" ] && echo "PREFLIGHT ok harness $HERE" \
        || pf_fail "no tools/e2e/imaging/run_mojolearn.py or imaging_report.py in $REPO"
    if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1; then
        echo "PREFLIGHT ok gpu $(nvidia-smi -L 2> /dev/null | head -n 1 | cut -c1-120)"
    else
        pf_fail "nvidia-smi does not answer: no GPU for the gpu column"
    fi
    [ -n "${MOJOLEARN_RESULTS_DIR:-}" ] || pf_fail "MOJOLEARN_RESULTS_DIR is not set"
    [ "$fails" -eq 0 ] && return 0 || return 4
}
if [ "${1:-}" = --preflight ]; then ie_preflight; exit $?; fi

RES="${MOJOLEARN_RESULTS_DIR:?job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}"
mkdir -p "$RES/logs" && RES="$(cd "$RES" && pwd)"
pf=$(ie_preflight); prc=$?
printf '%s\n' "$pf" | sed 's/^PREFLIGHT/IMAGING preflight/'
[ "$prc" -eq 0 ] || { echo "IMAGING inputs refused; nothing ran"; exit 4; }
. "$REPO/tools/ops/box_cores_lib.sh"
echo "IMAGING allocation: $(alloc_cores) core(s) of $(nproc) visible, $(( $(alloc_mem_kb) / 1048576 )) GiB available"
echo "IMAGING gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2> /dev/null | head -n 1)"

# The venv lives outside the results dir (it is uploaded to R2) and goes when the job ends.
SCRATCH="$(mktemp -d "${TMPDIR:-/root}/imaging-XXXXXX")"
gpu_sampler() {   # logs/gpu.log: "<memory.used MB>, <utilization.gpu %>" every 15 s; part of this job, not a watcher
    ( while sleep 15; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2> /dev/null | head -n 1; done ) \
        > "$RES/logs/gpu.log" 2> /dev/null &
    echo $!
}
sp=$(busy_sampler "$RES/logs/imaging.busy" 15)
gp=$(gpu_sampler)
trap 'kill "$sp" "$gp" 2> /dev/null; rm -rf "$SCRATCH"' EXIT

t0=$SECONDS
PY=${PYTHON:-python3}
VPY="$SCRATCH/venv/bin/python"
if ! { "$PY" -m venv --clear "$SCRATCH/venv" && "$VPY" -m pip install --disable-pip-version-check --no-input -q \
        --no-cache-dir $(ie_wheels) numpy; } > "$RES/logs/install.log" 2>&1; then
    echo "IMAGING install FAIL ($(tail -n 3 "$RES/logs/install.log" | tr '\n' ' ' | cut -c1-300))"; exit 4
fi
"$VPY" -m pip list --disable-pip-version-check --format=freeze >> "$RES/logs/install.log" 2>&1
v=$("$VPY" -I -c "import mojolearn as ml; print(ml.vendor())" 2> "$RES/logs/vendor.log")
echo "IMAGING install ok, vendor ${v:-?} ($((SECONDS - t0))s)"
[ "$v" = cuda ] || { echo "IMAGING vendor is '${v:-?}', not cuda: the gpu column cannot run ($(tail -n 2 "$RES/logs/vendor.log" | tr '\n' ' '))"; exit 4; }

extra=()
[ -n "${IE_MODELS:-}" ] && extra+=(--models "$IE_MODELS")
[ "${IE_SERIAL:-0}" = 1 ] && extra+=(--serial)
"$VPY" -I "$HERE/run_mojolearn.py" --ref "$IE_REF_DIR" --out "$RES/imaging" --devices cpu,gpu \
    --timeout "${IE_TIMEOUT:-3600}" ${extra[@]+"${extra[@]}"} > "$RES/logs/imaging.log" 2>&1
rc=$?
kill "$sp" "$gp" 2> /dev/null; wait "$sp" "$gp" 2> /dev/null

grep -E '^IMAGING ' "$RES/logs/imaging.log" | cut -c1-240
echo "IMAGING busy cores $(busy_of "$RES/logs/imaging.busy") of $(alloc_cores); $((SECONDS - t0))s"
awk -F', *' '{if ($1 > m) m = $1; u += $2; n++} END {if (n) printf "IMAGING gpu memory.used max %d MB, utilisation mean %.0f%% (%d samples)\n", m, u / n, n; else print "IMAGING gpu not sampled"}' "$RES/logs/gpu.log"
printf 'imaging\t%s\t%s\t\t\tbusy cores %s of %s\n' "$rc" "$((SECONDS - t0))" "$(busy_of "$RES/logs/imaging.busy")" "$(alloc_cores)" > "$RES/steps.tsv"
echo "IMAGING done rc=$rc report=$RES/imaging/e2e_imaging_report.md"
exit "$rc"
