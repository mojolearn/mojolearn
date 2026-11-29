#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/e2e/pharmacometrics/job.sh -- THE PHARMACOMETRICS END-TO-END COMPARISON of a built wheel on a box (lane
# pmx-e2e-1, 2026-11-29; Andrew: the family has never produced "a fit compared with NONMEM or nlmixr2 on a published
# dataset"). Installs the build's wheels in a fresh venv, runs tools/e2e/pharmacometrics/run_compare.py (every
# published fit the estimator can express, on the CPU and, with the GPU wheel, on the GPU; the NM-TRAN reader on every
# control stream) and persists e2e_pharmacometrics_report.md / .json. Test tooling: it records no identity column
# and no reference; it compares our estimates with published numbers only.
#
#   tools/nvidia_central.sh submit <lane> --cap 30 --results box-out/pmxe2e-<sha12> \
#       --env E2E_WHEEL_DIR=/root/pc-in/<sha12>/nvidia --env E2E_PMX_DIR=/root/pc-in/pmx-e2e tools/e2e/pharmacometrics/job.sh
# E2E_PMX_DIR names the staged directory of the published data sets and control streams (data/*.csv, ctl/*.ctl:
# third-party material, never in the repository; their sources are listed in data/README.md and ctl/README.md),
# staged once per box the way the imaging job stages its reference directory:
#   tar -C ~/mojolearn-evidence/e2e-20261129/pharmacometrics -cf - data ctl | ssh $T 'mkdir -p /root/pc-in/pmx-e2e && tar -C /root/pc-in/pmx-e2e -xf -'
# The job checks it in preflight and exports it as MOJOLEARN_E2E_PMX_DIR for run_compare.py (loaders.py DATA, CTL).
# (a CPU box: E2E_WHEEL_DIR holding the core wheel alone runs the CPU column only.) E2E_WHEEL_DIR holds one
# mojolearn_core-*.whl and optionally one mojolearn_nvidia-*.whl, as `tools/ops/measure_candidate.py stage nvidia`
# leaves them; the lane tree must be the build's commit (the fixtures and the comparison come from it).
# Optional: E2E_SEEDS (SAEM runs per case for the Monte Carlo error, default 5), E2E_GPU_WORKERS (GPU fits at once,
# default 4), E2E_DEVICES (auto | cpu | cpu,gpu; default auto).
#
# PARALLEL PLAN (AGENTS.md hard rules: 100 percent of rented CPU, parallel by default): every fit (case x device x
# seed, 72 with the GPU column) and every control stream is its own process; CPU fits run the allocation's cores at
# once (MOJOLEARN_ALLOC_CORES from export_alloc), GPU fits E2E_GPU_WORKERS at once beside them; each CPU fit spreads
# its subjects over the cores too. The job prints busy cores of the allocation (15 s sampler).
#
# ESTIMATE (unmeasured): the data sets are 12 to 59 subjects; a FOCEI fit is seconds, a SAEM fit (300 to 550
# iterations, up to 3 chains) under a minute; install about 2 minutes. About 5 to 10 minutes in all on the 14-core
# L40S pod; the first run's `wall seconds` replaces this.
#
# Output: $MOJOLEARN_RESULTS_DIR/e2e_pharmacometrics_report.md and .json (copied up from e2e/), e2e/logs/ (one log
# per fit), logs/install.log, logs/compare.log, and lines `PMXE2E ...` on stdout. Exit: run_compare.py's (0 every row
# inside its tolerance, 2 a row OUTSIDE, 1 a fit failed), 4 when the inputs are refused before anything ran, 5 when
# the install failed.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../.." && pwd)"
OPS="$REPO/tools/ops"
. "$OPS/tree_commit.sh"

e2e_wheels() { ls "${E2E_WHEEL_DIR:-/nonexistent}"/mojolearn_core-*.whl "${E2E_WHEEL_DIR:-/nonexistent}"/mojolearn_nvidia-*.whl 2> /dev/null; }
e2e_preflight() {   # PREFLIGHT lines; 0 when the job would start, 4 otherwise
    local fails=0 ncore
    pf_fail() { echo "PREFLIGHT FAIL $*"; fails=$(( fails + 1 )); }
    if [ -z "${E2E_WHEEL_DIR:-}" ]; then pf_fail "E2E_WHEEL_DIR is not set (the staged wheel dir of the build)"
    elif [ ! -d "$E2E_WHEEL_DIR" ]; then pf_fail "E2E_WHEEL_DIR $E2E_WHEEL_DIR: no such directory on the box"
    else
        ncore=$(ls "$E2E_WHEEL_DIR"/mojolearn_core-*.whl 2> /dev/null | grep -c .)
        if [ "$ncore" -eq 1 ]; then echo "PREFLIGHT ok wheels in $E2E_WHEEL_DIR: $(e2e_wheels | xargs -n 1 basename | tr '\n' ' ')"
        else pf_fail "E2E_WHEEL_DIR $E2E_WHEEL_DIR holds $ncore core wheels (exactly one is needed)"; fi
        while read -r verdict rest; do
            if [ "$verdict" = MATCH ]; then echo "PREFLIGHT ok wheel $rest"
            else pf_fail "$rest (sync the lane tree to the build's commit)"; fi
        done < <(wheels_match_tree "$REPO" $(e2e_wheels))
    fi
    if [ -z "${E2E_PMX_DIR:-}" ]; then pf_fail "E2E_PMX_DIR is not set (the staged published data and streams, /root/pc-in/pmx-e2e)"
    elif [ ! -d "$E2E_PMX_DIR/data" ] || [ ! -d "$E2E_PMX_DIR/ctl" ]; then
        pf_fail "E2E_PMX_DIR $E2E_PMX_DIR has no data/ and ctl/ (stage ~/mojolearn-evidence/e2e-20261129/pharmacometrics/{data,ctl})"
    else echo "PREFLIGHT ok published inputs $E2E_PMX_DIR ($(ls "$E2E_PMX_DIR"/data/*.csv 2> /dev/null | grep -c .) data sets, $(ls "$E2E_PMX_DIR"/ctl/*.ctl 2> /dev/null | grep -c .) streams)"; fi
    [ -f "$HERE/run_compare.py" ] || pf_fail "no tools/e2e/pharmacometrics/run_compare.py in $REPO"
    [ -n "${MOJOLEARN_RESULTS_DIR:-}" ] || pf_fail "MOJOLEARN_RESULTS_DIR is not set"
    [ "$fails" -eq 0 ] && return 0 || return 4
}
if [ "${1:-}" = --preflight ]; then e2e_preflight; exit $?; fi

RES="${MOJOLEARN_RESULTS_DIR:?job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}"
mkdir -p "$RES/logs" && RES="$(cd "$RES" && pwd)"
pf=$(e2e_preflight); prc=$?
printf '%s\n' "$pf" | sed 's/^PREFLIGHT/PMXE2E preflight/'
[ "$prc" -eq 0 ] || { echo "PMXE2E inputs refused; nothing ran"; exit 4; }
. "$OPS/box_cores_lib.sh"
export_alloc
echo "PMXE2E allocation: $(alloc_cores) core(s) of $(nproc) visible, $(( $(alloc_mem_kb) / 1048576 )) GiB available"
command -v nvidia-smi > /dev/null 2>&1 && echo "PMXE2E gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2> /dev/null | head -n 1)"

# the venv lives outside the results dir (it is uploaded to R2) and goes when the job ends
SCRATCH="$(mktemp -d "${TMPDIR:-/root}/pmxe2e-XXXXXX")"
sp=$(busy_sampler "$RES/logs/compare.busy" 15)
trap 'kill "$sp" 2> /dev/null; rm -rf "$SCRATCH"' EXIT
t0=$SECONDS

VENV="$SCRATCH/venv"; VPY="$VENV/bin/python"
# shellcheck disable=SC2046
python3 -m venv --clear "$VENV" > "$RES/logs/install.log" 2>&1 \
    && "$VPY" -m pip install --disable-pip-version-check --no-input -q --no-cache-dir $(e2e_wheels) numpy \
        >> "$RES/logs/install.log" 2>&1 \
    && "$VPY" -I -c "import mojolearn as ml; print('mojolearn', ml.__version__, 'vendor', ml.vendor())" \
        >> "$RES/logs/install.log" 2>&1
irc=$?
echo "PMXE2E install rc=$irc $(tail -n 1 "$RES/logs/install.log" | cut -c1-200)"
if [ "$irc" -ne 0 ]; then
    kill "$sp" 2> /dev/null
    printf 'install\t%s\t%s\n' "$irc" "$((SECONDS - t0))" > "$RES/steps.tsv"
    exit 5
fi

# the comparison runs from the tree (its fixtures), with the installed wheel; its own script dir is the tree's
MOJOLEARN_E2E_PMX_DIR="$E2E_PMX_DIR" SOURCE_COMMIT="$(tree_commit "$REPO")" "$VPY" "$HERE/run_compare.py" --out "$RES/e2e" \
    --devices "${E2E_DEVICES:-auto}" --seeds "${E2E_SEEDS:-5}" --gpu-workers "${E2E_GPU_WORKERS:-4}" \
    > "$RES/logs/compare.log" 2>&1
rc=$?
kill "$sp" 2> /dev/null; wait "$sp" 2> /dev/null
grep -E '^PMXE2E (parallel plan|rows|failed)' "$RES/logs/compare.log" | cut -c1-240
grep -c '^PMXE2E unit .* FAILED' "$RES/logs/compare.log" | sed 's/^/PMXE2E units failed: /'
for ext in md json; do
    cp "$RES/e2e/e2e_pharmacometrics_report.$ext" "$RES/" 2> /dev/null || echo "PMXE2E no report .$ext written"
done
echo "PMXE2E busy cores $(busy_of "$RES/logs/compare.busy") of $(alloc_cores); $((SECONDS - t0))s"
printf 'compare\t%s\t%s\t\t\tbusy cores %s of %s\n' "$rc" "$((SECONDS - t0))" "$(busy_of "$RES/logs/compare.busy")" \
    "$(alloc_cores)" > "$RES/steps.tsv"
echo "PMXE2E done rc=$rc report=$RES/e2e_pharmacometrics_report.md"
exit "$rc"
