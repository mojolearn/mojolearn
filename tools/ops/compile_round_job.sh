#!/usr/bin/env bash
# The compile round's build step on the CPU box (orchestrator only; run from the tree to build): the split C library,
# then the single C library with the owned host math stage.
# ONE BUILD AT A TIME (lane cicd-eval, 2026-12-10): this job ran the two side by side until `mojo build` segfaulted
# (rc=139) on different units in two builds that ran beside other builds, while a build alone (1,239 s) did not
# (WAITING_ON 0e). The two builds now run one after the other, each under the box's build lock
# (${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock, the lock tools/ops/capi_release_build_job.sh and
# tools/ops/cpu_box_checks_job.sh take), so no other job's compile runs beside them either.
# PARALLEL PLAN: the split build runs its units side by side across the cores up to the memory (capi_split.py). The
# single library is ONE `mojo build`, serial by nature (one compiler process): while it runs the box's other cores are
# idle, which is the price of one build at a time until the crash is understood (the ask for Modular, if it recurs
# alone). The generated sources are written once, by the split build's generate step; the single build passes
# --no-generate.
set -uo pipefail
O=${1:?results directory}; mkdir -p "$O"
LOCK=${CPU_CHECKS_HOME:-/root/cpu-checks}/build.lock
mkdir -p "$(dirname "$LOCK")"
S=$(date +%s); flock "$LOCK" pixi run bash tools/ops/capi_build.sh --split --out-dir build/capi-split > "$O/split.log" 2>&1
echo "SPLIT rc=$? secs=$(( $(date +%s) - S ))" > "$O/split.done"
S=$(date +%s); flock "$LOCK" pixi run bash tools/ops/capi_build.sh --no-generate --out-dir build/capi-single > "$O/single.log" 2>&1
echo "SINGLE rc=$? secs=$(( $(date +%s) - S ))" > "$O/single.done"
cat "$O/split.done" "$O/single.done"
# THE ADAPTERS' OWN TESTS over the single library (lane cicd-eval; tools/ops/adapter_tests_job.sh: every adapter at once,
# reporting unless AT_BLOCKING=1); COMPILE_ROUND_ADAPTERS=0 skips them
if [ "${COMPILE_ROUND_ADAPTERS:-1}" = 1 ] && grep -q '^SINGLE rc=0 ' "$O/single.done"; then
    MOJOLEARN_RESULTS_DIR="$O/adapters" AT_LIB_DIR="$PWD/build/capi-single" bash tools/ops/adapter_tests_job.sh \
        > "$O/adapters.log" 2>&1
    echo "ADAPTERS rc=$? $(sed -n 3p "$O/adapters/SUMMARY.md" 2> /dev/null)"
fi
