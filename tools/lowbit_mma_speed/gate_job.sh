#!/bin/bash
# tools/lowbit_mma_speed/gate_job.sh -- lane/lowbit-mma-speed, one of the
# lane's two gates on one box. Each phase has its own exit code and EXPECTED
# verdict in status.tsv; a later phase runs even when an earlier one fails.
# The arms that must FAIL are patches, listed in tools/identity_lanes/
# int15.checks and run by the fault runner, not here.
#
#   bash tools/lowbit_mma_speed/gate_job.sh quant
#     quant                 pixi run check-quantize-int8-par
#                           EXPECTED exit 0: the parallel quantizer's codes
#                           and exponents are the host's and the reference
#                           device quantizer's, on both blocks.
#   Runs on every column.
#
#   bash tools/lowbit_mma_speed/gate_job.sh unit
#     unit                  pixi run check-gemm-int8-mma-tuned
#                           EXPECTED exit 0: every tuned plan == the
#                           reference unit plan == the flat plan == the host
#                           oracle, quantized fixtures and planted cases.
#     unit-unstated         ...-unstated: no launch states an alignment,
#                           so every staging load is the byte path.
#                           EXPECTED exit 0, the same bits.
#   Runs on a column that has the integer matrix unit (NVIDIA, AMD). On any
#   other it is NOT RUN, which is not a pass.
#
#   bash tools/lowbit_mma_speed/gate_job.sh pieces
#     pieces                pixi run check-gemm-int8-pieces-tuned
#                           EXPECTED exit 0: FOUR PRODUCTS, ONE STAGING; the
#                           three Int32 sums of every plan == the reference
#                           device plan's == the host's.
#   Runs on a column that has the integer matrix unit.
#
#   bash tools/lowbit_mma_speed/gate_job.sh amd     (lane/lowbit-amd-tuned)
#     amd                   gemm/checks/gemm_int8_mma_amd_check.mojo: every
#                           plan of gemm/checks/gemm_int8_mma_amd.mojo, one
#                           product and four, == the reference unit plan ==
#                           the flat plan == the host. EXPECTED exit 0.
#     amd-unstated          -D MOJOLEARN_INT8_TUNED_UNSTATED=1: every load
#                           the byte path. EXPECTED exit 0, the same bits.
#   Runs on AMD only. On any other column it is NOT RUN, which is not a pass.
#
# Writes <results>/<box>/gate_<which>/ and prints the logs' gate lines, so a
# steward's stdout carries them home.
set -u
cd "$(dirname "$0")/../.." || exit 9
WHICH=${1:-}
case "$WHICH" in
    quant|unit|pieces|amd) ;;
    *) echo "gate_job.sh quant|unit|pieces|amd" >&2; exit 2 ;;
esac
BOX=${MOJOLEARN_LOWBIT_BOX:-$(hostname -s)}
OUT="$PWD/${MOJOLEARN_LOWBIT_RESULTS:-bench/results/lowbit_mma_speed}/$BOX/gate_$WHICH"
rm -rf "$OUT"
mkdir -p "$OUT"
export PATH="$HOME/.pixi/bin:$PATH"
. tools/lowbit_mma_speed/box_env.sh
if [ "$WHICH" != quant ] && [ "$(uname -s)" = Darwin ]; then
    echo "gate_job: box=$BOX is an Apple box; it has no integer matrix unit. NOT RUN, which is not a pass." | tee "$OUT/gate.txt"
    exit 3
fi
{
    echo "box=$BOX gate=$WHICH"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    # On a patch-synced tree (the shared NVIDIA pods) HEAD is the merge base
    # and the lane's commit lies over it as a patch; on a steward's worktree
    # HEAD is the submitted commit.
    echo "tree_head=$(git rev-parse HEAD 2>/dev/null) dirty_files=$(git status --porcelain 2>/dev/null | grep -c .)"
    box_describe
} > "$OUT/gate.txt"
red=0
run() {
    _name=$1
    _want=$2
    shift 2
    _t0=$(date +%s)
    "$@" > "$OUT/$_name.log" 2>&1
    _code=$?
    _held=no
    if [ "$_want" = pass ] && [ "$_code" -eq 0 ]; then _held=yes; fi
    printf '%s\t%s\t%s\texpected=%s\theld=%s\n' "$_name" "$_code" "$(( $(date +%s) - _t0 ))s" "$_want" "$_held" >> "$OUT/status.tsv"
    [ "$_held" = yes ] || red=1
    return "$_code"
}
must_pass() {
    if ! grep -q "^ok $2" "$OUT/$1.log" 2>/dev/null; then
        echo "reach: $1 did not pass $2" >> "$OUT/gate.txt"
        red=1
    fi
}
amd_check() {
    # The AMD gate is run by its path: lane/lowbit-amd-tuned adds no task.
    pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -D MOJOLEARN_NUMERIC_IDENTICAL=1 "$@" -I src -I . src/gemm/checks/gemm_int8_mma_amd_check.mojo
}
AMD_PRODUCT_GATES="check_amd_plans_match_reference_flat_oracle check_amd_planted_worst_cases check_amd_minus_128_piece"
AMD_SUM_GATES="check_amd_pieces_match_flat_and_host check_amd_pieces_planted_worst_cases"
if [ "$WHICH" = amd ]; then
    PHASES="amd amd-unstated"
    if ! { command -v rocm-smi > /dev/null 2>&1 || command -v amd-smi > /dev/null 2>&1; }; then
        echo "gate_job: box=$BOX is not an AMD box. NOT RUN, which is not a pass." | tee -a "$OUT/gate.txt"
        exit 3
    fi
    run amd pass amd_check
    for g in $AMD_PRODUCT_GATES $AMD_SUM_GATES check_amd_dispatch_is_batch_invariant check_amd_pieces_refuses_above_its_bound; do
        must_pass amd "$g"
    done
    run amd-unstated pass amd_check -D MOJOLEARN_INT8_TUNED_UNSTATED=1 -D MOJOLEARN_INT8_AMD_TRACE=1
    for g in $AMD_PRODUCT_GATES $AMD_SUM_GATES check_amd_dispatch_is_batch_invariant; do
        must_pass amd-unstated "$g"
    done
elif [ "$WHICH" = quant ]; then
    PHASES="quant"
    run quant pass pixi run check-quantize-int8-par
    must_pass quant check_par_quantizer_matches
    must_pass quant check_par_quantizer_feeds_the_product
elif [ "$WHICH" = pieces ]; then
    PHASES="pieces"
    run pieces pass pixi run check-gemm-int8-pieces-tuned
    must_pass pieces check_pieces_plans_match_flat_and_host
    must_pass pieces check_pieces_planted_worst_cases
    must_pass pieces check_pieces_refuses_above_its_bound
else
    PHASES="unit unit-unstated"
    # The decode kernel (and its quantizer in the launch) is NVIDIA's only.
    NV=0
    if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1; then NV=1; fi
    run unit pass pixi run check-gemm-int8-mma-tuned
    must_pass unit check_tuned_plans_match_reference_flat_oracle
    must_pass unit check_tuned_planted_worst_cases
    must_pass unit check_tuned_dispatch_is_batch_invariant
    [ "$NV" -eq 1 ] && must_pass unit check_decode_quant_in_launch
    run unit-unstated pass pixi run check-gemm-int8-mma-tuned-unstated
    must_pass unit-unstated check_tuned_plans_match_reference_flat_oracle
    must_pass unit-unstated check_tuned_planted_worst_cases
fi
{
    echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [ "$red" -eq 0 ]; then
        echo "verdict=GREEN every expected outcome held (see status.tsv)"
    else
        echo "verdict=RED an expected outcome did not hold (see status.tsv and the reach lines above)"
    fi
} >> "$OUT/gate.txt"
cat "$OUT/status.tsv" "$OUT/gate.txt"
for f in $PHASES; do
    echo "== $f.log"
    # every line but the clean cases' ok lines
    grep -v -E '^   ok ' "$OUT/$f.log" | tail -120
    # and, of a log whose differing cases are more than its tail holds, the
    # gate lines and the counts, which are the verdict
    if [ "$(grep -c -v -E '^   ok ' "$OUT/$f.log")" -gt 120 ]; then
        echo "== $f.log, gate lines"
        grep -E '^(ok |!! GATE FAILED|== )|cases, [0-9]+ failed' "$OUT/$f.log"
    fi
done
echo "gate_job: box=$BOX gate=$WHICH red=$red"
exit "$red"
