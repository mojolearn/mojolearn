#!/usr/bin/env bash
# Supplemental release checks on the exact installed Linux wheel. The rental
# controller bounds this whole script, including the existing surface gate.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The identity-only `qualify-identity` mode (tools/release_identity_installed.sh) and the old-package lane columns
# (mojolearn._identity_break, tools/classical_host_gate.py UMAP saved-model replay) are deleted with the old Python
# verify (at 838ad63a2e). Identity is the release's one core verify, every lane on every column
# (tools/ops/core_verify_column.sh); this script keeps the installed surface and verifier-CLI checks.
[[ $# = 7 && $1 = qualify-release-linux3 ]] || { echo 'Expected qualify-release-linux3 WHEEL SHA VENDOR OUT PROOFS ARCH' >&2; exit 2; }
WHEEL=$(realpath "$2")
VENDOR=$4
OUT=$(realpath -m "$5")
ARCH=$7
case "$VENDOR/$ARCH" in
    cuda/sm_90a | cuda/sm_89 | hip/gfx942) ;;
    *) echo 'Unsupported release device column' >&2; exit 2 ;;
esac
# Both the existing gate and the supplemental processes inherit this cap.
cores=$(python3 -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:2])))')
taskset -pc "$cores" $$
export MOJOLEARN_BUILD_JOBS=1 MOJOLEARN_CPU_THREADS=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_THREAD_LIMIT=1 OMP_MAX_ACTIVE_LEVELS=1 BLIS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
bash "$ROOT/tools/release_linux_surface_qualification.sh" "$@"
# A supplemental failure must invalidate the successful surface marker too.
printf '1\n' > "$OUT/exit_code"
VPY="$OUT/venv/bin/python"
# The installed harness runs outside the checkout. Carry the exact archived
# tools/source commit explicitly; an absent witness must still refuse.
if [[ -s "$ROOT/commit.txt" ]]; then
    MOJOLEARN_COMMIT=$(cat "$ROOT/commit.txt")
else
    MOJOLEARN_COMMIT=$(git -C "$ROOT" rev-parse HEAD)
fi
[[ "$MOJOLEARN_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid qualification commit witness' >&2; exit 2; }
export MOJOLEARN_COMMIT
# Saved-model gates use their own provenance variable; archived source has no
# .git directory from which to recover it.
export MOJOLEARN_GATE_COMMIT="$MOJOLEARN_COMMIT"
cd "$OUT"
# The two-GPU checks (--multi-gpu-devices) ran deleted old-verify tools; qualify_verifier_wheel.py refuses the option.
timeout -k 10 900 "$VPY" "$ROOT/tools/qualify_verifier_wheel.py" "$WHEEL" \
    --python "$VPY" --expected-source-commit "$MOJOLEARN_COMMIT" \
    --output "$OUT/verifier-cli" > "$OUT/verifier-cli.log" 2>&1
printf '0\n' > "$OUT/exit_code"
