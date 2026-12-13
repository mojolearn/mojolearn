#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_gpu_gate_job.sh -- THE GPU GATE of a release candidate (lane old-python-release, 2026-12-08): the exact
# candidate wheels (the C library's columns and the Python adapter over them) installed on a GPU box, every column of
# that vendor run through the core verify. Launched by tools/release_capi.py gate-nvidia (tools/nvidia_central.sh submit)
# or gate-amd (tools/do_amd_steward.sh run); results persist to R2 from the box (tools/box_persist_run.sh).
#
#   env CAPI_CANDIDATE_TAG  the GitHub release holding the candidate wheels and SHA256SUMS (tools/release_capi.py
#                           candidate); every file is checked against SHA256SUMS before it is installed
#       CAPI_COLUMNS        comma list of core library names to verify (mojolearn_core_sm_89_identical, ...)
#       CAPI_VERIFY         full (default: every lane, the release's one verification) or quick
#       CAPI_REPO           owner/name (default mojolearn/mojolearn)
#       CAPI_EXPECT_AUTO    the library the installed package must choose with no MOJOLEARN_LIB_NAME on this box
#
# Results ($MOJOLEARN_RESULTS_DIR): SUMMARY.md (line 3 "result: green | red: ..."), downloads.txt, smoke/smoke.json and
# smoke/verify-<column>.json (the core verify's report per column: per-lane digest and ns), box.txt (GPU, driver).
# What becomes the column's record is lane verify-in-core's (tools/release_capi.py admit reads these reports).
#
# PARALLEL PLAN: the columns of one GPU run one after another (tools/ops/capi_wheel.py smoke: they share the device);
# the downloads run at once. Serial by nature otherwise (one venv): the box is the vendor's held GPU box, not rented for
# this job's cores.
set -u
RES=${MOJOLEARN_RESULTS_DIR:?capi_gpu_gate_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
TAG=${CAPI_CANDIDATE_TAG:?CAPI_CANDIDATE_TAG (the candidate GitHub release)}
COLUMNS=${CAPI_COLUMNS:?CAPI_COLUMNS (comma list of core library names)}
VERIFY=${CAPI_VERIFY:-full}
REPO=${CAPI_REPO:-mojolearn/mojolearn}
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$RES/dist" "$RES/smoke"
say() { echo "[$(date -u +%H:%M:%S) capi-gpu-gate] $*"; }
{ nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null || rocm-smi --showproductname 2> /dev/null | head -n 5
  echo "host $(hostname)"; } > "$RES/box.txt"
URL="https://github.com/$REPO/releases/download/$TAG"
curl -fsSL -o "$RES/dist/SHA256SUMS" "$URL/SHA256SUMS" || { say "no SHA256SUMS in $TAG"; exit 2; }
fail=0
while read -r sum name; do
    [ -n "$name" ] || continue
    case "$name" in *manylinux*) ;; *) continue ;; esac   # the Linux wheels only
    ( curl -fsSL -o "$RES/dist/$name" "$URL/$name" && echo "$sum  $RES/dist/$name" | sha256sum -c --quiet ) \
        >> "$RES/downloads.txt" 2>&1 || { echo "FAILED $name" >> "$RES/downloads.txt"; touch "$RES/download-failed"; } &
done < "$RES/dist/SHA256SUMS"
wait
[ -f "$RES/download-failed" ] && { say "a download failed or did not match SHA256SUMS ($RES/downloads.txt)"; fail=1; }
cols=()
IFS=, read -ra CS <<< "$COLUMNS"
# an identical column is verified; a fast column is imported only (fast is never compared against references)
for c in "${CS[@]}"; do case "$c" in *_fast) cols+=(--import-column "$c") ;; *) cols+=(--column "$c") ;; esac; done
PY=$(command -v python3)
[ -x "$TREE/.pixi/envs/default/bin/python3" ] && PY="$TREE/.pixi/envs/default/bin/python3"
if [ "$fail" = 0 ]; then
    extra=(--verify-must-pass); [ "$VERIFY" = full ] && extra+=(--full)
    # the library choice with no MOJOLEARN_LIB_NAME (adapters/select/mojolearn_select.c): this box's GPU library
    [ -n "${CAPI_EXPECT_AUTO:-}" ] && extra+=(--expect-auto "$CAPI_EXPECT_AUTO")
    "$PY" "$TREE/tools/ops/capi_wheel.py" smoke --python "$PY" --wheels "$RES/dist" --out "$RES/smoke" "${cols[@]}" \
        "${extra[@]}" > "$RES/smoke.log" 2>&1 || fail=1
fi
# the wheels themselves stay on the box (they are the candidate's, held in its GitHub release); the reports persist
rm -f "$RES"/dist/*.whl
rm -rf "$RES/smoke/venv"
{
    echo "# CPU box checks $TAG suite capi-gpu-gate"
    echo
    echo "columns: $COLUMNS verify: $VERIFY"
    [ "$fail" = 0 ] && echo "result: green" || echo "result: red: $(tail -n 3 "$RES/smoke.log" 2> /dev/null | tr '\n' ' ' | cut -c1-200)"
    echo
    cat "$RES/box.txt"
} > "$RES/SUMMARY.md"
cat "$RES/SUMMARY.md"
exit $fail
