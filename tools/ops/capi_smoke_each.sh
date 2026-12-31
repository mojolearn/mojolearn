#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_smoke_each.sh LOGDIR: the C smoke, one PART per process (after tools/ops/capi_smoke.sh has built
# build/capi/capi_smoke_mojolearn_core): `base`, each estimator of capi/tests/conformance.d (`est NAME`) and each
# family lane's cases (`fam2a` .. `fam2g`). A crash in one part then costs that part only; the whole-smoke run
# (tools/ops/capi_smoke.sh) stays the deciding test. The parts are independent processes of a small C program:
# they run MOJOLEARN_SMOKE_JOBS at a time (default 4 on the laptop: each loads the 50 MB library).
# Writes LOGDIR/<part>.log and LOGDIR/_rc.tsv (part, exit status, FAIL lines), prints the totals.
set -u
cd "$(dirname "$0")/../.."
out="$1"; mkdir -p "$out"; : > "$out/_rc.tsv"
bin="$PWD/build/capi/capi_smoke_mojolearn_core"
[ -x "$bin" ] || { echo "capi_smoke_each: $bin is missing: run tools/ops/capi_smoke.sh once (it compiles it)"; exit 1; }
# lane cases-one (2026-12-10): the names from capi/tests/conformance.d (conformance.json is no file), read whole by the
# one reader (tools/ops/conformance_cases.py --text): every "name"
# entry (a `kname` token, then its `s<text>` value) of the member records (F, E, S, V: what conformance.json held) whose
# value is [A-Za-z0-9_]*, in the cases' order, as the grep over the JSON took every "name": "X" of it
names=$(set -o pipefail; python3 tools/ops/conformance_cases.py --text | awk -F'\t' '$1 ~ /^[FESV]$/ { for (i = 2; i < NF; i++) if ($i == "kname" && $(i + 1) ~ /^s[A-Za-z0-9_]*$/) print substr($(i + 1), 2) }') \
    || { echo "capi_smoke_each: the conformance cases do not read: python3 tools/ops/conformance_cases.py says why"; exit 1; }
# (2026-12-15: the member cases' files under {case_dir} start from an empty directory each run, as in
# tools/ops/capi_smoke.sh; a MOJOLEARN_CASE_DIR the caller gives is used as given)
if [ -z "${MOJOLEARN_CASE_DIR:-}" ]; then
    MOJOLEARN_CASE_DIR="$PWD/build/capi/case_scratch_each"
    rm -rf "$MOJOLEARN_CASE_DIR"
    mkdir -p "$MOJOLEARN_CASE_DIR"
fi
export MOJOLEARN_CASE_DIR
one() {
    part="$1"; arg="${2:-}"; tag="${arg:-$part}"
    # (lane thin2-core: the smoke reads capi/tests/conformance.d from this working directory, or $MOJOLEARN_CASES)
    # (w7-audit: MOJOLEARN_VERIFY_STRICT, the release run's word for the verify part, passed in as capi_smoke.sh does)
    # (lane w679: each part its own case directory and TMPDIR: parts run side by side and two never meet in a file)
    mkdir -p "$MOJOLEARN_CASE_DIR/$tag/tmp"
    env -i PATH=/usr/bin:/bin ${MOJOLEARN_CASES:+MOJOLEARN_CASES=$MOJOLEARN_CASES} \
        MOJOLEARN_CASE_DIR="$MOJOLEARN_CASE_DIR/$tag" TMPDIR="$MOJOLEARN_CASE_DIR/$tag/tmp" \
        ${MOJOLEARN_VERIFY_STRICT:+MOJOLEARN_VERIFY_STRICT=$MOJOLEARN_VERIFY_STRICT} "$bin" $part $arg > "$out/$tag.log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\n' "$tag" "$rc" "$(grep -c FAIL "$out/$tag.log")" >> "$out/_rc.tsv"
}
export -f one; export bin out
# THE PARTS FROM THE PROGRAM ITSELF (lane w679): `capi_smoke --parts` lists every part of the whole run (capi_smoke.c
# main, the one list); `est` is run here one estimator a process (`est NAME`, the crash isolation this script is for).
# Was a hand-kept copy of the list, which had lost `core_asks` (in capi_smoke.c's PARTS, never run here); p3sv_audit,
# a subset of p3surv, is no part of the whole run and is not run apart any more
parts=$(env -i PATH=/usr/bin:/bin "$bin" --parts) || { echo "capi_smoke_each: $bin --parts failed"; exit 1; }
{ for p in $parts; do
      if [ "$p" = est ]; then for n in $names; do echo "est $n"; done; else echo "$p"; fi
  done; } \
    | xargs -P "${MOJOLEARN_SMOKE_JOBS:-4}" -L 1 bash -c 'one "$0" "${1:-}"'
total=$(wc -l < "$out/_rc.tsv" | tr -d ' ')
clean=$(awk -F'\t' '$2 == 0 && $3 == 0' "$out/_rc.tsv" | wc -l | tr -d ' ')
crashed=$(awk -F'\t' '$2 > 1' "$out/_rc.tsv" | wc -l | tr -d ' ')
echo "capi_smoke_each: $total parts, $clean clean, $crashed crashed, $((total - clean - crashed)) with failures"
