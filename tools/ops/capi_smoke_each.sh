#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_smoke_each.sh LOGDIR: the C smoke, one PART per process (after tools/ops/capi_smoke.sh has built
# build/capi/capi_smoke_mojolearn_core): `base`, each estimator of capi/tests/conformance.cases (`est NAME`) and each
# family lane's cases (`fam2a` .. `fam2g`). A crash in one part then costs that part only; the whole-smoke run
# (tools/ops/capi_smoke.sh) stays the deciding test. The parts are independent processes of a small C program:
# they run MOJOLEARN_SMOKE_JOBS at a time (default 4 on the laptop: each loads the 50 MB library).
# Writes LOGDIR/<part>.log and LOGDIR/_rc.tsv (part, exit status, FAIL lines), prints the totals.
set -u
cd "$(dirname "$0")/../.."
out="$1"; mkdir -p "$out"; : > "$out/_rc.tsv"
bin="$PWD/build/capi/capi_smoke_mojolearn_core"
[ -x "$bin" ] || { echo "capi_smoke_each: $bin is missing: run tools/ops/capi_smoke.sh once (it compiles it)"; exit 1; }
# lane cases-one (2026-12-10): the names from capi/tests/conformance.cases (conformance.json is no file): every "name"
# entry (a `kname` token, then its `s<text>` value) of the member records (F, E, S, V: what conformance.json held) whose
# value is [A-Za-z0-9_]*, in file order, as the grep over the JSON took every "name": "X" of it
names=$(awk -F'\t' '$1 ~ /^[FESV]$/ { for (i = 2; i < NF; i++) if ($i == "kname" && $(i + 1) ~ /^s[A-Za-z0-9_]*$/) print substr($(i + 1), 2) }' \
    src/capi/tests/conformance.cases)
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
    # (lane thin2-core: the smoke reads capi/tests/conformance.cases from this working directory, or $MOJOLEARN_CASES)
    # (w7-audit: MOJOLEARN_VERIFY_STRICT, the release run's word for the verify part, passed in as capi_smoke.sh does)
    env -i PATH=/usr/bin:/bin ${MOJOLEARN_CASES:+MOJOLEARN_CASES=$MOJOLEARN_CASES} \
        MOJOLEARN_CASE_DIR="$MOJOLEARN_CASE_DIR" \
        ${MOJOLEARN_VERIFY_STRICT:+MOJOLEARN_VERIFY_STRICT=$MOJOLEARN_VERIFY_STRICT} "$bin" $part $arg > "$out/$tag.log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\n' "$tag" "$rc" "$(grep -c FAIL "$out/$tag.log")" >> "$out/_rc.tsv"
}
export -f one; export bin out
# pass 3 (lane P3-W1): `abi9`, ABI 9's wiring (capi/tests/smoke_p3w1.h); the wave-1 member lanes' parts join this list;
# `w1b` (lane P3-W1B): text labels, the length and two-call protocols, a missing required y (capi/tests/smoke_p3w1b.h)
# pass 3 wave 1 (wired by lane W1C-CAPI): one part per member lane (capi/tests/smoke_p3<lane>.h; `save` is lane S1's
# model files, `digest` lane M-DIGEST's) and `abi10`, ABI 10's own entries (capi/tests/smoke_w1c.h)
# (p3xnb, p3select and p1b are gone: their checks are member cases p3xnb_*, p3select_*, p1b_*, lanes conv-a / conv-b)
wave1="p3svm p3nb p3mix p3fcst p3mani p3xdec p3gp p3mlpseq save p3prep p3gbdt p3split p3trees p3nbr p3xcl digest abi10"
# pass 3, the second batch (wired by lane W2-CAPI): one part per lane (p3sv_audit is N-SURV's audit cases alone; p3surv
# runs them too) and `abi11`, ABI 11's own entries (capi/tests/smoke_w2c.h)
wave2="p3hdb p3vote p3boost p3search p3surv p3sv_audit p3seqss p3mixbayes p3nlme p3geo p3rand p3fcstx p3prophet"
wave2="$wave2 p3autoarima p3graph p3sigspec abi11 metasave lent"
# ABI 12 (lane CORE-VERIFY): `verify`, the verify inside the core (capi/tests/smoke_verify.h); its output is the report
# tools/ops/gen_verify_table.py --record reads (the "capi_smoke: verify ..." lines)
wave2="$wave2 verify"
# wave 2 of "everything behind the C interface" (lane wire-core2's list, wired by wire-gen2): the second-wave lanes'
# smoke parts (capi/tests/smoke_lack_b3.h, smoke_p3nn2a.h, smoke_p3nncnn.h, smoke_p3nnscvi.h; smoke_p3nngraph.h and
# smoke_lack_b2.h are gone: their checks are member cases, lanes csmoke2-c and cases2)
wave2="$wave2 lack_b3 p3nn2a p3nncnn p3nnscvi"
# lane integ2: wave 1 of "everything behind the C interface" (lane wire-core's parts, missing from this list until now:
# the list must equal capi_smoke.c's PARTS) and the second wave's parts
wave2="$wave2 p3nn1 p3nn3 p3nn2b p3lm1 p3lm2 p3lm3 p1c misc_b sparse lacka lack_b causal"
wave2="$wave2 misc_b2 p3nn1b p3nn2b2 p3lm3c p1c2 p3nngraph2 sparse2 misca2"
# the move lanes (lane wire5-core, interface version 14): core-params' part (recipe-core's smoke_recipe.h is gone: its
# verify_recipe checks are member cases with function calls, lane cases2)
wave2="$wave2 core_params"
# lane wire6: the per-call notice channel, the conformal hold
wave2="$wave2 wire6"
# lane verify-forms (2026-12-08): the late parts capi_smoke.c's PARTS already held (genfix4, genfix5) but this list did
# not, and lane coverage's index base part (capi/tests/smoke_index_base.h)
wave2="$wave2 dist_optim dist_train seq_dtypes index_base"
# lane verify-in-core round 3 (forms-c's ask): the caller-owned device array refused where the library cannot read it
wave2="$wave2 device_array"
# lane cases-m / cases2: the adapters-thin part and the member cases (the M records of conformance.cases)
wave2="$wave2 adapters_thin member"
{ echo "base"; for n in $names; do echo "est $n"; done; for l in a b c d e f g; do echo "fam2$l"; done; echo "abi9";
  echo "w1b"; for p in $wave1; do echo "$p"; done; for p in $wave2; do echo "$p"; done; } \
    | xargs -P "${MOJOLEARN_SMOKE_JOBS:-4}" -L 1 bash -c 'one "$0" "${1:-}"'
total=$(wc -l < "$out/_rc.tsv" | tr -d ' ')
clean=$(awk -F'\t' '$2 == 0 && $3 == 0' "$out/_rc.tsv" | wc -l | tr -d ' ')
crashed=$(awk -F'\t' '$2 > 1' "$out/_rc.tsv" | wc -l | tr -d ' ')
echo "capi_smoke_each: $total parts, $clean clean, $crashed crashed, $((total - clean - crashed)) with failures"
