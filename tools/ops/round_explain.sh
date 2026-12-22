#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# tools/ops/round_explain.sh <sha> <last box job's results dir> [cores] -- THE PLAN BEFORE A BOX IS RENTED (lane w679,
# 2026-12-23; Andrew, forwarding an analysis of round six: "Report the expected and actual time by stage"; "changing one
# estimator rebuilds its affected library, recompiles only affected test programs and runs only invalidated checks").
# Run by the orchestrator on the laptop, in a checkout at <sha>, before `tools/cpu_central.sh up`; compiles nothing,
# runs no check, rents nothing. It prints, from tools/ops/compile_sched.py plan --explain:
#   EXPLAIN library <target> <mode> <library>: compile|fetch: why   (tools/ops/unit_store.py decide: the change since
#        the last box job's commit reaches its staged closure, or R2 lacks the store key it had there; else fetch)
#   EXPLAIN programs <target>: the program sets the run list needs, an upper bound (each is taken by its key on the box)
#   EXPLAIN tests run / carried: the rows that run with their cause (stale since <sha>, missing, failed before, reached by
#        the change) and the rows carried, by their key or by the built library's bytes
#   EXPLAIN stages: each stage's expected end; EXPLAIN wall: about N min on <cores> cores; the PLAN lines and CAP
# The box job prints the same stages table with the actual ends beside in its SUMMARY.md (compile_sched.py stages).
#
# Inputs: the last box job's results (tools/box_persist.py fetch, e.g. ~/mojolearn-evidence/.../results-*/00): its
# store-keys/ (THE STORE KEYS RECORD of each library build), verdict-table/keys.tsv and table/ (the evidence that job
# left), compile_history.tsv, compile-costs.tsv (or ts-cache/compile-costs.tsv), plan_staging_s. The R2 listing of the
# library store is made here with this Mac's credentials (tools/bincache_leg.sh plan, as every submit makes it); without
# credentials every library reads "no R2 listing" and counts as compiled.
# Why no keys of the box are computed here: a library's store key and a check's verdict key hold the box's flags, C
# compiler, linker, glibc and the compiler binary's bytes, which this Mac does not have. What is decided here is what
# CHANGED since the last box job (one reading of a change: tools/ops/check_tiers.py units_since and select) and what the
# stores still hold of what that job recorded; the box decides every library, program and row again by its own keys.
# Parallel: the stagings (one per column) use every core of the walk (core_reach); the columns run one after the other
# (the laptop's one-heavy-job rule). POSIX sh.
set -u
SHA=${1:-}; LAST=${2:-}; CORES=${3:-32}
[ -n "$SHA" ] && [ -n "$LAST" ] || { echo "usage: round_explain.sh <sha> <last box job's results dir> [cores]" >&2; exit 2; }
[ -d "$LAST" ] || { echo "round_explain: no directory $LAST" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT" || exit 2
HEAD=$(git rev-parse HEAD 2> /dev/null)
SHA=$(git rev-parse "$SHA" 2> /dev/null) || { echo "round_explain: $1 is no commit here" >&2; exit 2; }
[ "$HEAD" = "$SHA" ] || { echo "round_explain: this checkout is at $HEAD, not $SHA: check out the commit first" >&2; exit 2; }
OUT=${ROUND_EXPLAIN_OUT:-$HOME/mojolearn-evidence/round-explain/$(printf '%.10s' "$SHA")}
mkdir -p "$OUT/ev" "$OUT/tiers"
say() { echo "[round-explain] $*"; }

# the sources a build writes (the stagings read them)
bash tools/ops/write_build_sources.sh round_explain > "$OUT/build-sources.log" 2>&1 \
    || { say "the build-written sources failed ($OUT/build-sources.log)"; exit 2; }

# THE R2 LISTING of the library store (no PUT is used; the one slot expires with the map)
MAP=""
if sh tools/bincache_leg.sh plan --namespace lib --partition split/linux-x86_64 --image round_explain \
        --leg-id "explain-$(date -u +%Y%m%dT%H%M%SZ)" --slots 1 --max-get 4000 --expires 900 \
        > "$OUT/lib-urls.tsv" 2> "$OUT/lib-urls.err" && grep -q '^#namespace	lib$' "$OUT/lib-urls.tsv"; then
    MAP=$OUT/lib-urls.tsv
    say "R2 lists $(grep -c '^get' "$MAP") library store keys"
else
    say "no R2 listing ($(tail -n 1 "$OUT/lib-urls.err" 2> /dev/null)): every library counts as compiled"
fi

# each library build of the round: fetch or compile, and why
DECIDE=""
for col in host:identical sm_80:fast gfx942:fast; do
    t=${col%%:*}; m=${col#*:}
    python3 tools/ops/unit_store.py decide --target "$t" --mode "$m" --sha "$SHA" \
        --record "$LAST/store-keys/$t-$m.json" ${MAP:+--map "$MAP"} --out "$OUT/decide-$t-$m.tsv" \
        > "$OUT/decide-$t-$m.log" 2>&1 || say "decide $t $m failed ($OUT/decide-$t-$m.log): its libraries count as compiled"
    DECIDE="$DECIDE --decide $t:$m:$OUT/decide-$t-$m.tsv"
done

# the tests: the rows the last job left unproven (its keys against the table it wrote), and the checks the change since
# its commit reaches (their keys moved)
LAST_SHA=$(sed -n '1s/^# [^ ]* sha \([0-9a-f]\{40\}\) .*$/\1/p' "$LAST/verdict-table/keys.tsv" 2> /dev/null)
[ -n "$LAST_SHA" ] || LAST_SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("commit",""))' \
    "$LAST/store-keys/host-identical.json" 2> /dev/null)
TESTS_S=0; EVIDENCE=""; REACHED=""
if [ -s "$LAST/verdict-table/keys.tsv" ] && [ -d "$LAST/verdict-table/table" ]; then
    python3 tools/ops/verdict_table.py plan --keys "$LAST/verdict-table/keys.tsv" --table "$LAST/verdict-table/table" \
        --out "$OUT/ev" --cores "$CORES" --adapters all --units all > "$OUT/evidence-plan.log" 2>&1 \
        && EVIDENCE="--evidence-dir $OUT/ev"
    TESTS_S=$(sed -n 's/^EVIDENCE seconds \([0-9]*\)$/\1/p' "$OUT/evidence-plan.log" | tail -n 1)
else
    say "no evidence of the last job ($LAST/verdict-table): the tests are not explained"
fi
if [ -n "$LAST_SHA" ] && python3 tools/ops/check_tiers.py select --sha "$SHA" --since "$LAST_SHA" --tier affected \
        --column cpu --out "$OUT/tiers" > "$OUT/select.log" 2>&1; then
    REACHED="--reached $OUT/tiers/native.txt"
else
    say "no selection since the last job (${LAST_SHA:-no commit}; $OUT/select.log): only its unproven rows are counted"
fi

RECORD=""
for f in "$LAST/compile-costs.tsv" "$LAST/ts-cache/compile-costs.tsv"; do [ -s "$f" ] && { RECORD="--record $f"; break; }; done
STAGING=""
if read -r _pre staging _rest < "$LAST/plan_staging_s" 2> /dev/null && [ -n "${staging:-}" ]; then STAGING="--staging-s $staging"; fi
HISTORY=""
[ -s "$LAST/compile_history.tsv" ] && HISTORY="--history $LAST/compile_history.tsv --only"

say "compile_sched.py plan --explain (saved in $OUT/explain.txt)"
# shellcheck disable=SC2086
python3 tools/ops/compile_sched.py plan --explain --cores "$CORES" --build host:identical:0 --build sm_80:fast:2 \
    --build gfx942:fast:2 $DECIDE $HISTORY $RECORD $STAGING --tests-s "${TESTS_S:-0}" $EVIDENCE $REACHED \
    --reached-why "the change since ${LAST_SHA:-the last job} reaches it (check_tiers.py select)" \
    | tee "$OUT/explain.txt"
