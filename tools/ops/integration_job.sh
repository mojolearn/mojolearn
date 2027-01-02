#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# THE INTEGRATION JOB, ONCE A BATCH OF MERGED LANES (orchestrator only, from the integration worktree; it pushes):
# generators, the verify table, the adapters, the library budget, one commit of what they wrote, then the fault-patch check,
# the merge checks and the method coverage; then the push, ONLY when every one of them passed.
#
#     bash tools/ops/integration_job.sh <round name> "<commit message tail>"
#
# Logs: ${INTEGRATION_LOGS:-~/mojolearn-evidence/first-runs-092/join-r52}/<round name>/<step>.log; the merge checks' in mc/.
#
# A STEP THAT FAILS STOPS THE PUSH (audit of lane w1462, 2027-01-02). The script this replaces lived outside the repository
# and pushed when gen_core_header, a schema generator without a RULE ZERO line, the parameter / residency / gradient
# generators, the words check, gen_adapters, core_reach or the method coverage had failed: it printed their status, or
# dropped it, and its last condition read four of them. Here one function runs every step and keeps every failure. The steps
# after a failure still run, each with its log, so that one round shows everything; a step that would only read what a failed
# one did not write is not run and counts as failed. The last lines name each failure, and the exit status is 0 only when
# everything passed and the push did.
#
# SERIAL BY NATURE: each generator reads what the one before it wrote, the patch check reads the commit, and the laptop runs
# one heavy job at a time; the long steps use the machine's cores themselves.
set -u
[ $# -eq 2 ] && [ -n "$1" ] || { echo "usage: bash tools/ops/integration_job.sh <round name> \"<commit message tail>\"" >&2; exit 2; }
cd "$(dirname "$0")/../.." || exit 2
BRANCH=$(git symbolic-ref --short HEAD) || { echo "integration_job: no branch is checked out here" >&2; exit 2; }
[ "$BRANCH" != main ] || { echo "integration_job: this is main: it runs on the integration branch" >&2; exit 2; }
D=${INTEGRATION_LOGS:-$HOME/mojolearn-evidence/first-runs-092/join-r52}/$1
mkdir -p "$D/mc" || exit 2
rm -f "$D/words_refused.txt"

FAILED=()
# step <name> <command ...>: the command's own exit status, its output in <name>.log
step() {
    local name=$1 rc
    shift
    nice -n 5 "$@" > "$D/$name.log" 2>&1
    rc=$?
    echo "$name rc=$rc :: $(tail -n 1 "$D/$name.log" | cut -c1-250)"
    [ "$rc" = 0 ] || FAILED+=("$name (exit $rc)")
    return "$rc"
}

step gen_core_header python3 tools/ops/gen_core_header.py
schemas=1
step gen_member_schema python3 tools/ops/gen_member_schema.py || schemas=0
step gen_function_schema python3 tools/ops/gen_function_schema.py || schemas=0
refused=$(cat "$D/gen_member_schema.log" "$D/gen_function_schema.log" | grep -c "RULE ZERO")
if [ "$refused" != 0 ]; then
    schemas=0
    FAILED+=("the schema generators ($refused RULE ZERO lines)")
    grep -h "RULE ZERO" "$D/gen_member_schema.log" "$D/gen_function_schema.log" | sort -u | cut -c1-260 | head -n 12
fi
if [ "$schemas" = 1 ]; then
    step gen_parameter_tests python3 tools/ops/gen_parameter_tests.py
    step gen_residency_tests python3 tools/ops/gen_residency_tests.py
    step gen_gradient_why python3 tools/ops/gen_gradient_checks.py --why "$D/gradient_why.tsv"
    step gen_gradient_checks python3 tools/ops/gen_gradient_checks.py
else
    FAILED+=("gen_parameter_tests, gen_residency_tests, gen_gradient_checks (not run: the schema generators failed)")
fi
# the property tests (the composition tests among them) are generated before the words check and the verify table read them
# (round regen149: the table refused because property_gen_composed.json had never been written)
step gen_property_tests python3 tools/ops/gen_property_tests.py
# (with --list the check writes its refusals and exits 0 whatever they are: the list decides)
step words python3 tools/ops/check_verify_test_words.py --list "$D/words_refused.txt"
if [ -s "$D/words_refused.txt" ]; then
    FAILED+=("words ($(grep -c . "$D/words_refused.txt") refused)")
    cut -c1-200 "$D/words_refused.txt" | head -n 12
fi
step gen_verify_table python3 tools/ops/gen_verify_table.py
step gen_adapters python3 tools/ops/gen_adapters.py
step core_reach python3 tools/ops/core_reach.py --budget write
# the commit is made after a failure too: the patch check reads the commit, and nothing leaves this machine without the push
record() {
    git add -A || return 1
    git diff --cached --quiet && return 0
    git commit -q -m "$1"
}
record "regenerated: schemas, conformance cases, the verify table and the adapters, with $2" > "$D/commit.log" 2>&1 \
    || { FAILED+=("the commit ($D/commit.log)"); tail -n 3 "$D/commit.log" | cut -c1-250; }
git log -1 --format=%h
step patches python3 tools/sabotage_patches_apply_check.py \
    || grep -E "SABPATCH (FAIL|LANENAME|COLUMNS)" "$D/patches.log" | grep -v -E "FAIL [0-9]+ of" | sort -u | cut -c1-200 | head -n 14
step merge_checks bash tools/ops/merge_checks.sh "$D/mc" || grep -E "rc=[1-9]" "$D/merge_checks.log" | cut -c1-60
step method_coverage python3 tools/ops/check_verify_coverage.py --methods --tsv "$D/method_coverage.tsv"
grep -m 1 'rows of' "$D/method_coverage.log" | cut -c1-250

if [ ${#FAILED[@]} = 0 ]; then
    git push -q origin "$BRANCH" > "$D/push.log" 2>&1
    rc=$?
    echo "push rc=$rc"
    if [ "$rc" != 0 ]; then
        FAILED+=("the push (exit $rc)")
        grep -E "REFUSED|error:" "$D/push.log" | sort -u | cut -c1-200 | head -n 5
    fi
else
    echo "push SKIPPED"
fi
if [ ${#FAILED[@]} = 0 ]; then
    echo "INTEGRATION JOB RESULT: PASS, $BRANCH pushed ($D)"
    exit 0
fi
for what in "${FAILED[@]}"; do echo "FAILED $what"; done
echo "INTEGRATION JOB RESULT: FAIL, ${#FAILED[@]} failed ($D)"
exit 1
