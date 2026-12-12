#!/bin/bash
# tools/ops/native_checks_steps.sh <step> -- THE STEP BODIES OF .github/workflows/native-checks.yml, in one script that
# the workflow and the rented CPU box (tools/ops/cpu_box_checks_job.sh, tools/cpu_central.sh check) both call, so the
# check logic has one copy (lane fx-cpu-box-checks, 2026-11-19; before, the bodies were inline YAML and the parse body
# the workflow env PARSE_GROUP_SH).
#
# Run it with the checkout UNDER TEST as the working directory, from whichever tree holds this script: on GitHub the
# workflow's own commit (checked out sparse at .wf/, github.workflow_sha), on the box the box's tools tree. So the
# workflow on main still runs on any older ref it checks out, as the inline PARSE_GROUP_SH did.
#
#   plan          IN_SUITE all|checks, IN_FILTER, IN_COLUMN (IN_FILTER_FILE: only the names it lists; build and link
#                 read it too) -> plan.json planned.txt in the working directory; the job
#                 outputs (count, matrix, sha) go to $GITHUB_OUTPUT when it is set
#   build         IN_COLUMN; writes NC_OUT (default out)/{results,logs} and NC_BIN (default bin)/ts/<name> for every
#                 TestSuite check file of the column (tools/ops/native_testsuite.sh build: group programs, then the
#                 linked checks unless NC_LINK_IN_BUILD=0)
#   link          IN_COLUMN; the linked checks alone (native_testsuite.sh link: the files importing mojo_api, linked
#                 against MOJOLEARN_LIB_DIR's library, no core compiled in, no build lock needed); row link-<column>
#   shard         TASKS (check names), IN_TIMEOUT, IN_COLUMN; runs NC_BIN/ts/<name> once per name into NC_OUT
#   summary       SOURCE_SHA; MERGED (default merged) holds results/ and planned.txt -> SUMMARY.md, REPORT.txt
# $GITHUB_STEP_SUMMARY is appended to when it is set.
#
# (The parse steps, parse-group and verdict, and the host-parse / device-parse / apple-parse suites elaborated the old
# Python package's merged binding groups, bindings/merged_build.sh through tools/merged_bindings.py and
# tools/ops/apple_fast_check.py; they went with those bindings, old-python-core r3, held at 59f6732427.)
step=${1:-}
GH_SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}

step_plan() {
    set -euo pipefail
    case "$IN_SUITE" in
        all|checks) ;;
        host-parse|apple-parse) echo "suite $IN_SUITE parsed the old Python package's merged binding groups, deleted with them (old-python-core r3); the suites are all and checks" >&2; exit 2 ;;
        *) echo "suite must be all or checks" >&2; exit 2 ;;
    esac
    # IN_FILTER_FILE (the per-change tier's selection, tools/ops/check_tiers.py): only the checks it names
    python3 tools/ops/native_checks_report.py plan --column "$IN_COLUMN" --filter "$IN_FILTER" \
        ${IN_FILTER_FILE:+--filter-file "$IN_FILTER_FILE"} --tasks-out planned.txt > plan.json
    local o=${GITHUB_OUTPUT:-/dev/null}
    echo "count=$(python3 -c 'import json;print(json.load(open("plan.json"))["count"])')" >> "$o"
    echo "matrix=$(python3 -c 'import json;print(json.dumps(json.load(open("plan.json"))["matrix"]))')" >> "$o"
    echo "sha=$(git rev-parse HEAD)" >> "$o"
    python3 -c 'import json;p=json.load(open("plan.json"));print(p["count"],"checks in",p["shards"],"shards")'
}

step_build() {
    set +e -u
    local out=${NC_OUT:-out} bindir=${NC_BIN:-bin}
    mkdir -p "$out/results" "$out/logs" "$bindir"
    pixi run mojo --version > "$out/compiler-version.log" 2>&1
    start=$(date +%s)
    # Every native check is a TestSuite file (docs/plans/TESTSUITE_CONVERSION.md; the registry and its one
    # run_<column> program are gone, lane ts-build 2026-11-22): tools/ops/native_testsuite.sh build compiles the
    # column's files as group programs and prepares what they need itself (generated sources, fixture packs, the
    # column's defines, the wheel's x86-64-v3 baseline: without it the shards that land on an older runner trapped on
    # their first instruction, run 43722561124). A file that fails to compile is its own red row; this row is red
    # only when the build could not start (rc 2).
    bash tools/ops/native_testsuite.sh build "$IN_COLUMN" "$bindir" "$out" > "$out/logs/build-$IN_COLUMN.log" 2>&1
    rc=$?
    tail -n 1 "$out/logs/build-$IN_COLUMN.log"
    python3 tools/ops/native_checks_report.py result "build-$IN_COLUMN" --log "$out/logs/build-$IN_COLUMN.log" \
        --rc "$rc" --seconds "$(( $(date +%s) - start ))" --out-dir "$out/results"
    echo "build rc=$rc"
    exit "$rc"
}

step_link() {
    set +e -u
    local out=${NC_OUT:-out} bindir=${NC_BIN:-bin}
    mkdir -p "$out/results" "$out/logs" "$bindir"
    start=$(date +%s)
    bash tools/ops/native_testsuite.sh link "$IN_COLUMN" "$bindir" "$out" > "$out/logs/link-$IN_COLUMN.log" 2>&1
    rc=$?
    tail -n 1 "$out/logs/link-$IN_COLUMN.log"
    python3 tools/ops/native_checks_report.py result "link-$IN_COLUMN" --log "$out/logs/link-$IN_COLUMN.log" \
        --rc "$rc" --seconds "$(( $(date +%s) - start ))" --out-dir "$out/results"
    echo "link rc=$rc"
    exit "$rc"
}

step_shard() {
    set +e -u  # GitHub's default bash runs with -e: a failing check must not end the shard
    local out=${NC_OUT:-out} bindir=${NC_BIN:-bin}
    mkdir -p "$out/results" "$out/logs"
    # fixture cases are tracked as one archive each (tools/fixture_packs.py): recreate their directories
    if [ -f tools/fixture_packs.py ]; then python3 tools/fixture_packs.py unpack > /dev/null; fi
    for name in $TASKS; do
        # each check is a TestSuite file with its own binary (tools/ops/native_testsuite.sh run writes its result,
        # a red MISSING-binary row for a name that is not one)
        IN_TIMEOUT="${IN_TIMEOUT:-900}" bash tools/ops/native_testsuite.sh run "$IN_COLUMN" "$bindir" "$out" "$name"
    done
    exit 0
}

step_summary() {
    set +e -u
    local merged=${MERGED:-merged}
    printf 'source: %s\n' "${SOURCE_SHA:-unknown}" > notes.txt
    [ -z "${SUMMARY_NOTES:-}" ] || cat "$SUMMARY_NOTES" >> notes.txt
    python3 tools/ops/native_checks_report.py summary "$merged/results" --planned "$merged/planned.txt" \
        --notes notes.txt --out SUMMARY.md
    rc=$?
    cat SUMMARY.md >> "$GH_SUMMARY"
    python3 tools/ops/native_checks_report.py report "$merged/results" > REPORT.txt || true
    head -n 60 REPORT.txt
    exit "$rc"
}

case "$step" in
    plan) step_plan ;;
    build) step_build ;;
    link) step_link ;;
    shard) step_shard ;;
    summary) step_summary ;;
    parse-group|verdict) echo "native_checks_steps: $step parsed the old Python package's merged binding groups, deleted with them (old-python-core r3)" >&2; exit 2 ;;
    *) sed -n 2,24p "$0"; exit 2 ;;
esac
