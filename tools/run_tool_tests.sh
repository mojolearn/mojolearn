#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
#
# tools/run_tool_tests.sh -- THE ONE TEST RUNNER: every test file of a suite in one command, on every core.
#
#   bash tools/run_tool_tests.sh [--suite tools|python] [file-or-glob ...]
#
# SUITES (lane w520-c1, 2026-12-20: C9 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md; tools/run_python_tests.py,
# a second per-file runner with its own inventory, worker count and logs, is folded in and deleted):
#   tools   (default) the tool tests, tools/test_*.py and tools/tests/test_*.py, each from a scrubbed environment (below)
#   python  the shipped Python adapter's tests, python_capi/tests/test_*.py (`pixi run -e test test-python`), run from
#           python_capi/ (its pyproject.toml holds the pytest settings) over the library in MOJOLEARN_LIB_DIR (default
#           build/capi of this checkout, tools/ops/capi_build.sh) with its runtime in MOJOLEARN_RUNTIME_LIB_DIR (default
#           the pixi environment's lib); the caller's MOJOLEARN_* settings are kept (MOJOLEARN_LIB_NAME names a column),
#           nothing is scrubbed. The installed-wheel form of this suite is the verify smoke's `tests` step
#           (tools/ops/wheel_verify_smoke.py cmd_tests, python_test_inventory.INSTALLED_BOOTSTRAP).
# A file that marks tests `pytest.mark.serial` runs after the parallel pass, alone (its tests must not share the machine).
#
# Parallel by file: one interpreter per test file, MOJOLEARN_TEST_WORKERS of them at a time (default: the cores this
# machine has, nproc / hw.ncpu). A file with test functions or TestCase classes (tools/python_test_inventory.py) runs
# under pytest (the repo's pixi `test` environment declares it); a module-style check (a test_*.py with no test
# function) runs as a script. tools/test_duration_report.py is a report tool, not a test, and is left out.
# The ten slowest units are printed after the counts.
# Prints pass / fail / error counts and every failing test name, writes one log per file under OUT, and exits 1 when
# anything failed (2 when no Python with pytest is found). Wired into nothing: run it by hand.
#
#   MOJOLEARN_TEST_PY       the interpreter (default: .pixi/envs/test/bin/python of this checkout or of the main
#                           checkout this worktree belongs to, else python3)
#   MOJOLEARN_TEST_WORKERS  parallel files (default: the core count)
#   MOJOLEARN_TOOL_TESTS_OUT  log dir (default ~/mojolearn-evidence/<tool-tests|python-tests>/<UTC time>; never
#                           /private/tmp)
#
# Every tool test (suite tools) starts from a scrubbed environment (lane fx-box-tooltests, 2026-11-20): once the three settings above are
# read, every exported MOJOLEARN_*, CPU_CHECK_*, CPU_CHECKS_*, CPC_* and NVC_* variable is unset, because a run
# started inside a box job inherited that job's MOJOLEARN_RESULTS_DIR, MOJOLEARN_PERSIST_TAG, MOJOLEARN_BOX_PERSIST,
# MOJOLEARN_PERSIST_RUNNER (tools/box_persist_run.sh) and CPU_CHECK_SHA / CPU_CHECK_SUITE (tools/cpu_central.sh
# check), and the tools under test took them for their own (test_cpu_central: the job script read the enclosing
# job's results dir and sha instead of printing usage). Each unit also starts with SIGINT and SIGQUIT at their
# defaults, as from a terminal or a GitHub step: a run started in the background by a non-interactive shell (`cmd &`,
# tools/ops/cpu_box_checks_job.sh) inherits both ignored, and neither bash nor Python can then take Ctrl-C.
# OUT/ENV.txt lists the scrubbed names and every skipped test with its reason; the summary prints them as the
# run's environment notes.
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 2
SUITE=tools
if [ "${1:-}" = --suite ]; then SUITE=${2:-}; shift 2 2> /dev/null || shift; fi
case "$SUITE" in
    tools) RUNS=tool-tests; LABEL=TOOL-TESTS ;;
    python) RUNS=python-tests; LABEL=PYTHON-TESTS ;;
    *) echo "run_tool_tests: --suite tools|python, not '$SUITE'" >&2; exit 2 ;;
esac

has_pytest() { [ -x "$1" ] && "$1" -c 'import pytest' > /dev/null 2>&1; }
PY=${MOJOLEARN_TEST_PY:-}
if [ -z "$PY" ]; then
    main=$(cd "$(git rev-parse --git-common-dir 2> /dev/null || echo .git)/.." 2> /dev/null && pwd)
    for c in "$ROOT/.pixi/envs/test/bin/python" "${main:-$ROOT}/.pixi/envs/test/bin/python" "$(command -v python3)"; do
        if has_pytest "$c"; then PY=$c; break; fi
    done
fi
if [ -z "$PY" ] || ! has_pytest "$PY"; then
    echo "run_tool_tests: no Python with pytest (pixi install -e test, or set MOJOLEARN_TEST_PY)" >&2
    exit 2
fi
CORES=$(nproc 2> /dev/null || sysctl -n hw.ncpu 2> /dev/null || echo 1)
WORKERS=${MOJOLEARN_TEST_WORKERS:-$CORES}
OUT=${MOJOLEARN_TOOL_TESTS_OUT:-$HOME/mojolearn-evidence/$RUNS/$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT/logs" || exit 2

SCRUBBED=()
if [ "$SUITE" = tools ]; then
    while IFS= read -r v; do
        case "$v" in
            MOJOLEARN_*|CPU_CHECK_*|CPU_CHECKS_*|CPC_*|NVC_*) SCRUBBED+=("$v"); unset "$v" ;;
        esac
    done < <(compgen -e)
else
    # the python suite tests the adapter over a built library: the caller's library settings are its input
    export MOJOLEARN_LIB_DIR=${MOJOLEARN_LIB_DIR:-$ROOT/build/capi}
    export MOJOLEARN_RUNTIME_LIB_DIR=${MOJOLEARN_RUNTIME_LIB_DIR:-$ROOT/.pixi/envs/default/lib}
fi
printf 'scrubbed\t%s\n' "${SCRUBBED[*]:-none}" > "$OUT/ENV.txt"
# A test that runs a board or verify path without naming its own summary directory would write a run summary into
# docs/measurements/latest/auto/ of THIS tree (tools/retain_run_summary.py falls back to the repository; 2026-11-26: a
# full run rewrote the four bench-board-*.json there). Every unit writes it under this run's output instead; the tests
# that check the summary set their own directory.
export MOJOLEARN_SUMMARY_REPO="$OUT/run-summary-repo"
mkdir -p "$MOJOLEARN_SUMMARY_REPO/.git" "$MOJOLEARN_SUMMARY_REPO/tools" || exit 2  # the shape retain_run_summary.py accepts

if [ $# -gt 0 ]; then FILES=("$@")
elif [ "$SUITE" = python ]; then FILES=(python_capi/tests/test_*.py)
else FILES=(tools/test_*.py tools/tests/test_*.py); fi
# kind<TAB>path per file: pytest (test functions / TestCase classes) or script (a module-style check)
WORKERS=$WORKERS OUT=$OUT "$PY" - "${FILES[@]}" > "$OUT/files.tsv" << 'EOF'
import os, sys
sys.path.insert(0, "tools")
from python_test_inventory import inventory
want = [os.path.normpath(p) for p in sys.argv[1:] if os.path.basename(p) != "test_duration_report.py"]
kinds = {}
for d in sorted({os.path.dirname(p) or "." for p in want}):
    s = inventory(d)
    for k, key in (("pytest", "pytest"), ("script", "gates")):
        for p in s[key]:
            kinds[os.path.normpath(str(p))] = k
# (lane verify-in-core, 2026-12-08: the by-test-id split existed only for tools/test_lane_select*.py, deleted with
# tools/lane_select.py; every unit is now one whole file.)
for p in want:
    print("%s\t%s" % (kinds.get(p, "pytest"), p))
EOF
NFILES=$(wc -l < "$OUT/files.tsv" | tr -d ' ')
echo "run_tool_tests: $NFILES units, $WORKERS workers of $CORES cores, $PY, logs $OUT"
echo "run_tool_tests: environment scrubbed of ${#SCRUBBED[@]} job variables: ${SCRUBBED[*]:-none}"

export PY OUT SUITE ROOT
dfl() {   # run "$@" with SIGINT and SIGQUIT at their defaults (an ignored disposition survives exec; bash cannot undo it)
    "$PY" -c 'import os, signal, sys
for s in (signal.SIGINT, signal.SIGQUIT):
    signal.signal(s, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}
one() {   # kind path: one file, its log, and one "rc kind path seconds" line in rc.txt
    local kind=$1 path=$2 log rc t0 run=$2 dir=$ROOT
    log="$OUT/logs/$(echo "$path" | tr '/' '.').log"
    t0=$(date +%s)
    if [ "$SUITE" = python ]; then   # from python_capi/ (its pyproject.toml holds the pytest settings)
        dir=$ROOT/python_capi
        case $path in /*) ;; *) run=$ROOT/$path ;; esac
    fi
    if [ "$kind" = pytest ]; then
        (cd "$dir" && dfl "$PY" -m pytest -q -p no:cacheprovider -p no:xdist -rfEs "$run") > "$log" 2>&1 < /dev/null; rc=$?
    else
        (cd "$dir" && dfl "$PY" "$run") > "$log" 2>&1 < /dev/null; rc=$?
    fi
    printf '%s\t%s\t%s\t%s\n' "$rc" "$kind" "$path" "$(( $(date +%s) - t0 ))" >> "$OUT/rc.txt"
}
export -f dfl one
: > "$OUT/rc.txt"
# the files that mark tests serial run after the parallel pass, one at a time (found by text, never imported)
: > "$OUT/parallel.tsv"
: > "$OUT/serial.tsv"
while IFS=$'\t' read -r kind path; do
    if grep -q 'pytest.mark.serial' "$path" 2> /dev/null; then
        printf '%s\t%s\n' "$kind" "$path" >> "$OUT/serial.tsv"
    else
        printf '%s\t%s\n' "$kind" "$path" >> "$OUT/parallel.tsv"
    fi
done < "$OUT/files.tsv"
start=$(date +%s)
[ ! -s "$OUT/parallel.tsv" ] || tr '\t' '\n' < "$OUT/parallel.tsv" | xargs -n 2 -P "$WORKERS" bash -c 'one "$0" "$1"'
[ ! -s "$OUT/serial.tsv" ] || tr '\t' '\n' < "$OUT/serial.tsv" | xargs -n 2 -P 1 bash -c 'one "$0" "$1"'
secs=$(( $(date +%s) - start ))

"$PY" - "$OUT" "$secs" "$LABEL" << 'EOF'
import os, re, sys
out, secs, label = sys.argv[1], sys.argv[2], sys.argv[3]
counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
bad_files, names, times, skips = [], [], [], []
for line in open(os.path.join(out, "rc.txt")):
    rc, kind, path, took = line.rstrip("\n").split("\t")
    times.append((float(took), path))
    log = os.path.join(out, "logs", path.replace("/", ".") + ".log")
    text = open(log, errors="replace").read() if os.path.exists(log) else ""
    if kind == "pytest":
        tail = (text.strip().splitlines() or [""])[-1]
        for n, w in re.findall(r"(\d+) (passed|failed|errors?|skipped)", tail):
            counts["errors" if w.startswith("error") else w] += int(n)
        hit = re.findall(r"^(?:FAILED|ERROR) (\S+)", text, re.M)
        names += hit
        skips += re.findall(r"^SKIPPED \[\d+\] (.+)$", text, re.M)
        if rc not in ("0", "5") and not hit:          # 5: nothing collected; any other rc without a name
            names.append("%s (rc %s, see %s)" % (path, rc, log))
        if rc not in ("0", "5"):
            bad_files.append(path)
    else:
        counts["passed" if rc == "0" else "failed"] += 1
        if rc != "0":
            bad_files.append(path)
            names.append("%s (script rc %s, see %s)" % (path, rc, log))
print(label + " passed=%(passed)d failed=%(failed)d errors=%(errors)d skipped=%(skipped)d" % counts
      + " files_failing=%d seconds=%s logs=%s" % (len(bad_files), secs, out))
for n in sorted(set(names)):
    print("  FAILED " + n)
# the environment notes: what was scrubbed and every skip with its reason (a skip is never counted as a pass)
with open(os.path.join(out, "ENV.txt"), "a") as fh:
    fh.writelines("skipped\t%s\n" % s for s in skips)
env_lines = open(os.path.join(out, "ENV.txt")).read().splitlines()
print("environment notes (%s):" % os.path.join(out, "ENV.txt"))
for line in env_lines:
    print("  " + line.replace("\t", ": ", 1))
print("slowest units (seconds):")
for took, path in sorted(times, reverse=True)[:10]:
    print("  %6.0f  %s" % (took, path))
with open(os.path.join(out, "SUMMARY.txt"), "w") as fh:
    fh.write("passed=%(passed)d failed=%(failed)d errors=%(errors)d skipped=%(skipped)d\n" % counts)
    fh.writelines("FAILED %s\n" % n for n in sorted(set(names)))
sys.exit(1 if bad_files else 0)
EOF
