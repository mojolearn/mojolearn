#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE TIME OF EVERY CORE VERIFY TEST OF ONE COLUMN, AND THE TESTS OVER THE BUDGET (lane fixtures-fast, 2026-12-08;
Andrew: "make sure the next fixtures for verify are small and fast so it is a quicker process"; lane w644,
2026-12-23: "time verify runs").

WHAT THIS FILE IS (lane w1352, 2026-12-31). It is run by every column (tools/ops/core_verify_column.sh, its slow step),
so it is in every column's carry key (tools/release_tool/base.py COLUMN_RUNNER: hashed whole) and a change of it runs
every unit of every column again. It therefore holds only what a column's run reads:

    the budget       core/verify_documents.mojo VERIFY_TEST_BUDGET_NS, read from its one line (`budget_ns`)
    the times        of a verify report: the C smoke's timed "verify lane ... ms <t>" lines, or verify --json's cells'
                     "ns" (`read_times`)
    the listing      python3 tools/ops/verify_fixture_cost.py --times REPORT [--slow [MS]] [--top K]
                     the K slowest tests (default 20), the total, and with --slow one OVER BUDGET line per test over MS
                     milliseconds (default the one budget: 10 s a test) and exit 4 when one is (a signal: the release
                     columns record and print it, never fail on it: slow is not broken; shrink the fixture, never drop
                     the test)

THE DECLARED COST of a test (its arrays, iteration counts, fits, the score, the flags, the per-unit report, the rates
measured from a column's times) is tools/ops/verify_cost_model.py, which is in NO key: until lane w1352 it was this
file's, so a correction of an estimate, which decides no verdict, ran every verify test of every column again. Every
other way of calling this file runs that one, and every name that was this file's is still answered here from it
(`__getattr__`), so the commands and the callers are the ones they were:

    python3 tools/ops/verify_fixture_cost.py                     every test's declared cost; rc 1 on a flag
    python3 tools/ops/verify_fixture_cost.py --units             per unit: tests, fits, distinct fits, work
    python3 tools/ops/verify_fixture_cost.py --since c85d1d7162  only tests added or changed since that commit
    python3 tools/ops/verify_fixture_cost.py --times REPORT --slow --declared
                                                                 the listing with each test's declared row, the rates
                                                                 measured from the report and the UNEXPLAINED tests

The column's own listing imports nothing of the cost model (tools/tests/test_verify_fixture_cost.py holds it to that:
what a column's run reads is what its key holds).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = Path(__file__).resolve().parents[2]

#: a timed lane line of the C smoke's verify part (capi/tests/smoke_verify.h; " ms <t>" since lane fixtures-fast round 2)
TIMED_LINE = re.compile(r"capi_smoke: verify lane (\S+) kind (\d+) outcome \S+ digest \S+ expected \S+ ms ([0-9.]+)")


def _model():
    """tools/ops/verify_cost_model.py (module note THE DECLARED COST), imported when it is asked for and never by a
    column's own listing."""
    import verify_cost_model
    return verify_cost_model


def __getattr__(name):
    """A name that moved to the cost model with lane w1352 (score_lane, rows_for, summary, schema_defaults, STOPPED,
    ...), answered from it: the callers and the tests of this file read them where they did."""
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        return getattr(_model(), name)
    except AttributeError:
        raise AttributeError("module 'verify_fixture_cost' has no attribute %r (nor has verify_cost_model)"
                             % name) from None


def read_times(path):
    """{lane id: milliseconds} from a verify report: the C smoke's output (its timed "verify lane" lines) or the
    `verify --json` evidence document (its cells' "ns")."""
    text = Path(path).read_text(errors="replace")
    times = {}
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            for cell in doc.get("cells") or []:
                if isinstance(cell, dict) and isinstance(cell.get("ns"), int) and isinstance(cell.get("lane"), str):
                    prefix = "function:" if cell.get("kind") == 1 else "estimator:"
                    times[prefix + cell["lane"]] = cell["ns"] / 1.0e6
            return times
    for name, kind, ms in TIMED_LINE.findall(text):
        times[("function:" if kind == "1" else "estimator:") + name] = float(ms)
    return times


def timed_lines(rows, times, top, line=None, declared=True):
    """The `top` slowest lanes by measured time. DECLARED (the cost model's listing): each with its declared cost row
    (`rows`, written by LINE, the cost model's `row_line`), and a lane of the report the table no longer has listed by
    time alone and said so. Not DECLARED (a column's own listing): the time and the lane."""
    by_lane = {r["lane"]: r for r in rows}
    if declared and by_lane and line is None:
        line = _model().row_line
    out = []
    for lane, ms in sorted(times.items(), key=lambda kv: -kv[1])[:top]:
        r = by_lane.get(lane)
        if not declared:
            out.append("%10.3f ms  %s" % (ms, lane))
        elif r is None:
            out.append("%10.3f ms  %s (not in this table)" % (ms, lane))
        else:
            out.append("%10.3f ms  %s" % (ms, line(r)))
    total = sum(times.values())
    out.append("verify_fixture_cost --times: %d timed lanes, %.3f ms in all (each lane's own clock)" % (
        len(times), total))
    return out


#: lane verify-in-core (2026-12-08; Andrew: "if there are verification runs that are taking lots of time we are addressing
#: those fixtures and fixing those verification tests"): the per-lane budget of `--slow`, in ms, and the exit code a lane
#: over it gives (4: apart from a fixture flag's 1 and argparse's 2; both together give 5). Lane w644 (Andrew,
#: 2026-12-23): the budget is THE one copy, core/verify_documents.mojo VERIFY_TEST_BUDGET_NS, read from its one line by
#: `budget_ns` below (10 s a test on the slowest device); was this tool's own 2000 ms, a second copy. Audit w644a: the
#: reader lives HERE, in the column runner (tools/release_tool/base.py COLUMN_RUNNER), and tools/ops/verify_times.py
#: (the times files, read after a run) takes it from here: verify_times.py is then read by no column's run and is in no
#: key, so a change to how times are written re-runs nothing (the lane's first form had this tool import verify_times,
#: which put the times writer into every column's key)
BUDGET_SOURCE = Path("src") / "core" / "verify_documents.mojo"
_BUDGET_LINE = re.compile(r"^comptime VERIFY_TEST_BUDGET_NS = (\d+)\s*$", re.M)


def budget_ns(repo: Path = REPO) -> int:
    """VERIFY_TEST_BUDGET_NS of core/verify_documents.mojo, read from its one line (a missing line is an error: the
    budget is never assumed)."""
    path = Path(repo) / BUDGET_SOURCE
    m = _BUDGET_LINE.search(path.read_text())
    if not m:
        raise ValueError("%s holds no `comptime VERIFY_TEST_BUDGET_NS = <ns>` line" % path)
    return int(m.group(1))


BUDGET_NS = budget_ns()
SLOW_MS = BUDGET_NS / 1e6
RC_SLOW = 4


def slow_lines(rows, times, budget_ms, line=None, declared=True):
    """One OVER BUDGET line per timed lane over `budget_ms`, slowest first. DECLARED: each with its declared cost row
    (what to shrink; `timed_lines`). Lane w644: the word of the core's report and tools/ops/verify_times.py (was
    "SLOW")."""
    by_lane = {r["lane"]: r for r in rows}
    if declared and by_lane and line is None:
        line = _model().row_line
    out = []
    for lane, ms in sorted(times.items(), key=lambda kv: -kv[1]):
        if ms <= budget_ms:
            break
        r = by_lane.get(lane)
        said = lane if not declared else line(r) if r is not None else lane + " (not in this table)"
        out.append("OVER BUDGET %10.3f ms > %g ms  %s" % (ms, budget_ms, said))
    return out


def main(argv=None):
    """A column's own listing (`--times REPORT [--slow [MS]] [--top K]` and no other word), from the report alone; any
    other call is the cost model's (module note)."""
    words = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--times", default="")
    ap.add_argument("--slow", type=float, nargs="?", const=SLOW_MS, default=None)
    ap.add_argument("--top", type=int, default=0)
    args, rest = ap.parse_known_args(words)
    if not args.times or rest:
        return _model().main(words)
    times = read_times(args.times)
    for text in timed_lines([], times, args.top or 20, declared=False):
        print(text)
    slow = []
    if args.slow is not None:
        slow = slow_lines([], times, args.slow, declared=False)
        for text in slow:
            print(text)
        print("verify_fixture_cost --slow: %d lanes over %g ms (of %d timed)" % (len(slow), args.slow, len(times)))
    print("verify_fixture_cost: each test's declared cost, the measured rates and the tests its fixture does not "
          "explain: python3 tools/ops/verify_fixture_cost.py --times %s --slow --declared" % args.times)
    # the exit code: RC_SLOW a lane over the --slow budget (a fixture flag's bit 1 is the cost model's)
    return RC_SLOW if slow else 0


if __name__ == "__main__":
    sys.exit(main())
