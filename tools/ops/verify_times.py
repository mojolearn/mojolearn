#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE VERIFY TIMES: every verify run's per-test wall time, written beside that column's results (lane w644, Andrew
2026-12-23: "are we timing verify runs. add to agents.md to time verify runs and fix fixtures where verify runs take too
long. fixtures should be light light light only what is needed to test it is bitwise identical"; AGENTS.md
"Verification has light fixtures").

WHERE A TIME IS TAKEN. In the core, around each test's run only: two clock reads in core/verify_run.mojo `_outcome_of`
(`perf_counter_ns` before and after `_outcome_run`; a rider's around its digested call, `_call_riders` /
`_function_riders`; a pool lane's model round trip adds its own two reads, `verify_run_roundtrip`), nothing per row or
element. The time is `VerifyOutcome.ns`, reported as the field "ns" of the C report (core/core_verify.mojo, read by
the C runner, src/capi/tests/smoke_verify.h `verify_report_read`, which prints "verify lane ... ms <t>" per test) and
of each cell of the evidence document (core/verify_documents.mojo `evidence_document`, the column document of
tools/ops/core_verify_column.sh). In a pool the clock also holds the test's wait for a device or process lock, so a GPU
column's times are an upper bound on the test's own work.

WHERE IT IS WRITTEN (latest only, overwritten; tab-separated: test, unit, seconds, verdict; slowest first):
  docs/tests/latest/verify-times.tsv               the CPU column's verify rows of the evidence table (the verify smoke
                                                   and, at the release tier, every `verify cpu/<unit>` row), from their
                                                   logs' timed lines, by the same `write` that writes verdicts.tsv
                                                   (tools/ops/verdict_table.py write_latest)
  docs/tests/latest/release/core-verify/<column>.times.tsv   each release column's (cpu, the Arm CPU column, metal,
                                                   cuda, hip), from the column's evidence document, by the record step
                                                   that writes <column>.json.gz (verdict_table.py ITEMS, `times:`)
  (no file of the column's run: tools/ops/core_verify_column.sh is in every column's key and the harness digest, so the
  times are read from its core-verify.json after the run, here; audit w644a. This file is read by no column's run and
  is in no key: a change to it re-runs nothing.)

THE BUDGET is VERIFY_TEST_BUDGET_NS of core/verify_documents.mojo, read from that line (tools/ops/verify_fixture_cost.py
`budget_ns`, the column runner's reader): the one copy, the one the core's own report prints OVER BUDGET against. A test
over it is printed `OVER BUDGET <test> <seconds> s` and counted (fail-soft: harness checks notify and record; only the
identity verdict blocks). THE GUARD, tools/tests/test_verify_times.py, fails when a COMMITTED times file of a judged
column holds one, so its fixture is made smaller the same round. Judged (GPU_BOX_COLUMNS, `judged`): the CPU columns and
the Apple laptop's metal column (the rule's budget device). A cell carries its wall time only, and on a box GPU column
(cuda, hip) that holds the wait for the device and the process lock, so their over-budget tests are NOTE lines, never a
failure.

    python3 tools/ops/verify_times.py REPORT [--out FILE] [--top N]   REPORT: an evidence document (.json or .json.gz)
                                                                      or a C runner log; prints the total, the N
                                                                      slowest (default 20) and every OVER BUDGET line;
                                                                      writes the table to FILE; exit 0
    python3 tools/ops/verify_times.py --lane-lines ANSWER ...         the C runner's timed line of every lane of the
                                                                      answers its one-unit processes kept
                                                                      (tools/ops/capi_smoke.sh MOJOLEARN_VERIFY_EACH)
    python3 tools/ops/verify_times.py --committed                  every committed times file's OVER BUDGET lines;
                                                                      exit 1 when there is one

Serial by nature: one document or log read and one small table written, once per run (no independent units worth a
pool). Stdlib only; no build, no network.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

#: the one copy of the budget (module note THE BUDGET): its reader is the column runner's (tools/ops/verify_fixture_cost.py
#: `budget_ns`, audit w644a), so this file is read by no column's run and is in no key
import verify_fixture_cost as _VFC  # noqa: E402

BUDGET_SOURCE = _VFC.BUDGET_SOURCE
budget_ns = _VFC.budget_ns
#: THE COLUMNS THE BUDGET JUDGES (audit w644a; AGENTS.md "Verification has light fixtures": "The budget is the slowest
#: device, which is the Apple laptop"). A cell's "ns" is wall time only (core/split_verify.mojo VerifyOutcome.ns: no
#: separate device-wait field), and on a GPU column of a box that clock also holds the test's wait for the device and
#: its process lock. So the budget judges the CPU columns (tools/ops/release_targets.py CPU_COLUMNS: the test's own
#: work on a CPU) and the Apple laptop's column (metal, the budget's own device, where the rule's wall time is the
#: budget); a box GPU column's (cuda, hip) over-budget tests are printed as NOTE lines and never fail the guard.
GPU_BOX_COLUMNS = ("cuda", "hip")
#: the CPU column's times file beside verdicts.tsv (tools/ops/verdict_table.py LATEST), and a release column's beside
#: its core-verify/<column>.json.gz
LATEST_NAME = "verify-times.tsv"
RELEASE_NAME = "core-verify/{column}.times.tsv"
HEADER = ("test", "unit", "seconds", "verdict")
#: the C runner's timed line (src/capi/tests/smoke_verify.h: " ms <t>" since lane fixtures-fast round 2)
_TIMED = re.compile(r"capi_smoke: verify lane (\S+) kind (\d+) outcome (\S+) digest \S+ expected \S+ ms ([0-9.]+)")
#: the twenty slowest a run prints (AGENTS.md "Verify runs are timed")
TOP = 20


BUDGET_NS = _VFC.BUDGET_NS
BUDGET_SECONDS = BUDGET_NS / 1e9


def units_of(models: Path | None = None) -> dict[str, str]:
    """{test name: its unit} from the verify index (tools/ops/verify_data.py unit_lanes); {} when it does not read."""
    try:
        import verify_data as VD
        lanes = VD.unit_lanes(models) if models is not None else VD.unit_lanes()
    except Exception:  # noqa: BLE001 (a missing or unreadable index: the unit column says "-")
        return {}
    return {name: unit for unit, names in lanes.items() for name in names}


def rows_from_document(doc: dict, units: dict) -> list[tuple[str, str, float, str]]:
    """[(test, unit, seconds, verdict)] of an evidence document's cells (each cell's lane, "ns" and outcome)."""
    rows = []
    for cell in doc.get("cells") or []:
        if not isinstance(cell, dict) or not isinstance(cell.get("lane"), str) or not isinstance(cell.get("ns"), int):
            continue
        rows.append((cell["lane"], units.get(cell["lane"], "-"), cell["ns"] / 1e9,
                     str(cell.get("outcome") or "-").lower()))
    return rows


def rows_from_log(text: str, units: dict) -> list[tuple[str, str, float, str]]:
    """[(test, unit, seconds, verdict)] of a C runner log's timed lines."""
    return [(name, units.get(name, "-"), float(ms) / 1e3, outcome.lower())
            for name, _kind, outcome, ms in _TIMED.findall(text)]


def lane_lines(text: str) -> list[str]:
    """The C runner's timed line (_TIMED) of every cell of a verify answer (TEXT: core/verify_documents.mojo `_answer`,
    whose "report" is the evidence document; src/capi/tests/smoke_verify.h CAPI_SMOKE_VERIFY_OUT keeps it), so a log of
    one process per unit holds the lines a whole run's does. ValueError when it does not read."""
    doc = json.loads(text)
    report = doc.get("report") if isinstance(doc, dict) else None
    if not isinstance(report, dict):
        raise ValueError("no evidence document in the answer")
    out = []
    for cell in report.get("cells") or []:
        ms = " ms %.3f" % (cell["ns"] / 1e6) if isinstance(cell.get("ns"), int) and cell["ns"] >= 0 else ""
        out.append("capi_smoke: verify lane %s kind %s outcome %s digest %s expected %s%s answer %s" % (
            cell.get("lane"), cell.get("kind"), str(cell.get("outcome") or "-").lower(), cell.get("digest") or "-",
            cell.get("expected") or "-", ms, str(cell.get("answer") or "-").lower()))
    return out


def read_report(path: Path, units: dict) -> list[tuple[str, str, float, str]]:
    """The rows of REPORT: an evidence document (JSON, gzipped or not) or a C runner log."""
    data = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        data = gzip.decompress(data)
    text = data.decode("utf-8", errors="replace")
    if text.lstrip().startswith("{"):
        try:
            doc = json.loads(text)
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            return rows_from_document(doc, units)
    return rows_from_log(text, units)


def ordered(rows):
    """ROWS slowest first, ties by name (one order for every writer, so two runs' files diff by their times only)."""
    return sorted(rows, key=lambda r: (-r[2], r[0], r[1]))


def table_text(rows) -> str:
    """The times file: a header line, then one row a test, slowest first."""
    out = ["\t".join(HEADER)]
    out += ["%s\t%s\t%.6f\t%s" % (t, u, s, v) for t, u, s, v in ordered(rows)]
    return "\n".join(out) + "\n"


def read_table(text: str) -> list[tuple[str, str, float, str]]:
    """The rows of a times file (`table_text`'s form)."""
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) == 4:
            try:
                rows.append((parts[0], parts[1], float(parts[2]), parts[3]))
            except ValueError:
                continue
    return rows


def over_budget(rows, budget_seconds: float = BUDGET_SECONDS):
    """The rows over the budget, slowest first."""
    return [r for r in ordered(rows) if r[2] > budget_seconds]


def over_line(row, budget_seconds: float = BUDGET_SECONDS) -> str:
    return "OVER BUDGET %s %.3f s (unit %s; budget %g s a test: make its fixture smaller)" % (
        row[0], row[2], row[1], budget_seconds)


def report_lines(rows, top: int = TOP, label: str = "", budget_seconds: float = BUDGET_SECONDS) -> list[str]:
    """The printed report: the total, the `top` slowest, one OVER BUDGET line per test over the budget, the count."""
    rows = ordered(rows)
    over = over_budget(rows, budget_seconds)
    head = "verify times%s: %d tests, %.3f s in all (each test's own clock), budget %g s a test, %d over budget" % (
        " (" + label + ")" if label else "", len(rows), sum(r[2] for r in rows), budget_seconds, len(over))
    out = [head]
    if rows and top > 0:
        out.append("the %d slowest:" % min(top, len(rows)))
        out += ["  %10.3f s  %s  (%s, %s)" % (s, t, u, v) for t, u, s, v in rows[:top]]
    out += [over_line(r, budget_seconds) for r in over]
    return out


def write_table(rows, path: Path) -> None:
    """The times file at PATH, replaced whole (a temporary file renamed over it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(table_text(rows))
    tmp.replace(path)


def committed_tables(repo: Path = REPO) -> list[Path]:
    """Every times file in the repository's evidence homes (module note WHERE IT IS WRITTEN)."""
    latest = Path(repo) / "docs" / "tests" / "latest"
    found = sorted(latest.glob("verify-times*.tsv")) + sorted((latest / "release" / "core-verify").glob("*.times.tsv"))
    return [p for p in found if p.is_file()]


def column_of(path: Path) -> str:
    """The column a committed times file is of: `verify-times.tsv` the CPU column's (verdict_table write_latest),
    `core-verify/<column>.times.tsv` that column's (RELEASE_NAME)."""
    name = Path(path).name
    if name.startswith("verify-times"):
        return "cpu"
    return name[:-len(".times.tsv")] if name.endswith(".times.tsv") else name


def judged(column: str) -> bool:
    """Whether the budget judges COLUMN's times (GPU_BOX_COLUMNS: a box GPU column's wall time holds device waits)."""
    return column not in GPU_BOX_COLUMNS


def committed_over_budget(repo: Path = REPO, budget_seconds: float = BUDGET_SECONDS, notes: bool = False):
    """[(path relative to REPO, row)] of every committed test over the budget on a column the budget judges (`judged`);
    with NOTES, those of the box GPU columns instead (printed as notes, never a failure)."""
    out = []
    for path in committed_tables(repo):
        if judged(column_of(path)) == notes:
            continue
        for row in over_budget(read_table(path.read_text(errors="replace")), budget_seconds):
            out.append((path.relative_to(repo).as_posix(), row))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("report", nargs="?", default="", help="an evidence document (.json, .json.gz) or a C runner log")
    ap.add_argument("--out", default="", help="write the times file there (replaced whole)")
    ap.add_argument("--top", type=int, default=TOP, help="print the N slowest (default %d)" % TOP)
    ap.add_argument("--label", default="", help="the column's name on the first line")
    ap.add_argument("--committed", action="store_true",
                    help="list every committed times file's tests over the budget; exit 1 when there is one")
    ap.add_argument("--repo", default=str(REPO), help="with --committed: the checkout to read (default this one)")
    ap.add_argument("--lane-lines", nargs="+", default=[], metavar="ANSWER",
                    help="print the C runner's line of every lane of these verify answers; exit 1 when one does not read")
    a = ap.parse_args(argv)
    if a.lane_lines:
        bad = 0
        for path in a.lane_lines:
            try:
                print("\n".join(lane_lines(Path(path).read_text(encoding="utf-8", errors="replace"))))
            except (OSError, ValueError) as exc:
                print("verify times: %s was not read (%s)" % (Path(path).name, exc))
                bad = 1
        return bad
    if a.committed:
        repo = Path(a.repo)
        bad = committed_over_budget(repo)
        for where, row in bad:
            print("%s: %s" % (where, over_line(row)))
        noted = committed_over_budget(repo, notes=True)
        for where, row in noted:
            print("%s: NOTE (a GPU box column's wall time, device waits included; not judged) %s" % (
                where, over_line(row)))
        print("verify times: %d committed tests over the %g s budget on the judged columns, %d noted on the GPU box "
              "columns, in %d files" % (len(bad), BUDGET_SECONDS, len(noted), len(committed_tables(repo))))
        return 1 if bad else 0
    if not a.report:
        ap.error("give a REPORT (or --committed)")
    rows = read_report(Path(a.report), units_of())
    for line in report_lines(rows, a.top, a.label):
        print(line)
    if a.out:
        write_table(rows, Path(a.out))
    return 0   # fail-soft: an over-budget test is a loud line and a count, never a failed run


if __name__ == "__main__":
    sys.exit(main())
