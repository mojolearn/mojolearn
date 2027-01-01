#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHAT AN EXAMPLE EDIT RUNS AGAIN OF THE VERIFY, TEST BY TEST, AND THE TIME IT SAVES ON EACH COLUMN (lane w1435,
2027-01-01; the reviewer's third objective: "a report showing actual tests and estimated verification time saved per
representative edit"). The companion of tools/ops/untangle_demo.py: the same example edits of docs/ARCHITECTURE.md, each
made in a scratch copy and followed by the generators, the same keys by the real tools; here every verify test is
counted three ways and priced per device column.

    python3 tools/ops/verify_saving.py [--scenario NAME ...] [--always index] [--tsv FILE] [--json FILE]
    (from the checkout's top; it stages and keys scratch copies as `bash tools/ops/untangle_demo.sh --health check`
    does and compiles nothing: no build, no library, no box. The orchestrator's: AGENTS.md "Lanes", no lane runs
    anything.)

THE THREE COUNTS, for each edit: the tests that run again and the tests that keep their verdicts
  (i)   NO RECORD        a test runs again when its own data moved, or the front, or the library of ANY unit its unit's
                         tests could run in (the key's reach: nearly every unit). What a column does with no record of
                         what its processes opened; the keys as they were before lane w1435 (`key_no_record`).
  (ii)  WHAT IT OPENED   the libraries of the units the process that answered it OPENED, in place of the reach
                         (tools/release_changed.py WHAT THE LANES OPENED); the front whole (`key_opened`).
  (iii) AND BY NAME      (ii) with the front as the test's unit reads it (tools/ops/front_names.py: of the function
                         directory, the entries of the names its tests can ask for) and a library that compiles the
                         directory held by that reading (`key_by_name`).
Each is the digest of what tools/release_changed.py compares for a test, made of source keys in the place of built
bytes (there is no build here): a library's product key stands for its bytes. A test the edited tree adds runs.

WHAT A PROCESS OPENED. From the CPU column's record in the tree where it says so of a test
(docs/tests/latest/release/core-verify/cpu.record.json.gz; ~/mojolearn-evidence/w1435/first_records.md). Where it does
not (no column of this form is recorded before the 0.9.2 release: every test, today), (ii) and (iii) are an ESTIMATE
and the report says so on every line it touches: a unit's tests are split into processes as the column splits them
(tools/ops/verify_parts.py `partition`, by the units their rows name), and a process is taken to open its own unit's
library, those of the units its tests' rows name, and those of --always (default: index, the list of estimators every
process asks). A process may open more (a stack unit behind a seam): the estimate is a lower bound of what runs, and
the first recorded column replaces it.

THE TIME, per column (cpu, and each GPU column that has a record in the tree). A test's seconds on a column are the
ones its last recorded run took there (the record's cells); a test with none is priced by
tools/ops/verify_cost_model.py: its launches and its work at the two rates measured from that column's timed tests
(`calibrate`). A test that neither gives is counted apart ("unpriced"), never as zero. The sums are of the tests' own
times: what the column's workers run side by side is not modelled, so read them as core seconds, and their ratio as
the share of the verify an edit costs.

PARALLEL PLAN: the scratch copies and their keys are untangle_demo's (side by side, `--copies`); the cost model scores
the tests across every core; the records of the columns are read side by side. The counting is set arithmetic."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import verify_parts  # noqa: E402  (how a unit's tests are split into processes)

#: the example edits of the report, in the reviewer's order (tools/ops/untangle_demo.py HEALTH's names)
EDITS = ("ridge", "schema", "fft_rule", "distribution", "device_body", "door_body", "verify_test", "fixture",
         "fast_kernel")
COUNTS = ("no_record", "opened", "by_name")
WORDS = {"no_record": "(i)   no record", "opened": "(ii)  what it opened", "by_name": "(iii) and by name"}
#: the columns priced: the CPU column, then each GPU column that has a record in the tree
COLUMNS = ("cpu", "cuda", "ptx", "hip", "metal")
UNKNOWN = "?"


def _digest(words) -> str:
    return hashlib.sha256("\n".join(words).encode()).hexdigest()


def _product(rows: dict, unit: str, other: str, by_name: bool) -> str:
    """The word of unit OTHER's library in a key of a test of UNIT: its product key over the front's whole closure; BY_NAME,
    its product key as the keys hold it now, or as UNIT reads it where the keys say so (`held`)."""
    if not by_name:
        return "%s %s" % (other, (rows[other].get("whole") or {}).get("product_key") or rows[other]["product_key"])
    held = rows[unit].get("held") or {}
    return "%s %s" % (other, held.get(other) if other != unit and held.get(other) else rows[other]["product_key"])


def key_no_record(rows: dict, unit: str, part: str) -> str:
    """(i): the test's data, the front and its unit's run key over the front's whole closure, and the library of every unit
    its unit's tests could run in."""
    row = rows[unit]
    whole = row.get("whole") or row
    reach = sorted({unit, *(row.get("seam_reach") or ())} & set(rows))
    return _digest([part, whole["front_key"], whole["run_key"]] + [_product(rows, unit, u, False) for u in reach])


def key_opened(rows: dict, unit: str, part: str, opened) -> str:
    """(ii): the test's data, the front's whole closure, and the libraries of the units its process OPENED; (i) for a test
    with no record of them, or one that names a unit there is not."""
    if opened is None or not set(opened) <= set(rows):
        return key_no_record(rows, unit, part)
    whole = rows[unit].get("whole") or rows[unit]
    return _digest([part, whole["front_key"]] + [_product(rows, unit, u, False) for u in sorted({unit, *opened})])


def key_by_name(rows: dict, unit: str, part: str, opened) -> str:
    """(iii): (ii) with the front as the unit's tests read it and the libraries that compile the function directory held by
    that reading; with no record of what was opened, the reach, read the same way."""
    row = rows[unit]
    if opened is None or not set(opened) <= set(rows):
        reach = sorted({unit, *(row.get("seam_reach") or ())} & set(rows))
        return _digest([part, row["front_key"], row["run_key"]] + [_product(rows, unit, u, True) for u in reach])
    return _digest([part, row["front_key"]] + [_product(rows, unit, u, True) for u in sorted({unit, *opened})])


def opened_of(facts: dict, always=()) -> tuple[dict, int]:
    """({"<unit>: <test>": the units its process opened, None when it is not known}, how many are the RECORD's) for one
    tree's FACTS (tools/ops/untangle_demo.py `facts_of`: "opened", "named"). A test the record says nothing of is
    ESTIMATED (module note WHAT A PROCESS OPENED): its unit's tests split as the column splits them, each process opening
    its own unit's library, those its tests' rows name and those of ALWAYS; None where a row names a unit that is not
    known ("?")."""
    recorded = {t: units for t, units in (facts.get("opened") or {}).items() if units is not None}
    out, by_unit = dict(recorded), {}
    for test, named in facts["named"].items():
        if test not in recorded:
            by_unit.setdefault(named[0], []).append(test)
    known = set(facts["rows"])
    for unit, tests in by_unit.items():
        names = {t: ",".join(sorted(set(facts["named"][t][1:]))) for t in tests}
        for part in verify_parts.partition(tests, {t: word for t, word in names.items() if word}):
            units = {unit, *always} | {u for t in part for u in facts["named"][t][1:]}
            answer = sorted(units & known) if units - set(always) <= known else None
            out.update(dict.fromkeys(part, answer))
    return out, len(recorded)


def keys_of(facts: dict, always=()) -> tuple[dict, int]:
    """({"<unit>: <test>": {COUNTS word: its key}}, how many tests the record says the opened libraries of) for one tree."""
    rows, opened, recorded = facts["rows"], *opened_of(facts, always)
    out = {}
    for test, part in facts["parts"].items():
        unit = facts["named"][test][0]
        out[test] = {"no_record": key_no_record(rows, unit, part), "opened": key_opened(rows, unit, part, opened.get(test)),
                     "by_name": key_by_name(rows, unit, part, opened.get(test))}
    return out, recorded


def rerun(clean_keys: dict, edited_keys: dict) -> dict[str, list[str]]:
    """{COUNTS word: the tests of the edited tree that run again}: a test whose key of that word moved, and a test the
    clean tree does not hold."""
    return {word: sorted(t for t, keys in edited_keys.items() if t not in clean_keys or clean_keys[t][word] != keys[word])
            for word in COUNTS}


# ---------------------------------------------------------------------------------------- the time
def test_ids(models=None) -> dict[str, str]:
    """{"<unit>: <test>": its id in a report and in the cost model ("estimator:<name>" / "function:<name>")} from the
    verify index; {} when it does not read."""
    import verify_data as VD
    try:
        ix = VD.index(VD.MODELS if models is None else Path(models))
    except VD.DataError:
        return {}
    out = {}
    for k, (t, _at) in enumerate(ix["places"]):
        if 0 <= t < len(ix["tables"]):
            out["%s: %s" % (ix["tables"][t], ix["names"][k])] = ("estimator:" if k < ix["estimators"] else "function:") + ix["names"][k]
    return out


def column_times(column: str, repo: Path = REPO) -> dict[str, float]:
    """{test id: the seconds its last recorded run took on COLUMN} from the column's record in the tree; {} with none."""
    import release_changed
    path = release_changed.tree_record(column, repo)
    record = release_changed.load_record(path) if path else None
    out = {}
    for rec in ((record or {}).get("units") or {}).values():
        for cell in ((rec.get("doc") or {}).get("cells") or []) if isinstance(rec, dict) else []:
            if isinstance(cell, dict) and isinstance(cell.get("ns"), int) and isinstance(cell.get("lane"), str):
                out[("function:" if cell.get("kind") == 1 else "estimator:") + cell["lane"]] = cell["ns"] / 1e9
    return out


def cost_rows(workers: int) -> dict[str, dict]:
    """{test id: its declared row} of tools/ops/verify_cost_model.py (its launches and its work), scored across WORKERS
    processes."""
    import verify_cost_model as CM
    conformance, function_conformance = CM.read_documents()
    est_defaults, fn_defaults, allow = CM.load_defaults(workers)
    args = argparse.Namespace(elements=4096, iterations=64, literal_bytes=2048)
    rows = CM.rows_for(conformance, function_conformance, est_defaults, fn_defaults, args, workers, None, allow,
                       CM.table_facts())
    return {r["lane"]: r for r in rows}


def price(ids: dict, times: dict, declared: dict) -> tuple[dict, tuple | None]:
    """({"<unit>: <test>": its seconds on a column, None when nothing prices it}, the two rates measured from the
    column) for the column's TIMES ({test id: seconds}) and the cost model's DECLARED rows."""
    import verify_cost_model as CM
    rates = CM.calibrate(list(declared.values()), {t: s * 1000.0 for t, s in times.items()}) if times else None
    out = {}
    for test, ident in ids.items():
        if ident in times:
            out[test] = times[ident]
        elif rates is not None and ident in declared:
            out[test] = CM.estimate_ms(declared[ident], rates[:2]) / 1000.0
        else:
            out[test] = None
    return out, rates


def seconds(tests, priced: dict) -> tuple[float, int]:
    """(the seconds of TESTS, how many of them nothing prices)."""
    known = [priced[t] for t in tests if priced.get(t) is not None]
    return sum(known), len(list(tests)) - len(known)


# ---------------------------------------------------------------------------------------- the report
def scenario_rows(name: str, words: str, total: int, runs: dict, prices: dict) -> list[dict]:
    """One row per COUNTS word of one edit: its tests run and kept and, per column, the seconds run and the share of the
    column's whole verify. PRICES {column: ({test: seconds}, every test's seconds, its unpriced)}."""
    out = []
    for word in COUNTS:
        row = {"edit": name, "what": words, "count": word, "run": len(runs[word]), "kept": total - len(runs[word]),
               "tests": total, "columns": {}}
        for column, (priced, all_seconds, _unpriced) in prices.items():
            ran, unpriced = seconds(runs[word], priced)
            row["columns"][column] = {"run_s": ran, "all_s": all_seconds, "saved_s": all_seconds - ran, "unpriced": unpriced}
        out.append(row)
    return out


def report_text(rows: list[dict], recorded: int, total: int, always) -> str:
    out = ["# WHAT AN EXAMPLE EDIT RUNS AGAIN OF THE VERIFY (tools/ops/verify_saving.py; docs/ARCHITECTURE.md's example edits)."]
    if recorded < total:
        out.append("# (ii) and (iii) are an ESTIMATE for %d of %d tests: no recorded column says what their process opened. A"
                   % (total - recorded, total))
        out.append("# process is taken to open its own unit's library, those of the units its tests' rows name, and: %s."
                   % (", ".join(always) or "no other"))
        out.append("# It may open more: a lower bound of what runs. The first recorded column replaces the estimate.")
    else:
        out.append("# (ii) and (iii) are counted from the recorded CPU column for every test.")
    edit = None
    for row in rows:
        if row["edit"] != edit:
            edit = row["edit"]
            out.append("%s: %s (%d verify tests)" % (edit, row["what"], row["tests"]))
        line = "  %-22s run %6d  keep %6d" % (WORDS[row["count"]], row["run"], row["kept"])
        for column, c in row["columns"].items():
            share = 100.0 * c["run_s"] / c["all_s"] if c["all_s"] > 0 else 0.0
            line += "   %s %8.1f s of %8.1f (%5.1f%%)%s" % (
                column, c["run_s"], c["all_s"], share, " +%d unpriced" % c["unpriced"] if c["unpriced"] else "")
        out.append(line)
    return "\n".join(out) + "\n"


def table_text(rows: list[dict]) -> str:
    columns = sorted({c for row in rows for c in row["columns"]}, key=lambda c: COLUMNS.index(c) if c in COLUMNS else 99)
    out = ["\t".join(["edit", "count", "tests", "run", "kept"] + [w % c for c in columns
                                                                   for w in ("%s_run_s", "%s_all_s", "%s_unpriced")])]
    for row in rows:
        cells = [row["edit"], row["count"], str(row["tests"]), str(row["run"]), str(row["kept"])]
        for c in columns:
            got = row["columns"].get(c)
            cells += ["%.1f" % got["run_s"], "%.1f" % got["all_s"], str(got["unpriced"])] if got else [UNKNOWN] * 3
        out.append("\t".join(cells))
    return "\n".join(out) + "\n"


def report(clean: dict, scenarios: dict, ids: dict, times: dict, declared: dict, always=()) -> tuple[list[dict], int, int]:
    """(the rows of every edit that was measured, the tests the record says the opened libraries of, the clean tree's
    tests) from untangle_demo's facts; TIMES {column: {test id: seconds}}."""
    import untangle_demo as UD
    clean_keys, recorded = keys_of(clean, always)
    # (each column's tests priced once: a test an edit adds has no id here and is counted unpriced)
    priced = {column: price(ids, of_column, declared)[0] for column, of_column in times.items()}
    rows = []
    for name, facts in scenarios.items():
        if isinstance(facts, str):
            continue   # (its edit or a generator failed: the caller says so)
        edited_keys, _recorded = keys_of(facts, always)
        prices = {column: (priced[column], *seconds(edited_keys, priced[column])) for column in times}
        rows += scenario_rows(name, UD.HEALTH[name].words, len(edited_keys), rerun(clean_keys, edited_keys), prices)
    return rows, recorded, len(clean_keys)


def main(argv=None) -> int:
    import untangle_demo as UD
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", action="append", choices=tuple(UD.HEALTH),
                    help="one example edit (repeatable; default: %s)" % ", ".join(EDITS))
    ap.add_argument("--always", default="index", help="the units every process is taken to open where no record says "
                                                      "(a comma list; module note WHAT A PROCESS OPENED)")
    ap.add_argument("--copies", type=int, default=0, help="scratch copies side by side (0: by the cores and the disk)")
    ap.add_argument("--target", default="host")
    ap.add_argument("--mode", default="identical")
    ap.add_argument("--tsv", default="", help="write the rows to this file")
    ap.add_argument("--json", default="", help="write the rows, with the tests that run under each count, to this file")
    args = ap.parse_args(argv)
    names = list(dict.fromkeys(args.scenario or EDITS))
    always = tuple(u for u in args.always.split(",") if u)
    workers = os.cpu_count() or 1
    base = Path(tempfile.mkdtemp(prefix="verify_saving_")).resolve()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(COLUMNS)) as pool:
            # the columns' records side by side, while the scratch copies are keyed
            read = {column: pool.submit(column_times, column) for column in COLUMNS}
            clean, scenarios = UD.measure(names, args.target, args.mode, base,
                                          args.copies or UD.copies_for(len(names), base))
            times = {column: job.result() for column, job in read.items()}
    finally:
        shutil.rmtree(base, ignore_errors=True)
    times = {column: of_column for column, of_column in times.items() if of_column or column == "cpu"}
    declared = cost_rows(workers)
    rows, recorded, total = report(clean, scenarios, test_ids(), times, declared, always)
    failed = {name: facts for name, facts in scenarios.items() if isinstance(facts, str)}
    for name, why in failed.items():
        print("verify_saving: %s: %s" % (name, why))
    sys.stdout.write(report_text(rows, recorded, total, always))
    for column, of_column in times.items():
        print("verify_saving: column %s: %d tests timed by its record, the others priced by the cost model%s" % (
            column, len(of_column), "" if of_column else " (no record: nothing is priced on it)"))
    if args.tsv:
        Path(args.tsv).write_text(table_text(rows))
    if args.json:
        clean_keys, _recorded = keys_of(clean, always)
        runs = {name: rerun(clean_keys, keys_of(facts, always)[0]) for name, facts in scenarios.items()
                if not isinstance(facts, str)}
        Path(args.json).write_text(json.dumps({"rows": rows, "run": runs}, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
