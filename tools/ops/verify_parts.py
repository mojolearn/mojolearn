#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A VERIFY UNIT RUN IN PARTS, AND ITS TESTS' FRESH AND CARRIED VERDICTS JOINED (lane w1114, 2026-12-29;
docs/ARCHITECTURE.md: "a change is reverified only where its result could have been affected").

A unit is what a column runs and records (tools/ops/core_verify_column.sh). Until this lane it was also the smallest thing a
record was taken by, so one test that runs in the linear library made every test of its unit run again when Ridge changed.
tools/release_changed.py now decides a changed unit's tests one by one (THE TESTS OF A CHANGED UNIT); this module is the two
steps around the run:

  THE PARTS (`partition`). The tests a unit has to run are split by the OTHER UNITS THEIR ROWS NAME (the keys file's word per
  test, tools/ops/capi_split.py `verify_keys` "tests"), and each part is one process: `verify --units <unit> --lanes
  <the part's tests>`, the core's own selection. The loader's trace of a process says which built libraries it opened
  (release_changed.py WHAT THE LANES OPENED), so a part's record holds for each of its tests: a test beside none that
  runs in the linear library is not compared with the linear library's bytes the next time. The names decide only which
  tests share a process, never what a test depends on: that is what the process opened. Tests that run on one fit (an
  owner and its riders) name the same units, so they share a part. A part is a process with a start of its own, so at most
  PARTS a unit, and tests of a group smaller than PART_TESTS run together in one.

  THE JOIN (`join_unit`). OUT/units/<unit>/parts/<k>/ hold what each process left (core-verify.json, core-verify.log, rc,
  seconds, time.txt, tests, opened.json); OUT/units/<unit>/carried.json what release_changed.py took from a prior record. They
  become the unit's one record, in the form a run in one process leaves (core-verify.json, core-verify.log, rc, seconds,
  time.txt, opened.json), so the merge, the admission and every reader of a unit read it as before, and
      parts.json   [{"tests": [...], "opened": [library files] or null, "absent": [...], "from": "" or the prior's label}]:
                   which process, of this run or of the prior, answered each test, and what that process opened
  In a unit's document "tests" says of every test whether it was run ("ran") or carried, and from where, each with its data
  digest. NOTHING IS JUDGED HERE: every cell is the core's; the counts are added again over the joined cells and must be the
  ones the core wrote for the cells it ran; the verdict is the core's rule (core_verify_merge.py `verdict_of`).
  A JOIN THAT DOES NOT ADD UP LEAVES NO DOCUMENT, so the unit FAILS in the merge (CANNOT RUN): a process that crashed, timed
  out or whose exit is not its document's, a cell of a test that was not asked for or is missing, a test in two processes,
  two processes of two libraries, a carried test with no cell, one that ran too or one of another key than this run's, or
  cells that are not the tests the index gives the unit, each once (an index that does not read gives none).

    python3 tools/ops/verify_parts.py join OUT     every unit of the column run OUT that ran in parts (core_verify_column.sh)

PARALLEL PLAN: a unit's join is a few small JSON files; the units are joined side by side on a thread pool. Stdlib only."""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import core_verify_merge as MERGE  # noqa: E402  (the document's format, the counts' names, the core's verdict rule)

#: the most processes one unit runs as, and the fewest tests a group has to be one of its own (module note)
PARTS = 6
PART_TESTS = 8
#: the most bytes of one `--lanes` word (Linux takes 128 KiB in one argument)
NAMES_BYTES = 100_000
#: core/verify_types.mojo VERIFY_OUTCOME_WORDS and VERIFY_ANSWER_WORDS: a cell's words and the count each adds to
OUTCOMES = {"MATCHED": "matched", "DIFFERS": "differs", "OWED": "owed", "REFUSED": "refused",
            "NOT_ON_COLUMN": "not_on_column", "UNSTABLE": "unstable"}
ANSWERS = {"NONE": "answer_none", "CORRECT": "answer_correct", "WRONG": "answer_wrong", "UNJUDGED": "answer_unjudged"}


class JoinError(Exception):
    """Why a unit's parts are no record (module note A JOIN THAT DOES NOT ADD UP)."""


def _by_size(tests: list[str]) -> list[list[str]]:
    """TESTS in runs whose names, joined by commas, fit one argument (NAMES_BYTES)."""
    out, size = [[]], 0
    for t in tests:
        n = len(t.encode()) + 1
        if out[-1] and size + n > NAMES_BYTES:
            out.append([])
            size = 0
        out[-1].append(t)
        size += n
    return out


def partition(tests: list[str], names: dict[str, str]) -> list[list[str]]:
    """The parts TESTS run as (module note THE PARTS), each in the order given: NAMES {test: the other units its rows name,
    one word}. Every test is in exactly one."""
    groups: dict[str, list[str]] = {}
    for t in tests:
        groups.setdefault(names.get(t, ""), []).append(t)
    ranked = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    alone = [g for g in ranked if len(g) >= PART_TESTS]
    # (PARTS - 1 of their own, and the rest together)
    kept = alone if len(alone) == len(ranked) and len(alone) <= PARTS else alone[:PARTS - 1]
    together = {t for g in ranked if not any(g is k for k in kept) for t in g}
    out = kept + ([[t for t in tests if t in together]] if together else [])
    return [run for part in out for run in _by_size(part)]


def counts_of(cells: list[dict]) -> dict[str, int]:
    """The counts of CELLS as the core adds them (core/verify_documents.mojo `_counts_of`, `answer_counted`: an answer that was
    not judged counts as wrong, unless the test is not on the column or was refused). JoinError on a word it does not
    have."""
    counts = dict.fromkeys(MERGE.COUNT_KEYS, 0)
    for c in cells:
        outcome, answer = c.get("outcome"), c.get("answer")
        if outcome not in OUTCOMES or answer not in ANSWERS:
            raise JoinError("test %s: outcome %r, answer %r" % (c.get("lane"), outcome, answer))
        counts[OUTCOMES[outcome]] += 1
        unjudged = answer == "UNJUDGED" and outcome not in ("NOT_ON_COLUMN", "REFUSED")
        counts[ANSWERS["WRONG" if unjudged else answer]] += 1
    return counts


def by_test(cells: list, where: str) -> dict[str, dict]:
    """{test: its cell}; JoinError for a cell that is none or a test with two."""
    out = {}
    for c in cells:
        name = c.get("lane") if isinstance(c, dict) else None
        if not isinstance(name, str) or name in out:
            raise JoinError("%s: %s" % (where, "a cell of no test" if not isinstance(name, str) else "two cells of " + name))
        out[name] = c
    return out


def whole_document(doc: dict, cells: list[dict], unit: str) -> dict:
    """DOC over CELLS: its cells, counts, verdict and exit those of CELLS, its selection the unit's whole."""
    counts = counts_of(cells)
    verdict, code = MERGE.verdict_of(counts)
    # ("tests" is what one join said of its own run)
    return dict({k: v for k, v in doc.items() if k != "tests"}, cells=cells, counts=counts, verdict=verdict, exit=code,
                selection=dict(doc.get("selection") or {}, units=[unit], lanes=[]))


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _ran(d: Path) -> dict:
    """One process's record: its document, cells by test, the tests asked for (None: the whole unit). JoinError when it left
    none that counts (its `rc` is then the unit's)."""
    rc, doc = MERGE.read_int(d / "rc"), _read(d / "core-verify.json")
    if not isinstance(doc, dict) or doc.get("format") != MERGE.EVIDENCE_FORMAT:
        raise JoinError("part %s: exit %s, no document" % (d.name, rc))
    if rc is None or rc != doc.get("exit"):
        raise JoinError("part %s: exit %s, its document says %s" % (d.name, rc, doc.get("exit")))
    cells = by_test(doc.get("cells") or [], "part " + d.name)
    asked = (d / "tests").read_text().split("\n") if (d / "tests").is_file() else None
    asked = [t for t in asked if t] if asked is not None else None
    if asked is not None and set(asked) != set(cells):
        raise JoinError("part %s: its cells are not the %d tests asked for (%s)" % (
            d.name, len(asked), ", ".join(sorted(set(asked) ^ set(cells))[:4])))
    added, said = counts_of(list(cells.values())), doc.get("counts") or {}
    if any(added[k] != int(said.get(k, 0)) for k in MERGE.COUNT_KEYS):
        raise JoinError("part %s: its document's counts are not its cells'" % d.name)
    return {"doc": doc, "cells": cells}


def _provenance(doc: dict, free: tuple = ()) -> dict:
    return {k: v for k, v in (doc.get("provenance") or {}).items() if k not in free}


def _joined(unit: str, runs: list[dict], carried: dict | None, lanes: list[str] | None, words: dict[str, str]) -> dict:
    """The unit's one document from its processes' (`_ran`) and what was CARRIED (release_changed.py: "from", "doc" the prior's
    without its cells, "cells", "tests" {test: its data digest}). Its "tests" says of each test whether this run ran it or a
    prior's verdict was kept, with its data digest (WORDS: this run's keys; "-" when the run had none bound)."""
    if lanes is None:
        raise JoinError("the index does not say which tests the unit holds")
    cells: dict[str, dict] = {}
    first = runs[0]["doc"]
    for r in runs:
        if _provenance(r["doc"]) != _provenance(first):
            raise JoinError("two processes of the unit name two libraries")
        twice = set(cells) & set(r["cells"])
        if twice:
            raise JoinError("in two processes: " + ", ".join(sorted(twice)[:4]))
        cells.update(r["cells"])
    said = {"ran": {t: words.get(t) or "-" for t in sorted(cells)}}
    if carried is not None:
        held = by_test(carried["cells"], "the carried tests")
        if _provenance(carried["doc"], MERGE.REUSED_FREE) != _provenance(first, MERGE.REUSED_FREE):
            raise JoinError("the carried tests' provenance is not the run's")
        if set(held) & set(cells) or set(held) != set(carried["tests"]):
            raise JoinError("a carried test ran too, or has no cell")
        moved = sorted(t for t, digest in carried["tests"].items() if not digest or digest != words.get(t))
        if moved:
            raise JoinError("carried under another key than this run's: " + ", ".join(moved[:4]))
        said["carried"] = {"from": carried["from"], "tests": carried["tests"]}
        cells.update(held)
    if len(set(lanes)) != len(lanes) or set(lanes) != set(cells):
        raise JoinError("its cells are not the unit's tests (%d, the index %d)" % (len(cells), len(lanes)))
    return dict(whole_document(first, [cells[t] for t in lanes], unit), tests=said)


def part_row(tests: list[str], opened: dict | None, prior: str = "") -> dict:
    """A row of parts.json: OPENED {library file: its digests, or {"absent": True}}, None when the process has no record. The
    files' digests are the column's own (its keys and what lay beside it), so only the names are kept."""
    if opened is None:
        return {"tests": tests, "opened": None, "absent": [], "from": prior}
    return {"tests": tests, "opened": sorted(f for f, row in opened.items() if not row.get("absent")),
            "absent": sorted(f for f, row in opened.items() if row.get("absent")), "from": prior}


def _peak(path: Path) -> int:
    """The peak memory GNU time wrote into PATH, kB; 0 when there is none."""
    try:
        return max((int(ln.rsplit(":", 1)[1]) for ln in path.read_text().splitlines() if "Maximum resident set size" in ln),
                   default=0)
    except (OSError, ValueError):
        return 0


def join_unit(d: Path, lanes: list[str] | None, words: dict[str, str] | None = None) -> str:
    """The unit directory D's parts and carried tests as its one record (module note THE JOIN); LANES its tests in the index's
    order (None: the index does not say, which joins nothing), WORDS {test: its data digest} of this run's keys. "" when
    joined, else why not: then `rc` and the log are there and no document."""
    dirs = sorted((p for p in (d / "parts").iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name))
    carried = _read(d / "carried.json")
    (d / "seconds").write_text("%d\n" % sum(MERGE.read_int(p / "seconds", 0) for p in dirs))
    logs = [(p.name, (p / "core-verify.log").read_text(errors="replace") if (p / "core-verify.log").is_file() else "")
            for p in dirs]
    peaks = sorted((p / "time.txt" for p in dirs if (p / "time.txt").is_file()), key=_peak)
    if peaks:
        shutil.copyfile(peaks[-1], d / "time.txt")
    why, rows, opened, doc = "", [], {}, None
    try:
        if (d / "carried.json").is_file() and not isinstance(carried, dict):
            raise JoinError("carried.json does not read")
        runs = [_ran(p) for p in dirs]
        if not runs:
            raise JoinError("no process ran")
        doc = _joined(d.name, runs, carried, lanes, words or {})
        whole = True
        for p, r in zip(dirs, runs):
            of_it = _read(p / "opened.json")
            rows.append(part_row(sorted(r["cells"]), of_it))
            whole, opened = whole and of_it is not None, dict(opened, **(of_it or {}))
        for row in (carried or {}).get("parts") or []:
            rows.append(row)
            whole = whole and row.get("opened") is not None
        for f, row in ((carried or {}).get("opened") or {}).items():
            opened.setdefault(f, row)
        (d / "core-verify.json").write_text(json.dumps(doc, indent=1) + "\n")
        (d / "parts.json").write_text(json.dumps(rows, indent=1) + "\n")
        if whole:
            (d / "opened.json").write_text(json.dumps(opened, indent=1, sort_keys=True) + "\n")
        (d / "rc").write_text("%d\n" % doc["exit"])
    except (JoinError, KeyError, TypeError, AttributeError, ValueError) as problem:
        # (the others: a file that reads as JSON and is not of its form; it must fail this unit, not the join of all)
        why = str(problem) if isinstance(problem, JoinError) else "%s: %s" % (type(problem).__name__, problem)
        (d / "core-verify.json").unlink(missing_ok=True)
        # the exit of the process that left no record; a join that does not add up has no exit of its own
        rcs = [MERGE.read_int(p / "rc") for p in dirs]
        bad = [rc for rc in rcs if rc is not None and rc not in (0, 1, 4, 5)] or [rc for rc in rcs if rc]
        if bad:
            (d / "rc").write_text("%d\n" % bad[0])
    text = "".join(("== part %s\n" % name if len(logs) > 1 else "") + log.rstrip("\n") + "\n" for name, log in logs)
    if carried and not why:
        text += "carried from %s: %d tests\n" % (carried["from"], len(carried["tests"]))
    (d / "core-verify.log").write_text(text + ("JOIN: %s\n" % why if why else ""))
    if not why:   # (a failed unit keeps its processes' own files)
        shutil.rmtree(d / "parts")
    return why


def join(out: Path, lanes: dict[str, list[str]]) -> dict[str, str]:
    """{unit: `join_unit`'s answer} of every unit of the column run OUT that has parts."""
    dirs = sorted(p.parent for p in (Path(out) / "units").glob("*/parts") if p.is_dir())
    keys = _read(Path(out) / "unit-keys.json")   # (there only when they are bound to the bytes that ran)
    rows = (keys.get("units") if isinstance(keys, dict) else None) or {}

    def words(unit):
        row = rows.get(unit)
        return {t: str(w).partition(" ")[0] for t, w in ((row.get("tests") if isinstance(row, dict) else None) or {}).items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(dirs) or 1, os.cpu_count() or 1))) as pool:
        return dict(zip((d.name for d in dirs),
                        pool.map(lambda d: join_unit(d, lanes.get(d.name), words(d.name)), dirs)))


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2 or args[0] != "join":
        print("usage: verify_parts.py join OUT", file=sys.stderr)
        return 2
    import verify_data as VD  # tools/ops
    try:
        lanes = VD.unit_lanes()
    except VD.DataError as e:
        print("verify_parts: %s" % e, file=sys.stderr)
        lanes = {}
    import verify_inherited as VI  # tools/ops (lane w1473: what this run left out is none of its tests)
    got = join(Path(args[1]), VI.without(lanes, VI.note(args[1])))
    for unit, why in got.items():
        if why:
            print("NOT JOINED %s: %s" % (unit, why))
    print("joined: %d units from their processes, %d not" % (sum(1 for w in got.values() if not w),
                                                            sum(1 for w in got.values() if w)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
