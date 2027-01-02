#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY OF ONE COLUMN, RUN IN PARTS, MERGED (lane verify-parts, 2026-12-09; Andrew: "untangle verify ...
to make it run faster and more reliably so we can do it in parts").

tools/ops/core_verify_column.sh runs the core verify one UNIT at a time (`verify --units <unit>`, a process each,
side by side): each unit leaves OUT/units/<unit>/ with its evidence document core-verify.json (the core's, format
mojolearn.core-verify-evidence.v1), its printed report core-verify.log, its exit code `rc`, its wall `seconds`, and
`reused` when its verdict was taken from an earlier run with the same key (--reuse-unchanged). This tool writes the
column's ONE document from them, OUT/core-verify.json, in the same format, so every reader of a column's document
(gen_verify_table.py --record, verify --compare, core_verify_admit.py, verify_fixture_cost.py, the poison step) reads
it as before:

  provenance, contract   the first unit document's (one library: every unit's are the same)
  selection              {"units": the units run, "lanes": [], ...}: the parts, not a lane list
  cells                  every unit's cells, unit by unit in the index's table order (each lane is in one unit)
  counts                 the sum of the units' counts
  verdict, exit          THE CORE'S RULE over the summed counts (core/verify_documents.mojo `verdict_of`, copied
                         here word for word: a DIFFERS or UNSTABLE lane is MISMATCH 1; a lane whose answer is WRONG
                         is WRONG ANSWER 1 (2026-12-14); a REFUSED lane CANNOT RUN 4;
                         an OWED lane NO REFERENCE 5; else VERIFIED 0), and a unit that crashed, timed out or wrote
                         no document is CANNOT RUN (4) unless a mismatch is already there: a failed part never passes;
                         so is a COVERAGE fault (audit verify-parts): a unit whose exit is not its document's, a unit
                         whose cells are not its table's lane count, a lane in two cells, an index whose units'
                         tables do not sum to its lanes, or a run of every unit whose cells are not the index's lanes
  units                  per unit: its exit, seconds, status (ran / reused / crashed / timed out / no document), and for one
                         run in part (tools/ops/verify_parts.py joined it) `tests_carried` and the prior they are `from`
  not_answered           the tests of every failed unit by name (lane w1438): {"lane", "fit_of", "why", "unit"}; the log has a
                         NOT ANSWERED line for each. They have no cell: nothing was compared
  inherited              (lane w1473; only of a column run with --inherit) the tests it left out, {"lane", "unit"}: they did not run here and have no cell
  machine                {"system": `uname -s`, "arch": `uname -m`} of the machine the column ran on (audit w525a)

It also writes OUT/core-verify.log: each unit's report lines (a header line per unit), then the merged counts and
the VERDICT line, as the core prints them. Exit: the merged exit code. Nothing is judged here that the core did not
judge per lane: the cells, digests, references and outcomes are the core's, unchanged.

    python3 tools/ops/core_verify_merge.py OUT UNIT [UNIT ...]

Serial by nature: a few dozen small JSON files read once and two files written (well under a second).
"""
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"  # the Mojo import root (2026-12-09): the generated verify tables
EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
COUNT_KEYS = ("matched", "differs", "owed", "refused", "not_on_column", "unstable",
              # 2026-12-14: the answers (core/verify_documents.mojo `_counts_node`): a unit document of a library
              # before the answer has none (0)
              "answer_correct", "answer_wrong", "answer_none", "answer_unjudged")
EXIT_VERIFIED, EXIT_MISMATCH, EXIT_CANNOT_RUN, EXIT_NO_REFERENCE = 0, 1, 4, 5
#: the provenance words a reused unit's document may hold otherwise than the units that ran (`merge`)
# (lane w1113: and the whole schema's word, which moves with any family's schema: tools/ops/capi_split.py KEY_SCHEMA_MODULE)
SCHEMA_WORDS = ("schema_hash", "table_schema_hash")
REUSED_FREE = ("version", "verify_data", "verify_seal") + SCHEMA_WORDS
#: `timeout`'s exit when it stopped the unit (GNU coreutils), and with --kill-after's KILL
TIMED_OUT = (124, 137)


def verdict_of(c):
    """core/verify_documents.mojo `verdict_of`, word for word (module note)."""
    if c["differs"] + c["unstable"] > 0:
        return "MISMATCH", EXIT_MISMATCH
    if c.get("answer_wrong", 0) > 0:
        return "WRONG ANSWER", EXIT_MISMATCH  # 2026-12-14: a lane's answer WRONG, whatever its digest
    if c["refused"] > 0:
        return "CANNOT RUN", EXIT_CANNOT_RUN
    if c["owed"] > 0:
        return "NO REFERENCE", EXIT_NO_REFERENCE
    return "VERIFIED", EXIT_VERIFIED


def read_int(path, default=None):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return default


def index_counts(root=SRC):
    """audit verify-parts (2026-12-09): the index's lane count and each unit's, the tables of the tree the column runs
    from: the coverage a merged column is held to. Lane w591: read from the data files beside ROOT's tree
    (tools/ops/verify_data.py: the index's lane count, and per unit the lanes the index places in its table, which
    every table file must hold: core/verify_data.mojo refuses one that does not)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import verify_data as VD  # tools/ops
    models = Path(root).parent / "python_capi" / "mojolearn_capi" / "models"
    total = VD.index(models)["lanes"]
    per = {u: VD.table(u, models)["lanes"] for u in VD.index(models)["tables"]}
    return total, per


def unit_tests(root=SRC):
    """{unit: [(test, the test whose fit it runs on, "" for its own)]} of the tree's index, in lane order."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import verify_data as VD  # tools/ops
    ix = VD.index(Path(root).parent / "python_capi" / "mojolearn_capi" / "models")
    tests = {u: [] for u in ix["tables"]}
    for (t, _at), name, owner in zip(ix["places"], ix["names"], ix["owners"]):
        tests[ix["tables"][t]].append((name, ix["names"][owner] if owner >= 0 else ""))
    return tests


def not_answered(d, tests):
    """THE TESTS OF A FAILED UNIT, BY NAME (lane w1438): one row {"lane", "fit_of", "why"} for each of `tests` (`unit_tests`),
    none of which has a verdict in the column. A process that dies (a signal, a timeout) takes with it the one document of
    every test it was given, so a test that shared a fit, or its first calls, with the one that was running is lost with
    it, and so is one that had ended; the merge named the unit alone. `why` tells a test of a process that left no
    answer from one whose process ended while the unit's record could not be made (tools/ops/verify_parts.py `join_unit`
    keeps the processes' directories of such a unit: D/parts/<k>/tests, rc). Which test was running is not known here:
    MOJOLEARN_VERIFY_TRACE=1 prints it."""
    said = {}
    for p in sorted((d / "parts").glob("*")):
        rc = read_int(p / "rc")
        asked = (p / "tests").read_text().splitlines() if (p / "tests").is_file() else [name for name, _owner in tests]
        ended = rc in (0, 1, 4, 5) and (p / "core-verify.json").is_file()
        for name in asked:
            said[name] = ("its process ended (exit %d), its unit has no record" % rc if ended else
                          "its process %s" % ("left no exit" if rc is None else "timed out (exit %d)" % rc if rc in TIMED_OUT
                                              else "ended with exit %d and no answer" % rc))
    return [{"lane": name, "fit_of": owner, "why": said.get(name, "its unit has no record")} for name, owner in tests]


def merge(out, units):
    out = Path(out)
    counts = {k: 0 for k in COUNT_KEYS}
    cells, lines, info = [], [], {}
    first, first_reused = None, False
    provs = []  # (unit, provenance, ran / reused) of every unit document taken
    ran_versions = set()  # audit changed-only: the version words of the units that ran (one library: one word)
    failed = []
    problems = []  # audit verify-parts: coverage and exit disagreements, each a failed column
    total, per_unit = index_counts()
    if sum(per_unit.values()) != total:
        problems.append("the index holds %d lanes, its units' tables %d: a lane in no unit (or in two)"
                        % (total, sum(per_unit.values())))
    # lane w1473: the tests this column left out because their bits follow from others' (tools/ops/verify_inherited.py): named in the document,
    # no cell, no count; the admission asks for what stands in their place
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import verify_inherited as VI  # tools/ops
    skipped = {u: tests for u, tests in VI.note(out).items() if u in units}
    for u, tests in skipped.items():
        per_unit[u] -= len(tests)
        total -= len(tests)
    for u in units:
        d = out / "units" / u
        rc = read_int(d / "rc")
        seconds = read_int(d / "seconds", 0)
        status = "reused" if (d / "reused").is_file() else "ran"
        doc = None
        try:
            doc = json.loads((d / "core-verify.json").read_text())
            if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
                doc = None
        except (OSError, ValueError):
            doc = None
        # audit verify-parts (2026-12-09): a document counts only when the process that wrote it ended with the
        # document's own exit code (no rc file, a crash or a timeout after the write, a stale document of an earlier
        # run in the directory: the unit failed), and it holds exactly the unit's lanes
        if doc is not None:
            unit_cells = doc.get("cells") or []
            want = per_unit.get(u)
            why = None
            if rc is None or rc != doc.get("exit"):
                why = "exit %s, its document says %s" % ("none" if rc is None else rc, doc.get("exit"))
            elif want is None:
                why = "no unit '%s' in the index" % u
            elif len(unit_cells) != want:
                why = "%d cells, its table holds %d lanes" % (len(unit_cells), want)
            if why is not None:
                problems.append("unit %s: %s" % (u, why))
                doc = None
        # lane changed-only (2026-12-10): every unit's provenance (the library's version, schema, mode, column, vendor:
        # compile-time constants of ONE library) must be the same; a unit taken from a prior record
        # (tools/release_changed.py) whose provenance is not the units' that ran is a COVERAGE fault, never merged
        # silently. The column's provenance is that of a unit that RAN when one did
        # audit changed-only (D1): a reused unit may come from a prior of ANOTHER version when tools/release_changed.py
        # found it version-free (its bytes and key are the prior's; only the version word of its document differs):
        # the provenance is compared less "version" for a reused unit; every unit that ran must agree whole, and the
        # column's version is the library's (a unit that ran, else the bound keys' version: column_version below)
        # audit w1111a: and less the words of the WHOLE index ("verify_data", "verify_seal"), which move with any unit's
        # test: a reused unit's own data are the prior's by its key's "verify_part" (tools/release_changed.py). Until then
        # a column with one unit rerun for its tests and the others taken was refused here. The units that ran must agree
        # on them too: each document is compared with the first one and with the first that ran
        if doc is not None:
            prov = doc.get("provenance") or {}
            for other, theirs, was in provs[:1] + [p for p in provs if p[2] == "ran"][:1]:
                free = ("version",) if status == was == "ran" else REUSED_FREE
                if {k: v for k, v in prov.items() if k not in free} != {k: v for k, v in theirs.items() if k not in free}:
                    problems.append("unit %s: provenance %s is not unit %s's %s" % (
                        u, json.dumps(prov, sort_keys=True)[:160], other, json.dumps(theirs, sort_keys=True)[:160]))
                    break
            if status == "ran":
                ran_versions.add(str(prov.get("version")))
            provs.append((u, prov, status))
        if doc is None:
            status = ("timed out" if rc in TIMED_OUT else "crashed" if rc is not None and rc not in (0, 1, 4, 5)
                      else "no document")
            failed.append(u)
        else:
            if status == "ran" and (first is None or first_reused):
                first, first_reused = doc, False
            elif first is None:
                first, first_reused = doc, True
            cells += doc.get("cells") or []
            for k in COUNT_KEYS:
                counts[k] += int((doc.get("counts") or {}).get(k, 0))
        info[u] = {"exit": rc, "seconds": seconds, "status": status}
        if status == "reused":
            try:
                info[u]["from"] = (d / "reused").read_text().strip()
            except OSError:
                pass
        # lane w1114: a unit run in part (tools/ops/verify_parts.py `_joined`): its document says which of its tests this run
        # ran and which keep a prior record's verdict; its cells are all of them, held to the table's count above
        carried = ((doc or {}).get("tests") or {}).get("carried") if status == "ran" else None
        if carried:
            info[u].update(tests_carried=len(carried.get("tests") or {}), **{"from": carried.get("from", "")})
        lines.append("== unit %s: %s%s, exit %s, %d s" % (
            u, status, ", %d tests carried from %s" % (info[u]["tests_carried"], info[u]["from"]) if carried else "",
            "-" if rc is None else rc, seconds))
        try:
            text = (d / "core-verify.log").read_text(errors="replace").splitlines()
        except OSError:
            text = []
        lines += text if doc is not None else text[-20:]
    # lane w1438: a failed unit's tests by name, in the document and in the log, never only as lanes that are not there
    lost = []
    if failed:
        tests = unit_tests()
        for u in failed:
            # (lane w1473: a test that was left out was not asked: it is named as such and not as lost)
            lost += [dict(row, unit=u) for row in not_answered(out / "units" / u, [t for t in tests.get(u, []) if t[0] not in skipped.get(u, ())])]
        lines += ["NOT ANSWERED  %s  %s%s" % (row["lane"], row["why"], "; it runs on the fit of " + row["fit_of"]
                                               if row["fit_of"] else "") for row in lost]
    # every lane exactly once: no lane name in two cells, and a run of every unit with lanes covers the whole index
    seen, twice = set(), set()
    for c in cells:
        name = c.get("lane") if isinstance(c, dict) else None
        (twice if name in seen else seen).add(name)
    if twice:
        problems.append("lanes in more than one cell: " + ", ".join(sorted(str(n) for n in twice)[:12]))
    if set(u for u, n in per_unit.items() if n > 0) <= set(units) and not failed and len(cells) != total:
        problems.append("the units' cells are %d lanes, the index %d" % (len(cells), total))
    # audit changed-only: the column's version is the library's: the units that ran (one word), else the version the
    # bound keys name (OUT/unit-keys.json, copied by tools/release_changed.py plan only when bound); a reused unit's
    # document of another version never names the column's
    # Lane w1113: and so is the column's schema word (SCHEMA_WORDS): of a unit that ran (the units that ran agree on it,
    # above), else the bound keys'
    keys_version = keys_schema = None
    try:
        keys = json.loads((out / "unit-keys.json").read_text())
        keys_version, keys_schema = keys.get("version"), keys.get("schema_hash")
    except (OSError, ValueError, AttributeError):
        keys_version = keys_schema = None
    keys_schema = None if keys_schema in (None, "-") else str(keys_schema)
    ran_schemas = {str(prov["schema_hash"]) for _u, prov, was in provs if was == "ran" and prov.get("schema_hash")}
    if keys_schema and ran_schemas and ran_schemas != {keys_schema}:
        problems.append("the units that ran are of schema %s, the bound keys %s" % (", ".join(sorted(ran_schemas)),
                                                                                   keys_schema))
    column_schema = dict.fromkeys(SCHEMA_WORDS, keys_schema) if keys_schema and first_reused else {}
    if len(ran_versions) > 1:
        problems.append("the units that ran name versions %s: not one library" % ", ".join(sorted(ran_versions)))
    column_version = (sorted(ran_versions)[0] if ran_versions else keys_version)
    if keys_version and ran_versions and keys_version not in ran_versions:
        problems.append("the units that ran are of version %s, the bound keys %s" % (
            ", ".join(sorted(ran_versions)), keys_version))
    verdict, code = verdict_of(counts)
    if problems and code != EXIT_MISMATCH:
        verdict, code = "CANNOT RUN", EXIT_CANNOT_RUN
    if failed and code != EXIT_MISMATCH:
        verdict, code = "CANNOT RUN", EXIT_CANNOT_RUN
    merged = {
        "format": EVIDENCE_FORMAT,
        "provenance": dict((first or {}).get("provenance") or {},
                           **({"version": column_version} if column_version and first else {}), **column_schema),
        "contract": (first or {}).get("contract") or "",
        "selection": dict((first or {}).get("selection") or {}, units=list(units), lanes=[]),
        "cells": cells,
        "counts": counts,
        "verdict": verdict,
        "exit": code,
        "units": info,
        "not_answered": lost,  # lane w1438 (`not_answered`): no cell of `cells`, and in none of `counts`
        # lane w1473: not run here, and said so: {"lane", "unit"} (the key is there only where a column left a test out)
        **({"inherited": [{"lane": t, "unit": u} for u in units for t in skipped.get(u, ())]} if skipped else {}),
        # THE MACHINE THE COLUMN RAN ON (audit w525a; AGENTS.md "Two CPU architectures at the release"): this tool runs
        # where the units ran. The CPU columns are told apart by it (tools/ops/release_targets.py CPU_COLUMNS: x86-64
        # Linux, the references' column; Arm macOS, checked against them): tools/ops/gen_verify_table.py --record takes
        # references only from a document of the reference column's machine, and core_verify_admit.py refuses a CPU
        # column's document of another machine
        "machine": {"system": platform.system(), "arch": platform.machine()},
    }
    (out / "core-verify.json").write_text(json.dumps(merged, indent=1) + "\n")
    lines.append("units %d: %s" % (len(units), ", ".join("%s %s" % (u, info[u]["status"]) for u in units
                                                          if info[u]["status"] not in ("ran", "reused")) or "all ran"))
    lines.append("lanes %d: matched %d, differs %d, owed %d, refused %d, not on this column %d, unstable %d" % (
        len(cells), counts["matched"], counts["differs"], counts["owed"], counts["refused"], counts["not_on_column"],
        counts["unstable"]))
    lines.append("answers: correct %d, wrong %d, no expectation (digest only) %d, not judged %d" % (
        counts["answer_correct"], counts["answer_wrong"], counts["answer_none"], counts["answer_unjudged"]))
    if failed:
        lines.append("FAILED UNITS (crashed, timed out or no document; the others finished): %s; %d tests not answered (named above)"
                     % (", ".join(failed), len(lost)))
    for u in units:
        lines += ["INHERITED  %s  not run on this column: its bits follow from the tests src/core/verify_inherited.tsv names" % t for t in skipped.get(u, ())]
    for p in problems:
        lines.append("COVERAGE: " + p)
    lines.append("VERDICT: " + verdict)
    (out / "core-verify.log").write_text("\n".join(lines) + "\n")
    return code


def main(argv):
    if len(argv) < 2:
        print("usage: core_verify_merge.py OUT UNIT [UNIT ...]", file=sys.stderr)
        return 2
    return merge(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
