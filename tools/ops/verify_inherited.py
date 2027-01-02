# SPDX-License-Identifier: Apache-2.0
"""THE TESTS A GPU COLUMN OF A RELEASE MAY LEAVE OUT, and what has to stand in their place (lane w1473). A test of a function whose answer is a program
may follow from the composition tests: src/core/verify_inherited.tsv says which do and from which tests, as tools/ops/gen_verify_table.py derived it
(tools/ops/program_compositions.py THE MARK). Read by the release's tools, and by nothing of the product or of a user's verify, which runs every test.

OFF, until Andrew says so (AGENTS.md "Algorithms are composable programs": for 0.9.2 every function is verified on every column, marked or not). Nothing
gives the switch.

WHO DOES WHAT, all of it only where a column is run with `core_verify_column.sh --inherit`:
  tools/release_changed.py `plan`        takes the tests of `left_out` off what the column runs and writes them to OUT/inherited.json
  tools/ops/verify_parts.py, core_verify_merge.py   hold the column to the index less those, and name them in the document ("inherited"): they have no
                                         cell, no digest and no outcome, and are in none of the counts
  tools/ops/core_verify_admit.py         `judged`: each is listed as inherited, with its evidence, only where that evidence ran and MATCHED on that very
                                         column and the test itself ran and was right on the CPU columns; else the admission fails, naming what is missing

NEVER LEFT OUT: a test on a CPU column (a writer of programs is host code, which the two CPU columns run); every test of a unit (a unit is never
skipped whole); a test the table does not say follows."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "src" / "core" / "verify_inherited.tsv"
#: the file of a column run that says what it left out: {unit: [tests]}
NOTE = "inherited.json"
#: the CPU library's name (the column tool's `name`): its columns run every test
HOST_LIBRARY = "mojolearn_core"


class TableError(Exception):
    """The table does not read."""


def table(path=None):
    """{a test that follows: [the tests it follows from]}."""
    out = {}
    lines = Path(path or TABLE).read_text(encoding="utf-8").splitlines()
    for at, line in enumerate(lines, 1):
        if not line or line.startswith("#") or line.startswith("test\t"):
            continue
        columns = line.split("\t")
        if len(columns) != 6 or columns[1] not in ("inherited", "runs"):
            raise TableError("%s line %d is no row of it" % (Path(path or TABLE).name, at))
        if columns[1] == "inherited":
            out[columns[0]] = columns[5].split(",")
    return out


def left_out(lanes, name, follows=None):
    """{a unit: [its tests that the column of library NAME leaves out]}. LANES: {unit: [tests]}."""
    if name == HOST_LIBRARY:
        return {}
    follows = table() if follows is None else follows
    out = {unit: [t for t in tests if t in follows] for unit, tests in lanes.items()}
    # (the tests left are asked for by name in a comma list, as release_changed.py asks for a part of a unit)
    return {unit: tests for unit, tests in out.items() if tests and len(tests) < len(lanes[unit]) and not any("," in t for t in lanes[unit])}


def note(out):
    """What the column run OUT left out; {} for a run that left nothing."""
    path = Path(out) / NOTE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def without(lanes, skipped):
    """LANES less what was left out."""
    return {unit: [t for t in tests if t not in set(skipped.get(unit, ()))] for unit, tests in lanes.items()}


def judged(docs, cpu_columns, follows=None):
    """([{"lane", "column", "evidence": how many tests, "tests": [them]}], [{"lane", "column", "text"}]): what each column's document says it
    inherited, and what does not stand. DOCS: {column: its document}."""
    asked = [(column, str(row.get("lane"))) for column, doc in docs.items() for row in doc.get("inherited") or ()]
    if not asked:
        return [], []
    follows = table() if follows is None else follows
    cells = {column: {str(c.get("lane")): c for c in doc.get("cells") or ()} for column, doc in docs.items()}
    stands, falls = [], []

    def good(column, test):
        c = cells[column].get(test)
        return c is not None and str(c.get("outcome")).upper() == "MATCHED" and str(c.get("answer")).upper() in ("CORRECT", "NONE")
    for column, test in sorted(asked):
        why = ""
        if column in cpu_columns:
            why = "a CPU column leaves no test out"
        elif test not in follows:
            why = "the table does not say that it follows from other tests"
        elif test in cells[column]:
            why = "it has a cell too"
        else:
            lacks = [t for t in follows[test] if not good(column, t)]
            hosts = [c for c in cpu_columns if c in docs and not good(c, test)]
            if lacks:
                why = "%d of its %d tests did not run and match on this column: %s" % (len(lacks), len(follows[test]), ", ".join(lacks[:4]))
            elif hosts:
                why = "it did not run and match on %s" % ", ".join(hosts)
        if why:
            falls.append({"lane": test, "column": column, "text": why})
        else:
            stands.append({"lane": test, "column": column, "evidence": len(follows[test]), "tests": follows[test]})
    return stands, falls
