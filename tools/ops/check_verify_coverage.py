#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""EVERY PUBLIC NAME IS EXECUTED BY A VERIFY LANE, OR SAYS WHY NOT (lane verify-cover2, 2026-12-10).

Andrew, 2026-12-10: "we need to know and cover everything; verification lives in the core". The answer comes from the
core's own data: tools/ops/gen_verify_table.py writes src/core/verify_coverage.tsv beside the verify table, one row per
estimator and public function of capi/mojolearn_api.json with the verify lanes that EXECUTE it (its own lane, and every
lane whose makes, calls, named constructors or answered states reach it; read from each lane's source, never matched
by name; a lane that only expects a refusal never counts). The same table is compiled into the core (core/
verify_table.mojo VERIFY_COVERAGE_BY) and answered at run time by `verify --coverage` (fields covered / covered_by).

A row that no lane executes passes only when tools/ops/verify_coverage_exempt.tsv lists it, with its class and one
sentence why: a helper that computes nothing a device could change (a configuration, a specification, a record), a
verification tool (the verify itself runs it), a fast-only kernel (the verify runs identical libraries), or a name
another lane covers under a different name (the lane named). A public name that refuses every call has no class: it is
served, or it is not exposed. An exemption for a name a lane now executes is stale and fails too, as does one for a
name the manifest no longer has: the file never outlives its reason.

    check_verify_coverage.py [--table PATH] [--exempt PATH]
        one line per finding:
          VERIFY_UNCOVERED <kind> <name>: <the generator's why>
          VERIFY_EXEMPT_STALE <name>: executed by <n> lane(s); remove its exemption
          VERIFY_EXEMPT_UNKNOWN <name>: no estimator or function of the manifest
          VERIFY_EXEMPT_DANGLING <name>: covered-by <x> names no lane of the table and no row a lane executes
          VERIFY_EXEMPT_BAD <line>: <what is wrong>
        then `check_verify_coverage: <rows> rows, <executed> executed by a lane, <exempt> exempt, <n> problems`;
        exit 1 on any finding (2: the table is missing: run python3 tools/ops/gen_verify_table.py)

    check_verify_coverage.py --methods [--tsv PATH] [--jobs N] [--owed PATH] [--write-owed]
        THE METHOD LEVEL: a class counts as executed when one of its methods is. This mode has one row per public
        (class, method) and per public function: judged by a value a test states for THAT call's own answer, judged
        through another call (a rule and the carrying test named in the row), one of verify's own commands, judged by the
        native check the row names, only digested, only executed inside
        another endpoint's test, or reached by none. tools/ops/verify_method_coverage.py defines the words and does the
        reading, over every core. Prints one line a family and the totals; and, against the committed list of names
        nothing judges yet (tools/ops/verify_methods_owed.tsv, which only shrinks):
          VERIFY_METHOD_UNJUDGED <name>: ...   a name nothing judges that the list does not have
          VERIFY_METHOD_STALE <name>: ...      a name of the list that is judged now, or is no public name
        exit 1 on either; with no list it reports and passes.

Runs with the generator checks (the orchestrator's merge script, after `gen_verify_table.py --check`); its test is
tools/tests/test_check_verify_coverage.py. Pure Python, no dependency. The name level is serial by nature: two text
files of about a thousand rows read once, a dictionary lookup per row (milliseconds); no unit worth a core or a
worker's start-up.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "src" / "core" / "verify_coverage.tsv"
EXEMPT = ROOT / "tools" / "ops" / "verify_coverage_exempt.tsv"
OWED = ROOT / "tools" / "ops" / "verify_methods_owed.tsv"
sys.path.insert(0, str(Path(__file__).resolve().parent))  # (the method-level mode's module, and its workers')
#: the classes an exemption may give (module note)
CLASSES = {"helper", "verification-tool", "fast-only", "covered-by"}
#: the table's columns (tools/ops/gen_verify_table.py `coverage_tsv_text`)
COLUMNS = ["name", "kind", "own", "covered", "lanes", "refused_by", "why"]


def read_table(path):
    """{name: row dict} of the generated table; raises ValueError on a malformed file."""
    rows = {}
    header = None
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        cells = line.split("\t")
        if header is None:
            if cells != COLUMNS:
                raise ValueError("%s:%d: the header is not %s" % (path, n, "\t".join(COLUMNS)))
            header = cells
            continue
        if len(cells) != len(COLUMNS) or not cells[3].isdigit():
            raise ValueError("%s:%d: a row is %d tab-separated cells, covered a count" % (path, n, len(COLUMNS)))
        row = dict(zip(COLUMNS, cells))
        row["covered"] = int(row["covered"])
        rows[row["name"]] = row
    if header is None:
        raise ValueError("%s: no header row" % path)
    return rows


def read_exempt(path):
    """({name: (class, reason)}, [problems]) of the exemptions file: name <TAB> class <TAB> reason, '#' comments."""
    exempt, problems = {}, []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != 3 or not all(c.strip() for c in cells):
            problems.append("VERIFY_EXEMPT_BAD %d: a line is name <TAB> class <TAB> reason" % n)
            continue
        name, cls, reason = (c.strip() for c in cells)
        base = cls.split(":", 1)[0]
        if base not in CLASSES or (base == "covered-by") != (":" in cls):
            problems.append("VERIFY_EXEMPT_BAD %d: class %r is one of %s (covered-by:<the lane or name>)" % (
                n, cls, ", ".join(sorted(CLASSES))))
            continue
        if name in exempt:
            problems.append("VERIFY_EXEMPT_BAD %d: %s is listed twice" % (n, name))
            continue
        exempt[name] = (cls, reason)
    return exempt, problems


def lane_names(rows):
    """The names of every lane that executes some row (the table's `lanes` cells: name[arms] joined by '; ')."""
    names = set()
    for row in rows.values():
        for word in row["lanes"].split("; ") if row["lanes"] else []:
            names.add(word.split("[", 1)[0])
    return names


def problems_of(rows, exempt):
    """The findings (module note), in table order then exemption order. Audit verify-cover2: a covered-by exemption
    names a lane that executes some row, or a row some lane executes; one naming neither (a lane renamed or removed,
    a row no lane runs) is VERIFY_EXEMPT_DANGLING, so the claim "covered under another name" is checked, not taken."""
    out = []
    for name, row in rows.items():
        if row["covered"] == 0 and name not in exempt:
            out.append("VERIFY_UNCOVERED %s %s: %s" % (row["kind"], name, row["why"]))
    lanes = None
    for name, (cls, _reason) in exempt.items():
        row = rows.get(name)
        if row is None:
            out.append("VERIFY_EXEMPT_UNKNOWN %s: no estimator or function of the manifest" % name)
        elif row["covered"] > 0:
            out.append("VERIFY_EXEMPT_STALE %s: executed by %d lane(s); remove its exemption" % (name, row["covered"]))
        elif cls.startswith("covered-by:"):
            target = cls.split(":", 1)[1]
            if lanes is None:
                lanes = lane_names(rows)  # once, for the first covered-by exemption
            if target not in lanes and not (target in rows and rows[target]["covered"] > 0):
                out.append("VERIFY_EXEMPT_DANGLING %s: covered-by %s names no lane of the table and no row a lane "
                           "executes" % (name, target))
    return out


def methods_main(args):
    """The method-level mode (module note): the table, the summary by family, and the findings against the committed
    list of owed names."""
    import verify_method_coverage as M
    rows, tests = M.read_all(args.jobs)
    if args.tsv:
        Path(args.tsv).write_text(M.table_text(rows))
    owed = M.owed_names(rows)
    if args.write_owed:
        Path(args.owed).write_text(M.owed_text(owed))
    listed = M.read_owed(args.owed)
    found = M.ratchet_problems(owed, listed) if listed is not None else []
    for line in found + M.summary_lines(rows, tests):
        print(line)
    if listed is None:
        print("check_verify_coverage --methods: no %s: nothing is refused (write it with --write-owed)" % args.owed)
    return 1 if found else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--exempt", default=str(EXEMPT))
    ap.add_argument("--methods", action="store_true", help="one row per public method and function (module note)")
    ap.add_argument("--tsv", default="", help="with --methods: write the table there")
    ap.add_argument("--jobs", type=int, default=0, help="with --methods: processes (0: every core)")
    ap.add_argument("--owed", default=str(OWED), help="with --methods: the committed list of names nothing judges yet")
    ap.add_argument("--write-owed", action="store_true", help="with --methods: write that list from this tree")
    args = ap.parse_args(argv)
    if args.methods:
        return methods_main(args)
    if not Path(args.table).exists():
        print("check_verify_coverage: %s is missing: run python3 tools/ops/gen_verify_table.py" % args.table)
        return 2
    try:
        rows = read_table(args.table)
    except ValueError as e:
        print("check_verify_coverage: %s" % e)
        return 1
    exempt, found = read_exempt(args.exempt)
    found += problems_of(rows, exempt)
    for line in found:
        print(line)
    executed = sum(1 for r in rows.values() if r["covered"] > 0)
    print("check_verify_coverage: %d rows, %d executed by a lane, %d exempt, %d problems" % (
        len(rows), executed, sum(1 for n in exempt if n in rows and rows[n]["covered"] == 0), len(found)))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
