#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHICH OPERATIONS LACK WHICH CAPABILITY (docs/plans/OPEN_WORK_0.9.2.md "The four capabilities across EVERY algorithm, measured"):
composition, a gradient, a place in a saved Program, the planner's knowledge of it. Counted from the catalog, which reads each fact
where the library does (tools/ops/gen_catalog.py, built here in memory): nothing is measured, compiled or run.

    python3 tools/ops/capability_coverage.py                    write docs/tests/latest/capability_coverage.md and .tsv
    python3 tools/ops/capability_coverage.py --check            rc 1 with a line "CAPABILITY <what> <name>" per finding
    python3 tools/ops/capability_coverage.py --write-baseline   the baseline without what is no longer owed (the first time: all of it)

THE COLUMNS (COLUMNS below has what each counts). Every operation is in one of four, which add up to all of them: it has a gradient in
arguments that are named; it has a derivative rule whose arguments nothing names; none is defined, with its reason
(tools/ops/capability_facts.py REASONS); or its rule is OWED.

THE CHECK, each finding a line:
  OWED         an operation without a gradient, a rule and a reason, that the baseline does not name: write its rule, or its reason where
               none is defined (src/core/schema/gradient_reasons.tsv)
  UNDECLARED   a differentiable operation of which src/autograd/op_declared.mojo tells the planner nothing. Every public function is one
               operation code, so this is one finding, "node 310", as long as that file answers by the code; the baseline names it
  REASON       a line of gradient_reasons.tsv that speaks of no operation without a gradient: the operation has one now, or is gone
  BASELINE     a line of the baseline that is no longer so: delete it (--write-baseline does)
  UNREAD       a family's words of its rules that tools/ops/rule_readers.py can not read: until it can, their arguments are not counted
THE BASELINE, tools/ops/capability_baseline.tsv (what, name), ONLY SHRINKS: --write-baseline adds no line to a file that is there, and a
line that is no longer needed fails.

The report has no date and no commit: the same sources write the same bytes. PARALLEL: gen_catalog.py's (its files and operations over the
cores); the counting here is one pass over a few thousand rows.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_facts  # noqa: E402
import gen_catalog  # noqa: E402

REPORT = "docs/tests/latest/capability_coverage"
BASELINE = "tools/ops/capability_baseline.tsv"


def facet(name):
    return lambda e: name in e["facets"]


#: a column's name, what it counts, whether an entry of the catalog counts in it
COLUMNS = (
    ("operations", "every public function and estimator", lambda e: True),
    ("composable", "a call of a Session, or a member of another estimator", facet("composable")),
    ("program_capturable", "a saved Program can hold a call of it", facet("program_capturable")),
    ("differentiable", "a gradient passes in arguments that are named", facet("differentiable")),
    ("rule_unnamed", "it has a derivative rule, and nothing names the arguments it serves",
     lambda e: not e["differentiable_in"] and e["gradient_reason"] is None),
    ("none_defined", "it has no derivative, and why is said",
     lambda e: e["gradient_reason"] not in (None, capability_facts.OWED)),
    ("owed", "its derivative is defined and its rule is not written", facet("gradient_owed")),
    ("optimizer_declared", "the planner of a Program is told what a call of it reads and keeps", facet("optimizer_declared")),
    ("fits_on_device", "a verify test counts no copy to or from the device", facet("fits_on_device")),
    ("verified", "at least one verify test runs it", facet("verified")),
)


# ---- the catalog's entries

def entries_of(files):
    """[(domain, entry)] of a catalog's files, in the index's order."""
    out = []
    for line in files["index.tsv"].decode().split("\n")[:-1]:
        row = line.split("\t")
        start = int(row[5])
        out.append((row[2], json.loads(files["shards/" + row[4]][start:start + int(row[6])])))
    return out


def counts_of(entries):
    """{a domain: Counter of COLUMNS}."""
    counts = {}
    for domain, e in entries:
        counts.setdefault(domain, collections.Counter()).update(name for name, _, counted in COLUMNS if counted(e))
    return counts


# ---- the report

def table(head, rows):
    return ["| %s |" % " | ".join(map(str, r)) for r in [head, ["---"] + ["---:"] * (len(head) - 1)] + rows]


def share(count, of):
    return "%d (%d%%)" % (count, round(100 * count / of)) if of else "0"


def markdown(entries):
    names = [name for name, _, _ in COLUMNS]
    counts = counts_of(entries)
    total = sum(counts.values(), collections.Counter())
    kinds = counts_of((e["kind"], e) for _, e in entries)
    reasons = collections.Counter(e["gradient_reason"] for _, e in entries if e["gradient_reason"])
    whole = [["all"] + [share(total[n], total["operations"]) if n != "operations" else total[n] for n in names]]
    whole += [["%ss" % kind] + [share(c[n], c["operations"]) if n != "operations" else c[n] for n in names]
              for kind, c in sorted(kinds.items())]
    by_domain = [["`%s`" % d] + [c[n] for n in names] for d, c in sorted(counts.items(), key=lambda kv: (-kv[1]["owed"], kv[0]))]
    lines = ["# What each operation can do", "",
             "Written by `python3 tools/ops/capability_coverage.py` from the catalog; every run writes it whole. The names behind the",
             "counts of `owed` and `rule_unnamed` are in `capability_coverage.tsv`.", ""]
    lines += table([""] + names, whole) + [""]
    lines += ["- `%s`: %s" % (name, what) for name, what, _ in COLUMNS]
    lines += ["", "`operations` is the sum of `differentiable`, `rule_unnamed`, `none_defined` and `owed`.", "",
              "## Why no derivative is defined", ""]
    lines += table(["reason", "operations", "what it says"],
                   [["`%s`" % r, reasons[r], what] for r, what in capability_facts.REASONS.items()])
    lines += ["", "## By domain, the most owed first", ""] + table(["domain"] + names, by_domain)
    return "\n".join(lines) + "\n"


def rows_of(entries):
    """The .tsv: what, domain, name, value; the counts first, then a line per operation that is owed or whose rule names nothing."""
    rows = [("what", "domain", "name", "value")]
    for domain, c in sorted(counts_of(entries).items()):
        rows += [("count", domain, name, str(c[name])) for name, _, _ in COLUMNS]
    held = {name: counted for name, _, counted in COLUMNS}
    for what in ("owed", "rule_unnamed"):
        rows += [(what, domain, e["path"], e["kind"]) for domain, e in entries if held[what](e)]
    return "".join("\t".join(r) + "\n" for r in rows)


# ---- the check

def needed(entries, node_declares, node):
    """{(what, name): how many operations} that the check has to find in the baseline."""
    found = collections.Counter(("OWED", e["path"]) for _, e in entries if e["gradient_reason"] == capability_facts.OWED)
    found.update(("UNDECLARED", e["path"] if node_declares else node) for _, e in entries
                 if e["gradient_reason"] is None and "program_capturable" in e["facets"] and "optimizer_declared" not in e["facets"])
    return found


def read_baseline(path):
    if not path.is_file():
        return set()
    return {tuple(line.split("\t", 1)) for line in path.read_text().split("\n") if line and not line.startswith("#")}


def baseline_text(rows):
    head = ("# What tools/ops/capability_coverage.py --check lets pass: an operation whose derivative rule is not written (OWED), one the\n"
            "# planner is told nothing of (UNDECLARED). It only shrinks: a line that is no longer so fails the check, and --write-baseline\n"
            "# adds none.\n")
    return head + "".join("%s\t%s\n" % r for r in sorted(rows))


def idle_reasons(entries, rows):
    """The lines of the table of reasons that speak of no operation without a gradient. (An object made by a named constructor has its
    class's line: the class is an operation too, so the line is not idle.)"""
    used = {capability_facts.row_of(rows, e["path"]) for _, e in entries if e["gradient_reason"]}
    return sorted(set(rows) - used)


def findings(found, baseline, idle, notes):
    out = ["CAPABILITY %s %s%s" % (what, name, " (%d operations)" % count if count > 1 else "")
           for (what, name), count in sorted(found.items()) if (what, name) not in baseline]
    out += ["CAPABILITY BASELINE %s\t%s" % row for row in sorted(baseline - set(found))]
    out += ["CAPABILITY REASON %s" % name for name in idle]
    return out + ["CAPABILITY UNREAD %s" % note for note in notes if "could not be read" in note]


def main(argv=None, source=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="compare with the baseline; writes nothing")
    what.add_argument("--write-baseline", action="store_true", help="write the baseline without what is no longer so")
    args = ap.parse_args(argv)
    try:
        source = source or gen_catalog.Source(commit="")
        files, notes = gen_catalog.catalog_files(source)
    except gen_catalog.CatalogError as why:
        print("capability_coverage: %s" % why)
        return 1
    entries = entries_of(files)
    found = needed(entries, capability_facts.node_declares(), "node %d" % capability_facts.node_code())
    path = repo / BASELINE
    if args.write_baseline:
        rows = set(found) & read_baseline(path) if path.is_file() else set(found)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(baseline_text(rows))
        print("capability_coverage: %s: %d lines" % (BASELINE, len(rows)))
        return 0
    total = sum(counts_of(entries).values(), collections.Counter())
    said = ", ".join("%d %s" % (total[name], name) for name, _, _ in COLUMNS)
    if args.check:
        lines = findings(found, read_baseline(path), idle_reasons(entries, source.reasons), notes)
        for line in lines:
            print(line)
        print("capability_coverage: %s; %d problems" % (said, len(lines)))
        return 1 if lines else 0
    for note in notes:
        print("capability_coverage: note: %s" % note)
    for suffix, text in ((".md", markdown(entries)), (".tsv", rows_of(entries))):
        out = repo / (REPORT + suffix)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    print("capability_coverage: %s.md and .tsv: %s" % (REPORT, said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
