#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHICH OPERATIONS LACK WHICH CAPABILITY (docs/plans/OPEN_WORK_0.9.2.md "The four capabilities across EVERY algorithm, measured"):
composition, a gradient, a place in a saved Program, the planner's knowledge of it. Counted from the catalog, which reads each fact
where the library does (tools/ops/gen_catalog.py, built here in memory): nothing is measured, compiled or run.

    python3 tools/ops/capability_coverage.py                    write docs/tests/latest/capability_coverage.md and .tsv
    python3 tools/ops/capability_coverage.py --check            rc 1 with a line "CAPABILITY <what> <name>" per finding
    python3 tools/ops/capability_coverage.py --write-baseline   the baseline as it has to be (below); the first time: all that is owed

THE COLUMNS (COLUMNS below has what each counts). Every operation is in one of five, which add up to all of them: it has a gradient in
arguments that are named; it has a derivative rule whose arguments nothing names; none is defined, with its reason
(tools/ops/capability_facts.py REASONS); it is itself a derivative (`second`, by its name, in every family); or its rule is OWED.

THE CHECK, each finding a line:
  OWED         an operation without a gradient, a rule and a reason, that the baseline does not name: write its rule, or its line of
               src/core/schema/gradient_reasons.tsv (below)
  UNDECLARED   a differentiable operation of whose call src/autograd/op_declared.mojo tells the planner nothing. A function is named by its
               path; every method of a class is one finding, "@state", the mark such a call carries: it may write its object's state
  UNNAMED      a derivative rule none of whose arguments its words or a verify test name: its family's `words` have to list them
  NUMBER       a derivative rule's number that two families hold, with both: the later one takes numbers that nobody holds
  REASON       a line of gradient_reasons.tsv that speaks of no operation without a gradient, and which it is: the operation has one now,
               or the catalog has none of that name
  BASELINE     a line of the baseline that is no longer so: --write-baseline deletes it
  UNREAD       a family whose words tools/ops/rule_readers.py can not read: until it can, what its rules serve is not counted
A new family that this reader can not even ask (its rows are not found, a constant does not run) ends the check with its name.

A NEW OPERATION WITHOUT A GRADIENT, the one way: a line of src/core/schema/gradient_reasons.tsv under a heading of its family's, at the
end of the file: its reason, or `owed` and what the derivative is. For `owed`, then --write-baseline.
THE BASELINE, tools/ops/capability_baseline.tsv (what, name), is written by --write-baseline and by no hand. It keeps the lines that are
still so and drops the others; it ADDS a line only for an operation that gradient_reasons.tsv names, by its whole path, as owed. An
operation that lost its rule is no such line: it fails until somebody has written what is owed.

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
import rule_readers  # noqa: E402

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
     lambda e: e["gradient_reason"] not in (None, capability_facts.OWED, capability_facts.SECOND)),
    ("second_order", "it is itself the derivative of another operation and has no rule: its own is a second derivative",
     lambda e: e["gradient_reason"] == capability_facts.SECOND),
    ("owed", "its derivative is defined and its rule is not written", facet("gradient_owed")),
    ("optimizer_declared", "the planner of a Program is told what a call of it does to its operands' storage",
     facet("optimizer_declared")),
    ("repeatable", "a function that declares that two equal calls are one", facet("repeatable")),
    ("elementwise", "a function that declares that it is elementwise in its arrays", facet("elementwise")),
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
    lines += ["", "`operations` is the sum of `differentiable`, `rule_unnamed`, `none_defined`, `second_order` and `owed`.", "",
              "## Why no derivative is defined", ""]
    lines += table(["reason", "operations", "what it says"],
                   [["`%s`" % r, reasons[r], what] for r, what in capability_facts.REASONS.items() if r != capability_facts.SECOND])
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

def needed(entries):
    """{(what, name): how many operations} that the check has to find in the baseline."""
    found = collections.Counter(("OWED", e["path"]) for _, e in entries if e["gradient_reason"] == capability_facts.OWED)
    found.update(("UNDECLARED", e["path"] if e["kind"] == "function" else capability_facts.STATE_MARK) for _, e in entries
                 if e["gradient_reason"] is None and "program_capturable" in e["facets"] and "optimizer_declared" not in e["facets"])
    return found


def stated(found, reasons):
    """Those of `found` that the table of reasons itself says are owed, each by its whole path: what --write-baseline may add."""
    return {(what, name) for what, name in found if what == "OWED" and reasons.get(name, ("",))[0] == capability_facts.OWED}


def read_baseline(path):
    if not path.is_file():
        return set()
    return {tuple(line.split("\t", 1)) for line in path.read_text().split("\n") if line and not line.startswith("#")}


def baseline_text(rows):
    head = ("# What tools/ops/capability_coverage.py --check lets pass: an operation whose derivative rule is not written (OWED), one the\n"
            "# planner is told nothing of (UNDECLARED). WRITTEN BY --write-baseline, never by hand: a line that is no longer so fails the\n"
            "# check, and one is added only for an operation that src/core/schema/gradient_reasons.tsv names as owed.\n")
    return head + "".join("%s\t%s\n" % r for r in sorted(rows))


def idle_reasons(entries, rows):
    """[(a line of the table of reasons that speaks of no operation without a gradient, which of the two it is)]. (An object made by a
    named constructor has its class's line: the class is an operation too, so the line is not idle.)"""
    used = {capability_facts.row_of(rows, e["path"]) for _, e in entries if e["gradient_reason"]}
    known = {capability_facts.row_of(rows, e["path"]) for _, e in entries}
    return [(name, "it has a gradient" if name in known else "the catalog has no operation of this name")
            for name in sorted(set(rows) - used)]


def findings(entries, found, baseline, idle, shared, notes):
    out = ["CAPABILITY %s %s%s" % (what, name, " (%d operations)" % count if count > 1 else "")
           for (what, name), count in sorted(found.items()) if (what, name) not in baseline]
    out += ["CAPABILITY BASELINE %s\t%s" % row for row in sorted(baseline - set(found))]
    out += ["CAPABILITY REASON %s: %s" % row for row in idle]
    out += ["CAPABILITY UNNAMED %s" % e["path"] for _, e in entries if not e["differentiable_in"] and e["gradient_reason"] is None]
    out += ["CAPABILITY NUMBER %s: held by %s" % (first if first == last else "%d to %d" % (first, last), " and ".join(holders))
            for first, last, holders in shared]
    return out + ["CAPABILITY %s" % note for note in notes if note.startswith(gen_catalog.UNREAD)]


def main(argv=None, source=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="compare with the baseline; writes nothing")
    what.add_argument("--write-baseline", action="store_true",
                      help="write the baseline: without what is no longer so, with what the table of reasons says is owed")
    args = ap.parse_args(argv)
    try:
        source = source or gen_catalog.Source(commit="")
        files, notes = gen_catalog.catalog_files(source)
        shared = source.rules.shared_numbers() if args.check else []
    except (gen_catalog.CatalogError, rule_readers.Unread) as why:
        print("CAPABILITY %s %s" % (gen_catalog.UNREAD, why))
        return 1
    entries = entries_of(files)
    found = needed(entries)
    path = repo / BASELINE
    unread = [note for note in notes if note.startswith(gen_catalog.UNREAD)]
    if unread and not args.check:  # (what can not be read would be written down as owed, or not counted)
        print("\n".join("CAPABILITY %s" % note for note in unread))
        return 1
    if args.write_baseline:
        before = read_baseline(path)
        rows = set(found) & (before | stated(found, source.reasons)) if path.is_file() else set(found)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(baseline_text(rows))
        print("capability_coverage: %s: %d lines (%d added, %d dropped)" % (BASELINE, len(rows), len(rows - before), len(before - rows)))
        return 0
    total = sum(counts_of(entries).values(), collections.Counter())
    said = ", ".join("%d %s" % (total[name], name) for name, _, _ in COLUMNS)
    if args.check:
        lines = findings(entries, found, read_baseline(path), idle_reasons(entries, source.reasons), shared, notes)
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
