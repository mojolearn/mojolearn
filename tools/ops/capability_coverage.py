#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHICH OPERATIONS LACK WHICH CAPABILITY (docs/plans/OPEN_WORK_0.9.2.md "The four capabilities across EVERY algorithm, measured"):
composition, a gradient and a gradient's gradient, a place in a saved Program, the planner's knowledge of it, arrays that stay on the GPU.
Counted from the catalog, which reads each fact where the library does (tools/ops/gen_catalog.py, built here in memory): nothing is
measured, compiled or run.

    python3 tools/ops/capability_coverage.py                    write docs/tests/latest/capability_coverage.md and .tsv
    python3 tools/ops/capability_coverage.py --check            rc 1 with a line "CAPABILITY <what> <name>" per finding
    python3 tools/ops/capability_coverage.py --write-baseline   the baseline as it has to be (below); the first time: all that is owed
    python3 tools/ops/capability_coverage.py --record cuda=FILE --commit SHA
                                                                what a verify run on a GPU says of the tests that count copies (THE RECORD)

THE COLUMNS (COLUMNS below has what each counts). Every operation is in one of five, which add up to all of them: it has a gradient in
arguments that are named; it has a derivative rule whose arguments nothing names; none is defined, with its reason
(tools/ops/capability_facts.py REASONS); it is itself a derivative (`second`, by its name, in every family); or its rule is OWED. And
every operation is in one of five (RESIDENCY there): resident, written, host_stated, inapplicable, missing.

THE RECORD, docs/tests/latest/residency_passed.tsv (capability_facts.py PASSED): that a zero-copy test is WRITTEN is read from the verify tests;
that it PASSED is read from here, by vendor. `--record <vendor>=FILE` takes the evidence document of a verify run on that vendor's GPU (the
core-verify.json of tools/ops/core_verify_column.sh, or `python -m mojolearn verify --json-out`; gzipped or not): a test that it says MATCHED,
its answer CORRECT, gets its line; one that it says anything else of loses it; one that it did not run keeps it. A line holds the key of the
test's text, so a test that is changed since is `written` again, and the commit of the run (`--commit`): the tests of this checkout have to be
that commit's. A run of the CPU library is refused: every count is 0 there. An operation is `resident` when every test that decides it passed
on one vendor; its columns by vendor say on which.

THE CHECK, each finding a line:
  OWED         an operation without a gradient, a rule and a reason, that the baseline does not name: write its rule, or its line of
               src/core/schema/gradient_reasons.tsv (below)
  UNDECLARED   a differentiable operation of whose call src/autograd/op_declared.mojo tells the planner nothing. A function is named by its
               path; every method of a class is one finding, "@state", the mark such a call carries: it may write its object's state
  RESIDENCY    an operation of the class `missing` (capability_facts.py RESIDENCY) that tools/ops/residency_baseline.tsv does not name: no
               verify test counts its copies between host and device and nothing states one. Its test is generated:
               tools/ops/gen_residency_tests.py, which says why where it writes none (--why)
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
operation that lost its rule is no such line: it fails until somebody has written what is owed. tools/ops/residency_baseline.tsv is the same
of RESIDENCY: written whole when there is none, and from then on it only shrinks.

The report has no date and no commit: the same sources write the same bytes. PARALLEL: gen_catalog.py's (its files and operations over the
cores); the counting here is one pass over a few thousand rows.
"""
import argparse
import collections
import functools
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import capability_facts  # noqa: E402
import gen_catalog  # noqa: E402
import rule_readers  # noqa: E402

REPORT = "docs/tests/latest/capability_coverage"
BASELINE = "tools/ops/capability_baseline.tsv"
RESIDENCY_BASELINE = "tools/ops/residency_baseline.tsv"


def facet(name):
    return lambda e: name in e["facets"]


def residency(word):
    return lambda e: e.get("residency") == word


def rule_form(word):
    """Whether a function's rule is written in the form `word` (tools/ops/rule_readers.py `rule_forms`, read from the families' own
    `stated`; lane w1376). A function alone: a class's methods have lines of their own forms."""
    return lambda e: e["kind"] == "function" and forms_read().get(e["path"]) == word


@functools.lru_cache(maxsize=None)
def forms_read():
    """rule_readers.py `rule_forms`, once; {} where a family's `find` does not run: the check's UNREAD line names that family (`main`),
    and no form is counted until it is read."""
    try:
        return rule_readers.rule_forms()
    except rule_readers.Unread:
        return {}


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
    ("rule_derived", "a function whose rule is its own formula, stated once: the backward and the guard are derived from it",
     rule_form(rule_readers.DERIVED)),
    ("rule_table", "a function whose rule is a row of the table of partial derivatives, each in the form that keeps its digits",
     rule_form(rule_readers.TABLE)),
    ("rule_written", "a function whose family writes the backward itself (an adjoint, a transposed evaluation, an implicit solve)",
     rule_form(rule_readers.WRITTEN)),
    ("rule_form_unread", "a function whose family's `stated` the reader could not run: neither count holds it",
     rule_form(rule_readers.FORM_UNREAD)),
    ("optimizer_declared", "the planner of a Program is told what a call of it does to its operands' storage",
     facet("optimizer_declared")),
    ("repeatable", "a function that declares that two equal calls are one", facet("repeatable")),
    ("elementwise", "a function that declares that it is elementwise in its arrays", facet("elementwise")),
    ("twice_differentiable", "the derivative rule can itself be differentiated: a second derivative, or a Jacobian's product, of a "
     "program that calls it (`differentiable` speaks of the first derivative)", facet("twice_differentiable")),
    ("resident", "PASSED: " + capability_facts.RESIDENCY[capability_facts.RESIDENT], residency(capability_facts.RESIDENT)),
    *(("resident_" + name, "of those, on %s" % name, lambda e, name=name: name in (e.get("resident_on") or ()))
      for name in capability_facts.VENDORS.values()),
    ("written", capability_facts.RESIDENCY[capability_facts.WRITTEN], residency(capability_facts.WRITTEN)),
    ("backward_on_device", "PASSED: its verify tests count no copy up to the end of its backward, in every function that its derivative "
     "rule calls, and passed on a GPU", facet("backward_on_device")),
    ("backward_written", "a verify test states that count of its backward, whether or not a GPU has passed it", facet("backward_written")),
    ("host_stated", capability_facts.RESIDENCY[capability_facts.HOST_STATED], residency(capability_facts.HOST_STATED)),
    ("inapplicable", capability_facts.RESIDENCY[capability_facts.INAPPLICABLE], residency(capability_facts.INAPPLICABLE)),
    ("missing", capability_facts.RESIDENCY[capability_facts.MISSING], residency(capability_facts.MISSING)),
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
             "counts of `owed`, `rule_unnamed`, `written`, `host_stated` (with what is stated) and `missing` are in `capability_coverage.tsv`.", ""]
    lines += table([""] + names, whole) + [""]
    lines += ["- `%s`: %s" % (name, what) for name, what, _ in COLUMNS]
    lines += ["", "`operations` is the sum of `differentiable`, `rule_unnamed`, `none_defined`, `second_order` and `owed`, and again of",
              "`resident`, `written`, `host_stated`, `inapplicable` and `missing`. `written` says that a test exists, `resident` that a GPU",
              "passed it (`residency_passed.tsv`). `missing` is a lack of evidence, not a copy that was seen.", "",
              "## Why no derivative is defined", ""]
    lines += table(["reason", "operations", "what it says"],
                   [["`%s`" % r, reasons[r], what] for r, what in capability_facts.REASONS.items() if r != capability_facts.SECOND])
    lines += ["", "## By domain, the most owed first", ""] + table(["domain"] + names, by_domain)
    return "\n".join(lines) + "\n"


def rows_of(entries):
    """The .tsv: what, domain, name, value; the counts first, then a line per operation that is owed, whose rule names nothing, whose
    zero-copy test no GPU has passed, that states work on the host (its value: the words) or whose copies nothing counts (the first copy a test counted, where one did)."""
    rows = [("what", "domain", "name", "value")]
    for domain, c in sorted(counts_of(entries).items()):
        rows += [("count", domain, name, str(c[name])) for name, _, _ in COLUMNS]
    held = {name: counted for name, _, counted in COLUMNS}
    for what in ("owed", "rule_unnamed", "written"):
        rows += [(what, domain, e["path"], e["kind"]) for domain, e in entries if held[what](e)]
    rows += [("host_stated", domain, e["path"], gen_catalog.tsv(e["residency_why"]).strip()) for domain, e in entries
             if held["host_stated"](e)]
    rows += [("missing", domain, e["path"], gen_catalog.tsv((e["host_crossings"] or [e["kind"]])[0]).strip()) for domain, e in entries
             if held["missing"](e)]
    return "".join("\t".join(r) + "\n" for r in rows)


# ---- the record of what passed on a GPU

#: the format of a verify run's evidence document (tools/ops/core_verify_admit.py), and the word of its library for a CPU's
EVIDENCE, CPU_CODE = "mojolearn.core-verify-evidence.v1", 1


def outcomes_of(path, vendor):
    """{a verify test: whether it passed} of an evidence document of a run on a GPU of `vendor`. ValueError in words for another document."""
    data = path.read_bytes()
    doc = json.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    if not isinstance(doc, dict) or doc.get("format") != EVIDENCE:
        raise ValueError("%s is no evidence document of a verify run (format %s)" % (path, EVIDENCE))
    made_by = doc.get("provenance") or {}
    if made_by.get("device_code") in (None, CPU_CODE):
        raise ValueError("%s is not of a GPU library: every count of copies is 0 on a CPU" % path)
    if made_by.get("vendor") != vendor:
        raise ValueError("%s is of a library for %s, not for %s" % (path, made_by.get("vendor"), vendor))
    if (doc.get("selection") or {}).get("tamper"):
        raise ValueError("%s is of a run with a moved input" % path)
    out = {}
    for cell in doc.get("cells") or []:
        good = str(cell.get("outcome")).upper() == "MATCHED" and str(cell.get("answer")).upper() == "CORRECT"
        out[cell.get("lane")] = good and out.get(cell.get("lane"), True)
    return out


def recorded(rows, vendor, outcomes, keys, commit):
    """The rows of the record (capability_facts.py `read_passed`) after a run of `vendor`: those of the tests in `keys` that it ran."""
    out = {row: held for row, held in rows.items() if row[1] in keys}  # (a test that is gone has no line)
    for test, good in outcomes.items():
        if test in keys:
            out.pop((vendor, test), None)
            if good:
                out[vendor, test] = (keys[test], commit)
    return out


def passed_text(rows):
    head = ("# The verify tests that count copies between host and device and that passed on a GPU: vendor, test, the key of its text, the\n"
            "# commit that ran. WRITTEN BY tools/ops/capability_coverage.py --record, from a verify run's evidence, never by hand.\n")
    return head + "".join("%s\t%s\t%s\t%s\n" % (*row, *held) for row, held in sorted(rows.items()))


def record(given, commit, repo):
    """`--record`: (the exit status, what is said)."""
    vendor, _, name = given.partition("=")
    if vendor not in capability_facts.VENDORS or not name:
        return 1, "--record is <vendor>=FILE, a vendor one of %s" % ", ".join(capability_facts.VENDORS)
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        return 1, "--commit is the whole hash of the commit that ran"
    same = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", commit, "--", "src/core/schema/verify_lanes.d"], check=False)
    if same.returncode != 0:
        return 1, "the verify tests of this checkout are not those of %s: record from a checkout of the commit that ran" % commit[:12]
    keys = {}
    for *_, held in gen_catalog.fork_map.fork_map(gen_catalog.lanes_read, sorted((repo / "src/core/schema/verify_lanes.d").glob("*.json"))):
        keys.update(held)
    path = repo / capability_facts.PASSED
    try:
        before, outcomes = capability_facts.read_passed(path), outcomes_of(Path(name), vendor)
    except (OSError, ValueError, capability_facts.TableError) as why:
        return 1, str(why)
    rows = recorded(before, vendor, outcomes, keys, commit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(passed_text(rows))
    ran = [test for test in outcomes if test in keys]
    return 0, "%s: %s: %d of the %d tests that count copies ran, %d passed; %d lines" % (
        capability_facts.PASSED, vendor, len(ran), len(keys), sum(outcomes[t] for t in ran), len(rows))


# ---- the check

def needed(entries):
    """{(what, name): how many operations} that the check has to find in the baseline."""
    found = collections.Counter(("OWED", e["path"]) for _, e in entries if e["gradient_reason"] == capability_facts.OWED)
    found.update(("UNDECLARED", e["path"] if e["kind"] == "function" else capability_facts.STATE_MARK) for _, e in entries
                 if e["gradient_reason"] is None and "program_capturable" in e["facets"] and "optimizer_declared" not in e["facets"])
    return found


def unverified(entries):
    """{("RESIDENCY", a path): 1} of the operations whose copies nothing counts and nothing states."""
    return collections.Counter(("RESIDENCY", e["path"]) for _, e in entries if e.get("residency") == capability_facts.MISSING)


def stated(found, reasons):
    """Those of `found` that the table of reasons itself says are owed, each by its whole path: what --write-baseline may add."""
    return {(what, name) for what, name in found if what == "OWED" and reasons.get(name, ("",))[0] == capability_facts.OWED}


def read_baseline(path):
    if not path.is_file():
        return set()
    return {tuple(line.split("\t", 1)) for line in path.read_text().split("\n") if line and not line.startswith("#")}


def residency_text(rows):
    head = ("# The operations whose copies between host and device no verify test counts and nothing states: what\n"
            "# tools/ops/capability_coverage.py --check lets pass. WRITTEN BY --write-baseline, never by hand. IT ONLY SHRINKS: the file\n"
            "# was written once with all there were; a line that is no longer so fails the check, and none is ever added.\n")
    return head + "".join("%s\t%s\n" % r for r in sorted(rows))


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
    what.add_argument("--record", metavar="VENDOR=FILE", help="write what a verify run on a GPU says of the tests that count copies")
    ap.add_argument("--commit", help="with --record: the commit that ran")
    args = ap.parse_args(argv)
    if args.record:
        status, said = record(args.record, args.commit, repo)
        print("capability_coverage: %s" % said)
        return status
    try:
        source = source or gen_catalog.Source(commit="")
        files, notes = gen_catalog.catalog_files(source)
        shared = source.rules.shared_numbers() if args.check else []
    except (gen_catalog.CatalogError, rule_readers.Unread) as why:
        print("CAPABILITY %s %s" % (gen_catalog.UNREAD, why))
        return 1
    entries = entries_of(files)
    found, gaps = needed(entries), unverified(entries)
    path, gaps_path = repo / BASELINE, repo / RESIDENCY_BASELINE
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
        before = read_baseline(gaps_path)
        rows = set(gaps) & before if gaps_path.is_file() else set(gaps)
        gaps_path.write_text(residency_text(rows))
        print("capability_coverage: %s: %d lines (%d dropped)" % (RESIDENCY_BASELINE, len(rows), len(before - rows)))
        return 0
    total = sum(counts_of(entries).values(), collections.Counter())
    said = ", ".join("%d %s" % (total[name], name) for name, _, _ in COLUMNS)
    if args.check:
        lines = findings(entries, found + gaps, read_baseline(path) | read_baseline(gaps_path), idle_reasons(entries, source.reasons), shared, notes)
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
