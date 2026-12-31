#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""EVERY PUBLIC NAME OF A REFERENCE LIBRARY: served here, or the reason why not. Nothing is compiled, measured or imported: the
reference's names are a checked-in list.

    python3 tools/ops/reference_inventory.py [REFERENCE ...]     write docs/tests/latest/<reference>_inventory.md and .tsv, whole
    python3 tools/ops/reference_inventory.py --check             rc 1 with a line "REFINV <what> <reference> <name>" per finding
    python3 tools/ops/reference_inventory.py --write-baseline    the baseline as it has to be (below); the first time: all that is owed

REFERENCE is a name such as scipy; with none, every reference that has a list. A new reference (scikit-learn, PyTorch) is two new
files and no code:
  docs/reference/<reference>_names.tsv     module, name, kind. The module is without the reference's package name (`sparse.linalg`;
                                           `-` for the package itself), as Mojolearn lays it out. A row may hold several names of one
                                           kind, a space between them. A name nobody has confirmed to exist has the kind `unconfirmed`.
  docs/reference/<reference>_reasons.tsv   name, reason, one sentence. The name is module.name, or a pattern (`datasets.*`); a row that
                                           is the whole name comes before a pattern, and a pattern before a later one. The reason is a
                                           word of REASONS below, or `elsewhere <path>`: the reference has the same function under two
                                           modules and it is served here under the other.

SERVED is read from what the generators write: the functions, objects, estimators and constants of src/capi/mojolearn_api.json by
module and name, and the names of the Python package's stubs (python_capi/mojolearn_capi/**/*.pyi `__all__`), which add the classes
only Python has (an exception, a result's class). A module is served where a name in it is.

THE CHECK, each finding a line:
  NOREASON   a name that is not served and has no row in the table of reasons. It reads as owed in the report
  OWED       a name that is owed and that the baseline does not name: serve it. A reason is never written to quiet the check
  TARGET     an `elsewhere` whose path is not served
  WORD       a row whose reason is no word of REASONS, or that has no sentence
  REASON     a row that speaks of no unserved name: it is served now (delete the row), or the reference has no such name
  TWICE      a name the list has twice
  BASELINE   a line of the baseline that is no longer so: --write-baseline deletes it
THE BASELINE, tools/ops/refinv_<reference>_baseline.tsv, is written by --write-baseline and by no hand: whole when there is none, and
from then on it only shrinks. --write-baseline also deletes the `owed` rows of the table of reasons that speak of no unserved name.

The report has no date and no commit: the same sources write the same bytes. Serial, because it is one parse of one file (about a second)
and one pass over a few thousand names.
"""
import argparse
import ast
import collections
import fnmatch
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = "src/capi/mojolearn_api.json"
STUBS = "python_capi/mojolearn_capi"
TABLES = "docs/reference"
REPORTS = "docs/tests/latest"

OWED, ELSEWHERE, UNCONFIRMED = "owed", "elsewhere", "unconfirmed"
#: why a name is not served: the word of the table, and what the report says of it
REASONS = {
    "fftpack": "legacy FFTPACK compatibility: low priority",
    "blas_lapack": "BLAS / LAPACK backend selection",
    "configuration": "backend configuration and worker controls",
    "deprecated": "deprecated in the reference",
    "dataset": "a demonstration dataset",
    "display": "a display",
    "object_protocol": "a Python callback or object protocol",
    "not_raised": "an exception or a warning of what does not happen here",
    OWED: "owed: to be written",
}
SERVED = "served"

Name = collections.namedtuple("Name", "module name kind path")
Row = collections.namedtuple("Row", "name reason sentence")
State = collections.namedtuple("State", "name state row")  # (row: the table's, or None)


class TableError(Exception):
    """A table that can not be read, with its file and line."""


# ---- the sources

def rows_of(path, columns):
    """The rows of a tab-separated table, without its comment lines, each with exactly `columns` cells."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != columns or not cells[0]:
            raise TableError("%s:%d has %d cells, not %d" % (path.name, number, len(cells), columns))
        rows.append(cells)
    return rows


def path_of(module, name):
    return name if module == "-" else "%s.%s" % (module, name)


def names_of(path):
    """[Name] of a reference's list."""
    return [Name(module, name, kind, path_of(module, name))
            for module, names, kind in rows_of(path, 3) for name in names.split()]


def stub_names(root):
    """{the dotted path of every name the Python package's stubs list in `__all__`}."""
    found = set()
    for path in root.rglob("*.pyi"):
        parts = path.relative_to(root).with_suffix("").parts
        parts = parts[:-1] if parts[-1] == "__init__" else parts
        if any(p.startswith("_") for p in parts):  # (_runtime, _typing: no public module)
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                found.update(".".join(parts + (name,)) for name in ast.literal_eval(node.value))
    return found


def served_names(repo):
    """The dotted paths that are served, the modules that hold one among them (`stats.norm` for `stats.norm.cdf`)."""
    manifest = json.loads((repo / MANIFEST).read_text(encoding="utf-8"))
    found = stub_names(repo / STUBS)
    for f in manifest["functions"]:
        if not f.get("c_pending"):
            found.add(f["path"])
            found.update("%s.%s" % (o["module"], o["name"]) for o in f.get("objects") or ())
    for e in manifest["estimators"]:
        found.update("%s.%s" % (m, e["name"]) for m in e.get("modules") or ())
        found.add(e["name"])
    found.update(path_of(c.get("module") or "-", c["name"]) for c in manifest["constants"])
    for path in list(found):
        parts = path.split(".")
        found.update(".".join(parts[:k]) for k in range(1, len(parts)))
    return found


# ---- one reference

class Inventory:
    """A reference's names against what is served."""

    def __init__(self, repo, reference, served):
        self.reference, self.served = reference, served
        self.reasons_path = repo / TABLES / ("%s_reasons.tsv" % reference)
        self.baseline_path = repo / "tools/ops" / ("refinv_%s_baseline.tsv" % reference)
        self.names = names_of(repo / TABLES / ("%s_names.tsv" % reference))
        self.rows = [Row(*cells) for cells in rows_of(self.reasons_path, 3)]
        self.baseline = {cells[0] for cells in rows_of(self.baseline_path, 1)} if self.baseline_path.is_file() else set()
        exact = {row.name: row for row in reversed(self.rows)}
        self.states = [State(n, SERVED, None) if n.path in served else self.unserved(n, exact) for n in self.names]
        self.used = {s.row.name for s in self.states if s.row}

    def unserved(self, name, exact):
        row = exact.get(name.path) or next((r for r in self.rows if fnmatch.fnmatchcase(name.path, r.name)), None)
        if row is None:
            return State(name, OWED, None)
        return State(name, row.reason.split(" ")[0], row)

    def owed(self):
        return {s.name.path for s in self.states if s.state == OWED}

    def findings(self):
        """["<what> <reference> <name...>"], in the order of the note above."""
        out = [("NOREASON", s.name.path) for s in self.states if s.state == OWED and s.row is None]
        out += [("OWED", path) for path in sorted(self.owed() - self.baseline)]
        for row in self.rows:
            word, _, target = row.reason.partition(" ")
            if word == ELSEWHERE and target not in self.served:
                out.append(("TARGET", "%s: %s is not served" % (row.name, target or "(no path)")))
            if (word != ELSEWHERE and row.reason not in REASONS) or not row.sentence.strip():
                out.append(("WORD", "%s: %s" % (row.name, row.reason if row.sentence.strip() else "no sentence")))
            if row.name not in self.used:
                out.append(("REASON", "%s: it is served, or the list has no such name" % row.name))
        counted = collections.Counter(n.path for n in self.names)
        out += [("TWICE", path) for path, count in counted.items() if count > 1]
        out += [("BASELINE", path) for path in sorted(self.baseline - self.owed())]
        return ["%s %s %s" % (what, self.reference, text) for what, text in out]

    def write_baseline(self):
        """(lines kept, lines dropped, rows of the reasons deleted)."""
        lines = self.owed() & self.baseline if self.baseline_path.is_file() else self.owed()
        self.baseline_path.write_text(
            "# The names of %s that are owed: what tools/ops/reference_inventory.py --check lets pass. WRITTEN BY\n"
            "# --write-baseline, never by hand. IT ONLY SHRINKS: a line that is no longer so fails the check, and none is added.\n"
            % self.reference + "".join("%s\n" % path for path in sorted(lines)), encoding="utf-8")
        done = {row.name for row in self.rows if row.reason == OWED and row.name not in self.used}
        if done:
            text = self.reasons_path.read_text(encoding="utf-8").split("\n")
            self.reasons_path.write_text("\n".join(x for x in text if x.split("\t")[0] not in done), encoding="utf-8")
        return len(lines), len(self.baseline - lines), len(done)

    # -- the report

    def counts(self, states):
        """names, served (elsewhere too), not served."""
        served = sum(s.state in (SERVED, ELSEWHERE) for s in states)
        return len(states), served, len(states) - served

    def said(self):
        total, served, left = self.counts(self.states)
        return "%s: %d names, %d served, %d not served, %d of them owed" % (self.reference, total, served, left, len(self.owed()))

    def tsv(self):
        lines = ["module\tname\tkind\tstate\twhy"]
        for s in self.states:
            why = "" if s.state == SERVED else s.row.sentence if s.row else "no reason is written"
            state = "elsewhere: %s" % s.row.reason.partition(" ")[2] if s.state == ELSEWHERE else s.state
            lines.append("\t".join((s.name.module, s.name.name, s.name.kind, state, why)))
        return "\n".join(lines) + "\n"

    def markdown(self):
        total, served, left = self.counts(self.states)
        by_module = collections.defaultdict(list)
        for s in self.states:
            by_module[s.name.module].append(s)
        by_state = collections.defaultdict(list)
        for s in self.states:
            by_state[s.state].append(s)
        lines = ["# Every public name of %s: served, or why not" % self.reference, "",
                 "Written by `python3 tools/ops/reference_inventory.py %s`; every run writes it whole. Each name is a line of" % self.reference,
                 "`%s_inventory.tsv`. The reference's names are `%s/%s_names.tsv`, the reasons `%s/%s_reasons.tsv`." % (
                     self.reference, TABLES, self.reference, TABLES, self.reference), "",
                 "%d names: %d served (%.1f%%), %d not." % (total, served, 100.0 * served / max(total, 1), left), "",
                 "| why a name is not served | names |", "| --- | ---: |"]
        lines += ["| %s | %d |" % (text, len(by_state[word])) for word, text in REASONS.items()]
        lines += ["", "| module | names | served | not served |", "| --- | ---: | ---: | ---: |"]
        lines += ["| `%s` | %d | %d | %d |" % ((module,) + self.counts(states)) for module, states in sorted(by_module.items())]
        for word, text in list(REASONS.items())[::-1]:  # (what is owed first)
            if by_state[word]:
                lines += ["", "## %s" % (text[0].upper() + text[1:]), ""]
                by_sentence = collections.defaultdict(list)
                for s in by_state[word]:
                    by_sentence[s.row.sentence if s.row else "no reason is written"].append("`%s`" % s.name.path)
                lines += ["- %s: %s" % (", ".join(names), sentence) for sentence, names in by_sentence.items()]
        if by_state[ELSEWHERE]:
            lines += ["", "## Served under the reference's other module", ""]
            lines += ["- `%s` is `%s`" % (s.name.path, s.row.reason.partition(" ")[2]) for s in by_state[ELSEWHERE]]
        doubted = [s.name.path for s in self.states if s.name.kind == UNCONFIRMED]
        if doubted:
            lines += ["", "## Names nobody has confirmed to exist", "", ", ".join("`%s`" % path for path in doubted)]
        return "\n".join(lines) + "\n"


def main(argv=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("references", nargs="*", metavar="REFERENCE", help="scipy, ...; with none: every one that has a list")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="the findings; writes nothing")
    what.add_argument("--write-baseline", action="store_true", help="write what is owed; it only shrinks")
    args = ap.parse_args(argv)
    ending = "_names.tsv"
    known = sorted(p.name[:-len(ending)] for p in (repo / TABLES).glob("*" + ending))
    wanted = args.references or known
    if not wanted or set(wanted) - set(known):
        print("REFINV LIST no list for %s in %s" % (", ".join(sorted(set(wanted) - set(known))) or "any reference", TABLES))
        return 1
    served = served_names(repo)
    try:
        inventories = [Inventory(repo, reference, served) for reference in wanted]
    except TableError as why:
        print("REFINV TABLE %s" % why)
        return 1
    problems = 0
    for inventory in inventories:
        if args.check:
            for line in inventory.findings():
                problems += 1
                print("REFINV %s" % line)
        elif args.write_baseline:
            print("reference_inventory: %s: %d owed in the baseline, %d lines dropped, %d reasons deleted" % (
                (inventory.reference,) + inventory.write_baseline()))
        else:
            for suffix, text in ((".md", inventory.markdown()), (".tsv", inventory.tsv())):
                out = repo / REPORTS / ("%s_inventory%s" % (inventory.reference, suffix))
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
        print("reference_inventory: %s" % inventory.said())
    if args.check:
        print("reference_inventory: %d problems" % problems)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
