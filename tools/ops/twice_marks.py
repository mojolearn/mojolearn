#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE MARK TOOL OF `twice_differentiable` (lane w1418; AGENTS.md "First-order and higher-order differentiation are counted apart": "A
gradient rule does not establish that the function can be differentiated through that gradient: the report has `differentiable` and
`twice_differentiable`, each read from the rule itself"). For every function of the library that has a derivative rule it says whether
the rule can itself be differentiated, in which arguments, how that was read, and, where it was not, why.

    python3 tools/ops/twice_marks.py                  the counts: marked, by how it was read and by domain; not marked, by why
    python3 tools/ops/twice_marks.py --report FILE    write FILE, a line a function with a rule: path, arguments, how, why no more
    python3 tools/ops/twice_marks.py --propose FILE   write FILE, a line a function of the rules' modules that the reading proves and
                                                      no row names yet: module:function, what was read
    python3 tools/ops/twice_marks.py --link FILE      write FILE, THE ROWS THE TABLE OF LINKS LACKS, ready to be added: a line a path
                                                      whose rule is proven from its family's own dispatch, followed for that path alone
                                                      (rule_readers `path_reading`); behind a # the others, each with why not
    python3 tools/ops/twice_marks.py --check          rc 1 with a line "TWICE <path>: <why>" for each row of the table of links that
                                                      makes no mark (a path without a rule, a function the reading does not prove)

WHAT MAKES A MARK (tools/ops/rule_readers.py `twice_read`; the reading is there, this tool only asks it of every function):
  table     a special function: each argument's formula in autograd/function_rules_special.mojo holds only operations the recorded
            backward differentiates and functions that have a rule
  law       a function of a distribution: the law's row of metricsfn/rules_laws_table.mojo, through the one rule of every row
  program   a rule written with the kit, or as its function's own formula (a RuleStatement, whose backward the deriver writes): a row of
            src/core/schema/twice_differentiable.tsv links the path to the function that writes its rule, and the reading of that
            function's text, and of every function it hands its program to, proves it (`kit_reading`)
A MARK IS NEVER A GUESS: what the reading does not prove stays off, and its reason is in the report. A row of the table is a LINK (which
function writes the rule of which path): `--link` reads it from the family's own `find` and `written` or `state`, `--propose` lists
the functions that would be proven. This tool writes no mark, and adds no row to the table itself: a person adds the lines.
WHAT THE READING CAN NOT SEE, and the person has to (audit w1430): a rule whose formula holds only on a surface (a matrix that is a
rotation, a point of the unit sphere). Its first derivative is right there; the derivative of that formula across the surface is not
the function's second. Such a rule is not linked, however its text reads: its module's note says where its formula holds.

WHAT READS THE MARKS: tools/ops/gen_catalog.py (the catalog's `twice_differentiable` and the order of each gradient row),
tools/ops/capability_coverage.py (the report) and tools/ops/gen_gradient_checks.py (a second-order test of each marked function, in
both of its forms). So after a row is added: the generators of the catalog and of the gradient checks are run again.

PARALLEL: the rules' registrations and the tables are read once (rule_readers keeps every answer), then the functions are judged
over the cores (fork_map.py), each an independent unit. Nothing is compiled and nothing of the library is run.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fork_map  # noqa: E402
import function_schema_file  # noqa: E402
import rule_readers  # noqa: E402

#: the schema's files of functions (the names each function takes)
FUNCTIONS = REPO / "src" / "core" / "schema" / "functions"
#: how a function that no reading reached is counted
UNREAD = "unread"


def judged(path):
    """(path, its arguments, how, why no more) of one function with a rule. A text the reader can not run is said, not skipped."""
    try:
        arguments, how, why = rule_readers.twice_read(path)
    except rule_readers.Unread as lost:
        return path, (), UNREAD, str(lost)
    return path, tuple(arguments), how, why


def functions():
    """The public functions that have a rule, in their paths' byte order (a class's method is not a function: the marks are stated of
    functions only)."""
    units = rule_readers.function_units()
    return sorted((p for p in rule_readers.ruled() if p in units), key=lambda p: p.encode())


def rows():
    """[`judged`] of every function with a rule. The shared reads first, once, so that the forked judgments find them kept."""
    paths = functions()
    rule_readers.special_rows()
    rule_readers.program_methods()
    rule_readers.twice_rows()
    return fork_map.fork_map(judged, paths)


def short(why):
    """A reason without what is particular to one function: what the counts are made of."""
    why = re.sub(r"^[\w.]+ ", "", why.split(";")[0].split(": ")[-1]) if why else ""
    return why[:96]


def counts(found):
    """The lines of the summary."""
    marked = [row for row in found if row[1]]
    by_how, by_domain, by_why = {}, {}, {}
    for path, _, how, _ in marked:
        by_how[how] = by_how.get(how, 0) + 1
        by_domain[path.split(".")[0]] = by_domain.get(path.split(".")[0], 0) + 1
    for _, arguments, how, why in found:
        if not arguments:
            word = "%s: %s" % (how or "no row", short(why))
            by_why[word] = by_why.get(word, 0) + 1
    out = ["twice_marks: %d functions with a rule; %d marked (%s); %d not" % (
        len(found), len(marked), ", ".join("%d %s" % (n, how) for how, n in sorted(by_how.items())) or "none", len(found) - len(marked))]
    out.append("  marked, by domain: %s" % (", ".join("%s %d" % one for one in sorted(by_domain.items())) or "none"))
    out += ["  not marked, %d: %s" % (n, word) for word, n in sorted(by_why.items(), key=lambda one: (-one[1], one[0]))]
    return out


def unmade(found):
    """["<path>: <why>"] of the rows of the table of links that make no mark, and of those that name no function with a rule."""
    by_path = {row[0]: row for row in found}
    out = []
    for path in sorted(rule_readers.twice_rows()):
        if path not in by_path:
            out.append("%s: a row of %s names it, and no function of that path has a rule" % (path, rule_readers.TWICE_ROWS))
        elif not by_path[path][1]:
            out.append("%s: %s" % (path, by_path[path][3] or "no argument is proven"))
        elif by_path[path][2] != rule_readers.BY_PROGRAM:
            out.append("%s: a row of %s names it, and its mark is read from a table (%s): the row is idle" % (
                path, rule_readers.TWICE_ROWS, by_path[path][2]))
    return out


def rule_modules():
    """The modules that may hold a rule written with the kit: every rows module and what it imports, where the text names RuleBuild or
    RuleStatement."""
    seen = []
    for module in dict.fromkeys(rule_readers.all_rows().values()):
        for one in [module] + [source for source, _ in rule_readers.imports_of(module).values()]:
            if one not in seen and re.search(r"\bRule(?:Build|Statement)\b", rule_readers.text_of(one)):
                seen.append(one)
    return sorted(seen)


def proposed_of(module):
    """[(module:function, what was read)] of the functions of `module` that are given the call and a RuleBuild or a RuleStatement and
    that the reading proves (a helper of a statement is given no call)."""
    out = []
    for name, block in sorted(rule_readers.defs_of(module).items()):
        head = rule_readers.head_of(block)
        if "RuleCall" not in head or not ("RuleBuild" in head or "RuleStatement" in head):
            continue
        try:
            reasons, read = rule_readers.kit_reading(module, name)
        except rule_readers.Unread:
            continue
        if not reasons and read:
            out.append(("%s:%s" % (module, name), " ".join(read)))
    return out


def proposed():
    """[(module:function, what was read)] over every rules module, less the functions a row names already."""
    linked = {"%s:%s" % (module, function.removesuffix(rule_readers.WITH_OUTPUTS))
              for _, module, function in rule_readers.twice_rows().values()}
    rule_readers.ruled()
    rule_readers.program_methods()
    found = [one for held in fork_map.fork_map(proposed_of, rule_modules()) for one in held]
    return [one for one in found if one[0] not in linked]


def signatures():
    """{a public function's path: the names it takes, in their order}, from the schema's function files."""
    found = {}
    for path in sorted(FUNCTIONS.glob("*.json")):
        doc = function_schema_file.expand(json.loads(path.read_text()))
        for f in doc.get("functions", []):
            found[".".join(x for x in (doc["module"], f["name"]) if x)] = [n for n in f["signature"] if n != "*"]
    return found


def row_of(asked):
    """(the row that would link `path`, "") where its family's own dispatch, followed for it alone, is proven (`path_reading`), else
    ("", why not). `asked`: the path and the names it takes."""
    path, names = asked
    try:
        reasons, read, reached = rule_readers.path_reading(path)
        words = "" if reasons else rule_readers.refusal_words(path)
    except rule_readers.Unread as lost:
        return "", str(lost)
    if reasons:
        return "", "; ".join(reasons)
    served = rule_readers.served_arguments(words, names)
    if not served or not read:
        return "", "its words list no argument that its rule serves" if read else "no step of its rule was read"
    # (the function the dispatch hands the call to; the family's own method where the rule is written in it)
    return "\t".join((path, ",".join(served), (reached[1:2] or reached)[0], " -> ".join(reached) + ": " + ", ".join(read))), ""


def linkable():
    """([a row of the table for each function that no row names and whose rule is proven], [(the path, why not)] of the others). A rule
    that calls a function whose own row is among the first is proven once that row stands in the table: asked again then."""
    takes = signatures()
    paths = [path for path, arguments, how, _ in rows() if not arguments and how == rule_readers.BY_NOTHING]
    made = fork_map.fork_map(row_of, [(path, takes.get(path, [])) for path in paths])
    return [row for row, _ in made if row], [(path, why) for path, (row, why) in zip(paths, made) if not row]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--report", type=Path, metavar="FILE", help="write a line a function with a rule into FILE")
    what.add_argument("--propose", type=Path, metavar="FILE", help="write the functions of the rules' modules that are proven into FILE")
    what.add_argument("--check", action="store_true", help="rc 1 where a row of the table of links makes no mark")
    what.add_argument("--link", type=Path, metavar="FILE", help="write the table's missing rows, each proven by its family's own dispatch")
    args = ap.parse_args(argv)
    if args.link:
        made, left = linkable()
        args.link.write_text("".join(row + "\n" for row in made) + "".join("# %s: %s\n" % one for one in left))
        print("twice_marks: %d rows that %s lacks, %d functions without one (each with why, behind a #); %s" % (
            len(made), rule_readers.TWICE_ROWS, len(left), args.link))
        return 0
    if args.propose:
        found = proposed()
        args.propose.write_text("".join("\t".join(row) + "\n" for row in [("function", "read")] + found))
        print("twice_marks: %d functions of the rules' modules are proven and named by no row; %s" % (len(found), args.propose))
        return 0
    found = rows()
    for line in counts(found):
        print(line)
    if args.report:
        args.report.write_text("".join("\t".join(row) + "\n" for row in [("path", "arguments", "how", "why no more")] + [
            (path, ",".join(arguments), how, why) for path, arguments, how, why in found]))
        return 0
    if args.check:
        wrong = unmade(found)
        for line in wrong:
            print("TWICE %s" % line)
        return 1 if wrong else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
