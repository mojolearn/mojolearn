# SPDX-License-Identifier: Apache-2.0
"""EVERY FUNCTION AND EVERY CLASS WITH A DERIVATIVE RULE HAS A UNIT THAT ANSWERS IT IN THE SPLIT LIBRARY (lanes w1110d, w1110e;
AGENTS.md "Where a body lives"; src/autograd/rule_door.mojo THE RULE INTERFACE). The single library asks every family's rows; the
split library asks ONE unit, which src/capi/split/front/autograd/rule_rows.mojo chooses: the unit of the function's entry table, or
of the class's member family, or the one `_beside` names in its place, if `_holds_rules` says that it answers. A rule whose unit is
not asked is a gradient refused "has no derivative rule" in the split library alone, which no compile and no run of the single
library shows.

The rules are read by tools/ops/rule_readers.py (its note says what is read; tools/ops/gen_catalog.py reads them there too); here,
the door's choice: `_holds_rules` and `_beside`, whose Mojo text is also Python's (`the_door`).

    python3 -m pytest -q tools/tests/test_rule_units.py

The cases are independent and take the parsed tree from one cached read: pytest-xdist splits them (`-n auto`) when installed.
"""
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_split as cs  # noqa: E402
import rule_readers  # noqa: E402
from rule_readers import (  # noqa: E402
    BASE, ROWS_IMPORT, all_rows, asked, block_from, claims, class_table, class_units, composed, function_units,
    is_of_classes, python_of, rows_of_units,
)

DOOR = SRC / "capi" / "split" / "front" / "autograd" / "rule_rows.mojo"
SINGLE = SRC / "autograd" / "rule_rows.mojo"
KIT = "autograd.member_family"
#: rows that hold no rule: they say why there is none (ensemble/rule_rows_reasons.mojo)
WORDS_ALONE = {"rule_rows_reasons"}


def door_function(text, name):
    """The function `name` of the door's text, over units' names, as Python's."""
    found = re.search(r"^def %s\(" % name, text, re.M)
    assert found, "the door has no " + name
    body = block_from(text, found.start(), 0)
    known = {"Int": int, "String": str}
    known.update({"SPLIT_UNIT_" + unit: unit.lower() for unit in re.findall(r"SPLIT_UNIT_(\w+)", body)})
    exec(compile(body, str(DOOR), "exec"), known)  # (compares, startswith, find and returns: the same in both languages)
    return known[name]


def the_door(text):
    """(the units `_holds_rules` names, `_beside` as a Python function over units' names) of the door's text."""
    holds = re.search(r"^def _holds_rules\(", text, re.M)
    assert holds, "the door has no _holds_rules"
    units = {name.lower() for name in re.findall(r"unit == SPLIT_UNIT_(\w+)", block_from(text, holds.start(), 0))}
    return units, door_function(text, "_beside")


def unit_of(path):
    """The unit of a function's entry table, or of a class's member family; None where no unit holds it."""
    if path[0].isupper():
        return class_units().get(path.split(".")[0])
    return function_units()[path]


def unanswered(text):
    """What has a rule that no unit answers under the door's text `text`: 'name: the unit asked, the rows that have it'."""
    holds, beside = the_door(text)
    rows = rows_of_units()
    having = {}
    for name, module in all_rows().items():
        for path in claims(module):
            having.setdefault(path, set()).add(name)
    lost = []
    for path, which in sorted(having.items()):
        table = unit_of(path)
        own = beside(table, path) if table else None
        if own not in holds or not which & set(rows.get(own, {})):
            lost.append("%s: table or family of %s, asked of %s, rule in %s" % (path, table, own, ", ".join(sorted(which))))
    return lost


# ------------------------------------------------------------------------------------------ the cases
def test_everything_with_a_rule_is_answered_by_the_unit_the_door_asks():
    lost = unanswered(DOOR.read_text())
    assert not lost, ("no unit answers these in the split library (a line of `_beside` or a unit of `_holds_rules` is missing in "
                      + str(DOOR.relative_to(ROOT)) + "):\n" + "\n".join(lost))


def test_a_missing_line_of_the_door_is_seen():
    text = DOOR.read_text()
    line = 'name == "spatial.procrustes"'
    assert line in text
    lost = unanswered(text.replace(line, 'name == "no.such.function"'))
    assert [entry.split(":")[0] for entry in lost] == ["spatial.procrustes"]
    line = 'name.startswith("KernelDensity.")'  # a class whose rule is another unit's
    assert line in text
    lost = unanswered(text.replace(line, 'name.startswith("NoSuchClass.")'))
    assert lost and all(entry.startswith("KernelDensity.") for entry in lost)
    unit = "unit == SPLIT_UNIT_DENSITY"
    assert unit in text
    lost = unanswered(text.replace(unit, "unit == SPLIT_UNIT_MSELCV"))
    # (lane w1249 gave AgglomerativeClustering and HDBSCAN their rules, answered by the same unit)
    assert {entry.split(".")[0] for entry in lost} == {"cluster", "Birch", "FeatureAgglomeration", "AgglomerativeClustering",
                                                       "HDBSCAN"}


def test_the_units_the_door_names_are_the_units_that_answer():
    holds, _ = the_door(DOOR.read_text())
    assert holds == set(rows_of_units())
    for unit in cs.load_map()["units"]:
        answers = "operation == SPLIT_OP_RULE" in (SRC / unit["root"]).read_text()
        assert answers == (unit["unit"] in rows_of_units()), unit["unit"]


def test_a_unit_calls_every_rows_function_it_imports():
    for unit in cs.load_map()["units"]:
        text = (SRC / unit["root"]).read_text()
        for name in rows_of_units().get(unit["unit"], {}):
            assert name + "(split_int(" in text, (unit["unit"], name)


def test_the_single_library_asks_the_same_rows():
    text = SINGLE.read_text()
    single = {name: module for module, name in ROWS_IMPORT.findall(text)}
    assert single == all_rows()
    for name in single:
        assert name + "(operation, ask, made)" in text, name


def test_one_unit_compiles_a_familys_rows():
    where = {}
    for unit, rows in rows_of_units().items():
        for name in rows:
            where.setdefault(name, []).append(unit)
    assert not {name: units for name, units in where.items() if len(units) != 1}


def test_every_rows_function_answers_for_something():
    # (a `find` the reader can not read would pass the first case by claiming nothing)
    for name, module in all_rows().items():
        assert bool(claims(module) or composed(module)) != (name in WORDS_ALONE), (name, module)


def test_what_a_class_is_made_of_is_said_by_its_own_unit():
    # (RULE_OP_COMPOSED is asked of the unit of the class's member family, never of the one `_beside` names: the door's `_asked`;
    # but the classes `_made_beside` names, whose own unit holds no such line: lane w1249's explainers, audit w1268a's process)
    text = DOOR.read_text()
    holds, _ = the_door(text)
    beside = door_function(text, "_made_beside")
    assert "own = _made_beside(route.name)\n        if own < 0:\n            own = _unit_of(route.name)\n" in text

    def door_asks(name):
        unit = beside(name)
        return class_units().get(name) if unit == -1 else unit
    where = {}
    for unit, rows in rows_of_units().items():
        for module in rows.values():
            for name, line in composed(module).items():
                assert name not in where, name
                where[name] = unit
                assert len(line.split("|")) == 5, (name, "the classes | the attribute | the form | the methods | what the class adds")
    assert where and set(where.values()) <= holds
    wrong = {name: (unit, door_asks(name)) for name, unit in where.items() if door_asks(name) != unit}
    assert not wrong, "the class: (the unit that has its line, the unit the door asks): %s" % wrong


def test_a_class_has_one_table():
    where = {}
    for name, module in all_rows().items():
        if is_of_classes(module):
            for path in claims(module):
                where.setdefault(path, []).append(name)
    assert where and not {path: names for path, names in where.items() if len(names) != 1}
    unknown = sorted({path.split(".")[0] for path in where} - set(class_units()))
    assert not unknown, "a line names a class the interface has not: " + ", ".join(unknown)


def test_a_rules_number_is_one_familys():
    # (the single library asks each family in turn whether a number is its own: autograd/rule_family.mojo `holds`; the merge check
    # `capability` asks the same: tools/ops/rule_readers.py `shared_numbers`, tools/tests/test_rule_readers.py)
    assert rule_readers.shared_numbers() == []  # (the first number, the last, the families that hold it)
    width = rule_readers.constant(KIT, "MEMBER_WIDTH")
    for name, module in all_rows().items():
        if is_of_classes(module):
            assert len(class_table(module)[1].split("\n")) <= width, name
            continue
        holds = [asked(module, "holds", family) for family in rule_readers.families(module)]
        for path, rule in claims(module).items():
            assert any(own(rule) for own in holds), (name, path, rule)


def test_a_find_is_run_and_not_read():
    # a name in a guard, and a line of the table that the find leaves out, are no rule
    space = dict(BASE, NAMES="\na.served,a.excluded|1\nb.other|2\n")
    code = python_of(textwrap.dedent("""
        def find(name: String) raises -> Int:
            if name == "a.excluded" or not name.startswith("a."):
                return -1
            var row = String("")
            return 7 if rule_row(NAMES, String(name[byte=0:]), row) >= 0 and row.endswith("|1") else -1
        """))
    exec(compile(code, "case", "exec"), space)
    assert [space["find"](name) for name in ("a.served", "a.excluded", "b.other", "a.absent")] == [7, -1, -1, -1]


def test_a_text_that_is_run_can_only_compute():
    # (nothing of the tree's text that is run here can read a file, write one, import or start anything)
    for text in ("open('x')", "__import__('os')", "eval('1')", "exec('1')", "getattr(1, 'real')", "print(1)"):
        try:
            eval(text, dict(BASE))
        except NameError:
            continue
        raise AssertionError("%s ran" % text)
    assert eval("len(String('ab')) + max(1, Int('2'))", dict(BASE)) == 4

# ------------------------------------------------------------------------------------------ what a rule serves (the catalog)
def served(path, *names):
    return rule_readers.served_arguments(rule_readers.refusal_words(path), names)


def test_the_arguments_a_refusal_lists():
    # each from the rule's own row: norm has no shape; gamma's `a-` is served in the density alone; poisson has mu; polygamma's
    # order n has the derivative "-"; zeta's q has a default beside its name (q:1), and its x none
    assert served("stats.norm.logpdf", "x", "loc", "scale") == ("x", "loc", "scale")
    assert served("stats.gamma.pdf", "x", "a", "loc", "scale") == ("x", "loc", "scale", "a")
    assert served("stats.gamma.cdf", "x", "a", "loc", "scale") == ("x", "loc", "scale")
    assert served("stats.poisson.pmf", "k", "mu", "loc") == ("mu",)
    assert served("special.polygamma", "n", "x") == ("x",)
    assert served("special.zeta", "x", "q") == ("q",)
    assert served("signal.sosfiltfilt", "sos", "x") == ("sos", "x")


def test_a_sentence_is_no_list_of_arguments():
    listed = rule_readers.served_arguments
    assert listed(". Its rule serves b, a and x of a filter that starts at rest (no zi)", ("b", "a", "x")) == ("b", "a", "x")
    assert listed(". Its rule serves a matrix of two dimensions or more", ("a",)) == ()
    assert listed(". Its rule serves c and the places of evaluation, not the knots", ("c", "x")) == ()
    assert listed(". Its rule serves c, and the places of evaluation without nu", ("c", "x")) == ()
    assert listed(". Its rule serves c and x, not the knots", ("t", "c", "x")) == ("c", "x")
    assert listed(". Its rule serves x and no window", ("x", "window")) == ("x",)
    assert listed(". Its rule serves a, b and q, three real matrices or three complex ones", ("a", "b", "q")) == ("a", "b", "q")
    assert listed(". Its rule serves a and b, arrays that hold an element", ("a", "b")) == ("a", "b")
    assert listed(". Its rule serves one start x0, and gradients with respect to args, given as one tensor", ("x0", "args")) == (
        "args",)
    assert listed(". Its rule serves loss='linear', and gradients with respect to args, given as one tensor, lower and upper; x "
                  "carries them", ("x0", "args", "lower", "upper")) == ("args", "lower", "upper")
    # what a rule answers is no argument it serves: linalg.lstsq's x, residues and s; dae's y; prob_pred
    assert listed(". Its rule serves x, residues and s, with respect to a and b (b of one dimension or more)", ("a", "b")) == ("a", "b")
    assert listed(". Its rule serves the answer y, in y0, yp0 and args; a batch needs t_eval", ("y0", "yp0", "args", "y")) == (
        "y0", "yp0", "args")
    assert listed(". Its rule serves W in X and H, with update_H=False", ("X", "W", "H")) == ("X", "H")
    assert listed(". Its rule serves the statistic in X and in the weights", ("X", "weights")) == ()
    # the noun before a name, and what follows a "with respect to" that is no name: the names before it are served
    assert listed(". Its rule serves the data d and the points x, not y", ("d", "x", "y")) == ("d", "x")
    assert listed(". Its rule gives gradients with respect to args, bounds and the constraints' rows", ("args", "bounds")) == (
        "args", "bounds")
    assert listed("", ("x",)) == listed(". It is a rounding", ("x",)) == ()


def test_the_rules_the_catalog_reads():
    ruled = rule_readers.ruled()
    assert {"stats.norm.logpdf", "special.erf", "signal.sosfiltfilt", "PCA.transform"} <= set(ruled)
    assert {"predict", "transform"} <= set(rule_readers.composed_classes()["Pipeline"])


def test_the_refusals_words_are_read():
    assert "serves sos and x" in rule_readers.refusal_words("signal.sosfiltfilt")
    unread = {}
    for path in rule_readers.ruled():
        try:
            rule_readers.refusal_words(path)
        except Exception as why:  # noqa: BLE001 (each unread text is named)
            unread[path] = "%s: %s" % (type(why).__name__, why)
    assert not unread, "a refusal's words this reader can not run: %s" % dict(sorted(unread.items())[:8])
