# SPDX-License-Identifier: Apache-2.0
"""EVERY FUNCTION AND EVERY CLASS WITH A DERIVATIVE RULE HAS A UNIT THAT ANSWERS IT IN THE SPLIT LIBRARY (lanes w1110d, w1110e;
AGENTS.md "Where a body lives"; src/autograd/rule_door.mojo THE RULE INTERFACE). The single library asks every family's rows; the
split library asks ONE unit, which src/capi/split/front/autograd/rule_rows.mojo chooses: the unit of the function's entry table, or
of the class's member family, or the one `_beside` names in its place, if `_holds_rules` says that it answers. A rule whose unit is
not asked is a gradient refused "has no derivative rule" in the split library alone, which no compile and no run of the single
library shows.

What is read, all of it text (nothing is compiled, staged or run by the library's build):
  the units' rows     each unit root's `from <module> import rule_rows_<name>`
  a rows' functions   WHAT ITS `find` ANSWERS, asked of every public function: the Mojo text of `find` and of what it calls is run as
                      Python (`brought`: compares, returns, constants and the rows tables, which mean the same in both languages), so a
                      name a guard excludes, and a name a table holds without a rule, count for nothing
  a rows' classes     the methods its table of lines names (autograd/member_family.mojo A LINE; `lines`)
  a function's unit   tools/ops/capi_split.py `_function_units`: the generated function table and the unit map
  a class's unit      tools/ops/capi_split.py `_class_units`: the interface's list of estimators and the unit map
  the door's choice   `_holds_rules` and `_beside`, whose Mojo text is also Python's (`the_door`)

    python3 -m pytest -q tools/tests/test_rule_units.py

The cases are independent and take the parsed tree from one cached read: pytest-xdist splits them (`-n auto`) when installed.
"""
import functools
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_split as cs  # noqa: E402

DOOR = SRC / "capi" / "split" / "front" / "autograd" / "rule_rows.mojo"
SINGLE = SRC / "autograd" / "rule_rows.mojo"
KIT = "autograd.member_family"
ROWS_IMPORT = re.compile(r"^from (\S+) import (rule_rows_\w+)\s*$", re.M)
#: rows that hold no rule: they say why there is none (optimize/rule_rows_integrate.mojo, ensemble/rule_rows_reasons.mojo,
#: and nlme/rule_rows_nlme.mojo, a family of classes whose table has no line yet: lane w1120b)
WORDS_ALONE = {"rule_rows_integrate", "rule_rows_reasons", "rule_rows_nlme"}


# ------------------------------------------------------------------------------------------ the Mojo text, read
def uncommented(line):
    """`line` without its comment (a # inside a string stays)."""
    quoted = False
    for at, letter in enumerate(line):
        if letter == '"' and (at == 0 or line[at - 1] != "\\"):
            quoted = not quoted
        elif letter == "#" and not quoted:
            return line[:at]
    return line


@functools.lru_cache(maxsize=None)
def text_of(module):
    path = SRC / (module.replace(".", "/") + ".mojo")
    return path.read_text() if path.is_file() else ""


@functools.lru_cache(maxsize=None)
def imports_of(module):
    """{the name a module uses: (the module it comes from, its name there)}."""
    found = {}
    for source, many, one in re.findall(r"^from (\S+) import (?:\(([^)]*)\)|([^\n(]+))", text_of(module), re.M):
        names = " ".join(uncommented(line) for line in (many or one).split("\n"))
        for item in names.split(","):
            words = item.split()
            if words:
                found[words[-1]] = (source, words[0])
    return found


def block_from(text, start, indent):
    """The definition that begins at `start`, up to the next line that is not deeper than `indent` columns; without its docstring
    and comments."""
    lines = text[start:].split("\n")
    kept = [lines[0]]
    signed = lines[0].rstrip().endswith(":")
    for line in lines[1:]:
        if signed and line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        signed = signed or line.rstrip().endswith(":")
        kept.append(line)
    body = re.sub(r'"""(?:.|\n)*?"""', "", "\n".join(kept), count=1)
    return "\n".join(uncommented(line) for line in body.split("\n"))


# ------------------------------------------------------------------------------------------ the Mojo text, run as Python
class Line(str):
    """A table's line, with its number `at` (-1 and "" for none): what `rule_row` answers and writes."""
    at = -1


@functools.lru_cache(maxsize=None)
def lines_of(table):
    """{a name of the first column: its Line} of a table's text (src/autograd/rule_text.mojo `rule_row`: the first line wins)."""
    held = {}
    for at, text in enumerate(table.split("\n")):
        for name in text.split("|")[0].split(","):
            if name and name not in held:
                held[name] = Line(text)
                held[name].at = at
    return held


class Lists:
    """`List[String]()` and `List[Int]()`."""
    def __class_getitem__(cls, _):
        return list


#: what a `find` calls that is not in a family's files: the text of a table (src/autograd/rule_text.mojo) and Mojo's own names
BASE = {
    "Int": int, "String": str, "Bool": bool, "StaticString": str, "Error": RuntimeError, "List": Lists,
    "rule_cut": lambda text, separator: text.split(chr(separator)),
    "rule_slice": lambda text, start, end: text[start:end],
    "table_line": lambda table, name: lines_of(table).get(name, Line("")),
}


def python_of(text):
    """The Mojo text of a small function or of a constant, as Python's."""
    text = re.sub(r"\)\s*raises\b", ")", text)
    text = re.sub(r"^(\s*)(?:var|ref) ", r"\1", text, flags=re.M)
    text = re.sub(r"\b(?:mut|var|imm) (\w+:)", r"\1", text)
    text = re.sub(r"([\w)\]])\^(?=\s|$|\)|,)", r"\1", text)
    text = text.replace("[byte=", "[").replace(".copy()", "").replace(".as_bytes()", ".encode()")
    text = text.replace(".byte_length()", ".__len__()")
    inside = r"(?:[^()]|\((?:[^()]|\([^()]*\))*\))*?"
    return re.sub(r"\brule_row\((" + inside + r"), (\w+)\)", r"(\2 := table_line(\1)).at", text)


def words_in(text):
    return set(re.findall(r"\b[A-Za-z_]\w*\b", re.sub(r'"""(?:.|\n)*?"""|"[^"\n]*"', "", text)))


SPACES = {}


def brought(module, name):
    """Defines `name` of the Mojo module `module`, a function or a constant, in the module's own space (`SPACES`), with everything
    its text names, through imports; nothing for a name the module does not define. A text that is no Python stays undefined: a
    `find` that needs it fails by its name."""
    space = SPACES.setdefault(module, dict(BASE))
    if name in space:
        return
    text = text_of(module)
    found = re.search(r"^def " + re.escape(name) + r"\(", text, re.M)
    if found:
        space[name] = None  # (a function that calls itself finds its name; its own definition replaces this)
        define(module, block_from(text, found.start(), 0), name)
        return
    found = re.search(r"^comptime " + re.escape(name) + r'(?:: \w+)? = ("""(?:.|\n)*?"""|[^\n]*)', text, re.M)
    if found:
        value = found.group(1) if found.group(1).startswith('"""') else python_of(uncommented(found.group(1)))
        for word in words_in(value):
            brought(module, word)
        try:
            space[name] = eval(value.strip(), space)
        except (SyntaxError, NameError, TypeError, AttributeError):
            pass
        return
    source = imports_of(module).get(name)
    if source and source[0] != module and text_of(source[0]):
        brought(*source)
        if source[1] in SPACES[source[0]]:
            space[name] = SPACES[source[0]][source[1]]


def define(module, text, name):
    """Runs the function text `text` in `module`'s space under `name`, after what it names."""
    space = SPACES.setdefault(module, dict(BASE))
    for word in words_in(text) - {name}:
        brought(module, word)
    code = "from __future__ import annotations\n" + python_of(textwrap.dedent(text))
    try:
        exec(compile(code, module + "." + name, "exec"), space)
    except SyntaxError:
        space.pop(name, None)


@functools.lru_cache(maxsize=None)
def asked(module, name):
    """The static method `name` (`find`, `holds`) of the family in the rows module `module`, as a Python function."""
    text = text_of(module)
    found = re.search(r"^    def " + name + r"\(", text, re.M)
    if not found:
        return None
    define(module, block_from(text, found.start(), 4), name)
    return SPACES[module].pop(name)


# ------------------------------------------------------------------------------------------ what a rows module answers for
@functools.lru_cache(maxsize=None)
def function_units():
    """{a public function's path: the unit whose rows route its entry table}."""
    return cs._function_units(cs.load_map())


@functools.lru_cache(maxsize=None)
def class_units():
    """{an estimator's name: the unit whose rows route its member family}."""
    return cs._class_units(cs.load_map())


def is_of_classes(module):
    return "(MemberFamily):" in text_of(module)


@functools.lru_cache(maxsize=None)
def class_table(module):
    """(the first number, the lines) of a rows module of classes."""
    assert asked(module, "lines") and asked(module, "first"), module
    return asked(module, "first")(), asked(module, "lines")()


@functools.lru_cache(maxsize=None)
def composed(module):
    """{a class: its Line} of what a rows module of classes says of answers made of members (autograd/member_compose.mojo THE LINE)."""
    answers = asked(module, "composed") if is_of_classes(module) else None
    return lines_of(answers()) if answers else {}


@functools.lru_cache(maxsize=None)
def claims(module):
    """{a public function, or a class's method: its rule's number} of what the rows module `module` has a rule for."""
    if is_of_classes(module):
        first, table = class_table(module)
        return {name: first + line.at for name, line in lines_of(table).items()}
    find = asked(module, "find")
    if find is None:
        return {}
    return {path: rule for path in function_units() for rule in (find(path),) if rule >= 0}


# ------------------------------------------------------------------------------------------ the units and the door
@functools.lru_cache(maxsize=None)
def rows_of_units():
    """{unit: {rows function: its module}} for every unit root that imports a family's rows."""
    found = {}
    for unit in cs.load_map()["units"]:
        text = (SRC / unit["root"]).read_text()
        rows = {name: module for module, name in ROWS_IMPORT.findall(text)}
        if rows:
            found[unit["unit"]] = rows
    return found


def all_rows():
    return {name: module for rows in rows_of_units().values() for name, module in rows.items()}


def the_door(text):
    """(the units `_holds_rules` names, `_beside` as a Python function over units' names) of the door's text."""
    holds = re.search(r"^def _holds_rules\(", text, re.M)
    beside = re.search(r"^def _beside\(", text, re.M)
    assert holds and beside, "the door has no _holds_rules or no _beside"
    units = {name.lower() for name in re.findall(r"unit == SPLIT_UNIT_(\w+)", block_from(text, holds.start(), 0))}
    body = block_from(text, beside.start(), 0)
    known = {"Int": int, "String": str}
    known.update({"SPLIT_UNIT_" + name: name.lower() for name in re.findall(r"SPLIT_UNIT_(\w+)", body)})
    exec(compile(body, str(DOOR), "exec"), known)  # (compares, startswith, find and returns: the same in both languages)
    return units, known["_beside"]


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
    assert {entry.split(".")[0] for entry in lost} == {"cluster", "Birch", "FeatureAgglomeration"}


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
    # (a `find` this file can not read would pass the first case by claiming nothing)
    for name, module in all_rows().items():
        assert bool(claims(module) or composed(module)) != (name in WORDS_ALONE), (name, module)


def test_what_a_class_is_made_of_is_said_by_its_own_unit():
    # (RULE_OP_COMPOSED is asked of the unit of the class's member family, never of the one `_beside` names: the door's `_asked`)
    holds, _ = the_door(DOOR.read_text())
    where = {}
    for unit, rows in rows_of_units().items():
        for module in rows.values():
            for name, line in composed(module).items():
                assert name not in where, name
                where[name] = unit
                assert len(line.split("|")) == 5, (name, "the classes | the attribute | the form | the methods | what the class adds")
    assert where and set(where.values()) <= holds
    wrong = {name: (unit, class_units().get(name)) for name, unit in where.items() if class_units().get(name) != unit}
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
    # (the single library asks each family in turn whether a number is its own: autograd/rule_family.mojo `holds`)
    brought(KIT, "MEMBER_WIDTH")
    width = SPACES[KIT]["MEMBER_WIDTH"]
    owners = {}
    for name, module in all_rows().items():
        if is_of_classes(module):
            first, table = class_table(module)
            assert len(table.split("\n")) <= width, name
            owners[name] = lambda rule, first=first: first <= rule < first + width
        elif asked(module, "holds"):
            owners[name] = asked(module, "holds")
    for name, module in all_rows().items():
        for path, rule in claims(module).items():
            assert [other for other in owners if owners[other](rule)] == [name], (path, rule)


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
    exec(compile("from __future__ import annotations\n" + code, "case", "exec"), space)
    assert [space["find"](name) for name in ("a.served", "a.excluded", "b.other", "a.absent")] == [7, -1, -1, -1]
