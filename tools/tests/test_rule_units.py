# SPDX-License-Identifier: Apache-2.0
"""EVERY FUNCTION WITH A DERIVATIVE RULE HAS A UNIT THAT ANSWERS IT IN THE SPLIT LIBRARY (lane w1110d; AGENTS.md "Where a body
lives"; src/autograd/rule_door.mojo THE RULE INTERFACE). The single library asks every family's rows; the split library asks ONE
unit, which src/capi/split/front/autograd/rule_rows.mojo chooses: the unit of the function's entry table, or the one `_beside`
names in its place, if `_holds_rules` says that it answers; then the unit `rules`. A rule whose unit is not asked is a gradient
refused "has no derivative rule" in the split library alone, which no compile and no run of the single library shows.

What is read, all of it text (nothing is compiled, staged or run):
  the units' rows     each unit root's `from <module> import rule_rows_<name>`
  a rows' functions   what its `find` compares a name with: the string literals and the tables of names it reads, through the
                      functions it calls (`claims`), kept where they are public functions
  a function's unit   tools/ops/capi_split.py `_function_units`: the generated function table and the unit map
  the door's choice   `_holds_rules` and `_beside`, whose Mojo text is also Python's (`the_door`)

A `find` is read by its words, so a name another guard of it excludes counts too: a function is answered when ANY of the rows that
claim it is in the unit asked, or in `rules`.

    python3 -m pytest -q tools/tests/test_rule_units.py

The cases are independent and take the parsed tree from one cached read: pytest-xdist splits them (`-n auto`) when installed.
"""
import functools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_split as cs  # noqa: E402

DOOR = SRC / "capi" / "split" / "front" / "autograd" / "rule_rows.mojo"
SINGLE = SRC / "autograd" / "rule_rows.mojo"
ROWS_IMPORT = re.compile(r"^from (\S+) import (rule_rows_\w+)\s*$", re.M)
LAST_UNIT = "rules"  # asked after every other
#: rows that hold no rule: they say why there is none (optimize/rule_rows_integrate.mojo)
WORDS_ALONE = {"rule_rows_integrate"}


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


@functools.lru_cache(maxsize=None)
def definition(module, name):
    """("def", its module, its text), ("table", its module, the words of its lines' first column), or None; through one import."""
    text = text_of(module)
    found = re.search(r"^def " + re.escape(name) + r"\(", text, re.M)
    if found:
        return "def", module, block_from(text, found.start(), 0)
    found = (re.search(r"^comptime " + re.escape(name) + r'(?:: \w+)? = """((?:.|\n)*?)"""', text, re.M)
             or re.search(r"^comptime " + re.escape(name) + r'(?:: \w+)? = "([^"\n]*)"', text, re.M))
    if found:
        firsts = [line.split("|")[0] for line in found.group(1).split("\n")]
        return "table", module, tuple(w.strip() for f in firsts for w in f.split(",") if w.strip())
    source = imports_of(module).get(name)
    if source and source[0] != module and text_of(source[0]):
        return definition(source[0], source[1])
    return None


def words_of_find(module, body):
    """(the string literals, the words of the tables) a `find` reads, through every function it calls."""
    literals, words, seen, waiting = set(), set(), set(), [(module, body)]
    while waiting:
        here, text = waiting.pop()
        literals.update(re.findall(r'"([^"\n]*)"', text))
        for name in set(re.findall(r"\b[A-Za-z_]\w*\b", re.sub(r'"[^"\n]*"', "", text))):
            if (here, name) in seen:
                continue
            seen.add((here, name))
            found = definition(here, name)
            if found is None:
                continue
            if found[0] == "table":
                words.update(found[2])
            elif (found[1], name) not in seen or found[1] == here:
                seen.add((found[1], name))
                waiting.append((found[1], found[2]))
    return literals, words


@functools.lru_cache(maxsize=None)
def function_units():
    """{a public function's path: the unit whose rows route its entry table}."""
    return cs._function_units(cs.load_map())


@functools.lru_cache(maxsize=None)
def claims(module):
    """The public functions the `find` of the rows module `module` answers for."""
    text = text_of(module)
    found = re.search(r"^    def find\(name: String\)", text, re.M)
    if not found:
        return frozenset()
    literals, words = words_of_find(module, block_from(text, found.start(), 4))
    prefixes = [""] + [w for w in literals if w.endswith(".")]
    paths = function_units()
    names = {p + w for p in prefixes for w in literals | words} & set(paths)
    # a law's functions: "stats." + a line's law + "." + a function the finds name
    heads = {p + w + "." for p in prefixes[1:] for w in words}
    names |= {path for path in paths
              if path.count(".") == 2 and path[:path.rfind(".") + 1] in heads and path[path.rfind(".") + 1:] in literals}
    return frozenset(names)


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


def unanswered(text):
    """The functions with a rule that no unit answers under the door's text `text`: 'name: the unit asked, the rows that have it'."""
    holds, beside = the_door(text)
    units, rows = function_units(), rows_of_units()
    having = {}
    for of_unit in rows.values():
        for name, module in of_unit.items():
            for path in claims(module):
                having.setdefault(path, set()).add(name)
    lost = []
    for path, which in sorted(having.items()):
        table = units[path]
        asked = set(rows.get(LAST_UNIT, {}))
        if table is not None:
            own = beside(table, path)
            if own in holds:
                asked |= set(rows.get(own, {}))
        if not which & asked:
            lost.append("%s: table of %s, asked of %s, rule in %s" % (
                path, table, beside(table, path) if table else LAST_UNIT, ", ".join(sorted(which))))
    return lost


# ------------------------------------------------------------------------------------------ the cases
def test_every_function_with_a_rule_is_answered_by_the_unit_the_door_asks():
    lost = unanswered(DOOR.read_text())
    assert not lost, ("no unit answers these in the split library (a line of `_beside` or a unit of `_holds_rules` is missing in "
                      + str(DOOR.relative_to(ROOT)) + "):\n" + "\n".join(lost))


def test_a_missing_line_of_the_door_is_seen():
    text = DOOR.read_text()
    line = 'name == "spatial.procrustes"'
    assert line in text
    lost = unanswered(text.replace(line, 'name == "no.such.function"'))
    assert [entry.split(":")[0] for entry in lost] == ["spatial.procrustes"]
    unit = "unit == SPLIT_UNIT_DENSITY"
    assert unit in text
    lost = unanswered(text.replace(unit, "unit == SPLIT_UNIT_RULES"))
    assert lost and all(entry.startswith("cluster.hierarchy.") for entry in lost)


def test_the_units_the_door_names_are_the_units_that_answer():
    holds, _ = the_door(DOOR.read_text())
    assert holds == set(rows_of_units()) - {LAST_UNIT}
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
    split = {name: module for rows in rows_of_units().values() for name, module in rows.items()}
    assert single == split
    for name in single:
        assert name + "(operation, ask, made)" in text, name


def test_one_unit_compiles_a_familys_rows():
    where = {}
    for unit, rows in rows_of_units().items():
        for name in rows:
            where.setdefault(name, []).append(unit)
    assert not {name: units for name, units in where.items() if len(units) != 1}


def test_every_rows_function_answers_for_some_function():
    # (a `find` this file can not read would pass the first case by claiming nothing)
    for rows in rows_of_units().values():
        for name, module in rows.items():
            assert name in WORDS_ALONE or claims(module), (name, module)
