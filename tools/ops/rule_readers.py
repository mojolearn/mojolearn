# SPDX-License-Identifier: Apache-2.0
"""WHICH FUNCTIONS AND WHICH CLASSES' METHODS HAVE A DERIVATIVE RULE, read from the rules' own registrations (AGENTS.md "Where a
body lives"; src/autograd/rule_door.mojo THE RULE INTERFACE), which the core asks too: no list of the rules is kept anywhere else.
Two readers use it: tools/tests/test_rule_units.py (every rule has a unit that answers it in the split library), out of which this
module came, and tools/ops/gen_catalog.py (what the catalog says of an operation's gradient).

What is read, all of it text (nothing is compiled, staged or run by the library's build):
  the units' rows     each unit root's `from <module> import rule_rows_<name>`
  a rows' functions   WHAT ITS `find` ANSWERS, asked of every public function: the Mojo text of `find` and of what it calls is run as
                      Python (`brought`: compares, returns, constants and the rows tables, which mean the same in both languages), so a
                      name a guard excludes, and a name a table holds without a rule, count for nothing
  a rows' classes     the methods its table of lines names (autograd/member_family.mojo A LINE; `lines`)
  a function's unit   tools/ops/capi_split.py `_function_units`: the generated function table and the unit map
  a class's unit      tools/ops/capi_split.py `_class_units`: the interface's list of estimators and the unit map
  a rule's arguments  what the core's own refusal says of the rule (`refusal_words`: the families' `words`, run as `find` is), and the
                      arguments it lists there (`served_arguments`)
  a class without     why, in the core's own table of reasons (`class_reasons`)

Every answer is kept after its first read. Serial: a few hundred small texts, about a second in all.
"""
import __future__
import functools
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_split as cs  # noqa: E402

ROWS_IMPORT = re.compile(r"^from (\S+) import (rule_rows_\w+)\s*$", re.M)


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


#: WHAT A TEXT OF THE TREE CAN DO WHEN IT IS RUN HERE: compute, and nothing else. These are the only names of Python's it finds (no
#: open, import, eval, getattr or print), so running one reads no file, writes none and starts nothing; a text that names another
#: fails by that name
PURE = {f.__name__: f for f in (abs, all, any, bool, chr, dict, divmod, enumerate, float, int, isinstance, len, list, max, min, ord,
                                pow, range, reversed, round, set, sorted, str, sum, tuple, zip)}

#: what a `find` calls that is not in a family's files: the text of a table (src/autograd/rule_text.mojo) and Mojo's own names
BASE = {
    "__builtins__": PURE, "Int": int, "String": str, "Bool": bool, "StaticString": str, "Error": RuntimeError, "List": Lists,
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


class Struct:
    """A struct of the Mojo module `module` as a text names it: `DrawnRules.find(name)` is its static method, read when it is asked.
    (`words` of resample/rules_drawn.mojo asks its own `find` so: without this, no function's words could be read at all, for
    `refusal_words` joins every family's.)"""
    def __init__(self, module, text):
        self._module, self._text, self._held = module, text, {}

    def __getattr__(self, name):
        found = None if name.startswith("_") else re.search(r"^    def " + re.escape(name) + r"\(", self._text, re.M)
        if not found:
            raise AttributeError(name)
        if name not in self._held:
            space = SPACES[self._module]
            before = space.get(name)
            define(self._module, block_from(self._text, found.start(), 4), name)
            self._held[name] = space.pop(name, None)
            if before is not None:
                space[name] = before
        return self._held[name]


SPACES = {}


def brought(module, name):
    """Defines `name` of the Mojo module `module`, a function, a constant or a struct (`Struct`), in the module's own space
    (`SPACES`), with everything its text names, through imports; nothing for a name the module does not define. A text that is no
    Python stays undefined: a `find` that needs it fails by its name."""
    space = SPACES.setdefault(module, dict(BASE))
    if name in space:
        return
    text = text_of(module)
    found = re.search(r"^struct " + re.escape(name) + r"\b", text, re.M)
    if found:
        space[name] = Struct(module, block_from(text, found.start(), 0))
        return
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
    try:  # (a type in a signature is a text: most are Mojo's)
        exec(compile(python_of(textwrap.dedent(text)), module + "." + name, "exec", __future__.annotations.compiler_flag, True),
             space)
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


# ------------------------------------------------------------------------------------------ what a rule serves
@functools.lru_cache(maxsize=None)
def ruled():
    """{a public function, or a class's method ("PCA.transform"): its rule's number} of every family."""
    return {path: rule for module in all_rows().values() for path, rule in claims(module).items()}


@functools.lru_cache(maxsize=None)
def composed_classes():
    """{a class whose answers' derivatives are made of its members' (a Pipeline, a search): the methods taken apart so}, of every
    family (autograd/member_compose.mojo THE LINE: the classes | the attribute | the form | the methods | what the class adds), and
    the programs, which are run as the operations they hold: the engine's own line (PROGRAMS: the classes | the methods)."""
    module, table = PROGRAMS
    brought(module, table)
    made = {name: line.split("|")[1] for name, line in lines_of(SPACES[module][table]).items()}
    made.update((name, line.split("|")[3]) for rows in all_rows().values() for name, line in composed(rows).items())
    return {name: tuple(m for m in methods.split(",") if m) for name, methods in made.items()}


#: the table of the classes that are programs (autograd/member_compose.mojo: "The programs' alone is here")
PROGRAMS = ("autograd.member_compose_programs", "PROGRAMS_RUN")
#: the table of why a class has no rule, a line a reason: the classes | the mathematics (its module's note)
REASONS = ("ensemble.rule_rows_reasons", "MEMBER_REASONS")


@functools.lru_cache(maxsize=None)
def class_reasons():
    """{a class: why what it answers has no rule, or which part of it has}, of the core's own table."""
    module, table = REASONS
    brought(module, table)
    return {name: line.split("|")[1] for name, line in lines_of(SPACES[module][table]).items()}


@functools.lru_cache(maxsize=None)
def class_forms():
    """{a class's method or fitted attribute with a rule: the form of its line} (autograd/member_family.mojo A LINE)."""
    return {name: line.split("|")[1] for module in all_rows().values() if is_of_classes(module)
            for name, line in lines_of(class_table(module)[1]).items()}


class Unread(Exception):
    """The words of a family that could not be run as Python; `said` holds what the other families say of the path."""
    said = ""


def refusal_words(path):
    """What a refusal of a gradient through `path` adds, as the core joins it (autograd/rule_door.mojo RULE_OP_WORDS): which
    arguments its rule serves, or why it has none; "" where no family says anything. A family whose text raises when it is run as
    Python (a word of Mojo's this reader does not have) takes no other family's words with it: `Unread` names it and carries them."""
    said, failed = [], []
    for module in all_rows().values():
        try:
            answers = asked(module, "words")
            text = answers(path) if answers else ""
        except Exception as why:  # noqa: BLE001 (said by `Unread`, below)
            failed.append("%s: %s" % (module, why))
            continue
        if text and text not in said:
            said.append(text)
    if failed:
        unread = Unread("; ".join(failed))
        unread.said = "".join(said)
        raise unread
    return "".join(said)


#: how a refusal says which arguments a rule serves (autograd/function_rules_expr.mojo `rule_served_words`, and the families' own
#: sentences in its form)
RESPECT = "with respect to "
SERVES = "Its rule serves "
WHICHEVER = re.compile(r"with respect to whichever of (.+?) it takes")
#: what a family says of a name its `find` answers although no gradient passes (a density without a closed form, a solver's backward)
NOTHING = "its rule serves no argument"


def serves_nothing(words):
    """Whether the refusal `words` say that the rule a `find` answers serves none of the function's arguments."""
    return NOTHING in words


#: one argument of a list, with what comes before it: "x", ", x", " and x", ", and x"; "the coefficients c" is c, "the answer y" is not y
LISTED = re.compile(r"(,? and |, )?(?:the (?!answer )\w+ )?(\w+)(?:, given as (?:one|a) tensor)?")
#: what follows a whole list
LIST_END = re.compile(r"$| ?[;.(:]|,? (?:and )?(?:only|given|with|without|of|where|for|by|at|all|on|that|which|but|not|no)\b")


def _list_at(text, names, whole):
    """The arguments among `names` that `text` begins with a list of; () where it begins with a sentence, or, with `whole`, where
    the list goes on with something that is no argument."""
    found, at, closed = [], 0, False
    while not closed:
        m = LISTED.match(text, at)
        if not m or m.group(2) not in names or bool(found) != bool(m.group(1)):
            break
        found.append(m.group(2))
        at, closed = m.end(), "and" in (m.group(1) or "")
    rest = text[at:]
    ended = LIST_END.match(rest) or (rest.startswith(", ") and (closed or " and " not in re.split(r"[;.(:]", rest)[0]))
    return tuple(dict.fromkeys(found)) if ended or (not whole and rest.startswith((", ", " and "))) else ()


def served_arguments(words, names):
    """The arguments among `names` that the refusal `words` (`refusal_words`) lists as served, in its order. What it says gradients
    are taken "with respect to" comes first; else what the rule "serves", or serves its answers "in" ("the answer y, in y0 and
    args"). Such a list counts only as a whole: "b, a and x of a filter that starts at rest" names three arguments; "a matrix" and
    "c and the places of evaluation" are sentences and name none ("a" there is an article), which is no statement that the rule
    serves nothing. One sentence for the functions of a family says "with respect to whichever of A, X and b it takes"."""
    several = WHICHEVER.search(words)
    if several:
        return tuple(n for n in re.split(r", (?:and )?| and ", several.group(1)) if n in names)
    at = words.find(RESPECT)
    if at >= 0:
        listed = _list_at(words[at + len(RESPECT):], names, whole=False)
        if listed:
            return listed
    at = words.find(SERVES)
    if at < 0:
        return ()
    said = words[at + len(SERVES):]
    _, answers, inside = re.split(r"[;.(:]", said)[0].partition(" in ")
    return _list_at(said, names, whole=True) or (_list_at(inside, names, whole=True) if answers else ())
