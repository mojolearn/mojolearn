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
  a rule's own rule   whether it can be differentiated a second time, and in which arguments (`twice_read`: a special function's
                      formulas, a law's row, a rule written with the kit that a row of TWICE_ROWS links and `kit_reading` proves;
                      tools/ops/twice_marks.py asks it of every function and says why the others have no mark)
  a class without     why, in the core's own table of reasons (`class_reasons`)
  a number's holders  each family's `holds`, asked of every number (`shared_numbers`): two holders are a defect

A TEXT THAT CAN NOT BE READ IS NEVER SKIPPED: `Unread` names its family (a rows module that is not found, an import in another form, a
family whose struct, `find` or `words` is not there, a word of Mojo's that does not run). A reader that passed over one text once lost
the arguments of 4,324 functions without a line said.

Every answer is kept after its first read. Serial: a few hundred small texts, about a second in all.
"""
import __future__
import ast
import functools
import itertools
import operator
import re
import sys
import textwrap
import types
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
        if value.startswith("(") and value.count("(") > value.count(")"):  # (a value in brackets over several lines)
            value = python_of(logical_lines("\n".join(uncommented(line) for line in text[found.start(1):].split("\n")[:64]))[0][1])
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


class Unread(Exception):
    """A text of the rules that this reader can not run or can not find: a word of Mojo's it does not have. NOTHING IS LEFT OUT FOR IT:
    the message names the family; `failed` is {a family's rows module: why}, `said` what the other families say of the path."""

    def __init__(self, why, failed=None, said=""):
        super().__init__(why)
        self.failed, self.said = dict(failed or {}), said


def constant(module, name):
    """What `name` of the Mojo module `module` is: a constant's value, a function."""
    brought(module, name)
    if SPACES[module].get(name) is None:
        raise Unread("%s has no %s that this reads" % (module, name))
    return SPACES[module][name]


#: how a rows function asks a family (autograd/rule_family.mojo `rule_rows_of`, autograd/member_family.mojo `member_rows_of`)
ASKS = re.compile(r"\b(?:rule|member)_rows_of\[(\w+)\]\(")


@functools.lru_cache(maxsize=None)
def struct_text(module, name):
    found = re.search(r"^struct " + re.escape(name) + r"\b", text_of(module), re.M)
    return block_from(text_of(module), found.start(), 0) if found else ""


@functools.lru_cache(maxsize=None)
def families(module):
    """((the module that holds it, its struct) of every family that the rows module `module` asks), in its order, through imports:
    spectral/rule_rows_sparse.mojo asks two, its own and the operators'. () for rows that are words alone."""
    if not text_of(module):
        raise Unread("%s: there is no such file under src" % module)
    found = []
    for name in dict.fromkeys(ASKS.findall(text_of(module))):
        where = (module, name) if struct_text(module, name) else imports_of(module).get(name, (module, name))
        if not struct_text(*where):
            raise Unread("%s asks the family %s, whose struct is not found" % (module, name))
        found.append(where)
    return tuple(found)


@functools.lru_cache(maxsize=None)
def asked(module, name, family=None):
    """The static method `name` (`find`, `holds`) of a family of the rows module `module` (its first, or `family`, one of `families`),
    as a Python function; None where the family has no such method."""
    known = families(module)
    if family is None and not known:
        return None
    where, struct = family or known[0]
    text = struct_text(where, struct)
    found = re.search(r"^    def " + name + r"\(", text, re.M)
    if not found:
        return None
    define(where, block_from(text, found.start(), 4), name)
    made = SPACES[where].pop(name, None)
    if made is None:
        raise Unread("%s: `%s` of %s is no text this reader can run" % (where, name, struct))
    return made


def needed(module, name, family):
    """`asked`, of a method that every family of functions has (autograd/rule_family.mojo RuleFamily)."""
    method = asked(module, name, family)
    if method is None:
        raise Unread("%s: the family %s has no `%s`" % (family[0], family[1], name))
    return method


def run(module, method, given):
    """`method(given)`; what it raises names the rows module."""
    try:
        return method(given)
    except Unread:
        raise
    except Exception as why:  # noqa: BLE001 (a word this reader has not, met where the text is run: said by the family's name)
        raise Unread("%s, asked of %r: %s: %s" % (module, given, type(why).__name__, why)) from why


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
    found = {}
    for family in families(module):  # (the first that finds a name answers, as the rows function asks them)
        find = needed(module, "find", family)
        for path in function_units():
            rule = run(module, find, path)
            if rule >= 0:
                found.setdefault(path, rule)
    return found


def shared_numbers(modules=None):
    """[(the first number, the last, the families that hold it)] of the rules' numbers that more than one family says are its own
    (autograd/rule_family.mojo `holds`; of classes, the MEMBER_WIDTH numbers from `first` on): the single library builds the rule of the
    first family it asks, whichever was meant. `modules`: the rows modules, all of them where none are given."""
    width = constant("autograd.member_family", "MEMBER_WIDTH")
    owners, claimed = {}, []
    for module in dict.fromkeys(all_rows().values() if modules is None else modules):
        claimed += claims(module).values()
        if is_of_classes(module):
            first = class_table(module)[0]
            claimed.append(first + width - 1)
            owners[module, module] = lambda rule, first=first: first <= rule < first + width
        else:
            for where, struct in families(module):
                owners[module, "%s of %s" % (struct, where)] = needed(module, "holds", (where, struct))
    out = []
    for number in range(min(claimed, default=0), max(claimed, default=-1) + width):  # (and a hundred past the last that is claimed)
        held = tuple(name for (module, name), holds in owners.items() if run(module, holds, number))
        if len(held) > 1:
            if out and out[-1][1:] == (number - 1, held):
                out[-1] = (out[-1][0], number, held)
            else:
                out.append((number, number, held))
    return out


# ------------------------------------------------------------------------------------------ the units and the door
@functools.lru_cache(maxsize=None)
def rows_of_units():
    """{unit: {rows function: its module}} for every unit root that imports a family's rows."""
    found = {}
    for unit in cs.load_map()["units"]:
        text = (SRC / unit["root"]).read_text()
        rows = {name: module for module, name in ROWS_IMPORT.findall(text)}
        lost = set(re.findall(r"\b(rule_rows_\w+)\(", text)) - set(rows)
        if lost:
            raise Unread("%s asks %s, imported in a form this reader does not have (a line: from <module> import <name>)" % (
                unit["root"], ", ".join(sorted(lost))))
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


# ------------------------------------------------------------------------------------------ how a rule is written
#: the forms of a function's rule (`rule_forms`): its function's own formula, which the deriver differentiates (autograd/rule_family.mojo
#: `stated`; autograd/function_rule_state.mojo); a row of the table of partial derivatives (FORMULAS, below); programs that the family
#: writes itself (an adjoint, a transposed evaluation, an implicit solve); and a family whose `stated` this reader can not run
DERIVED, TABLE, WRITTEN, FORM_UNREAD = "derived", "table", "written", "unread"


@functools.lru_cache(maxsize=None)
def rule_forms():
    """{a public function with a rule: DERIVED, TABLE, WRITTEN or FORM_UNREAD} (lane w1376: which rules are derived was stated by each
    family and counted by nobody). Read as `claims` reads a rule's number: the first family of a rows module that finds the name answers,
    and that family's own `stated` is asked of the number it found, as autograd/rule_family.mojo `rule_rows_of` asks it before a rule is
    built. A family without a `stated` has the trait's, False. The classes' methods are not here (their lines have forms of their own:
    `class_forms`), nor the rows that ask no family. A `stated` that does not run as Python answers FORM_UNREAD for its functions and
    takes no other family with it; a `find` that does not run is `Unread`, as everywhere."""
    found = {}
    for module in dict.fromkeys(all_rows().values()):
        if is_of_classes(module):
            continue
        for family in families(module):
            find = needed(module, "find", family)
            try:
                stated, readable = asked(module, "stated", family), True
            except Unread:
                stated, readable = None, False
            for path in function_units():
                if path in found or run(module, find, path) < 0:
                    continue
                form = WRITTEN if readable else FORM_UNREAD
                if stated is not None:
                    try:
                        form = DERIVED if run(module, stated, run(module, find, path)) else WRITTEN
                    except Unread:
                        form = FORM_UNREAD
                found[path] = form
    table, prefix = lines_of(constant(*FORMULAS[:2])), FORMULAS[2]
    for path, form in found.items():
        if form == WRITTEN and path.startswith(prefix) and path[len(prefix):] in table:
            found[path] = TABLE
    return found


@functools.lru_cache(maxsize=None)
def composed_classes():
    """{a class whose answers' derivatives are made of its members' (a Pipeline, a search): the methods taken apart so}, of every
    family (autograd/member_compose.mojo THE LINE: the classes | the attribute | the form | the methods | what the class adds), and
    the programs, which are run as the operations they hold: the engine's own line (PROGRAMS: the classes | the methods)."""
    made = {name: line.split("|")[1] for name, line in lines_of(constant(*PROGRAMS)).items()}
    made.update((name, line.split("|")[3]) for rows in all_rows().values() for name, line in composed(rows).items())
    return {name: tuple(m for m in methods.split(",") if m) for name, methods in made.items()}


#: the table of the classes that are programs (autograd/member_compose.mojo: "The programs' alone is here")
PROGRAMS = ("autograd.member_compose_programs", "PROGRAMS_RUN")
#: the table of why a class has no rule, a line a reason: the classes | the mathematics (its module's note)
REASONS = ("ensemble.rule_rows_reasons", "MEMBER_REASONS")


@functools.lru_cache(maxsize=None)
def class_reasons():
    """{a class: why what it answers has no rule, or which part of it has}, of the core's own table."""
    return {name: line.split("|")[1] for name, line in lines_of(constant(*REASONS)).items()}


@functools.lru_cache(maxsize=None)
def class_forms():
    """{a class's method or fitted attribute with a rule: the form of its line} (autograd/member_family.mojo A LINE)."""
    return {name: line.split("|")[1] for module in all_rows().values() if is_of_classes(module)
            for name, line in lines_of(class_table(module)[1]).items()}


def rows_said(module, path):
    """What rows that ask no family (optimize/rule_rows_integrate.mojo) say of `path`: their function itself is run."""
    found = re.search(r"^def (rule_rows_\w+)\(", text_of(module), re.M)
    if not found:
        raise Unread("%s: it asks no family and has no rows function" % module)
    made = types.SimpleNamespace(text="")
    question = constant("core.rule_route", "RULE_OP_WORDS")
    constant(module, found.group(1))(question, types.SimpleNamespace(name=path), made)
    return made.text


def module_words(module, path):
    """The words of every family of a rows module for `path`."""
    if not families(module):
        return rows_said(module, path)
    said = ""
    for family in families(module):  # (a family of classes may have none: autograd/member_family.mojo's default is "")
        answers = asked(module, "words", family) if is_of_classes(module) else needed(module, "words", family)
        said += answers(path) if answers else ""
    return said


def refusal_words(path):
    """What a refusal of a gradient through `path` adds, as the core joins it (autograd/rule_door.mojo RULE_OP_WORDS): which
    arguments its rule serves, or why it has none; "" where no family says anything. A family whose text raises when it is run as
    Python (a word of Mojo's this reader does not have) takes no other family's words with it: `Unread` names it and carries them."""
    said, failed = [], {}
    for module in all_rows().values():
        try:
            text = module_words(module, path)
        except Exception as why:  # noqa: BLE001 (said by `Unread`, below)
            failed[module] = "%s: %s" % (type(why).__name__, why)
            continue
        if text and text not in said:
            said.append(text)
    if failed:
        raise Unread("; ".join("%s: %s" % one for one in failed.items()), failed, "".join(said))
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


# ------------------------------------------------------------------------------------------ a rule that has a rule
#: the elementwise rules that are FORMULAS (autograd/function_rules_expr.mojo THE EXPRESSIONS): (the table's module, its name, what
#: stands before a row's name in the function's path)
FORMULAS = ("autograd.function_rules_special", "SPECIAL_RULES", "special.")
#: a call in a formula: `exp(`, `hyperu(`, `jvp!2(`, `airy#1(`, `beta.pdf[x,a,b](`
CALLED = re.compile(r"([A-Za-z_]\w*(?:[.!#]\w*)*)(?:\[[\w,]*\])?\(")


@functools.lru_cache(maxsize=None)
def recorded(name):
    """Whether a formula's session operation `name` is differentiated a second time: the recorded backward knows the tape's own kinds
    (autograd/higher.mojo `lower_vjp`) and refuses every operation from OPS_IMP_FIRST on, whose nodes are custom ones with a first-order
    rule only (autograd/higher_ops.mojo `higher_refusal`). None for a name that is no session operation."""
    code = constant("autograd.function_rules_expr", "_session_code")(name)
    # lane w1301: the import family's elementwise operations whose recorded backward is written (autograd/higher_import.mojo
    # `import_recorded`, WHAT IS SERVED): erf 48, softplus 50, abs 57, floor 58, sin 61, cos 62, sign 63 of the names a formula
    # may hold (autograd/ops_api.mojo OPS_*). Lane w1301c: lgamma and digamma (240, 241), the special family's own nodes, are
    # recorded too (lgamma's VJP a digamma node, digamma's a trigamma node)
    return None if code < 0 else code < constant("autograd.ops_api", "OPS_IMP_FIRST") or code in RECORDED_IMPORT


#: the session operations from OPS_IMP_FIRST on that the recorded backward differentiates (`recorded`)
RECORDED_IMPORT = (48, 50, 57, 58, 61, 62, 63,
                   # lane w1301b (`_activation_slope`): silu 51, leaky_relu 52, elu 53, hard_sigmoid 54, hard_swish 55, clip 56
                   51, 52, 53, 54, 55, 56,
                   # lane w1301c: gelu 49 in both forms, reciprocal 64, pow 65, minimum 66, maximum 67, lgamma 240, digamma 241
                   49, 64, 65, 66, 67, 240, 241)
#: what a formula writes that is no function and no session operation of one tensor, and that the recorded backward differentiates
#: too (lane w1301, autograd/higher_import.mojo): `where` and the comparisons (autograd/function_rules_expr.mojo `_compare_kind`);
#: lane w1301c: `pow` of two expressions (`g.pair(_OPS_POW, ..)`: the import family's pow of two tensors)
RECORDED_FORMS = ("where", "eq", "gt", "lt", "ge", "le", "pow")


def twice_differentiable(path):
    """Whether the derivative rule of function `path` can itself be differentiated, in one argument at least."""
    return bool(twice_arguments(path))


def twice_arguments(path):
    """The arguments of function `path` in which its derivative rule can itself be differentiated: THE CONDITION OF THE DOUBLE PULL
    (autograd/program_slots_push.mojo WHAT IS SERVED), read from the rule itself (`twice_read`): never a guess."""
    return twice_read(path)[0]


#: how `twice_read` came by its answer: a row of the special functions' table of formulas; a law's row; a rule written as a program
#: that a row of TWICE_ROWS names and `kit_reading` proves; nothing
BY_TABLE, BY_LAW, BY_PROGRAM, BY_NOTHING = "table", "law", "program", ""


@functools.lru_cache(maxsize=None)
def special_rows():
    """{a name of the special functions' table: its Line}."""
    return lines_of(constant(FORMULAS[0], FORMULAS[1]))


#: WHAT AN EXPRESSION WRITES OUT ITSELF (autograd/function_rules_expr.mojo `_apply`: `_ld_slope`, `_ld_product`, `_entropy_slope`, and
#: the named forms `ld` and `asinh`): arithmetic, comparisons and `where`, all recorded, and these functions of the library
EXPANDS = {"ld": ("log1p",), "ldc": ("log1p",), "ldp": ("log1p", "entr"), "asinh": ("log1p",), "gent": ("polygamma",)}
#: the session operations whose derivative `rule_diff` takes from a row of the special table (`_row_name`): the operation, its row
ROW_OF = {"erf": "erf", "sigmoid": "expit", "softplus": "softplus", "lgamma": "gammaln", "digamma": "digamma"}
#: the named forms an expression keeps without a value of its own nodes (`g.named(name, args, -1)`): how their node is written into a
#: program is not read here, so a formula that holds one is not judged
UNTAKEN = ("logi0", "logkv")


def call_known(name):
    """Whether a call that a rule's formula makes can stand in a backward program that is differentiated again: a session operation the
    recorded backward knows (`recorded`), a form it knows (RECORDED_FORMS), what an expression writes out of such (EXPANDS), or a
    function of the library that has a rule (a special function's row with a derivative, a function of a law)."""
    said = recorded(name)
    if said is not None:
        return said
    if name in RECORDED_FORMS:
        return True
    if name in EXPANDS:
        return all(call_known(inner) for inner in EXPANDS[name])
    return any(d != "-" for d in special_rows().get(name, "").split("|")[2:]) or "stats." + name in ruled()


def formula_reason(text, diffed):
    """"" where the formula `text` of a rule can stand in a backward that is differentiated again, else why not (the first call that
    can not). Every call in it has to be `call_known`. `diffed`: the rule does not hold `text` itself but its derivative, which
    autograd/function_rules_expr.mojo `rule_diff` writes: the formula's own operations, the tangent of each (`_tangent_text`: sums,
    products, quotients, `where`, `eq`, `pow`, `log`, `sign`, `sin`, `cos`, `sqrt`, all recorded) and, for a special function, the
    derivative formulas of ITS row (`_row_tangent`), whose calls have to be known too. A call with a mark (`jvp!2`, `airy#1`) or of a
    law's function has no tangent there, so a differentiated formula that holds one is not judged."""
    rows = special_rows()
    for name in dict.fromkeys(CALLED.findall(text)):
        if name in UNTAKEN:
            return "%s is a named form whose node this reader does not read" % name
        if not call_known(name):
            return "%s is no operation the recorded backward knows and no function with a rule" % name
        if not diffed:
            continue
        if re.search(r"[.!#]", name):
            return "%s stands in a formula that is differentiated, where it has no tangent" % name
        if name in ROW_OF and ROW_OF[name] not in rows:
            return "%s is differentiated by the row %s, which is not found" % (name, ROW_OF[name])
        for inner in (ROW_OF.get(name, name),) + EXPANDS.get(name, ()):
            for formula in rows.get(inner, "").split("|")[2:]:
                for called in () if formula == "-" else dict.fromkeys(CALLED.findall(formula)):
                    if called in UNTAKEN or not call_known(called):
                        return "the derivative of %s calls %s, no operation the recorded backward knows and no function with a rule" % (
                            inner, called)
    return ""


# ------------------------------------------------------------------------------------------ a law's rule that has a rule
#: the laws' two tables (metricsfn/rules_laws_table.mojo: its note states a row), and the number their rules begin at
#: (metricsfn/rule_rows_laws.mojo `LawRules.find`: FN_RULE_LAW + 8 * the row's line + which of the eight functions; a discrete law's
#: line counts from 1000)
LAWS = ("metricsfn.rules_laws_table", "LAW_RULES", "MASS_RULES")
LAW_FIRST = ("metricsfn.rule_rows_laws", "FN_RULE_LAW")
#: the first and the last number of the one rule of the laws' quantiles and summaries (ppf, isf, mean, var, std, entropy, median, support,
#: interval, stats): metricsfn/rules_quantiles.mojo `fn_quantile_programs` writes it in the float64 width (`RuleGraph.wide`), whose
#: operation has no derivative (autograd/wide.mojo: "the wide operation has no derivative")
WIDE_FIRST = ("metricsfn.rules_quantiles", "FN_RULE_QUANTILES")
WIDE_LAST = ("metricsfn.rules_quantiles", "FN_RULE_QUANTILES_LAST")
#: which of the eight functions (metricsfn/rules_laws.mojo `_law_form`): 0 logpdf, 1 pdf, 2 cdf, 3 sf, 4 logcdf, 5 logsf, 6 logpmf, 7 pmf
LAW_DENSITIES, LAW_LOGARITHMS, LAW_MASSES, LAW_PMF = (0, 1), (4, 5), (6, 7), 7


@functools.lru_cache(maxsize=None)
def law_twice(path):
    """((the arguments of the law's function `path` in which its rule can be differentiated again), why no more; None where `path`
    is no function a law's row rules). READ OF metricsfn/rules_laws.mojo `fn_law_programs`, the one rule of every row:
      a density or a mass   the backward is the row's log density differentiated (`rule_diff`; after ":" the derivatives themselves)
                            in X and in each shape the row serves, the limit at X = 0 where the row has one, and products, quotients,
                            sums, comparisons and `where` of them with the answer and the incoming gradient. It keeps its inputs and its
                            answer alone. So: every formula of the row has to pass `formula_reason`; then x, loc and scale (a mass:
                            none of them, they are whole numbers) and every shape that is not marked "--".
      cdf, sf, logcdf,      the backward calls the law's own density (logpdf for the two logarithms) at the node's arguments and
      logsf                 multiplies: that density has to have a rule of this table (a density that is "none" here has its rule in
                            another family's statement, which is not read: nothing is claimed); then x, loc and scale. The shapes the
                            row serves there (no "-") are added where its distribution formula passes `formula_reason` (after "r:" the
                            ratios themselves, else a function that is differentiated); where it does not, they are left out and why
                            is answered."""
    first = constant(*LAW_FIRST)
    rule = ruled().get(path, -1)
    parts = path.split(".")
    if rule < first or len(parts) != 3:
        return None
    form = (rule - first) % 8
    mass = form in LAW_MASSES
    row = lines_of(constant(LAWS[0], LAWS[2] if mass else LAWS[1])).get(parts[1])
    if row is None:
        raise Unread("%s: the rule of %s is a law's, and the law has no row in %s" % (LAWS[0], path, LAWS[2] if mass else LAWS[1]))
    columns = row.split("|")
    marks = [m for m in columns[1].split(",") if m]
    names = [re.match(r"\w*", m).group(0) for m in marks]
    density = columns[2]
    function = columns[3] if len(columns) > 3 else ""
    limit = columns[4] if len(columns) > 4 and not mass else ""
    if mass or form in LAW_DENSITIES:
        if density == "none":
            return (), "the law's row gives no closed derivative of its density (none)"
        explicit = density.startswith(":")
        why = formula_reason(density[1:] if explicit else density, not explicit)
        why = why or (formula_reason(limit, False) if limit else "")
        why = why or (formula_reason(function, False) if mass and form == LAW_PMF and function else "")
        if why:
            return (), why
        served = [n for n, m in zip(names, marks) if not m.endswith("--")]
        return tuple(([] if mass else ["x", "loc", "scale"]) + served), ""
    own = "stats.%s.%s" % (parts[1], "logpdf" if form in LAW_LOGARITHMS else "pdf")
    if own not in ruled():
        return (), "its backward calls %s, which has no rule" % own
    if density == "none":
        return (), "its backward calls %s, whose rule is a statement of another family: not read" % own
    found, why = ["x", "loc", "scale"], ""
    served = [n for n, m in zip(names, marks) if not m.endswith("-")]
    if served:
        if not function:
            why = "the row serves %s and gives no distribution formula" % ", ".join(served)
        elif function.startswith("r:"):
            why = formula_reason(function[2:], False)
        else:
            why = formula_reason(function, True)
        if not why:
            found += served
    return tuple(found), why


#: the discrete laws' distribution functions and summaries (metricsfn/rules_discrete.mojo: its table, and the first and the last of its
#: numbers), and the likelihoods of the continuous ones (metricsfn/rules_likelihood.mojo)
DISCRETE = ("metricsfn.rules_discrete", "DISCRETE_RULES", "_CDF", "_STATS", "_zipf_text")
LIKELIHOOD = ("metricsfn.rules_likelihood", "_NNLF")


@functools.lru_cache(maxsize=None)
def law_statement_twice(path):
    """As `law_twice`, of the two statements that one table writes for many laws (audit w1430); None where `path` is neither.
      cdf, sf, mean, var,   READ OF metricsfn/rules_discrete.mojo `fn_discrete_state`: the row's own formula in the shapes without a mark
      std, stats            ("F:" and the two summaries: differentiated; "D:" the derivatives themselves at the answer, "-" none in that
                            shape; "H" the text of `_zipf_text`), or a sum over the law's masses ("S", `_by_masses`: that mass has to be
                            proven in every shape the row serves); then sums, products, comparisons and a root (`_placed`). The mean
                            moves with loc.
      nnlf                  READ OF metricsfn/rules_likelihood.mojo `_nnlf`: less the sum of the law's logpdf over x, at the entries of
                            theta: that density has to be proven, in every shape for theta. The laws whose shape is a whole number are
                            another statement (`_nnlf_of_whole`), not read."""
    parts, rule = path.split("."), ruled().get(path, -1)
    if len(parts) != 3:
        return None
    law, kind = parts[1], parts[2]
    if kind == "nnlf" and rule == constant(*LIKELIHOOD):
        row = lines_of(constant(LAWS[0], LAWS[1])).get(law)
        found, _, why = twice_read("stats.%s.logpdf" % law)
        if row is None or "x" not in found or law in ("ksone", "kstwo"):
            return (), why or "its likelihood is a statement of its own, which is not read"
        shapes = [re.match(r"\w*", m).group(0) for m in row.split("|")[1].split(",") if m]
        return (("x", "theta"), "") if {"loc", "scale", *shapes} <= set(found) else (("x",), "theta: %s" % (
            why or "the density is not differentiated in every shape"))
    if not constant(DISCRETE[0], DISCRETE[2]) <= rule <= constant(DISCRETE[0], DISCRETE[3]):
        return None
    moves = ("loc",) if kind in ("mean", "stats") else ()
    if law == "poisson_binom":  # (sums of p and of p (1 - p))
        return ("p",) + moves, ""
    row = lines_of(constant(DISCRETE[0], DISCRETE[1])).get(law)
    if row is None:
        raise Unread("%s: the rule of %s is a law's, and the law has no row in %s" % (DISCRETE[0], path, DISCRETE[1]))
    columns = row.split("|")
    marks = columns[1].split(",")
    served = [m for m in marks if not m.endswith("-")]
    step = kind in ("cdf", "sf")
    for which in (2,) if step else (3, 4) if kind == "stats" else (3,) if kind == "mean" else (4,):
        form = columns[which]
        if form == "S":
            found, _, why = twice_read("stats.%s.pmf" % law)
            if why or not set(served) <= set(found):
                return (), "the law's mass is not proven (%s)" % (why or "not in every shape")
        elif step and form.startswith("D:"):
            slopes = dict(zip(marks, form[2:].split("&")))
            served = [name for name in served if slopes.get(name, "-") != "-"]
            why = next(filter(None, (formula_reason(slopes[name], False) for name in served)), "")
            if why:
                return (), why
        else:
            text = run(DISCRETE[0], lambda finite: constant(DISCRETE[0], DISCRETE[4])(finite, which - 2), law == "zipfian") if (
                form == "H") else form.removeprefix("F:")
            why = formula_reason(text, True)
            if why:
                return (), why
    return tuple(served) + moves, ""


# ------------------------------------------------------------------------------------------ a rule written as a program
#: THE ROWS A PERSON ADDS (tools/ops/twice_marks.py proposes them): a tab between `path`, `arguments` (commas between), `module:function`
#: (the function of the family's rules that writes the rule of `path`, as the family's `written` reaches it) and a note of what was
#: read. A ROW IS A LINK, NOT A MARK: the mark is made only where `kit_reading` proves the function it names. `+outputs` behind the
#: function: WITH_OUTPUTS below
TWICE_ROWS = "src/core/schema/twice_differentiable.tsv"
#: the rule kit (src/autograd/function_rule_kit.mojo): the struct whose methods write a rule's programs
KIT = "autograd.function_rule_kit"
#: the session operations a program of the kit may hold and the recorded backward differentiates: the tape's kinds the kit writes
#: (autograd/higher.mojo `lower_vjp`: matmul 1, add 2, sub 3, mul 4, div 5, tanh 8, exp 9, log 10, sqrt 11, scale 12, full 30 (a
#: constant), reshape 33 (a view); autograd/higher_rankn.mojo `rankn_recorded` and its note: permute 34, sum 35, max 37, concat 39,
#: narrow 40, conv2d 44, flip 189), and of the import family (autograd/higher_import.mojo `import_recorded`: every operation of one
#: tensor and of two, where 68, the comparisons 69, expand 71, argmax 72 (a place: 0), pad 73, cumsum 75), RECORDED_IMPORT with them
RECORDED_KIT = frozenset(RECORDED_IMPORT) | frozenset((1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 30, 33, 34, 35, 37, 39, 40, 44, 68, 69, 71, 72,
                                                       73, 75, 189))
#: the methods of RuleProgram that take their operation's code as an argument: a use of one is judged by the code it is given
RAW_METHODS = ("node", "_unary", "_binary", "_reduce")
#: the methods of RuleBuild that write no operation and keep nothing but an input, the answer or the incoming gradient
#: (with them keep_ids and keep_whole_output: whole numbers, a constant leaf of the recorded graph, autograd/ops_api.mojo `_saved_of_graph`)
BUILD_PLAIN = frozenset(("keep_ids", "keep_whole_output", "keep_input", "keep_answer", "gradient", "wants", "give", "give_zero",
                         "zero_rest", "refuse_if", "bad_answer", "refuse_answer", "forgotten", "gives_nothing", "finish"))
#: the methods of RuleBuild that keep another value: a second derivative then goes through whatever made it (autograd/ops_api.mojo
#: `_saved_replayed`): another OUTPUT OF THE SAME CALL goes through that output's own rule, which is another branch of the text that is
#: read, for this reader decides nothing by the output's number. WHETHER EACH OUTPUT THAT IS KEPT HAS A RULE (and not `return False` or
#: -1) a person reads, and says so in the row: `module:function+outputs` (audit w1430). Without that word the value is not followed
BUILD_KEEPS = frozenset(("keep_output", "keep_kept"))
WITH_OUTPUTS = "+outputs"
#: how the reasons that the word lifts end: a further output kept by a kit's rule, and one a statement reads (`s.others`)
LIFTED = ("(keep_output)", "(.others)")
#: A RULE WRITTEN AS ITS FUNCTION'S OWN FORMULA (audit w1430; autograd/function_rule_state.mojo): the function is given a RuleStatement
#: and the deriver (`rule_pull`) writes the backward. The methods of RuleStatement whose steps are operations of RECORDED_KIT, each with
#: an adjoint in `_pull_node` that is made of operations of RECORDED_KIT too (read there, branch by branch: the reads at places, 76,
#: and the scatter, 117, are the two that are not, and RECORDED_KIT has neither): so the formula, and the backward the deriver writes
#: of it, are differentiated again. `hold` (a number no gradient passes) is a product by 1 in the backward: there it moves with the
#: inputs, as the derivative it stands in does
STATE_PLAIN = frozenset(("arg", "wants", "hold", "along", "items", "number_or", "constant", "exp", "log", "sin", "cos", "least_of",
                         "most_of", "mean", "total", "shaped", "refuse"))
#: the methods that read at places a sort finds, and the one that reads another output of a call the statement makes
STATE_PLACES, STATE_PART = frozenset(("places", "picked", "sorted")), "part"
#: the steps that write a condition of the guard and nothing the backward reads (`rule_prune` drops them there)
STATE_GUARDS = frozenset(("stated_checked", "stated_checked_by_size"))
#: what opens, closes or differentiates a statement inside a rule: a program of its own, which the reading of a formula does not follow
STATE_FRAMES = frozenset(("stated_open", "stated_close", "rule_pull"))
#: the functions whose adjoint inside a statement is one more call of themselves (`_pull_matrix_function`), so that a rule of theirs is
#: all a second derivative needs
MATRIX_FUNCTIONS = frozenset(("linalg.logm", "linalg.fractional_matrix_power"))
#: the functions whose statements are being read: one that is read through itself is not proven
READING = []
USED = re.compile(r"(\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\.(\w+)\(")
#: a call of a function by its own name, with compile-time arguments too (`name[K](..)`; audit w1430: such a helper was passed over unread)
FREE = re.compile(r"(?<![.\w])([A-Za-z_]\w*)(?:\[[^\[\]\n]*\])?\(")
TYPED = re.compile(r"\b(\w+): (RuleProgram|RuleBuild|RuleStatement)\b")
#: what a function has to be given to write an operation of a rule (a program, or what holds one): a function of the tree that is
#: given none of them writes none, and is not read
PASSED = re.compile(r": (?:RuleProgram|RuleBuild|RuleStatement|OpsProgram|RuleGraph|RuleArgs)\b")
#: the other ways a rule's programs are written (the deriver's statement where the function is given none, the expressions' graph, a
#: program's own words): a function that names one is not proven by a reading of the kit's methods
OTHER_WAYS = ("RuleStatement", "RuleGraph", "RuleArgs", "OpsProgram")
#: the step that lowers an expression's text into a program, and its derivatives by the names it is given: read as a statement's formula
EXPRESSIONS = ("autograd.function_rule_steps", "_formula")
ALIASED = re.compile(r"\b(?:var|ref) (\w+) = (\w+)\.(backward|forward|guard|p)\s*$", re.M)
#: the programs a RuleBuild and a RuleStatement hold
HELD_PROGRAMS = {"RuleBuild": (".backward", ".forward", ".guard"), "RuleStatement": (".p",)}


@functools.lru_cache(maxsize=None)
def defs_of(module):
    """{a function of the Mojo module `module`: its text (`block_from`)}: the definitions at the margin."""
    text = text_of(module)
    return {m.group(1): block_from(text, m.start(), 0) for m in re.finditer(r"^def (\w+)[\[(]", text, re.M)}


@functools.lru_cache(maxsize=None)
def methods_named(module, name):
    """((the module, "Struct.method", its text)) of every method `name` of the structs that `module` holds or imports by name."""
    found = []
    here = re.findall(r"^struct (\w+)\b", text_of(module), re.M)
    for source, struct in [(module, one) for one in here] + [where for where in imports_of(module).values()]:
        text = struct_text(source, struct)
        at = re.search(r"^    def %s[\[(]" % re.escape(name), text, re.M)
        if at:
            found.append((source, "%s.%s" % (struct, name), textwrap.dedent(block_from(text, at.start(), 4))))
    return tuple(dict.fromkeys(found))


def head_of(block):
    """A definition's signature: its lines up to the one that ends with a colon."""
    lines = []
    for line in block.split("\n"):
        lines.append(line)
        if line.rstrip().endswith(":"):
            break
    return "\n".join(lines)


def _code_reason(module, name):
    """"" where the constant `name` of `module` (or a number written out: `s.p.node(75, ..)`) is the code of an operation of
    RECORDED_KIT, else why not."""
    try:
        code = int(name) if name.isdigit() else constant(module, name)
    except Unread:
        return "the operation's code %s is not read in %s" % (name, module)
    if not isinstance(code, int) or isinstance(code, bool):
        return "the operation's code %s of %s is no number" % (name, module)
    return "" if code in RECORDED_KIT else "the operation %s (%d) has no recorded backward this reader knows" % (name, code)


@functools.lru_cache(maxsize=None)
def program_methods():
    """{a method of RuleProgram: "" where every operation it writes is one the recorded backward differentiates, else why}, READ FROM
    THE KIT'S OWN TEXT: the codes its `self.node(..)` (and `_unary`, `_binary`, `_reduce`) are given, and the methods it is made of.
    `call` (OPS_FUNCTION) and the RAW_METHODS are not here: a use of one is judged where it is used."""
    text = struct_text(KIT, "RuleProgram")
    if not text:
        raise Unread("%s: the struct RuleProgram is not found" % KIT)
    blocks = {m.group(1): block_from(text, m.start(), 4) for m in re.finditer(r"^    def (\w+)\(", text, re.M)}
    found = {}

    def judged(name, seen=()):
        if name in found:
            return found[name]
        body = blocks[name][len(head_of(blocks[name])):]
        why = ""
        for code in re.findall(r"self\.(?:%s)\((\w+)" % "|".join(RAW_METHODS), body):
            if code in ("OPS_FUNCTION", "OPS_FUNCTION_OUTPUT"):
                continue  # (`call`: judged where it is used by the function it names; `output`: one more answer of such a call)
            why = why or _code_reason(KIT, code)
        for inner in re.findall(r"self\.(\w+)\(", body):
            if inner in blocks and inner not in RAW_METHODS and inner != name and inner not in seen:
                why = why or judged(inner, seen + (name,))
        found[name] = why
        return why
    for name in blocks:
        if name not in RAW_METHODS and name != "call" and not name.startswith("__"):
            judged(name)
    return found


def arguments_from(text, at):
    """The arguments of the call whose opening bracket stands right before place `at` of `text`, split at the commas of its own level."""
    depth, last, found, quoted = 0, at, [], False
    for here in range(at, len(text)):
        letter = text[here]
        if letter == '"' and text[here - 1] != "\\":
            quoted = not quoted
        elif quoted:
            continue
        elif letter in "([{":
            depth += 1
        elif letter in ")]}" and depth:
            depth -= 1
        elif letter in ")]}" or (letter == "," and not depth):
            found.append(text[last:here].strip())
            last = here + 1
            if letter != ",":
                break
    return found


def special_reason(name):
    """"" where the derivative of the special function `name`, as a statement takes it from its row (`_pull_call`), can be
    differentiated again: every formula of the row by `formula_reason`; else why not."""
    row = special_rows().get(name, "")
    if not row:
        return "special.%s has no row in the special functions' table" % name
    if "!!" in row:
        return "special.%s has a row whose order is the call's own, which is not read" % name
    for formula in row.split("|")[2:]:
        why = "" if formula == "-" else formula_reason(formula, False)
        if why:
            return "special.%s: %s" % (name, why)
    return ""


def inlined_reason(path):
    """"" where the rule of the function `path`, written into the backward of a statement that calls it, can be differentiated again
    in every argument it serves; else why not."""
    if path.startswith("special."):
        return special_reason(path[len("special."):])
    if path not in ruled():
        return "%s has no rule" % path
    if path in MATRIX_FUNCTIONS:
        return ""
    if path in READING:
        return "%s is read through itself" % path
    arguments, _, why = twice_read(path)
    return "" if arguments and not why else "the rule of %s is not proven (%s)" % (path, why or "no argument")


#: the most texts that one argument is followed to
MOST_TEXTS = 2048
#: what answers a number: Mojo's own functions, and methods of a call and of a program
NUMBERS = frozenset(("Float64", "Float32", "Int", "len", "abs", "whole", "real", "dim", "rank", "count"))


#: what a part begins with that no name of the part before it can go on into, and that calls none
APART = ("+", "-", "*", "/", ";", ",", ")", "&")


def items_written(name, body, module):
    """The expressions of every item that the list `name` of `body` can hold: those it is made of, once, and those appended to it.
    None where it is made elsewhere or twice, or where a statement or a call could write it otherwise."""
    made = list(re.finditer(r"^ *(?:var )?%s(?:: List\[String\])? = (\[|List\[String\]\(\))" % re.escape(name), body, re.M))
    if len(made) != 1 or re.search(r"\b%s(?:\.(?!copy\(|append\()\w+\(|\[[^\[\]]*\] [-+*/]?= )" % re.escape(name), body) or lent(
            name, logical_lines(body), module):
        return None
    items = [one for one in arguments_from(body, made[0].end()) if one] if made[0].group(1) == "[" else []
    return items + [arguments_from(body, at.end())[0] for at in re.finditer(r"\b%s\.append\(" % re.escape(name), body)]


def possible_texts(argument, body, bound, module, path):
    """EVERY TEXT that a call's `argument` can be, where several statements or a choice make it: sums of literals, `String(..)` of a
    number (its digits hold no name: written as 1), the two sides of a choice, every item of a list that it reads by a place
    (`items_written`), and a name's every value in `body`, with what is added to it behind (`text += ..`, once and twice, which shows
    every name that two parts side by side can form; once alone where that is too many and every part begins with a sign, APART). None
    where a part of it is not read: then nothing is claimed."""
    sets, standing = {}, {}
    for _, line in logical_lines(body):
        made = SET.match(line)
        if made:
            sets.setdefault(made.group(2), []).append((made.group(3), line[made.end():]))
    counted = set(re.findall(r"^ *for (\w+) in range\(", body, re.M))

    def parsed(text):
        try:
            return ast.parse(" ".join(python_of(text).split("\n")).strip(), mode="eval").body
        except SyntaxError:
            return None

    def number(node, seen):
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float))
        if isinstance(node, ast.UnaryOp):
            return number(node.operand, seen)
        if isinstance(node, ast.BinOp):
            return number(node.left, seen) and number(node.right, seen)
        if isinstance(node, ast.IfExp):
            return number(node.body, seen) and number(node.orelse, seen)
        if isinstance(node, ast.Subscript):  # (an extent of a shape: `call.out_shape.d[0]`)
            return isinstance(node.value, ast.Attribute) and node.value.attr == "d"
        if isinstance(node, ast.Call):
            return (node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")) in NUMBERS
        if isinstance(node, ast.Name):
            if isinstance(bound.get(node.id), int) or node.id in counted:
                return True
            values = sets.get(node.id, ())
            if not values:  # (a constant of the module, or one it imports)
                return type(worked_out(node.id, {}, module, None)) is int
            return bool(values) and node.id not in seen and all(number(parsed(value), seen | {node.id}) for _, value in values)
        return False

    def texts(node, seen):
        if isinstance(node, ast.Constant):
            return {node.value} if isinstance(node.value, str) else None
        if isinstance(node, ast.IfExp):
            one, two = texts(node.body, seen), texts(node.orelse, seen)
            return None if one is None or two is None else one | two
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            one, two = texts(node.left, seen), texts(node.right, seen)
            return None if one is None or two is None or len(one) * len(two) > MOST_TEXTS else {a + b for a in one for b in two}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "String" and not node.keywords:
            if not node.args:
                return {""}
            found = texts(node.args[0], seen) if len(node.args) == 1 else None
            return found if found is not None else {"1"} if len(node.args) == 1 and number(node.args[0], seen) else None
        if isinstance(node, ast.Name):
            if isinstance(bound.get(node.id), (str, tuple)):
                held = (bound[node.id],) if isinstance(bound[node.id], str) else bound[node.id]
                return set(held) if all(isinstance(one, str) for one in held) else None
            if node.id not in sets:
                known = worked_out(node.id, {}, module, None)
                return {known} if isinstance(known, str) else None
            if node.id in standing:
                return standing[node.id]
            if node.id in seen:
                return None
            first, more, again = set(), set(), []
            for how, value in sets[node.id]:
                if not how and re.search(r"(?<![\w\"])%s(?![\w\"])" % re.escape(node.id), value):  # (`text = String("-") + text`)
                    again.append(value)
                    continue
                found = texts(parsed(value), seen | {node.id}) if how in ("", "+") else None
                if found is None:
                    return None
                (more if how else first).update(found)
            made = first | {a + b for a in first for b in more}
            if len(first) * len(more) ** 2 <= MOST_TEXTS or not all(b.startswith(APART) for b in more):
                if len(first) * len(more) ** 2 > MOST_TEXTS ** 2:
                    return None
                made |= {a + b + c for a in first for b in more for c in more}
            for value in again:  # (what the name held before stands in what it is set to)
                standing[node.id] = frozenset(made)
                found = texts(parsed(value), seen | {node.id})
                del standing[node.id]
                if found is None:
                    return None
                made = made | found
            return made if first and len(made) <= MOST_TEXTS else None
        known = worked_out(ast.unparse(node), bound, module, path) if isinstance(node, ast.expr) else None
        if isinstance(known, str):
            return {known}
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and not isinstance(node.slice, ast.Slice) and (
                node.value.id not in seen):
            items = items_written(node.value.id, body, module)
            every = [texts(parsed(item), seen | {node.value.id}) for item in items or ()]
            return set().union(*every) if every and None not in every else None
        return None
    found = texts(parsed(argument), frozenset())
    return tuple(sorted(found)) if found else None


def texts_given(argument, body, bound, module, path):
    """The texts that a call's first `argument` can be: the one it is (`worked_out`: a literal, a sum of them, a name that holds one),
    or every one that the statements of `body` can make it (`possible_texts`); None where it is not read."""
    one = worked_out(argument, bound, module, path)
    if isinstance(one, (str, tuple)):  # (a tuple: a parameter that the callers give one of these texts)
        return (one,) if isinstance(one, str) else one if all(isinstance(text, str) for text in one) else None
    return possible_texts(argument, body, bound, module, path)


def statement_reason(method, texts):
    """"" where the step `method` of a RuleStatement (not of its program), whose first argument is one of `texts` (`texts_given`), can be
    differentiated again; else why not."""
    for text in texts or (None,):
        why = step_reason(method, text)
        if why:
            return why
    return ""


def step_reason(method, text):
    """`statement_reason` of one text, None where it is not read."""
    if method in STATE_PLAIN:
        return ""
    if method in STATE_PLACES:
        return "%s reads at places (operation 76, whose adjoint is the scatter 117): neither has a recorded backward" % method
    if method == STATE_PART:
        return "part reads another output of a call the statement makes, whose rule is not read"
    if method == "formula":
        return "a formula whose text is not in the text" if text is None else formula_reason(text, True)
    if method == "special":
        return "a special function whose name is not in the text" if text is None else special_reason(text)
    if method in ("call", "call_with"):
        return "a call of a function whose name is not in the text" if text is None else inlined_reason(text)
    if method in ("linear", "linear_by"):  # (its adjoint is one more call of the same function, on constant matrices)
        if text is None:
            return "a call of a function whose name is not in the text"
        return "" if text in ruled() else "%s has no rule" % text
    return "%s is no method of RuleStatement this reader knows" % method


@functools.lru_cache(maxsize=None)
def kit_reading(module, function):
    """((why the rule that `function` of the Mojo module `module` writes is NOT proven to be differentiable again: () where it is),
    (what was read: the methods and the calls)). THE PROOF, of the function's text and of every function of the tree that it calls, by
    name, through imports:
      every method it calls on a program of the kit (a RuleProgram it is given; `.backward`, `.forward` and `.guard` of a RuleBuild)
          writes operations of RECORDED_KIT alone (`program_methods`; a RAW method by the code it is given);
      every function of the library such a program calls (`.call(String("name"), ..)`, the name in the text) has a rule (`ruled`);
      every method it calls on a RuleBuild is of BUILD_PLAIN: the rule keeps its inputs and its answer and nothing else;
      every step of a RuleStatement it is given (audit w1430: a rule written as its function's own formula, whose backward the deriver
          writes) is one of `statement_reason`: a step of STATE_PLAIN; a formula whose calls are known, and those of its derivative; a
          special function whose row's formulas are; a function of the library whose own rule is proven, in every argument it serves;
          and it reads no other output of its node (`s.others`), unless the row says that each has a rule (WITH_OUTPUTS).
    WHAT IS NOT PROVEN IS NEVER ASSUMED: a method this reader does not know, a code it can not read, a call or a formula whose text is
    not in the text, and a program handed to a function this reader does not find. A name that is no function of the tree (a type, a
    word of Mojo's) and is handed no program writes no operation and is passed over."""
    if function not in defs_of(module):
        return ("%s has no function %s" % (module, function),), ()
    if not {kind for _, kind in TYPED.findall(head_of(defs_of(module)[function]))} & {"RuleBuild", "RuleStatement"}:
        return ("%s.%s is given no RuleBuild and no RuleStatement: it is no rule written with the kit" % (module, function),), ()
    return rule_read(module, function, defs_of(module)[function])[:2]


def logical_lines(body):
    """[(the indentation, the text)] of the statements of `body`, one that runs over several lines joined into one."""
    out, held, indent = [], "", 0
    for line in body.split("\n"):
        if not line.strip():
            continue
        if not held:
            indent = len(line) - len(line.lstrip())
        held = (held + " " + line.strip()).strip()
        bare = re.sub(r'"(?:\\.|[^"\\])*"', "", held)
        if sum(bare.count(c) for c in "([{") <= sum(bare.count(c) for c in ")]}"):
            out.append((indent, held))
            held = ""
    return out + ([(indent, held)] if held else [])


class Cut(str):
    """A text that `rule_cut` cut: `parts` its pieces."""
    parts = ()


def worked_out(text, bound, module, path):
    """The value of the Mojo expression `text` where the function asked about decides it: `path` for `call.name`, `bound` for the names
    that hold a known value (a rule's number, the path, a test of either), the module's own constants, and comparisons, startswith /
    endswith, and / or / not, sums, a part (`name[byte=8:]`) and a small function (`_term_of(name)`) of them; a field of a struct the
    function made (`s.table`, `fields_made`), a table's row (`rule_row(TABLE, name, row) >= 0`) and a piece of a text that is cut; a
    tuple of whole numbers where one of two is chosen and it is not known which. None where anything else enters (an argument, a shape,
    an output)."""
    try:
        tree = ast.parse(" ".join(python_of(text).split("\n")).strip(), mode="eval").body
    except SyntaxError:
        return None

    def of(node):
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, (bool, int, str)) else None
        if isinstance(node, ast.Name):
            if node.id in bound:
                return bound[node.id]
            if not (re.search(r"^comptime %s\b" % re.escape(node.id), text_of(module), re.M) or node.id in imports_of(module)):
                return None
            try:
                value = constant(module, node.id)
            except Unread:
                return None
            return value if isinstance(value, (bool, int, str)) else None
        if isinstance(node, ast.Attribute):
            if node.attr == "at" and isinstance(node.value, ast.NamedExpr):  # (`rule_row(TABLE, name, row)`, as `python_of` writes it)
                return getattr(of(node.value.value), "at", None)
            owner = node.value.id if isinstance(node.value, ast.Name) else ""
            return path if (owner, node.attr) == ("call", "name") else bound.get("%s.%s" % (owner, node.attr))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = of(node.operand)
            return -value if type(value) is int else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value = of(node.operand)
            return None if not isinstance(value, bool) else not value
        if isinstance(node, ast.BoolOp):
            values, ends = [of(v) for v in node.values], isinstance(node.op, ast.Or)
            if any(v is ends for v in values):
                return ends
            return (not ends) if all(v is (not ends) for v in values) else None
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            one, two = of(node.left), of(node.right)
            if isinstance(one, str) and isinstance(two, str) and isinstance(node.op, ast.Add):
                return one + two
            if type(one) is not type(two) or not isinstance(one, int) or isinstance(one, bool):
                return None
            return one + two if isinstance(node.op, ast.Add) else one - two if isinstance(node.op, ast.Sub) else one * two
        if isinstance(node, ast.Compare):
            values = [of(v) for v in [node.left] + node.comparators]
            if any(v is None for v in values) or any(type(o) not in COMPARES for o in node.ops):
                return None
            said = set()
            for each in itertools.product(*(v if isinstance(v, tuple) else (v,) for v in values)):
                if len({str if isinstance(v, str) else type(v) for v in each}) != 1:
                    return None
                said.add(all(COMPARES[type(o)](one, two) for o, one, two in zip(node.ops, each, each[1:])))
            return said.pop() if len(said) == 1 else None
        if isinstance(node, ast.IfExp):
            test = of(node.test)
            if isinstance(test, bool):
                return of(node.body if test else node.orelse)
            either = of(node.body), of(node.orelse)
            return either if all(type(one) is int for one in either) else None
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int:
            whole = of(node.value)  # (`rule_cut(row, ord("|"))[1]`)
            return whole.parts[node.slice.value] if isinstance(whole, Cut) and node.slice.value < len(whole.parts) else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "rule_cut" and len(node.args) == 2:
            whole, by = of(node.args[0]), node.args[1]
            if not isinstance(whole, str) or not (isinstance(by, ast.Call) and len(by.args) == 1 and isinstance(by.args[0], ast.Constant)):
                return None
            whole = Cut(whole)
            whole.parts = tuple(whole.split(by.args[0].value))
            return whole
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "table_line" and len(node.args) == 2:
            table, name = of(node.args[0]), of(node.args[1])
            return lines_of(table).get(name, Line("")) if isinstance(table, str) and isinstance(name, str) else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "__len__" and not node.args:
            whole = of(node.func.value)  # (`word.byte_length()`)
            return len(whole) if isinstance(whole, str) else None
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice) and node.slice.step is None:  # (`name[byte=18:]`)
            whole, ends = of(node.value), [None if end is None else of(end) for end in (node.slice.lower, node.slice.upper)]
            known = all(given is None or type(value) is int and value >= 0
                        for given, value in zip((node.slice.lower, node.slice.upper), ends))
            return whole[ends[0]:ends[1]] if isinstance(whole, str) and known else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and node.func.id not in READS:
            source = (module, node.func.id) if node.func.id in defs_of(module) else imports_of(module).get(node.func.id)
            given = [of(one) for one in node.args]
            if not source or source[1] not in defs_of(source[0]) or any(one is None or isinstance(one, tuple) for one in given) or not given:
                return None
            if re.search(r"\b(?:mut|ref) ", head_of(defs_of(source[0])[source[1]])):
                return None
            try:  # (a function of the name alone, `_term_of(name)`, run as a family's `find` is)
                value = constant(*source)(*given)
            except Exception:  # noqa: BLE001 (a word this reader has not: then the value is not known)
                return None
            return value if isinstance(value, (bool, int, str)) else None
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
            given = of(node.args[0])
            if isinstance(node.func, ast.Name) and node.func.id in ("String", "Int"):
                return given
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("startswith", "endswith", "find", "rfind"):
                whole = of(node.func.value)
                if isinstance(whole, str) and isinstance(given, str):
                    return getattr(whole, node.func.attr)(given)
        return None
    return of(tree)


COMPARES = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
            ast.GtE: operator.ge}
#: a value chosen of two, alone on its line: `return a if c else b`
CHOICE = re.compile(r"^(return |(?:var )?\w+ = )(.+?) if (.+?) else (.+)$")
SET = re.compile(r"^(var |ref )?(\w+)(?:: \w+)? ([-+*/]?)= ")
#: Mojo's own functions that take a value and write none
READS = frozenset(("String", "Int", "Float32", "Float64", "Bool", "range", "len", "min", "max", "abs"))


def balanced(text):
    return all(text.count(a) == text.count(b) for a, b in ("()", "[]", "{}"))


def names_set(lines):
    """The names that the statements `lines` give a value (the one that a `rule_row` writes too)."""
    return {made.group(2) for made in (SET.match(text) for _, text in lines) if made} | {
        asked.group(2) for _, text in lines for asked in ROW.finditer(text)}


def parameters_of(text):
    """The parameters of the definition `text`, in their order, each as it is written."""
    opened = re.match(r"def \w+(?:\[[^\[\]]*\])?\(", text)
    return arguments_from(head_of(text), opened.end()) if opened else []


def lent(name, lines, module):
    """Whether a function that `lines` call with `name` itself as an argument could write it: one that takes it `mut`, or one this
    reader does not find."""
    for _, text in lines:
        for m in FREE.finditer(text):
            given = [re.sub(r"^\w+ ?= ?(?=\w+$)", "", x) for x in arguments_from(text, m.end())]
            if name not in given or m.group(1) in READS or m.group(1) in ("if", "elif", "while", "return", "not", "and", "or", "in"):
                continue
            source = (module, m.group(1)) if m.group(1) in defs_of(module) else imports_of(module).get(m.group(1))
            takes = parameters_of(defs_of(source[0])[source[1]]) if source and source[1] in defs_of(source[0]) else []
            if given.index(name) >= len(takes) or takes[given.index(name)].startswith(("mut ", "ref ")):
                return True
        for m in re.finditer(r"\w\.(\w+)\(", text):  # (a method of a struct of the rules)
            given = arguments_from(text, m.end())
            for _, _, block in methods_named(module, m.group(1)) if name in given else ():
                takes = parameters_of(block)[1:]
                if given.index(name) >= len(takes) or takes[given.index(name)].startswith(("mut ", "ref ")):
                    return True
    return False


#: a field that is set, or one of its items: `s.code = ..`, `s.at[2] = ..`
FIELD = re.compile(r"^(\w+\.\w+)(\[.*?\])? ([-+*/]?)= ")
#: a table's row asked for by a name, written into a local: `rule_row(TABLE, name, row)`
ROW = re.compile(r"\brule_row\(((?:[^()]|\([^()]*\))*), (\w+)\)")


def fields_made(name, value, bound, module, path):
    """{"name.field": its value} of the fields that are known when `value`, the making of a struct of the rules, is given what `bound`
    knows: those its `__init__` sets once, outside every block."""
    called = re.match(r"(\w+)\(", value)
    struct = imports_of(module).get(called.group(1), (module, called.group(1)))[1] if called else ""
    made = [one for one in methods_named(module, "__init__") if one[1] == struct + ".__init__"]
    if len(made) != 1:
        return {}
    source, _, text = made[0]
    given, fields = {}, {}
    for parameter, argument in zip(parameters_of(text)[1:], arguments_from(value, called.end())):
        if re.match(r"\w+ ?= ?[^=]", argument):
            return {}
        given[PARAMETER.match(parameter).group(1)] = worked_out(argument, bound, module, path)
    given = {parameter: one for parameter, one in given.items() if one is not None}
    lines = logical_lines(text[len(head_of(text)):])
    for indent, line in lines:
        at = FIELD.match(line)
        if at:
            field = name + "." + at.group(1).split(".")[1]
            plain = indent == lines[0][0] and not at.group(2) and not at.group(3) and field not in fields
            fields[field] = worked_out(line[at.end():], given, source, None) if plain else None
    return {field: one for field, one in fields.items() if one is not None}


def fields_written(lines, module):
    """The fields ("s.code") that the statements `lines` set, or that a method they call on the struct sets (`mut self`)."""
    found = set()
    for _, text in lines:
        at = FIELD.match(text)
        if at:
            found.add(at.group(1))
        for owner, method in re.findall(r"\b(\w+)\.(\w+)\(", text):
            for _, _, block in methods_named(module, method):
                if re.match(r"def \w+\(mut self\b", block):
                    found |= {"%s.%s" % (owner, f) for f in re.findall(r"^ *self\.(\w+)(?:\[.*?\])? [-+*/]?= ", block, re.M)}
    return found


def forgotten_names(names, own):
    """Takes out of `own` what it knows of `names` (locals, fields) and of the fields of those that are locals."""
    for name in [n for n in own if n in names or n.split(".")[0] in names]:
        del own[name]


def decided(lines, bound, module, path):
    """(the statements of `lines` (`logical_lines`) that can run for the function `path`, whether they always leave the function): a
    branch whose condition `worked_out` finds False is dropped, one it finds True stands without its condition and ends its chain, and
    nothing is read behind a statement that always returns. What it can not decide stays whole, and a return inside a loop or any other
    block ends nothing but that block. `bound` follows the local names in the order of the text: a value that is worked out is known
    until the name is set again; a name that an undecided branch or a loop sets is known no more; one that a call could write (`lent`)
    is never known. So are the fields of a struct of the rules (`fields_made`, `fields_written`), and a table's row that `rule_row`
    writes (ROW)."""
    kept, at, own = [], 0, bound
    while at < len(lines):
        indent, text = lines[at]
        at += 1
        for asked in ROW.finditer(text):
            table, _, name = asked.group(1).partition(",")
            held = [worked_out(one, own, module, path) for one in (table, name)]
            own.pop(asked.group(2), None)
            if all(isinstance(one, str) for one in held):
                own[asked.group(2)] = lines_of(held[0]).get(held[1], Line(""))
        if text.startswith("if ") and text.endswith(":"):
            chain, head = [], text
            while True:
                inner = at
                while at < len(lines) and lines[at][0] > indent:
                    at += 1
                chain.append((head, lines[inner:at]))
                if at < len(lines) and lines[at][0] == indent and re.match(r"elif .*:$|else:$", lines[at][1]):
                    head = lines[at][1]
                    at += 1
                    continue
                break
            open_before, changed = False, set()
            for head, inner in chain:
                value = True if head == "else:" else worked_out(re.sub(r"^(?:el)?if ", "", head)[:-1], own, module, path)
                if value is False:
                    continue
                branch = dict(own)
                inside, ended = decided(inner, branch, module, path)
                if value is True and not open_before:
                    kept += inside
                    if ended:
                        return kept, True
                    here = {(SET.match(text) or [None] * 3)[2] for _, text in inside if text.startswith(("var ", "ref "))}
                    for name in names_set(inside) - here:  # (what it declares is its own; what it sets is known as it left it)
                        own.pop(name, None)
                        if name in branch:
                            own[name] = branch[name]
                    for name in here:  # (out of its scope the name is read no more, and `rule_read` reads the text as one scope)
                        if name in branch and name not in own:
                            own[name] = branch[name]
                    for name in [n for n in {**own, **branch} if "." in n]:  # (the fields are as the branch left them)
                        own.pop(name, None)
                        if name in branch:
                            own[name] = branch[name]
                    break
                open_before = True
                kept += [(indent, head)] + inside
                changed |= names_set(inside) | fields_written(inside, module)
                if value is True:
                    break
            forgotten_names(changed, own)
            continue
        if text.endswith(":"):  # (a loop, a try, a compile-time choice)
            inner = at
            while at < len(lines) and lines[at][0] > indent:
                at += 1
            forgotten_names(names_set(lines[inner:at]) | fields_written(lines[inner:at], module) | set(
                re.findall(r"\w+", re.match(r"(?:for (.*?) in )?", text).group(1) or "")), own)
            kept += [(indent, text)] + decided(lines[inner:at], dict(own), module, path)[0]
            continue
        choice = CHOICE.match(text)
        if choice and all(balanced(part) for part in choice.groups()) and " if " not in choice.group(4):
            value = worked_out(choice.group(3), own, module, path)
            if isinstance(value, bool):
                text = choice.group(1) + (choice.group(2) if value else choice.group(4))
        kept.append((indent, text))
        if re.match(r"(?:return|raise)\b", text):
            return kept, True
        forgotten_names(fields_written([(indent, text)], module) | {
            n.split(".")[0] for n in own if "." in n and lent(n.split(".")[0], [(indent, text)], module)}, own)
        made = SET.match(text)
        if made:
            name = made.group(2)
            value = None if made.group(3) else worked_out(text[made.end():], own, module, path)
            fields = {} if made.group(3) else fields_made(name, text[made.end():], own, module, path)
            forgotten_names({name}, own)
            own.update(fields)
            if value is not None and not lent(name, lines, module):
                own[name] = value
    return kept, False


#: one parameter of a function's head: its name
PARAMETER = re.compile(r"(?:mut |var |imm |ref |owned )?(\w+)\s*:")


def rule_read(module, function, block, path=None, bound=None):
    """(the reasons, what was read, the functions read as "module:name") of `kit_reading`, from the definition `block` on. With `path`
    (audit w1430), of ONE function among those the definition rules: a dispatch by the function's name or its rule's number is followed
    (`decided`), `bound` the definition's own parameters that are known, and what it calls is given what the call says."""
    reasons, read, seen, reached = [], set(), set(), []
    methods = program_methods()

    def walk(module, name, block, bound):
        if (module, name, tuple(sorted(bound.items()))) in seen:
            return
        seen.add((module, name, tuple(sorted(bound.items()))))
        reached.append("%s:%s" % (module, name))
        head = head_of(block)
        body = block[len(head):]
        if path is not None:
            left = dict(bound)
            lines = decided(logical_lines(body), left, module, path)[0]
            body = "\n".join(" " * indent + text for indent, text in lines)
            # (what a name holds at every call of the text that is left: one never set there, or a local set there once and known then)
            times = [made.group(2) for made in (SET.match(text) for _, text in lines) if made]
            # (a field: nothing that is left sets it after the struct was made; a table's row: one asking for it is left)
            written = fields_written(lines, module)
            rows = [asked.group(2) for _, text in lines for asked in ROW.finditer(text)]
            bound = {n: value for n, value in left.items() if (
                n not in written and times.count(n.split(".")[0]) <= 1 if "." in n else
                times.count(n) == (0 if n in bound else 1) and rows.count(n) <= 1)}
            block = head + "\n" + body
        else:
            bound = {n: value for n, value in bound.items() if n not in names_set(logical_lines(body))}
        where = "%s.%s" % (module, name)
        kinds = {n: kind for n, kind in TYPED.findall(head)}
        programs = {n for n, kind in kinds.items() if kind == "RuleProgram"}
        programs |= {n + part for n, kind in kinds.items() for part in HELD_PROGRAMS.get(kind, ())}
        programs |= {alias for alias, owner, part in ALIASED.findall(body) if "." + part in HELD_PROGRAMS.get(kinds.get(owner), ())}
        # (what the guard's program runs, when the node is recorded, no derivative goes through)
        guards = {n + ".guard" for n, kind in kinds.items() if kind == "RuleBuild"}
        guards |= {alias for alias, owner, part in ALIASED.findall(body) if part == "guard" and kinds.get(owner) == "RuleBuild"}
        other = sorted((words_in(block) & set(OTHER_WAYS)) - set(kinds.values()))
        if other:
            reasons.append("%s writes a program by %s, not by the kit's methods alone: not read" % (where, ", ".join(other)))
        for name_of, kind in kinds.items():
            for part in ("others", "calls", "held") if kind == "RuleStatement" else ():
                if re.search(r"\b%s\.%s\b" % (re.escape(name_of), part), body):
                    reasons.append("%s reads %s (.%s)" % (where, "another output of its node" if part == "others" else
                                                          "the statement's own record", part))

        def told(text, arguments):
            """What the call of the definition `text` with `arguments` is known to give it: the values, and the fields of a struct."""
            given = {}
            for parameter, argument in zip(parameters_of(text), arguments):
                named = PARAMETER.match(parameter) or re.match(r"(?:mut )?(self)$", parameter)
                if re.match(r"\w+ ?= ?[^=]", argument) or not named or (parameter.startswith("mut ") and named.group(1) != "self"):
                    continue
                name = named.group(1)
                value = worked_out(argument, bound, module, path)
                if value is None and parameter.endswith(": String"):
                    value = texts_given(argument, body, bound, module, path)
                if value is not None and (path is not None or isinstance(value, (str, tuple))):
                    given[name] = value
                if path is not None:
                    given.update((name + n[len(argument):], held) for n, held in bound.items() if n.startswith(argument + "."))
            return given

        def handed(at):  # (what a call is given that writes the rule's programs: the call's first argument begins at `at`)
            return [a for a in arguments_from(body, at) if a.rstrip("^") in programs or a.rstrip("^") in kinds]
        for m in USED.finditer(body):
            receiver, method = m.group(1), m.group(2)
            base = receiver.split(".")[0]
            kind = kinds.get(base)
            rest = body[m.end():]
            if receiver in guards:
                continue
            if receiver in programs:
                read.add(method)
                # (`output` of a statement's own program: a call written by `s.p.call` has no adjoint inside a statement
                # (`_pull_node` refuses the rule), so what it answers is held, and it is judged as a kit's rule's is)
                if method in RAW_METHODS:
                    code = re.match(r"\s*(\w+)\s*,", rest)  # (audit w1430: a choice of two codes was read as its first)
                    why = _code_reason(module, code.group(1)) if code else "a node whose code is not a name"
                    if why:
                        reasons.append("%s: %s" % (where, why))
                elif method == "call":
                    texts = texts_given(arguments_from(body, m.end())[0], body, bound, module, path)
                    if not texts:  # (audit w1430: a choice of two names was read as its first)
                        reasons.append("%s calls a function whose name is not in the text" % where)
                    for called in texts or ():
                        read.add("call " + called)
                        if called not in ruled():
                            reasons.append("%s calls %s, which has no rule" % (where, called))
                elif method not in methods:
                    reasons.append("%s: %s is no method of RuleProgram this reader knows" % (where, method))
                elif methods[method]:
                    reasons.append("%s: %s: %s" % (where, method, methods[method]))
            elif kind == "RuleBuild" and receiver == base:
                read.add(method)
                if method in BUILD_KEEPS:
                    reasons.append("%s keeps a value that is no input and not the answer (%s)" % (where, method))
                elif method not in BUILD_PLAIN:
                    reasons.append("%s: %s is no method of RuleBuild this reader knows" % (where, method))
            elif kind == "RuleStatement" and receiver == base:
                texts = None if method in STATE_PLAIN else texts_given(
                    (arguments_from(body, m.end()) or [""])[0], body, bound, module, path)
                read.update("%s %s" % (method, text) for text in texts[:4]) if texts else read.add(method)
                why = statement_reason(method, texts)
                if why:
                    reasons.append("%s: %s" % (where, why))
            elif kind is None and handed(m.end()):
                known = methods_named(module, method)  # (a method of a struct of the rules: every one of that name, whichever it is)
                for source, full, text in known:
                    walk(source, full, text, told(text, [receiver] + arguments_from(body, m.end())) if path is not None else {})
                if not known:
                    reasons.append("%s hands the rule's program to %s.%s, which this reader does not find" % (where, receiver, method))
        for m in FREE.finditer(body):
            callee = m.group(1)
            source = (module, callee) if callee in defs_of(module) else imports_of(module).get(callee)
            if source and source[1] in STATE_GUARDS:
                continue
            if source and source[1] in STATE_FRAMES:
                reasons.append("%s opens or differentiates a statement of its own (%s): not read" % (where, source[1]))
            elif source and source[1] in defs_of(source[0]) and PASSED.search(head_of(defs_of(source[0])[source[1]])):
                arguments = arguments_from(body, m.end())
                if source == EXPRESSIONS and len(arguments) == 5:  # (the program, the text, its names, their values, by which)
                    texts = texts_given(arguments[1], body, bound, module, path)
                    read.update("expression " + text for text in (texts or ())[:4])
                    for text in texts or (None,):
                        why = "an expression whose text is not in the text" if text is None else formula_reason(
                            text, arguments[4] != "List[String]()")
                        if why:
                            reasons.append("%s: %s" % (where, why))
                    continue
                text = defs_of(source[0])[source[1]]
                walk(source[0], source[1], text, told(text, arguments))
            elif handed(m.end()):
                made = [one for one in methods_named(module, "__init__") if one[1].split(".")[0] == (source[1] if source else callee)]
                for where_, full, text in made:  # (a struct of the rules, made with the program)
                    walk(where_, full, text, {})
                if not made:
                    reasons.append("%s hands the rule's program to %s, which this reader does not find" % (where, callee))
    walk(module, function, block, dict(bound or {}))
    return tuple(dict.fromkeys(reasons)), tuple(sorted(read)), tuple(dict.fromkeys(reached))


@functools.lru_cache(maxsize=None)
def path_reading(path):
    """`rule_read` of the rule of the public function `path`, FROM ITS FAMILY'S OWN DISPATCH (audit w1430): the family that finds the
    name, the number it gives it, and its `state` (a rule that is its function's own formula) or its `written`, followed for this one
    function. So a family that rules a hundred functions in one body is read for each of them alone. ((why not,), (), ()) where no family
    of functions answers."""
    for module in dict.fromkeys(all_rows().values()):
        if is_of_classes(module) or path not in claims(module):
            continue
        for family in families(module):
            rule = run(module, needed(module, "find", family), path)
            if rule < 0:
                continue
            stated = asked(module, "stated", family)
            method = "state" if stated and run(module, stated, rule) else "written"
            text = struct_text(*family)
            found = re.search(r"^    def %s\(" % method, text, re.M)
            if not found:
                return ("the family %s of %s has no `%s`" % (family[1], family[0], method),), (), ()
            return rule_read(family[0], "%s.%s" % (family[1], method), textwrap.dedent(block_from(text, found.start(), 4)), path,
                             {"rule": rule})
    return ("no family of functions answers for it",), (), ()


@functools.lru_cache(maxsize=None)
def twice_rows():
    """{a path: ((its arguments), the module, the function)} of TWICE_ROWS; a line that is no row is `Unread`."""
    path = ROOT / TWICE_ROWS
    held = {}
    for number, line in enumerate(path.read_text().split("\n") if path.is_file() else [], 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        module, _, function = columns[2].partition(":") if len(columns) == 4 else ("", "", "")
        if not (len(columns) == 4 and columns[0] and columns[1] and module and function and columns[3].strip()) or columns[0] in held:
            raise Unread("%s:%d: a row is a path, its arguments, module:function and what was read, a tab between, a path once" % (
                TWICE_ROWS, number))
        held[columns[0]] = (tuple(a for a in columns[1].split(",") if a), module, function)
    return held


@functools.lru_cache(maxsize=None)
def twice_read(path):
    """((the arguments of function `path` in which its derivative rule can itself be differentiated), how that was read (BY_*), why no
    more). Every operation of the rule's backward is one the recorded backward knows, every function it calls has a rule, and it
    keeps nothing but its inputs and its answer:
      BY_TABLE     a row of the special functions' table: each argument's formula by `formula_reason`
      BY_LAW       a function of a distribution: the law's row (`law_twice`)
      BY_PROGRAM   a rule written as a program: the function a row of TWICE_ROWS names, where `kit_reading` proves it, or `path_reading`
                   proves it for this path alone
    A rule that none of these reads is written as a program nobody has linked: (), never a guess."""
    prefix = FORMULAS[2]
    rows = special_rows() if path.startswith(prefix) else {}
    if path[len(prefix):] in rows:
        _, arguments, *formulas = rows[path[len(prefix):]].split("|")
        judged =[(name, "no derivative in it" if formula == "-" else formula_reason(formula, False))
                  for name, formula in zip(arguments.split(","), formulas)]
        return (tuple(name for name, why in judged if not why), BY_TABLE,
                "; ".join("%s: %s" % one for one in judged if one[1]))
    law = (law_twice(path) or law_statement_twice(path)) if path.startswith("stats.") else None
    if law is not None:
        return law[0], BY_LAW, law[1]
    # (audit w1430: the quantiles and the summaries of every law, one rule of a third of the functions this asks about)
    if path.startswith("stats.") and constant(*WIDE_FIRST) <= ruled().get(path, -1) <= constant(*WIDE_LAST):
        return (), BY_LAW, "its backward is written in float64 (the wide operation, 314), which has no recorded backward"
    row = twice_rows().get(path)
    if row is None:
        return (), BY_NOTHING, "its rule is written as a program that no row of %s names" % TWICE_ROWS
    if path not in ruled():
        return (), BY_PROGRAM, "a row of %s names it, and it has no rule" % TWICE_ROWS
    function = row[2].removesuffix(WITH_OUTPUTS)

    def left(reasons):
        return tuple(why for why in reasons if function == row[2] or not why.endswith(LIFTED))
    READING.append(path)
    try:
        reasons = left(kit_reading(row[1], function)[0])
        if reasons:
            # (audit w1430: a function that rules several paths, some of them beyond a proof: read for this path alone, from its
            # family's own dispatch, which has to reach the function the row names)
            alone, _, reached = path_reading(path)
            reasons = left(alone) if "%s:%s" % (row[1], function) in reached else reasons
    finally:
        READING.pop()
    return (() if reasons else row[0]), BY_PROGRAM, "; ".join(reasons)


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
