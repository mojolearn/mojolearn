#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""Which branch of a classical door an operation NAME enters, read from the product's own table and tests.

WHY (lane selector-shared-1, 2026-11-28). `classical_c` (bindings/classical_native_pack.mojo) forwards a call to the
tree, composition, kernel, cluster, metrics, linalg or parallel host by integer tests on the operation's leaf code
and door word (`classical_coded_door`, the table's `doors` column, `operation >= CLASSICAL_TREES_FIRST`,
`classical_family_door_call`), and each family door switches on the packed route word (`owner == FR_KMEANS`).
tools/lane_select.py narrows a dispatcher only on comparisons of an operation STRING (`operation == "ridge_fit"`), so
it kept every one of those branches for every lane: a lane that called `classical_native_call` at all was charged
with every host behind it and with every family owner.

WHAT THIS DOES. `view(path, plain, read, files)` returns the door file's text with each such branch condition written
as a condition on the operation name, in the grammar the selector already narrows
(`selector_door_operation == "x"`, `.startswith("p")`, `and`, `or`, `not`), and with a statement that only some
operations reach written as a one-line `if`. The selector then prunes it like any other dispatcher branch.

HOW THE RANGES STAY IN STEP WITH THE MOJO CONSTANTS. No number, name or prefix is copied here. The model is the
product's own source, executed:
  * every `comptime NAME = value`, the `operation_names_*` fill functions, `family_route` and its helpers,
    `OperationTable.__init__`, `classical_composition_trees_leaf`, `classical_composition_classical_leaf`, the prefix
    tests, `classical_coded_door` and `classical_operation_leaf` are read from their .mojo files, written as Python by
    a handful of token rules (`var`, `mut`, `comptime`, `x[]`, `x^`, `raises`, `struct`) and executed in a namespace
    with no builtins. A `comptime assert` becomes an `assert`, so the product's own contiguity checks run here too;
  * each door definition is then walked statement by statement for every operation name of the table, by name and
    by integer code, and for one representative of every other string the code can tell apart (the prefixes and
    literals it tests, found by running it). A condition is evaluated by Python on the values the product computes;
    one that names anything this model does not hold is unknown, and an unknown condition keeps both sides.

IT REFUSES, NEVER GUESSES. Anything unread leaves the text as it was (every branch kept): a model file that is
missing or does not execute, a table with a repeated name, a definition another file references (it may be called
with values this walk never saw), a condition that calls anything outside the model, a branch whose answer would need
more than ATOM_CAP comparisons. `report()` says what was narrowed and what was refused, and why.

A condition written here is exact or a SUPERSET of the operations that enter the branch (a prefix whose listed
names mostly enter is written as the prefix), never a subset.

Tests: tools/test_lane_select_narrowing.py (the door sections). Nothing here is imported by the wheel.
"""
import __future__

import re

#: the variable the rewritten conditions test; tools/lane_select.py `_dispatch_vars` reads it as a dispatcher variable
DOOR_VAR = "selector_door_operation"

CODES = "bindings/native_operation_codes.mojo"
NAMES_UNPACK = "bindings/native_operation_names_unpack.mojo"
ROUTES = "bindings/classical_door_routes.mojo"
RUN = "bindings/classical_native_run.mojo"
PACK = "bindings/classical_native_pack.mojo"
FAMILY_C = "bindings/classical_family_door.mojo"
FAMILY_DOOR = "bindings/family_native_door.mojo"
TREES_C = "bindings/classical_trees_door.mojo"
COMPOSITION_C = "bindings/classical_composition_door.mojo"
# the family doors by release family (lane family-host-split-1, 2026-11-28; docs/build/HOT_GROUPS.md section 9)
CLUSTER_C = "bindings/classical_cluster_door.mojo"
METRICS_C = "bindings/classical_metrics_door.mojo"
LINALG_C = "bindings/classical_linalg_door.mojo"
PARALLEL_C = "bindings/classical_parallel_door.mojo"

#: door file -> its compiled entry `entry(model, operation, args, context)`: the operation is argument 1 and the
#: context dictionary argument 3 (the four arguments `classical_native_call` receives and forwards unchanged)
ENTRIES = {PACK: "classical_c", FAMILY_C: "classical_family_c", TREES_C: "classical_trees_c",
           COMPOSITION_C: "classical_composition_c", CLUSTER_C: "classical_cluster_c",
           METRICS_C: "classical_metrics_c", LINALG_C: "classical_linalg_c", PARALLEL_C: "classical_parallel_c"}
#: the files whose definitions are walked and rewritten (a definition of one may call a definition of another: the
#: parallel door runs the cluster, metrics, linalg and kernel dispatchers)
DOOR_FILES = (PACK, FAMILY_C, FAMILY_DOOR, TREES_C, COMPOSITION_C, CLUSTER_C, METRICS_C, LINALG_C, PARALLEL_C)
#: definitions of a door file that are part of the model (pure functions of the table), not walked
MODEL_DEFS = {PACK: ("classical_operation_leaf",)}
#: the most comparisons one rewritten condition may hold; a longer one is left as written (kept for every lane)
ATOM_CAP = 300

_BLOCK = ("if", "elif", "else", "try", "except", "finally", "for", "while", "with", "def")
_WORDS = frozenset(("and", "or", "not", "is", "in", "if", "else", "True", "False", "None",
                    "String", "Int", "Bool", "len"))
_IDENT = re.compile(r"[A-Za-z_]\w*")


class _Refuse(Exception):
    """The model or a door cannot be read with certainty: no view."""


class _Unknown(Exception):
    """A value this model does not hold."""


class _Halt(Exception):
    """The product's `raise Error(...)`: the path ends."""


_SEEN = (set(), set())      # (literals a name was compared with, prefixes it was tested for) while walking


class _Name(str):
    """An operation name the walk follows. Only the two tests the doors make on a name are answered (and noted, so
    every string the code can tell apart gets a representative); any other use of the text is unknown."""
    __slots__ = ()

    def startswith(self, prefix, *rest):
        if rest or type(prefix) is not str:
            raise _Unknown()
        _SEEN[1].add(prefix)
        return str.startswith(self, prefix)

    def __eq__(self, other):
        if not isinstance(other, str):
            raise _Unknown()
        _SEEN[0].add(str(other))
        return str.__eq__(self, other)

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = str.__hash__


def _unknown_use(*_args, **_kwargs):
    raise _Unknown()


for _method in ("__lt__", "__le__", "__gt__", "__ge__", "__len__", "__getitem__", "__contains__", "__iter__",
                "__add__", "__mod__", "__mul__", "__rmul__", "endswith", "find", "rfind", "index", "rindex", "split",
                "rsplit", "partition", "rpartition", "removeprefix", "removesuffix", "strip", "lstrip", "rstrip",
                "lower", "upper", "replace", "count", "join", "format", "isidentifier", "isdigit", "encode", "title",
                "capitalize", "casefold", "swapcase", "zfill", "center", "ljust", "rjust", "splitlines", "translate"):
    setattr(_Name, _method, _unknown_use)


class _Poison:
    """A value this walk does not hold: every use of it is unknown."""
    __slots__ = ()


for _method in ("__bool__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__hash__", "__len__",
                "__getitem__", "__contains__", "__iter__", "__call__", "__getattr__", "__index__", "__int__",
                "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__mod__", "__rmod__",
                "__floordiv__", "__rfloordiv__", "__truediv__", "__rtruediv__", "__neg__", "__and__", "__rand__",
                "__or__", "__ror__", "__xor__", "__rxor__", "__lshift__", "__rshift__", "__str__", "__repr__"):
    setattr(_Poison, _method, _unknown_use)
_POISON = _Poison()


class _Request:
    """The argument tuple of a door call: the operation at 1, the context dictionary at 3."""

    def __init__(self, operation):
        self.operation = operation

    def __len__(self):
        return 4

    def __getitem__(self, index):
        if index == 1:
            return self.operation
        if index == 3:
            return _CONTEXT
        raise _Unknown()


class _Context:
    """The connection context: a dict whose contents this model does not hold."""


_CONTEXT = _Context()


class _Types:
    int, str, dict = int, str, dict


class _AdmittedCall:
    """bindings/admitted_call_door.mojo `AdmittedCall`: only `builtins()` (the exact builtin types) is modeled."""

    def builtins(self):
        return _Types


def _py_type(value):
    """bindings/py_balanced.mojo `py_type`: the exact Python type of a door argument."""
    if isinstance(value, _Name):
        return str
    if type(value) is int:
        return int
    if value is _CONTEXT:
        return dict
    raise _Unknown()


def _python_object(*args, **kwargs):
    value = kwargs.get("from_borrowed")
    if not args and isinstance(value, _Request):
        return value
    raise _Unknown()


def _int(value=None, py=None):
    value = py if py is not None else value
    if type(value) is int:
        return value
    raise _Unknown()


def _string(value=None, py=None):
    value = py if py is not None else value
    if isinstance(value, str):
        return value
    raise _Unknown()


def _bool(value=None, py=None):
    value = py if py is not None else value
    if type(value) is bool:
        return value
    raise _Unknown()


#: names of the evaluation namespace that are stand-ins written here, not read from a model source file: a
#: condition that names one is never rewritten (its text is kept, so the import it stands for is still followed)
_STUBS = ("py_type", "AdmittedCall", "PythonObject")


# ------------------------------------------------------------------ reading Mojo text
def _logical(text, blank_strings=False):
    """[(first line, last line, indent, code)] of a Mojo text: one entry per statement, its continuation lines joined,
    comments dropped (and string contents, with `blank_strings`). None when the text cannot be read with certainty."""
    out, cur, depth, quote = [], None, 0, None
    for idx, line in enumerate(text.split("\n")):
        piece, i, n = [], 0, len(line)
        while i < n:
            c = line[i]
            if quote:
                if c == "\\":
                    if not blank_strings:
                        piece.append(line[i:i + 2])
                    i += 2
                    continue
                if line.startswith(quote, i):
                    piece.append(quote)
                    i += len(quote)
                    quote = None
                    continue
                if not blank_strings:
                    piece.append(c)
                i += 1
                continue
            if c == "#":
                break
            if line.startswith('"""', i) or line.startswith("'''", i):
                quote = line[i:i + 3]
                piece.append(quote)
                i += 3
                continue
            if c in "\"'":
                quote = c
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
                if depth < 0:
                    return None
            piece.append(c)
            i += 1
        if quote in ('"', "'"):
            return None
        code = "".join(piece)
        backslash = quote is None and depth == 0 and code.rstrip().endswith("\\")
        if backslash:
            code = code.rstrip()[:-1]
        if cur is None:
            if not code.strip():
                continue
            lead = code[:len(code) - len(code.lstrip(" \t"))]
            cur = [idx, idx, len(lead.expandtabs()), code.strip()]
        else:
            cur[1] = idx
            cur[3] += " " + code.strip()
        if depth == 0 and quote is None and not backslash:
            out.append(tuple(cur))
            cur = None
    if cur is not None or depth or quote:
        return None
    return out


def _colon(code):
    """(head, tail) of a block statement split at its colon (bracket depth zero, outside strings), or (None, None)."""
    depth, quote, k, n = 0, None, 0, len(code)
    while k < n:
        c = code[k]
        if quote:
            if c == "\\":
                k += 1
            elif code.startswith(quote, k):
                k += len(quote) - 1
                quote = None
        elif code.startswith('"""', k) or code.startswith("'''", k):
            quote = code[k:k + 3]
            k += 2
        elif c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ":" and depth == 0:
            return code[:k], code[k + 1:]
        k += 1
    return None, None


def _split(text):
    """Top-level comma split of an argument or parameter list (strings and brackets respected)."""
    out, depth, quote, cur, k = [], 0, None, [], 0
    while k < len(text):
        c = text[k]
        if quote:
            cur.append(c)
            if c == "\\" and k + 1 < len(text):
                k += 1
                cur.append(text[k])
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
            cur.append(c)
        elif c in "([{":
            depth += 1
            cur.append(c)
        elif c in ")]}":
            depth -= 1
            cur.append(c)
        elif c == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        k += 1
    if "".join(cur).strip():
        out.append("".join(cur))
    return out


def _close(code, start):
    """Index of the bracket closing the one at code[start], or -1 (strings respected)."""
    depth, quote, k = 0, None, start
    while k < len(code):
        c = code[k]
        if quote:
            if c == "\\":
                k += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return k
        k += 1
    return -1


_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'')


def _bare(code):
    """`code` with every one-line string literal emptied (the identifiers left are code)."""
    return _STRING.sub('""', code)


_FREE, _CALLS = {}, {}


def _free_idents(code):
    """The identifiers of an expression that are not attribute names (not written after a dot)."""
    hit = _FREE.get(code)
    if hit is None:
        bare = _bare(code)
        hit = _FREE[code] = frozenset(m.group(0) for m in _IDENT.finditer(bare)
                                      if not bare[:m.start()].rstrip().endswith("."))
    return hit


_CALL = re.compile(r"(?<![\w.])([A-Za-z_][\w.]*)\s*(?:\[[^\]\n]*\])?\s*\(")


_NOT_CALLEES = frozenset(("if", "elif", "else", "not", "and", "or", "in", "is", "return", "raise", "while", "for",
                          "assert", "with", "except"))


def _calls(code):
    """[(callee, [argument text])] for every call written in `code` (nested calls included)."""
    hit = _CALLS.get(code)
    if hit is not None:
        return hit
    out = []
    for m in _CALL.finditer(code):
        if m.group(1) in _NOT_CALLEES:
            continue
        if code[:m.start()].count('"') % 2 or code[:m.start()].count("'") % 2:
            continue                                # inside a string literal
        end = _close(code, m.end() - 1)
        if end < 0:
            continue
        out.append((m.group(1), _split(code[m.end():end])))
    _CALLS[code] = out
    return out


_PY_RULES = ((re.compile(r"(?<=[\w\])])\[\]"), ""),              # pointer dereference: table[].names
             (re.compile(r"(?<=[\w\])])\^"), ""),                 # ownership transfer: names^
             (re.compile(r"\b(?:var|ref)\s+(?=[A-Za-z_])"), ""),
             (re.compile(r"\bcomptime\s+"), ""))
_PY_BLOCK_RULES = ((re.compile(r"\b(?:mut|out|read|owned|imm)\s+(?=[A-Za-z_]\w*\s*[:,)=])"), ""),
                   (re.compile(r"\)\s*raises\b"), ")"),
                   (re.compile(r'\babi\(\s*"[^"]*"\s*\)'), ""),
                   (re.compile(r"^struct\s+([A-Za-z_]\w*)\s*(?:\([^)]*\))?\s*:", re.M), r"class \1:"))


def _py(code, block=False):
    """A Mojo expression (or, with `block`, a top-level definition) written as Python by token rules alone."""
    for pattern, repl in _PY_RULES + (_PY_BLOCK_RULES if block else ()):
        code = pattern.sub(repl, code)
    return code


def _top_blocks(text):
    """[(kind, name, first line, last line)] of the top-level `comptime NAME = ...`, `def` and `struct` statements."""
    lines = _logical(text)
    if lines is None:
        raise _Refuse("unreadable Mojo text")
    out, k = [], 0
    while k < len(lines):
        first, last, indent, code = lines[k]
        k += 1
        if indent != 0:
            raise _Refuse("a statement starts indented at line %d" % (first + 1))
        while k < len(lines) and lines[k][2] > 0:
            last = lines[k][1]
            k += 1
        m = re.match(r"(comptime|def|struct)\s+([A-Za-z_]\w*)", code)
        if m and (m.group(1) != "comptime" or re.match(r"comptime\s+[A-Za-z_]\w*\s*=(?!=)", code)):
            out.append((m.group(1), m.group(2), first, last))
    return out


# ------------------------------------------------------------------ the model: the product's table and tests
class Model:
    """The operation table and the pure route tests, executed from their Mojo sources (`read(path)` gives a file's
    text or None). `ns` is the evaluation namespace, `names` every name a model source file defines, `sources` the
    files the model was read from."""

    def __init__(self, read):
        codes = read(CODES)
        if codes is None:
            raise _Refuse("no %s" % CODES)
        name_files = sorted({"bindings/%s.mojo" % m for m in
                             re.findall(r"^from\s+bindings\.(operation_names_\w+)\s+import\b", codes, re.M)})
        self.sources = name_files + [CODES, ROUTES, RUN, NAMES_UNPACK] + sorted(MODEL_DEFS)
        self.ns = {"__builtins__": {"__build_class__": __build_class__}, "len": len, "range": range,
                   "__name__": "door_routes_model", "Int": _int, "Bool": _bool, "String": _string, "List": list,
                   "Error": _Halt}
        self.names = set()
        for path in name_files + [CODES, ROUTES, RUN]:
            self._load(path, read(path), None)
        for path, wanted in sorted(MODEL_DEFS.items()):
            self._load(path, read(path), set(wanted))
        if read(NAMES_UNPACK) is None:
            raise _Refuse("no %s" % NAMES_UNPACK)
        for needed in ("OperationTable", "family_route", "classical_coded_door", "classical_operation_leaf",
                       "OP_LEAF_NONE"):
            if needed not in self.ns:
                raise _Refuse("the model holds no `%s`" % needed)
        try:
            table = self.ns["OperationTable"]()
        except AssertionError as exc:
            raise _Refuse("a `comptime assert` of the product fails while the operation table fills (%s)" % exc)
        except Exception as exc:  # noqa: BLE001 - any failure of the product's own fill is a refusal
            raise _Refuse("the operation table did not fill: %s: %s" % (type(exc).__name__, exc))
        sizes = {len(table.names), len(table.routes), len(table.leaves), len(table.family_routes)}
        if hasattr(table, "doors"):
            sizes.add(len(table.doors))
        if len(sizes) != 1 or not table.names:
            raise _Refuse("the operation table's columns differ in length")
        self.index = {}
        for code, name in enumerate(table.names):
            if type(name) is not str or name in self.index:
                raise _Refuse("the operation table repeats or mistypes a name (%r)" % (name,))
            self.index[name] = code
        self.table = table
        index = self.index

        class _Lookup:
            pass
        lookup = _Lookup()
        lookup.table = table

        def operation_code(names, name):
            if names is not lookup or not isinstance(name, str):
                raise _Unknown()
            return index.get(str(name), -1)
        # bindings/native_operation_names_unpack.mojo and the table slot: the process-wide table, here this one
        self.ns.update(operation_table=lambda: table, operation_lookup=lambda: lookup, operation_code=operation_code,
                       py_type=_py_type, AdmittedCall=_AdmittedCall, PythonObject=_python_object)
        self.names |= {"operation_table", "operation_lookup", "operation_code"}

    def _load(self, path, text, wanted):
        if text is None:
            raise _Refuse("no %s" % path)
        lines = text.split("\n")
        for kind, name, first, last in _top_blocks(text):
            if wanted is not None and name not in wanted:
                continue
            if wanted is None:
                self.names.add(name)
            source = _py("\n".join(lines[first:last + 1]), block=True)
            scratch = {}
            try:
                exec(compile(source, path, "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True),
                     self.ns, scratch)
            except AssertionError as exc:
                raise _Refuse("%s: a `comptime assert` of %s fails here (%s)" % (path, name, exc))
            except Exception:  # noqa: BLE001 - a definition this model cannot hold is absent, so its users are unknown
                continue
            for key, value in scratch.items():
                if key in self.ns and key != "__builtins__":
                    raise _Refuse("`%s` is defined twice among the model files (%s)" % (key, path))
                self.ns[key] = value


# ------------------------------------------------------------------ a door definition as statements
class _Node:
    __slots__ = ("first", "last", "indent", "code", "kw", "cond", "tail", "body")

    def __init__(self, first, last, indent, code):
        self.first, self.last, self.indent, self.code = first, last, indent, code
        m = _IDENT.match(code)
        self.kw = m.group(0) if m else ""
        self.cond, self.tail, self.body = "", "", []


def _tree(lines, k, indent):
    """([node], next index) for the statements of `lines` from `k` at exactly `indent` columns."""
    nodes = []
    while k < len(lines) and lines[k][2] == indent:
        node = _Node(*lines[k])
        k += 1
        if node.code[:1] in "\"'" and not (k < len(lines) and lines[k][2] > indent):
            continue                        # a docstring: it compiles to nothing
        opens = k < len(lines) and lines[k][2] > indent
        if node.kw in _BLOCK:
            head, tail = _colon(node.code)
            if head is None:
                raise _Refuse("a block statement without its colon at line %d" % (node.first + 1))
            node.cond = head[len(node.kw):].strip()
            if tail.strip():
                if opens:
                    raise _Refuse("an inline block with a body at line %d" % (node.first + 1))
                node.tail = tail.strip()
                # the inline statement shares the head's lines: a key of its own, never rewritten
                node.body = [_Node(node.first + 0.5, node.last, indent + 1, node.tail)]
            elif opens:
                node.body, k = _tree(lines, k, lines[k][2])
        elif opens:
            raise _Refuse("an unread block statement at line %d" % (node.first + 1))
        nodes.append(node)
    if k < len(lines) and lines[k][2] > indent:
        raise _Refuse("an unexpected indent at line %d" % (lines[k][0] + 1))
    return nodes, k


_ASSIGN = re.compile(r"^(?:var\s+|ref\s+)?([A-Za-z_]\w*)\s*(?::\s*[^=]+?)?\s*=(?!=)\s*(.+)$", re.S)
_TARGETS = re.compile(r"^(?:var\s+|ref\s+)?([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*(?::\s*[^=]+?)?\s*"
                      r"(?:=(?!=)|\+=|-=|\*=|/=|//=|%=|\|=|&=|\^=|<<=|>>=)")
_DECLARED = re.compile(r"^(?:var|ref)\s+([A-Za-z_]\w*)")
_FOR = re.compile(r"^\s*([A-Za-z_][\w\s,()]*?)\s+in\b")


def _targets(node):
    """The names one statement binds or rebinds itself (not through a callee)."""
    out = set()
    if node.kw in _BLOCK:
        if node.kw == "for":
            m = _FOR.match(node.cond)
            out |= set(_IDENT.findall(m.group(1))) if m else _free_idents(node.cond)
        elif node.kw in ("with", "except", "def", "while"):
            out |= _free_idents(node.cond)
        return out
    m = _TARGETS.match(node.code)
    if m:
        out |= set(_IDENT.findall(m.group(1)))
    m = _DECLARED.match(node.code)
    if m:
        out.add(m.group(1))
    return out


def _touched(nodes):
    """Every name the statements of `nodes` may rebind: their targets and every bare argument of a call in them (a
    callee may take it `mut`)."""
    out = set()
    for node in nodes:
        out |= _targets(node)
        text = node.cond if node.kw in _BLOCK else node.code
        for _callee, args in _calls(text):
            for arg in args:
                arg = re.sub(r"^\s*[A-Za-z_]\w*\s*=(?!=)", "", arg).strip()
                if _IDENT.fullmatch(arg):
                    out.add(arg)
        out |= _touched(node.body)
    return out


class _Def:
    __slots__ = ("path", "name", "params", "body", "scope", "first", "last", "wild", "fixed")

    def __init__(self, path, name, header, body, first, last):
        self.path, self.name, self.body, self.first, self.last = path, name, body, first, last
        self.wild = None
        #: the parameters taken by immutable borrow (no convention, `read`, `imm`): Mojo lets neither this
        #: definition nor a callee it hands one to rebind them, so a call never makes their value unknown
        self.fixed = set()
        start = header.find("(", len("def ") + len(name))
        between = header[len("def ") + len(name):start] if start >= 0 else "?"
        end = _close(header, start) if start >= 0 else -1
        self.params = None
        if end >= 0 and not between.strip():
            self.params = []
            for part in _split(header[start + 1:end]):
                part = part.strip()
                if part in ("*", "/") or part.startswith("*"):
                    self.params = None
                    break
                m = re.match(r"(?:(mut|out|read|owned|imm|var|ref)\s+)?([A-Za-z_]\w*)\b", part)
                if not m:
                    self.params = None
                    break
                self.params.append((m.group(2), m.group(1) in ("mut", "out", "ref")))
                if m.group(1) in (None, "read", "imm"):
                    self.fixed.add(m.group(2))
        if self.params is None:
            self.wild = "its parameter list is not read"
            self.fixed = set()
        self.scope = {p for p, _ in self.params or ()}

        def collect(nodes):
            for node in nodes:
                self.scope.update(_targets(node))
                self.fixed.difference_update(_targets(node))   # a name the body binds is not a fixed parameter
                collect(node.body)
        collect(body)


WILD = "\0wild"         # the candidate of a walk with unknown arguments (a definition something else references)


class _Walk:
    """The door definitions walked for every candidate operation: which candidates reach each statement and which
    enter each `if`/`elif` body (a condition that cannot be evaluated enters)."""

    def __init__(self, model, defs):
        self.model, self.defs = model, defs
        self.reach, self.enter, self.tainted, self.memo, self.compiled = {}, {}, set(), set(), {}

    # -- values
    def value(self, expr, env, scope):
        missing = (_free_idents(expr) & scope) - env.keys()
        if missing:
            # A local this walk does not hold must not read a model name instead: it is bound to a value whose
            # every use is unknown, so `known_false and unknown` is still False, as the product short-circuits.
            # An identity test cannot be made unknown that way, so such an expression is unknown whole.
            if re.search(r"\bis\b", _bare(expr)):
                raise _Unknown()
            env = dict(env)
            env.update((name, _POISON) for name in missing)
        src = _py(expr).strip()
        code = self.compiled.get(src)
        if code is None:
            try:
                code = compile(src, "<door>", "eval", dont_inherit=True)
            except (SyntaxError, ValueError):
                code = False
            self.compiled[src] = code
        if code is False:
            raise _Unknown()
        try:
            got = eval(code, self.model.ns, env)  # noqa: S307 - product source in a namespace with no builtins
        except _Halt:
            raise
        except AssertionError as exc:
            # the product's own check of its leaf numbering (a `comptime assert` in a route test) does not hold
            # for the numbers read: nothing here may be trusted
            raise _Refuse("a `comptime assert` of the product fails on the constants read (%s)" % exc)
        except Exception:  # noqa: BLE001 - anything this model does not hold is unknown
            raise _Unknown()
        if got is _POISON:
            raise _Unknown()
        return got

    def truth(self, expr, env, scope):
        """True, False or None (unknown); _Halt when the product raises while testing."""
        try:
            got = self.value(expr, env, scope)
        except _Unknown:
            return None
        return got if type(got) is bool else None

    # -- calls into walked definitions, and what a call may rebind
    def calls(self, text, env, scope, cand):
        kills = set()
        for callee, args in _calls(text):
            target = self.defs.get(callee)
            modeled = callee in self.model.ns
            bound = {}
            positional = 0
            for arg in args:
                km = re.match(r"\s*([A-Za-z_]\w*)\s*=(?!=)(.*)$", arg, re.S)
                expr = (km.group(2) if km else arg).strip()
                param, mutable = None, True
                if target is not None and target.params is not None:
                    if km:
                        hit = [p for p in target.params if p[0] == km.group(1)]
                        param, mutable = hit[0] if hit else (None, True)
                    elif positional < len(target.params):
                        param, mutable = target.params[positional]
                if not km:
                    positional += 1
                if _IDENT.fullmatch(expr) and not modeled and (target is None or mutable):
                    kills.add(expr)
                if param is not None:
                    try:
                        bound[param] = self.value(expr, env, scope)
                    except (_Unknown, _Halt):
                        pass
            if "." in callee and not modeled:
                root = callee.split(".", 1)[0]
                if not isinstance(env.get(root), (str, int, bool)):
                    kills.add(root)
            if target is not None and not modeled:
                self.call(target, bound if target.params is not None else {}, cand)
        return kills

    def call(self, target, env, cand):
        key = (target.name, cand, tuple(sorted(
            (k, ("s", str(v)) if isinstance(v, str) else v if isinstance(v, (int, bool, type(None))) else id(v))
            for k, v in env.items())))
        if key in self.memo:
            return
        self.memo.add(key)
        self.block(target, target.body, dict(env), cand)

    # -- statements
    def block(self, d, nodes, env, cand):
        """Walk `nodes` with the known values `env`; True when every path through them leaves the definition."""
        k = 0
        while k < len(nodes):
            node = nodes[k]
            k += 1
            key = (d.path, node.first)
            self.reach.setdefault(key, set()).add(cand)
            if cand is WILD:
                self.tainted.add(key)
            if node.kw == "if":
                chain = [node]
                while k < len(nodes) and nodes[k].kw in ("elif", "else"):
                    chain.append(nodes[k])
                    k += 1
                touched, maybe = set(), False
                for arm in chain:
                    arm_key = (d.path, arm.first)
                    if arm is not node:
                        self.reach.setdefault(arm_key, set()).add(cand)
                        if cand is WILD:
                            self.tainted.add(arm_key)
                    if arm.kw == "else":
                        value = True
                    else:
                        try:
                            value = self.truth(arm.cond, env, d.scope)
                        except _Halt:
                            if not maybe:
                                for name in touched:
                                    env.pop(name, None)
                                return True
                            break
                        for name in self.calls(arm.cond, env, d.scope, cand) - d.fixed:
                            env.pop(name, None)
                        if value is not False:
                            self.enter.setdefault(arm_key, set()).add(cand)
                    if value is False:
                        continue
                    if value is True and not maybe:
                        if self.block(d, arm.body, env, cand):
                            return True
                        break
                    self.block(d, arm.body, dict(env), cand)
                    touched |= _touched(arm.body) - d.fixed
                    if value is True:
                        break
                    maybe = True
                for name in touched:
                    env.pop(name, None)
                continue
            if node.kw == "try":
                arms = []
                while k < len(nodes) and nodes[k].kw in ("except", "finally", "else"):
                    arms.append(nodes[k])
                    k += 1
                touched = (_touched(node.body) | _touched(arms)) - d.fixed
                leaves = self.block(d, node.body, env, cand)
                handled, caught = True, False
                for arm in arms:
                    self.reach.setdefault((d.path, arm.first), set()).add(cand)
                    if cand is WILD:
                        self.tainted.add((d.path, arm.first))
                    out = self.block(d, arm.body, {n: v for n, v in env.items() if n not in touched}, cand)
                    if arm.kw == "except":
                        caught, handled = True, handled and out
                for name in touched:
                    env.pop(name, None)
                if leaves and (handled or not caught):
                    return True
                continue
            if node.kw in _BLOCK:
                # a loop, `with`, a nested `def`, or an arm without its head: the body may run, with nothing known
                for name in _touched([node]) - d.fixed:
                    env.pop(name, None)
                if node.kw != "def":
                    self.calls(node.cond, {}, d.scope, cand)
                self.block(d, node.body, {}, cand)
                continue
            if node.kw == "return":
                self.calls(node.code, env, d.scope, cand)
                return True
            if node.kw == "raise":
                self.calls(node.code, env, d.scope, cand)
                return True
            if node.kw in ("pass", "comptime", "assert"):
                continue
            kills = self.calls(node.code, env, d.scope, cand) - d.fixed
            m = _ASSIGN.match(node.code)
            if m:
                try:
                    env[m.group(1)] = self.value(m.group(2), env, d.scope)
                except _Halt:
                    return True
                except _Unknown:
                    env.pop(m.group(1), None)
            else:
                for name in _targets(node):
                    env.pop(name, None)
            for name in kills:
                if not (m and name == m.group(1)):
                    env.pop(name, None)
        return False


# ------------------------------------------------------------------ a set of candidates as a condition on the name
def _balanced(op, parts):
    if len(parts) == 1:
        return parts[0]
    mid = len(parts) // 2
    return "(%s %s %s)" % (_balanced(op, parts[:mid]), op, _balanced(op, parts[mid:]))


def condition(entered, exact, prefixes, cap=ATOM_CAP):
    """The condition on DOOR_VAR that holds for every string of `entered` and, as far as `cap` allows, for no other:
    `entered` holds exact names (of `exact`) and, for a class of other strings, its representative (`prefix + "\\0"`;
    `"\\0"` alone: a string with none of `prefixes`). None when the condition would be constant (always or never
    true), too long, or a literal cannot be written. A prefix most of whose own names enter is written as the
    prefix, and a condition over `cap` loses the names it leaves out: a superset in both cases, never a subset."""
    prefixes = sorted(p for p in prefixes if p)
    if any(c in lit for lit in list(exact) + prefixes for c in '"\\\n\0'):
        return None

    def parent(text, strict):
        best = ""
        for p in prefixes:
            if text.startswith(p) and len(p) > len(best) and (not strict or p != text):
                best = p
        return best
    own = {p: [] for p in prefixes + [""]}
    for name in sorted(exact):
        own[parent(name, False)].append(name)
    children = {p: [] for p in prefixes + [""]}
    for p in prefixes:
        children[parent(p, True)].append(p)
    cls = {p: (p + "\0") in entered for p in prefixes + [""]}
    for p in prefixes:
        pos = sum(1 for name in own[p] if name in entered)
        if not cls[p] and pos > len(own[p]) - pos:
            cls[p] = True               # superset: the unnamed strings of this prefix are taken with its names
    whole = {}

    def all_true(p):
        if p not in whole:
            whole[p] = cls[p] and all(all_true(c) for c in children[p])
        return whole[p]

    def lit(text):
        return '"%s"' % text
    terms = []

    def emit(p):
        if cls[p]:
            region, excluded, stack = [p], [], list(children[p])
            while stack:
                c = stack.pop()
                if all_true(c):
                    region.append(c)
                    stack.extend(children[c])
                else:
                    excluded.append(c)
            atoms = ["%s.startswith(%s)" % (DOOR_VAR, lit(p))] if p else []
            atoms += ["not %s.startswith(%s)" % (DOOR_VAR, lit(c)) for c in sorted(excluded)]
            names_out = ["%s != %s" % (DOOR_VAR, lit(name)) for q in sorted(region) for name in own[q]
                         if name not in entered]
            terms.append((atoms, names_out))
            for c in sorted(excluded):
                emit(c)
        else:
            terms.extend([(["%s == %s" % (DOOR_VAR, lit(name))], []) for name in own[p] if name in entered])
            for c in sorted(children[p]):
                emit(c)
    emit("")
    # TOO LONG: the names a term leaves out (`!=`) are dropped, longest list first. The term then also holds for
    # those names: a superset, never a subset.
    while sum(len(a) + len(n) for a, n in terms) > cap and any(n for _a, n in terms):
        longest = max(range(len(terms)), key=lambda k: len(terms[k][1]))
        terms[longest] = (terms[longest][0], [])
    joined = [atoms + names_out for atoms, names_out in terms]
    if not joined or any(not atoms for atoms in joined) or sum(len(atoms) for atoms in joined) > cap:
        return None                         # never true, always true (a term with no test), or still too long
    return _balanced("or", [_balanced("and", atoms) for atoms in joined])


# ------------------------------------------------------------------ the state: model, walk, rewrites
class _State:
    def __init__(self, read, files):
        self.refusal, self.rewrites, self.notes, self.model = None, {}, [], None
        self.counts = dict(heads=0, guards=0, left=0)
        try:
            self._build(read, files)
        except _Refuse as exc:
            self.refusal = str(exc)
            self.rewrites = {}
        except Exception as exc:  # noqa: BLE001 - never raise into the selector: an unread door is kept whole
            self.refusal = "%s: %s" % (type(exc).__name__, exc)
            self.rewrites = {}

    def _build(self, read, files):
        model = self.model = Model(read)
        defs, raw_lines, spans = {}, {}, {}
        skip = {name for names in MODEL_DEFS.values() for name in names}
        for path in DOOR_FILES:
            text = read(path)
            if text is None:
                raise _Refuse("no %s" % path)
            lines = _logical(text)
            if lines is None:
                raise _Refuse("%s is not read with certainty" % path)
            raw_lines[path] = len(text.split("\n"))
            spans[path] = []
            k = 0
            while k < len(lines):
                first, last, indent, code = lines[k]
                start = k
                k += 1
                while k < len(lines) and lines[k][2] > 0:
                    k += 1
                m = re.match(r"def\s+([A-Za-z_]\w*)", code)
                if indent != 0 or not m:
                    continue
                name = m.group(1)
                spans[path].append((name, first, lines[k - 1][1]))
                if name in skip:
                    continue
                head, tail = _colon(code)
                if head is None or tail.strip() or start + 1 >= k:
                    raise _Refuse("%s: `%s` is not a definition with a body" % (path, name))
                body, _ = _tree(lines[start + 1:k], 0, lines[start + 1][2])
                d = _Def(path, name, head, body, first, lines[k - 1][1])
                if name in defs:
                    defs[name].wild = d.wild = "two door files define `%s`" % name
                else:
                    defs[name] = d
        for path, entry in ENTRIES.items():
            if entry not in defs or defs[entry].path != path or defs[entry].wild:
                raise _Refuse("%s: the entry `%s` is not read" % (path, entry))
        self._references(defs, spans, read, files)
        walk = _Walk(model, defs)
        _SEEN[0].clear()
        _SEEN[1].clear()
        done, pending = set(), set(model.index) | {"\0"}
        while pending:
            for cand in sorted(pending):
                operations = [_Name(cand)] + ([model.index[cand]] if cand in model.index else [])
                for operation in operations:
                    for path in DOOR_FILES:
                        if path in ENTRIES:
                            walk.call(defs[ENTRIES[path]], {"args_ptr": _Request(operation)}, cand)
            done |= pending
            found = {lit for lit in _SEEN[0] if "\0" not in lit} | {p + "\0" for p in _SEEN[1] if "\0" not in p}
            pending = found - done
        for d in defs.values():
            if d.wild and d.name not in ENTRIES.values():
                walk.block(d, d.body, {}, WILD)
                self.notes.append("%s `%s` is kept whole: %s" % (d.path, d.name, d.wild))
        exact = {c for c in done if "\0" not in c}
        prefixes = {c[:-1] for c in done if c.endswith("\0") and len(c) > 1}
        allowed = model.names | _WORDS
        for d in defs.values():
            self._rewrite(d, d.body, walk, exact, prefixes, allowed)
        self.raw_lines = raw_lines
        self.candidates = len(done)

    def _references(self, defs, spans, read, files):
        """Mark `wild` every walked definition (not an entry) that anything but a call inside a walked definition
        references: it may then run with values the walk never saw."""
        entries = set(ENTRIES.values())
        names = sorted(n for n, d in defs.items() if n not in entries and not d.wild)
        if not names:
            return
        word = re.compile(r"\b(%s)\b" % "|".join(re.escape(n) for n in names))
        for path in sorted(set(files()) | set(DOOR_FILES)):
            text = read(path)
            if text is None or not any(n in text for n in names):
                continue
            lines = _logical(text, blank_strings=True)
            if lines is None:
                for n in names:
                    if n in text and not defs[n].wild:
                        defs[n].wild = "%s names it and is not read with certainty" % path
                continue
            inside = spans.get(path, ())
            for first, _last, indent, code in lines:
                if indent == 0 and re.match(r"(?:from|import)\b", code):
                    continue
                for m in word.finditer(code):
                    name = m.group(1)
                    if defs[name].wild:
                        continue
                    if indent == 0 and re.match(r"def\s+%s\b" % re.escape(name), code) and defs[name].path == path:
                        continue
                    walked = any(a < first <= b and n in defs and defs[n].path == path and not defs[n].wild
                                 for n, a, b in inside)
                    called = re.match(r"\s*\(", code[m.end():]) and not code[:m.start()].rstrip().endswith(".")
                    if not (walked and called):
                        defs[name].wild = "%s line %d references it outside a call in a walked definition" % (
                            path, first + 1)

    def _rewrite(self, d, nodes, walk, exact, prefixes, allowed):
        if not nodes:
            return
        entry = walk.reach.get((d.path, nodes[0].first), set())
        for node in nodes:
            key = (d.path, node.first)
            if not isinstance(node.first, int):
                continue
            if node.kw in ("if", "elif") and not node.tail:
                cond = None
                if key not in walk.tainted and _free_idents(node.cond) <= (allowed | d.scope) \
                        and not (_free_idents(node.cond) & set(_STUBS)):
                    cond = condition(walk.enter.get(key, set()), exact, prefixes)
                if cond is None:
                    self.counts["left"] += 1
                else:
                    self.counts["heads"] += 1
                    self.rewrites.setdefault(d.path, {})[node.first] = (node.last, node.kw, cond, False)
            elif node.kw not in _BLOCK and node.kw not in ("raise", "pass", "comptime", "assert", "var", "ref") \
                    and (node.kw == "return" or not _TARGETS.match(node.code)):
                reached = walk.reach.get(key, set())
                names_code = '"' in node.code or "'" in node.code or any(
                    "." not in callee and callee not in self.model.ns for callee, _args in _calls(node.code))
                if names_code and key not in walk.tainted and reached and reached < entry:
                    cond = condition(reached, exact, prefixes)
                    if cond is not None:
                        self.counts["guards"] += 1
                        self.rewrites.setdefault(d.path, {})[node.first] = (node.last, "if", cond, True)
            self._rewrite(d, node.body, walk, exact, prefixes, allowed)

    def view(self, path, plain):
        edits = self.rewrites.get(path)
        if not edits:
            return plain
        lines = plain.split("\n")
        if len(lines) != self.raw_lines.get(path):
            return plain                    # not the text the walk read, line for line: kept as written
        codes = None
        for first, (last, kw, cond, guard) in sorted(edits.items()):
            lead = lines[first][:len(lines[first]) - len(lines[first].lstrip(" \t"))]
            if guard:
                if codes is None:
                    logical = _logical(plain)
                    if logical is None:
                        return plain
                    codes = {a: (b, code) for a, b, _indent, code in logical}
                if first not in codes or codes[first][0] != last:
                    return plain
                lines[first] = "%sif %s: %s" % (lead, cond, codes[first][1])
            else:
                lines[first] = "%s%s %s:" % (lead, kw, cond)
            for k in range(first + 1, last + 1):
                lines[k] = ""
        return "\n".join(lines)


_STATE = []


def reset():
    """Forget the model and the walk (the selector's `reset_caches`)."""
    del _STATE[:]
    del _GLUE[:]


def _state(read, files):
    if not _STATE:
        _STATE.append(_State(read, files))
    return _STATE[0]


def view(path, plain, read, files):
    """The text `plain` of the door file `path` (its by-name form, tools/boundary_keys_plain.py) with the branches
    this module can decide written as conditions on DOOR_VAR; `plain` itself for any other path and whenever
    anything is unread. `read(path)` gives a tracked file's raw text (None when absent) and `files()` the Mojo
    files some binding compiles, which are searched for references to the walked definitions."""
    if path not in DOOR_FILES or plain is None:
        return plain
    state = _state(read, files)
    if state.refusal:
        return plain
    try:
        return state.view(path, plain)
    except Exception:  # noqa: BLE001 - never raise into the selector
        return plain


def sources(read, files):
    """The files the door conditions were computed from (a lane that reads a door file depends on each of them
    whole), or () when the model was refused (no condition was rewritten)."""
    state = _state(read, files)
    return () if state.refusal or state.model is None else tuple(state.model.sources)


_GLUE = []


def glue_doors(read, family):
    """The door numbers (`OP_DOOR_*`) of glue family `family`, read from the product's own table
    (bindings/native_operation_codes.mojo `classical_glue_doors`, lane family-door-1, 2026-11-28; executed like the
    rest of the model), or None when the table is not read or does not hold the family: the caller then charges
    every door. Only the model is built (no door walk)."""
    if not _GLUE:
        try:
            _GLUE.append(Model(read))
        except Exception:  # noqa: BLE001 - an unread table answers None (every door)
            _GLUE.append(None)
    model = _GLUE[0]
    if model is None or not isinstance(family, str):
        return None
    try:
        mask = model.ns["classical_glue_doors"](family)
        count = model.ns["OP_DOOR_COUNT"]
    except Exception:  # noqa: BLE001
        return None
    if type(mask) is not int or mask < 0 or type(count) is not int:
        return None
    return frozenset(door for door in range(count) if (mask >> door) & 1)


def report(read, files):
    """The lines a command prints about the door view: what was narrowed, what was kept, and why."""
    state = _state(read, files)
    if state.refusal:
        return ["DOOR-ROUTES REFUSED (every door branch kept for every lane): %s" % state.refusal]
    out = ["DOOR-ROUTES ok: %d operation name(s), %d candidate string(s); %d branch condition(s) and %d statement(s) "
           "written by operation name, %d branch condition(s) left as written" % (
               len(state.model.index), state.candidates, state.counts["heads"], state.counts["guards"],
               state.counts["left"])]
    return out + ["DOOR-ROUTES note: " + note for note in sorted(state.notes)]
