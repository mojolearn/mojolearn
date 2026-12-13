#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE VERIFY AND FUNCTION GENERATORS' STATEMENTS, FED TO THE STATEMENT PACKER (lane w55-fn-verify-tables, 2026-12-13).

tools/ops/packed_rows.py `StatementPacker` reads one table entry's Mojo statements and writes its packed record. It
reads a NARROW statement form (an integer is digits or one named word, a float a literal, a text `String("...")` with
JSON escapes, a list one `.append(` per element). tools/ops/gen_verify_table.py and tools/ops/gen_function_schema.py
write a wider one, because their statements were compiled as they stood:

    lane.fit_dst_shape = _shape([Int64(2), Int64(3)])           a list assigned whole, typed elements
    lane.expect_atol = Float64(_bits64(UInt64(9218868437227405312)))
    _ki(lane.keys, lane.values, String("n_clusters"), 3)        a pair helper: two appends
    lane.values.append(_integers_value(_i64([Int64(1)])))       a value built by a helper function
    a0.cast_from = FUNCTION_DTYPE_F32 | FUNCTION_DTYPE_F64      named words or-ed
    a0.finite_text = String(_T15)                               a pooled text by its name
    _kt(lane.keys, lane.values, String("eta"), String("CL\\x1fV1"))  a Mojo escape JSON does not have

`Statements.feed(line)` turns one such line into the packer's form and feeds it; nothing here writes a cell or
chooses a field number (packed_rows.py does both). The generators' statement lists stay what they were (their coverage
reading and their tests read those lines); they are no longer compiled.

EXPRESSIONS are read with Python's own parser (`Expressions.value`): the generators' expression subset is valid Python
syntax, so a text that holds "Int64(3)" or a comma is never taken for code. No statement and no expression is
executed.

Serial by nature: one entry's statements are one ordered stream of a few dozen lines; the generators call this once
per entry. Standard library and tools/ops/packed_rows.py only.
"""
import ast
import importlib.util
import json
import math
import re
import struct
import sys
from pathlib import Path


def sibling(name):
    """A tool module of this directory, loaded once by path (as the generators load each other)."""
    found = sys.modules.get(name)
    if found is not None:
        return found
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


packed_rows = sibling("packed_rows")
PackedError = packed_rows.PackedError

_VAR = re.compile(r"^var (\w+) = (\w+)\((.*)\)$")
_MOVE = re.compile(r"^\w+(?:\.\w+)*\.append\(\w+\^\)$")
_APPEND = re.compile(r"^(\w+(?:\.\w+)*)\.append\((.*)\)$")
_ASSIGN = re.compile(r"^(\w+(?:\.\w+)*) = (.*)$")
_CALL = re.compile(r"^(\w+)\((.*)\)$")


class Bits:
    """A float64 given by its IEEE word (`_bits64(UInt64(n))` of the statements: an infinity, a NaN)."""

    def __init__(self, word):
        self.word = int(word) & 0xFFFFFFFFFFFFFFFF

    def number(self):
        return struct.unpack("<d", struct.pack("<Q", self.word))[0]


class Zeros:
    """`List[Float64](length=n, fill=0.0)` of the statements: n zeros, kept as a count."""

    def __init__(self, count):
        self.count = int(count)


def as_float(value):
    """The Python float of a number of the statements (an int, a float or `Bits`), its bits kept."""
    if isinstance(value, Bits):
        x = value.number()
        if struct.unpack("<Q", struct.pack("<d", x))[0] != value.word:
            raise PackedError("the float64 word %d does not survive as a Python float" % value.word)
        return x
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PackedError("%r is not a number" % (value,))
    return float(value)


def shown_text(text):
    """`text` as the statement packer reads a text: String("...") with JSON's escapes."""
    return "String(%s)" % json.dumps(text, ensure_ascii=False)


def shown(value):
    """A scalar of the statements in the statement packer's form (a text, True / False, an integer, a float)."""
    if isinstance(value, str):
        return shown_text(value)
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return "%d" % value
    if isinstance(value, (float, Bits)):
        x = as_float(value)
        if math.isnan(x) and struct.unpack("<Q", struct.pack("<d", x))[0] != 0x7FF8000000000000:
            raise PackedError("a NaN with a payload has no float literal (write it as a cell of its own)")
        return repr(x)
    raise PackedError("%r is not a scalar of a statement" % (value,))


class Expressions:
    """The expressions of the generators' statements as Python values.

    names   {name: value}: the constants an expression may name (a dtype mask word, a pooled text's name)
    lists   the helper functions whose one argument is the list they return (`_f64`, `_shape`, ...)"""

    def __init__(self, names=None, lists=()):
        self.names = dict(names or {})
        self.lists = set(lists)

    def value(self, text):
        """The value of expression `text`: a text, an int, a bool, a float, `Bits`, `Zeros`, or a list of them."""
        try:
            node = ast.parse(text.strip(), mode="eval").body
        except SyntaxError as problem:
            raise PackedError("the expression %s does not parse: %s" % (text[:120], problem))
        return self._value(node, text)

    def _value(self, node, text):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, bool, int, float)):
                return node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = self._value(node.operand, text)
            if isinstance(inner, (int, float)) and not isinstance(inner, bool):
                return -inner
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left, right = self._value(node.left, text), self._value(node.right, text)
            if all(isinstance(x, int) and not isinstance(x, bool) for x in (left, right)):
                return left | right
        elif isinstance(node, ast.Name):
            if node.id in self.names:
                return self.names[node.id]
        elif isinstance(node, ast.List):
            return [self._value(e, text) for e in node.elts]
        elif isinstance(node, ast.Call):
            func, args = node.func, node.args
            if isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name) and func.value.id == "List":
                # List[T]() and List[Float64](length=n, fill=0.0)
                if not args and not node.keywords:
                    return []
                given = {kw.arg: self._value(kw.value, text) for kw in node.keywords}
                if (not args and set(given) == {"length", "fill"} and given["fill"] == 0.0
                        and isinstance(given["length"], int) and not isinstance(given["length"], bool)):
                    return Zeros(given["length"])
            elif isinstance(func, ast.Name) and not node.keywords and len(args) == 1:
                inner = self._value(args[0], text)
                plain_int = isinstance(inner, int) and not isinstance(inner, bool)
                if func.id == "String" and isinstance(inner, str):
                    return inner
                if func.id in ("Int", "Int64", "UInt64") and plain_int:
                    return inner
                if func.id in ("Float64", "Float32"):
                    if isinstance(inner, Bits):
                        return inner
                    if plain_int or isinstance(inner, float):
                        return float(inner)
                if func.id == "_bits64" and plain_int:
                    return Bits(inner)
                if func.id in self.lists and isinstance(inner, (list, Zeros)):
                    return inner
        raise PackedError("no value form for %s in the expression %s" % (ast.unparse(node)[:80], text[:120]))

    def text(self, text):
        value = self.value(text)
        if not isinstance(value, str):
            raise PackedError("%s is not a text" % text[:120])
        return value

    def integer(self, text):
        value = self.value(text)
        if isinstance(value, bool) or not isinstance(value, int):
            raise PackedError("%s is not an integer" % text[:120])
        return value

    def flag(self, text):
        value = self.value(text)
        if not isinstance(value, bool):
            raise PackedError("%s is not True or False" % text[:120])
        return value

    def number(self, text):
        return as_float(self.value(text))

    def texts(self, text):
        value = self.value(text)
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise PackedError("%s is not a list of texts" % text[:120])
        return value

    def integers(self, text):
        value = self.value(text)
        if not isinstance(value, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            raise PackedError("%s is not a list of integers" % text[:120])
        return value

    def numbers(self, text):
        """A list of float64s (a `Zeros` written out); `Zeros` itself is the caller's to ask for (`value`)."""
        value = self.value(text)
        if isinstance(value, Zeros):
            return [0.0] * value.count
        if not isinstance(value, list):
            raise PackedError("%s is not a list of numbers" % text[:120])
        return [as_float(x) for x in value]


class Statements:
    """One table entry's statements, fed to a `packed_rows.StatementPacker` in the form it reads (module note).

    packer      the entry's StatementPacker
    expressions an `Expressions` (the names and list helpers of the table's statements)
    records     the packed structs a statement constructs with scalar arguments (`var call_0 = VerifyCall(...)`,
                `lay.texts.append(FunctionTextSpec(...))`)
    customs     {function or struct name: (the layout's custom struct, a marker word or None)}: a VALUE written as
                `name(args)` is fed as `<struct>(<marker>, args)` (the arguments untouched: the struct's own packer
                reads them), so every form of a value reaches the one custom packer of its struct
    helpers     {function name: fn(argument texts) -> [statement lines]}: a helper call's statements (a pair helper's
                two appends), each fed in turn
    list_calls  {field name: call name}: a list field the layout does not pack as a list; each element of its
                whole-list assignment is fed as `<call name>(<owner>, <element>)` (the packer's `calls` handler)"""

    def __init__(self, packer, expressions, records=(), customs=None, helpers=None, list_calls=None):
        self.packer = packer
        self.expressions = expressions
        self.records = set(records)
        self.customs = dict(customs or {})
        self.helpers = dict(helpers or {})
        self.list_calls = dict(list_calls or {})

    def _scalars(self, argument_text):
        return ", ".join(shown(self.expressions.value(a)) for a in packed_rows.split_arguments(argument_text))

    def _shown_value(self, expr):
        """The right side of an append or of an assignment, in the packer's form."""
        called = _CALL.match(expr)
        if called and called.group(1) in self.customs:
            custom, marker = self.customs[called.group(1)]
            inner = called.group(2)
            if marker is None:
                return "%s(%s)" % (custom, inner)
            return "%s(%s%s)" % (custom, marker, ", " + inner if inner.strip() else "")
        if called and called.group(1) in self.records:
            return "%s(%s)" % (called.group(1), self._scalars(called.group(2)))
        return shown(self.expressions.value(expr))

    def feed(self, line):
        s = line.strip()
        try:
            self._feed(s)
        except PackedError as problem:
            raise PackedError("statement `%s`: %s" % (s if len(s) <= 160 else s[:160] + " ...", problem)) from None

    def _feed(self, s):
        made = _VAR.match(s)
        if made:
            if made.group(2) not in self.records:
                raise PackedError("%s is no packed record of this table" % made.group(2))
            self.packer.feed("var %s = %s(%s)" % (made.group(1), made.group(2), self._scalars(made.group(3))))
            return
        if _MOVE.match(s):
            self.packer.feed(s)
            return
        appended = _APPEND.match(s)
        if appended:
            self.packer.feed("%s.append(%s)" % (appended.group(1), self._shown_value(appended.group(2).strip())))
            return
        assigned = _ASSIGN.match(s)
        if assigned:
            path, expr = assigned.group(1), assigned.group(2).strip()
            called = _CALL.match(expr)
            if not (called and (called.group(1) in self.customs or called.group(1) in self.records)):
                value = self.expressions.value(expr)
                if isinstance(value, Zeros):
                    value = [0.0] * value.count
                if isinstance(value, list):
                    # a list assigned whole: one append (or one call) per element, in order
                    owner, _dot, name = path.rpartition(".")
                    for element in value:
                        if name in self.list_calls:
                            self.packer.feed("%s(%s, %s)" % (self.list_calls[name], owner, shown(element)))
                        else:
                            self.packer.feed("%s.append(%s)" % (path, shown(element)))
                    return
                self.packer.feed("%s = %s" % (path, shown(value)))
                return
            self.packer.feed("%s = %s" % (path, self._shown_value(expr)))
            return
        called = _CALL.match(s)
        if called and called.group(1) in self.helpers:
            for statement in self.helpers[called.group(1)](packed_rows.split_arguments(called.group(2))):
                self.feed(statement)
            return
        raise PackedError("it is no construction, append, assignment or helper call of this table")
