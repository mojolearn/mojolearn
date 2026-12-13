#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GENERATED RECORD STATEMENTS AS PACKED TOKENS (lane w55-fn-verify-tables, 2026-12-13).

Two generators (tools/ops/gen_verify_table.py, tools/ops/gen_function_schema.py) used to write each record of their
tables as Mojo STATEMENTS, one function a record:

    var lane = VerifyLane(String("KMeans"), VERIFY_KIND_ESTIMATOR, String(""), False, 0, 0)
    _ki(lane.keys, lane.values, String("n_clusters"), 3)
    var call_0 = VerifyCall(String("predict"))
    call_0.digest = True
    lane.calls.append(call_0^)

(52,000 lines of verify lanes compiled into 21 units, 25,000 lines of function layouts compiled into the front). The
statements are still what each generator's lane and layout code writes (their checks, their coverage reading and their
tests read those lines), but they are no longer compiled: this module turns one record's statements into a flat list
of TOKENS (integers, float64s, texts), which tools/ops/packed_rows.py writes as a packed constant and ONE hand-written
decoder per table reads back into the same record (core/verify_decode.mojo, core/function_layout_decode.mojo).

THE DECODER IS THE SOURCE OF THE FIELD NUMBERS. `decoder_fields(text)` reads a decoder's `_<record>_field` chains:

    def _call_field(mut call: VerifyCall, f: Int, mut r: PackedReader) raises:
        if f == 0:
            call.on = r.int()                    a plain field, ASSIGNED: number 0, form "int"
        elif f == 1:
            call.keys.append(r.text())           a list field, APPENDED one element per op: number 1, form "text"
        elif f == 6:
            call.arrays.append(_array(r))        a composite form: the caller's encoder named "_array" writes it

so the Mojo code that runs is the only place a field's number and form are written. A statement naming a field the
decoder has no case for is refused here, naming the decoder file.

THE TOKENS of one record (`Packer.record`): the statements' ops in statement order, then the END word (-1):
    <field number> <value tokens>          `owner.field = value`, `owner.field.append(value)`
    <field number> <ctor tokens> <ops> -1  a nested record: `var x = Record(...)` ... `owner.field.append(x^)`, or
                                           `owner.field.append(Record(...))`
A list assigned whole (`lane.fit_weights = [Float32(1.0), Float32(2.0)]`) is one op per element (a list field starts
empty; an assignment after an append of the same field is refused, since the two would differ).

No statement is executed: each line is parsed (the generators' statement subset is valid Python syntax once `var ` and
the move mark `^` are taken off) and its expression is read by `Packer.value`.

Serial by nature: one record's statements are one ordered stream; the generators call this once per record, a few
thousand small records in about a second. Imports the standard library only.
"""
import ast
import re
import struct

#: the END word of a record's ops (core/verify_decode.mojo VERIFY_PACK_END, core/function_layout_decode.mojo)
END = -1

#: a decoder case's value expression -> the token form it reads
SCALAR_FORMS = {"r.text()": "text", "r.int()": "int", "r.int() != 0": "flag", "r.float()": "float",
                "Int64(r.int())": "int", "Float32(r.float())": "float"}

_CHAIN_RE = re.compile(r"^def (_\w+)_field\(mut (\w+): (\w+), f: Int, mut r: PackedReader\) raises:$")
_CASE_RE = re.compile(r"^    (?:if|elif) f == (\d+):$")
_COMPOSITE_RE = re.compile(r"^(_\w+)\(r\)$")
_VAR_RE = re.compile(r"^var (\w+) = (.+)$")
_MOVE_RE = re.compile(r"^(\w+)\.(\w+)\.append\((\w+)\^\)$")


class StatementError(Exception):
    """A statement this module cannot pack (a new statement form, or a field the decoder has no case for)."""


class Field:
    """One field of a record as its decoder reads it: its number, whether an op appends an element (else assigns) and
    its form (a SCALAR_FORMS word, or a composite's name: "_value", "_array", "_call" ...)."""

    def __init__(self, number, append, form):
        self.number = number
        self.append = append
        self.form = form


class Bits:
    """A float64 given by its IEEE word (a NaN payload, an infinity: `_bits64(UInt64(n))` of the statements)."""

    def __init__(self, word):
        self.word = int(word) & 0xFFFFFFFFFFFFFFFF


class Zeros:
    """`List[Float64](length=n, fill=0.0)` of the statements: n zeros, kept as a count."""

    def __init__(self, count):
        self.count = int(count)


class Float:
    """A float64 TOKEN: its exact IEEE word (`word`), so -0.0 and a NaN's payload travel whole."""

    def __init__(self, value):
        if isinstance(value, Bits):
            self.word = value.word
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise StatementError("a float token of %r" % (value,))
        else:
            self.word = struct.unpack("<Q", struct.pack("<d", float(value)))[0]

    def __eq__(self, other):
        return isinstance(other, Float) and other.word == self.word

    def __hash__(self):
        return hash(("Float", self.word))

    def __repr__(self):
        return "Float(0x%016x)" % self.word


def decoder_fields(text, where):
    """{record struct name: {field name: Field}} and {record struct name: the decoder variable's name} read from a
    decoder's `_<record>_field` chains (module note). Every case is ONE statement of the two forms; anything else
    under a case line is refused (so the reading can never drift from the code that runs)."""
    fields, variables = {}, {}
    lines = text.split("\n")
    struct_name = var = None
    k = 0
    while k < len(lines):
        line = lines[k]
        chain = _CHAIN_RE.match(line)
        if chain:
            var, struct_name = chain.group(2), chain.group(3)
            if struct_name in fields:
                raise StatementError("%s: two field chains of %s" % (where, struct_name))
            fields[struct_name] = {}
            variables[struct_name] = var
        elif line.startswith("def ") or (line and not line.startswith((" ", "#"))):
            struct_name = var = None  # any other top-level statement ends the chain
        elif struct_name is not None:
            case = _CASE_RE.match(line)
            if case:
                number = int(case.group(1))
                body = lines[k + 1].strip() if k + 1 < len(lines) else ""
                m = re.match(r"^%s\.(\w+)\.append\((.+)\)$" % re.escape(var), body)
                append = m is not None
                if m is None:
                    m = re.match(r"^%s\.(\w+) = (.+)$" % re.escape(var), body)
                if m is None:
                    raise StatementError("%s: field %d of %s is not one `%s.<field> = <form>` or `%s.<field>.append("
                                         "<form>)` statement: %r" % (where, number, struct_name, var, var, body))
                name, shown = m.group(1), m.group(2)
                composite = _COMPOSITE_RE.match(shown)
                form = SCALAR_FORMS.get(shown) or (composite.group(1) if composite else None)
                if form is None:
                    raise StatementError("%s: field %s.%s reads %r, which is no token form (%s or _<name>(r))" % (
                        where, struct_name, name, shown, ", ".join(sorted(SCALAR_FORMS))))
                if name in fields[struct_name]:
                    raise StatementError("%s: %s.%s has two cases" % (where, struct_name, name))
                if any(f.number == number for f in fields[struct_name].values()):
                    raise StatementError("%s: two fields of %s have number %d" % (where, struct_name, number))
                fields[struct_name][name] = Field(number, append, form)
                k += 1
        k += 1
    if not fields:
        raise StatementError("%s: no `def _<record>_field(mut <var>: <Record>, f: Int, mut r: PackedReader) raises:` "
                             "chain" % where)
    return fields, variables


class Packer:
    """The statements of one table's records as tokens.

    fields      `decoder_fields`' first answer (the table's decoder)
    records     {record struct name: (its composite form, e.g. "_call", the token forms of its constructor's
                arguments in order)}: the records a statement may construct
    composites  {composite form: encoder(packer, node) -> tokens} for the values that are neither a scalar nor a
                record ("_value", "_array": the generator's own)
    names       {name: value} of the constants an expression may name (a dtype mask word, a pooled text)
    lists       the helper functions whose one argument is the list they return (`_f64`, `_shape`, ...)
    where       the decoder's path, for the refusals"""

    def __init__(self, fields, records, composites, names, lists, where):
        self.fields = fields
        self.records = records
        self.composites = composites
        self.names = names
        self.lists = set(lists)
        self.where = where
        self.record_of_form = {form: name for name, (form, _args) in records.items()}

    # ---- expressions

    def value(self, node):
        """The Python value of an expression of the statements: a text, an int, a bool, a float, `Bits`, `Zeros` or
        a list of them. Anything else is refused with its source."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, bool, int, float)):
                return node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = self.value(node.operand)
            if isinstance(inner, (int, float)) and not isinstance(inner, bool):
                return -inner
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left, right = self.value(node.left), self.value(node.right)
            if all(isinstance(x, int) and not isinstance(x, bool) for x in (left, right)):
                return left | right
        elif isinstance(node, ast.Name):
            if node.id in self.names:
                return self.names[node.id]
        elif isinstance(node, ast.List):
            return [self.value(e) for e in node.elts]
        elif isinstance(node, ast.Call):
            func, args = node.func, node.args
            if isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name) and func.value.id == "List":
                # List[T]() and List[Float64](length=n, fill=0.0)
                if not args and not node.keywords:
                    return []
                given = {kw.arg: self.value(kw.value) for kw in node.keywords}
                if not args and set(given) == {"length", "fill"} and given["fill"] == 0.0 \
                        and isinstance(given["length"], int):
                    return Zeros(given["length"])
            elif isinstance(func, ast.Name) and not node.keywords and len(args) == 1:
                inner = self.value(args[0])
                if func.id == "String" and isinstance(inner, str):
                    return inner
                if func.id in ("Int", "Int64", "UInt64") and isinstance(inner, int) and not isinstance(inner, bool):
                    return inner
                if func.id in ("Float64", "Float32"):
                    if isinstance(inner, Bits):
                        return inner
                    if isinstance(inner, (int, float)) and not isinstance(inner, bool):
                        return float(inner)
                if func.id == "_bits64" and isinstance(inner, int) and not isinstance(inner, bool):
                    return Bits(inner)
                if func.id in self.lists and isinstance(inner, list):
                    return inner
        raise StatementError("no value form for the expression %s" % ast.unparse(node))

    def text(self, node):
        v = self.value(node)
        if not isinstance(v, str):
            raise StatementError("%s is not a text" % ast.unparse(node))
        return v

    def integer(self, node):
        v = self.value(node)
        if isinstance(v, bool) or not isinstance(v, int):
            raise StatementError("%s is not an integer" % ast.unparse(node))
        return v

    def flag(self, node):
        v = self.value(node)
        if not isinstance(v, bool):
            raise StatementError("%s is not True or False" % ast.unparse(node))
        return 1 if v else 0

    def number(self, node):
        v = self.value(node)
        if isinstance(v, bool) or not isinstance(v, (int, float, Bits)):
            raise StatementError("%s is not a number" % ast.unparse(node))
        return Float(v)

    def texts(self, node):
        """A list of texts as tokens: its count, then the items."""
        items = self.value(node)
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            raise StatementError("%s is not a list of texts" % ast.unparse(node))
        return [len(items)] + items

    def integers(self, node):
        """A list of integers as tokens: its count, then the elements."""
        items = self.value(node)
        if not isinstance(items, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in items):
            raise StatementError("%s is not a list of integers" % ast.unparse(node))
        return [len(items)] + items

    def numbers(self, node):
        """A list of float64s as tokens: its count, then the elements (a `Zeros` is written out)."""
        items = self.value(node)
        if isinstance(items, Zeros):
            items = [0.0] * items.count
        if not isinstance(items, list) or not all(
                isinstance(x, (int, float, Bits)) and not isinstance(x, bool) for x in items):
            raise StatementError("%s is not a list of numbers" % ast.unparse(node))
        return [len(items)] + [Float(x) for x in items]

    def scalar(self, form, node):
        if form == "text":
            return [self.text(node)]
        if form == "int":
            return [self.integer(node)]
        if form == "flag":
            return [self.flag(node)]
        if form == "float":
            return [self.number(node)]
        raise StatementError("no scalar form %r" % form)

    def encoded(self, form, node):
        """The tokens of one value of `form` from its expression (a scalar, a composite, or a record constructed in
        place)."""
        if form in SCALAR_FORMS.values():
            return self.scalar(form, node)
        if form in self.record_of_form:
            return self.constructed(self.record_of_form[form], node) + [END]
        if form in self.composites:
            return self.composites[form](self, node)
        raise StatementError("%s reads %s(r), for which the generator has no encoder" % (self.where, form))

    def constructed(self, record, node):
        """The constructor tokens of `Record(args...)`."""
        form, arg_forms = self.records[record]
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == record
                and not node.keywords and len(node.args) == len(arg_forms)):
            raise StatementError("%s is not %s(%s)" % (ast.unparse(node), record, ", ".join(arg_forms)))
        out = []
        for arg_form, arg in zip(arg_forms, node.args):
            out += self.scalar(arg_form, arg)
        return out

    # ---- statements

    def field(self, record, name):
        found = self.fields.get(record, {}).get(name)
        if found is None:
            raise StatementError("%s has no case for %s.%s: add one (the next free number of its chain, one statement)"
                                 % (self.where, record, name))
        return found

    def helper(self, name, args):
        """A statement that is a call of a helper function (`_ki(lane.keys, lane.values, ...)`): [(owner variable,
        field name, the element's expression node or None, its ready tokens or None)] in the order the helper
        appends, one element each. The generator's own (overridden); none here."""
        raise StatementError("no helper statement %s(...)" % name)

    def record(self, lines, root_var, root_record):
        """The tokens of the record `root_var` (a `root_record`) built by `lines` (its statements after its own
        constructor line, in order), ended by END."""
        out = []
        opened = None          # (variable, record, tokens) of the nested record under construction
        assigned = {}          # (variable, field) -> "append" | "assign", for the whole-list rule

        def target(owner):
            if owner == root_var:
                return root_record, out
            if opened is not None and owner == opened[0]:
                return opened[1], opened[2]
            raise StatementError("the statement names %r, which is neither %r nor the record under construction"
                                 % (owner, root_var))

        def put(owner, name, node, how, ready=None):
            record, tokens = target(owner)
            f = self.field(record, name)
            key = (owner, name)
            if ready is not None:
                assigned[key] = "append"
                tokens.extend([f.number] + ready)
            elif how == "append":
                if not f.append:
                    raise StatementError("%s.%s is appended to, and %s assigns it" % (record, name, self.where))
                assigned[key] = "append"
                tokens.extend([f.number] + self.encoded(f.form, node))
            elif f.append:
                # a list assigned whole: one op per element
                if key in assigned:
                    raise StatementError("%s.%s is assigned a list after it was appended to" % (record, name))
                assigned[key] = "assign"
                elements = node.args[0] if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                                            and node.func.id in self.lists and len(node.args) == 1) else node
                if not isinstance(elements, ast.List):
                    raise StatementError("%s.%s is a list field; %s is not a list literal" % (
                        record, name, ast.unparse(node)))
                for element in elements.elts:
                    tokens.extend([f.number] + self.encoded(f.form, element))
            else:
                if key in assigned:
                    raise StatementError("%s.%s is assigned twice" % (record, name))
                assigned[key] = "assign"
                tokens.extend([f.number] + self.encoded(f.form, node))

        for line in lines:
            s = line.strip()
            try:
                made = _VAR_RE.match(s)
                if made:
                    if opened is not None:
                        raise StatementError("record %s is constructed while %s is still open" % (
                            made.group(1), opened[0]))
                    node = ast.parse(made.group(2), mode="eval").body
                    record = node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else None
                    if record not in self.records:
                        raise StatementError("it constructs no known record")
                    opened = (made.group(1), record, self.constructed(record, node))
                    continue
                moved = _MOVE_RE.match(s)
                if moved:
                    owner, name, var = moved.groups()
                    if opened is None or var != opened[0]:
                        raise StatementError("%s is not the record under construction" % var)
                    if owner != root_var:
                        raise StatementError("a record is appended to %r, not to %r" % (owner, root_var))
                    f = self.field(root_record, name)
                    if not f.append or self.record_of_form.get(f.form) != opened[1]:
                        raise StatementError("%s.%s does not hold %s records in %s" % (
                            root_record, name, opened[1], self.where))
                    out.extend([f.number] + opened[2] + [END])
                    opened = None
                    continue
                tree = ast.parse(s, mode="exec").body
                if len(tree) != 1:
                    raise StatementError("it is not one statement")
                stmt = tree[0]
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and self._owned(stmt.targets[0]):
                    owner, name = self._owned(stmt.targets[0])
                    put(owner, name, stmt.value, "assign")
                elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    call = stmt.value
                    if (isinstance(call.func, ast.Attribute) and call.func.attr == "append" and len(call.args) == 1
                            and not call.keywords and self._owned(call.func.value)):
                        owner, name = self._owned(call.func.value)
                        put(owner, name, call.args[0], "append")
                    elif isinstance(call.func, ast.Name) and not call.keywords:
                        for owner, name, node, ready in self.helper(call.func.id, call.args):
                            put(owner, name, node, "append", ready)
                    else:
                        raise StatementError("it is no assignment, append or helper call")
                else:
                    raise StatementError("it is no assignment, append or helper call")
            except StatementError as e:
                shown = s if len(s) <= 200 else s[:200] + " ..."
                raise StatementError("statement `%s`: %s" % (shown, e)) from None
            except SyntaxError as e:
                shown = s if len(s) <= 200 else s[:200] + " ..."
                raise StatementError("statement `%s` does not parse: %s" % (shown, e)) from None
        if opened is not None:
            raise StatementError("record %s is constructed and never appended" % opened[0])
        return out + [END]

    @staticmethod
    def _owned(node):
        """(owner variable, field) of `owner.field`, else None."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return node.value.id, node.attr
        return None


def owned(node):
    """(owner variable, field) of an `owner.field` expression (a helper's list argument); refused otherwise."""
    found = Packer._owned(node)
    if found is None:
        raise StatementError("%s is not `owner.field`" % ast.unparse(node))
    return found
