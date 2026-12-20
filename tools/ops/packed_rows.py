#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PACKED ROWS, the writer (lane w55-schema-tables, 2026-12-13). The reader is src/core/packed_rows.mojo; the two are
one pair and change together (FORMAT below is PACKED_ROWS_FORMAT there).

WHY. The generated tables (core/member_schema_table.mojo 108,763 lines, core/function_schema_table.mojo 58,395,
core/verify_table_*.mojo about 52,000) were CODE that built each entry one statement at a time, compiled into up to 22
library units. A packed table is DATA: each entry is one string constant, read by one small decoder at the entry's
first use into the same structures the callers read today.

THE FORMAT (version 1). A packed text is a sequence of CELLS. Every byte outside a text's payload is ASCII. A cell is
one tag byte and its payload:

    i<digits>;      an integer (64-bit, signed): optional "-", decimal digits, ";"            i-12;
    d<digits>;      a float64 whose value is that integer (written only when exact: an
                    integral finite value of magnitude at most 2**53, never -0.0)            d4;
    x<16 hex>       a float64 by its IEEE-754 bits, most significant digit first, lower
                    case, exactly 16 digits, no end mark (NaN, the infinities, -0.0,
                    every fraction)                                                          x3fe0000000000000
    s<n>:<bytes>    a text: its UTF-8 byte count in decimal, ":", then exactly n bytes       s3:fit
    h<n>:<hex>      bytes: the byte count in decimal, ":", then 2n lower-case hex digits     h2:00ff
    t<offset>;      a POOL REFERENCE: the cell (or cells) that start at byte `offset` of
                    the entry's pool                                                         t1840;
    .               the END mark of a record

A flag is an integer cell (0 / 1). A list is written by its user (a count cell then the elements: `Reader.next_floats`,
`PackedReader.next_floats`), or as one element per (field, value) pair (the statement packer below).

THE POOL. A packed entry (a ROW) comes with a POOL: a second packed text holding what several rows share (a refusal
text, a group of cells), each written once and named from a row by its byte offset (`Pool.ref`). A text of at most
INLINE_TEXT bytes is written in place (`Pool.text`). A reference read as a text names an `s` cell, never another
reference (the reader follows one step, no recursion); a pool entry of several cells (`Pool.ref` of a group) is read
through `next_pooled`, and its own text cells may be references.

AS MOJO SOURCE. A row and a pool are each ONE string literal (`mojo_literal`: backslash, quote, newline, tab, return
and the other control characters escaped; a NUL is refused). The tree already compiles string literals of 196,726
characters (core/verify_table_decomposition.mojo); `LITERAL_LIMIT` keeps every literal this writer makes under that,
and a table whose pool would pass it is written as several GROUPS, each with its own pool (`Pool.mark` /
`Pool.rollback`: pack an entry, and when the pool passed the limit, roll back and start a new group with it). A
single row longer than the limit (a verify array's hex) is written as CHUNKS (`mojo_literal_chunks`) that the table's
module joins at first use (`packed_chunk_into`) and reads as one text.

A TABLE'S ROWS BY NUMBER. Each row is its own constant, so a row is reached without reading the rows before it: a
generated `if index == N: return packed_text(_R<N>, _P<g>)` chain (the estimator schema's rows modules), or, for
short fixed-width facts, a directory constant read in constant time (core/member_schema_index.mojo: twelve digits an
entry). The reader never owns the bytes it reads: `PackedText` is two addresses and two byte counts, whoever holds
the bytes (a string constant of another library unit, a joined List[UInt8]).

THE STATEMENT PACKER. The generators already write each entry as Mojo statements over a few structs
(`var p0 = SchemaParam("alpha", ...)`, `p0.index = 4`, `p0.spellings.append("auto")`, `e.params.append(p0^)`). Those
statements stay the generators' intermediate form (their tests read them); `StatementPacker` reads one entry's
statements and writes its packed RECORD, and `Layout.decoder_lines` writes the Mojo decoder of the same layout, so the
two cannot drift:

    record := <constructor cells> ( i<field id>; <value> )* .
    value  := one cell of the field's type (Int, Int64 -> i; Bool -> i 0/1; Float64 -> d / x; String -> s / t)
            | a nested record (a field whose type is a packed struct, or a List of one: appended)
            | i<index>; <cell> for a field written by index (`Layout(indexed=...)`: a pre-sized list)
            | whatever a SPECIAL field's reader takes (`Layout(specials=...)`: a call statement, such as the
              kind-text row)

A List field takes one pair per element, in the statements' order (append). A field of a struct that is not itself a
packed record (SchemaGate.check, a SchemaCheck) is flattened: its fields are fields of the holder ("check.low").
The field ids are the positions in `Layout.fields[struct]`: the struct's fields in declaration order (read from the
Mojo source that declares them, `parse_structs`), then its specials. `Layout.stamp()` is a hash of the whole layout:
the generators write it first in every row and into the decoder, which refuses a row of another layout in words (a
unit of a split library built from other sources).

The module also holds `Reader`, the Python mirror of the Mojo reader: the tool tests unpack what the writer packed
and compare it with the statements (tools/tests/test_packed_rows.py). No file is written here; pure functions.
"""
import hashlib
import json
import math
import re
import struct

#: The format's version (src/core/packed_rows.mojo PACKED_ROWS_FORMAT).
FORMAT = 1
#: The longest string literal this writer makes, in characters of Mojo source (module note, AS MOJO SOURCE).
LITERAL_LIMIT = 180000
#: A text of at most this many bytes is written in place, never pooled (a reference costs about as much).
INLINE_TEXT = 6
END = "."


class PackedError(Exception):
    """A value or a statement the packed form does not hold (the generation fails; nothing is written)."""


# ---- cells


def cell_int(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise PackedError("an integer cell holds an int, not %r" % (value,))
    if not -(1 << 63) <= value < (1 << 63):  # -2^63 included: the reader builds a negative number downward
        raise PackedError("an integer cell holds a 64-bit value, not %d" % value)
    return "i%d;" % value


def cell_flag(value):
    if value is not True and value is not False:
        raise PackedError("a flag cell holds True or False, not %r" % (value,))
    return "i1;" if value else "i0;"


def cell_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PackedError("a float cell holds a number, not %r" % (value,))
    x = float(value)
    if (math.isfinite(x) and x == math.floor(x) and abs(x) <= 9007199254740992.0
            and not (x == 0.0 and math.copysign(1.0, x) < 0.0)):
        return "d%d;" % int(x)
    return "x%016x" % struct.unpack(">Q", struct.pack(">d", x))[0]


def cell_float_bits(bits):
    """A float64 cell from its exact IEEE-754 bits (a NaN's payload and a zero's sign are fixture data)."""
    if isinstance(bits, bool) or not isinstance(bits, int) or not 0 <= bits < (1 << 64):
        raise PackedError("a float's bits are an int in [0, 2**64), not %r" % (bits,))
    return "x%016x" % bits


def cell_text(text):
    if not isinstance(text, str):
        raise PackedError("a text cell holds a str, not %r" % (text,))
    return "s%d:%s" % (len(text.encode("utf-8")), text)


def cell_bytes(data):
    data = bytes(data)
    return "h%d:%s" % (len(data), data.hex())


def cells_floats(values):
    """A float list as its count then its elements (`PackedReader.next_floats`)."""
    values = list(values)
    return cell_int(len(values)) + "".join(cell_float(x) for x in values)


def cells_ints(values):
    """An int list as its count then its elements (`PackedReader.next_ints`)."""
    values = list(values)
    return cell_int(len(values)) + "".join(cell_int(x) for x in values)


def cells_texts(values, pool=None):
    """A text list as its count then its elements (`PackedReader.next_texts`), pooled when a pool is given."""
    values = list(values)
    return cell_int(len(values)) + "".join(pool.text(x) if pool is not None else cell_text(x) for x in values)


def _escaped(ch):
    if ch == "\\":
        return "\\\\"
    if ch == '"':
        return '\\"'
    if ch == "\n":
        return "\\n"
    if ch == "\t":
        return "\\t"
    if ch == "\r":
        return "\\r"
    if ch == "\x00":
        raise PackedError("a packed text holds a NUL character")
    if ord(ch) < 32 or ord(ch) == 127:
        return "\\x%02x" % ord(ch)  # one byte, the form metrics/metrics_fn_cls.mojo already compiles ("\x1f")
    return ch


def mojo_literal(text, limit=LITERAL_LIMIT):
    """`text` as one Mojo string literal (module note, AS MOJO SOURCE): backslash, quote, newline, tab, return and
    the other control characters escaped (a NUL is refused); longer than `limit` characters of source is refused
    (`mojo_literal_chunks` writes a longer text as several)."""
    literal = '"' + "".join(_escaped(ch) for ch in text) + '"'
    if len(literal) > limit:
        raise PackedError("a packed literal of %d characters (limit %d): split the entry or its pool into groups, or "
                          "write it in chunks" % (len(literal), limit))
    return literal


def mojo_literal_chunks(text, limit=LITERAL_LIMIT):
    """`text` as several Mojo string literals, each at most `limit` characters of source, whose values joined in
    order are `text` (a row too long for one literal: a verify array's hex). The reader takes one contiguous text:
    join the chunks' bytes at first use (src/core/packed_rows.mojo `packed_chunk_into`) and read the joined bytes
    (`PackedText` of their address and count, kept alive while a reader holds them)."""
    if limit < 16:
        raise PackedError("a chunk limit of %d characters" % limit)
    chunks, current, size = [], [], 2
    for ch in text:
        piece = _escaped(ch)
        if size + len(piece) > limit and current:
            chunks.append('"' + "".join(current) + '"')
            current, size = [], 2
        current.append(piece)
        size += len(piece)
    chunks.append('"' + "".join(current) + '"')
    return chunks


class Pool:
    """One group's pool (module note, THE POOL): each distinct entry once, named by its byte offset."""

    def __init__(self):
        self.parts = []
        self.size = 0
        self.offsets = {}

    def ref(self, cells):
        """The reference cell of pool entry `cells` (a packed text: one cell or a group), added at its first use."""
        if not cells:
            raise PackedError("an empty pool entry")
        at = self.offsets.get(cells)
        if at is None:
            at = self.size
            self.offsets[cells] = at
            self.parts.append(cells)
            self.size += len(cells.encode("utf-8"))
        return "t%d;" % at

    def text(self, text):
        """A text cell: in place when short, else a reference to its one pool entry."""
        if len(text.encode("utf-8")) <= INLINE_TEXT:
            return cell_text(text)
        return self.ref(cell_text(text))

    def mark(self):
        return (len(self.parts), self.size)

    def rollback(self, mark):
        """Drop every entry added after `mark` (an entry packed into a group it did not fit)."""
        count, size = mark
        for cells in self.parts[count:]:
            del self.offsets[cells]
        del self.parts[count:]
        self.size = size

    def packed(self):
        return "".join(self.parts)


# ---- the Python mirror of src/core/packed_rows.mojo `PackedReader` (the tool tests' reader)


class Reader:
    def __init__(self, row, pool="", at=0):
        self.data = row.encode("utf-8") if isinstance(row, str) else bytes(row)
        self.pool = pool.encode("utf-8") if isinstance(pool, str) else bytes(pool)
        self.at = at

    def _fail(self, what):
        return PackedError("packed rows: %s at byte %d of %d" % (what, self.at, len(self.data)))

    def _take(self, tag, what):
        if self.at >= len(self.data) or self.data[self.at:self.at + 1] != tag:
            raise self._fail("expected " + what)
        self.at += 1

    def _number(self, stop):
        k = self.at
        if k < len(self.data) and self.data[k:k + 1] == b"-":
            k += 1
        start = k
        while k < len(self.data) and 48 <= self.data[k] <= 57:
            k += 1
        if k == start or k >= len(self.data) or self.data[k:k + 1] != stop:
            raise self._fail("a number is not ended")
        value = int(self.data[self.at:k])
        self.at = k + 1
        return value

    def at_end(self):
        if self.at >= len(self.data):
            raise self._fail("a record has no end mark")
        return self.data[self.at:self.at + 1] == b"."

    def skip_end(self):
        self._take(b".", "the end mark")

    def next_int(self):
        self._take(b"i", "an integer cell")
        return self._number(b";")

    def next_flag(self):
        value = self.next_int()
        if value not in (0, 1):
            raise self._fail("a flag is 0 or 1")
        return value == 1

    def next_float(self):
        tag = self.data[self.at:self.at + 1]
        if tag == b"d":
            self.at += 1
            return float(self._number(b";"))
        if tag == b"x":
            digits = self.data[self.at + 1:self.at + 17]
            if len(digits) != 16 or not re.match(rb"^[0-9a-f]{16}$", digits):
                raise self._fail("a float's bits are 16 hex digits")
            self.at += 17
            return struct.unpack(">d", struct.pack(">Q", int(digits, 16)))[0]
        raise self._fail("expected a float cell")

    def next_pooled(self):
        self._take(b"t", "a pool reference")
        offset = self._number(b";")
        if offset < 0 or offset >= len(self.pool):
            raise self._fail("a pool reference outside the pool")
        return Reader(self.pool, self.pool, offset)

    def _text_here(self):
        self._take(b"s", "a text cell")
        n = self._number(b":")
        if n < 0 or self.at + n > len(self.data):
            raise self._fail("a text runs past the end")
        value = self.data[self.at:self.at + n].decode("utf-8")
        self.at += n
        return value

    def next_text(self):
        if self.data[self.at:self.at + 1] == b"t":
            return self.next_pooled()._text_here()
        return self._text_here()

    def next_bytes(self):
        self._take(b"h", "a bytes cell")
        n = self._number(b":")
        digits = self.data[self.at:self.at + 2 * n]
        if n < 0 or len(digits) != 2 * n:
            raise self._fail("bytes run past the end")
        self.at += 2 * n
        return bytes.fromhex(digits.decode("ascii"))

    def next_floats(self):
        return [self.next_float() for _ in range(self.next_int())]

    def next_ints(self):
        return [self.next_int() for _ in range(self.next_int())]

    def next_texts(self):
        return [self.next_text() for _ in range(self.next_int())]


# ---- the layout of a family of Mojo structs


_SCALARS = {"Int": "int", "Int64": "int64", "Bool": "flag", "Float64": "float", "String": "text"}
_CTOR_READS = {"s": "next_text", "i": "next_int", "b": "next_flag", "f": "next_float"}
_VALUE_READS = {"int": "r.next_int()", "int64": "Int64(r.next_int())", "flag": "r.next_flag()",
                "float": "r.next_float()", "text": "r.next_text()"}
#: the Mojo type of the scalar kinds a SETTER reads (`Layout.decoder_lines(setters=...)`); an Int64 field has no
#: setter (its branch keeps the read in place)
_SETTER_TYPES = {"int": "Int", "flag": "Bool", "float": "Float64", "text": "String"}
_TOP_LEVEL = re.compile(r"^(struct|def|comptime|from|import|trait|var|@)")
_STRUCT_HEAD = re.compile(r"^struct (\w+)\b")
_FIELD = re.compile(r"^    var (\w+): ([^#=]+?)\s*(?:=[^#]*)?(?:#.*)?$")


def parse_structs(text):
    """{struct: [(field, type)]} of a Mojo source, the fields in declaration order (a field is a `var name: Type`
    line at the struct's own indent; a method's locals are deeper)."""
    out = {}
    current = None
    for line in text.split("\n"):
        head = _STRUCT_HEAD.match(line)
        if head:
            current = out.setdefault(head.group(1), [])
            continue
        if _TOP_LEVEL.match(line):
            current = None
            continue
        if current is None:
            continue
        field = _FIELD.match(line)
        if field:
            current.append((field.group(1), field.group(2).strip()))
    return out


def expand_setters(lines, setters):
    """The lines of a `Layout.decoder_lines(setters=...)` decoder with every shared-reader call written back as the
    read it stands for (`<setters>_text(r, v.x)` -> `v.x = r.next_text()`, `<setters>_text_add(r, v.x)` ->
    `v.x.append(r.next_text())`): the one statement `Layout.setter_lines` gives each reader. The tool tests compare
    the result with the decoder written without setters, line for line (the two forms read the same cells into the
    same fields in the same order)."""
    call = re.compile(r"^(\s+)%s_(%s)(_add)?\(r, ([\w.]+)\)$" % (re.escape(setters), "|".join(sorted(_SETTER_TYPES))))
    out = []
    for line in lines:
        m = call.match(line)
        if not m:
            out.append(line)
        elif m.group(3):
            out.append("%s%s.append(%s)" % (m.group(1), m.group(4), _VALUE_READS[m.group(2)]))
        else:
            out.append("%s%s = %s" % (m.group(1), m.group(4), _VALUE_READS[m.group(2)]))
    return out


class Layout:
    """The packed layout of the structs in `ctors` (module note, THE STATEMENT PACKER).

    structs     parse_structs(...) of the Mojo source(s) declaring them
    ctors       {struct: letters}: the constructor a record starts with, one letter per argument (s text, i int,
                b flag, f float), in the constructor's order
    custom      structs whose record is written and read by hand (a value with several constructors): the
                packer calls `StatementPacker.custom[struct]`, the decoder the function `decoder_lines` is told
    indexed     {(struct, field)}: List fields written by index into a pre-sized list (never appended)
    specials    {struct: [name]}: fields with no declared member, written by a call statement and read by Mojo lines
                the generator gives `decoder_lines` (names start with "@")
    owner_from  {struct: field}: the struct whose text field is the `owner` its nested records are read with
    forms       {custom struct: version}: the hand-written cell form of each custom record, a version word the
                generator raises with any change of its cells (lane w509a, 2026-12-20). In the stamp with that
                struct's declared fields, so a row whose custom record has another form is refused, never misread:
                the custom records' cells are not laid out here, and without this a cell added to one (VerifyRef's
                columns, lane w509) left the stamp as it was. None (the default): the stamp as before
    """

    def __init__(self, structs, ctors, custom=(), indexed=(), specials=None, owner_from=None, forms=None):
        self.structs = structs
        self.ctors = dict(ctors)
        self.custom = set(custom)
        self.indexed = set(indexed)
        self.specials = dict(specials or {})
        self.owner_from = dict(owner_from or {})
        self.forms = dict(forms or {})
        for name, version in sorted(self.forms.items()):
            if name not in self.custom or not isinstance(version, int) or isinstance(version, bool) or version < 1:
                raise PackedError("forms: %s is a custom struct with a version word >= 1 (got %r)" % (name, version))
        self.fields = {}
        self.ids = {}
        for name, letters in sorted(self.ctors.items()):
            if name not in structs:
                raise PackedError("struct %s is not declared in the sources read" % name)
            if any(letter not in _CTOR_READS for letter in letters):
                raise PackedError("struct %s: constructor letters %r" % (name, letters))
            self._lay(name)

    def _lay(self, name):
        rows = []

        def walk(struct_name, prefix, depth):
            for field, type_text in self.structs.get(struct_name, ()):
                many = False
                inner = type_text
                listed = re.match(r"^List\[(.+)\]$", type_text)
                if listed:
                    many, inner = True, listed.group(1).strip()
                key = prefix + field
                if inner in _SCALARS:
                    rows.append({"key": key, "kind": _SCALARS[inner], "many": many,
                                 "indexed": (struct_name, field) in self.indexed, "struct": None})
                elif inner in self.ctors or inner in self.custom:
                    rows.append({"key": key, "kind": "record", "many": many, "indexed": False, "struct": inner})
                elif not many and inner in self.structs and depth == 0:
                    walk(inner, key + ".", depth + 1)
                # any other type is not packed: a statement that names it is refused (`StatementPacker._target`)

        walk(name, "", 0)
        for special in self.specials.get(name, ()):
            if not special.startswith("@"):
                raise PackedError("special field %s.%s: a special's name starts with @" % (name, special))
            rows.append({"key": special, "kind": "special", "many": False, "indexed": False, "struct": None})
        self.fields[name] = rows
        self.ids[name] = {row["key"]: k for k, row in enumerate(rows)}

    def stamp(self):
        """The layout's hash, a positive int below 2**32: first in every row and in the decoder."""
        doc = {"format": FORMAT, "ctors": self.ctors, "custom": sorted(self.custom),
               "owner_from": self.owner_from,
               "fields": {name: [[row["key"], row["kind"], row["many"], row["indexed"], row["struct"]]
                                 for row in rows] for name, rows in self.fields.items()}}
        if self.forms:
            # the custom records' cell forms: each one's version word and its declared fields (`forms` above)
            doc["forms"] = {name: [version, [[field, type_text] for field, type_text in self.structs.get(name, ())]]
                            for name, version in self.forms.items()}
        canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"))
        return int(hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8], 16)

    # ---- the Mojo decoder of this layout

    def decoder_lines(self, fn_name, special_lines=None, setters=None):
        """The Mojo functions that read this layout's records, one per struct of `ctors`:
        `def <fn_name(struct)>(mut r: PackedReader, owner: String) raises -> <struct>`. `fn_name` also names the
        hand-written reader of each custom struct (same signature). `special_lines[(struct, "@name")]`: the Mojo
        lines of a special field's branch, written at the branch's indent, with `v` the record being read, `r` the
        reader and `{owner}` the owner text's name.

        `setters` (lane w59-specialization): None, or the name prefix of the shared readers `setter_lines` writes.
        With it the branch of a scalar field is one call of the reader of its type (`<setters>_text(r, v.name)`,
        `<setters>_text_add(r, v.spellings)`) in place of the read written in the branch (`v.name = r.next_text()`,
        `v.spellings.append(r.next_text())`): the same cell read into the same field in the same order, the read's
        code compiled once per module and not once per field. For a decoder with hundreds of fields, called once per
        entry per binary (with the reads in its branches a struct of 170 fields was 190 KB of code in every library
        unit); the call is paid on that cold path only."""
        special_lines = special_lines or {}
        out = []
        for name in sorted(self.ctors):
            out += self._decoder(name, fn_name, special_lines, setters)
        return out

    def setter_uses(self):
        """[(kind, many)] of the shared readers a `decoder_lines(setters=...)` of this layout calls, sorted."""
        return sorted({(row["kind"], row["many"]) for rows in self.fields.values() for row in rows
                       if row["kind"] in _SETTER_TYPES and not row["indexed"]})

    def setter_lines(self, setters):
        """The Mojo functions `decoder_lines(setters=setters)` calls, one per (scalar type, set or append) the layout
        has: `<setters>_<kind>(mut r: PackedReader, mut dst: T) raises` is `dst = r.next_<kind>()` and
        `<setters>_<kind>_add(mut r: PackedReader, mut dst: List[T]) raises` is `dst.append(r.next_<kind>())`. Each is
        `@no_inline`: one body per module is the point (inlined, every branch holds the read again)."""
        out = []
        for kind, many in self.setter_uses():
            read = _VALUE_READS[kind]
            kind_type = _SETTER_TYPES[kind]
            out += ["", "", "@no_inline"]
            if many:
                out += ["def %s_%s_add(mut r: PackedReader, mut dst: List[%s]) raises:" % (setters, kind, kind_type),
                        '    """One %s cell appended to a List field (a decoder branch\'s read, compiled once)."""'
                        % kind,
                        "    dst.append(%s)" % read]
            else:
                out += ["def %s_%s(mut r: PackedReader, mut dst: %s) raises:" % (setters, kind, kind_type),
                        '    """One %s cell into a field (a decoder branch\'s read, compiled once)."""' % kind,
                        "    dst = %s" % read]
        return out

    def _decoder(self, name, fn_name, special_lines, setters=None):
        out = ["", "", "def %s(mut r: PackedReader, owner: String) raises -> %s:" % (fn_name(name), name),
               '    """One packed %s record (tools/ops/packed_rows.py `Layout`): its constructor\'s cells, then'
               % name,
               '    (field, value) pairs to the end mark. Once per table entry per binary."""']
        args = []
        for k, letter in enumerate(self.ctors[name]):
            out.append("    var a%d = r.%s()" % (k, _CTOR_READS[letter]))
            args.append(("a%d^" if letter == "s" else "a%d") % k)
        out.append("    var v = %s(%s)" % (name, ", ".join(args)))
        rows = self.fields[name]
        own = "owner"
        if name in self.owner_from and any(row["kind"] in ("record", "special") for row in rows):
            out.append("    var own = v.%s.copy()" % self.owner_from[name])
            own = "own"
        out.append("    while not r.at_end():  # small-loop(the fields one table entry sets, once per entry per binary)")
        out.append("        var f = r.next_int()")
        # one flat `if ...: ...; continue` per field, never an elif chain: a chain of two hundred branches nests two
        # hundred deep in the compiler, and the flat form is the one the tree already compiles by the hundred (the
        # statement tables' `if index == N: return ...`)
        for fid, row in enumerate(rows):
            out.append("        if f == %d:" % fid)
            out += self._branch(name, row, own, fn_name, special_lines, setters)
            out.append("            continue")
        out.append('        raise Error("mojolearn core: packed rows: %s has no field " + String(f))' % name)
        out += ["    r.skip_end()", "    return v^"]
        return out

    def _branch(self, name, row, own, fn_name, special_lines, setters=None):
        pad = "            "
        if row["kind"] == "special":
            lines = special_lines.get((name, row["key"]))
            if not lines:
                raise PackedError("special field %s.%s has no decoder lines" % (name, row["key"]))
            return [pad + line.replace("{owner}", own) for line in lines]
        access = "v." + row["key"]
        if row["kind"] == "record":
            value = "%s(r, %s)" % (fn_name(row["struct"]), own)
        else:
            value = _VALUE_READS[row["kind"]]
        if row["indexed"]:
            return [pad + "var k = r.next_int()",
                    pad + "if k < 0 or k >= len(%s):" % access,
                    pad + '    raise Error("mojolearn core: packed rows: %s.%s has no element " + String(k))'
                    % (name, row["key"]),
                    pad + "%s[k] = %s" % (access, value)]
        if setters and row["kind"] in _SETTER_TYPES:
            # the shared reader of this field's type (`setter_lines`): the same read, written once per module
            return [pad + "%s_%s%s(r, %s)" % (setters, row["kind"], "_add" if row["many"] else "", access)]
        if row["many"]:
            return [pad + "%s.append(%s)" % (access, value)]
        return [pad + "%s = %s" % (access, value)]

    # ---- the Python mirror of the decoder (the tool tests' reading of a packed record)

    def unpack(self, reader, name, custom_readers=None, special_readers=None):
        """The record at `reader` as (struct, [constructor values], [(field key, value)]): a nested record is the
        same triple, a custom record what `custom_readers[struct](reader)` returns, a special what
        `special_readers[(struct, key)](reader)` returns, an indexed field (index, value)."""
        custom_readers = custom_readers or {}
        special_readers = special_readers or {}
        if name in self.custom:
            return custom_readers[name](reader)
        head = [getattr(reader, _CTOR_READS[letter])() for letter in self.ctors[name]]
        rows = self.fields[name]
        ops = []
        while not reader.at_end():
            fid = reader.next_int()
            if fid < 0 or fid >= len(rows):
                raise PackedError("packed rows: %s has no field %d" % (name, fid))
            row = rows[fid]
            if row["kind"] == "special":
                value = special_readers[(name, row["key"])](reader)
            else:
                index = reader.next_int() if row["indexed"] else None
                if row["kind"] == "record":
                    value = self.unpack(reader, row["struct"], custom_readers, special_readers)
                else:
                    value = {"int": reader.next_int, "int64": reader.next_int, "flag": reader.next_flag,
                             "float": reader.next_float, "text": reader.next_text}[row["kind"]]()
                if index is not None:
                    value = (index, value)
            ops.append((row["key"], value))
        reader.skip_end()
        return (name, head, ops)


# ---- one entry's statements -> its packed record


class _Node:
    __slots__ = ("struct", "head", "ops", "kids", "seen")

    def __init__(self, struct_name, head, seen):
        self.struct = struct_name
        self.head = head    # the constructor's cells (a custom record: the whole record)
        self.ops = []       # (field id, cells or _Node)
        self.kids = {}      # field key -> the records appended to it, in order (`m0.arrays[1].shape`)
        self.seen = seen    # the tool tests' view: [constructor values] (a custom record: what `custom` returned)


_STRING = r'"(?:[^"\\]|\\.)*"'
_INT = re.compile(r"^-?\d+$")
_NAME = re.compile(r"^[A-Za-z_]\w*$")
_PATH = r"\w+(?:\.\w+|\[\d+\])*"
_VAR_FLOATS = re.compile(r"^var (\w+): List\[Float64\] = \[(.*)\]$")
_VAR_NO_FLOATS = re.compile(r"^var (\w+) = List\[Float64\]\(\)$")
_VAR_RECORD = re.compile(r"^var (\w+) = (\w+)\((.*)\)$")
_APPEND = re.compile(r"^(%s)\.append\((.*)\)$" % _PATH)
_ASSIGN = re.compile(r"^(%s) = (.*)$" % _PATH)
_CALL = re.compile(r"^(\w+)\((.*)\)$")
_SEGMENT = re.compile(r"\.(\w+)|\[(\d+)\]")
_FLOAT_WORDS = {"inf[DType.float64]()": math.inf, "-inf[DType.float64]()": -math.inf,
                "nan[DType.float64]()": math.nan}


def split_arguments(text):
    """The top-level comma-separated arguments of a call's argument text (string literals and brackets kept whole)."""
    out, depth, start, k = [], 0, 0, 0
    while k < len(text):
        ch = text[k]
        if ch == '"':
            k += 1
            while k < len(text) and text[k] != '"':
                k += 2 if text[k] == "\\" else 1
            if k >= len(text):
                raise PackedError("an unended string literal in %r" % text)
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:k].strip())
            start = k + 1
        k += 1
    last = text[start:].strip()
    if last or out:
        out.append(last)
    return out


def literal_text(literal):
    """The text of a Mojo string literal as the generators write one (backslash and quote escaped; JSON's escapes)."""
    try:
        value = json.loads(literal, strict=False)
    except ValueError as problem:
        raise PackedError("string literal %s: %s" % (literal[:80], problem))
    if not isinstance(value, str):
        raise PackedError("%s is not a string literal" % literal[:80])
    return value


class StatementPacker:
    """One table entry's statements, read one line at a time (`feed`), then written as its packed record
    (`record`). `words`: {constant name: int} for the named integers a statement may hold (SCHEMA_PACK_WORD);
    `text_named(name)`: the text a named text constant stands for (a text pool's `_T12`); `pool`: the group's Pool;
    `custom`: {struct: fn(packer, [argument texts]) -> (cells, seen)} for the layout's custom structs; `calls`:
    {function name: fn(packer, [argument texts])} for call statements (a special field's writer, which adds its op
    with `add_special`)."""

    def __init__(self, layout, words, text_named, pool, custom=None, calls=None):
        self.layout = layout
        self.words = words
        self.text_named = text_named
        self.pool = pool
        self.custom = custom or {}
        self.calls = calls or {}
        self.env = {}
        self.floats = {}

    # -- expressions

    def int_of(self, expr):
        if _INT.match(expr):
            return int(expr)
        if expr in self.words:
            return int(self.words[expr])
        raise PackedError("%r is no integer or named integer of the table" % expr)

    def flag_of(self, expr):
        if expr == "True":
            return True
        if expr == "False":
            return False
        raise PackedError("%r is not True or False" % expr)

    def float_of(self, expr):
        if expr in _FLOAT_WORDS:
            return _FLOAT_WORDS[expr]
        try:
            return float(expr)
        except ValueError:
            raise PackedError("%r is no float literal" % expr)

    def text_of(self, expr):
        inner = expr
        wrapped = re.match(r"^String\((.*)\)$", expr)
        if wrapped:
            inner = wrapped.group(1).strip()
        if re.match(r"^%s$" % _STRING, inner):
            return literal_text(inner)
        if _NAME.match(inner):
            return self.text_named(inner)
        raise PackedError("%r is no text (a literal, String(literal) or a named text)" % expr)

    def _scalar_cells(self, kind, expr):
        if kind in ("int", "int64"):
            return cell_int(self.int_of(expr)), self.int_of(expr)
        if kind == "flag":
            return cell_flag(self.flag_of(expr)), self.flag_of(expr)
        if kind == "float":
            return cell_float(self.float_of(expr)), self.float_of(expr)
        if kind == "text":
            return self.pool.text(self.text_of(expr)), self.text_of(expr)
        raise PackedError("no cell for a %s field" % kind)

    def _construct(self, struct_name, argument_text):
        arguments = split_arguments(argument_text)
        if struct_name in self.layout.custom:
            if struct_name not in self.custom:
                raise PackedError("no packer for the custom struct %s" % struct_name)
            cells, seen = self.custom[struct_name](self, arguments)
            return _Node(struct_name, cells, seen)
        letters = self.layout.ctors.get(struct_name)
        if letters is None:
            raise PackedError("%s is not a packed struct" % struct_name)
        if len(arguments) != len(letters):
            raise PackedError("%s(%s): %d arguments, its packed constructor takes %d"
                              % (struct_name, argument_text[:80], len(arguments), len(letters)))
        kinds = {"s": "text", "i": "int", "b": "flag", "f": "float"}
        cells, seen = [], []
        for letter, argument in zip(letters, arguments):
            # a constructor's name is written in place: it is read before the pool is at hand in no reader, but a
            # name is short and names its record in a dump
            if letter == "s":
                cells.append(cell_text(self.text_of(argument)))
                seen.append(self.text_of(argument))
            else:
                cell, value = self._scalar_cells(kinds[letter], argument)
                cells.append(cell)
                seen.append(value)
        return _Node(struct_name, "".join(cells), seen)

    def _record_of(self, struct_name, expr):
        moved = re.match(r"^(\w+)\^$", expr)
        if moved:
            node = self.env.get(moved.group(1))
            if node is None:
                raise PackedError("%s is no record built by an earlier statement" % moved.group(1))
            if node.struct != struct_name:
                raise PackedError("%s is a %s, the field holds %s" % (moved.group(1), node.struct, struct_name))
            return node
        built = re.match(r"^(\w+)\((.*)\)$", expr)
        if built and built.group(1) == struct_name:
            return self._construct(struct_name, built.group(2))
        raise PackedError("%r is no %s (a moved record or its constructor)" % (expr[:80], struct_name))

    # -- targets

    def _target(self, path):
        """(node, layout row, index or None) of a statement's left side."""
        head = re.match(r"^(\w+)(.*)$", path)
        node = self.env.get(head.group(1))
        if node is None:
            raise PackedError("%s: %s is no record built by an earlier statement" % (path, head.group(1)))
        segments = _SEGMENT.findall(head.group(2))
        prefix = ""
        k = 0
        while k < len(segments):
            field, index_text = segments[k]
            if not field:
                raise PackedError("%s: an index with no field before it" % path)
            key = prefix + field
            ids = self.layout.ids.get(node.struct)
            if ids is None:
                raise PackedError("%s: nothing is written inside a %s record" % (path, node.struct))
            index = int(segments[k + 1][1]) if k + 1 < len(segments) and segments[k + 1][1] else None
            after = k + (2 if index is not None else 1)
            if key in ids:
                row = self.layout.fields[node.struct][ids[key]]
                if after == len(segments):
                    return node, row, index
                if index is None or row["kind"] != "record" or not row["many"]:
                    raise PackedError("%s: %s.%s is a packed field, nothing is written inside it"
                                      % (path, node.struct, key))
                kids = node.kids.get(key, [])
                if index >= len(kids):
                    raise PackedError("%s: %s.%s has %d records" % (path, node.struct, key, len(kids)))
                node, prefix, k = kids[index], "", after
                continue
            if index is None and any(other.startswith(key + ".") for other in ids):
                prefix, k = key + ".", after
                continue
            raise PackedError("%s: %s has no packed field %s" % (path, node.struct, key))
        raise PackedError("%s names no field" % path)

    def _value(self, row, expr):
        if row["kind"] == "record":
            child = self._record_of(row["struct"], expr)
            return child
        if row["kind"] == "special":
            raise PackedError("the special field %s is written by its call statement" % row["key"])
        return self._scalar_cells(row["kind"], expr)[0]

    def add_special(self, name, key, cells):
        """A special field's op on record `name` (a `calls` handler's writing)."""
        node = self.env.get(name)
        if node is None:
            raise PackedError("%s is no record built by an earlier statement" % name)
        ids = self.layout.ids.get(node.struct, {})
        if key not in ids:
            raise PackedError("%s has no special field %s" % (node.struct, key))
        node.ops.append((ids[key], cells))

    # -- statements

    def feed(self, line):
        """One statement line of an entry's builder (leading space ignored). A line that is no statement this
        packer reads is refused: the caller skips the builder's `def`, docstring, comments and `return`."""
        s = line.strip()
        found = _VAR_FLOATS.match(s)
        if found:
            inner = found.group(2).strip()
            self.floats[found.group(1)] = [self.float_of(x) for x in split_arguments(inner)] if inner else []
            return
        found = _VAR_NO_FLOATS.match(s)
        if found:
            self.floats[found.group(1)] = []
            return
        found = _VAR_RECORD.match(s)
        if found:
            self.env[found.group(1)] = self._construct(found.group(2), found.group(3))
            return
        if s.startswith("var "):
            raise PackedError("a declaration the packed form does not read: %s" % s[:120])
        found = _APPEND.match(s)
        if found:
            node, row, index = self._target(found.group(1))
            if not row["many"] or row["indexed"] or index is not None:
                raise PackedError("%s: %s is not an appended list" % (s[:120], row["key"]))
            value = self._value(row, found.group(2).strip())
            if isinstance(value, _Node):
                node.kids.setdefault(row["key"], []).append(value)
            node.ops.append((self.layout.ids[node.struct][row["key"]], value))
            return
        found = _ASSIGN.match(s)
        if found:
            node, row, index = self._target(found.group(1))
            value = self._value(row, found.group(2).strip())
            if row["indexed"]:
                if index is None:
                    raise PackedError("%s: %s is written by index" % (s[:120], row["key"]))
                if isinstance(value, _Node):
                    raise PackedError("%s: an indexed field holds scalars" % s[:120])
                value = cell_int(index) + value
            elif row["many"] or index is not None:
                raise PackedError("%s: %s is a list: append to it" % (s[:120], row["key"]))
            node.ops.append((self.layout.ids[node.struct][row["key"]], value))
            return
        found = _CALL.match(s)
        if found and found.group(1) in self.calls:
            self.calls[found.group(1)](self, split_arguments(found.group(2)))
            return
        raise PackedError("a statement the packed form does not read: %s" % s[:120])

    def _packed(self, node):
        if node.struct in self.layout.custom:
            return node.head
        out = [node.head]
        for fid, value in node.ops:
            out.append(cell_int(fid))
            out.append(self._packed(value) if isinstance(value, _Node) else value)
        out.append(END)
        return "".join(out)

    def record(self, name):
        """The packed record of the entry's root record `name`."""
        node = self.env.get(name)
        if node is None:
            raise PackedError("the entry built no record %s" % name)
        return self._packed(node)
