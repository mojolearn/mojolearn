# SPDX-License-Identifier: Apache-2.0
"""PACKED ROWS, the reader (lane w55-schema-tables, 2026-12-13). The writer is tools/ops/packed_rows.py; the two are
one pair and change together (PACKED_ROWS_FORMAT is its FORMAT).

WHY. The generated tables (the estimator schema, the function schema, the verify lanes) were CODE that built each
entry one statement at a time: about 220,000 lines compiled into up to 22 library units. A packed table is DATA: each
entry is one string constant (a ROW) beside a POOL of what several rows share, and a decoder reads a row once, at the
entry's first use, into the same structures the callers read before.

THE FORMAT (version 1). A packed text is a sequence of CELLS. Every byte outside a text's payload is ASCII. A cell is
one tag byte and its payload:

    i<digits>;      an integer (64-bit, signed): optional "-", decimal digits, ";"            i-12;
    d<digits>;      a float64 whose value is that integer (exact: integral, at most 2**53)   d4;
    x<16 hex>       a float64 by its IEEE-754 bits, most significant digit first, lower
                    case, exactly 16 digits, no end mark                                     x3fe0000000000000
    s<n>:<bytes>    a text: its UTF-8 byte count in decimal, ":", then exactly n bytes       s3:fit
    h<n>:<hex>      bytes: the byte count in decimal, ":", then 2n lower-case hex digits     h2:00ff
    t<offset>;      a POOL REFERENCE: the cell (or cells) at byte `offset` of the pool       t1840;
    .               the END mark of a record

A flag is an integer cell (0 / 1). A counted list is a count cell then its elements (`next_floats`, `next_ints`,
`next_texts`). What a sequence of cells MEANS is its decoder's business (the estimator schema's:
core/member_schema_decode.mojo, generated from the same layout as its rows by tools/ops/packed_rows.py `Layout`).

THE POOL. `next_text` takes a text written in place (`s`) or by reference (`t`: the `s` cell at that offset of the
pool); `next_pooled` gives a reader placed on a pool entry of several cells (whose own text cells may be references).
A reference read as a text names an `s` cell, never another reference: one step, no recursion.

WHAT A READER HOLDS. Four addresses and lengths as plain words (`PackedText`: the row and its pool, both string
constants of the library that holds the table, alive while that library is loaded) and its place. No allocation, no
state: a second binary compiling this module holds nothing of it. The words cross a split library's unit entry as
they are (a unit answers "the row of entry E" with its PackedText; the asker decodes it with its own decoder).

COST. A row is read ONCE per entry per binary (the estimator schema: core/member_schema_cache.mojo keeps what the
decoder built). Every read checks its bounds and its tag and refuses a malformed row in words: a row written for
another reader never reads outside its bytes. Imports no family."""
from std.memory import bitcast

#: The format's version (tools/ops/packed_rows.py FORMAT).
comptime PACKED_ROWS_FORMAT = 1

comptime _WORDS = "mojolearn core: packed rows: "
comptime _ByteP = MutPointer[UInt8, MutUntrackedOrigin]

comptime _TAG_INT = 105      # i
comptime _TAG_WHOLE = 100    # d
comptime _TAG_BITS = 120     # x
comptime _TAG_TEXT = 115     # s
comptime _TAG_BYTES = 104    # h
comptime _TAG_POOL = 116     # t
comptime _TAG_END = 46       # .
comptime _END_NUMBER = 59    # ;
comptime _END_COUNT = 58     # :
comptime _MINUS = 45


struct PackedText(ImplicitlyCopyable, Movable):
    """One packed entry: the address and byte count of its row, and of the pool its references read."""
    var data: Int
    var size: Int
    var pool: Int
    var pool_size: Int

    def __init__(out self, data: Int, size: Int, pool: Int, pool_size: Int):
        self.data = data
        self.size = size
        self.pool = pool
        self.pool_size = pool_size


def packed_text(row: StaticString, pool: StaticString) -> PackedText:
    """The entry whose row and pool are these two string constants (a generated table's)."""
    return PackedText(Int(row.unsafe_ptr()), row.byte_length(), Int(pool.unsafe_ptr()), pool.byte_length())


def packed_chunk_into(mut bytes: List[UInt8], chunk: StaticString):
    """Append one chunk of a row that was written as several string constants (tools/ops/packed_rows.py
    `mojo_literal_chunks`: a row too long for one literal) to `bytes`. The table's module joins a row's chunks in
    order at the row's first use, then reads `PackedText(Int(bytes.unsafe_ptr()), len(bytes), pool, pool_size)`
    while it keeps `bytes` alive (name it again after the last read: a List is freed at its last named use)."""
    var n = chunk.byte_length()
    var p = chunk.unsafe_ptr()
    for k in range(n):  # small-loop(the bytes of one chunk, once per joined row)
        bytes.append(p[k])


@always_inline
def _hex_digit(c: Int) -> Int:
    """A lower-case hex digit's value, -1 for any other byte."""
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    return -1


struct PackedReader(ImplicitlyCopyable, Movable):
    """A place in a packed text (module note). `at` moves forward with every cell taken."""
    var data: Int
    var size: Int
    var at: Int
    var pool: Int
    var pool_size: Int

    def __init__(out self, text: PackedText):
        self.data = text.data
        self.size = text.size
        self.at = 0
        self.pool = text.pool
        self.pool_size = text.pool_size

    def __init__(out self, data: Int, size: Int, at: Int, pool: Int, pool_size: Int):
        self.data = data
        self.size = size
        self.at = at
        self.pool = pool
        self.pool_size = pool_size

    def _refusal(self, what: String) -> Error:
        return Error(_WORDS + what + " at byte " + String(self.at) + " of " + String(self.size))

    @always_inline
    def _tag(self) -> Int:
        """The tag byte at the reader's place, -1 past the end."""
        if self.at < 0 or self.at >= self.size:
            return -1
        return Int(_ByteP(unsafe_from_address=self.data)[unsafe_offset=self.at])

    def _take(mut self, tag: Int, what: String) raises:
        if self._tag() != tag:
            raise self._refusal("expected " + what)
        self.at += 1

    def _number(mut self, stop: Int) raises -> Int:
        """The decimal number at the reader's place, ended by the byte `stop` (taken too)."""
        var p = _ByteP(unsafe_from_address=self.data)
        var k = self.at
        var negative = False
        if k < self.size and Int(p[unsafe_offset=k]) == _MINUS:
            negative = True
            k += 1
        var value = 0
        var digits = 0
        while k < self.size:  # small-loop(the digits of one number: at most 19)
            var c = Int(p[unsafe_offset=k])
            if c < 48 or c > 57:
                break
            # (a negative number is built downward, so -2^63, which has no positive Int, is read exactly)
            value = value * 10 - (c - 48) if negative else value * 10 + (c - 48)
            digits += 1
            k += 1
        if digits == 0 or digits > 19 or k >= self.size or Int(p[unsafe_offset=k]) != stop:
            raise self._refusal("a number is not ended")
        self.at = k + 1
        return value

    def at_end(self) raises -> Bool:
        """Whether the next cell is a record's END mark (not taken). A text with no cell left is refused: every
        record ends with its mark."""
        var tag = self._tag()
        if tag < 0:
            raise self._refusal("a record has no end mark")
        return tag == _TAG_END

    def skip_end(mut self) raises:
        """Take a record's END mark."""
        self._take(_TAG_END, "the end mark")

    def next_int(mut self) raises -> Int:
        self._take(_TAG_INT, "an integer cell")
        return self._number(_END_NUMBER)

    def next_flag(mut self) raises -> Bool:
        var value = self.next_int()
        if value != 0 and value != 1:
            raise self._refusal("a flag is 0 or 1")
        return value == 1

    def next_float(mut self) raises -> Float64:
        var tag = self._tag()
        if tag == _TAG_WHOLE:
            self.at += 1
            return Float64(self._number(_END_NUMBER))
        if tag != _TAG_BITS:
            raise self._refusal("expected a float cell")
        if self.at + 17 > self.size:
            raise self._refusal("a float's bits are 16 hex digits")
        var p = _ByteP(unsafe_from_address=self.data)
        var word = UInt64(0)
        for k in range(16):  # small-loop(the 16 hex digits of one float64)
            var digit = _hex_digit(Int(p[unsafe_offset=self.at + 1 + k]))
            if digit < 0:
                raise self._refusal("a float's bits are 16 hex digits")
            word = (word << UInt64(4)) | UInt64(digit)
        self.at += 17
        return bitcast[DType.float64](word)

    def next_pooled(mut self) raises -> PackedReader:
        """The reader of the pool entry a reference cell names (its own pool the same)."""
        self._take(_TAG_POOL, "a pool reference")
        var offset = self._number(_END_NUMBER)
        if offset < 0 or offset >= self.pool_size:
            raise self._refusal("a pool reference outside the pool")
        return PackedReader(self.pool, self.pool_size, offset, self.pool, self.pool_size)

    def _text_here(mut self) raises -> String:
        """The text of the `s` cell at the reader's place."""
        self._take(_TAG_TEXT, "a text cell")
        var n = self._number(_END_COUNT)
        if n < 0 or self.at + n > self.size:
            raise self._refusal("a text runs past the end")
        var start = self.at
        self.at += n
        if n == 0:
            return String("")
        var src = _ByteP(unsafe_from_address=self.data)
        return String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src.unsafe_offset(start), length=n)))

    def next_text(mut self) raises -> String:
        """A text, written in place or by reference into the pool (one step: module note, THE POOL)."""
        if self._tag() == _TAG_POOL:
            var entry = self.next_pooled()
            return entry._text_here()
        return self._text_here()

    def next_bytes(mut self) raises -> List[UInt8]:
        self._take(_TAG_BYTES, "a bytes cell")
        var n = self._number(_END_COUNT)
        if n < 0 or self.at + 2 * n > self.size:
            raise self._refusal("bytes run past the end")
        var p = _ByteP(unsafe_from_address=self.data)
        var bytes = List[UInt8](capacity=max(n, 1))
        for k in range(n):  # small-loop(the bytes of one cell, once per entry per binary)
            var high = _hex_digit(Int(p[unsafe_offset=self.at + 2 * k]))
            var low = _hex_digit(Int(p[unsafe_offset=self.at + 2 * k + 1]))
            if high < 0 or low < 0:
                raise self._refusal("bytes are lower-case hex digits")
            bytes.append(UInt8(high * 16 + low))
        self.at += 2 * n
        return bytes^

    def _count(mut self) raises -> Int:
        """A counted list's count: no more elements than the bytes left (each cell is at least one byte)."""
        var n = self.next_int()
        if n < 0 or n > self.size - self.at:
            raise self._refusal("a list's count runs past the end")
        return n

    def next_floats(mut self) raises -> List[Float64]:
        var n = self._count()
        var values = List[Float64](capacity=max(n, 1))
        for _ in range(n):  # small-loop(one counted list, once per entry per binary)
            values.append(self.next_float())
        return values^

    def next_ints(mut self) raises -> List[Int]:
        var n = self._count()
        var values = List[Int](capacity=max(n, 1))
        for _ in range(n):  # small-loop(one counted list, once per entry per binary)
            values.append(self.next_int())
        return values^

    def next_texts(mut self) raises -> List[String]:
        var n = self._count()
        var values = List[String](capacity=max(n, 1))
        for _ in range(n):  # small-loop(one counted list, once per entry per binary)
            values.append(self.next_text())
        return values^
