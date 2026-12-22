# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.digest(value)` OF ANY VALUE through the C library (lane misc-b2, 2026-12-07; Andrew: everything behind
the C interface): a scalar, a text, bytes, None, a list / tuple, a dict, a result object (its public fields under
"__class__") and arrays anywhere inside them, hashed EXACTLY as the Python package hashes them
(bindings/fitted_digest_door.mojo `digest_value_text`: the value's structure as field `value_` of a `Result`, walked by
rule 2 of `fitted_digest_text`, each leaf described as bindings/archive_npz_door.mojo `_npz_value` describes it, the
leaves in name order, then core/fitted_digest.mojo `fitted_digest_hex("Result", ...)`). An array alone keeps its own
path (core/runtime_fn_entry.mojo `runtime_digest_array`, the same bytes this walk gives an array leaf).

THE STRUCTURE TEXT (`structure`, lent at runtime address 1, its length int 1): ASCII, one node per value, written by
the adapter from its language's value (the template's one encoder; WIRING W-DIGEST of misc-b2-RESULT.md):
  N              None
  T / F          True / False (a bool, never an int)
  i<digits>;     an int, its decimal text (str(value): an optional '-', no leading zeros), any size
  f<16 hex>      a float, the 64 bits of its binary64, most significant first (no decimal text is ever read)
  s<hex>;        a str, the hex of its UTF-8 bytes (lone surrogates as 'surrogatepass' writes them)
  b<hex>;        bytes, the hex of its bytes
  l<n>;<n nodes> a list or a tuple (the walk hashes both alike)
  d<n>;<n x (key node, value node)>   a dict, its entries in iteration order; a result object as a dict whose first
                 key is "__class__" (its class name) then its public fields (Python's `_digest_result_fields`)
  a<k>;          item k of the array list `items` (runtime address 4: core/function_call.mojo's ARRAY LIST, any rank,
                 rank 0 a numpy scalar), described by its dtype, shape and C-order bytes, never copied
  B<k>;          item k as a BOOL array: lent as uint8 bytes 0 / 1 (the C ABI has no bool dtype), described "|b1"
                 as numpy's bool dtype.str (leftovers 2026-12-07)
  r<hex>;<n>;<n x (key node, value node)>   (lane core-admission, row 10) an OBJECT as the language holds it: its
                 class name's UTF-8 hex, then EVERY field (Python: a dict subclass's items, any other object's vars()).
                 The core applies the object rule: the dict "__class__" -> the name, then the fields whose key is a
                 text not starting with "_" (the adapter no longer chooses which fields count)
  a<k>; of an item whose dtype word is 16 (core/admission_array.mojo ADMIT_DTYPE_BOOL) is a BOOL array ("|b1"), so an
                 adapter lends a bool array with its own dtype word and never chooses node B (kept for older adapters)
  o<hex>;        any other value (a complex, an object with no fields): its class name's UTF-8 hex; refused by the
                 walk in Python's words when it is reached
THE WALK is Python's, step for step: a stack of (name, node, level) popped from its end; None inside a container is the
leaf `<name>.none` (True); an int of 64 or more bits is the leaf `<name>.bigint` (its decimal text); a scalar or an
array is a leaf; a list or tuple of scalars of ONE kind (texts, bytes, or numbers with bools) is one leaf (numpy's
array of it); any other list gives `<name>.len` and pushes `<name>[i]`; a dict gives `<name>.len` and pushes
`<name>{key}` / `<name>{#k}` (an int key); more than 8 levels, a key that is neither text nor int, and any other value
are refused in Python's words. Two leaves of one name hash the LAST one's value twice (Python's name -> index map).

CARE: once per call (the function is asked for one value, never in a loop of the product): the text is parsed once into
one node arena, the walk visits each node once, a leaf's bytes are built once (an array's are hashed in place, its
chunks in parallel by fitted_digest_hex). Serial by nature: one structure walk; the hash is the parallel part.
"""
from std.memory import bitcast
from std.builtin.sort import sort
from std.collections import Dict
from core.native_string import unsafe_string_from_utf8_cstr
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_unicode, archive_contiguous_strides
from core.fitted_digest import fitted_digest_hex
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_I8, MEMBER_U32
from core.member_schema_text import schema_parse_float

comptime DIGEST_NODE_NONE = 0
comptime DIGEST_NODE_BOOL = 1
comptime DIGEST_NODE_INT = 2
comptime DIGEST_NODE_FLOAT = 3
comptime DIGEST_NODE_STR = 4
comptime DIGEST_NODE_BYTES = 5
comptime DIGEST_NODE_LIST = 6
comptime DIGEST_NODE_DICT = 7
comptime DIGEST_NODE_ARRAY = 8
comptime DIGEST_NODE_OTHER = 9
#: bindings/fitted_digest_door.mojo _DIGEST_DEPTH
comptime DIGEST_VALUE_DEPTH = 8
#: 2**63 as decimal text: an int whose magnitude reaches it has 64 or more bits (Python's bit_length() > 63)
comptime _TWO_63 = "9223372036854775808"

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
#: core/admission_array.mojo ADMIT_DTYPE_BOOL (not imported: this leaf stays off the admission module's imports)
comptime _ADMIT_DTYPE_BOOL = 16


struct DigestNodes(Movable):
    """The parsed structure: per node its kind, `text` (an int's digits with its sign, a str's / bytes' raw bytes, a
    class name), `bits` (a float's binary64 bits, a bool's 0 / 1, an array's item index) and `kids` (a list's items;
    a dict's keys and values interleaved)."""
    var kind: List[Int]
    var text: List[List[UInt8]]
    var bits: List[UInt64]
    var kids: List[List[Int]]

    def __init__(out self):
        self.kind = List[Int]()
        self.text = List[List[UInt8]]()
        self.bits = List[UInt64]()
        self.kids = List[List[Int]]()

    def add(mut self, kind: Int, var text: List[UInt8], bits: UInt64) -> Int:
        self.kind.append(kind)
        self.text.append(text^)
        self.bits.append(bits)
        self.kids.append(List[Int]())
        return len(self.kind) - 1


struct _Cursor(Movable):
    var at: Int
    var end: Int
    var base: Int

    def __init__(out self, base: Int, length: Int):
        self.at = 0
        self.end = length
        self.base = base

    def byte(mut self) raises -> Int:
        if self.at >= self.end:
            raise Error("ValueError: digest(): the value's structure text ends early")
        var b = Int(_U8P(unsafe_from_address=self.base)[self.at])
        self.at += 1
        return b


def _hex_digit(c: Int) raises -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    if c >= 65 and c <= 70:
        return c - 55
    raise Error("ValueError: digest(): the value's structure text holds a byte that is not a hex digit")


def _count(mut cur: _Cursor) raises -> Int:
    """Decimal digits up to ';' (a count or an item index)."""
    var n = 0
    var seen = False
    while True:  # small-loop(the digits of one count)
        var c = cur.byte()
        if c == 59:
            break
        if c < 48 or c > 57 or n > 100000000000:
            raise Error("ValueError: digest(): the value's structure text holds a malformed count")
        n = n * 10 + (c - 48)
        seen = True
    if not seen:
        raise Error("ValueError: digest(): the value's structure text holds an empty count")
    return n


def _hex_bytes(mut cur: _Cursor) raises -> List[UInt8]:
    """Hex pairs up to ';'."""
    var out = List[UInt8]()
    while True:  # small-loop(the bytes of one text value)
        var c = cur.byte()
        if c == 59:
            break
        var low = _hex_digit(cur.byte())
        out.append(UInt8(_hex_digit(c) * 16 + low))
    return out^


def _parse(mut nodes: DigestNodes, mut cur: _Cursor, depth: Int) raises -> Int:
    """One node (and its children). The depth guard is the text's: the walk refuses past 8 levels in Python's words
    long before it."""
    if depth > 1000:
        raise Error("RecursionError: maximum recursion depth exceeded while describing a result for digest")
    var c = cur.byte()
    if c == 78:  # N
        return nodes.add(DIGEST_NODE_NONE, List[UInt8](), 0)
    if c == 84 or c == 70:  # T / F
        return nodes.add(DIGEST_NODE_BOOL, List[UInt8](), UInt64(1) if c == 84 else UInt64(0))
    if c == 105:  # i
        var digits = List[UInt8]()
        while True:  # small-loop(the digits of one int)
            var d = cur.byte()
            if d == 59:
                break
            if not ((d >= 48 and d <= 57) or (d == 45 and len(digits) == 0)):
                raise Error("ValueError: digest(): the value's structure text holds a malformed int")
            digits.append(UInt8(d))
        if len(digits) == 0 or (len(digits) == 1 and digits[0] == 45):
            raise Error("ValueError: digest(): the value's structure text holds an empty int")
        return nodes.add(DIGEST_NODE_INT, digits^, 0)
    if c == 102:  # f
        var bits = UInt64(0)
        for _ in range(16):  # small-loop(the 16 hex digits of one float)
            bits = (bits << 4) | UInt64(_hex_digit(cur.byte()))
        return nodes.add(DIGEST_NODE_FLOAT, List[UInt8](), bits)
    if c == 115 or c == 98 or c == 111:  # s / b / o
        var raw = _hex_bytes(cur)
        return nodes.add(DIGEST_NODE_STR if c == 115 else (DIGEST_NODE_BYTES if c == 98 else DIGEST_NODE_OTHER),
                         raw^, 0)
    if c == 97:  # a
        return nodes.add(DIGEST_NODE_ARRAY, List[UInt8](), UInt64(_count(cur)))
    if c == 66:  # B: a BOOL array (the adapter lends it as U8 bytes 0 / 1), described "|b1" as numpy's dtype.str
        var marker: List[UInt8] = [1]
        return nodes.add(DIGEST_NODE_ARRAY, marker^, UInt64(_count(cur)))
    if c == 114:  # r: a RECORD (an object): its class name, then EVERY field the language holds; the core keeps the
        # public ones (lane core-admission, row 10: Python's `_digest_parts` object rule, moved)
        return _parse_record(nodes, cur, depth)
    if c == 108 or c == 100:  # l / d
        var n = _count(cur)
        var node = nodes.add(DIGEST_NODE_LIST if c == 108 else DIGEST_NODE_DICT, List[UInt8](), 0)
        var kids = List[Int]()
        for _ in range(n if c == 108 else 2 * n):  # driver-loop: over one container's items (structure only)
            kids.append(_parse(nodes, cur, depth + 1))
        nodes.kids[node] = kids^
        return node
    raise Error("ValueError: digest(): the value's structure text holds an unknown node byte " + String(c))


def _parse_record(mut nodes: DigestNodes, mut cur: _Cursor, depth: Int) raises -> Int:
    """`r<hex class name>;<n>;<n x (key node, value node)>`: an object as the language holds it (Python: a dict
    subclass's items, or any other object's `vars()`, in their order). THE OBJECT RULE (python_capi `_digest_parts`,
    lane core-admission row 10; one rule for every adapter): the record is the dict whose first entry is "__class__" ->
    the class name, then each field whose key is a text not starting with "_", in the given order; every other field
    is parsed (the text is walked whole) and left out."""
    var class_name = _hex_bytes(cur)
    var n = _count(cur)
    var node = nodes.add(DIGEST_NODE_DICT, List[UInt8](), 0)
    var kids = List[Int]()
    var key_bytes: List[UInt8] = [95, 95, 99, 108, 97, 115, 115, 95, 95]  # "__class__"
    kids.append(nodes.add(DIGEST_NODE_STR, key_bytes^, 0))
    kids.append(nodes.add(DIGEST_NODE_STR, class_name^, 0))
    for _ in range(n):  # driver-loop: over one object's fields (structure only)
        var key = _parse(nodes, cur, depth + 1)
        var value = _parse(nodes, cur, depth + 1)
        if nodes.kind[key] == DIGEST_NODE_STR and not (len(nodes.text[key]) > 0 and nodes.text[key][0] == 95):  # '_'
            kids.append(key)
            kids.append(value)
    nodes.kids[node] = kids^
    return node


def _text_of(raw: List[UInt8]) -> String:
    """Raw UTF-8 bytes as a String (a name part, a bigint's digits, an error's class name)."""
    var copy = raw.copy()
    copy.append(0)
    var text = unsafe_string_from_utf8_cstr(copy.unsafe_ptr())
    _ = copy
    return text^


def _code_points_at(address: Int, n: Int) -> List[UInt32]:
    """The str's code points from its `n` UTF-8 bytes at `address` ('surrogatepass' sequences decode to their
    surrogate, as Python's str holds them). The adapter's bytes come from a str, so they are well formed. THE ONE
    DECODE of the structure walk's str leaves (`_code_points`) and of a TEXT array's values (`runtime_digest_texts`,
    read in place: audit lane w669a, was a copy of each value's bytes first)."""
    var raw = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var out = List[UInt32](capacity=n)
    var i = 0
    while i < n:  # small-loop(the bytes of one text)
        var c = Int(raw[i])
        if c < 0x80:
            out.append(UInt32(c))
            i += 1
            continue
        var extra = 1 if c < 0xE0 else (2 if c < 0xF0 else 3)
        var point = c & (0x1F if extra == 1 else (0x0F if extra == 2 else 0x07))
        for k in range(extra):  # small-loop(the continuation bytes of one code point)
            if i + 1 + k < n:
                point = (point << 6) | (Int(raw[i + 1 + k]) & 0x3F)
        out.append(UInt32(point))
        i += 1 + extra
    return out^


def _code_points(raw: List[UInt8]) -> List[UInt32]:
    """`_code_points_at` of a leaf's bytes."""
    var out = _code_points_at(Int(raw.unsafe_ptr()), len(raw))
    _ = len(raw)  # read through its address above
    return out^


def _against_two_63(digits: List[UInt8]) -> Int:
    """|value| compared with 2**63: -1 below, 0 equal, 1 above (the digits have no leading zeros: str(int))."""
    var first = 1 if len(digits) > 0 and digits[0] == 45 else 0
    var bound = String(_TWO_63)
    var b = bound.as_bytes()
    var n = len(digits) - first
    if n != len(b):
        return 1 if n > len(b) else -1
    for i in range(n):  # small-loop(the digits of one int)
        if digits[first + i] != b[i]:
            return 1 if digits[first + i] > b[i] else -1
    return 0


def _wide(digits: List[UInt8]) -> Bool:
    """Python's `value.bit_length() > 63`: |value| >= 2**63."""
    return _against_two_63(digits) >= 0


def _int64_of(digits: List[UInt8]) raises -> Int64:
    """PyLong_AsLongLong of the int: -2**63 .. 2**63 - 1, else refused in CPython's words."""
    var negative = len(digits) > 0 and digits[0] == 45
    var against = _against_two_63(digits)
    if against > 0 or (against == 0 and not negative):
        raise Error("OverflowError: Python int too large to convert to C long")
    if against == 0:
        return Int64(-9223372036854775807) - Int64(1)  # exactly -2**63
    var first = 1 if negative else 0
    var v = Int64(0)
    for i in range(first, len(digits)):  # small-loop(the digits of one int)
        v = v * 10 + Int64(Int(digits[i]) - 48)
    return -v if negative else v


def _float_of_int(digits: List[UInt8]) raises -> Float64:
    """float(int) (PyFloat_AsDouble of an int): correctly rounded; refused past the float range in CPython's words."""
    if not _wide(digits):
        return Float64(_int64_of(digits))  # an int64 converts with round-to-nearest-even, as CPython's does
    var parsed = schema_parse_float(_text_of(digits))
    if not parsed.ok or parsed.number - parsed.number != 0.0:
        raise Error("OverflowError: int too large to convert to float")
    return parsed.number


def _le(mut dst: List[UInt8], word: UInt64):
    for k in range(8):  # small-loop(the 8 bytes of one word)
        dst.append(UInt8((word >> UInt64(8 * k)) & UInt64(255)))


def _scalar_kind(nodes: DigestNodes, node: Int) -> Int:
    """`_digest_scalar`: 1 str, 2 bytes, 3 bool / int / float, 0 otherwise."""
    var k = nodes.kind[node]
    if k == DIGEST_NODE_STR:
        return 1
    if k == DIGEST_NODE_BYTES:
        return 2
    if k == DIGEST_NODE_BOOL or k == DIGEST_NODE_INT or k == DIGEST_NODE_FLOAT:
        return 3
    return 0


def _flat(nodes: DigestNodes, node: Int) -> Bool:
    """`_digest_flat`: every item a scalar of one kind (or none)."""
    var kind = 0
    for i in range(len(nodes.kids[node])):  # small-loop(the items of one list)
        var found = _scalar_kind(nodes, nodes.kids[node][i])
        if found == 0 or (kind != 0 and found != kind):
            return False
        kind = found
    return True


struct DigestItems(Movable):
    """The array list `items` (core/function_call.mojo's ARRAY LIST: n, then per item address, cols, dtype, the shape
    block [rank, extents...]): read once."""
    var address: List[Int]
    var dtype: List[Int]
    var shape: List[List[Int]]

    def __init__(out self, table: Int):
        self.address = List[Int]()
        self.dtype = List[Int]()
        self.shape = List[List[Int]]()
        if table == 0:
            return
        var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)
        for i in range(Int(w[0])):  # small-loop(the arrays inside one value)
            var item = 1 + 4 * i
            self.address.append(Int(w[item]))
            self.dtype.append(Int(w[item + 2]) & 255)
            var block = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(w[item + 3]))
            var dims = List[Int]()
            for axis in range(Int(block[0])):  # small-loop(the item's axes)
                dims.append(Int(block[1 + axis]))
            self.shape.append(dims^)


def _array_member(name: String, items: DigestItems, k: Int, boolean: Bool = False) raises -> NativeArchiveMember:
    """An array leaf: numpy's dtype.str, its shape (rank 0: a numpy scalar), its C-order bytes in place (the caller's
    view, row-major as lent: the call body copied a column-major array once). `boolean` (node `B<k>;`): a bool array
    lent as U8 bytes, described "|b1" as numpy's bool dtype.str (leftovers 2026-12-07, misc-b2 / audit-misc 10: it
    hashed "|u1" where Python hashes "|b1"); its bytes must be U8 0 / 1."""
    if k < 0 or k >= len(items.address):
        raise Error("ValueError: digest(): the value's structure names array " + String(k) + " of "
            + String(len(items.address)))
    var code = items.dtype[k]
    var word = String("")
    var width = 0
    if code == _ADMIT_DTYPE_BOOL:
        # lane core-admission (row 10): a BOOL item (core/admission_array.mojo ADMIT_DTYPE_BOOL 16, the dtype word an
        # adapter lends a bool array with): "|b1" by the item's own dtype, so no adapter picks node B
        word = String("|b1")
        width = 1
    elif boolean:
        if code != MEMBER_U8:
            raise Error("TypeError: digest(): a bool array (node B) is lent as uint8 bytes; array " + String(k)
                + " has dtype code " + String(code))
        word = String("|b1")
        width = 1
    elif code == MEMBER_F32:
        word = String("<f4")
        width = 4
    elif code == MEMBER_F64:
        word = String("<f8")
        width = 8
    elif code == MEMBER_I32:
        word = String("<i4")
        width = 4
    elif code == MEMBER_I64:
        word = String("<i8")
        width = 8
    elif code == MEMBER_U8:
        word = String("|u1")
        width = 1
    elif code == MEMBER_I8:
        # audit-misc: Python's archive member takes int8 and uint32 arrays as "<i1" / "<u4" (only "<u1" is renamed
        # "|u1": bindings/archive_npz_door.mojo `_npz_buffer`); they were refused here
        word = String("<i1")
        width = 1
    elif code == MEMBER_U32:
        word = String("<u4")
        width = 4
    else:
        raise Error("TypeError: digest(): an array of dtype code " + String(code) + " has no digest word")
    var count = 1
    for a in range(len(items.shape[k])):  # small-loop(the item's axes)
        count *= items.shape[k][a]
    var shape = items.shape[k].copy()
    if len(shape) == 0:
        # a 0-d array (a numpy scalar) is shape (1,) in the digest's C-order description, as Python's
        # (bindings/classical_archive_door.mojo `_archive_unpack_member` :316-317; `_npz_buffer` keeps it under
        # c_order) (audit-misc: misc-b2's doubt; it hashed shape ())
        shape.append(1)
    var strides = archive_contiguous_strides(shape, width, False)
    return NativeArchiveMember(name, word, shape^, strides^, items.address[k] if count > 0 else 0, count * width,
                               width, List[UInt8]())


def _one(name: String, dtype: String, width: Int, var bytes: List[UInt8]) -> NativeArchiveMember:
    """`_npz_scalar` with c_order: shape (1,)."""
    var shape: List[Int] = [1]
    return archive_owned(name, dtype, shape^, width, bytes^)


def _str_list_member(name: String, strings: List[List[UInt32]]) raises -> NativeArchiveMember:
    """`_npz_list` of a flat list of str: numpy's '<U<w>' array of its code points, shape (count,). THE ONE BODY of a
    list of str's digest member (audit lane w669a): the structure walk's flat list of str leaves (`_list_member`) and
    a list of str given as a TEXT array (`runtime_digest_texts`) both make it here, so the two cannot drift."""
    var shape: List[Int] = [len(strings)]
    var member = archive_unicode(name, strings)
    member.strides = archive_contiguous_strides(shape, member.width, False)
    member.shape = shape^
    return member^


def _list_member(name: String, nodes: DigestNodes, node: Int) raises -> NativeArchiveMember:
    """`_npz_list` of a flat list: one dtype for all of it."""
    ref kids = nodes.kids[node]
    var n = len(kids)
    var shape: List[Int] = [n]
    if n == 0:
        return archive_owned(name, "<f8", shape^, 8, List[UInt8]())
    var strs = 0
    var raw = 0
    var bools = 0
    var ints = 0
    var floats = 0
    for i in range(n):  # small-loop(one type word per leaf)
        var k = nodes.kind[kids[i]]
        if k == DIGEST_NODE_STR:
            strs += 1
        elif k == DIGEST_NODE_BYTES:
            raw += 1
        elif k == DIGEST_NODE_BOOL:
            bools += 1
            ints += 1
        elif k == DIGEST_NODE_INT:
            ints += 1
        elif k == DIGEST_NODE_FLOAT:
            floats += 1
    if strs == n:
        var strings = List[List[UInt32]](capacity=n)
        for i in range(n):  # small-loop(one code-point copy per text leaf)
            strings.append(_code_points(nodes.text[kids[i]]))
        return _str_list_member(name, strings)
    if raw == n:
        var width = 1
        for i in range(n):  # small-loop(the widest bytes leaf)
            width = max(width, len(nodes.text[kids[i]]))
        var bytes = List[UInt8](length=n * width, fill=0)
        for i in range(n):  # small-loop(one copy per bytes leaf, zero padded)
            ref t = nodes.text[kids[i]]
            for k in range(len(t)):  # small-loop(one bytes leaf)
                bytes[i * width + k] = t[k]
        return archive_owned(name, "|S" + String(width), shape^, width, bytes^)
    if bools == n:
        var bytes = List[UInt8](capacity=n)
        for i in range(n):  # small-loop(one truth byte per bool leaf)
            bytes.append(UInt8(nodes.bits[kids[i]]))
        return archive_owned(name, "|b1", shape^, 1, bytes^)
    if floats > 0 and ints + floats == n:
        var bytes = List[UInt8](capacity=n * 8)
        for i in range(n):  # small-loop(one double per numeric leaf)
            var at = kids[i]
            var k = nodes.kind[at]
            if k == DIGEST_NODE_FLOAT:
                _le(bytes, nodes.bits[at])
            elif k == DIGEST_NODE_BOOL:
                _le(bytes, bitcast[DType.uint64](Float64(1.0) if nodes.bits[at] != 0 else Float64(0.0)))
            else:
                _le(bytes, bitcast[DType.uint64](_float_of_int(nodes.text[at])))
        return archive_owned(name, "<f8", shape^, 8, bytes^)
    if ints == n:
        var bytes = List[UInt8](capacity=n * 8)
        for i in range(n):  # small-loop(one int64 word per integer leaf)
            var at = kids[i]
            if nodes.kind[at] == DIGEST_NODE_BOOL:
                _le(bytes, nodes.bits[at])
            else:
                _le(bytes, bitcast[DType.uint64](_int64_of(nodes.text[at])))
        return archive_owned(name, "<i8", shape^, 8, bytes^)
    raise Error("TypeError: mojolearn: cannot serialize a list of mixed kinds")


def _leaf_member(name: String, nodes: DigestNodes, node: Int, items: DigestItems) raises -> NativeArchiveMember:
    """`_npz_value(name, value, c_order=True)` of one leaf."""
    var k = nodes.kind[node]
    if k == DIGEST_NODE_ARRAY:
        return _array_member(name, items, Int(nodes.bits[node]), len(nodes.text[node]) > 0)
    if k == DIGEST_NODE_BOOL:
        var bytes = List[UInt8](length=1, fill=UInt8(nodes.bits[node]))
        return _one(name, "|b1", 1, bytes^)
    if k == DIGEST_NODE_INT:
        var bytes = List[UInt8]()
        _le(bytes, bitcast[DType.uint64](_int64_of(nodes.text[node])))
        return _one(name, "<i8", 8, bytes^)
    if k == DIGEST_NODE_FLOAT:
        var bytes = List[UInt8]()
        _le(bytes, nodes.bits[node])
        return _one(name, "<f8", 8, bytes^)
    if k == DIGEST_NODE_STR:
        var strings = List[List[UInt32]]()
        strings.append(_code_points(nodes.text[node]))
        return archive_unicode(name, strings)
    if k == DIGEST_NODE_BYTES:
        var width = max(len(nodes.text[node]), 1)
        var bytes = List[UInt8](length=width, fill=0)
        for i in range(len(nodes.text[node])):  # small-loop(one bytes value)
            bytes[i] = nodes.text[node][i]
        return _one(name, "|S" + String(width), width, bytes^)
    return _list_member(name, nodes, node)


def runtime_digest_texts(data: Int, count: Int, limit: Int) raises -> String:
    """THE TEXT DIGEST (lane w669, task L2 (B)): `mojolearn.digest(list_of_str)` of a list of str given as a TEXT
    array (`count` values, each value's UTF-8 followed by one NUL: every language's list of str where an array goes;
    core/runtime_fn_entry.mojo RUNTIME_OP_DIGEST), the SAME 64 hex digits the structure walk above gives the same list
    (a flat list of str is ONE leaf `value_`, numpy's str array of it: `_list_member`), so Python's digest of a list,
    which travels as its structure, and every other language's, which travels as a TEXT array, agree.

    What is hashed, in this order (core/fitted_digest.mojo, a `Result` of the one field `value_`): the dtype word
    '<U<w>' (w the most code points of any value, at least 1), the shape (count,) (a list of str has one axis however
    the language holds it), then each value's code points as little-endian uint32, zero padded to w (numpy's layout).
    So the count, each value's length and its characters all enter: ["a", "bb"] ('<U2': a 0 b b) and ["ab", "b"]
    ('<U2': a b b 0) differ, and two equal lists give one digest in every language. An empty list is numpy's empty
    float64 array (Python's np.array([])), as the walk hashes it.

    One pass over the bytes cuts the values (serial by nature: value k starts after value k - 1's NUL; a rank-1 TEXT
    array carries no byte count) and decodes each value's code points once, in place (`_code_points_at`); the member is
    made by the ONE body the structure walk's flat list of str uses (`_str_list_member`); the hash is the parallel
    part. `limit` >= 0 (a rank-2 [values, bytes] array) bounds the read: fewer values in its bytes are refused. The
    bytes are already valid UTF-8: core/function_call.mojo `_text_arrays_valid` checks every TEXT array of a call once
    where it enters (a missing value's or a no-str value's mark, 0xFF / 0xFE, is refused there in words), so nothing
    is checked again here (audit lane w669a: was a second UTF-8 pass over the bytes, and a copy of each value's bytes
    before its decode). Once per call."""
    var name = String("value_")
    var members = List[NativeArchiveMember]()
    if count <= 0:
        var shape: List[Int] = [0]
        members.append(archive_owned(name, "<f8", shape^, 8, List[UInt8]()))
        return fitted_digest_hex(String("Result"), members)
    var src = _U8P(unsafe_from_address=data)
    var bound = limit if limit >= 0 else Int.MAX
    var strings = List[List[UInt32]](capacity=count)
    var at = 0
    for _ in range(count):  # serial by nature: value k starts after value k - 1's NUL
        var start = at
        while at < bound and src[at] != 0:  # this value's bytes
            at += 1
        if at >= bound:
            raise Error("ValueError: digest(): value is a TEXT array of " + String(count) + " values whose "
                + String(limit) + " bytes hold fewer NUL-ended values")
        strings.append(_code_points_at(data + start, at - start))
        at += 1
    members.append(_str_list_member(name, strings))
    return fitted_digest_hex(String("Result"), members)


def runtime_digest_value(structure: Int, length: Int, items_table: Int) raises -> String:
    """`mojolearn.digest(value)` of the value the structure text describes (module note): 64 lower-case hex digits."""
    var nodes = DigestNodes()
    var cur = _Cursor(structure, length)
    var root = _parse(nodes, cur, 0)
    if cur.at != cur.end:
        raise Error("ValueError: digest(): the value's structure text has bytes after its value")
    var items = DigestItems(items_table)
    # the leaves (name, node, how: 0 the node itself, 1 a `.len` count, 2 `.none`, 3 `.bigint`), in the walk's order
    var leaf_names = List[String]()
    var leaf_nodes = List[Int]()
    var leaf_how = List[Int]()
    var work_names = List[String]()
    var work_nodes = List[Int]()
    var work_levels = List[Int]()
    if nodes.kind[root] != DIGEST_NODE_NONE:  # Result.value_ = None is not a fitted field (no leaf)
        work_names.append(String("value_"))
        work_nodes.append(root)
        work_levels.append(0)
    while len(work_names) > 0:  # driver-loop: over the value's containers and leaves (structure only)
        var name = work_names.pop()
        var node = work_nodes.pop()
        var level = work_levels.pop()
        var k = nodes.kind[node]
        if k == DIGEST_NODE_NONE:
            leaf_names.append(name + ".none")
            leaf_nodes.append(node)
            leaf_how.append(2)
            continue
        if k == DIGEST_NODE_INT and _wide(nodes.text[node]):
            leaf_names.append(name + ".bigint")
            leaf_nodes.append(node)
            leaf_how.append(3)
            continue
        if k == DIGEST_NODE_ARRAY or _scalar_kind(nodes, node) != 0:
            leaf_names.append(name)
            leaf_nodes.append(node)
            leaf_how.append(0)
            continue
        if k == DIGEST_NODE_LIST:
            if _flat(nodes, node):
                leaf_names.append(name)
                leaf_nodes.append(node)
                leaf_how.append(0)
                continue
            if level >= DIGEST_VALUE_DEPTH:
                raise Error("AttributeError: Result.digest_ is not available: field '" + name
                    + "' nests containers deeper than " + String(DIGEST_VALUE_DEPTH) + " levels")
            leaf_names.append(name + ".len")
            leaf_nodes.append(node)
            leaf_how.append(1)
            for i in range(len(nodes.kids[node])):  # driver-loop: over one sequence's items
                work_names.append(name + "[" + String(i) + "]")
                work_nodes.append(nodes.kids[node][i])
                work_levels.append(level + 1)
            continue
        if k == DIGEST_NODE_DICT:
            if level >= DIGEST_VALUE_DEPTH:
                raise Error("AttributeError: Result.digest_ is not available: field '" + name
                    + "' nests containers deeper than " + String(DIGEST_VALUE_DEPTH) + " levels")
            leaf_names.append(name + ".len")
            leaf_nodes.append(node)
            leaf_how.append(1)
            var entries = len(nodes.kids[node]) // 2
            for i in range(entries):  # driver-loop: over one mapping's entries
                var key = nodes.kids[node][2 * i]
                var key_kind = nodes.kind[key]
                if key_kind == DIGEST_NODE_INT:
                    # an int key: '#' and its decimal text (Python's String(Int(py=key)): an int64)
                    work_names.append(name + "{#" + String(_int64_of(nodes.text[key])) + "}")
                elif key_kind == DIGEST_NODE_STR:
                    work_names.append(name + "{" + _text_of(nodes.text[key]) + "}")
                else:
                    raise Error("AttributeError: Result.digest_ is not available: field '" + name
                        + "' is a dictionary with keys that are not text or integers")
                work_nodes.append(nodes.kids[node][2 * i + 1])
                work_levels.append(level + 1)
            continue
        var class_name = _text_of(nodes.text[node]) if k == DIGEST_NODE_OTHER else String("object")
        raise Error("AttributeError: Result.digest_ is not available yet: field '" + name + "' holds a " + class_name
            + ", which has no canonical bytes")
    # name order, as Python's walk orders them (bindings/fitted_digest_door.mojo: a name -> index Dict, so a name given
    # twice is the LAST leaf's value each time, and `sort` of the names, the same std sort): one lookup per leaf
    var place = Dict[String, Int]()
    for i in range(len(leaf_names)):  # driver-loop: over the described leaves (name index)
        place[leaf_names[i]] = i
    var names = leaf_names.copy()
    sort(names)
    var members = List[NativeArchiveMember](capacity=len(names))
    for name in names:  # driver-loop: over the leaves in name order, each described once
        var last = place[name]
        var node = leaf_nodes[last]
        var how = leaf_how[last]
        if how == 1:
            var bytes = List[UInt8]()
            var count = len(nodes.kids[node]) if nodes.kind[node] == DIGEST_NODE_LIST else len(nodes.kids[node]) // 2
            _le(bytes, UInt64(count))
            members.append(_one(name, "<i8", 8, bytes^))
        elif how == 2:
            var bytes = List[UInt8](length=1, fill=UInt8(1))
            members.append(_one(name, "|b1", 1, bytes^))
        elif how == 3:
            var strings = List[List[UInt32]]()
            strings.append(_code_points(nodes.text[node]))
            members.append(archive_unicode(name, strings))
        else:
            members.append(_leaf_member(name, nodes, node, items))
    var hex = fitted_digest_hex(String("Result"), members)
    _ = items  # the array leaves' bytes are read in place up to here (the caller keeps them alive)
    _ = members
    return hex^
