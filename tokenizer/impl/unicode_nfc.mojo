# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NFC IN THE CORE (lane lm3b, 2026-12-07): Unicode Normalization Form C of UAX #15, the normalization
`models.Tokenizer.encode` applies when its tokenizer.json names an NFC normalizer (bindings/mojolearn/models/
tokenizer.py; the Python door calls `unicodedata.normalize("NFC", text)`, bindings/tokenizer_public_native_door.mojo
`_vocab_encode`). The C library has no Python, so the core normalizes here.

THE DATA is generated, never written by hand: tokenizer/tools/gen_unicode_nfc.py writes
tokenizer/impl/unicode_nfc_generated.mojo (untracked) from Python's `unicodedata` at the version the tokenizer pins
(`UNICODE_VERSION_PINNED`, tokenizer/impl/unicode_class.mojo): the canonical combining classes and the one-step
canonical decompositions with the primary-composite flag. `nfc_tables` parses that text ONCE (per tokenizer load: the
record keeps the tables) and refuses a generated file of another version. Hangul syllables are algorithmic.

THE ALGORITHM (UAX #15 section 3 and the Unicode reference composer): full canonical decomposition (recursive, Hangul
by arithmetic), canonical ordering (a stable sort of each run of nonzero combining classes), canonical composition
(a mark composes with the last starter unless blocked: the reference `lastClass < chClass or lastClass == 0` test,
with a leading non-starter treated as blocked).

Cost (AGENTS.md "Care"): an ASCII text (every byte < 0x80) is already NFC and is not touched: the caller keeps its
bytes (one scan). Otherwise one decode, one decomposition pass, one ordering pass and one composition pass over the
text's code points, each a dictionary lookup per code point: the same order of work as CPython's normalizer. Serial by
nature: composition reads the starter the scan before it left.
"""
from tokenizer.impl.unicode_class import UNICODE_VERSION_PINNED
from tokenizer.impl.unicode_nfc_generated import UNICODE_NFC_TEXT, UNICODE_NFC_VERSION

comptime _S_BASE = 0xAC00
comptime _L_BASE = 0x1100
comptime _V_BASE = 0x1161
comptime _T_BASE = 0x11A7
comptime _L_COUNT = 19
comptime _V_COUNT = 21
comptime _T_COUNT = 28
comptime _N_COUNT = _V_COUNT * _T_COUNT
comptime _S_COUNT = _L_COUNT * _N_COUNT


struct NfcTables(Copyable, Movable, Defaultable):
    """The parsed tables: combining class by code point (nonzero only), the one-step canonical decomposition of each
    code point that has one, and the primary composite of each composing pair (key `(a << 21) | b`)."""
    var ccc: Dict[Int, Int]
    var decomposition: Dict[Int, List[Int]]
    var composite: Dict[Int, Int]
    var loaded: Bool

    def __init__(out self):
        self.ccc = Dict[Int, Int]()
        self.decomposition = Dict[Int, List[Int]]()
        self.composite = Dict[Int, Int]()
        self.loaded = False


def _hex_value(text: String, begin: Int, end: Int) raises -> Int:
    var b = text.as_bytes()
    var value = 0
    for i in range(begin, end):  # small-loop(the hex digits of one table field)
        var c = Int(b[i])
        var digit: Int
        if c >= 48 and c <= 57:
            digit = c - 48
        elif c >= 65 and c <= 70:
            digit = c - 55
        elif c >= 97 and c <= 102:
            digit = c - 87
        else:
            raise Error("RuntimeError: tokenizer/impl/unicode_nfc_generated.mojo: a malformed hex field")
        value = value * 16 + digit
    return value


def _dec_value(text: String, begin: Int, end: Int) raises -> Int:
    var b = text.as_bytes()
    var value = 0
    for i in range(begin, end):  # small-loop(the digits of one table field)
        var c = Int(b[i])
        if c < 48 or c > 57:
            raise Error("RuntimeError: tokenizer/impl/unicode_nfc_generated.mojo: a malformed class field")
        value = value * 10 + (c - 48)
    return value


def nfc_tables() raises -> NfcTables:
    """The generated tables parsed (once per tokenizer load; the caller keeps them)."""
    if String(UNICODE_NFC_VERSION) != String(UNICODE_VERSION_PINNED):
        raise Error("RuntimeError: NFC tables: tokenizer/impl/unicode_nfc_generated.mojo is unicodedata "
                    + String(UNICODE_NFC_VERSION) + ", the tokenizer pins " + String(UNICODE_VERSION_PINNED)
                    + "; run tokenizer/tools/gen_unicode_table.sh")
    var t = NfcTables()
    var text = String(UNICODE_NFC_TEXT)
    var b = text.as_bytes()
    var n = len(b)
    var line = 0
    while line < n:  # small-loop(the table's lines, once per tokenizer load)
        var stop = line
        while stop < n and b[stop] != 10:  # small-loop(the bytes of one line)
            stop += 1
        if stop > line and b[line] != 35:  # not the '#' header
            # the TAB-separated fields after the tag
            var fields = List[Int]()  # field starts
            var ends = List[Int]()
            var at = line + 2
            var start = at
            while at <= stop:  # small-loop(the fields of one line)
                if at == stop or b[at] == 9:
                    fields.append(start)
                    ends.append(at)
                    start = at + 1
                at += 1
            if b[line] == 67 and len(fields) == 3:  # 'C' first last ccc
                var first = _hex_value(text, fields[0], ends[0])
                var last = _hex_value(text, fields[1], ends[1])
                var ccc = _dec_value(text, fields[2], ends[2])
                for cp in range(first, last + 1):  # small-loop(one combining-class range)
                    t.ccc[cp] = ccc
            elif b[line] == 68 and len(fields) == 3:  # 'D' cp parts flag
                var cp = _hex_value(text, fields[0], ends[0])
                var parts = List[Int]()
                var p = fields[1]
                var q = p
                while q <= ends[1]:  # small-loop(the code points of one decomposition)
                    if q == ends[1] or b[q] == 32:
                        if q > p:
                            parts.append(_hex_value(text, p, q))
                        p = q + 1
                    q += 1
                if _dec_value(text, fields[2], ends[2]) == 1 and len(parts) == 2:
                    t.composite[(parts[0] << 21) | parts[1]] = cp
                t.decomposition[cp] = parts^
            else:
                raise Error("RuntimeError: tokenizer/impl/unicode_nfc_generated.mojo: a malformed line")
        line = stop + 1
    t.loaded = True
    return t^


@always_inline
def _class(t: NfcTables, cp: Int) -> Int:
    if cp < 0x300:
        return 0
    var found = t.ccc.get(cp)
    if found:
        return found.value()
    return 0


def _decompose_into(t: NfcTables, cp: Int, mut dst: List[Int]) raises:
    """The full canonical decomposition of one code point (recursive; Hangul by arithmetic). The table's parts are
    read in place (audit-lm: `Dict.get` returned an Optional COPY of the parts list and the old code copied it once
    more: two list allocations per decomposable code point of the text)."""
    if cp >= _S_BASE and cp < _S_BASE + _S_COUNT:
        var s = cp - _S_BASE
        dst.append(_L_BASE + s // _N_COUNT)
        dst.append(_V_BASE + (s % _N_COUNT) // _T_COUNT)
        var tail = s % _T_COUNT
        if tail != 0:
            dst.append(_T_BASE + tail)
        return
    if cp < 0xC0:
        dst.append(cp)
        return
    if cp not in t.decomposition:
        dst.append(cp)
        return
    ref parts = t.decomposition[cp]
    for i in range(len(parts)):  # small-loop(one code point's decomposition: at most a few)
        _decompose_into(t, parts[i], dst)


def _compose(t: NfcTables, a: Int, b: Int) -> Int:
    """The primary composite of the pair, or -1 (Hangul L+V and LV+T by arithmetic)."""
    if a >= _L_BASE and a < _L_BASE + _L_COUNT and b >= _V_BASE and b < _V_BASE + _V_COUNT:
        return _S_BASE + ((a - _L_BASE) * _V_COUNT + (b - _V_BASE)) * _T_COUNT
    if (a >= _S_BASE and a < _S_BASE + _S_COUNT and (a - _S_BASE) % _T_COUNT == 0
            and b > _T_BASE and b < _T_BASE + _T_COUNT):
        return a + (b - _T_BASE)
    var found = t.composite.get((a << 21) | b)
    if found:
        return found.value()
    return -1


def _utf8_decode(src: Span[UInt8, _], mut cps: List[Int]) raises:
    var n = len(src)
    var i = 0
    while i < n:  # small-loop(the bytes of one text: one decode pass)
        var c = Int(src[i])
        var cp = 0
        var need = 0
        if c < 0x80:
            cp = c
        elif c >= 0xC2 and c <= 0xDF:
            cp = c & 0x1F
            need = 1
        elif c >= 0xE0 and c <= 0xEF:
            cp = c & 0x0F
            need = 2
        elif c >= 0xF0 and c <= 0xF4:
            cp = c & 0x07
            need = 3
        else:
            raise Error("ValueError: tokenizer text is not valid UTF-8 (byte " + String(i) + ")")
        if need > 0 and i + need >= n:
            raise Error("ValueError: tokenizer text is not valid UTF-8 (byte " + String(i) + ")")
        for k in range(need):  # small-loop(the continuation bytes of one code point)
            var cc = Int(src[i + 1 + k])
            if (cc & 0xC0) != 0x80:
                raise Error("ValueError: tokenizer text is not valid UTF-8 (byte " + String(i + 1 + k) + ")")
            cp = (cp << 6) | (cc & 0x3F)
        cps.append(cp)
        i += 1 + need


def _utf8_append(mut dst: List[UInt8], cp: Int):
    if cp < 0x80:
        dst.append(UInt8(cp))
    elif cp < 0x800:
        dst.append(UInt8(0xC0 | (cp >> 6)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        dst.append(UInt8(0xE0 | (cp >> 12)))
        dst.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        dst.append(UInt8(0xF0 | (cp >> 18)))
        dst.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        dst.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))


def nfc_is_ascii(src: Span[UInt8, _]) -> Bool:
    """An ASCII text is its own NFC (the caller then keeps its bytes)."""
    for i in range(len(src)):  # small-loop(one scan of the text)
        if src[i] >= 0x80:
            return False
    return True


def nfc_normalize(t: NfcTables, src: Span[UInt8, _]) raises -> List[UInt8]:
    """`unicodedata.normalize("NFC", text)` of a UTF-8 text, as UTF-8 bytes."""
    var cps = List[Int](capacity=len(src))
    _utf8_decode(src, cps)
    # 1. full canonical decomposition
    var d = List[Int](capacity=len(cps) + 8)
    for i in range(len(cps)):  # small-loop(the text's code points: one decomposition pass)
        _decompose_into(t, cps[i], d)
    # 2. canonical ordering: a stable insertion sort inside each run of nonzero classes
    var classes = List[Int](capacity=len(d))
    for i in range(len(d)):  # small-loop(the decomposed code points)
        classes.append(_class(t, d[i]))
    for i in range(1, len(d)):  # small-loop(the decomposed code points: the ordering pass)
        var cc = classes[i]
        if cc == 0:
            continue
        var j = i
        while j > 0 and classes[j - 1] > cc:  # small-loop(the marks before one mark in its run)
            var held = d[j]
            d[j] = d[j - 1]
            d[j - 1] = held
            classes[j] = classes[j - 1]
            classes[j - 1] = cc
            j -= 1
    # 3. canonical composition (the Unicode reference composer)
    var dst = List[UInt8](capacity=len(src))
    if len(d) == 0:
        return dst^
    var starter_pos = 0
    var starter = d[0]
    var last_class = classes[0]
    if last_class != 0:
        last_class = 256  # a leading non-starter blocks every composition with it
    var kept = 1
    for i in range(1, len(d)):  # small-loop(the ordered code points: the composition pass)
        var ch = d[i]
        var ch_class = classes[i]
        var made = _compose(t, starter, ch)
        if made >= 0 and (last_class < ch_class or last_class == 0):
            d[starter_pos] = made
            starter = made
        else:
            if ch_class == 0:
                starter_pos = kept
                starter = ch
            last_class = ch_class
            d[kept] = ch
            kept += 1
    for i in range(kept):  # small-loop(the composed code points: one encode pass)
        _utf8_append(dst, d[i])
    return dst^
