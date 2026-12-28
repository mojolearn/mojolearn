# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A host name's IDNA 2003 ASCII form, in the core (CPython socket's query semantics: RFC 3490 ToASCII with
AllowUnassigned true and UseSTD3ASCIIRules false, RFC 3491 nameprep, RFC 3492 Punycode).

Lane caps-behind-c (2026-12-10): the old package encoded a host before resolving it (e8b04101e1^
bindings/native_idna_door.mojo `idna_encode`, called by bindings/native_transport_door.mojo `_transport_host` for
every listen / connect), reading Unicode 3.2 from Python's unicodedata; the C library refused a non-ASCII host in words
(training/cross_vendor_socket_run.mojo `cross_host_text`). The door's steps are here now, in its order, for every
language: `idna_encode_host`. Unicode 3.2's NFKC, categories and bidirectional classes, CPython's lower() and RFC 3454
table B.3 are data written once by tools/ops/gen_idna_tables.py (core/idna_tables_generated.mojo), parsed once per
host that has a non-ASCII label; an ASCII host reads no table.

COST: once per listen / connect (never per step); serial by nature (a host name's few labels).
"""
from std.collections import Dict
from core.idna_tables_generated import (
    IDNA_DECOMP, IDNA_CCC, IDNA_COMPOSE, IDNA_LOWER, IDNA_B3, IDNA_CATEGORY, IDNA_BIDI,
)

comptime _IDNA_U8P = MutPointer[UInt8, MutUntrackedOrigin]
# Hangul syllables (Unicode's algorithmic decomposition and composition)
comptime _S_BASE = 0xAC00
comptime _L_BASE = 0x1100
comptime _V_BASE = 0x1161
comptime _T_BASE = 0x11A7
comptime _L_COUNT = 19
comptime _V_COUNT = 21
comptime _T_COUNT = 28
comptime _N_COUNT = 588
comptime _S_COUNT = 11172
comptime _CP_LIMIT = 0x110000
#: IDNA_CATEGORY's codes (tools/ops/gen_idna_tables.py) and IDNA_BIDI's
comptime _CAT_ZS = 1
comptime _CAT_CC = 2
comptime _CAT_CO = 3
comptime _CAT_CS = 4
comptime _BIDI_R = 1
comptime _BIDI_L = 2


def _idna_adapt(delta_in: Int, points: Int, first: Bool) -> Int:
    var delta = delta_in // 700 if first else delta_in // 2
    delta += delta // points
    var k = 0
    while delta > 455:
        delta //= 35
        k += 36
    return k + (36 * delta) // (delta + 38)


def _idna_digit(value: Int) raises -> String:
    if value < 0 or value >= 36:
        raise Error("idna: Punycode digit outside range")
    return String(chr(97 + value if value < 26 else 22 + value))


def idna_punycode(label: String) raises -> String:
    """RFC 3492 Punycode of one prepared label, `xn--` prefixed."""
    var points = List[Int]()
    var out = String()
    var basic = 0
    for codepoint in label.codepoints():
        var cp = Int(codepoint)
        points.append(cp)
        if cp < 128:
            out += String(chr(cp))
            basic += 1
    if basic != 0:
        out += "-"
    var handled = basic
    var n = 128
    var delta = 0
    var bias = 72
    while handled < len(points):  # driver-loop: over Punycode delta encoding of distinct non-ASCII code points
        var next = 0x110000
        for cp in points:
            if cp >= n and cp < next:
                next = cp
        delta += (next - n) * (handled + 1)
        n = next
        for cp in points:
            if cp < n:
                delta += 1
            elif cp == n:
                var q = delta
                var k = 36
                while True:
                    var threshold = 1 if k <= bias else (26 if k >= bias + 26 else k - bias)
                    if q < threshold:
                        break
                    out += _idna_digit(threshold + (q - threshold) % (36 - threshold))
                    q = (q - threshold) // (36 - threshold)
                    k += 36
                out += _idna_digit(q)
                bias = _idna_adapt(delta, handled + 1, handled == basic)
                delta = 0
                handled += 1
        if out.byte_length() + 4 >= 64:
            raise Error("idna: hostname label too long")
        delta += 1
        n += 1
    return "xn--" + out


# Moved verbatim from bindings/native_idna_run.mojo (lane bindings-inline, 2026-11-22).
# Typed IDNA code-point predicates (RUN): the RFC 3454 ignored and prohibited tables used by
# `bindings/native_idna_door.mojo` after it reads each code point and its Unicode category.

def _idna_ignored(cp: Int) -> Bool:
    return cp == 0xAD or cp == 0x34F or cp == 0x1806 or (0x180B <= cp <= 0x180D) or (
        0x200B <= cp <= 0x200D) or cp == 0x2060 or (0xFE00 <= cp <= 0xFE0F) or cp == 0xFEFF


def _idna_prohibited(cp: Int, category: String) -> Bool:
    return (category == "Zs" and cp != 32) or (cp >= 128 and category == "Cc") or (
        category == "Co" or category == "Cs") or (0xFDD0 <= cp < 0xFDF0) or (
        (cp & 0xFFFF) == 0xFFFE or (cp & 0xFFFF) == 0xFFFF) or (
        0xFFF9 <= cp <= 0xFFFD) or (0x2FF0 <= cp <= 0x2FFB) or (
        cp == 0x340 or cp == 0x341 or cp == 0x200E or cp == 0x200F or 0x202A <= cp <= 0x202E or
        0x206A <= cp <= 0x206F) or (cp == 0xE0001 or 0xE0020 <= cp <= 0xE007F) or (
        cp == 0x6DD or cp == 0x70F or cp == 0x180E or cp == 0x200C or cp == 0x200D or
        cp == 0x2028 or cp == 0x2029 or cp == 0xFEFF or 0x2060 <= cp <= 0x2063 or
        0x1D173 <= cp <= 0x1D17A)


# ------------------------------------------------------------------ the tables (core/idna_tables_generated.mojo)


def _hex_at(base: Int, n: Int, mut at: Int) -> Int:
    """The hexadecimal number at byte `at` of the table text (`base`, `n` bytes); `at` moves past it."""
    var p = _IDNA_U8P(unsafe_from_address=base)
    var value = 0
    while at < n:  # small-loop(one number's hex digits)
        var c = Int(p[unsafe_offset=at])
        if c >= 48 and c <= 57:
            value = value * 16 + (c - 48)
        elif c >= 97 and c <= 102:
            value = value * 16 + (c - 87)
        else:
            break
        at += 1
    return value


def _byte_at(base: Int, at: Int) -> Int:
    return Int(_IDNA_U8P(unsafe_from_address=base)[unsafe_offset=at])


def _seq_table(text: StaticString, mut table: Dict[Int, Int], mut seq: List[Int]):
    """Rows `cp:a,b,...;` into `table[cp] = start * 32 + count` over `seq` (counts below 32: the generator checks)."""
    var base = Int(text.unsafe_ptr())
    var n = text.byte_length()
    var at = 0
    while at < n:  # driver-loop: over the table's rows (once per encoded non-ASCII host)
        var key = _hex_at(base, n, at)
        at += 1  # ':'
        var start = len(seq)
        while True:  # small-loop(one row's code points)
            seq.append(_hex_at(base, n, at))
            if at < n and _byte_at(base, at) == 44:  # ','
                at += 1
                continue
            break
        table[key] = start * 32 + (len(seq) - start)
        at += 1  # ';'


def _pair_table(text: StaticString, mut table: Dict[Int, Int]):
    """Rows `cp:v;` into `table[cp] = v`, or `a,b:c;` into `table[a * 0x110000 + b] = c`."""
    var base = Int(text.unsafe_ptr())
    var n = text.byte_length()
    var at = 0
    while at < n:  # driver-loop: over the table's rows (once per encoded non-ASCII host)
        var key = _hex_at(base, n, at)
        if at < n and _byte_at(base, at) == 44:  # ','
            at += 1
            key = key * _CP_LIMIT + _hex_at(base, n, at)
        at += 1  # ':'
        table[key] = _hex_at(base, n, at)
        at += 1  # ';'


def _range_table(text: StaticString, mut lo: List[Int], mut hi: List[Int], mut code: List[Int]):
    """Rows `lo-hi:k;`."""
    var base = Int(text.unsafe_ptr())
    var n = text.byte_length()
    var at = 0
    while at < n:  # driver-loop: over the table's ranges (once per encoded non-ASCII host)
        lo.append(_hex_at(base, n, at))
        at += 1  # '-'
        hi.append(_hex_at(base, n, at))
        at += 1  # ':'
        code.append(_hex_at(base, n, at))
        at += 1  # ';'


struct _IdnaTables(Movable):
    """Unicode 3.2's NFKC data, CPython's lower(), table B.3 and the category / bidirectional ranges, parsed once."""
    var decomp: Dict[Int, Int]
    var lower: Dict[Int, Int]
    var b3: Dict[Int, Int]
    var seq: List[Int]
    var ccc: Dict[Int, Int]
    var compose: Dict[Int, Int]
    var cat_lo: List[Int]
    var cat_hi: List[Int]
    var cat_code: List[Int]
    var bidi_lo: List[Int]
    var bidi_hi: List[Int]
    var bidi_code: List[Int]

    def __init__(out self, parse: Bool):
        """The tables parsed from their text (`parse`), or empty (an ASCII host reads none)."""
        self.decomp = Dict[Int, Int]()
        self.lower = Dict[Int, Int]()
        self.b3 = Dict[Int, Int]()
        self.seq = List[Int]()
        self.ccc = Dict[Int, Int]()
        self.compose = Dict[Int, Int]()
        self.cat_lo = List[Int]()
        self.cat_hi = List[Int]()
        self.cat_code = List[Int]()
        self.bidi_lo = List[Int]()
        self.bidi_hi = List[Int]()
        self.bidi_code = List[Int]()
        if not parse:
            return
        _seq_table(IDNA_DECOMP, self.decomp, self.seq)
        _seq_table(IDNA_LOWER, self.lower, self.seq)
        _seq_table(IDNA_B3, self.b3, self.seq)
        _pair_table(IDNA_CCC, self.ccc)
        _pair_table(IDNA_COMPOSE, self.compose)
        _range_table(IDNA_CATEGORY, self.cat_lo, self.cat_hi, self.cat_code)
        _range_table(IDNA_BIDI, self.bidi_lo, self.bidi_hi, self.bidi_code)


def _range_code(lo: List[Int], hi: List[Int], code: List[Int], cp: Int) -> Int:
    """The code of the range holding `cp`, 0 for none (binary search over sorted, disjoint ranges)."""
    var a = 0
    var b = len(lo)
    while a < b:  # small-loop(a binary search: log2 of the ranges)
        var m = (a + b) // 2
        if cp < lo[m]:
            b = m
        elif cp > hi[m]:
            a = m + 1
        else:
            return code[m]
    return 0


def _ccc(t: _IdnaTables, cp: Int) raises -> Int:
    return t.ccc[cp] if cp in t.ccc else 0


def _append_seq(t: _IdnaTables, word: Int, mut dst: List[Int]):
    for k in range(word // 32, word // 32 + word % 32):  # small-loop(one mapping's code points)
        dst.append(t.seq[k])


# ------------------------------------------------------------------ NFKC (Unicode 3.2)


def _nfkd(t: _IdnaTables, src: List[Int]) raises -> List[Int]:
    """Full compatibility decomposition (Hangul algorithmically), then the canonical ordering."""
    var dst = List[Int]()
    for i in range(len(src)):  # small-loop(a label's code points)
        var cp = src[i]
        if cp >= _S_BASE and cp < _S_BASE + _S_COUNT:
            var s = cp - _S_BASE
            dst.append(_L_BASE + s // _N_COUNT)
            dst.append(_V_BASE + (s % _N_COUNT) // _T_COUNT)
            if s % _T_COUNT != 0:
                dst.append(_T_BASE + s % _T_COUNT)
        elif cp in t.decomp:
            _append_seq(t, t.decomp[cp], dst)
        else:
            dst.append(cp)
    var i = 1
    while i < len(dst):  # small-loop(the canonical ordering: a stable exchange of adjacent marks)
        var after = _ccc(t, dst[i])
        if after != 0 and _ccc(t, dst[i - 1]) > after:
            var held = dst[i]
            dst[i] = dst[i - 1]
            dst[i - 1] = held
            if i > 1:
                i -= 1
        else:
            i += 1
    return dst^


def _compose_pair(t: _IdnaTables, a: Int, b: Int) raises -> Int:
    """The primary composite of `a` then `b`, -1 for none (Hangul LV and LVT algorithmically)."""
    if a >= _L_BASE and a < _L_BASE + _L_COUNT and b >= _V_BASE and b < _V_BASE + _V_COUNT:
        return _S_BASE + ((a - _L_BASE) * _V_COUNT + (b - _V_BASE)) * _T_COUNT
    if a >= _S_BASE and a < _S_BASE + _S_COUNT and (a - _S_BASE) % _T_COUNT == 0 and b > _T_BASE and (
            b < _T_BASE + _T_COUNT):
        return a + (b - _T_BASE)
    var key = a * _CP_LIMIT + b
    return t.compose[key] if key in t.compose else -1


def _nfkc(t: _IdnaTables, src: List[Int]) raises -> List[Int]:
    """NFKC: `_nfkd`, then the canonical composition (UAX #15's algorithm: a mark composes with the last starter
    unless blocked by a mark of the same or a higher class)."""
    var s = _nfkd(t, src)
    var dst = List[Int]()
    if len(s) == 0:
        return dst^
    var starter_at = 0
    var starter = s[0]
    var last = _ccc(t, starter)
    if last != 0:
        last = 256  # a leading mark: nothing composes with it
    dst.append(starter)
    for i in range(1, len(s)):  # small-loop(a label's code points)
        var cp = s[i]
        var cls = _ccc(t, cp)
        var composite = _compose_pair(t, starter, cp)
        if composite >= 0 and (last < cls or last == 0):
            dst[starter_at] = composite
            starter = composite
        else:
            if cls == 0:
                starter_at = len(dst)
                starter = cp
            last = cls
            dst.append(cp)
    return dst^


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a label's code points)
        if a[i] != b[i]:
            return False
    return True


# ------------------------------------------------------------------ nameprep (RFC 3491, CPython's stringprep)


def _map_b3(t: _IdnaTables, cp: Int, mut dst: List[Int]) raises:
    """stringprep.map_table_b3: table B.3's exception, else lower()."""
    if cp in t.b3:
        _append_seq(t, t.b3[cp], dst)
    elif cp in t.lower:
        _append_seq(t, t.lower[cp], dst)
    else:
        dst.append(cp)


def _map_b2(t: _IdnaTables, cp: Int, mut dst: List[Int]) raises:
    """stringprep.map_table_b2: B.3 of `cp`, then NFKC; B.3 again of each, then NFKC: that when it moved, else the
    first B.3."""
    var al = List[Int]()
    _map_b3(t, cp, al)
    var b = _nfkc(t, al)
    var bl = List[Int]()
    for i in range(len(b)):  # small-loop(one mapped code point's NFKC)
        _map_b3(t, b[i], bl)
    var c = _nfkc(t, bl)
    var chosen = c.copy() if not _same(b, c) else al.copy()
    for i in range(len(chosen)):  # small-loop(the mapping's code points)
        dst.append(chosen[i])


def _category_text(code: Int) -> String:
    if code == _CAT_ZS:
        return "Zs"
    if code == _CAT_CC:
        return "Cc"
    if code == _CAT_CO:
        return "Co"
    if code == _CAT_CS:
        return "Cs"
    return String("")


def _idna_prepare(t: _IdnaTables, label: List[Int]) raises -> List[Int]:
    """The door's `_idna_prepare`: map (B.1 dropped, B.2), NFKC, the prohibition and the bidirectional rule."""
    var parts = List[Int]()
    for i in range(len(label)):  # small-loop(a label's code points, in RFC 3491 mapping order)
        if not _idna_ignored(label[i]):
            _map_b2(t, label[i], parts)
    var prepared = _nfkc(t, parts)
    var right = False
    var left = False
    var first_right = False
    var last_right = False
    for i in range(len(prepared)):  # small-loop(the prepared label's code points)
        var cp = prepared[i]
        if _idna_prohibited(cp, _category_text(_range_code(t.cat_lo, t.cat_hi, t.cat_code, cp))):
            raise Error("idna: prohibited hostname code point")
        var direction = _range_code(t.bidi_lo, t.bidi_hi, t.bidi_code, cp)
        var is_right = direction == _BIDI_R
        right = right or is_right
        left = left or direction == _BIDI_L
        if i == 0:
            first_right = is_right
        last_right = is_right
    if right and (left or not first_right or not last_right):
        raise Error("idna: bidirectional hostname requirement failed")
    return prepared^


def _ascii_only(points: List[Int]) -> Bool:
    for i in range(len(points)):  # small-loop(a label's code points)
        if points[i] >= 128:
            return False
    return True


def _text_of(points: List[Int]) -> String:
    var text = String()
    for i in range(len(points)):  # small-loop(a label's code points)
        text += chr(points[i])
    return text^


def _idna_label(t: _IdnaTables, label: List[Int]) raises -> String:
    """The door's `_idna_label`: an ASCII label as it is; else nameprep, then ASCII as it is or the Punycode form."""
    if _ascii_only(label):
        if len(label) == 0 or len(label) >= 64:
            raise Error("idna: hostname label is empty or too long")
        return _text_of(label)
    var prepared = _idna_prepare(t, label)
    if _ascii_only(prepared):
        if len(prepared) == 0 or len(prepared) >= 64:
            raise Error("idna: prepared hostname label is empty or too long")
        return _text_of(prepared)
    if len(prepared) >= 4 and (prepared[0] == 120 or prepared[0] == 88) and (prepared[1] == 110 or prepared[1] == 78) and (
            prepared[2] == 45 and prepared[3] == 45):
        raise Error("idna: non-ASCII hostname label has reserved ACE prefix")
    return idna_punycode(_text_of(prepared))


def idna_encode_host(host: String) raises -> String:
    """The host's ASCII form, as CPython's socket encodes it (the door's `idna_encode`): the labels split at '.',
    U+3002, U+FF0E and U+FF61; a trailing dot kept; each label as `_idna_label` (an ASCII label as given, so an ASCII
    host comes back unchanged when its labels are 1 to 63 characters). "" stays "" (any address). The tables are
    parsed only when some label is not ASCII."""
    if host == "":
        return String("")
    var labels = List[List[Int]]()
    var current = List[Int]()
    var ascii = True
    for codepoint in host.codepoints():  # small-loop(the host's code points)
        var cp = Int(codepoint)
        if cp == 0x2E or cp == 0x3002 or cp == 0xFF0E or cp == 0xFF61:
            labels.append(current^)
            current = List[Int]()
        else:
            if cp >= 128:
                ascii = False
            current.append(cp)
    labels.append(current^)
    var count = len(labels)
    var trailing = len(labels[count - 1]) == 0
    if trailing:
        count -= 1
    var tables = _IdnaTables(not ascii)
    var encoded = String()
    for i in range(count):  # small-loop(the host's labels, in order)
        if i != 0:
            encoded += "."
        encoded += _idna_label(tables, labels[i])
    if trailing:
        encoded += "."
    return encoded^
