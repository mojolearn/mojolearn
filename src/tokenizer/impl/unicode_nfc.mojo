# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Unicode normalization forms NFC, NFD, NFKC and NFKD of UAX #15 (2026-12-07; the last three 2026-12-16): the
steps of those names of a tokenizer.json's normalizer.

THE DATA is generated, never written by hand: tools/tokenizer/gen_unicode_nfc.py writes
tokenizer/impl/unicode_nfc_generated.mojo (untracked) from Python's `unicodedata` at the version the tokenizer pins
(`UNICODE_VERSION_PINNED`, tokenizer/impl/unicode_class.mojo): the canonical combining classes and the one-step
canonical decompositions with the primary-composite flag. `nfc_tables` parses that text ONCE (per tokenizer load: the
record keeps the tables) and refuses a generated file of another version. Hangul syllables are algorithmic. The
compatibility decompositions (`NfcTables.compat`) are the rows of tokenizer/impl/unicode_steps_generated.mojo, filled
by tokenizer/impl/unicode_steps.mojo only for a file that names NFKC or NFKD. THE LIMIT: a character assigned after
`NORMALIZATION_UNICODE_LIMIT` (the reference library's Unicode 9.0) is read with no class, no decomposition and no
composition (`normalization_assigned`, the Age rows of tokenizer/impl/unicode_properties_table.mojo).

THE ALGORITHM (UAX #15 section 3 and the Unicode reference composer), one body for the four forms
(`normalize_form[compat, compose]`): full decomposition (recursive, Hangul by arithmetic; canonical, or with
`compat` also the compatibility ones), canonical ordering (a stable sort of each run of nonzero combining classes),
and with `compose` the canonical composition (a mark composes with the last starter unless blocked: the reference
`lastClass < chClass or lastClass == 0` test, with a leading non-starter treated as blocked).

Cost (AGENTS.md "Care"): an ASCII text (every byte < 0x80) is already in every form and is not touched: the caller
keeps its bytes (one scan). Otherwise one decode, one decomposition pass, one ordering pass and one composition pass
over the text's code points, each a dictionary lookup per code point: the same order of work as CPython's normalizer.
The ordering is linear for any text (a long run of marks is sorted by counting). Serial by nature: composition reads
the starter the scan before it left.
"""
from tokenizer.impl.unicode_class import UNICODE_VERSION_PINNED
from tokenizer.impl.unicode_nfc_generated import UNICODE_NFC_TEXT, UNICODE_NFC_VERSION
from tokenizer.impl.unicode_properties_table import UNICODE_PROPERTIES_TEXT, UNICODE_PROPERTIES_VERSION

comptime NORMALIZATION_UNICODE_LIMIT = 900
"""The forms stop at Unicode 9.0 (major * 100 + minor): Hugging Face tokenizers 0.22.2 normalizes (its NFC, NFD,
NFKC and NFKD steps, BertNormalizer's strip_accents: src/tokenizer/normalizer.rs:450-470) with the crate
unicode-normalization-alignments 0.1.12, whose tables are Unicode 9.0.0 (its src/tables.rs:18 UNICODE_VERSION). A
character assigned later has there no decomposition, no composition and combining class 0. Read from the crate's
tables against the pinned 16.0 data: 120 code points with a nonzero class (e.g. U+1DF6..1DF9, U+0D3B, U+1ABF..), 21
canonical decompositions, each a primary composite (U+105C9, U+105E4, U+11383.., U+11938, U+16121..16128,
U+16D68..16D6A), and 170 compatibility decompositions (U+32FF, U+A7F2..A7F4, U+AB69, U+10781..107BA, U+1CCD6..1CCF9,
U+1E030..1E06D, U+1F16C, U+1FBF0..1FBF9); none the other way, and no class or mapping of an older character differs
(the stability policy), which is why the Age rows alone give 9.0's forms. StripAccents' marks are the one Unicode 9.0
rule kept in a table of their own (impl/unicode_ranges.mojo `MARK_RANGES_UNICODE_9`): General_Category has no such
policy, and three characters assigned by 9.0 changed it since. The crate orders marks by a stable sort and composes
as the Unicode reference composer (its decompose.rs `push_back`/`sort_pending`, recompose.rs `next`): the same as
`normalize_form`. The limit is the Age property of the one properties table (tools/tokenizer/gen_unicode_properties.py,
DerivedAge.txt), applied when the tables are read; every other table of the library stays at the pinned version."""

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
    code point that has one, the primary composite of each composing pair (key `(a << 21) | b`), and the one-step
    compatibility decompositions (empty until a step needs them)."""
    var ccc: Dict[Int, Int]
    var decomposition: Dict[Int, List[Int]]
    var composite: Dict[Int, Int]
    var compat: Dict[Int, List[Int]]
    var loaded: Bool

    def __init__(out self):
        self.ccc = Dict[Int, Int]()
        self.decomposition = Dict[Int, List[Int]]()
        self.composite = Dict[Int, Int]()
        self.compat = Dict[Int, List[Int]]()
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
            raise Error("RuntimeError: mojolearn: internal error in the tokenizer's NFC table: a malformed hex field; "
                + "please report it")
        value = value * 16 + digit
    return value


def _dec_value(text: String, begin: Int, end: Int) raises -> Int:
    var b = text.as_bytes()
    var value = 0
    for i in range(begin, end):  # small-loop(the digits of one table field)
        var c = Int(b[i])
        if c < 48 or c > 57:
            raise Error("RuntimeError: mojolearn: internal error in the tokenizer's NFC table: a malformed class "
                + "field; please report it")
        value = value * 10 + (c - 48)
    return value


def _age_code(b: Span[UInt8, _], begin: Int, end: Int) raises -> Int:
    """An Age "X.Y" as X * 100 + Y."""
    var major = 0
    var minor = 0
    var dot = False
    for i in range(begin, end):  # small-loop(the characters of one age)
        var c = Int(b[i])
        if c == 46 and not dot:
            dot = True
        elif c >= 48 and c <= 57:
            if dot:
                minor = minor * 10 + (c - 48)
            else:
                major = major * 10 + (c - 48)
        else:
            raise Error("RuntimeError: mojolearn: internal error in the tokenizer's Unicode properties table: a "
                + "malformed Age field; please report it")
    if not dot:
        raise Error("RuntimeError: mojolearn: internal error in the tokenizer's Unicode properties table: a "
            + "malformed Age field; please report it")
    return major * 100 + minor


def normalization_assigned() raises -> List[Int]:
    """[first, last] pairs, ascending and merged, of the code points assigned at or before
    `NORMALIZATION_UNICODE_LIMIT`: the V (Age) rows of the properties table. Read once per tokenizer load."""
    if String(UNICODE_PROPERTIES_VERSION) != String(UNICODE_VERSION_PINNED):
        raise Error("RuntimeError: mojolearn: internal error in the tokenizer: its Unicode properties table is "
                    + "Unicode " + String(UNICODE_PROPERTIES_VERSION) + ", the tokenizer pins "
                    + String(UNICODE_VERSION_PINNED) + "; please report it")
    var pairs = List[Int]()
    var text = String(UNICODE_PROPERTIES_TEXT)
    var b = text.as_bytes()
    var n = len(b)
    var line = 0
    var rows = 0
    while line < n:  # small-loop(the table's lines, once per tokenizer load)
        var stop = line
        while stop < n and b[stop] != 10:  # small-loop(the bytes of one line)
            stop += 1
        if stop > line + 2 and b[line] == 86 and b[line + 1] == 9:  # 'V' TAB first TAB last TAB age
            var f1 = line + 2
            var f2 = f1
            while f2 < stop and b[f2] != 9:  # small-loop(one hex field)
                f2 += 1
            var f3 = f2 + 1
            while f3 < stop and b[f3] != 9:  # small-loop(one hex field)
                f3 += 1
            if f3 >= stop:
                raise Error("RuntimeError: mojolearn: internal error in the tokenizer's Unicode properties table: "
                    + "a malformed Age row; please report it")
            rows += 1
            if _age_code(b, f3 + 1, stop) <= NORMALIZATION_UNICODE_LIMIT:
                var first = _hex_value(text, f1, f2)
                var last = _hex_value(text, f2 + 1, f3)
                var m = len(pairs)
                if m > 0 and pairs[m - 1] + 1 == first:
                    pairs[m - 1] = last
                else:
                    pairs.append(first)
                    pairs.append(last)
        line = stop + 1
    if rows == 0:
        raise Error("RuntimeError: mojolearn: internal error in the tokenizer: its Unicode properties table has "
                    + "no Age rows; please report it")
    return pairs^


def assigned_has(pairs: List[Int], cp: Int) -> Bool:
    """`cp` lies in one of the [first, last] pairs (binary search)."""
    var lo = 0
    var hi = len(pairs) // 2 - 1
    while lo <= hi:  # small-loop(one binary search)
        var mid = (lo + hi) // 2
        if cp < pairs[2 * mid]:
            hi = mid - 1
        elif cp > pairs[2 * mid + 1]:
            lo = mid + 1
        else:
            return True
    return False


def nfc_tables() raises -> NfcTables:
    """The generated tables parsed (once per tokenizer load; the caller keeps them), without what the characters
    assigned after `NORMALIZATION_UNICODE_LIMIT` carry."""
    if String(UNICODE_NFC_VERSION) != String(UNICODE_VERSION_PINNED):
        raise Error("RuntimeError: mojolearn: internal error in the tokenizer: its NFC table is unicodedata "
                    + String(UNICODE_NFC_VERSION) + ", the tokenizer pins " + String(UNICODE_VERSION_PINNED)
                    + "; please report it")
    var assigned = normalization_assigned()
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
                    if assigned_has(assigned, cp):
                        t.ccc[cp] = ccc
            elif b[line] == 68 and len(fields) == 3:  # 'D' cp parts flag
                var cp = _hex_value(text, fields[0], ends[0])
                if not assigned_has(assigned, cp):
                    line = stop + 1
                    continue  # assigned after the limit: no decomposition, no composition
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
                raise Error("RuntimeError: mojolearn: internal error in the tokenizer's NFC table: a malformed "
                    + "line; please report it")
        line = stop + 1
    t.loaded = True
    return t^


@always_inline
def combining_class(t: NfcTables, cp: Int) -> Int:
    if cp < 0x300:
        return 0
    var found = t.ccc.get(cp)
    if found:
        return found.value()
    return 0


def _decompose_into[compat: Bool](t: NfcTables, cp: Int, mut dst: List[Int]) raises:
    """The full decomposition of one code point (recursive; Hangul by arithmetic), canonical, or with `compat` also
    the compatibility decompositions. The table's parts are read in place (audit-lm: `Dict.get` returned an Optional
    COPY of the parts list and the old code copied it once more: two list allocations per decomposable code point of
    the text)."""
    if cp >= _S_BASE and cp < _S_BASE + _S_COUNT:
        var s = cp - _S_BASE
        dst.append(_L_BASE + s // _N_COUNT)
        dst.append(_V_BASE + (s % _N_COUNT) // _T_COUNT)
        var tail = s % _T_COUNT
        if tail != 0:
            dst.append(_T_BASE + tail)
        return
    if cp < (0xA0 if compat else 0xC0):
        dst.append(cp)
        return
    if cp in t.decomposition:
        ref parts = t.decomposition[cp]
        for i in range(len(parts)):  # small-loop(one code point's decomposition: at most a few)
            _decompose_into[compat](t, parts[i], dst)
        return
    comptime if compat:
        if cp in t.compat:
            ref parts = t.compat[cp]
            for i in range(len(parts)):  # small-loop(one code point's decomposition: at most eighteen)
                _decompose_into[compat](t, parts[i], dst)
            return
    dst.append(cp)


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


def utf8_append_codepoint(mut dst: List[UInt8], cp: Int):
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


def _order_marks(mut d: List[Int], mut classes: List[Int]):
    """Canonical ordering: each run of nonzero combining classes sorted by class, stable. A short run by insertion, a
    long one (no real text holds it) by counting its 254 classes, so the work is linear in the text."""
    var n = len(d)
    var i = 0
    while i < n:  # small-loop(the decomposed code points: the ordering pass)
        if classes[i] == 0:
            i += 1
            continue
        var stop = i + 1
        while stop < n and classes[stop] != 0:  # small-loop(one run of marks)
            stop += 1
        if stop - i <= 32:
            for m in range(i + 1, stop):  # small-loop(one run of at most 32 marks)
                var cp = d[m]
                var cc = classes[m]
                var j = m
                while j > i and classes[j - 1] > cc:  # small-loop(the marks before one mark in its run)
                    d[j] = d[j - 1]
                    classes[j] = classes[j - 1]
                    j -= 1
                d[j] = cp
                classes[j] = cc
        else:
            var start = List[Int](length=256, fill=0)
            for m in range(i, stop):  # small-loop(one run of marks: the count)
                start[classes[m] + 1] += 1
            for c in range(255):  # small-loop(the combining classes)
                start[c + 1] += start[c]
            var sorted_cp = List[Int](length=stop - i, fill=0)
            var sorted_class = List[Int](length=stop - i, fill=0)
            for m in range(i, stop):  # small-loop(one run of marks: the placement)
                var at = start[classes[m]]
                start[classes[m]] += 1
                sorted_cp[at] = d[m]
                sorted_class[at] = classes[m]
            for m in range(i, stop):  # small-loop(one run of marks: the copy back)
                d[m] = sorted_cp[m - i]
                classes[m] = sorted_class[m - i]
        i = stop


def normalize_form[compat: Bool, compose: Bool](t: NfcTables, src: Span[UInt8, _]) raises -> List[UInt8]:
    """A UTF-8 text in the normalization form NFC (compose), NFD (neither), NFKC (both) or NFKD (compat), as UTF-8
    bytes: `unicodedata.normalize`."""
    var cps = List[Int](capacity=len(src))
    _utf8_decode(src, cps)
    # 1. full decomposition
    var d = List[Int](capacity=len(cps) + 8)
    for i in range(len(cps)):  # small-loop(the text's code points: one decomposition pass)
        _decompose_into[compat](t, cps[i], d)
    # 2. canonical ordering
    var classes = List[Int](capacity=len(d))
    for i in range(len(d)):  # small-loop(the decomposed code points)
        classes.append(combining_class(t, d[i]))
    _order_marks(d, classes)
    var dst = List[UInt8](capacity=len(src))
    if len(d) == 0:
        return dst^
    var kept = len(d)
    comptime if compose:
        # 3. canonical composition (the Unicode reference composer)
        var starter_pos = 0
        var starter = d[0]
        var last_class = classes[0]
        if last_class != 0:
            last_class = 256  # a leading non-starter blocks every composition with it
        kept = 1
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
    for i in range(kept):  # small-loop(the form's code points: one encode pass)
        utf8_append_codepoint(dst, d[i])
    return dst^


def nfc_normalize(t: NfcTables, src: Span[UInt8, _]) raises -> List[UInt8]:
    """`unicodedata.normalize("NFC", text)` of a UTF-8 text, as UTF-8 bytes."""
    return normalize_form[False, True](t, src)


# ---------------------------------------------------------------- THE LEAD through a step (tokenizer/step_types.mojo)


struct LeadCursor(Movable):
    """THE LEAD (tokenizer/step_types.mojo) through one reference transform (tokenizers 0.22.2 normalizer.rs
    `transform_range`): the step's output is a stream of (character, change); an output character with change <= 0
    stands on the input character at the cursor and takes its span, then the cursor passes 1 - change input
    characters; one with change > 0 is inserted and takes the span of the byte before the cursor ((0, 0) at the
    start). So the output's lead (the prefix whose spans start at 0) is every character standing on one of the
    input lead's `k` characters, or inserted at a cursor of at most k, up to the first that is not."""

    var k: Int
    var cursor: Int
    var lead_bytes: Int
    var done: Bool

    def __init__(out self, k: Int):
        self.k = k
        self.cursor = 0
        self.lead_bytes = 0
        self.done = False

    def emit(mut self, width: Int, change: Int):
        """One output character of `width` bytes and its change."""
        if self.done:
            return
        var lead = self.cursor <= self.k if change > 0 else self.cursor < self.k
        if not lead:
            self.done = True
            return
        self.lead_bytes += width
        if change <= 0:
            self.cursor += 1 - change


@always_inline
def _cp_width(cp: Int) -> Int:
    """The UTF-8 width of a code point (a stray byte, -1, is one byte)."""
    if cp < 0x80:
        return 1
    if cp < 0x800:
        return 2
    if cp < 0x10000:
        return 3
    return 4


def _char_or_byte(src: Span[UInt8, _], i: Int) -> Tuple[Int, Int]:
    """(the code point at byte i, its width), or (-1, 1) for a byte that starts no well-formed character (encode_bytes'
    stray byte: a character of its own that nothing composes with, as `form_over_valid_runs` keeps it)."""
    var n = len(src)
    var c = Int(src[i])
    if c < 0x80:
        return (c, 1)
    var need = 0
    var cp = 0
    if c >= 0xC2 and c <= 0xDF:
        cp = c & 0x1F
        need = 1
    elif c >= 0xE0 and c <= 0xEF:
        cp = c & 0x0F
        need = 2
    elif c >= 0xF0 and c <= 0xF4:
        cp = c & 0x07
        need = 3
    else:
        return (-1, 1)
    if i + need >= n:
        return (-1, 1)
    for k in range(need):  # small-loop(the continuation bytes of one code point)
        var cc = Int(src[i + 1 + k])
        if (cc & 0xC0) != 0x80:
            return (-1, 1)
        cp = (cp << 6) | (cc & 0x3F)
    return (cp, 1 + need)


struct _FormLead(Movable):
    """The reference's composer (unicode-normalization-alignments 0.1.12 recompose.rs `Recompositions::next`, kept to
    the letter: its (character, change) stream, the composee, the blocked marks' buffer, the last class) feeding a
    LeadCursor. A composition joins the composee's change and the mark's, less one."""

    var cursor: LeadCursor
    var has_composee: Bool
    var composee: Int
    var composee_change: Int
    var last_class: Int  # -1: none
    var buffer: List[Int]
    var buffer_change: List[Int]

    def __init__(out self, k: Int):
        self.cursor = LeadCursor(k)
        self.has_composee = False
        self.composee = 0
        self.composee_change = 0
        self.last_class = -1
        self.buffer = List[Int]()
        self.buffer_change = List[Int]()

    def _purge(mut self):
        for i in range(len(self.buffer)):  # small-loop(the blocked marks: a few characters)
            self.cursor.emit(_cp_width(self.buffer[i]), self.buffer_change[i])
        self.buffer.clear()
        self.buffer_change.clear()

    def _composed(self, t: NfcTables, cp: Int) -> Int:
        if cp < 0 or self.composee < 0:
            return -1
        return _compose(t, self.composee, cp)

    def feed(mut self, t: NfcTables, cp: Int, cc: Int, change: Int):
        if not self.has_composee:
            if cc != 0:
                self.cursor.emit(_cp_width(cp), change)
                return
            self.has_composee = True
            self.composee = cp
            self.composee_change = change
            return
        if self.last_class < 0:
            var made = self._composed(t, cp)
            if made >= 0:
                self.composee = made
                self.composee_change += change - 1
                return
            if cc == 0:
                self.cursor.emit(_cp_width(self.composee), self.composee_change)
                self.composee = cp
                self.composee_change = change
                return
            self.buffer.append(cp)
            self.buffer_change.append(change)
            self.last_class = cc
            return
        if self.last_class >= cc:
            if cc == 0:
                self.cursor.emit(_cp_width(self.composee), self.composee_change)
                self._purge()
                self.composee = cp
                self.composee_change = change
                self.last_class = -1
                return
            self.buffer.append(cp)
            self.buffer_change.append(change)
            self.last_class = cc
            return
        var made = self._composed(t, cp)
        if made >= 0:
            self.composee = made
            self.composee_change += change - 1
            return
        self.buffer.append(cp)
        self.buffer_change.append(change)
        self.last_class = cc

    def finish(mut self):
        """The end of the text: the composee, then the blocked marks."""
        if self.has_composee:
            self.cursor.emit(_cp_width(self.composee), self.composee_change)
            self.has_composee = False
        self._purge()


def _form_flush[compose: Bool](t: NfcTables, mut walk: _FormLead, mut run_cp: List[Int], mut run_class: List[Int],
                               mut run_change: List[Int]):
    """One run (a starter and the marks after it, or the text's leading marks), in canonical order (a stable sort by
    class: the reference's `sort_pending`), into the composer (NFC, NFKC) or straight to the cursor (NFD, NFKD)."""
    var n = len(run_cp)
    if n > 1:
        # a stable counting sort by class (linear for any run)
        var start = List[Int](length=257, fill=0)
        for m in range(n):  # small-loop(one run: the count)
            start[run_class[m] + 1] += 1
        for c in range(256):  # small-loop(the combining classes)
            start[c + 1] += start[c]
        var cps = List[Int](length=n, fill=0)
        var classes = List[Int](length=n, fill=0)
        var changes = List[Int](length=n, fill=0)
        for m in range(n):  # small-loop(one run: the placement)
            var at = start[run_class[m]]
            start[run_class[m]] += 1
            cps[at] = run_cp[m]
            classes[at] = run_class[m]
            changes[at] = run_change[m]
        run_cp = cps^
        run_class = classes^
        run_change = changes^
    for m in range(n):  # small-loop(one run)
        comptime if compose:
            walk.feed(t, run_cp[m], run_class[m], run_change[m])
        else:
            walk.cursor.emit(_cp_width(run_cp[m]), run_change[m])
    run_cp.clear()
    run_class.clear()
    run_change.clear()


def form_lead[compat: Bool, compose: Bool](t: NfcTables, src: Span[UInt8, _], lead: Int) raises -> Int:
    """THE LEAD of a normalization form's output from the lead of its input `src` (`lead` bytes, whole characters):
    the reference's (character, change) stream (unicode-normalization-alignments 0.1.12: decompose.rs gives a
    character's first decomposed part change 0 and every further part +1, and its canonical ordering moves each
    change with its part; recompose.rs as `_FormLead`) through its transform cursor (`LeadCursor`). The walk reads the
    text only until the first output character past the lead: a few characters. A stray byte (encode_bytes) is a
    character of its own that composes with nothing."""
    var n = len(src)
    var held = min(lead, n)
    var k = 0
    var q = 0
    while q < held:  # small-loop(the lead's characters: a few)
        q += _char_or_byte(src, q)[1]
        k += 1
    var walk = _FormLead(k)
    var run_cp = List[Int]()
    var run_class = List[Int]()
    var run_change = List[Int]()
    var parts = List[Int]()
    var i = 0
    while i < n and not walk.cursor.done:  # small-loop(the characters up to the lead's end and its run: a few)
        var s = _char_or_byte(src, i)
        parts.clear()
        if s[0] < 0:
            parts.append(-1)
        else:
            _decompose_into[compat](t, s[0], parts)
        for j in range(len(parts)):  # small-loop(one character's decomposition)
            var cp = parts[j]
            var cc = combining_class(t, cp) if cp >= 0 else 0
            if cc == 0:
                _form_flush[compose](t, walk, run_cp, run_class, run_change)
            run_cp.append(cp)
            run_class.append(cc)
            run_change.append(0 if j == 0 else 1)
        i += s[1]
    _form_flush[compose](t, walk, run_cp, run_class, run_change)
    comptime if compose:
        walk.finish()
    return walk.cursor.lead_bytes
