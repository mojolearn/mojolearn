# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The character properties the tokenizer.json normalizer and pre-tokenizer steps read, per code point.

THE DATA is generated, never written by hand: tools/tokenizer/gen_unicode_props.py writes
tokenizer/impl/unicode_props_generated.mojo (untracked) from Python's `unicodedata` at the version the tokenizer pins
(`UNICODE_VERSION_PINNED`, tokenizer/impl/unicode_class.mojo). `unicode_props` parses that text ONCE per tokenizer
load (the tokenizer keeps the record) and refuses a generated file of another version.

THE PROPERTIES (the generator's docstring says where each comes from in Hugging Face's library):

  is_other            general category C* (Cc, Cf, Cn, Co, Cs)
  is_mark_nonspacing  general category Mn
  is_punctuation      general category P*
  is_white_space      the White_Space property (Rust's `char::is_whitespace`)
  is_word             the regex class `\\w` (Alphabetic, marks, Nd, Pc, Join_Control)
  lowercase_into      the full lowercase mapping of one character (Rust's `char::to_lowercase`)
  is_ascii_punctuation  Rust's `char::is_ascii_punctuation`: ! .. / : .. @ [ .. ` { .. ~ (by rule, no table)

Each range property is a binary search over ascending disjoint ranges (an ASCII code point answers from a rule or a
short scan of the first ranges); the lowercase is a dictionary lookup only off ASCII. The UTF-8 decode / encode words
the steps share are here too (`utf8_next`, `utf8_append`): a text the reader admitted is valid UTF-8.

Cost (AGENTS.md "Care"): one parse per tokenizer load; per code point of a text O(log ranges) integer compares.
Serial by nature per code point; the callers split whole documents across cores.
"""
from tokenizer.impl.unicode_class import UNICODE_VERSION_PINNED
from tokenizer.impl.unicode_props_generated import UNICODE_PROPS_TEXT, UNICODE_PROPS_VERSION

comptime PROP_OTHER = 0
comptime PROP_MARK_NONSPACING = 1
comptime PROP_PUNCTUATION = 2
comptime PROP_WHITE_SPACE = 3
comptime PROP_WORD = 4
comptime PROP_COUNT = 5


struct UnicodeProps(Copyable, Movable, Defaultable):
    """The parsed table: per property its ranges as two ascending lists (`first[p]`, `last[p]`), and the lowercase
    mapping of every code point whose lowercase differs (one code point in `lower_one`, more in `lower_many`)."""
    var first: List[List[Int]]
    var last: List[List[Int]]
    var lower_one: Dict[Int, Int]
    var lower_many: Dict[Int, List[Int]]
    var loaded: Bool

    def __init__(out self):
        self.first = List[List[Int]]()
        self.last = List[List[Int]]()
        for _ in range(PROP_COUNT):  # small-loop(the five properties)
            self.first.append(List[Int]())
            self.last.append(List[Int]())
        self.lower_one = Dict[Int, Int]()
        self.lower_many = Dict[Int, List[Int]]()
        self.loaded = False

    def has(self, prop: Int, cp: Int) -> Bool:
        """`cp` lies in one of the property's ranges (binary search)."""
        ref f = self.first[prop]
        ref l = self.last[prop]
        var lo = 0
        var hi = len(f)
        while lo < hi:  # small-loop(binary search over one property's ranges)
            var mid = (lo + hi) // 2
            if l[mid] < cp:
                lo = mid + 1
            else:
                hi = mid
        return lo < len(f) and f[lo] <= cp

    def is_other(self, cp: Int) -> Bool:
        return self.has(PROP_OTHER, cp)

    def is_mark_nonspacing(self, cp: Int) -> Bool:
        if cp < 0x300:
            return False
        return self.has(PROP_MARK_NONSPACING, cp)

    def is_punctuation(self, cp: Int) -> Bool:
        return self.has(PROP_PUNCTUATION, cp)

    def is_white_space(self, cp: Int) -> Bool:
        if cp < 0x80:
            return (cp >= 9 and cp <= 13) or cp == 32
        return self.has(PROP_WHITE_SPACE, cp)

    def is_word(self, cp: Int) -> Bool:
        if cp < 0x80:
            return (cp >= 48 and cp <= 57) or (cp >= 65 and cp <= 90) or (cp >= 97 and cp <= 122) or cp == 95
        return self.has(PROP_WORD, cp)

    def lowercase_into(self, cp: Int, mut dst: List[Int]):
        """The lowercase of one code point appended (one code point, or more for U+0130)."""
        if cp < 0x80:
            dst.append(cp + 32 if cp >= 65 and cp <= 90 else cp)
            return
        var one = self.lower_one.get(cp)
        if one:
            dst.append(one.value())
            return
        if cp in self.lower_many:
            try:
                ref many = self.lower_many[cp]
                for i in range(len(many)):  # small-loop(the code points of one lowercase mapping: at most three)
                    dst.append(many[i])
                return
            except:
                pass
        dst.append(cp)


@always_inline
def is_ascii_punctuation(cp: Int) -> Bool:
    """Rust's `char::is_ascii_punctuation`."""
    return (cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)


def _hex(b: Span[UInt8, _], begin: Int, end: Int) raises -> Int:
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
            raise Error("RuntimeError: tokenizer/impl/unicode_props_generated.mojo: a malformed hex field")
        value = value * 16 + digit
    return value


def _tag_prop(tag: Int) -> Int:
    if tag == 79:  # 'O'
        return PROP_OTHER
    if tag == 77:  # 'M'
        return PROP_MARK_NONSPACING
    if tag == 80:  # 'P'
        return PROP_PUNCTUATION
    if tag == 83:  # 'S'
        return PROP_WHITE_SPACE
    if tag == 87:  # 'W'
        return PROP_WORD
    return -1


def unicode_props() raises -> UnicodeProps:
    """The generated table parsed (once per tokenizer load; the caller keeps it)."""
    if String(UNICODE_PROPS_VERSION) != String(UNICODE_VERSION_PINNED):
        raise Error("RuntimeError: character properties: tokenizer/impl/unicode_props_generated.mojo is unicodedata "
                    + String(UNICODE_PROPS_VERSION) + ", the tokenizer pins " + String(UNICODE_VERSION_PINNED)
                    + "; run tools/tokenizer/gen_unicode_table.sh")
    var t = UnicodeProps()
    var text = String(UNICODE_PROPS_TEXT)
    var b = text.as_bytes()
    var n = len(b)
    var line = 0
    while line < n:  # small-loop(the table's lines, once per tokenizer load)
        var stop = line
        while stop < n and b[stop] != 10:  # small-loop(the bytes of one line)
            stop += 1
        if stop > line and b[line] != 35:  # not the '#' header
            var tab1 = line + 2
            var tab2 = tab1
            while tab2 < stop and b[tab2] != 9:  # small-loop(the first field)
                tab2 += 1
            if b[line + 1] != 9 or tab2 >= stop:
                raise Error("RuntimeError: tokenizer/impl/unicode_props_generated.mojo: a malformed line")
            var a = _hex(b, tab1, tab2)
            var tag = Int(b[line])
            if tag == 76:  # 'L' cp parts
                var parts = List[Int]()
                var p = tab2 + 1
                var q = p
                while q <= stop:  # small-loop(the code points of one mapping)
                    if q == stop or b[q] == 32:
                        if q > p:
                            parts.append(_hex(b, p, q))
                        p = q + 1
                    q += 1
                if len(parts) == 1:
                    t.lower_one[a] = parts[0]
                else:
                    t.lower_many[a] = parts^
            else:
                var prop = _tag_prop(tag)
                if prop < 0:
                    raise Error("RuntimeError: tokenizer/impl/unicode_props_generated.mojo: an unknown tag")
                t.first[prop].append(a)
                t.last[prop].append(_hex(b, tab2 + 1, stop))
        line = stop + 1
    t.loaded = True
    return t^


@always_inline
def utf8_width(lead: UInt8) -> Int:
    """The byte length of the code point a lead byte starts (1 for a stray continuation byte: never in an admitted
    text)."""
    var c = Int(lead)
    if c < 0x80:
        return 1
    if c >= 0xF0:
        return 4
    if c >= 0xE0:
        return 3
    if c >= 0xC0:
        return 2
    return 1


@always_inline
def utf8_at(data: Span[UInt8, _], p: Int) -> Int:
    """The code point that starts at byte `p` (the text is valid UTF-8)."""
    var c = Int(data[p])
    if c < 0x80:
        return c
    var w = utf8_width(data[p])
    if p + w > len(data):
        return 0xFFFD
    if w == 2:
        return ((c & 0x1F) << 6) | (Int(data[p + 1]) & 0x3F)
    if w == 3:
        return ((c & 0x0F) << 12) | ((Int(data[p + 1]) & 0x3F) << 6) | (Int(data[p + 2]) & 0x3F)
    if w == 4:
        return (((c & 0x07) << 18) | ((Int(data[p + 1]) & 0x3F) << 12) | ((Int(data[p + 2]) & 0x3F) << 6)
                | (Int(data[p + 3]) & 0x3F))
    return 0xFFFD


def utf8_append(mut dst: List[UInt8], cp: Int):
    """One code point appended as UTF-8."""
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
