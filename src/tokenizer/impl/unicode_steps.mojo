# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The character tables the tokenizer pipeline's steps read, and reading one
UTF-8 character.

`StepTables` holds each table once per loaded tokenizer and fills it only when
a step asks (`need_characters`, `need_forms`, `need_properties`), so a file
whose steps read no table parses none:

  characters   general category, lowercase, case folding, compatibility
               decomposition: tokenizer/impl/unicode_steps_generated.mojo
               (tools/tokenizer/gen_unicode_steps.py, written at build time
               from the pinned `unicodedata`)
  forms        combining classes and canonical decompositions:
               tokenizer/impl/unicode_nfc.mojo
  properties   scripts and binary properties (Alphabetic, Emoji, ..):
               tokenizer/impl/unicode_properties_table.mojo (tracked;
               tools/tokenizer/gen_unicode_properties.py)
"""
from tokenizer.impl.unicode_class import UNICODE_VERSION_PINNED
from tokenizer.impl.unicode_nfc import (
    NfcTables, nfc_tables, utf8_append_codepoint, normalization_assigned, assigned_has,
)
from tokenizer.impl.unicode_properties_table import UNICODE_PROPERTIES_TEXT, UNICODE_PROPERTIES_VERSION
from tokenizer.impl.unicode_steps_generated import UNICODE_STEPS_TEXT, UNICODE_STEPS_VERSION

# general categories, in the order of UC_NAMES
comptime UC_LU = 0
comptime UC_LL = 1
comptime UC_LT = 2
comptime UC_LM = 3
comptime UC_LO = 4
comptime UC_MN = 5
comptime UC_MC = 6
comptime UC_ME = 7
comptime UC_ND = 8
comptime UC_NL = 9
comptime UC_NO = 10
comptime UC_PC = 11
comptime UC_PD = 12
comptime UC_PS = 13
comptime UC_PE = 14
comptime UC_PI = 15
comptime UC_PF = 16
comptime UC_PO = 17
comptime UC_SM = 18
comptime UC_SC = 19
comptime UC_SK = 20
comptime UC_SO = 21
comptime UC_ZS = 22
comptime UC_ZL = 23
comptime UC_ZP = 24
comptime UC_CC = 25
comptime UC_CF = 26
comptime UC_CS = 27
comptime UC_CO = 28
comptime UC_CN = 29
comptime UC_NAMES = "LuLlLtLmLoMnMcMeNdNlNoPcPdPsPePiPfPoSmScSkSoZsZlZpCcCfCsCoCn"

comptime UC_LETTER = 0x1F
"""Category sets as bits (1 << UC_*): L, M, N, P, S, Z."""
comptime UC_MARK = 0xE0
comptime UC_NUMBER = 0x700
comptime UC_PUNCTUATION = 0x3F800
comptime UC_SYMBOL = 0x3C0000
comptime UC_SEPARATOR = 0x1C00000
comptime UC_OTHER = 0x3E000000


@always_inline
def char_at(text: Span[UInt8, _], i: Int) -> Tuple[Int, Int]:
    """(code point, bytes) of the character at `i`; (-1, 1) for a byte that
    starts no well-formed sequence (tokenizer/impl/unicode_class.mojo
    `decode_codepoint`'s rule, over a Span)."""
    var c = Int(text[i])
    if c < 0x80:
        return (c, 1)
    var left = len(text) - i
    if c >= 0xC2 and c <= 0xDF and left >= 2:
        var b1 = Int(text[i + 1])
        if b1 & 0xC0 == 0x80:
            return (((c & 0x1F) << 6) | (b1 & 0x3F), 2)
    elif c >= 0xE0 and c <= 0xEF and left >= 3:
        var b1 = Int(text[i + 1])
        var b2 = Int(text[i + 2])
        var lo = 0xA0 if c == 0xE0 else 0x80
        var hi = 0x9F if c == 0xED else 0xBF
        if b1 >= lo and b1 <= hi and b2 & 0xC0 == 0x80:
            return (((c & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F), 3)
    elif c >= 0xF0 and c <= 0xF4 and left >= 4:
        var b1 = Int(text[i + 1])
        var b2 = Int(text[i + 2])
        var b3 = Int(text[i + 3])
        var lo = 0x90 if c == 0xF0 else 0x80
        var hi = 0x8F if c == 0xF4 else 0xBF
        if b1 >= lo and b1 <= hi and b2 & 0xC0 == 0x80 and b3 & 0xC0 == 0x80:
            return (((c & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F), 4)
    return (-1, 1)


@always_inline
def char_before(text: Span[UInt8, _], i: Int) -> Tuple[Int, Int]:
    """(code point, bytes) of the character that ends at `i` > 0; (-1, 1) for
    a byte that is part of none."""
    for w in range(1, min(4, i) + 1):  # small-loop(the character widths)
        if Int(text[i - w]) & 0xC0 != 0x80:
            var s = char_at(text[0:i], i - w)
            if s[1] == w:
                return s
            break
    return (-1, 1)


def space_ranges() -> List[Int]:
    """The White_Space property (Rust's `char::is_whitespace`, a Regex's
    `\\s`): [first, last] pairs, ascending."""
    return [
        0x09, 0x0D, 0x20, 0x20, 0x85, 0x85, 0xA0, 0xA0, 0x1680, 0x1680, 0x2000, 0x200A, 0x2028, 0x2029,
        0x202F, 0x202F, 0x205F, 0x205F, 0x3000, 0x3000,
    ]


def _hex(b: Span[UInt8, _], begin: Int, end: Int) raises -> Int:
    var v = 0
    for i in range(begin, end):  # small-loop(the digits of one table field)
        var c = Int(b[i])
        if c >= 48 and c <= 57:
            v = v * 16 + c - 48
        elif c >= 65 and c <= 70:
            v = v * 16 + c - 55
        else:
            raise Error("RuntimeError: a Unicode table of the tokenizer has a malformed hex field")
    return v


def _hex_list(b: Span[UInt8, _], begin: Int, end: Int) raises -> List[Int]:
    """The space-separated code points of one field."""
    var parts = List[Int]()
    var p = begin
    for q in range(begin, end + 1):  # small-loop(one table field)
        if q == end or b[q] == 32:
            parts.append(_hex(b, p, q))
            p = q + 1
    return parts^


struct StepTables(Copyable, Movable):
    """The tables, each empty until a step needs it."""

    var forms: NfcTables
    var category_first: List[Int]
    """The first code point of each run of one category, ascending from 0;
    `category_of` its UC_*. The runs cover every code point."""
    var category_of: List[Int]
    var lower: Dict[Int, List[Int]]
    var fold: Dict[Int, Int]
    """Simple case folding, for the characters it changes."""
    var fold_long: List[List[Int]]
    """Full case foldings of more than one character: [character, folding ..]."""
    var script_first: List[Int]
    var script_last: List[Int]
    var script_of: List[Int]
    """Index into `script_names`."""
    var script_names: List[String]
    var alias_names: List[String]
    var alias_of: List[String]
    var property_names: List[String]
    var property_ranges: List[List[Int]]
    var characters_loaded: Bool
    var properties_loaded: Bool

    def __init__(out self):
        self.forms = NfcTables()
        self.category_first = List[Int]()
        self.category_of = List[Int]()
        self.lower = Dict[Int, List[Int]]()
        self.fold = Dict[Int, Int]()
        self.fold_long = List[List[Int]]()
        self.script_first = List[Int]()
        self.script_last = List[Int]()
        self.script_of = List[Int]()
        self.script_names = List[String]()
        self.alias_names = List[String]()
        self.alias_of = List[String]()
        self.property_names = List[String]()
        self.property_ranges = List[List[Int]]()
        self.characters_loaded = False
        self.properties_loaded = False

    def need_forms(mut self) raises:
        """The canonical decompositions and combining classes."""
        if self.forms.loaded:
            return
        var compat = self.forms.compat.copy()  # kept when need_characters came first
        self.forms = nfc_tables()
        self.forms.compat = compat^

    def _category_run(mut self, first: Int, code: Int):
        if len(self.category_of) > 0 and self.category_of[len(self.category_of) - 1] == code:
            return
        self.category_first.append(first)
        self.category_of.append(code)

    def need_characters(mut self) raises:
        """Categories, lowercase, case folding, compatibility decompositions."""
        if self.characters_loaded:
            return
        if String(UNICODE_STEPS_VERSION) != String(UNICODE_VERSION_PINNED):
            raise Error("RuntimeError: mojolearn: internal error in the tokenizer: its Unicode step table is "
                        + "unicodedata " + String(UNICODE_STEPS_VERSION) + ", the tokenizer pins "
                        + String(UNICODE_VERSION_PINNED) + "; please report it")
        var text = String(UNICODE_STEPS_TEXT)
        var b = text.as_bytes()
        var names = String(UC_NAMES)
        var name_bytes = names.as_bytes()
        var next_cp = 0
        var assigned = List[Int]()
        var ages_read = False
        var line = 0
        while line < len(b):  # small-loop(the table's lines, once per load)
            var f = List[Int]()  # the fields' starts; the last is past the line's end
            f.append(line)
            var stop = line
            while stop < len(b) and b[stop] != 10:  # small-loop(the bytes of one line)
                if b[stop] == 9:
                    f.append(stop + 1)
                stop += 1
            f.append(stop + 1)
            var tag = Int(b[line])
            line = stop + 1
            if tag == ord("#"):
                continue
            var cp = _hex(b, f[1], f[2] - 1)
            if tag == ord("G"):
                var code = -1
                for k in range(30):  # small-loop(the thirty categories)
                    if name_bytes[2 * k] == b[f[3]] and name_bytes[2 * k + 1] == b[f[3] + 1]:
                        code = k
                if code < 0:
                    raise Error("RuntimeError: a Unicode table of the tokenizer names an unknown category")
                if cp > next_cp:
                    self._category_run(next_cp, UC_CN)
                self._category_run(cp, code)
                next_cp = _hex(b, f[2], f[3] - 1) + 1
            elif tag == ord("W"):
                self.lower[cp] = _hex_list(b, f[2], f[3] - 1)
            elif tag == ord("F"):
                self.fold[cp] = _hex(b, f[2], f[3] - 1)
            elif tag == ord("M"):
                var row: List[Int] = [cp]
                row.extend(_hex_list(b, f[2], f[3] - 1))
                self.fold_long.append(row^)
            elif tag == ord("K"):
                # the normalization forms' limit (tokenizer/impl/unicode_nfc.mojo NORMALIZATION_UNICODE_LIMIT)
                if not ages_read:
                    assigned = normalization_assigned()
                    ages_read = True
                if assigned_has(assigned, cp):
                    self.forms.compat[cp] = _hex_list(b, f[2], f[3] - 1)
            else:
                raise Error("RuntimeError: a Unicode table of the tokenizer has an unknown line")
        if next_cp < 0x110000:
            self._category_run(next_cp, UC_CN)
        self.characters_loaded = True

    def need_properties(mut self) raises:
        """Scripts and binary properties."""
        if self.properties_loaded:
            return
        if String(UNICODE_PROPERTIES_VERSION) != String(UNICODE_VERSION_PINNED):
            raise Error("RuntimeError: mojolearn: internal error in the tokenizer: its Unicode properties table is "
                        + "Unicode " + String(UNICODE_PROPERTIES_VERSION) + ", the tokenizer pins "
                        + String(UNICODE_VERSION_PINNED) + "; please report it")
        var place = Dict[String, Int]()
        var text = String(UNICODE_PROPERTIES_TEXT)
        for part in text.split("\n"):  # small-loop(the table's lines, once per load)
            var row = String(part)
            if row.byte_length() == 0 or row.startswith("#"):
                continue
            var f = row.split("\t")
            var tag = String(f[0])
            if tag == "V":
                continue  # the Age rows: the normalization forms read them (tokenizer/impl/unicode_nfc.mojo)
            if tag == "A":
                self.alias_names.append(String(f[1]))
                self.alias_of.append(String(f[2]))
                continue
            var first = _hex(f[1].as_bytes(), 0, len(f[1].as_bytes()))
            var last = _hex(f[2].as_bytes(), 0, len(f[2].as_bytes()))
            var name = String(f[3])
            if tag == "S":
                var at = place.get(name)
                var k = at.value() if at else len(self.script_names)
                if not at:
                    place[name.copy()] = k
                    self.script_names.append(name^)
                self.script_first.append(first)
                self.script_last.append(last)
                self.script_of.append(k)
            else:
                var n = len(self.property_names)
                if n == 0 or self.property_names[n - 1] != name:
                    self.property_names.append(name^)
                    self.property_ranges.append(List[Int]())
                    n += 1
                self.property_ranges[n - 1].append(first)
                self.property_ranges[n - 1].append(last)
        self.properties_loaded = True

    def category(self, cp: Int) -> Int:
        """The UC_* of a code point (`need_characters` first); UC_CN for a
        byte that is no character (-1)."""
        if cp < 0:
            return UC_CN
        var lo = 0
        var hi = len(self.category_first) - 1
        while lo < hi:  # small-loop(one binary search)
            var mid = (lo + hi + 1) // 2
            if self.category_first[mid] <= cp:
                lo = mid
            else:
                hi = mid - 1
        return self.category_of[lo]

    def is_in(self, cp: Int, bits: Int) -> Bool:
        """Whether the character's category is one of `bits` (1 << UC_*)."""
        return (bits >> self.category(cp)) & 1 == 1

    def category_ranges(self, bits: Int) -> List[Int]:
        """[first, last] pairs, ascending, of the categories `bits`."""
        var pairs = List[Int]()
        for k in range(len(self.category_of)):  # small-loop(the category runs, once per class of a regex)
            if (bits >> self.category_of[k]) & 1 == 0:
                continue
            var first = self.category_first[k]
            var last = self.category_first[k + 1] - 1 if k + 1 < len(self.category_first) else 0x10FFFF
            if len(pairs) > 0 and pairs[len(pairs) - 1] + 1 == first:
                pairs[len(pairs) - 1] = last
            else:
                pairs.append(first)
                pairs.append(last)
        return pairs^

    def append_lower(self, cp: Int, mut dst: List[UInt8]) raises:
        """The lowercase of one character, as UTF-8 (each character alone, as
        the format's Lowercase step maps it: no final-sigma rule)."""
        if cp < 0x80:
            dst.append(UInt8(cp + 32 if cp >= 65 and cp <= 90 else cp))
            return
        if cp not in self.lower:
            utf8_append_codepoint(dst, cp)
            return
        ref parts = self.lower[cp]
        for i in range(len(parts)):  # small-loop(one character's lowercase: one or two)
            utf8_append_codepoint(dst, parts[i])

    def simple_fold(self, cp: Int) -> Int:
        var found = self.fold.get(cp)
        return found.value() if found else cp

    def script(self, cp: Int) -> Int:
        """The index of the character's script in `script_names`, or -1
        (`need_properties` first)."""
        var lo = 0
        var hi = len(self.script_first) - 1
        while lo <= hi:  # small-loop(one binary search)
            var mid = (lo + hi) // 2
            if cp < self.script_first[mid]:
                hi = mid - 1
            elif cp > self.script_last[mid]:
                lo = mid + 1
            else:
                return self.script_of[mid]
        return -1


def is_word_char(cp: Int, tables: StepTables) -> Bool:
    """Rust's regex class `\\w`: Alphabetic, every mark, Decimal_Number,
    Connector_Punctuation and Join_Control (`need_characters` first).
    Alphabetic outside the letters, letter numbers and marks is the circled
    and squared Latin letters."""
    if cp < 0x80:
        return (cp >= 48 and cp <= 57) or (cp >= 65 and cp <= 90) or (cp >= 97 and cp <= 122) or cp == 95
    return (
        tables.is_in(cp, UC_LETTER | UC_MARK | (1 << UC_ND) | (1 << UC_NL) | (1 << UC_PC))
        or cp == 0x200C or cp == 0x200D or (cp >= 0x24B6 and cp <= 0x24E9) or (cp >= 0x1F130 and cp <= 0x1F149)
        or (cp >= 0x1F150 and cp <= 0x1F169) or (cp >= 0x1F170 and cp <= 0x1F189)
    )
