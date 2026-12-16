# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `BertNormalizer` step of a tokenizer.json and the general bodies it composes (Hugging Face tokenizers 0.22.2,
src/normalizers/bert.rs), each usable alone by any other step.

THE OPTIONS (`bert_normalizer_from_json`; an absent or null member takes the format's default):

  clean_text            true: drop U+0000, U+FFFD and every "other" character (general category C*) but \\t \\n \\r,
                        then write every white-space character (White_Space, and \\t \\n \\r) as one space
  handle_chinese_chars  true: put a space before and after every CJK ideograph (the ranges of `is_cjk_ideograph`)
  strip_accents         null (the default) follows `lowercase`; true: canonical decomposition (NFD) and every
                        nonspacing mark (Mn) dropped; false: nothing
  lowercase             true: every character replaced by its full lowercase (`char::to_lowercase`)

The four run in that order, each over the whole segment, as the format's step does.

THE BODIES (code points in, code points out; `bert_normalize` decodes and encodes once):

  clean_text_into, cjk_space_into, canonical_decompose (NFD: full canonical decomposition, then the stable canonical
  ordering of each run of marks, over the NFC module's tables), drop_nonspacing_marks, lowercase_into_all.

FAST BODY: a text of ASCII bytes only takes `_bert_ascii`, one pass over the bytes (NFD, the CJK ranges and the
marks cannot occur; clean_text and lowercase are byte rules). It is chosen by a property of the input (every byte
< 0x80), gives the general body's bytes, and the native check checks/native_tests/wordpiece_check.mojo compares the
two on ASCII texts.

Cost (AGENTS.md "Care"): one decode and one encode per segment and one pass per option that is on, each O(code
points) with a binary search or a dictionary lookup per code point; NFD reads the decomposition dictionary only off
ASCII. Serial by nature within one segment (the steps read the code points in order); the callers run whole
documents on separate cores.
"""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, json_member
from tokenizer.impl.unicode_nfc import NfcTables, _decompose_into, _class
from tokenizer.impl.unicode_props import UnicodeProps, utf8_at, utf8_width, utf8_append

comptime STRIP_ACCENTS_FOLLOW = -1
"""strip_accents null: follow `lowercase`."""


struct BertNormalizer(Copyable, Movable):
    """One BertNormalizer step: its four options (`strip_accents` STRIP_ACCENTS_FOLLOW, 0 or 1)."""

    var clean_text: Bool
    var handle_chinese_chars: Bool
    var strip_accents: Int
    var lowercase: Bool

    def __init__(out self, clean_text: Bool, handle_chinese_chars: Bool, strip_accents: Int, lowercase: Bool):
        self.clean_text = clean_text
        self.handle_chinese_chars = handle_chinese_chars
        self.strip_accents = strip_accents
        self.lowercase = lowercase

    def strips(self) -> Bool:
        """strip_accents as it acts: null follows lowercase."""
        if self.strip_accents == STRIP_ACCENTS_FOLLOW:
            return self.lowercase
        return self.strip_accents == 1

    def needs_nfd(self) -> Bool:
        return self.strips()


def _bool_option(doc: JsonDoc, step: Int, key: String, default: Bool) raises -> Bool:
    var v = json_member(doc, step, key)
    if v < 0 or doc.kind[v] == JSON_NULL:
        return default
    if doc.kind[v] == JSON_TRUE:
        return True
    if doc.kind[v] == JSON_FALSE:
        return False
    raise Error("TypeError: tokenizer: normalizer BertNormalizer option " + key + " must be a bool")


def bert_normalizer_from_json(doc: JsonDoc, step: Int) raises -> BertNormalizer:
    """The step's options from its JSON object (the format's defaults: true, true, null, true)."""
    var strip = STRIP_ACCENTS_FOLLOW
    var v = json_member(doc, step, "strip_accents")
    if v >= 0 and doc.kind[v] != JSON_NULL:
        if doc.kind[v] == JSON_TRUE:
            strip = 1
        elif doc.kind[v] == JSON_FALSE:
            strip = 0
        else:
            raise Error("TypeError: tokenizer: normalizer BertNormalizer option strip_accents must be a bool or null")
    return BertNormalizer(
        _bool_option(doc, step, "clean_text", True),
        _bool_option(doc, step, "handle_chinese_chars", True),
        strip,
        _bool_option(doc, step, "lowercase", True),
    )


@always_inline
def is_cjk_ideograph(cp: Int) -> Bool:
    """The ranges the format's `handle_chinese_chars` spaces (bert.rs `is_chinese_char`, as written there: its fifth
    range starts at U+2B920)."""
    return ((cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0x3400 and cp <= 0x4DBF) or (cp >= 0x20000 and cp <= 0x2A6DF)
            or (cp >= 0x2A700 and cp <= 0x2B73F) or (cp >= 0x2B740 and cp <= 0x2B81F)
            or (cp >= 0x2B920 and cp <= 0x2CEAF) or (cp >= 0xF900 and cp <= 0xFAFF)
            or (cp >= 0x2F800 and cp <= 0x2FA1F))


@always_inline
def _is_control(props: UnicodeProps, cp: Int) -> Bool:
    """bert.rs `is_control`: \\t \\n \\r are not; any other "other" character is."""
    if cp == 9 or cp == 10 or cp == 13:
        return False
    return props.is_other(cp)


def decode_code_points(src: Span[UInt8, _], mut cps: List[Int]):
    """The code points of a UTF-8 text appended (the text is valid UTF-8: the reader admitted it)."""
    var p = 0
    var n = len(src)
    while p < n:  # small-loop(the bytes of one segment: one decode pass)
        cps.append(utf8_at(src, p))
        p += utf8_width(src[p])


def encode_code_points(cps: List[Int], mut dst: List[UInt8]):
    for i in range(len(cps)):  # small-loop(the code points of one segment: one encode pass)
        utf8_append(dst, cps[i])


def clean_text_into(props: UnicodeProps, src: List[Int], mut dst: List[Int]):
    """clean_text: U+0000, U+FFFD and the control characters dropped, every white-space character a space."""
    for i in range(len(src)):  # small-loop(the code points of one segment)
        var cp = src[i]
        if cp == 0 or cp == 0xFFFD or _is_control(props, cp):
            continue
        dst.append(32 if props.is_white_space(cp) else cp)


def cjk_space_into(src: List[Int], mut dst: List[Int]):
    """handle_chinese_chars: a space before and after every CJK ideograph."""
    for i in range(len(src)):  # small-loop(the code points of one segment)
        var cp = src[i]
        if is_cjk_ideograph(cp):
            dst.append(32)
            dst.append(cp)
            dst.append(32)
        else:
            dst.append(cp)


def canonical_decompose(nfc: NfcTables, src: List[Int]) raises -> List[Int]:
    """NFD: the full canonical decomposition of every code point, then a stable insertion sort of each run of nonzero
    combining classes (the first two passes of tokenizer/impl/unicode_nfc.mojo `nfc_normalize`, without
    composition)."""
    var d = List[Int](capacity=len(src) + 8)
    for i in range(len(src)):  # small-loop(the code points of one segment: one decomposition pass)
        _decompose_into(nfc, src[i], d)
    var classes = List[Int](capacity=len(d))
    for i in range(len(d)):  # small-loop(the decomposed code points)
        classes.append(_class(nfc, d[i]))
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
    return d^


def drop_nonspacing_marks(props: UnicodeProps, src: List[Int], mut dst: List[Int]):
    """Every nonspacing mark (Mn) dropped."""
    for i in range(len(src)):  # small-loop(the code points of one segment)
        if not props.is_mark_nonspacing(src[i]):
            dst.append(src[i])


def lowercase_into_all(props: UnicodeProps, src: List[Int], mut dst: List[Int]):
    """Every code point replaced by its full lowercase."""
    for i in range(len(src)):  # small-loop(the code points of one segment)
        props.lowercase_into(src[i], dst)


def _is_ascii(src: Span[UInt8, _]) -> Bool:
    for i in range(len(src)):  # small-loop(one scan of the segment)
        if src[i] >= 0x80:
            return False
    return True


def _bert_ascii(step: BertNormalizer, src: Span[UInt8, _], mut dst: List[UInt8]):
    """The step over an ASCII text, byte by byte: the general body's result (NFD, marks and the CJK ranges do not
    occur below U+0080; the controls are U+0000..U+001F but \\t \\n \\r, and U+007F; \\t \\n \\r and the four
    other ASCII white spaces U+000B, U+000C (controls, dropped first) and U+0020)."""
    for i in range(len(src)):  # small-loop(the bytes of one segment)
        var c = Int(src[i])
        if step.clean_text:
            if c == 9 or c == 10 or c == 13:
                c = 32
            elif c < 32 or c == 127:
                continue
        if step.lowercase and c >= 65 and c <= 90:
            c += 32
        dst.append(UInt8(c))


def bert_normalize_general(step: BertNormalizer, props: UnicodeProps, nfc: NfcTables, src: Span[UInt8, _],
                           mut dst: List[UInt8]) raises:
    """The step's general body: the segment's normalized bytes appended to `dst`."""
    var cps = List[Int](capacity=len(src))
    decode_code_points(src, cps)
    if step.clean_text:
        var stage = List[Int](capacity=len(cps))
        clean_text_into(props, cps, stage)
        cps = stage^
    if step.handle_chinese_chars:
        var stage = List[Int](capacity=len(cps) + 8)
        cjk_space_into(cps, stage)
        cps = stage^
    if step.strips():
        var decomposed = canonical_decompose(nfc, cps)
        var stage = List[Int](capacity=len(decomposed))
        drop_nonspacing_marks(props, decomposed, stage)
        cps = stage^
    if step.lowercase:
        var stage = List[Int](capacity=len(cps) + 4)
        lowercase_into_all(props, cps, stage)
        cps = stage^
    encode_code_points(cps, dst)


def bert_normalize(step: BertNormalizer, props: UnicodeProps, nfc: NfcTables, src: Span[UInt8, _],
                   mut dst: List[UInt8]) raises:
    """The step: the segment's normalized bytes appended to `dst` (the ASCII body for an ASCII segment)."""
    if _is_ascii(src):
        _bert_ascii(step, src, dst)
        return
    bert_normalize_general(step, props, nfc, src, dst)
