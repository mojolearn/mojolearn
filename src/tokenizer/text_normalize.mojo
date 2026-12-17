# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `BertNormalizer` step of a tokenizer.json (Hugging Face tokenizers 0.22.2, src/normalizers/bert.rs) and the
general bodies it composes, each usable by any other step.

THE OPTIONS (`bert_normalizer_from_json`; the format's reader requires the three bools, bert.rs:49-62, and takes an
absent strip_accents as null), on the TextStep (tokenizer/step_types.mojo NORM_BERT): flag_a clean_text, flag_b
handle_chinese_chars, flag_c lowercase, number strip_accents (-1 null: follows lowercase; 0 false; 1 true).

THE STEP (`bert_normalize`), each part over the whole text, in this order:

  clean_text            drop U+0000, U+FFFD and every "other" character but \\t \\n \\r, then write every white-space
                        character (White_Space) as one space (`clean_text_bytes`)
  handle_chinese_chars  a space before and after every CJK ideograph (`is_cjk_ideograph`, `cjk_space_bytes`)
  strip_accents         canonical decomposition (NFD), then every nonspacing mark dropped
                        (`drop_nonspacing_marks_bytes`)

"Other" and "nonspacing mark" are the lists of the Rust crate the format calls (unicode_categories 0.1.1: its Cc, Cf
and Co lists, which hold no Cn and no Cs, with the three private use areas whole; its Mn list), kept in
tokenizer/impl/category_lists_table.mojo (tools/tokenizer/gen_category_lists.py), not the pinned Unicode database's
categories, which differ from them for characters assigned since.
  lowercase             every character replaced by its full lowercase, each alone (StepTables `append_lower`)

It answers False when the text's first character was removed (clean_text, or a text that starts with a mark under
strip_accents), as every normalizer of the pipeline does.

FAST BODY: a text of ASCII bytes takes `bert_ascii`, one pass over the bytes (NFD, the marks and the CJK ranges do not
occur below U+0080; clean_text and lowercase are byte rules there). It is chosen by a property of the input (every
byte < 0x80), gives the general body's bytes, and checks/native_tests/wordpiece_check.mojo compares the two.

Cost (AGENTS.md "Care"): per text one pass per option that is on, each O(bytes) with a binary search over a class's
runs per non-ASCII character; NFD is the unicode_nfc body. Serial by nature within one text; the pipeline
runs documents and pieces on every core (tokenizer/pipeline.mojo).
"""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, json_member
from tokenizer.impl.unicode_nfc import normalize_form
from tokenizer.impl.category_lists_table import CATEGORY_OTHER_RANGES, CATEGORY_MARK_NONSPACING_RANGES
from tokenizer.impl.unicode_steps import StepTables, char_at
from tokenizer.step_types import TextStep, NORM_BERT
from tokenizer.vocab import added_white_space

comptime STRIP_ACCENTS_FOLLOW = -1
"""strip_accents null: follow lowercase."""


def _bool_option(doc: JsonDoc, step: Int, key: String) raises -> Bool:
    """A bool the format's reader requires (normalizers/bert.rs:49-62: a plain bool field, no serde default)."""
    var v = json_member(doc, step, key)
    if v < 0 or doc.kind[v] == JSON_NULL:
        raise Error("ValueError: tokenizer: normalizer BertNormalizer lacks " + key + ", which the format requires")
    if doc.kind[v] == JSON_TRUE:
        return True
    if doc.kind[v] == JSON_FALSE:
        return False
    raise Error("TypeError: tokenizer: normalizer BertNormalizer option " + key + " must be a bool")


def bert_normalizer_from_json(doc: JsonDoc, node: Int, mut tables: StepTables) raises -> TextStep:
    """The step's options (clean_text, handle_chinese_chars and lowercase required; strip_accents absent or null
    follows lowercase); the tables it reads loaded once."""
    var step = TextStep(NORM_BERT)
    step.flag_a = _bool_option(doc, node, String("clean_text"))
    step.flag_b = _bool_option(doc, node, String("handle_chinese_chars"))
    step.flag_c = _bool_option(doc, node, String("lowercase"))
    step.number = STRIP_ACCENTS_FOLLOW
    var v = json_member(doc, node, "strip_accents")
    if v >= 0 and doc.kind[v] != JSON_NULL:
        if doc.kind[v] == JSON_TRUE:
            step.number = 1
        elif doc.kind[v] == JSON_FALSE:
            step.number = 0
        else:
            raise Error("TypeError: tokenizer: normalizer BertNormalizer option strip_accents must be a bool or null")
    if step.flag_c:
        tables.need_characters()  # the lowercase mapping
    if bert_strips(step):
        tables.need_forms()
    return step^


@always_inline
def bert_strips(step: TextStep) -> Bool:
    """strip_accents as it acts: null follows lowercase."""
    if step.number == STRIP_ACCENTS_FOLLOW:
        return step.flag_c
    return step.number == 1


@always_inline
def is_cjk_ideograph(cp: Int) -> Bool:
    """The ranges the format's handle_chinese_chars spaces (bert.rs `is_chinese_char`, as written there: its sixth
    range starts at U+2B920)."""
    return ((cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0x3400 and cp <= 0x4DBF) or (cp >= 0x20000 and cp <= 0x2A6DF)
            or (cp >= 0x2A700 and cp <= 0x2B73F) or (cp >= 0x2B740 and cp <= 0x2B81F)
            or (cp >= 0x2B920 and cp <= 0x2CEAF) or (cp >= 0xF900 and cp <= 0xFAFF)
            or (cp >= 0x2F800 and cp <= 0x2FA1F))


def _hex6(table: Span[UInt8, _], at: Int) -> Int:
    var value = 0
    for k in range(6):  # small-loop(the six digits of one code point)
        var c = Int(table[at + k])
        value = value * 16 + (c - 48 if c <= 57 else c - 55)
    return value


def category_list_has(table: StaticString, cp: Int) -> Bool:
    """`cp` is in one of the class's runs (tokenizer/impl/category_lists_table.mojo: records of twelve hex digits,
    first then last, ascending). Binary search in place; no allocation."""
    var view = table.as_bytes()
    var lo = 0
    var hi = len(view) // 12 - 1
    while lo <= hi:  # small-loop(binary search over the runs: about ten steps)
        var mid = (lo + hi) // 2
        if cp < _hex6(view, 12 * mid):
            hi = mid - 1
        elif cp > _hex6(view, 12 * mid + 6):
            lo = mid + 1
        else:
            return True
    return False


@always_inline
def _is_control(cp: Int) -> Bool:
    """bert.rs `is_control`: \\t \\n \\r are not; a character of the crate's `is_other` lists is (its Cc, Cf and Co
    lists: no Cn, no Cs; tools/tokenizer/gen_category_lists.py)."""
    if cp == 9 or cp == 10 or cp == 13:
        return False
    return category_list_has(CATEGORY_OTHER_RANGES, cp)


def _copy_char(text: Span[UInt8, _], i: Int, w: Int, mut dst: List[UInt8]):
    for k in range(w):  # small-loop(the bytes of one character)
        dst.append(text[i + k])


def clean_text_bytes(tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """clean_text appended to `dst`; False when the first character was dropped."""
    var first_kept = True
    var i = 0
    while i < len(text):  # small-loop(the bytes of one text: one pass)
        var c = char_at(text, i)
        if c[0] == 0 or c[0] == 0xFFFD or _is_control(c[0]):
            if i == 0:
                first_kept = False
        elif added_white_space(c[0]):
            dst.append(32)
        else:
            _copy_char(text, i, c[1], dst)
        i += c[1]
    return first_kept


def cjk_space_bytes(text: Span[UInt8, _], mut dst: List[UInt8]):
    """handle_chinese_chars: a space before and after every CJK ideograph."""
    var i = 0
    while i < len(text):  # small-loop(the bytes of one text: one pass)
        var c = char_at(text, i)
        if is_cjk_ideograph(c[0]):
            dst.append(32)
            _copy_char(text, i, c[1], dst)
            dst.append(32)
        else:
            _copy_char(text, i, c[1], dst)
        i += c[1]


def drop_nonspacing_marks_bytes(tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """Every nonspacing mark (Mn) dropped; False when the first character was one."""
    var first_kept = True
    var i = 0
    while i < len(text):  # small-loop(the bytes of one text: one pass)
        var c = char_at(text, i)
        if c[0] >= 0x300 and category_list_has(CATEGORY_MARK_NONSPACING_RANGES, c[0]):
            if i == 0:
                first_kept = False
        else:
            _copy_char(text, i, c[1], dst)
        i += c[1]
    return first_kept


def nfd_valid_runs(tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises:
    """The canonical decomposition of every run of well-formed characters, appended to `dst`; a byte that starts no
    character is kept as it is between them (encode_bytes reads any bytes; a text is one run). One pass."""
    var n = len(text)
    var run = 0
    var i = 0
    while i < n:  # small-loop(the bytes of one text: one pass)
        var c = char_at(text, i)
        if c[0] < 0:
            if run < i:
                var part = normalize_form[False, False](tables.forms, text[run:i])
                dst.extend(Span(part))
            dst.append(text[i])
            run = i + 1
        i += c[1]
    if run < n:
        var part = normalize_form[False, False](tables.forms, text[run:n])
        dst.extend(Span(part))


def lowercase_bytes(tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises:
    """Every character replaced by its full lowercase (a byte that starts no character is kept as it is)."""
    var i = 0
    while i < len(text):  # small-loop(the bytes of one text: one pass)
        var c = char_at(text, i)
        if c[0] < 0:
            dst.append(text[i])
        else:
            tables.append_lower(c[0], dst)
        i += c[1]


def _is_ascii(text: Span[UInt8, _]) -> Bool:
    for i in range(len(text)):  # small-loop(one scan of the text)
        if text[i] >= 0x80:
            return False
    return True


def bert_ascii(step: TextStep, text: Span[UInt8, _], mut dst: List[UInt8]) -> Bool:
    """The step over an ASCII text, byte by byte: the general body's result. Below U+0080 the C* characters are
    U+0000..U+001F and U+007F; of the white spaces U+0009..U+000D and U+0020, U+000B and U+000C are controls and
    dropped first, so \\t \\n \\r become spaces."""
    var first_kept = True
    for i in range(len(text)):  # small-loop(the bytes of one text)
        var c = Int(text[i])
        if step.flag_a:
            if c == 9 or c == 10 or c == 13:
                c = 32
            elif c < 32 or c == 127:
                if i == 0:
                    first_kept = False
                continue
        if step.flag_c and c >= 65 and c <= 90:
            c += 32
        dst.append(UInt8(c))
    return first_kept


def bert_normalize_general(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises -> Bool:
    """The step's general body (every part over the whole text)."""
    var first_kept = True
    var cur = List[UInt8](capacity=len(text))
    for i in range(len(text)):  # small-loop(the bytes of one text: the working copy)
        cur.append(text[i])
    if step.flag_a:
        var stage = List[UInt8](capacity=len(cur))
        if not clean_text_bytes(tables, Span(cur), stage):
            first_kept = False
        cur = stage^
    if step.flag_b:
        var stage = List[UInt8](capacity=len(cur) + 8)
        cjk_space_bytes(Span(cur), stage)
        cur = stage^
    if bert_strips(step) and not _is_ascii(Span(cur)):
        var decomposed = List[UInt8](capacity=len(cur) + 8)
        nfd_valid_runs(tables, Span(cur), decomposed)
        var stage = List[UInt8](capacity=len(decomposed))
        if not drop_nonspacing_marks_bytes(tables, Span(decomposed), stage) and first_kept:
            first_kept = False
        cur = stage^
    if step.flag_c:
        var stage = List[UInt8](capacity=len(cur) + 4)
        lowercase_bytes(tables, Span(cur), stage)
        cur = stage^
    for i in range(len(cur)):  # small-loop(the normalized bytes)
        dst.append(cur[i])
    return first_kept


def bert_normalize(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises -> Bool:
    """The BertNormalizer step (the pipeline's normalizer form): the ASCII body for an ASCII text."""
    if _is_ascii(text):
        return bert_ascii(step, text, dst)
    return bert_normalize_general(step, tables, text, dst)
