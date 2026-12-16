# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The normalizer steps NFC, NFD, NFKC, NFKD, Lowercase, Strip, Prepend,
Replace and ByteLevel (tokenizer/step_types.mojo, the normalizer form), and
the two things pattern steps share: every match of a step's pattern, and
replacing them. One linear pass each; serial by nature (one section of one
text)."""
from tokenizer.impl.byte_unicode import byte_to_codepoint
from tokenizer.impl.regex import RegexScratch, regex_find_all, text_find_all
from tokenizer.impl.unicode_nfc import nfc_is_ascii, normalize_form, utf8_append_codepoint
from tokenizer.impl.unicode_steps import StepTables, char_at, char_before
from tokenizer.step_types import TextStep, NORM_NFC, NORM_NFD, NORM_NFKC
from tokenizer.vocab import added_white_space


def step_matches(step: TextStep, text: Span[UInt8, _], mut found: List[Int]):
    """Every match of the step's pattern in a non-empty text, left to right,
    as [start, end] pairs."""
    if len(text) == 0:
        return
    if step.regex:
        var scratch = RegexScratch()
        regex_find_all(step.regex.value(), text, scratch, found)
    else:
        text_find_all(Span(step.text), text, found)


def replace_matches(step: TextStep, text: Span[UInt8, _], mut dst: List[UInt8]):
    """`text` with every match of the step's pattern replaced by its content."""
    var found = List[Int]()
    step_matches(step, text, found)
    var at = 0
    for k in range(0, len(found), 2):  # small-loop(one text's matches)
        dst.extend(text[at : found[k]])
        dst.extend(Span(step.content))
        at = found[k + 1]
    dst.extend(text[at : len(text)])


def byte_level_text(text: Span[UInt8, _], mut dst: List[UInt8]):
    """Every byte as the character the byte-level alphabet gives it."""
    var alphabet = byte_to_codepoint()
    for i in range(len(text)):  # small-loop(one text's bytes: one pass)
        utf8_append_codepoint(dst, alphabet[Int(text[i])])


def normalize_form_step(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises -> Bool:
    if nfc_is_ascii(text):
        dst.extend(text)
    elif step.kind == NORM_NFC:
        dst = normalize_form[False, True](tables.forms, text)
    elif step.kind == NORM_NFD:
        dst = normalize_form[False, False](tables.forms, text)
    elif step.kind == NORM_NFKC:
        dst = normalize_form[True, True](tables.forms, text)
    else:
        dst = normalize_form[True, False](tables.forms, text)
    return True


def normalize_lowercase(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises -> Bool:
    var i = 0
    while i < len(text):  # small-loop(one text's characters: one pass)
        var s = char_at(text, i)
        if s[0] < 0:
            dst.append(text[i])
        else:
            tables.append_lower(s[0], dst)
        i += s[1]
    return True


def normalize_strip(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises -> Bool:
    var lo = 0
    var hi = len(text)
    if step.flag_a:
        while lo < hi:  # small-loop(the white space at one text's start)
            var s = char_at(text, lo)
            if not added_white_space(s[0]):
                break
            lo += s[1]
    if step.flag_b:
        while hi > lo:  # small-loop(the white space at one text's end)
            var s = char_before(text, hi)
            if not added_white_space(s[0]):
                break
            hi -= s[1]
    dst.extend(text[lo:hi])
    return lo == 0


def normalize_prepend(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises -> Bool:
    if len(text) > 0:
        dst.extend(Span(step.content))
        dst.extend(text)
    return True


def normalize_replace(step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]) raises -> Bool:
    if len(step.content) == 0:
        # the text's first character is gone when a match stands at its start
        var found = List[Int]()
        step_matches(step, text, found)
        if len(found) > 0 and found[0] == 0 and found[1] > 0:
            replace_matches(step, text, dst)
            return False
    replace_matches(step, text, dst)
    return True


def normalize_byte_level(
    step: TextStep, tables: StepTables, text: Span[UInt8, _], mut dst: List[UInt8]
) raises -> Bool:
    byte_level_text(text, dst)
    return True
