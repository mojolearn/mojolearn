# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The decoder steps ByteLevel, Replace, ByteFallback, Fuse, Strip,
Metaspace, BPEDecoder and CTC (tokenizer/step_types.mojo, the decoder form),
over the token texts, one pass each; serial by nature (one decode).
"""
from tokenizer.impl.byte_unicode import codepoint_to_byte
from tokenizer.impl.unicode_steps import char_at
from tokenizer.metaspace import metaspace_decode
from tokenizer.normalize_steps import replace_matches
from tokenizer.step_types import TextStep, TokenTexts
from tokenizer.tokenizer_text import utf8_decode_into, utf8_policy_code
from tokenizer.wordpiece_decoder import replace_all, wordpiece_cleanup


def decode_byte_level_bytes(tokens: TokenTexts) -> List[UInt8]:
    """The bytes the chain's tokens spell in the byte-level alphabet; a token
    with a character outside it stands for its own bytes."""
    var inverse = codepoint_to_byte()
    var dst = List[UInt8](capacity=len(tokens.text))
    for k in range(tokens.count()):  # small-loop(the tokens of one decode)
        var token = Span(tokens.text)[tokens.bounds[k] : tokens.bounds[k + 1]]
        var began = len(dst)
        var i = 0
        while i < len(token):  # small-loop(one token's characters)
            var s = char_at(token, i)
            if s[0] < 0 or s[0] >= len(inverse) or inverse[s[0]] < 0:
                dst.resize(began, UInt8(0))
                dst.extend(token)
                break
            dst.append(UInt8(inverse[s[0]]))
            i += s[1]
    return dst^


def decode_byte_level(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    """One token: the bytes read as UTF-8, a malformed stretch as U+FFFD."""
    var raw = decode_byte_level_bytes(tokens)
    utf8_decode_into(Int(raw.unsafe_ptr()), len(raw), utf8_policy_code(String("replace")), dst.text)
    _ = len(raw)
    dst.close()


def decode_replace(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    for k in range(tokens.count()):  # small-loop(the tokens of one decode)
        replace_matches(step, Span(tokens.text)[tokens.bounds[k] : tokens.bounds[k + 1]], dst.text)
        dst.close()


@always_inline
def _hex_digit(c: UInt8) -> Int:
    var v = Int(c)
    if v >= 48 and v <= 57:
        return v - 48
    if v >= 65 and v <= 70:
        return v - 55
    if v >= 97 and v <= 102:
        return v - 87
    return -1


def _byte_of(token: Span[UInt8, _]) -> Int:
    """The byte a token `<0xHH>` spells, or -1: the library reads the two characters with Rust's
    `u8::from_str_radix(.., 16)` (decoders/byte_fallback.rs:30-31), which also takes a `+` before one digit."""
    if len(token) != 6 or token[0] != 60 or token[1] != 48 or token[2] != 120 or token[5] != 62:
        return -1
    var low = _hex_digit(token[4])
    if token[3] == 43:  # '+'
        return low
    var high = _hex_digit(token[3])
    return 16 * high + low if high >= 0 and low >= 0 else -1


def _close_bytes(mut held: List[UInt8], mut dst: TokenTexts):
    """A run of byte tokens as one token when it is UTF-8, else one U+FFFD a
    byte."""
    if len(held) == 0:
        return
    var whole = True
    var i = 0
    while i < len(held):  # small-loop(one run's characters)
        var s = char_at(Span(held), i)
        if s[0] < 0:
            whole = False
            break
        i += s[1]
    if whole:
        dst.add(Span(held))
    else:
        for _ in range(len(held)):  # small-loop(one run's bytes)
            dst.text.append(0xEF)
            dst.text.append(0xBF)
            dst.text.append(0xBD)
            dst.close()
    held.clear()


def decode_byte_fallback(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    var held = List[UInt8]()
    for k in range(tokens.count()):  # small-loop(the tokens of one decode)
        var token = Span(tokens.text)[tokens.bounds[k] : tokens.bounds[k + 1]]
        var byte = _byte_of(token)
        if byte >= 0:
            held.append(UInt8(byte))
            continue
        _close_bytes(held, dst)
        dst.add(token)
    _close_bytes(held, dst)


def decode_fuse(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    dst.add(Span(tokens.text))


def decode_strip(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    """Up to `number` of the character taken from each token's start and up to
    `number_b` from its end."""
    var mark = Span(step.text)
    var m = len(mark)
    for k in range(tokens.count()):  # small-loop(the tokens of one decode)
        var lo = tokens.bounds[k]
        var hi = tokens.bounds[k + 1]
        var left = step.number
        while left > 0 and m > 0 and lo + m <= hi:  # small-loop(the step's start count)
            var same = True
            for i in range(m):  # small-loop(one character's bytes)
                if tokens.text[lo + i] != mark[i]:
                    same = False
            if not same:
                break
            lo += m
            left -= 1
        left = step.number_b
        while left > 0 and m > 0 and hi - m >= lo:  # small-loop(the step's stop count)
            var same = True
            for i in range(m):  # small-loop(one character's bytes)
                if tokens.text[hi - m + i] != mark[i]:
                    same = False
            if not same:
                break
            hi -= m
            left -= 1
        dst.add(Span(tokens.text)[lo:hi])


def decode_metaspace(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    dst.bounds.clear()
    metaspace_decode(step.metaspace.value(), Span(tokens.text), tokens.bounds, dst.text, dst.bounds)


def _replaced(token: Span[UInt8, _], pattern: List[UInt8], content: Span[UInt8, _]) -> List[UInt8]:
    """Rust's `str::replace` (decoders/bpe.rs:34, ctc.rs:50-53): every occurrence of `pattern` replaced; an empty
    pattern occurs before every character and at the end, so `content` is put there."""
    if len(pattern) == 0:
        var put = List[UInt8](capacity=len(token) + (len(token) + 1) * len(content))
        var i = 0
        while i < len(token):  # small-loop(one token's characters)
            put.extend(content)
            var stop = i + char_at(token, i)[1]
            put.extend(token[i:stop])
            i = stop
        put.extend(content)
        return put^
    return replace_all(token, Span(pattern), content)


def decode_bpe(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    """The end-of-word suffix as a space, as nothing in the last token."""
    var n = tokens.count()
    var space: List[UInt8] = [32]
    for k in range(n):  # small-loop(the tokens of one decode)
        var token = Span(tokens.text)[tokens.bounds[k] : tokens.bounds[k + 1]]
        var text = _replaced(token, step.text, Span(space)[0 : 0 if k + 1 == n else 1])
        dst.add(Span(text))


def decode_ctc(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    """Equal neighbours once, the pad token out, the clean-up and the word
    delimiter as a space; a token left empty is dropped."""
    var space: List[UInt8] = [32]
    for k in range(tokens.count()):  # small-loop(the tokens of one decode)
        var token = Span(tokens.text)[tokens.bounds[k] : tokens.bounds[k + 1]]
        if k > 0 and tokens.bounds[k] - tokens.bounds[k - 1] == len(token):
            var same = True
            for i in range(len(token)):  # small-loop(one token's bytes)
                if tokens.text[tokens.bounds[k - 1] + i] != token[i]:
                    same = False
                    break
            if same:
                continue
        var text = _replaced(token, step.text, Span(space)[0:0])
        if step.flag_a:
            var clean = wordpiece_cleanup(Span(text))
            text = _replaced(Span(clean), step.content, Span(space))
        if len(text) > 0:
            dst.add(Span(text))
