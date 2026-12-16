# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `WordPiece` decoder step of a tokenizer.json (Hugging Face tokenizers 0.22.2, src/decoders/wordpiece.rs) and
its `cleanup` body, which the CTC decoder shares.

THE OPTIONS (`wordpiece_decoder_from_json`): `prefix` ("##" when absent or null), `cleanup` (true when absent or
null).

THE STEP (`wordpiece_decode`), per token of the decode chain, in order: every token but the first loses its prefix
when it starts with it (the first occurrence, which is at its start), and gets a space in front otherwise; the first
token is kept as it is. Then, with cleanup, each token's text has these replaced, in this order, every occurrence
left to right: " ." ".", " ?" "?", " !" "!", " ," ",", " ' " "'", " n't" "n't", " 'm" "'m", " do not" " don't",
" 's" "'s", " 've" "'ve", " 're" "'re". The step keeps one text per token (the chain's next step, or the join,
reads them).

OUTPUT (the form every decoder step shares, as tokenizer/metaspace.mojo's): the chain's tokens are
`tokens[bounds[k] : bounds[k + 1]]`; their texts are appended to `text` with `text_bounds` one entry longer than the
tokens.

Cost (AGENTS.md "Care"): one pass over each token per replacement (eleven short patterns), no allocation but one
scratch list per token. Serial by nature over one decode (the first token is special); documents are decoded in
parallel by the callers.
"""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_TRUE, JSON_FALSE, JSON_STRING, json_member
from tokenizer.encoding import string_bytes
from tokenizer.wordpiece import append_bytes


struct WordPieceDecoder(Copyable, Movable):
    var prefix: List[UInt8]
    var cleanup: Bool

    def __init__(out self, var prefix: List[UInt8], cleanup: Bool):
        self.prefix = prefix^
        self.cleanup = cleanup


def wordpiece_decoder_from_json(doc: JsonDoc, step: Int) raises -> WordPieceDecoder:
    var prefix = String("##")
    var p = json_member(doc, step, "prefix")
    if p >= 0 and doc.kind[p] != JSON_NULL:
        if doc.kind[p] != JSON_STRING:
            raise Error("TypeError: tokenizer: decoder WordPiece prefix must be a string")
        prefix = doc.text[p].copy()
    var cleanup = True
    var c = json_member(doc, step, "cleanup")
    if c >= 0 and doc.kind[c] != JSON_NULL:
        if doc.kind[c] == JSON_TRUE:
            cleanup = True
        elif doc.kind[c] == JSON_FALSE:
            cleanup = False
        else:
            raise Error("TypeError: tokenizer: decoder WordPiece cleanup must be a bool")
    return WordPieceDecoder(string_bytes(prefix), cleanup)


def _at(data: Span[UInt8, _], p: Int, pattern: Span[UInt8, _]) -> Bool:
    if p + len(pattern) > len(data):
        return False
    for i in range(len(pattern)):  # small-loop(the bytes of one pattern)
        if data[p + i] != pattern[i]:
            return False
    return True


def replace_all(src: Span[UInt8, _], pattern: Span[UInt8, _], replacement: Span[UInt8, _]) -> List[UInt8]:
    """Every non-overlapping occurrence of `pattern`, left to right, replaced (Rust's `str::replace`)."""
    var dst = List[UInt8](capacity=len(src))
    var p = 0
    var n = len(src)
    while p < n:  # small-loop(the bytes of one token)
        if len(pattern) > 0 and _at(src, p, pattern):
            append_bytes(dst, replacement)
            p += len(pattern)
        else:
            dst.append(src[p])
            p += 1
    return dst^


def wordpiece_cleanup(src: Span[UInt8, _]) -> List[UInt8]:
    """The decoder's cleanup of one text (wordpiece.rs `cleanup`)."""
    var pairs: List[String] = [
        String(" ."), String("."), String(" ?"), String("?"), String(" !"), String("!"), String(" ,"), String(","),
        String(" ' "), String("'"), String(" n't"), String("n't"), String(" 'm"), String("'m"),
        String(" do not"), String(" don't"), String(" 's"), String("'s"), String(" 've"), String("'ve"),
        String(" 're"), String("'re"),
    ]
    var cur = List[UInt8](capacity=len(src))
    append_bytes(cur, src)
    for k in range(len(pairs) // 2):  # small-loop(the eleven replacements)
        var pattern = string_bytes(pairs[2 * k])
        var replacement = string_bytes(pairs[2 * k + 1])
        cur = replace_all(Span(cur), Span(pattern), Span(replacement))
    return cur^


def wordpiece_decode_token(step: WordPieceDecoder, token: Span[UInt8, _], first: Bool, mut text: List[UInt8]):
    """One token of the chain appended to `text`."""
    var piece = List[UInt8](capacity=len(token) + 1)
    if not first:
        # an empty prefix starts every token: nothing is taken off and no space is put (the format's starts_with)
        if _at(token, 0, Span(step.prefix)):
            append_bytes(piece, token[len(step.prefix) :])
        else:
            piece.append(32)
            append_bytes(piece, token)
    else:
        append_bytes(piece, token)
    if step.cleanup:
        var clean = wordpiece_cleanup(Span(piece))
        append_bytes(text, Span(clean))
    else:
        append_bytes(text, Span(piece))


def wordpiece_decode(
    step: WordPieceDecoder, tokens: Span[UInt8, _], bounds: List[Int], mut text: List[UInt8],
    mut text_bounds: List[Int]
):
    """The whole decoder step over the chain (`bounds` one longer than the tokens)."""
    text_bounds.append(len(text))
    for k in range(len(bounds) - 1):  # small-loop(the tokens of one decode)
        wordpiece_decode_token(step, tokens[bounds[k] : bounds[k + 1]], k == 0, text)
        text_bounds.append(len(text))
