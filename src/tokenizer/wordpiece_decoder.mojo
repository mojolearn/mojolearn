# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `WordPiece` decoder step of a tokenizer.json (Hugging Face tokenizers 0.22.2, src/decoders/wordpiece.rs) and
its `cleanup` body, which the CTC decoder also applies.

THE OPTIONS (`wordpiece_decoder_from_json`, on the TextStep DEC_WORDPIECE): text the prefix, flag_a cleanup; the
format's reader requires both.

THE STEP (`wordpiece_decode`), per token of the chain, in order: every token but the first loses its prefix when it
starts with it (the first occurrence, which is at its start; an empty prefix starts every token, so nothing is taken
off and no space put), and gets a space in front otherwise; the first token is kept as it is. Then, with cleanup,
each token's text has these replaced, in this order, every occurrence left to right (`wordpiece_cleanup`):
" ." ".", " ?" "?", " !" "!", " ," ",", " ' " "'", " n't" "n't", " 'm" "'m", " do not" " don't", " 's" "'s",
" 've" "'ve", " 're" "'re". One text per token comes out (the chain's next step, or the join, reads them).

Cost (AGENTS.md "Care"): one scan of each token; a token with a space (every pattern starts with one) one pass per
replacement (eleven short patterns, read in place from one static table). Serial by nature over one decode on the
host (the first token is special); the GPU body (tokenizer/gpu/wordpiece_gpu.mojo) runs one thread per token, its
rank among the tokens from a scan.
"""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_TRUE, JSON_FALSE, JSON_STRING, json_member
from tokenizer.step_types import TextStep, TokenTexts, DEC_WORDPIECE


def wordpiece_decoder_from_json(doc: JsonDoc, node: Int) raises -> TextStep:
    """The step's options: prefix and cleanup, both required as the format's reader requires them
    (decoders/wordpiece.rs:7-13, plain fields with no serde default; "##" and true are its Default, never a file's)."""
    var step = TextStep(DEC_WORDPIECE)
    var p = json_member(doc, node, "prefix")
    if p < 0 or doc.kind[p] == JSON_NULL:
        raise Error("ValueError: tokenizer: decoder WordPiece lacks prefix, which the format requires")
    if doc.kind[p] != JSON_STRING:
        raise Error("TypeError: tokenizer: decoder WordPiece prefix must be a string")
    step.text = List[UInt8]()
    var b = doc.text[p].as_bytes()
    for i in range(len(b)):  # small-loop(the prefix's bytes)
        step.text.append(b[i])
    var c = json_member(doc, node, "cleanup")
    if c < 0 or doc.kind[c] == JSON_NULL:
        raise Error("ValueError: tokenizer: decoder WordPiece lacks cleanup, which the format requires")
    if doc.kind[c] == JSON_TRUE:
        step.flag_a = True
    elif doc.kind[c] == JSON_FALSE:
        step.flag_a = False
    else:
        raise Error("TypeError: tokenizer: decoder WordPiece cleanup must be a bool")
    return step^


def _at(data: Span[UInt8, _], p: Int, pattern: Span[UInt8, _]) -> Bool:
    if p + len(pattern) > len(data):
        return False
    for i in range(len(pattern)):  # small-loop(the bytes of one pattern)
        if data[p + i] != pattern[i]:
            return False
    return True


def replace_all(src: Span[UInt8, _], pattern: Span[UInt8, _], replacement: Span[UInt8, _]) -> List[UInt8]:
    """Every non-overlapping occurrence of a non-empty `pattern`, left to right, replaced (Rust's `str::replace`)."""
    var dst = List[UInt8](capacity=len(src))
    var p = 0
    var n = len(src)
    while p < n:  # small-loop(the bytes of one token)
        if len(pattern) > 0 and _at(src, p, pattern):
            for i in range(len(replacement)):  # small-loop(the replacement's bytes)
                dst.append(replacement[i])
            p += len(pattern)
        else:
            dst.append(src[p])
            p += 1
    return dst^


comptime WORDPIECE_CLEANUP = " .|.| ?|?| !|!| ,|,| ' |'| n't|n't| 'm|'m| do not| don't| 's|'s| 've|'ve| 're|'re"
"""wordpiece.rs `cleanup`'s eleven (pattern, replacement) pairs in order, '|' between the texts (no text holds one;
tokenizer/wordpiece_route.mojo uploads the same table for the GPU body)."""


def wordpiece_cleanup(src: Span[UInt8, _]) -> List[UInt8]:
    """The decoder's cleanup of one text (wordpiece.rs `cleanup`). Every pattern starts with a space, so a text
    without one is its own clean-up (one scan, no replacement pass)."""
    var cur = List[UInt8](capacity=len(src))
    var spaced = False
    for i in range(len(src)):  # small-loop(the bytes of one token)
        cur.append(src[i])
        spaced = spaced or src[i] == 32
    if not spaced:
        return cur^
    var table = StaticString(WORDPIECE_CLEANUP).as_bytes()
    var texts = List[Int](capacity=23)  # the 22 texts' starts and the end
    texts.append(0)
    for i in range(len(table)):  # small-loop(the clean-up table's bytes)
        if table[i] == 124:  # '|'
            texts.append(i + 1)
    texts.append(len(table) + 1)
    for k in range(11):  # small-loop(the eleven replacements)
        var pattern = table[texts[2 * k] : texts[2 * k + 1] - 1]
        var replacement = table[texts[2 * k + 1] : texts[2 * k + 2] - 1]
        cur = replace_all(Span(cur), pattern, replacement)
    return cur^


def wordpiece_decode_token(step: TextStep, token: Span[UInt8, _], first: Bool, mut dst: TokenTexts):
    """One token of the chain added to `dst`."""
    var piece = List[UInt8](capacity=len(token) + 1)
    var from_byte = 0
    if not first:
        if _at(token, 0, Span(step.text)):
            from_byte = len(step.text)
        else:
            piece.append(32)
    for i in range(from_byte, len(token)):  # small-loop(the bytes of one token)
        piece.append(token[i])
    if step.flag_a:
        var clean = wordpiece_cleanup(Span(piece))
        dst.add(Span(clean))
    else:
        dst.add(Span(piece))


def wordpiece_decode(step: TextStep, tokens: TokenTexts, mut dst: TokenTexts) raises:
    """The decoder step over the chain's token texts (the pipeline's decoder form)."""
    for k in range(tokens.count()):  # small-loop(the tokens of one decode)
        wordpiece_decode_token(step, Span(tokens.text)[tokens.bounds[k] : tokens.bounds[k + 1]], k == 0, dst)
