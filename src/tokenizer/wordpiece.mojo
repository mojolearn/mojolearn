# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `WordPiece` model of a tokenizer.json (Hugging Face tokenizers 0.22.2, src/models/wordpiece/mod.rs): greedy
longest-match-first over each piece against the vocabulary.

THE OPTIONS (`wordpiece_model`, after the pipeline reader's `model_vocab` and `model_unk`). The format's reader
requires all four, none null (models/wordpiece/serialization.rs:62-103; its defaults "[UNK]", "##" and 100 are the
builder's, mod.rs:42-50, never a file's), and so does this one:

  vocab                       {token: id} in the model's SpellingTable (tokenizer/token_model.mojo)
  unk_token                   a vocabulary without it refuses the encode of a piece that needs it, as the format's
                              model refuses it (mod.rs:226-233, MissingUnkToken)
  continuing_subword_prefix   TokenModel.prefix: the spelling of a match that does not start its piece
  max_input_chars_per_word    TokenModel.max_chars: a piece of more characters is the unk token alone

THE ALGORITHM (`wordpiece_append`), per piece: from start 0, the longest vocabulary entry the bytes from the start
begin with (spelled with the prefix when start > 0) is taken, and the walk goes on after it; when no entry matches at
some start, the whole piece is the unk token alone. An empty piece gives nothing.

THE LOOKUP is the hashed vocabulary (SpellingTable.find_joined: prefix + candidate looked up in place, no string
built), never a scan of it. The candidates at one start are the format's, from the longest down by one character;
the first candidate is capped at the longest entry of the vocabulary (SpellingTable.longest, the prefix counted),
since no longer spelling can be an entry: the same match, without the format's quadratic run of misses on a long
piece. `wordpiece_append_format` is the format's loop without the cap; the native check
checks/native_tests/wordpiece_check.mojo compares the two.

Cost (AGENTS.md "Care"): per piece of n bytes at most n starts, each at most `longest` candidates of at most
`longest` bytes hashed (`longest` the longest entry's bytes): O(n * longest^2) byte steps in the worst case, O(n * longest) for text whose
matches are found at the first candidates. Serial by nature within one piece (each start follows the previous
match); the pipeline runs the pieces on every core (tokenizer/pipeline.mojo `pipeline_ids`).
"""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, json_member, json_number_int
from tokenizer.token_model import TokenModel


def _required(doc: JsonDoc, model: Int, key: String, kind: Int, what: String) raises -> Int:
    """A member the format's reader requires (models/wordpiece/serialization.rs:62-103: the four fields, none
    defaulted, none null)."""
    var v = json_member(doc, model, key)
    if v < 0 or doc.kind[v] == JSON_NULL:
        raise Error("ValueError: tokenizer: model WordPiece lacks " + key + ", which the format requires")
    if doc.kind[v] != kind:
        raise Error("TypeError: tokenizer: model WordPiece " + key + " must be " + what)
    return v


def wordpiece_model(doc: JsonDoc, model: Int, mut m: TokenModel) raises:
    """The model's options (its vocabulary and unk_token read by the pipeline reader before)."""
    var limit = _required(doc, model, String("max_input_chars_per_word"), JSON_NUMBER, String("an integer"))
    m.max_chars = json_number_int(doc, limit)
    if m.max_chars < 0:
        raise Error("ValueError: tokenizer: model WordPiece max_input_chars_per_word is negative")
    var prefix = _required(doc, model, String("continuing_subword_prefix"), JSON_STRING, String("a string"))
    m.prefix = List[UInt8]()
    var b = doc.text[prefix].as_bytes()
    for i in range(len(b)):  # small-loop(the prefix's bytes)
        m.prefix.append(b[i])
    _ = _required(doc, model, String("unk_token"), JSON_STRING, String("a string"))  # its id: `model_unk`


def _unk(m: TokenModel, mut ids: List[Int]) raises:
    if m.unk_id < 0:
        raise Error("tokenizer: model WordPiece: its unk_token is not in the vocabulary, and a piece needs it")
    ids.append(m.unk_id)


def _chars_over(piece: Span[UInt8, _], limit: Int) -> Bool:
    """The piece has more than `limit` characters (counting stops past the limit)."""
    var chars = 0
    for i in range(len(piece)):  # small-loop(the bytes of one piece, up to limit + 1 characters)
        if (Int(piece[i]) & 0xC0) != 0x80:
            chars += 1
            if chars > limit:
                return True
    return False


@always_inline
def _char_start_at_or_before(piece: Span[UInt8, _], p: Int, lo: Int) -> Int:
    """The largest character start <= p and > lo, or lo (p itself when it is the piece's end)."""
    var q = p
    while q > lo and q < len(piece) and (Int(piece[q]) & 0xC0) == 0x80:  # small-loop(continuation bytes: at most 3)
        q -= 1
    return q


@always_inline
def _previous_char_start(piece: Span[UInt8, _], end: Int, lo: Int) -> Int:
    """The start of the character that ends at `end` (never below lo)."""
    var q = end - 1
    while q > lo and (Int(piece[q]) & 0xC0) == 0x80:  # small-loop(continuation bytes: at most 3)
        q -= 1
    return q


def _append[capped: Bool](m: TokenModel, piece: Span[UInt8, _], mut ids: List[Int]) raises:
    var n = len(piece)
    if n == 0:
        return
    if _chars_over(piece, m.max_chars):
        _unk(m, ids)
        return
    var empty = List[UInt8]()
    var mark = len(ids)
    var start = 0
    while start < n:  # small-loop(the matches of one piece)
        var end = n
        comptime if capped:
            # no entry is longer than the longest: the candidates past it are misses of the format's loop
            var room = m.vocab.longest - (len(m.prefix) if start > 0 else 0)
            if room <= 0:
                end = start
            elif start + room < n:
                end = _char_start_at_or_before(piece, start + room, start)
        var found = -1
        while start < end:  # small-loop(the candidate ends of one start)
            var id: Int
            if start > 0:
                id = m.vocab.find_joined(Span(m.prefix), piece[start:end], Span(empty))
            else:
                id = m.vocab.find(piece[start:end])
            if id >= 0:
                found = id
                break
            end = _previous_char_start(piece, end, start)
        if found < 0:
            ids.resize(mark, 0)
            _unk(m, ids)
            return
        ids.append(found)
        start = end


def wordpiece_append(m: TokenModel, piece: Span[UInt8, _], mut ids: List[Int]) raises:
    """The ids of one piece appended (the pipeline's model form)."""
    _append[True](m, piece, ids)


def wordpiece_append_format(m: TokenModel, piece: Span[UInt8, _], mut ids: List[Int]) raises:
    """The format's loop as written (every candidate end from the piece's end): the reference of the check."""
    _append[False](m, piece, ids)
