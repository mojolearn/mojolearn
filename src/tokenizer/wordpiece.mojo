# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `WordPiece` model of a tokenizer.json (Hugging Face tokenizers 0.22.2, src/models/wordpiece/mod.rs): greedy
longest-match-first over each pre-token against the vocabulary.

THE OPTIONS (`wordpiece_from_json`; an absent or null member takes the format's default):

  vocab                       {token: id}; a repeated token keeps its last id (the format's map); two tokens with one
                              id are refused naming both (the format's id -> token map would hold either)
  unk_token                   "[UNK]"; its id is read from `vocab` when a pre-token needs it, and a vocabulary without
                              it refuses that encode ("the unk token is not in the vocabulary"), as the format's
                              model refuses it
  continuing_subword_prefix   "##": the spelling of a piece that does not start its pre-token
  max_input_chars_per_word    100: a pre-token of more code points is the unk token alone

THE ALGORITHM (`wordpiece_tokenize`), per pre-token: from start 0, the longest vocabulary entry that the bytes from the
start begin with (spelled with the prefix when start > 0) is taken and the walk goes on after it; when no entry
matches at some start, the whole pre-token is the unk token alone. An empty pre-token gives nothing.

LONGEST MATCH THROUGH A TRIE, not a scan of the vocabulary: two byte tries share one node table, the word trie (every
entry) and the continuation trie (every entry that starts with the prefix, the prefix taken off); a node's child for a
byte is found in one open-addressing hash table keyed by (node, byte). The walk from a start follows the bytes and
keeps the deepest node that ends an entry: that is the longest entry, which is what the format's loop finds by
shortening the end one code point at a time (every entry is whole UTF-8, so a terminal node always sits on a code
point boundary). The format's loop is kept as `wordpiece_tokenize_scan` (one dictionary lookup per candidate end),
the reference body the native check compares the trie with.

The flat arrays (`term`, `hkeys`, `hvals`) are what the GPU library uploads (tokenizer/wordpiece_device.mojo): the
same walk runs per pre-token on the device.

Cost (AGENTS.md "Care"): the tables are built once per load (one hash probe per vocabulary byte); per pre-token of
n bytes at most n starts, each a walk of at most the longest entry's bytes (one probe per byte): O(n * longest entry),
the format's loop being O(n^2) lookups of O(n) bytes each. Serial by nature within one pre-token (each start depends
on the previous match); pre-tokens and documents are independent and the callers run them in parallel.
"""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, JSON_OBJECT, json_member, json_count, json_item, json_number_int,
)
from tokenizer.encoding import string_bytes
from tokenizer.impl.unicode_props import utf8_width

comptime WORDPIECE_NO_UNK = -1
"""`unk_id` when the vocabulary does not hold the unk token."""


def bytes_text(data: Span[UInt8, _]) -> String:
    """UTF-8 bytes as a String (the bytes are whole UTF-8: a tokenizer.json's strings)."""
    return String(StringSlice(unsafe_from_utf8=data))


def append_bytes(mut dst: List[UInt8], src: Span[UInt8, _]):
    for i in range(len(src)):  # small-loop(the bytes of one token or piece)
        dst.append(src[i])


@always_inline
def _mix(key: Int) -> UInt64:
    """The hash of a (node, byte) key (a multiplicative mix; the device walk computes the same)."""
    return UInt64(key) * UInt64(0x9E3779B97F4A7C15)


struct WordPieceModel(Copyable, Movable):
    """One WordPiece model: the id -> token table, the two tries, the options."""

    var arena: List[UInt8]
    var offset: List[Int]
    var length: List[Int]
    """Per id its token's bytes `arena[offset[id] : offset[id] + length[id]]`; length -1: no token has the id."""
    var term: List[Int32]
    """Per trie node the id of the entry ending there, or -1. Node 0 is the word trie's root, `root_cont` the
    continuation trie's."""
    var hkeys: List[Int64]
    """The child table: slot key `node * 256 + byte + 1` (0: empty), value `hvals[slot]` the child node."""
    var hvals: List[Int32]
    var hbits: Int
    var root_cont: Int
    var unk_id: Int
    var unk_token: List[UInt8]
    var prefix: List[UInt8]
    var max_input_chars_per_word: Int
    var longest: Int
    """The longest entry's bytes (the bound of one walk)."""

    def __init__(out self):
        self.arena = List[UInt8]()
        self.offset = List[Int]()
        self.length = List[Int]()
        self.term = List[Int32]()
        self.hkeys = List[Int64]()
        self.hvals = List[Int32]()
        self.hbits = 0
        self.root_cont = 0
        self.unk_id = WORDPIECE_NO_UNK
        self.unk_token = List[UInt8]()
        self.prefix = List[UInt8]()
        self.max_input_chars_per_word = 100
        self.longest = 0

    @always_inline
    def child(self, node: Int, byte: Int) -> Int:
        """The child of `node` for `byte`, or -1."""
        var key = node * 256 + byte + 1
        var mask = (1 << self.hbits) - 1
        var slot = Int(_mix(key) >> UInt64(64 - self.hbits))
        while True:  # small-loop(one open-addressing probe sequence: the table is at most half full)
            var k = Int(self.hkeys[slot])
            if k == key:
                return Int(self.hvals[slot])
            if k == 0:
                return -1
            slot = (slot + 1) & mask

    def n_ids(self) -> Int:
        return len(self.length)

    def token_into(self, id: Int, mut dst: List[UInt8]) -> Bool:
        """The token of `id` appended; False (nothing appended) for an id no token has."""
        if id < 0 or id >= len(self.length) or self.length[id] < 0:
            return False
        var at = self.offset[id]
        for i in range(self.length[id]):  # small-loop(the bytes of one token)
            dst.append(self.arena[at + i])
        return True


def _insert(mut m: WordPieceModel, root: Int, key: Span[UInt8, _], id: Int):
    """One entry into the trie from `root` (the hash table has room: it is sized before)."""
    var node = root
    var mask = (1 << m.hbits) - 1
    for i in range(len(key)):  # small-loop(the bytes of one entry, once per load)
        var hk = node * 256 + Int(key[i]) + 1
        var slot = Int(_mix(hk) >> UInt64(64 - m.hbits))
        var found = -1
        while True:  # small-loop(one probe sequence)
            var k = Int(m.hkeys[slot])
            if k == hk:
                found = Int(m.hvals[slot])
                break
            if k == 0:
                found = len(m.term)
                m.term.append(Int32(-1))
                m.hkeys[slot] = Int64(hk)
                m.hvals[slot] = Int32(found)
                break
            slot = (slot + 1) & mask
        node = found
    m.term[node] = Int32(id)


def _starts_with(key: Span[UInt8, _], prefix: List[UInt8]) -> Bool:
    if len(prefix) > len(key):
        return False
    for i in range(len(prefix)):  # small-loop(the prefix bytes)
        if key[i] != prefix[i]:
            return False
    return True


def wordpiece_from_tokens(
    arena: List[UInt8], offsets: List[Int], lengths: List[Int], ids: List[Int], var unk_token: List[UInt8],
    var prefix: List[UInt8], max_input_chars_per_word: Int,
) raises -> WordPieceModel:
    """The model from its entries (entry k: bytes `arena[offsets[k] : offsets[k] + lengths[k]]`, id `ids[k]`; a later
    entry with the same bytes replaces the earlier's id), its unk token, prefix and word limit."""
    var n = len(ids)
    if len(offsets) != n or len(lengths) != n:
        raise Error("ValueError: tokenizer: WordPiece entries, offsets and lengths differ in count")
    if max_input_chars_per_word < 0:
        raise Error("ValueError: tokenizer: WordPiece max_input_chars_per_word must be non-negative")
    # the last id of a repeated token (the format's map keeps the last value)
    var last = Dict[String, Int]()
    for k in range(n):  # driver-loop: over vocabulary entries (the model definition, read once)
        last[bytes_text(Span(arena)[offsets[k] : offsets[k] + lengths[k]])] = k
    var m = WordPieceModel()
    var top = -1
    var total = 0
    for k in range(n):  # driver-loop: over vocabulary entries
        if ids[k] < 0:
            raise Error("ValueError: tokenizer: WordPiece id " + String(ids[k]) + " is negative")
        if ids[k] > top:
            top = ids[k]
        total += lengths[k]
    if top >= 2 * max(n, 1) + 1024:
        # a guard on the memory of a table that would be mostly holes (no published file comes near)
        raise Error("ValueError: tokenizer: WordPiece id " + String(top) + " is far past the " + String(n)
                    + " entries")
    m.offset = List[Int](length=top + 1, fill=0)
    m.length = List[Int](length=top + 1, fill=-1)
    # the hash table: at most `total` edges per trie, two tries, at most half full
    var bits = 4
    while (1 << bits) < 2 * (2 * total + 2):  # small-loop(the table's size bits)
        bits += 1
    m.hbits = bits
    m.hkeys = List[Int64](length=1 << bits, fill=Int64(0))
    m.hvals = List[Int32](length=1 << bits, fill=Int32(-1))
    m.term.append(Int32(-1))  # node 0: the word trie's root
    if len(prefix) > 0:
        m.root_cont = len(m.term)
        m.term.append(Int32(-1))
    else:
        m.root_cont = 0
    var view = Span(arena)
    for k in range(n):  # driver-loop: over vocabulary entries (the tries built once)
        var key = view[offsets[k] : offsets[k] + lengths[k]]
        var name = bytes_text(key)
        if last[name] != k:
            continue  # an earlier spelling the file repeats: the last one's id holds
        var id = ids[k]
        if m.length[id] >= 0:
            var other = bytes_text(Span(m.arena)[m.offset[id] : m.offset[id] + m.length[id]])
            raise Error("ValueError: tokenizer: WordPiece tokens " + other + " and " + name + " share id "
                        + String(id))
        m.offset[id] = len(m.arena)
        m.length[id] = lengths[k]
        append_bytes(m.arena, key)
        if lengths[k] > m.longest:
            m.longest = lengths[k]
        if lengths[k] == 0:
            continue  # an empty entry is never matched (a match is never empty)
        _insert(m, 0, key, id)
        if len(prefix) > 0 and _starts_with(key, prefix) and lengths[k] > len(prefix):
            _insert(m, m.root_cont, key[len(prefix) :], id)
    var unk_name = bytes_text(Span(unk_token))
    var unk = last.get(unk_name)
    m.unk_id = ids[unk.value()] if unk else WORDPIECE_NO_UNK
    m.unk_token = unk_token^
    m.prefix = prefix^
    m.max_input_chars_per_word = max_input_chars_per_word
    _ = len(arena)
    return m^


def _string_option(doc: JsonDoc, node: Int, key: String, default: String) raises -> String:
    var v = json_member(doc, node, key)
    if v < 0 or doc.kind[v] == JSON_NULL:
        return default
    if doc.kind[v] != JSON_STRING:
        raise Error("TypeError: tokenizer: model WordPiece option " + key + " must be a string")
    return doc.text[v].copy()


def wordpiece_from_json(doc: JsonDoc, model: Int) raises -> WordPieceModel:
    """The model from the tokenizer.json `model` object (`type` "WordPiece", or no type and the WordPiece fields)."""
    var vocab = json_member(doc, model, "vocab")
    if vocab < 0 or doc.kind[vocab] != JSON_OBJECT:
        raise Error("tokenizer: model WordPiece vocab is not an object")
    var limit = 100
    var mx = json_member(doc, model, "max_input_chars_per_word")
    if mx >= 0 and doc.kind[mx] != JSON_NULL:
        if doc.kind[mx] != JSON_NUMBER:
            raise Error("TypeError: tokenizer: model WordPiece max_input_chars_per_word must be an integer")
        limit = json_number_int(doc, mx)
    var count = json_count(doc, vocab)
    var arena = List[UInt8]()
    var offsets = List[Int](capacity=count)
    var lengths = List[Int](capacity=count)
    var ids = List[Int](capacity=count)
    for k in range(count):  # driver-loop: over vocabulary entries (the model definition, read once)
        var val = json_item(doc, vocab, k)
        if doc.kind[val] != JSON_NUMBER:
            raise Error("TypeError: tokenizer: model WordPiece vocab value of " + doc.names[vocab][k]
                        + " is not an integer id")
        ref name = doc.names[vocab][k]
        offsets.append(len(arena))
        lengths.append(name.byte_length())
        append_bytes(arena, name.as_bytes())
        ids.append(json_number_int(doc, val))
    var unk = _string_option(doc, model, "unk_token", String("[UNK]"))
    var prefix = _string_option(doc, model, "continuing_subword_prefix", String("##"))
    return wordpiece_from_tokens(arena, offsets, lengths, ids, string_bytes(unk), string_bytes(prefix), limit)


def wordpiece_layout(doc: JsonDoc, model: Int) -> Bool:
    """A model object without `type` is the WordPiece model when its fields are (the format reads an untyped model as
    the first model whose fields fit; BPE needs `merges`): a vocab object, no merges, and a WordPiece-only field."""
    var vocab = json_member(doc, model, "vocab")
    if vocab < 0 or doc.kind[vocab] != JSON_OBJECT:
        return False
    if json_member(doc, model, "merges") >= 0:
        return False
    return (json_member(doc, model, "continuing_subword_prefix") >= 0
            or json_member(doc, model, "max_input_chars_per_word") >= 0)


def _chars_over(piece: Span[UInt8, _], limit: Int) -> Bool:
    """The piece has more than `limit` code points (counting stops past the limit)."""
    var chars = 0
    var p = 0
    while p < len(piece):  # small-loop(the code points of one pre-token, at most limit + 1)
        chars += 1
        if chars > limit:
            return True
        p += utf8_width(piece[p])
    return False


def _unk(m: WordPieceModel, mut ids: List[Int]) raises:
    if m.unk_id == WORDPIECE_NO_UNK:
        raise Error("tokenizer: model WordPiece: the unk token " + bytes_text(Span(m.unk_token))
                    + " is not in the vocabulary, and a pre-token needs it")
    ids.append(m.unk_id)


def wordpiece_tokenize(m: WordPieceModel, piece: Span[UInt8, _], mut ids: List[Int]) raises:
    """The ids of one pre-token appended (the trie walk)."""
    var n = len(piece)
    if n == 0:
        return
    if _chars_over(piece, m.max_input_chars_per_word):
        _unk(m, ids)
        return
    var mark = len(ids)
    var start = 0
    while start < n:  # small-loop(the matches of one pre-token)
        var node = 0 if start == 0 else m.root_cont
        var best_end = -1
        var best_id = -1
        var p = start
        while p < n:  # small-loop(one trie walk: at most the longest entry's bytes)
            node = m.child(node, Int(piece[p]))
            if node < 0:
                break
            p += 1
            var t = Int(m.term[node])
            if t >= 0:
                best_end = p
                best_id = t
        if best_end < 0:
            ids.resize(mark, 0)
            _unk(m, ids)
            return
        ids.append(best_id)
        start = best_end


def wordpiece_tokenize_scan(m: WordPieceModel, piece: Span[UInt8, _], mut ids: List[Int]) raises:
    """The format's own loop (mod.rs `tokenize`), kept as the reference the native check compares the trie walk
    with: from each start, the end shortened one code point at a time until the spelling is an entry."""
    var n = len(piece)
    if n == 0:
        return
    if _chars_over(piece, m.max_input_chars_per_word):
        _unk(m, ids)
        return
    var lookup = Dict[String, Int]()
    for id in range(len(m.length)):  # small-loop(the vocabulary: a reference body, built per call)
        if m.length[id] >= 0:
            lookup[bytes_text(Span(m.arena)[m.offset[id] : m.offset[id] + m.length[id]])] = id
    var mark = len(ids)
    var start = 0
    while start < n:  # small-loop(the matches of one pre-token)
        var end = n
        var found = -1
        while start < end:  # small-loop(the candidate ends)
            var spelled = List[UInt8]()
            if start > 0:
                append_bytes(spelled, Span(m.prefix))
            append_bytes(spelled, piece[start:end])
            var got = lookup.get(bytes_text(Span(spelled)))
            if got:
                found = got.value()
                break
            # back one code point: the last code point's start
            var q = end - 1
            while q > start and (Int(piece[q]) & 0xC0) == 0x80:  # small-loop(continuation bytes)
                q -= 1
            end = q
        if found < 0:
            ids.resize(mark, 0)
            _unk(m, ids)
            return
        ids.append(found)
        start = end
