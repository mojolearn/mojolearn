# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The BPE model over spellings: every option of the format's BPE object.

A piece is its characters, each looked up in the vocabulary, the second and
later ones with `continuing_subword_prefix` before them and the last with
`end_of_word_suffix` after it. A character the vocabulary lacks is, with
`byte_fallback`, the `<0xHH>` tokens of its (prefixed, suffixed) bytes when
all of them exist; else the unk token, a run of them one with `fuse_unk`; else
nothing. Then the listed pair of lowest merge position joins, the leftmost of
equals, until no neighbours are a listed pair. With `ignore_merges` a piece
that is itself a vocabulary entry is that entry.

THE COST is (characters) x log(characters) for any piece, a whole document in
one piece included: the candidate pairs are a heap ordered by (merge position,
place), each merge adds at most two, and the symbols are a linked list.

`dropout` above 0 makes the library's encoding random and is refused; the
tokenizer/impl/bpe.mojo loop over raw bytes is the same rule for a byte-level
vocabulary, chosen by the file's steps (transformer/hf_tokenizer_core.mojo).
"""
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_STRING, json_count, json_item, json_member, json_truthy,
)
from tokenizer.impl.unicode_steps import char_at
from tokenizer.token_model import TokenModel, SpellingTable, UNK_NONE, UNK_ABSENT

comptime _PAIR_BITS = 31
comptime _GOLDEN: UInt64 = 0x9E3779B97F4A7C15


struct BpeScratch(Movable):
    """One worker's lists, reused from piece to piece."""

    var id: List[Int]
    var prev: List[Int]
    var next: List[Int]
    """The symbol after, -1 at the end; -2 for a symbol merged away."""
    var heap: List[Int]
    """(merge position << 32 | place), smallest first."""

    def __init__(out self):
        self.id = List[Int]()
        self.prev = List[Int]()
        self.next = List[Int]()
        self.heap = List[Int]()


# ---------------------------------------------------------------- the merge list


@always_inline
def _merge_slot(m: TokenModel, left: Int, right: Int) -> Int:
    var key = (left << _PAIR_BITS) | right
    var h = UInt64(key) * _GOLDEN
    var slot = Int((h ^ (h >> 32)) & UInt64(m.merge_mask))
    while m.merge_key[slot] >= 0 and m.merge_key[slot] != key:  # small-loop(one probe run)
        slot = (slot + 1) & m.merge_mask
    return slot


@always_inline
def merge_of(m: TokenModel, left: Int, right: Int) -> Int:
    """(merge position << 31 | the id made), or -1 when the pair is not
    listed."""
    if m.merge_mask == 0:
        return -1
    var slot = _merge_slot(m, left, right)
    return m.merge_value[slot] if m.merge_key[slot] >= 0 else -1


def _parts(doc: JsonDoc, merges: Int, k: Int, mut a: List[UInt8], mut b: List[UInt8]) raises -> Bool:
    """Merge `k`: `"a b"` or `[a, b]`. False for a `#version` line."""
    var item = json_item(doc, merges, k)
    a.clear()
    b.clear()
    if doc.kind[item] == JSON_STRING:
        var line = doc.text[item].as_bytes()
        if doc.text[item].startswith("#version"):
            return False
        var cut = -1
        var cuts = 0
        for i in range(len(line)):  # small-loop(one merge's bytes)
            if line[i] == 32:
                cut = i
                cuts += 1
        if cuts != 1:
            raise Error("tokenizer: model.merges entry " + String(k) + " is not two parts with one space between")
        a.extend(line[0:cut])
        b.extend(line[cut + 1 : len(line)])
        return True
    if doc.kind[item] != JSON_ARRAY or json_count(doc, item) != 2:
        raise Error("tokenizer: model.merges entry " + String(k) + " is not a pair")
    var first = json_item(doc, item, 0)
    var second = json_item(doc, item, 1)
    if doc.kind[first] != JSON_STRING or doc.kind[second] != JSON_STRING:
        raise Error("tokenizer: model.merges entry " + String(k) + " is not a pair of strings")
    a.extend(doc.text[first].as_bytes())
    b.extend(doc.text[second].as_bytes())
    return True


def bpe_merges(doc: JsonDoc, model: Int, mut m: TokenModel) raises:
    """The merge list as a hash of (left id, right id); a pair listed twice
    keeps its last position. What a merge makes is spelled by its left part
    and its right part without the continuing_subword_prefix."""
    var merges = json_member(doc, model, String("merges"))
    if merges < 0:
        return  # no merge: every character stays alone
    if doc.kind[merges] != JSON_ARRAY:
        raise Error("tokenizer: model.merges is not a list")
    var n = json_count(doc, merges)
    var size = 16
    while size < 2 * n + 2:  # small-loop(doublings)
        size *= 2
    m.merge_key = List[Int](length=size, fill=-1)
    m.merge_value = List[Int](length=size, fill=-1)
    m.merge_mask = size - 1
    var a = List[UInt8]()
    var b = List[UInt8]()
    var nothing = List[UInt8]()
    var rank = 0
    for k in range(n):  # driver-loop: over merge entries (the model definition, read once)
        if not _parts(doc, merges, k, a, b):
            continue
        var left = m.vocab.find(Span(a))
        var right = m.vocab.find(Span(b))
        if left < 0 or right < 0:
            raise Error("tokenizer: model.merges entry " + String(k) + " names a token the vocabulary lacks")
        # the library cuts the prefix's BYTE length off the right part (models/bpe/model.rs `&b[prefix_len..]`),
        # whatever the right part starts with; a cut past its end or inside a character is a panic there
        var skip = len(m.prefix)
        if skip > len(b) or (skip < len(b) and Int(b[skip]) & 0xC0 == 0x80):
            raise Error("tokenizer: model.merges entry " + String(k) + " has a right part the continuing_subword_prefix "
                        + "cannot be cut from")
        var made = m.vocab.find_joined(Span(a), Span(b)[skip : len(b)], Span(nothing))
        if made < 0:
            raise Error("tokenizer: model.merges entry " + String(k) + " makes a token the vocabulary lacks")
        if left >> _PAIR_BITS != 0 or right >> _PAIR_BITS != 0 or made >> _PAIR_BITS != 0:
            raise Error("tokenizer: model.vocab has an id of 2^31 or more")
        var slot = _merge_slot(m, left, right)
        m.merge_key[slot] = (left << _PAIR_BITS) | right
        m.merge_value[slot] = (rank << _PAIR_BITS) | made
        rank += 1


def bpe_model(doc: JsonDoc, model: Int, mut m: TokenModel) raises:
    """The BPE object's options and merges into `m` (its vocabulary and unk
    token are there already)."""
    var dropout = json_member(doc, model, String("dropout"))
    if dropout >= 0 and json_truthy(doc, dropout):
        raise Error("tokenizer: model.dropout is not supported (it makes encode random)")
    for which_one in range(2):  # small-loop(the two affixes)
        var key = String("continuing_subword_prefix") if which_one == 0 else String("end_of_word_suffix")
        var node = json_member(doc, model, key)
        if node >= 0 and doc.kind[node] == JSON_STRING:
            if which_one == 0:
                m.prefix = List[UInt8](doc.text[node].as_bytes())
            else:
                m.suffix = List[UInt8](doc.text[node].as_bytes())
    var flag = json_member(doc, model, String("fuse_unk"))
    m.fuse_unk = flag >= 0 and json_truthy(doc, flag)
    flag = json_member(doc, model, String("ignore_merges"))
    m.ignore_merges = flag >= 0 and json_truthy(doc, flag)
    flag = json_member(doc, model, String("byte_fallback"))
    m.byte_fallback = flag >= 0 and json_truthy(doc, flag)
    if m.byte_fallback:
        byte_token_ids(m.vocab, m.byte_ids)
    bpe_merges(doc, model, m)


def byte_token_ids(vocab: SpellingTable, mut ids: List[Int]):
    """The ids of `<0x00>` .. `<0xFF>` (upper-case hex), -1 for one the
    vocabulary lacks."""
    var digits = String("0123456789ABCDEF")
    var d = digits.as_bytes()
    ids.clear()
    for b in range(256):  # small-loop(the 256 bytes)
        var spelling: List[UInt8] = [60, 48, 120, d[b >> 4], d[b & 15], 62]
        ids.append(vocab.find(Span(spelling)))


# ---------------------------------------------------------------- one piece


def _heap_push(mut heap: List[Int], key: Int):
    heap.append(key)
    var i = len(heap) - 1
    while i > 0:  # small-loop(one path to the root)
        var up = (i - 1) // 2
        if heap[up] <= key:
            break
        heap[i] = heap[up]
        i = up
    heap[i] = key


def _heap_pop(mut heap: List[Int]) -> Int:
    var top = heap[0]
    var key = heap.pop()
    var n = len(heap)
    if n == 0:
        return top
    var i = 0
    while True:  # small-loop(one path to a leaf)
        var down = 2 * i + 1
        if down >= n:
            break
        if down + 1 < n and heap[down + 1] < heap[down]:
            down += 1
        if heap[down] >= key:
            break
        heap[i] = heap[down]
        i = down
    heap[i] = key
    return top


def _symbols(m: TokenModel, piece: Span[UInt8, _], mut ids: List[Int]) raises:
    """The piece's characters as ids (module note)."""
    var n = len(piece)
    var plain = len(m.prefix) == 0 and len(m.suffix) == 0
    var held = False  # an unk token not yet written
    var i = 0
    while i < n:  # small-loop(one piece's characters)
        var stop = i + char_at(piece, i)[1]
        var one = piece[i:stop]
        var first = i == 0
        var last = stop == n
        var id: Int
        if plain:
            id = m.vocab.find(one)
        else:
            id = m.vocab.find_joined(
                Span(m.prefix)[0 : 0 if first else len(m.prefix)],
                one,
                Span(m.suffix)[0 : len(m.suffix) if last else 0],
            )
        i = stop
        if id >= 0:
            if held:
                ids.append(m.unk_id)
                held = False
            ids.append(id)
            continue
        if m.byte_fallback:
            var began = len(ids)
            var whole = True
            if not first:
                whole = _append_bytes(m, Span(m.prefix), ids)
            whole = whole and _append_bytes(m, one, ids)
            if last:
                whole = whole and _append_bytes(m, Span(m.suffix), ids)
            if whole:
                continue
            ids.resize(began, 0)
        if m.unk_id == UNK_NONE:
            continue
        if m.unk_id == UNK_ABSENT:
            raise Error("tokenizer: the text holds a character the vocabulary lacks, and model.unk_token is not in "
                        + "the vocabulary (the library's encode fails there too)")
        if held and not m.fuse_unk:
            ids.append(m.unk_id)
        held = True
    if held:
        ids.append(m.unk_id)


def _append_bytes(m: TokenModel, text: Span[UInt8, _], mut ids: List[Int]) -> Bool:
    """The byte tokens of `text`; False when one does not exist."""
    for i in range(len(text)):  # small-loop(one character's bytes)
        var id = m.byte_ids[Int(text[i])]
        if id < 0:
            return False
        ids.append(id)
    return True


def bpe_model_append(m: TokenModel, piece: Span[UInt8, _], mut w: BpeScratch, mut ids: List[Int]) raises:
    """The piece's ids appended to `ids`."""
    if m.ignore_merges:
        var whole = m.vocab.find(piece)
        if whole >= 0:
            ids.append(whole)
            return
    w.id.clear()
    _symbols(m, piece, w.id)
    var n = len(w.id)
    if n == 0:
        return
    w.prev.clear()
    w.next.clear()
    w.heap.clear()
    for k in range(n):  # small-loop(one piece's symbols)
        w.prev.append(k - 1)
        w.next.append(k + 1 if k + 1 < n else -1)
    for k in range(n - 1):  # small-loop(one piece's symbols)
        var pair = merge_of(m, w.id[k], w.id[k + 1])
        if pair >= 0:
            _heap_push(w.heap, ((pair >> _PAIR_BITS) << 32) | k)
    while len(w.heap) > 0:  # small-loop(one piece's merges)
        var top = _heap_pop(w.heap)
        var at = top & 0xFFFFFFFF
        var right = w.next[at]
        if right < 0:
            continue  # merged away, or the last symbol
        var pair = merge_of(m, w.id[at], w.id[right])
        if pair < 0 or pair >> _PAIR_BITS != top >> 32:
            continue  # the symbols here changed since this candidate was set
        w.id[at] = pair & ((1 << _PAIR_BITS) - 1)
        var after = w.next[right]
        w.next[at] = after
        w.next[right] = -2
        if after >= 0:
            w.prev[after] = at
            var new_right = merge_of(m, w.id[at], w.id[after])
            if new_right >= 0:
                _heap_push(w.heap, ((new_right >> _PAIR_BITS) << 32) | at)
        var before = w.prev[at]
        if before >= 0:
            var new_left = merge_of(m, w.id[before], w.id[at])
            if new_left >= 0:
                _heap_push(w.heap, ((new_left >> _PAIR_BITS) << 32) | before)
    var k = 0
    while k >= 0:  # small-loop(the symbols left)
        ids.append(w.id[k])
        k = w.next[k]
