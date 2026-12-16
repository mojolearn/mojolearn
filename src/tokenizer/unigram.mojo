# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `Unigram` model of a tokenizer.json: every token has a score, and a
piece of text becomes the tokens whose scores add up to the most (Hugging Face
tokenizers 0.22.2's rules, general in every option).

THE OPTIONS (`unigram_from_json`): `vocab`, the list of [token, score] whose
positions are the ids (a token listed twice answers its last position, with
that score); `unk_id` (or null); `byte_fallback` (false when absent). The
format has no key for joining unknown characters: the library always joins
them (its `fuse_unk`), and so does this module.

THE SEARCH (`unigram_encode_piece`), one piece at a time. best[0] = 0; for
every character start p from left to right, every token that the text at p
begins with, shortest first, gives best[p] + its score to its end; when no
token is exactly the one character at p, the unknown token gives best[p] +
(the lowest score of the vocabulary - 10) to the character's end. An end takes
a candidate only when it has none yet or the candidate is STRICTLY larger, so
of equal sums the one from the earliest start stays. Back from the end, a run
of unknown characters is one text: the vocabulary's id for that whole text
when it has one, else with `byte_fallback` the ids of `<0xXX>` for its bytes
when every one is in the vocabulary, else `unk_id`. A piece that needs the
unknown token of a model without one is refused, as the library refuses it.

ONE HOST FORM ON EVERY LIBRARY. Which path wins can turn on the rounding of
Float64 sums added from the left (two paths with the same tokens in another
order), and a GPU need not have Float64 (Apple's have none). The search
therefore runs on the host in the CPU library and in every GPU library, in
`identical` and `fast`: the same additions in the same order, no fused
multiply-add to contract, so the ids are the same on every device. The scores
are read from their decimal text the way the library's JSON reader reads them
(`unigram_score`: the digits as one integer, rounded, then one division by a
power of ten), not correctly rounded: the last bit decides ties.

PARALLEL. The sums of one piece are a chain, so a piece is one unit; pieces
are independent. `unigram_encode_pieces` takes the pieces of any number of
documents and splits them over the host's cores by bytes; the ids come back in
the pieces' order, whatever the split.

THE TRIE. Nodes are numbered breadth first, so a node's children are one
range `first[k] .. first[k + 1]` sorted by their byte; the root's are a table
of 256. One byte of text costs one table read or one binary search among the
children. Built once per load, serially: each insertion reads the trie the
ones before it made, and the load's JSON reading costs more.
"""
from std.collections.string import atof
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, json_member, json_count,
    json_item, json_number_int,
)
from tokenizer.impl.unicode_props import utf8_char_at

comptime UNIGRAM_UNK_PENALTY: Float64 = 10.0
comptime UNIGRAM_NO_UNK_TEXT = "ValueError: tokenizer: Unigram met an unknown character but unk_id is missing"
comptime _WORK_PER_BYTE = 32
"""Scalar operations per byte of text, for the split's grain: a few trie
steps, each a binary search, and one or two candidate sums."""


struct UnigramScratch(Movable):
    """The search's working lists, kept by a caller from piece to piece."""

    var best: List[Float64]
    var start: List[Int]
    var id: List[Int]
    var cut_lo: List[Int]
    var cut_hi: List[Int]
    var cut_id: List[Int]

    def __init__(out self):
        self.best = List[Float64]()
        self.start = List[Int]()
        self.id = List[Int]()
        self.cut_lo = List[Int]()
        self.cut_hi = List[Int]()
        self.cut_id = List[Int]()


struct Unigram(Copyable, Movable):
    """One Unigram model: the tokens' bytes and scores by id, the options and
    the trie (module note THE TRIE)."""

    var arena: List[UInt8]
    var offset: List[Int]
    """Token `id` is `arena[offset[id] : offset[id + 1]]`."""
    var score: List[Float64]
    var unk_id: Int
    """-1: none."""
    var unk_score: Float64
    var byte_fallback: Bool
    var byte_id: List[Int]
    """The id of `<0xXX>` for each byte, or -1."""
    var root: List[Int]
    """The root's child for each byte, or -1."""
    var first: List[Int32]
    var label: List[UInt8]
    var token: List[Int32]
    """The id of the token ending at each node, or -1."""

    def __init__(
        out self, var arena: List[UInt8], var offset: List[Int], var score: List[Float64], unk_id: Int,
        byte_fallback: Bool
    ) raises:
        """The model from its tokens (`offset` one entry longer than the
        tokens) and options; the library's refusals for a wrong `unk_id`."""
        var count = len(score)
        if len(offset) != count + 1:
            raise Error("ValueError: tokenizer: Unigram tokens and scores differ in count")
        if unk_id >= 0 and count == 0:
            raise Error("ValueError: tokenizer: Unigram vocab is empty but unk_id needs an entry")
        if unk_id >= count:
            raise Error("ValueError: tokenizer: Unigram unk_id " + String(unk_id) + " is not in the vocab of "
                        + String(count))
        var lowest = Float64(0.0)
        for k in range(count):  # small-loop(the vocabulary, once per load)
            if k == 0 or score[k] < lowest:
                lowest = score[k]
        self.arena = arena^
        self.offset = offset^
        self.score = score^
        self.unk_id = unk_id
        self.unk_score = lowest - UNIGRAM_UNK_PENALTY
        self.byte_fallback = byte_fallback
        self.byte_id = List[Int](length=256, fill=-1)
        self.root = List[Int](length=256, fill=-1)
        self.first = List[Int32]()
        self.label = List[UInt8]()
        self.token = List[Int32]()
        # 1. the trie as child / sibling links, in insertion order
        var child: List[Int32] = [-1]
        var sibling: List[Int32] = [-1]
        var byte_of: List[UInt8] = [0]
        var made: List[Int32] = [-1]
        for k in range(count):  # driver-loop: over the vocabulary's entries (the model definition, read once)
            var node = 0
            for q in range(self.offset[k], self.offset[k + 1]):  # small-loop(the bytes of one token)
                var b = self.arena[q]
                var next = Int(child[node])
                while next >= 0 and byte_of[next] != b:  # small-loop(the children of one node, at most 256)
                    next = Int(sibling[next])
                if next < 0:
                    next = len(child)
                    child.append(-1)
                    sibling.append(child[node])
                    byte_of.append(b)
                    made.append(-1)
                    child[node] = Int32(next)
                node = next
            if node > 0:  # the library's trie never answers an empty token
                made[node] = Int32(k)
        # 2. numbered breadth first, each node's children sorted by byte
        var nodes = len(child)
        self.first.reserve(nodes + 1)
        self.label.reserve(nodes)
        self.token.reserve(nodes)
        var order = List[Int](capacity=nodes)
        order.append(0)
        for k in range(nodes):  # driver-loop: over the trie's nodes (the model definition, once per load)
            var old = order[k]
            self.label.append(byte_of[old])
            self.token.append(made[old])
            var begin = len(order)
            self.first.append(Int32(begin))
            var next = Int(child[old])
            while next >= 0:  # small-loop(the children of one node, at most 256)
                var at = len(order)
                order.append(next)
                while at > begin and byte_of[order[at - 1]] > byte_of[next]:  # small-loop(an insertion)
                    order[at] = order[at - 1]
                    at -= 1
                order[at] = next
                next = Int(sibling[next])
        self.first.append(Int32(len(order)))
        for c in range(Int(self.first[0]), Int(self.first[1])):  # small-loop(the root's children)
            self.root[Int(byte_of[order[c]])] = c
        if byte_fallback:
            var digits = String("0123456789ABCDEF").as_bytes()
            for b in range(256):  # small-loop(the byte values, once per load)
                var name: List[UInt8] = [60, 48, 120, digits[b >> 4], digits[b & 15], 62]
                self.byte_id[b] = self.id_of(Span(name))

    def n_tokens(self) -> Int:
        return len(self.score)

    @always_inline
    def step(self, node: Int, b: UInt8) -> Int:
        """The child of `node` by byte `b`, or -1."""
        if node == 0:
            return self.root[Int(b)]
        var lo = Int(self.first[node])
        var end = Int(self.first[node + 1])
        var hi = end
        while lo < hi:  # small-loop(a binary search among one node's children)
            var mid = (lo + hi) // 2
            if self.label[mid] < b:
                lo = mid + 1
            else:
                hi = mid
        return lo if lo < end and self.label[lo] == b else -1

    def id_of(self, text: Span[UInt8, _]) -> Int:
        """The id of the token that is exactly `text`, or -1."""
        var node = 0
        for q in range(len(text)):  # small-loop(the bytes of one token)
            node = self.step(node, text[q])
            if node < 0:
                return -1
        return Int(self.token[node])

    def append_token(self, id: Int, mut dst: List[UInt8]) -> Bool:
        """Token `id`'s text appended to `dst`; False (nothing appended) when
        the vocabulary has no such id."""
        if id < 0 or id >= len(self.score):
            return False
        for q in range(self.offset[id], self.offset[id + 1]):  # small-loop(the bytes of one token)
            dst.append(self.arena[q])
        return True


def unigram_score(token: String) raises -> Float64:
    """A JSON number's text as the library's reader (serde_json without
    `float_roundtrip`) makes it a Float64: the digits as one UInt64 (the
    digits past its range ignored), rounded to Float64, then one multiply or
    divide by the power of ten."""
    var src = token.as_bytes()
    var n = len(src)
    var p = 0
    var negative = n > 0 and src[0] == 45
    if negative:
        p = 1
    var digits = UInt64(0)
    var exponent = 0
    var seen = False
    var point = False
    var full = False  # the next digit passed the integer's range: every later one is ignored
    while p < n:  # small-loop(the characters of one number)
        var c = Int(src[p])
        if c == 46 and not point:
            point = True
        elif c >= 48 and c <= 57:
            seen = True
            var d = UInt64(c - 48)
            if full or digits > (UInt64(18446744073709551615) - d) // 10:
                full = True
                if not point:
                    exponent += 1
            else:
                digits = digits * 10 + d
                if point:
                    exponent -= 1
        else:
            break
        p += 1
    if p < n and (src[p] == 101 or src[p] == 69):
        p += 1
        var down = p < n and src[p] == 45
        if p < n and (src[p] == 45 or src[p] == 43):
            p += 1
        var power = 0
        while p < n and src[p] >= 48 and src[p] <= 57:  # small-loop(the digits of one exponent)
            power = min(power * 10 + Int(src[p]) - 48, 100000)
            p += 1
        exponent += -power if down else power
    if not seen or p != n:
        raise Error("tokenizer: Unigram vocab: " + token + " is not a score")
    var value = Float64(digits)
    while value != 0.0 and exponent < -308:  # small-loop(a score below the table of powers)
        value /= _power_of_ten(308)
        exponent += 308
    if value != 0.0:
        if exponent > 308:
            raise Error("tokenizer: Unigram vocab: the score " + token + " is out of range")
        if exponent >= 0:
            value *= _power_of_ten(exponent)
        else:
            value /= _power_of_ten(-exponent)
        if value - value != 0.0:
            raise Error("tokenizer: Unigram vocab: the score " + token + " is out of range")
    return -value if negative else value


def _power_of_ten(k: Int) raises -> Float64:
    """10^k correctly rounded: exact products to 10^22, its text past it."""
    if k > 22:
        return atof(String("1e") + String(k))
    var value = Float64(1.0)
    for _ in range(k):  # small-loop(at most 22)
        value *= 10.0
    return value


def unigram_from_json(doc: JsonDoc, model: Int) raises -> Unigram:
    """The model from its JSON object."""
    var vocab = json_member(doc, model, String("vocab"))
    if vocab < 0 or doc.kind[vocab] != JSON_ARRAY:
        raise Error("tokenizer: Unigram vocab is not a list of [token, score]")
    var count = json_count(doc, vocab)
    var arena = List[UInt8]()
    var offset = List[Int](capacity=count + 1)
    var score = List[Float64](capacity=count)
    offset.append(0)
    for k in range(count):  # driver-loop: over the vocabulary's entries (the model definition, read once)
        var entry = json_item(doc, vocab, k)
        if doc.kind[entry] != JSON_ARRAY or json_count(doc, entry) != 2:
            raise Error("tokenizer: Unigram vocab entry " + String(k) + " is not [token, score]")
        var name = json_item(doc, entry, 0)
        var number = json_item(doc, entry, 1)
        if doc.kind[name] != JSON_STRING or doc.kind[number] != JSON_NUMBER:
            raise Error("tokenizer: Unigram vocab entry " + String(k) + " is not [token, score]")
        var view = doc.text[name].as_bytes()
        for i in range(len(view)):  # small-loop(the bytes of one token)
            arena.append(view[i])
        offset.append(len(arena))
        score.append(unigram_score(doc.text[number]))
    var unk_id = -1
    var u = json_member(doc, model, String("unk_id"))
    if u >= 0 and doc.kind[u] != JSON_NULL:
        if doc.kind[u] != JSON_NUMBER:
            raise Error("tokenizer: Unigram unk_id is not an id")
        unk_id = json_number_int(doc, u)
        if unk_id < 0:
            raise Error("tokenizer: Unigram unk_id is not an id")
    var b = json_member(doc, model, String("byte_fallback"))
    if b >= 0 and doc.kind[b] != JSON_TRUE and doc.kind[b] != JSON_FALSE:
        raise Error("tokenizer: Unigram byte_fallback is not a boolean")
    return Unigram(arena^, offset^, score^, unk_id, b >= 0 and doc.kind[b] == JSON_TRUE)


def unigram_encode_piece(
    m: Unigram, piece: Span[UInt8, _], mut w: UnigramScratch, mut ids: List[Int]
) raises:
    """The ids of one piece appended to `ids` (module note THE SEARCH)."""
    var n = len(piece)
    if n == 0:
        return
    if len(w.start) < n + 1:
        w.best.resize(n + 1, 0.0)
        w.start.resize(n + 1, -1)
        w.id.resize(n + 1, -1)
    for q in range(n + 1):  # small-loop(the ends of one piece)
        w.start[q] = -1
    w.best[0] = 0.0
    var p = 0
    while p < n:  # small-loop(the characters of one piece: a chain, each reads the ends before it)
        var here = w.best[p]
        var width = 1
        _ = utf8_char_at(piece, p, width)
        var single = False
        var node = 0
        for q in range(p, n):  # small-loop(the tokens the text begins with here: at most the longest token)
            node = m.step(node, piece[q])
            if node < 0:
                break
            var id = Int(m.token[node])
            if id < 0:
                continue
            var end = q + 1
            var sum = m.score[id] + here
            if w.start[end] < 0 or sum > w.best[end]:
                w.best[end] = sum
                w.start[end] = p
                w.id[end] = id
            if end - p == width:
                single = True
        if not single:
            var end = p + width
            var sum = m.unk_score + here
            if w.start[end] < 0 or sum > w.best[end]:
                if m.unk_id < 0:
                    raise Error(String(UNIGRAM_NO_UNK_TEXT))
                w.best[end] = sum
                w.start[end] = p
                w.id[end] = m.unk_id
        p += width
    # back from the end: the tokens taken, a run of the unknown token as one text (cut_id -1)
    w.cut_lo.clear()
    w.cut_hi.clear()
    w.cut_id.clear()
    var e = n
    while e > 0:  # small-loop(the tokens of one piece)
        var s = w.start[e]
        var id = w.id[e]
        if id == m.unk_id:
            while s > 0 and w.id[s] == id:  # small-loop(a run of unknown characters)
                s = w.start[s]
            id = -1
        w.cut_lo.append(s)
        w.cut_hi.append(e)
        w.cut_id.append(id)
        e = s
    for k in range(len(w.cut_id) - 1, -1, -1):  # small-loop(the tokens of one piece, in the text's order)
        if w.cut_id[k] >= 0:
            ids.append(w.cut_id[k])
        else:
            _unknown(m, piece[w.cut_lo[k] : w.cut_hi[k]], ids)


def _unknown(m: Unigram, text: Span[UInt8, _], mut ids: List[Int]):
    """The ids of one run of unknown characters: the whole text's own id, its
    bytes' ids, or the unknown token's."""
    var whole = m.id_of(text)
    if whole >= 0:
        ids.append(whole)
        return
    if m.byte_fallback:
        var every = True
        for q in range(len(text)):  # small-loop(the bytes of one run)
            if m.byte_id[Int(text[q])] < 0:
                every = False
                break
        if every:
            for q in range(len(text)):  # small-loop(the bytes of one run)
                ids.append(m.byte_id[Int(text[q])])
            return
    ids.append(m.unk_id)


def unigram_encode_pieces(m: Unigram, text: List[UInt8], bounds: List[Int], mut ids: List[Int]) raises:
    """The ids of the pieces `text[bounds[k] : bounds[k + 1]]`, in order,
    appended to `ids`: of one document or of many at once. Split over the
    host's cores by bytes (module note PARALLEL); a short text stays on the
    calling thread."""
    var pieces = len(bounds) - 1
    if pieces <= 0:
        return
    var base = bounds[0]
    var total = bounds[pieces] - base
    var tasks = host_predict_task_count_work(pieces, max(total, 1) * _WORK_PER_BYTE)
    if tasks <= 1:
        var w = UnigramScratch()
        for k in range(pieces):  # small-loop(the pieces of one short text)
            unigram_encode_piece(m, Span(text)[bounds[k] : bounds[k + 1]], w, ids)
        return
    # task t owns the pieces that start in its share of the bytes
    var first = List[Int](capacity=tasks + 1)
    var k = 0
    for t in range(tasks):  # small-loop(the tasks)
        while k < pieces and bounds[k] - base < total * t // tasks:  # small-loop(one pass over the bounds in all)
            k += 1
        first.append(k)
    first.append(pieces)
    # an id stands for at least one byte, so a piece's ids fit at its own byte offset
    var staged = List[Int32](length=max(total, 1), fill=Int32(0))
    var counts = List[Int](length=tasks, fill=0)
    var failed = List[Int](length=tasks, fill=0)
    var firstp = first.unsafe_ptr()
    var stagep = staged.unsafe_ptr()
    var countp = counts.unsafe_ptr()
    var failp = failed.unsafe_ptr()

    def _share(t: Int) {imm m, imm text, imm bounds, imm base, imm firstp, imm stagep, imm countp, imm failp}:
        var w = UnigramScratch()
        var mine = List[Int]()
        try:
            for g in range(firstp[t], firstp[t + 1]):  # small-loop(this task's pieces)
                unigram_encode_piece(m, Span(text)[bounds[g] : bounds[g + 1]], w, mine)
        except:
            failp.unsafe_store(t, 1)
            return
        var at = bounds[firstp[t]] - base
        for j in range(len(mine)):  # small-loop(this task's ids)
            stagep.unsafe_store(at + j, Int32(mine[j]))
        countp.unsafe_store(t, len(mine))

    host_parallelize(_share, tasks)
    for t in range(tasks):  # small-loop(the tasks)
        if failed[t] != 0:
            raise Error(String(UNIGRAM_NO_UNK_TEXT))  # the one refusal of a search
    for t in range(tasks):  # small-loop(the tasks' ids packed in the pieces' order)
        var at = bounds[first[t]] - base
        for j in range(counts[t]):
            ids.append(Int(staged[at + j]))
    _ = len(first)
