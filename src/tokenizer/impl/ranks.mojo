# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The rank table: a caller-supplied rank file as a byte-keyed lookup, plus
the id -> bytes table `decode` reads. mojolearn ships no vocabulary.

THE FILE is `rank<TAB>hex_of_token_bytes`, one line per rank, ascending from
0. Hex because a token's bytes are a slice of UTF-8 and need not be valid
UTF-8 alone (a single byte 0x00, or half of a multi-byte character).
`<|endoftext|>` is NOT in the file; it is the id after the last rank and
`encoding.mojo` owns it.

WHY A HAND-ROLLED TABLE AND NOT `Dict[String, Int]`. The keys are RAW BYTE
SEQUENCES, including NUL and including lone continuation bytes. Making them
`String` keys would mean either putting invalid UTF-8 and NUL inside a
`String` (a question this lane does not want to answer) or spelling every
lookup through the byte-to-unicode bijection (`byte_unicode.mojo`), which
would allocate a String per candidate pair inside the merge loop. Open
addressing over a flat byte arena needs neither: the key is
`(buffer, start, count)` straight out of the caller's pre-token, so a rank
probe allocates nothing.

Load is one pass: append the bytes to the arena, record offset and length per
id, insert the id into the bucket array. Ranks ARE ids in this format -- the
rank of a merge and the id of the merged token are the same number -- so one
table serves the merge loop and the encoder.
"""

from std.builtin.sort import sort
from std.collections import Dict

from core.text_utf8 import text_of_file  # the text rule: a file read as text is checked once where it enters

comptime FNV_OFFSET64: UInt64 = 14695981039346656037
comptime FNV_PRIME64: UInt64 = 1099511628211


struct RankTable(Copyable, Movable):
    """Raw-byte keyed rank lookup plus the id -> bytes table.

    `buckets` holds `id + 1`, so 0 means empty and no separate occupancy
    array is needed. Its length is a power of two at least twice the entry
    count, which keeps the load factor under 0.5 and the linear probe short.
    """

    var arena: List[UInt8]
    var offset: List[Int]
    var length: List[Int]
    var buckets: List[Int]
    var mask: Int
    var longest: Int
    """The bytes of the longest token the lookup holds: no longer key is hashed."""
    var prio: List[Int]
    """THE PAIR RULE (empty: ranks are ids). A tokenizer.json whose merge
    results do not take rising ids (FacebookAI/roberta-base renumbered its
    vocabulary), holds a token no merge makes, or makes one token by two
    merges (Llama 3.2: "ĠĠ ĠĠ" and "Ġ ĠĠĠ") is merged as Hugging Face merges:
    the adjacent pair (x, y) joins only when the merge list holds exactly
    (x, y), the lowest merge position first. The merges that make `id` are
    `pair_start[id] .. pair_start[id + 1]`; for each, `prio` its position in
    the list and `left` its left part's byte length (`pair_rank`)."""
    var left: List[Int]
    var pair_start: List[Int]
    var whole_first: Bool
    """Under the pair rule, look a whole pre-token up before merging only
    when the file says `ignore_merges` (Hugging Face's rule). Without the
    pair rule the whole lookup always comes first (tiktoken's rule, the same
    answer when ids rise with the merges)."""
    var missing_bytes: Bool
    """A single byte has no token (GPT-NeoX, SmolLM and StarCoder leave out
    0xC0, 0xC1, 0xF5 .. 0xFF and some control bytes, which `table_from_tokens`
    with holes accepts): `bpe_append` then follows Hugging Face's BPE for a
    character not in the vocabulary: without `unk_id` it is dropped (the
    bytes either side join); with it each such byte is the unk id, a run of
    them one unk id with `fuse_unk`."""
    var byte_id: List[Int]
    """The id of each single byte, -1 for none (256 entries)."""
    var unk_id: Int
    var fuse_unk: Bool

    def __init__(out self):
        self.arena = List[UInt8]()
        self.offset = List[Int]()
        self.length = List[Int]()
        self.buckets = List[Int]()
        self.mask = 0
        self.longest = 0
        self.prio = List[Int]()
        self.left = List[Int]()
        self.pair_start = List[Int]()
        self.whole_first = True
        self.missing_bytes = False
        self.byte_id = List[Int](length=256, fill=-1)
        self.unk_id = -1
        self.fuse_unk = False

    def n_tokens(self) -> Int:
        return len(self.offset)

    def _reserve(mut self, n_entries: Int):
        var size = 1
        while size < 2 * n_entries:
            size *= 2
        self.buckets = List[Int]()
        for _ in range(size):
            self.buckets.append(0)
        self.mask = size - 1

    def _hash(self, data: List[UInt8], start: Int, count: Int) -> UInt64:
        var h = FNV_OFFSET64
        for i in range(start, start + count):
            h = (h ^ UInt64(data[i])) * FNV_PRIME64
        return h

    def _equals(
        self, id: Int, data: List[UInt8], start: Int, count: Int
    ) -> Bool:
        if self.length[id] != count:
            return False
        var at = self.offset[id]
        for k in range(count):
            if self.arena[at + k] != data[start + k]:
                return False
        return True

    def _insert(mut self, id: Int) raises:
        var start = self.offset[id]
        var count = self.length[id]
        var slot = Int(self._hash(self.arena, start, count) & UInt64(self.mask))
        while self.buckets[slot] != 0:
            var other = self.buckets[slot] - 1
            if self._equals(other, self.arena, start, count):
                raise Error(
                    "rank table: token bytes appear twice, at rank "
                    + String(other)
                    + " and rank "
                    + String(id)
                )
            slot = (slot + 1) & self.mask
        self.buckets[slot] = id + 1
        self.longest = max(self.longest, count)

    def rank(self, data: List[UInt8], start: Int, count: Int) -> Int:
        """The rank (= id) of `data[start : start + count]`, or -1.

        A zero-length key cannot be in the table (no token is empty) and is
        answered -1 without probing, so the merge loop never has to special
        case it. Neither can a key longer than every token, so a document that
        is one word is not hashed to be told so."""
        if count <= 0 or count > self.longest:
            return -1
        var slot = Int(self._hash(data, start, count) & UInt64(self.mask))
        while self.buckets[slot] != 0:
            var id = self.buckets[slot] - 1
            if self._equals(id, data, start, count):
                return id
            slot = (slot + 1) & self.mask
        return -1

    def pair_rank(self, r: Int, x_len: Int) -> Int:
        """The pair rule's priority of the adjacent pieces (x of `x_len`
        bytes, y) whose join is token `r`: the position of the listed merge
        (x, y) among those that make `r` (`pair_priority`), -1 when none."""
        if r < 0:
            return -1
        for q in range(self.pair_start[r], self.pair_start[r + 1]):  # small-loop(the merges making one token: 1 or 2)
            var p = pair_priority(r, x_len, self.left[q], self.prio[q])
            if p >= 0:
                return p
        return -1

    def _rank_hashed(self, h: UInt64, data: List[UInt8], start: Int, count: Int) -> Int:
        """`rank` with the key's hash already taken."""
        if count <= 0 or count > self.longest:
            return -1
        var slot = Int(h & UInt64(self.mask))
        while self.buckets[slot] != 0:  # small-loop(one probe run)
            var id = self.buckets[slot] - 1
            if self._equals(id, data, start, count):
                return id
            slot = (slot + 1) & self.mask
        return -1

    def ranks_rise(self) -> Bool:
        """Whether every merge ranks above the merges its two parts need: the property the GPU encoder's rounds over
        a long word rely on (tokenizer/gpu/bpe_gpu.mojo, THE ROUNDS END). A table without it is encoded on the host's
        cores (the heap of impl/bpe.mojo), on every library; nothing is refused.

        A merge is, under the pair rule, a listed (x, y) at its position; otherwise every way to write a token t as
        two tokens x + y, at the rank t. A token's need is the highest rank of a merge that makes it (none: below
        every rank; without the pair rule a token of several bytes is taken to need its own rank). The test is one
        pass at load: each merge's two parts are looked up once (a part's prefix hash grows byte by byte, so a token
        of L bytes reads L bytes for its prefixes and the suffix of each prefix that is a token), so the time is
        linear in the merges' bytes.

        WHAT IT BUYS (the bound): a round merges every pair of its rank r in the words it reaches. A merge of rank r
        makes a token whose new pairs are merges with that token as a part, so of rank above r: no pair of rank r or
        below is made by a round of rank r, the next round's rank is above r, and the rounds are at most the distinct
        ranks the long words merge (at most the table's merges), whatever the words' length."""
        var n = len(self.length)
        if len(self.pair_start) > 0:
            var need = List[Int](length=n, fill=-1)
            for t in range(n):  # driver-loop: over the tokens, once per load
                for q in range(self.pair_start[t], self.pair_start[t + 1]):  # small-loop(the merges making one token)
                    need[t] = max(need[t], self.prio[q])
            for t in range(n):  # driver-loop: over the tokens, once per load
                var at = self.offset[t]
                for q in range(self.pair_start[t], self.pair_start[t + 1]):  # small-loop(the merges making one token)
                    var x = self.rank(self.arena, at, self.left[q])
                    var y = self.rank(self.arena, at + self.left[q], self.length[t] - self.left[q])
                    if x < 0 or y < 0 or need[x] >= self.prio[q] or need[y] >= self.prio[q]:
                        return False
            return True
        for t in range(n):  # driver-loop: over the tokens, once per load
            var at = self.offset[t]
            var size = self.length[t]
            var h = FNV_OFFSET64
            for m in range(1, size):  # small-loop(one token's prefixes)
                h = (h ^ UInt64(self.arena[at + m - 1])) * FNV_PRIME64
                var x = self._rank_hashed(h, self.arena, at, m)
                if x < 0:
                    continue
                var y = self.rank(self.arena, at + m, size - m)
                # a part of one byte is made by no merge; a longer one is taken as made at its own rank (a token
                # of several bytes that no split makes counts too: the answer may only err towards the host)
                if y >= 0 and ((m > 1 and x >= t) or (size - m > 1 and y >= t)):
                    return False
        return True

    def wide_tokens(self, over: Int) -> List[Int]:
        """The ids of the tokens of more than `over` bytes, ascending (the GPU encoder reads these by their ids,
        tokenizer/gpu/bpe_gpu.mojo; a vocabulary trained on words or code has none above a few hundred bytes)."""
        var ids = List[Int]()
        if self.longest > over:
            for id in range(len(self.length)):
                if self.length[id] > over:
                    ids.append(id)
        return ids^

    def wide_joins(self, over: Int) raises -> List[Int]:
        """Every way to write a token of more than `over` bytes as two tokens x and y: (x << 32 | y, the token) back to
        back, ascending by the first. The join of two pieces of text is such a token exactly when their ids are here,
        so nobody reads its bytes again. Only the lengths tokens have are tried as the length of x."""
        var found = List[Int]()
        var wide = self.wide_tokens(over)
        if len(wide) == 0:
            return found^
        var lengths = List[Int]()
        var seen = List[Bool](length=self.longest + 1, fill=False)
        for id in range(len(self.length)):
            if self.length[id] > 0 and not seen[self.length[id]]:
                seen[self.length[id]] = True
                lengths.append(self.length[id])
        var keys = List[Int]()
        var token_of = Dict[Int, Int]()
        for k in range(len(wide)):
            var at = self.offset[wide[k]]
            var n = self.length[wide[k]]
            for j in range(len(lengths)):
                var m = lengths[j]
                if m >= n or not seen[n - m]:
                    continue
                var x = self.rank(self.arena, at, m)
                if x < 0:
                    continue
                var y = self.rank(self.arena, at + m, n - m)
                if y >= 0:
                    keys.append((x << 32) | y)
                    token_of[(x << 32) | y] = wide[k]
        sort(keys)
        for k in range(len(keys)):
            found.append(keys[k])
            found.append(token_of[keys[k]])
        return found^

    def token_bytes(self, id: Int) raises -> List[UInt8]:
        if id < 0 or id >= len(self.offset):
            raise Error("token id out of range: " + String(id))
        var out = List[UInt8]()
        var at = self.offset[id]
        for k in range(self.length[id]):
            out.append(self.arena[at + k])
        return out^

    def append_token_bytes(self, mut out: List[UInt8], id: Int) raises:
        """`token_bytes` without the intermediate list, for `decode`."""
        if id < 0 or id >= len(self.offset):
            raise Error("token id out of range: " + String(id))
        var at = self.offset[id]
        for k in range(self.length[id]):
            out.append(self.arena[at + k])


def _hex_digit(b: UInt8) raises -> Int:
    var v = Int(b)
    if v >= 48 and v <= 57:  # '0'..'9'
        return v - 48
    if v >= 97 and v <= 102:  # 'a'..'f'
        return v - 97 + 10
    if v >= 65 and v <= 70:  # 'A'..'F'
        return v - 65 + 10
    raise Error("rank table: bad hex digit: " + String(v))


def load_rank_table(path: String) raises -> RankTable:
    """One pass over the file. Every check here is a REFUSAL, not a repair:
    a rank out of order, an odd hex field, an empty token or a duplicate key
    means the table is not a well-formed rank table, and continuing would
    produce a mismatch report that blames the merge loop.
    """
    # the file's bytes checked as text once, here (core/text_utf8.mojo `text_of_file`). The whole file is checked
    # because the parse below reads every byte of it and discards none (each line is a decimal rank, a tab and hex
    # digits; no comment): a byte above 127 was always refused, by the rank's or the hex digit's refusal, and is now
    # refused naming the file and the byte
    var bytes = List[UInt8]()
    with open(path, "r") as f:
        bytes = f.read_bytes()
    return parse_rank_table(text_of_file(bytes, path, "the rank file"), path)


def parse_rank_table(text: String, path: String) raises -> RankTable:
    """`load_rank_table`'s parse of rank-file text already in memory (the
    FAST tokenizer binding reads the canonical text the host binding renders).
    `path` names the source in every refusal."""
    # Two passes over the lines: the first counts entries so the bucket array
    # is sized once rather than rehashed, the second fills the tables.
    var n_lines = 0
    for line_slice in text.split("\n"):
        if String(line_slice).byte_length() > 0:
            n_lines += 1

    var table = RankTable()
    table._reserve(n_lines)

    var expect = 0
    for line_slice in text.split("\n"):
        var line = String(line_slice)
        if line.byte_length() == 0:
            continue
        var fields = line.split("\t")
        if len(fields) != 2:
            raise Error(
                path
                + ": line "
                + String(expect + 1)
                + " is not 'rank<TAB>hex', it has "
                + String(len(fields))
                + " fields"
            )
        var rank = Int(String(fields[0]))
        if rank != expect:
            raise Error(
                path
                + ": ranks must be 0.. ascending with no gaps; expected "
                + String(expect)
                + ", read "
                + String(rank)
            )
        var hexbytes = fields[1].as_bytes()
        var n_hex = len(hexbytes)
        if n_hex == 0 or n_hex % 2 != 0:
            raise Error(
                path
                + ": rank "
                + String(rank)
                + " has a "
                + String(n_hex)
                + "-digit hex field; a token is a non-empty whole number of"
                + " bytes"
            )
        table.offset.append(len(table.arena))
        table.length.append(n_hex // 2)
        for i in range(0, n_hex, 2):
            table.arena.append(
                UInt8(_hex_digit(hexbytes[i]) * 16 + _hex_digit(hexbytes[i + 1]))
            )
        table._insert(rank)
        expect += 1

    if table.n_tokens() == 0:
        raise Error(path + ": no tokens")
    return table^


@always_inline
def pair_priority(r: Int, x_len: Int, made_left: Int, made_prio: Int) -> Int:
    """THE PAIR RULE's one body (RankTable `prio`; host `bpe_append` and the
    GPU merge kernel call it): the adjacent pieces x (of `x_len` bytes) and y
    whose join is token `r` (made by the merge at position `made_prio`, whose
    left part has `made_left` bytes) merge at that position when the merge
    list holds exactly (x, y); -1 when they do not merge."""
    if r < 0 or made_prio < 0 or made_left != x_len:
        return -1
    return made_prio
