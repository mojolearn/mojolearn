# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pretrained-vocabulary tokenizer `mojolearn.models.Tokenizer` drives
on its fast tables: byte-level BPE over a rank table with the split pattern a
PARAMETER (one of the three with a fast body, tokenizer/impl/pretokenize.mojo
PATTERN_*) and the file's added (special) tokens.

The cut, the merge loop, the special-token split and the decode run over the
same pinned Unicode tables and the same merge loop (`impl/bpe.mojo`) as
`BpeTokenizer`, so a `Tokenizer` with the space-led pattern and
`BpeTokenizer` give the same ids by construction.

ADDED TOKENS (Hugging Face's added vocabulary). The text is split at the
added tokens' contents in ONE pass from the left: at each position the first
token (longest first, then by bytes) whose content matches there is taken,
Hugging Face's leftmost-longest match; the segments between them are encoded
alone (a token ends the text before it). The tokens are bucketed by their
first byte once at construction, so a position costs the tokens that start
with its byte, never all of them. A SPECIAL added token takes part only with
`allow_special` (the public default is True, as Hugging Face matches them in
every text; False reads them as ordinary text); a token the file marks
`"special": false` (for example a run of spaces) always does.
`lstrip` takes the whitespace before the token into it (not past the
previous token's end), `rstrip` the whitespace after it (Rust's
`char::is_whitespace`, `added_white_space`), as Hugging Face's
`find_matches` does. `decode` renders an added token's content; an added id
wins over a rank with the same id; an id with no token (a hole of the rank
table) or past the table renders nothing, as Hugging Face's decode skips it;
a negative id is refused.

DIGITS. `digits` (tokenizer/impl/pretokenize.mojo DIGITS_*) is a
tokenizer.json's `Digits` step before the cut, applied to every segment.
"""

from tokenizer.impl.bpe import bpe_append
from tokenizer.impl.pretokenize import pretokenize_pattern, DIGITS_NONE
from tokenizer.impl.ranks import RankTable
from tokenizer.impl.unicode_class import UnicodeClasses, decode_codepoint

comptime SP_SPECIAL = 1
"""`sp_special` bit: a special token (matched only with allow_special)."""
comptime SP_LSTRIP = 2
"""`sp_special` bit: the token takes the whitespace before it."""
comptime SP_RSTRIP = 4
"""`sp_special` bit: the token takes the whitespace after it."""


@always_inline
def added_white_space(cp: Int) -> Bool:
    """Rust's `char::is_whitespace` (the Unicode White_Space property), the
    class Hugging Face's lstrip / rstrip take: the host split and the GPU
    kernels call this one body."""
    if cp < 0:
        return False
    if cp < 0x80:
        return (cp >= 9 and cp <= 13) or cp == 32
    return (
        cp == 0x85 or cp == 0xA0 or cp == 0x1680 or (cp >= 0x2000 and cp <= 0x200A)
        or cp == 0x2028 or cp == 0x2029 or cp == 0x202F or cp == 0x205F or cp == 0x3000
    )


def first_byte_buckets(firsts: List[Int], mut start: List[Int], mut order: List[Int]):
    """The added tokens (in their match order, `firsts` their first bytes)
    bucketed by first byte, stable: bucket `c` is `order[start[c]:start[c+1]]`
    (`start` has 257 entries). Built once per load, by the host split and the
    GPU table alike."""
    start = List[Int](length=257, fill=0)
    for r in range(len(firsts)):  # small-loop(the added tokens, once per load)
        start[firsts[r] + 1] += 1
    for c in range(256):  # small-loop(the 256 byte values)
        start[c + 1] += start[c]
    var fill = start.copy()
    order = List[Int](length=len(firsts), fill=0)
    for r in range(len(firsts)):  # small-loop(the added tokens, once per load)
        order[fill[firsts[r]]] = r
        fill[firsts[r]] += 1


struct VocabTokenizer(Movable):
    var ranks: RankTable
    var classes: UnicodeClasses
    var pattern: Int
    var digits: Int
    var sp_arena: List[UInt8]
    var sp_offset: List[Int]
    var sp_length: List[Int]
    var sp_id: List[Int]
    var sp_special: List[Int]
    """The token's bits SP_SPECIAL (matched only with `allow_special`),
    SP_LSTRIP, SP_RSTRIP; in the order of `sp_id`."""
    var n_always: Int
    """How many added tokens are matched in every text."""
    var added_of: List[Int]
    """id -> index into the specials, or -1; length `n_vocab()`."""
    var sp_first: List[Int]
    """257 bucket starts into `sp_by_first` (`first_byte_buckets`)."""
    var sp_by_first: List[Int]

    def __init__(
        out self,
        var ranks: RankTable,
        var classes: UnicodeClasses,
        pattern: Int,
    ):
        self.ranks = ranks^
        self.classes = classes^
        self.pattern = pattern
        self.digits = DIGITS_NONE
        self.sp_arena = List[UInt8]()
        self.sp_offset = List[Int]()
        self.sp_length = List[Int]()
        self.sp_id = List[Int]()
        self.sp_special = List[Int]()
        self.n_always = 0
        self.added_of = List[Int]()
        self.sp_first = List[Int](length=257, fill=0)
        self.sp_by_first = List[Int]()

    def set_specials(
        mut self, arena: List[UInt8], lengths: List[Int], ids: List[Int], special: List[Bool], strip: List[Int]
    ) raises:
        """The added tokens, `(content bytes, id, special, strip)` (`strip`
        the bits SP_LSTRIP | SP_RSTRIP, or empty for none), stored longest
        first and then by bytes, the order the split prefers at a tie in
        position."""
        var n = len(lengths)
        if len(special) != n or len(ids) != n or (len(strip) != 0 and len(strip) != n):
            raise Error("ValueError: added tokens: contents, ids and flags differ in count")
        var offs = List[Int](capacity=n)
        var at = 0
        for k in range(n):
            if lengths[k] <= 0 or ids[k] < 0:
                raise Error(
                    "ValueError: added token "
                    + String(k)
                    + " is not a non-empty content to a non-negative id"
                )
            # lane w464 (2026-12-17): two compares per added token, at construction. The contents lie inside the
            # bytes given (they are copied from `arena` below), and an id is below 2**31, the id range of the
            # vocabulary reader (tokenizer/bpe_model.mojo "model.vocab has an id of 2^31 or more"): the id table
            # below runs to the largest id, and an id of 2**63 - 1 wrapped `id + 1` and was written past it
            if lengths[k] > len(arena) - at:
                raise Error("ValueError: added token " + String(k) + "'s content runs past the token bytes given")
            if ids[k] >= 2147483648:
                raise Error("ValueError: added token " + String(k) + " has an id of 2^31 or more")
            offs.append(at)
            at += lengths[k]
        # insertion sort of the indices by (-length, bytes)
        var order = List[Int](capacity=n)
        for k in range(n):
            var j = len(order)
            order.append(k)
            while j > 0 and _before(arena, offs, lengths, k, order[j - 1]):
                order[j] = order[j - 1]
                j -= 1
            order[j] = k
        var top = self.ranks.n_tokens()
        for k in range(n):
            if ids[k] + 1 > top:
                top = ids[k] + 1
        self.added_of = List[Int](length=top, fill=-1)
        var firsts = List[Int](capacity=n)
        for r in range(n):
            var k = order[r]
            if self.added_of[ids[k]] >= 0:
                raise Error(
                    "ValueError: two added tokens share id " + String(ids[k])
                )
            self.sp_offset.append(len(self.sp_arena))
            self.sp_length.append(lengths[k])
            self.sp_id.append(ids[k])
            var bits = (SP_SPECIAL if special[k] else 0) | ((strip[k] & (SP_LSTRIP | SP_RSTRIP)) if len(strip) > 0 else 0)
            self.sp_special.append(bits)
            if not special[k]:
                self.n_always += 1
            for i in range(lengths[k]):
                self.sp_arena.append(arena[offs[k] + i])
            firsts.append(Int(arena[offs[k]]))
            self.added_of[ids[k]] = r
        first_byte_buckets(firsts, self.sp_first, self.sp_by_first)

    def n_ranks(self) -> Int:
        return self.ranks.n_tokens()

    def n_vocab(self) -> Int:
        if len(self.added_of) > self.ranks.n_tokens():
            return len(self.added_of)
        return self.ranks.n_tokens()

    def max_token_bytes(self) -> Int:
        var longest = 1
        for i in range(self.ranks.n_tokens()):
            if self.ranks.length[i] > longest:
                longest = self.ranks.length[i]
        for k in range(len(self.sp_length)):
            if self.sp_length[k] > longest:
                longest = self.sp_length[k]
        return longest

    def encode_ordinary(
        self, text: List[UInt8], start: Int, end: Int, mut out: List[Int]
    ) raises:
        if end <= start:
            return
        var seg = List[UInt8](capacity=end - start)
        for i in range(start, end):
            seg.append(text[i])
        var bounds = pretokenize_pattern(seg, self.classes, self.pattern, self.digits)
        for k in range(len(bounds) - 1):
            bpe_append(out, self.ranks, seg, bounds[k], bounds[k + 1])

    def _match_at(self, text: List[UInt8], p: Int, n: Int, allow_special: Bool) -> Int:
        """The first added token (in match order) whose content matches at
        `p` and ends inside the text, among those taking part, or -1."""
        var c = Int(text[p])
        for q in range(self.sp_first[c], self.sp_first[c + 1]):  # small-loop(the tokens starting with this byte)
            var r = self.sp_by_first[q]
            if not allow_special and (self.sp_special[r] & SP_SPECIAL) != 0:
                continue
            var m = self.sp_length[r]
            if p + m > n:
                continue
            var at0 = self.sp_offset[r]
            var hit = True
            for k in range(1, m):
                if text[p + k] != self.sp_arena[at0 + k]:
                    hit = False
                    break
            if hit:
                return r
        return -1

    def encode(self, text: List[UInt8], allow_special: Bool) raises -> List[Int]:
        var out = List[Int]()
        var n = len(text)
        if len(self.sp_id) == 0 or (not allow_special and self.n_always == 0):
            self.encode_ordinary(text, 0, n, out)
            return out^
        var seg = 0  # the text not yet encoded starts here (the previous token's end)
        var p = 0
        while p < n:
            var r = self._match_at(text, p, n, allow_special)
            if r < 0:
                p += 1
                continue
            var s = p
            var e = p + self.sp_length[r]
            if (self.sp_special[r] & SP_LSTRIP) != 0:
                s = _white_back(text, p, seg)
            if (self.sp_special[r] & SP_RSTRIP) != 0:
                e = _white_fwd(text, e, n)
            self.encode_ordinary(text, seg, s, out)
            out.append(self.sp_id[r])
            seg = e
            p = e
        self.encode_ordinary(text, seg, n, out)
        return out^

    def pretokenize(self, text: List[UInt8]) raises -> List[Int]:
        return pretokenize_pattern(text, self.classes, self.pattern, self.digits)

    def append_decoded(self, mut out: List[UInt8], id: Int, k: Int) raises:
        if id >= 0 and id < len(self.added_of) and self.added_of[id] >= 0:
            var r = self.added_of[id]
            var at = self.sp_offset[r]
            for i in range(self.sp_length[r]):
                out.append(self.sp_arena[at + i])
        elif id >= 0 and id < self.ranks.n_tokens() and self.ranks.length[id] > 0:
            self.ranks.append_token_bytes(out, id)
        elif id < 0:
            raise Error("ValueError: id " + String(id) + " at position " + String(k) + " is negative")
        # else: an id with no token (a hole of the table) or past it (a model has more output rows than tokens:
        # the output rows padded to a round count) renders nothing, as Hugging Face's decode skips it, so generated ids always
        # decode


def _white_back(text: List[UInt8], p: Int, lo: Int) raises -> Int:
    """lstrip: the start of the whitespace codepoints ending at `p`, never
    below `lo` (the previous token's end): Hugging Face's
    `max(space_leftmost_at_end(text[..p]), start_offset)`."""
    var q = p
    while q > lo:  # small-loop(the whitespace before one added token)
        var found = False
        for w in range(1, 5):  # small-loop(the codepoint widths)
            if q - w < lo:
                break
            var s = decode_codepoint(text, q - w)
            if s[0] >= 0 and s[1] == w:
                if added_white_space(s[0]):
                    q -= w
                    found = True
                break
        if not found:
            break
    return q


def _white_fwd(text: List[UInt8], e: Int, n: Int) raises -> Int:
    """rstrip: past the whitespace codepoints starting at `e`
    (`space_rightmost_at_start`)."""
    var q = e
    while q < n:  # small-loop(the whitespace after one added token)
        var s = decode_codepoint(text, q)
        if not added_white_space(s[0]):
            break
        q += s[1]
    return q


def _before(
    arena: List[UInt8], offs: List[Int], lengths: List[Int], x: Int, y: Int
) -> Bool:
    """Special `x` sorts before `y`: longer first, then smaller bytes."""
    if lengths[x] != lengths[y]:
        return lengths[x] > lengths[y]
    for i in range(lengths[x]):
        var a = arena[offs[x] + i]
        var b = arena[offs[y] + i]
        if a != b:
            return a < b
    return False
