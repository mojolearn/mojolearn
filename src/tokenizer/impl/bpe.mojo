# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The byte-pair merge loop, one pre-token at a time.

THE RULE, and there is only one: while some adjacent pair of pieces has a
rank in the table, merge the pair with the LOWEST rank. Rank order is merge
order, which is what makes the result independent of where you start
scanning. Ranks are unique per token in the table (`load_rank_table` refuses
a duplicate key), so "the lowest" is never ambiguous and no tie rule is
needed -- the `<` below is deliberate, and a `<=` would still be
deterministic but would be a different algorithm on a table that did have
ties.

A piece is always a CONTIGUOUS slice of the pre-token, because every merge
joins neighbours, so the state is just a list of boundary offsets into the
caller's byte buffer: merging is deleting one boundary and a rank probe is
`ranks.rank(data, bounds[k], bounds[k + 2] - bounds[k])`. Nothing is copied
and nothing is allocated per probe.

COST. A pre-token of up to SCAN_BYTES bytes is merged by a scan for the
minimum per merge over the pairs' kept ranks: a probe a pair, then two a
merge (at most 3 n), and O(pieces^2) integer compares. A longer one (a genome, a page without a
space, one repeated letter: the pattern does not bound a run) keeps its
pairs in a heap ordered by (rank, place), which is the scan's own choice:
each merge takes one pair off and puts at most two on, so `n` bytes cost
about 3 n probes and n log n compares.
"""

from tokenizer.impl.ranks import RankTable

#: The longest pre-token merged by scanning. At 64 bytes the scan compares up to 64 * 64 / 2 = 2048 kept ranks; both ask
#: for at most 3 * 64, each a hash of a few bytes; far below it the heap's lists cost more than the scan.
comptime SCAN_BYTES: Int = 64


def bpe_append(
    mut out: List[Int],
    ranks: RankTable,
    data: List[UInt8],
    start: Int,
    end: Int,
) raises:
    """Append the ids of the pre-token `data[start:end]` to `out`."""
    var count = end - start
    if count <= 0:
        return

    # The whole pre-token is usually already a token; probing once for it
    # skips the loop entirely (the rank-file rule).
    # Under the pair rule (RankTable `prio`) only when the file says
    # ignore_merges, as Hugging Face does; the flags are read once per
    # pre-token, outside the merge loop.
    if ranks.whole_first:
        var whole = ranks.rank(data, start, count)
        if whole >= 0:
            out.append(whole)
            return
    if not ranks.missing_bytes:
        _merge_append(out, ranks, data, start, end)
        return
    # A byte with no token (RankTable `missing_bytes`): Hugging Face's BPE
    # leaves a character not in the vocabulary out of the word (no unk
    # token: the bytes either side become neighbours) or makes it the unk id
    # (a run of them one unk id with fuse_unk; the known runs between merge
    # alone). Only tables with such a byte pay this pass.
    if ranks.unk_id < 0:
        var kept = List[UInt8](capacity=count)
        for i in range(start, end):
            if ranks.byte_id[Int(data[i])] >= 0:
                kept.append(data[i])
        _merge_append(out, ranks, kept, 0, len(kept))
        return
    var i = start
    while i < end:
        var known = ranks.byte_id[Int(data[i])] >= 0
        var j = i + 1
        while j < end and (ranks.byte_id[Int(data[j])] >= 0) == known:
            j += 1
        if known:
            _merge_append(out, ranks, data, i, j)
        else:
            for _ in range(1 if ranks.fuse_unk else j - i):
                out.append(ranks.unk_id)
        i = j


def _merge_append(
    mut out: List[Int],
    ranks: RankTable,
    data: List[UInt8],
    start: Int,
    end: Int,
) raises:
    """The merge loop over `data[start:end]` (every byte a token): the
    lowest-rank adjacent pair merged until none has a rank, then the ids."""
    if end <= start:
        return
    if end - start > SCAN_BYTES:
        _merge_append_long(out, ranks, data, start, end)
        return
    var pairs = len(ranks.pair_start) > 0
    var bounds = List[Int](capacity=end - start + 1)
    for i in range(start, end + 1):
        bounds.append(i)
    # Pair k is the pieces [bounds[k], bounds[k + 1]) and [bounds[k + 1], bounds[k + 2]); its rank is asked for once,
    # and again only when a merge beside it has changed one of the two.
    var joined = List[Int](capacity=end - start)
    for i in range(start, end - 1):
        joined.append(_joined_rank(ranks, pairs, data, i, i + 1, i + 2))

    while len(joined) > 0:
        var best_rank = -1
        var best_at = -1
        for k in range(len(joined)):
            var r = joined[k]
            if r >= 0 and (best_at < 0 or r < best_rank):
                best_rank = r
                best_at = k
        if best_at < 0:
            break
        # Merge: the boundary between the two pieces disappears.  List.pop
        # shifts the suffix in place; rebuilding the whole list here used to
        # allocate and copy every surviving boundary after every merge.
        _ = bounds.pop(best_at + 1)
        _ = joined.pop(best_at)
        if best_at > 0:
            joined[best_at - 1] = _joined_rank(ranks, pairs, data, bounds[best_at - 1], bounds[best_at],
                                               bounds[best_at + 1])
        if best_at < len(joined):
            joined[best_at] = _joined_rank(ranks, pairs, data, bounds[best_at], bounds[best_at + 1],
                                           bounds[best_at + 2])

    for k in range(len(bounds) - 1):
        var id = ranks.rank(data, bounds[k], bounds[k + 1] - bounds[k])
        if id < 0:
            # Unreachable on a table holding all 256 single bytes (the Python
            # door refuses any other), and the loop only stops when no pair
            # merges, so every
            # surviving piece is either a single byte or a piece that was
            # merged through a rank and therefore IS a token. Raised rather
            # than dropped because a silent gap would corrupt the id stream.
            raise Error(
                "bpe: piece at offset "
                + String(bounds[k])
                + " of length "
                + String(bounds[k + 1] - bounds[k])
                + " has no rank; the table is missing a single-byte token"
            )
        out.append(id)


struct _PairQueue(Movable):
    """The adjacent pairs that merge, the first one on top: the lowest rank,
    then the leftmost, the pair the scan of `_merge_append` would choose. A
    pair is the pieces `[lo, mid)` and `[mid, hi)`."""

    var rank: List[Int]
    var lo: List[Int]
    var mid: List[Int]
    var hi: List[Int]

    def __init__(out self):
        self.rank = List[Int]()
        self.lo = List[Int]()
        self.mid = List[Int]()
        self.hi = List[Int]()

    @always_inline
    def _before(self, i: Int, j: Int) -> Bool:
        return self.rank[i] < self.rank[j] or (self.rank[i] == self.rank[j] and self.lo[i] < self.lo[j])

    @always_inline
    def _swap(mut self, i: Int, j: Int):
        self.rank.swap_elements(i, j)
        self.lo.swap_elements(i, j)
        self.mid.swap_elements(i, j)
        self.hi.swap_elements(i, j)

    def push(mut self, rank: Int, lo: Int, mid: Int, hi: Int):
        self.rank.append(rank)
        self.lo.append(lo)
        self.mid.append(mid)
        self.hi.append(hi)
        var i = len(self.rank) - 1
        while i > 0:
            var parent = (i - 1) // 2
            if not self._before(i, parent):
                break
            self._swap(i, parent)
            i = parent

    def drop(mut self):
        """Take the first pair off."""
        if len(self.rank) > 1:
            self._swap(0, len(self.rank) - 1)
        _ = self.rank.pop()
        _ = self.lo.pop()
        _ = self.mid.pop()
        _ = self.hi.pop()
        var last = len(self.rank)
        var i = 0
        while True:
            var top = i
            for child in range(2 * i + 1, min(2 * i + 3, last)):
                if self._before(child, top):
                    top = child
            if top == i:
                return
            self._swap(i, top)
            i = top


@always_inline
def _joined_rank(ranks: RankTable, pairs: Bool, data: List[UInt8], lo: Int, mid: Int, hi: Int) -> Int:
    """The rank at which the pieces `[lo, mid)` and `[mid, hi)` merge, -1 when they do not."""
    var r = ranks.rank(data, lo, hi - lo)
    if pairs and r >= 0:
        r = ranks.pair_rank(r, mid - lo)
    return r


def _merge_append_long(
    mut out: List[Int],
    ranks: RankTable,
    data: List[UInt8],
    start: Int,
    end: Int,
) raises:
    """`_merge_append` for a long pre-token, the same ids: the pairs that
    merge wait in a heap. A piece only grows, so a waiting pair still stands
    exactly when the piece at `lo` ends at `mid` and the one at `mid` ends
    at `hi`; every other pair is dropped when it reaches the top. A merge may
    make a pair of a lower rank than its own (a table whose ranks do not rise
    with its merges): that pair is then the next on top, as in the scan."""
    var pairs = len(ranks.pair_start) > 0
    # per byte: the end of the piece that starts there (0: none does), and the start of the piece that ends there
    var ends = List[Int](capacity=end - start)
    var starts = List[Int](capacity=end - start + 1)
    starts.append(start)
    for i in range(start, end):
        ends.append(i + 1)
        starts.append(i)
    var queue = _PairQueue()
    for i in range(start, end - 1):
        var r = _joined_rank(ranks, pairs, data, i, i + 1, i + 2)
        if r >= 0:
            queue.push(r, i, i + 1, i + 2)
    while len(queue.rank) > 0:
        var lo = queue.lo[0]
        var mid = queue.mid[0]
        var hi = queue.hi[0]
        queue.drop()
        if ends[lo - start] != mid or ends[mid - start] != hi:
            continue
        ends[lo - start] = hi
        ends[mid - start] = 0
        starts[hi - start] = lo
        if lo > start:
            var before = starts[lo - start]
            var r = _joined_rank(ranks, pairs, data, before, lo, hi)
            if r >= 0:
                queue.push(r, before, lo, hi)
        if hi < end:
            var after = ends[hi - start]
            var r = _joined_rank(ranks, pairs, data, lo, hi, after)
            if r >= 0:
                queue.push(r, lo, hi, after)

    var at = start
    while at < end:
        var next = ends[at - start]
        var id = ranks.rank(data, at, next - at)
        if id < 0:
            raise Error(
                "bpe: piece at offset "
                + String(at)
                + " of length "
                + String(next - at)
                + " has no rank; the table is missing a single-byte token"
            )
        out.append(id)
        at = next
