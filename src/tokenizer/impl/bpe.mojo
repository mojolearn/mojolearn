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

COST. The loop is O(pieces^2) probes: a scan for the minimum per merge. A
pre-token is a word, not a document -- the pattern cannot produce an
unbounded letter run in practice, and the longest pre-token in the fixture
is 20 bytes -- so the quadratic form is measured in tens of probes and buys
a loop with no incremental-rank bookkeeping to get wrong. The linked-list
form tiktoken uses is a speed decision and this module makes no speed claim.
"""

from tokenizer.impl.ranks import RankTable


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
    # skips the loop entirely and is what tiktoken does first as well.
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
    var pairs = len(ranks.pair_start) > 0
    var bounds = List[Int]()
    for i in range(start, end + 1):
        bounds.append(i)

    while len(bounds) > 2:
        var best_rank = -1
        var best_at = -1
        for k in range(len(bounds) - 2):
            var r = ranks.rank(data, bounds[k], bounds[k + 2] - bounds[k])
            if pairs and r >= 0:
                r = ranks.pair_rank(r, bounds[k + 1] - bounds[k])
            if r >= 0 and (best_at < 0 or r < best_rank):
                best_rank = r
                best_at = k
        if best_at < 0:
            break
        # Merge: the boundary between the two pieces disappears.  List.pop
        # shifts the suffix in place; rebuilding the whole list here used to
        # allocate and copy every surviving boundary after every merge.
        _ = bounds.pop(best_at + 1)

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
