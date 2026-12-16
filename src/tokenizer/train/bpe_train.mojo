# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BYTE-PAIR VOCABULARY TRAINER, HOST COLUMN: count adjacent pairs, merge the winner, repeat, on every core.

`tokenizer/impl/bpe.mojo` APPLIES a vocabulary; this file BUILDS one. The rule (which pair wins, where it merges, when
training stops, where a document may be cut) is tokenizer/train/bpe_rule.mojo, shared with the GPU trainer
(tokenizer/gpu/bpe_train_gpu.mojo), and both write their vocabulary with `trained_vocab_from_pairs` below.
`tools/oracle/tokenizer_bpe_trainer.py` is an independent second implementation of the same stated algorithm, which
`tokenizer/checks/trainer_check.mojo` holds this one to, file byte for file byte.

THE PROPERTY. The same corpus and settings give the same vocabulary bytes on every CPU, at every worker count and on
every GPU vendor. It rests on three things:

1.  A TOTAL ORDER ON THE SELECTION (bpe_rule.mojo `pair_before`): the highest count, then the smallest
    `(left_id, right_id)`. There is no pair the rule cannot separate.
2.  EVERY PARALLEL RESULT IS AN INTEGER SUM OR THE MAXIMUM OF THAT ORDER. Neither depends on how the work was split or
    on the order the parts arrived in. No order a count, a group or a pair is held in reaches the result.
3.  NO FLOATS ANYWHERE. Counts, ids and the comparison are all integers.

WHAT RUNS IN PARALLEL (the worker count is the one rule of core/host_predict_threads.mojo; `tasks` sets it for a test):

  cut      the documents, cut further at `part_cut` places into pieces of about SEGMENT_BYTES, are pre-tokenized and
           counted by ranges of pieces; every worker keeps its own set of distinct pre-tokens;
  groups   the workers' sets are merged by key: a pre-token belongs to one partition by its hash, each worker merges
           one partition, and two pre-tokens are the same only when their bytes are;
  pairs    the first count over ranges of groups. Every symbol is a byte, so a worker's table is 65536 counters;
  merge    the groups that hold the winning pair, by ranges: each worker rewrites its own groups and keeps the changes
           of count in tables indexed by the neighbouring id; the changes are then summed into the pair table. A merge
           with few holders runs on the calling thread (starting workers costs more than the work).

  Serial by nature: the choice of the next pair (one heap read), the sum of the workers' changes (one step per distinct
  neighbour), the vocabulary's bytes (a token is built from earlier ones). One pre-token is rewritten by one worker.

COST. The pair counts are kept ACROSS merges and only the groups that hold the merged pair are touched. A count is a sum
of integers over groups, so taking away the pairs a merge broke and adding those it made leaves exactly the table a
full recount would build.

MEMORY beside the corpus, which is read in place: at most about 100 bytes per distinct pre-token per worker that saw it
while the corpus is cut, then 24 bytes per distinct pre-token, 4 bytes per symbol in them, and per pair about 100 bytes
plus 4 for each group that holds it; a worker of a merge holds 48 bytes per token of the vocabulary. Nothing grows with
the corpus except through its distinct pre-tokens. Counts are 64-bit.

THE NEGATIVE CONTROL. `-D MOJOLEARN_BPE_TRAINER_SABOTAGE=1` reverses ONLY the tie-break, taking the largest key among
the pairs sharing the top count. It must make the gate FAIL. On a corpus that never ties it would change nothing, which
is why `n_ties_broken` is carried out of the trainer and the fixture carries a corpus engineered to tie.
"""

from std.memory import unsafe_memcpy
from std.sys.compile import is_defined

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from tokenizer.impl.pretokenize import pretokenize
from tokenizer.impl.unicode_class import UnicodeClasses
from tokenizer.train.bpe_rule import (
    BYTE_TOKENS, merges_here, most_merges, pair_before, pair_key, pair_left, pair_right, part_cut, training_stops,
)

comptime BPE_TRAINER_SABOTAGE = is_defined["MOJOLEARN_BPE_TRAINER_SABOTAGE"]()
"""The negative control. Reverses the tie-break and nothing else."""

comptime FNV_OFFSET64: UInt64 = 14695981039346656037
comptime FNV_PRIME64: UInt64 = 1099511628211
comptime GOLDEN64: UInt64 = 11400714819323198485

#: The bytes of a document one step of the cut takes (a longer document is cut at `part_cut` places). It bounds the
#: copy and the offsets a worker holds, and gives the workers pieces small enough to share out evenly.
comptime SEGMENT_BYTES = 1 << 16
#: Scalar operations a corpus byte costs in the cut and the count (its class, its hash, its compare), for the grain rule.
comptime CUT_BYTE_WORK = 16
#: Scalar operations one holder of the merged pair costs beside its symbols: two reads far apart in memory.
comptime VISIT_WORK = 64
#: The pairs of two single bytes: the table of the first count.
comptime BYTE_PAIRS = 65536

comptime U8H = MutPointer[UInt8, MutUntrackedOrigin]
comptime I32H = MutPointer[Int32, MutUntrackedOrigin]
comptime I64H = MutPointer[Int64, MutUntrackedOrigin]
comptime IntH = MutPointer[Int, MutUntrackedOrigin]


@always_inline
def _ints(list: List[Int]) -> IntH:
    """A list's storage. The list must outlive every use; the callers name it again after the join."""
    return IntH(unsafe_from_address=Int(list.unsafe_ptr()))


@always_inline
def _i32s(list: List[Int32]) -> I32H:
    return I32H(unsafe_from_address=Int(list.unsafe_ptr()))


@always_inline
def _i64s(list: List[Int64]) -> I64H:
    return I64H(unsafe_from_address=Int(list.unsafe_ptr()))


@always_inline
def _units(tasks: Int, items: Int, work: Int) -> Int:
    """How many workers share `items` independent items of `work` scalar operations in all: the host's rule, or exactly
    `tasks` when a test sets it (never more than the items)."""
    if tasks > 0:
        return max(min(tasks, items), 1)
    return host_predict_task_count_work(items, work)


def _lower_bound(values: List[Int], wanted: Int) -> Int:
    """The first index of the ascending `values` whose value is not below `wanted`."""
    var lo = 0
    var hi = len(values)
    while lo < hi:
        var mid = (lo + hi) // 2
        if values[mid] < wanted:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _fnv(text: U8H, start: Int, count: Int) -> UInt64:
    var h = FNV_OFFSET64
    for i in range(start, start + count):
        h = (h ^ UInt64(text[i])) * FNV_PRIME64
    return h


struct PieceGroups(Copyable, Movable):
    """Distinct pre-tokens with their counts. A pre-token is named by the place of one occurrence in the corpus, which
    is read in place and outlives this table; two are the same only when their BYTES are (the hash only decides where
    to look). Open addressing with linear probing; a pre-token may hold NUL or a lone continuation byte."""

    var offset: List[Int]
    var length: List[Int]
    var count: List[Int64]
    var hash: List[UInt64]
    var buckets: List[Int]
    var mask: Int

    def __init__(out self):
        self.offset = List[Int]()
        self.length = List[Int]()
        self.count = List[Int64]()
        self.hash = List[UInt64]()
        self.buckets = List[Int](length=1024, fill=0)
        self.mask = 1023

    def n(self) -> Int:
        return len(self.offset)

    def _grow(mut self):
        var size = (self.mask + 1) * 2
        self.buckets = List[Int](length=size, fill=0)
        self.mask = size - 1
        for id in range(len(self.offset)):
            var slot = Int(self.hash[id] & UInt64(self.mask))
            while self.buckets[slot] != 0:
                slot = (slot + 1) & self.mask
            self.buckets[slot] = id + 1

    @always_inline
    def _same(self, id: Int, text: U8H, start: Int, count: Int) -> Bool:
        if self.length[id] != count:
            return False
        var at = self.offset[id]
        for k in range(count):
            if text[at + k] != text[start + k]:
                return False
        return True

    def add(mut self, text: U8H, start: Int, count: Int, hash: UInt64, times: Int64):
        """Count `times` occurrences of the `count` > 0 bytes at `start`, whose FNV-1a hash is `hash`."""
        var slot = Int(hash & UInt64(self.mask))
        while self.buckets[slot] != 0:
            var id = self.buckets[slot] - 1
            if self.hash[id] == hash and self._same(id, text, start, count):
                self.count[id] += times
                return
            slot = (slot + 1) & self.mask
        var id = len(self.offset)
        self.offset.append(start)
        self.length.append(count)
        self.count.append(times)
        self.hash.append(hash)
        self.buckets[slot] = id + 1
        if 2 * len(self.offset) > len(self.buckets):
            self._grow()


comptime GroupsH = MutPointer[PieceGroups, MutUntrackedOrigin]


@always_inline
def _partition(hash: UInt64, parts: Int) -> Int:
    """The partition a pre-token is merged in: a function of its bytes alone. It reads other bits than the tables do."""
    return Int(((hash ^ (hash >> 32)) * GOLDEN64) >> 33) % parts


def _segment_edges(text: U8H, offsets: List[Int], segment_bytes: Int) -> List[Int]:
    """The corpus as pieces that are pre-tokenized alone: the documents, a document longer than `segment_bytes` cut at
    the next `part_cut` place after each such length. Piece s is `[edges[s], edges[s + 1])`; empty documents leave
    nothing."""
    var edges = List[Int]()
    edges.append(offsets[0])
    for d in range(len(offsets) - 1):
        var at = offsets[d]
        var hi = offsets[d + 1]
        while at < hi:
            var next = hi
            if hi - at > segment_bytes:
                next = part_cut(text, at + segment_bytes, at, hi)
            edges.append(next)
            at = next
    return edges^


def _count_pieces(
    text: U8H, offsets: List[Int], classes: UnicodeClasses, segment_bytes: Int, tasks: Int
) raises -> List[PieceGroups]:
    """The corpus reduced to its distinct pre-tokens with their counts, as one table per partition: no pre-token is in
    two of them."""
    var edges = _segment_edges(text, offsets, segment_bytes)
    var segments = len(edges) - 1
    var made = List[PieceGroups]()
    if segments == 0:
        made.append(PieceGroups())
        return made^
    var base = edges[0]
    var total = edges[segments] - base
    var units = _units(tasks, segments, CUT_BYTE_WORK * total)
    # Unit u takes the pieces that start in its share of the bytes.
    var first = List[Int](capacity=units + 1)
    for u in range(units):
        first.append(min(_lower_bound(edges, base + u * (total // units)), segments))
        made.append(PieceGroups())
    first.append(segments)
    var failed = List[Int](length=units, fill=0)
    var classes_at = UnsafePointer(to=classes)
    var edge = _ints(edges)
    var begin = _ints(first)
    var fail = _ints(failed)
    var made_at = Int(made.unsafe_ptr())

    def _cut(unit: Int) {imm text, imm classes_at, imm edge, imm begin, imm fail, imm made_at}:
        var mine = GroupsH(unsafe_from_address=made_at) + unit
        try:
            var piece = List[UInt8]()
            for s in range(begin[unit], begin[unit + 1]):
                var a = edge[s]
                var m = edge[s + 1] - a
                piece.resize(m, UInt8(0))
                unsafe_memcpy(dest=piece.unsafe_ptr(), src=text + a, count=m)
                var bounds = pretokenize(piece, classes_at[])
                for k in range(len(bounds) - 1):
                    var start = a + bounds[k]
                    var count = bounds[k + 1] - bounds[k]
                    mine[].add(text, start, count, _fnv(text, start, count), Int64(1))
        except:
            fail[unit] = 1

    if units == 1:
        _cut(0)
    else:
        host_parallelize(_cut, units)
    _ = len(edges)
    _ = len(first)
    for u in range(units):
        if failed[u] != 0:
            raise Error("train_bpe: the pre-tokenizer failed on the corpus")
    if units == 1:
        return made^

    var merged = List[PieceGroups](capacity=units)
    for _ in range(units):
        merged.append(PieceGroups())
    var merged_at = Int(merged.unsafe_ptr())

    def _merge(part: Int) {imm text, imm made_at, imm merged_at, imm units}:
        var mine = GroupsH(unsafe_from_address=merged_at) + part
        for u in range(units):
            var theirs = GroupsH(unsafe_from_address=made_at) + u
            for id in range(theirs[].n()):
                var hash = theirs[].hash[id]
                if _partition(hash, units) == part:
                    mine[].add(text, theirs[].offset[id], theirs[].length[id], hash, theirs[].count[id])

    host_parallelize(_merge, units)
    _ = len(made)
    return merged^


struct PairTable(Movable):
    """Adjacent-pair counts kept ACROSS the merge loop. A pair gets a dense entry id the first time it is seen and
    keeps it; an open-addressing table with linear probing maps the key to the id.

    `where[id]` lists the groups that were given the pair, each once: the pair of two bytes when the corpus was counted,
    any other pair in the one merge that made the newer of its two ids (a merge only makes pairs with its own new id on
    one side). A later merge may have taken the pair out of a group again, so the merge loop looks before it rewrites;
    a holder is never MISSING, and the loop checks that by requiring the merged pair's count to reach exactly zero.
    `held[id]` is the length that list has or is about to be given.

    `pushed[id]` is the count last put on the heap for the pair and `stamp[id]` the last merge that changed it, so a
    merge pushes each changed pair once, with its final count.

    ORDER. Nothing here reaches the result: the heap orders `(count, key)` totally, and the counts are integer sums."""

    var keys: List[Int64]
    var vals: List[Int64]
    var pushed: List[Int64]
    var stamp: List[Int]
    var held: List[Int]
    var where: List[List[Int32]]
    var buckets: List[Int]
    var mask: Int

    def __init__(out self):
        self.keys = List[Int64]()
        self.vals = List[Int64]()
        self.pushed = List[Int64]()
        self.stamp = List[Int]()
        self.held = List[Int]()
        self.where = List[List[Int32]]()
        self.buckets = List[Int](length=1024, fill=0)
        self.mask = 1023

    @always_inline
    def _slot(self, key: Int64) -> Int:
        # Fibonacci hashing: spreads the dense low ids across the table. The hash reaches only WHERE an id sits.
        var h = UInt64(key) * GOLDEN64
        return Int((h >> 32) ^ h) & self.mask

    def n(self) -> Int:
        return len(self.keys)

    def _grow(mut self):
        var size = (self.mask + 1) * 2
        self.buckets = List[Int](length=size, fill=0)
        self.mask = size - 1
        for id in range(len(self.keys)):
            var slot = self._slot(self.keys[id])
            while self.buckets[slot] != 0:
                slot = (slot + 1) & self.mask
            self.buckets[slot] = id + 1

    @always_inline
    def find_or_add(mut self, key: Int64) -> Int:
        var slot = self._slot(key)
        while self.buckets[slot] != 0:
            var id = self.buckets[slot] - 1
            if self.keys[id] == key:
                return id
            slot = (slot + 1) & self.mask
        var id = len(self.keys)
        self.keys.append(key)
        self.vals.append(Int64(0))
        self.pushed.append(Int64(0))
        self.stamp.append(-1)
        self.held.append(0)
        self.where.append(List[Int32]())
        self.buckets[slot] = id + 1
        if 2 * len(self.keys) > self.mask + 1:
            self._grow()
        return id


struct PairHeap(Movable):
    """A binary heap of `(count, key, entry id)` whose top is the pair the selection rule picks (bpe_rule.mojo
    `pair_before`; the LARGEST key among equal counts under the negative control). Entries are never updated in place. A
    pair whose count moved gets a new entry, and an entry whose count is no longer the pair's count is dropped when it
    reaches the top."""

    var count: List[Int64]
    var key: List[Int64]
    var id: List[Int]
    var reverse: Bool

    def __init__(out self, reverse: Bool):
        self.count = List[Int64]()
        self.key = List[Int64]()
        self.id = List[Int]()
        self.reverse = reverse

    def n(self) -> Int:
        return len(self.count)

    @always_inline
    def _before(self, i: Int, j: Int) -> Bool:
        if self.reverse:
            # THE NEGATIVE CONTROL: the opposite end of the same total order.
            return pair_before(self.count[i], -self.key[i], self.count[j], -self.key[j])
        return pair_before(self.count[i], self.key[i], self.count[j], self.key[j])

    @always_inline
    def _swap(mut self, i: Int, j: Int):
        var c = self.count[i]
        var k = self.key[i]
        var d = self.id[i]
        self.count[i] = self.count[j]
        self.key[i] = self.key[j]
        self.id[i] = self.id[j]
        self.count[j] = c
        self.key[j] = k
        self.id[j] = d

    def push(mut self, count: Int64, key: Int64, id: Int):
        self.count.append(count)
        self.key.append(key)
        self.id.append(id)
        var i = len(self.count) - 1
        while i > 0:
            var parent = (i - 1) // 2
            if not self._before(i, parent):
                break
            self._swap(i, parent)
            i = parent

    def pop(mut self):
        var last = len(self.count) - 1
        self._swap(0, last)
        _ = self.count.pop()
        _ = self.key.pop()
        _ = self.id.pop()
        var i = 0
        while True:
            var l = 2 * i + 1
            var r = l + 1
            var top = i
            if l < last and self._before(l, top):
                top = l
            if r < last and self._before(r, top):
                top = r
            if top == i:
                break
            self._swap(i, top)
            i = top


# The four kinds of pair a merge of (left, right) into `new` changes, each named by the one id x that varies.
comptime LOST_LEFT = 0  # (x, left): the pair before the merged one
comptime LOST_RIGHT = 1  # (right, x): the pair after it
comptime MADE_LEFT = 2  # (x, new)
comptime MADE_RIGHT = 3  # (new, x)


struct MergeChanges(Copyable, Movable):
    """What one worker's groups change in one merge: counts indexed by the kind and the id x (no hashing, nothing shared
    with another worker), the groups that now hold each made pair, and how often the merged pair itself went."""

    var ids: Int
    var moved: List[Int64]
    """Per (kind, x): the count that moved. After the sum, for a made pair, the address its next holder is written at."""
    var touched: List[Int]
    """The (kind, x) places of `moved` in use."""
    var entry: List[Int]
    """Per touched place, its pair's entry id, set by the sum."""
    var last: List[Int32]
    """Per made (kind, x): the last group noted, so a group that holds a pair twice is noted once."""
    var noted: List[Int32]
    """Per made (kind, x): the groups noted."""
    var note_place: List[Int]
    var note_group: List[Int32]
    var merged: Int64

    def __init__(out self, ids: Int):
        self.ids = ids
        self.moved = List[Int64](length=4 * ids, fill=Int64(0))
        self.touched = List[Int]()
        self.entry = List[Int]()
        self.last = List[Int32](length=2 * ids, fill=Int32(-1))
        self.noted = List[Int32](length=2 * ids, fill=Int32(0))
        self.note_place = List[Int]()
        self.note_group = List[Int32]()
        self.merged = Int64(0)

    @always_inline
    def _move(mut self, kind: Int, x: Int32, times: Int64):
        var place = kind * self.ids + Int(x)
        if self.moved[place] == 0:  # every change of a place has one sign, so 0 means not touched yet
            self.touched.append(place)
        self.moved[place] += times

    @always_inline
    def _make(mut self, kind: Int, x: Int32, times: Int64, group: Int32):
        self._move(kind, x, times)
        var at = (kind - MADE_LEFT) * self.ids + Int(x)
        if self.last[at] != group:
            self.last[at] = group
            self.noted[at] += 1
            self.note_place.append(kind * self.ids + Int(x))
            self.note_group.append(group)

    def rewrite(
        mut self, seq: I32H, n: Int, group: Int32, times: Int64, left: Int32, right: Int32, new: Int32
    ) -> Int:
        """Merge (left, right) in the `n` ids at `seq`, left to right and non-overlapping, in place (the write index
        never passes the read index), and note every count that moves: each broken old pair once, each new pair once.
        Returns the new length, `n` when the group does not hold the pair. tokenizer/gpu/bpe_train_gpu.mojo
        `gpu_train_apply_kernel` is the same walk over the device's pair table."""
        var r = 0
        while r + 1 < n and not merges_here(seq[r], seq[r + 1], left, right):
            r += 1
        if r + 1 >= n:
            return n
        var w = r
        var old_before = seq[r - 1] if r > 0 else Int32(-1)
        var new_before = old_before
        while r < n:
            var x = seq[r]
            if r + 1 < n and merges_here(x, seq[r + 1], left, right):
                self.merged += times
                if r > 0:
                    self._move(LOST_LEFT, old_before, times)
                    self._make(MADE_LEFT, new_before, times, group)
                if r + 2 < n:
                    var z = seq[r + 2]
                    # When the next two ids merge as well, that merge notes the pair between.
                    if not (r + 3 < n and merges_here(z, seq[r + 3], left, right)):
                        self._move(LOST_RIGHT, z, times)
                        self._make(MADE_RIGHT, z, times, group)
                old_before = right
                new_before = new
                seq[w] = new
                r += 2
            else:
                old_before = x
                new_before = x
                seq[w] = x
                r += 1
            w += 1
        return w

    def scatter(mut self):
        """Write every noted group into its pair's list, whose addresses the sum left in `moved`."""
        for k in range(len(self.note_place)):
            var place = self.note_place[k]
            var at = Int(self.moved[place])
            I32H(unsafe_from_address=at)[0] = self.note_group[k]
            self.moved[place] = Int64(at + 4)

    def clear(mut self):
        for k in range(len(self.touched)):
            var place = self.touched[k]
            self.moved[place] = Int64(0)
            if place >= MADE_LEFT * self.ids:
                self.last[place - MADE_LEFT * self.ids] = Int32(-1)
                self.noted[place - MADE_LEFT * self.ids] = Int32(0)
        self.touched.clear()
        self.entry.clear()
        self.note_place.clear()
        self.note_group.clear()
        self.merged = Int64(0)


comptime ChangesH = MutPointer[MergeChanges, MutUntrackedOrigin]


struct Corpus(Movable):
    """The distinct pre-tokens as ids, flat: group g's ids are `seq[start[g] : start[g] + length[g]]`, its occurrences
    `count[g]`. `start` ascends and ends with the symbol total."""

    var start: List[Int]
    var length: List[Int]
    var count: List[Int64]
    var seq: List[Int32]

    def __init__(out self, text: U8H, parts: List[PieceGroups]):
        """Every group's bytes become ids, one worker a partition."""
        var n_parts = len(parts)
        var group_base = List[Int](capacity=n_parts)
        var symbol_base = List[Int](capacity=n_parts)
        var groups = 0
        var symbols = 0
        for p in range(n_parts):
            group_base.append(groups)
            symbol_base.append(symbols)
            groups += parts[p].n()
            for id in range(parts[p].n()):
                symbols += parts[p].length[id]
        self.start = List[Int](length=groups + 1, fill=symbols)
        self.length = List[Int](length=groups, fill=0)
        self.count = List[Int64](length=groups, fill=Int64(0))
        self.seq = List[Int32](unsafe_uninit_length=symbols)
        var parts_at = Int(parts.unsafe_ptr())
        var gb = _ints(group_base)
        var sb = _ints(symbol_base)
        var start = _ints(self.start)
        var length = _ints(self.length)
        var count = _i64s(self.count)
        var seq = _i32s(self.seq)

        def _fill(p: Int) {imm text, imm parts_at, imm gb, imm sb, imm start, imm length, imm count, imm seq}:
            var part = GroupsH(unsafe_from_address=parts_at) + p
            var g = gb[p]
            var at = sb[p]
            for id in range(part[].n()):
                var n = part[].length[id]
                var from_byte = part[].offset[id]
                start[g] = at
                length[g] = n
                count[g] = part[].count[id]
                for i in range(n):
                    seq[at + i] = Int32(text[from_byte + i])
                at += n
                g += 1

        host_parallelize(_fill, n_parts)
        _ = len(parts)
        _ = len(group_base)
        _ = len(symbol_base)

    def groups(self) -> Int:
        return len(self.length)

    def symbols(self) -> Int:
        return len(self.seq)


def _count_byte_pairs(corpus: Corpus, mut table: PairTable, tasks: Int):
    """The first count: every adjacent pair of every group, times the group's count, and the groups that hold it. Every
    id is still a byte, so each worker counts in a table of BYTE_PAIRS places and the tables are summed."""
    var groups = corpus.groups()
    var symbols = corpus.symbols()
    if groups == 0:
        return
    var units = _units(tasks, groups, 8 * symbols)
    var first = List[Int](capacity=units + 1)
    for u in range(units):
        first.append(min(_lower_bound(corpus.start, u * (symbols // units)), groups))
    first.append(groups)
    var sums = List[Int64](length=units * BYTE_PAIRS, fill=Int64(0))
    var holders = List[Int](length=units * BYTE_PAIRS, fill=0)
    var begin = _ints(first)
    var start = _ints(corpus.start)
    var length = _ints(corpus.length)
    var count = _i64s(corpus.count)
    var seq = _i32s(corpus.seq)
    var sum_at = _i64s(sums)
    var holder_at = _ints(holders)

    def _count(unit: Int) {imm begin, imm start, imm length, imm count, imm seq, imm sum_at, imm holder_at}:
        var base = unit * BYTE_PAIRS
        var last = List[Int](length=BYTE_PAIRS, fill=-1)
        for g in range(begin[unit], begin[unit + 1]):
            var at = start[g]
            for i in range(at, at + length[g] - 1):
                var pair = Int(seq[i]) * BYTE_TOKENS + Int(seq[i + 1])
                sum_at[base + pair] += count[g]
                if last[pair] != g:
                    last[pair] = g
                    holder_at[base + pair] += 1

    host_parallelize(_count, units)

    # The workers' tables summed, and each worker's place in each pair's list of holders: worker order, then group order.
    for pair in range(BYTE_PAIRS):
        var total = Int64(0)
        var held = 0
        for u in range(units):
            total += sums[u * BYTE_PAIRS + pair]
            held += holders[u * BYTE_PAIRS + pair]
        if held == 0:
            continue
        var id = table.find_or_add(pair_key(Int32(pair // BYTE_TOKENS), Int32(pair % BYTE_TOKENS)))
        table.vals[id] = total
        table.held[id] = held
        table.where[id] = List[Int32](unsafe_uninit_length=held)
        var at = Int(table.where[id].unsafe_ptr())
        for u in range(units):
            var mine = holders[u * BYTE_PAIRS + pair]
            holders[u * BYTE_PAIRS + pair] = at
            at += 4 * mine

    def _list(unit: Int) {imm begin, imm start, imm length, imm seq, imm holder_at}:
        var base = unit * BYTE_PAIRS
        var last = List[Int](length=BYTE_PAIRS, fill=-1)
        for g in range(begin[unit], begin[unit + 1]):
            var at = start[g]
            for i in range(at, at + length[g] - 1):
                var pair = Int(seq[i]) * BYTE_TOKENS + Int(seq[i + 1])
                if last[pair] != g:
                    last[pair] = g
                    var to = holder_at[base + pair]
                    I32H(unsafe_from_address=to)[0] = Int32(g)
                    holder_at[base + pair] = to + 4

    host_parallelize(_list, units)
    _ = len(first)
    _ = len(sums)
    _ = len(holders)


struct TrainedVocabulary(Copyable, Movable):
    """The trained table: token bytes in rank order (rank = id), the merges
    in the order they were made, and the counters that let a caller see the
    tie rule was REACHED."""

    var arena: List[UInt8]
    var offset: List[Int]
    var length: List[Int]
    var merge_left: List[Int]
    var merge_right: List[Int]
    var n_ties_broken: Int
    var n_groups: Int

    def __init__(out self):
        self.arena = List[UInt8]()
        self.offset = List[Int]()
        self.length = List[Int]()
        self.merge_left = List[Int]()
        self.merge_right = List[Int]()
        self.n_ties_broken = 0
        self.n_groups = 0

    def n_tokens(self) -> Int:
        return len(self.offset)

    def n_merges(self) -> Int:
        return len(self.merge_left)

    def token_bytes(self, id: Int) raises -> List[UInt8]:
        if id < 0 or id >= len(self.offset):
            raise Error("trained vocabulary: id out of range: " + String(id))
        var out = List[UInt8]()
        var at = self.offset[id]
        for k in range(self.length[id]):
            out.append(self.arena[at + k])
        return out^


def train_bpe(
    documents: List[List[UInt8]],
    classes: UnicodeClasses,
    vocab_size: Int,
    min_frequency: Int,
    break_ties_high: Bool = False,
    tasks: Int = 0,
    segment_bytes: Int = SEGMENT_BYTES,
) raises -> TrainedVocabulary:
    """`train_bpe_text` on documents held as separate lists (the command line and the checks): their bytes are put back
    to back once."""
    var offsets = List[Int](capacity=len(documents) + 1)
    offsets.append(0)
    for d in range(len(documents)):
        offsets.append(offsets[d] + len(documents[d]))
    var text = List[UInt8](unsafe_uninit_length=max(offsets[len(documents)], 1))
    for d in range(len(documents)):
        if len(documents[d]) > 0:
            unsafe_memcpy(dest=text.unsafe_ptr() + offsets[d], src=documents[d].unsafe_ptr(), count=len(documents[d]))
    var vocab = train_bpe_text(
        U8H(unsafe_from_address=Int(text.unsafe_ptr())), offsets, classes, vocab_size, min_frequency, break_ties_high,
        tasks, segment_bytes,
    )
    _ = len(text)
    return vocab^


def train_bpe_text(
    text: U8H,
    offsets: List[Int],
    classes: UnicodeClasses,
    vocab_size: Int,
    min_frequency: Int,
    break_ties_high: Bool = False,
    tasks: Int = 0,
    segment_bytes: Int = SEGMENT_BYTES,
) raises -> TrainedVocabulary:
    """Train a byte-level BPE vocabulary on the host's cores.

    The corpus is read in place: document d is the bytes `[offsets[d], offsets[d + 1])` at `text` (ascending offsets,
    one more than the documents). Each document is pre-tokenized ALONE, so no pre-token spans a document join and the
    order the documents arrive in cannot reach the result. The vocabulary starts as the 256 single bytes (id = byte
    value) and grows to `vocab_size`, or stops early when no pair reaches `min_frequency`.

    `break_ties_high=True` is the negative control at run time: it reverses only the tie-break. `tasks` (0: the host's
    rule) and `segment_bytes` set the split for a test; neither can reach the result.
    """
    if vocab_size < 256:
        raise Error(
            "train_bpe: vocab_size "
            + String(vocab_size)
            + " is below the 256 single-byte tokens"
        )
    if min_frequency < 1:
        raise Error(
            "train_bpe: min_frequency "
            + String(min_frequency)
            + " must be at least 1"
        )

    # 1.  The corpus as distinct pre-tokens with counts, then as sequences of ids.
    var parts = _count_pieces(text, offsets, classes, max(segment_bytes, 1), tasks)
    var n_groups = 0
    for p in range(len(parts)):
        n_groups += parts[p].n()
    if n_groups > 2147483647:
        raise Error("train_bpe: the corpus has " + String(n_groups) + " distinct pre-tokens; at most 2147483647")
    var merges = List[Int32](capacity=2)
    if n_groups == 0:
        return trained_vocab_from_pairs(_i32s(merges), 0, 0, 0)
    var corpus = Corpus(text, parts)
    parts.clear()
    var limit = most_merges(vocab_size, corpus.symbols(), n_groups)
    var n_ties = 0

    # 2.  The merge loop. The counts are built ONCE and then maintained: a merge touches only the groups that hold the
    #     merged pair (see `PairTable`, and COST in the module docstring).
    var reverse = break_ties_high
    comptime if BPE_TRAINER_SABOTAGE:
        reverse = True
    var table = PairTable()
    var heap = PairHeap(reverse)
    if limit > 0:
        _count_byte_pairs(corpus, table, tasks)
    for id in range(table.n()):
        table.pushed[id] = table.vals[id]
        heap.push(table.vals[id], table.keys[id], id)

    var start = _ints(corpus.start)
    var length = _ints(corpus.length)
    var count = _i64s(corpus.count)
    var seq = _i32s(corpus.seq)
    var visit_work = VISIT_WORK + 4 * (corpus.symbols() // max(n_groups, 1))
    var changes = List[MergeChanges]()
    var changed = List[Int]()
    for merge_no in range(limit):
        # THE SELECTION (bpe_rule.mojo). An entry whose count is no longer its pair's is stale.
        while heap.n() > 0 and heap.count[0] != table.vals[heap.id[0]]:
            heap.pop()
        if heap.n() == 0:
            break
        var best_id = heap.id[0]
        var best_key = heap.key[0]
        var best_count = heap.count[0]
        if training_stops(best_count, Int64(min_frequency)):
            break
        heap.pop()

        # A tie is another pair holding the same count.
        while heap.n() > 0 and (
            heap.count[0] != table.vals[heap.id[0]] or heap.id[0] == best_id
        ):
            heap.pop()
        if heap.n() > 0 and heap.count[0] == best_count:
            n_ties += 1

        var left = pair_left(best_key)
        var right = pair_right(best_key)
        var new = Int32(BYTE_TOKENS + merge_no)
        merges.append(left)
        merges.append(right)

        # Only the groups that hold the pair, each named once, so no two workers meet in a group.
        var holders = List[Int32]()
        swap(holders, table.where[best_id])
        var n_holders = len(holders)
        var units = _units(tasks, n_holders, n_holders * visit_work)
        while len(changes) < units:
            changes.append(MergeChanges(BYTE_TOKENS + limit))
        var chunk = host_predict_chunk(n_holders, units)
        var holder = _i32s(holders)
        var changes_at = Int(changes.unsafe_ptr())

        def _rewrite(
            unit: Int
        ) {
            imm changes_at, imm holder, imm n_holders, imm chunk, imm start, imm length, imm count, imm seq, imm left,
            imm right, imm new
        }:
            var mine = ChangesH(unsafe_from_address=changes_at) + unit
            for h in range(unit * chunk, min((unit + 1) * chunk, n_holders)):
                var g = Int(holder[h])
                length[g] = mine[].rewrite(seq + start[g], length[g], holder[h], count[g], left, right, new)

        if units == 1:
            _rewrite(0)
        else:
            host_parallelize(_rewrite, units)
        _ = len(holders)

        # The sum of the workers' changes. A made pair belongs to this merge alone, so its list of holders is the
        # workers' notes back to back.
        for u in range(units):
            ref mine = changes[u]
            table.vals[best_id] -= mine.merged
            for t in range(len(mine.touched)):
                var place = mine.touched[t]
                var kind = place // mine.ids
                var x = Int32(place % mine.ids)
                var key: Int64
                if kind == LOST_LEFT:
                    key = pair_key(x, left)
                elif kind == LOST_RIGHT:
                    key = pair_key(right, x)
                elif kind == MADE_LEFT:
                    key = pair_key(x, new)
                else:
                    key = pair_key(new, x)
                var id = table.find_or_add(key)
                mine.entry.append(id)
                if table.stamp[id] != merge_no:
                    table.stamp[id] = merge_no
                    changed.append(id)
                if kind < MADE_LEFT:
                    table.vals[id] -= mine.moved[place]
                else:
                    table.vals[id] += mine.moved[place]
                    mine.moved[place] = Int64(4 * table.held[id])
                    table.held[id] += Int(mine.noted[place - MADE_LEFT * mine.ids])
        for u in range(units):
            ref mine = changes[u]
            for t in range(len(mine.touched)):
                var place = mine.touched[t]
                if place >= MADE_LEFT * mine.ids:
                    var id = mine.entry[t]
                    if len(table.where[id]) != table.held[id]:
                        table.where[id] = List[Int32](unsafe_uninit_length=table.held[id])
                    mine.moved[place] += Int64(Int(table.where[id].unsafe_ptr()))

        def _note(unit: Int) {imm changes_at}:
            var mine = ChangesH(unsafe_from_address=changes_at) + unit
            mine[].scatter()
            mine[].clear()

        if units == 1:
            _note(0)
        else:
            host_parallelize(_note, units)

        # `where` must have named EVERY holder: the pair is gone.
        if table.vals[best_id] != 0:
            raise Error(
                "train_bpe: the merged pair is still counted "
                + String(table.vals[best_id])
                + " times after its merge"
            )

        for t in range(len(changed)):
            var id = changed[t]
            if table.vals[id] != table.pushed[id]:
                table.pushed[id] = table.vals[id]
                if table.vals[id] > 0:
                    heap.push(table.vals[id], table.keys[id], id)
                else:
                    table.where[id] = List[Int32]()  # both ids are older than any later merge: it never comes back
        changed.clear()
    _ = corpus.groups()
    _ = len(changes)

    var vocab = trained_vocab_from_pairs(_i32s(merges), len(merges) // 2, n_ties, n_groups)
    _ = len(merges)
    return vocab^


def trained_vocab_from_pairs(
    pairs: MutPointer[Int32, MutUntrackedOrigin], n_merges: Int, n_ties: Int, n_groups: Int,
) raises -> TrainedVocabulary:
    """The trained vocabulary from its merges (`2 * n_merges` int32 (left, right) ids back to back at `pairs`), the one
    body of every column: the 256 single bytes, then each merge's token (the bytes of its left part, then its right
    part) in merge order, the merges and the tie count. Serial by nature: every token is built from earlier ones."""
    var vocab = TrainedVocabulary()
    vocab.n_groups = n_groups
    vocab.n_ties_broken = n_ties
    for b in range(256):
        vocab.offset.append(len(vocab.arena))
        vocab.length.append(1)
        vocab.arena.append(UInt8(b))
    for k in range(n_merges):
        var a = Int(pairs[2 * k])
        var b = Int(pairs[2 * k + 1])
        var n_tokens = len(vocab.offset)
        if a < 0 or a >= n_tokens or b < 0 or b >= n_tokens:
            raise Error("ValueError: merge " + String(k) + " names an id outside [0, " + String(n_tokens) + ")")
        # The bytes are built into a temporary first: the arena is about to
        # be appended to, and reading it while growing it corrupts it.
        var joined = List[UInt8]()
        for i in range(vocab.length[a]):
            joined.append(vocab.arena[vocab.offset[a] + i])
        for i in range(vocab.length[b]):
            joined.append(vocab.arena[vocab.offset[b] + i])
        vocab.offset.append(len(vocab.arena))
        vocab.length.append(len(joined))
        for i in range(len(joined)):
            vocab.arena.append(joined[i])
        vocab.merge_left.append(a)
        vocab.merge_right.append(b)
    return vocab^
