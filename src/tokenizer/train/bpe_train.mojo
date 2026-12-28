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
  pairs    the first count over ranges of rows (`Corpus`: a pre-token, or a part of a long one). Every symbol is a byte,
           so a worker's table is 65536 counters, summed by ranges of pairs;
  merge    the rows that hold the winning pair, by ranges: each worker rewrites its own rows and keeps the changes of
           count in tables indexed by the neighbouring id; the changes are then summed into the pair table. A merge
           with few holders runs on the calling thread (starting workers costs more than the work).

  A pre-token of more than WORD_LONG bytes (a genome on one line) is held in parts that are rows of their own, so a merge
  reads only the parts that hold the pair, on every core (bpe_rule.mojo, ONE WORD IN MANY PARTS, with the proof).

  Serial: the choice of the next pair (one heap read, log of the pairs), the sum of the workers' changes into the one
  pair table (one look-up per distinct neighbour a worker met: a few hundred a merge, less than starting the workers
  again would cost; the table grows in place, so two workers could not insert at once), the vocabulary's bytes (a token
  is built from earlier ones). A document with no place to cut (a genome on one line) is pre-tokenized by one worker
  (the pattern's scan reads it left to right, a few ns a byte); its long pre-token is then hashed in parts on every core
  (`_piece_hash`) and cut into rows of parts that every core merges.

COST. The pair counts are kept ACROSS merges and only the rows that hold the merged pair are touched. A count is a sum
of integers over rows, so taking away the pairs a merge broke and adding those it made leaves exactly the table a
full recount would build. A pair enters the heap once, when it is made; its count is looked at again only when it
reaches the top.

MEMORY beside the corpus, which is read in place: at most about 100 bytes per distinct pre-token per worker that saw it
while the corpus is cut, then 24 bytes per row, 4 bytes per symbol, and per pair about 80 bytes plus 4 for each row
that holds it; a worker of a merge holds 48 bytes per token of the vocabulary. Nothing grows with the corpus except
through its distinct pre-tokens. Counts are 64-bit.

THE NEGATIVE CONTROL. `-D MOJOLEARN_BPE_TRAINER_SABOTAGE=1` reverses ONLY the tie-break, taking the largest key among
the pairs sharing the top count. It must make the gate FAIL. On a corpus that never ties it would change nothing, which
is why `n_ties_broken` is carried out of the trainer and the fixture carries a corpus engineered to tie.
"""

from std.builtin.sort import sort
from std.collections import Array
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from tokenizer.impl.pretokenize import pretokenize
from tokenizer.impl.unicode_class import UnicodeClasses
from tokenizer.train.bpe_rule import (
    BYTE_TOKENS, LINK_DONE, LINK_NONE, ROLE_LEFT, ROLE_RIGHT, STEP_AFTER, STEP_BEFORE, STEP_MERGES, WORD_LONG, WORD_PART,
    first_merge, link_next, link_role, links_apply, merge_step, most_merges, pair_before, pair_key, pair_left, pair_right,
    part_cut, part_links, training_stops,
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
#: Scalar operations of writing one noted row into a made pair's list: two reads and a write far apart in memory.
comptime NOTE_WORK = 32
#: The pairs of two single bytes: the table of the first count.
comptime BYTE_PAIRS = 65536

comptime U8H = MutPointer[UInt8, MutUntrackedOrigin]
comptime I32H = MutPointer[Int32, MutUntrackedOrigin]
comptime I64H = MutPointer[Int64, MutUntrackedOrigin]
comptime IntH = MutPointer[Int, MutUntrackedOrigin]
comptime U64H = MutPointer[UInt64, MutUntrackedOrigin]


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
        h = (h ^ UInt64(text[unsafe_offset=i])) * FNV_PRIME64
    return h


def _piece_hash(text: U8H, start: Int, count: Int) -> UInt64:
    """The hash a pre-token is grouped by: FNV-1a of its bytes, and for one of more than WORD_LONG bytes (a genome on one
    line) the FNV-1a hashes of its WORD_PART-byte parts, taken on every core and folded in their order. Both are
    functions of the bytes alone, so equal pre-tokens meet whichever worker hashed them; the hash orders nothing the
    vocabulary reads. Inside a worker's own split the parts run on that worker (host_parallelize, NESTED REGIONS)."""
    if count <= WORD_LONG:
        return _fnv(text, start, count)
    var parts = (count + WORD_PART - 1) // WORD_PART
    var each = List[UInt64](length=parts, fill=UInt64(0))
    var each_at = U64H(unsafe_from_address=Int(each.unsafe_ptr()))

    def _part(k: Int) {imm text, imm start, imm count, imm each_at}:
        var lo = start + k * WORD_PART
        each_at[unsafe_offset=k] = _fnv(text, lo, min(WORD_PART, start + count - lo))

    host_parallelize(_part, parts, CUT_BYTE_WORK * count)
    var h = FNV_OFFSET64
    for k in range(parts):  # small-loop(one word's parts: a word a kilobyte)
        h = (h ^ each[k]) * GOLDEN64
        h ^= h >> 29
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
            if text[unsafe_offset=at + k] != text[unsafe_offset=start + k]:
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
comptime ListsH = MutPointer[List[Int], MutUntrackedOrigin]
comptime SumsH = MutPointer[List[Int64], MutUntrackedOrigin]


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
    # Worker u's pre-tokens by partition: those of partition p are `order[u][place[u * (units + 1) + p] : the next place]`,
    # so the merge of a partition reads its own and not everyone's.
    var order = List[List[Int]](capacity=units)
    for _ in range(units):
        order.append(List[Int]())
    var places = List[Int](length=units * (units + 1), fill=0)
    var failed = List[Int](length=units, fill=0)
    var classes_at = Pointer(to=classes)
    var edge = _ints(edges)
    var begin = _ints(first)
    var fail = _ints(failed)
    var made_at = Int(made.unsafe_ptr())
    var order_at = Int(order.unsafe_ptr())
    var place = _ints(places)

    def _cut(
        unit: Int
    ) {imm text, imm classes_at, imm edge, imm begin, imm fail, imm made_at, imm order_at, imm place, imm units}:
        # The table is this worker's own until it is complete: two workers' tables side by side in one list would share
        # cache lines, and every new pre-token writes to its table's header.
        var mine = PieceGroups()
        try:
            var piece = List[UInt8]()
            for s in range(begin[unsafe_offset=unit], begin[unsafe_offset=unit + 1]):
                var a = edge[unsafe_offset=s]
                var m = edge[unsafe_offset=s + 1] - a
                piece.resize(m, UInt8(0))
                unsafe_memcpy(dest=piece.unsafe_ptr(), src=text.unsafe_offset(a), count=m)
                var bounds = pretokenize(piece, classes_at[])
                for k in range(len(bounds) - 1):
                    var start = a + bounds[k]
                    var count = bounds[k + 1] - bounds[k]
                    mine.add(text, start, count, _piece_hash(text, start, count), Int64(1))
        except:
            fail[unsafe_offset=unit] = 1
        if units > 1:
            var n = mine.n()
            var ids = List[Int](length=n, fill=0)
            var row = place.unsafe_offset(unit * (units + 1))
            for id in range(n):
                row[unsafe_offset=_partition(mine.hash[id], units) + 1] += 1
            for p in range(units):
                row[unsafe_offset=p + 1] += row[unsafe_offset=p]
            var next = List[Int](capacity=units)
            for p in range(units):
                next.append(row[unsafe_offset=p])
            for id in range(n):
                var p = _partition(mine.hash[id], units)
                ids[next[p]] = id
                next[p] += 1
            var ids_to = ListsH(unsafe_from_address=order_at).unsafe_offset(unit)
            ids_to[] = ids^
        var groups_to = GroupsH(unsafe_from_address=made_at).unsafe_offset(unit)
        groups_to[] = mine^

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

    def _merge(part: Int) {imm text, imm made_at, imm merged_at, imm order_at, imm place, imm units}:
        var mine = PieceGroups()
        for u in range(units):
            var theirs = GroupsH(unsafe_from_address=made_at).unsafe_offset(u)
            var ids = ListsH(unsafe_from_address=order_at).unsafe_offset(u)
            for k in range(place[unsafe_offset=u * (units + 1) + part], place[unsafe_offset=u * (units + 1) + part + 1]):
                var id = ids[][k]
                mine.add(
                    text, theirs[].offset[id], theirs[].length[id], theirs[].hash[id], theirs[].count[id]
                )
        var groups_to = GroupsH(unsafe_from_address=merged_at).unsafe_offset(part)
        groups_to[] = mine^

    host_parallelize(_merge, units)
    _ = len(made)
    _ = len(order)
    _ = len(places)
    return merged^


struct PairTable(Movable):
    """Adjacent-pair counts kept ACROSS the merge loop. A pair gets a dense entry id the first time it is seen and
    keeps it; an open-addressing table with linear probing maps the key to the id.

    `where[id]` lists the rows (`Corpus`) that were given the pair, each once: the pair of two bytes when the corpus was
    counted, any other pair in the one merge that made the newer of its two ids (a merge only makes pairs with its own
    new id on one side). A pair of two rows of one word is the row's that holds its right id. A later merge may have
    taken the pair out of a row again, so the merge loop looks before it rewrites; a holder is never MISSING, and the
    loop checks that by requiring the merged pair's count to reach exactly zero. A pair made below `min_frequency` gets
    no list: from then on its count only falls, so it is never merged. `held[id]` is the length that list has or is
    about to be given.

    ORDER. Nothing here reaches the result: the heap orders `(count, key)` totally, and the counts are integer sums."""

    var keys: List[Int64]
    var vals: List[Int64]
    var held: List[Int]
    var where: List[List[Int32]]
    var buckets: List[Int]
    var mask: Int

    def __init__(out self):
        self.keys = List[Int64]()
        self.vals = List[Int64]()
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
        self.held.append(0)
        self.where.append(List[Int32]())
        self.buckets[slot] = id + 1
        if 2 * len(self.keys) > self.mask + 1:
            self._grow()
        return id


struct PairHeap(Movable):
    """A binary heap of `(count, key, entry id)` whose top is the pair the selection rule picks (bpe_rule.mojo
    `pair_before`; the LARGEST key among equal counts under the negative control). A pair has one entry, put in when the
    pair is made. Its count only falls after that (a later merge makes other pairs), and the entry is not touched when
    it does: an entry that reaches the top with an old count gets the pair's count and sinks (`settle`). Every entry
    stands at or before its pair's place in the order, so a top whose count is the pair's is the first of all."""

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
        self._swap(0, len(self.count) - 1)
        _ = self.count.pop()
        _ = self.key.pop()
        _ = self.id.pop()
        self._sink()

    def settle(mut self, vals: List[Int64], min_frequency: Int64):
        """Bring the first pair to the top with its count as it is now; a pair that no merge can take any more goes."""
        while len(self.count) > 0:
            var now = vals[self.id[0]]
            if self.count[0] == now:
                return
            if training_stops(now, min_frequency):
                self.pop()
            else:
                self.count[0] = now
                self._sink()

    def _sink(mut self):
        var last = len(self.count)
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
    var apart: Array[Int64, 16]
    """Never read: two cache lines between one worker's fields and the next one's in the list that holds them."""

    def __init__(out self, ids: Int):
        self.apart = Array[Int64, 16](fill=Int64(0))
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
        Returns the new length, `n` when the group does not hold the pair. What each step does is bpe_rule.mojo
        `merge_step`, shared with the GPU's `gpu_train_apply_kernel`; here the changes go to this worker's tables."""
        var r = first_merge(seq, n, left, right)
        if r == n:
            return n
        var w = r
        var old_before = seq[unsafe_offset=r - 1] if r > 0 else Int32(-1)
        var new_before = old_before
        var gone = Int64(0)
        while r < n:
            var step = merge_step(seq, r, n, left, right)
            if step & STEP_MERGES:
                gone += times
                if step & STEP_BEFORE:
                    self._move(LOST_LEFT, old_before, times)
                    self._make(MADE_LEFT, new_before, times, group)
                if step & STEP_AFTER:
                    var z = seq[unsafe_offset=r + 2]
                    self._move(LOST_RIGHT, z, times)
                    self._make(MADE_RIGHT, z, times, group)
                old_before = right
                new_before = new
                seq[unsafe_offset=w] = new
                r += 2
            else:
                var x = seq[unsafe_offset=r]
                old_before = x
                new_before = x
                seq[unsafe_offset=w] = x
                r += 1
            w += 1
        self.merged += gone
        return w

    def rewrite_part(
        mut self, seq: I32H, n: Int, row: Int32, times: Int64, left: Int32, right: Int32, new: Int32, before: Int32,
        link: Int, after: Int32,
    ) -> Int:
        """`rewrite` of the `n` > 0 ids of one part of a long word, whose neighbours other workers rewrite at the same
        time (bpe_rule.mojo, ONE WORD IN MANY PARTS): `before` the id before the part (-1: none), `link` the state
        there, `after` the id after it (-1: none), all three as they were before this merge. Returns the new length."""
        var state = link
        var old = before
        var gone = Int64(0)
        var w = 0
        for r in range(n):
            var x = seq[unsafe_offset=r]
            var role = link_role(x, seq[unsafe_offset=r + 1] if r + 1 < n else after, state, left, right)
            if role == ROLE_RIGHT:
                gone += times
            else:
                if old >= 0:
                    if role == ROLE_LEFT:
                        self._move(LOST_LEFT, old, times)
                        self._make(MADE_LEFT, new if state == LINK_DONE else old, times, row)
                    elif state == LINK_DONE:
                        self._move(LOST_RIGHT, x, times)
                        self._make(MADE_RIGHT, x, times, row)
                seq[unsafe_offset=w] = new if role == ROLE_LEFT else x
                w += 1
            state = link_next(x, state, left, right)
            old = x
        self.merged += gone
        return w

    def scatter(mut self):
        """Write every noted row into its pair's list, whose addresses the sum left in `moved` (0: the pair has none)."""
        for k in range(len(self.note_place)):
            var place = self.note_place[k]
            var at = Int(self.moved[place])
            if at == 0:
                continue
            I32H(unsafe_from_address=at)[unsafe_offset=0] = self.note_group[k]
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
    """The distinct pre-tokens as ids, flat, in rows: row g's ids are `seq[start[g] : start[g] + length[g]]`, its
    occurrences `count[g]`. `start` ascends and ends with the symbol total. A pre-token is one row; one of more than
    WORD_LONG bytes is a row per WORD_PART of them (bpe_rule.mojo, ONE WORD IN MANY PARTS), behind all the others."""

    var start: List[Int]
    var length: List[Int]
    var count: List[Int64]
    var seq: List[Int32]
    var whole: Int
    """The rows below this one are whole pre-tokens, the others parts of long ones."""
    var before: List[Int]
    """Per part (row - `whole`): the row of the nearest part before it, in its word, that holds ids; -1 for none."""
    var after: List[Int]

    def __init__(out self, text: U8H, parts: List[PieceGroups]):
        """Every pre-token's bytes become ids: one worker a partition, then the parts of the long ones shared out."""
        var n_parts = len(parts)
        var group_base = List[Int](capacity=n_parts)
        var symbol_base = List[Int](capacity=n_parts)
        var long_part = List[Int]()
        var long_id = List[Int]()
        var groups = 0
        var symbols = 0
        for p in range(n_parts):
            group_base.append(groups)
            symbol_base.append(symbols)
            for id in range(parts[p].n()):
                var n = parts[p].length[id]
                if n > WORD_LONG:
                    long_part.append(p)
                    long_id.append(id)
                else:
                    groups += 1
                    symbols += n
        self.whole = groups
        self.before = List[Int]()
        self.after = List[Int]()
        var part_from = List[Int]()
        var part_start = List[Int]()
        var part_word = List[Int]()
        for w in range(len(long_part)):  # small-loop(a few numbers for each WORD_PART bytes of the long words)
            var n = parts[long_part[w]].length[long_id[w]]
            var rows = (n + WORD_PART - 1) // WORD_PART
            for r in range(rows):
                part_from.append(parts[long_part[w]].offset[long_id[w]] + r * WORD_PART)
                part_start.append(symbols)
                part_word.append(w)
                self.before.append(groups - 1 if r > 0 else -1)
                self.after.append(groups + 1 if r + 1 < rows else -1)
                groups += 1
                symbols += min(WORD_PART, n - r * WORD_PART)
        self.start = List[Int](length=groups + 1, fill=symbols)
        self.length = List[Int](length=groups, fill=0)
        self.count = List[Int64](length=groups, fill=Int64(0))
        self.seq = List[Int32](unsafe_uninit_length=symbols)
        for k in range(len(part_start)):
            self.start[self.whole + k] = part_start[k]
            self.length[self.whole + k] = (part_start[k + 1] if k + 1 < len(part_start) else symbols) - part_start[k]
            self.count[self.whole + k] = parts[long_part[part_word[k]]].count[long_id[part_word[k]]]
        var parts_at = Int(parts.unsafe_ptr())
        var gb = _ints(group_base)
        var sb = _ints(symbol_base)
        var start = _ints(self.start)
        var length = _ints(self.length)
        var count = _i64s(self.count)
        var seq = _i32s(self.seq)

        def _fill(p: Int) {imm text, imm parts_at, imm gb, imm sb, imm start, imm length, imm count, imm seq}:
            var part = GroupsH(unsafe_from_address=parts_at).unsafe_offset(p)
            var g = gb[unsafe_offset=p]
            var at = sb[unsafe_offset=p]
            for id in range(part[].n()):
                var n = part[].length[id]
                if n > WORD_LONG:
                    continue
                var from_byte = part[].offset[id]
                start[unsafe_offset=g] = at
                length[unsafe_offset=g] = n
                count[unsafe_offset=g] = part[].count[id]
                for i in range(n):
                    seq[unsafe_offset=at + i] = Int32(text[unsafe_offset=from_byte + i])
                at += n
                g += 1

        host_parallelize(_fill, n_parts, 2 * symbols + 8 * groups)  # a symbol copied; a word's three numbers
        var long_rows = len(part_from)
        if long_rows > 0:
            var units = host_predict_task_count_work(long_rows, long_rows * WORD_PART)
            var chunk = host_predict_chunk(long_rows, units)
            var whole = self.whole
            var source = _ints(part_from)

            def _fill_parts(unit: Int) {imm text, imm chunk, imm long_rows, imm whole, imm source, imm start, imm length, imm seq}:
                for k in range(unit * chunk, min((unit + 1) * chunk, long_rows)):
                    var at = start[unsafe_offset=whole + k]
                    for i in range(length[unsafe_offset=whole + k]):
                        seq[unsafe_offset=at + i] = Int32(text[unsafe_offset=source[unsafe_offset=k] + i])

            host_parallelize(_fill_parts, units)
        _ = len(part_from)
        _ = len(parts)
        _ = len(group_base)
        _ = len(symbol_base)

    def rows(self) -> Int:
        return len(self.length)

    def symbols(self) -> Int:
        return len(self.seq)


def _count_byte_pairs(corpus: Corpus, mut table: PairTable, tasks: Int):
    """The first count: every adjacent pair of every row, times the row's count, and the rows that hold it (a pair of two
    rows of one word is the second's). Every id is still a byte, so each worker counts in a table of BYTE_PAIRS places
    of its own, and the tables are summed by ranges of pairs."""
    var rows = corpus.rows()
    var symbols = corpus.symbols()
    if rows == 0:
        return
    var units = _units(tasks, rows, 8 * symbols)
    var first = List[Int](capacity=units + 1)
    var sums = List[List[Int64]](capacity=units)
    var holders = List[List[Int]](capacity=units)
    for u in range(units):
        first.append(min(_lower_bound(corpus.start, u * (symbols // units)), rows))
        sums.append(List[Int64]())
        holders.append(List[Int]())
    first.append(rows)
    var begin = _ints(first)
    var start = _ints(corpus.start)
    var length = _ints(corpus.length)
    var count = _i64s(corpus.count)
    var seq = _i32s(corpus.seq)
    var whole = corpus.whole
    var before = _ints(corpus.before)
    var sums_at = Int(sums.unsafe_ptr())
    var holders_at = Int(holders.unsafe_ptr())

    def _count(
        unit: Int
    ) {imm begin, imm start, imm length, imm count, imm seq, imm whole, imm before, imm sums_at, imm holders_at}:
        var sum = List[Int64](length=BYTE_PAIRS, fill=Int64(0))
        var held = List[Int](length=BYTE_PAIRS, fill=0)
        var last = List[Int](length=BYTE_PAIRS, fill=-1)
        for g in range(begin[unsafe_offset=unit], begin[unsafe_offset=unit + 1]):
            var at = start[unsafe_offset=g]
            var lo = at - 1 if g >= whole and before[unsafe_offset=g - whole] >= 0 else at  # the parts of a word are back to back
            for i in range(lo, at + length[unsafe_offset=g] - 1):
                var pair = Int(seq[unsafe_offset=i]) * BYTE_TOKENS + Int(seq[unsafe_offset=i + 1])
                sum[pair] += count[unsafe_offset=g]
                if last[pair] != g:
                    last[pair] = g
                    held[pair] += 1
        var sum_to = SumsH(unsafe_from_address=sums_at).unsafe_offset(unit)
        sum_to[] = sum^
        var held_to = ListsH(unsafe_from_address=holders_at).unsafe_offset(unit)
        held_to[] = held^

    host_parallelize(_count, units)

    var totals = List[Int64](length=BYTE_PAIRS, fill=Int64(0))
    var helds = List[Int](length=BYTE_PAIRS, fill=0)
    var total_at = _i64s(totals)
    var held_at = _ints(helds)
    var adders = _units(tasks, BYTE_PAIRS, 2 * units * BYTE_PAIRS)
    var chunk = host_predict_chunk(BYTE_PAIRS, adders)

    def _sum(unit: Int) {imm chunk, imm units, imm total_at, imm held_at, imm sums_at, imm holders_at}:
        for u in range(units):
            var sum = SumsH(unsafe_from_address=sums_at).unsafe_offset(u)
            var held = ListsH(unsafe_from_address=holders_at).unsafe_offset(u)
            for pair in range(unit * chunk, min((unit + 1) * chunk, BYTE_PAIRS)):
                total_at[unsafe_offset=pair] += sum[][pair]
                held_at[unsafe_offset=pair] += held[][pair]

    if adders == 1:
        _sum(0)
    else:
        host_parallelize(_sum, adders)

    # Each worker's place in each pair's list of holders: worker order, then row order.
    for pair in range(BYTE_PAIRS):
        var held = helds[pair]
        if held == 0:
            continue
        var id = table.find_or_add(pair_key(Int32(pair // BYTE_TOKENS), Int32(pair % BYTE_TOKENS)))
        table.vals[id] = totals[pair]
        table.held[id] = held
        table.where[id] = List[Int32](unsafe_uninit_length=held)
        var at = Int(table.where[id].unsafe_ptr())
        for u in range(units):
            var mine = holders[u][pair]
            holders[u][pair] = at
            at += 4 * mine

    def _list(unit: Int) {imm begin, imm start, imm length, imm seq, imm whole, imm before, imm holders_at}:
        var places = ListsH(unsafe_from_address=holders_at).unsafe_offset(unit)
        var last = List[Int](length=BYTE_PAIRS, fill=-1)
        for g in range(begin[unsafe_offset=unit], begin[unsafe_offset=unit + 1]):
            var at = start[unsafe_offset=g]
            var lo = at - 1 if g >= whole and before[unsafe_offset=g - whole] >= 0 else at
            for i in range(lo, at + length[unsafe_offset=g] - 1):
                var pair = Int(seq[unsafe_offset=i]) * BYTE_TOKENS + Int(seq[unsafe_offset=i + 1])
                if last[pair] != g:
                    last[pair] = g
                    var to = places[][pair]
                    I32H(unsafe_from_address=to)[unsafe_offset=0] = Int32(g)
                    places[][pair] = to + 4

    host_parallelize(_list, units)
    _ = len(first)
    _ = len(sums)
    _ = len(holders)
    _ = len(totals)
    _ = len(helds)
    _ = len(corpus.before)


struct PartMerge(Movable):
    """The parts of long words one merge has to look at, and what each must know of its neighbours before any of them is
    rewritten (bpe_rule.mojo, ONE WORD IN MANY PARTS). Kept from merge to merge for its storage."""

    var rows: List[Int]
    """In the order of the words' ids."""
    var links: List[Int]
    var state: List[Int]
    var before: List[Int32]
    var after: List[Int32]
    var seen: List[Int]
    """Per part of the corpus, the last merge that took it into `rows`."""

    def __init__(out self, parts: Int):
        self.rows = List[Int]()
        self.links = List[Int]()
        self.state = List[Int]()
        self.before = List[Int32]()
        self.after = List[Int32]()
        self.seen = List[Int](length=parts, fill=-1)

    @always_inline
    def _take(mut self, corpus: Corpus, row: Int, merge_no: Int):
        if row >= 0 and self.seen[row - corpus.whole] != merge_no:
            self.seen[row - corpus.whole] = merge_no
            self.rows.append(row)

    def gather(mut self, corpus: Corpus, holders: List[Int32], first: Int, merge_no: Int):
        """The parts among `holders[first:]` and the nearest ones that hold ids on both sides: a merge across the edge
        of two parts is the second one's pair and ends the first one's last id, and one that ends a part changes the
        pair of the part after it. Any other part keeps its ids and its pairs."""
        self.rows.clear()
        for h in range(first, len(holders)):
            var row = Int(holders[h])
            if corpus.length[row] == 0:
                continue
            self._take(corpus, corpus.before[row - corpus.whole], merge_no)
            self._take(corpus, row, merge_no)
            self._take(corpus, corpus.after[row - corpus.whole], merge_no)
        # In row order: a sort, or one pass over the marks when there are many (a sort costs about 16 steps a row).
        if 16 * len(self.rows) < len(self.seen):
            sort(self.rows)
        else:
            self.rows.clear()
            for k in range(len(self.seen)):
                if self.seen[k] == merge_no:
                    self.rows.append(corpus.whole + k)

    def join(mut self, corpus: Corpus):
        """The state before each part from the parts' maps (`links`), and the ids on its two sides. A part whose
        neighbour is not in `rows` starts from LINK_NONE: neither that neighbour nor the edge holds a merge."""
        self.state.clear()
        self.before.clear()
        self.after.clear()
        var state = LINK_NONE
        for k in range(len(self.rows)):
            var row = self.rows[k]
            var b = corpus.before[row - corpus.whole]
            var a = corpus.after[row - corpus.whole]
            if b < 0 or k == 0 or self.rows[k - 1] != b:
                state = LINK_NONE
            self.state.append(state)
            self.before.append(corpus.seq[corpus.start[b] + corpus.length[b] - 1] if b >= 0 else Int32(-1))
            self.after.append(corpus.seq[corpus.start[a]] if a >= 0 else Int32(-1))
            state = links_apply(self.links[k], state)

    def unlink(self, mut corpus: Corpus):
        """The parts this merge left without ids taken out of their words' chains."""
        for k in range(len(self.rows)):
            var row = self.rows[k]
            if corpus.length[row] != 0:
                continue
            var b = corpus.before[row - corpus.whole]
            var a = corpus.after[row - corpus.whole]
            if b >= 0:
                corpus.after[b - corpus.whole] = a
            if a >= 0:
                corpus.before[a - corpus.whole] = b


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
    # A pair's count only falls once it is made, so one that training would stop at never enters the heap, and an empty
    # heap is where training stops.
    var least = Int64(min_frequency)
    for id in range(table.n()):
        if not training_stops(table.vals[id], least):
            heap.push(table.vals[id], table.keys[id], id)

    var start = _ints(corpus.start)
    var length = _ints(corpus.length)
    var count = _i64s(corpus.count)
    var seq = _i32s(corpus.seq)
    var visit_work = VISIT_WORK + 4 * (corpus.symbols() // corpus.rows())
    var changes = List[MergeChanges]()
    var in_parts = corpus.whole < corpus.rows()
    var part = PartMerge(corpus.rows() - corpus.whole)
    for merge_no in range(limit):
        # THE SELECTION (bpe_rule.mojo).
        heap.settle(table.vals, least)
        if heap.n() == 0:
            break
        var best_id = heap.id[0]
        var best_key = heap.key[0]
        var best_count = heap.count[0]
        heap.pop()

        # A tie is another pair holding the same count.
        heap.settle(table.vals, least)
        if heap.n() > 0 and heap.count[0] == best_count:
            n_ties += 1

        var left = pair_left(best_key)
        var right = pair_right(best_key)
        var new = Int32(BYTE_TOKENS + merge_no)
        merges.append(left)
        merges.append(right)

        # Only the rows that hold the pair, each named once, so no two workers meet in a row.
        var holders = List[Int32]()
        swap(holders, table.where[best_id])
        var n_holders = len(holders)
        if in_parts:  # the whole pre-tokens first; the parts behind them take the second pass below
            n_holders = 0
            for h in range(len(holders)):
                var row = holders[h]
                if Int(row) < corpus.whole:
                    holders[h] = holders[n_holders]
                    holders[n_holders] = row
                    n_holders += 1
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
            var mine = ChangesH(unsafe_from_address=changes_at).unsafe_offset(unit)
            for h in range(unit * chunk, min((unit + 1) * chunk, n_holders)):
                var g = Int(holder[unsafe_offset=h])
                length[unsafe_offset=g] = mine[].rewrite(seq.unsafe_offset(start[unsafe_offset=g]), length[unsafe_offset=g], holder[unsafe_offset=h], count[unsafe_offset=g], left, right, new)

        if units == 1:
            _rewrite(0)
        else:
            host_parallelize(_rewrite, units)

        if in_parts and n_holders < len(holders):
            part.gather(corpus, holders, n_holders, merge_no)
            var n_rows = len(part.rows)
            var part_units = _units(tasks, n_rows, n_rows * visit_work)
            while len(changes) < part_units:
                changes.append(MergeChanges(BYTE_TOKENS + limit))
            var part_changes_at = Int(changes.unsafe_ptr())
            part.links.resize(n_rows, 0)
            var part_chunk = host_predict_chunk(n_rows, part_units)
            var row_at = _ints(part.rows)
            var links = _ints(part.links)

            def _links(
                unit: Int
            ) {imm n_rows, imm part_chunk, imm row_at, imm links, imm start, imm length, imm seq, imm left, imm right}:
                for k in range(unit * part_chunk, min((unit + 1) * part_chunk, n_rows)):
                    var row = row_at[unsafe_offset=k]
                    links[unsafe_offset=k] = part_links(seq.unsafe_offset(start[unsafe_offset=row]), length[unsafe_offset=row], left, right)

            # With two different sides the map is read from the last two ids: no work to share out.
            if part_units == 1 or left != right:
                for u in range(part_units):
                    _links(u)
            else:
                host_parallelize(_links, part_units)
            part.join(corpus)
            var state = _ints(part.state)
            var before = _i32s(part.before)
            var after = _i32s(part.after)

            def _rewrite_parts(
                unit: Int
            ) {
                imm part_changes_at, imm n_rows, imm part_chunk, imm row_at, imm start, imm length, imm count, imm seq,
                imm left, imm right, imm new, imm state, imm before, imm after
            }:
                var mine = ChangesH(unsafe_from_address=part_changes_at).unsafe_offset(unit)
                for k in range(unit * part_chunk, min((unit + 1) * part_chunk, n_rows)):
                    var row = row_at[unsafe_offset=k]
                    length[unsafe_offset=row] = mine[].rewrite_part(
                        seq.unsafe_offset(start[unsafe_offset=row]), length[unsafe_offset=row], Int32(row), count[unsafe_offset=row], left, right, new, before[unsafe_offset=k], state[unsafe_offset=k],
                        after[unsafe_offset=k],
                    )

            if part_units == 1:
                _rewrite_parts(0)
            else:
                host_parallelize(_rewrite_parts, part_units)
            part.unlink(corpus)
            units = max(units, part_units)
        _ = len(holders)

        # The sum of the workers' changes. A made pair belongs to this merge alone, so its list of holders is the
        # workers' notes back to back.
        var known = table.n()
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
                if kind < MADE_LEFT:
                    table.vals[id] -= mine.moved[place]
                    if table.held[id] != 0 and training_stops(table.vals[id], least):
                        table.held[id] = 0
                        table.where[id] = List[Int32]()  # never merged any more
                else:
                    table.vals[id] += mine.moved[place]
                    mine.moved[place] = Int64(4 * table.held[id])
                    table.held[id] += Int(mine.noted[place - MADE_LEFT * mine.ids])
        for id in range(known, table.n()):  # the pairs this merge made, with their final counts
            if training_stops(table.vals[id], least):
                table.held[id] = 0
            else:
                table.where[id] = List[Int32](unsafe_uninit_length=table.held[id])
                heap.push(table.vals[id], table.keys[id], id)
        var notes = 0
        for u in range(units):
            ref mine = changes[u]
            notes += len(mine.note_place)
            for t in range(len(mine.touched)):
                var place = mine.touched[t]
                if place >= MADE_LEFT * mine.ids:
                    var id = mine.entry[t]
                    if table.held[id] == 0:
                        mine.moved[place] = Int64(0)
                    else:
                        mine.moved[place] += Int64(Int(table.where[id].unsafe_ptr()))

        var noted_at = Int(changes.unsafe_ptr())  # the list may have grown since `_rewrite`

        def _note(unit: Int) {imm noted_at}:
            var mine = ChangesH(unsafe_from_address=noted_at).unsafe_offset(unit)
            mine[].scatter()
            mine[].clear()

        if _units(tasks, units, NOTE_WORK * notes) == 1:
            for u in range(units):
                _note(u)
        else:
            host_parallelize(_note, units)

        # `where` must have named EVERY holder: the pair is gone.
        if table.vals[best_id] != 0:
            raise Error(
                "train_bpe: the merged pair is still counted "
                + String(table.vals[best_id])
                + " times after its merge"
            )
    _ = corpus.rows()
    _ = len(changes)
    _ = len(part.rows)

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
        var a = Int(pairs[unsafe_offset=2 * k])
        var b = Int(pairs[unsafe_offset=2 * k + 1])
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
