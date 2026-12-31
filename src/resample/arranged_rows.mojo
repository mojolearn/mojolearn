# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ROWS A STATISTIC OF THE CALLER'S OWN IS EVALUATED AT (lane w1287, 2026-12-31): a resample of scipy.stats.bootstrap, a sample of its
jackknife, a rearrangement of scipy.stats.permutation_test, each written out as one row, the samples one behind another, for a saved
program that takes them as its inputs (resample/program_statistic.mojo). Element u of the rows is a pure function of its place
(`arranged_word`), one body of the host column and of the device kernel, so the split over threads and the batches move no bit.

The named statistics never write a rearrangement out: each kernel reads the pool in place (resample/resample_statistics.mojo). A program
takes its inputs as arrays, so here they are. THE DRAWS ARE THE NAMED STATISTICS' OWN where those have one: the bootstrap's positions
(`draw_row_index`), a pair's coin (`draw_pair_flip`), the order of a pool (`pair_partner`), and the enumerations of the exact tests
(`exact_minor_positions`, `_order_at`, `exact_flip`), so the bootstrap of a program that forms a mean draws what 'mean' draws.

THE KINDS (AR_*)
  AR_DRAWN     place i of sample j is an observation of sample j drawn under the sample's key; samples resampled together have one key
  AR_LEFT_OUT  row r is the data without observation r: of sample AR_WHICH, or (-1) of every sample
  AR_ORDERS    every sample in an order of its own (permutation_type='pairings')
  AR_SIGNS     one sample, each observation kept or negated ('samples' of one)
  AR_CHOICES   the samples' observations of each place in an order of its own ('samples' of several)
  AR_POOL      the pool of all the samples in one order ('independent')
  EXACT        row r is rearrangement r of SciPy's enumeration, else it is drawn as replicate r

THE WORDS (int64, `RowPlan.words`): AR_HEAD of the row, then AR_SAMPLE words a sample.
No state, no allocation, no launch."""
from std.memory import bitcast, stack_allocation

from core.d64_words import D64, dfrom_f32, dneg
from core.resample_index_map import draw_pair_flip, draw_row_index
from randstreams.stream import rs_permutation_half
from resample.resample_statistics import EXACT_MINOR_MAX, _order_at, exact_flip, exact_minor_positions, pair_partner

comptime AR_DRAWN = 0
comptime AR_LEFT_OUT = 1
comptime AR_ORDERS = 2
comptime AR_SIGNS = 3
comptime AR_CHOICES = 4
comptime AR_POOL = 5

# ---- the words of a row
comptime AR_SAMPLES = 0   # the samples
comptime AR_EACH = 1      # the elements of a row
comptime AR_FIRST = 2     # the replicate of the first row behind the lead
comptime AR_LEAD = 3      # 1: the rows begin with the data as they are
comptime AR_WHICH = 4     # AR_LEFT_OUT's sample
comptime AR_ORDERS_OF = 5 # AR_CHOICES: factorial(samples)
comptime AR_HEAD = 6
# ---- the words of a sample
comptime AR_ROW_AT = 0    # where its elements begin in a row
comptime AR_POOL_AT = 1   # and in the pool
comptime AR_SIZE = 2      # its observations
comptime AR_KEY = 3       # its stream's key
comptime AR_HALF = 4      # `rs_permutation_half` of what is put in order: the sample, or the pool
comptime AR_WAYS = 5      # EXACT: the arrangements of this sample (of AR_POOL: among it and the later ones)
comptime AR_REST = 6      # EXACT: those of all the samples after it, whose numbers run faster
comptime AR_SAMPLE = 7

#: the samples whose observations of one place an order rearranges: factorial(12) is the last below 2^31
comptime AR_MOST_CHOICES = 12

comptime AR_POOLP = MutPointer[Float32, MutAnyOrigin]
comptime AR_WORDP = MutPointer[Int64, MutAnyOrigin]


@always_inline
def _word(plan: AR_WORDP, at: Int) -> Int:
    return Int(plan[unsafe_offset=at])


@always_inline
def _key(plan: AR_WORDP, own: Int) -> UInt64:
    return bitcast[DType.uint64](plan[unsafe_offset=own + AR_KEY])


@always_inline
def _subset_place(k: Int, left: Int, need: Int, q: Int, member: Bool) -> Int:
    """The place, among `left` in a line, of the q-th of the `need` that subset `k` of SciPy's enumeration takes (`member`), or of the
    q-th it leaves. The subset is `exact_minor_positions`' own, which writes the smaller of the two sides."""
    var minor = stack_allocation[EXACT_MINOR_MAX, Scalar[DType.int32]]()
    var count = exact_minor_positions(minor, k, left, need)
    if member == (need <= left - need):
        return Int(minor[unsafe_offset=q])
    var at = q
    for t in range(count):  # small-loop(the smaller side's places, at most 17)
        if Int(minor[unsafe_offset=t]) <= at:
            at += 1
    return at


@always_inline
def _pool_place(plan: AR_WORDP, r: Int, j: Int, i: Int) -> Int:
    """The pool's observation at place i of sample j in partition r of `_all_partitions_concatenated`: the first sample's are a subset of
    the pool, the second's of what that leaves, and so on, the last sample's what is left. Walked back from the sample to the pool."""
    var samples = _word(plan, AR_SAMPLES)
    var pool = _word(plan, AR_EACH)
    var level = j if j < samples - 1 else samples - 2
    var at = i
    var member = j < samples - 1
    while level >= 0:  # small-loop(the samples: their partitions number at most n_resamples)
        var own = AR_HEAD + level * AR_SAMPLE
        var digit = (r // _word(plan, own + AR_REST)) % _word(plan, own + AR_WAYS)
        at = _subset_place(digit, pool - _word(plan, own + AR_ROW_AT), _word(plan, own + AR_SIZE), at, member)
        member = False
        level -= 1
    return at


@always_inline
def _order_place(k: Int, n: Int, i: Int) -> Int:
    """Place i of order `k` of `itertools.permutations(range(n))`, n at most AR_MOST_CHOICES."""
    var words = stack_allocation[AR_MOST_CHOICES, Scalar[DType.int32]]()
    var first = 1
    for v in range(2, n):  # small-loop(n is at most 12)
        first *= v
    _order_at(words, 0, k, n, first)
    return Int(words[unsafe_offset=i])


@always_inline
def arranged_word[KIND: Int, EXACT: Bool](pool: AR_POOLP, plan: AR_WORDP, u: Int) -> D64:
    """Element u of the rows, as a binary64 word (module note)."""
    var samples = _word(plan, AR_SAMPLES)
    var each = _word(plan, AR_EACH)
    var row = u // each
    var e = u - row * each
    var j = 0
    while j + 1 < samples and e >= _word(plan, AR_HEAD + (j + 1) * AR_SAMPLE + AR_ROW_AT):  # small-loop(the samples)
        j += 1
    var own = AR_HEAD + j * AR_SAMPLE
    var i = e - _word(plan, own + AR_ROW_AT)
    var base = _word(plan, own + AR_POOL_AT)
    var lead = _word(plan, AR_LEAD)
    if row < lead:
        return dfrom_f32(pool[unsafe_offset=base + i])
    var r = _word(plan, AR_FIRST) + row - lead
    var n = _word(plan, own + AR_SIZE)
    comptime if KIND == AR_DRAWN:
        return dfrom_f32(pool[unsafe_offset=base + Int(draw_row_index(_key(plan, own), r, i, Int32(n)))])
    elif KIND == AR_LEFT_OUT:
        var which = _word(plan, AR_WHICH)
        var after = (which < 0 or which == j) and i >= r
        return dfrom_f32(pool[unsafe_offset=base + (i + 1 if after else i)])
    elif KIND == AR_ORDERS:
        comptime if EXACT:
            var digit = (r // _word(plan, own + AR_REST)) % _word(plan, own + AR_WAYS)
            return dfrom_f32(pool[unsafe_offset=base + _order_place(digit, n, i)])
        else:
            return dfrom_f32(pool[unsafe_offset=base + pair_partner(_key(plan, own), r, n, _word(plan, own + AR_HALF), i)])
    elif KIND == AR_SIGNS:
        var v = dfrom_f32(pool[unsafe_offset=base + i])
        var turned: Bool
        comptime if EXACT:
            turned = exact_flip(r, n, i)
        else:
            turned = draw_pair_flip(_key(plan, own), r, i)
        return dneg(v) if turned else v
    elif KIND == AR_CHOICES:
        var orders = _word(plan, AR_ORDERS_OF)
        var k: Int
        comptime if EXACT:
            var rest = r
            for _ in range(n - 1 - i):  # small-loop(the places: orders ** n is at most n_resamples)
                rest //= orders
            k = rest % orders
        else:
            var key = _key(plan, AR_HEAD)  # (one coin a place, not one a sample)
            if samples == 2:
                k = 1 if draw_pair_flip(key, r, i) else 0
            else:
                k = Int(draw_row_index(key, r, i, Int32(orders)))
        var from_ = _order_place(k, samples, j)
        return dfrom_f32(pool[unsafe_offset=_word(plan, AR_HEAD + from_ * AR_SAMPLE + AR_POOL_AT) + i])
    else:
        comptime assert KIND == AR_POOL, "resample/arranged_rows.mojo: a kind"
        comptime if EXACT:
            return dfrom_f32(pool[unsafe_offset=_pool_place(plan, r, j, i)])
        else:
            return dfrom_f32(pool[unsafe_offset=pair_partner(_key(plan, AR_HEAD), r, each, _word(plan, AR_HEAD + AR_HALF), e)])


struct RowPlan(Copyable, Movable):
    """The words of the rows of one kind over samples of `sizes`, formed on the host once a call; AR_FIRST and AR_LEAD a batch."""
    var words: List[Int64]
    var lengths: List[Int]  # the samples' elements in a row
    var each: Int

    def __init__(out self, kind: Int, sizes: List[Int], keys: List[UInt64], which: Int = -1):
        """`keys`: a key a sample. `which`: AR_LEFT_OUT's sample, -1 every one."""
        self.lengths = List[Int]()
        self.each = 0
        self.words = List[Int64](length=AR_HEAD + AR_SAMPLE * len(sizes), fill=Int64(0))
        var pool = 0
        for j in range(len(sizes)):  # small-loop(the samples)
            pool += sizes[j]
        var pool_at = 0
        for j in range(len(sizes)):  # small-loop(the samples)
            var own = AR_HEAD + j * AR_SAMPLE
            self.words[own + AR_ROW_AT] = Int64(self.each)
            self.words[own + AR_POOL_AT] = Int64(pool_at)
            self.words[own + AR_SIZE] = Int64(sizes[j])
            self.words[own + AR_KEY] = bitcast[DType.int64](keys[j])
            self.words[own + AR_HALF] = Int64(rs_permutation_half(UInt64(pool if kind == AR_POOL else sizes[j])))
            self.words[own + AR_WAYS] = Int64(1)
            self.words[own + AR_REST] = Int64(1)
            self.lengths.append(sizes[j] - 1 if kind == AR_LEFT_OUT and (which < 0 or which == j) else sizes[j])
            self.each += self.lengths[j]
            pool_at += sizes[j]
        self.words[AR_SAMPLES] = Int64(len(sizes))
        self.words[AR_EACH] = Int64(self.each)
        self.words[AR_WHICH] = Int64(which)
        var orders = 1
        if kind == AR_CHOICES:
            for v in range(2, len(sizes) + 1):  # small-loop(at most 12 samples)
                orders *= v
        self.words[AR_ORDERS_OF] = Int64(orders)

    def enumerated(mut self, kind: Int, sizes: List[Int]):
        """The words of the exact test: how many arrangements each sample has, and all the samples after it (the last one's vary
        fastest, as `itertools.product` runs). Called only where all of them together number at most n_resamples."""
        if kind != AR_ORDERS and kind != AR_POOL:
            return
        var rest = 1
        var left = 0
        for back in range(len(sizes)):  # small-loop(the samples, from the last)
            var j = len(sizes) - 1 - back
            var own = AR_HEAD + j * AR_SAMPLE
            var ways = 1
            left += sizes[j]
            if kind == AR_ORDERS:
                for v in range(2, sizes[j] + 1):  # small-loop(at most 12 observations)
                    ways *= v
            else:
                var need = min(sizes[j], left - sizes[j])
                for v in range(need):  # small-loop(a binomial that is at most n_resamples: at most 33 steps)
                    ways = ways * (left - v) // (v + 1)
            self.words[own + AR_WAYS] = Int64(ways)
            self.words[own + AR_REST] = Int64(rest)
            rest *= ways

    def batch(mut self, first: Int, lead: Int):
        self.words[AR_FIRST] = Int64(first)
        self.words[AR_LEAD] = Int64(lead)
