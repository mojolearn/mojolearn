# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE BUILDERS OF MASKED ARRAYS (lane w1241, 2026-12-31): how a call of scipy.stats.mstats reads its values and masks, and
the three ways x_prep/stats_masked.mojo has of leaving the masked values out. x_prep/stats_masked_entry.mojo calls them.

ONE ARRAY, ONE MASK. A masked array crosses the C interface as two arrays, its values and its mask (1, or True, where a value does
not count); every language names them `<array>` and `<array>_mask`. The mask is cast to float32 words with the values and lies beside
them in the program's arena, on the device on a GPU column.

A FILLED ARRAY STAYS WHERE IT IS MADE. `MaskedCall` is the program that fills: on a GPU column each array it makes stays in a slot of
the resident store (core/device_lent.mojo `LentAnswers.room`, `LentSlots`) and the next function reads it there, by its hand-off word in the
place of a host address (x_prep/fn_prog_run.mojo); on the CPU column it is the program's own host words. No value of an array crosses to
the host between the two.

CARE: everything here runs once per call. State: none. Unsafe memory operations: one address of the caller's own run, by the name the
entries have for it (`FnProgRun.address`)."""
from core.d64_words import D64, D64_NAN, D64_ZERO, dw
from core.device_lent import device_view, is_lent_word, lent_address
from core.device_write import on_device
from core.env_switches import xprep_r3
from core.fn_entry_kit import FN_F32, FnArray, FnIntPtr, FnResult, fn_array
from core.fold_x_word import fold_x_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_prep.stats_lent import StatsLent
from x_prep.axis_plan import _Plan, _count
from x_prep.fn_prog_lent import FnProgLent
from x_prep.fn_prog_run import FnProgRun, fn_prog_run_kept, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.sc_prep import SP_ORDER_GATHER
from x_prep.stats_masked import (
    MA_COUNT, MA_FILL, MA_FILL_WIDE, MA_HELD, MA_KEY, MA_MEAN, MA_SPREAD, MA_TALLY, MA_UNKEY, MA_WEIGHT, MA_WORDS, MA_NONE,
)
from x_prep.stats_measures_entry import _i64_tree, _laid, _read_d, _words
from x_prep.stats_nulls import SN_MASKED, SN_QUANTILE, SNQ_LINEAR
from x_prep.stats_nulls_run import line_sums, merged_with_places
from x_prep.stats_ranks import SR_NARROW
from x_prep.stats_shares_entry import _lines64
from x_prep.stats_summary_entry import _blocks_of, _unlaid_lines

#: where the request has the mask of the first and the second array, its rank and extents, and the two arrays' and their masks' dtype
#: words (x_prep/stats_masked_entry.mojo THE REQUEST)
comptime MA_A_MASK = 4
comptime MA_Q_MASK_RANK = 35
comptime MA_Q_DTYPE = 53


@fieldwise_init
struct Masked(Copyable, Movable):
    """An array of a call in its program: where its values lie (`wide`: binary64, two words each), where its mask does (-1: none), how
    many there are, and its extents."""
    var x: Int
    var mask: Int
    var count: Int
    var dims: List[Int]
    var wide: Bool


def masks_agree(values: Int, mask: Int) raises:
    """numpy's refusal of a mask of another size."""
    if values != mask:
        raise Error("ValueError: Mask and data not compatible: data size is " + String(values) + ", mask size is " + String(mask) + ".")


struct MaskedCall(Movable):
    """One call's program over its masked arrays, and the filled arrays it leaves for the next function (module note)."""
    var prog: EncProgram
    var owners: List[Int]
    var lent: FnProgLent
    #: by filled array: its place in the arena, its 4-byte words
    var made: List[Int]
    #: by filled array: the address word the next function is given
    var words: List[Int]
    #: the run whose arena the host words lie in, once `run` has made it
    var ran: List[FnProgRun]
    #: by filled array: the host word pair of `tally`
    var tallies: List[Int]

    def __init__(out self):
        self.prog = EncProgram(xprep_r3("work"))
        self.owners = List[Int]()
        self.lent = FnProgLent()
        self.made = List[Int]()
        self.words = List[Int]()
        self.ran = List[FnProgRun]()
        self.tallies = List[Int]()

    def own(mut self, address: Int, words: Int, dtype_word: Int) raises -> Int:
        """`words` 4-byte words at `address` as an input of the program: the caller's host words, or an array lent on the device (its
        address, which the dtype word says, or its hand-off word)."""
        var owner = len(self.owners)
        self.owners.append(address)
        if words > 0 and on_device(dtype_word):
            self.lent.source(owner, address, words)
            self.lent.numbers = True
        else:
            self.noted(address)
        return enc_input(self.prog, words, owner)

    def noted(mut self, address: Int):
        """An array of the call stands at `address`: one lent on the device keeps every answer there, a single number too."""
        if is_lent_word(address):
            self.lent.answers.there = True
            self.lent.numbers = True

    @always_inline
    def lends(self) -> Bool:
        """Whether an array of the call lies on the device."""
        return self.lent.answers.there

    def stays(mut self, at: Int, words: Int) -> Int:
        """Before `run`, of a call that was lent an array: the arena words at `at` stay on the device as a filled array does; which of
        `words` they are."""
        self.made.append(at)
        self.made.append(words)
        return len(self.made) // 2 - 1

    def array(mut self, a: FnIntPtr, q: FnIntPtr, which: Int, wide: Bool) raises -> Masked:
        """The request's first (`which` 0) or second array (1) and its mask."""
        var x = fn_array(a, q, which, 9 * which, -1)
        var m = fn_array(a, q, MA_A_MASK + which, MA_Q_MASK_RANK + 9 * which, -1)
        return self.pair(x, m, q[unsafe_offset=MA_Q_DTYPE + 2 * which], q[unsafe_offset=MA_Q_DTYPE + 2 * which + 1], wide)

    def pair(mut self, x: FnArray, m: FnArray, x_dtype: Int, m_dtype: Int, wide: Bool) raises -> Masked:
        """An array and its mask (not given: none)."""
        var count = x.count()
        var at = self.own(x.address, count * (2 if wide else 1), x_dtype)
        var mask = -1
        if m.given():
            masks_agree(count, m.count())
            if count > 0:
                mask = self.own(m.address, count, m_dtype)
        return Masked(at, mask, count, x.dims.copy(), wide)

    def narrowed(mut self, x: Masked) -> Int:
        """The array's values as float32 words, for a function that reads those."""
        if not x.wide:
            return x.x
        var o = self.prog.work(x.count)
        prep_program_stage(self.prog.program, SR_NARROW, x.count, x.x, o)
        return o

    def filled(mut self, x: Masked, beside: Int, wide: Bool) -> Int:
        """The array with NaN where it is masked, or where `beside` (the mask of the array it is paired with, value by value, or -1) is,
        left for the next function: which of `words` it is. Its values are binary64 (`wide`) or float32."""
        var values = x.x if x.wide == wide else self.narrowed(x)
        var words = x.count * (2 if wide else 1)
        var o = self.prog.alloc(words)
        if x.count > 0:
            prep_program_stage(self.prog.program, SN_MASKED + (MA_FILL_WIDE if wide else MA_FILL), x.count, values, x.mask, beside, o)
        self.made.append(o)
        self.made.append(words)
        self.tallies.append(self.tally(x, beside))
        return len(self.tallies) - 1

    def tally(mut self, x: Masked, beside: Int) -> Int:
        """Four host words: how many of the array's values count, and how many of those are NaN, two 64-bit integers."""
        var nb = max(_blocks_of(x.count), 1)
        var rec = self.prog.work(4 * nb)
        prep_program_stage(self.prog.program, SN_MASKED + MA_TALLY, nb, x.x, x.mask, beside, x.count, 1 if x.wide else 0, rec)
        var total = _i64_tree(self.prog, rec, nb, 1, 2)
        var o = self.prog.alloc(4)
        prep_program_stage(self.prog.program, SN_MASKED + MA_WORDS, 4, total, o)
        return o

    def none_left(mut self, x: Masked, pl: _Plan, ddof: Float64) -> Int:
        """A float32 host word a planned line: 1, SciPy's masked answer, where no value of the line counts, or no more than `ddof`."""
        var mask = -1 if x.mask == -1 else _laid(self.prog, x.mask, x.dims, pl, True)
        var weights = self.prog.work(2 * pl.d * pl.n)
        prep_program_stage(self.prog.program, SN_MASKED + MA_WEIGHT, pl.d * pl.n, mask, weights)
        var count = line_sums(self.prog, weights, -1, -1, -1, pl.n, pl.d, False, -1)
        var free: List[D64] = [dw(ddof)]
        var o = self.prog.alloc(pl.d)
        prep_program_stage(self.prog.program, SN_MASKED + MA_NONE, pl.d, count, _words(self.prog, free), o)
        return o

    def run(mut self) raises:
        """The one run; `words` holds the filled arrays' addresses from here on."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            for k in range(len(self.made) // 2):  # small-loop(the call's arrays)
                if self.made[2 * k + 1] == 0:
                    continue
                var room = self.lent.answers.room(self.made[2 * k + 1])
                self.lent.kept.append(self.made[2 * k])
                self.lent.kept.append(self.made[2 * k + 1])
                self.lent.kept.append(self.lent.slots.slot(room, self.made[2 * k + 1]))
        self.ran.append(fn_prog_run_kept(fn_select_plan().route, self.prog, self.owners, self.lent.sources, self.lent.kept))
        var base = self.ran[0].address()
        var stays = 0
        for k in range(len(self.made) // 2):  # small-loop(the call's arrays)
            var word = base + 4 * self.made[2 * k]
            if stays < len(self.lent.kept) // 3 and self.lent.kept[3 * stays] == self.made[2 * k] and self.made[2 * k + 1] > 0:
                word = fold_x_word(self.lent.kept[3 * stays + 2])
                stays += 1
            self.words.append(word)

    def number(self, at: Int) -> Int:
        """The 64-bit integer at host word `at` of the run."""
        return Int(_read_d(self.ran[0].address(), at))

    def counted(self, k: Int) -> Int:
        """How many values of filled array k count."""
        return self.number(self.tallies[k])

    def missing(self, k: Int) -> Int:
        """How many of those are NaN."""
        return self.number(self.tallies[k] + 2)

    def keep(self):
        """Named after the last function that reads a filled array: the slots, the rooms and the arena live until then."""
        self.lent.slots.keep()
        _ = len(self.ran)
        _ = len(self.owners)


def nan_there(address: Int, count: Int) raises:
    """`count` binary64 answers at device `address` made NaN, the one quiet NaN word."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if count > 0:
            var ctx = sequence_ctx()
            var words = device_view[DType.uint64](ctx, address, count)
            words.enqueue_fill(D64_NAN)
            ctx.synchronize()
            _ = words^  # a view: the answer's owner keeps the words


def masks_there(mut lent: StatsLent, mut fields: FnResult, which: Int, shape: List[Int], word: Int, each: Float32, d: Int) raises:
    """Field `which` of `shape`, float32 on the device: the d words that hand-off word `word` names, once for every d of its values, or
    (`word` 0) `each` in every place. `StatsLent.close` ends the call."""
    var to = lent.there.answers.alloc(fields, which, shape)
    var count = _count(shape)
    if count == 0:
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var target = device_view[DType.float32](ctx, to, count)
        if word == 0:
            target.enqueue_fill(each)
        else:
            var source = device_view[DType.float32](ctx, lent_address(word, d), d)
            for k in range(count // d):  # small-loop(the orders of a moment: one but for a list of them)
                ctx.enqueue_copy(dst_buf=target.create_sub_buffer[DType.float32](k * d, d), src_buf=source)
            _ = source^  # a view: the caller keeps the words past `close`
        _ = target^
        lent.placed.append(to)
        lent.placed.append(count)
        lent.placed.append(FN_F32)


# ---------------------------------------------------------------- lines, sorted and weighted


@fieldwise_init
struct Lines(Copyable, Movable):
    """The d lines of n values a masked array is reduced along: their values (binary64) and their masks (-1: none)."""
    var x: Int
    var mask: Int
    var n: Int
    var d: Int


def lines_of(mut prog: EncProgram, x: Masked, pl: _Plan) -> Lines:
    var values = _lines64(prog, x.x, x.dims, pl)
    var mask = -1 if x.mask == -1 else _laid(prog, x.mask, x.dims, pl, True)
    return Lines(values, mask, pl.n, pl.d)


@fieldwise_init
struct Sorted(Copyable, Movable):
    """Lines in ascending order, the values that count first (x_prep/stats_masked.mojo SORTED): their keys, each one's place before the
    sort, the values, SN_VALID's two words a line, and how many count (an int word a line)."""
    var keys: Int
    var places: Int
    var values: Int
    var valid: Int
    var kept: Int
    var n: Int
    var d: Int


def sorted_keys(mut prog: EncProgram, keys: Int, n: Int, d: Int) -> Sorted:
    """The lines of keys at `keys`, sorted."""
    var places = 0
    var spare = 0
    var ordered = merged_with_places(prog, keys, n, d, places, spare)
    var valid = prog.work(2 * d)
    var kept = prog.work(d)
    prep_program_stage(prog.program, SN_MASKED + MA_COUNT, d, ordered, n, valid, kept)
    prep_program_stage(prog.program, SN_MASKED + MA_UNKEY, d * n, ordered, spare)
    return Sorted(ordered, places, spare, valid, kept, n, d)


def sorted_of(mut prog: EncProgram, x: Lines) -> Sorted:
    var keys = prog.work(2 * x.n * x.d)
    prep_program_stage(prog.program, SN_MASKED + MA_KEY, x.n * x.d, x.x, x.mask, keys)
    return sorted_keys(prog, keys, x.n, x.d)


def medians_of(mut prog: EncProgram, s: Sorted, halves: Int, dst: Int):
    """The median of every line (`halves`: 1/2 once a line), as x_prep/stats_nulls.mojo SN_QUANTILE's."""
    prep_program_stage(prog.program, SN_QUANTILE, s.d, s.values, s.n, s.valid, halves, 1, SNQ_LINEAR, -1, dst)


@fieldwise_init
struct Moments(Copyable, Movable):
    """What the values of each line that count add up to: how many there are, their mean, and the squares about it (0 where that was
    not asked), a binary64 word a line."""
    var count: Int
    var mean: Int
    var squares: Int


def moments_of(mut prog: EncProgram, x: Lines, spread: Bool) -> Moments:
    """The sums of x_prep/stats_nulls.mojo SN_SUM over the lines, a masked value held at 0 (and at its line's mean for the squares)."""
    var total = x.n * x.d
    var weights = prog.work(2 * total)
    prep_program_stage(prog.program, SN_MASKED + MA_WEIGHT, total, x.mask, weights)
    var count = line_sums(prog, weights, -1, -1, -1, x.n, x.d, False, -1)
    var held = prog.work(2 * total)
    prep_program_stage(prog.program, SN_MASKED + MA_HELD, total, x.x, x.mask, x.n, -1, held)
    var sums = line_sums(prog, held, -1, -1, -1, x.n, x.d, False, -1)
    var none: List[D64] = [D64_ZERO, D64_ZERO]
    var par = _words(prog, none)
    var mean = prog.work(2 * x.d)
    prep_program_stage(prog.program, SN_MASKED + MA_SPREAD, x.d, sums, count, par, MA_MEAN, mean, x.n)
    if not spread:
        return Moments(count, mean, 0)
    prep_program_stage(prog.program, SN_MASKED + MA_HELD, total, x.x, x.mask, x.n, mean, held)
    return Moments(count, mean, line_sums(prog, held, held, mean, mean, x.n, x.d, False, -1))


def unlaid(mut prog: EncProgram, lines: Int, pl: _Plan, words: Int, dst: Int):
    """The planned lines at `lines` back in the array's own order at `dst`, `words` (1 or 2) 32-bit words a value."""
    var total = pl.d * pl.n
    var wide = _unlaid_lines(pl)
    if words == 2:
        prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * total, lines, prog.put_ints(wide), dst)
        return
    var rank = wide[0] - 1
    var desc: List[Int] = [rank]
    for k in range(rank):  # small-loop(the axes)
        desc.append(wide[1 + k])
    for k in range(rank):  # small-loop(the axes)
        desc.append(wide[2 + rank + k] // 2)
    prep_program_stage(prog.program, SP_ORDER_GATHER, total, lines, prog.put_ints(desc), dst)


def spread_over(mut prog: EncProgram, line_words: Int, pl: _Plan, dst: Int):
    """One binary64 word a line, `line_words`, repeated over the array's own places at `dst`."""
    var rank = len(pl.tgt)
    var desc: List[Int] = [rank + 1]
    for k in range(rank):  # small-loop(the axes)
        desc.append(pl.tgt[k])
    desc.append(2)
    var strides = List[Int](length=rank, fill=0)
    var acc = 2
    for kk in range(rank):  # small-loop(the axes)
        var k = rank - 1 - kk
        if not pl.red[k]:
            strides[k] = acc
            acc *= pl.tgt[k]
    for k in range(rank):  # small-loop(the axes)
        desc.append(strides[k])
    desc.append(1)
    prep_program_stage(prog.program, SP_ORDER_GATHER, 2 * _count(pl.tgt), line_words, prog.put_ints(desc), dst)
