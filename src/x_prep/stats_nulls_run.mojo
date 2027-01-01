# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STAGE BUILDERS OF THE RESAMPLED P-VALUES (lane w810, 2026-12-23), one for every statistics entry whose function takes
`method=PermutationMethod(...)` or `MonteCarloMethod(...)`: x_prep/stats_nulls_entry.mojo (spearmanrho, bws_test), and through them
pearsonr and chi2_contingency (x_prep/stats_measures_entry.mojo), ansari (x_prep/stats_pairs_entry.mojo), chatterjeexi
(x_prep/stats_ranks_entry.mojo) and anderson_ksamp (x_prep/stats_goodness_entry.mojo). The units are x_prep/stats_nulls.mojo's.

A LEAF: it appends stages to the caller's program and reads no data. Once per call; every loop is over batches of replicates (the
arrangements of a batch are held in memory at once) or merge levels. No state."""
from core.session_room import session_room
from core.msel_split_words import StResample
from core.resample_index_map import (
    RESAMPLE_KIND_MONTE_CARLO, RESAMPLE_KIND_PERM_PAIRINGS, RESAMPLE_KIND_PERMUTATION, key_hi, key_lo, resample_key,
)
from x_prep.arrangements import st_binom_upto
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_measures import SM_WIDEN
from x_prep.stats_nulls import (
    SN_AD, SN_ARRANGE, SN_CENTRE, SN_CHUNK, SN_COUNT, SN_FOLD, SN_MERGE, SN_NULL, SN_PVALUE, SN_ROW, SN_SUM, SN_UNIFORM, SNN_PEARSON, SNR_PEARSON,
)
from x_prep.stats_summary import SU_BLOCK
from x_prep.stats_ktests import SK_DIST, SK_DIST_PPF
from x_prep.stats_transforms import SY_KEY, SY_MERGE, SY_UNKEY

#: `sorted_lines64`'s "no destination given": never an arena or a scratch word
comptime NO_DST = -(1 << 62)
#: the int words of the arrangements, and the 64-bit words of drawn samples, one batch holds at most (fewer where the device has less
#: free: core/device_room.mojo; a replicate is arranged or drawn by its own number, whatever its batch)
comptime _BATCH_WORDS = 1 << 25
comptime _MOST = (1 << 31) - 1


def sorted_lines64(mut prog: EncProgram, x: Int, n: Int, d: Int, dst: Int = NO_DST, keys: Int = NO_DST) -> Int:
    """The d lines of n values sorted, NaN last (x_prep/stats_transforms.mojo THE SORT), at `dst` or in new words. (Moved here from
    x_prep/stats_transforms_entry.mojo, which reads it too.) `keys`: 4 n d words to sort in, of a caller that sorts batch after
    batch (with a `dst`); else new words."""
    var count = n * d
    var cur = keys if keys != NO_DST else prog.work(2 * count)
    prep_program_stage(prog.program, SY_KEY, count, x, cur)
    var other = keys + 2 * count if keys != NO_DST else prog.work(2 * count)
    var width = 1
    while width < n:  # driver-loop: over the merge levels (log n: sizes only)
        prep_program_stage(prog.program, SY_MERGE, count, cur, n, width, other)
        var held = cur
        cur = other
        other = held
        width *= 2
    var out = dst if dst != NO_DST else other
    prep_program_stage(prog.program, SY_UNKEY, count, cur, out)
    return out


def merged_with_places(mut prog: EncProgram, keys: Int, n: Int, d: Int, mut places: Int, mut spare: Int) -> Int:
    """The d lines of n keys at `keys` sorted, stable, each key's place before the sort (int words) at `places`; `spare`: as many words
    as the keys, free once the sort has run. (Lane w1241: the levels of x_prep/stats_nulls_entry.mojo `_sorted_with_places`, named:
    the masked arrays of x_prep/stats_masked_run.mojo sort keys of their own by them.)"""
    var count = n * d
    var cur = keys
    var other = prog.work(2 * count)
    var held = prog.work(count)
    var idle = prog.work(count)
    var from_ = -1
    var width = 1
    while True:  # driver-loop: over the merge levels (log n, at least one: it writes the places)
        prep_program_stage(prog.program, SN_MERGE, count, cur, from_, n, width, other, held)
        var turned = cur
        cur = other
        other = turned
        from_ = held
        held = idle
        idle = from_
        width *= 2
        if width >= n:
            break
    places = from_
    spare = other
    return cur


def seed_words(mut prog: EncProgram, seed: UInt64) -> Int:
    """A 64-bit seed or stream key as two int words."""
    var words: List[Int] = [Int(key_lo(seed)), Int(key_hi(seed))]
    return prog.put_ints(words)


def line_sums(mut prog: EncProgram, x: Int, y: Int, mx: Int, my: Int, n: Int, d: Int, divided: Bool, valid: Int,
              rooted: Bool = False) -> Int:
    """One 64-bit word a line: the mean (`divided`), the sum's root (`rooted`) or the sum of SN_SUM's terms over its n values."""
    var nb = (n + SU_BLOCK - 1) // SU_BLOCK
    var rec = prog.work(2 * d * nb)
    prep_program_stage(prog.program, SN_SUM, d * nb, x, n, nb, rec, y, mx, my, valid)
    var o = prog.work(2 * d)
    prep_program_stage(prog.program, SN_FOLD, d, rec, nb, o, n if divided else (-1 if rooted else 0), valid)
    return o


def centred(mut prog: EncProgram, x: Int, n: Int, d: Int, valid: Int) -> Int:
    """The lines less their means, over the root of the sum of their squares."""
    var mean = line_sums(prog, x, -1, -1, -1, n, d, True, valid)
    var length = line_sums(prog, x, x, mean, mean, n, d, False, valid, True)
    var u = prog.work(2 * d * n)
    prep_program_stage(prog.program, SN_CENTRE, d * n, x, n, mean, length, u)
    return u


@fieldwise_init
struct NullOf(Copyable, Movable):
    """What a statistic of x_prep/stats_nulls.mojo `_null_stat` reads: its code, the words A and B, n places a line, the first group's
    size (0: whole permutations), d lines, k and the words TAB and PAR, and the int words of scratch a unit needs."""
    var code: Int
    var a: Int
    var b: Int
    var n: Int
    var n1: Int
    var d: Int
    var k: Int
    var tab: Int
    var par: Int
    var scratch: Int


def _stat_stage(mut prog: EncProgram, w: NullOf, idx: Int, rows: Int, dst: Int, work: Int, own: Bool):
    prep_program_stage(prog.program, SN_NULL + w.code, w.d * rows, w.a, w.b, w.n, w.n1, idx, rows, dst, work, w.k, w.tab, w.par,
                       1 if own else 0)


def bws_places(mut prog: EncProgram, w: NullOf):
    """What bws_test's statistic reads of each place under every arrangement, written once at w.b (x_prep/stats_nulls.mojo `_bws_places`):
    4 n words, before `observed` and the null."""
    prep_program_stage(prog.program, SN_NULL + w.code, 1, w.a, w.b, w.n, w.n1, 0, 1, 0, 0, 0, 0, 0, 2)


def observed(mut prog: EncProgram, w: NullOf, idx: Int) -> Int:
    """The statistic of each line under its own arrangement, line c's the row c of `idx`, or (-1) under the identity; host words."""
    var row = idx
    if idx == -1:
        row = prog.work(w.n)
        var key = seed_words(prog, UInt64(0))
        prep_program_stage(prog.program, SN_ARRANGE, 1, key, w.n, 0, 0, 1, row)
    var o = prog.alloc(2 * w.d)
    var work = prog.work(w.scratch * w.d)
    _stat_stage(prog, w, row, 1, o, work, idx != -1)
    return o


@fieldwise_init
struct Tail(Copyable, Movable):
    """A resampled p-value's words: the p-values, the null (R values a line, or one line for all), and how many replicates."""
    var pvalue: Int
    var null: Int
    var reps: Int


def _pvalues(mut prog: EncProgram, null: Int, reps: Int, obs: Int, d: Int, exact: Bool, alt: Int, shared: Bool) -> Int:
    var nb = (reps + SN_CHUNK - 1) // SN_CHUNK
    var rec = prog.work(2 * d * nb)
    prep_program_stage(prog.program, SN_COUNT, d * nb, null, reps, obs, nb, rec, 1 if shared else 0)
    var o = prog.alloc(2 * d)
    prep_program_stage(prog.program, SN_PVALUE, d, rec, nb, reps, 0 if exact else 1, alt, obs, o)
    return o


def _factorial_upto(n: Int, bound: Int) -> Int:
    """n! when it is at most `bound`, else -1."""
    var total = 1
    for i in range(2, n + 1):  # small-loop(stops past the bound: at most thirteen steps)
        if total > bound // i:
            return -1
        total *= i
    return total


def permuted_tail(mut prog: EncProgram, w: NullOf, obs: Int, alt: Int, rs: StResample, keep: Bool, who: String) raises -> Tail:
    """scipy.stats.permutation_test's p-values of the statistics `obs`: every arrangement where n_resamples reaches their number, else
    n_resamples drawn ones (a MonteCarloMethod's are always drawn). `keep`: the null in host words."""
    var most = _MOST if rs.n_resamples < 0 else rs.n_resamples
    if w.n1 > 0:
        return _tail_of(prog, w, st_binom_upto(max(w.n1, w.n - w.n1), min(w.n1, w.n - w.n1), most), obs, alt, rs, keep, who)
    return _tail_of(prog, w, _factorial_upto(w.n, most), obs, alt, rs, keep, who)


def grouped_tail(mut prog: EncProgram, w: NullOf, sizes: List[Int], obs: Int, alt: Int, rs: StResample, who: String) raises -> Tail:
    """`permuted_tail` for the ways to share the places out among several samples of `sizes` (w.n1 = -1, w.k and w.tab them)."""
    var most = _MOST if rs.n_resamples < 0 else rs.n_resamples
    var every = 1
    var left = w.n
    for size in sizes:  # small-loop(the samples)
        left -= size
        var ways = st_binom_upto(max(left, size), min(left, size), most)
        if ways < 0 or every > most // ways:
            every = -1
            break
        every *= ways
    return _tail_of(prog, w, every, obs, alt, rs, False, who)


def _tail_of(mut prog: EncProgram, w: NullOf, ways: Int, obs: Int, alt: Int, rs: StResample, keep: Bool, who: String) raises -> Tail:
    """The two above, `ways` the number of arrangements where it is at most n_resamples, else -1."""
    var every = -1 if rs.monte_carlo else ways
    if not rs.monte_carlo:
        if every < 0 and rs.n_resamples < 0:
            raise Error("ValueError: " + who + ": n_resamples=inf enumerates every arrangement of " + String(w.n)
                        + " observations, more than 2**31 - 1: pass a finite n_resamples")
    var exact = every > 0
    var reps = every if exact else rs.n_resamples
    if 2 * w.d * reps > _MOST // 2:
        raise Error("ValueError: " + who + ": n_resamples times the number of tests is at most " + String(_MOST // 4)
                    + " here, got " + String(reps) + " of " + String(w.d))
    var null = prog.alloc(2 * w.d * reps) if keep else prog.work(2 * w.d * reps)
    var kind = RESAMPLE_KIND_PERMUTATION if w.n1 != 0 else RESAMPLE_KIND_PERM_PAIRINGS
    var key = seed_words(prog, resample_key(UInt64(rs.seed), kind))
    # a unit writes line c's replicate r at c R + r: with several lines every replicate is one batch
    var batch = reps
    if w.d == 1:
        var per = max(1, w.n + w.scratch)
        batch = max(1, min(reps, session_room(min(reps * per, _BATCH_WORDS), 4) // per))
    var idx = prog.work(batch * w.n)
    var work = prog.work(w.scratch * w.d * batch)
    var first = 0
    while first < reps:  # driver-loop: over the batches of replicates
        var rows = min(batch, reps - first)
        prep_program_stage(prog.program, SN_ARRANGE, rows, key, w.n, w.n1, first, 1 if exact else 0, idx, w.k, w.tab)
        _stat_stage(prog, w, idx, rows, null + 2 * first, work, False)
        first += rows
    return Tail(_pvalues(prog, null, reps, obs, w.d, exact, alt, False), null, reps)


@fieldwise_init
struct Law(Copyable, Movable):
    """A named law: its code (core/special_tails_eval.mojo) and the place of its six parameter words (shape 1, shape 2, loc, scale,
    shape 3, shape 4: x_prep/stats_ktests_entry.mojo `law_words`)."""
    var dist: Int
    var par: Int


def draw_lines(mut prog: EncProgram, law: Law, seedw: Int, stream: Int, first: Int, rows: Int, n: Int, u: Int, dst: Int):
    """Lines first .. first + rows - 1 of a sample stream of the law, n values each; their uniforms at `u`."""
    prep_program_stage(prog.program, SN_UNIFORM, rows * n, seedw, stream, u, first, n)
    prep_program_stage(prog.program, SK_DIST + law.dist, rows * n, u, law.par, dst, 0, 0, 0, SK_DIST_PPF)


def simulated_tail(mut prog: EncProgram, op: Int, one: Law, two: Law, n: Int, m: Int, obs: Int, d: Int, alt: Int, reps: Int, seed: UInt64,
                   keep: Bool, who: String) raises -> Tail:
    """scipy.stats.monte_carlo_test's p-values of `obs`: SN_ROW statistic `op` of `reps` drawn lines of n values of law `one` and (m > 0)
    m of law `two`, one null for every line of data."""
    var null = prog.alloc(2 * reps) if keep else prog.work(2 * reps)
    simulated_lines(prog, op, one, two, n, m, reps, seed, null, 0, -1, drawn_room(reps * (n + m)))
    return Tail(_pvalues(prog, null, reps, obs, d, False, alt, True), null, reps)


def drawn_room(values: Int = _BATCH_WORDS) raises -> Int:
    """The drawn values a batch of `simulated_lines` holds at most, of `values` in all: a value is eight int words at most (its own
    two, its uniform's two and the four of a sort). Once a call, before any loop over its calls."""
    return session_room(min(values, _BATCH_WORDS), 32)


def simulated_lines(mut prog: EncProgram, op: Int, one: Law, two: Law, n: Int, m: Int, reps: Int, seed: UInt64, dst: Int, alt: Int,
                    popmean: Int, room: Int, cut: Int = 0, cut_two: Int = 0):
    """Row unit `op` (SN_ROW, or SN_TEST with its alternative and the word of its popmean) of `reps` drawn lines, a value each at `dst`,
    in batches of at most `room` values (`drawn_room`): a line is drawn by its own number, so no answer depends on its batch.
    The first sample is stream 1 of the seed's Monte Carlo key, the second stream 2. `cut` and `cut_two`: how many values Yuen's
    test leaves out at each end of a sample, whose lines are then sorted where they lie."""
    var seedw = seed_words(prog, resample_key(seed, RESAMPLE_KIND_MONTE_CARLO))
    var batch = max(1, min(reps, room // max(1, n + m)))
    var x = prog.work(2 * batch * n)
    var y = prog.work(2 * batch * m)
    var u = prog.work(2 * batch * max(n, m))
    var keys = prog.work(4 * batch * max(n, m)) if cut > 0 or cut_two > 0 else NO_DST  # one place for every batch's sorts
    var first = 0
    while first < reps:  # driver-loop: over the batches of drawn lines
        var rows = min(batch, reps - first)
        draw_lines(prog, one, seedw, 1, first, rows, n, u, x)
        if m > 0:
            draw_lines(prog, two, seedw, 2, first, rows, m, u, y)
        if cut > 0:
            _ = sorted_lines64(prog, x, n, rows, x, keys)
        if cut_two > 0:
            _ = sorted_lines64(prog, y, m, rows, y, keys)
        prep_program_stage(prog.program, op, rows, x, n, y, m, dst + 2 * first, alt, popmean, cut, cut_two)
        first += rows


def simulated_fit_tail(mut prog: EncProgram, family: Int, law: Law, n: Int, obs: Int, reps: Int, seed: UInt64) raises -> Tail:
    """scipy.stats.goodness_of_fit's p-value of Anderson and Darling's statistic `obs`: SN_AD of `reps` drawn lines of n values, each about
    its own fit of the family (SNA_), `law` its standard member."""
    var seedw = seed_words(prog, resample_key(seed, RESAMPLE_KIND_MONTE_CARLO))
    var null = prog.work(2 * reps)
    # (ten int words a value: the line, its uniform, its sorted place and the sort's four)
    var batch = max(1, min(reps, session_room(min(reps * n, _BATCH_WORDS), 40) // n))
    var x = prog.work(2 * batch * n)
    var u = prog.work(2 * batch * n)
    var line = prog.work(2 * batch * n)
    var keys = prog.work(4 * batch * n)  # (one place for every batch's sort)
    var first = 0
    while first < reps:  # driver-loop: over the batches of drawn lines
        var rows = min(batch, reps - first)
        draw_lines(prog, law, seedw, 1, first, rows, n, u, x)
        _ = sorted_lines64(prog, x, n, rows, line, keys)
        prep_program_stage(prog.program, SN_AD + family, rows, line, n, null + 2 * first)
        first += rows
    return Tail(_pvalues(prog, null, reps, obs, 1, False, 2, True), null, reps)


def widened(mut prog: EncProgram, x: Int, count: Int) -> Int:
    """`count` float32 words as binary64 ones."""
    var o = prog.work(2 * count)
    prep_program_stage(prog.program, SM_WIDEN, count, x, o)
    return o


def resampled_correlation(mut prog: EncProgram, x: Int, y: Int, n: Int, d: Int, valid: Int, alt: Int, rs: StResample, normal: Law,
                          mut stat: Int, who: String) raises -> Tail:
    """Pearson's r of the d pairs of lines (`stat`) and its p-value under the rearrangements of y, or (a MonteCarloMethod) over pairs of
    normal samples, `normal` the standard normal law."""
    var u = centred(prog, x, n, d, valid)
    var v = centred(prog, y, n, d, valid)
    var w = NullOf(SNN_PEARSON, u, v, n, 0, d, 0, 0, valid, 0)
    stat = observed(prog, w, -1)
    if rs.monte_carlo:
        return simulated_tail(prog, SN_ROW + SNR_PEARSON, normal, normal, n, n, stat, d, alt, rs.n_resamples, UInt64(rs.seed), False, who)
    return permuted_tail(prog, w, stat, alt, rs, False, who)
