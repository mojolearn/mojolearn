# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.stats.bootstrap AND permutation_test OF A STATISTIC OF THE CALLER'S OWN (lane w1287, 2026-12-31): operations 12 and 13 of the
table "mojolearn.resample.v1" on both columns. The statistic is a mojolearn.optimize.UserObjective's saved program: its inputs are the
samples, a vector each, and it answers one number.

  THE ROWS         every resample, jackknife sample or rearrangement is written out as a row (resample/arranged_rows.mojo), as many side
                   by side as `batch` or PS_CELLS elements allow
  THE STATISTIC    the program of every row, evaluated side by side by the optimizers' unit in 64-bit words
                   (optimize/program_over.mojo PROGRAM_SAMPLES, asked through optimize/seam_program_points.mojo). It is lowered for the
                   samples' own lengths, so a jackknife sample, one observation shorter, is no other program
  THE FINISH       the values as float32 numbers, then what the named statistics' runs do with theirs: the sort, the counts, the moments,
                   the standard error (resample/device_post.mojo, resample/resample_intervals.mojo). No second copy of an interval or of a
                   p-value is here

The drivers below are one body over a column (`StatisticColumn`): resample/program_statistic_device.mojo and
resample/host/program_statistic_host.mojo. On a device the rows, the values and every sort and sum over them stay there; the distribution
comes home once, as the named statistics' does, for the RESULT, or, of a call whose samples lie on the device, stays there too.

BCa OF SEVERAL SAMPLES is SciPy's: each sample's jackknife leaves out its own observations, and the moments add; samples resampled together
(paired) lose an observation each at once.

CARE: once per call; a batch of rows is one gather, one program run and one narrowing. State: none."""
from checks.numerics import ftz
from core.hostptr import copy_f32, f32_ptr
from core.resample_index_map import (
    RESAMPLE_KIND_BOOTSTRAP, RESAMPLE_KIND_BOOTSTRAP_SECOND, RESAMPLE_KIND_PERM_PAIRINGS, RESAMPLE_KIND_PERM_SAMPLES, resample_key,
    validate_positions,
)
from resample.arranged_rows import (
    AR_CHOICES, AR_DRAWN, AR_LEFT_OUT, AR_MOST_CHOICES, AR_ORDERS, AR_POOL, AR_SIGNS, RowPlan,
)
from resample.resample_intervals import (
    BcaEnds, Interval, METHOD_BASIC, METHOD_BCA, alpha_for, basic_interval, bca_accel_of, bca_bias_of_counts, bca_interval, narrow_for_alternative,
    order_position, percentile_interval, permutation_pvalue_of_counts, permutation_test_bounds, pvalue_of_observed,
)

#: the most elements of the rows held at once (32 MiB of 64-bit words)
comptime PS_CELLS = 1 << 22

#: permutation_test's types (resample/fn_entry.mojo `_I_PTYPE`)
comptime _INDEPENDENT = 0
comptime _SAMPLES = 1

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


trait StatisticColumn(Deinitable, Movable):
    """Where the rows, the program's values and what is made of them lie. The values are float32 words, `room` of them."""

    def __init__(out self, samples: List[Int], sizes: List[Int], room: Int, there: Bool) raises:
        """The pool of the samples, float32 words at the addresses `samples`, one behind another. `there`: the samples, and every array
        `given` and `answered` name, are device words (a GPU column's alone)."""
        ...

    def finite(self, samples: List[Int], sizes: List[Int]) raises:
        """Refuses samples that lie on the device (`there`) and hold a NaN or an infinity; the entry has read those of the host."""
        ...

    def rows[KIND: Int, EXACT: Bool](mut self, plan: RowPlan, rows: Int) raises:
        """The next `rows` rows, written out."""
        ...

    def values(mut self, handle: Int, where: String, plan: RowPlan, rows: Int, lead: Int, lead_at: Int, to: Int) raises:
        """The program of each row: that of the `lead` first rows (0 or 1) to value `lead_at`, the others' to the values from `to` on."""
        ...

    def given(mut self, address: Int, count: Int, to: Int) raises:
        """`count` float32 words of the caller's as the values from `to` on."""
        ...

    def one(mut self, at: Int) raises -> Float32:
        ...

    def answered(mut self, first: Int, count: Int, address: Int) raises:
        """Values into the caller's float32 words."""
        ...

    def ordered(mut self, first: Int, count: Int) raises -> List[Float32]:
        """Values in ascending order, which the column keeps for `placed` too; an empty list where they stay (`there`)."""
        ...

    def ended(mut self, total: Int, method: Int, alpha: Float32, estimate: Float32, bias: Float32, accel: Float32, to: Int) raises -> BcaEnds:
        """The `total` ordered values that stay on the device into the caller's words at `to`, and the interval read off them there."""
        ...

    def placed(mut self, count: Int, a: Float32) raises -> Tuple[Int, Int]:
        """Of the `count` ordered values, how many are below `a` and how many at most `a`."""
        ...

    def beyond(mut self, first: Int, count: Int, below: Float32, above: Float32) raises -> Tuple[Int, Int]:
        """How many values are at most `below` and how many at least `above`."""
        ...

    def moments(mut self, first: Int, count: Int) raises -> Tuple[Float32, Float32]:
        """A jackknife's third and second moment, as `_bca_interval` forms them."""
        ...

    def error(mut self, first: Int, count: Int) raises -> Float32:
        """The values' standard deviation (ddof=1)."""
        ...


def _rows[C: StatisticColumn](mut c: C, kind: Int, exact: Bool, plan: RowPlan, rows: Int) raises:
    """The kind becomes a compile-time word here, once a batch."""
    if kind == AR_DRAWN:
        c.rows[AR_DRAWN, False](plan, rows)
    elif kind == AR_LEFT_OUT:
        c.rows[AR_LEFT_OUT, False](plan, rows)
    elif kind == AR_ORDERS:
        if exact:
            c.rows[AR_ORDERS, True](plan, rows)
        else:
            c.rows[AR_ORDERS, False](plan, rows)
    elif kind == AR_SIGNS:
        if exact:
            c.rows[AR_SIGNS, True](plan, rows)
        else:
            c.rows[AR_SIGNS, False](plan, rows)
    elif kind == AR_CHOICES:
        if exact:
            c.rows[AR_CHOICES, True](plan, rows)
        else:
            c.rows[AR_CHOICES, False](plan, rows)
    else:
        if exact:
            c.rows[AR_POOL, True](plan, rows)
        else:
            c.rows[AR_POOL, False](plan, rows)


def _evaluated[C: StatisticColumn](mut c: C, handle: Int, where: String, kind: Int, exact: Bool, mut plan: RowPlan, first: Int, count: Int,
                                   lead: Int, lead_at: Int, to: Int, batch: Int) raises:
    """The statistic of the data as they are (`lead` 1) and of rows first .. first + count - 1, in batches."""
    var most = max(PS_CELLS // max(plan.each, 1), 1)
    if batch > 0:
        most = min(most, batch)
    most = max(most, 1)
    var done = 0
    var ahead = lead
    while done < count or ahead > 0:  # driver-loop: over the batches of rows (the memory bound)
        var here = min(most, count - done)
        plan.batch(first + done, ahead)
        _rows(c, kind, exact, plan, ahead + here)
        c.values(handle, where, plan, ahead + here, ahead, lead_at, to + done)
        done += here
        ahead = 0


def program_bootstrap[C: StatisticColumn](a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 12. Addresses: the samples, then the distribution, the sorted one, the six scalars of operation 0 and bootstrap_result's
    values (0: none). Ints: the program's handle, the samples, whether they are paired, n_resamples, the seed, the method, the
    alternative, r_first, bootstrap_result's count, batch, then the samples' sizes, and 1 of a call whose samples lie on the device: every
    address but the scalars' is then a device address. Floats: the confidence level."""
    var m = p[1] if len(p) > 1 else 0
    var there = len(p) == 11 + m
    if m < 1 or len(a) != m + 4 or (len(p) != 10 + m and not there) or len(f) != 1:
        raise Error("resample native ABI: a program's bootstrap takes other words")
    var where = String("mojolearn.stats.bootstrap")
    var paired = m > 1 and p[2] != 0
    var drawn = p[3]
    var method = p[5]
    var alternative = p[6]
    var first = p[7]
    var before = p[8]
    var total = before + drawn
    var level = Float32(f[0])
    var samples = List[Int]()
    var sizes = List[Int]()
    var keys = List[UInt64]()
    var jackknife = 0
    for j in range(m):  # small-loop(the samples)
        samples.append(a[j])
        sizes.append(p[10 + j])
        if drawn > 0:
            validate_positions(first + drawn, sizes[j])
        # the named statistics' two streams, and one more a sample behind them; samples drawn together share the first
        var kind = RESAMPLE_KIND_BOOTSTRAP
        if not paired and j > 0:
            kind = RESAMPLE_KIND_BOOTSTRAP_SECOND if j == 1 else RESAMPLE_KIND_BOOTSTRAP | (UInt64(j) << 8)
        keys.append(resample_key(UInt64(p[4]), kind))
        jackknife += sizes[j] if (not paired or j == 0) else 0
    if first < 0:
        raise Error("bootstrap: r_first must be non-negative; got " + String(first))
    if not (level > Float32(0.0) and level < Float32(1.0)):
        raise Error("bootstrap: confidence_level must be in (0, 1); got " + String(level))
    # THE VALUES: the distribution, the statistic of the data, the jackknife's
    var estimate_at = total
    var jack_at = total + 1
    var c = C(samples, sizes, jack_at + (jackknife if method == METHOD_BCA else 0), there)
    if there:
        c.finite(samples, sizes)
    if before > 0:
        c.given(a[m + 3], before, 0)
    var plan = RowPlan(AR_DRAWN, sizes, keys)
    _evaluated(c, p[0], where, AR_DRAWN, False, plan, first, drawn, 1, estimate_at, before, p[9])
    var estimate = c.one(estimate_at)
    c.answered(0, total, a[m])
    var line = c.ordered(0, total)
    var alpha = alpha_for(level, alternative)
    var low = alpha
    var high = ftz(Float32(1.0) - alpha)
    var ends: Interval
    var bias = Float32(0.0)
    var accel = Float32(0.0)
    if method == METHOD_BCA:
        var shares = c.placed(total, estimate)
        var third = Float32(0.0)
        var second = Float32(0.0)
        for j in range(1 if paired else m):  # driver-loop: over the samples
            var left = RowPlan(AR_LEFT_OUT, sizes, keys, -1 if paired else j)
            _evaluated(c, p[0], where, AR_LEFT_OUT, False, left, 0, sizes[j], 0, 0, jack_at, p[9])
            var own = c.moments(jack_at, sizes[j])
            third = ftz(third + own[0])
            second = ftz(second + own[1])
            jack_at += sizes[j]
        bias = bca_bias_of_counts(shares[0], shares[1], total)
        accel = bca_accel_of(third, second)
    if there or method == METHOD_BCA:
        var made = c.ended(total, method, alpha, estimate, bias, accel, a[m + 1]) if there else bca_interval(line, total, alpha, bias, accel)
        ends = made.interval
        low = made.alpha_1
        high = made.alpha_2
    elif method == METHOD_BASIC:
        ends = basic_interval(line, total, alpha, estimate)
    else:
        ends = percentile_interval(line, total, alpha)
    ends = narrow_for_alternative(ends, alternative)
    if not there:
        copy_f32(line.unsafe_ptr(), f32_ptr(a[m + 1]), total)  # PACK: the ordered distribution, home already
    var scalars = _F64P(unsafe_from_address=a[m + 2])
    scalars[unsafe_offset=0] = Float64(estimate)
    scalars[unsafe_offset=1] = Float64(c.error(0, total))
    scalars[unsafe_offset=2] = Float64(ends.low)
    scalars[unsafe_offset=3] = Float64(ends.high)
    scalars[unsafe_offset=4] = Float64(order_position(total, low))
    scalars[unsafe_offset=5] = Float64(order_position(total, high))
    return 0


def program_permutation[C: StatisticColumn](a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 13. Addresses: the samples, then the null distribution and the four scalars of operation 2. Ints: the program's handle,
    the samples, the permutation type, the rearrangements (all of them where the test is exact), the seed, the alternative, r_first, 1
    where every rearrangement is enumerated, batch, then the samples' sizes, and 1 of a call whose samples lie on the device
    (`program_bootstrap`). No floats."""
    var m = p[1] if len(p) > 1 else 0
    var there = len(p) == 10 + m
    if m < 1 or len(a) != m + 2 or (len(p) != 9 + m and not there) or len(f) != 0:
        raise Error("resample native ABI: a program's permutation test takes other words")
    var where = String("mojolearn.stats.permutation_test")
    var count = p[3]
    var seed = UInt64(p[4])
    var first = p[6]
    var exact = p[7] != 0
    var kind = AR_ORDERS
    var stream = RESAMPLE_KIND_PERM_PAIRINGS
    if p[2] == _INDEPENDENT:
        kind = AR_POOL
    elif p[2] == _SAMPLES:
        kind = AR_SIGNS if m == 1 else AR_CHOICES
        stream = RESAMPLE_KIND_PERM_SAMPLES
        if m > AR_MOST_CHOICES:
            raise Error("ValueError: mojolearn permutation_test(permutation_type='samples'): a saved program takes at most "
                        + String(AR_MOST_CHOICES) + " samples, got " + String(m))
    var samples = List[Int]()
    var sizes = List[Int]()
    var keys = List[UInt64]()
    var pool = 0
    for j in range(m):  # small-loop(the samples)
        samples.append(a[j])
        sizes.append(p[9 + j])
        pool += sizes[j]
        # an order of its own for every sample: a statistic of the caller's may see the order of the first one too
        keys.append(resample_key(seed, stream | (UInt64(j) << 8)))
    if first < 0:
        raise Error("permutation_test: r_first must be non-negative; got " + String(first))
    validate_positions(first + count, pool)
    var plan = RowPlan(kind, sizes, keys)
    if exact:
        plan.enumerated(kind, sizes)
    var c = C(samples, sizes, count + 1, there)
    _evaluated(c, p[0], where, kind, exact, plan, first, count, 1, count, 0, p[8])
    var seen = c.one(count)
    c.answered(0, count, a[m])
    var bounds = permutation_test_bounds(seen)
    var counts = c.beyond(0, count, bounds[0], bounds[1])
    var found = pvalue_of_observed(permutation_pvalue_of_counts(counts[0], counts[1], count, p[5], 0 if exact else 1), seen)
    var scalars = _F64P(unsafe_from_address=a[m + 1])
    scalars[unsafe_offset=0] = Float64(seen)
    scalars[unsafe_offset=1] = Float64(found.p)
    scalars[unsafe_offset=2] = Float64(found.count_less)
    scalars[unsafe_offset=3] = Float64(found.count_greater)
    return 0
