# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Bagging's rows as scikit-learn 1.9.1 draws and hands them to a member (lane w3f3-h, 2026-11-24).

scikit-learn 1.9.1 (sklearn/ensemble/_bagging.py):
  * :82-93 `_generate_bagging_indices`: without sample_weight the rows are drawn uniformly; with it,
    `random_state.choice(n_samples, max_samples, replace=bootstrap, p=sample_weight / sum(sample_weight))`.
  * :467 / sklearn/ensemble/_bootstrap.py:44-59 `_get_n_samples_bootstrap`: a float max_samples is a fraction of
    `sample_weight.sum()` when weighted (`max(int(max_samples * sum), 1)`), and :468-472 refuses more than n rows
    without replacement.
  * :164-172: a member that takes sample_weight (every tree member Bagging admits) is fitted on the WHOLE y with
    `sample_weight = np.bincount(indices, minlength=n_samples)` (the caller's sample_weight only drove the draw),
    so its classes_ is every class of y. Only a member that takes no sample_weight is fitted on the gathered rows.

Both Bagging routes call this module: the public door (bindings/trees_public_boost_door.mojo `_bagging_fit_bags`)
and the META member (core/ensemble_member.mojo `_fit_bag`), and IsolationForest's weighted fit (lane w1373,
isolation_forest/isolation_forest_member.mojo `_weighted_fit`). One law on every column (the weighted draw with
replacement is `xtrees/ops.mojo::weighted_sample`, the CPU column's spelling of the device one; the draw without
replacement is the exponential-clock law below, an order-free selection): a CPU library draws every member's rows over its
cores (`bag_draw_units`), a GPU library on the device (`bag_draw_rows_there`, lane w1400; weights in a device slot since lane
w1177: `xtrees/ops_device_elem.mojo` `weighted_units_device` and `sample_units_device`), and they are the same rows. A
member's features, of which there are few, are drawn on the host. No Python.
"""
from std.memory import bitcast
from checks.numerics import identical_log64
from core.entry_table import EntryRef
from xtrees.glue_calls import xt_sample_units, xt_weighted_units, xt_weighted_units_there
from xtrees.ops import stream_base, draw, unit, weighted_sample, sample_indices, smallest_keys, CLOCK_NEVER
from core.host_parallel import host_parallelize

#: Rows per task of the clocks (each row's clock is independent: any split gives the same keys).
comptime _CLOCK_CHUNK = 4096


struct BagWeights(Movable):
    """The caller's sample weights as the draws read them: float64 words, and
    how many are positive. (Their sum, which a float max_samples is a
    fraction of, is the glue's exact one, on the host as in a slot:
    ensemble/ensemble_member.mojo `_bag_weights_total`, lane w1177.)"""
    var w64: List[Float64]
    var positive: Int

    def __init__(out self):
        self.w64 = List[Float64]()
        self.positive = 0


def bag_weights(w: Int, n: Int) raises -> BagWeights:
    """The float32 weights at `w` (n words) widened once per fit. Refused in
    numpy's `choice(p=...)` words: a negative weight, a zero total."""
    var out = BagWeights()
    out.w64 = List[Float64](length=max(n, 1), fill=0.0)
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=w)
    var positive = 0
    for i in range(n):  # native data loop (one pass over the fit's weights, once per fit)
        var value = Float64(src[unsafe_offset=i])
        if not (value >= 0.0):
            raise Error("ValueError: probabilities are not non-negative")
        out.w64[i] = value
        if value > 0.0:
            positive += 1
    if positive == 0:
        raise Error("ValueError: probabilities contain NaN")
    out.positive = positive
    return out^


def bag_weights_admit(flags: List[Int32]) raises:
    """numpy's refusals of a `choice(p=weights / sum)`, by what the exact sum of the weights met (xtrees/exact_sum.mojo's
    flags 0 to 4: a NaN, an infinity, a minus infinity, a negative number, a positive one)."""
    if flags[0] != 0 or flags[2] != 0 or flags[3] != 0:
        raise Error("ValueError: probabilities are not non-negative")
    if flags[4] == 0 or flags[1] != 0:
        raise Error("ValueError: probabilities contain NaN")


def bag_rows_count(every: Bool, integral: Bool, count: Int, fraction: Float64, n: Int, total: Float64,
                   bootstrap: Bool) raises -> Int:
    """The rows each member draws (scikit-learn 1.9.1 sklearn/ensemble/
    _bootstrap.py:44-59 `_get_n_samples_bootstrap`, _bagging.py:467-472):
    max_samples=None (`every`): n; an int: itself, past n only with
    replacement; a fraction: `max(int(fraction * total), 1)` with `total`
    sum(sample_weight) of a weighted fit, else n. Without replacement more
    than n rows is refused in scikit-learn's words."""
    var k = n
    if not every:
        if integral:
            k = count
            if k < 1:
                raise Error("max_samples resolves to " + String(k) + ", outside [1, " + String(n) + "]")
        else:
            k = max(Int(fraction * total), 1)
    if not bootstrap and k > n:
        raise Error("ValueError: Effective max_samples=" + String(k) + " must be <= n_samples=" + String(n)
                    + " to be able to sample without replacement.")
    return k


def bag_draw_weighted(weights: BagWeights, n: Int, dst: Int, n_draw: Int, replace: Bool, seed: Int,
                      stream: Int) raises:
    """One weighted draw (`_weighted_into`), its clocks on the host cores."""
    _weighted_into(Int(weights.w64.unsafe_ptr()), n, weights.positive, dst, n_draw, replace, seed, stream, True)


def _weighted_into(w_at: Int, n: Int, positive: Int, dst: Int, n_draw: Int, replace: Bool, seed: Int, stream: Int,
                   clocks_parallel: Bool) raises:
    """`n_draw` int32 row numbers into `dst`, row i drawn with probability
    w[i] / sum(w) (numpy's `choice(n, n_draw, replace, p)` question). With
    replacement: `weighted_sample` (the cdf law). Without: each positive
    row's exponential clock e_i = -log(u_i) / w_i (u_i in (0, 1] from the
    row's own counter draw), the n_draw smallest (e_i, i) taken, written in
    ascending row order (successive weighted sampling without replacement,
    Efraimidis-Spirakis). The clocks are independent and the selection is
    the radix select `xtrees/ops.mojo::sample_indices` uses: order-free."""
    var res = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
    if n_draw <= 0:
        return
    if replace:
        weighted_sample(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=w_at), n, res, n_draw, seed, stream)
        return
    if n_draw > positive:
        raise Error("ValueError: Fewer non-zero entries in p than size")
    var base = stream_base(seed, stream)
    var keys = List[UInt64](length=n, fill=CLOCK_NEVER)
    var keys_at = Int(keys.unsafe_ptr())
    var chunks = (n + _CLOCK_CHUNK - 1) // _CLOCK_CHUNK

    def _clocks(c: Int) {imm keys_at, imm w_at, imm base, imm n}:
        var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=keys_at)
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=w_at)
        for i in range(c * _CLOCK_CHUNK, min((c + 1) * _CLOCK_CHUNK, n)):  # small-loop(one chunk of row clocks)
            var wi = w[unsafe_offset=i]
            if wi > 0.0:
                var u = 1.0 - unit(draw(base, i))
                var e = -identical_log64(u) / wi
                if not (e > 0.0):
                    e = 0.0  # u == 1: the earliest clock (never -0.0, whose bits sort last)
                # its top 56 bits: a clock's first 44 binary digits decide, a tie the lower row (lane w1177: the words the
                # one selection takes, here and on the device, xtrees/ops_device_elem.mojo `clock_key_kernel`)
                dst[unsafe_offset=i] = UInt64(bitcast[DType.uint64](e)) >> 8

    if clocks_parallel:
        host_parallelize(_clocks, chunks, 256 * n)
    else:
        for c in range(chunks):  # small-loop(this task's clock chunks: the caller splits over its units)
            _clocks(c)
    smallest_keys(res, keys, n_draw)  # (positive float64 bits sort as the values)


def bag_counts_into(dst: Int, draw_at: Int, n_draw: Int, n: Int, class_rows: Int):
    """The member's sample_weight into the n zeroed float32 words at `dst`:
    `np.bincount(draw, minlength=n)` (exact), times the tree's own
    class_weight rows at `class_rows` (0: none) as the tree's fit multiplies
    them (one float32 product per row). One unit per call: callers run the
    units on the host cores."""
    var out = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
    var picks = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=draw_at)
    for i in range(n_draw):  # small-loop(one pass over one unit's draw)
        out[unsafe_offset=Int(picks[unsafe_offset=i])] += 1.0
    if class_rows != 0:
        var cw = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=class_rows)
        for r in range(n):  # small-loop(one pass over one unit's rows)
            out[unsafe_offset=r] = out[unsafe_offset=r] * cw[unsafe_offset=r]


def bag_counts_units(dst_at: List[Int], draw_at: List[Int], draw_n: List[Int], n: Int, class_rows: Int):
    """`bag_counts_into` for every unit u (its n words at `dst_at[u]`, its
    draw at `draw_at[u]`, `draw_n[u]` rows), the units on the host cores."""
    var dsts = Int(dst_at.unsafe_ptr())
    var draws = Int(draw_at.unsafe_ptr())
    var counts = Int(draw_n.unsafe_ptr())

    def _unit(u: Int) {imm dsts, imm draws, imm counts, imm n, imm class_rows}:
        bag_counts_into(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dsts)[unsafe_offset=u],
                        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=draws)[unsafe_offset=u],
                        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=counts)[unsafe_offset=u], n, class_rows)

    host_parallelize(_unit, len(dst_at), 2 * len(dst_at) * n)
    _ = len(dst_at)  # read through the tasks above
    _ = len(draw_at)
    _ = len(draw_n)


def bag_draw_rows_there(glue: EntryRef, rows_at: List[Int], first: Int, weights: BagWeights, weighted: Bool, n: Int,
                        n_rows: Int, bootstrap: Bool, seed: Int) raises:
    """`bag_draw_units`' row draws on the device of a GPU library's trees glue: member `first` + i's `n_rows` rows, stream
    2 (`first` + i), into the host words `rows_at[i]`. The same rows, and the same refusal."""
    if len(rows_at) == 0:
        return
    if not weighted:
        _ = xt_sample_units(glue, rows_at, n, n_rows, seed, 2 * first, bootstrap)
        return
    if not bootstrap and n_rows > weights.positive:
        raise Error("ValueError: Fewer non-zero entries in p than size")
    _ = xt_weighted_units(glue, Int(weights.w64.unsafe_ptr()), rows_at, n, n_rows, seed, 2 * first, bootstrap)
    _ = len(weights.w64)  # read through its address by the draws


def forest_draw_rows_there(glue: EntryRef, slot_word: Int, members: Int, first: Int, weights: BagWeights, n: Int, n_rows: Int,
                           bootstrap: Bool, seed: Int) raises:
    """`bag_draw_rows_there`'s weighted draws of `members` >= 1 members, one after another in the int32 hand-off slot
    `slot_word` names (members x n_rows words): the same rows, and none of them comes home (lane w1433)."""
    if not bootstrap and n_rows > weights.positive:
        raise Error("ValueError: Fewer non-zero entries in p than size")
    _ = xt_weighted_units_there(glue, Int(weights.w64.unsafe_ptr()), slot_word, members, n, n_rows, seed, 2 * first, bootstrap)
    _ = len(weights.w64)  # read through its address by the draws


def bag_draw_units(rows_at: List[Int], cols_at: List[Int], first: Int, weights: BagWeights, weighted: Bool, n: Int,
                   n_rows: Int, bootstrap: Bool, d: Int, n_feat: Int, bootstrap_features: Bool, seed: Int) raises:
    """Every unit's draws, the units on the host cores: unit i (member
    `first + i`) draws its rows into `rows_at[i]` (0: none; stream 2k: the
    weighted law of a weighted fit, else `xtrees/ops.mojo::sample_indices`,
    the law the x_trees glue's draw runs on every column) and its features
    into `cols_at[i]` (0: none; stream 2k + 1). The units are independent."""
    var units = len(rows_at)
    if weighted and not bootstrap and n_rows > weights.positive and units > 0:
        raise Error("ValueError: Fewer non-zero entries in p than size")
    var failed = List[Int](length=max(units, 1), fill=0)
    var rows_list = Int(rows_at.unsafe_ptr())
    var cols_list = Int(cols_at.unsafe_ptr())
    var failed_at = Int(failed.unsafe_ptr())
    var w_at = Int(weights.w64.unsafe_ptr())
    var positive = weights.positive

    def _unit(i: Int) {imm rows_list, imm cols_list, imm failed_at, imm w_at, imm positive, imm weighted, imm first,
                       imm n, imm n_rows, imm bootstrap, imm d, imm n_feat, imm bootstrap_features, imm seed}:
        var k = first + i
        var rows = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=rows_list)[unsafe_offset=i]
        var cols = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=cols_list)[unsafe_offset=i]
        try:
            if rows != 0:
                if weighted:
                    _weighted_into(w_at, n, positive, rows, n_rows, bootstrap, seed, 2 * k, False)
                else:
                    sample_indices(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=rows), n, n_rows,
                                   bootstrap, seed, 2 * k)
            if cols != 0:
                sample_indices(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cols), d, n_feat,
                               bootstrap_features, seed, 2 * k + 1)
        except:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=failed_at)[unsafe_offset=i] = 1

    host_parallelize(_unit, units, 32 * units * (n + d))
    _ = len(rows_at)  # read through the tasks above
    _ = len(cols_at)
    _ = len(weights.w64)
    for i in range(units):  # small-loop(one flag per unit)
        if failed[i] != 0:
            raise Error("Bagging: member " + String(first + i) + "'s draw was refused (x_trees sample_indices)")
