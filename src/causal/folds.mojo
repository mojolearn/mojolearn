# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cross-fitting folds and the shuffled orders of the causal family (lane nf-causal, 2026-12-01).

THE STREAM. No new generator: the keys are the tree's counter-based stream, core/resample_index_map.mojo
`draw_permutation_key(resample_key(seed, kind), 0, i)` (RAFT's Philox at position (0, i) of the derived key), so
row i's key is a pure function of (seed, kind, i): not of the thread count, the launch order or any earlier draw.
The family's kind bytes are below (the resample module's are 1 to 7).

THE ORDER (pinned). Rows are ordered by (key >> 12 as a float64, row) ascending: the top 52 bits of the key, exact in
a float64, then the row index breaking every tie (core/host_sort64.mojo, the parallel stable sort; the order is one
permutation whatever the task count).

THE FOLDS (pinned). Stratified by treatment, as econml's DRLearner stratifies on a discrete treatment: the j-th row
of an arm in THE ORDER (j counted from 0 within the arm) is in fold j mod k. Each fold then holds floor or ceil of
(arm size / k) rows of each arm.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from core.hotpath_impl_rows import strat_group_plan_i32
from core.resample_index_map import resample_key, draw_permutation_key
from core.step_words import StepWords  # a word by its place: the raw pointer is touched there alone
from causal.common import F64P, WP, f64_at, tasks_for, ptr64, ptri, fixed_prefix

#: The causal family's kind bytes of `resample_key` (the resample module's kinds are 1 to 7).
comptime CAUSAL_KIND_CROSSFIT: UInt64 = 0xCF01
comptime CAUSAL_KIND_MATCH_ORDER: UInt64 = 0xCF02
#: (0xCF03: causal/bootstrap.mojo) the seeds of the cross-fitting's iterations
comptime CAUSAL_KIND_ITERATION: UInt64 = 0xCF04


def iteration_seed(seed: UInt64, iteration: Int) -> UInt64:
    """The seed of one cross-fitting iteration's folds (causal/dr.mojo THE ITERATIONS): the learner's own for the first, so
    one iteration is the fit without mc_iters; then a pure function of (seed, iteration)."""
    if iteration == 0:
        return seed
    return draw_permutation_key(resample_key(seed, CAUSAL_KIND_ITERATION), 0, iteration)


def stream_order(seed: UInt64, kind: UInt64, n: Int) -> List[Int]:
    """THE ORDER (module docstring) of rows 0 .. n-1 under (seed, kind)."""
    var key = resample_key(seed, kind)
    var keys = List[Float64](length=n, fill=0.0)
    var kp = ptr64(keys)
    var units = tasks_for(n, 16 * n)
    var chunk = host_predict_chunk(n, units)

    def draw(unit: Int) {imm chunk, imm n, imm key, imm kp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows: one Philox position each
            kp[unsafe_offset=i] = Float64(Int(draw_permutation_key(key, 0, i) >> UInt64(12)))

    host_parallelize(draw, units)
    var order = host_sort_ids64(kp, n)
    _ = len(keys)
    return order^


def _arm_seen(t: F64P, order: List[Int], n: Int, arm: Float64, cols: List[Float64]):
    """One arm's rows in `order`: 1 at each sorted position that is one of them, 0 elsewhere, in the first n words of `cols`,
    and their running sum (exact integers) in the next n."""
    var at = Int(ptr64(cols))
    var flags = StepWords[DType.float64](f64_at(at))
    var given = StepWords[DType.float64](t)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def flag(unit: Int) {imm chunk, imm n, imm order, imm given, imm flags, imm arm}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            flags.store(r, 1.0 if given.load(order[r]) == arm else 0.0)

    host_parallelize(flag, units)
    fixed_prefix(f64_at(at), n, f64_at(at + 8 * n))


def _arm_ranks(t: F64P, order: List[Int], n: Int, arm_count: Int, ones: F64P, ranks: F64P):
    """For more than two arms: at each sorted position, 1 in `ones` and in `ranks` how many rows of its own arm THE ORDER has
    up to and with it."""
    var cols = List[Float64](length=2 * n, fill=0.0)
    var words = StepWords[DType.float64](ptr64(cols))
    var own = StepWords[DType.float64](ones)
    var seen = StepWords[DType.float64](ranks)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def rank(unit: Int) {imm chunk, imm n, imm words, imm own, imm seen}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            if words.load(r) == 1.0:
                own.store(r, 1.0)
                seen.store(r, words.load(n + r))

    for a in range(arm_count):  # driver-loop: over the arms (each one's rows split over the host's cores)
        _arm_seen(t, order, n, Float64(a), cols)
        host_parallelize(rank, units)
    _ = len(cols)


def crossfit_folds(t: F64P, n: Int, k: Int, seed: UInt64, arm_count: Int = 2) -> List[Int]:
    """THE FOLDS (module docstring): fold[i] in [0, k) of each of the n rows. `t`: each row's arm, 0 .. arm_count - 1."""
    var order = stream_order(seed, CAUSAL_KIND_CROSSFIT, n)
    var op = ptri(order)
    var treated = List[Float64](length=n, fill=0.0)
    var tp = ptr64(treated)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def mark(unit: Int) {imm chunk, imm n, imm op, imm t, imm tp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            tp[unsafe_offset=r] = t[unsafe_offset=op[unsafe_offset=r]]

    var before = List[Float64](length=n, fill=0.0)
    var bp = ptr64(before)
    if arm_count == 2:
        host_parallelize(mark, units)
        fixed_prefix(tp, n, bp)  # treated rows at or before each position: exact integers
    else:
        _arm_ranks(t, order, n, arm_count, tp, bp)
    var folds = List[Int](length=n, fill=0)
    var fp = ptri(folds)

    def assign(unit: Int) {imm chunk, imm n, imm op, imm tp, imm bp, imm fp, imm k}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var seen1 = Int(bp[unsafe_offset=r])
            var j = seen1 - 1 if tp[unsafe_offset=r] == 1.0 else (r + 1 - seen1) - 1
            fp[unsafe_offset=op[unsafe_offset=r]] = j % k

    host_parallelize(assign, units)
    _ = len(order)
    _ = len(treated)
    _ = len(before)
    return folds^


def crossfit_group_folds(t: F64P, groups: F64P, n: Int, k: Int, seed: UInt64, arm_count: Int = 2) raises -> List[Int]:
    """THE FOLDS of a fit given groups (econml's _OrthoLearner: scikit-learn's StratifiedGroupKFold, shuffled, for a
    discrete treatment): no group is on both sides of a split. The rows are ordered by group once (the parallel stable
    sort), the group x treatment counts read off the running sums, the groups put in THE ORDER of the seed, and the
    library's one StratifiedGroupKFold plan (core/hotpath_impl_rows.mojo `strat_group_plan_i32`) deals them to the
    folds. Refused in scikit-learn's words with too few rows or groups."""
    var order = host_sort_ids64(groups, n)
    # in sorted order: whether a row starts a group, whether it is treated, and the running sums of both (exact integers)
    var cols = List[Float64](length=4 * n, fill=0.0)
    var at = Int(ptr64(cols))
    var sums = StepWords[DType.float64](f64_at(at))
    var arms = StepWords[DType.float64](t)
    var named = StepWords[DType.float64](groups)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def mark(unit: Int) {imm chunk, imm n, imm order, imm arms, imm named, imm sums}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var i = order[r]
            if r == 0 or named.load(order[r - 1]) != named.load(i):
                sums.store(r, 1.0)
            sums.store(n + r, arms.load(i))

    host_parallelize(mark, units)
    fixed_prefix(f64_at(at), n, f64_at(at + 16 * n))
    fixed_prefix(f64_at(at + 8 * n), n, f64_at(at + 24 * n))
    var m = Int(cols[3 * n - 1])
    var first = List[Int](length=m + 1, fill=n)  # each group's first sorted position, then n
    var bp = ptri(first)

    def start(unit: Int) {imm chunk, imm n, imm sums, imm bp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            if sums.load(r) == 1.0:
                bp[unsafe_offset=Int(sums.load(2 * n + r)) - 1] = r

    host_parallelize(start, units)
    var counts = List[Int64](length=arm_count * m, fill=Int64(0))  # group x (control, each treatment)
    for g in range(m):  # driver-loop: over the groups (one table row each)
        counts[arm_count * g] = Int64(first[g + 1] - first[g])
    var each = List[Float64](length=2 * n if arm_count > 2 else 0, fill=0.0)
    for a in range(1, arm_count):  # driver-loop: over the treatments (each one's rows split over the host's cores)
        if arm_count > 2:  # (of two arms the treated rows' running sum is made with the groups')
            _arm_seen(t, order, n, Float64(a), each)
        var before = 0
        for g in range(m):  # driver-loop: over the groups (one table word each, from the running sums)
            var last = first[g + 1] - 1
            var treated = Int(cols[3 * n + last] if arm_count == 2 else each[n + last])
            counts[arm_count * g + a] = Int64(treated - before)
            counts[arm_count * g] -= Int64(treated - before)
            before = treated
    var drawn = stream_order(seed, CAUSAL_KIND_CROSSFIT, m)
    var to_fold = List[Int32](length=m, fill=Int32(0))
    var sizes = List[Int64](length=k, fill=Int64(0))
    var bad = strat_group_plan_i32(Int(counts.unsafe_ptr()), Int(drawn.unsafe_ptr()), Int(to_fold.unsafe_ptr()),
                                   Int(sizes.unsafe_ptr()), arm_count, m, k)
    _ = len(counts)
    _ = len(drawn)
    _ = len(sizes)
    if bad == 1:
        raise Error("ValueError: n_splits=" + String(k) + " cannot be greater than the number of members in each class.")
    if bad == 2:
        raise Error("ValueError: Cannot have number of splits n_splits=" + String(k) + " greater than the number of "
                    + "groups: " + String(m) + ".")
    var dealt = List[Int](capacity=m)
    for g in range(m):  # driver-loop: over the groups
        dealt.append(Int(to_fold[g]))
    var folds = List[Int](length=n, fill=0)
    var fp = ptri(folds)

    def assign(unit: Int) {imm chunk, imm n, imm order, imm sums, imm dealt, imm fp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            fp[unsafe_offset=order[r]] = dealt[Int(sums.load(2 * n + r)) - 1]

    host_parallelize(assign, units)
    _ = len(cols)
    _ = len(first)
    return folds^


def rows_matching(folds: List[Int], t: F64P, n: Int, fold: Int, inside: Bool, arm: Int, first: Int = 0) -> List[Int]:
    """The rows (ascending) whose fold is `fold` (inside) or is not (not inside), of treatment `arm` (-1: either):
    a count per task, the offsets in task order, then each task writes its own rows. The n folds begin at `folds[first]`."""
    var fp = ptri(folds).unsafe_offset(first)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units, fill=0)
    var cp = ptri(counts)
    var want = Float64(arm)

    def count(unit: Int) {imm chunk, imm n, imm fp, imm t, imm fold, imm inside, imm arm, imm want, imm cp}:
        var c = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if (fp[unsafe_offset=i] == fold) == inside and (arm < 0 or t[unsafe_offset=i] == want):
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(count, units)
    var starts = List[Int](length=units, fill=0)
    var total = 0
    for u in range(units):  # small-loop(one offset per task)
        starts[u] = total
        total += counts[u]
    var rows = List[Int](length=total, fill=0)
    var rp = ptri(rows)
    var sp = ptri(starts)

    def write(unit: Int) {imm chunk, imm n, imm fp, imm t, imm fold, imm inside, imm arm, imm want, imm sp, imm rp}:
        var at = sp[unsafe_offset=unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if (fp[unsafe_offset=i] == fold) == inside and (arm < 0 or t[unsafe_offset=i] == want):
                rp[unsafe_offset=at] = i
                at += 1

    host_parallelize(write, units)
    _ = len(counts)
    _ = len(starts)
    return rows^
