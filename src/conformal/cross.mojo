# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Cross-conformal regression (lane nf-conformal, 2026-12-01): CV+ and jackknife+ (Barber, Candes, Ramdas and
Tibshirani 2021), their min-max form, and the naive "base" interval, from out-of-fold residuals.

INPUTS. n training rows, each with its fold f_i (conformal/common.mojo `assign_folds`, hazard row 4) and its
out-of-fold residual R_i = |y_i - mu_{-f_i}(x_i)| (`score_body`, the split family's one copy); for each test row j
the prediction of every fold model mu_{-f}(x_j), held fold-major: mu[f * n_test + j].

METHODS (MAPIE's names), at confidence c with k = ceil((n + 1) c) (hazard row 1):
- "plus": the lower end is the ((n + 1) - k)-th smallest of {mu_{-f_i}(x_j) - R_i}, the upper end the k-th smallest
  of {mu_{-f_i}(x_j) + R_i} (floor((n + 1)(1 - c)) = (n + 1) - k exactly). Each test row sorts its own two lists of
  n words (one scratch pair per task, test rows across the cores); the selected words do not depend on the sort.
- "minmax": [min_f mu_{-f}(x_j) - Q, max_f mu_{-f}(x_j) + Q], Q the k-th smallest residual.
- "base": y_pred -/+ Q (the split interval of `split_intervals`).
Outside 1 .. n the ranks give infinite ends, or the extreme word when the caller clips (hazard row 3).

AGGREGATES of the fold predictions: "mean" adds the fold predictions in fold order (0, 1, ...) and divides once by
the fold count; "median" sorts them and takes the middle word, or the pinned half-sum (a + b) * 0.5 of the two
middle words (-0 read as +0 first: bits change only where a middle prediction is -0).

ONE BODY: conformal/words.mojo `cw_plus_row` (each test row's two lists sorted by `cw_sort_words`, a heapsort: the
selected words are the same as under the old per-row sort), `cw_minmax_row` (the running min / max keeps the earlier
fold on a tie: bits change only where -0 and +0 tie) and `cw_aggregate_row`; the device kernels call the same.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dv
from conformal.common import F64P, WP, up, tasks_for, order_stat, sorted_words
from conformal.words import UP, cw_plus_row, cw_minmax_row, cw_aggregate_row
from conformal.split import split_scores, level_ranks, level_quantiles, split_intervals

comptime METHOD_PLUS = 0
comptime METHOD_MINMAX = 1
comptime METHOD_BASE = 2

comptime AGG_MEAN = 0
comptime AGG_MEDIAN = 1


def plus_intervals(resid: F64P, folds: F64P, n: Int, mu: F64P, n_test: Int, levels: F64P, n_levels: Int,
                   clip: Bool, dst: F64P):
    """CV+ / jackknife+ ends into dst[(j, side, l)] (shape (n_test, 2, L)); `folds` holds fold indices as words. The
    row body is conformal/words.mojo `cw_plus_row` (one scratch pair per task), the device kernel's too."""
    var units = tasks_for(n_test, n_test * n * 16)
    var chunk = host_predict_chunk(n_test, units)
    var scratch = List[Float64](length=max(2 * n * units, 1), fill=0.0)
    var sp = up(F64P(unsafe_from_address=Int(scratch.unsafe_ptr())))
    var rp = up(resid)
    var fp = up(folds)
    var mp = up(mu)
    var lp = up(levels)
    var dp = up(dst)

    def body(unit: Int) {imm chunk, imm n_test, imm rp, imm fp, imm n, imm mp, imm lp, imm n_levels, imm clip,
                         imm dp, imm sp}:
        var lo_words = sp.unsafe_offset((2 * unit) * n)
        var hi_words = sp.unsafe_offset((2 * unit + 1) * n)
        for j in range(unit * chunk, min((unit + 1) * chunk, n_test)):  # this task's test rows
            cw_plus_row(rp, fp, n, mp, n_test, j, lp, n_levels, clip, lo_words, hi_words, dp.unsafe_offset((2 * j) * n_levels))

    host_parallelize(body, units)
    _ = len(scratch)


def minmax_intervals(sorted_resid: F64P, n: Int, mu: F64P, n_test: Int, n_folds: Int, ranks: List[Int],
                     clip: Bool, dst: F64P):
    """Jackknife-minmax / CV-minmax ends into dst[(j, side, l)] (row body `cw_minmax_row`)."""
    var n_levels = len(ranks)
    var q = List[Float64](length=max(n_levels, 1), fill=0.0)
    for l in range(n_levels):  # small-loop(confidence levels)
        q[l] = order_stat(sorted_resid, n, ranks[l], clip)
    var qp = up(F64P(unsafe_from_address=Int(q.unsafe_ptr())))
    var mp = up(mu)
    var dp = up(dst)
    var units = tasks_for(n_test, n_test * n_folds)
    var chunk = host_predict_chunk(n_test, units)

    def body(unit: Int) {imm chunk, imm n_test, imm mp, imm n_folds, imm qp, imm n_levels, imm dp}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n_test)):  # this task's test rows
            cw_minmax_row(mp, n_test, n_folds, j, qp, n_levels, dp.unsafe_offset((2 * j) * n_levels))

    host_parallelize(body, units)
    _ = len(q)


def aggregate_folds(mu: F64P, n_test: Int, n_folds: Int, how: Int, dst: F64P):
    """The fold models' prediction of each test row: the mean (added in fold order, divided once) or the median (row
    body `cw_aggregate_row`)."""
    var units = tasks_for(n_test, n_test * n_folds * 4)
    var chunk = host_predict_chunk(n_test, units)
    var scratch = List[Float64](length=max(n_folds * units, 1), fill=0.0)
    var sp = up(F64P(unsafe_from_address=Int(scratch.unsafe_ptr())))
    var mp = up(mu)
    var dp = up(dst)

    def body(unit: Int) {imm chunk, imm n_test, imm mp, imm n_folds, imm how, imm dp, imm sp}:
        var words = sp.unsafe_offset(unit * n_folds)
        for j in range(unit * chunk, min((unit + 1) * chunk, n_test)):  # this task's test rows
            dp[unsafe_offset=j] = cw_aggregate_row(mp, n_test, n_folds, j, how, words)

    host_parallelize(body, units)
    _ = len(scratch)


struct FoldRows(Movable):
    """The rows of every fold: rows[starts[f] .. starts[f + 1]) ascending, for f in 0 .. n_folds - 1."""
    var rows: List[Int]
    var starts: List[Int]

    def __init__(out self):
        self.rows = List[Int]()
        self.starts = List[Int]()


def group_by_fold(folds: F64P, n: Int, n_folds: Int) -> FoldRows:
    """Rows bucketed by fold, each bucket ascending (per-task counts, one prefix over (fold, task), every task places
    its own rows): integer work only, the same table for any task count."""
    var out = FoldRows()
    out.rows = List[Int](length=n, fill=0)
    out.starts = List[Int](length=n_folds + 1, fill=n)
    if n < 1:
        return out^
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=n_folds * units, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def count(unit: Int) {imm chunk, imm n, imm folds, imm units, imm cp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            cp[unsafe_offset=Int(folds[unsafe_offset=i]) * units + unit] += 1

    host_parallelize(count, units)
    var total = 0
    for f in range(n_folds):  # small-loop(folds x tasks: an exclusive prefix in (fold, task) order)
        out.starts[f] = total
        for u in range(units):  # small-loop(tasks)
            var c = counts[f * units + u]
            counts[f * units + u] = total
            total += c
    out.starts[n_folds] = total
    var rp = WP(unsafe_from_address=Int(out.rows.unsafe_ptr()))

    def place(unit: Int) {imm chunk, imm n, imm folds, imm units, imm cp, imm rp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows, ascending
            var at = Int(folds[unsafe_offset=i]) * units + unit
            rp[unsafe_offset=cp[unsafe_offset=at]] = i
            cp[unsafe_offset=at] += 1

    host_parallelize(place, units)
    _ = len(counts)
    return out^


def complement_rows(folds: F64P, n: Int, f: Int, inside_count: Int) -> List[Int]:
    """Every row outside fold f, ascending (the fold's training rows): each task counts its fold-f rows, one prefix
    over the tasks, then row i lands at i minus the fold-f rows before it."""
    var out = List[Int](length=n - inside_count, fill=0)
    if n < 1:
        return out^
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var op = WP(unsafe_from_address=Int(out.unsafe_ptr()))

    def count(unit: Int) {imm chunk, imm n, imm folds, imm f, imm cp}:
        var c = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if Int(folds[unsafe_offset=i]) == f:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(count, units)
    var before = 0
    for u in range(units):  # small-loop(tasks: an exclusive prefix)
        var c = counts[u]
        counts[u] = before
        before += c

    def place(unit: Int) {imm chunk, imm n, imm folds, imm f, imm cp, imm op}:
        var skipped = cp[unsafe_offset=unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows, ascending
            if Int(folds[unsafe_offset=i]) == f:
                skipped += 1
            else:
                op[unsafe_offset=i - skipped] = i

    host_parallelize(place, units)
    _ = len(counts)
    return out^


def fold_rows(table: FoldRows, f: Int) -> List[Int]:
    """The rows of fold f, ascending (a copy of its bucket, across the cores)."""
    var lo = table.starts[f]
    var count = table.starts[f + 1] - lo
    var out = List[Int](length=count, fill=0)
    if count < 1:
        return out^
    var src = WP(unsafe_from_address=Int(table.rows.unsafe_ptr())).unsafe_offset(lo)
    var dst = WP(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def body(unit: Int) {imm chunk, imm count, imm src, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            dst[unsafe_offset=j] = src[unsafe_offset=j]

    host_parallelize(body, units)
    return out^


def scatter_words(src: F64P, rows: List[Int], dst: F64P):
    """dst[rows[j]] = src[j], across the cores."""
    var n = len(rows)
    if n < 1:
        return
    var rp = WP(unsafe_from_address=Int(rows.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm src, imm rp, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dst[unsafe_offset=rp[unsafe_offset=j]] = src[unsafe_offset=j]

    host_parallelize(body, units)
    _ = len(rows)


def copy_words(src: F64P, n: Int, dst: F64P):
    """dst[0 .. n) = src[0 .. n), across the cores."""
    if n < 1:
        return
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm src, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            dst[j] = src[j]

    host_parallelize(body, units)


def fold_words(folds: MutPointer[Int32, MutUntrackedOrigin], n: Int, dst: F64P):
    """Int32 fold indices as float64 words (the form the cross bodies read), across the cores."""
    if n < 1:
        return
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm folds, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            dst[unsafe_offset=j] = Float64(Int(folds[unsafe_offset=j]))

    host_parallelize(body, units)


def cross_intervals(resid: F64P, sorted_resid: F64P, folds: F64P, n: Int, mu: F64P, n_folds: Int, n_test: Int,
                    yhat: F64P, method: Int, levels: F64P, n_levels: Int, clip: Bool, dst: F64P):
    """The method's ends from the residuals (as given, and ascending: the minmax and base quantile reads the
    ascending copy the caller keeps), the fold of each training row and the fold models' test predictions."""
    var ranks = level_ranks(n, levels, n_levels)
    if method == METHOD_PLUS:
        plus_intervals(resid, folds, n, mu, n_test, levels, n_levels, clip, dst)
    elif method == METHOD_MINMAX:
        minmax_intervals(sorted_resid, n, mu, n_test, n_folds, ranks, clip, dst)
    else:
        split_intervals(yhat, yhat, n_test, False, level_quantiles(sorted_resid, n, ranks, clip), dst)


def cross_run(y: F64P, oof: F64P, folds: F64P, n: Int, mu: F64P, n_folds: Int, n_test: Int, yhat: F64P, method: Int,
              levels: F64P, n_levels: Int, clip: Bool, dst: F64P):
    """RUN of the array function: the out-of-fold residuals (`score_body`), their ascending copy, then the ends."""
    var resid = List[Float64](length=n, fill=0.0)
    var rp = F64P(unsafe_from_address=Int(resid.unsafe_ptr()))
    split_scores(y, oof, oof, n, False, rp)
    # "plus" ranks per test row and never reads the ascending copy: it is sorted only for minmax and base
    var sorted = sorted_words(rp, n) if method != METHOD_PLUS else List[Float64]()
    var sp = F64P(unsafe_from_address=Int(sorted.unsafe_ptr()))
    cross_intervals(rp, sp, folds, n, mu, n_folds, n_test, yhat, method, levels, n_levels, clip, dst)
    _ = len(sorted)
    _ = len(resid)
