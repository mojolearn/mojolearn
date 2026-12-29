# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""C13 disjoint-fold centered sufficient statistics, shared host/device cells.
NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.

Each fold owns one count, d+1 means, and an augmented centered Gram.
Training means and moments combine retained fold IDs ascending; no
full-minus-held-out subtraction and no held-out value enters a training sum.
"""
from x_decomp.ops import FP, ld, st, fa, fs, fm, fd, fmad, i2f


@always_inline
def kf_start(n: Int, k: Int, f: Int) -> Int:
    """The first row of fold f of KFold(k): contiguous blocks, the first n % k of them one row longer."""
    return f * (n // k) + min(f, n % k)


@always_inline
def kf_end(n: Int, k: Int, f: Int) -> Int:
    return kf_start(n, k, f) + n // k + (1 if f < n % k else 0)


def fold_stat_words(d: Int) -> Int:
    return 1 + d + 1 + (d + 1) * (d + 1)


def fold_value(x: FP, y: FP, row: Int, col: Int, d: Int) -> Float32:
    return ld(y, row) if col == d else ld(x, row * d + col)


def retained_count(cache: FP, d: Int, folds: Int, held: Int) -> Float32:
    var count = Float32(0)
    for f in range(folds):
        if f != held:
            count = fa(count, ld(cache, f * fold_stat_words(d)))
    return count


def retained_mean(cache: FP, d: Int, folds: Int, held: Int, col: Int) -> Float32:
    var acc = Float32(0)
    for f in range(folds):
        if f != held:
            var base = f * fold_stat_words(d)
            acc = fmad(ld(cache, base), ld(cache, base + 1 + col), acc)
    var count = retained_count(cache, d, folds, held)
    return fd(acc, count) if count > 0 else Float32(0)


def retained_cross(cache: FP, d: Int, folds: Int, held: Int, i: Int, j: Int) -> Float32:
    var mi = retained_mean(cache, d, folds, held, i)
    var mj = retained_mean(cache, d, folds, held, j)
    var acc = Float32(0)
    for f in range(folds):
        if f != held:
            var base = f * fold_stat_words(d)
            var shift = fm(ld(cache, base), fs(ld(cache, base + 1 + i), mi))
            var value = fmad(shift, fs(ld(cache, base + 1 + j), mj), ld(cache, base + d + 2 + i * (d + 1) + j))
            acc = fa(acc, value)
    return acc


@always_inline
def running_two_sum(mut value: Float32, mut carry: Float32, word: Float32):
    """value += word with the rounding error carried in `carry` (Knuth's TwoSum, every
    step one rounded fa/fs, branch-free), the one of the linear family's folds: the
    k-fold chains run over up to n rows, and a plain float32 chain loses ~n*eps of the
    cell (Istella-S, 800,000 training rows: 5e-4 of a Gram diagonal, hundreds of units,
    so G + alpha I was indefinite in float32 for every alpha). The compensated chain
    keeps the cell to a few rounding errors."""
    var total = fa(value, word)
    var bp = fs(total, value)
    var ap = fs(total, bp)
    carry = fa(carry, fa(fs(value, ap), fs(word, bp)))
    value = total


def kfold_mean_cell(x: FP, y: FP, n: Int, d: Int, folds: Int, f: Int, col: Int, fi: Bool, cache: FP):
    """RidgeCV's contiguous folds use compensated within-fold sums on every column."""
    var lo = kf_start(n, folds, f)
    var hi = kf_end(n, folds, f)
    var base = f * fold_stat_words(d)
    var acc = Float32(0)
    var cc = Float32(0)
    if fi:
        for row in range(lo, hi):
            running_two_sum(acc, cc, fold_value(x, y, row, col, d))
    st(cache, base + 1 + col, fd(fa(acc, cc), i2f(hi - lo)) if fi and hi > lo else Float32(0))
    if col == 0:
        st(cache, base, i2f(hi - lo))


def kfold_gram_cell(x: FP, y: FP, n: Int, d: Int, folds: Int, f: Int, i: Int, j: Int, cache: FP):
    var lo = kf_start(n, folds, f)
    var hi = kf_end(n, folds, f)
    var base = f * fold_stat_words(d)
    var mi = ld(cache, base + 1 + i)
    var mj = ld(cache, base + 1 + j)
    var acc = Float32(0)
    var cc = Float32(0)
    for row in range(lo, hi):
        running_two_sum(acc, cc, fm(fs(fold_value(x, y, row, i, d), mi), fs(fold_value(x, y, row, j, d), mj)))
    var value = fa(acc, cc)
    st(cache, base + d + 2 + i * (d + 1) + j, value)
    st(cache, base + d + 2 + j * (d + 1) + i, value)


def kfold_combine_unit(u: Int, cache: FP, d: Int, folds: Int, held: Int, xm: FP, g: FP, xty: FP):
    if u < d + 1:
        st(xm, u, retained_mean(cache, d, folds, held, u))
    elif u < d + 1 + d * d:
        var cell = u - d - 1
        var i = cell // d
        var j = cell % d
        if j >= i:
            var value = retained_cross(cache, d, folds, held, i, j)
            st(g, i * d + j, value)
            st(g, j * d + i, value)
    else:
        var j = u - d - 1 - d * d
        if j < d:
            st(xty, j, retained_cross(cache, d, folds, held, j, d))
