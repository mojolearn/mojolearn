# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A FIT IN ITS DATA: the driver of bayesopt/fit_pull_cells.mojo, the same on every column.

A gradient in the model's numbers is taken back to the points, the outcomes and their given variances in two parts. The first holds the fitted
numbers (the cells' module note). The second is their own way: t, the logarithms of the lengthscales, the scale and the noise, stands where the
gradient of f in it is 0, so dt = -H^-1 (d2f / dt d data) d data with H = d2f / dt2, and a gradient b in t is worth
    d / de [the gradient of f in the data, at t + e l],    -H l = b.
H and that derivative are central differences of the EXACT gradients of f, in float64: a step of 2^-12 in a logarithm leaves about 1e-8 of the
third derivative and 1e-13 of rounding times K's condition, below the float32 the answer is given in. A number the search left at the end of its
box stays there.

What comes home: the fitted numbers of each output with the gradient given in them, and the d + 2 sums of each evaluation, out of which the host
solves H, at most (d + 2) square. State: none."""
from cholesky.chol_cell import chol_factor64, chol_solve64
from core.d64_words import D64_ZERO, dexp, dlog, dv, dw  # (the owned exponential and logarithm, on the host's few numbers too)
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from bayesopt.fit import BoFit, BoFrame, BoGiven, BoLikelihood, bo_fit_bounds, bo_fit_free, bo_fit_given, bo_fit_rooms
from bayesopt.fit_pull_cells import fp_row_words
from bayesopt.words import (
    BC_FP_BOX, BC_FP_JOIN, BC_FP_KBAR, BC_FP_LOW, BC_FP_MEAN, BC_FP_NEXT, BC_FP_NOISE, BC_FP_OUTCOMES, BC_FP_ROW, BC_FP_SUM, BC_FP_X,
    BC_FP_Y, MODEL_MAGIC, MR_MAGIC, MR_NOISE, MR_SCALE, MR_VALUE, W_ACT, W_B2, W_BX, W_COEF, W_F2, W_K, W_KBAR, W_L, W_MB, W_MU, W_P, W_P2,
    W_Q2, W_R1, W_R2, W_STARTS, W_TH, W_YS, model_cols, model_rows, model_words,
)

comptime _STEP = 0.000244140625  # 2^-12, in a logarithm


def _evaluated[C: WordColumn](mut c: C, mut f: BoFrame, n: Int, d: Int, m: Int, starts: Int, numbers: List[Float64],
                            settled: Bool) raises -> List[Float64]:
    """f's gradients of `starts` problems an output at `numbers` (d + 2 each); the sums of their rows."""
    var problems = m * starts
    f.set(W_STARTS, starts)
    f.set(W_P, problems)
    f.set(W_ACT, 0)
    c.put(0, f.words.copy())
    var words = List[UInt64](capacity=len(numbers))
    for k in range(len(numbers)):  # small-loop(the problems' numbers)
        words.append(dw(numbers[k]))
    c.put(f.at(W_TH), words^)
    var likelihood = BoLikelihood(n, d, problems)
    likelihood.likelihood(c, f.at(W_K), f.at(W_L))
    if settled:
        c.run[BC_FP_LOW](m * n, 0, 0, n * n // 3 + n, QuadArgs())
        c.run[BC_FP_NEXT](m * n, 0, 0, n * n // 3 + 2 * n, QuadArgs())
        c.run[BC_FP_MEAN](m, 0, 0, 4 * n, QuadArgs())
    var asked = QuadArgs(1 if settled else 0, f.at(W_R1) if settled else f.at(W_R2))
    c.run[BC_FP_KBAR](problems * n, 0, 0, n * n + 8 * n, asked)
    c.run[BC_FP_ROW](problems * n, 0, 0, n * (12 * d + 60), asked)
    c.run[BC_FP_SUM](problems, 0, 0, n * (d + 3), asked)
    var told = c.take(f.at(W_F2), problems * (d + 2))
    var sums = List[Float64](capacity=len(told))
    for k in range(len(told)):  # small-loop(d + 2 sums a problem)
        sums.append(dv(told[k]))
    return sums^


def _prior_slope(g: BoFit, k: Int, t: Float64) -> Float64:
    """The derivative of the priors' logarithm in the free logarithm k, at t (bayesopt/fit_cells.mojo THE PRIORS)."""
    if not g.prior:
        return 0.0
    if k < g.d:
        return -1.0 - (t - 1.4142135623730951 - 0.5 * dv(dlog(dw(Float64(g.d))))) / 3.0
    return -1.0 - (t + 4.0)


def _place(g: BoFit, k: Int) -> Int:
    """Where the free logarithm k stands among a problem's numbers: the lengthscales, the scale, the noise."""
    return k if k < g.d or (k == g.d and not g.prior) else g.d + 1


def _slope_at(g: BoFit, sums: List[Float64], numbers: List[Float64], p: Int, k: Int) -> Float64:
    """The derivative of problem p's f in the free logarithm k."""
    var at = p * (g.d + 2) + _place(g, k)
    var own = sums[at] * numbers[at] if _place(g, k) == g.d + 1 else sums[at]
    return own + _prior_slope(g, k, dv(dlog(dw(numbers[at])))) / Float64(g.n)


def bo_fit_pull_on[C: WordColumn](g: BoFit, sought: Bool, model: BoGiven, bar: BoGiven, to_x: BoGiven, to_y: BoGiven, to_noise: BoGiven,
                                to_lengths: BoGiven, lengths: Int, where: String) raises:
    """The gradients in the points, the outcomes, their given variances and the `lengths` lengthscales that were held (address 0: not asked), of
    the gradient `bar` in the model that g was fitted to (`sought`) or made of the numbers held."""
    var n = g.n
    var d = g.d
    var m = g.m
    var fixed = g.noise.address != 0
    var free = bo_fit_free(g) if sought else 0
    var starts = max(2 * free, 1)
    var each = fp_row_words(d)
    var cols = model_cols(n, d)
    var f = BoFrame()
    var raw_noise = bo_fit_rooms(f, g, starts, False)
    f.room(W_MB, model_words(m, n, d))
    f.room(W_KBAR, m * starts * n * n)
    f.room(W_P2, m * n * n)
    f.room(W_Q2, m * n * n)
    f.room(W_B2, m * 3 * n)
    f.room(W_MU, m)
    f.room(W_R1, m * n * each)
    f.room(W_R2, m * starts * n * each)
    f.room(W_F2, m * starts * (d + 2))
    f.room(W_COEF, m)
    f.room(W_BX, 4 * d)
    f.room(W_YS, 2 * m)
    var home = f.total
    f.total += m * 6 * cols
    var answer = f.total
    f.total += n * max(d, m)
    var c = C(f.total, 1)
    bo_fit_given(c, f, g, raw_noise)
    c.load(f.at(W_MB), bar.address, model_words(m, n, d), bar.wide, bar.there)
    for o in range(m):  # small-loop(the outputs: three rows of numbers of each, and of the gradient in them)
        var row = (o * model_rows(n) + n) * cols
        c.load(home + 6 * o * cols, model.past(row).address, 3 * cols, model.wide, model.there)
        c.load(home + (6 * o + 3) * cols, bar.past(row).address, 3 * cols, bar.wide, bar.there)
    var told = c.take(home, m * 6 * cols)
    var numbers = List[Float64](capacity=m * (d + 2))
    var given = List[Float64](capacity=m * (d + 2))  # the gradients in them
    var values = List[Float64](capacity=m)           # and in f
    for o in range(m):  # small-loop(the outputs)
        var at = 6 * o * cols
        if dv(told[at + d + MR_MAGIC]) != Float64(MODEL_MAGIC):
            raise Error("TypeError: " + where + ": model must be the model that was fitted to train_X and train_Y")
        for side in range(2):  # small-loop(the numbers, the gradient in them)
            var from_ = at + side * 3 * cols
            for j in range(d + 2):  # small-loop(the lengthscales, the scale, the noise)
                var v = dv(told[from_ + 2 * cols + j]) if j < d else dv(told[from_ + d + (MR_SCALE if j == d else MR_NOISE)])
                if side == 1:
                    given.append(v)
                else:
                    numbers.append(0.0 if fixed and j == d + 1 else v)
        values.append(dv(told[at + 4 * cols + d + MR_VALUE]))
    var sums = _evaluated(c, f, n, d, m, 1, numbers, True)
    for k in range(len(sums)):  # small-loop(as above)
        if sums[k] - sums[k] != 0.0:
            raise Error("ValueError: " + where + ": the gradient given is not finite, or the covariance of the training points is not positive "
                        + "definite")
    # ---- the fitted numbers' own way
    var wanted = List[Float64](length=m * max(free, 1), fill=0.0)  # b
    var asked = False
    for o in range(m):  # small-loop(the outputs)
        for k in range(free):  # small-loop(the free logarithms)
            var at = o * (d + 2) + _place(g, k)
            var t = dv(dlog(dw(numbers[at])))
            var ends = bo_fit_bounds(g, k)
            if t <= ends[0] + 1.0e-5 or t >= ends[1] - 1.0e-5:
                continue
            var own = sums[at] * numbers[at] if _place(g, k) == d + 1 else sums[at]
            wanted[o * free + k] = given[at] * numbers[at] + own + values[o] * _prior_slope(g, k, t) / Float64(n)
            asked = asked or wanted[o * free + k] != 0.0
    if asked:
        var width = d + 2
        var moved = List[Float64](capacity=m * starts * width)
        for p in range(m * starts):  # small-loop(two problems a free logarithm)
            var o = p // starts
            var k = (p - o * starts) // 2
            for j in range(width):  # small-loop(its numbers)
                var v = numbers[o * width + j]
                if j == _place(g, k):
                    v = v * dv(dexp(dw(_STEP if p % 2 == 0 else -_STEP)))
                moved.append(v)
        var slopes = _evaluated(c, f, n, d, m, starts, moved, False)
        var steps = List[Float64](capacity=2 * m * width)
        var weights = List[UInt64](capacity=m)
        for o in range(m):  # small-loop(the outputs)
            var way = _way(g, o, free, starts, numbers, moved, slopes, wanted, where)
            var most = 0.0
            for k in range(free):  # small-loop(the free logarithms)
                most = max(most, abs(way[k]))
            var step = _STEP / most if most > 0.0 else 0.0
            weights.append(dw(0.5 / step) if step > 0.0 else D64_ZERO)
            for side in range(2):  # small-loop(the two problems)
                var row = List[Float64](capacity=width)
                for j in range(width):  # small-loop(the numbers)
                    row.append(numbers[o * width + j])
                for k in range(free):  # small-loop(the free logarithms)
                    var e = step * way[k]
                    row[_place(g, k)] = row[_place(g, k)] * dv(dexp(dw(e if side == 0 else -e)))
                steps.extend(row^)
        _ = _evaluated(c, f, n, d, m, 2, steps, False)
        c.put(f.at(W_COEF), weights^)
        c.run[BC_FP_JOIN](m * n * each, 0, 0, 4, QuadArgs())
    # ---- to the data's own units
    c.run[BC_FP_BOX](d, 0, 0, 4 * m * n, QuadArgs(1 if g.normalize and len(g.box) == 0 else 0))
    c.run[BC_FP_OUTCOMES](m, 0, 0, 12 * n, QuadArgs())
    if to_x.address != 0:
        c.run[BC_FP_X](n * d, 0, 0, m + 4, QuadArgs(answer))
        c.give(answer, n * d, to_x.address, to_x.wide, to_x.there)
    if to_y.address != 0:
        c.run[BC_FP_Y](n * m, 0, 0, 8, QuadArgs(answer))
        c.give(answer, n * m, to_y.address, to_y.wide, to_y.there)
    if to_noise.address != 0:
        c.run[BC_FP_NOISE](n * m, 0, 0, 8, QuadArgs(answer))
        c.give(answer, n * m, to_noise.address, to_noise.wide, to_noise.there)
    if to_lengths.address != 0:
        var totals = List[Float64](length=lengths, fill=0.0)
        for o in range(m):  # small-loop(the outputs, which hold the same ones)
            for j in range(d):  # small-loop(the lengthscales)
                var l = numbers[o * (d + 2) + j]
                var own = sums[o * (d + 2) + j] + values[o] * _prior_slope(g, j, dv(dlog(dw(l)))) / Float64(n)
                totals[j if lengths > 1 else 0] += given[o * (d + 2) + j] + own / l
        var words = List[UInt64](capacity=lengths)
        for j in range(lengths):  # small-loop(as above)
            words.append(dw(totals[j]))
        c.put(home, words^)
        c.give(home, lengths, to_lengths.address, to_lengths.wide, to_lengths.there)
    c.finish()


def _way(g: BoFit, o: Int, free: Int, starts: Int, numbers: List[Float64], moved: List[Float64], slopes: List[Float64], wanted: List[Float64],
         where: String) raises -> List[Float64]:
    """l of the module note for output o, 0 at a logarithm that stands at the end of its box."""
    var places = List[Int]()
    for k in range(free):  # small-loop(the free logarithms)
        var t = dv(dlog(dw(numbers[o * (g.d + 2) + _place(g, k)])))
        var ends = bo_fit_bounds(g, k)
        if t > ends[0] + 1.0e-5 and t < ends[1] - 1.0e-5:
            places.append(k)
    var way = List[Float64](length=max(free, 1), fill=0.0)
    var size = len(places)
    if size == 0:
        return way^
    var curve = List[Float64](length=size * size, fill=0.0)
    var right = List[Float64](capacity=size)
    for r in range(size):  # small-loop(a system of the free logarithms)
        right.append(wanted[o * free + places[r]])
        for q in range(size):  # small-loop(its row)
            var plus = o * starts + 2 * places[q]
            var change = _slope_at(g, slopes, moved, plus, places[r]) - _slope_at(g, slopes, moved, plus + 1, places[r])
            curve[r * size + q] += -0.25 * change / _STEP  # (evened: the half of it and of its mirror)
            curve[q * size + r] += -0.25 * change / _STEP
    if chol_factor64(curve, size, size) != 0:
        raise Error("ValueError: " + where + ": the objective of the fit has no single largest value at the fitted numbers, which then have no "
                    + "derivative in the data")
    chol_solve64(curve, size, size, right)
    for r in range(size):  # small-loop(as above)
        way[places[r]] = right[r]
    return way^
