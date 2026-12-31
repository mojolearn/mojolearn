# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS IN A MODEL AND IN AN ACQUISITION FUNCTION: the drivers of bayesopt/model_pull_cells.mojo, the same on every column.

  bo_posterior_bar_on   of a posterior, in the model
  bo_value_bar_on       of an acquisition function's values, in its array: the model's part, the front's, best_f. The other settings at its
                        head and the bounds are constants, and so are the normal numbers
  bo_front_bar_on       of that array, in the model and in the front's points, in the caller's units: what made it, taken back
  bo_optimum_bar_on     of the point where a function of one point is largest, in the function's array

THE LAST. The point x stands where the gradient of the value a in it is 0, so a gradient b in x is worth
    d / de [the gradient of a in the array, at x + e l],    -H l = b,    H = d2a / dx2    (optimize/implicit_rule.mojo),
H and that derivative central differences of the exact gradients in float64, a step of 2^-12 of each variable's width. A variable that stands at a
bound stays there. A function by samples has corners where the best point of a sample changes, and no second derivative.
State: none."""
from optimize.implicit_rule import IMPLICIT_SHARE, implicit_step, implicit_way
from optimize.quad_words import QuadArgs
from bayesopt.acquire import BoAsk, BoHead, BoPoints, bo_frame_images, bo_normals, bo_opened, bo_part, bo_points_rooms, bo_value_on
from optimize.word_column import WordColumn
from bayesopt.fit import BoFrame, BoGiven
from bayesopt.search import bo_came_home
from bayesopt.words import (
    AH_D, AH_F, AH_GIVEN, AH_KIND, AH_M, AH_N, AH_S, AH_TOP, BC_SCATTER, AK_KG, AK_Q_EI, AK_Q_LOG_EI, AK_Q_UCB, BC_CLEAR, BC_EVEN, BC_FACTOR_BAR, BC_FRONT_BAR,
    BC_FRONT_HEAD, BC_FRONT_ROWS, BC_FRONT_SAMPLE, BC_FRONT_X, BC_LEFT, BC_MODEL_ROW, BC_NOISED, BC_PARTS, BC_PHI, BC_PICK, BC_RIGHT, BC_SEEDED,
    BC_SEEDS, PK_SLOPES, W_AB, W_B, W_BF, W_F, W_GB, W_GC, W_GMF, W_GN, W_GP, W_GR, W_GT, W_GX, W_HEAD, W_LQ, W_MB, W_MODEL, W_PICK, W_Q, W_T2,
    W_V, W_VF, W_X, W_XF, W_XU, model_rows, model_words,
)


def _bar_rooms(mut frame: BoFrame, m: Int, d: Int, points: Int):
    frame.room(W_GN, m * points)
    frame.room(W_GP, m * points * (d + 2))


def _model_part[C: WordColumn](mut c: C, points: BoPoints, v_at: Int, x_at: Int) raises:
    """The gradients in the points and, added to what stands at W_MB, in the model, out of those in the means, the covariances and the noise;
    v_at and x_at: where ones in v and in the points of the unit box are given (0: none)."""
    points.pull(c, v_at, x_at)
    var count = points.m * points.b * points.q
    c.run[BC_PARTS](count, 0, 0, (points.n + points.f + points.q) * (20 * points.d + 80), QuadArgs())
    c.run[BC_MODEL_ROW](points.m * model_rows(points.n), 0, 0, points.b * points.q * (12 * points.d + points.n + 60), QuadArgs())


def bo_posterior_bar_on[C: WordColumn](model: BoGiven, m: Int, n: Int, d: Int, g: BoAsk) raises:
    """The gradient in the model, at g.to, of a posterior whose gradients g.mean, g.variance and g.covariance are given; g.noise: the variances were
    an observation's."""
    var q = g.q
    var each = bo_part(m, n, d, 0, g.b, q)
    var frame = BoFrame()
    frame.room(W_MODEL, model_words(m, n, d))
    bo_points_rooms(frame, m, n, d, 0, each, q, True)
    _bar_rooms(frame, m, d, each * q)
    frame.room(W_MB, model_words(m, n, d))
    var means = frame.total
    var variances = means + m * each * q
    var covariances = variances + m * each * q
    var c = C(covariances + m * each * q * q, 1)
    c.load(frame.at(W_MODEL), model.address, model_words(m, n, d), model.wide, model.there)
    c.run[BC_CLEAR](model_words(m, n, d), 0, 0, 1, QuadArgs(frame.at(W_MB)))
    var first = 0
    while first < g.b:  # driver-loop: over the parts of the batches (one unless they are very many)
        var b = min(each, g.b - first)
        frame.set(W_B, b)
        c.put(0, frame.words.copy())
        var points = BoPoints(-1, m, n, d, 0, 0, b, q, frame)
        c.load(frame.at(W_X), g.x.past(first * q * d).address, b * q * d, g.x.wide, g.x.there)
        points.moments(c)
        var count = b * q * m
        c.load(means, g.mean.past(first * q * m).address if g.mean.address != 0 else 0, count, g.mean.wide, g.mean.there)
        c.load(variances, g.variance.past(first * q * m).address if g.variance.address != 0 else 0, count, g.variance.wide, g.variance.there)
        c.load(covariances, g.covariance.past(first * m * q * q).address if g.covariance.address != 0 else 0, b * m * q * q, g.covariance.wide,
               g.covariance.there)
        c.run[BC_SEEDED](count, 0, 0, 4 * q, QuadArgs(means if g.mean.address != 0 else 0, variances if g.variance.address != 0 else 0,
                                                      covariances if g.covariance.address != 0 else 0))
        c.run[BC_NOISED](count, 0, 0, 2, QuadArgs(1 if g.noise else 0))
        _model_part(c, points, 0, 0)
        first += b
    c.give(frame.at(W_MB), model_words(m, n, d), g.to.address, g.to.wide, g.to.there)
    c.finish()


def bo_value_bar_on[C: WordColumn](head: BoHead, acqf: BoGiven, x: BoGiven, b_all: Int, q: Int, given: BoGiven, to: BoGiven, where: String) raises:
    """The gradient in the function's array, at `to`, given the ones in its values at b_all batches of q points, a number a batch at `given`."""
    var kind = head.whole(AH_KIND)
    var m = head.whole(AH_M)
    var n = head.whole(AH_N)
    var d = head.whole(AH_D)
    var f = head.whole(AH_F)
    var s = head.whole(AH_S)
    var sampled = kind >= AK_Q_EI
    var each = bo_part(m, n, d, f, b_all, q)
    var frame = BoFrame()
    bo_frame_images(frame, head)
    var normals = bo_normals(frame, head, q)
    bo_points_rooms(frame, m, n, d, f, each, q, True)
    _bar_rooms(frame, m, d, each * q)
    frame.room(W_GB, each)
    frame.room(W_GR, each * s if sampled else 0)
    frame.room(W_GT, each * s if sampled else 0)
    frame.room(W_GMF, each * f if kind == AK_KG else 0)
    frame.room(W_LQ, m * each * q * f if sampled else 0)
    frame.room(W_AB, head.words())
    var bars = frame.at(W_AB)
    var places = head.places()
    frame.set(W_MB, bars + places[1])
    var weights = frame.total
    var c = C(weights + each, 1)
    bo_opened(c, head, acqf, frame, q, normals, where)
    c.run[BC_CLEAR](head.words(), 0, 0, 1, QuadArgs(bars))
    # (the places: the bounds, the model, the front's points, means, v, factor, a sample's two numbers, its normal ones)
    var front = QuadArgs(bars + places[3], bars + places[4], bars + places[5], 1 if sampled else 0, 1 if kind == AK_KG else 0, weights)
    var first = 0
    while first < b_all:  # driver-loop: over the parts of the batches (one unless they are very many)
        var b = min(each, b_all - first)
        frame.set(W_B, b)
        c.put(0, frame.words.copy())
        var points = BoPoints(kind, m, n, d, f, s, b, q, frame)
        c.load(frame.at(W_X), x.past(first * q * d).address, b * q * d, x.wide, x.there)
        c.load(weights, given.past(first).address, b, given.wide, given.there)
        points.moments(c)
        c.run[BC_NOISED](m * b * q, 0, 0, 2, QuadArgs())
        points.value[C, 1](c)
        c.run[BC_SEEDS](m * b * q, 0, 0, 2 * (f + q) + 4, QuadArgs(weights))
        _model_part(c, points, 0, 0)
        c.run[BC_FRONT_HEAD](1, 0, 0, 2 * b, QuadArgs(kind, 0, 0, 0, 0, weights))
        if f > 0:
            if sampled:
                c.run[BC_FRONT_ROWS](m * b * q, 0, 0, f * f, QuadArgs())
            c.run[BC_FRONT_BAR](m * f, 0, 0, b * q * (2 * n + 2 * f), front)
            c.run[BC_FRONT_X](f, 0, 0, m * b * q * (12 * d + 60), QuadArgs(bars + places[2]))
        if sampled:
            c.run[BC_FRONT_SAMPLE](s, 0, 0, 4 * b, QuadArgs(bars + places[6], bars + places[7], 0, 0, 0, weights))
        first += b
    c.give(bars, head.words(), to.address, to.wide, to.there)
    c.finish()


def bo_front_bar_on[C: WordColumn](head: BoHead, acqf: BoGiven, bar: BoGiven, to_model: BoGiven, to_points: BoGiven) raises:
    """The gradients in the model and in the points the function was given, (AH_GIVEN, d) in the caller's units, of the gradient `bar` in the array
    of `head`: 0 at a point of the baseline that was left out of the front. Of a function with no front the model's is its part of `bar`."""
    var kind = head.whole(AH_KIND)
    var m = head.whole(AH_M)
    var n = head.whole(AH_N)
    var d = head.whole(AH_D)
    var f = head.whole(AH_F)
    var s = head.whole(AH_S)
    var places = head.places()
    var frame = BoFrame()
    bo_frame_images(frame, head)
    frame.room(W_AB, head.words())
    var bars = frame.at(W_AB)
    frame.set(W_MB, bars + places[1])
    if f == 0:
        var c = C(frame.total, 1)
        c.load(bars, bar.address, head.words(), bar.wide, bar.there)
        c.give(bars + places[1], model_words(m, n, d), to_model.address, to_model.wide, to_model.there)
        c.finish()
        return
    var sampled = kind >= AK_Q_EI
    bo_points_rooms(frame, m, n, d, 0, 1, f, True)
    _bar_rooms(frame, m, d, f)
    frame.room(W_PICK, s * (PK_SLOPES + m) if sampled else 0)
    frame.room(W_BF, m * f * f if sampled else 0)
    frame.room(W_T2, m * f * f if sampled else 0)
    var gradients = frame.at(W_GC)
    var given = head.whole(AH_GIVEN)
    var spread = frame.total
    frame.total += given * d if given > f else 0
    # the front as one batch of F points with no front, its points and its v where the array holds them
    frame.set(W_XU, frame.at(W_XF))
    frame.set(W_V, frame.at(W_VF))
    var whole = frame.words.copy()  # (what the launches over the samples read: the front is a front)
    whole[W_F] = UInt64(f)
    whole[W_Q] = UInt64(1)
    var c = C(frame.total, 1)
    c.load(frame.at(W_HEAD), acqf.address, head.words(), acqf.wide, acqf.there)
    c.load(bars, bar.address, head.words(), bar.wide, bar.there)
    if sampled:
        c.put(0, whole^)
        var slots = m * f + m
        var work = m * f * f + 60 * f
        var two = QuadArgs(bars + places[6], bars + places[7])
        if kind == AK_Q_LOG_EI:
            c.run[BC_PICK, AK_Q_LOG_EI](s, slots, 0, work, two)
        elif kind == AK_Q_UCB:
            c.run[BC_PICK, AK_Q_UCB](s, slots, 0, work, two)
        else:
            c.run[BC_PICK, AK_Q_EI](s, slots, 0, work, two)
    c.put(0, frame.words.copy())
    var points = BoPoints(-1, m, n, d, 0, 0, 1, f, frame)
    points.ready = f
    points.moments(c)
    c.run[BC_CLEAR](m * f * f, 0, 0, 1, QuadArgs(gradients))
    c.run[BC_NOISED](m * f, 0, 0, 2, QuadArgs())
    var own = QuadArgs(bars + places[3], bars + places[5], f, 0 if sampled else 1, bars + AH_TOP)
    c.run[BC_FACTOR_BAR](m * f, 0, 0, 4 * s + 2 * f, own)
    if sampled:
        var size = QuadArgs(0, 0, f)
        c.run[BC_PHI](m * f, 0, 0, f * f // 2 + 4, size)
        c.run[BC_LEFT](m * f, 0, 0, f * f + 4, size)
        c.run[BC_RIGHT](m * f, 0, 0, f * f + 4, size)
        c.run[BC_EVEN](m * f, 0, 0, 4 * f, size)
    _model_part(c, points, bars + places[4], bars + places[2])
    c.give(bars + places[1], model_words(m, n, d), to_model.address, to_model.wide, to_model.there)
    if to_points.address != 0 and given > f:
        c.run[BC_SCATTER](given * d, 0, 0, f + 2, QuadArgs(spread, frame.at(W_GX), frame.at(W_HEAD) + places[len(places) - 2], d, f))
        c.give(spread, given * d, to_points.address, to_points.wide, to_points.there)
    elif to_points.address != 0:
        c.give(frame.at(W_GX), f * d, to_points.address, to_points.wide, to_points.there)
    c.finish()


def bo_optimum_bar_on[C: WordColumn](head: BoHead, acqf: BoGiven, x: List[Float64], bar: List[Float64], bounds: List[Float64], to: BoGiven,
                                   where: String) raises:
    """The gradient in the function's array, at `to`, of the gradient `bar` in the point x at which it is largest within `bounds` (module note THE
    LAST)."""
    var d = head.whole(AH_D)
    var places = List[Int]()
    for j in range(d):  # small-loop(the variables)
        var width = bounds[d + j] - bounds[j]
        if x[j] > bounds[j] + 1.0e-6 * width and x[j] < bounds[d + j] - 1.0e-6 * width:
            places.append(j)
    var size = len(places)
    var slopes = List[Float64](length=max(2 * size * d, 1), fill=0.0)
    if size > 0:
        var asked = List[Float64](capacity=2 * size * d)
        for r in range(2 * size):  # small-loop(two points a variable)
            for j in range(d):  # small-loop(a point's variables)
                var e = IMPLICIT_SHARE * (bounds[d + j] - bounds[j]) if j == places[r // 2] else 0.0
                asked.append(x[j] + (e if r % 2 == 0 else -e))
        var ones = List[Float64](length=2 * size, fill=1.0)
        bo_came_home()  # (the slopes, out of which the host solves for l)
        bo_value_on[C](head, acqf, bo_host_doubles(asked), 2 * size, 1, bo_host_doubles(ones), bo_host_doubles(slopes), where)
        _ = len(asked) + len(ones)  # read through their addresses above

    def product(r: Int, q: Int) {imm slopes, imm places, imm bounds, imm d} -> Float64:
        return ((slopes[2 * q * d + places[r]] - slopes[(2 * q + 1) * d + places[r]])
                / (IMPLICIT_SHARE * (bounds[d + places[q]] - bounds[places[q]])))

    var way = implicit_way(product, places, bar, 0, d, "ValueError: " + where + ": the acquisition function has no single largest value at the "
                           + "point given, which then has no derivative in it: give the candidates optimize_acqf answered, and its bounds")
    var most = 0.0
    for j in range(d):  # small-loop(the variables)
        most = max(most, abs(way[j]) / (bounds[d + j] - bounds[j]))
    var step = implicit_step(most)
    var both = List[Float64](capacity=2 * d)
    for side in range(2):  # small-loop(the two points)
        for j in range(d):  # small-loop(a point's variables)
            both.append(x[j] + (step if side == 0 else -step) * way[j])
    var weight = 0.5 / step if step > 0.0 else 0.0
    var weights: List[Float64] = [weight, -weight]
    bo_value_bar_on[C](head, acqf, bo_host_doubles(both), 2, 1, bo_host_doubles(weights), to, where)
    _ = len(both) + len(weights)  # read through their addresses above


def bo_host_doubles(x: List[Float64]) -> BoGiven:
    """A list of the host's, which the caller names again after the call that reads it."""
    return BoGiven(Int(x.unsafe_ptr()), True, False)
