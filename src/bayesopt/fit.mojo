# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT OF A PROCESS to m outcomes of n points in d variables: the driver of bayesopt/fit_cells.mojo, the same on every column. The logarithms of
the lengthscales, of the scale (without the priors) and of the noise (where it is not given) are sought from BO_STARTS fixed starts an output, all
in one launch (bayesopt/search.mojo); the best end of each output is evaluated once more and written as the model (bayesopt/words.mojo A MODEL).

An evaluation is n launches of the factor, a column each, and seven more; its work n^3 / 6 for the factor and 2 n^3 / 3 for the inverse and the
gradient, a row a unit. State: none."""
from core.d64_words import D64_ZERO, dexp, dfrom_f32, dfrom_int, dlog, dv, dw
from optimize.quad_words import QuadArgs
from optimize.words import MI_STATUS, MI_LEN
from optimize.word_column import WordColumn
from bayesopt.search import BoAnswers, BoSearch, bo_best, bo_came_home
from bayesopt.words import (
    BC_ALPHA, BC_ANSWER, BC_FACTOR, BC_FOLD, BC_GRAM, BC_INVERSE, BC_OUTCOME, BC_RANGE, BC_SLOPE, BC_STAND, BC_STORE, BC_TAKEN, BC_THETA, BC_UNIT,
    BC_WHITE, FE_LEN, FE_STATUS, FE_VALUE, KN_RBF, W_ACT, W_BOX, W_D, W_E, W_FIXED, W_FREE_SCALE, W_G, W_I, W_K, W_KERNEL, W_L, W_LEN, W_M, W_N, W_NEGATED,
    W_NV, W_OUT, W_P, W_PRIOR, W_SCALE_Y, W_STAND, W_STARTS, W_T, W_TH, W_U, W_X, W_XU, W_Y, W_YRAW, model_rows, model_words,
)

comptime BO_STARTS = 4
#: the box of the search, in natural units: a lengthscale in the unit box, the scale and the noise in the outcomes' variance
comptime _LENGTH_LEAST = 0.025
comptime _LENGTH_MOST = 1.0e4
comptime _SCALE_LEAST = 1.0e-3
comptime _SCALE_MOST = 1.0e3
comptime _NOISE_LEAST = 1.0e-4
comptime _NOISE_MOST = 1.0e2


struct BoFrame(Movable):
    """The whole numbers at the head of a column's words, and the words given out so far."""

    var words: List[UInt64]
    var total: Int

    def __init__(out self):
        self.words = List[UInt64](length=W_LEN, fill=UInt64(0))
        self.total = W_LEN

    def set(mut self, field: Int, value: Int):
        self.words[field] = UInt64(value)

    def at(self, field: Int) -> Int:
        return Int(self.words[field])

    def room(mut self, field: Int, count: Int):
        """The next `count` words are the part `field`."""
        self.words[field] = UInt64(self.total)
        self.total += max(count, 0)


struct BoGiven(ImplicitlyCopyable, Movable):
    """An array of numbers where it lies (address 0: none)."""

    var address: Int
    var wide: Bool
    var there: Bool

    def __init__(out self, address: Int = 0, wide: Bool = False, there: Bool = False):
        self.address = address
        self.wide = wide
        self.there = there

    def past(self, count: Int) -> BoGiven:
        """The same array from number `count` on."""
        return BoGiven(self.address + count * (8 if self.wide else 4), self.wide, self.there)


struct BoFit(Movable):
    """What a fit is asked."""

    var n: Int
    var d: Int
    var m: Int
    var x: BoGiven
    var y: BoGiven
    var noise: BoGiven
    var kernel: Int
    var prior: Bool
    var standardize: Bool
    var normalize: Bool
    #: the box the variables are scaled by, d least and d widths; none: the points' own (`normalize`), or the unit box
    var box: List[Float64]
    var negated: Bool
    var maxiter: Int
    #: d lengthscales, the scale, the noise, that are taken as they are; none: they are sought
    var held: List[Float64]

    def __init__(out self, n: Int, d: Int, m: Int, x: BoGiven, y: BoGiven):
        self.n = n
        self.d = d
        self.m = m
        self.x = x
        self.y = y
        self.noise = BoGiven()
        self.kernel = KN_RBF  # (SingleTaskGP's default: BoTorch's, with the priors on the lengthscales and the noise)
        self.prior = True
        self.standardize = True
        self.normalize = True
        self.box = List[Float64]()
        self.negated = False
        self.maxiter = 200
        self.held = List[Float64]()


struct BoLikelihood(BoAnswers, Movable):
    """The launches of one evaluation of `problems` problems; `asked`: from the searches' points, with gradients."""

    var n: Int
    var d: Int
    var problems: Int

    def __init__(out self, n: Int, d: Int, problems: Int):
        self.n = n
        self.d = d
        self.problems = problems

    def likelihood[C: WordColumn](self, mut c: C, k_at: Int, l_at: Int) raises:
        var n = self.n
        var units = self.problems * n
        var none = QuadArgs()
        c.run[BC_GRAM](units, 0, 0, 20 * n * (self.d + 8), none)
        for j in range(max(n - 1, 1)):  # driver-loop: over the factor's columns (the last is one root, made with the one before it)
            c.run[BC_FACTOR](self.problems * (n - j), 0, 0, j + 4, QuadArgs(j, k_at, l_at, n, 0, 1))
        c.run[BC_INVERSE](units, 0, 0, n * n // 3 + 4, none)
        c.run[BC_WHITE](units, 0, 0, n + 4, none)
        c.run[BC_FOLD](self.problems, 0, 0, 24 * n, none)
        c.run[BC_ALPHA](units, 0, 0, 2 * n + 4, none)

    def evaluate[C: WordColumn](mut self, mut c: C, a: QuadArgs) raises:
        c.run[BC_THETA](self.problems, 0, 0, 40 * (self.d + 2), a)
        var frame = W_LEN  # (the parts stand where `bo_fit_rooms` put them: K right behind the frame, L behind it)
        self.likelihood(c, frame, frame + self.problems * self.n * self.n)
        c.run[BC_SLOPE](self.problems * self.n, 0, 0, self.n * self.n // 3 + 20 * self.n * (self.d + 8), QuadArgs())
        c.run[BC_ANSWER](self.problems, 0, 0, (self.n + 80) * (self.d + 2), a)


def _single(v: Float64) -> Float32:
    return Float32(v)


def _log(v: Float64) -> Float64:
    return dv(dlog(dw(v)))


def bo_fit_free(g: BoFit) -> Int:
    """The logarithms a fit seeks of one output: the lengthscales, the scale without the priors, the noise that is not given."""
    return g.d + (0 if g.prior else 1) + (0 if g.noise.address != 0 else 1)


def bo_fit_bounds(g: BoFit, k: Int) -> Tuple[Float64, Float64]:
    """The least and the largest value of the free logarithm k."""
    if k < g.d:
        return (_log(_LENGTH_LEAST), _log(_LENGTH_MOST))
    if k == g.d and not g.prior:
        return (_log(_SCALE_LEAST), _log(_SCALE_MOST))
    return (_log(_NOISE_LEAST), _log(_NOISE_MOST))


def bo_fit_rooms(mut f: BoFrame, g: BoFit, starts: Int, slopes: Bool) -> Int:
    """The parts of a fit of `starts` problems an output behind the frame, K, L and L^-1 first (`BoLikelihood.evaluate`), and its whole numbers;
    where the variances given are loaded. `slopes`: with room for the rows' parts of the gradient."""
    var n = g.n
    var d = g.d
    var m = g.m
    var fixed = g.noise.address != 0
    var problems = m * starts
    f.room(W_K, problems * n * n)
    f.room(W_L, problems * n * n)
    f.room(W_I, problems * n * n)
    f.room(W_X, n * d)
    f.room(W_XU, n * d)
    f.room(W_YRAW, n * m)
    var raw_noise = f.total
    f.total += n * m if fixed else 0
    f.room(W_Y, m * n)
    f.room(W_NV, m * n)
    f.room(W_STAND, 2 * m)
    f.room(W_BOX, 2 * d)
    f.room(W_TH, problems * (d + 2))
    f.room(W_U, problems * 3 * n)
    f.room(W_G, problems * n * (d + 2) if slopes else 0)
    f.room(W_E, problems * FE_LEN)
    f.room(W_ACT, problems)
    f.set(W_N, n)
    f.set(W_D, d)
    f.set(W_M, m)
    f.set(W_P, problems)
    f.set(W_STARTS, starts)
    f.set(W_T, bo_fit_free(g))
    f.set(W_KERNEL, g.kernel)
    f.set(W_PRIOR, 1 if g.prior else 0)
    f.set(W_FREE_SCALE, 0 if g.prior else 1)
    f.set(W_FIXED, 1 if fixed else 0)
    f.set(W_SCALE_Y, 1 if g.standardize else 0)
    f.set(W_NEGATED, 1 if g.negated else 0)
    return raw_noise


def bo_fit_given[C: WordColumn](mut c: C, f: BoFrame, g: BoFit, raw_noise: Int) raises:
    """The data on the column, scaled: the points in the unit box, the outcomes and their noise standardized."""
    var n = g.n
    var d = g.d
    var m = g.m
    var fixed = g.noise.address != 0
    c.put(0, f.words.copy())
    c.load(f.at(W_X), g.x.address, n * d, g.x.wide, g.x.there)
    c.load(f.at(W_YRAW), g.y.address, n * m, g.y.wide, g.y.there)
    if fixed:
        c.load(raw_noise, g.noise.address, n * m, g.noise.wide, g.noise.there)
    if len(g.box) > 0 or not g.normalize:
        var box = List[UInt64](length=2 * d, fill=D64_ZERO)
        for j in range(d):  # small-loop(the variables)
            box[j] = dw(g.box[j]) if len(g.box) > 0 else D64_ZERO
            box[d + j] = dw(g.box[d + j]) if len(g.box) > 0 else dw(1.0)
        c.put(f.at(W_BOX), box^)
    else:
        c.run[BC_RANGE](d, 0, 0, 4 * n, QuadArgs())
    c.run[BC_STAND](m, 0, 0, 8 * n, QuadArgs())
    c.run[BC_UNIT](n * d, 0, 0, 4, QuadArgs(f.at(W_X), f.at(W_XU), f.at(W_BOX), f.at(W_BOX) + d))
    c.run[BC_OUTCOME](n * m, 0, 0, 8, QuadArgs(raw_noise if fixed else 0))


def bo_fit_on[C: WordColumn](g: BoFit, address: Int, there: Bool, where: String) raises:
    """The fit on column C, its model as float64 words at `address`."""
    var n = g.n
    var d = g.d
    var m = g.m
    var fixed = g.noise.address != 0
    var sought = len(g.held) == 0
    var free = bo_fit_free(g)
    var starts = BO_STARTS if sought else 1
    var problems = m * starts
    var f = BoFrame()
    var raw_noise = bo_fit_rooms(f, g, starts, sought)
    f.room(W_OUT, model_words(m, n, d))
    var search = BoSearch(free, problems)
    var c = C(f.total, search.words if sought else 1)
    bo_fit_given(c, f, g, raw_noise)
    var numbers = List[UInt64](length=m * (d + 2), fill=D64_ZERO)  # an output's lengthscales, scale and noise, in the end
    var ends = List[UInt64](length=m * FE_LEN, fill=D64_ZERO)
    if sought:
        var middle = 1.4142135623730951 + 0.5 * _log(Float64(d))
        var lengths: List[Float64] = [-3.0, 0.0, -1.5, 1.0]  # from the prior's mode on, about its median
        var noises: List[Float64] = [-5.0, -2.0, -7.0, -4.0]
        var bounds = List[Float32](length=2 * free, fill=Float32(0))
        for k in range(free):  # small-loop(the free numbers)
            var ends_ = bo_fit_bounds(g, k)
            bounds[k] = _single(ends_[0])
            bounds[free + k] = _single(ends_[1])
        var from_ = List[Float32](capacity=problems * free)
        for p in range(problems):  # small-loop(the searches)
            var s = p % starts
            for k in range(free):  # small-loop(the free numbers)
                if k < d:
                    from_.append(_single(middle + lengths[s]))
                elif k == d and not g.prior:
                    from_.append(Float32(0))
                else:
                    from_.append(_single(noises[s]))
        c.put_singles(search.starts, from_^)
        var evaluation = BoLikelihood(n, d, problems)
        var info = search.run(c, evaluation, bounds^, g.maxiter, Float32(1.0e-5), Float32(1.0e-7), where)
        bo_came_home()
        var x = c.take_singles(search.x, problems * free)
        for o in range(m):  # small-loop(the outputs)
            var best = bo_best(info, o * starts, starts)
            if best < 0:
                raise _singular(where)
            numbers[o * (d + 2) + d] = dw(1.0)
            for k in range(free):  # small-loop(the free numbers)
                var place = k if k < d or not g.prior else d + 1
                numbers[o * (d + 2) + place] = dexp(dfrom_f32(x[best * free + k]))
            ends[o * FE_LEN + FE_STATUS] = dfrom_int(Int(info[best * MI_LEN + MI_STATUS]))
    else:
        for o in range(m):  # small-loop(the outputs)
            for k in range(d + 2):  # small-loop(the numbers that are held)
                numbers[o * (d + 2) + k] = dw(g.held[k])
            if fixed:
                numbers[o * (d + 2) + d + 1] = D64_ZERO
    # the one evaluation of what was found: a problem an output, every one asked
    f.set(W_STARTS, 1)
    f.set(W_P, m)
    f.set(W_ACT, 0)
    c.put(0, f.words.copy())
    c.put(f.at(W_TH), numbers^)
    c.put(f.at(W_E), ends^)
    var last = BoLikelihood(n, d, m)
    last.likelihood(c, f.at(W_K), f.at(W_L))
    c.run[BC_ANSWER](m, 0, 0, 80 * (d + 2), QuadArgs())
    bo_came_home()
    var told = c.take(f.at(W_E), m * FE_LEN)
    for o in range(m):  # small-loop(the outputs)
        var v = dv(told[o * FE_LEN + FE_VALUE])
        if v - v != 0.0:
            raise _singular(where)
    c.run[BC_STORE](m * model_rows(n), 0, 0, n + d + 8, QuadArgs())
    c.give(f.at(W_OUT), model_words(m, n, d), address, True, there)
    c.finish()


def _singular(where: String) -> Error:
    return Error("ValueError: " + where + ": the covariance of the training points is not positive definite: give a larger noise, or leave train_Yvar "
                 + "out so that it is fitted")
