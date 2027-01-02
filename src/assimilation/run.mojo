# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENSEMBLE KALMAN METHODS, the same on every column: the filter, its smoother, the inversion of a model, and the gradient back through each
(assimilation/pull.mojo). A driver lays the words of a call out, says its matrix products once (assimilation/table.mojo) and runs launches over them.

ONE STEP. The members x_i, i < N, are moved by the transition program, all in one launch; the noise's draws are added; their deviations from the mean are
multiplied by `inflation`. The observation program gives y_i at every member, one launch more. With R^-1/2 the symmetric inverse root of the
observations' covariance, s_i = R^-1/2 (y_i - mean y), d = R^-1/2 (observation - mean y), and the N x N matrix of the members' products
    G = (N - 1) I + S S',
every analysis is a product of the members by one N x N matrix, x_i <- sum_j W_ij x_j, whose rows sum to 1:
    'enkf'  W = I + C G^-1,   C_ij = (d + e_i - s_i) . s_j,  e_i the draws of the observations' noise, standard normal and of mean 0 over the members
    'etkf'  W = 1 w' + P,     P = ((N - 1)^-1 G)^-1/2, the symmetric transform, and w = G^-1 S d, the move of the mean
So what is solved has the size of the ensemble, whatever the state's is. With LOCALIZATION each number of the state has an analysis of its own, in which
observation k counts rho_k times, Gaspari and Cohn's taper of its distance (Hunt, Kostelich and Szunyogh 2007): rho weighs each product over the
observations, and its root the draws'. All of them are made in one launch set.

THE SMOOTHER (Evensen and van Leeuwen 2000): the W of every later step moves the members of an earlier one, so x(t) is multiplied by the product of them,
made once from the last step back.

THE INVERSION (Iglesias, Law and Stuart 2013) is the same step with a model in the observation program's place, the same observation each time, and R / h
for R: h is the step length.

THE ROOTS. A^1/2 and A^-1/2 by the coupled Newton iteration y <- y (3 I - z y) / 2, z <- (3 I - z y) z / 2 from y = A / trace A, z = I: products of matrices
alone, so a launch an iteration has a unit an element. The number of turns is known from the trace, because no eigenvalue of G is below N - 1: one number a
step comes home for it. G^-1 alone, for 'enkf', is Gauss and Jordan's elimination, a launch a pivot.

A MISSING OBSERVATION (a NaN in its row) has S = 0 and d = 0: W = I, and the members stand.

LIFETIMES: the column and the programs' sessions belong to the entry's call. State: none."""
from std.math import ceildiv
from assimilation.programs import EnsembleProgram
from assimilation.table import EnsembleTable, placed
from assimilation.words import (
    EC_CLEAN, EC_DRAW, EC_JUDGE, EC_MISFIT, EC_PEAK, EC_PRODUCT, EC_RESIDUE, EC_RIDGE, EC_ROOT_BEGIN, EC_ROOT_END, EC_SEEN, EC_SPREAD, EC_SWEEP,
    EC_TAPER, EC_TIMES, EC_TRACE, ED_LEN, EJ_AVERAGE, EJ_LEN, EJ_MEAN, EJ_SPREAD, EL_AVERAGE, EL_REST, EL_SPREAD, EM_ENKF, EM_ETKF,
    ENSEMBLE_BLIND_TURNS, EP_ONE, EP_STEP, EP_STEP_TWO, EP_TWO, ET_MOVE, ET_SIGHT,
)
from core.d64_words import dsqrt64, dv, dw
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven

#: the words of one launch set of local analyses: more of them run as consecutive ranges, which change no word
comptime _SPAN_WORDS = 1 << 24
comptime _MOST_WORDS = 1 << 33
#: the numbers one unit looks through for the largest
comptime _PEAK_RUN = 4096
#: the members' observations, whitened, may not stand so far apart that the trace of G is this many times its least eigenvalue: rounding, 1e-16 of the
#: trace, would be no smaller than a thousandth of that eigenvalue, and the iteration for the root starts from the wrong side of 0 soon after
comptime _MOST_SPREAD = 1.0e13
#: a root this far from the one asked for has not settled: the matrix is not positive definite, or nearly not
comptime _SETTLED = 1.0e-6

# ---- the constants' places, from `numbers` on
comptime _K_ONE = 0
comptime _K_LESS_ONE = 1      # N - 1
comptime _K_ROOT = 2          # its root
comptime _K_GAIN = 3          # the root of an inversion's step length; behind it, on the way back, the length and what chose it (EL_*)
comptime _K_RADIUS = 6
comptime _K_LEN = 7


struct EnsembleTask(Movable):
    """What a call asks."""

    var batch: Int         # the filters
    var steps: Int
    var size: Int          # N, the members of an ensemble
    var n: Int
    var m: Int
    var method: Int
    var inflation: Float64
    var local: Bool
    var radius: Float64
    var seed: UInt64
    var smooth: Bool
    var pulls: Bool
    var inverts: Bool      # an inversion: one row of observations, that of every step
    var x: WordGiven
    var first: WordGiven   # the first ensemble
    var shared: Bool       # one for every filter
    var r: WordGiven
    var r_wide: Bool       # a matrix, else variances
    var q: WordGiven
    var q_wide: Bool
    var args: WordGiven
    var args_rows: Int
    var args_count: Int
    var distances: WordGiven
    var given: WordGiven   # the gradient in the ensembles
    var move: EnsembleProgram
    var sight: EnsembleProgram
    # an inversion's
    var step_size: Float64  # below 0: by the misfit
    var tol: Float64
    var where: String

    def __init__(out self, where: String):
        self.batch = 1
        self.steps = 0
        self.size = 0
        self.n = 0
        self.m = 0
        self.method = EM_ENKF
        self.inflation = 1.0
        self.local = False
        self.radius = 1.0
        self.seed = UInt64(0)
        self.smooth = False
        self.pulls = False
        self.inverts = False
        self.x = WordGiven()
        self.first = WordGiven()
        self.shared = True
        self.r = WordGiven()
        self.r_wide = False
        self.q = WordGiven()
        self.q_wide = False
        self.args = WordGiven()
        self.args_rows = 1
        self.args_count = 0
        self.distances = WordGiven()
        self.given = WordGiven()
        self.move = EnsembleProgram()
        self.sight = EnsembleProgram()
        self.step_size = 1.0
        self.tol = 0.0
        self.where = where.copy()

    def decides(self) -> Bool:
        """Whether an inversion reads its misfits as it goes: to choose a length, or to end by tol."""
        return self.step_size < 0.0 or self.tol > 0.0


struct EnsembleRoom(Movable):
    """The words of a call given out so far."""

    var total: Int

    def __init__(out self):
        self.total = 0

    def take(mut self, count: Int) -> Int:
        var at = self.total
        self.total += max(count, 0)
        return at


struct EnsembleRoots(Movable):
    """The words of the coupled iteration over many matrices at once, and of its derivative along a direction."""

    var sizes: Int       # the traces
    var peak: Int
    var y: List[Int]     # two runs each: a turn's and the one's before
    var z: List[Int]
    var t: Int
    var dy: List[Int]
    var dz: List[Int]
    var dt: Int
    var side: Int        # the run the last root stands in

    def __init__(out self, mut room: EnsembleRoom, words: Int, matrices: Int, directed: Bool, most: Int):
        """For at most `words` numbers of matrices together, at most `matrices` of them or rows of one; `most` numbers at once to be looked through."""
        var more = words if directed else 0
        self.sizes = room.take(matrices)
        self.peak = room.take(1 + ceildiv(most, _PEAK_RUN))
        self.y = [room.take(words), room.take(words)]
        self.z = [room.take(words), room.take(words)]
        self.t = room.take(words)
        self.dy = [room.take(more), room.take(more)]
        self.dz = [room.take(more), room.take(more)]
        self.dt = room.take(more)
        self.side = 0

    def begin[C: WordColumn](self, mut c: C, src: Int, count: Int, size: Int) raises:
        """The traces of `count` matrices of `size` rows at `src`."""
        c.run[EC_TRACE](count, 0, 0, 2 * size, QuadArgs(src, size, self.sizes))

    def largest[C: WordColumn](self, mut c: C, at: Int, count: Int) raises -> Float64:
        """The largest of `count` numbers, on the host: one number comes home. More than a run of them are looked through side by side first."""
        var runs = ceildiv(count, _PEAK_RUN)
        var src = at
        if runs > 1:
            src = self.peak + 1
            c.run[EC_PEAK](runs, 0, 0, 2 * _PEAK_RUN, QuadArgs(at, count, src, _PEAK_RUN))
        var left = runs if runs > 1 else count
        c.run[EC_PEAK](1, 0, 0, 2 * left, QuadArgs(src, left, self.peak, left))
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            lent_home_counted()
        var told = c.take(self.peak, 1)
        return dv(told[0])

    def turns[C: WordColumn](self, mut c: C, count: Int, least: Float64, where: String) raises -> Int:
        """The turns after which every eigenvalue has settled, none of which is below `least`: the smallest starts at least / trace and goes from e to
        e (3 - e)^2 / 4 a turn. Numbers that are not finite take one: the answer is then not finite either."""
        var size = self.largest[C](c, self.sizes, count)
        if not (size < 1.0e300):
            return 1
        if size > _MOST_SPREAD * least:
            raise Error("ValueError: " + where + ": the members' observations stand more than a million of the noise's standard deviations apart, too far for "
                        + "the transform of method='etkf' in float64: give a larger observation_covariance, or method='enkf'")
        var e = least / size
        var made = 1
        while 1.0 - e > 1.0e-9:  # small-loop(the turns: about twenty, forty-five at the most spread)
            e = e * (3.0 - e) * (3.0 - e) / 4.0
            made += 1
        return made

    def turn[C: WordColumn](mut self, mut c: C, src: Int, count: Int, size: Int, turns: Int, direction: Int) raises:
        """The iteration over the matrices whose traces `begin` made; `direction` (-1: none): the derivative along the matrices there too."""
        var directed = direction >= 0
        var units = count * size * size
        self.side = 0
        var begun = QuadArgs(src, size, self.sizes, self.y[0], self.z[0], direction, self.dy[0], self.dz[0])
        if directed:
            c.run[EC_ROOT_BEGIN, 1](units, 0, 0, 16, begun)
        else:
            c.run[EC_ROOT_BEGIN](units, 0, 0, 12, begun)
        for _ in range(turns):  # driver-loop: over the turns, each of which needs the one before it
            var y = self.y[self.side]
            var z = self.z[self.side]
            var other = 1 - self.side
            c.run[EC_PRODUCT, EP_STEP](units, 0, 0, 2 * size + 8, QuadArgs(self.t, z, y, 0, 0, size))
            if directed:
                var dy = self.dy[self.side]
                var dz = self.dz[self.side]
                c.run[EC_PRODUCT, EP_STEP_TWO](units, 0, 0, 4 * size + 8, QuadArgs(self.dt, dz, y, z, dy, size))
                c.run[EC_PRODUCT, EP_TWO](units, 0, 0, 4 * size + 8, QuadArgs(self.dy[other], dy, self.t, y, self.dt, size))
                c.run[EC_PRODUCT, EP_TWO](units, 0, 0, 4 * size + 8, QuadArgs(self.dz[other], self.dt, z, self.t, dz, size))
            c.run[EC_PRODUCT, EP_ONE](units, 0, 0, 2 * size + 8, QuadArgs(self.y[other], y, self.t, 0, 0, size))
            c.run[EC_PRODUCT, EP_ONE](units, 0, 0, 2 * size + 8, QuadArgs(self.z[other], self.t, z, 0, 0, size))
            self.side = other

    def give[C: WordColumn, ROOT: Int](self, mut c: C, count: Int, size: Int, factor: Int, to: Int, derivative: Bool) raises:
        """The roots (ROOT 1) or the inverse roots, or the derivative along the direction, times the number at `factor`."""
        var src: Int
        if derivative:
            src = self.dy[self.side] if ROOT == 1 else self.dz[self.side]
        else:
            src = self.y[self.side] if ROOT == 1 else self.z[self.side]
        c.run[EC_ROOT_END, ROOT](count * size * size, 0, 0, 24, QuadArgs(src, size, self.sizes, to, factor))

    def of_covariance[C: WordColumn, ROOT: Int](mut self, mut c: C, src: Int, size: Int, to: Int, factor: Int, pulls: Bool, name: String, where: String) raises:
        """The root of one covariance (ROOT 1), or its inverse root, times the number at `factor`; it must settle. A root that a gradient goes back
        through (`pulls`) has to have an inverse: at the eigenvalue 0 it has no derivative, and the derivative of the iteration is then a number that
        means nothing."""
        self.begin[C](c, src, 1, size)
        self.turn[C](c, src, 1, size, ENSEMBLE_BLIND_TURNS, -1)
        var rows = self.t  # (the turns' own words, which are free now)
        var half = ROOT == 1 and not pulls
        if half:
            c.run[EC_RESIDUE](size, 0, 0, 2 * size * size, QuadArgs(self.y[self.side], src, size, self.sizes, rows))
        else:
            c.run[EC_RESIDUE, 1](size, 0, 0, 2 * size * size, QuadArgs(self.y[self.side], self.z[self.side], size, 0, rows))
        if not (self.largest[C](c, rows, size) < _SETTLED):
            raise Error("ValueError: " + where + ": " + name + " must be a covariance matrix, symmetric and positive "
                        + ("semidefinite" if half else "definite"))
        self.give[C, ROOT](c, 1, size, factor, to, False)


struct EnsembleRun(Movable):
    """A call's words and its steps."""

    var task: EnsembleTask
    var table: EnsembleTable
    var room: EnsembleRoom
    var roots: EnsembleRoots
    var groups: Int       # the local analyses of a filter: 1, or n
    var span: Int         # those of one launch set
    var slots: Int        # the steps whose ensembles are kept
    var numbers: Int
    var seen: Int         # the observations as they were given
    var first: Int
    var history: Int
    var args: Int
    var cov_r: Int
    var white: Int        # R^-1/2
    var cov_q: Int
    var push: Int         # Q^1/2
    var given_r: Int
    var given_q: Int
    var distances: Int
    var rho: Int
    var rho_roots: Int
    var xp: Int
    var xm: Int
    var xf: Int
    var z: Int
    var zm: Int
    var live: Int
    var clean: Int
    var yv: Int
    var ym: Int
    var s: Int
    var r: Int
    var st: Int
    var dt: Int
    var e: Int
    var em: Int
    var d0: Int
    var g: List[Int]      # G, and the run the elimination ends in
    var held: Int         # G^-1, where 'enkf' left it
    var p: Int
    var cross: Int        # C, or the vector S d
    var half: Int
    var move: Int         # w
    var w: Int
    var later: Int        # the products of the later steps' W
    var smoothed: Int
    var means: Int
    var misfits: Int
    var judged: Int
    var beside: Int
    # the rows of the table
    var t_even_r: Int
    var t_even_q: Int
    var t_start: Int
    var t_stay: Int
    var t_zm: Int
    var t_zc: Int
    var t_noise: Int
    var t_xm: Int
    var t_xf: Int
    var t_ym: Int
    var t_s: Int
    var t_r: Int
    var t_st: Int
    var t_dt: Int
    var t_em: Int
    var t_ec: Int
    var t_d0: Int
    var t_c: Int
    var t_ce: Int
    var t_g: Int
    var t_cv: Int
    var t_h1: Int
    var t_wm: Int
    var t_w: Int
    var t_up: Int
    var t_means: Int
    var t_last: Int
    var t_xs: Int
    var t_smeans: Int
    var t_blank: Int

    def __init__(out self, var task: EnsembleTask):
        self.table = EnsembleTable()
        self.room = EnsembleRoom()
        ref t = task
        var B = t.batch
        var N = t.size
        var n = t.n
        var m = t.m
        var N2 = N * N
        self.groups = n if t.local else 1
        self.span = self.groups if t.smooth else max(1, min(self.groups, _SPAN_WORDS // (B * N2)))
        self.slots = t.steps if (t.pulls or not t.inverts) else 2
        var Q = self.span * B
        var etkf = t.method == EM_ETKF
        var seen_rows = 1 if t.inverts else t.steps
        self.numbers = self.room.take(_K_LEN)
        self.seen = self.room.take(B * seen_rows * m)
        self.first = self.room.take((1 if t.shared else B) * N * n)
        self.history = self.room.take(B * self.slots * N * n)
        self.args = self.room.take(t.args_rows * t.args_count)
        self.given_r = self.room.take(m * m if t.r_wide else 0)
        self.cov_r = self.room.take(m * m if t.r_wide else m)
        self.white = self.room.take(m * m if t.r_wide else m)
        var moved = t.q.address != 0
        self.given_q = self.room.take(n * n if t.q_wide else 0)
        self.cov_q = self.room.take((n * n if t.q_wide else n) if moved else 0)
        self.push = self.room.take((n * n if t.q_wide else n) if moved else 0)
        self.distances = self.room.take(n * m if t.local else 0)
        self.rho = self.room.take(n * m if t.local else 0)
        self.rho_roots = self.room.take(n * m if t.local else 0)
        self.xp = self.room.take(B * N * n)
        self.xm = self.room.take(B * n)
        self.xf = self.room.take(B * N * n) if t.inflation != 1.0 else self.xp
        self.z = self.room.take(B * N * n if moved else 0)
        self.zm = self.room.take(B * n if moved else 0)
        self.live = self.room.take(B)
        self.clean = self.room.take(B * m)
        self.yv = self.room.take(B * N * m)
        self.ym = self.room.take(B * m)
        self.s = self.room.take(B * N * m)
        self.r = self.room.take(B * m)
        self.st = self.room.take(B * N * m)
        self.dt = self.room.take(B * m)
        self.e = self.room.take(0 if etkf else B * N * m)
        self.em = self.room.take(0 if etkf else B * m)
        self.d0 = self.room.take(0 if etkf else B * N * m)
        self.g = [self.room.take(Q * N2), self.room.take(0 if etkf else Q * N2)]
        self.held = self.g[0]
        self.p = self.room.take(Q * N2 if etkf else 0)
        self.cross = self.room.take(Q * N if etkf else Q * N2)
        self.half = self.room.take(Q * N if etkf else 0)
        self.move = self.room.take(Q * N if etkf else 0)
        self.w = self.room.take(Q * N2 * (t.steps if t.smooth else 1))
        self.later = self.room.take((t.steps if t.pulls else 2) * Q * N2 if t.smooth else 0)
        self.smoothed = self.room.take(B * t.steps * N * n if t.smooth else 0)
        self.means = self.room.take(B * (1 if t.inverts else t.steps) * n)
        self.misfits = self.room.take(N + 1 if t.inverts else 0)  # (the members', and the mean's)
        self.judged = self.room.take(EJ_LEN * (1 if t.decides() else t.steps) if t.inverts else 0)
        self.beside = self.room.take(max(t.move.room(B * N), t.sight.room(B * N)))
        # (the largest matrices whose roots are taken: the analyses', R's and Q's)
        var words = Q * N2 if etkf else 0
        var matrices = max(Q, 1)
        if t.r_wide:
            words = max(words, m * m)
            matrices = max(matrices, m)
        if t.q_wide:
            words = max(words, n * n)
            matrices = max(matrices, n)
        self.roots = EnsembleRoots(self.room, words, matrices, t.pulls, max(matrices, max(n, m)))
        self.task = task^
        self.t_even_r = -1
        self.t_even_q = -1
        self.t_start = -1
        self.t_stay = -1
        self.t_zm = -1
        self.t_zc = -1
        self.t_noise = -1
        self.t_xm = -1
        self.t_xf = -1
        self.t_ym = -1
        self.t_s = -1
        self.t_r = -1
        self.t_st = -1
        self.t_dt = -1
        self.t_em = -1
        self.t_ec = -1
        self.t_d0 = -1
        self.t_c = -1
        self.t_ce = -1
        self.t_g = -1
        self.t_cv = -1
        self.t_h1 = -1
        self.t_wm = -1
        self.t_w = -1
        self.t_up = -1
        self.t_means = -1
        self.t_last = -1
        self.t_xs = -1
        self.t_smeans = -1
        self.t_blank = -1
        self._rows()

    # ---------------------------------------------------------------- the rows
    def _rows(mut self):
        """Every product, mean and mix of the way forward. The axes of a local analysis: the analyses of the launch first, then the filters."""
        ref t = self.task
        var B = t.batch
        var N = t.size
        var n = t.n
        var m = t.m
        var N2 = N * N
        var each = B * N2                  # from a local analysis' matrices to the next one's
        var apart = self.slots * N * n     # from a filter's history to the next one's
        var none = List[Int]()
        var one = placed(self.numbers + _K_ONE)
        var share = 1.0 / Float64(N)
        if t.r_wide:
            self.t_even_r = self.table.mix([1, 1, m, m], placed(self.cov_r, 0, 0, m, 1), placed(self.given_r, 0, 0, m, 1), 0.5,
                                           placed(self.given_r, 0, 0, 1, m), 0.5, none, 0.0)
        if t.q_wide:
            self.t_even_q = self.table.mix([1, 1, n, n], placed(self.cov_q, 0, 0, n, 1), placed(self.given_q, 0, 0, n, 1), 0.5,
                                           placed(self.given_q, 0, 0, 1, n), 0.5, none, 0.0)
        # ---- the state before its observation
        var state = placed(self.xp, 0, N * n, n, 1)
        self.t_start = self.table.mix([1, B, N, n], state, placed(self.first, 0, 0 if t.shared else N * n, n, 1), 1.0, none, 0.0, none, 0.0)
        self.t_stay = self.table.mix([1, B, N, n], state, placed(self.history, 0, apart, n, 1), 1.0, none, 0.0, none, 0.0)
        if t.q.address != 0:
            self.t_zm = self.table.sum([1, 1, B, n, N, 1], placed(self.zm, 0, 0, n, 1), placed(self.z, 0, 0, N * n, 1, n), one, share)
            self.t_zc = self.table.mix([1, B, N, n], placed(self.z, 0, N * n, n, 1), placed(self.z, 0, N * n, n, 1), 1.0, placed(self.zm, 0, n, 0, 1),
                                       -1.0, none, 0.0)
            if t.q_wide:
                self.t_noise = self.table.sum([1, B, N, n, n, 1], state, placed(self.z, 0, N * n, n, 0, 1), placed(self.push, 0, 0, 0, 1, n), 1.0, True)
            else:
                self.t_noise = self.table.sum([1, B, N, n, 1, 1], state, placed(self.z, 0, N * n, n, 1), placed(self.push, 0, 0, 0, 1), 1.0, True)
        if t.inflation != 1.0:
            self.t_xm = self.table.sum([1, 1, B, n, N, 1], placed(self.xm, 0, 0, n, 1), placed(self.xp, 0, 0, N * n, 1, n), one, share)
            self.t_xf = self.table.mix([1, B, N, n], placed(self.xf, 0, N * n, n, 1), state, t.inflation, placed(self.xm, 0, n, 0, 1),
                                       1.0 - t.inflation, none, 0.0)
        # ---- the observations, whitened
        var whole = m if t.r_wide else 1
        self.t_ym = self.table.sum([1, 1, B, m, N, 1], placed(self.ym, 0, 0, m, 1), placed(self.yv, 0, 0, N * m, 1, m), one, share)
        self.t_s = self.table.mix([1, B, N, m], placed(self.s, 0, N * m, m, 1), placed(self.yv, 0, N * m, m, 1), 1.0, placed(self.ym, 0, m, 0, 1), -1.0,
                                  none, 0.0)
        self.t_r = self.table.mix([1, 1, B, m], placed(self.r, 0, 0, m, 1), placed(self.clean, 0, 0, m, 1), 1.0, placed(self.ym, 0, 0, m, 1), -1.0,
                                  none, 0.0)
        self.t_st = self.whitened(self.s, self.st, whole, N, False)
        self.t_dt = self.whitened(self.r, self.dt, whole, 1, False)
        # ---- the analyses
        var mine = placed(self.st, 0, N * m, m, 0, 0, 1)
        var theirs = placed(self.st, 0, N * m, 0, m, 0, 1)
        var weight = placed(self.rho, m, 0, 0, 0, 0, 1, m) if t.local else List[Int]()
        self.t_g = self.table.weighed([0, B, N, N, 1, m], placed(self.g[0], each, N2, N, 1), mine, theirs, weight)
        if t.method == EM_ETKF:
            var line = placed(self.rho, 0, m, 0, 0, 0, 1, m) if t.local else List[Int]()
            self.t_cv = self.table.weighed([1, 0, B, N, 1, m], placed(self.cross, 0, B * N, N, 1), placed(self.st, 0, 0, N * m, m, 0, 1),
                                           placed(self.dt, 0, 0, m, 0, 0, 1), line)
            self.t_h1 = self.transformed(self.cross, self.half, 1.0)
            self.t_wm = self.transformed(self.half, self.move, 1.0 / Float64(N - 1))
            self.t_w = self.table.mix([0, B, N, N], placed(self.w, each, N2, N, 1), placed(self.p, each, N2, N, 1), 1.0,
                                      placed(self.move, B * N, N, 0, 1), 1.0, none, 0.0)
        else:
            self.t_em = self.table.sum([1, 1, B, m, N, 1], placed(self.em, 0, 0, m, 1), placed(self.e, 0, 0, N * m, 1, m), one, share)
            var draws = placed(self.e, 0, N * m, m, 1)
            self.t_ec = self.table.mix([1, B, N, m], draws, draws, 1.0, placed(self.em, 0, m, 0, 1), -1.0, none, 0.0)
            # (a local analysis weighs the draws by rho's root, apart; the one analysis takes them with the rest)
            var beside = none.copy() if t.local else draws.copy()
            self.t_d0 = self.table.mix([1, B, N, m], placed(self.d0, 0, N * m, m, 1), placed(self.dt, 0, m, 0, 1), 1.0, placed(self.st, 0, N * m, m, 1),
                                       -1.0, beside, 1.0)
            var to = placed(self.cross, each, N2, N, 1)
            self.t_c = self.table.weighed([0, B, N, N, 1, m], to, placed(self.d0, 0, N * m, m, 0, 0, 1), theirs, weight)
            if t.local:
                self.t_ce = self.table.weighed([0, B, N, N, 1, m], to, placed(self.e, 0, N * m, m, 0, 0, 1), theirs,
                                               placed(self.rho_roots, m, 0, 0, 0, 0, 1, m), True)
        # ---- the members moved: a number of the state by its own analysis, or all of them by the one
        self.t_up = self.moved(self.w, self.xf, N * n, self.history)
        if t.inverts:
            self.t_last = self.table.sum([1, 1, 1, n, N, 1], placed(self.means, 0, 0, 0, 1), placed(self.history, 0, 0, 0, 1, n), one, share)
        else:
            self.t_means = self.table.sum([1, B, t.steps, n, N, 1], placed(self.means, 0, t.steps * n, n, 1),
                                          placed(self.history, 0, apart, N * n, 1, n), one, share)
        if t.smooth:
            self.t_blank = self.table.mix([0, B, N, N], placed(self.later, each, N2, N, 1), none, 0.0, none, 0.0, none, 0.0)
            self.t_xs = self.moved(self.later, self.history, apart, self.smoothed)
            self.t_smeans = self.table.sum([1, B, t.steps, n, N, 1], placed(self.means, 0, t.steps * n, n, 1),
                                           placed(self.smoothed, 0, apart, N * n, 1, n), one, share)

    def whitened(mut self, src: Int, dst: Int, whole: Int, rows: Int, keep: Bool) -> Int:
        """dst = src R^-1/2 of each filter's `rows` rows, 0 for a missing observation."""
        var B = self.task.batch
        var m = self.task.m
        var live = placed(self.live, 0, 1)
        if whole > 1:
            return self.table.weighed([1, B, rows, m, m, 1], placed(dst, 0, rows * m, m, 1), placed(src, 0, rows * m, m, 0, 1),
                                      placed(self.white, 0, 0, 0, 1, m), live, keep)
        return self.table.weighed([1, B, rows, m, 1, 1], placed(dst, 0, rows * m, m, 1), placed(src, 0, rows * m, m, 1), placed(self.white, 0, 0, 0, 1),
                                  live, keep)

    def transformed(mut self, src: Int, dst: Int, scale: Float64) -> Int:
        """dst = scale P src, a vector of N numbers an analysis."""
        var B = self.task.batch
        var N = self.task.size
        return self.table.sum([1, 0, B, N, N, 1], placed(dst, 0, B * N, N, 1), placed(self.p, 0, B * N * N, N * N, N, 1),
                              placed(src, 0, B * N, N, 0, 1), scale)

    def moved(mut self, by: Int, src: Int, src_apart: Int, dst: Int) -> Int:
        """dst = W src over the members; `src_apart` from a filter's first word to the next one's. dst is a history."""
        var B = self.task.batch
        var N = self.task.size
        var n = self.task.n
        var local = self.task.local
        return self.table.sum([B, N, 1, 0 if local else n, N, 1], placed(dst, self.slots * N * n, n, 0, 1, 0, 0, 1),
                              placed(by, N * N, N, 0, B * N * N if local else 0, 1), placed(src, src_apart, 0, 0, 1, n, 0, 1))

    # ---------------------------------------------------------------- the beginning
    def words(mut self) raises -> Int:
        """The words of the call, the table's among them, after its last row."""
        self.table.at = self.room.take(ED_LEN * len(self.table.kinds))
        if self.room.total > _MOST_WORDS:
            raise Error("ValueError: " + self.task.where + ": the call holds " + String(self.room.total) + " numbers, more than 8589934592: take fewer "
                        + "members, or steps, or a call each")
        return self.room.total

    def begin[C: WordColumn](mut self, mut c: C) raises:
        """The arrays on the column, the programs, the roots of the two covariances and the taper."""
        ref t = self.task
        var plans = List[UInt64]()
        t.move.put(plans)
        t.sight.put(plans)
        if len(plans) > 0:
            c.programs(plans^, List[Float32]())
        var less = Float64(t.size - 1)
        var gain = dsqrt64(t.step_size) if t.inverts and t.step_size > 0.0 else 1.0
        c.put(self.numbers, [dw(1.0), dw(less), dw(dsqrt64(less)), dw(gain), dw(0.0), dw(0.0), dw(t.radius)])
        c.put(self.table.at, self.table.words.copy())
        c.load(self.seen, t.x.address, t.batch * (1 if t.inverts else t.steps) * t.m, True, t.x.there)
        c.load(self.first, t.first.address, (1 if t.shared else t.batch) * t.size * t.n, True, t.first.there)
        c.load(self.args, t.args.address, t.args_rows * t.args_count, True, t.args.there)
        t.move.open(t.batch * t.size, self.beside, t.where)
        t.sight.open(t.batch * t.size, self.beside, t.where)
        if t.r_wide:
            c.load(self.given_r, t.r.address, t.m * t.m, True, t.r.there)
            self.table.run(c, self.t_even_r)
            self._root_of[C, 0](c, self.cov_r, t.m, self.white, String("observation_covariance"))
        else:
            c.load(self.cov_r, t.r.address, t.m, True, t.r.there)
            c.run[EC_SPREAD, 1](t.m, 0, 0, 16, QuadArgs(self.cov_r, self.white))
            if not (self.roots.largest[C](c, self.white, t.m) < 1.0e300):  # (1 / sqrt of a 0 or of a negative number)
                raise Error("ValueError: " + t.where + ": observation_covariance holds variances, which must be positive")
        if t.q_wide:
            c.load(self.given_q, t.q.address, t.n * t.n, True, t.q.there)
            self.table.run(c, self.t_even_q)
            self._root_of[C, 1](c, self.cov_q, t.n, self.push, String("transition_covariance"))
        elif t.q.address != 0:
            c.load(self.cov_q, t.q.address, t.n, True, t.q.there)
            c.run[EC_SPREAD](t.n, 0, 0, 12, QuadArgs(self.cov_q, self.push))
            if not (self.roots.largest[C](c, self.push, t.n) < 1.0e300):
                raise Error("ValueError: " + t.where + ": transition_covariance holds variances, which must not be negative")
        if t.local:
            c.load(self.distances, t.distances.address, t.n * t.m, True, t.distances.there)
            c.run[EC_TAPER](t.n * t.m, 0, 0, 30, QuadArgs(self.distances, self.numbers + _K_RADIUS, self.rho, self.rho_roots))

    def _root_of[C: WordColumn, ROOT: Int](mut self, mut c: C, src: Int, size: Int, to: Int, name: String) raises:
        """The root of one covariance, or its inverse root."""
        self.roots.of_covariance[C, ROOT](c, src, size, to, self.numbers + _K_ONE, self.task.pulls, name, self.task.where)

    # ---------------------------------------------------------------- a step
    def slot(self, t: Int) -> Int:
        """Where the ensembles of step t stand in a filter's history."""
        return (t % self.slots) * self.task.size * self.task.n

    def args_at(self, t: Int) -> Int:
        """The numbers of args at step t; the last row stands past the end."""
        return self.args + min(t, self.task.args_rows - 1) * self.task.args_count

    def _draw[C: WordColumn](self, mut c: C, to: Int, wide: Int, kind: UInt32, t: Int, factor: Int) raises:
        c.run[EC_DRAW](self.task.batch * self.task.size * wide, 0, 0, 60,
                       QuadArgs(to, self.task.size, wide, Int(kind) + t, Int(self.task.seed & 0xFFFFFFFF), Int(self.task.seed >> 32), factor))

    def forecast[C: WordColumn](self, mut c: C, t: Int) raises:
        """The members before the observation of step t, at xf."""
        ref k = self.task
        if t == 0:
            self.table.run(c, self.t_start)
        elif k.move.given:
            k.move.value[C](c, k.batch * k.size, self.history + self.slot(t - 1), self.slots * k.size * k.n, k.size, self.args_at(t - 1), self.xp)
        else:
            self.table.run(c, self.t_stay, sa=self.slot(t - 1))
        if t > 0 and k.q.address != 0:
            self._draw[C](c, self.z, k.n, ET_MOVE, t, -1)
            self.table.run(c, self.t_zm)
            self.table.run(c, self.t_zc)
            self.table.run(c, self.t_noise)
        self.table.run(c, self.t_xm)
        self.table.run(c, self.t_xf)

    def observe[C: WordColumn](self, mut c: C, t: Int) raises:
        """The members' observations whitened about their mean, at st, and the observation's own, at dt."""
        ref k = self.task
        var apart = k.m if k.inverts else k.steps * k.m
        var at = self.seen + (0 if k.inverts else t * k.m)
        c.run[EC_SEEN](k.batch, 0, 0, 2 * k.m, QuadArgs(at, apart, k.m, self.live))
        c.run[EC_CLEAN](k.batch * k.m, 0, 0, 4, QuadArgs(at, apart, k.m, self.clean))
        k.sight.value[C](c, k.batch * k.size, self.xf, k.size * k.n, k.size, self.args_at(t), self.yv)
        self.table.run(c, self.t_ym)
        self.table.run(c, self.t_s)
        self.table.run(c, self.t_r)
        self.table.run(c, self.t_st)
        self.table.run(c, self.t_dt)

    def gained[C: WordColumn](self, mut c: C, x: Int, d: Int) raises:
        """An inversion's step length taken into the whitened numbers of the members, at x, and of the observation, at d."""
        ref k = self.task
        c.run[EC_TIMES](k.batch * k.size * k.m, 0, 0, 2, QuadArgs(x, self.numbers + _K_GAIN))
        c.run[EC_TIMES](k.batch * k.m, 0, 0, 2, QuadArgs(d, self.numbers + _K_GAIN))

    def gain_place(self) -> Int:
        return self.numbers + _K_GAIN

    def lengthen[C: WordColumn](self, mut c: C, length: Float64, chosen: Int) raises:
        """A step's length as it was chosen, for the way back: its root, itself, and by what (EL_*)."""
        c.put(self.gain_place(), [dw(dsqrt64(length)), dw(length), UInt64(chosen)])

    def perturb[C: WordColumn](self, mut c: C, t: Int) raises:
        """'enkf': the draws of the observations' noise, and what each member sees of the observation."""
        if self.task.method == EM_ETKF:
            return
        self._draw[C](c, self.e, self.task.m, ET_SIGHT, t, self.live)
        self.table.run(c, self.t_em)
        self.table.run(c, self.t_ec)
        self.table.run(c, self.t_d0)

    def weight_place(self, t: Int) -> Int:
        """Where W of step t stands: each step's own for the smoother."""
        return self.w + (t * self.span * self.task.batch * self.task.size * self.task.size if self.task.smooth else 0)

    def weigh[C: WordColumn](mut self, mut c: C, t: Int, first: Int, count: Int, direction: Int) raises:
        """W of `count` local analyses from `first` on. `direction`: the matrices along which the derivative of G's inverse root is asked too."""
        ref k = self.task
        var N = k.size
        var Q = count * k.batch
        var units = Q * N * N
        var less = self.numbers + _K_LESS_ONE
        self.table.run(c, self.t_g, first, count)
        c.run[EC_RIDGE](Q * N, 0, 0, 4, QuadArgs(self.g[0], N, less))
        if k.method == EM_ETKF:
            self.roots.begin[C](c, self.g[0], Q, N)
            var turns = self.roots.turns[C](c, Q, Float64(N - 1), k.where)
            self.roots.turn[C](c, self.g[0], Q, N, turns, direction)
            self.roots.give[C, 0](c, Q, N, self.numbers + _K_ROOT, self.p, False)
            self.table.run(c, self.t_cv, first, count)
            self.table.run(c, self.t_h1, first, count)
            self.table.run(c, self.t_wm, first, count)
            self.table.run(c, self.t_w, first, count, self.weight_place(t) - self.w)
            return
        for pivot in range(N):  # driver-loop: over the pivots, each of which needs the one before it
            c.run[EC_SWEEP](units, 0, 0, 12, QuadArgs(self.g[pivot % 2], self.g[1 - pivot % 2], N, pivot))
        self.held = self.g[N % 2]
        self.table.run(c, self.t_c, first, count)
        self.table.run(c, self.t_ce, first, count)
        c.run[EC_PRODUCT, EP_ONE](units, 0, 0, 2 * N + 8, QuadArgs(self.weight_place(t), self.cross, self.held, 0, 0, N))
        c.run[EC_RIDGE](Q * N, 0, 0, 4, QuadArgs(self.weight_place(t), N, self.numbers + _K_ONE))

    def analyse[C: WordColumn](mut self, mut c: C, t: Int) raises:
        """The members after the observation of step t, into the history."""
        var first = 0
        while first < self.groups:  # driver-loop: over the ranges of local analyses (one unless they hold very many words)
            var count = min(self.span, self.groups - first)
            self.weigh[C](c, t, first, count, -1)
            self.table.run(c, self.t_up, first, count, self.slot(t), self.weight_place(t) - self.w)
            first += count

    # ---------------------------------------------------------------- the methods
    def filter[C: WordColumn](mut self, mut c: C) raises:
        for t in range(self.task.steps):  # driver-loop: over the steps, each of which starts from the one before it
            self.forecast[C](c, t)
            self.observe[C](c, t)
            self.perturb[C](c, t)
            self.analyse[C](c, t)
        self.table.run(c, self.t_means)

    def later_place(self, t: Int) -> Int:
        """Where the product of the W behind step t stands."""
        var kept = t if self.task.pulls else t % 2
        return self.later + kept * self.span * self.task.batch * self.task.size * self.task.size

    def look_back[C: WordColumn](mut self, mut c: C) raises:
        """The smoother's ensembles, after `filter`."""
        ref k = self.task
        var N = k.size
        var Q = self.span * k.batch
        var last = k.steps - 1
        # (nothing moves the last step's members: I)
        self.table.run(c, self.t_blank, 0, self.groups, self.later_place(last) - self.later)
        c.run[EC_RIDGE](Q * N, 0, 0, 4, QuadArgs(self.later_place(last), N, self.numbers + _K_ONE))
        self.table.run(c, self.t_xs, 0, self.groups, self.slot(last), self.later_place(last) - self.later, self.slot(last))
        for back in range(1, k.steps):  # driver-loop: over the steps from the last, each of which needs the one after it
            var t = last - back
            c.run[EC_PRODUCT, EP_ONE](Q * N * N, 0, 0, 2 * N + 8,
                                      QuadArgs(self.later_place(t), self.later_place(t + 1), self.weight_place(t + 1), 0, 0, N))
            self.table.run(c, self.t_xs, 0, self.groups, self.slot(t), self.later_place(t) - self.later, self.slot(t))
        self.table.run(c, self.t_smeans)

    def close(mut self):
        """The programs' sessions ended, after the column's last wait."""
        self.task.move.close()
        self.task.sight.close()


# ---------------------------------------------------------------- the inversion


struct EnsembleInversion(Movable):
    """What an inversion did: its steps, the misfit before each, the sum of their lengths, and why it ended (0 max_iter reached or the time 1 by the
    misfit's steps, 1 max_iter reached before it, 2 the misfit is at tol)."""

    var steps: Int
    var misfits: List[Float64]
    var time: Float64
    var status: Int
    var lengths: List[Float64]  # the steps' own, and what chose each (EL_*): those the misfits chose
    var chosen: List[Int]

    def __init__(out self):
        self.steps = 0
        self.misfits = List[Float64]()
        self.time = 0.0
        self.status = 0
        self.lengths = List[Float64]()
        self.chosen = List[Int]()


def ensemble_judge_step[C: WordColumn](run: EnsembleRun, mut c: C, to: Int) raises:
    """The members' misfits of the step whose whitened numbers stand, at run.misfits, and their EJ_* words, at `to`."""
    var N = run.task.size
    var m = run.task.m
    c.run[EC_MISFIT](N + 1, 0, 0, 4 * m, QuadArgs(run.st, run.dt, m, run.misfits, N))
    c.run[EC_JUDGE](1, 0, 0, 4 * N, QuadArgs(run.misfits, N, 0, m, to))


def ensemble_told[C: WordColumn](run: EnsembleRun, mut c: C, count: Int) raises -> List[Float64]:
    """The EJ_* words of `count` steps, on the host."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()
    var words = c.take(run.judged, count * EJ_LEN)
    var numbers = List[Float64](capacity=count * EJ_LEN)
    for k in range(count * EJ_LEN):  # small-loop(three numbers a step)
        numbers.append(dv(words[k]))
    return numbers^


def ensemble_invert[C: WordColumn](mut run: EnsembleRun, mut c: C) raises -> EnsembleInversion:
    """The iterations; the last ensemble then stands at `ensemble_last`. Where the misfits choose a length, or tol ends the iterations, three numbers an
    iteration come home, for the host says which launches there are; else the record of the misfits comes home once, at the end."""
    var made = EnsembleInversion()
    var by_misfit = run.task.step_size < 0.0
    var decides = run.task.decides()
    for t in range(run.task.steps):  # driver-loop: over the iterations, each of which starts from the one before it
        run.forecast[C](c, t)
        run.observe[C](c, t)
        if decides or not run.task.pulls:  # (a gradient of steps whose lengths were given asks for no misfit)
            ensemble_judge_step[C](run, c, run.judged + (0 if decides else t * EJ_LEN))
        var length = run.task.step_size
        if decides:
            var told = ensemble_told[C](run, c, 1)
            made.misfits.append(told[EJ_MEAN])
            if run.task.tol > 0.0 and told[EJ_MEAN] <= run.task.tol:
                made.status = 2
                return made^
            if by_misfit:
                var left = 1.0 - made.time
                length = ensemble_length(told[EJ_AVERAGE], told[EJ_SPREAD], run.task.m, left)
                made.lengths.append(length)
                made.chosen.append(ensemble_chosen(told[EJ_AVERAGE], told[EJ_SPREAD], run.task.m, left))
                c.put(run.numbers + _K_GAIN, List[UInt64](length=1, fill=dw(dsqrt64(length))))
        run.gained[C](c, run.st, run.dt)
        run.perturb[C](c, t)
        run.analyse[C](c, t)
        made.steps += 1
        made.time += length
        if by_misfit and made.time >= 1.0:
            return made^
    made.status = 1 if by_misfit else 0
    if not decides and not run.task.pulls:
        var told = ensemble_told[C](run, c, run.task.steps)
        for t in range(run.task.steps):  # small-loop(the record of the iterations)
            made.misfits.append(told[t * EJ_LEN + EJ_MEAN])
    return made^


def ensemble_length(average: Float64, spread: Float64, m: Int, left: Float64) -> Float64:
    """The data misfit controller's step (Iglesias and Yang 2021): min(max(m / (2 average), sqrt(m / (2 variance))), what is left to the time 1). Misfits of 0,
    or that are not finite, take what is left."""
    var half = Float64(m) / 2.0
    var made = left
    if average > 0.0 and spread > 0.0:
        made = max(half / average, dsqrt64(half / spread))
    return made if made < left else left


def ensemble_chosen(average: Float64, spread: Float64, m: Int, left: Float64) -> Int:
    """Which of its three forms `ensemble_length` answered (EL_*): what the length moves with."""
    var half = Float64(m) / 2.0
    if not (average > 0.0 and spread > 0.0) or not (ensemble_length(average, spread, m, left) < left):
        return EL_REST
    return EL_AVERAGE if half / average >= dsqrt64(half / spread) else EL_SPREAD


def ensemble_last(run: EnsembleRun, steps: Int) -> Int:
    """Where the ensemble after `steps` iterations stands: the first one's after none."""
    return run.first if steps == 0 else run.history + run.slot(steps - 1)
