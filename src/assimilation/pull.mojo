# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT BACK THROUGH THE ENSEMBLE KALMAN METHODS: of a number whose gradient in the ensembles is given, those in the observations, the first
ensemble, args and the two covariances, the draws held. The steps are run once forward and their ensembles kept; then, from the last step back, a step is
made again from the ensemble before it (assimilation/run.mojo) and its products are taken backward.

ONE STEP, x' = W x. With a bar for the gradient in a matrix and S, d, C, P, w as in assimilation/run.mojo:
    bar x  = W' bar x',      bar W = bar x' x'
    'enkf'   W = I + C G^-1:    bar C = bar W G^-1,   bar G = -(C G^-1)' bar C
    'etkf'   W = 1 w' + P:      bar G = D(P)[sym bar W] - (G^-1 1'bar W) w',  since the derivative of a root of a symmetric matrix is its own adjoint:
             it is the derivative of the same coupled iteration along that direction
    bar S += (bar G + bar G') S,  and through C and d as products;  both through R^-1/2, whose derivative in R is the iteration's again.
The programs' parts are one reverse sweep a member.

THE SMOOTHER'S products O(t) = O(t + 1) W(t + 1) are taken first, from the first step on.

AN INVERSION'S LENGTHS that the misfits chose move with what the misfits do. The length h stands in the step as sqrt(h) before every whitened number, so
    bar h = sum (bar s . s + bar d . d) / (2 h),
and h = min(max(m / (2 average), sqrt(m / (2 variance))), what is left to the time 1) hands it to the misfits' average or variance, and through them to s and
d; or, where the last step took what was left, to every length before it, less. How many steps there are, and which of the three a length is, stand still
between the places where they change.

CARE: a step back costs the step again and about twice its products. Nothing comes home but the numbers a step forward brings. State: none."""
from assimilation.run import EnsembleInversion, EnsembleRun, ensemble_judge_step
from assimilation.table import EnsembleTable, placed
from assimilation.words import EB_LEN, EC_LENGTH_PULL, EC_MISFIT_PULL, EC_PRODUCT, EC_SPREAD_PULL, EM_ETKF, ENSEMBLE_BLIND_TURNS, EP_ONE
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn


struct EnsemblePull(Movable):
    """The gradients' words, behind the run's own, and the rows of the way back."""

    var given: Int       # the smoothed ensembles' gradients, as they were given
    var history: Int     # the filtered ensembles'
    var xf: Int
    var xm: Int
    var xp: Int
    var st: Int
    var dt: Int
    var d0: Int
    var s: Int
    var r: Int
    var sm: Int
    var y: Int
    var w: Int
    var c: Int           # bar C, or the vector G^-1 1' bar W
    var wm: Int
    var g: Int
    var dir: Int
    var white: Int
    var push: Int
    var later: Int
    var later_w: Int
    var args_rows: Int
    # of an inversion whose lengths the misfits choose: the sums a length's gradient is made of, its EB_* words, the misfits' gradients
    var shares: Int
    var length: Int
    var misfits: Int
    # the answers
    var seen: Int
    var first: Int
    var args: Int
    var cov_r: Int
    var cov_q: Int
    # the rows
    var blanks: List[Int]       # at the beginning
    var step_blanks: List[Int]  # at a step's
    var t_w: Int
    var t_w_later: Int
    var t_dir: Int
    var t_wm: Int
    var t_c1: Int
    var t_c2: Int
    var t_g: Int
    var t_g2: Int
    var t_xf: Int
    var t_st_c: Int
    var t_st_e: Int
    var t_dt: Int
    var t_st_g1: Int
    var t_st_g2: Int
    var t_d0: Int
    var t_dt_d: Int
    var t_st_d: Int
    var t_s: Int
    var t_r: Int
    var t_white: Int
    var t_white2: Int
    var t_sm: Int
    var t_y: Int
    var t_seen: Int
    var t_args: Int
    var t_xm: Int
    var t_xp: Int
    var t_push: Int
    var t_first: Int
    var t_stay: Int
    var t_dir_r: Int
    var t_dir_q: Int
    var t_history: Int
    var t_later: Int
    var t_later_w: Int
    var t_later_up: Int
    var t_share_s: Int
    var t_share_d: Int
    var t_length_s: Int
    var t_length_d: Int
    var t_length_all: Int
    var t_length_s_d: Int

    def __init__(out self, mut run: EnsembleRun):
        var B = run.task.batch
        var N = run.task.size
        var n = run.task.n
        var m = run.task.m
        var k = run.task.args_count
        var etkf = run.task.method == EM_ETKF
        var smooth = run.task.smooth
        var local = run.task.local
        var r_wide = run.task.r_wide
        var q_wide = run.task.q_wide
        var moved = run.task.q.address != 0
        var N2 = N * N
        var Q = run.span * B
        var kept = run.task.steps if smooth else 0
        var seen_rows = 1 if run.task.inverts else run.task.steps
        var filters = 1 if run.task.shared else B
        var apart = run.slots * N * n
        var inflated = run.task.inflation != 1.0
        ref room = run.room
        self.history = room.take(B * apart)
        self.given = room.take(B * apart) if smooth else self.history
        self.xf = room.take(B * N * n)
        self.xm = room.take(B * n if inflated else 0)
        self.xp = room.take(B * N * n) if inflated else self.xf
        self.st = room.take(B * N * m)
        self.dt = room.take(B * m)
        self.d0 = room.take(0 if etkf else B * N * m)
        self.s = room.take(B * N * m)
        self.r = room.take(B * m)
        self.sm = room.take(B * m)
        self.y = room.take(B * N * m)
        self.w = room.take(Q * N2)
        self.c = room.take(Q * N if etkf else Q * N2)
        self.wm = room.take(Q * N if etkf else 0)
        self.g = room.take(Q * N2)
        self.dir = room.take(max(Q * N2 if etkf else 0, max(m * m if r_wide else 0, n * n if q_wide else 0)))
        self.white = room.take(m * m if r_wide else m)
        self.push = room.take((n * n if q_wide else n) if moved else 0)
        self.later = room.take(kept * Q * N2)
        self.later_w = room.take(kept * Q * N2)
        self.args_rows = room.take(B * N * k)
        var chosen = run.task.inverts and run.task.step_size < 0.0
        self.shares = room.take(N + 1 if chosen else 0)
        self.length = room.take(EB_LEN if chosen else 0)
        self.misfits = room.take(N if chosen else 0)
        self.seen = room.take(B * seen_rows * m)
        self.first = room.take(filters * N * n)
        self.args = room.take(run.task.args_rows * k)
        self.cov_r = room.take(m * m if r_wide else m)
        self.cov_q = room.take((n * n if q_wide else n) if moved else 0)

        var none = List[Int]()
        var one = placed(run.numbers)
        var share = 1.0 / Float64(N)
        self.blanks = List[Int]()
        self.blanks.append(_blank(run.table,self.white, m * m if r_wide else m))
        self.blanks.append(_blank(run.table,self.seen, B * seen_rows * m))
        self.blanks.append(_blank(run.table,self.first, filters * N * n))
        if k > 0:
            self.blanks.append(_blank(run.table,self.args, run.task.args_rows * k))
        if moved:
            self.blanks.append(_blank(run.table,self.push, n * n if q_wide else n))
        if smooth:
            self.blanks.append(_blank(run.table,self.later, Q * N2))
            self.blanks.append(_blank(run.table,self.later_w, Q * N2))
        if chosen:
            self.blanks.append(_blank(run.table, self.length, EB_LEN))
        if run.task.inverts:
            self.blanks.append(_blank(run.table, self.history, B * apart))  # (the steps before the last are given nothing)
        self.step_blanks = List[Int]()
        self.step_blanks.append(_blank(run.table,self.st, B * N * m))
        self.step_blanks.append(_blank(run.table,self.dt, B * m))
        if not etkf:
            self.step_blanks.append(_blank(run.table,self.d0, B * N * m))

        # ---- the analyses
        var each = B * N2
        var lone = 1 if local else 0          # a local analysis has one number of the state, the one analysis all of them
        var width = 1 if local else n
        var mine = placed(self.w, each, N2, N, 1)
        self.t_w = run.table.sum([0, B, N, N, 1, width], mine, placed(self.history, lone, apart, n, 0, 0, 1, 1), placed(run.xf, lone, N * n, 0, n, 0, 1, 1))
        self.t_w_later = -1
        if smooth:
            self.t_w_later = run.table.mix([0, B, N, N], mine, placed(self.later_w, each, N2, N, 1), 1.0, none, 0.0, none, 0.0, True)
        self.t_xf = _turned(run, run.w, self.history, self.xf, N * n)
        # (the weights of an observation in the analyses, summed over them: the first summed axis)
        var weight = placed(run.rho, 0, 0, 0, 1, m, 0, m) if local else List[Int]()
        var bar_s = placed(self.st, 0, N * m, m, 1)
        var s_i = placed(run.st, 0, N * m, 0, 1, 0, m)
        self.t_dir = -1
        self.t_wm = -1
        self.t_c1 = -1
        self.t_c2 = -1
        self.t_g2 = -1
        self.t_dt = -1
        self.t_st_e = -1
        self.t_d0 = -1
        self.t_dt_d = -1
        self.t_st_d = -1
        var bar_g = placed(self.g, each, N2, N, 1)
        if etkf:
            self.t_dir = run.table.mix([0, B, N, N], placed(self.dir, each, N2, N, 1), mine, 0.5, placed(self.w, each, N2, 1, N), 0.5, none, 0.0)
            self.t_wm = run.table.sum([1, 0, B, N, N, 1], placed(self.wm, 0, B * N, N, 1), placed(self.w, 0, each, N2, 1, N), one)
            var by = placed(run.p, 0, each, N2, N, 1)
            self.t_c1 = run.table.sum([1, 0, B, N, N, 1], placed(run.half, 0, B * N, N, 1), by, placed(self.wm, 0, B * N, N, 0, 1))
            self.t_c2 = run.table.sum([1, 0, B, N, N, 1], placed(self.c, 0, B * N, N, 1), by, placed(run.half, 0, B * N, N, 0, 1), 1.0 / Float64(N - 1))
            self.t_g = run.table.sum([0, B, N, N, 1, 1], bar_g, placed(self.c, B * N, N, 1), placed(run.move, B * N, N, 0, 1), -1.0, True)
            self.t_st_c = run.table.weighed([1, B, N, m, 0, 1], bar_s, placed(self.c, 0, N, 1, 0, B * N), placed(run.dt, 0, m, 0, 1), weight, True)
            self.t_dt = run.table.weighed([1, 1, B, m, 0, N], placed(self.dt, 0, 0, m, 1), placed(self.c, 0, 0, N, 0, B * N, 1),
                                      placed(run.st, 0, 0, N * m, 1, 0, m), weight, True)
        else:
            self.t_g = run.table.sum([0, B, N, N, N, 1], bar_g, placed(run.w, each, N2, 1, 0, N), placed(self.c, each, N2, 0, 1, N), -1.0)
            self.t_g2 = run.table.mix([0, B, N, N], bar_g, placed(self.c, each, N2, N, 1), 1.0, none, 0.0, none, 0.0, True)
            self.t_d0 = run.table.weighed([1, B, N, m, 0, N], placed(self.d0, 0, N * m, m, 1), placed(self.c, 0, N2, N, 0, each, 1), s_i, weight, True)
            var of_c = placed(self.c, 0, N2, 1, 0, each, N)
            self.t_st_c = run.table.weighed([1, B, N, m, 0, N], bar_s, of_c, placed(run.d0, 0, N * m, 0, 1, 0, m), weight, True)
            if local:
                self.t_st_e = run.table.weighed([1, B, N, m, 0, N], bar_s, of_c, placed(run.e, 0, N * m, 0, 1, 0, m),
                                            placed(run.rho_roots, 0, 0, 0, 1, m, 0, m), True)
            self.t_dt_d = run.table.sum([1, 1, B, m, N, 1], placed(self.dt, 0, 0, m, 1), placed(self.d0, 0, 0, N * m, 1, m), one, 1.0, True)
            self.t_st_d = run.table.mix([1, B, N, m], bar_s, placed(self.d0, 0, N * m, m, 1), -1.0, none, 0.0, none, 0.0, True)
        self.t_st_g1 = run.table.weighed([1, B, N, m, 0, N], bar_s, placed(self.g, 0, N2, 1, 0, each, N), s_i, weight, True)
        self.t_st_g2 = run.table.weighed([1, B, N, m, 0, N], bar_s, placed(self.g, 0, N2, N, 0, each, 1), s_i, weight, True)

        # ---- the observations
        var whole = m if r_wide else 1
        self.t_s = run.whitened(self.st, self.s, whole, N, False)
        self.t_r = run.whitened(self.dt, self.r, whole, 1, False)
        var live = placed(run.live, 0, 0, 0, 0, 1)
        if r_wide:
            var to = placed(self.white, 0, 0, m, 1)
            self.t_white = run.table.weighed([1, 1, m, m, B, N], to, placed(run.s, 0, 0, 1, 0, N * m, m), placed(self.st, 0, 0, 0, 1, N * m, m), live, True)
            self.t_white2 = run.table.weighed([1, 1, m, m, B, 1], to, placed(run.r, 0, 0, 1, 0, m), placed(self.dt, 0, 0, 0, 1, m), live, True)
        else:
            var to = placed(self.white, 0, 0, 0, 1)
            self.t_white = run.table.weighed([1, 1, 1, m, B, N], to, placed(run.s, 0, 0, 0, 1, N * m, m), placed(self.st, 0, 0, 0, 1, N * m, m), live, True)
            self.t_white2 = run.table.weighed([1, 1, 1, m, B, 1], to, placed(run.r, 0, 0, 0, 1, m), placed(self.dt, 0, 0, 0, 1, m), live, True)
        self.t_sm = run.table.sum([1, 1, B, m, N, 1], placed(self.sm, 0, 0, m, 1), placed(self.s, 0, 0, N * m, 1, m), one, share)
        self.t_y = run.table.mix([1, B, N, m], placed(self.y, 0, N * m, m, 1), placed(self.s, 0, N * m, m, 1), 1.0, placed(self.sm, 0, m, 0, 1), -1.0,
                                 placed(self.r, 0, m, 0, 1), -share)
        self.t_seen = run.table.mix([1, 1, B, m], placed(self.seen, 0, 0, seen_rows * m, 1), placed(self.r, 0, 0, m, 1), 1.0, none, 0.0, none, 0.0, True)
        self.t_args = -1
        if k > 0:
            self.t_args = run.table.sum([1, 1, 1, k, B * N, 1], placed(self.args, 0, 0, 0, 1), placed(self.args_rows, 0, 0, 0, 1, k), one, 1.0, True)

        # ---- the state before its observation
        self.t_xm = -1
        self.t_xp = -1
        if inflated:
            self.t_xm = run.table.sum([1, 1, B, n, N, 1], placed(self.xm, 0, 0, n, 1), placed(self.xf, 0, 0, N * n, 1, n), one, share)
            self.t_xp = run.table.mix([1, B, N, n], placed(self.xp, 0, N * n, n, 1), placed(self.xf, 0, N * n, n, 1), run.task.inflation,
                                      placed(self.xm, 0, n, 0, 1), 1.0 - run.task.inflation, none, 0.0)
        self.t_push = -1
        if moved and q_wide:
            self.t_push = run.table.sum([1, 1, n, n, B, N], placed(self.push, 0, 0, n, 1), placed(run.z, 0, 0, 1, 0, N * n, n),
                                        placed(self.xp, 0, 0, 0, 1, N * n, n), 1.0, True)
        elif moved:
            self.t_push = run.table.sum([1, 1, 1, n, B, N], placed(self.push, 0, 0, 0, 1), placed(run.z, 0, 0, 0, 1, N * n, n),
                                        placed(self.xp, 0, 0, 0, 1, N * n, n), 1.0, True)
        if run.task.shared:
            self.t_first = run.table.sum([1, 1, N, n, B, 1], placed(self.first, 0, 0, n, 1), placed(self.xp, 0, 0, n, 1, N * n), one, 1.0, True)
        else:
            self.t_first = run.table.mix([1, B, N, n], placed(self.first, 0, N * n, n, 1), placed(self.xp, 0, N * n, n, 1), 1.0, none, 0.0, none, 0.0, True)
        self.t_stay = run.table.mix([1, B, N, n], placed(self.history, 0, apart, n, 1), placed(self.xp, 0, N * n, n, 1), 1.0, none, 0.0, none, 0.0, True)

        # ---- the two covariances
        self.t_dir_r = -1
        self.t_dir_q = -1
        if r_wide:
            self.t_dir_r = run.table.mix([1, 1, m, m], placed(self.dir, 0, 0, m, 1), placed(self.white, 0, 0, m, 1), 0.5, placed(self.white, 0, 0, 1, m), 0.5,
                                         none, 0.0)
        if q_wide:
            self.t_dir_q = run.table.mix([1, 1, n, n], placed(self.dir, 0, 0, n, 1), placed(self.push, 0, 0, n, 1), 0.5, placed(self.push, 0, 0, 1, n), 0.5,
                                         none, 0.0)

        # ---- the smoother's products
        self.t_history = -1
        self.t_later = -1
        self.t_later_w = -1
        self.t_later_up = -1
        if smooth:
            self.t_history = _turned(run, run.later, self.given, self.history, apart)
            var to = placed(self.later, each, N2, N, 1)
            self.t_later = run.table.sum([0, B, N, N, 1, width], to, placed(self.given, lone, apart, n, 0, 0, 1, 1),
                                         placed(run.history, lone, apart, 0, n, 0, 1, 1), 1.0, True)
            self.t_later_w = run.table.sum([0, B, N, N, N, 1], placed(self.later_w, each, N2, N, 1), placed(run.later, each, N2, 1, 0, N),
                                           placed(self.later, each, N2, 0, 1, N))
            self.t_later_up = run.table.sum([0, B, N, N, N, 1], to, placed(self.later, each, N2, N, 0, 1), placed(run.w, each, N2, 0, N, 1))

        # ---- a length the misfits chose: run.st and run.dt hold s and d times sqrt(h), self.misfits the misfits' gradients over sqrt(h)
        self.t_share_s = -1
        self.t_share_d = -1
        self.t_length_s = -1
        self.t_length_d = -1
        self.t_length_all = -1
        self.t_length_s_d = -1
        if chosen:
            self.t_share_s = run.table.sum([1, 1, 1, N, m, 1], placed(self.shares, 0, 0, 0, 1), placed(self.st, 0, 0, 0, m, 1), placed(run.st, 0, 0, 0, m, 1))
            self.t_share_d = run.table.sum([1, 1, 1, 1, m, 1], placed(self.shares + N), placed(self.dt, 0, 0, 0, 0, 1), placed(run.dt, 0, 0, 0, 0, 1))
            # (a misfit is half the sum of (d - s)^2: its slopes are s - d in s and d - s in d)
            self.t_length_s = run.table.sum([1, 1, N, m, 1, 1], placed(self.st, 0, 0, m, 1), placed(self.misfits, 0, 0, 1), placed(run.st, 0, 0, m, 1), 1.0, True)
            self.t_length_s_d = run.table.sum([1, 1, N, m, 1, 1], placed(self.st, 0, 0, m, 1), placed(self.misfits, 0, 0, 1), placed(run.dt, 0, 0, 0, 1), -1.0,
                                              True)
            self.t_length_all = run.table.sum([1, 1, 1, m, N, 1], placed(self.dt, 0, 0, 0, 1), placed(self.misfits, 0, 0, 0, 0, 1), placed(run.dt, 0, 0, 0, 1), 1.0,
                                              True)
            self.t_length_d = run.table.sum([1, 1, 1, m, N, 1], placed(self.dt, 0, 0, 0, 1), placed(self.misfits, 0, 0, 0, 0, 1), placed(run.st, 0, 0, 0, 1, m), -1.0,
                                            True)

    def begin[C: WordColumn](self, mut c: C, run: EnsembleRun) raises:
        """The sums of the call at 0, before the gradient given is loaded."""
        for k in range(len(self.blanks)):  # small-loop(the sums of a call)
            run.table.run(c, self.blanks[k])

    # ---------------------------------------------------------------- the way back
    def _smoothed[C: WordColumn](self, mut c: C, run: EnsembleRun) raises:
        """Of the gradients in the smoothed ensembles those in the filtered ones and in every step's W."""
        var each = run.span * run.task.batch * run.task.size * run.task.size
        for t in range(run.task.steps):  # driver-loop: over the steps, each of which needs the one before it
            if t > 0:
                run.table.run(c, self.t_later_w, 0, run.groups, t * each, run.later_place(t) - run.later, (t - 1) * each)
                run.table.run(c, self.t_later_up, 0, run.groups, t * each, (t - 1) * each, run.weight_place(t) - run.w)
            run.table.run(c, self.t_later, 0, run.groups, t * each, run.slot(t), run.slot(t))
            run.table.run(c, self.t_history, 0, run.groups, run.slot(t), run.later_place(t) - run.later, run.slot(t))

    def _analysed[C: WordColumn](self, mut c: C, mut run: EnsembleRun, t: Int) raises:
        """One step's analyses, made again and taken backward: the gradients in the members before them, in S and in d."""
        var N = run.task.size
        var w_at = run.weight_place(t) - run.w
        var first = 0
        while first < run.groups:  # driver-loop: over the ranges of local analyses (one unless they hold very many words)
            var count = min(run.span, run.groups - first)
            var Q = count * run.task.batch
            run.table.run(c, self.t_w, first, count, 0, run.slot(t))
            run.table.run(c, self.t_w_later, first, count, 0, t * run.span * run.task.batch * N * N)
            if run.task.method == EM_ETKF:
                run.table.run(c, self.t_dir, first, count)
                run.weigh[C](c, t, first, count, self.dir)
                run.roots.give[C, 0](c, Q, N, run.numbers + 2, self.g, True)
                run.table.run(c, self.t_wm, first, count)
                run.table.run(c, self.t_c1, first, count)
                run.table.run(c, self.t_c2, first, count)
                run.table.run(c, self.t_g, first, count)
                run.table.run(c, self.t_st_c, first, count)
                run.table.run(c, self.t_dt, first, count)
            else:
                run.weigh[C](c, t, first, count, -1)
                c.run[EC_PRODUCT, EP_ONE](Q * N * N, 0, 0, 2 * N + 8, QuadArgs(self.c, self.w, run.held, 0, 0, N))
                run.table.run(c, self.t_g, first, count, 0, w_at)
                run.table.run(c, self.t_g2, first, count)
                run.table.run(c, self.t_d0, first, count)
                run.table.run(c, self.t_st_c, first, count)
                run.table.run(c, self.t_st_e, first, count)
            run.table.run(c, self.t_xf, first, count, 0, w_at, run.slot(t))
            run.table.run(c, self.t_st_g1, first, count)
            run.table.run(c, self.t_st_g2, first, count)
            first += count
        run.table.run(c, self.t_dt_d)
        run.table.run(c, self.t_st_d)

    def _lengthened[C: WordColumn](self, mut c: C, run: EnsembleRun) raises:
        """Of the gradients in a step's numbers times sqrt(h) the one in h, and of it those in the members' misfits."""
        var N = run.task.size
        run.table.run(c, self.t_share_s)
        run.table.run(c, self.t_share_d)
        c.run[EC_LENGTH_PULL](1, 0, 0, 2 * N, QuadArgs(self.shares, N + 1, run.judged, run.gain_place(), self.length))
        c.run[EC_MISFIT_PULL](N, 0, 0, 16, QuadArgs(run.misfits, N, run.judged, self.length, self.misfits))

    def _misfitted[C: WordColumn](self, mut c: C, run: EnsembleRun) raises:
        """The misfits' gradients in the whitened numbers they were made of."""
        run.table.run(c, self.t_length_s)
        run.table.run(c, self.t_length_s_d)
        run.table.run(c, self.t_length_all)
        run.table.run(c, self.t_length_d)

    def back[C: WordColumn](self, mut c: C, mut run: EnsembleRun, steps: Int, made: EnsembleInversion) raises:
        """The gradients, after the way forward, of the ones loaded at `given`. `steps`: those that were made; `made`: what an inversion did."""
        var chosen = len(made.lengths) > 0
        if run.task.smooth:
            self._smoothed[C](c, run)
        var B = run.task.batch
        var N = run.task.size
        var n = run.task.n
        var apart = run.slots * N * n
        for from_last in range(steps):  # driver-loop: over the steps from the last, each of which needs the one after it
            var t = steps - 1 - from_last
            run.forecast[C](c, t)
            run.observe[C](c, t)
            if chosen:
                ensemble_judge_step[C](run, c, run.judged)
                run.lengthen[C](c, made.lengths[t], made.chosen[t])
            if run.task.inverts:
                run.gained[C](c, run.st, run.dt)
            run.perturb[C](c, t)
            for k in range(len(self.step_blanks)):  # small-loop(the sums of a step)
                run.table.run(c, self.step_blanks[k])
            self._analysed[C](c, run, t)
            if chosen:
                self._lengthened[C](c, run)
            if run.task.inverts:
                run.gained[C](c, self.st, self.dt)
            if chosen:
                self._misfitted[C](c, run)
            run.table.run(c, self.t_s)
            run.table.run(c, self.t_r)
            run.table.run(c, self.t_white)
            run.table.run(c, self.t_white2)
            run.table.run(c, self.t_sm)
            run.table.run(c, self.t_y)
            run.table.run(c, self.t_seen, to=0 if run.task.inverts else t * run.task.m)
            run.task.sight.pull[C](c, B * N, run.xf, N * n, N, run.args_at(t), self.y, self.xf, N * n, self.args_rows)
            if run.task.sight.count > 0:
                run.table.run(c, self.t_args, to=run.args_at(t) - run.args)
            run.table.run(c, self.t_xm)
            run.table.run(c, self.t_xp)
            if t == 0:
                run.table.run(c, self.t_first)
                break
            run.table.run(c, self.t_push)
            if not run.task.move.given:
                run.table.run(c, self.t_stay, to=run.slot(t - 1))
                continue
            run.task.move.pull[C](c, B * N, run.history + run.slot(t - 1), apart, N, run.args_at(t - 1), self.xp, self.history + run.slot(t - 1), apart,
                                  self.args_rows)
            if run.task.move.count > 0:
                run.table.run(c, self.t_args, to=run.args_at(t - 1) - run.args)
        self._covariances[C](c, run)

    def _covariances[C: WordColumn](self, mut c: C, mut run: EnsembleRun) raises:
        """Of the gradients in R^-1/2 and Q^1/2 those in R and Q."""
        var n = run.task.n
        var m = run.task.m
        if run.task.r_wide:
            run.table.run(c, self.t_dir_r)
            run.roots.begin[C](c, run.cov_r, 1, m)
            run.roots.turn[C](c, run.cov_r, 1, m, ENSEMBLE_BLIND_TURNS, self.dir)
            run.roots.give[C, 0](c, 1, m, run.numbers, self.cov_r, True)
        else:
            c.run[EC_SPREAD_PULL, 1](m, 0, 0, 8, QuadArgs(run.white, self.white, self.cov_r))
        if run.task.q_wide:
            run.table.run(c, self.t_dir_q)
            run.roots.begin[C](c, run.cov_q, 1, n)
            run.roots.turn[C](c, run.cov_q, 1, n, ENSEMBLE_BLIND_TURNS, self.dir)
            run.roots.give[C, 1](c, 1, n, run.numbers, self.cov_q, True)
        elif run.task.q.address != 0:
            c.run[EC_SPREAD_PULL](n, 0, 0, 8, QuadArgs(run.push, self.push, self.cov_q))


def _turned(mut run: EnsembleRun, by: Int, src: Int, dst: Int, dst_apart: Int) -> Int:
    """A row dst = W' src over the members, src a history: what `EnsembleRun.moved` takes, backward."""
    var B = run.task.batch
    var N = run.task.size
    var n = run.task.n
    var local = run.task.local
    return run.table.sum([B, N, 1, 0 if local else n, N, 1], placed(dst, dst_apart, n, 0, 1, 0, 0, 1),
                         placed(by, N * N, 1, 0, B * N * N if local else 0, N), placed(src, run.slots * N * n, 0, 0, 1, n, 0, 1))


def _blank(mut table: EnsembleTable, at: Int, count: Int) -> Int:
    """A row that sets `count` words from `at` on to 0."""
    var none = List[Int]()
    return table.mix([1, 1, 1, count], placed(at, 0, 0, 0, 1), none, 0.0, none, 0.0, none, 0.0)
