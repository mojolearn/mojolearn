# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONTROL OF A VARIATIONAL ASSIMILATION AND THE SWEEPS THROUGH ITS WINDOW (assimilation/variational_run.mojo states the cost and the method).

THE CONTROL of a system is one row z of K numbers, in three parts:
    the background's     x_0 = xb + B^1/2 z      (without the transform: x_0 = xb + z, in the metric B^-1)
    the ensemble's       x_0 += b sum_m X'_m o (L^1/2 a_m), X' the members' deviations, L the taper (without one a_m is one number)
    the model's errors   x_t += Q^1/2 e_k where segment k begins
so that the background's part of the cost is half the square of z, whatever the covariances are.

`rise` takes a control to the state at the start, `fall` is its transpose; `tangent` goes on through the model and the observation, `back` and `adjoint` are
theirs. A sweep holds Q systems that go in step: the windows, or, for the covariance's products, the windows times the directions. Arrays by step have the
step first: (T, Q, n), so the observations of every step are one launch.
State: none. Lifetimes: the programs' sessions belong to the call (`close`)."""
from std.math import ceildiv
from assimilation.run import EnsembleRoom, EnsembleRoots
from assimilation.table import EnsembleTable, placed
from assimilation.variational_program import VariationalProgram
from assimilation.variational_words import (
    CS_LEN, CS_ON, DOT_RUN, VC_CG_ALONG, VC_CG_LENGTH, VC_CG_OPEN, VC_CG_SHARE, VC_CG_TURN, VC_DOT, VM_INCREMENTAL,
)
from core.d64_words import dsqrt64, dv
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven

# ---- the constants' places; the 1 is the column's word 0, which the programs' rows read (assimilation/variational_program.mojo)
comptime K_ONE = 0
comptime K_TOL = 1          # squared
comptime K_INNER = 2        # squared
comptime K_LEVEL = 3        # what rounding may add to a cost, a part of it
comptime K_EXACT = 4        # the tolerance of the systems of a gradient, squared
comptime K_RADIUS = 5
comptime K_LESS = 6         # -1
comptime K_FLOOR = 7        # squared: a slope that is none. z counts standard deviations of the background and the cost bends by 1 at least, so z is no further off
comptime K_LEN = 8


struct VariationalTask(Movable):
    """What a call asks."""

    var windows: Int        # W: the calls side by side
    var cycles: Int         # the windows one behind another
    var steps: Int          # T: of one window
    var n: Int
    var m: Int
    var starts: List[Int]   # the steps where a model error enters
    var x: WordGiven
    var mean: WordGiven
    var mean_shared: Bool
    var r: WordGiven
    var r_wide: Bool
    var b: WordGiven
    var b_wide: Bool
    var q: WordGiven
    var q_wide: Bool
    var args: WordGiven
    var args_rows: Int
    var args_count: Int
    var ensemble: WordGiven
    var ensemble_shared: Bool
    var size: Int           # N
    var distances: WordGiven
    var radius: Float64
    var weight: Float64     # the ensemble's part of the background's covariance
    var directions: WordGiven
    var count: Int          # of the directions
    var given: WordGiven    # the gradient in the states, or the control of the cost
    var move: Int           # the programs' handles; 0: none
    var sight: Int
    var root: Int
    var whitening: Int
    var method: Int
    var most: Int
    var inner: Int
    var tol: Float64
    var inner_tol: Float64
    var transform: Bool
    var pulls: Bool
    var solves: Bool        # whether the call looks for the least cost
    var where: String

    def __init__(out self, where: String):
        self.windows = 1
        self.cycles = 1
        self.steps = 1
        self.n = 0
        self.m = 0
        self.starts = List[Int]()
        self.x = WordGiven()
        self.mean = WordGiven()
        self.mean_shared = True
        self.r = WordGiven()
        self.r_wide = False
        self.b = WordGiven()
        self.b_wide = False
        self.q = WordGiven()
        self.q_wide = False
        self.args = WordGiven()
        self.args_rows = 1
        self.args_count = 0
        self.ensemble = WordGiven()
        self.ensemble_shared = True
        self.size = 0
        self.distances = WordGiven()
        self.radius = 1.0
        self.weight = 1.0
        self.directions = WordGiven()
        self.count = 0
        self.given = WordGiven()
        self.move = 0
        self.sight = 0
        self.root = 0
        self.whitening = 0
        self.method = VM_INCREMENTAL
        self.most = 1
        self.inner = 1
        self.tol = 0.0
        self.inner_tol = 0.0
        self.transform = True
        self.pulls = False
        self.solves = True
        self.where = where.copy()

    def exact(self) -> Bool:
        """Whether some system of the call has the cost's own second derivative."""
        return self.pulls or self.method != VM_INCREMENTAL


struct VariationalGround(Movable):
    """What every sweep of a call reads: the constants, args, the covariances' roots, the ensemble's deviations; the rows of the table."""

    var task: VariationalTask
    var room: EnsembleRoom
    var table: EnsembleTable
    var zeros: Int          # the point at which a linear program is differentiated
    var args: Int
    var given_r: Int
    var cov_r: Int
    var white: Int          # R^-1/2
    var given_b: Int
    var cov_b: Int
    var root_b: Int         # B^1/2, or without the transform B^-1/2
    var metric_b: Int       # B^-1
    var given_q: Int
    var cov_q: Int
    var root_q: Int
    var metric_q: Int
    var members: Int        # as they were given
    var middle: Int
    var deviations: Int
    var distances: Int
    var taper: Int
    var taper_root: Int     # of the localization's correlation
    var fixed: Int          # the numbers of the background's part of a control
    var loose: Int          # of the ensemble's
    var control: Int        # K

    def __init__(out self, var task: VariationalTask, fixed: Int, whitened: Int):
        """`fixed`: the numbers the root of the background's covariance takes; `whitened`: those the whitening answers."""
        self.room = EnsembleRoom()
        self.table = EnsembleTable()
        ref t = task
        var n = t.n
        var m = t.m
        var local = t.distances.address != 0
        var moved = len(t.starts) > 0
        _ = self.room.take(K_LEN)
        self.zeros = self.room.take(max(fixed, max(m, whitened)))
        self.args = self.room.take(t.args_rows * t.args_count)
        var r_size = m * m if t.r_wide else m
        self.given_r = self.room.take(r_size if t.r_wide else 0)
        self.cov_r = self.room.take(r_size if t.r.address != 0 else 0)
        self.white = self.room.take(r_size if t.r.address != 0 else 0)
        var b_size = (n * n if t.b_wide else n) if t.b.address != 0 else 0
        self.given_b = self.room.take(b_size if t.b_wide else 0)
        self.cov_b = self.room.take(b_size)
        self.root_b = self.room.take(b_size)
        self.metric_b = self.room.take(0 if t.transform else b_size)
        var q_size = (n * n if t.q_wide else n) if moved else 0
        self.given_q = self.room.take(q_size if t.q_wide else 0)
        self.cov_q = self.room.take(q_size)
        self.root_q = self.room.take(q_size)
        self.metric_q = self.room.take(0 if t.transform else q_size)
        var groups = 1 if t.ensemble_shared else t.windows
        self.members = self.room.take(groups * t.size * n)
        self.middle = self.room.take(groups * n if t.size > 0 else 0)
        self.deviations = self.room.take(groups * t.size * n)
        self.distances = self.room.take(n * n if local else 0)
        self.taper = self.room.take(n * n if local else 0)
        self.taper_root = self.room.take(n * n if local else 0)
        self.fixed = fixed
        self.loose = t.size * (n if local else 1)
        self.control = fixed + self.loose + len(t.starts) * n
        self.task = task^

    def args_at(self, t: Int) -> Int:
        """The numbers of args at step t of the call; the last row stands past the end."""
        return self.args + self.args_row(t) * self.task.args_count

    def args_row(self, t: Int) -> Int:
        return min(t, self.task.args_rows - 1)


struct VariationalSweep(Movable):
    """Q systems through the window, their words and their rows."""

    var systems: Int        # Q
    var each: Int           # the systems of one window
    var width: Int          # the whitened numbers of an observation
    var first: Int          # the cycle's first step among the call's
    var move: VariationalProgram
    var sight: VariationalProgram
    var root: VariationalProgram
    var whitening: VariationalProgram
    var sights: Int         # the steps one launch of the observation holds
    var exact: Bool
    # the arrays by step
    var x: Int
    var live: Int
    var dx: Int
    var dy: Int
    var ds: Int
    var yb: Int
    var lam: Int
    var yb1: Int            # the adjoint at the control the sweep is linearized at: what a second derivative weighs
    var lam1: Int
    # by system
    var part: Int
    var loosened: Int
    var d: Int
    var r: Int
    var p: Int
    var q: Int
    var runs: Int
    var parts: Int
    var cs: Int
    var told: Int
    # the rows (arrays at absolute places are at shifts)
    var t_start: Int
    var t_stay: Int
    var t_stay_back: Int
    var t_rise: Int
    var t_part: Int
    var t_part_back: Int
    var t_loose: Int
    var t_loose_up: Int
    var t_loose_down: Int
    var t_loose_back: Int
    var t_error: Int
    var t_error_back: Int
    var t_fall: Int
    var t_metric: Int
    var t_metric_b: Int
    var t_metric_q: Int
    var t_white: Int
    var t_masked: Int
    var t_blank_l: Int
    var t_blank_y: Int
    var t_blank_z: Int
    var t_blank_0: Int
    var t_blank_part: Int
    var t_copy: Int
    var t_told: Int

    def __init__(out self, mut ground: VariationalGround, systems: Int, width: Int):
        """Its words and its rows; `programs` gives it its programs."""
        self.systems = systems
        self.each = systems // ground.task.windows
        self.width = width
        self.first = 0
        self.move = VariationalProgram()
        self.sight = VariationalProgram()
        self.root = VariationalProgram()
        self.whitening = VariationalProgram()
        self.sights = 1
        self.exact = ground.task.exact()
        var n = ground.task.n
        var m = ground.task.m
        var T = ground.task.steps
        var Q = systems
        var K = ground.control
        var local = ground.task.distances.address != 0
        ref room = ground.room
        self.x = room.take(T * Q * n)
        self.live = room.take(T * Q)
        self.dx = room.take(T * Q * n)
        self.dy = room.take(T * Q * m)
        self.ds = room.take(T * Q * width)
        self.yb = room.take(T * Q * m)
        self.lam = room.take(T * Q * n)
        self.yb1 = room.take(T * Q * m) if self.exact else self.yb
        self.lam1 = room.take(T * Q * n) if self.exact else self.lam
        self.part = room.take(Q * ground.fixed if ground.task.root != 0 else 0)
        self.loosened = room.take(Q * ground.task.size * n if local else 0)
        self.d = room.take(Q * K)
        self.r = room.take(Q * K)
        self.p = room.take(Q * K)
        self.q = room.take(Q * K)
        self.runs = ceildiv(K, DOT_RUN)
        self.parts = room.take(Q * self.runs)
        self.cs = room.take(Q * CS_LEN)
        self.told = room.take(1)

        # ---- the rows
        var W = ground.task.windows
        var c = self.each
        var none = List[Int]()
        var one = placed(K_ONE)
        var transform = ground.task.transform
        var fixed = ground.fixed
        var loose_at = fixed
        var error_at = fixed + ground.loose
        var errors = len(ground.task.starts)
        var hybrid = ground.task.size > 0
        # (the covariance is (1 - weight) B + weight times the members')
        var share = dsqrt64(1.0 - ground.task.weight if hybrid else 1.0)
        var loose_share = dsqrt64(ground.task.weight / Float64(max(ground.task.size - 1, 1)))
        var state = placed(0, 0, 0, n, 1)
        var mine = placed(0, 0, 0, K, 1)
        ref table = ground.table
        self.t_start = table.mix([1, 1, Q, n], placed(self.x, 0, 0, n, 1), state, 1.0, placed(self.dx, 0, 0, n, 1), 1.0, none, 0.0)
        self.t_stay = table.mix([1, 1, Q, n], state, state, 1.0, none, 0.0, none, 0.0)
        self.t_stay_back = table.mix([1, 1, Q, n], state, state, 1.0, none, 0.0, none, 0.0, True)
        self.t_copy = table.mix([1, 1, Q, K], mine, mine, 1.0, none, 0.0, none, 0.0)
        # ---- the background's part
        self.t_rise = -1
        self.t_fall = -1
        self.t_part = -1
        self.t_part_back = -1
        self.t_blank_part = -1
        self.t_blank_0 = -1
        var start = placed(self.dx, 0, 0, n, 1)
        if ground.task.root != 0:
            var held = placed(self.part, 0, 0, fixed, 1)
            self.t_part = table.mix([1, 1, Q, fixed], held, mine, share, none, 0.0, none, 0.0)
            self.t_part_back = table.mix([1, 1, Q, fixed], mine, held, share, none, 0.0, none, 0.0, True)
            self.t_blank_part = table.mix([1, 1, Q, fixed], held, none, 0.0, none, 0.0, none, 0.0)
        elif fixed == 0:
            self.t_blank_0 = table.mix([1, 1, Q, n], start, none, 0.0, none, 0.0, none, 0.0)
        elif not transform:
            self.t_rise = table.mix([1, 1, Q, n], start, mine, 1.0, none, 0.0, none, 0.0)
            self.t_fall = table.mix([1, 1, Q, n], mine, state, 1.0, none, 0.0, none, 0.0, True)
        elif ground.task.b_wide:
            # (the root is symmetric)
            var root = placed(ground.root_b, 0, 0, 0, n, 1)
            self.t_rise = table.sum([1, 1, Q, n, n, 1], start, placed(0, 0, 0, K, 0, 1), root, share)
            self.t_fall = table.sum([1, 1, Q, n, n, 1], mine, placed(0, 0, 0, n, 0, 1), root, share, True)
        else:
            var root = placed(ground.root_b, 0, 0, 0, 1)
            self.t_rise = table.sum([1, 1, Q, n, 1, 1], start, mine, root, share)
            self.t_fall = table.sum([1, 1, Q, n, 1, 1], mine, state, root, share, True)
        # ---- the ensemble's
        self.t_loose = -1
        self.t_loose_up = -1
        self.t_loose_down = -1
        self.t_loose_back = -1
        if hybrid:
            var N = ground.task.size
            var apart = 0 if ground.task.ensemble_shared else N * n
            var by_window = placed(self.dx, c * n, n, 1)
            if local:
                var root = placed(ground.taper_root, 0, 0, 0, n, 1)
                var spread = placed(self.loosened, 0, N * n, n, 1)
                self.t_loose = table.sum([1, Q, N, n, n, 1], spread, placed(loose_at, 0, K, n, 0, 1), root)
                self.t_loose_up = table.sum([W, c, n, 1, N, 1], by_window, placed(ground.deviations, apart, 0, 1, 0, n),
                                            placed(self.loosened, c * N * n, N * n, 1, 0, n), loose_share, True)
                self.t_loose_down = table.sum([W, c, N, n, 1, 1], placed(self.loosened, c * N * n, N * n, n, 1), placed(ground.deviations, apart, 0, n, 1),
                                              placed(0, c * n, n, 0, 1), loose_share)
                self.t_loose_back = table.sum([1, Q, N, n, n, 1], placed(loose_at, 0, K, n, 1), placed(self.loosened, 0, N * n, n, 0, 1), root, 1.0, True)
            else:
                self.t_loose_up = table.sum([W, c, n, 1, N, 1], by_window, placed(ground.deviations, apart, 0, 1, 0, n), placed(loose_at, c * K, K, 0, 0, 1),
                                            loose_share, True)
                self.t_loose_down = table.sum([W, c, N, 1, n, 1], placed(loose_at, c * K, K, 1), placed(ground.deviations, apart, 0, n, 0, 1),
                                              placed(0, c * n, n, 0, 0, 1), loose_share, True)
        # ---- the model's errors
        self.t_error = -1
        self.t_error_back = -1
        if errors > 0:
            var of_error = placed(error_at, 0, 0, K, 1)
            if not transform:
                self.t_error = table.mix([1, 1, Q, n], state, of_error, 1.0, none, 0.0, none, 0.0, True)
                self.t_error_back = table.mix([1, 1, Q, n], of_error, state, 1.0, none, 0.0, none, 0.0, True)
            elif ground.task.q_wide:
                var root = placed(ground.root_q, 0, 0, 0, n, 1)
                self.t_error = table.sum([1, 1, Q, n, n, 1], state, placed(error_at, 0, 0, K, 0, 1), root, 1.0, True)
                self.t_error_back = table.sum([1, 1, Q, n, n, 1], of_error, placed(0, 0, 0, n, 0, 1), root, 1.0, True)
            else:
                var root = placed(ground.root_q, 0, 0, 0, 1)
                self.t_error = table.sum([1, 1, Q, n, 1, 1], state, of_error, root, 1.0, True)
                self.t_error_back = table.sum([1, 1, Q, n, 1, 1], of_error, state, root, 1.0, True)
        # ---- the metric
        self.t_metric = -1
        self.t_metric_b = -1
        self.t_metric_q = -1
        if transform:
            self.t_metric = self.t_copy
        else:
            if ground.task.b_wide:
                self.t_metric_b = table.sum([1, 1, Q, n, n, 1], mine, placed(0, 0, 0, K, 0, 1), placed(ground.metric_b, 0, 0, 0, n, 1))
            else:
                self.t_metric_b = table.sum([1, 1, Q, n, 1, 1], mine, mine, placed(ground.metric_b, 0, 0, 0, 1))
            if errors > 0 and ground.task.q_wide:
                self.t_metric_q = table.sum([1, Q, errors, n, n, 1], placed(error_at, 0, K, n, 1), placed(error_at, 0, K, n, 0, 1),
                                            placed(ground.metric_q, 0, 0, 0, n, 1))
            elif errors > 0:
                self.t_metric_q = table.sum([1, Q, errors, n, 1, 1], placed(error_at, 0, K, n, 1), placed(error_at, 0, K, n, 1),
                                            placed(ground.metric_q, 0, 0, 0, 1))
        # ---- the observations
        var live = placed(self.live, 0, 0, 1)
        self.t_white = -1
        self.t_masked = -1
        if ground.task.whitening != 0:
            var seen = placed(self.ds, 0, 0, width, 1)
            self.t_masked = table.weighed([1, 1, T * Q, width, 1, 1], seen, seen, one, live)
        elif ground.task.r_wide:
            self.t_white = table.weighed([1, 1, T * Q, m, m, 1], placed(0, 0, 0, m, 1), placed(0, 0, 0, m, 0, 1), placed(ground.white, 0, 0, 0, m, 1), live)
        else:
            self.t_white = table.weighed([1, 1, T * Q, m, 1, 1], placed(0, 0, 0, m, 1), placed(0, 0, 0, m, 1), placed(ground.white, 0, 0, 0, 1), live)
        # ---- sums at 0, and how many systems go on
        self.t_blank_l = table.mix([1, 1, T * Q, n], state, none, 0.0, none, 0.0, none, 0.0)
        self.t_blank_y = table.mix([1, 1, T * Q, m], placed(0, 0, 0, m, 1), none, 0.0, none, 0.0, none, 0.0)
        self.t_blank_z = table.mix([1, 1, Q, K], mine, none, 0.0, none, 0.0, none, 0.0)
        self.t_told = table.sum([1, 1, 1, 1, Q, 1], placed(self.told), placed(self.cs + CS_ON, 0, 0, 0, 0, CS_LEN), one)

    def programs(mut self, mut ground: VariationalGround, mut plans: List[UInt64]) raises:
        """The sweep's own programs, read, laid out and opened, before the column is made."""
        ref t = ground.task
        var Q = self.systems
        if t.move != 0:
            self.move.own.read(t.move, String("transition_functions"), t.n, t.args_count, t.where)
        self.sight.own.read(t.sight, String("observation_functions"), t.n, t.args_count, t.where)
        if t.root != 0:
            self.root.own.read(t.root, String("background_root"), -1, 0, t.where)
        if t.whitening != 0:
            self.whitening.own.read(t.whitening, String("observation_whitening"), t.m, 0, t.where)
        # (the observations of every step are one launch where no step has args of its own)
        self.sights = t.steps if self.sight.own.count == 0 or t.args_rows == 1 else 1
        self.move.lay(ground.room.total, ground.table, Q, max(t.steps - 1, 1), self.exact, t.where)
        self.sight.lay(ground.room.total, ground.table, Q * self.sights, t.steps // self.sights, self.exact, t.where)
        self.root.lay(ground.room.total, ground.table, Q, 1, False, t.where)
        self.whitening.lay(ground.room.total, ground.table, Q * t.steps, 1, False, t.where)
        self.move.put(plans)
        self.sight.put(plans)
        self.root.put(plans)
        self.whitening.put(plans)

    def begin[C: WordColumn](self, mut c: C, ground: VariationalGround) raises:
        self.move.begin[C](c, ground.table)
        self.sight.begin[C](c, ground.table)
        # (a linear program is its own derivative at 0, whatever constant it adds)
        if self.root.given():
            self.root.linear[C](c, ground.zeros, ground.zeros, 0, True)
        if self.whitening.given():
            self.whitening.linear[C](c, ground.zeros, ground.zeros, 0, True)

    def calls(self) -> Bool:
        """Whether a program of the sweep is replayed, in single precision."""
        return self.move.own.asked or self.sight.own.asked or self.root.own.asked or self.whitening.own.asked

    def close(mut self):
        self.move.close()
        self.sight.close()
        self.root.close()
        self.whitening.close()

    # ---------------------------------------------------------------- between the control and the state
    def at(self, base: Int, t: Int, width: Int) -> Int:
        """Where step t of an array by step stands."""
        return base + t * self.systems * width

    def rise[C: WordColumn](self, mut c: C, ground: VariationalGround, z: Int) raises:
        """The state's move at the start, to dx, of the controls from z on."""
        ref table = ground.table
        table.run(c, self.t_blank_0)
        if self.root.given():
            table.run(c, self.t_part, sa=z)
            self.root.push[C](c, table, ground.zeros, ground.zeros, 0, self.part, self.dx, True)
        table.run(c, self.t_rise, sa=z)
        table.run(c, self.t_loose, sa=z)
        if self.t_loose >= 0:
            table.run(c, self.t_loose_up)
        else:
            table.run(c, self.t_loose_up, sb=z)

    def fall[C: WordColumn](self, mut c: C, ground: VariationalGround, l: Int, to: Int) raises:
        """The transpose: what an adjoint by step, from l on, gives the controls, added from `to` on."""
        ref table = ground.table
        if self.root.given():
            table.run(c, self.t_blank_part)
            self.root.pull[C](c, table, ground.zeros, ground.zeros, 0, l, self.part, True)
            table.run(c, self.t_part_back, to=to)
        table.run(c, self.t_fall, to=to, sa=l)
        if self.t_loose >= 0:
            table.run(c, self.t_loose_down, sb=l)
            table.run(c, self.t_loose_back, to=to)
        else:
            table.run(c, self.t_loose_down, to=to, sb=l)
        for k in range(len(ground.task.starts)):  # driver-loop: over the segments behind the first
            table.run(c, self.t_error_back, to=to + k * ground.task.n, sa=self.at(l, ground.task.starts[k], ground.task.n))

    def metric[C: WordColumn](self, mut c: C, ground: VariationalGround, z: Int, to: Int) raises:
        """The background's second derivative times the controls from z on."""
        ground.table.run(c, self.t_metric, to=to, sa=z)
        ground.table.run(c, self.t_metric_b, to=to, sa=z)
        ground.table.run(c, self.t_metric_q, to=to, sa=z)

    def _error[C: WordColumn](self, mut c: C, ground: VariationalGround, z: Int, t: Int, to: Int) raises:
        """The model's error at step t added to the states from `to` on, where a segment begins there."""
        for k in range(len(ground.task.starts)):  # small-loop(the segments behind the first: whole numbers on the host)
            if ground.task.starts[k] == t:
                ground.table.run(c, self.t_error, to=to, sa=z + k * ground.task.n)

    def whiten[C: WordColumn](self, mut c: C, ground: VariationalGround) raises:
        """ds = R^-1/2 dy, 0 in a missing row."""
        if self.whitening.given():
            self.whitening.push[C](c, ground.table, ground.zeros, ground.zeros, 0, self.dy, self.ds, True)
            ground.table.run(c, self.t_masked)
            return
        ground.table.run(c, self.t_white, to=self.ds, sa=self.dy)

    def unwhiten[C: WordColumn](self, mut c: C, ground: VariationalGround, to: Int) raises:
        """The transpose of `whiten`, of ds, by step to `to`."""
        if self.whitening.given():
            ground.table.run(c, self.t_blank_y, to=to)
            self.whitening.pull[C](c, ground.table, ground.zeros, ground.zeros, 0, self.ds, to, True)
            return
        ground.table.run(c, self.t_white, to=to, sa=self.ds)

    # ---------------------------------------------------------------- through the window
    def states[C: WordColumn](self, mut c: C, ground: VariationalGround, z: Int, background: Int) raises:
        """The model's own trajectory from the controls at z, to x, and the observations it makes, to dy."""
        var n = ground.task.n
        self.rise[C](c, ground, z)
        ground.table.run(c, self.t_start, sa=background)
        for t in range(1, ground.task.steps):  # driver-loop: over the steps, each of which starts from the one before it
            var here = self.at(self.x, t, n)
            var before = self.at(self.x, t - 1, n)
            if self.move.given():
                self.move.value[C](c, before, ground.args_at(self.first + t - 1), here)
            else:
                ground.table.run(c, self.t_stay, to=here, sa=before)
            self._error[C](c, ground, z, t, here)
        for j in range(ground.task.steps // self.sights):  # driver-loop: over the steps that have args of their own (else one launch for all)
            self.sight.value[C](c, self.at(self.x, j, n), ground.args_at(self.first + j), self.at(self.dy, j, ground.task.m))

    def linearize[C: WordColumn](self, mut c: C, ground: VariationalGround) raises:
        """The programs linearized along the trajectory: of those that are swept, nothing."""
        if self.move.given() and self.move.kept:
            for t in range(ground.task.steps - 1):  # driver-loop: over the steps, a replay each
                self.move.linear[C](c, self.at(self.x, t, ground.task.n), ground.args_at(self.first + t), t)
        for j in range(ground.task.steps // self.sights):  # driver-loop: over the launches of the observation, as `states`
            self.sight.linear[C](c, self.at(self.x, j, ground.task.n), ground.args_at(self.first + j), j)

    def tangent[C: WordColumn](self, mut c: C, ground: VariationalGround, z: Int) raises:
        """The linearized trajectory of the moves z of the controls, to dx, and its whitened observations, to ds."""
        var n = ground.task.n
        self.rise[C](c, ground, z)
        for t in range(1, ground.task.steps):  # driver-loop: over the steps, each of which starts from the one before it
            var here = self.at(self.dx, t, n)
            var before = self.at(self.dx, t - 1, n)
            if self.move.given():
                self.move.push[C](c, ground.table, self.at(self.x, t - 1, n), ground.args_at(self.first + t - 1), t - 1, before, here)
            else:
                ground.table.run(c, self.t_stay, to=here, sa=before)
            self._error[C](c, ground, z, t, here)
        for j in range(ground.task.steps // self.sights):  # driver-loop: over the launches of the observation, as `states`
            self.sight.push[C](c, ground.table, self.at(self.x, j, n), ground.args_at(self.first + j), j, self.at(self.dx, j, n),
                               self.at(self.dy, j, ground.task.m))
        self.whiten[C](c, ground)

    def back[C: WordColumn](mut self, mut c: C, ground: VariationalGround, l: Int, curved: Bool, to_args: Int = -1) raises:
        """The adjoint model over the gradients by step that stand from l on: each step's gets what the step after it hands back. `curved`: differentiated
        along dx, the adjoint at the control being lam1."""
        var n = ground.task.n
        for from_last in range(1, ground.task.steps):  # driver-loop: over the steps from the last, each of which needs the one after it
            var t = ground.task.steps - 1 - from_last
            var here = self.at(l, t, n)
            var after = self.at(l, t + 1, n)
            var to = to_args + ground.args_row(self.first + t) * ground.task.args_count if to_args >= 0 else -1
            if not self.move.given():
                ground.table.run(c, self.t_stay_back, to=here, sa=after)
            elif curved:
                self.move.curve[C](c, ground.table, self.at(self.x, t, n), ground.args_at(self.first + t), t, self.at(self.dx, t, n),
                                   self.at(self.lam1, t + 1, n), after, here, to)
            else:
                self.move.pull[C](c, ground.table, self.at(self.x, t, n), ground.args_at(self.first + t), t, after, here, False, to)

    def adjoint[C: WordColumn](mut self, mut c: C, ground: VariationalGround, y: Int, l: Int, curved: Bool, to_args: Int = -1) raises:
        """Of the whitened numbers at ds the gradients in the observations, to y, and by step in the states, to l."""
        var n = ground.task.n
        var m = ground.task.m
        self.unwhiten[C](c, ground, y)
        ground.table.run(c, self.t_blank_l, to=l)
        for j in range(ground.task.steps // self.sights):  # driver-loop: over the launches of the observation, as `states`
            var to = to_args + ground.args_row(self.first + j) * ground.task.args_count if to_args >= 0 else -1
            if curved:
                self.sight.curve[C](c, ground.table, self.at(self.x, j, n), ground.args_at(self.first + j), j, self.at(self.dx, j, n), self.at(self.yb1, j, m),
                                    self.at(y, j, m), self.at(l, j, n), to)
            else:
                self.sight.pull[C](c, ground.table, self.at(self.x, j, n), ground.args_at(self.first + j), j, self.at(y, j, m), self.at(l, j, n), False, to)
        self.back[C](c, ground, l, curved, to_args)

    def product[C: WordColumn](mut self, mut c: C, ground: VariationalGround, z: Int, to: Int, curved: Bool, to_args: Int = -1) raises:
        """The cost's second derivative times the controls z: of the quadratic cost of the linearized window, or (`curved`) the cost's own."""
        self.tangent[C](c, ground, z)
        self.adjoint[C](c, ground, self.yb, self.lam, curved, to_args)
        self.metric[C](c, ground, z, to)
        self.fall[C](c, ground, self.lam, to)

    # ---------------------------------------------------------------- the linear systems
    def dot[C: WordColumn](self, mut c: C, ground: VariationalGround, a: Int, b: Int) raises:
        """The runs of a . b of each system, at parts."""
        c.run[VC_DOT](self.systems * self.runs, 0, 0, 2 * DOT_RUN, QuadArgs(a, b, ground.control, self.runs, self.parts))

    def going[C: WordColumn](self, mut c: C, ground: VariationalGround) raises -> Int:
        """How many systems go on, on the host: one number comes home."""
        ground.table.run(c, self.t_told)
        return told_count[C](c, self.told)

    def solve[C: WordColumn](mut self, mut c: C, ground: VariationalGround, curved: Bool, tol: Int, most: Int) raises:
        """Conjugate gradients from 0 for the systems whose right sides stand at r, to d: each ends where its residual is at most the tolerance at `tol` of
        its right side, where the matrix bends down, or after `most` products."""
        ref table = ground.table
        var K = ground.control
        var Q = self.systems
        table.run(c, self.t_blank_z, to=self.d)
        table.run(c, self.t_copy, to=self.p, sa=self.r)
        self.dot[C](c, ground, self.r, self.r)
        c.run[VC_CG_OPEN](Q, 0, 0, 2 * self.runs + 8, QuadArgs(self.parts, self.runs, self.cs, tol))
        for step in range(most):  # driver-loop: over the iterations, each of which needs the one before it
            if step > 0 and self.going[C](c, ground) == 0:
                return
            self.product[C](c, ground, self.p, self.q, curved)
            self.dot[C](c, ground, self.p, self.q)
            c.run[VC_CG_LENGTH](Q, 0, 0, 2 * self.runs + 8, QuadArgs(self.parts, self.runs, self.cs))
            c.run[VC_CG_ALONG](Q * K, 0, 0, 8, QuadArgs(self.d, self.r, self.p, self.q, K, self.cs))
            self.dot[C](c, ground, self.r, self.r)
            c.run[VC_CG_SHARE](Q, 0, 0, 2 * self.runs + 8, QuadArgs(self.parts, self.runs, self.cs))
            c.run[VC_CG_TURN](Q * K, 0, 0, 4, QuadArgs(self.p, self.r, K, self.cs))


def told_count[C: WordColumn](mut c: C, at: Int) raises -> Int:
    """One whole number in a float64 word, on the host; waits."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()
    var words = c.take(at, 1)
    return Int(dv(words[0]))


def roots_of(mut ground: VariationalGround) -> EnsembleRoots:
    """The words of the coupled iteration for the largest covariance of the call."""
    ref t = ground.task
    var side = 0
    if t.r_wide:
        side = t.m
    if t.b_wide or t.q_wide or t.distances.address != 0:
        side = max(side, t.n)
    return EnsembleRoots(ground.room, side * side, max(side, 1), False, max(t.n, t.m))
