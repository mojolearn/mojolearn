# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""VARIATIONAL DATA ASSIMILATION, the same on every column: 3D-Var and 4D-Var, strong and weak, one window or many, and the gradients of the analysis.

THE COST of a window of T steps, with the model x_t = M(x_(t-1)) (+ Q^1/2 e_k where segment k begins) and the observations y_t = H(x_t) + noise:
    J = 1/2 (x_0 - xb)' B^-1 (x_0 - xb) + 1/2 sum_k |e_k|^2 + 1/2 sum_t (H(x_t) - y_t)' R^-1 (H(x_t) - y_t)
in the control of assimilation/variational_sweep.mojo, x_0 = xb + B^1/2 z: no inverse of B is made, and the second derivative is I plus a matrix of the
observations' rank. 3D-Var is a window of one step. A missing row (a NaN) counts for nothing.

THE METHOD. At a trajectory the gradient is one adjoint sweep. A step solves the linearized window's quadratic cost by conjugate gradients, whose products
are a tangent-linear and an adjoint sweep each (Courtier, Thepaut and Hollingsworth 1994, the incremental form); with 'newton' the cost's own second
derivative, the adjoint sweep differentiated along the tangent's. The weak constraint in the state itself is solved by blocks where that costs less
(assimilation/variational_chain.mojo). The step is halved twice at a time until the cost is no higher. A quadratic cost is at
its least after one step.

CYCLES. The state that the model makes of one window's last is the background of the next.

THE COVARIANCE OF THE ANALYSIS at the start of the window is the inverse of the second derivative between `rise` and `fall`: its product with a direction is
one linear system, all directions of all windows in step.

THE WAY BACK, by the implicit function theorem at the least cost, where the gradient is 0. With mu the adjoint model's sweep over the gradients given in the
states, A u = fall(mu) solved with the exact second derivative A, and nu the exact product's adjoint along u, e = mu - nu is what the background gets, and
with a = R^-1 H' dx(u), c = R^-1 (H(x) - y) and lam the cost's own adjoint
    y: a        R: sum sym(a c')        B: -sym(e_0 lam_0')        Q: -sum sym(e_t lam_t')        args: theirs of mu, less the product's
    members:  b (e_0 o L^1/2 z_m - lam_0 o L^1/2 u_m), less its mean.
Over cycles the way back hands e_0 to the window before through the model.

CARE: a product is two launches a step and a few of sums. What comes home on a GPU is one number: a step, a length tried, an iteration of a system; then a
window's record once. State: none. Lifetimes: the column and the sessions belong to the entry's call."""
from std.math import ceildiv
from assimilation.run import EnsembleRoots
from assimilation.table import EnsembleTable, placed
from assimilation.variational_chain import VariationalChain, variational_chain_pays
from assimilation.variational_sweep import (
    K_EXACT, K_FLOOR, K_INNER, K_LESS, K_LEVEL, K_ONE, K_RADIUS, K_TOL, VariationalGround, VariationalSweep, VariationalTask, roots_of, told_count,
)
from assimilation.variational_words import (
    CS_BENT, CS_LEN, DOT_RUN, VC_COST, VC_DOT, VC_JUDGE, VC_LENGTH, VC_MOVE, VC_OPEN, VC_TAKE, VC_TRY, VM_NEWTON, WS_FIRST, WS_LEFT, WS_LEN, WS_ON,
    WS_SLOPE, WS_TRIED,
)
from assimilation.words import EC_CLEAN, EC_PRODUCT, EC_SEEN, EC_SPREAD, EC_TAPER, ED_LEN, EP_ONE
from core.d64_words import dsqrt64, dv, dw
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven

comptime _MOST_WORDS = 1 << 33
#: the lengths tried of a step, each a quarter of the one before: the last is 4^-11, 2.4e-7; after them none
comptime _LENGTHS = 12
#: the products a system of a gradient or of the covariance may take, or inner_max_iter where that is more: in exact arithmetic one more than the observations' rank
comptime _MOST_EXACT = 1000


struct VariationalRun(Movable):
    """A call's words and its windows."""

    var ground: VariationalGround
    var sweep: VariationalSweep
    var spread: List[VariationalSweep]  # the covariance's, where it is asked
    var blocks: List[VariationalChain]  # the steps' solves, where they go by blocks (none or one)
    var roots: EnsembleRoots
    var plans: List[UInt64]
    var seen: Int           # the observations as they were given
    var observed: Int       # a window's, by step
    var mean: Int
    var backgrounds: Int    # by cycle
    var z: Int
    var tried: Int
    var g: Int
    var ws: Int
    var seen_runs: Int
    var seen_parts: Int
    var record: Int         # by cycle
    var states: Int
    var firsts: Int         # the first state of every window
    var error: Int
    var errors: Int
    var directions: Int
    var controls: Int       # by cycle, for the way back
    var costs: Int
    # the way back
    var given: Int
    var mu: Int
    var e: Int
    var next: Int
    var grad_seen: Int
    var grad_mean: Int
    var grad_r: Int
    var grad_b: Int
    var grad_q: Int
    var grad_members: Int
    var grad_args: Int
    var sum_r: Int
    var sum_b: Int
    var sum_q: Int
    var sum_members: Int
    var sum_middle: Int
    # the rows
    var begun: List[Int]    # run once, after the loads
    var t_even_r: Int
    var t_even_b: Int
    var t_even_q: Int
    var t_square_b: Int
    var t_square_q: Int
    var t_middle: Int
    var t_deviations: Int
    var t_observed: Int
    var t_residual: Int
    var t_right: Int
    var t_on: Int
    var t_left: Int
    var t_record: Int
    var t_states: Int
    var t_firsts: Int
    var t_blank_error: Int
    var t_errors: Int
    var t_costs: Int
    var spread_rows: List[Int]
    var t_bent: Int
    var t_mu: Int
    var t_e: Int
    var t_next: Int
    var t_grad_seen: Int
    var t_grad_mean: Int
    var t_sum_b: Int
    var t_sum_q: Int
    var t_sum_r: Int
    var t_members_up: Int
    var t_members_less: Int
    var ended: List[Int]    # the last rows of the way back

    def __init__(out self, var task: VariationalTask, fixed: Int, width: Int) raises:
        """`fixed`: the numbers the background's root takes (0: the background is the ensemble's alone); `width`: the whitened numbers of an observation."""
        self.ground = VariationalGround(task^, fixed, width)
        var W = self.ground.task.windows
        var C = self.ground.task.cycles
        var T = self.ground.task.steps
        var n = self.ground.task.n
        var m = self.ground.task.m
        var K = self.ground.control
        var S = len(self.ground.task.starts)
        var N = self.ground.task.size
        var count = self.ground.task.count
        var pulls = self.ground.task.pulls
        self.sweep = VariationalSweep(self.ground, W, width)
        self.spread = List[VariationalSweep]()
        self.blocks = List[VariationalChain]()
        if count > 0:
            self.spread.append(VariationalSweep(self.ground, W * count, width))
        self.plans = List[UInt64]()
        self.roots = roots_of(self.ground)
        ref room = self.ground.room
        self.seen = room.take(W * C * T * m)
        self.observed = room.take(T * W * m)
        var means = 1 if self.ground.task.mean_shared else W
        self.mean = room.take(means * n)
        self.backgrounds = room.take(C * W * n)
        self.z = room.take(W * K)
        self.tried = room.take(W * K)
        self.g = room.take(W * K)
        self.ws = room.take(W * WS_LEN)
        self.seen_runs = ceildiv(width, DOT_RUN)
        self.seen_parts = room.take(T * W * self.seen_runs)
        self.record = room.take(C * W * WS_LEN)
        self.states = room.take(W * C * T * n)
        self.firsts = room.take(W * C * n)
        self.error = room.take(W * n if S > 0 else 0)
        self.errors = room.take(W * C * S * n)
        self.directions = room.take(count * n)
        self.costs = room.take(W)
        var back = 1 if pulls else 0
        self.controls = room.take(back * C * W * K)
        self.given = room.take(back * W * C * T * n)
        self.mu = room.take(back * T * W * n)
        self.e = room.take(back * T * W * n)
        self.next = room.take(back * W * n)
        self.grad_seen = room.take(back * W * C * T * m)
        self.grad_mean = room.take(back * means * n)
        var r_size = (m * m if self.ground.task.r_wide else m) if self.ground.task.r.address != 0 else 0
        var b_size = (n * n if self.ground.task.b_wide else n) if self.ground.task.b.address != 0 else 0
        var q_size = (n * n if self.ground.task.q_wide else n) if self.ground.task.q.address != 0 else 0
        var groups = 1 if self.ground.task.ensemble_shared else W
        self.sum_r = room.take(back * r_size)
        self.sum_b = room.take(back * b_size)
        self.sum_q = room.take(back * q_size)
        self.sum_members = room.take(back * groups * N * n)
        self.sum_middle = room.take(back * groups * n if N > 0 else 0)
        self.grad_r = room.take(back * r_size) if self.ground.task.r_wide else self.sum_r
        self.grad_b = room.take(back * b_size) if self.ground.task.b_wide else self.sum_b
        self.grad_q = room.take(back * q_size) if self.ground.task.q_wide else self.sum_q
        self.grad_members = room.take(back * groups * N * n)
        self.grad_args = room.take(back * self.ground.task.args_rows * self.ground.task.args_count)

        ref table = self.ground.table
        var none = List[Int]()
        var one = placed(K_ONE)
        var whole = C * T
        self.begun = List[Int]()
        var zeros = max(fixed, max(m, width))
        self.begun.append(table.mix([1, 1, 1, zeros], placed(self.ground.zeros, 0, 0, 0, 1), none, 0.0, none, 0.0, none, 0.0))
        self.begun.append(table.mix([1, 1, W, n], placed(self.backgrounds, 0, 0, n, 1), placed(self.mean, 0, 0, 0 if means == 1 else n, 1), 1.0, none, 0.0,
                                    none, 0.0))
        self.t_even_r = _evened(table, self.ground.cov_r, self.ground.given_r, m) if self.ground.task.r_wide else -1
        self.t_even_b = _evened(table, self.ground.cov_b, self.ground.given_b, n) if self.ground.task.b_wide else -1
        self.t_even_q = _evened(table, self.ground.cov_q, self.ground.given_q, n) if self.ground.task.q_wide else -1
        self.t_square_b = -1
        self.t_square_q = -1
        if not self.ground.task.transform and not self.ground.task.b_wide:
            var root = placed(self.ground.root_b, 0, 0, 0, 1)
            self.t_square_b = table.sum([1, 1, 1, n, 1, 1], placed(self.ground.metric_b, 0, 0, 0, 1), root, root)
        if not self.ground.task.transform and S > 0 and not self.ground.task.q_wide:
            var root = placed(self.ground.root_q, 0, 0, 0, 1)
            self.t_square_q = table.sum([1, 1, 1, n, 1, 1], placed(self.ground.metric_q, 0, 0, 0, 1), root, root)
        self.t_middle = -1
        self.t_deviations = -1
        if N > 0:
            self.t_middle = table.sum([1, 1, groups, n, N, 1], placed(self.ground.middle, 0, 0, n, 1), placed(self.ground.members, 0, 0, N * n, 1, n), one,
                                      1.0 / Float64(N))
            self.t_deviations = table.mix([1, groups, N, n], placed(self.ground.deviations, 0, N * n, n, 1), placed(self.ground.members, 0, N * n, n, 1), 1.0,
                                          placed(self.ground.middle, 0, n, 0, 1), -1.0, none, 0.0)
        # ---- a window
        self.t_observed = table.mix([1, T, W, m], placed(self.observed, 0, W * m, m, 1), placed(self.seen, 0, m, whole * m, 1), 1.0, none, 0.0, none, 0.0)
        var off = placed(self.sweep.dy, 0, 0, m, 1)
        self.t_residual = table.mix([1, 1, T * W, m], off, off, 1.0, placed(self.observed, 0, 0, m, 1), -1.0, none, 0.0)
        self.t_right = table.weighed([1, 1, W, K, 1, 1], placed(self.sweep.r, 0, 0, K, 1), placed(self.g, 0, 0, K, 1), placed(K_LESS),
                                     placed(self.ws + WS_ON, 0, 0, WS_LEN))
        self.t_on = table.sum([1, 1, 1, 1, W, 1], placed(self.sweep.told), placed(self.ws + WS_ON, 0, 0, 0, 0, WS_LEN), one)
        self.t_left = table.sum([1, 1, 1, 1, W, 1], placed(self.sweep.told), placed(self.ws + WS_LEFT, 0, 0, 0, 0, WS_LEN), one)
        self.t_record = table.mix([1, 1, W, WS_LEN], placed(self.record, 0, 0, WS_LEN, 1), placed(self.ws, 0, 0, WS_LEN, 1), 1.0, none, 0.0, none, 0.0)
        self.t_states = table.mix([1, T, W, n], placed(self.states, 0, n, whole * n, 1), placed(self.sweep.x, 0, W * n, n, 1), 1.0, none, 0.0, none, 0.0)
        self.t_firsts = table.mix([1, W, C, n], placed(self.firsts, 0, C * n, n, 1), placed(self.states, 0, whole * n, T * n, 1), 1.0, none, 0.0, none, 0.0)
        self.t_blank_error = -1
        self.t_errors = -1
        if S > 0:
            self.t_blank_error = table.mix([1, 1, W, n], placed(self.error, 0, 0, n, 1), none, 0.0, none, 0.0, none, 0.0)
            self.t_errors = table.mix([1, 1, W, n], placed(self.errors, 0, 0, C * S * n, 1), placed(self.error, 0, 0, n, 1), 1.0, none, 0.0, none, 0.0)
        self.t_costs = table.mix([1, 1, 1, W], placed(self.costs, 0, 0, 0, 1), placed(self.ws + WS_TRIED, 0, 0, 0, WS_LEN), 1.0, none, 0.0, none, 0.0)
        # ---- the covariance: the windows' linearization once a direction
        self.spread_rows = List[Int]()
        if count > 0:
            var Q = W * count
            ref s = self.spread[0]
            self.spread_rows.append(table.mix([T, W, count, n], placed(s.x, Q * n, count * n, n, 1), placed(self.sweep.x, W * n, n, 0, 1), 1.0, none, 0.0,
                                              none, 0.0))
            self.spread_rows.append(table.mix([1, T, W, count], placed(s.live, 0, Q, count, 1), placed(self.sweep.live, 0, W, 1), 1.0, none, 0.0, none, 0.0))
            if s.exact:
                self.spread_rows.append(table.mix([T, W, count, n], placed(s.lam1, Q * n, count * n, n, 1), placed(self.sweep.lam1, W * n, n, 0, 1), 1.0,
                                                  none, 0.0, none, 0.0))
                self.spread_rows.append(table.mix([T, W, count, m], placed(s.yb1, Q * m, count * m, m, 1), placed(self.sweep.yb1, W * m, m, 0, 1), 1.0,
                                                  none, 0.0, none, 0.0))
            self.spread_rows.append(table.mix([1, W, count, n], placed(s.lam, 0, count * n, n, 1), placed(self.directions, 0, 0, n, 1), 1.0, none, 0.0,
                                              none, 0.0))
        # ---- the way back
        self.t_bent = table.sum([1, 1, 1, 1, W * max(count, 1), 1], placed(0), placed(CS_BENT, 0, 0, 0, 0, CS_LEN), one)
        self.t_mu = -1
        self.t_e = -1
        self.t_next = -1
        self.t_grad_seen = -1
        self.t_grad_mean = -1
        self.t_sum_b = -1
        self.t_sum_q = -1
        self.t_sum_r = -1
        self.t_members_up = -1
        self.t_members_less = -1
        self.ended = List[Int]()
        if pulls:
            self._rows_back(groups, means)

    def _rows_back(mut self, groups: Int, means: Int):
        ref t = self.ground.task
        ref table = self.ground.table
        var W = t.windows
        var T = t.steps
        var n = t.n
        var m = t.m
        var N = t.size
        var K = self.ground.control
        var whole = t.cycles * T
        var none = List[Int]()
        var one = placed(K_ONE)
        var e = placed(self.e, 0, 0, n, 1)
        self.t_mu = table.mix([1, T, W, n], placed(self.mu, 0, W * n, n, 1), placed(self.given, 0, n, whole * n, 1), 1.0, none, 0.0, none, 0.0)
        self.t_e = table.mix([1, 1, T * W, n], e, placed(self.mu, 0, 0, n, 1), 1.0, placed(self.sweep.lam, 0, 0, n, 1), -1.0, none, 0.0)
        self.t_next = table.mix([1, 1, W, n], placed(self.next, 0, 0, n, 1), e, 1.0, none, 0.0, none, 0.0)
        self.t_grad_seen = table.mix([1, T, W, m], placed(self.grad_seen, 0, m, whole * m, 1), placed(self.sweep.yb, 0, W * m, m, 1), 1.0, none, 0.0, none,
                                     0.0)
        # (a background that the windows share gets the sum of theirs)
        self.t_grad_mean = table.sum([1, 1, means, n, W // means, 1], placed(self.grad_mean, 0, 0, n, 1), placed(self.e, 0, 0, n, 1, n), one)
        var share = -(1.0 - t.weight if N > 0 else 1.0)
        var hers = self.sweep.lam1
        if t.b.address != 0:
            self.begun.append(_blank(table, self.sum_b, n * n if t.b_wide else n))
            if t.b_wide:
                self.t_sum_b = table.sum([1, 1, n, n, W, 1], placed(self.sum_b, 0, 0, n, 1), placed(self.e, 0, 0, 1, 0, n), placed(hers, 0, 0, 0, 1, n), share,
                                         True)
                self.ended.append(_evened(table, self.grad_b, self.sum_b, n))
            else:
                self.t_sum_b = table.sum([1, 1, 1, n, W, 1], placed(self.sum_b, 0, 0, 0, 1), placed(self.e, 0, 0, 0, 1, n), placed(hers, 0, 0, 0, 1, n), share,
                                         True)
        if t.q.address != 0:
            # (with one segment the model's errors enter nowhere: the sum stays 0)
            self.begun.append(_blank(table, self.sum_q, n * n if t.q_wide else n))
            if t.q_wide:
                self.t_sum_q = table.sum([1, 1, n, n, W, 1], placed(self.sum_q, 0, 0, n, 1), placed(self.e, 0, 0, 1, 0, n), placed(hers, 0, 0, 0, 1, n), -1.0,
                                         True)
                self.ended.append(_evened(table, self.grad_q, self.sum_q, n))
            else:
                self.t_sum_q = table.sum([1, 1, 1, n, W, 1], placed(self.sum_q, 0, 0, 0, 1), placed(self.e, 0, 0, 0, 1, n), placed(hers, 0, 0, 0, 1, n), -1.0,
                                         True)
        if t.r.address != 0:
            self.begun.append(_blank(table, self.sum_r, m * m if t.r_wide else m))
            var mine = self.sweep.yb
            var kept = self.sweep.yb1
            if t.r_wide:
                self.t_sum_r = table.sum([1, 1, m, m, T * W, 1], placed(self.sum_r, 0, 0, m, 1), placed(mine, 0, 0, 1, 0, m), placed(kept, 0, 0, 0, 1, m), 1.0,
                                         True)
                self.ended.append(_evened(table, self.grad_r, self.sum_r, m))
            else:
                self.t_sum_r = table.sum([1, 1, 1, m, T * W, 1], placed(self.sum_r, 0, 0, 0, 1), placed(mine, 0, 0, 0, 1, m), placed(kept, 0, 0, 0, 1, m), 1.0,
                                         True)
        if t.args_count > 0:
            self.begun.append(_blank(table, self.grad_args, t.args_rows * t.args_count))
        if N > 0:
            self.begun.append(_blank(table, self.sum_members, groups * N * n))
            # (a member's own part of a control: one number, or with the taper one for each of the state's)
            var local = t.distances.address != 0
            var by = dsqrt64(t.weight / Float64(N - 1))
            var to = placed(self.sum_members, 0, N * n, n, 1)
            if groups > 1:  # (an ensemble a window)
                var part = placed(self.sweep.loosened, 0, N * n, n, 1) if local else placed(self.ground.fixed, 0, K, 1)
                self.t_members_up = table.sum([1, W, N, n, 1, 1], to, placed(self.e, 0, n, 0, 1), part, by, True)
                self.t_members_less = table.sum([1, W, N, n, 1, 1], to, placed(hers, 0, n, 0, 1), part, -by, True)
            else:
                var part = placed(self.sweep.loosened, 0, 0, n, 1, N * n) if local else placed(self.ground.fixed, 0, 0, 1, 0, K)
                self.t_members_up = table.sum([1, 1, N, n, W, 1], to, placed(self.e, 0, 0, 0, 1, n), part, by, True)
                self.t_members_less = table.sum([1, 1, N, n, W, 1], to, placed(hers, 0, 0, 0, 1, n), part, -by, True)
            self.ended.append(table.sum([1, 1, groups, n, N, 1], placed(self.sum_middle, 0, 0, n, 1), placed(self.sum_members, 0, 0, N * n, 1, n), one,
                                        1.0 / Float64(N)))
            self.ended.append(table.mix([1, groups, N, n], placed(self.grad_members, 0, N * n, n, 1), placed(self.sum_members, 0, N * n, n, 1), 1.0,
                                        placed(self.sum_middle, 0, n, 0, 1), -1.0, none, 0.0))

    def words(mut self) raises -> Int:
        """The programs read and opened; then the words of the call, the table's among them, after its last row."""
        self.sweep.programs(self.ground, self.plans)
        for k in range(len(self.spread)):  # small-loop(none, or the covariance's sweep)
            self.spread[k].programs(self.ground, self.plans)
        # (here and not with the others: whether a program is replayed is known once it is read)
        if variational_chain_pays(self.ground, self.sweep.width) and not self.sweep.calls():
            self.blocks.append(VariationalChain(self.ground, self.sweep))
            self.blocks[0].columns.programs(self.ground, self.plans)
        self.ground.table.at = self.ground.room.take(ED_LEN * len(self.ground.table.kinds))
        if self.ground.room.total > _MOST_WORDS:
            raise Error("ValueError: " + self.ground.task.where + ": the call holds " + String(self.ground.room.total) + " numbers, more than 8589934592: take "
                        + "fewer windows or directions, a radius without an ensemble, or a call each")
        return self.ground.room.total

    def begin[C: WordColumn](mut self, mut c: C) raises:
        """The arrays on the column, the programs, the covariances' roots and the members' deviations."""
        var plans = List[UInt64]()
        swap(plans, self.plans)
        if len(plans) > 0:
            c.programs(plans^, List[Float32]())
        ref t = self.ground.task
        ref g = self.ground
        # (a replay is in single precision: a gradient can not fall further than that lets it, nor a cost be compared closer)
        var single = self.sweep.calls()
        var tol = max(t.tol, 1.0e-5) if single else t.tol
        var inner = max(t.inner_tol, 1.0e-6) if single else t.inner_tol
        var floor = (1.0e-12 if single else 1.0e-24) if t.transform else 0.0  # (assimilation/variational_sweep.mojo K_FLOOR)
        c.put(0, [dw(1.0), dw(tol * tol), dw(inner * inner), dw(1.0e-6 if single else 1.0e-12), dw(1.0e-10 if single else 1.0e-22), dw(t.radius), dw(-1.0), dw(floor)])
        c.put(g.table.at, g.table.words.copy())
        c.load(self.mean, t.mean.address, (1 if t.mean_shared else t.windows) * t.n, True, t.mean.there)
        for k in range(len(self.begun)):  # small-loop(the rows of a call's beginning)
            g.table.run(c, self.begun[k])
        c.load(self.seen, t.x.address, t.windows * t.cycles * t.steps * t.m, True, t.x.there)
        c.load(g.args, t.args.address, t.args_rows * t.args_count, True, t.args.there)
        c.load(self.directions, t.directions.address, t.count * t.n, True, t.directions.there)
        var r = t.r
        var b = t.b
        var q = t.q
        if r.address != 0:
            self._rooted[C, 0](c, r, t.r_wide, t.m, g.given_r, g.cov_r, g.white, self.t_even_r, String("observation_covariance"))
        if b.address != 0:
            var name = String("initial_state_covariance")
            if t.transform:
                self._rooted[C, 1](c, b, t.b_wide, t.n, g.given_b, g.cov_b, g.root_b, self.t_even_b, name)
            else:
                self._rooted[C, 0](c, b, t.b_wide, t.n, g.given_b, g.cov_b, g.root_b, self.t_even_b, name)
                self._squared[C](c, t.b_wide, g.root_b, g.metric_b, self.t_square_b)
        if len(t.starts) > 0:
            var name = String("transition_covariance")
            if t.transform:
                self._rooted[C, 1](c, q, t.q_wide, t.n, g.given_q, g.cov_q, g.root_q, self.t_even_q, name)
            else:
                self._rooted[C, 0](c, q, t.q_wide, t.n, g.given_q, g.cov_q, g.root_q, self.t_even_q, name)
                self._squared[C](c, t.q_wide, g.root_q, g.metric_q, self.t_square_q)
        if t.size > 0:
            c.load(g.members, t.ensemble.address, (1 if t.ensemble_shared else t.windows) * t.size * t.n, True, t.ensemble.there)
            g.table.run(c, self.t_middle)
            g.table.run(c, self.t_deviations)
        if t.distances.address != 0:
            c.load(g.distances, t.distances.address, t.n * t.n, True, t.distances.there)
            c.run[EC_TAPER](t.n * t.n, 0, 0, 30, QuadArgs(g.distances, K_RADIUS, g.taper, g.taper_root))
            self.roots.of_covariance[C, 1](c, g.taper, t.n, g.taper_root, K_ONE, False, String("the taper of localization_distances"), t.where)
        self.sweep.begin[C](c, g)
        for k in range(len(self.spread)):  # small-loop(none, or the covariance's sweep)
            self.spread[k].begin[C](c, g)
        for k in range(len(self.blocks)):  # small-loop(none or one)
            self.blocks[k].begin[C](c, g, self.sweep, self.ws)

    def _rooted[C: WordColumn, ROOT: Int](mut self, mut c: C, x: WordGiven, wide: Bool, size: Int, given: Int, held: Int, to: Int, even: Int, name: String) raises:
        """The root (ROOT 1) or the inverse root of a covariance, given as a matrix or as variances."""
        if wide:
            c.load(given, x.address, size * size, True, x.there)
            self.ground.table.run(c, even)
            self.roots.of_covariance[C, ROOT](c, held, size, to, K_ONE, False, name, self.ground.task.where)
            return
        c.load(held, x.address, size, True, x.there)
        c.run[EC_SPREAD, 1 - ROOT](size, 0, 0, 16, QuadArgs(held, to))
        if not (self.roots.largest[C](c, to, size) < 1.0e300):  # (the root of a negative number, or one over that of a 0)
            raise Error("ValueError: " + self.ground.task.where + ": " + name + " holds variances, which must "
                        + ("not be negative" if ROOT == 1 else "be positive"))

    def _squared[C: WordColumn](self, mut c: C, wide: Bool, root: Int, to: Int, row: Int) raises:
        """The inverse of a covariance out of its inverse root."""
        if wide:
            var n = self.ground.task.n
            c.run[EC_PRODUCT, EP_ONE](n * n, 0, 0, 2 * n + 8, QuadArgs(to, root, root, 0, 0, n))
        else:
            self.ground.table.run(c, row)

    # ---------------------------------------------------------------- a window
    def _background(self, cycle: Int) -> Int:
        return self.backgrounds + cycle * self.ground.task.windows * self.ground.task.n

    def observe[C: WordColumn](mut self, mut c: C, cycle: Int) raises:
        """The observations of one cycle's windows, by step, and which rows are there."""
        ref t = self.ground.task
        self.sweep.first = cycle * t.steps
        var rows = t.steps * t.windows
        self.ground.table.run(c, self.t_observed, sa=cycle * t.steps * t.m)
        c.run[EC_SEEN](rows, 0, 0, 2 * t.m, QuadArgs(self.observed, t.m, t.m, self.sweep.live))
        c.run[EC_CLEAN](rows * t.m, 0, 0, 4, QuadArgs(self.observed, t.m, t.m, self.observed))

    def evaluate[C: WordColumn](self, mut c: C, cycle: Int, z: Int) raises:
        """The trajectory from the controls z, its whitened residuals at ds, and the costs as the ones tried."""
        ref t = self.ground.task
        self.sweep.states[C](c, self.ground, z, self._background(cycle))
        self.ground.table.run(c, self.t_residual)
        self.sweep.whiten[C](c, self.ground)
        var metric = z
        if not t.transform:
            metric = self.sweep.q  # (free between two solves)
            self.sweep.metric[C](c, self.ground, z, metric)
        self.sweep.dot[C](c, self.ground, z, metric)
        var rows = t.steps * t.windows
        c.run[VC_DOT](rows * self.seen_runs, 0, 0, 2 * DOT_RUN, QuadArgs(self.sweep.ds, self.sweep.ds, self.sweep.width, self.seen_runs, self.seen_parts))
        c.run[VC_COST](t.windows, 0, 0, 2 * (self.sweep.runs + t.steps * self.seen_runs) + 8,
                       QuadArgs(self.sweep.parts, self.sweep.runs, self.seen_parts, t.steps, self.seen_runs, t.windows, self.ws))

    def gradient[C: WordColumn](mut self, mut c: C, z: Int) raises:
        """The cost's gradient at the controls z, whose trajectory and residuals stand, to g; the programs are linearized there."""
        self.sweep.linearize[C](c, self.ground)
        self.sweep.adjoint[C](c, self.ground, self.sweep.yb1, self.sweep.lam1, False)
        self.sweep.metric[C](c, self.ground, z, self.g)
        self.sweep.fall[C](c, self.ground, self.sweep.lam1, self.g)

    def _count[C: WordColumn](self, mut c: C, row: Int) raises -> Int:
        """How many windows a row counts: one number comes home."""
        self.ground.table.run(c, row)
        return told_count[C](c, self.sweep.told)

    def _judged(self) -> QuadArgs:
        return QuadArgs(self.sweep.parts, self.sweep.runs, self.ws, K_TOL, K_FLOOR)

    def assimilate[C: WordColumn](mut self, mut c: C, cycle: Int) raises:
        """The least cost of one cycle's windows: z the controls, x the trajectory, ws the record."""
        var W = self.ground.task.windows
        var K = self.ground.control
        var most = self.ground.task.most
        var work = 2 * self.sweep.runs + 8
        self.observe[C](c, cycle)
        self.ground.table.run(c, self.sweep.t_blank_z, to=self.z)
        self.evaluate[C](c, cycle, self.z)
        self.gradient[C](c, self.z)
        self.sweep.dot[C](c, self.ground, self.g, self.g)
        c.run[VC_OPEN](W, 0, 0, work, self._judged())
        for step in range(most + 1):  # driver-loop: over the steps, each of which needs the one before it
            c.run[VC_JUDGE](W, 0, 0, work, self._judged())
            if step == most or self._count[C](c, self.t_on) == 0:
                break
            self.ground.table.run(c, self.t_right)
            if len(self.blocks) > 0:
                self.blocks[0].solve[C](c, self.ground, self.sweep)
            else:
                self.sweep.solve[C](c, self.ground, self.ground.task.method == VM_NEWTON, K_INNER, self.ground.task.inner)
            c.run[VC_LENGTH](W, 0, 0, 4, QuadArgs(self.ws, self.sweep.cs))
            for length in range(_LENGTHS + 1):  # driver-loop: over the lengths, a quarter of the one before each
                c.run[VC_MOVE](W * K, 0, 0, 4, QuadArgs(self.tried, self.z, self.sweep.d, K, self.ws))
                self.evaluate[C](c, cycle, self.tried)
                if length == _LENGTHS:
                    break
                if length == _LENGTHS - 1:
                    c.run[VC_TRY, 1](W, 0, 0, 8, QuadArgs(self.ws, K_LEVEL))
                else:
                    c.run[VC_TRY](W, 0, 0, 8, QuadArgs(self.ws, K_LEVEL))
                if self._count[C](c, self.t_left) == 0:
                    break
            c.run[VC_TAKE](W, 0, 0, 8, QuadArgs(self.ws))
            self.ground.table.run(c, self.sweep.t_copy, to=self.z, sa=self.tried)
            self.gradient[C](c, self.z)
            self.sweep.dot[C](c, self.ground, self.g, self.g)

    def keep[C: WordColumn](self, mut c: C, cycle: Int) raises:
        """One cycle's answers put behind those before it, and the background of the next."""
        ref t = self.ground.task
        ref table = self.ground.table
        table.run(c, self.t_record, to=cycle * t.windows * WS_LEN)
        table.run(c, self.t_states, to=cycle * t.steps * t.n)
        for k in range(len(t.starts)):  # driver-loop: over the segments behind the first
            table.run(c, self.t_blank_error)
            self.sweep._error[C](c, self.ground, self.z, t.starts[k], self.error)
            table.run(c, self.t_errors, to=(cycle * len(t.starts) + k) * t.n)
        if t.pulls:
            table.run(c, self.sweep.t_copy, to=self.controls + cycle * t.windows * self.ground.control, sa=self.z)
        if cycle + 1 == t.cycles:
            return
        var last = self.sweep.at(self.sweep.x, t.steps - 1, t.n)
        if self.sweep.move.given():
            self.sweep.move.value[C](c, last, self.ground.args_at(self.sweep.first + t.steps - 1), self._background(cycle + 1))
        else:
            table.run(c, self.sweep.t_stay, to=self._background(cycle + 1), sa=last)

    def forward[C: WordColumn](mut self, mut c: C) raises:
        for cycle in range(self.ground.task.cycles):  # driver-loop: over the cycles, each of which starts from the one before it
            self.assimilate[C](c, cycle)
            self.keep[C](c, cycle)

    # ---------------------------------------------------------------- the covariance
    def _solved[C: WordColumn](self, mut c: C, sweep: VariationalSweep) raises:
        """Refuses systems that have no answer, or none yet."""
        self.ground.table.run(c, self.t_bent, to=sweep.told, sa=sweep.cs)
        if told_count[C](c, sweep.told) > 0:
            raise Error("ValueError: " + self.ground.task.where + ": the cost bends down at the analysis, which is then not where it is least: it has no "
                        + "covariance and no gradient there")
        if sweep.going[C](c, self.ground) > 0:
            raise Error("ValueError: " + self.ground.task.where + ": the linear systems at the analysis have not settled after "
                        + String(max(_MOST_EXACT, self.ground.task.inner)) + " products: raise inner_max_iter, or give the observations larger errors")

    def covariance[C: WordColumn](mut self, mut c: C) raises:
        """The products of the analysis' covariance with the directions, at the spread sweep's dx, by window and direction."""
        ref s = self.spread[0]
        s.first = self.sweep.first
        ref table = self.ground.table
        table.run(c, s.t_blank_l, to=s.lam)
        for k in range(len(self.spread_rows)):  # small-loop(what a direction reads of its window)
            table.run(c, self.spread_rows[k])
        s.linearize[C](c, self.ground)
        table.run(c, s.t_blank_z, to=s.r)
        s.fall[C](c, self.ground, s.lam, s.r)
        s.solve[C](c, self.ground, self.ground.task.method == VM_NEWTON, K_EXACT, max(_MOST_EXACT, self.ground.task.inner))
        self._solved[C](c, s)
        s.rise[C](c, self.ground, s.d)

    # ---------------------------------------------------------------- the way back
    def records[C: WordColumn](self, mut c: C) raises -> List[Float64]:
        """The windows' records, by cycle, window and WS_*, on the host: once a call."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            lent_home_counted()
        var words = c.take(self.record, self.ground.task.cycles * self.ground.task.windows * WS_LEN)
        var numbers = List[Float64](capacity=len(words))
        for k in range(len(words)):  # small-loop(twelve numbers a window)
            numbers.append(dv(words[k]))
        return numbers^

    def backward[C: WordColumn](mut self, mut c: C) raises:
        """The gradients, after `forward`, of a number whose gradient in the states stands at `given`."""
        var numbers = self.records[C](c)
        var near = 1.0e-8 if self.sweep.calls() else 1.0e-12  # (squared; of the first slope, or of a standard deviation of the background: K_FLOOR)
        for k in range(self.ground.task.cycles * self.ground.task.windows):  # small-loop(the windows)
            if not (numbers[k * WS_LEN + WS_SLOPE] <= near * max(numbers[k * WS_LEN + WS_FIRST], 1.0 if self.ground.task.transform else 0.0)):
                raise Error("ValueError: " + self.ground.task.where + ": the analysis has a gradient where the cost is at its least, and the steps made have not "
                            + "come there: raise max_iter or inner_max_iter, or lower tol")
        var W = self.ground.task.windows
        var T = self.ground.task.steps
        var n = self.ground.task.n
        var K = self.ground.control
        var to_args = self.grad_args if self.ground.task.args_count > 0 else -1
        for from_last in range(self.ground.task.cycles):  # driver-loop: over the cycles from the last, each of which needs the one after it
            var cycle = self.ground.task.cycles - 1 - from_last
            self.observe[C](c, cycle)
            self.ground.table.run(c, self.sweep.t_copy, to=self.z, sa=self.controls + cycle * W * K)
            self.evaluate[C](c, cycle, self.z)
            self.gradient[C](c, self.z)
            self.ground.table.run(c, self.t_mu, sa=cycle * T * n)
            if from_last > 0:
                self._handed[C](c, to_args)
            self.sweep.back[C](c, self.ground, self.mu, False, to_args)
            self.ground.table.run(c, self.sweep.t_blank_z, to=self.sweep.r)
            self.sweep.fall[C](c, self.ground, self.mu, self.sweep.r)
            self.sweep.solve[C](c, self.ground, True, K_EXACT, max(_MOST_EXACT, self.ground.task.inner))
            self._solved[C](c, self.sweep)
            # ---- what moves with the answer: the exact product along it, with args' part taken off
            self.sweep.tangent[C](c, self.ground, self.sweep.d)
            self.sweep.adjoint[C](c, self.ground, self.sweep.yb, self.sweep.lam, True, to_args)
            self.ground.table.run(c, self.t_e)
            self._added[C](c, cycle)
        for k in range(len(self.ended)):  # small-loop(the sums of a call)
            self.ground.table.run(c, self.ended[k])

    def _handed[C: WordColumn](self, mut c: C, to_args: Int) raises:
        """What the background of the cycle after this one got, back through the model to this one's last state."""
        ref t = self.ground.task
        var last = self.sweep.at(self.mu, t.steps - 1, t.n)
        if not self.sweep.move.given():
            self.ground.table.run(c, self.sweep.t_stay_back, to=last, sa=self.next)
            return
        var step = self.sweep.first + t.steps - 1
        var to = to_args + self.ground.args_row(step) * t.args_count if to_args >= 0 else -1
        self.sweep.move.pull[C](c, self.ground.table, self.sweep.at(self.sweep.x, t.steps - 1, t.n), self.ground.args_at(step), -1, self.next, last, False, to)

    def _added[C: WordColumn](self, mut c: C, cycle: Int) raises:
        """One cycle's part of every gradient."""
        ref t = self.ground.task
        ref table = self.ground.table
        table.run(c, self.t_grad_seen, to=cycle * t.steps * t.m)
        if cycle == 0:
            table.run(c, self.t_grad_mean)
        else:
            table.run(c, self.t_next)
        table.run(c, self.t_sum_r)
        table.run(c, self.t_sum_b)
        for k in range(len(t.starts)):  # driver-loop: over the segments behind the first
            var step = t.starts[k] * t.windows * t.n
            table.run(c, self.t_sum_q, sa=step, sb=step)
        if t.size == 0:
            return
        if t.distances.address != 0:
            table.run(c, self.sweep.t_loose, sa=self.z)
            table.run(c, self.t_members_up)
            table.run(c, self.sweep.t_loose, sa=self.sweep.d)
            table.run(c, self.t_members_less)
        else:
            table.run(c, self.t_members_up, sb=self.z)
            table.run(c, self.t_members_less, sb=self.sweep.d)

    def close(mut self):
        """The programs' sessions ended, after the column's last wait."""
        self.sweep.close()
        for k in range(len(self.spread)):  # small-loop(none, or the covariance's sweep)
            self.spread[k].close()
        for k in range(len(self.blocks)):  # small-loop(none or one)
            self.blocks[k].columns.close()


def _evened(mut table: EnsembleTable, to: Int, src: Int, size: Int) -> Int:
    """A row that answers the mean of a matrix and its transpose."""
    var none = List[Int]()
    return table.mix([1, 1, size, size], placed(to, 0, 0, size, 1), placed(src, 0, 0, size, 1), 0.5, placed(src, 0, 0, 1, size), 0.5, none, 0.0)


def _blank(mut table: EnsembleTable, at: Int, count: Int) -> Int:
    """A row that sets `count` words from `at` on to 0."""
    var none = List[Int]()
    return table.mix([1, 1, 1, count], placed(at, 0, 0, 0, 1), none, 0.0, none, 0.0, none, 0.0)
