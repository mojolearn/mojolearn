# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A STEP OF THE WEAK CONSTRAINT BY BLOCKS: the linearized window's quadratic cost solved without iterations, by the elimination that the fits of
integrate.multiple_shooting take (optimize/lsq_chain_cells.mojo, its cells over float64 words). assimilation/variational_sweep.mojo solves the same system by
conjugate gradients; the two are one answer but for rounding and for inner_tol.

THE SYSTEM. In the moves s_k of the states where the segments start, s_0 = z_0 and s_(k+1) = F_k s_k + e_(k+1), F_k the product of the model's tangents over
segment k, the quadratic cost is
    1/2 s_0' B^-1 s_0 + 1/2 sum_k (s_(k+1) - F_k s_k)' Q^-1 (s_(k+1) - F_k s_k) + 1/2 sum_k |R^-1/2 H M s_k|^2 - sum_k r_k' e_k
so segment k has the share  (F' Q^-1 F + what its steps observe, -F' Q^-1; ., Q^-1)  in (s_k, s_(k+1)), and B^-1 is the first one's: a chain of blocks with
no border, positive definite because B^-1 and Q^-1 are. Then e_k = s_k - F_(k-1) s_(k-1).

WHAT FITS. The chain asks for B^-1 and Q^-1, so it is made where the control is the state itself (control_variable_transform=False: the covariances as
matrices or variances, positive definite). With the transform the control counts in B^1/2 and Q^1/2, and either may be singular: a model that is exact in
some numbers of the state has no Q^-1, and its chain no blocks. An ensemble's part, a localization's and a background_root's numbers are more than the state's
and are in no segment; 'newton' and a gradient weigh the programs' second derivatives, which are in the products alone; the directions of a covariance
are right sides, many a window, where a share holds one; a program that is replayed in single precision keeps a tape for each column and step. All of those stay with the products.

THE COST RULE (`variational_chain_pays`): from the sizes alone, as optimize/lsq_chain.mojo `chain_pays`.

LAUNCHES of a step: the model once a step of time over W n columns, side by side, the observation, six of sums, two a level of the elimination. Nothing comes
home. MEMORY: about W n T (4 n + 3 m) + W S (9 n^2) words. State: none beyond the places of its words. Unsafe memory operations: none."""
from assimilation.table import placed
from assimilation.variational_sweep import VariationalGround, VariationalSweep
from assimilation.variational_words import (
    CS_LEN, HC_LEN, VC_CHAIN_BACK, VC_CHAIN_CONTROL, VC_CHAIN_EYES, VC_CHAIN_MERGE, VC_CHAIN_ROOT, VC_CHAIN_SHARE, VM_INCREMENTAL,
)
from optimize.lsq_chain_cells import ChainShape
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.words import OPT_LP_LAUNCH_WORDS, OPT_WS_WORDS


def variational_chain_pays(ground: VariationalGround, width: Int) -> Bool:
    """THE COST RULE: whether the windows' steps are solved by blocks (module note WHAT FITS; the programs are the caller's question). A solve by products
    takes two launches a step of time and some eight more an iteration, and in exact arithmetic as many iterations as the control has numbers, inner_max_iter
    at most; by blocks the launches of the module note, and one thread eliminates one node of a level: n pivot rows of 3 n + 1 words and a share of
    (2 n + 1)^2 from them. A launch is worth OPT_LP_LAUNCH_WORDS words (optimize/words.mojo). So many segments of a small state go by blocks and a large state
    by products; what the blocks hold has to fit a launch's workspace. REASONED, NOT MEASURED; no size is named and no vendor: the choice decides which way
    an answer is rounded, so it is the same everywhere."""
    ref t = ground.task
    var S = len(t.starts) + 1
    if t.transform or t.method != VM_INCREMENTAL or not t.solves or S < 2:
        return False
    var n = t.n
    var s = ChainShape(n, 0, t.windows, S)
    var columns = t.windows * n
    var held = t.steps * columns * (4 * n + 3 * t.m + width + 1) + 4 * columns * ground.control
    held += s.nodes() * (s.triangle() + s.pivots() + 2 * n * n)
    if held > OPT_WS_WORDS:
        return False
    var launches = t.steps + 2 * s.levels() + 12
    var blocks = launches * OPT_LP_LAUNCH_WORDS + s.levels() * 2 * n * s.over() * s.over()
    return blocks < min(t.inner, ground.control) * (2 * t.steps + 8) * OPT_LP_LAUNCH_WORDS


struct VariationalChain(Movable):
    """The words and the rows of the blocks of a call's windows."""

    var columns: VariationalSweep   # one system a window and a number of the state
    var head: Int
    var slopes: Int
    var weighed: Int
    var shares: Int
    var pivots: Int
    var t_x: Int
    var t_live: Int
    var t_weighed: Int
    var t_none: Int

    def __init__(out self, mut ground: VariationalGround, sweep: VariationalSweep):
        """`sweep`: the windows'. After its programs and before the column is made."""
        var W = ground.task.windows
        var T = ground.task.steps
        var n = ground.task.n
        var joins = len(ground.task.starts)
        var q_wide = ground.task.q_wide
        var metric_q = ground.metric_q
        var Q = W * n
        self.columns = VariationalSweep(ground, Q, sweep.width)
        var s = ChainShape(n, 0, W, joins + 1)
        ref room = ground.room
        self.head = room.take(HC_LEN + s.S + 1)
        self.slopes = room.take(joins * Q * n)
        self.weighed = room.take(joins * Q * n)
        self.shares = room.take(s.nodes() * s.triangle())
        self.pivots = room.take(s.nodes() * s.pivots())
        ref table = ground.table
        var none = List[Int]()
        # (a column reads its window's trajectory)
        self.t_x = table.mix([T, W, n, n], placed(self.columns.x, Q * n, n * n, n, 1), placed(sweep.x, W * n, n, 0, 1), 1.0, none, 0.0, none, 0.0)
        self.t_live = table.mix([1, T, W, n], placed(self.columns.live, 0, Q, n, 1), placed(sweep.live, 0, W, 1), 1.0, none, 0.0, none, 0.0)
        var to = placed(self.weighed, 0, Q * n, n, 1)
        if q_wide:
            self.t_weighed = table.sum([1, joins, Q, n, n, 1], to, placed(self.slopes, 0, Q * n, n, 0, 1), placed(metric_q, 0, 0, 0, n, 1))
        else:
            self.t_weighed = table.sum([1, joins, Q, n, 1, 1], to, placed(self.slopes, 0, Q * n, n, 1), placed(metric_q, 0, 0, 0, 1))
        self.t_none = table.mix([1, 1, W, CS_LEN], placed(sweep.cs, 0, 0, CS_LEN, 1), none, 0.0, none, 0.0, none, 0.0)

    def begin[C: WordColumn](self, mut c: C, ground: VariationalGround, sweep: VariationalSweep, windows: Int) raises:
        """The header, the programs, and no iteration counted. `windows`: the place of the windows' numbers."""
        ref t = ground.task
        var S = len(t.starts) + 1
        # (HC_*, in their order)
        var words: List[UInt64] = [
            UInt64(t.n), UInt64(t.windows), UInt64(S), UInt64(sweep.width), UInt64(1 if t.b_wide else 0), UInt64(1 if t.q_wide else 0), UInt64(ground.metric_b),
            UInt64(ground.metric_q), UInt64(self.columns.dx), UInt64(self.columns.ds), UInt64(self.slopes), UInt64(self.weighed), UInt64(sweep.r), UInt64(windows)]
        words.append(UInt64(0))
        for k in range(S - 1):  # small-loop(the segments behind the first)
            words.append(UInt64(t.starts[k]))
        words.append(UInt64(t.steps))
        c.put(self.head, words^)
        self.columns.begin[C](c, ground)
        ground.table.run(c, self.t_none)

    def solve[C: WordColumn](self, mut c: C, ground: VariationalGround, sweep: VariationalSweep) raises:
        """The least of each window's quadratic cost, whose right sides stand at the sweep's r, to its d. The trajectory stands at the sweep's x."""
        ref t = ground.task
        ref table = ground.table
        var n = t.n
        var Q = self.columns.systems
        var S = len(t.starts) + 1
        var s = ChainShape(n, 0, t.windows, S)
        table.run(c, self.t_x)
        table.run(c, self.t_live)
        c.run[VC_CHAIN_EYES](S * Q * n, 0, 0, 16, QuadArgs(self.head))
        var k = 0  # (the segments that have begun behind the first)
        for step in range(1, t.steps):  # driver-loop: over the steps, each of which starts from the one before it
            var before = self.columns.at(self.columns.dx, step - 1, n)
            var here = self.columns.at(self.columns.dx, step, n)
            if k < S - 1 and t.starts[k] == step:
                here = self.slopes + k * Q * n
                k += 1
            if sweep.move.given():
                self.columns.move.push[C](c, table, self.columns.at(self.columns.x, step - 1, n), ground.args_at(sweep.first + step - 1), step - 1, before, here)
            else:
                table.run(c, self.columns.t_stay, to=here, sa=before)
        for j in range(t.steps // self.columns.sights):  # driver-loop: over the launches of the observation, as the sweep's `states`
            self.columns.sight.push[C](c, table, self.columns.at(self.columns.x, j, n), ground.args_at(sweep.first + j), j, self.columns.at(self.columns.dx, j, n),
                                       self.columns.at(self.columns.dy, j, t.m))
        self.columns.whiten[C](c, ground)
        table.run(c, self.t_weighed)
        c.run[VC_CHAIN_SHARE](s.nodes() * s.triangle(), 0, 0, 2 * (t.steps // S + 1) * sweep.width + 2 * n + 16, QuadArgs(self.head, self.shares))
        # ---- the elimination, and the way back: s to the sweep's p, which is free between two solves
        var a = QuadArgs(self.head, self.shares, self.pivots, sweep.p, 0)
        var work = 2 * n * s.over() * s.over()
        for level in range(s.levels()):  # driver-loop: over the elimination's levels
            a.i4 = level
            c.run[VC_CHAIN_MERGE](s.B * s.pairs(level), 0, 0, work, a)
        c.run[VC_CHAIN_ROOT](s.B, 0, 0, work, a)
        a.i4 = -1
        c.run[VC_CHAIN_BACK](s.B, 0, 0, 2 * n * s.over(), a)
        for back in range(s.levels()):  # driver-loop: over the elimination's levels, the last first
            a.i4 = s.levels() - 1 - back
            c.run[VC_CHAIN_BACK](s.B * s.pairs(a.i4), 0, 0, 2 * n * s.over(), a)
        c.run[VC_CHAIN_CONTROL](ground.control * t.windows, 0, 0, 2 * n + 8, QuadArgs(self.head, sweep.p, sweep.d))
