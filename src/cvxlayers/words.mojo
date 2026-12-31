# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF THE CONVEX LAYERS: the plan one call shares, the forms of the objective, the statuses, where a problem's words lie and
the rule that spreads one large problem over the device. A leaf: numbers and places, no arithmetic of a solve.

THE PLAN (int32 words, the same for every problem of a batch): PW_* below, then the cones: where each second-order cone begins among the
rows and the count of rows (k + 1 words), then for each row its block, -1 for a row of the zero cone.

ROWS AND BLOCKS. The m rows stand in the order of the cones: z rows that are equations, l rows of the nonnegative cone, then the
second-order cones. A BLOCK is one nonnegative row or one second-order cone: l + k of them, each worked by one cell."""
from optimize.simplex_body import VI
from optimize.words import OPT_LP_LAUNCH_WORDS

# ---- the plan
comptime PW_N = 0
comptime PW_Z = 1
comptime PW_L = 2
comptime PW_K = 3
comptime PW_M = 4
comptime PW_FORM = 5
comptime PW_ROWS = 6       # FORM_SQUARES: the rows of C
comptime PW_MAXIT = 7
comptime PW_JOIN = 8       # 1: the rows are one array, and so are y and s; 0: the equations and the other rows are two
comptime PW_SP = 9         # numbers between two problems of an array, 0 where every problem reads the same one
comptime PW_SC = 10
comptime PW_SA = 11
comptime PW_SB = 12
comptime PW_SG = 13
comptime PW_SH = 14
comptime PW_SX = 15        # the backward's: the solution and the gradients given
comptime PW_SY = 16
comptime PW_SS = 17
comptime PW_SGX = 18
comptime PW_SGY = 19
comptime PW_SGS = 20
comptime PW_GIVEN = 21     # the backward's: bit 0 grad_x is given, 1 grad_y, 2 grad_s, 3 P
comptime PW_CONES = 24

# ---- the objective's quadratic term
comptime FORM_MATRIX = 0   # P, by its symmetric part; c
comptime FORM_IDENTITY = 1 # the plan's number times the identity; c
comptime FORM_SQUARES = 2  # C'C and -C'd, C in P's place and d in c's
comptime FORM_NEAREST = 3  # the identity and -v, v in c's place

# ---- how a solve ended
comptime ST_SOLVED = 0
comptime ST_LIMIT = 1
comptime ST_INFEASIBLE = 2
comptime ST_UNBOUNDED = 3
comptime ST_NUMERICAL = 4
comptime ST_NOT_CONVEX = 5

# ---- a problem's scalar words (at `CvLayout.sc`): float64 words, and the counts as plain integers
comptime SC_RUN = 0        # an integer: 1 while the iterations act
comptime SC_STATUS = 1     # an integer
comptime SC_NIT = 2        # an integer
comptime SC_STALLS = 3     # an integer
comptime SC_KAPPA = 4      # the cost's scale, a power of two
comptime SC_BNORM = 5
comptime SC_CNORM = 6
comptime SC_BEST = 7       # the least measure so far
comptime SC_BEST_MU = 8
comptime SC_MU = 9
comptime SC_SMU = 10       # sigma mu
comptime SC_ALPHA = 11
comptime SC_SHIFT_S = 12
comptime SC_SHIFT_Y = 13
comptime SC_OBJ = 14
comptime SC_BMAX = 15      # the greatest sizes in b, in c and in P, scaled: what the certificates are measured in
comptime SC_CMAX = 16
comptime SC_PMAX = 17
comptime SC_LEN = 18

#: the refinements of a forward solve and of the backward's one
comptime CV_REFINE = 2
comptime CV_ADJOINT_REFINE = 3


@fieldwise_init
struct CvShape(ImplicitlyCopyable, Movable):
    """The sizes of a problem: variables, equations, nonnegative rows, second-order cones, rows."""
    var n: Int
    var z: Int
    var l: Int
    var k: Int
    var m: Int

    @always_inline
    def blocks(self) -> Int:
        return self.l + self.k

    @always_inline
    def first(self, pi: VI, u: Int) -> Int:
        """Block u's first row."""
        return self.z + u if u < self.l else Int(pi[PW_CONES + u - self.l])

    @always_inline
    def end(self, pi: VI, u: Int) -> Int:
        """One past block u's last row."""
        return self.z + u + 1 if u < self.l else Int(pi[PW_CONES + u - self.l + 1])

    @always_inline
    def block(self, pi: VI, row: Int) -> Int:
        """The row's block, -1 for an equation."""
        return Int(pi[PW_CONES + self.k + 1 + row])


@always_inline
def cv_shape(pi: VI) -> CvShape:
    return CvShape(Int(pi[PW_N]), Int(pi[PW_Z]), Int(pi[PW_L]), Int(pi[PW_K]), Int(pi[PW_M]))


struct CvLayout(ImplicitlyCopyable, Movable):
    """Where a problem's 64-bit words lie. The forward's system has the variables and the equations (`nr` = n + z), the backward's the
    variables and every row (n + m)."""
    var nr: Int
    var p: Int      # n n, the quadratic term scaled
    var a: Int      # m n, the rows scaled
    var bt: Int     # n m: a variable a line: the rows in the scaling's coordinates; the backward's projected rows
    var kk: Int     # nr nr: the system, then its factor
    var c: Int      # n
    var rx: Int     # n
    var x: Int      # n
    var kept_x: Int # n: of the best iterate
    var b: Int      # m, and every vector of the rows after it
    var rho: Int
    var y: Int
    var s: Int
    var kept_y: Int
    var kept_s: Int
    var rp: Int
    var wr: Int     # W^-1 rp; the backward's gradient in s
    var w: Int      # the scaling; the backward's diagonal of H
    var u: Int      # W y = W^-1 s; the backward's first vector of H
    var q: Int      # the target of ds~ + dy~; the backward's second vector of H
    var t: Int
    var dy: Int
    var ds: Int
    var tmp: Int
    var eta: Int    # blocks: a cone's scale; the backward's first dot
    var rat: Int    # blocks: the greatest inverse step; the backward's second dot, and H's number
    var rhs: Int    # nr
    var sol: Int
    var res: Int
    var sc: Int
    var total: Int

    @always_inline
    def __init__(out self, g: CvShape, adjoint: Bool):
        var n = g.n
        var m = g.m
        var nb = max(g.blocks(), 1)
        self.nr = n + (m if adjoint else g.z)
        self.p = 0
        self.a = n * n
        self.bt = self.a + m * n
        self.kk = self.bt + n * m
        self.c = self.kk + self.nr * self.nr
        self.rx = self.c + n
        self.x = self.rx + n
        self.kept_x = self.x + n
        self.b = self.kept_x + n
        self.rho = self.b + m
        self.y = self.rho + m
        self.s = self.y + m
        self.kept_y = self.s + m
        self.kept_s = self.kept_y + m
        self.rp = self.kept_s + m
        self.wr = self.rp + m
        self.w = self.wr + m
        self.u = self.w + m
        self.q = self.u + m
        self.t = self.q + m
        self.dy = self.t + m
        self.ds = self.dy + m
        self.tmp = self.ds + m
        self.eta = self.tmp + m
        self.rat = self.eta + nb
        self.rhs = self.rat + 2 * nb
        self.sol = self.rhs + self.nr
        self.res = self.sol + self.nr
        self.sc = self.res + self.nr
        self.total = self.sc + SC_LEN


def cv_spread(g: CvShape, order: Int, batch: Int, iterations: Int) -> Bool:
    """THE COST RULE (optimize/words.mojo `opt_lp_spread`'s, for these systems): whether each problem takes every thread, a stage a launch,
    or stays whole in one thread beside the others. From the sizes alone, the same answer on every column; no word of an answer depends
    on it. An iteration works n^2 m / 2 (the system) + order^3 / 3 (its factor) numbers in one thread; spread it costs the batch's
    launches one after another: 2 a column of the factor and 2 a column of each of its two substitutions a solve, 1 + CV_REFINE solves
    for each of two directions, and about 40 more. `iterations` 0: the backward's one factor."""
    var solves = 2 * (1 + CV_REFINE) if iterations > 0 else 1 + CV_ADJOINT_REFINE
    var launches = order * (2 + 2 * solves) + 40
    return g.n * g.n * g.m // 2 + order * order * order // 3 >= batch * launches * OPT_LP_LAUNCH_WORDS
