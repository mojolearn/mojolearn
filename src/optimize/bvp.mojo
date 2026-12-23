# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate.solve_bvp (lane w751; scipy 1.18.1 `_bvp.py`), written against a column (optimize/quad_column.mojo):
collocation by a cubic spline, a damped Newton method whose steps are measured by |J^-1 r|, and a mesh refined where the
residual is large. The arithmetic is optimize/bvp_cells.mojo's: every node, interval and pair of blocks is a unit. The
driver reads a few numbers a Newton step and one number an interval a mesh, and holds the mesh.

Differences from scipy: the Jacobian without fun_jac or bc_jac is the program differentiated exactly, not by
differences; the linear system is solved by pairs of blocks, not by SuperLU; the smallest tolerance is 100 times the eps
of the programs' float32; a residual that is not a number ends the solution (scipy may call it converged)."""
from core.d64_words import dsqrt64, dv, dw
from optimize.bvp_cells import (
    BVH_B, BVH_D, BVH_F, BVH_FM, BVH_H, BVH_K, BVH_LEN, BVH_M, BVH_N, BVH_NUMBERS, BVH_R, BVH_S, BVH_SINGULAR,
    BVH_WORK, BVH_X, BVH_XM, BVH_YM, BVN_ALPHA, BVN_LEN, BV_BACK, BV_BLOCK, BV_CORE, BV_CORE_SOLVE, BV_COST, BV_ENDS,
    BV_FACTOR, BV_FORWARD, BV_JAC, BV_JAC_RHS, BV_MESH, BV_MIDDLE, BV_POINTS, BV_RESIDUAL, BV_RHS, BV_RMS, BV_ROWS,
    BV_SPLINE, BV_TRIAL, BV_UNMET, bvp_block_words, bvp_core_words, bvp_pair_words,
)
from optimize.quad_adaptive import QuadProgram
from optimize.quad_column import QuadColumn
from optimize.quad_words import QC_AT, QC_FIELD, QuadArgs, quad_runs
from optimize.quadpack import QP_EPS, QP_HUGE, qp_mul

#: the smallest tolerance: 100 eps of float32
comptime BVP_LEAST_TOL = Float64(1.1920928955078125e-05)
comptime BVP_CONVERGED = 0
comptime BVP_NODES = 1
comptime BVP_SINGULAR = 2
comptime BVP_ENDS = 3
comptime _MOST_JACOBIANS = 4
comptime _MOST_STEPS = 8
comptime _MOST_HALVINGS = 4
comptime _MOST_MESHES = 10


struct BvpProblem(Copyable, Movable):
    """The programs and the numbers of one call. `jac` and `bc_jac` are read where `has_jac` and `has_bc_jac` say so;
    `s` is the singular term's n x n matrix, or empty."""

    var fun: QuadProgram
    var bc: QuadProgram
    var jac: QuadProgram
    var bc_jac: QuadProgram
    var has_jac: Bool
    var has_bc_jac: Bool
    var n: Int
    var k: Int
    var s: List[Float64]
    var tol: Float64
    var bc_tol: Float64
    var max_nodes: Int

    def __init__(out self, fun: QuadProgram, bc: QuadProgram, n: Int, k: Int):
        self.fun = fun
        self.bc = bc
        self.jac = fun
        self.bc_jac = bc
        self.has_jac = False
        self.has_bc_jac = False
        self.n = n
        self.k = k
        self.s = List[Float64]()
        self.tol = 1e-3
        self.bc_tol = 1e-3
        self.max_nodes = 1000


struct BvpAnswer(Movable):
    """What the driver knows, and where the column holds the rest: y and its slopes, (n, m) each, and the spline's
    coefficients, (4, m - 1, n)."""

    var x: List[Float64]
    var p: List[Float64]
    var rms: List[Float64]
    var niter: Int
    var status: Int
    var y: Int
    var slopes: Int
    var spline: Int

    def __init__(out self):
        self.x = List[Float64]()
        self.p = List[Float64]()
        self.rms = List[Float64]()
        self.niter = 0
        self.status = BVP_CONVERGED
        self.y = 0
        self.slopes = 0
        self.spline = 0


struct _Level(ImplicitlyCopyable, Movable):
    """One level of the reduction: its blocks and right-hand sides, and the pairs it makes."""

    var count: Int
    var blocks: Int
    var sides: Int
    var pairs: Int
    var pair_sides: Int

    def __init__(out self, count: Int):
        self.count = count
        self.blocks = 0
        self.sides = 0
        self.pairs = 0
        self.pair_sides = 0


struct _Places(Movable):
    """Where the parts of a mesh of m nodes stand. What every mesh shares comes first, at the same places."""

    var numbers: Int
    var s: Int
    var work: Int
    var p: Int
    var p2: Int
    var x: Int
    var h: Int
    var xm: Int
    var y: Int
    var y2: Int
    var f: Int
    var ym: Int
    var fm: Int
    var r: Int
    var rows: Int
    var ends: Int
    var g: Int
    var gm: Int
    var gb: Int
    var step: Int
    var step2: Int
    var core: Int
    var told: Int  # the runs' counts, the runs' sums, the boundary residual: read together
    var f2: Int
    var slopes: Int
    var rms: Int
    var end: Int
    var levels: List[_Level]

    def __init__(out self, n: Int, k: Int, m: Int):
        var count = m - 1
        var width = n + k
        self.numbers = BVH_LEN
        self.s = self.numbers + BVN_LEN
        self.work = self.s + 3 * n * n
        self.p = self.work + n * (width + 1)
        self.p2 = self.p + k
        self.x = self.p2 + k
        self.h = self.x + m
        self.xm = self.h + count
        self.y = self.xm + count
        self.y2 = self.y + m * n
        self.f = self.y2 + m * n
        self.ym = self.f + m * n
        self.fm = self.ym + count * n
        self.r = self.fm + count * n
        self.rows = self.r + count * n
        self.ends = self.rows + 2 * m * (1 + width)
        self.g = self.ends + 2 * n + k
        self.gm = self.g + m * n * width
        self.gb = self.gm + count * n * width
        self.step = self.gb + width * (2 * n + k)
        self.step2 = self.step + m * n + k
        self.core = self.step2 + m * n + k
        self.told = self.core + bvp_core_words(n, k)
        self.f2 = self.told + quad_runs(count * n) + quad_runs(m * n + k) + width
        self.slopes = self.f2 + 2 * count * n
        self.rms = self.slopes + 2 * count * n
        var at = self.rms + count
        self.levels = List[_Level]()
        var left = count
        while True:  # small-loop(the levels: log2 of the intervals)
            var own = _Level(left)
            own.blocks = at
            at += left * bvp_block_words(n, k)
            own.sides = self.r
            if len(self.levels) > 0:
                own.sides = at
                at += left * n
            if left > 1:
                var pairs = (left + 1) // 2
                own.pairs = at
                at += pairs * bvp_pair_words(n, k)
                own.pair_sides = at
                at += pairs * n
            self.levels.append(own)
            if left == 1:
                break
            left = (left + 1) // 2
        self.end = at


struct _Bvp(Movable):
    """One call's places and accepted values; the column that holds them is each method's `c`."""

    var problem: BvpProblem
    var at: _Places
    var m: Int
    # the places of the accepted y, p and step, and of the ones tried
    var y: Int
    var p: Int
    var step: Int
    var y2: Int
    var p2: Int
    var step2: Int
    # what the last trial told: the residuals above the tolerance, |J^-1 r|^2, the largest boundary residual
    var unmet: Float64
    var cost: Float64
    var ends: Float64

    def __init__(out self, var problem: BvpProblem, m: Int):
        self.at = _Places(problem.n, problem.k, m)
        self.problem = problem^
        self.m = m
        self.y = self.at.y
        self.p = self.at.p
        self.step = self.at.step
        self.y2 = self.at.y2
        self.p2 = self.at.p2
        self.step2 = self.at.step2
        self.unmet = 0.0
        self.cost = 0.0
        self.ends = 0.0

    def head[C: QuadColumn](self, mut c: C, x: List[Float64]) raises:
        """The places and the mesh, at the start of a mesh."""
        var words = List[UInt64](length=BVH_LEN, fill=UInt64(0))
        var n = self.problem.n
        words[BVH_N] = UInt64(n)
        words[BVH_K] = UInt64(self.problem.k)
        words[BVH_M] = UInt64(self.m)
        words[BVH_SINGULAR] = UInt64(1 if len(self.problem.s) > 0 else 0)
        words[BVH_S] = UInt64(self.at.s)
        words[BVH_B] = UInt64(self.at.s + n * n)
        words[BVH_D] = UInt64(self.at.s + 2 * n * n)
        words[BVH_NUMBERS] = UInt64(self.at.numbers)
        words[BVH_WORK] = UInt64(self.at.work)
        words[BVH_X] = UInt64(self.at.x)
        words[BVH_H] = UInt64(self.at.h)
        words[BVH_XM] = UInt64(self.at.xm)
        words[BVH_F] = UInt64(self.at.f)
        words[BVH_YM] = UInt64(self.at.ym)
        words[BVH_FM] = UInt64(self.at.fm)
        words[BVH_R] = UInt64(self.at.r)
        c.put(0, words^)
        var mesh = List[UInt64](capacity=3 * self.m)
        for q in range(self.m):  # driver-loop: over the mesh
            mesh.append(dw(x[q]))
        for q in range(self.m - 1):  # driver-loop: over the mesh
            mesh.append(dw(x[q + 1] - x[q]))
        for q in range(self.m - 1):  # driver-loop: over the mesh
            mesh.append(dw(x[q] + 0.5 * (x[q + 1] - x[q])))
        c.put(self.at.x, mesh^)

    def answers[C: QuadColumn](self, mut c: C, program: QuadProgram, inputs: Int, dst: Int, count: Int) raises:
        """The program at `count` rows of inputs."""
        c.run[QC_AT](count, program.slots, 8 * program.slots,
                          QuadArgs(i0=inputs, i1=dst, i3=program.inputs, i5=program.outputs, i9=program.at))

    def residuals[C: QuadColumn](self, mut c: C, y: Int, p: Int) raises:
        """f at the nodes and the middles, the collocation residuals and the boundary conditions' of y and p."""
        var n = self.problem.n
        var count = self.m - 1
        var singular = len(self.problem.s) > 0
        var fun = self.problem.fun
        var work = 8 * n
        c.run[BV_ROWS](self.m, 0, work, QuadArgs(i1=self.at.x, i2=y, i3=p, i4=self.at.rows))
        self.answers(c, fun, self.at.rows, self.at.f, self.m)
        if singular:
            c.run[BV_RHS](self.m, 0, work * n, QuadArgs(i1=self.at.x, i2=y, i3=self.at.f, i4=1, i5=n))
        c.run[BV_MIDDLE](count, 0, work, QuadArgs(i2=y))
        c.run[BV_ROWS](count, 0, work, QuadArgs(i1=self.at.xm, i2=self.at.ym, i3=p, i4=self.at.rows))
        self.answers(c, fun, self.at.rows, self.at.fm, count)
        if singular:
            c.run[BV_RHS](count, 0, work * n, QuadArgs(i1=self.at.xm, i2=self.at.ym, i3=self.at.fm, i4=1, i5=n))
        c.run[BV_RESIDUAL](count, 0, work, QuadArgs(i2=y))
        c.run[BV_ENDS](1, 0, work, QuadArgs(i2=y, i3=p, i4=self.at.ends))
        self.answers(c, self.problem.bc, self.at.ends, self.boundary(), 1)

    def boundary(self) -> Int:
        """The boundary conditions' residual."""
        return self.at.told + quad_runs((self.m - 1) * self.problem.n) + quad_runs(self.unknowns())

    def unknowns(self) -> Int:
        return self.m * self.problem.n + self.problem.k

    def slope[C: QuadColumn](self, mut c: C, program: QuadProgram, given: Bool, own: QuadProgram, inputs: Int, dst: Int,
                             count: Int, skipped: Int) raises:
        """The Jacobian of `program` at `count` rows of inputs: the caller's program `own`, or its exact derivative."""
        if given:
            self.answers(c, own, inputs, dst, count)
            return
        var slots = 2 * program.slots + program.outputs
        c.run[BV_JAC](count, slots, 16 * program.slots * (program.inputs - skipped),
                           QuadArgs(i1=inputs, i2=dst, i3=program.inputs, i4=skipped, i5=program.outputs,
                                    i6=program.slots, i9=program.at))

    def factor[C: QuadColumn](self, mut c: C) raises -> Bool:
        """The Jacobian of the system at y and p, factored; whether it is singular."""
        var n = self.problem.n
        var k = self.problem.k
        var count = self.m - 1
        var singular = len(self.problem.s) > 0
        var work = 8 * n * n * (n + k)
        var fun = self.problem.fun
        c.run[BV_ROWS](self.m, 0, 8 * n, QuadArgs(i1=self.at.x, i2=self.y, i3=self.p, i4=self.at.rows))
        self.slope(c, fun, self.problem.has_jac, self.problem.jac, self.at.rows, self.at.g, self.m, 1)
        if singular:
            c.run[BV_JAC_RHS](self.m, 0, work, QuadArgs(i1=self.at.x, i2=self.at.g))
        c.run[BV_ROWS](count, 0, 8 * n, QuadArgs(i1=self.at.xm, i2=self.at.ym, i3=self.p, i4=self.at.rows))
        self.slope(c, fun, self.problem.has_jac, self.problem.jac, self.at.rows, self.at.gm, count, 1)
        if singular:
            c.run[BV_JAC_RHS](count, 0, work, QuadArgs(i1=self.at.xm, i2=self.at.gm))
        c.run[BV_BLOCK](count, 0, 2 * work, QuadArgs(i1=self.at.g, i2=self.at.gm, i3=self.at.levels[0].blocks))
        c.run[BV_ENDS](1, 0, 8 * n, QuadArgs(i2=self.y, i3=self.p, i4=self.at.ends))
        self.slope(c, self.problem.bc, self.problem.has_bc_jac, self.problem.bc_jac, self.at.ends, self.at.gb, 1, 0)
        var last = len(self.at.levels) - 1
        for l in range(last):  # driver-loop: over the levels of the reduction
            var own = self.at.levels[l]
            c.run[BV_FACTOR]((own.count + 1) // 2, 0, 16 * n * n * (2 * n + k),
                                  QuadArgs(i1=own.blocks, i2=self.at.levels[l + 1].blocks, i3=own.count, i4=own.pairs))
        c.run[BV_CORE](1, 0, 1, QuadArgs(i1=self.at.levels[last].blocks, i2=self.at.gb, i3=self.at.core))
        return c.take(self.at.core + bvp_core_words(n, k) - 1, 1)[0] != UInt64(0)

    def solve[C: QuadColumn](self, mut c: C, step: Int) raises:
        """J step = the residuals."""
        var n = self.problem.n
        var work = 8 * n * (2 * n + self.problem.k)
        var last = len(self.at.levels) - 1
        for l in range(last):  # driver-loop: over the levels of the reduction
            var own = self.at.levels[l]
            c.run[BV_FORWARD]((own.count + 1) // 2, 0, work,
                                   QuadArgs(i1=own.sides, i2=self.at.levels[l + 1].sides, i3=own.count, i4=own.pairs,
                                            i5=own.pair_sides))
        c.run[BV_CORE_SOLVE](1, 0, 1, QuadArgs(i1=self.at.levels[last].sides, i2=self.boundary(), i3=self.at.core,
                                                    i4=step))
        var l = last - 1
        while l >= 0:  # driver-loop: over the levels of the reduction, back
            var own = self.at.levels[l]
            c.run[BV_BACK]((own.count + 1) // 2, 0, work,
                                QuadArgs(i1=1 << l, i3=own.count, i4=own.pairs, i5=own.pair_sides, i6=step))
            l -= 1

    def measure[C: QuadColumn](mut self, mut c: C, step: Int) raises:
        """`unmet`, `cost` and `ends` of the last residuals and the step they give."""
        var residuals = (self.m - 1) * self.problem.n
        var first = quad_runs(residuals)
        var second = quad_runs(self.unknowns())
        c.run[BV_UNMET](first, 0, 8 * (residuals // first), QuadArgs(i1=residuals, i3=self.at.told))
        c.run[BV_COST](second, 0, 2 * (self.unknowns() // second),
                            QuadArgs(i1=step, i2=self.unknowns(), i3=self.at.told + first))
        var told = c.take(self.at.told, first + second + self.problem.n + self.problem.k)
        self.unmet = 0.0
        self.cost = 0.0
        self.ends = 0.0
        for r in range(first):  # driver-loop: over the runs' counts
            self.unmet += dv(told[r])
        for r in range(second):  # driver-loop: over the runs' sums, ascending
            self.cost += dv(told[first + r])
        for e in range(first + second, len(told)):  # small-loop(the boundary conditions)
            var v = abs(dv(told[e]))
            if not (v <= self.ends):
                self.ends = v
                if v != v:  # a NaN stays
                    break

    def newton[C: QuadColumn](mut self, mut c: C) raises -> Bool:
        """scipy's `solve_newton`: y and p of this mesh; whether the Jacobian was singular. The last residuals are those
        of the y and p it leaves."""
        self.residuals(c, self.y, self.p)
        var jacobians = 0
        var fresh = True
        var cost = Float64(0.0)
        for _ in range(_MOST_STEPS):  # driver-loop: over Newton's steps
            if fresh:
                if self.factor(c):
                    return True
                jacobians += 1
                self.solve(c, self.step)
                self.measure(c, self.step)
                cost = self.cost
            var alpha = Float64(1.0)
            for trial in range(_MOST_HALVINGS + 1):  # driver-loop: over the step's halvings
                c.put(self.at.numbers + BVN_ALPHA, List[UInt64](length=1, fill=dw(alpha)))
                c.run[BV_TRIAL](self.m + 1, 0, 4 * self.problem.n,
                                     QuadArgs(i1=self.y, i2=self.p, i3=self.step, i4=self.y2, i5=self.p2))
                self.residuals(c, self.y2, self.p2)
                self.solve(c, self.step2)
                self.measure(c, self.step2)
                if self.cost < qp_mul(1.0 - qp_mul(0.4, alpha), cost):
                    break
                if trial < _MOST_HALVINGS:
                    alpha = 0.5 * alpha
            var held = self.y  # the tried values are the accepted ones: the places change hands
            self.y = self.y2
            self.y2 = held
            held = self.p
            self.p = self.p2
            self.p2 = held
            if jacobians == _MOST_JACOBIANS:
                break
            if self.unmet == 0.0 and self.ends < self.problem.bc_tol:
                break
            fresh = alpha != 1.0
            if not fresh:  # a whole step: the next one takes the same Jacobian
                held = self.step
                self.step = self.step2
                self.step2 = held
                cost = self.cost
        return False

    def quality[C: QuadColumn](self, mut c: C) raises -> List[Float64]:
        """scipy's rms residual of each interval."""
        var n = self.problem.n
        var count = self.m - 1
        var width = 1 + n + self.problem.k
        c.run[BV_POINTS](2 * count, 0, 60 * n, QuadArgs(i2=self.y, i3=self.p, i4=self.at.rows, i5=self.at.slopes))
        self.answers(c, self.problem.fun, self.at.rows, self.at.f2, 2 * count)
        if len(self.problem.s) > 0:
            c.run[BV_RHS](2 * count, 0, 8 * n * n,
                               QuadArgs(i1=self.at.rows, i2=self.at.rows + 1, i3=self.at.f2, i4=width, i5=width))
        c.run[BV_RMS](count, 0, 40 * n, QuadArgs(i1=self.at.f2, i2=self.at.slopes, i3=self.at.rms))
        var words = c.take(self.at.rms, count)
        var rms = List[Float64](capacity=count)
        for i in range(count):  # driver-loop: over the mesh's intervals (which are cut)
            rms.append(dv(words[i]))
        return rms^

    def refine[C: QuadColumn](mut self, mut c: C, mut x: List[Float64], rms: List[Float64], added: Int) raises:
        """scipy's `modify_mesh`: a node into each interval whose residual is above the tolerance, two where it is 100
        times above; y there is the spline's."""
        var m = self.m + added
        var mesh = List[Float64](capacity=m)
        var words = List[UInt64](capacity=2 * m)
        var away = List[UInt64](capacity=m)
        for i in range(self.m - 1):  # driver-loop: over the mesh's intervals
            var parts = 1
            if rms[i] >= 100.0 * self.problem.tol:
                parts = 3
            elif rms[i] > self.problem.tol:
                parts = 2
            for part in range(parts):  # small-loop(an interval's parts)
                var next = x[i]
                if parts == 2 and part == 1:
                    next = 0.5 * (x[i] + x[i + 1])
                elif part == 1:
                    next = (2.0 * x[i] + x[i + 1]) / 3.0
                elif part == 2:
                    next = (x[i] + 2.0 * x[i + 1]) / 3.0
                mesh.append(next)
                words.append(UInt64(i))
                away.append(dw(next - x[i]))
        mesh.append(x[self.m - 1])
        words.append(UInt64(self.m - 2))
        away.append(dw(x[self.m - 1] - x[self.m - 2]))
        words.extend(away^)
        var next_at = _Places(self.problem.n, self.problem.k, m)
        var values = m * self.problem.n
        var asked = self.at.end
        var held = max(asked + 2 * m, next_at.y + values)  # clear of the old words and of where y goes
        c.room(self.at.end, held + values)
        c.put(asked, words^)
        c.run[BV_MESH](m, 0, 60 * self.problem.n, QuadArgs(i1=asked, i2=asked + m, i3=self.y, i4=held))
        c.room(held + values, next_at.end)
        c.run[QC_FIELD](values, 0, 1, QuadArgs(held, 1, next_at.y))
        self.at = next_at^
        self.m = m
        self.y = self.at.y
        self.y2 = self.at.y2
        self.step = self.at.step
        self.step2 = self.at.step2
        x = mesh^
        self.head(c, x)


def _pinv64(a: List[Float64], n: Int) -> List[Float64]:
    """The pseudoinverse of a small n x n matrix, by one-sided Jacobi rotations of its columns."""
    var u = a.copy()
    var v = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(the system's size)
        v[i * n + i] = 1.0
    for _ in range(60):  # small-loop(the sweeps: a few)
        var turned = False
        for p in range(n):  # small-loop(the pairs of columns)
            for q in range(p + 1, n):  # small-loop(the pairs of columns)
                var pp = Float64(0.0)
                var qq = Float64(0.0)
                var pq = Float64(0.0)
                for i in range(n):  # small-loop(the system's size)
                    pp += qp_mul(u[i * n + p], u[i * n + p])
                    qq += qp_mul(u[i * n + q], u[i * n + q])
                    pq += qp_mul(u[i * n + p], u[i * n + q])
                if abs(pq) <= qp_mul(1e-16, dsqrt64(pp) * dsqrt64(qq)) or pq == 0.0:
                    continue
                turned = True
                var zeta = (qq - pp) / (2.0 * pq)
                var t = 1.0 / (abs(zeta) + dsqrt64(1.0 + qp_mul(zeta, zeta)))
                if zeta < 0.0:
                    t = -t
                var cosine = 1.0 / dsqrt64(1.0 + qp_mul(t, t))
                var sine = qp_mul(cosine, t)
                for i in range(n):  # small-loop(the system's size)
                    var up = u[i * n + p]
                    var uq = u[i * n + q]
                    u[i * n + p] = qp_mul(cosine, up) - qp_mul(sine, uq)
                    u[i * n + q] = qp_mul(sine, up) + qp_mul(cosine, uq)
                    var vp = v[i * n + p]
                    var vq = v[i * n + q]
                    v[i * n + p] = qp_mul(cosine, vp) - qp_mul(sine, vq)
                    v[i * n + q] = qp_mul(sine, vp) + qp_mul(cosine, vq)
        if not turned:
            break
    var squares = List[Float64](length=n, fill=0.0)
    var most = Float64(0.0)
    for j in range(n):  # small-loop(the columns)
        for i in range(n):  # small-loop(the system's size)
            squares[j] += qp_mul(u[i * n + j], u[i * n + j])
        most = max(most, squares[j])
    var inverse = List[Float64](length=n * n, fill=0.0)
    for j in range(n):  # small-loop(the columns)
        if squares[j] <= qp_mul(1e-28, most) or squares[j] == 0.0:  # a singular value under 1e-14 of the largest
            continue
        for i in range(n):  # small-loop(the system's size)
            for l in range(n):  # small-loop(the system's size)
                inverse[i * n + l] += qp_mul(v[i * n + j], u[l * n + j]) / squares[j]
    return inverse^


def bvp_run[C: QuadColumn](mut c: C, var problem: BvpProblem, var x: List[Float64], y_address: Int,
                           p: List[Float64]) raises -> BvpAnswer:
    """scipy's `solve_bvp` from the mesh x, y's (n, m) numbers at y_address and p. The column holds what the answer
    gives the places of."""
    var answer = BvpAnswer()
    var n = problem.n
    var k = problem.k
    var tol = problem.tol
    var own = _Bvp(problem^, len(x))
    c.room(0, own.at.end + own.m * n)
    own.head(c, x)
    var numbers: List[UInt64] = [dw(x[0]), dw(1.0), dw(tol), dw(dsqrt64(3.0 / 7.0))]
    if len(own.problem.s) > 0:
        ref s = own.problem.s
        var inverse = _pinv64(s, n)
        var keep = List[Float64](length=n * n, fill=0.0)  # I - S+ S
        var rest = List[Float64](length=n * n, fill=0.0)  # I - S
        for i in range(n):  # small-loop(the system's size)
            for j in range(n):  # small-loop(the system's size)
                var one = Float64(1.0) if i == j else Float64(0.0)
                var product = Float64(0.0)
                for l in range(n):  # small-loop(the system's size)
                    product += qp_mul(inverse[i * n + l], s[l * n + j])
                keep[i * n + j] = one - product
                rest[i * n + j] = one - s[i * n + j]
        var slope = _pinv64(rest, n)
        for i in range(n * n):  # small-loop(the system's size)
            numbers.append(dw(s[i]))
        for i in range(n * n):  # small-loop(the system's size)
            numbers.append(dw(keep[i]))
        for i in range(n * n):  # small-loop(the system's size)
            numbers.append(dw(slope[i]))
    c.put(own.at.numbers, numbers^)
    var start = List[UInt64](capacity=k)
    for e in range(k):  # small-loop(the parameters)
        start.append(dw(p[e]))
    c.put(own.p, start^)
    c.put_array(own.at.end, y_address, own.m * n)
    # the caller's rows (a value's nodes together) to a node's words
    c.run[QC_FIELD](own.m * n, 0, 1, QuadArgs(i0=own.at.end, i1=1, i2=own.y, i3=n, i4=own.m))
    if len(own.problem.s) > 0:  # S y(a) = 0 from the start: a step of 0 at the first node
        c.put(own.step, List[UInt64](length=n, fill=UInt64(0)))
        c.run[BV_TRIAL](1, 0, n * n, QuadArgs(i1=own.y, i2=own.p, i3=own.step, i4=own.y, i5=own.p2))
    while True:  # driver-loop: over the meshes
        var singular = own.newton(c)
        answer.niter += 1
        answer.rms = own.quality(c)
        var added = 0
        var broken = False
        for i in range(len(answer.rms)):  # driver-loop: over the mesh's intervals
            var v = answer.rms[i]
            broken = broken or not (v <= QP_HUGE)
            if v >= 100.0 * tol:
                added += 2
            elif v > tol:
                added += 1
        if singular or broken:
            answer.status = BVP_SINGULAR
            break
        if own.m + added > own.problem.max_nodes:
            answer.status = BVP_NODES
            break
        if added > 0:
            own.refine(c, x, answer.rms, added)
        elif own.ends <= own.problem.bc_tol:
            answer.status = BVP_CONVERGED
            break
        elif answer.niter >= _MOST_MESHES:
            answer.status = BVP_ENDS
            break
    var count = own.m - 1
    answer.y = own.at.end
    answer.slopes = answer.y + own.m * n
    answer.spline = answer.slopes + own.m * n
    c.room(own.at.end, answer.spline + 4 * count * n)
    # and back: a row a value
    c.run[QC_FIELD](own.m * n, 0, 1, QuadArgs(i0=own.y, i1=1, i2=answer.y, i3=own.m, i4=n))
    c.run[QC_FIELD](own.m * n, 0, 1, QuadArgs(i0=own.at.f, i1=1, i2=answer.slopes, i3=own.m, i4=n))
    c.run[BV_SPLINE](count, 0, 40 * n, QuadArgs(i2=own.y, i3=answer.spline))
    if k > 0:
        var words = c.take(own.p, k)
        for e in range(k):  # small-loop(the parameters)
            answer.p.append(dv(words[e]))
    answer.x = x^
    return answer^
