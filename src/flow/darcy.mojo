# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DARCY'S FLOW (lane S15), -div(k grad p) = s over a box of cells: pde.darcy and its transpose behind the C interface.

THE SCHEME. Finite volumes of cells with a value in the middle: through the face between two cells runs the harmonic mean of their k times the
difference of their p over h, what a layer of each in series lets through; through an open side 2 k p / h, the half cell to p = 0; through a closed one
nothing. The matrix A is symmetric and, on a box with an open side and k > 0, definite.

THE SOLVE: conjugate gradients, a batch at once, preconditioned by Poisson's equation on the same box solved outright (flow/box_poisson.mojo). Every
face's k lies between the least and the greatest of the cells', so the preconditioned matrix has its eigenvalues there too, and after m iterations the
error is under 2 ((r - 1) / (r + 1))^m of the first, r the square root of greatest / least, whatever the grid: some r ln(2 / tol) / 2 iterations, 7 r
at tol = 1e-6.

WHY NOT MULTIGRID, for which sizes and contrasts. sparse.linalg.multigrid_solve takes a matrix, not a coefficient's field, and makes its hierarchy by host and
float64 steps, one matrix at a time. For a batch of M media that is M hierarchies, made anew for every call and again for every gradient, before the
first cycle; here a batch is one launch set and nothing is made but the angles of one box. The iterations are 14 at a contrast of 4 and 70 at 100, on a box of
32 cells a side as on one of 1024 and between. They grow with r, though, which a hierarchy made of the matrix itself need not: at a contrast of 800 they pass
the default maxiter of 200, and from some thousands on one medium is better solved there, with this matrix. That is an argument from the counts, and no
timing of the two. It is said in the docs, and by a WARNING wherever a solve ends above tol (`DarcySolver.unmet`): an answer that has not converged is
never given without a word.

A member that has reached tol stands still from there on (its alpha and beta are 0), so its answer depends neither on the others nor on how often the
host looks (`_LOOK`).

THE GRADIENT, by the implicit function: with g the gradient in p, A lambda = g, one more solve; the one in s is lambda, and the one in k of a cell is
minus the sum over its faces of d(face's k) / dk (p_i - p_j) (lambda_i - lambda_j) / h^2. Where no side is open A has the constants as its kernel: s
and g are taken less their means, and p has the mean 0.

CARE, an iteration: the product, the two updates, the preconditioner, two sums. THE HOST'S READ, a wait and one word a member every `_LOOK` iterations and two at the
end: only the host can stop asking for launches, so that much has to come home; at most maxiter / _LOOK + 2 times a solve, and no array of the grid. State:
none."""
from cde.request import Answers, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_q, pk_s, pk_sqrt
from core.result_array import result_notices_append
from flow.box_poisson import BOX_OPEN, BoxPoisson, neighbour_of, sides_word
from flow.incompressible import MembersAdded
from flow.mode_steps import RowSums
from flow.request import (
    A_FIELD, A_FORCING, A_GRAD, F_TOL, Given, I_METHOD, I_STEPS, answer_words, axes_of, landed, lengths, lent_words, refuse_shape,
)
from flow.transform import FlowGrid, Laid
from pde.pde_body import pde_pick
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords

#: the iterations between two looks at which members still move
comptime _LOOK = 4
# the rows of the iteration's numbers, a number a member each
comptime _BB = 0      # |s|^2
comptime _RR = 1      # |r|^2
comptime _RZ = 2      # r . z
comptime _ALPHA = 3
comptime _BETA = 4
comptime _GOING = 5   # 1: the next iteration moves it
comptime _ROWS = 6


@always_inline
def harmonic(x: Float32, y: Float32) -> Float32:
    """2 x y / (x + y), 0 where both are 0. The quotient first: a product of two permeabilities in square metres is below every float32."""
    var sum = pk_a(x, y)
    return pk_m(pk_m(Float32(2), x), pk_q(y, sum)) if sum > Float32(0) else Float32(0)


@always_inline
def harmonic_slope(x: Float32, y: Float32) -> Float32:
    """Its derivative in x, 2 (y / (x + y))^2."""
    var sum = pk_a(x, y)
    var part = pk_q(y, sum) if sum > Float32(0) else Float32(0)
    return pk_m(Float32(2), pk_m(part, part))


struct FaceWeights(StiffCell):
    """a [members, i3 axes, n]: the harmonic mean of the k (b) of a cell and the one below along the axis, over h^2; through an open side 2 k."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var member = row // g.i3
        var axis = 3 - g.i3 + row - member * g.i3
        var k = b.unsafe_offset(member * g.n)
        var j = neighbour_of(i, g, axis, False)
        var mean = Float32(0)
        if j >= 0:
            mean = harmonic(k[unsafe_offset=i], k[unsafe_offset=j])
        elif j == -1:
            mean = pk_m(Float32(2), k[unsafe_offset=i])
        var over = pde_pick(axis, g.s0, g.s1, g.s2)
        a[unsafe_offset=u] = pk_m(pk_m(mean, over), over)


struct DarcyProduct(StiffCell):
    """a = A b over the faces' weights c and the cells' k, d."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var x = b.unsafe_offset(member * g.n)
        var here = x[unsafe_offset=i]
        var sum = Float32(0)
        for r in range(g.i3):  # small-loop(the axes)
            var axis = 3 - g.i3 + r
            var t = c.unsafe_offset((member * g.i3 + r) * g.n)
            var low = neighbour_of(i, g, axis, False)
            sum = pk_fma(t[unsafe_offset=i], pk_s(here, x[unsafe_offset=low] if low >= 0 else Float32(0)), sum)
            var high = neighbour_of(i, g, axis, True)
            if high >= 0:
                sum = pk_fma(t[unsafe_offset=high], pk_s(here, x[unsafe_offset=high]), sum)
            elif high == -1:
                var over = pde_pick(axis, g.s0, g.s1, g.s2)
                sum = pk_fma(pk_m(pk_m(pk_m(Float32(2), d[unsafe_offset=u]), over), over), here, sum)
        a[unsafe_offset=u] = sum


struct RowProducts(StiffCell):
    """a [members, i1, n] = b times c, and of a second row b times d."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var member = row // g.i1
        var at = member * g.n + u - row * g.n
        a[unsafe_offset=u] = pk_m(b[unsafe_offset=at], c[unsafe_offset=at] if row == member * g.i1 else d[unsafe_offset=at])


struct LessMean(StiffCell):
    """a = b less its row's mean, the sums in c; s3 = 1 / n."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_s(b[unsafe_offset=u], pk_m(g.s3, c[unsafe_offset=u // g.n]))


struct SharedRows(StiffCell):
    """a [members, n] = b, one row for all or one each (i1 words from one member's to the next)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        a[unsafe_offset=u] = b[unsafe_offset=member * g.i1 + u - member * g.n]


struct Started(StiffCell):
    """The numbers a of member u before the first iteration, from the sums b of r . r and r . z. i0 the members, s0 = tol^2."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var rr = b[unsafe_offset=2 * u]
        a[unsafe_offset=_BB * g.i0 + u] = rr
        a[unsafe_offset=_RR * g.i0 + u] = rr
        a[unsafe_offset=_RZ * g.i0 + u] = b[unsafe_offset=2 * u + 1]
        a[unsafe_offset=_ALPHA * g.i0 + u] = Float32(0)
        a[unsafe_offset=_BETA * g.i0 + u] = Float32(0)
        a[unsafe_offset=_GOING * g.i0 + u] = Float32(1) if rr > Float32(0) else Float32(0)


struct Stepped(StiffCell):
    """alpha = r . z / p . A p, the latter b; 0 of a member that stands."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var moves = a[unsafe_offset=_GOING * g.i0 + u] > Float32(0) and b[unsafe_offset=u] > Float32(0)
        a[unsafe_offset=_ALPHA * g.i0 + u] = pk_q(a[unsafe_offset=_RZ * g.i0 + u], b[unsafe_offset=u]) if moves else Float32(0)


struct Turned(StiffCell):
    """beta and whether member u goes on, from the sums b of the new r . r and r . z."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        if not (a[unsafe_offset=_ALPHA * g.i0 + u] != Float32(0)):
            a[unsafe_offset=_BETA * g.i0 + u] = Float32(0)
            a[unsafe_offset=_GOING * g.i0 + u] = Float32(0)
            return
        var rr = b[unsafe_offset=2 * u]
        var rz = b[unsafe_offset=2 * u + 1]
        a[unsafe_offset=_BETA * g.i0 + u] = pk_q(rz, a[unsafe_offset=_RZ * g.i0 + u])
        a[unsafe_offset=_RR * g.i0 + u] = rr
        a[unsafe_offset=_RZ * g.i0 + u] = rz
        a[unsafe_offset=_GOING * g.i0 + u] = Float32(1) if rr > pk_m(g.s0, a[unsafe_offset=_BB * g.i0 + u]) else Float32(0)


struct Moved(StiffCell):
    """x (a) += alpha p (c) and r (b) -= alpha A p (d); the numbers in e."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var alpha = e[unsafe_offset=_ALPHA * g.i0 + u // g.n]
        a[unsafe_offset=u] = pk_fma(alpha, c[unsafe_offset=u], a[unsafe_offset=u])
        b[unsafe_offset=u] = pk_fma(-alpha, d[unsafe_offset=u], b[unsafe_offset=u])


struct Directed(StiffCell):
    """p (a) = z (b) + beta p."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_fma(e[unsafe_offset=_BETA * g.i0 + u // g.n], a[unsafe_offset=u], b[unsafe_offset=u])


struct Remainder(StiffCell):
    """a = |r| / |s| of each member, 0 where s is 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var bb = b[unsafe_offset=_BB * g.i0 + u]
        a[unsafe_offset=u] = pk_sqrt(pk_q(b[unsafe_offset=_RR * g.i0 + u], bb)) if bb > Float32(0) else Float32(0)


struct PermeabilityBack(StiffCell):
    """a, the gradient in k (b) of p (c) and lambda (d): minus the sum over the cell's faces (module note)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var base = member * g.n
        var sum = Float32(0)
        for r in range(2 * g.i3):  # small-loop(the faces)
            var axis = 3 - g.i3 + r // 2
            var over = pde_pick(axis, g.s0, g.s1, g.s2)
            var j = neighbour_of(i, g, axis, r % 2 == 1)
            if j == -2:
                continue
            var slope = Float32(2)
            var dp = c[unsafe_offset=u]
            var dl = d[unsafe_offset=u]
            if j >= 0:
                slope = harmonic_slope(b[unsafe_offset=u], b[unsafe_offset=base + j])
                dp = pk_s(dp, c[unsafe_offset=base + j])
                dl = pk_s(dl, d[unsafe_offset=base + j])
            sum = pk_fma(pk_m(slope, pk_m(over, dp)), pk_m(over, dl), sum)
        a[unsafe_offset=u] = -sum


struct DarcyCall(Movable):
    var where: String
    var field: Given
    var source: Given
    var lead: List[Int]
    var box: List[Int]
    var members: Int
    var grid: FlowGrid
    var over: SIMD[DType.float32, 4]  # 1 / h of axes 0, 1, 2
    var sides: Int
    var open: Bool  # a side is open: the matrix is definite
    var tol: Float64
    var most: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.where = where.copy()
        self.field = Given(a, q, A_FIELD)
        self.source = Given(a, q, A_FORCING)
        var axes = axes_of(q, where)
        var rank = len(self.field.shape)
        if rank < axes or self.field.count < 1:
            refuse_shape(self.field, "permeability", "the grid's axes, and a batch's before them", where)
        self.lead = lead_of(self.field.shape, axes)
        self.members = f5_count(self.lead)
        self.box = List[Int]()
        for k in range(rank - axes, rank):  # small-loop(the axes)
            self.box.append(self.field.shape[k])
        if not same_shape(self.source.shape, self.box) and not same_shape(self.source.shape, self.field.shape):
            refuse_shape(self.source, "source", "the grid's shape, or permeability's", where)
        var side = lengths(a, q, f, axes, where)
        self.grid = FlowGrid(self.box, side)
        self.over = SIMD[DType.float32, 4](1.0)
        for k in range(axes):  # small-loop(the axes)
            self.over[3 - axes + k] = Float32(Float64(self.box[k]) / side[k])
        var kind = q[unsafe_offset=I_METHOD]
        self.sides = sides_word(List[Int](length=axes, fill=kind))
        self.open = kind == BOX_OPEN
        self.tol = f[unsafe_offset=F_TOL]
        if not (self.tol >= 0.0) or not (self.tol < 1.0):
            raise Error("ValueError: " + where + ": tol must be in [0, 1), got " + String(self.tol))
        self.most = q[unsafe_offset=I_STEPS]
        if self.most < 1:
            raise Error("ValueError: " + where + ": maxiter must be >= 1, got " + String(self.most))
        self.field.checked("permeability", where, False)
        self.source.checked("source", where, True)

    def shared(self) -> Bool:
        """One source for every member."""
        return self.source.count != self.field.count


struct DarcySolver[DEVICE: Bool](Movable):
    """The matrix of a batch of permeabilities and the iteration's arrays."""

    var box: BoxPoisson[Self.DEVICE]
    var members: Int
    var open: Bool
    var tol2: Float32
    var most: Int
    var g: StiffArgs
    var k: Int
    var faces: Int
    var r: Int
    var z: Int
    var p: Int
    var ap: Int
    var terms: Int
    var numbers: Int
    var pairs: RowSums
    var single: RowSums

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], call: DarcyCall) raises:
        var m = call.members
        var n = call.grid.points
        self.box = BoxPoisson[Self.DEVICE](col, call.grid, call.sides, call.over, m)
        self.members = m
        self.open = call.open
        self.tol2 = Float32(call.tol * call.tol)
        self.most = call.most
        self.g = self.box.g
        self.k = lent_words(col, call.field)
        self.faces = col.rent(m * call.grid.axes * n)
        self.r = col.rent(m * n)
        self.z = col.rent(m * n)
        self.p = col.rent(m * n)
        self.ap = col.rent(m * n)
        self.terms = col.rent(2 * m * n)
        self.numbers = col.rent(_ROWS * m)
        self.pairs = RowSums(col, 2 * m, n)
        self.single = RowSums(col, m, n)
        col.cells[FaceWeights](m * call.grid.axes * n, 12, self.g, StiffWords(a=self.faces, b=self.k))

    def _centred(mut self, mut col: StiffColumn[Self.DEVICE], x: Int) raises:
        """x less its mean, where nothing leaves the box."""
        if self.open:
            return
        var sums = self.single.of(col, x)
        col.cells[LessMean](self.members * self.g.n, 2, StiffArgs(n=self.g.n, s3=Float32(1.0 / Float64(self.g.n))), StiffWords(a=x, b=x, c=sums))

    def _pair_sums(mut self, mut col: StiffColumn[Self.DEVICE]) raises -> Int:
        """r . r and r . z of each member."""
        col.cells[RowProducts](2 * self.members * self.g.n, 1, StiffArgs(n=self.g.n, i1=2), StiffWords(a=self.terms, b=self.r, c=self.r, d=self.z))
        return self.pairs.of(col, self.terms)

    def solved(mut self, mut col: StiffColumn[Self.DEVICE], b: Int, apart: Int, x: Int) raises:
        """x [members, n] with A x = b, whose rows are `apart` words apart."""
        var m = self.members
        var count = m * self.g.n
        var by = StiffArgs(n=self.g.n, i0=m, s0=self.tol2)
        col.cells[SharedRows](count, 1, StiffArgs(n=self.g.n, i1=apart), StiffWords(a=self.r, b=b))
        self._centred(col, self.r)
        col.cells[Laid[0]](count, 1, StiffArgs(), StiffWords(a=x))
        self.box.solved(col, self.r, self.z)
        col.cells[Laid[1]](count, 1, StiffArgs(), StiffWords(a=self.p, b=self.z))
        var sums = self._pair_sums(col)
        col.cells[Started](m, 6, by, StiffWords(a=self.numbers, b=sums))
        var going = List[Float32](length=m, fill=Float32(0))
        for turn in range(self.most):  # driver-loop: over the iterations
            if turn % _LOOK == 0:
                col.home_into(self.numbers + 4 * _GOING * m, m, Int(going.unsafe_ptr()))
                var moving = False
                for k in range(m):  # admission: a word a member, which still move
                    moving = moving or going[k] > Float32(0)
                if not moving:
                    break
            col.cells[DarcyProduct](count, 24, self.g, StiffWords(a=self.ap, b=self.p, c=self.faces, d=self.k))
            col.cells[RowProducts](count, 1, StiffArgs(n=self.g.n, i1=1), StiffWords(a=self.terms, b=self.p, c=self.ap))
            sums = self.single.of(col, self.terms)
            col.cells[Stepped](m, 4, by, StiffWords(a=self.numbers, b=sums))
            col.cells[Moved](count, 4, by, StiffWords(a=x, b=self.r, c=self.p, d=self.ap, e=self.numbers))
            self.box.solved(col, self.r, self.z)
            sums = self._pair_sums(col)
            col.cells[Turned](m, 6, by, StiffWords(a=self.numbers, b=sums))
            col.cells[Directed](count, 2, by, StiffWords(a=self.p, b=self.z, e=self.numbers))
        self._centred(col, x)

    def unmet(self, mut col: StiffColumn[Self.DEVICE], of_what: String, where: String, mut texts: List[String]) raises:
        """The warning of the last `solved`, if a member's residual is above tol; none at tol = 0, which asks for maxiter iterations. Two words a member home."""
        if not (self.tol2 > Float32(0)):
            return
        var left = col.home(self.numbers + 4 * _BB * self.members, 2 * self.members)  # (the rows _BB and _RR)
        var count = 0
        var worst = Float32(0)
        for k in range(self.members):  # admission: two words a member
            if not (left[self.members + k] <= pk_m(self.tol2, left[k])):
                count += 1
                var part = pk_sqrt(pk_q(left[self.members + k], left[k]))
                worst = worst if part <= worst else part
        if count > 0:
            texts.append(where + ": the iteration stopped above tol, " + of_what + ", for " + String(count) + " of " + String(self.members)
                         + " media, after at most maxiter = " + String(self.most) + " iterations: " + String(worst) + " of the right side is left in the worst. Raise "
                         + "maxiter, which the contrast of the permeability asks for by its square root, or solve one medium of a contrast of thousands by "
                         + "sparse.linalg.multigrid_solve; a source in a cell of permeability 0 has no pressure")


def _told(mut answers: Answers, texts: List[String]):
    """The call's warnings beside its answers."""
    if len(texts) > 0:
        result_notices_append(answers.fields, texts, List[Int](length=len(texts), fill=MEMBER_NOTICE_CATEGORY_USER))


def darcy[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = DarcyCall(a, q, f, String("mojolearn.pde.darcy"))
    var col = StiffColumn[DEVICE]()
    var there = call.field.there or call.source.there
    var answers = Answers(there)
    var pressure = answers.place("pressure", call.field.shape)
    var residual = answers.place("residual", call.lead)
    var solver = DarcySolver[DEVICE](col, call)
    var source = lent_words(col, call.source)
    var words = answer_words(col, pressure, call.field.count, there)
    solver.solved(col, source, 0 if call.shared() else call.grid.points, words)
    var left = answer_words(col, residual, call.members, there)
    col.cells[Remainder](call.members, 4, StiffArgs(i0=call.members), StiffWords(a=left, b=solver.numbers))
    landed(col, words, pressure, call.field.count, there)
    landed(col, left, residual, call.members, there)
    var texts = List[String]()
    solver.unmet(col, "the pressure's", call.where, texts)
    solver.box.passes.release(col)
    _told(answers, texts)
    answers.mint(result)
    col.close()


def darcy_vjp[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Two solves: the pressure's and lambda's."""
    var call = DarcyCall(a, q, f, String("mojolearn.pde.darcy_vjp"))
    var given = Given(a, q, A_GRAD)
    if not same_shape(given.shape, call.field.shape):
        refuse_shape(given, "grad_pressure", "the shape of permeability", call.where)
    given.checked("grad_pressure", call.where, True)
    var col = StiffColumn[DEVICE]()
    var there = call.field.there or call.source.there or given.there
    var answers = Answers(there)
    var count = call.field.count
    var field_at = answers.place("grad_permeability", call.field.shape)
    var source_at = answers.place("grad_source", call.source.shape)
    var solver = DarcySolver[DEVICE](col, call)
    var lam = col.rent(count)
    var bar = lent_words(col, given)
    var texts = List[String]()
    solver.solved(col, bar, call.grid.points, lam)
    solver.unmet(col, "the gradient's", call.where, texts)
    var source_words = answer_words(col, source_at, call.source.count, there)
    if call.shared():
        col.cells[MembersAdded](call.source.count, call.members, StiffArgs(i0=call.grid.points, i1=call.members), StiffWords(a=source_words, b=lam))
    else:
        col.cells[Laid[1]](count, 1, StiffArgs(), StiffWords(a=source_words, b=lam))
    landed(col, source_words, source_at, call.source.count, there)
    var pressure = col.rent(count)
    var source = lent_words(col, call.source)
    solver.solved(col, source, 0 if call.shared() else call.grid.points, pressure)
    solver.unmet(col, "the pressure's", call.where, texts)
    var field_words = answer_words(col, field_at, count, there)
    col.cells[PermeabilityBack](count, 40, solver.g, StiffWords(a=field_words, b=solver.k, c=pressure, d=lam))
    landed(col, field_words, field_at, count, there)
    solver.box.passes.release(col)
    _told(answers, texts)
    answers.mint(result)
    col.close()
