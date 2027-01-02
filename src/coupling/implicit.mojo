# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PARTICIPANT SOLVED WITH ITS MATRICES, kind 'linearly-implicit': M u' = L u + f(t, u, r, args), L and M sparse or dense as the call gave them. A substep
of length h is the linearly implicit Euler step

    (M - h L) u+ = M u + h f(t + h, u, r at the substep's end, args),

backward Euler where f follows the time and the reads alone. A row without an entry in M is an equation without a time, 0 = L u+ + f.

THE MATRIX M - h L has the union of both's places (stiff/structure.mojo); all members stand in one block diagonal matrix, whose factorization is the linear
algebra unit's (stiff/iteration_matrix.mojo). Its structure is analysed once a call, its numbers are factored where a substep's length differs from the last
one's. No n x n array is made of a sparse one.

BACK. With lam the gradient in u+, (M - h L)^T mu = lam; then u gets M^T mu and the slope of (h f)^T mu, as the reads and args get it (coupling/actor.mojo), a number
of L at (i, j) gets h mu_i u+_j, one of M mu_i (u_j - u+_j), each summed over the members.

CARE: a substep is one product and one solve beside its program; nothing is allocated, and the host reads the one word of a factorization. State: none."""
from coupling.ask import CoupledAsk
from coupling.cells import PartMoved, RowProduct
from stiff.cells import Added, StoredGained, Zero
from stiff.column import StiffArgs, StiffColumn, StiffWords
from stiff.iteration_matrix import StiffFactor
from stiff.structure import StiffCsr, StiffLayout, StiffStored, stiff_laid, stiff_union


struct StoredSlopes(Movable):
    """The gradient in the numbers that one matrix argument stores, in their order: a window's, and all windows' together. `count` 0: not asked."""

    var count: Int
    var dense: Bool
    var rows: Int  # each number's row and column on the column
    var cols: Int
    var window: Int
    var total: Int

    def __init__(out self):
        self.count = 0
        self.dense = False
        self.rows = 0
        self.cols = 0
        self.window = 0
        self.total = 0

    def __init__[DEVICE: Bool](out self, mut col: StiffColumn[DEVICE], address: Int, dtype: Int, n: Int, where: String) raises:
        self = Self()
        var stored = StiffStored(address, dtype, n, where)
        self.count = stored.count
        self.dense = stored.dense
        if not stored.dense:
            self.rows = col.put_ints(stored.rows)
            self.cols = col.put_ints(stored.cols)
        self.window = col.rent(self.count)
        self.total = col.rent(self.count, True)

    def gain[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], members: Int, n: Int, scale: Float32, mu: Int, u: Int) raises:
        """The window's gains scale mu_i u_j."""
        col.cells[StoredGained](self.count, 4 * members, StiffArgs(n=n, i2=1 if self.dense else 0, i3=members, s0=scale),
                                StiffWords(a=self.window, b=mu, c=u, p=self.rows, q=self.cols))


struct PartSolve[DEVICE: Bool](Movable):
    """The matrices of one participant on the column, its factorizations, and the right side of a substep."""

    var members: Int
    var n: Int
    var entries: Int  # of M - h L, a member
    var linear: Int  # L's numbers at its places, for every member; M's, once
    var mass: Int
    var rows: StiffWords  # M by rows, and its transpose
    var back: StiffWords
    var each: Int  # the work of a row
    var factors: List[StiffFactor[Self.DEVICE]]  # of M - h L, and where a gradient is asked of its transpose
    var lengths: List[Float32]  # the h each was factored at last (-1: none)
    var right: Int  # a substep's right side; of a substep turned round mu
    var of_linear: StoredSlopes
    var of_mass: StoredSlopes
    var what: String

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], ask: CoupledAsk, which: Int, grad: Bool) raises:
        ref l = ask.linears[which]
        ref m = ask.masses[which]
        self.members = ask.members
        self.n = ask.people[which].n
        self.what = ask.where + ": the matrix " + ask.people[which].name + "_mass - h " + ask.people[which].name + "_linear of a substep of length h = "
        var places = stiff_union(l.rows, m.rows)
        self.entries = places.nnz()
        if self.entries == 0:
            raise Error("ValueError: " + self.what + "any is singular: neither has an entry")
        self.mass = col.put(stiff_laid(places, m.rows))
        self.linear = col.put(stiff_laid(places, l.rows))
        if self.members > 1:
            var one = self.linear
            self.linear = col.rent(self.members * self.entries)
            col.cells[PartMoved[False]](self.members * self.entries, 1, StiffArgs(n=self.entries, i0=self.entries), StiffWords(a=self.linear, b=one))
        self.rows = _laid(col, m.rows)
        self.back = StiffWords()
        self.each = 4 * (m.rows.nnz() // self.n + 1)
        self.right = col.rent(self.members * self.n)
        self.of_linear = StoredSlopes()
        self.of_mass = StoredSlopes()
        self.factors = List[StiffFactor[Self.DEVICE]]()
        self.lengths = List[Float32](length=2, fill=Float32(-1))
        var numbers = List[Int32]()
        var differential = List[Float32]()  # (no column is set apart)
        var layout = StiffLayout(places, m.rows, self.members, False, numbers, differential)
        var factor = StiffFactor[Self.DEVICE](col, layout, False)
        self.factors.append(factor^)
        if not grad:
            return
        var mass_back = m.rows.turned()
        self.back = _laid(col, mass_back)
        var turned = places.turned_places(numbers)
        var layout_back = StiffLayout(turned, mass_back, self.members, False, numbers, differential)
        var factor_back = StiffFactor[Self.DEVICE](col, layout_back, False)
        self.factors.append(factor_back^)
        if ask.matrix_gradients:
            if l.given:
                self.of_linear = StoredSlopes(col, l.address, l.dtype, self.n, ask.where)
            if m.given:
                self.of_mass = StoredSlopes(col, m.address, m.dtype, self.n, ask.where)

    def _ready(mut self, mut col: StiffColumn[Self.DEVICE], side: Int, h: Float32) raises:
        """Factorization `side` is that of length h."""
        if self.lengths[side] == h:
            return
        if not self.factors[side].factor(col, self.linear, self.mass, self.entries, Float32(1), h, Float32(0), False):
            raise Error("ValueError: " + self.what + String(h) + " is singular")
        self.lengths[side] = h

    def forward(mut self, mut col: StiffColumn[Self.DEVICE], h: Float32, state: Int, next: Int) raises:
        """The states after a substep into `next`; `right` holds h f."""
        self._ready(col, 0, h)
        col.cells[RowProduct[True]](self.members * self.n, self.each, StiffArgs(n=self.n, i0=self.n, i2=self.n),
                                    StiffWords(a=self.right, b=state, c=self.rows.c, p=self.rows.p, q=self.rows.q))
        self.factors[0].solve[DType.float32](self.right, next)

    def backward(mut self, mut col: StiffColumn[Self.DEVICE], h: Float32, state: Int, next: Int, slope: Int) raises:
        """`right` is mu, from `slope`, the gradient in the states after the substep; the matrices' numbers gain theirs."""
        self._ready(col, 1, h)
        self.factors[1].solve[DType.float32](slope, self.right)
        if self.of_linear.count > 0:
            self.of_linear.gain(col, self.members, self.n, h, self.right, next)
        if self.of_mass.count > 0:
            self.of_mass.gain(col, self.members, self.n, Float32(1), self.right, state)
            self.of_mass.gain(col, self.members, self.n, Float32(-1), self.right, next)

    def through_mass(self, mut col: StiffColumn[Self.DEVICE], slope: Int) raises:
        """`slope`, the gradient in the states before the substep, gains M^T mu."""
        col.cells[RowProduct[True]](self.members * self.n, self.each, StiffArgs(n=self.n, i0=self.n, i2=self.n),
                                    StiffWords(a=slope, b=self.right, c=self.back.c, p=self.back.p, q=self.back.q))

    def cleared(self, mut col: StiffColumn[Self.DEVICE]) raises:
        """A pass back begins: the window's gradients in the matrices are 0."""
        col.cells[Zero](self.of_linear.count, 1, StiffArgs(), StiffWords(a=self.of_linear.window))
        col.cells[Zero](self.of_mass.count, 1, StiffArgs(), StiffWords(a=self.of_mass.window))

    def gathered(self, mut col: StiffColumn[Self.DEVICE]) raises:
        """The last pass back of a window was the one that counts."""
        col.cells[Added](self.of_linear.count, 1, StiffArgs(), StiffWords(a=self.of_linear.total, b=self.of_linear.total, c=self.of_linear.window))
        col.cells[Added](self.of_mass.count, 1, StiffArgs(), StiffWords(a=self.of_mass.total, b=self.of_mass.total, c=self.of_mass.window))


def _laid[DEVICE: Bool](mut col: StiffColumn[DEVICE], a: StiffCsr) raises -> StiffWords:
    """A matrix by its rows on the column."""
    var p = col.put_ints(a.ptr)
    var q = col.put_ints(a.idx)
    var c = col.put(a.val)
    return StiffWords(c=c, p=p, q=q)
