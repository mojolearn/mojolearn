# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF u' = rate lap u + N(t, u) IN FOURIER SPACE, AND THEIR TRANSPOSE (lane S15): the one integrator of the spectral flows. The state is
[members, parts, modes], complex; N is the equation's own (`FlowRight`: flow/incompressible.mojo, flow/reaction.mojo); a step's numbers are
made once (flow/mode_table.mojo), so either method is the same few launches here.

THE TRANSPOSE. Cotangents are coefficients too: lambda_k is the transform of the gradient in the real field, so that the product of two real
fields is the sum over k of conj(lambda_k) v_k / points, and a number of a mode that multiplies v multiplies lambda. With X_4 the
cotangent of y+ and X_i that of stage Y_i, i = 3 .. 1,
    that of N(Y_i) is  B_i = sum_(m>i) A_mi X_m,    X_i = N'(Y_i)^T B_i,    that of y is  sum_(m>0) E_m X_m + N'(y)^T B_0,
and the gradient in the rate is the sum over the modes of conj(X_m) (dE_m y + sum_j dA_mj N(Y_j)) / points. It is the exact derivative of the
steps taken, no second equation.

The steps are walked by flow/march.mojo. A step's stages are made again beside its transpose, which reads them: two evaluations of N and one of its
transpose a stage.

CARE, a step: its four evaluations of N and four combinations; backward three more combinations and the transposes. No read-back, and no wait or
allocation but those of the Fourier passes (flow/transform.mojo WHAT A PASS LEAVES BEHIND); the times go as launch arguments. State: none."""
from core.pinned_scalar import pk_a, pk_fma, pk_m
from flow.march import MarchStep, copied
from flow.mode_table import MODE_ARK, MODE_ETDRK4, MODE_ROWS, MODE_STAGES, ModeTable, mode_row, mode_time
from flow.transform import FlowGrid
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords

comptime _RUN = 256


trait FlowRight:
    """An equation's N and its transpose, on coefficients whose modes not kept are 0."""

    comptime ON_DEVICE: Bool

    def value(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Float32, y: Int, into: Int, slot: Int) raises:
        """into = N(t, y). `slot`: where what the transpose reads of this evaluation is left, a stage's number; -1: no transpose follows."""
        ...

    def pulled(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Float32, lam: Int, into: Int, slot: Int) raises:
        """into = N'(t, y)^T lam, y that of the last evaluation in `slot`; the gradients in N's own numbers gain theirs."""
        ...


struct StepSum(StiffCell):
    """a = E y + sum_(j < i5) A_j N_j, one member's part and mode: y is b and the N_j stand in c, i3 complex words apart; d the table, from row i4
    on. n the modes, i0 the parts, i1 and i2 how far a member's and a part's rates are apart."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var t = _numbers(u, g, d).unsafe_offset(g.i4 * g.n)
        var re = pk_m(t[unsafe_offset=0], b[unsafe_offset=2 * u])
        var im = pk_m(t[unsafe_offset=0], b[unsafe_offset=2 * u + 1])
        for j in range(g.i5):  # small-loop(the stages before)
            var x = t[unsafe_offset=(j + 1) * g.n]
            re = pk_fma(x, c[unsafe_offset=2 * (j * g.i3 + u)], re)
            im = pk_fma(x, c[unsafe_offset=2 * (j * g.i3 + u) + 1], im)
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


@always_inline
def _numbers(u: Int, g: StiffArgs, table: FPtr) -> FPtr:
    """The first number of word u's mode at its rate."""
    var row = u // g.n
    var member = row // g.i0
    var rate = member * g.i1 + (row - member * g.i0) * g.i2
    return table.unsafe_offset(rate * MODE_ROWS * g.n + (u - row * g.n))


struct StageBack(StiffCell):
    """a = B_i, i = i4: the sum over m = i + 1 .. 4 of A_mi X_m, the X_m in c, i3 complex words apart."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var t = _numbers(u, g, d)
        var re = Float32(0)
        var im = Float32(0)
        for m in range(g.i4 + 1, MODE_STAGES + 1):  # small-loop(the later stages and the step)
            var x = t[unsafe_offset=(mode_row(m) + 1 + g.i4) * g.n]
            re = pk_fma(x, c[unsafe_offset=2 * (m * g.i3 + u)], re)
            im = pk_fma(x, c[unsafe_offset=2 * (m * g.i3 + u) + 1], im)
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


struct StartBack(StiffCell):
    """a = X_0 + sum_(m = 1 .. 4) E_m X_m, the X_m in c: the cotangent of the step's start. a may be X_4."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var t = _numbers(u, g, d)
        var re = c[unsafe_offset=2 * u]
        var im = c[unsafe_offset=2 * u + 1]
        for m in range(1, MODE_STAGES + 1):  # small-loop(the stages and the step)
            var x = t[unsafe_offset=mode_row(m) * g.n]
            re = pk_fma(x, c[unsafe_offset=2 * (m * g.i3 + u)], re)
            im = pk_fma(x, c[unsafe_offset=2 * (m * g.i3 + u) + 1], im)
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


struct RateBack(StiffCell):
    """a += the part of word u in the rate's gradient, times points: sum_m Re conj(X_m) (dE_m y + sum_j dA_mj N_j). b is y, c the N_j, e the X_m, d
    the slopes' table."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var t = _numbers(u, g, d)
        var sum = a[unsafe_offset=u]
        for m in range(1, MODE_STAGES + 1):  # small-loop(the stages and the step)
            var at = mode_row(m)
            var re = pk_m(t[unsafe_offset=at * g.n], b[unsafe_offset=2 * u])
            var im = pk_m(t[unsafe_offset=at * g.n], b[unsafe_offset=2 * u + 1])
            for j in range(m):  # small-loop(the stages before)
                var x = t[unsafe_offset=(at + 1 + j) * g.n]
                re = pk_fma(x, c[unsafe_offset=2 * (j * g.i3 + u)], re)
                im = pk_fma(x, c[unsafe_offset=2 * (j * g.i3 + u) + 1], im)
            sum = pk_fma(e[unsafe_offset=2 * (m * g.i3 + u)], re, sum)
            sum = pk_fma(e[unsafe_offset=2 * (m * g.i3 + u) + 1], im, sum)
        a[unsafe_offset=u] = sum


struct RunSum(StiffCell):
    """a [rows, i0] = the sums of b [rows, n] in runs of 256, ascending within one."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.i0
        var first = (u - row * g.i0) * _RUN
        var sum = Float32(0)
        for k in range(first, min(first + _RUN, g.n)):  # small-loop(a run's terms)
            sum = pk_a(sum, b[unsafe_offset=row * g.n + k])
        a[unsafe_offset=u] = sum


struct RateSum(StiffCell):
    """a[v] = s0 times the sum of the i0 numbers of b that are rate v's: number v i1 + k i2."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var sum = Float32(0)
        for k in range(g.i0):  # small-loop(a member's parts, or a part's members)
            sum = pk_a(sum, b[unsafe_offset=u * g.i1 + k * g.i2])
        a[unsafe_offset=u] = pk_m(g.s0, sum)


struct RowSums(Movable):
    """The sums of `rows` rows of `wide` numbers, in runs of 256 and the runs' sums so again: one order on every column. Its words are rented once, for
    sums made again in a loop."""

    var levels: List[Int]
    var rows: Int
    var wide: Int

    def __init__[DEVICE: Bool](out self, mut col: StiffColumn[DEVICE], rows: Int, wide: Int) raises:
        self.levels = List[Int]()
        self.rows = rows
        self.wide = wide
        var n = wide
        while True:  # driver-loop: over the levels of a sum
            n = (n + _RUN - 1) // _RUN
            self.levels.append(col.rent(rows * n))
            if n == 1:
                break

    def of[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], values: Int) raises -> Int:
        """The address of the `rows` sums, which the next call writes over."""
        var at = values
        var n = self.wide
        for level in range(len(self.levels)):  # driver-loop: over the levels of a sum
            var runs = (n + _RUN - 1) // _RUN
            col.cells[RunSum](self.rows * runs, _RUN, StiffArgs(n=n, i0=runs), StiffWords(a=self.levels[level], b=at))
            at = self.levels[level]
            n = runs
        return at


def rows_summed[DEVICE: Bool](mut col: StiffColumn[DEVICE], values: Int, rows: Int, wide: Int) raises -> Int:
    """`RowSums` once."""
    return RowSums(col, rows, wide).of(col, values)


def rates_summed[DEVICE: Bool](mut col: StiffColumn[DEVICE], terms: Int, members: Int, parts: Int, wide: Int, by_member: Bool, by_part: Bool, scale: Float32,
                               into: Int) raises:
    """The gradient in a batch's rates out of the terms [members, parts, wide]: into[v] = scale times the sum of those of rate v, which is a member's
    (`by_member`), a part's (`by_part`) or every one's."""
    var sums = rows_summed(col, terms, members * parts, wide)
    if by_member:
        col.cells[RateSum](members, parts, StiffArgs(i0=parts, i1=parts, i2=1, s0=scale), StiffWords(a=into, b=sums))
    elif by_part:
        col.cells[RateSum](parts, members, StiffArgs(i0=members, i1=1, i2=parts, s0=scale), StiffWords(a=into, b=sums))
    else:
        var total = rows_summed(col, sums, 1, members * parts)
        col.cells[RateSum](1, 1, StiffArgs(i0=1, s0=scale), StiffWords(a=into, b=total))


struct ModeSteps[R: FlowRight & Movable & Deinitable](MarchStep, Movable):
    """A run's states and its steps."""

    comptime ON_DEVICE = Self.R.ON_DEVICE

    var right: Self.R
    var grid: FlowGrid
    var members: Int
    var parts: Int
    var wide: Int  # complex words of a state
    var apart: StiffArgs  # what every combination reads: n, i0 .. i3
    var rates: Int  # how many
    var method: Int
    var dt: Float32
    var table: Int
    var slopes: Int  # 0: the rate's gradient is not asked
    var rows: Int  # N of the stages
    var stages: Int  # the stages' states
    var bars: Int  # X_0 .. X_4
    var back: Int
    var gained: Int

    def __init__(out self, mut col: StiffColumn[Self.R.ON_DEVICE], var right: Self.R, grid: FlowGrid, members: Int, parts: Int, rate: Int, rates: Int,
                 by_member: Int, by_part: Int, method: Int, dt: Float64, pulls: Bool, slopes: Bool) raises:
        """`rate`: the address of `rates` numbers, member m's part c reading number m by_member + c by_part."""
        self.right = right^
        self.grid = grid.copy()
        self.members = members
        self.parts = parts
        self.wide = members * parts * grid.points
        self.apart = StiffArgs(n=grid.points, i0=parts, i1=by_member, i2=by_part, i3=self.wide)
        self.rates = rates
        self.method = method
        self.dt = Float32(dt)
        self.table = col.rent(rates * MODE_ROWS * grid.points)
        self.slopes = 0
        self.rows = col.rent(MODE_STAGES * 2 * self.wide)
        self.stages = col.rent(2 * self.wide)
        self.bars = 0
        self.back = 0
        self.gained = 0
        self._made[False](col, rate, self.table)
        if pulls:
            self.bars = col.rent((MODE_STAGES + 1) * 2 * self.wide)
            self.back = col.rent(2 * self.wide)
            if slopes:
                self.slopes = col.rent(rates * MODE_ROWS * grid.points)
                self.gained = col.rent(self.wide, True)
                self._made[True](col, rate, self.slopes)

    def _made[SLOPE: Bool](self, mut col: StiffColumn[Self.R.ON_DEVICE], rate: Int, into: Int) raises:
        var g = self.grid.args(s3=self.dt)
        var x = StiffWords(a=into, b=rate)
        if self.method == MODE_ARK:
            col.cells[ModeTable[MODE_ARK, SLOPE]](self.rates * self.grid.points, 200, g, x)
        else:
            col.cells[ModeTable[MODE_ETDRK4, SLOPE]](self.rates * self.grid.points, 200, g, x)

    def _with(self, i4: Int, i5: Int = 0) -> StiffArgs:
        var g = self.apart
        g.i4 = i4
        g.i5 = i5
        return g

    def _time(self, step: Int, stage: Int) -> Float32:
        """A stage's time, a whole step's count times dt and not a running sum."""
        return pk_m(pk_a(Float32(step), mode_time(self.method, stage)), self.dt)

    def step(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, new: Int) raises:
        """Step `step` from the state y into `new`; the stages' N are left in `rows`. new = 0: the stages alone, which its transpose reads."""
        self.right.value(col, self._time(step, 0), y, self.rows, 0 if new == 0 else -1)
        for i in range(1, MODE_STAGES):  # driver-loop: over the stages
            col.cells[StepSum](self.wide, 4 * i, self._with(mode_row(i), i), StiffWords(a=self.stages, b=y, c=self.rows, d=self.table))
            self.right.value(col, self._time(step, i), self.stages, self.rows + 8 * i * self.wide, i if new == 0 else -1)
        if new != 0:
            col.cells[StepSum](self.wide, 16, self._with(mode_row(MODE_STAGES), MODE_STAGES), StiffWords(a=new, b=y, c=self.rows, d=self.table))

    def words(self) -> Int:
        return 2 * self.wide

    def step_back(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, lam: Int) raises:
        """`lam`, the gradient in the state after step `step`, becomes the one in the state y before it."""
        self.step(col, step, y, 0)
        var each = 8 * self.wide
        copied(col, self.bars + MODE_STAGES * each, lam, 2 * self.wide)
        for i in range(MODE_STAGES - 1, -1, -1):  # driver-loop: over the stages, the last first
            col.cells[StageBack](self.wide, 16, self._with(i), StiffWords(a=self.back, c=self.bars, d=self.table))
            self.right.pulled(col, self._time(step, i), self.back, self.bars + i * each, i)
        if self.slopes != 0:
            col.cells[RateBack](self.wide, 60, self.apart, StiffWords(a=self.gained, b=y, c=self.rows, d=self.slopes, e=self.bars))
        col.cells[StartBack](self.wide, 16, self.apart, StiffWords(a=lam, c=self.bars, d=self.table))

    def rate_gradient(mut self, mut col: StiffColumn[Self.R.ON_DEVICE], into: Int) raises:
        """The gradient in every rate, after the steps backward."""
        var scale = Float32(1.0 / Float64(self.grid.points))
        rates_summed(col, self.gained, self.members, self.parts, self.grid.points, self.apart.i1 != 0, self.apart.i2 != 0, scale, into)
