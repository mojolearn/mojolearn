# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATES A SPREAD INTEGRATION WENT THROUGH (lane S11): at each of its steps the state and its slope, on the column, and the cubic Hermite
polynomial between two of them. The rows of a call without t_eval are these, and the adjoint (stiff/adjoint.mojo) reads the forward state at any
time from them: third order between steps, so its error is that of a step h^4 |y''''| / 384, under the steps' own.

Rows are kept in parts of STIFF_PART steps, each rented when the one before is full: nothing is copied as the run grows. Time lookup is a
bisection on the host over the steps' times. W: the integration's word. State: none."""
from core.width_words import ule, uneg
from pkpd.width_steps import WPtr, ofma, oint, om, omax, omin, oq, os
from stiff.cells import CopiedOf, SecantAt
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords, word_bytes

comptime STIFF_PART = 64


struct Hermite[W: DType](StiffWordCell):
    """a = s0 b + s1 c + s2 d + s3 e."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = ofma(g.s3, e[unsafe_offset=u], ofma(g.s2, d[unsafe_offset=u], ofma(g.s1, c[unsafe_offset=u],
                                                                                       om(g.s0, b[unsafe_offset=u]))))


def hermite_between[DEVICE: Bool, W: DType, //](mut col: StiffColumn[DEVICE], m: Int, h: Scalar[W], x: Scalar[W], y0: Int, y1: Int, f0: Int, f1: Int,
                                                dst: Int) raises:
    """The state at the fraction x of a step h from (y0, f0) to (y1, f1)."""
    var one = oint[W](1)
    var r = os(one, x)
    var s1 = om(om(x, x), ofma(oint[W](-2), x, oint[W](3)))
    var hx = om(h, x)
    col.word_cells[Hermite[W]](m, 4, StiffArgsOf[W](s0=os(one, s1), s1=s1, s2=om(om(hx, r), r), s3=uneg(om(om(hx, x), r))),
                               StiffWords(a=dst, b=y0, c=y1, d=f0, e=f1))


struct StiffPathOf[W: DType](Movable):
    comptime BYTES = word_bytes[Self.W]()
    var m: Int
    var times: List[Scalar[Self.W]]
    var parts: List[Int]  # the address of each part: STIFF_PART states, then as many slopes
    var slopes: Bool
    var end: Scalar[Self.W]  # the time the adjoint starts from: its own time is end - tl

    def __init__(out self, m: Int, slopes: Bool):
        self.m = m
        self.times = List[Scalar[Self.W]]()
        self.parts = List[Int]()
        self.slopes = slopes
        self.end = oint[Self.W](0)

    @always_inline
    def row(self, k: Int) -> Int:
        return self.parts[k // STIFF_PART] + Self.BYTES * (k % STIFF_PART) * self.m

    @always_inline
    def slope_row(self, k: Int) -> Int:
        return self.row(k) + Self.BYTES * STIFF_PART * self.m

    def _copied[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], dst: Int, src: Int) raises:
        col.word_cells[CopiedOf[Self.W]](self.m, 1, StiffArgsOf[Self.W](s0=oint[Self.W](1)), StiffWords(a=dst, b=src))

    def take[DEVICE: Bool](mut self, mut col: StiffColumn[DEVICE], tl: Scalar[Self.W], y: Int, slope: Int) raises:
        """One more step."""
        var k = len(self.times)
        if k % STIFF_PART == 0:
            self.parts.append(col.room[Self.W](STIFF_PART * self.m * (2 if self.slopes else 1)))
        self.times.append(tl)
        self._copied(col, self.row(k), y)
        if self.slopes:
            self._copied(col, self.slope_row(k), slope)

    def mend_start[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], mask: Int, n: Int) raises:
        """The start's slopes of the algebraic variables (`mask`: not 0 there), which no equation of the start gives: those of the line to the first
        step's end, so the polynomial of that step is a line's there and not one that stands still."""
        col.word_cells[SecantAt[Self.W]](self.m, 2, StiffArgsOf[Self.W](n=n, s0=os(self.times[1], self.times[0])),
                                         StiffWords(a=self.slope_row(0), b=self.row(0), c=self.row(1), d=mask))

    def step_of(self, tl: Scalar[Self.W]) -> Int:
        """The step that holds tl: the largest k with times[k] <= tl, at most the last but one."""
        var low = 0
        var high = len(self.times) - 1
        while high - low > 1:  # small-loop(a bisection)
            var mid = (low + high) // 2
            if ule(self.times[mid], tl):
                low = mid
            else:
                high = mid
        return low

    def _part(self, k: Int, tl: Scalar[Self.W], h: Scalar[Self.W]) -> Scalar[Self.W]:
        """The fraction of step k, h long, at tl: from 0 to 1."""
        return omin(omax(oq(os(tl, self.times[k]), h), oint[Self.W](0)), oint[Self.W](1))

    def slope_at[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], tl: Scalar[Self.W], dst: Int) raises:
        """The slope in the run's own time of the polynomial that `state_at` reads: with x the step's fraction, 6 x (1 - x) / h times the states'
        difference, (1 - x) (1 - 3 x) and x (3 x - 2) times the two slopes."""
        if len(self.times) < 2:
            self._copied(col, dst, self.slope_row(0))
            return
        var k = self.step_of(tl)
        var h = os(self.times[k + 1], self.times[k])
        var x = self._part(k, tl, h)
        var one = oint[Self.W](1)
        var r = os(one, x)
        var rise = oq(om(oint[Self.W](6), om(x, r)), h)
        col.word_cells[Hermite[Self.W]](
            self.m, 4,
            StiffArgsOf[Self.W](s0=uneg(rise), s1=rise, s2=om(r, ofma(oint[Self.W](-3), x, one)), s3=om(x, ofma(oint[Self.W](3), x, oint[Self.W](-2)))),
            StiffWords(a=dst, b=self.row(k), c=self.row(k + 1), d=self.slope_row(k), e=self.slope_row(k + 1)))

    def state_at[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], tl: Scalar[Self.W], dst: Int) raises:
        var k = self.step_of(tl)
        if len(self.times) < 2:
            self._copied(col, dst, self.row(0))
            return
        var h = os(self.times[k + 1], self.times[k])
        hermite_between(col, self.m, h, self._part(k, tl, h), self.row(k), self.row(k + 1), self.slope_row(k), self.slope_row(k + 1), dst)


#: of a float32 run
comptime StiffPath = StiffPathOf[DType.float32]
