# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATES A SPREAD INTEGRATION WENT THROUGH (lane S11): at each of its steps the state and its slope, on the column, and the cubic Hermite
polynomial between two of them. The rows of a call without t_eval are these, and the adjoint (stiff/adjoint.mojo) reads the forward state at any
time from them: third order between steps, so its error is that of a step h^4 |y''''| / 384, under the steps' own.

Rows are kept in parts of STIFF_PART steps, each rented when the one before is full: nothing is copied as the run grows. Time lookup is a
bisection on the host over the steps' times. State: none."""
from core.pinned_scalar import pk_fma, pk_m, pk_q, pk_s
from stiff.cells import Copied, SecantAt
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords

comptime STIFF_PART = 64


struct Hermite(StiffCell):
    """a = s0 b + s1 c + s2 d + s3 e."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_fma(g.s3, e[unsafe_offset=u], pk_fma(g.s2, d[unsafe_offset=u], pk_fma(g.s1, c[unsafe_offset=u],
                                                                                          pk_m(g.s0, b[unsafe_offset=u]))))


def hermite_between[DEVICE: Bool](mut col: StiffColumn[DEVICE], m: Int, h: Float32, x: Float32, y0: Int, y1: Int, f0: Int, f1: Int,
                                  dst: Int) raises:
    """The state at the fraction x of a step h from (y0, f0) to (y1, f1)."""
    var r = pk_s(Float32(1), x)
    var s1 = pk_m(pk_m(x, x), pk_fma(Float32(-2), x, Float32(3)))
    var hx = pk_m(h, x)
    col.cells[Hermite](m, 4, StiffArgs(s0=pk_s(Float32(1), s1), s1=s1, s2=pk_m(pk_m(hx, r), r), s3=-pk_m(pk_m(hx, x), r)),
                       StiffWords(a=dst, b=y0, c=y1, d=f0, e=f1))


struct StiffPath(Movable):
    var m: Int
    var times: List[Float32]
    var parts: List[Int]  # the address of each part: STIFF_PART states, then as many slopes
    var slopes: Bool
    var end: Float32  # the time the adjoint starts from: its own time is end - tl

    def __init__(out self, m: Int, slopes: Bool):
        self.m = m
        self.times = List[Float32]()
        self.parts = List[Int]()
        self.slopes = slopes
        self.end = Float32(0)

    @always_inline
    def row(self, k: Int) -> Int:
        return self.parts[k // STIFF_PART] + 4 * (k % STIFF_PART) * self.m

    @always_inline
    def slope_row(self, k: Int) -> Int:
        return self.row(k) + 4 * STIFF_PART * self.m

    def take[DEVICE: Bool](mut self, mut col: StiffColumn[DEVICE], tl: Float32, y: Int, slope: Int) raises:
        """One more step."""
        var k = len(self.times)
        if k % STIFF_PART == 0:
            self.parts.append(col.rent(STIFF_PART * self.m * (2 if self.slopes else 1)))
        self.times.append(tl)
        col.cells[Copied](self.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.row(k), b=y))
        if self.slopes:
            col.cells[Copied](self.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.slope_row(k), b=slope))

    def mend_start[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], mask: Int, n: Int) raises:
        """The start's slopes of the algebraic variables (`mask`: not 0 there), which no equation of the start gives: those of the line to the first
        step's end, so the polynomial of that step is a line's there and not one that stands still."""
        col.cells[SecantAt](self.m, 2, StiffArgs(n=n, s0=self.times[1] - self.times[0]),
                            StiffWords(a=self.slope_row(0), b=self.row(0), c=self.row(1), d=mask))

    def step_of(self, tl: Float32) -> Int:
        """The step that holds tl: the largest k with times[k] <= tl, at most the last but one."""
        var low = 0
        var high = len(self.times) - 1
        while high - low > 1:  # small-loop(a bisection)
            var mid = (low + high) // 2
            if self.times[mid] <= tl:
                low = mid
            else:
                high = mid
        return low

    def slope_at[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], tl: Float32, dst: Int) raises:
        """The slope in the run's own time of the polynomial that `state_at` reads: with x the step's fraction, 6 x (1 - x) / h times the states'
        difference, (1 - x) (1 - 3 x) and x (3 x - 2) times the two slopes."""
        if len(self.times) < 2:
            col.cells[Copied](self.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=dst, b=self.slope_row(0)))
            return
        var k = self.step_of(tl)
        var h = self.times[k + 1] - self.times[k]
        var x = min(max((tl - self.times[k]) / h, Float32(0)), Float32(1))
        var r = pk_s(Float32(1), x)
        var rise = pk_q(pk_m(Float32(6), pk_m(x, r)), h)
        col.cells[Hermite](self.m, 4, StiffArgs(s0=-rise, s1=rise, s2=pk_m(r, pk_fma(Float32(-3), x, Float32(1))),
                                                s3=pk_m(x, pk_fma(Float32(3), x, Float32(-2)))),
                           StiffWords(a=dst, b=self.row(k), c=self.row(k + 1), d=self.slope_row(k), e=self.slope_row(k + 1)))

    def state_at[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], tl: Float32, dst: Int) raises:
        var k = self.step_of(tl)
        if len(self.times) < 2:
            col.cells[Copied](self.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=dst, b=self.row(0)))
            return
        var h = self.times[k + 1] - self.times[k]
        var x = min(max((tl - self.times[k]) / h, Float32(0)), Float32(1))
        hermite_between(col, self.m, h, x, self.row(k), self.row(k + 1), self.slope_row(k), self.slope_row(k + 1), dst)
