# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""POISSON'S EQUATION ON A BOX OF CELLS WITH PERIODIC, OPEN OR CLOSED SIDES (lane S15), solved outright, many right-hand sides at once: -lap_h u = b, lap_h
the three-point Laplacian along each axis between the cells' middles. What the pressure of flow/walls.mojo is, and the preconditioner of flow/darcy.mojo.

  BOX_PERIODIC  the last cell's neighbour is the first
  BOX_OPEN      u = 0 on the sides: the cell outside is the one inside with the other sign
  BOX_CLOSED    no flow through the sides: the cell outside is the one inside

On such a box lap_h is diagonal in the discrete Fourier, sine or cosine transform along each axis (G. Strang, SIAM Review 41 (1999) 135: the second
kinds), its number the sum over the axes of -(2 sin(pi m / 2n) / h)^2, of a periodic axis -(2 sin(pi m / n) / h)^2.

THE TRANSFORMS are the library's own passes over every axis (flow/transform.mojo `Transforms`) between four cells. By J. Makhoul, IEEE Trans. Acoust. 28
(1980) 27: with v the places of a line taken 0, 2, 4, .., 5, 3, 1 and V its Fourier transform, the cosine one is C_k = (w V_k + conj w V_-k) / 2, w =
e^(-i pi k / 2n), and back V_k = conj w (C_k - i C_(n-k)), C_n = 0. Both are linear in v, a complex line too, so the axes are taken together: the passes
first, then the sum over each axis' two terms, 2^axes of them. The sine transform is the cosine one of (-1)^j x_j, its numbers read from the other end.
(fft.dctn is these transforms with float64 angles a value, an axis at a time; here their angles are made once a call.)

SYMMETRIC: the solve is its own transpose. Where every side is periodic or closed the constant is lap_h's kernel: b's mean is left out and u's is 0.

CARE, a solve: four launches and two passes an axis. State: none."""
from core.d64_words import D64_TWO, dfrom_f32, dmul, dto_f32
from core.pinned_scalar import pk_a, pk_m, pk_q, pk_s
from flow.transform import FlowGrid, Transforms
from pde.pde_body import pde_coord, pde_extent, pde_pick, pde_stride
from signal.design_words import dcos_sin
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords

comptime BOX_PERIODIC = 0
comptime BOX_OPEN = 1
comptime BOX_CLOSED = 2


@always_inline
def side_of(kinds: Int, axis: Int) -> Int:
    """The sides across axis 0, 1 or 2 out of the word of them all: two bits an axis."""
    return (kinds >> (2 * axis)) & 3


def sides_word(kinds: List[Int]) -> Int:
    """`kinds` an axis of the grid, in the array's order, as `side_of` reads them."""
    var word = 0
    for a in range(len(kinds)):  # small-loop(the axes)
        word |= kinds[a] << (2 * (3 - len(kinds) + a))
    return word


@always_inline
def neighbour_of(i: Int, g: StiffArgs, axis: Int, up: Bool) -> Int:
    """The cell beside cell i across its lower or upper face along `axis`; -1: a side that is open, -2: a closed one. g as `FlowGrid.args`, i4 the sides."""
    var n = pde_extent(g.i0, g.i1, g.i2, axis)
    var stride = pde_stride(g.i1, g.i2, axis)
    var c = pde_coord(i, g.i1, g.i2, axis)
    if up:
        if c + 1 < n:
            return i + stride
        if side_of(g.i4, axis) == BOX_PERIODIC:
            return i - (n - 1) * stride
    else:
        if c > 0:
            return i - stride
        if side_of(g.i4, axis) == BOX_PERIODIC:
            return i + (n - 1) * stride
    return -1 if side_of(g.i4, axis) == BOX_OPEN else -2


@always_inline
def _first_of(g: StiffArgs, axis: Int) -> Int:
    """Where an axis' rows begin in the table of angles."""
    if axis == 0:
        return 0
    return g.i0 if axis == 1 else g.i0 + g.i1


struct AxisNumbers(StiffCell):
    """a [rows, 3]: of place k of each axis cos and sin of pi k / 2n, and the number of -lap_h there. s0 .. s2 are 1 / h of the axes."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var axis = 0
        var k = u
        for _ in range(2):  # small-loop(the axes)
            var n = pde_extent(g.i0, g.i1, g.i2, axis)
            if k >= n:
                k -= n
                axis += 1
        var n = pde_extent(g.i0, g.i1, g.i2, axis)
        var kind = side_of(g.i4, axis)
        var turn = dcos_sin(k, 4 * n)
        a[unsafe_offset=3 * u] = dto_f32(turn.re)
        a[unsafe_offset=3 * u + 1] = dto_f32(turn.im)
        # sin(pi m / 2n), m = 2 k of a periodic axis, up to its middle, as the other half is the same; a sine transform's from the other end
        var m = k
        if kind == BOX_PERIODIC:
            m = 2 * min(k, n - k)
        elif kind == BOX_OPEN:
            m = n - k
        var root = dmul(dmul(D64_TWO, dcos_sin(m, 4 * n).im), dfrom_f32(pde_pick(axis, g.s0, g.s1, g.s2)))
        a[unsafe_offset=3 * u + 2] = dto_f32(dmul(root, root))


@always_inline
def _taken_from(t: Int, n: Int) -> Int:
    """The place of a line that stands at t: 0, 2, 4, .., 5, 3, 1."""
    return 2 * t if 2 * t < n else 2 * n - 1 - 2 * t


@always_inline
def _stands_at(j: Int, n: Int) -> Int:
    return j // 2 if j % 2 == 0 else n - 1 - j // 2


@always_inline
def taken_place(i: Int, g: StiffArgs, mut odd: Bool) -> Int:
    """The cell whose number stands at place i before the passes; `odd`: with the other sign."""
    var at = 0
    odd = False
    for axis in range(3 - g.i3, 3):  # small-loop(the axes)
        var n = pde_extent(g.i0, g.i1, g.i2, axis)
        var t = pde_coord(i, g.i1, g.i2, axis)
        var kind = side_of(g.i4, axis)
        if kind != BOX_PERIODIC:
            t = _taken_from(t, n)
            if kind == BOX_OPEN and t % 2 == 1:
                odd = not odd
        at = at * n + t
    return at


struct BoxTaken(StiffCell):
    """a, complex: the real fields b [rows, n] as the passes read them."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var odd = False
        var x = b[unsafe_offset=row * g.n + taken_place(u - row * g.n, g, odd)]
        a[unsafe_offset=2 * u] = -x if odd else x
        a[unsafe_offset=2 * u + 1] = Float32(0)


struct BoxDivided(StiffCell):
    """a = the transform along every axis, out of the passes' b, over the number of -lap_h; the constant's, where that is 0, is 0. c the angles."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var number = Float32(0)
        for axis in range(3 - g.i3, 3):  # small-loop(the axes)
            number = pk_a(number, c[unsafe_offset=3 * (_first_of(g, axis) + pde_coord(i, g.i1, g.i2, axis)) + 2])
        var re = Float32(0)
        var im = Float32(0)
        if number > Float32(0):
            for term in range(1 << g.i3):  # small-loop(two terms an axis)
                var at = 0
                var x = Float32(1)
                var y = Float32(0)
                var serves = True
                for axis in range(3 - g.i3, 3):  # small-loop(the axes)
                    var n = pde_extent(g.i0, g.i1, g.i2, axis)
                    var k = pde_coord(i, g.i1, g.i2, axis)
                    var second = ((term >> (axis - (3 - g.i3))) & 1) == 1
                    if side_of(g.i4, axis) == BOX_PERIODIC:
                        serves = serves and not second
                    else:
                        var t = c.unsafe_offset(3 * (_first_of(g, axis) + k))
                        var co = pk_m(Float32(0.5), t[unsafe_offset=0])
                        var si = pk_m(Float32(0.5), t[unsafe_offset=1])
                        if not second:
                            si = -si
                        else:
                            k = (n - k) % n
                        var r = pk_s(pk_m(x, co), pk_m(y, si))
                        y = pk_a(pk_m(x, si), pk_m(y, co))
                        x = r
                    at = at * n + k
                if serves:
                    var vr = b[unsafe_offset=2 * (row * g.n + at)]
                    var vi = b[unsafe_offset=2 * (row * g.n + at) + 1]
                    re = pk_a(re, pk_s(pk_m(x, vr), pk_m(y, vi)))
                    im = pk_a(im, pk_a(pk_m(x, vi), pk_m(y, vr)))
            re = pk_q(re, number)
            im = pk_q(im, number)
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


struct BoxTurned(StiffCell):
    """a = what the passes back read, out of the coefficients b: prod conj w_k (1 - i [k -> n - k]) over the axes that are not periodic. c the angles."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var re = Float32(0)
        var im = Float32(0)
        var x = Float32(1)
        var y = Float32(0)
        for axis in range(3 - g.i3, 3):  # small-loop(the axes)
            if side_of(g.i4, axis) != BOX_PERIODIC:
                var t = c.unsafe_offset(3 * (_first_of(g, axis) + pde_coord(i, g.i1, g.i2, axis)))
                var r = pk_s(pk_m(x, t[unsafe_offset=0]), pk_m(y, t[unsafe_offset=1]))
                y = pk_a(pk_m(x, t[unsafe_offset=1]), pk_m(y, t[unsafe_offset=0]))
                x = r
        for term in range(1 << g.i3):  # small-loop(two terms an axis)
            var at = 0
            var quarters = 0  # the factor (-i)^quarters
            var serves = True
            for axis in range(3 - g.i3, 3):  # small-loop(the axes)
                var n = pde_extent(g.i0, g.i1, g.i2, axis)
                var k = pde_coord(i, g.i1, g.i2, axis)
                if ((term >> (axis - (3 - g.i3))) & 1) == 1:
                    serves = serves and side_of(g.i4, axis) != BOX_PERIODIC and k != 0
                    k = n - k
                    quarters += 1
                at = at * n + k
            if serves:
                var cr = b[unsafe_offset=2 * (row * g.n + at)]
                var ci = b[unsafe_offset=2 * (row * g.n + at) + 1]
                if quarters == 0:
                    re = pk_a(re, cr)
                    im = pk_a(im, ci)
                elif quarters == 1:
                    re = pk_a(re, ci)
                    im = pk_s(im, cr)
                elif quarters == 2:
                    re = pk_s(re, cr)
                    im = pk_s(im, ci)
                else:
                    re = pk_s(re, ci)
                    im = pk_a(im, cr)
        a[unsafe_offset=2 * u] = pk_s(pk_m(x, re), pk_m(y, im))
        a[unsafe_offset=2 * u + 1] = pk_a(pk_m(x, im), pk_m(y, re))


struct BoxGiven(StiffCell):
    """a [rows, n] = the real fields that the passes back left in b."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var at = 0
        var odd = False
        for axis in range(3 - g.i3, 3):  # small-loop(the axes)
            var n = pde_extent(g.i0, g.i1, g.i2, axis)
            var j = pde_coord(i, g.i1, g.i2, axis)
            var kind = side_of(g.i4, axis)
            if kind != BOX_PERIODIC:
                if kind == BOX_OPEN and j % 2 == 1:
                    odd = not odd
                j = _stands_at(j, n)
            at = at * n + j
        var x = b[unsafe_offset=2 * (row * g.n + at)]
        a[unsafe_offset=u] = -x if odd else x


struct BoxPoisson[DEVICE: Bool](Movable):
    """The solver of one box for at most `rows` right-hand sides at once."""

    var passes: Transforms[Self.DEVICE]
    var rows: Int
    var angles: Int
    var g: StiffArgs

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], grid: FlowGrid, sides: Int, over: SIMD[DType.float32, 4], rows: Int) raises:
        """`sides` the word of `sides_word`; `over` 1 / h of axes 0, 1, 2."""
        self.passes = Transforms[Self.DEVICE](col, grid, rows)
        self.rows = rows
        self.g = grid.args(i4=sides)
        self.g.s0 = over[0]
        self.g.s1 = over[1]
        self.g.s2 = over[2]
        var count = grid.n0 + grid.n1 + grid.n2
        self.angles = col.rent(3 * count)
        col.cells[AxisNumbers](count, 400, self.g, StiffWords(a=self.angles))

    def solved(mut self, mut col: StiffColumn[Self.DEVICE], b: Int, into: Int) raises:
        """into = the solution of -lap_h u = b, each [rows, n]; the two may be one array."""
        var count = self.rows * self.g.n
        col.cells[BoxTaken](count, 8, self.g, StiffWords(a=self.passes.one, b=b))
        self.passes.turned(col, self.rows, False)
        col.cells[BoxDivided](count, 24 << self.g.i3, self.g, StiffWords(a=self.passes.other, b=self.passes.one, c=self.angles))
        col.cells[BoxTurned](count, 16 << self.g.i3, self.g, StiffWords(a=self.passes.one, b=self.passes.other, c=self.angles))
        self.passes.turned(col, self.rows, True)
        col.cells[BoxGiven](count, 8, self.g, StiffWords(a=into, b=self.passes.one))
