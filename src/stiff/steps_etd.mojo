# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EXPONENTIAL STEPS (lane S11): M y' = L y + g(t, y), L taken exactly: the exponential Euler method, and ETDRK4 of S. M. Cox and P. C. Matthews,
J. Comput. Phys. 176 (2002) 430, doi:10.1006/jcph.2002.6995.

THE FUNCTIONS OF L. Each stage is a sum of phi_k(h M^-1 L) v_k, phi_0 the exponential, and every such sum is one contour integral
    sum_k phi_k(h M^-1 L) M^-1 v_k = 1/(2 pi i) int e^s (s M - h L)^-1 (sum_k v_k / s^k) ds
(A.-K. Kassam, L. N. Trefethen, SIAM J. Sci. Comput. 26 (2005) 1214), so a stage is one sweep of sparse complex systems and no matrix function
is made, and none of the differences of near numbers by which phi_k is lost for a small argument: s stays away from 0. The contour is the parabola
s = N (0.1309 - 0.1194 x^2 + 0.2500 i x), |x| < pi, of J. A. C. Weideman and L. N. Trefethen, Math. Comp. 76 (2007) 1341. N is the caller's
(`contour`), by default 16: its error falls as 2.85^-N where h M^-1 L has negative real eigenvalues (diffusion, a Laplacian, a graph's -L),
which reaches float32's 6e-8 at ln(1 / 6e-8) / ln 2.85 = 15.9 points. More points cost a system each and grow the sum's terms as e^(0.131 N),
and their rounding with them: at most 32, a float64 run's default, whose 2.85^-32 is 2.8e-15. The points come in conjugate pairs: N / 2 systems a
sweep. The path's numbers are rounded to four digits, which moves the path and not the sum's limit.

EIGENVALUES THAT TURN. An eigenvalue z of h M^-1 L with an imaginary part lies nearer the contour, and beyond it is left out of the sum without a
word. The pole that z makes stands at the height c / 2b - sqrt(|q| / 2b) over the nodes' line, q = Im z / N, c / 2b = 1.0469 and 2b = 0.2388 the
parabola's numbers, and the trapezoid rule errs by e^(-N height): under a tenth of rtol where |Im z| <= 2b N (1.0469 - ln(10 / rtol) / N)^2
(`contour_reach`). The steps are held to that by a bound of the imaginary parts (stiff/structure.mojo `stiff_turning`, 0 for a symmetric L, whose
steps nothing holds). Of an L given as an operator no such bound is known. An eigenvalue with a positive real part, a growth, is not looked for:
what grows belongs in g.

THE MATRICES s M - h L are made when h changes and kept otherwise (for ETDRK4 those of h / 2 too), so the step is changed only where it must
shrink or may grow by half.

THE ERROR: exponential Euler's, h phi_2 of the change of g over the step; ETDRK4's, the difference from the third-order formula of its own
stages, h [phi_2 (-g_n + 2 g_a - g_c) + 4 phi_3 (g_n - g_a - g_b + g_c)]. Between steps: the cubic Hermite polynomial.

A system's solution is here a part of the answer and no correction of one: a float64 run asks it `exact` (stiff/system.mojo THE WORD).

W: the integration's word. State: none."""
from checks.numerics import identical_mul64
from core.stiff_ask import stiff_word
from core.width_words import uge, ugt, ulog, ult, upos_inf
from pkpd.implicit_coefficients import PK_ODE_OK, PK_ODE_TOO_SMALL
from pkpd.width_steps import WPtr, oa, ofma, oint, om, omax, omin, onum, onumber, opow, oq, os
from spectral.krylov import KrylovOps
from stiff.cells import AddedOf, CopiedOf, ZeroOf
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffWordCell, StiffWords, word_bytes
from stiff.path import hermite_between
from stiff.start import mass_matrix, mass_solve
from stiff.steps import StiffSteps, least_step, newton_bound
from stiff.system import StiffOps

comptime ETD_POINTS = 16
comptime ETD_LEAST = 4
comptime ETD_MOST = 32
comptime _PI = 3.14159265358979323846


def etd_points(asked: Int) -> Int:
    """The contour's points: the caller's, or for 0 the module note's."""
    return asked if asked > 0 else ETD_POINTS


def etd_slots(fourth: Bool, points: Int) -> Int:
    """A matrix a pair of points and length of step."""
    return points // 2 * (2 if fourth else 1)


def contour_reach[W: DType, //](points: Int, rtol: Scalar[W]) -> Scalar[W]:
    """The largest imaginary part of an eigenvalue of h M^-1 L that the contour of so many points sums to a tenth of rtol (module note); below 0:
    it sums none to that."""
    var left = os(onum[W, 1.0469](), oq(ulog(oq(oint[W](10), rtol)), oint[W](points)))
    if not ugt(left, oint[W](0)):
        return oint[W](-1)
    return om(om(onum[W, 0.2388](), oint[W](points)), om(left, left))


struct Complex64x2(ImplicitlyCopyable, Movable):
    """A complex number of the contour, made on the host in one written order; each product is rounded by itself (`identical_mul64`), so a
    compiler that fuses a product with the sum beside it makes the same words."""

    var re: Float64
    var im: Float64

    def __init__(out self, re: Float64, im: Float64):
        self.re = re
        self.im = im

    def times(self, o: Complex64x2) -> Complex64x2:
        return Complex64x2(identical_mul64(self.re, o.re) - identical_mul64(self.im, o.im),
                           identical_mul64(self.re, o.im) + identical_mul64(self.im, o.re))

    def scaled(self, a: Float64) -> Complex64x2:
        return Complex64x2(identical_mul64(a, self.re), identical_mul64(a, self.im))

    def plus(self, o: Complex64x2) -> Complex64x2:
        return Complex64x2(self.re + o.re, self.im + o.im)

    def inverse(self) -> Complex64x2:
        var size = identical_mul64(self.re, self.re) + identical_mul64(self.im, self.im)
        return Complex64x2(self.re / size, -self.im / size)


def complex_exp(z: Complex64x2) -> Complex64x2:
    """e^z for |z| < 64 (the contour's are under 1.4 ETD_MOST = 45): the series of z / 64, squared six times. Sums and products alone, so every
    host makes the same words."""
    var x = z.scaled(1.0 / 64.0)
    var sum = Complex64x2(1.0, 0.0)
    var term = Complex64x2(1.0, 0.0)
    for k in range(1, 18):  # small-loop(the series)
        term = term.times(x).scaled(1.0 / Float64(k))
        sum = sum.plus(term)
    for _ in range(6):  # small-loop(the squarings)
        sum = sum.times(sum)
    return sum


def contour_point(j: Int, points: Int) -> Complex64x2:
    """Point j of the upper half."""
    var x = _PI * Float64(2 * j + 1) / Float64(points)
    return Complex64x2(identical_mul64(Float64(points), 0.1309 - identical_mul64(0.1194 * x, x)), Float64(points) * 0.25 * x)


def contour_weight(j: Int, points: Int) -> Complex64x2:
    """e^s s'(x) / (i N) at point j: the trapezoid rule's 1/(2 pi i) times the spacing 2 pi / N."""
    var x = _PI * Float64(2 * j + 1) / Float64(points)
    # s'(x) / (i N) = (-0.2388 x + 0.25 i) / i = 0.25 + 0.2388 x i
    return complex_exp(contour_point(j, points)).times(Complex64x2(0.25, 0.2388 * x))


struct ContourRight[W: DType](StiffWordCell):
    """Word u of a point's right side, its real half and then its imaginary one: the i0 vectors b, `n` words apart, by the weights c (i0 real
    ones, then i0 imaginary)."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var half = u // g.n
        var i = u - half * g.n
        var acc = onum[Self.E, 0.0]()
        for k in range(g.i0):
            acc = ofma(c[unsafe_offset=half * g.i0 + k], b[unsafe_offset=k * g.n + i], acc)
        a[unsafe_offset=u] = acc


struct ContourAdd[W: DType](StiffWordCell):
    """a += s0 Re x + s1 Im x, x the point's solution b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = ofma(g.s0, b[unsafe_offset=u], ofma(g.s1, b[unsafe_offset=g.n + u], a[unsafe_offset=u]))


#: the vectors the stages are sums of: M y, g at the step's beginning and at the stages, and M times the first stage
comptime _MY = 0
comptime _GN = 1
comptime _GA = 2
comptime _GB = 3
comptime _MA = 4
comptime _GC = 5
comptime _ROWS = 6

#: a sum of the stages: y + h phi_1 g over half a step or a whole one from row _GN or _GA; the third stage; the step; its error
comptime _SUM_A = 0
comptime _SUM_B = 1
comptime _SUM_C = 2
comptime _SUM_END = 3
comptime _SUM_LESS = 4
comptime _SUM_EULER = 5
comptime _SUM_EULER_LESS = 6


def _rows_of(kind: Int) -> Int:
    """The vectors a sum reads: no more than are written when it is made."""
    if kind == _SUM_A or kind == _SUM_EULER:
        return _GN + 1
    if kind == _SUM_B or kind == _SUM_EULER_LESS:
        return _GA + 1
    return _MA + 1 if kind == _SUM_C else _ROWS


def contour_sum[W: DType](kind: Int, h: Float64, s: Complex64x2) -> List[Scalar[W]]:
    """The weights of the vectors in sum_k v_k / s^k at the point s: the real ones and then the imaginary."""
    var rows = _rows_of(kind)
    var w = List[Complex64x2](length=rows, fill=Complex64x2(0.0, 0.0))
    var one = Complex64x2(1.0, 0.0)
    var i1 = s.inverse()
    var i2 = i1.times(i1)
    var i3 = i2.times(i1)
    if kind == _SUM_A:
        w[_MY] = one
        w[_GN] = i1.scaled(0.5 * h)
    elif kind == _SUM_B:
        w[_MY] = one
        w[_GA] = i1.scaled(0.5 * h)
    elif kind == _SUM_C:
        w[_MA] = one
        w[_GB] = i1.scaled(h)
        w[_GN] = i1.scaled(-0.5 * h)
    elif kind == _SUM_END:
        w[_MY] = one
        w[_GN] = i1.plus(i2.scaled(-3.0)).plus(i3.scaled(4.0)).scaled(h)
        w[_GA] = i2.plus(i3.scaled(-2.0)).scaled(2.0 * h)
        w[_GB] = w[_GA]
        w[_GC] = i3.scaled(4.0).plus(i2.scaled(-1.0)).scaled(h)
    elif kind == _SUM_LESS:
        w[_GN] = i3.scaled(4.0).plus(i2.scaled(-1.0)).scaled(h)
        w[_GA] = i2.scaled(2.0).plus(i3.scaled(-4.0)).scaled(h)
        w[_GB] = i3.scaled(-4.0 * h)
        w[_GC] = i3.scaled(4.0).plus(i2.scaled(-1.0)).scaled(h)
    elif kind == _SUM_EULER:
        w[_MY] = one
        w[_GN] = i1.scaled(h)
    else:
        w[_GN] = i2.scaled(-h)
        w[_GA] = i2.scaled(h)
    var made = List[Scalar[W]](capacity=2 * rows)
    for k in range(rows):  # small-loop(the vectors)
        made.append(stiff_word[W](w[k].re))
    for k in range(rows):  # small-loop(the vectors)
        made.append(stiff_word[W](w[k].im))
    return made^


struct EtdStepsOf[W: DType](StiffSteps, Movable):
    comptime E = Self.W
    comptime Args = StiffArgsOf[Self.W]
    comptime BYTES = word_bytes[Self.W]()
    var points: List[Complex64x2]  # the contour's upper half, and their weights
    var weights: List[Complex64x2]
    var pairs: Int
    var fourth: Bool
    var y: Int
    var new: Int
    var rows: Int
    var stage: Int
    var right: Int
    var x: Int
    var error: Int
    var scale: Int
    var old: Int
    var sum: Int
    var slope_old: Int
    var slope_new: Int
    var t: Scalar[Self.W]
    var t_old: Scalar[Self.W]
    var h: Scalar[Self.W]
    var h_made: Scalar[Self.W]
    var old_ready: Bool
    var new_ready: Bool
    var most: Scalar[Self.W]
    var tol: Scalar[Self.W]

    def __init__[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](out self, mut ops: StiffOps[DEVICE, O, Self.W], most: Scalar[Self.W], fourth: Bool,
                                                                    points: Int) raises:
        """`points`: the contour's (`etd_points`)."""
        var m = ops.sys.m
        ref col = ops.sys.col
        self.pairs = points // 2
        self.points = List[Complex64x2](capacity=self.pairs)
        self.weights = List[Complex64x2](capacity=self.pairs)
        for j in range(self.pairs):  # small-loop(the contour's points)
            self.points.append(contour_point(j, points))
            self.weights.append(contour_weight(j, points))
        self.fourth = fourth
        self.y = col.room[Self.W](m)
        self.new = col.room[Self.W](m)
        self.rows = col.room[Self.W](_ROWS * m)
        self.stage = col.room[Self.W](m)
        self.right = col.room[Self.W](2 * m)
        self.x = col.room[Self.W](2 * m)
        self.error = col.room[Self.W](m)
        self.scale = col.room[Self.W](m)
        self.old = col.room[Self.W](m)
        self.sum = col.room[Self.W](m)
        self.slope_old = col.room[Self.W](m)
        self.slope_new = col.room[Self.W](m)
        self.t = oint[Self.W](0)
        self.t_old = oint[Self.W](0)
        self.h = oint[Self.W](0)
        self.h_made = oint[Self.W](-1)
        self.old_ready = False
        self.new_ready = False
        self.most = most
        if ugt(ops.sys.turning, oint[Self.W](0)):  # (module note EIGENVALUES THAT TURN; the caller has refused a contour that reaches none)
            self.most = omin(most, oq(contour_reach(points, ops.sys.rtol), ops.sys.turning))
        self.tol = newton_bound(ops.sys.rtol)

    def state(self) -> Int:
        return self.y

    def now(self) -> Scalar[Self.W]:
        return self.t

    def _copied[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](self, mut ops: StiffOps[DEVICE, O, Self.W], dst: Int, src: Int) raises:
        ops.sys.col.word_cells[CopiedOf[Self.W]](ops.sys.m, 1, Self.Args(s0=oint[Self.W](1)), StiffWords(a=dst, b=src))

    def _massed[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](self, mut ops: StiffOps[DEVICE, O, Self.W], v: Int, row: Int) raises:
        """Row `row` = M v."""
        var to = self.rows + Self.BYTES * row * ops.sys.m
        if ops.sys.mass_of(v, ops.sys.B, to) != to:
            self._copied(ops, to, v)

    def begin[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], first: Scalar[Self.W],
                                                                 span: Scalar[Self.W]) raises:
        """The first step: a hundredth of the span, which the error shortens: L, however stiff, asks for none shorter."""
        if ops.sys.algebraic > 0:
            raise Error("ValueError: mojolearn.integrate.solve_ivp: an exponential method takes a nonsingular mass; a differential-algebraic "
                        + "system is integrated by 'BDF' and 'Radau'")
        var none = oint[Self.W](0)
        ops.sys.linearize(none, self.y)
        if not mass_matrix(ops):
            raise Error("ValueError: mojolearn.integrate.solve_ivp: mass is singular")
        ops.sys.explicit(none, self.y, self.rows + Self.BYTES * _GN * ops.sys.m)
        self.h = omin(first if ugt(first, none) else om(onum[Self.W, 0.01](), span), omin(span, self.most))

    def _matrices[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], h: Scalar[Self.W]) raises -> Bool:
        """s M - h L at every point, and for ETDRK4 s M - h L / 2."""
        self.h_made = h
        for j in range(self.pairs):  # driver-loop: over the contour's points
            var re = stiff_word[Self.W](self.points[j].re)
            var im = stiff_word[Self.W](-self.points[j].im)
            if not ops.sys.matrix(j, re, h, im, True):
                return False
            if self.fourth and not ops.sys.matrix(self.pairs + j, re, om(onum[Self.W, 0.5](), h), im, True):
                return False
        return True

    def _sum[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](self, mut ops: StiffOps[DEVICE, O, Self.W], kind: Int, h: Scalar[Self.W],
                                                                dst: Int) raises -> Bool:
        """One sweep of the contour's systems: dst = the sum `kind`."""
        var m = ops.sys.m
        var half = kind == _SUM_A or kind == _SUM_B or kind == _SUM_C
        var rows = _rows_of(kind)
        ops.sys.col.word_cells[ZeroOf[Self.W]](m, 1, Self.Args(), StiffWords(a=dst))
        for j in range(self.pairs):  # driver-loop: over the contour's points, their parts added in one order
            var table = ops.sys.col.table[Self.W](contour_sum[Self.W](kind, onumber(h), self.points[j]))
            ops.sys.col.word_cells[ContourRight[Self.W]](2 * m, 2 * rows, Self.Args(n=m, i0=rows), StiffWords(a=self.right, b=self.rows, c=table))
            if not ops.solve(self.pairs + j if half else j, self.right, self.x, self.scale, om(self.tol, onum[Self.W, 0.1]()), True):
                return False
            var c = self.weights[j]
            ops.sys.col.word_cells[ContourAdd[Self.W]](m, 4, Self.Args(n=m, s0=stiff_word[Self.W](2.0 * c.re), s1=stiff_word[Self.W](-2.0 * c.im)),
                                                       StiffWords(a=dst, b=self.x))
        return True

    def _stages[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], h: Scalar[Self.W]) raises -> Bool:
        """`new` and `error`."""
        var m = ops.sys.m
        var t_new = oa(self.t, h)
        if not self.fourth:
            if not self._sum(ops, _SUM_EULER, h, self.new):
                return False
            ops.sys.explicit(t_new, self.new, self.rows + Self.BYTES * _GA * m)
            return self._sum(ops, _SUM_EULER_LESS, h, self.error)
        var middle = oa(self.t, om(onum[Self.W, 0.5](), h))
        if not self._sum(ops, _SUM_A, h, self.stage):
            return False
        ops.sys.explicit(middle, self.stage, self.rows + Self.BYTES * _GA * m)
        self._massed(ops, self.stage, _MA)
        if not self._sum(ops, _SUM_B, h, self.stage):
            return False
        ops.sys.explicit(middle, self.stage, self.rows + Self.BYTES * _GB * m)
        if not self._sum(ops, _SUM_C, h, self.stage):
            return False
        ops.sys.explicit(t_new, self.stage, self.rows + Self.BYTES * _GC * m)
        return self._sum(ops, _SUM_END, h, self.new) and self._sum(ops, _SUM_LESS, h, self.error)

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], bound: Scalar[Self.W]) raises -> Int:
        var m = ops.sys.m
        var none = oint[Self.W](0)
        var one = oint[Self.W](1)
        var least = least_step(self.t)
        var h_abs = omax(omin(self.h, self.most), least)
        ops.sys.scale(self.y, 0, self.scale)
        self._massed(ops, self.y, _MY)
        while True:  # driver-loop: over the trials of one step
            if ult(h_abs, least):
                return PK_ODE_TOO_SMALL
            var left = os(bound, self.t)
            # (the time reached is a sum whose rounding would change h by a word, and with it every matrix: h itself is kept, and the
            # last step ends on the bound)
            var last = uge(h_abs, left)
            var h = left if last else h_abs
            var error = upos_inf[Self.W]()
            if (h == self.h_made or self._matrices(ops, h)) and self._stages(ops, h):
                ops.sys.scale(self.y, self.new, self.stage)
                error = ops.sys.norm(self.error, self.stage, one)
            if not ult(error, upos_inf[Self.W]()):
                h_abs = om(h, onum[Self.W, 0.5]())
                self.h_made = oint[Self.W](-1)
                continue
            var factor = oint[Self.W](10)
            if ugt(error, none):
                var power = onum[Self.W, -1.0 / 3.0]() if self.fourth else onum[Self.W, -0.5]()
                factor = omin(factor, omax(onum[Self.W, 0.2](), om(onum[Self.W, 0.9](), opow(error, power))))
            if ugt(error, one):
                h_abs = om(h, omin(factor, onum[Self.W, 0.9]()))
                continue
            self._copied(ops, self.old, self.y)
            self._copied(ops, self.y, self.new)
            swap(self.slope_old, self.slope_new)
            self.old_ready = self.new_ready
            self.new_ready = False
            self.t_old = self.t
            self.t = bound if last else oa(self.t, h)
            ops.sys.explicit(self.t, self.y, self.rows + Self.BYTES * _GN * m)
            self.h = om(h, factor) if ult(factor, one) or uge(factor, onum[Self.W, 1.5]()) else h
            return PK_ODE_OK
        return PK_ODE_TOO_SMALL  # not reached: the loop returns

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W]) raises -> Int:
        """M^-1 (L y + g) at the time reached: made where it is asked for."""
        if not self.new_ready:
            self._slope(ops, self.t, self.y, self.slope_new, True)
            self.new_ready = True
        return self.slope_new

    def _slope[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](self, mut ops: StiffOps[DEVICE, O, Self.W], t: Scalar[Self.W], y: Int, dst: Int,
                                                                  now: Bool) raises:
        var m = ops.sys.m
        var g = self.rows + Self.BYTES * _GN * m
        if not now:  # (the row holds g at the step's end)
            g = self.stage
            ops.sys.explicit(t, y, g)
        ops.sys.slope([t], y, self.sum)
        ops.sys.col.word_cells[AddedOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.sum, b=self.sum, c=g))
        # (a slope's error moves the state between two steps by at most their distance times itself)
        var h = os(self.t, self.t_old)
        mass_solve(ops, self.sum, dst, self.scale, oq(om(self.tol, onum[Self.W, 0.1]()), h if ugt(h, oint[Self.W](0)) else self.most))

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], tl: Scalar[Self.W], dst: Int) raises:
        if not self.old_ready:
            self._slope(ops, self.t_old, self.old, self.slope_old, False)
            self.old_ready = True
        var slope = self.slope_now(ops)
        var h = os(self.t, self.t_old)
        hermite_between(ops.sys.col, ops.sys.m, h, oq(os(tl, self.t_old), h), self.old, self.y, self.slope_old, slope, dst)


#: of a float32 run
comptime EtdSteps = EtdStepsOf[DType.float32]
