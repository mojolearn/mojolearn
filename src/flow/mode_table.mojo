# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NUMBERS OF A STEP, MADE ONCE FOR EVERY FOURIER MODE (lane S15). In Fourier space the diffusion of u' = rate lap u + N(t, u) is a number a
mode, z = -rate |k|^2 dt, and a step of either method is one form:
    Y_0 = y,   Y_i = E_i y + sum_(j<i) A_ij N(Y_j),  i = 1 .. 3,   y+ = E_4 y + sum_(j<4) A_4j N(Y_j)
whose E and A are functions of z (A with dt in it). The steps and their transposes (flow/mode_steps.mojo) know this form alone.

  MODE_ETDRK4  S. M. Cox and P. C. Matthews, J. Comput. Phys. 176 (2002) 430: the diffusion exactly, its A by phi_1, phi_2 and phi_3.
  MODE_ARK     C. A. Kennedy and M. H. Carpenter's ARK3(2)4L[2]SA (stiff/ark_table.mojo): the diffusion by the implicit half, whose stages
               (1 - gamma z) Y_i = y + dt sum_(j<i) a_ij N(Y_j) + z sum_(j<i) b_ij Y_j are solved here, a number a mode, and put into the form;
               the last stage is the step but for the explicit half's own weights (stiffly accurate).

THE PHI FUNCTIONS, phi_0 = e^z, phi_k(z) = (phi_(k-1)(z) - 1 / (k-1)!) / z. That division loses phi_k near z = 0, and the same line read the other
way, phi_(k-1) = z phi_k + 1 / (k-1)!, loses nothing there: for |z| < 1 phi_4 is its series and the others follow from it, and from 1 on
they are divided, each error then no larger than the one before it. stiff/steps_etd.mojo sums a contour in their place, which serves a matrix
as well; its rounding, some 1e-6 a step, would show in a flow of thousands of steps.

THE SLOPES (`SLOPE`): the same rows' derivatives in the rate, by phi_k' = phi_k - k phi_(k+1) and the product rule: what the rate's gradient reads.

THE WORD W of every number is the call's (pkpd/width_steps.mojo): float32, or float64 in 64 bits.

LAYOUT: [rates, MODE_ROWS, modes]; row (m - 1) (m + 2) / 2 is E_m, and the m rows after it A_m0 .. A_m(m-1). State: none."""
from core.width_words import uexp, uflush, ugt, uneg, unum
from pde.pde_body import pde_wavenumber2
from pkpd.width_steps import WPtr, oa, ofma, om, onum, oq, os
from stiff.ark_table import ark_explicit, ark_gamma, ark_implicit, ark_time, ark_weight
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffWordCell

comptime MODE_ETDRK4 = 0
comptime MODE_ARK = 1
comptime MODE_STAGES = 4
comptime MODE_ROWS = 14


@always_inline
def mode_row(m: Int) -> Int:
    """The row of E_m, m = 1 .. 4 (4: the step)."""
    return (m - 1) * (m + 2) // 2


struct Sloped[W: DType](ImplicitlyCopyable, Movable):
    """A number of a mode and its derivative in z."""

    var v: Scalar[Self.W]
    var d: Scalar[Self.W]

    @always_inline
    def __init__(out self, v: Scalar[Self.W], d: Scalar[Self.W]):
        self.v = v
        self.d = d

    @always_inline
    def plus(self, o: Self) -> Self:
        return Self(oa(self.v, o.v), oa(self.d, o.d))

    @always_inline
    def times(self, o: Self) -> Self:
        return Self(om(self.v, o.v), ofma(self.v, o.d, om(self.d, o.v)))

    @always_inline
    def scaled(self, a: Scalar[Self.W]) -> Self:
        return Self(om(a, self.v), om(a, self.d))


@always_inline
def mode_phis[W: DType, //](z: Scalar[W]) -> SIMD[W, 4]:
    """phi_1 .. phi_4 at z <= 0."""
    var p = SIMD[W, 4](unum[W, 0.0]())
    var one = unum[W, 1.0]()
    if ugt(z, unum[W, -1.0]()):
        # sum_j z^j / (j + 4)!, to z^9 / 13!: the next term is under 1e-11, phi_4 over 0.03. In float64 to z^16 / 20!: the next is under 2e-20
        var s = onum[W, 1.0 / 6227020800.0]()
        comptime if W == DType.uint64:
            s = onum[W, 1.0 / 2432902008176640000.0]()
            s = ofma(s, z, onum[W, 1.0 / 121645100408832000.0]())
            s = ofma(s, z, onum[W, 1.0 / 6402373705728000.0]())
            s = ofma(s, z, onum[W, 1.0 / 355687428096000.0]())
            s = ofma(s, z, onum[W, 1.0 / 20922789888000.0]())
            s = ofma(s, z, onum[W, 1.0 / 1307674368000.0]())
            s = ofma(s, z, onum[W, 1.0 / 87178291200.0]())
            s = ofma(s, z, onum[W, 1.0 / 6227020800.0]())
        s = ofma(s, z, onum[W, 1.0 / 479001600.0]())
        s = ofma(s, z, onum[W, 1.0 / 39916800.0]())
        s = ofma(s, z, onum[W, 1.0 / 3628800.0]())
        s = ofma(s, z, onum[W, 1.0 / 362880.0]())
        s = ofma(s, z, onum[W, 1.0 / 40320.0]())
        s = ofma(s, z, onum[W, 1.0 / 5040.0]())
        s = ofma(s, z, onum[W, 1.0 / 720.0]())
        s = ofma(s, z, onum[W, 1.0 / 120.0]())
        s = ofma(s, z, onum[W, 1.0 / 24.0]())
        p[3] = s
        p[2] = ofma(z, s, onum[W, 1.0 / 6.0]())
        p[1] = ofma(z, p[2], unum[W, 0.5]())
        p[0] = ofma(z, p[1], one)
        return p
    p[0] = oq(os(_exp(z), one), z)
    p[1] = oq(os(p[0], one), z)
    p[2] = oq(os(p[1], unum[W, 0.5]()), z)
    p[3] = oq(os(p[2], onum[W, 1.0 / 6.0]()), z)
    return p


@always_inline
def _exp[W: DType, //](x: Scalar[W]) -> Scalar[W]:
    """e^x; of float32 core/pinned_scalar.mojo's, which flushes what it reads."""
    return uexp(uflush(x))


@always_inline
def etd_row[W: DType, //, row: Int](e: Sloped[W], half: Sloped[W], p1: Sloped[W], p2: Sloped[W], p3: Sloped[W], q1: Sloped[W]) -> Sloped[W]:
    """Row `row` of ETDRK4 for dt = 1; `half` and `q1` are e^(z/2) and phi_1(z/2), their slopes in z."""
    comptime if row == 0 or row == 2:  # E_1, E_2
        return half
    elif row == 1 or row == 4:  # A_10, A_21
        return q1.scaled(unum[W, 0.5]())
    elif row == 5:  # E_3
        return half.times(half)
    elif row == 6:  # A_30
        return Sloped[W](os(half.v, unum[W, 1.0]()), half.d).times(q1).scaled(unum[W, 0.5]())
    elif row == 8:  # A_32
        return q1
    elif row == 9:  # E_4
        return e
    elif row == 10:  # A_40
        return p1.plus(p2.scaled(unum[W, -3.0]())).plus(p3.scaled(unum[W, 4.0]()))
    elif row == 11 or row == 12:  # A_41, A_42
        return p2.scaled(unum[W, 2.0]()).plus(p3.scaled(unum[W, -4.0]()))
    elif row == 13:  # A_43
        return p3.scaled(unum[W, 4.0]()).plus(p2.scaled(unum[W, -1.0]()))
    else:  # A_20, A_31
        return Sloped[W](unum[W, 0.0](), unum[W, 0.0]())


struct ModeTable[W: DType, METHOD: Int, SLOPE: Bool](StiffWordCell):
    """Mode i of rate v (item v n + i) -> its MODE_ROWS numbers, or their derivatives in the rate. a the table, b the rates; n, i0 .. i2 the
    modes and the grid, i3 its axes, s0 .. s2 the axes' 2 pi / length, s3 dt."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var i = u - v * g.n
        var dst = a.unsafe_offset(v * MODE_ROWS * g.n + i)
        var spread = om(pde_wavenumber2(i, g.i0, g.i1, g.i2, 3 - g.i3, g.s0, g.s1, g.s2), g.s3)
        var z = uneg(om(b[unsafe_offset=v], spread))
        var none = unum[Self.E, 0.0]()
        var one = unum[Self.E, 1.0]()
        comptime if Self.METHOD == MODE_ETDRK4:
            var middle = unum[Self.E, 0.5]()
            var h = om(middle, z)
            var ps = mode_phis(z)
            var hs = mode_phis(h)
            var ez = _exp(z)
            var eh = _exp(h)
            var whole = Sloped[Self.E](ez, ez)
            var half = Sloped[Self.E](eh, om(middle, eh))
            var q1 = Sloped[Self.E](hs[0], om(middle, os(hs[0], hs[1])))
            var p1 = Sloped[Self.E](ps[0], os(ps[0], ps[1]))
            var p2 = Sloped[Self.E](ps[1], ofma(unum[Self.E, -2.0](), ps[2], ps[1]))
            var p3 = Sloped[Self.E](ps[2], ofma(unum[Self.E, -3.0](), ps[3], ps[2]))
            comptime for row in range(MODE_ROWS):  # small-loop(the numbers of a step)
                _put[Self.SLOPE](dst, g, row, etd_row[row](whole, half, p1, p2, p3, q1), spread)
        else:
            # the stages' own forms, one from those before it
            var ev = SIMD[Self.E, 4](one)
            var ed = SIMD[Self.E, 4](none)
            var cv = SIMD[Self.E, 16](none)
            var cd = SIMD[Self.E, 16](none)
            var gamma = ark_gamma[Self.E]()
            var less = oq(one, os(one, om(gamma, z)))
            var solved = Sloped[Self.E](less, om(gamma, om(less, less)))
            var along = Sloped[Self.E](z, one)
            for m in range(1, MODE_STAGES):  # small-loop(the stages)
                var of_y = Sloped[Self.E](none, none)
                for j in range(m):  # small-loop(the stages before)
                    of_y = of_y.plus(Sloped[Self.E](ev[j], ed[j]).scaled(ark_implicit[Self.E](m, j)))
                of_y = of_y.times(along).plus(Sloped[Self.E](one, none)).times(solved)
                ev[m] = of_y.v
                ed[m] = of_y.d
                var row = mode_row(m)
                _put[Self.SLOPE](dst, g, row, of_y, spread)
                for j in range(m):  # small-loop(the stages before)
                    var of_n = Sloped[Self.E](none, none)
                    for l in range(j + 1, m):  # small-loop(those between)
                        of_n = of_n.plus(Sloped[Self.E](cv[4 * l + j], cd[4 * l + j]).scaled(ark_implicit[Self.E](m, l)))
                    of_n = of_n.times(along).plus(Sloped[Self.E](ark_explicit[Self.E](m, j), none)).times(solved)
                    cv[4 * m + j] = of_n.v
                    cd[4 * m + j] = of_n.d
                    _put[Self.SLOPE](dst, g, row + 1 + j, of_n, spread)
            var last = mode_row(MODE_STAGES)
            _put[Self.SLOPE](dst, g, last, Sloped[Self.E](ev[3], ed[3]), spread)
            for j in range(3):  # small-loop(the stages)
                var more = os(ark_weight[Self.E](j), ark_explicit[Self.E](3, j))
                _put[Self.SLOPE](dst, g, last + 1 + j, Sloped[Self.E](oa(cv[12 + j], more), cd[12 + j]), spread)
            _put[Self.SLOPE](dst, g, last + 4, Sloped[Self.E](ark_weight[Self.E](3), none), spread)


@always_inline
def _is_start(row: Int) -> Bool:
    """Whether a row is an E, which has no dt in it."""
    return row == 0 or row == 2 or row == 5 or row == 9


@always_inline
def _put[W: DType, //, SLOPE: Bool](dst: WPtr[W], g: StiffArgsOf[W], row: Int, x: Sloped[W], spread: Scalar[W]):
    """Row `row` of the mode: x, dt with it where it multiplies an N; or its derivative in the rate, dz / drate = -|k|^2 dt."""
    var v = x.v
    comptime if SLOPE:
        v = uneg(om(x.d, spread))
    if not _is_start(row):
        v = om(v, g.s3)
    dst[unsafe_offset=row * g.n] = v


@always_inline
def mode_time[W: DType](method: Int, i: Int) -> Scalar[W]:
    """Stage i's time in steps."""
    if method == MODE_ARK:
        return ark_time[W](i)
    return unum[W, 0.0]() if i == 0 else (unum[W, 1.0]() if i == 3 else unum[W, 0.5]())
