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

LAYOUT: [rates, MODE_ROWS, modes]; row (m - 1) (m + 2) / 2 is E_m, and the m rows after it A_m0 .. A_m(m-1). State: none."""
from core.pinned_scalar import pk_a, pk_exp, pk_fma, pk_m, pk_q, pk_s
from pde.pde_body import pde_wavenumber2
from stiff.ark_table import ARK_GAMMA, ark_explicit, ark_implicit, ark_time, ark_weight
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell

comptime MODE_ETDRK4 = 0
comptime MODE_ARK = 1
comptime MODE_STAGES = 4
comptime MODE_ROWS = 14


@always_inline
def mode_row(m: Int) -> Int:
    """The row of E_m, m = 1 .. 4 (4: the step)."""
    return (m - 1) * (m + 2) // 2


struct Sloped(ImplicitlyCopyable, Movable):
    """A number of a mode and its derivative in z."""

    var v: Float32
    var d: Float32

    @always_inline
    def __init__(out self, v: Float32, d: Float32):
        self.v = v
        self.d = d

    @always_inline
    def plus(self, o: Sloped) -> Sloped:
        return Sloped(pk_a(self.v, o.v), pk_a(self.d, o.d))

    @always_inline
    def times(self, o: Sloped) -> Sloped:
        return Sloped(pk_m(self.v, o.v), pk_fma(self.v, o.d, pk_m(self.d, o.v)))

    @always_inline
    def scaled(self, a: Float32) -> Sloped:
        return Sloped(pk_m(a, self.v), pk_m(a, self.d))


@always_inline
def mode_phis(z: Float32) -> SIMD[DType.float32, 4]:
    """phi_1 .. phi_4 at z <= 0."""
    var p = SIMD[DType.float32, 4](0.0)
    if z > Float32(-1):
        # sum_j z^j / (j + 4)!, to z^9 / 13!: the next term is under 1e-11, phi_4 over 0.03
        var s = Float32(1.0 / 6227020800.0)
        s = pk_fma(s, z, Float32(1.0 / 479001600.0))
        s = pk_fma(s, z, Float32(1.0 / 39916800.0))
        s = pk_fma(s, z, Float32(1.0 / 3628800.0))
        s = pk_fma(s, z, Float32(1.0 / 362880.0))
        s = pk_fma(s, z, Float32(1.0 / 40320.0))
        s = pk_fma(s, z, Float32(1.0 / 5040.0))
        s = pk_fma(s, z, Float32(1.0 / 720.0))
        s = pk_fma(s, z, Float32(1.0 / 120.0))
        s = pk_fma(s, z, Float32(1.0 / 24.0))
        p[3] = s
        p[2] = pk_fma(z, s, Float32(1.0 / 6.0))
        p[1] = pk_fma(z, p[2], Float32(0.5))
        p[0] = pk_fma(z, p[1], Float32(1))
        return p
    p[0] = pk_q(pk_s(pk_exp(z), Float32(1)), z)
    p[1] = pk_q(pk_s(p[0], Float32(1)), z)
    p[2] = pk_q(pk_s(p[1], Float32(0.5)), z)
    p[3] = pk_q(pk_s(p[2], Float32(1.0 / 6.0)), z)
    return p


@always_inline
def etd_row[row: Int](e: Sloped, half: Sloped, p1: Sloped, p2: Sloped, p3: Sloped, q1: Sloped) -> Sloped:
    """Row `row` of ETDRK4 for dt = 1; `half` and `q1` are e^(z/2) and phi_1(z/2), their slopes in z."""
    comptime if row == 0 or row == 2:  # E_1, E_2
        return half
    elif row == 1 or row == 4:  # A_10, A_21
        return q1.scaled(Float32(0.5))
    elif row == 5:  # E_3
        return half.times(half)
    elif row == 6:  # A_30
        return Sloped(pk_s(half.v, Float32(1)), half.d).times(q1).scaled(Float32(0.5))
    elif row == 8:  # A_32
        return q1
    elif row == 9:  # E_4
        return e
    elif row == 10:  # A_40
        return p1.plus(p2.scaled(Float32(-3))).plus(p3.scaled(Float32(4)))
    elif row == 11 or row == 12:  # A_41, A_42
        return p2.scaled(Float32(2)).plus(p3.scaled(Float32(-4)))
    elif row == 13:  # A_43
        return p3.scaled(Float32(4)).plus(p2.scaled(Float32(-1)))
    else:  # A_20, A_31
        return Sloped(Float32(0), Float32(0))


struct ModeTable[METHOD: Int, SLOPE: Bool](StiffCell):
    """Mode i of rate v (item v n + i) -> its MODE_ROWS numbers, or their derivatives in the rate. a the table, b the rates; n, i0 .. i2 the
    modes and the grid, i3 its axes, s0 .. s2 the axes' 2 pi / length, s3 dt."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var v = u // g.n
        var i = u - v * g.n
        var dst = a.unsafe_offset(v * MODE_ROWS * g.n + i)
        var spread = pk_m(pde_wavenumber2(i, g.i0, g.i1, g.i2, 3 - g.i3, g.s0, g.s1, g.s2), g.s3)
        var z = -pk_m(b[unsafe_offset=v], spread)
        comptime if Self.METHOD == MODE_ETDRK4:
            var h = pk_m(Float32(0.5), z)
            var ps = mode_phis(z)
            var hs = mode_phis(h)
            var ez = pk_exp(z)
            var eh = pk_exp(h)
            var whole = Sloped(ez, ez)
            var half = Sloped(eh, pk_m(Float32(0.5), eh))
            var q1 = Sloped(hs[0], pk_m(Float32(0.5), pk_s(hs[0], hs[1])))
            var p1 = Sloped(ps[0], pk_s(ps[0], ps[1]))
            var p2 = Sloped(ps[1], pk_fma(Float32(-2), ps[2], ps[1]))
            var p3 = Sloped(ps[2], pk_fma(Float32(-3), ps[3], ps[2]))
            comptime for row in range(MODE_ROWS):  # small-loop(the numbers of a step)
                _put[Self.SLOPE](dst, g, row, etd_row[row](whole, half, p1, p2, p3, q1), spread)
        else:
            # the stages' own forms, one from those before it
            var ev = SIMD[DType.float32, 4](1.0)
            var ed = SIMD[DType.float32, 4](0.0)
            var cv = SIMD[DType.float32, 16](0.0)
            var cd = SIMD[DType.float32, 16](0.0)
            var less = pk_q(Float32(1), pk_s(Float32(1), pk_m(ARK_GAMMA, z)))
            var solved = Sloped(less, pk_m(ARK_GAMMA, pk_m(less, less)))
            var along = Sloped(z, Float32(1))
            for m in range(1, MODE_STAGES):  # small-loop(the stages)
                var of_y = Sloped(Float32(0), Float32(0))
                for j in range(m):  # small-loop(the stages before)
                    of_y = of_y.plus(Sloped(ev[j], ed[j]).scaled(ark_implicit(m, j)))
                of_y = of_y.times(along).plus(Sloped(Float32(1), Float32(0))).times(solved)
                ev[m] = of_y.v
                ed[m] = of_y.d
                var row = mode_row(m)
                _put[Self.SLOPE](dst, g, row, of_y, spread)
                for j in range(m):  # small-loop(the stages before)
                    var of_n = Sloped(Float32(0), Float32(0))
                    for l in range(j + 1, m):  # small-loop(those between)
                        of_n = of_n.plus(Sloped(cv[4 * l + j], cd[4 * l + j]).scaled(ark_implicit(m, l)))
                    of_n = of_n.times(along).plus(Sloped(ark_explicit(m, j), Float32(0))).times(solved)
                    cv[4 * m + j] = of_n.v
                    cd[4 * m + j] = of_n.d
                    _put[Self.SLOPE](dst, g, row + 1 + j, of_n, spread)
            var last = mode_row(MODE_STAGES)
            _put[Self.SLOPE](dst, g, last, Sloped(ev[3], ed[3]), spread)
            for j in range(3):  # small-loop(the stages)
                var more = pk_s(ark_weight(j), ark_explicit(3, j))
                _put[Self.SLOPE](dst, g, last + 1 + j, Sloped(pk_a(cv[12 + j], more), cd[12 + j]), spread)
            _put[Self.SLOPE](dst, g, last + 4, Sloped(ark_weight(3), Float32(0)), spread)


@always_inline
def _is_start(row: Int) -> Bool:
    """Whether a row is an E, which has no dt in it."""
    return row == 0 or row == 2 or row == 5 or row == 9


@always_inline
def _put[SLOPE: Bool](dst: FPtr, g: StiffArgs, row: Int, x: Sloped, spread: Float32):
    """Row `row` of the mode: x, dt with it where it multiplies an N; or its derivative in the rate, dz / drate = -|k|^2 dt."""
    var v = x.v
    comptime if SLOPE:
        v = -pk_m(x.d, spread)
    if not _is_start(row):
        v = pk_m(v, g.s3)
    dst[unsafe_offset=row * g.n] = v


@always_inline
def mode_time(method: Int, i: Int) -> Float32:
    """Stage i's time in steps."""
    if method == MODE_ARK:
        return ark_time(i)
    return Float32(0) if i == 0 else (Float32(1) if i == 3 else Float32(0.5))
