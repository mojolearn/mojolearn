# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS OF THE STEPS (lane S11): BDF's (stiff/steps_bdf.mojo) and Radau's (stiff/steps_radau.mojo), each the work of one component of one
state in one launch, in the operations and the order of the dense steppers of pkpd/ode_bodies.mojo, whose coefficients they share
(pkpd/implicit_coefficients.mojo). `m` words are a vector of all states; a method's vectors stand m words apart.

No launch, no allocation, no state."""
from core.pinned_scalar import pk_a, pk_abs, pk_fma, pk_m, pk_max, pk_q, pk_s
from pkpd.implicit_coefficients import (
    _RD_E0, _RD_E1, _RD_E2, _RD_P00, _RD_P01, _RD_P02, _RD_P10, _RD_P11, _RD_P12, _RD_P20, _RD_P21, _RD_P22, _bdf_gamma, _dot3, _radau_ti0,
    _radau_ti1, _radau_ti2,
)
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell


struct ScaledLess(StiffCell):
    """a = s0 b - c."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_s(pk_m(g.s0, b[unsafe_offset=u]), c[unsafe_offset=u])


struct AddedBoth(StiffCell):
    """a += c, b += c."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var x = c[unsafe_offset=u]
        a[unsafe_offset=u] = pk_a(a[unsafe_offset=u], x)
        b[unsafe_offset=u] = pk_a(b[unsafe_offset=u], x)


# ---------------------------------------------------------------- BDF


struct BdfBegin(StiffCell):
    """Component u of the differences' eight rows at order 1: y = b, s0 times its slope c, zeros."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = b[unsafe_offset=u]
        a[unsafe_offset=g.n + u] = pk_m(c[unsafe_offset=u], g.s0)
        for k in range(2, 8):
            a[unsafe_offset=k * g.n + u] = Float32(0)


struct BdfPredict(StiffCell):
    """The prediction a, its scale f and psi e from the differences b: order i0, alpha s1, rtol s0, d the i1 absolute tolerances; c = 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var acc = pk_a(Float32(0), b[unsafe_offset=u])
        var ps = Float32(0)
        for k in range(1, g.i0 + 1):
            var v = b[unsafe_offset=k * g.n + u]
            acc = pk_a(acc, v)
            ps = pk_fma(v, _bdf_gamma(k), ps)
        a[unsafe_offset=u] = acc
        f[unsafe_offset=u] = pk_fma(g.s0, pk_abs(acc), d[unsafe_offset=u % g.i1])
        e[unsafe_offset=u] = pk_q(ps, g.s1)
        c[unsafe_offset=u] = Float32(0)


struct BdfChanged(StiffCell):
    """Word u of the differences after a change of the step: rows 0 .. i0 are (R U)^T times those of b, c its 6 x 6 words; the rest stay."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        if row > g.i0:
            a[unsafe_offset=u] = b[unsafe_offset=u]
            return
        var i = u - row * g.n
        var acc = Float32(0)
        for k in range(g.i0 + 1):
            acc = pk_fma(c[unsafe_offset=k * 6 + row], b[unsafe_offset=k * g.n + i], acc)
        a[unsafe_offset=u] = acc


struct BdfAccept(StiffCell):
    """An accepted step of order i0: the differences a take the correction b; the state c takes d."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var k = g.i0
        var x = b[unsafe_offset=u]
        a[unsafe_offset=(k + 2) * g.n + u] = pk_s(x, a[unsafe_offset=(k + 1) * g.n + u])
        a[unsafe_offset=(k + 1) * g.n + u] = x
        for i in range(k, -1, -1):
            x = pk_a(a[unsafe_offset=i * g.n + u], x)
            a[unsafe_offset=i * g.n + u] = x
        c[unsafe_offset=u] = d[unsafe_offset=u]


# ---------------------------------------------------------------- Radau


struct RadauGuess(StiffCell):
    """The three stages' Z0 a and W0 f: the last step's polynomial, b (three rows) from c, past its end at the fractions s0 .. s2, less the state d;
    with i0 = 0 (no step yet) 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var z0 = Float32(0)
        var z1 = Float32(0)
        var z2 = Float32(0)
        if g.i0 != 0:
            var q0 = b[unsafe_offset=u]
            var q1 = b[unsafe_offset=m + u]
            var q2 = b[unsafe_offset=2 * m + u]
            var old = c[unsafe_offset=u]
            var y = d[unsafe_offset=u]
            z0 = pk_s(pk_fma(pk_fma(pk_fma(q2, g.s0, q1), g.s0, q0), g.s0, old), y)
            z1 = pk_s(pk_fma(pk_fma(pk_fma(q2, g.s1, q1), g.s1, q0), g.s1, old), y)
            z2 = pk_s(pk_fma(pk_fma(pk_fma(q2, g.s2, q1), g.s2, q0), g.s2, old), y)
        a[unsafe_offset=u] = z0
        a[unsafe_offset=m + u] = z1
        a[unsafe_offset=2 * m + u] = z2
        f[unsafe_offset=u] = _radau_ti0(z0, z1, z2)
        f[unsafe_offset=m + u] = _radau_ti1(z0, z1, z2)
        f[unsafe_offset=2 * m + u] = _radau_ti2(z0, z1, z2)


struct RadauStage(StiffCell):
    """The stages' states: a = c + b, c the one state of the three."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = pk_a(c[unsafe_offset=u % g.n], b[unsafe_offset=u])


struct RadauResidual(StiffCell):
    """The transformed residuals a (three vectors) from the slopes b and M W c: s0 the h of the matrices, s1 .. s3 the eigenvalues' parts."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var x = b[unsafe_offset=u]
        var y = b[unsafe_offset=m + u]
        var z = b[unsafe_offset=2 * m + u]
        var w1 = c[unsafe_offset=m + u]
        var w2 = c[unsafe_offset=2 * m + u]
        a[unsafe_offset=u] = pk_s(pk_m(g.s0, _radau_ti0(x, y, z)), pk_m(g.s1, c[unsafe_offset=u]))
        a[unsafe_offset=m + u] = pk_s(pk_m(g.s0, _radau_ti1(x, y, z)), pk_fma(g.s2, w1, pk_m(g.s3, w2)))
        a[unsafe_offset=2 * m + u] = pk_s(pk_m(g.s0, _radau_ti2(x, y, z)), pk_s(pk_m(g.s2, w2), pk_m(g.s3, w1)))


struct RadauNewton(StiffCell):
    """W += dW, Z = T W: a, b and c."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var w0 = pk_a(a[unsafe_offset=u], b[unsafe_offset=u])
        var w1 = pk_a(a[unsafe_offset=m + u], b[unsafe_offset=m + u])
        var w2 = pk_a(a[unsafe_offset=2 * m + u], b[unsafe_offset=2 * m + u])
        a[unsafe_offset=u] = w0
        a[unsafe_offset=m + u] = w1
        a[unsafe_offset=2 * m + u] = w2
        c[unsafe_offset=u] = _dot3(Float32(0.09443876248897524), w0, Float32(-0.14125529502095421), w1, Float32(0.03002919410514742), w2)
        c[unsafe_offset=m + u] = _dot3(Float32(0.25021312296533332), w0, Float32(0.20412935229379994), w1, Float32(-0.38294211275726192), w2)
        c[unsafe_offset=2 * m + u] = pk_a(w0, w1)


struct RadauEnd(StiffCell):
    """The new state a = c + Z_3, its scale e (rtol s0, the i1 absolute tolerances d) and s1 Z^T E, f: b is Z."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var z2 = b[unsafe_offset=2 * g.n + u]
        var y = c[unsafe_offset=u]
        var made = pk_a(y, z2)
        a[unsafe_offset=u] = made
        e[unsafe_offset=u] = pk_fma(pk_max(pk_abs(y), pk_abs(made)), g.s0, d[unsafe_offset=u % g.i1])
        f[unsafe_offset=u] = pk_m(g.s1, _dot3(_RD_E0, b[unsafe_offset=u], _RD_E1, b[unsafe_offset=g.n + u], _RD_E2, z2))


struct RadauAccept(StiffCell):
    """The step's polynomial a (three rows) from Z b; the old state c takes the state d, and d the new one e."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var x = b[unsafe_offset=u]
        var y = b[unsafe_offset=m + u]
        var z = b[unsafe_offset=2 * m + u]
        a[unsafe_offset=u] = _dot3(_RD_P00, x, _RD_P10, y, _RD_P20, z)
        a[unsafe_offset=m + u] = _dot3(_RD_P01, x, _RD_P11, y, _RD_P21, z)
        a[unsafe_offset=2 * m + u] = _dot3(_RD_P02, x, _RD_P12, y, _RD_P22, z)
        c[unsafe_offset=u] = d[unsafe_offset=u]
        d[unsafe_offset=u] = e[unsafe_offset=u]


struct RadauAt(StiffCell):
    """The state at the fraction s0 of the last step: b the polynomial, c the state it began from."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var acc = pk_fma(pk_fma(b[unsafe_offset=2 * g.n + u], g.s0, b[unsafe_offset=g.n + u]), g.s0, b[unsafe_offset=u])
        a[unsafe_offset=u] = pk_fma(acc, g.s0, c[unsafe_offset=u])
