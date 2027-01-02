# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS OF THE STEPS (lane S11): BDF's (stiff/steps_bdf.mojo) and Radau's (stiff/steps_radau.mojo), each the work of one component of one
state in one launch, in the operations and the order of the dense steppers of pkpd/ode_bodies.mojo, whose coefficients they share
(pkpd/implicit_coefficients.mojo). `m` words are a vector of all states; a method's vectors stand m words apart. W: the integration's word.

No launch, no allocation, no state."""
from core.width_words import uabs
from pkpd.implicit_coefficients import (
    RX_E0, RX_E1, RX_E2, RX_P00, RX_P01, RX_P02, RX_P10, RX_P11, RX_P12, RX_P20, RX_P21, RX_P22, _bdf_gamma, _dot3, _radau_ti0, _radau_ti1,
    _radau_ti2,
)
from pkpd.width_steps import WPtr, oa, ofma, om, omax, onum, oq, os
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffWordCell


struct ScaledLess[W: DType](StiffWordCell):
    """a = s0 b - c."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = os(om(g.s0, b[unsafe_offset=u]), c[unsafe_offset=u])


struct AddedBoth[W: DType](StiffWordCell):
    """a += c, b += c."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var x = c[unsafe_offset=u]
        a[unsafe_offset=u] = oa(a[unsafe_offset=u], x)
        b[unsafe_offset=u] = oa(b[unsafe_offset=u], x)


# ---------------------------------------------------------------- BDF


struct BdfBegin[W: DType](StiffWordCell):
    """Component u of the differences' eight rows at order 1: y = b, s0 times its slope c, zeros."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = b[unsafe_offset=u]
        a[unsafe_offset=g.n + u] = om(c[unsafe_offset=u], g.s0)
        for k in range(2, 8):
            a[unsafe_offset=k * g.n + u] = onum[Self.E, 0.0]()


struct BdfPredict[W: DType](StiffWordCell):
    """The prediction a, its scale f and psi e from the differences b: order i0, alpha s1, rtol s0, d the i1 absolute tolerances; c = 0."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var acc = oa(onum[Self.E, 0.0](), b[unsafe_offset=u])
        var ps = onum[Self.E, 0.0]()
        for k in range(1, g.i0 + 1):
            var v = b[unsafe_offset=k * g.n + u]
            acc = oa(acc, v)
            ps = ofma(v, _bdf_gamma[Self.E](k), ps)
        a[unsafe_offset=u] = acc
        f[unsafe_offset=u] = ofma(g.s0, uabs(acc), d[unsafe_offset=u % g.i1])
        e[unsafe_offset=u] = oq(ps, g.s1)
        c[unsafe_offset=u] = onum[Self.E, 0.0]()


struct BdfChanged[W: DType](StiffWordCell):
    """Word u of the differences after a change of the step: rows 0 .. i0 are (R U)^T times those of b, c its 6 x 6 words; the rest stay."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        if row > g.i0:
            a[unsafe_offset=u] = b[unsafe_offset=u]
            return
        var i = u - row * g.n
        var acc = onum[Self.E, 0.0]()
        for k in range(g.i0 + 1):
            acc = ofma(c[unsafe_offset=k * 6 + row], b[unsafe_offset=k * g.n + i], acc)
        a[unsafe_offset=u] = acc


struct BdfAccept[W: DType](StiffWordCell):
    """An accepted step of order i0: the differences a take the correction b; the state c takes d."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var k = g.i0
        var x = b[unsafe_offset=u]
        a[unsafe_offset=(k + 2) * g.n + u] = os(x, a[unsafe_offset=(k + 1) * g.n + u])
        a[unsafe_offset=(k + 1) * g.n + u] = x
        for i in range(k, -1, -1):
            x = oa(a[unsafe_offset=i * g.n + u], x)
            a[unsafe_offset=i * g.n + u] = x
        c[unsafe_offset=u] = d[unsafe_offset=u]


# ---------------------------------------------------------------- Radau


struct RadauGuess[W: DType](StiffWordCell):
    """The three stages' Z0 a and W0 f: the last step's polynomial, b (three rows) from c, past its end at the fractions s0 .. s2, less the state d;
    with i0 = 0 (no step yet) 0."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var z0 = onum[Self.E, 0.0]()
        var z1 = onum[Self.E, 0.0]()
        var z2 = onum[Self.E, 0.0]()
        if g.i0 != 0:
            var q0 = b[unsafe_offset=u]
            var q1 = b[unsafe_offset=m + u]
            var q2 = b[unsafe_offset=2 * m + u]
            var old = c[unsafe_offset=u]
            var y = d[unsafe_offset=u]
            z0 = os(ofma(ofma(ofma(q2, g.s0, q1), g.s0, q0), g.s0, old), y)
            z1 = os(ofma(ofma(ofma(q2, g.s1, q1), g.s1, q0), g.s1, old), y)
            z2 = os(ofma(ofma(ofma(q2, g.s2, q1), g.s2, q0), g.s2, old), y)
        a[unsafe_offset=u] = z0
        a[unsafe_offset=m + u] = z1
        a[unsafe_offset=2 * m + u] = z2
        f[unsafe_offset=u] = _radau_ti0(z0, z1, z2)
        f[unsafe_offset=m + u] = _radau_ti1(z0, z1, z2)
        f[unsafe_offset=2 * m + u] = _radau_ti2(z0, z1, z2)


struct RadauStage[W: DType](StiffWordCell):
    """The stages' states: a = c + b, c the one state of the three."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = oa(c[unsafe_offset=u % g.n], b[unsafe_offset=u])


struct RadauResidual[W: DType](StiffWordCell):
    """The transformed residuals a (three vectors) from the slopes b and M W c: s0 the h of the matrices, s1 .. s3 the eigenvalues' parts."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var x = b[unsafe_offset=u]
        var y = b[unsafe_offset=m + u]
        var z = b[unsafe_offset=2 * m + u]
        var w1 = c[unsafe_offset=m + u]
        var w2 = c[unsafe_offset=2 * m + u]
        a[unsafe_offset=u] = os(om(g.s0, _radau_ti0(x, y, z)), om(g.s1, c[unsafe_offset=u]))
        a[unsafe_offset=m + u] = os(om(g.s0, _radau_ti1(x, y, z)), ofma(g.s2, w1, om(g.s3, w2)))
        a[unsafe_offset=2 * m + u] = os(om(g.s0, _radau_ti2(x, y, z)), os(om(g.s2, w2), om(g.s3, w1)))


struct RadauNewton[W: DType](StiffWordCell):
    """W += dW, Z = T W: a, b and c."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var w0 = oa(a[unsafe_offset=u], b[unsafe_offset=u])
        var w1 = oa(a[unsafe_offset=m + u], b[unsafe_offset=m + u])
        var w2 = oa(a[unsafe_offset=2 * m + u], b[unsafe_offset=2 * m + u])
        a[unsafe_offset=u] = w0
        a[unsafe_offset=m + u] = w1
        a[unsafe_offset=2 * m + u] = w2
        c[unsafe_offset=u] = _dot3(onum[Self.E, 0.09443876248897524](), w0, onum[Self.E, -0.14125529502095421](), w1, onum[Self.E, 0.03002919410514742](), w2)
        c[unsafe_offset=m + u] = _dot3(onum[Self.E, 0.25021312296533332](), w0, onum[Self.E, 0.20412935229379994](), w1,
                                       onum[Self.E, -0.38294211275726192](), w2)
        c[unsafe_offset=2 * m + u] = oa(w0, w1)


struct RadauEnd[W: DType](StiffWordCell):
    """The new state a = c + Z_3, its scale e (rtol s0, the i1 absolute tolerances d) and s1 Z^T E, f: b is Z."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var z2 = b[unsafe_offset=2 * g.n + u]
        var y = c[unsafe_offset=u]
        var made = oa(y, z2)
        a[unsafe_offset=u] = made
        e[unsafe_offset=u] = ofma(omax(uabs(y), uabs(made)), g.s0, d[unsafe_offset=u % g.i1])
        f[unsafe_offset=u] = om(g.s1, _dot3(onum[Self.E, RX_E0](), b[unsafe_offset=u], onum[Self.E, RX_E1](), b[unsafe_offset=g.n + u],
                                            onum[Self.E, RX_E2](), z2))


struct RadauAccept[W: DType](StiffWordCell):
    """The step's polynomial a (three rows) from Z b; the old state c takes the state d, and d the new one e."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var m = g.n
        var x = b[unsafe_offset=u]
        var y = b[unsafe_offset=m + u]
        var z = b[unsafe_offset=2 * m + u]
        a[unsafe_offset=u] = _dot3(onum[Self.E, RX_P00](), x, onum[Self.E, RX_P10](), y, onum[Self.E, RX_P20](), z)
        a[unsafe_offset=m + u] = _dot3(onum[Self.E, RX_P01](), x, onum[Self.E, RX_P11](), y, onum[Self.E, RX_P21](), z)
        a[unsafe_offset=2 * m + u] = _dot3(onum[Self.E, RX_P02](), x, onum[Self.E, RX_P12](), y, onum[Self.E, RX_P22](), z)
        c[unsafe_offset=u] = d[unsafe_offset=u]
        d[unsafe_offset=u] = e[unsafe_offset=u]


struct RadauAt[W: DType](StiffWordCell):
    """The state at the fraction s0 of the last step: b the polynomial, c the state it began from."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var acc = ofma(ofma(b[unsafe_offset=2 * g.n + u], g.s0, b[unsafe_offset=g.n + u]), g.s0, b[unsafe_offset=u])
        a[unsafe_offset=u] = ofma(acc, g.s0, c[unsafe_offset=u])
