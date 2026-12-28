# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The native right-hand-side catalogue of the ODE solvers (lane pk-ode-1). No callback: a model is a rate matrix K
plus a list of terms from a fixed catalogue, the same structure for every subject, with each subject's own numbers:

    dx/dt = K x + r(t) + sum_terms term(x)

K (n x n, column-major, per subject) carries every linear process: elimination, distribution, absorption, a transit
chain written out, turnover. r(t) is the dosing input (zero-order infusions). The term codes:

    PK_TERM_MM       (1) Michaelis-Menten elimination from state i0: flux = Vmax C / (Km + C), C = x[i0] / V;
                         parameters Vmax, Km, V. dx[i0] -= flux.
    PK_TERM_IDR      (2) indirect response (Jusko), response state i0 driven by the concentration C = x[i1] / V; type
                         i2 in 1..4; parameters V, kin, kout, Emax (Imax for types 1 and 2), EC50 (IC50), gamma:
                         H = Emax C^g / (EC50^g + C^g);
                         1: dR = kin (1 - H) - kout R     2: dR = kin - kout (1 - H) R
                         3: dR = kin (1 + H) - kout R     4: dR = kin - kout (1 + H) R
    PK_TERM_TMDD     (3) target-mediated binding (Mager and Jusko 2001) between free drug i0 and free target i1 into the
                         complex i2: b = kon x[i0] x[i1] - koff x[i2]; dx[i0] -= b, dx[i1] -= b, dx[i2] += b;
                         parameters kon, koff (elimination, synthesis, degradation and internalisation are K entries and
                         PK_TERM_ZERO terms).
    PK_TERM_ZERO     (4) zero-order production into state i0 (target synthesis, baseline input); parameter k0.
    PK_TERM_TRANSIT  (5) a chain of i2 transit compartments with one rate ktr, states i0 .. i0 + i2 - 1, the last
                         feeding state i1 (Savic et al. 2007 with an integer chain); parameter ktr.

The term table (`spec`, int32, shared by every subject): spec[0] = term count, then per term five words: code, i0, i1,
i2, the term's first parameter word after K in the subject's parameter row. The Jacobian is analytic (the BDF Newton
matrix uses it; no finite differences).
"""
from pkpd.bodies import FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_pow

from pkpd.codes import (
    PK_TERM_MM, PK_TERM_IDR, PK_TERM_TMDD, PK_TERM_ZERO, PK_TERM_TRANSIT, PK_TERM_WORDS, PK_TERMS_MAX, pk_term_params,
)


def pk_spec_check(spec: IPtr, n: Int, nparams: Int) -> Bool:
    """Every term code known, every state index in range, every parameter word inside the row (checked once per call,
    by the door's RUN entry, before any subject runs)."""
    var nt = Int(spec[unsafe_offset=0])
    if nt < 0 or nt > PK_TERMS_MAX:
        return False
    for t in range(nt):
        var at = 1 + t * PK_TERM_WORDS
        var code = Int(spec[unsafe_offset=at])
        var i0 = Int(spec[unsafe_offset=at + 1])
        var i1 = Int(spec[unsafe_offset=at + 2])
        var i2 = Int(spec[unsafe_offset=at + 3])
        var po = Int(spec[unsafe_offset=at + 4])
        if code < PK_TERM_MM or code > PK_TERM_TRANSIT:
            return False
        if i0 < 0 or i0 >= n or po < 0 or n * n + po + pk_term_params(code) > nparams:
            return False
        if code == PK_TERM_IDR and (i1 < 0 or i1 >= n or i2 < 1 or i2 > 4):
            return False
        if code == PK_TERM_TMDD and (i1 < 0 or i1 >= n or i2 < 0 or i2 >= n):
            return False
        if code == PK_TERM_TRANSIT and (i1 < 0 or i1 >= n or i2 < 1 or i0 + i2 > n):
            return False
    return True


@always_inline
def _hill(c: Float32, emax: Float32, ec50: Float32, g: Float32) -> Float32:
    if not (c > Float32(0)):
        return Float32(0)
    if g == Float32(1.0):
        return pk_q(pk_m(emax, c), pk_a(ec50, c))
    var cg = pk_pow(c, g)
    return pk_q(pk_m(emax, cg), pk_a(pk_pow(ec50, g), cg))


@always_inline
def _hill_dc(c: Float32, emax: Float32, ec50: Float32, g: Float32) -> Float32:
    """dH/dC = Emax g EC50^g C^(g-1) / (EC50^g + C^g)^2 (at C <= 0: Emax / EC50 for g = 1, else 0)."""
    if not (c > Float32(0)):
        return pk_q(emax, ec50) if g == Float32(1.0) else Float32(0)
    if g == Float32(1.0):
        var den = pk_a(ec50, c)
        return pk_q(pk_m(emax, ec50), pk_m(den, den))
    var eg = pk_pow(ec50, g)
    var cg = pk_pow(c, g)
    var den = pk_a(eg, cg)
    var num = pk_m(pk_m(pk_m(emax, g), eg), pk_q(cg, c))
    return pk_q(num, pk_m(den, den))


def pk_rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, x: FPtr, xb: Int, r: FPtr, rb: Int, f: FPtr, fb: Int):
    """f = K x + r + terms(x). f must not alias x."""
    for i in range(n):
        var acc = r[unsafe_offset=rb + i]
        for k in range(n):
            acc = pk_fma(prm[unsafe_offset=pb + i + k * n], x[unsafe_offset=xb + k], acc)
        f[unsafe_offset=fb + i] = acc
    var nt = Int(spec[unsafe_offset=0])
    var tb = pb + n * n
    for t in range(nt):
        var at = 1 + t * PK_TERM_WORDS
        var code = Int(spec[unsafe_offset=at])
        var i0 = Int(spec[unsafe_offset=at + 1])
        var i1 = Int(spec[unsafe_offset=at + 2])
        var i2 = Int(spec[unsafe_offset=at + 3])
        var p0 = tb + Int(spec[unsafe_offset=at + 4])
        if code == PK_TERM_MM:
            var c = pk_q(x[unsafe_offset=xb + i0], prm[unsafe_offset=p0 + 2])
            var flux = pk_q(pk_m(prm[unsafe_offset=p0], c), pk_a(prm[unsafe_offset=p0 + 1], c))
            f[unsafe_offset=fb + i0] = pk_s(f[unsafe_offset=fb + i0], flux)
        elif code == PK_TERM_IDR:
            var c = pk_q(x[unsafe_offset=xb + i1], prm[unsafe_offset=p0])
            var kin = prm[unsafe_offset=p0 + 1]
            var kout = prm[unsafe_offset=p0 + 2]
            var h = _hill(c, prm[unsafe_offset=p0 + 3], prm[unsafe_offset=p0 + 4], prm[unsafe_offset=p0 + 5])
            var rr = x[unsafe_offset=xb + i0]
            var d: Float32
            if i2 == 1:
                d = pk_s(pk_m(kin, pk_s(Float32(1.0), h)), pk_m(kout, rr))
            elif i2 == 2:
                d = pk_s(kin, pk_m(pk_m(kout, pk_s(Float32(1.0), h)), rr))
            elif i2 == 3:
                d = pk_s(pk_m(kin, pk_a(Float32(1.0), h)), pk_m(kout, rr))
            else:
                d = pk_s(kin, pk_m(pk_m(kout, pk_a(Float32(1.0), h)), rr))
            f[unsafe_offset=fb + i0] = pk_a(f[unsafe_offset=fb + i0], d)
        elif code == PK_TERM_TMDD:
            var b = pk_s(pk_m(pk_m(prm[unsafe_offset=p0], x[unsafe_offset=xb + i0]), x[unsafe_offset=xb + i1]), pk_m(prm[unsafe_offset=p0 + 1], x[unsafe_offset=xb + i2]))
            f[unsafe_offset=fb + i0] = pk_s(f[unsafe_offset=fb + i0], b)
            f[unsafe_offset=fb + i1] = pk_s(f[unsafe_offset=fb + i1], b)
            f[unsafe_offset=fb + i2] = pk_a(f[unsafe_offset=fb + i2], b)
        elif code == PK_TERM_ZERO:
            f[unsafe_offset=fb + i0] = pk_a(f[unsafe_offset=fb + i0], prm[unsafe_offset=p0])
        else:  # PK_TERM_TRANSIT
            var ktr = prm[unsafe_offset=p0]
            for j in range(i2):
                var out_flow = pk_m(ktr, x[unsafe_offset=xb + i0 + j])
                f[unsafe_offset=fb + i0 + j] = pk_s(f[unsafe_offset=fb + i0 + j], out_flow)
                if j + 1 < i2:
                    f[unsafe_offset=fb + i0 + j + 1] = pk_a(f[unsafe_offset=fb + i0 + j + 1], out_flow)
                else:
                    f[unsafe_offset=fb + i1] = pk_a(f[unsafe_offset=fb + i1], out_flow)


def pk_jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, x: FPtr, xb: Int, jac: FPtr, jb: Int):
    """jac = d f / d x (n x n column-major: jac[i + j n] = d f_i / d x_j)."""
    for i in range(n * n):
        jac[unsafe_offset=jb + i] = prm[unsafe_offset=pb + i]
    var nt = Int(spec[unsafe_offset=0])
    var tb = pb + n * n
    for t in range(nt):
        var at = 1 + t * PK_TERM_WORDS
        var code = Int(spec[unsafe_offset=at])
        var i0 = Int(spec[unsafe_offset=at + 1])
        var i1 = Int(spec[unsafe_offset=at + 2])
        var i2 = Int(spec[unsafe_offset=at + 3])
        var p0 = tb + Int(spec[unsafe_offset=at + 4])
        if code == PK_TERM_MM:
            var v = prm[unsafe_offset=p0 + 2]
            var km = prm[unsafe_offset=p0 + 1]
            var c = pk_q(x[unsafe_offset=xb + i0], v)
            var den = pk_a(km, c)
            var dflux = pk_q(pk_m(prm[unsafe_offset=p0], km), pk_m(v, pk_m(den, den)))
            jac[unsafe_offset=jb + i0 + i0 * n] = pk_s(jac[unsafe_offset=jb + i0 + i0 * n], dflux)
        elif code == PK_TERM_IDR:
            var v = prm[unsafe_offset=p0]
            var c = pk_q(x[unsafe_offset=xb + i1], v)
            var kin = prm[unsafe_offset=p0 + 1]
            var kout = prm[unsafe_offset=p0 + 2]
            var h = _hill(c, prm[unsafe_offset=p0 + 3], prm[unsafe_offset=p0 + 4], prm[unsafe_offset=p0 + 5])
            var dh = pk_q(_hill_dc(c, prm[unsafe_offset=p0 + 3], prm[unsafe_offset=p0 + 4], prm[unsafe_offset=p0 + 5]), v)
            var rr = x[unsafe_offset=xb + i0]
            var d_r: Float32
            var d_x: Float32
            if i2 == 1:
                d_r = -kout
                d_x = -pk_m(kin, dh)
            elif i2 == 2:
                d_r = -pk_m(kout, pk_s(Float32(1.0), h))
                d_x = pk_m(pk_m(kout, rr), dh)
            elif i2 == 3:
                d_r = -kout
                d_x = pk_m(kin, dh)
            else:
                d_r = -pk_m(kout, pk_a(Float32(1.0), h))
                d_x = -pk_m(pk_m(kout, rr), dh)
            jac[unsafe_offset=jb + i0 + i0 * n] = pk_a(jac[unsafe_offset=jb + i0 + i0 * n], d_r)
            jac[unsafe_offset=jb + i0 + i1 * n] = pk_a(jac[unsafe_offset=jb + i0 + i1 * n], d_x)
        elif code == PK_TERM_TMDD:
            var kon = prm[unsafe_offset=p0]
            var koff = prm[unsafe_offset=p0 + 1]
            var db_l = pk_m(kon, x[unsafe_offset=xb + i1])
            var db_r = pk_m(kon, x[unsafe_offset=xb + i0])
            # rows i0, i1 get -db, row i2 gets +db, for columns i0 (db_l), i1 (db_r), i2 (-koff)
            jac[unsafe_offset=jb + i0 + i0 * n] = pk_s(jac[unsafe_offset=jb + i0 + i0 * n], db_l)
            jac[unsafe_offset=jb + i0 + i1 * n] = pk_s(jac[unsafe_offset=jb + i0 + i1 * n], db_r)
            jac[unsafe_offset=jb + i0 + i2 * n] = pk_a(jac[unsafe_offset=jb + i0 + i2 * n], koff)
            jac[unsafe_offset=jb + i1 + i0 * n] = pk_s(jac[unsafe_offset=jb + i1 + i0 * n], db_l)
            jac[unsafe_offset=jb + i1 + i1 * n] = pk_s(jac[unsafe_offset=jb + i1 + i1 * n], db_r)
            jac[unsafe_offset=jb + i1 + i2 * n] = pk_a(jac[unsafe_offset=jb + i1 + i2 * n], koff)
            jac[unsafe_offset=jb + i2 + i0 * n] = pk_a(jac[unsafe_offset=jb + i2 + i0 * n], db_l)
            jac[unsafe_offset=jb + i2 + i1 * n] = pk_a(jac[unsafe_offset=jb + i2 + i1 * n], db_r)
            jac[unsafe_offset=jb + i2 + i2 * n] = pk_s(jac[unsafe_offset=jb + i2 + i2 * n], koff)
        elif code == PK_TERM_ZERO:
            pass
        else:  # PK_TERM_TRANSIT
            var ktr = prm[unsafe_offset=p0]
            for j in range(i2):
                var s = i0 + j
                jac[unsafe_offset=jb + s + s * n] = pk_s(jac[unsafe_offset=jb + s + s * n], ktr)
                var dst = s + 1 if j + 1 < i2 else i1
                jac[unsafe_offset=jb + dst + s * n] = pk_a(jac[unsafe_offset=jb + dst + s * n], ktr)


def pk_jac_constant(spec: IPtr) -> Bool:
    """Whether the Jacobian does not depend on x (no term, or only zero-order and transit terms): SciPy's constant
    `jac` case, where a failed Newton iteration never re-evaluates it."""
    var nt = Int(spec[unsafe_offset=0])
    for t in range(nt):
        var code = Int(spec[unsafe_offset=1 + t * PK_TERM_WORDS])
        if code != PK_TERM_ZERO and code != PK_TERM_TRANSIT:
            return False
    return True
