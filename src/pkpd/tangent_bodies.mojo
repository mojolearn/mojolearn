# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TANGENT SYSTEM of the right-hand-side catalogue (lane w1116): the forward sensitivity equations of
pkpd/rhs_bodies.mojo along ONE direction of a subject's parameters, integrated beside the amounts by the engine's own
steppers (pkpd/ode_bodies.mojo `PkTangent`, pkpd/engine.mojo PK_METHOD_RK45_TANGENT / PK_METHOD_BDF_TANGENT). Only a
caller who asks for sensitivities reaches this file; a plain simulation compiles none of it into its steps.

With f(x, p) = K x + r + sum_terms term(x, p) and a direction dp = (dK, the terms' dparameters), the derivative
s = d x / d eps of the amounts along p + eps dp obeys

    dx/dt = f(x, p)
    ds/dt = (d f / d x)(x, p) s + (d f / d p)(x, p) dp
          = K s + dK x + sum_terms [ (d term / d x) s + (d term / d p) dp ].

THE UNIT: n = 2 m states, x in the first m words and s in the last m. THE PARAMETER ROW: two halves of
`pk_tangent_row` words each, the subject's own row (K column-major, then every term's parameters: what the plain
methods read) and the direction's row in the same layout (dK, then every term's dparameters). The dosing input r
does not depend on these parameters, so s receives no input from them (the last m rate words are 0); a bolus, a
reset and a steady state act on x as they always did, and on s as the engine's own statements act on the last m
compartments (a bolus adds nothing there, a reset empties them, a steady state iterates them). The directions that
DO move the dosing (a compartment's bioavailability, lag time, modelled rate or modelled duration) have dK and
dparameters 0 and act at the dose events, in the engine (pkpd/engine.mojo THE DOSE DIRECTIONS): what a dose event
gives s at once is added to the last m states there, and what it gives s over a time is a stream into the last m
compartments, whose rate this right-hand side adds to ds/dt as `pk_rhs` adds an infusion's to dx/dt.

FORWARD, NOT ADJOINT: a call answers the amounts at every record (records x states numbers) and has a few parameters
(a rate matrix's entries, a term's two to six numbers, the m initial amounts). One adjoint sweep serves one output
number; one tangent run serves every output for one parameter, needs no stored trajectory, and takes the forward's
own steps. So one tangent unit per (subject, parameter), each its own thread or host task.

ONE BODY: the amounts' half is pkpd/rhs_bodies.mojo `pk_rhs` itself, called over the first m states (the same
statements: under RK45 the amounts of a tangent unit are the plain run's words). The terms' derivatives below are
written against the formulas of `pk_rhs` and agree with `pk_jac` (their state derivatives are its entries).
Float32 through the IDENTICAL seams, every fold ascending: the same words on the host and on every vendor.
"""
from pkpd.bodies import FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_pow, pk_log
from pkpd.codes import (
    PK_TERM_MM, PK_TERM_IDR, PK_TERM_TMDD, PK_TERM_ZERO, PK_TERM_TRANSIT, PK_TERM_WORDS, pk_term_params,
)
from pkpd.rhs_bodies import pk_rhs, pk_jac, _hill, _hill_dc


@always_inline
def pk_tangent_row(spec: IPtr, m: Int) -> Int:
    """Words of one half of a tangent unit's parameter row: K (m x m) and every term's parameters (the door lays
    the terms' parameters one after another, so their sum is the row's tail)."""
    var words = m * m
    var nt = Int(spec[unsafe_offset=0])
    for t in range(nt):
        words += pk_term_params(Int(spec[unsafe_offset=1 + t * PK_TERM_WORDS]))
    return words


@always_inline
def _hill_tangent(c: Float32, emax: Float32, ec50: Float32, g: Float32, dc: Float32, demax: Float32, dec50: Float32,
                  dg: Float32) -> Float32:
    """dH of H = Emax C^g / (EC50^g + C^g) along (dC, dEmax, dEC50, dg):
        dH/dC    `_hill_dc` (the Jacobian's entry);
        dH/dEmax = C^g / (EC50^g + C^g);
        dH/dEC50 = -Emax C^g (g EC50^g / EC50) / (EC50^g + C^g)^2;
        dH/dg    = Emax C^g EC50^g (ln C - ln EC50) / (EC50^g + C^g)^2   (H = Emax / (1 + (EC50 / C)^g)).
    At C <= 0 `_hill` answers 0 whatever the parameters are, so only the state's part is left. A parameter whose
    dvalue is 0 is not differentiated (its formula is not evaluated: no logarithm of a value it never needed)."""
    var dh = pk_m(_hill_dc(c, emax, ec50, g), dc)
    if not (c > Float32(0)):
        return dh
    var cg = c
    var eg = ec50
    if g != Float32(1.0):
        cg = pk_pow(c, g)
        eg = pk_pow(ec50, g)
    var den = pk_a(eg, cg)
    var den2 = pk_m(den, den)
    if demax != Float32(0):
        dh = pk_a(dh, pk_q(pk_m(cg, demax), den))
    if dec50 != Float32(0):
        dh = pk_s(dh, pk_q(pk_m(pk_m(pk_m(emax, cg), pk_q(pk_m(g, eg), ec50)), dec50), den2))
    if dg != Float32(0):
        dh = pk_a(dh, pk_q(pk_m(pk_m(pk_m(pk_m(emax, cg), eg), pk_s(pk_log(c), pk_log(ec50))), dg), den2))
    return dh


def pk_rhs_tangent(prm: FPtr, pb: Int, spec: IPtr, n2: Int, x: FPtr, xb: Int, r: FPtr, rb: Int, f: FPtr, fb: Int):
    """f = (K x + r + terms(x), K s + dr + dK x + the terms' derivative along (s, dp)) for the 2 m states at
    x[xb ..] (n2 = 2 m); r the first m rate words at r[rb ..], dr the last m. f must not alias x."""
    var m = n2 // 2
    # the amounts: the plain right-hand side over the first m states and the subject's own half of the row
    pk_rhs(prm, pb, spec, m, x, xb, r, rb, f, fb)
    var db = pb + pk_tangent_row(spec, m)  # the direction's half
    var sb = xb + m
    var gb = fb + m
    for i in range(m):
        # the derivative's own input (a dose direction's streams: the engine's rates of the last m compartments; 0 for
        # every direction that moves no dose), as `pk_rhs` starts each amount from its rate
        var acc = r[unsafe_offset=rb + m + i]
        for k in range(m):
            acc = pk_fma(prm[unsafe_offset=pb + i + k * m], x[unsafe_offset=sb + k], acc)
        for k in range(m):
            acc = pk_fma(prm[unsafe_offset=db + i + k * m], x[unsafe_offset=xb + k], acc)
        f[unsafe_offset=gb + i] = acc
    var nt = Int(spec[unsafe_offset=0])
    for t in range(nt):
        var at = 1 + t * PK_TERM_WORDS
        var code = Int(spec[unsafe_offset=at])
        var i0 = Int(spec[unsafe_offset=at + 1])
        var i1 = Int(spec[unsafe_offset=at + 2])
        var i2 = Int(spec[unsafe_offset=at + 3])
        var po = m * m + Int(spec[unsafe_offset=at + 4])
        var p0 = pb + po
        var d0 = db + po
        if code == PK_TERM_MM:
            # flux = Vmax C / (Km + C), C = x / V:
            #   dflux = Vmax Km / (Km + C)^2 dC + C / (Km + C) dVmax - Vmax C / (Km + C)^2 dKm,  dC = (s - C dV) / V
            var vmax = prm[unsafe_offset=p0]
            var km = prm[unsafe_offset=p0 + 1]
            var v = prm[unsafe_offset=p0 + 2]
            var c = pk_q(x[unsafe_offset=xb + i0], v)
            var den = pk_a(km, c)
            var den2 = pk_m(den, den)
            var dc = pk_q(pk_s(x[unsafe_offset=sb + i0], pk_m(c, prm[unsafe_offset=d0 + 2])), v)
            var dflux = pk_q(pk_m(pk_m(vmax, km), dc), den2)
            dflux = pk_a(dflux, pk_q(pk_m(c, prm[unsafe_offset=d0]), den))
            dflux = pk_s(dflux, pk_q(pk_m(pk_m(vmax, c), prm[unsafe_offset=d0 + 1]), den2))
            f[unsafe_offset=gb + i0] = pk_s(f[unsafe_offset=gb + i0], dflux)
        elif code == PK_TERM_IDR:
            # parameters V, kin, kout, Emax, EC50, gamma; C = x[i1] / V, R = x[i0]
            var v = prm[unsafe_offset=p0]
            var c = pk_q(x[unsafe_offset=xb + i1], v)
            var kin = prm[unsafe_offset=p0 + 1]
            var kout = prm[unsafe_offset=p0 + 2]
            var emax = prm[unsafe_offset=p0 + 3]
            var ec50 = prm[unsafe_offset=p0 + 4]
            var g = prm[unsafe_offset=p0 + 5]
            var h = _hill(c, emax, ec50, g)
            var dc = pk_q(pk_s(x[unsafe_offset=sb + i1], pk_m(c, prm[unsafe_offset=d0])), v)
            var dh = _hill_tangent(c, emax, ec50, g, dc, prm[unsafe_offset=d0 + 3], prm[unsafe_offset=d0 + 4],
                                   prm[unsafe_offset=d0 + 5])
            var dkin = prm[unsafe_offset=d0 + 1]
            var dkout = prm[unsafe_offset=d0 + 2]
            var rr = x[unsafe_offset=xb + i0]
            var dr = x[unsafe_offset=sb + i0]
            var dd: Float32
            if i2 == 1:
                # kin (1 - H) - kout R
                dd = pk_s(pk_s(pk_s(pk_m(dkin, pk_s(Float32(1.0), h)), pk_m(kin, dh)), pk_m(dkout, rr)),
                          pk_m(kout, dr))
            elif i2 == 2:
                # kin - kout (1 - H) R
                var one_h = pk_s(Float32(1.0), h)
                dd = pk_s(pk_a(pk_s(dkin, pk_m(pk_m(dkout, one_h), rr)), pk_m(pk_m(kout, dh), rr)),
                          pk_m(pk_m(kout, one_h), dr))
            elif i2 == 3:
                # kin (1 + H) - kout R
                dd = pk_s(pk_s(pk_a(pk_m(dkin, pk_a(Float32(1.0), h)), pk_m(kin, dh)), pk_m(dkout, rr)),
                          pk_m(kout, dr))
            else:
                # kin - kout (1 + H) R
                var one_h = pk_a(Float32(1.0), h)
                dd = pk_s(pk_s(pk_s(dkin, pk_m(pk_m(dkout, one_h), rr)), pk_m(pk_m(kout, dh), rr)),
                          pk_m(pk_m(kout, one_h), dr))
            f[unsafe_offset=gb + i0] = pk_a(f[unsafe_offset=gb + i0], dd)
        elif code == PK_TERM_TMDD:
            # b = kon x0 x1 - koff x2:  db = dkon x0 x1 + kon (s0 x1 + x0 s1) - dkoff x2 - koff s2
            var kon = prm[unsafe_offset=p0]
            var koff = prm[unsafe_offset=p0 + 1]
            var x0v = x[unsafe_offset=xb + i0]
            var x1v = x[unsafe_offset=xb + i1]
            var bd = pk_m(pk_m(prm[unsafe_offset=d0], x0v), x1v)
            bd = pk_a(bd, pk_m(kon, pk_a(pk_m(x[unsafe_offset=sb + i0], x1v), pk_m(x0v, x[unsafe_offset=sb + i1]))))
            bd = pk_s(bd, pk_m(prm[unsafe_offset=d0 + 1], x[unsafe_offset=xb + i2]))
            bd = pk_s(bd, pk_m(koff, x[unsafe_offset=sb + i2]))
            f[unsafe_offset=gb + i0] = pk_s(f[unsafe_offset=gb + i0], bd)
            f[unsafe_offset=gb + i1] = pk_s(f[unsafe_offset=gb + i1], bd)
            f[unsafe_offset=gb + i2] = pk_a(f[unsafe_offset=gb + i2], bd)
        elif code == PK_TERM_ZERO:
            f[unsafe_offset=gb + i0] = pk_a(f[unsafe_offset=gb + i0], prm[unsafe_offset=d0])
        else:  # PK_TERM_TRANSIT: the flow ktr x of each chain state, d = dktr x + ktr s
            var ktr = prm[unsafe_offset=p0]
            var dktr = prm[unsafe_offset=d0]
            for j in range(i2):
                var flow = pk_a(pk_m(dktr, x[unsafe_offset=xb + i0 + j]), pk_m(ktr, x[unsafe_offset=sb + i0 + j]))
                f[unsafe_offset=gb + i0 + j] = pk_s(f[unsafe_offset=gb + i0 + j], flow)
                if j + 1 < i2:
                    f[unsafe_offset=gb + i0 + j + 1] = pk_a(f[unsafe_offset=gb + i0 + j + 1], flow)
                else:
                    f[unsafe_offset=gb + i1] = pk_a(f[unsafe_offset=gb + i1], flow)


def pk_jac_tangent(prm: FPtr, pb: Int, spec: IPtr, n2: Int, x: FPtr, xb: Int, jac: FPtr, jb: Int):
    """The Newton matrix's Jacobian of the tangent system, 2 m x 2 m column-major (jac[i + j n2]):

        [[ J(x), 0    ],
         [ dK',  J(x) ]]       J = d f / d x (`pk_jac`), dK' = dK and a transit term's dktr entries.

    The lower left block is exact wherever the catalogue is linear in the state (K, zero-order and transit terms:
    the systems whose Jacobian the engine holds constant, `pk_jac_constant`). For a term that is not (Michaelis-
    Menten, indirect response, binding) its second derivative times s is left out of that block: the Newton
    iteration then converges to the same solution of the same step equations at the rate of a held Jacobian, and
    BDF's own convergence test judges it over all 2 m components (a matrix that does not contract is refreshed or
    the step is halved, as for any held Jacobian). The solution of a step never depends on this matrix."""
    var m = n2 // 2
    # J(x), m x m with stride m, into the block's first m m words; then spread to stride n2 from the last word back
    # (a word's place at stride n2 is never below its place at stride m, so no word is overwritten before it is read)
    pk_jac(prm, pb, spec, m, x, xb, jac, jb)
    var j = m - 1
    while j >= 0:  # driver-loop: over the Jacobian's columns, last first
        var i = m - 1
        while i >= 0:  # driver-loop: over one column's rows, last first
            jac[unsafe_offset=jb + i + j * n2] = jac[unsafe_offset=jb + i + j * m]
            i -= 1
        j -= 1
    var db = pb + pk_tangent_row(spec, m)
    for c in range(m):
        for i in range(m):
            var v = jac[unsafe_offset=jb + i + c * n2]
            jac[unsafe_offset=jb + i + (m + c) * n2] = Float32(0)
            jac[unsafe_offset=jb + m + i + (m + c) * n2] = v
            jac[unsafe_offset=jb + m + i + c * n2] = prm[unsafe_offset=db + i + c * m]
    var nt = Int(spec[unsafe_offset=0])
    for t in range(nt):
        var at = 1 + t * PK_TERM_WORDS
        if Int(spec[unsafe_offset=at]) != PK_TERM_TRANSIT:
            continue
        var i0 = Int(spec[unsafe_offset=at + 1])
        var i1 = Int(spec[unsafe_offset=at + 2])
        var i2 = Int(spec[unsafe_offset=at + 3])
        var dktr = prm[unsafe_offset=db + m * m + Int(spec[unsafe_offset=at + 4])]
        for k in range(i2):
            var s = i0 + k
            jac[unsafe_offset=jb + m + s + s * n2] = pk_s(jac[unsafe_offset=jb + m + s + s * n2], dktr)
            var fed = s + 1 if k + 1 < i2 else i1
            jac[unsafe_offset=jb + m + fed + s * n2] = pk_a(jac[unsafe_offset=jb + m + fed + s * n2], dktr)
