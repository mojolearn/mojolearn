# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The degree and scaling RULES of the matrix exponential (scaling and squaring with a Pade approximant of degree 3, 5,
7, 9 or 13, chosen as SciPy's `scipy.linalg.expm` chooses it: Al-Mohy and Higham 2009, Algorithm 6.1), ONE body for
both routes: the per-matrix unit (pkpd/expm_bodies.mojo `pk_expm`, one matrix per device thread or host task) and the
wide route of one large matrix whose products, norms and solve run on the parallel kit (gemm/linalg_expm_wide.mojo
`lin_expm_wide`). Each is scalar float32 arithmetic through core/pinned_scalar.mojo's seams on norms the route
computed, so the same norms give the same degree and scaling on every column.

WHY A MODULE OF ITS OWN (lane w653, item 0 of the orchestrator's merge of lane/w649-scipy-next, 2026-12-23): these
pieces were in pkpd/expm_bodies.mojo, which is not a leaf of the stats family, and the gemm family's wide route
imported it (tools/ops/check_layering.py rule b: `gemm/linalg_expm_wide.mojo -> pkpd/expm_bodies.mojo`). Moved here
unchanged (the same statements: the same bits), an allowed leaf of the stats family (tools/ops/layering.json) that
imports only core/pinned_scalar.mojo and the leaf pkpd/scalar_steps.mojo; pkpd/expm_bodies.mojo imports them back, so
its callers are unchanged.
Constants and pure scalar functions only: no state, no loop over data, no allocation.
"""
from core.pinned_scalar import pk_a, pk_m, pk_q, pk_s
from pkpd.scalar_steps import pk_log2, pk_ceil


@always_inline
def pk_pade_b(m: Int, k: Int) -> Float32:
    """b_k of the degree-m Pade approximant of exp (Higham 2005, the coefficients SciPy's helper uses)."""
    if m == 3:
        if k == 0:
            return Float32(120.0)
        if k == 1:
            return Float32(60.0)
        if k == 2:
            return Float32(12.0)
        return Float32(1.0)
    if m == 5:
        if k == 0:
            return Float32(30240.0)
        if k == 1:
            return Float32(15120.0)
        if k == 2:
            return Float32(3360.0)
        if k == 3:
            return Float32(420.0)
        if k == 4:
            return Float32(30.0)
        return Float32(1.0)
    if m == 7:
        if k == 0:
            return Float32(17297280.0)
        if k == 1:
            return Float32(8648640.0)
        if k == 2:
            return Float32(1995840.0)
        if k == 3:
            return Float32(277200.0)
        if k == 4:
            return Float32(25200.0)
        if k == 5:
            return Float32(1512.0)
        if k == 6:
            return Float32(56.0)
        return Float32(1.0)
    if m == 9:
        if k == 0:
            return Float32(17643225600.0)
        if k == 1:
            return Float32(8821612800.0)
        if k == 2:
            return Float32(2075673600.0)
        if k == 3:
            return Float32(302702400.0)
        if k == 4:
            return Float32(30270240.0)
        if k == 5:
            return Float32(2162160.0)
        if k == 6:
            return Float32(110880.0)
        if k == 7:
            return Float32(3960.0)
        if k == 8:
            return Float32(90.0)
        return Float32(1.0)
    # m == 13
    if k == 0:
        return Float32(64764752532480000.0)
    if k == 1:
        return Float32(32382376266240000.0)
    if k == 2:
        return Float32(7771770303897600.0)
    if k == 3:
        return Float32(1187353796428800.0)
    if k == 4:
        return Float32(129060195264000.0)
    if k == 5:
        return Float32(10559470521600.0)
    if k == 6:
        return Float32(670442572800.0)
    if k == 7:
        return Float32(33522128640.0)
    if k == 8:
        return Float32(1323241920.0)
    if k == 9:
        return Float32(40840800.0)
    if k == 10:
        return Float32(960960.0)
    if k == 11:
        return Float32(16380.0)
    if k == 12:
        return Float32(182.0)
    return Float32(1.0)


@always_inline
def pk_expm_log2_c(m: Int) -> Float32:
    """log2 of SciPy's `_ell` constant c_i[m] (the reciprocal of |c_{2m+1}|), written as a word so the 1e35
    constant never enters a float32 product."""
    if m == 3:
        return Float32(16.621136113)  # log2(100800)
    if m == 5:
        return Float32(33.227828135)  # log2(10059033600)
    if m == 7:
        return Float32(51.994755316)  # log2(4487938430976000)
    if m == 9:
        return Float32(72.325163015)  # log2(5914384781877411840000)
    return Float32(116.448013836)  # log2(113250775606021113483283660800000000)


#: SciPy's theta_m (scipy/linalg/_matfuncs.py `expm`'s branch constants, Al-Mohy and Higham 2009 Table 3.1).
comptime PK_EXPM_THETA_3 = Float32(1.495585217958292e-002)
comptime PK_EXPM_THETA_5 = Float32(2.539398330063230e-001)
comptime PK_EXPM_THETA_7 = Float32(9.504178996162932e-001)
comptime PK_EXPM_THETA_9 = Float32(2.097847961257068e+000)
comptime PK_EXPM_THETA_13 = Float32(4.25)


@always_inline
def pk_expm_ell_from(log_norm: Float32, na: Float32, m: Int) -> Int:
    """The end of SciPy's `_ell(B, m)` from log2 ||abs(B)^(2m+1)||_1 (`log_norm`) and ||B||_1 (`na` > 0):
    max(ceil(log2(alpha / u) / (2m)), 0), alpha = ||abs(B)^(2m+1)||_1 / (||B||_1 c_m), u = 2^-53."""
    var value = pk_s(pk_s(log_norm, pk_log2(na)), pk_expm_log2_c(m))
    value = pk_a(value, Float32(53.0))
    var e = pk_ceil(pk_q(value, Float32(2 * m)))
    return e if e > 0 else 0


@always_inline
def pk_expm_s0(eta_5: Float32) -> Int:
    """SciPy's first scaling for degree 13: max(ceil(log2(eta_5 / theta_13)), 0) (0 for eta_5 = 0)."""
    var s = 0
    if eta_5 > Float32(0):
        s = pk_ceil(pk_log2(pk_q(eta_5, PK_EXPM_THETA_13)))
        if s < 0:
            s = 0
    return s


@always_inline
def pk_expm_half_power(s: Int) -> Float32:
    """2^-s as s exact halvings (s >= 0)."""
    var f = Float32(1.0)
    for _ in range(s):
        f = pk_m(f, Float32(0.5))
    return f
