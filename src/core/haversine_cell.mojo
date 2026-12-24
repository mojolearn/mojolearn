# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The haversine great-circle distance, ONE body for `astro.haversine_distance` (astro/geodesy.mojo) and the haversine
metric of the one pairwise distance body (neighbors/impl/distance/detail/distance_cells.mojo), with the `sin` and
`asin` it calls. Pure `@always_inline` functions of values: no state.

WHY A MODULE OF ITS OWN (lane w814, 2026-12-24): `haversine` was in astro/geodesy.mojo and `as_sin` / `as_asin` in
astro/math.mojo, so every library that computes a distance compiled the WGS-84 frames, Vincenty's solvers and the astro
request words (astro/plan.mojo) for one function. Moved here unchanged (the same statements: the same bits);
astro/math.mojo and astro/geodesy.mojo import them back, so the astro importers are unchanged.
"""
from checks.numerics import ftz, identical_sin
from core.pinned_scalar import (
    pk_m as as_m, pk_a as as_a, pk_s as as_s, pk_fma as as_fma, pk_sqrt as as_sqrt, pk_abs as as_abs,
    pk_max as as_max, pk_min as as_min, pk_cos as as_cos,
)

comptime AS_PIO2 = Float32(1.57079632679489661923)


@always_inline
def as_sin(x: Float32) -> Float32:
    """sin(x); callers pass |x| < 8192 (Cephes' reduction domain): every angle here is a reduced one."""
    return ftz(identical_sin(ftz(x)))


@always_inline
def as_asin(x_in: Float32) -> Float32:
    """asin(x), x clamped to [-1, 1]: Cephes `asinf` (above 0.5 through asin(sqrt((1 - |x|) / 2))). RULE: the split
    is `|x| > 0.5`, strict, as Cephes."""
    var x = as_max(Float32(-1.0), as_min(Float32(1.0), x_in))
    var a = as_abs(x)
    var big = a > Float32(0.5)
    var t = a
    var z = as_m(a, a)
    if big:
        z = as_m(Float32(0.5), as_s(Float32(1.0), a))
        t = as_sqrt(z)
    var p = as_fma(Float32(4.2163199048e-2), z, Float32(2.4181311049e-2))
    p = as_fma(p, z, Float32(4.5470025998e-2))
    p = as_fma(p, z, Float32(7.4953002686e-2))
    p = as_fma(p, z, Float32(1.6666752422e-1))
    var r = as_fma(as_m(t, z), p, t)
    if big:
        r = as_s(AS_PIO2, as_a(r, r))
    return -r if x < Float32(0) else r


@always_inline
def haversine(lat1: Float32, lon1: Float32, lat2: Float32, lon2: Float32, radius: Float32) -> Float32:
    var sp = as_sin(as_m(Float32(0.5), as_s(lat2, lat1)))
    var sl = as_sin(as_m(Float32(0.5), as_s(lon2, lon1)))
    var h = as_fma(as_m(as_cos(lat1), as_cos(lat2)), as_m(sl, sl), as_m(sp, sp))
    return as_m(as_m(Float32(2.0), radius), as_asin(as_min(Float32(1.0), as_sqrt(h))))
