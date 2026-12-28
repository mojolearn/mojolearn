# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Frames, on the WGS-84 ellipsoid or a given one, and geodesy on WGS-84 (lane nf-orbit, 2026-12-01), one item per call of each body:
geodetic <-> ECEF, ECEF or geodetic <-> local ENU / NED about a geodetic origin (pymap3d's functions and argument
order), the Earth-rotation rotation between an inertial (ECI) and the Earth-fixed frame, the IAU 2000 Earth rotation
angle, the haversine great-circle distance and Vincenty's inverse and direct geodesic problems.

THE PINNED DECISIONS (hazard rows, docs/families/astro.md):
- ECEF -> geodetic is Bowring's method with a FIXED count of two parametric-latitude refinements (no convergence
  test), the height by h = p cos(lat) + z sin(lat) - a sqrt(1 - e^2 sin^2(lat)) (no division by cos(lat) at the
  poles). The parametric latitude's sine and cosine come from a normalised pair, never from an atan then sin.
- Vincenty inverse: iterate lambda until |lambda - lambda_prev| <= tol, at most max_iter times. RULE: the test is
  on the float32 words, `<=`; a pair that has not met it after max_iter (nearly antipodal) returns NaN for all
  three outputs. Coincident points (sin(sigma) == 0) return distance 0 and both azimuths 0. A point pair on the
  equator line (cos^2(alpha) == 0) takes cos(2 sigma_m) = 0, as Vincenty.
- Vincenty direct: iterate sigma until |sigma - sigma_prev| <= tol, at most max_iter times; NaN when not met.
- Local frames (lane astro-precision, 2026-12-03): geodetic -> ENU / NED never subtracts two ECEF words (float32
  spacing 0.5 m near 6.4e6 m); it is formed from the angle and height differences (`geodetic_to_enu`), taken on the
  input words before the unit change. ENU -> geodetic takes one residual correction after Bowring (`from_local`).
  ECEF input / output carry the float32 ECEF spacing of their own words.
- Earth rotation angle: the day count and its fraction are separate words, the whole revolutions of the day count
  are removed before the fraction is added (float32 cannot hold a Julian date to a second in one word).
"""
from astro.math import (
    FPtr, IPtr, as_m, as_q, as_a, as_s, as_fma, as_sqrt, as_abs, as_nan, as_sin, as_cos, as_atan2,
    as_floor, as_hypot2, as_diff2, as_wrap_pi, AS_PI, AS_TWO_PI, AS_DEG, AS_RAD,
)
from core.haversine_cell import haversine  # lane w814: the one body, shared with the pairwise distances
from astro.plan import W_STR, OW_DEG, OW_IN_KIND, OW_OUT_KIND, OW_MAXIT, F_ELL, F_PARAM

# WGS-84 (NIMA TR8350.2): a, f; the rest derived in float64 and rounded once.
comptime WGS84_A = Float32(6378137.0)
comptime WGS84_F = Float32(3.3528106647474805e-03)
comptime WGS84_B = Float32(6356752.314245179)
comptime WGS84_E2 = Float32(6.6943799901413165e-03)
comptime WGS84_EP2 = Float32(6.739496742276434e-03)
comptime WGS84_ONE_MINUS_E2 = Float32(0.9933056200098587)
comptime WGS84_ONE_MINUS_F = Float32(0.9966471893352525)
# (a^2 - b^2) / b^2, Vincenty's u^2 factor (= e'^2)
comptime WGS84_UFAC = Float32(6.739496742276434e-03)


@fieldwise_init
struct Ellipse(ImplicitlyCopyable, Movable):
    """The words of an ellipsoid of revolution the frames read: its axes a >= b, e^2, e'^2, 1 - e^2 and 1 - f."""
    var a: Float32
    var b: Float32
    var e2: Float32
    var ep2: Float32
    var one_minus_e2: Float32
    var one_minus_f: Float32


@always_inline
def wgs84() -> Ellipse:
    """WGS-84, constants of the code: a call without an `ell` reads no word of it."""
    return Ellipse(WGS84_A, WGS84_B, WGS84_E2, WGS84_EP2, WGS84_ONE_MINUS_E2, WGS84_ONE_MINUS_F)


@always_inline
def _ellipse[GIVEN: Bool](fw: FPtr) -> Ellipse:
    """The call's: its float words (astro/astro_fn_entry.mojo `_ellipse_words`), or WGS-84. The table's operations for a
    given one are their own (astro/plan.mojo ASTRO_OP_*_GIVEN)."""
    comptime if GIVEN:
        return Ellipse(fw[unsafe_offset=F_ELL], fw[unsafe_offset=F_ELL + 1], fw[unsafe_offset=F_ELL + 2],
                       fw[unsafe_offset=F_ELL + 3], fw[unsafe_offset=F_ELL + 4], fw[unsafe_offset=F_ELL + 5])
    else:
        return wgs84()


# IAU 2000 Earth rotation angle: 2 pi (ERA0 + ERA_RATE * Tu + Tu), Tu = JD(UT1) - 2451545.0
comptime ERA0 = Float32(0.7790572732640)
comptime ERA_RATE = Float32(0.00273781191135448)
comptime JD2000 = Float32(2451545.0)

comptime _GEO_REFINE = 2


@always_inline
def _st(iw: IPtr, s: Int) -> Int:
    return Int(iw[unsafe_offset=W_STR + s])


@always_inline
def _ang_in(v: Float32, deg: Bool) -> Float32:
    return as_m(v, AS_DEG) if deg else v


@always_inline
def _ang_out(v: Float32, deg: Bool) -> Float32:
    return as_m(v, AS_RAD) if deg else v


# ---------------------------------------------------------------------------------------------------- bodies


@always_inline
def geodetic_to_ecef(el: Ellipse, lat: Float32, lon: Float32, h: Float32, mut x: Float32, mut y: Float32, mut z: Float32):
    """Radians in, metres out."""
    var sl = as_sin(lat)
    var cl = as_cos(lat)
    var n = as_q(el.a, as_sqrt(as_fma(-el.e2, as_m(sl, sl), Float32(1.0))))
    var nh = as_m(as_a(n, h), cl)
    x = as_m(nh, as_cos(lon))
    y = as_m(nh, as_sin(lon))
    z = as_m(as_fma(n, el.one_minus_e2, h), sl)


@always_inline
def ecef_to_geodetic(el: Ellipse, x: Float32, y: Float32, z: Float32, mut lat: Float32, mut lon: Float32, mut h: Float32):
    """Metres in, radians out: Bowring with _GEO_REFINE fixed refinements of the parametric latitude."""
    var p = as_hypot2(x, y)
    lon = as_atan2(y, x)
    # parametric latitude beta: tan(beta) = z a / (p b), as a normalised (sin, cos) pair
    var sb_n = as_m(z, el.a)
    var cb_n = as_m(p, el.b)
    var num = Float32(0)
    var den = Float32(0)
    for _ in range(_GEO_REFINE):  # small-loop(a fixed count of refinements, no convergence test)
        var r = as_hypot2(sb_n, cb_n)
        var sb = as_q(sb_n, r)
        var cb = as_q(cb_n, r)
        num = as_fma(as_m(el.ep2, el.b), as_m(as_m(sb, sb), sb), z)
        den = as_fma(-as_m(el.e2, el.a), as_m(as_m(cb, cb), cb), p)
        # the next parametric latitude: tan(beta) = (1 - f) tan(lat)
        sb_n = as_m(el.one_minus_f, num)
        cb_n = den
    lat = as_atan2(num, den)
    var rl = as_hypot2(num, den)
    var sl = as_q(num, rl)
    var cl = as_q(den, rl)
    var w = as_sqrt(as_fma(-el.e2, as_m(sl, sl), Float32(1.0)))
    h = as_fma(-el.a, w, as_fma(z, sl, as_m(p, cl)))


@always_inline
def ecef_delta_to_enu(dx: Float32, dy: Float32, dz: Float32, lat0: Float32, lon0: Float32, mut e: Float32,
                      mut n: Float32, mut u: Float32):
    var sp = as_sin(lat0)
    var cp = as_cos(lat0)
    var sl = as_sin(lon0)
    var cl = as_cos(lon0)
    e = as_fma(cl, dy, -as_m(sl, dx))
    var t = as_fma(sl, dy, as_m(cl, dx))  # the delta's component along the origin's meridian plane
    n = as_fma(cp, dz, -as_m(sp, t))
    u = as_fma(sp, dz, as_m(cp, t))


@always_inline
def enu_to_ecef_delta(e: Float32, n: Float32, u: Float32, lat0: Float32, lon0: Float32, mut dx: Float32,
                      mut dy: Float32, mut dz: Float32):
    var sp = as_sin(lat0)
    var cp = as_cos(lat0)
    var sl = as_sin(lon0)
    var cl = as_cos(lon0)
    var t = as_fma(cp, u, -as_m(sp, n))
    dx = as_fma(cl, t, -as_m(sl, e))
    dy = as_fma(sl, t, as_m(cl, e))
    dz = as_fma(sp, u, as_m(cp, n))


@always_inline
def _deg_wrap180(x: Float32) -> Float32:
    """x degrees reduced to [-180, 180). One turn is removed exactly (Sterbenz) for x in [-540, 540), the reach of a
    sum or difference of two words in [-180, 360); a word beyond (an unnormalised input) is reduced by
    x - 360 floor((x + 180) / 360), as `as_wrap_pi` reduces any radian word (audit-o3, 2026-12-05: the single turn
    alone left such a word outside, where the radian route of the old Vincenty forms reduced it)."""
    if x >= Float32(180.0):
        var y = as_s(x, Float32(360.0))
        if y < Float32(180.0):
            return y
    elif x < Float32(-180.0):
        var y = as_a(x, Float32(360.0))
        if y >= Float32(-180.0):
            return y
    else:
        return x
    var r = as_fma(Float32(-360.0), as_floor(as_q(as_a(x, Float32(180.0)), Float32(360.0))), x)
    if r >= Float32(180.0):
        r = as_s(r, Float32(360.0))
    elif r < Float32(-180.0):
        r = as_a(r, Float32(360.0))
    return r


@always_inline
def _lon_wrap(x: Float32, deg: Bool) -> Float32:
    """An output longitude in the call's unit reduced to [-180, 180) degrees or [-pi, pi) radians: the one wrap of
    every longitude this module answers (`vincenty_direct_item`; `from_local` through `_lon_wrap_atan2`); a word
    already inside is returned as it is (compares only)."""
    return _deg_wrap180(x) if deg else as_wrap_pi(x)


@always_inline
def _lon_wrap_atan2(x: Float32, deg: Bool) -> Float32:
    """`_lon_wrap` into (-180, 180] degrees or (-pi, pi] radians, atan2's range, which pymap3d's enu2geodetic
    answers in (lane audit-num, second pass, 2026-12-05: `_lon_wrap` sent an exact 180 to -180). The negation is
    exact, so a word inside is returned as it is."""
    return -_lon_wrap(-x, deg)


@always_inline
def _ang_diff(v: Float32, v0: Float32, deg: Bool, wrap: Bool) -> Float32:
    """v - v0 in radians, the difference taken on the input words BEFORE the unit change (exact for nearby angles,
    Sterbenz), so a nearby point's offset keeps its relative precision instead of the 6e-8 rad (0.4 m) rounding of
    each converted angle. A longitude difference (wrap) outside [-180, 180) degrees ([-pi, pi) radians) is wrapped;
    one inside is left alone (the radian wrap rounds through pi, about 1 m on the ground). Degree wraps by 360 are
    exact (Sterbenz)."""
    var d = as_s(v, v0)
    if deg:
        if wrap:
            d = _deg_wrap180(d)
        return as_m(d, AS_DEG)
    if wrap and (d >= AS_PI or d < -AS_PI):
        d = as_wrap_pi(d)
    return d


@always_inline
def geodetic_to_enu(el: Ellipse, lat: Float32, h: Float32, lat0: Float32, h0: Float32, dlat: Float32, dlon: Float32,
                    mut e: Float32, mut n: Float32, mut u: Float32):
    """ENU of a geodetic point about a geodetic origin (pymap3d geodetic2enu) WITHOUT forming either point's ECEF:
    float32 ECEF near 6.4e6 m is spaced 0.5 m, so the difference of two ECEF words loses up to a metre (lane
    astro-precision, 2026-12-03). lat, lat0 in radians; dlat = lat - lat0, dlon = lon - lon0 from `_ang_diff`.
    In the origin's meridian frame, P = (N + h) cos(lat) and Z = (N (1 - e^2) + h) sin(lat):
        sin(lat) - sin(lat0) = 2 cos(mid) sin(dlat / 2), cos(lat) - cos(lat0) = -2 sin(mid) sin(dlat / 2),
            mid = lat0 + dlat / 2
        N - N0 = a e^2 (sin(lat) - sin(lat0)) (sin(lat) + sin(lat0)) / ((w0 + w) w w0), w = sqrt(1 - e^2 sin^2)
        P - P0 = (N - N0 + h - h0) cos(lat) + (N0 + h0) (cos(lat) - cos(lat0))
        Z - Z0 = ((N - N0) (1 - e^2) + h - h0) sin(lat) + (N0 (1 - e^2) + h0) (sin(lat) - sin(lat0))
        east = P sin(dlon); along the origin's meridian t = P cos(dlon) - P0 = (P - P0) - 2 P sin^2(dlon / 2)
        north = cos(lat0) (Z - Z0) - sin(lat0) t, up = sin(lat0) (Z - Z0) + cos(lat0) t (ecef_delta_to_enu)
    Every term is a product of small, relatively accurate words: the error is ~1e-7 of the offset (mm at 10 km)."""
    var s = as_sin(lat)
    var c = as_cos(lat)
    var s0 = as_sin(lat0)
    var c0 = as_cos(lat0)
    var hb = as_m(Float32(0.5), dlat)
    var hs = as_sin(hb)
    var mid = as_a(lat0, hb)
    var ds = as_m(Float32(2.0), as_m(as_cos(mid), hs))  # sin(lat) - sin(lat0)
    var dc = as_m(Float32(-2.0), as_m(as_sin(mid), hs))  # cos(lat) - cos(lat0)
    var w = as_sqrt(as_fma(-el.e2, as_m(s, s), Float32(1.0)))
    var w0 = as_sqrt(as_fma(-el.e2, as_m(s0, s0), Float32(1.0)))
    var n0 = as_q(el.a, w0)
    var dn = as_q(as_m(as_m(el.a, el.e2), as_m(ds, as_a(s, s0))), as_m(as_a(w0, w), as_m(w, w0)))
    var dh = as_s(h, h0)
    var dp = as_fma(as_a(dn, dh), c, as_m(as_a(n0, h0), dc))  # P - P0
    var dz = as_fma(as_fma(dn, el.one_minus_e2, dh), s, as_m(as_fma(n0, el.one_minus_e2, h0), ds))  # Z - Z0
    var p = as_m(as_a(as_a(n0, dn), h), c)  # P = (N + h) cos(lat)
    var hl = as_sin(as_m(Float32(0.5), dlon))
    e = as_m(p, as_sin(dlon))
    var t = as_fma(as_m(Float32(-2.0), p), as_m(hl, hl), dp)
    n = as_fma(c0, dz, -as_m(s0, t))
    u = as_fma(s0, dz, as_m(c0, t))


@always_inline
def to_local(el: Ellipse, p0: Float32, p1: Float32, p2: Float32, la0: Float32, lo0: Float32, h0: Float32, geodetic_in: Bool,
             deg: Bool, mut e: Float32, mut n: Float32, mut u: Float32):
    """ENU of one point (ECEF words, or geodetic words in the call's angle unit) about a geodetic origin (words in
    the call's angle unit): pymap3d ecef2enu / geodetic2enu.
    - Geodetic in: `geodetic_to_enu` from the angle and height differences (mm for a point near the origin).
    - ECEF in: the input itself is float32 ECEF (spaced 0.5 m near 6.4e6 m), so the point is only known to that
      spacing; the origin's float32 ECEF (rounded the same way, plus its sin / cos: within ~1.3 m per axis) is
      subtracted. Nothing finer is carried by the input words' neighbourhood in float32."""
    var lat0 = _ang_in(la0, deg)
    if geodetic_in:
        geodetic_to_enu(el, _ang_in(p0, deg), p2, lat0, h0, _ang_diff(p0, la0, deg, False),
                        _ang_diff(p1, lo0, deg, True), e, n, u)
        return
    var lon0 = _ang_in(lo0, deg)
    var x0 = Float32(0)
    var y0 = Float32(0)
    var z0 = Float32(0)
    geodetic_to_ecef(el, lat0, lon0, h0, x0, y0, z0)
    ecef_delta_to_enu(as_s(p0, x0), as_s(p1, y0), as_s(p2, z0), lat0, lon0, e, n, u)


@always_inline
def from_local(el: Ellipse, e: Float32, n: Float32, u: Float32, la0: Float32, lo0: Float32, h0: Float32, geodetic_out: Bool,
               deg: Bool, mut o0: Float32, mut o1: Float32, mut o2: Float32):
    """ENU about a geodetic origin (words in the call's angle unit) to ECEF or geodetic words: pymap3d enu2ecef /
    enu2geodetic.
    - ECEF out: origin ECEF + the rotated offset (the output is float32 ECEF, spaced 0.5 m).
    - Geodetic out: that ECEF to geodetic (Bowring), the words in the output unit, then ONE correction (lane
      astro-precision, 2026-12-03): the residual between the asked ENU and the accurate ENU of those words
      (`to_local`, geodetic in) is turned into the point's own local frame and divided by the meridian and parallel
      radii, so the height keeps mm and the angles land within half a float32 spacing of the point (the ECEF route
      alone was off by up to a metre). The longitude step is skipped where the parallel's radius (N + h) cos(lat)
      is below 1 m (within a metre of the axis, where longitude carries no position)."""
    var lat0 = _ang_in(la0, deg)
    var lon0 = _ang_in(lo0, deg)
    var x0 = Float32(0)
    var y0 = Float32(0)
    var z0 = Float32(0)
    geodetic_to_ecef(el, lat0, lon0, h0, x0, y0, z0)
    var dx = Float32(0)
    var dy = Float32(0)
    var dz = Float32(0)
    enu_to_ecef_delta(e, n, u, lat0, lon0, dx, dy, dz)
    var x = as_a(x0, dx)
    var y = as_a(y0, dy)
    var z = as_a(z0, dz)
    if not geodetic_out:
        o0 = x
        o1 = y
        o2 = z
        return
    var lat = Float32(0)
    var lon = Float32(0)
    var h = Float32(0)
    ecef_to_geodetic(el, x, y, z, lat, lon, h)
    var la1 = _ang_out(lat, deg)
    var lo1 = _ang_out(lon, deg)
    var e1 = Float32(0)
    var n1 = Float32(0)
    var u1 = Float32(0)
    to_local(el, la1, lo1, h, la0, lo0, h0, True, deg, e1, n1, u1)
    # the residual, origin frame -> ECEF delta -> the point's frame
    enu_to_ecef_delta(as_s(e, e1), as_s(n, n1), as_s(u, u1), lat0, lon0, dx, dy, dz)
    var lat1 = _ang_in(la1, deg)
    var pe = Float32(0)
    var pn = Float32(0)
    var pu = Float32(0)
    ecef_delta_to_enu(dx, dy, dz, lat1, _ang_in(lo1, deg), pe, pn, pu)
    var s1 = as_sin(lat1)
    var c1 = as_cos(lat1)
    var w = as_sqrt(as_fma(-el.e2, as_m(s1, s1), Float32(1.0)))
    var nn = as_q(el.a, w)
    var mm = as_q(as_m(nn, el.one_minus_e2), as_m(w, w))  # meridian radius a (1 - e^2) / w^3
    o0 = as_a(la1, _ang_out(as_q(pn, as_a(mm, h)), deg))
    var rp = as_m(as_a(nn, h), c1)
    o1 = lo1
    if as_abs(rp) >= Float32(1.0):
        # the correction is added after ecef_to_geodetic's atan2, so near the antimeridian the sum can land one
        # float32 spacing past 180 degrees (pi): the final word is reduced (lane audit-num, 2026-12-05)
        o1 = as_a(lo1, _ang_out(as_q(pe, rp), deg))
    o1 = _lon_wrap_atan2(o1, deg)
    o2 = as_a(h, pu)


@always_inline
def earth_rotation_angle(jd_day: Float32, jd_frac: Float32) -> Float32:
    """ERA in [0, 2 pi) from the UT1 Julian day (an integer or half-integer word) and the fraction of a day."""
    var d = as_s(jd_day, JD2000)  # exact: two nearby whole or half-whole float32 words
    var u = as_fma(ERA_RATE, d, ERA0)
    # 1.00273781191135448 d = d + ERA_RATE d: the d whole turns drop out, but a half-whole d (jd_day at midnight,
    # 2460000.5, the documented form) leaves half a turn, which the angle omitted before lane oracle-framework
    # (2026-12-04; checks/oracle_fixtures/astro/earth_rotation_angle.oracle found it: pi off at every midnight day).
    # d - floor(d) is 0 or 0.5 exactly (Sterbenz), and the sum is exact below 2^23.
    u = as_a(u, as_s(d, as_floor(d)))
    u = as_s(u, as_floor(u))
    var v = as_fma(ERA_RATE, jd_frac, jd_frac)
    var w = as_a(u, v)
    w = as_s(w, as_floor(w))
    return as_m(AS_TWO_PI, w)


@always_inline
def _reduced(lat: Float32, mut su: Float32, mut cu: Float32, mut r: Float32):
    """sin and cos of the reduced latitude, tan(U) = (1 - f) tan(lat), from a normalised pair; r = hypot((1 - f)
    sin(lat), cos(lat)), the pair's norm (cos(U) = cos(lat) / r)."""
    var s = as_m(WGS84_ONE_MINUS_F, as_sin(lat))
    var c = as_cos(lat)
    r = as_hypot2(s, c)
    su = as_q(s, r)
    cu = as_q(c, r)


@always_inline
def _vin_ab(cos2a: Float32, mut big_a: Float32, mut big_b: Float32):
    var u2 = as_m(cos2a, WGS84_UFAC)
    # A = 1 + u2 / 16384 (4096 + u2 (-768 + u2 (320 - 175 u2)))
    var pa = as_fma(Float32(-175.0), u2, Float32(320.0))
    pa = as_fma(pa, u2, Float32(-768.0))
    pa = as_fma(pa, u2, Float32(4096.0))
    big_a = as_fma(as_q(u2, Float32(16384.0)), pa, Float32(1.0))
    # B = u2 / 1024 (256 + u2 (-128 + u2 (74 - 47 u2)))
    var pb = as_fma(Float32(-47.0), u2, Float32(74.0))
    pb = as_fma(pb, u2, Float32(-128.0))
    pb = as_fma(pb, u2, Float32(256.0))
    big_b = as_m(as_q(u2, Float32(1024.0)), pb)


@always_inline
def _vin_dsigma(big_b: Float32, ss: Float32, cs: Float32, c2m: Float32) -> Float32:
    """B sin(s) (c2m + B/4 (cos(s) (-1 + 2 c2m^2) - B/6 c2m (-3 + 4 sin^2 s) (-3 + 4 c2m^2)))."""
    var c2m2 = as_m(c2m, c2m)
    var t1 = as_m(cs, as_fma(Float32(2.0), c2m2, Float32(-1.0)))
    var t2 = as_m(as_m(as_q(big_b, Float32(6.0)), c2m),
                  as_m(as_fma(Float32(4.0), as_m(ss, ss), Float32(-3.0)), as_fma(Float32(4.0), c2m2, Float32(-3.0))))
    return as_m(as_m(big_b, ss), as_fma(as_q(big_b, Float32(4.0)), as_s(t1, t2), c2m))


@always_inline
def _vin_c(cos2a: Float32) -> Float32:
    """C = f / 16 cos^2(alpha) (4 + f (4 - 3 cos^2(alpha)))."""
    var inner = as_fma(WGS84_F, as_fma(Float32(-3.0), cos2a, Float32(4.0)), Float32(4.0))
    return as_m(as_m(as_q(WGS84_F, Float32(16.0)), cos2a), inner)


@always_inline
def vincenty_inverse(lat1: Float32, lat2: Float32, dlat: Float32, big_l: Float32, tol: Float32, max_iter: Int,
                     mut s: Float32, mut az1: Float32, mut az2: Float32):
    """lat1, lat2 in radians; dlat = lat2 - lat1 and big_l = lon2 - lon1 in [-pi, pi) taken on the input words before
    the unit change (`_ang_diff`, exact for nearby points). Lane oracle-3 (2026-12-05): a short line's distance came
    from cu1 su2 - su1 cu2 cos(lambda), a difference of two products near 0.45 of rounded sines and cosines, and from
    a longitude difference rounded through pi: 1.1 m off in 5.6 km. Now sin(U2 - U1) = (1 - f) sin(dlat) / (r1 r2)
    and cos(U2 - U1) are formed once, and the loop's terms are those plus 1 - cos(lambda) = 2 sin^2(lambda / 2):
        cu1 su2 - su1 cu2 cos(lambda) = sin(U2 - U1) + su1 cu2 (1 - cos(lambda))
        su1 su2 + cu1 cu2 cos(lambda) = cos(U2 - U1) - cu1 cu2 (1 - cos(lambda))
        cu1 su2 cos(lambda) - su1 cu2 = sin(U2 - U1) - cu1 su2 (1 - cos(lambda))   (the end azimuth)"""
    var su1 = Float32(0)
    var cu1 = Float32(0)
    var su2 = Float32(0)
    var cu2 = Float32(0)
    var r1 = Float32(0)
    var r2 = Float32(0)
    _reduced(lat1, su1, cu1, r1)
    _reduced(lat2, su2, cu2, r2)
    if dlat == Float32(0) and big_l == Float32(0):
        # coincident points: distance 0, azimuths 0 (the loop's sin(sigma) is not 0 there: as_diff2 forms
        # cu1 su2 - su1 cu2 as an fma of a product onto its own rounded negation, i.e. that product's rounding error)
        s = Float32(0)
        az1 = Float32(0)
        az2 = Float32(0)
        return
    var sdu = as_q(as_m(WGS84_ONE_MINUS_F, as_sin(dlat)), as_m(r1, r2))  # sin(U2 - U1)
    var cdu = as_fma(cu1, cu2, as_m(su1, su2))  # cos(U2 - U1)
    var c12 = as_m(cu1, cu2)
    var s1c2 = as_m(su1, cu2)
    var lam = big_l
    var ss = Float32(0)
    var cs = Float32(0)
    var sigma = Float32(0)
    var cos2a = Float32(0)
    var c2m = Float32(0)
    var sl = Float32(0)
    var vers = Float32(0)
    var met = False
    for _ in range(max_iter):  # data-loop: Vincenty's fixed-point iteration of one pair (at most max_iter)
        sl = as_sin(lam)
        var hl = as_sin(as_m(Float32(0.5), lam))
        vers = as_m(Float32(2.0), as_m(hl, hl))  # 1 - cos(lambda)
        var p1 = as_m(cu2, sl)
        var p2 = as_fma(s1c2, vers, sdu)
        ss = as_hypot2(p1, p2)
        if ss == Float32(0):
            s = Float32(0)
            az1 = Float32(0)
            az2 = Float32(0)
            return
        cs = as_fma(-c12, vers, cdu)
        sigma = as_atan2(ss, cs)
        var sa = as_q(as_m(c12, sl), ss)
        cos2a = as_fma(-sa, sa, Float32(1.0))
        if cos2a != Float32(0):
            c2m = as_s(cs, as_q(as_m(Float32(2.0), as_m(su1, su2)), cos2a))
        else:
            c2m = Float32(0)
        var cc = _vin_c(cos2a)
        var inner = as_fma(as_m(cc, cs), as_fma(Float32(2.0), as_m(c2m, c2m), Float32(-1.0)), c2m)
        inner = as_fma(as_m(cc, ss), inner, sigma)
        var prev = lam
        lam = as_fma(as_m(as_m(as_s(Float32(1.0), cc), WGS84_F), sa), inner, big_l)
        if as_abs(as_s(lam, prev)) <= tol:
            met = True
            break
    if not met:
        s = as_nan()
        az1 = as_nan()
        az2 = as_nan()
        return
    sl = as_sin(lam)
    var hl = as_sin(as_m(Float32(0.5), lam))
    vers = as_m(Float32(2.0), as_m(hl, hl))
    var p2 = as_fma(s1c2, vers, sdu)
    ss = as_hypot2(as_m(cu2, sl), p2)
    cs = as_fma(-c12, vers, cdu)
    sigma = as_atan2(ss, cs)
    var big_a = Float32(0)
    var big_b = Float32(0)
    _vin_ab(cos2a, big_a, big_b)
    s = as_m(as_m(WGS84_B, big_a), as_s(sigma, _vin_dsigma(big_b, ss, cs, c2m)))
    az1 = as_atan2(as_m(cu2, sl), p2)
    az2 = as_atan2(as_m(cu1, sl), as_fma(-as_m(cu1, su2), vers, sdu))


@always_inline
def vincenty_direct(lat1: Float32, az1: Float32, dist: Float32, tol: Float32, max_iter: Int,
                    mut lat2: Float32, mut big_l: Float32, mut az2: Float32):
    """lat1, az1 in radians; big_l the end point's longitude difference from the start (radians). The caller adds it
    to the start's longitude word in the call's unit (`vincenty_direct_item`): lane oracle-3 (2026-12-05), the sum
    was taken in radians and wrapped through pi, one or two float32 spacings of pi (2.4e-7 rad) off."""
    var su1 = Float32(0)
    var cu1 = Float32(0)
    var r1 = Float32(0)
    _reduced(lat1, su1, cu1, r1)
    var sa1 = as_sin(az1)
    var ca1 = as_cos(az1)
    var sigma1 = as_atan2(su1, as_m(cu1, ca1))  # tan(sigma1) = tan(U1) / cos(alpha1)
    var sa = as_m(cu1, sa1)
    var cos2a = as_fma(-sa, sa, Float32(1.0))
    var big_a = Float32(0)
    var big_b = Float32(0)
    _vin_ab(cos2a, big_a, big_b)
    var s0 = as_q(dist, as_m(WGS84_B, big_a))
    var sigma = s0
    var ss = Float32(0)
    var cs = Float32(0)
    var c2m = Float32(0)
    var met = False
    for _ in range(max_iter):  # data-loop: Vincenty's sigma iteration of one point (at most max_iter)
        c2m = as_cos(as_fma(Float32(2.0), sigma1, sigma))
        ss = as_sin(sigma)
        cs = as_cos(sigma)
        var prev = sigma
        sigma = as_a(s0, _vin_dsigma(big_b, ss, cs, c2m))
        if as_abs(as_s(sigma, prev)) <= tol:
            met = True
            break
    if not met:
        lat2 = as_nan()
        big_l = as_nan()
        az2 = as_nan()
        return
    c2m = as_cos(as_fma(Float32(2.0), sigma1, sigma))
    ss = as_sin(sigma)
    cs = as_cos(sigma)
    var tmp = as_diff2(su1, ss, as_m(cu1, cs), ca1)
    lat2 = as_atan2(as_fma(as_m(cu1, ss), ca1, as_m(su1, cs)),
                    as_m(WGS84_ONE_MINUS_F, as_hypot2(sa, tmp)))
    var lam = as_atan2(as_m(ss, sa1), as_diff2(cu1, cs, as_m(su1, ss), ca1))
    var cc = _vin_c(cos2a)
    var inner = as_fma(as_m(cc, cs), as_fma(Float32(2.0), as_m(c2m, c2m), Float32(-1.0)), c2m)
    inner = as_fma(as_m(cc, ss), inner, sigma)
    big_l = as_fma(-as_m(as_m(as_s(Float32(1.0), cc), WGS84_F), sa), inner, lam)
    az2 = as_atan2(sa, -tmp)


# ---------------------------------------------------------------------------------------------------- items


@always_inline
def geodetic_to_ecef_item[ELL: Bool](la: FPtr, lo: FPtr, al: FPtr, ox: FPtr, oy: FPtr, oz: FPtr, iw: IPtr, fw: FPtr, i: Int):
    var deg = iw[unsafe_offset=OW_DEG] != 0
    var x = Float32(0)
    var y = Float32(0)
    var z = Float32(0)
    geodetic_to_ecef(_ellipse[ELL](fw), _ang_in(la[unsafe_offset=i * _st(iw, 0)], deg), _ang_in(lo[unsafe_offset=i * _st(iw, 1)], deg), al[unsafe_offset=i * _st(iw, 2)], x, y, z)
    ox[unsafe_offset=i] = x
    oy[unsafe_offset=i] = y
    oz[unsafe_offset=i] = z


@always_inline
def ecef_to_geodetic_item[ELL: Bool](xx: FPtr, yy: FPtr, zz: FPtr, la: FPtr, lo: FPtr, al: FPtr, iw: IPtr, fw: FPtr, i: Int):
    var deg = iw[unsafe_offset=OW_DEG] != 0
    var lat = Float32(0)
    var lon = Float32(0)
    var h = Float32(0)
    ecef_to_geodetic(_ellipse[ELL](fw), xx[unsafe_offset=i * _st(iw, 0)], yy[unsafe_offset=i * _st(iw, 1)], zz[unsafe_offset=i * _st(iw, 2)], lat, lon, h)
    la[unsafe_offset=i] = _ang_out(lat, deg)
    lo[unsafe_offset=i] = _ang_out(lon, deg)
    al[unsafe_offset=i] = h


@always_inline
def to_local_item[ELL: Bool](p0: FPtr, p1: FPtr, p2: FPtr, la0: FPtr, lo0: FPtr, h0: FPtr, o0: FPtr, o1: FPtr, o2: FPtr,
                             iw: IPtr, fw: FPtr, i: Int):
    """ECEF (or geodetic) points to ENU (or NED) about a geodetic origin: pymap3d ecef2enu / geodetic2enu /
    ecef2ned / geodetic2ned (`to_local`)."""
    var e = Float32(0)
    var n = Float32(0)
    var u = Float32(0)
    to_local(_ellipse[ELL](fw), p0[unsafe_offset=i * _st(iw, 0)], p1[unsafe_offset=i * _st(iw, 1)], p2[unsafe_offset=i * _st(iw, 2)], la0[unsafe_offset=i * _st(iw, 3)], lo0[unsafe_offset=i * _st(iw, 4)],
             h0[unsafe_offset=i * _st(iw, 5)], iw[unsafe_offset=OW_IN_KIND] != 0, iw[unsafe_offset=OW_DEG] != 0, e, n, u)
    if iw[unsafe_offset=OW_OUT_KIND] != 0:  # NED: (n, e, -u)
        o0[unsafe_offset=i] = n
        o1[unsafe_offset=i] = e
        o2[unsafe_offset=i] = -u
    else:
        o0[unsafe_offset=i] = e
        o1[unsafe_offset=i] = n
        o2[unsafe_offset=i] = u


@always_inline
def from_local_item[ELL: Bool](p0: FPtr, p1: FPtr, p2: FPtr, la0: FPtr, lo0: FPtr, h0: FPtr, o0: FPtr, o1: FPtr, o2: FPtr,
                               iw: IPtr, fw: FPtr, i: Int):
    """ENU (or NED) about a geodetic origin to ECEF (or geodetic): pymap3d enu2ecef / enu2geodetic / ned2ecef /
    ned2geodetic (`from_local`)."""
    var a = p0[unsafe_offset=i * _st(iw, 0)]
    var b = p1[unsafe_offset=i * _st(iw, 1)]
    var c = p2[unsafe_offset=i * _st(iw, 2)]
    var e = a
    var n = b
    var u = c
    if iw[unsafe_offset=OW_IN_KIND] != 0:  # NED in: (n, e, d)
        e = b
        n = a
        u = -c
    var r0 = Float32(0)
    var r1 = Float32(0)
    var r2 = Float32(0)
    from_local(_ellipse[ELL](fw), e, n, u, la0[unsafe_offset=i * _st(iw, 3)], lo0[unsafe_offset=i * _st(iw, 4)], h0[unsafe_offset=i * _st(iw, 5)], iw[unsafe_offset=OW_OUT_KIND] != 0,
               iw[unsafe_offset=OW_DEG] != 0, r0, r1, r2)
    o0[unsafe_offset=i] = r0
    o1[unsafe_offset=i] = r1
    o2[unsafe_offset=i] = r2


@always_inline
def eci_rotate_item(xx: FPtr, yy: FPtr, zz: FPtr, th: FPtr, ox: FPtr, oy: FPtr, oz: FPtr, iw: IPtr, i: Int):
    """r_ECEF = R3(era) r_ECI (OW_OUT_KIND 1), or its transpose."""
    var x = xx[unsafe_offset=i * _st(iw, 0)]
    var y = yy[unsafe_offset=i * _st(iw, 1)]
    var theta = as_wrap_pi(th[unsafe_offset=i * _st(iw, 3)])
    var s = as_sin(theta)
    var c = as_cos(theta)
    if iw[unsafe_offset=OW_OUT_KIND] != 0:
        ox[unsafe_offset=i] = as_fma(s, y, as_m(c, x))
        oy[unsafe_offset=i] = as_fma(c, y, -as_m(s, x))
    else:
        ox[unsafe_offset=i] = as_fma(-s, y, as_m(c, x))
        oy[unsafe_offset=i] = as_fma(c, y, as_m(s, x))
    oz[unsafe_offset=i] = zz[unsafe_offset=i * _st(iw, 2)]


@always_inline
def earth_rotation_item(dd: FPtr, ff: FPtr, oo: FPtr, iw: IPtr, i: Int):
    oo[unsafe_offset=i] = earth_rotation_angle(dd[unsafe_offset=i * _st(iw, 0)], ff[unsafe_offset=i * _st(iw, 1)])


@always_inline
def haversine_item(a1: FPtr, o1: FPtr, a2: FPtr, o2: FPtr, dd: FPtr, iw: IPtr, fw: FPtr, i: Int):
    var deg = iw[unsafe_offset=OW_DEG] != 0
    dd[unsafe_offset=i] = haversine(_ang_in(a1[unsafe_offset=i * _st(iw, 0)], deg), _ang_in(o1[unsafe_offset=i * _st(iw, 1)], deg),
                      _ang_in(a2[unsafe_offset=i * _st(iw, 2)], deg), _ang_in(o2[unsafe_offset=i * _st(iw, 3)], deg), fw[unsafe_offset=F_PARAM])


@always_inline
def vincenty_inverse_item(a1: FPtr, o1: FPtr, a2: FPtr, o2: FPtr, ds: FPtr, z1: FPtr, z2: FPtr, iw: IPtr,
                          fw: FPtr, i: Int):
    var deg = iw[unsafe_offset=OW_DEG] != 0
    var s = Float32(0)
    var az1 = Float32(0)
    var az2 = Float32(0)
    var la1 = a1[unsafe_offset=i * _st(iw, 0)]
    var la2 = a2[unsafe_offset=i * _st(iw, 2)]
    # the latitude and longitude differences on the input words, before the unit change (`_ang_diff`)
    vincenty_inverse(_ang_in(la1, deg), _ang_in(la2, deg), _ang_diff(la2, la1, deg, False),
                     _ang_diff(o2[unsafe_offset=i * _st(iw, 3)], o1[unsafe_offset=i * _st(iw, 1)], deg, True), fw[unsafe_offset=F_PARAM], Int(iw[unsafe_offset=OW_MAXIT]),
                     s, az1, az2)
    ds[unsafe_offset=i] = s
    z1[unsafe_offset=i] = _ang_out(az1, deg)
    z2[unsafe_offset=i] = _ang_out(az2, deg)


@always_inline
def vincenty_direct_item(a1: FPtr, o1: FPtr, z1: FPtr, ds: FPtr, a2: FPtr, o2: FPtr, z2: FPtr, iw: IPtr,
                         fw: FPtr, i: Int):
    var deg = iw[unsafe_offset=OW_DEG] != 0
    var lat2 = Float32(0)
    var big_l = Float32(0)
    var az2 = Float32(0)
    vincenty_direct(_ang_in(a1[unsafe_offset=i * _st(iw, 0)], deg), _ang_in(z1[unsafe_offset=i * _st(iw, 2)], deg), ds[unsafe_offset=i * _st(iw, 3)],
                    fw[unsafe_offset=F_PARAM], Int(iw[unsafe_offset=OW_MAXIT]), lat2, big_l, az2)
    a2[unsafe_offset=i] = _ang_out(lat2, deg)
    # the end longitude: the start's word plus the difference in the call's unit, wrapped to [-180, 180) degrees
    # (exact, Sterbenz) or [-pi, pi) radians only when outside
    var lon2 = as_a(o1[unsafe_offset=i * _st(iw, 1)], _ang_out(big_l, deg))
    o2[unsafe_offset=i] = _lon_wrap(lon2, deg)
    z2[unsafe_offset=i] = _ang_out(az2, deg)
