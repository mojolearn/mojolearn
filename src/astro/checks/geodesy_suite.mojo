# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family's frame and geodesy checks (lane nf-orbit, 2026-12-01), on the bodies both columns run
(astro/geodesy.mojo and the math of astro/math.mojo):

    atan2, asin: every quadrant and both axes against float64 std.math; asin over [-1, 1]
    geodetic -> ECEF: the equator at the prime meridian is (a, 0, 0), the pole (0, 0, b), and a point equals the
        float64 closed form; ECEF -> geodetic returns it (Bowring) on the ground, at 10 km and at 400 km
    local frames: a point straight above the origin is (0, 0, h); a nearby geodetic point's ENU (degree and radian
        words) is the float64 one within 2 mm; ENU -> geodetic -> ENU returns within half a float32 angle spacing;
        an ECEF point within three float32 ECEF spacings; ENU -> ECEF -> ENU is the identity map
    haversine: one degree of the equator is R pi / 180
    Vincenty (1975)'s own test line (Flinders Peak to Buninyong, Geoscience Australia's worked example):
        54972.271 m, forward azimuth 306 52 05.37, reverse azimuth 127 10 25.07; the direct problem returns the end
        point; coincident points give 0
    the Earth rotation angle at J2000.0 is 2 pi 0.7790572732640, and lies in [0, 2 pi) at any date

    pixi run check-native-cpu astro_check
"""
from std.math import sin, cos, sqrt, atan2, asin
from checks.native_tests.testsuite_cases import require
from astro.checks.support import close
from astro.math import as_atan2, as_asin, AS_DEG
from astro.geodesy import (
    geodetic_to_ecef, ecef_to_geodetic, ecef_delta_to_enu, enu_to_ecef_delta, to_local, from_local,
    earth_rotation_angle, haversine, vincenty_inverse, vincenty_direct, WGS84_A, WGS84_B, wgs84,
)

comptime _PI = 3.141592653589793
comptime _A = 6378137.0
comptime _E2 = 6.6943799901413165e-03


def _rad(d: Float64) -> Float32:
    return Float32(d * _PI / 180.0)


def check_math() raises:
    var ys: List[Float32] = [Float32(1.0), Float32(-1.0), Float32(0.3), Float32(-2.5), Float32(0.0), Float32(4.0)]
    var xs: List[Float32] = [Float32(1.0), Float32(-1.0), Float32(-0.2), Float32(0.7), Float32(-3.0), Float32(0.0)]
    for i in range(len(ys)):
        for j in range(len(xs)):
            var got = as_atan2(ys[i], xs[j])
            var want = atan2(Float64(ys[i]), Float64(xs[j]))
            require(close(got, want, 5e-7), "atan2(" + String(ys[i]) + ", " + String(xs[j]) + ") = " + String(got)
                    + ", want " + String(want))
    for k in range(-20, 21):
        var x = Float32(Float64(k) / 20.0)
        require(close(as_asin(x), asin(Float64(x)), 5e-7), "asin(" + String(x) + ")")


def check_geodetic() raises:
    var x = Float32(0)
    var y = Float32(0)
    var z = Float32(0)
    geodetic_to_ecef(wgs84(), Float32(0), Float32(0), Float32(0), x, y, z)
    require(close(x, _A, 0.5) and close(y, 0.0, 1e-3) and close(z, 0.0, 1e-3), "the equator at lon 0 is (a, 0, 0)")
    geodetic_to_ecef(wgs84(), _rad(90.0), Float32(0), Float32(0), x, y, z)
    require(close(z, Float64(WGS84_B), 1.0) and close(x, 0.0, 1.0), "the pole is (0, 0, b)")
    var lats: List[Float64] = [45.123, -33.86, 89.5, 0.25]
    var lons: List[Float64] = [7.5, 151.2, -120.0, -179.9]
    var hs: List[Float64] = [300.0, 10000.0, 400000.0, -50.0]
    for k in range(len(lats)):
        var phi = lats[k] * _PI / 180.0
        var lam = lons[k] * _PI / 180.0
        var n = _A / sqrt(1.0 - _E2 * sin(phi) * sin(phi))
        var wx = (n + hs[k]) * cos(phi) * cos(lam)
        var wy = (n + hs[k]) * cos(phi) * sin(lam)
        var wz = (n * (1.0 - _E2) + hs[k]) * sin(phi)
        geodetic_to_ecef(wgs84(), _rad(lats[k]), _rad(lons[k]), Float32(hs[k]), x, y, z)
        require(close(x, wx, 2.0) and close(y, wy, 2.0) and close(z, wz, 2.0),
                "geodetic2ecef point " + String(k) + " off the float64 closed form")
        var lat = Float32(0)
        var lon = Float32(0)
        var h = Float32(0)
        ecef_to_geodetic(wgs84(), Float32(wx), Float32(wy), Float32(wz), lat, lon, h)
        require(close(lat, phi, 5e-7) and close(lon, lam, 5e-7) and close(h, hs[k], 2.0),
                "ecef2geodetic point " + String(k) + ": " + String(lat) + ", " + String(lon) + ", " + String(h))


def _enu64(lat: Float64, lon: Float64, h: Float64, lat0: Float64, lon0: Float64, h0: Float64,
           mut e: Float64, mut n: Float64, mut u: Float64):
    """The float64 reference: ECEF of both points (radians), subtracted, rotated into the origin's frame."""
    var p = _ecef64(lat, lon, h)
    var q = _ecef64(lat0, lon0, h0)
    _rot64(p[0] - q[0], p[1] - q[1], p[2] - q[2], lat0, lon0, e, n, u)


def _ecef64(lat: Float64, lon: Float64, h: Float64) -> List[Float64]:
    var nn = _A / sqrt(1.0 - _E2 * sin(lat) * sin(lat))
    var out: List[Float64] = [(nn + h) * cos(lat) * cos(lon), (nn + h) * cos(lat) * sin(lon),
                              (nn * (1.0 - _E2) + h) * sin(lat)]
    return out^


def _rot64(dx: Float64, dy: Float64, dz: Float64, lat0: Float64, lon0: Float64, mut e: Float64, mut n: Float64,
           mut u: Float64):
    var t = cos(lon0) * dx + sin(lon0) * dy
    e = cos(lon0) * dy - sin(lon0) * dx
    n = cos(lat0) * dz - sin(lat0) * t
    u = sin(lat0) * dz + cos(lat0) * t


def check_local() raises:
    """Local frames against float64 references taken from the float32 WORDS the bodies receive (the error of the
    body, not of the input's rounding). Tolerances are what float32 carries (lane astro-precision, 2026-12-03):
    - geodetic in: the offset is formed from angle and height differences, ~1e-7 of the offset: 2 mm.
    - ECEF in: the point is float32 ECEF (spaced 0.5 m near 6.4e6 m) and the origin's float32 ECEF is rounded the
      same way plus its sin / cos (within ~1.3 m per axis over the globe): 1.5 m, three ECEF word spacings.
    - geodetic out: the angles land within half a float32 spacing (0.21 m north at 45 degrees in degrees or
      radians, 0.02 m east at 7 degrees), the height within mm: checked by mapping the words back through the
      geodetic-in path."""
    var lat0 = _rad(45.0)
    var lon0 = _rad(7.0)
    var e = Float32(0)
    var n = Float32(0)
    var u = Float32(0)
    # 100 m straight up, degree words: (0, 0, 100)
    to_local(wgs84(), Float32(45.0), Float32(7.0), Float32(400.0), Float32(45.0), Float32(7.0), Float32(300.0), True, True,
             e, n, u)
    require(close(e, 0.0, 2e-3) and close(n, 0.0, 2e-3) and close(u, 100.0, 2e-3),
            "100 m straight up must be (0, 0, 100), got " + String(e) + ", " + String(n) + ", " + String(u))
    # a point ~100 m north, ~86 m east and 10 m up, in degree words and in radian words
    for k in range(2):
        var deg = k == 0
        var la = Float32(45.0009) if deg else _rad(45.0009)
        var lo = Float32(7.0011) if deg else _rad(7.0011)
        var la0w = Float32(45.0) if deg else lat0
        var lo0w = Float32(7.0) if deg else lon0
        var scale: Float64 = _PI / 180.0 if deg else 1.0
        var we = 0.0
        var wn = 0.0
        var wu = 0.0
        _enu64(Float64(la) * scale, Float64(lo) * scale, 310.0, Float64(la0w) * scale, Float64(lo0w) * scale, 300.0,
               we, wn, wu)
        to_local(wgs84(), la, lo, Float32(310.0), la0w, lo0w, Float32(300.0), True, deg, e, n, u)
        require(close(e, we, 2e-3) and close(n, wn, 2e-3) and close(u, wu, 2e-3),
                "geodetic2enu (deg " + String(deg) + "): " + String(e) + ", " + String(n) + ", " + String(u)
                + " want " + String(we) + ", " + String(wn) + ", " + String(wu))
        # ENU -> geodetic words -> ENU (the geodetic-in path above is the mm-accurate inverse)
        var g0 = Float32(0)
        var g1 = Float32(0)
        var g2 = Float32(0)
        from_local(wgs84(), Float32(30.0), Float32(-40.0), Float32(100.0), la0w, lo0w, Float32(300.0), True, deg, g0, g1, g2)
        to_local(wgs84(), g0, g1, g2, la0w, lo0w, Float32(300.0), True, deg, e, n, u)
        require(close(e, 30.0, 0.03) and close(n, -40.0, 0.25) and close(u, 100.0, 2e-3),
                "enu2geodetic (deg " + String(deg) + ") returned to " + String(e) + ", " + String(n) + ", "
                + String(u))
    # the antimeridian (lane audit-num, 2026-12-05): an origin one float32 spacing below 180 degrees and points 0.05 m
    # to 3 m east of it cross the line; the answered longitude is in (-180, 180] degrees ((-pi, pi] radians: pymap3d's atan2 range) for
    # every one (the correction after the atan2 could land one spacing past 180 before it was reduced)
    for deg_k in range(2):  # small-loop(degrees, radians)
        var in_deg = deg_k == 0
        var lo_edge = Float32(179.99998) if in_deg else Float32(3.1415925)
        var top = Float32(180.0) if in_deg else Float32(3.1415927)
        for step in range(60):  # small-loop(east offsets)
            var g0 = Float32(0)
            var g1 = Float32(0)
            var g2 = Float32(0)
            from_local(wgs84(), Float32(0.05) * Float32(step + 1), Float32(0.0), Float32(0.0), Float32(0.0), lo_edge,
                       Float32(0.0), True, in_deg, g0, g1, g2)
            require(g1 > -top and g1 <= top, "enu2geodetic at the antimeridian (deg " + String(in_deg) + ", east "
                    + String(Float32(0.05) * Float32(step + 1)) + " m): longitude " + String(g1) + " outside the range")
    # ECEF in: the float64 point 100 m up and (30, -40) m along the ground from the origin, rounded to float32 words;
    # the reference is the float64 ENU of those words
    var o = _ecef64(Float64(lat0), Float64(lon0), 300.0)
    var p = _ecef64(Float64(lat0), Float64(lon0), 400.0)
    var px = Float32(p[0] + 30.0 * -sin(Float64(lon0)) - 40.0 * -sin(Float64(lat0)) * cos(Float64(lon0)))
    var py = Float32(p[1] + 30.0 * cos(Float64(lon0)) - 40.0 * -sin(Float64(lat0)) * sin(Float64(lon0)))
    var pz = Float32(p[2] - 40.0 * cos(Float64(lat0)))
    var xe = 0.0
    var xn = 0.0
    var xu = 0.0
    _rot64(Float64(px) - o[0], Float64(py) - o[1], Float64(pz) - o[2], Float64(lat0), Float64(lon0), xe, xn, xu)
    to_local(wgs84(), px, py, pz, lat0, lon0, Float32(300.0), False, False, e, n, u)
    require(close(e, xe, 1.5) and close(n, xn, 1.5) and close(u, xu, 1.5),
            "ecef2enu: " + String(e) + ", " + String(n) + ", " + String(u) + " want " + String(xe) + ", "
            + String(xn) + ", " + String(xu))
    var dx = Float32(0)
    var dy = Float32(0)
    var dz = Float32(0)
    enu_to_ecef_delta(Float32(120.0), Float32(-45.0), Float32(7.5), lat0, lon0, dx, dy, dz)
    ecef_delta_to_enu(dx, dy, dz, lat0, lon0, e, n, u)
    require(close(e, 120.0, 1e-4) and close(n, -45.0, 1e-4) and close(u, 7.5, 1e-4), "ENU -> ECEF -> ENU moved")


def check_geodesics() raises:
    var r = Float32(6371008.8)
    require(close(haversine(Float32(0), Float32(0), Float32(0), _rad(1.0), r), 6371008.8 * _PI / 180.0, 0.05),
            "one degree of the equator")
    var lat1 = _rad(-37.95103341666667)
    var lon1 = _rad(144.42486788888888)
    var lat2 = _rad(-37.65282113888889)
    var lon2 = _rad(143.92649552777777)
    var s = Float32(0)
    var a1 = Float32(0)
    var a2 = Float32(0)
    vincenty_inverse(lat1, lat2, lat2 - lat1, lon2 - lon1, Float32(1e-7), 200, s, a1, a2)
    require(close(s, 54972.271, 1.0), "Vincenty inverse distance " + String(s))
    require(close(a1, (306.8681583333333 - 360.0) * _PI / 180.0, 3e-6), "Vincenty forward azimuth " + String(a1))
    require(close(a2, -52.82636944444444 * _PI / 180.0, 3e-6), "Vincenty azimuth at the end " + String(a2))
    var la = Float32(0)
    var lo = Float32(0)
    var az = Float32(0)
    var dl = Float32(0)
    vincenty_direct(lat1, a1, s, Float32(1e-7), 200, la, dl, az)
    lo = lon1 + dl
    require(close(la, Float64(lat2), 5e-7) and close(lo, Float64(lon2), 5e-7), "Vincenty direct end point")
    vincenty_inverse(lat1, lat1, Float32(0), Float32(0), Float32(1e-7), 200, s, a1, a2)
    require(s == Float32(0) and a1 == Float32(0), "coincident points must give distance 0")


def check_rotation() raises:
    require(close(earth_rotation_angle(Float32(2451545.0), Float32(0)), 4.894961212823756, 2e-6),
            "the Earth rotation angle at J2000.0")
    var era = earth_rotation_angle(Float32(2460000.5), Float32(0.375))
    require(era >= Float32(0) and Float64(era) < 2.0 * _PI, "the Earth rotation angle must lie in [0, 2 pi)")


def run_checks() raises:
    check_math()
    check_geodetic()
    check_local()
    check_geodesics()
    check_rotation()
    print("PASS astro geodesy: atan2, asin, geodetic <-> ECEF, local frames, haversine, Vincenty, rotation angle")
