# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family's frame and geodesy checks (lane nf-orbit, 2026-12-01), on the bodies both columns run
(astro/geodesy.mojo and the math of astro/math.mojo):

    atan2, asin: every quadrant and both axes against float64 std.math; asin over [-1, 1]
    geodetic -> ECEF: the equator at the prime meridian is (a, 0, 0), the pole (0, 0, b), and a point equals the
        float64 closed form; ECEF -> geodetic returns it (Bowring) on the ground, at 10 km and at 400 km
    local frames: the origin maps to (0, 0, 0); a point straight above it is (0, 0, h); ENU -> ECEF -> ENU is the
        identity map
    haversine: one degree of the equator is R pi / 180
    Vincenty (1975)'s own test line (Flinders Peak to Buninyong, Geoscience Australia's worked example):
        54972.271 m, forward azimuth 306 52 05.37, reverse azimuth 127 10 25.07; the direct problem returns the end
        point; coincident points give 0
    the Earth rotation angle at J2000.0 is 2 pi 0.7790572732640, and lies in [0, 2 pi) at any date

    pixi run mojo run -I . astro/checks/astro_checks_main.mojo
"""
from std.math import sin, cos, sqrt, atan2, asin
from checks.native_tests.testsuite_cases import require
from astro.checks.support import close
from astro.math import as_atan2, as_asin, AS_DEG
from astro.geodesy import (
    geodetic_to_ecef, ecef_to_geodetic, ecef_delta_to_enu, enu_to_ecef_delta, earth_rotation_angle, haversine,
    vincenty_inverse, vincenty_direct, WGS84_A, WGS84_B,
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
    geodetic_to_ecef(Float32(0), Float32(0), Float32(0), x, y, z)
    require(close(x, _A, 0.5) and close(y, 0.0, 1e-3) and close(z, 0.0, 1e-3), "the equator at lon 0 is (a, 0, 0)")
    geodetic_to_ecef(_rad(90.0), Float32(0), Float32(0), x, y, z)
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
        geodetic_to_ecef(_rad(lats[k]), _rad(lons[k]), Float32(hs[k]), x, y, z)
        require(close(x, wx, 2.0) and close(y, wy, 2.0) and close(z, wz, 2.0),
                "geodetic2ecef point " + String(k) + " off the float64 closed form")
        var lat = Float32(0)
        var lon = Float32(0)
        var h = Float32(0)
        ecef_to_geodetic(Float32(wx), Float32(wy), Float32(wz), lat, lon, h)
        require(close(lat, phi, 5e-7) and close(lon, lam, 5e-7) and close(h, hs[k], 2.0),
                "ecef2geodetic point " + String(k) + ": " + String(lat) + ", " + String(lon) + ", " + String(h))


def check_local() raises:
    var lat0 = _rad(45.0)
    var lon0 = _rad(7.0)
    var x0 = Float32(0)
    var y0 = Float32(0)
    var z0 = Float32(0)
    geodetic_to_ecef(lat0, lon0, Float32(300), x0, y0, z0)
    var x1 = Float32(0)
    var y1 = Float32(0)
    var z1 = Float32(0)
    geodetic_to_ecef(lat0, lon0, Float32(400), x1, y1, z1)
    var e = Float32(0)
    var n = Float32(0)
    var u = Float32(0)
    ecef_delta_to_enu(x1 - x0, y1 - y0, z1 - z0, lat0, lon0, e, n, u)
    require(close(e, 0.0, 0.05) and close(n, 0.0, 0.05) and close(u, 100.0, 0.05), "100 m straight up must be (0, 0, 100)")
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
    vincenty_inverse(lat1, lon1, lat2, lon2, Float32(1e-7), 200, s, a1, a2)
    require(close(s, 54972.271, 1.0), "Vincenty inverse distance " + String(s))
    require(close(a1, (306.8681583333333 - 360.0) * _PI / 180.0, 3e-6), "Vincenty forward azimuth " + String(a1))
    require(close(a2, -52.82636944444444 * _PI / 180.0, 3e-6), "Vincenty azimuth at the end " + String(a2))
    var la = Float32(0)
    var lo = Float32(0)
    var az = Float32(0)
    vincenty_direct(lat1, lon1, a1, s, Float32(1e-7), 200, la, lo, az)
    require(close(la, Float64(lat2), 5e-7) and close(lo, Float64(lon2), 5e-7), "Vincenty direct end point")
    vincenty_inverse(lat1, lon1, lat1, lon1, Float32(1e-7), 200, s, a1, a2)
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
