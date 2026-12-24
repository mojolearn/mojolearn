# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of what lane w787's methods are built from (the TestSuite entry is
checks/native_tests/optimize_check.mojo). Every expected value is worked by hand in its check.

  * LSODA's coefficients of order 3 (optimize/lsoda_table.mojo)
  * the trust-region step of least_squares(tr_solver='lsmr') in its plane (optimize/lsq_lsmr_body.mojo)
  * the vertices of shgo's triangulated box (optimize/simplicial_body.mojo)"""
from checks.native_tests.testsuite_cases import require
from optimize.linalg_body import PF
from optimize.lsoda_table import ADAMS_ORDERS, LsodaOptions, lsoda_words
from optimize.lsq_lsmr_body import plane_step
from optimize.simplicial_body import simplicial_count
from optimize.words import LT_ROW


def _close(got: Float32, want: Float64, tol: Float64, what: String) raises:
    require(abs(Float64(got) - want) <= tol, what + ": got " + String(got) + ", want " + String(want))


def check_lsoda_coefficients() raises:
    """Adams-Moulton of order 3 in Nordsieck's form: l(x) = the integral from -1 to x of (s + 1)(s + 2) / 2, whose
    powers are 1/2 (2 - 3/2 + 1/3) = 5/12, 1, (3/2) / 2 = 3/4, (1/2) / 3 = 1/6. BDF of order 3: (x + 1)(x + 2)(x + 3) =
    6 + 11 x + 6 x^2 + x^3 over 11."""
    var w = lsoda_words(LsodaOptions(), 0.0, 1.0)
    var adams: List[Float64] = [5.0 / 12.0, 1.0, 0.75, 1.0 / 6.0]
    var bdf: List[Float64] = [6.0 / 11.0, 1.0, 6.0 / 11.0, 1.0 / 11.0]
    for j in range(4):  # small-loop(the four powers)
        _close(w[2 * LT_ROW + j], adams[j], 1e-7, "lsoda: Adams, order 3, power " + String(j))
        _close(w[(ADAMS_ORDERS + 2) * LT_ROW + j], bdf[j], 1e-7, "lsoda: BDF, order 3, power " + String(j))


def _plane(b00: Float32, b01: Float32, b11: Float32, g0: Float32, g1: Float32, delta: Float32) raises -> List[Float32]:
    var b: List[Float32] = [b00, b01, b01, b11]
    var y: List[Float32] = [0.0, 0.0]
    var own = List[Float32](length=8, fill=Float32(0))
    plane_step(PF(unsafe_from_address=Int(b.unsafe_ptr())), g0, g1, delta,
               PF(unsafe_from_address=Int(y.unsafe_ptr())), PF(unsafe_from_address=Int(own.unsafe_ptr())))
    _ = len(b)
    _ = len(own)
    return y^


def check_plane_step() raises:
    """Inside: B = [[2, 1], [1, 2]], g = (-3, -3): B y = -g at y = (1, 1), length 1.41 < 10. On the border: B = I,
    g = (-3, -4), radius 1: (B + 4 I) y = -g at y = (0.6, 0.8). No curvature: B = 0, g = (-3, -4), radius 2:
    y = 2 (0.6, 0.8)."""
    var inside = _plane(2.0, 1.0, 2.0, -3.0, -3.0, 10.0)
    _close(inside[0], 1.0, 1e-5, "plane step inside, first")
    _close(inside[1], 1.0, 1e-5, "plane step inside, second")
    var border = _plane(1.0, 0.0, 1.0, -3.0, -4.0, 1.0)
    _close(border[0], 0.6, 1e-5, "plane step on the border, first")
    _close(border[1], 0.8, 1e-5, "plane step on the border, second")
    var flat = _plane(0.0, 0.0, 0.0, -3.0, -4.0, 2.0)
    _close(flat[0], 1.2, 1e-5, "plane step without curvature, first")
    _close(flat[1], 1.6, 1e-5, "plane step without curvature, second")
    # flat along x where g has nothing (a Jacobian of rank 1): B = diag(0, 1), g = (0, -1), radius 2: y = (0, 1)
    var idle = _plane(0.0, 0.0, 1.0, 0.0, -1.0, 2.0)
    _close(idle[0], 0.0, 1e-5, "plane step, one idle flat direction, first")
    _close(idle[1], 1.0, 1e-5, "plane step, one idle flat direction, second")


def check_simplicial_count() raises:
    """(k + 1)^n corners and k^n centres: in the plane 4 + 1, 9 + 4, 25 + 16; in space, halved once, 27 + 8."""
    require(simplicial_count(2, 1) == 5, "simplicial: the plane")
    require(simplicial_count(2, 2) == 13, "simplicial: the plane, halved once")
    require(simplicial_count(2, 4) == 41, "simplicial: the plane, halved twice")
    require(simplicial_count(3, 2) == 35, "simplicial: space, halved once")
