# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The geostat door's typed rules without Python (typed-core-L6 wave 2): word codes, value refusals, the bins and
drift layout and the target rows (geostat/door_run.mojo; bindings/geostat_door.mojo and oracle_geostat.mojo call
the same functions). Independent fixtures run across the host's cores; the requests themselves are checked by
geostat_check.mojo and oracle_geostat.mojo.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from geostat.items import (
    MODEL_NUGGET, MODEL_MATERN, MODEL_HOLE_EFFECT, MODEL_LINEAR, MODEL_POWER, NU_FIVE_HALVES,
)
from geostat.fit import GEO_LOSS_LINEAR, GEO_W_GIVEN, GEO_W_LOGISTIC, GEO_W_ONES
from geostat.run import standard_bin_count
from geostat.door_run import (
    GEO_SIMPLE, GEO_UNIVERSAL, GEO_DRIFT_SPECIFIED, geo_model_kind, geo_nu_code, geo_fit_loss, geo_fit_weight_mode,
    geo_bin_count, geo_bins_points, geo_vario_check_edges, geo_bin_centers, geo_drift_term, geo_drift_m,
    geo_drift_width, geo_exec_style, geo_exec_targets, geo_exec_rank, geo_exec_dim, geo_target_rows, geo_check_simple,
)

comptime GEOSTAT_DOOR_RULES_FIXTURES = 4


def _refused(text: String, prefix: String) -> Bool:
    return text.startswith(prefix)


def fixture(unit: Int) raises:
    if unit == 0:
        require(geo_model_kind("nugget", "w") == MODEL_NUGGET and geo_model_kind("matern", "w") == MODEL_MATERN,
                "model words")
        require(geo_nu_code(2.5, "w") == NU_FIVE_HALVES, "nu code")
        require(geo_fit_loss("linear", "w") == GEO_LOSS_LINEAR, "loss word")
        require(geo_fit_weight_mode(True, False, "w") == GEO_W_GIVEN, "given weights")
        require(geo_fit_weight_mode(False, True, "w") == GEO_W_LOGISTIC, "logistic weights")
        require(geo_fit_weight_mode(False, False, "w") == GEO_W_ONES, "ones")
        require(geo_model_kind("linear", "w") == MODEL_LINEAR and geo_model_kind("power", "w") == MODEL_POWER
                and geo_model_kind("hole-effect", "w") == MODEL_HOLE_EFFECT, "the unbounded and periodic model words")
        var refused = False
        try:
            geo_check_simple(MODEL_POWER, "w")
        except e:
            refused = _refused(String(e), "ValueError: w: variogram_model 'power' is unbounded and has no covariance")
        require(refused, "an unbounded model's refusal by simple kriging")
    elif unit == 1:
        require(geo_bin_count(4, 100) == 4 and geo_bin_count(0, 100) == standard_bin_count(100), "bin count")
        require(geo_bins_points(9, Float32(-1.0)) == 9 and geo_bins_points(9, Float32(2.0)) == 0, "bins points")
        var edges: List[Float32] = [Float32(0.0), Float32(1.0), Float32(3.0)]
        require(geo_vario_check_edges(edges, "w") == 2, "edges count")
        var centers = geo_bin_centers(edges, 2)
        require(centers[0] == Float32(0.5) and centers[1] == Float32(2.0), "bin centres")
        var flat: List[Float32] = [Float32(1.0), Float32(1.0)]
        var refused = False
        try:
            _ = geo_vario_check_edges(flat, "w")
        except e:
            refused = _refused(String(e), "ValueError: w: bin_edges must be strictly increasing")
        require(refused, "edges refusal wording")
    elif unit == 2:
        require(geo_drift_term("specified", "w") == GEO_DRIFT_SPECIFIED, "drift word")
        require(geo_drift_m(GEO_SIMPLE, True, 2, 2) == 0, "simple kriging has no drift")
        require(geo_drift_m(GEO_UNIVERSAL, True, 2, 2) == 5, "constant + linear + specified")
        require(geo_drift_width(0) == 1 and geo_drift_width(3) == 3, "drift width")
    else:
        var grid = geo_exec_style("grid", "w")
        require(grid and not geo_exec_style("points", "w"), "style words")
        var lens: List[Int] = [3, 2]
        var nt = geo_exec_targets(lens, 2, True, "w")
        require(nt == 6, "grid cells")
        var rank = geo_exec_rank(2, True)
        require(rank == 2 and geo_exec_dim(lens, rank, True, nt, 0) == 2 and geo_exec_dim(lens, rank, True, nt, 1) == 3,
                "grid shape (y, x)")
        var xs: List[Float32] = [Float32(0.0), Float32(1.0), Float32(2.0)]
        var ys: List[Float32] = [Float32(10.0), Float32(20.0)]
        var axes: List[Int] = [Int(xs.unsafe_ptr()), Int(ys.unsafe_ptr())]
        var tg = geo_target_rows(axes, lens, 2, nt, True)
        require(tg[0] == Float32(0.0) and tg[1] == Float32(10.0) and tg[2] == Float32(1.0) and tg[11] == Float32(20.0),
                "grid rows, x fastest")
        _ = len(xs)  # the rows read these words: keep them alive past the copy
        _ = len(ys)


def test_fixtures() raises:
    check_cases("fixture", GEOSTAT_DOOR_RULES_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
