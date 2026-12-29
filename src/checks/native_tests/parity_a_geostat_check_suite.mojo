# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The geostatistics refusals no current check holds (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_geostat_check.mojo runs it). From the old package's
bindings/mojolearn/tests/test_geostat_boundary.py at e8b04101e1^ (`test_variogram_model_refusals`,
`test_matern_nu_refused`, `test_universal_kriging_drift_refusals`, `test_local_kriging_and_refusals`,
`test_singular_system_refused`, `test_vario_estimate_refusals`, `test_vario_estimate_refuses_nan_and_lengths`):
the words are the core's (geostat/door_run.mojo, the typed rules every language's door runs);
checks/native_tests/geostat_door_rules_run.mojo holds the admitted words and the 'power' and bin-edge refusals.

    model words      'linear' is refused by simple kriging and 'power' by covariance(), which need the covariance they
                     do not have (`geo_check_simple`, `geo_eval_check_covariance`); 'custom' calls a Python function;
                     'foo' is unknown (`geo_model_kind`)
    matern nu        0.0 is refused; 1.0, which has no closed form, is admitted as its float32 bits (`geo_nu_code`)
    drift words      'point_log' and 'external_Z' are admitted, a well of two values and a grid axis that does not
                     increase refused (`geo_check_wells`, `geo_check_axis`); 'functional' calls Python, 'foo' is unknown;
                     a specified drift needs one value per data point (`geo_drift_term`, `geo_check_drift_values`)
    geographic       an anisotropy is refused with it (`geo_check_geographic`)
    execute words    style 'masked' is admitted; style 'other', backend 'numpy' are refused; n_closest_points below m + 1 or above
                     n is refused, at the bounds admitted (`geo_exec_style`, `geo_exec_check_backend`,
                     `geo_exec_check_closest`)
    singular         a positive factor status names the covariance matrix and its order, a negative one the
                     dependent drift terms (`geo_exec_check_factor`)
    vario_estimate   estimator 'foo'; a field of 5 values for 6 points; a no_data that is not NaN; one point
                     (`geo_vario_estimator`, `geo_vario_check_field`, `geo_vario_check_no_data`,
                     `geo_vario_check_points`)
    model params     a negative psill, a zero range (not for the nugget model) (`geo_check_params`)

Every case is a scalar rule: the table's rows are independent units across the host cores (`check_cases`).
"""
from checks.native_tests.testsuite_cases import check_cases, require
from geostat.door_run import (
    geo_model_kind, geo_nu_code, geo_drift_term, geo_check_drift_values, geo_exec_style, geo_exec_check_backend,
    geo_exec_check_closest, geo_exec_check_factor, geo_vario_estimator, geo_vario_check_field,
    geo_vario_check_no_data, geo_vario_check_points, geo_check_params, geo_check_simple, geo_eval_check_covariance,
    geo_check_wells, geo_check_axis, geo_check_geographic,
)

comptime PARITY_GEOSTAT_CASES = 24
comptime _W = "w"


def _words(unit: Int) raises -> String:
    """The refusal of row `unit`, "" when the row is admitted."""
    try:
        if unit == 0:
            geo_check_simple(geo_model_kind("linear", _W), _W)
        elif unit == 1:
            geo_eval_check_covariance(geo_model_kind("power", _W), _W)
        elif unit == 2:
            _ = geo_model_kind("custom", _W)
        elif unit == 3:
            _ = geo_model_kind("foo", _W)
        elif unit == 4:
            require(geo_nu_code(1.0, _W) == 0x3F800000, "the word of a nu without a closed form")
            _ = geo_nu_code(0.0, _W)
        elif unit == 5:
            _ = geo_drift_term("point_log", _W)  # admitted
            geo_check_wells(2, 2, _W)
        elif unit == 6:
            _ = geo_drift_term("external_Z", _W)  # admitted
            geo_check_axis([Float32(0.0), Float32(2.0), Float32(2.0)], "external_drift_x", _W)
        elif unit == 7:
            _ = geo_drift_term("functional", _W)
        elif unit == 8:
            _ = geo_drift_term("foo", _W)
        elif unit == 9:
            geo_check_drift_values(4, 5, _W)
        elif unit == 10:
            _ = geo_exec_style("masked", _W)  # admitted
            geo_check_geographic(Float32(2.0), Float32(0.0), _W)
        elif unit == 11:
            _ = geo_exec_style("other", _W)
        elif unit == 12:
            geo_exec_check_backend("numpy", _W)
        elif unit == 13:
            geo_exec_check_closest(2, 2, 10, _W)  # below m + 1 = 3
        elif unit == 14:
            geo_exec_check_closest(11, 2, 10, _W)  # above n
        elif unit == 15:
            geo_exec_check_closest(3, 2, 10, _W)  # m + 1: admitted
            geo_exec_check_closest(10, 2, 10, _W)  # n: admitted
            geo_exec_check_backend("C", _W)
        elif unit == 16:
            geo_exec_check_factor(Int64(3), _W)
        elif unit == 17:
            geo_exec_check_factor(Int64(-1), _W)
        elif unit == 18:
            _ = geo_vario_estimator("foo")
        elif unit == 19:
            geo_vario_check_field(5, 6, _W)
        elif unit == 20:
            geo_vario_check_no_data(-9999.0, _W)
        elif unit == 21:
            geo_vario_check_points(1, _W)
        elif unit == 22:
            geo_check_params(1, Float32(-1.0), Float32(1.0), Float32(0.0), _W)
        else:
            geo_check_params(1, Float32(1.0), Float32(0.0), Float32(0.0), _W)
            return String("")
    except problem:
        return String(problem)
    return String("")


def _want(unit: Int) -> String:
    if unit == 0:
        return String("ValueError: w: variogram_model 'linear' is unbounded and has no covariance, which simple kriging")
    if unit == 1:
        return String("ValueError: w: model 'power' is unbounded and has no covariance; use variogram")
    if unit == 2:
        return String("ValueError: w: variogram_model 'custom' calls a Python function")
    if unit == 3:
        return String("ValueError: w: unknown variogram_model 'foo'")
    if unit == 4:
        return String("ValueError: w: nu must be positive and at most 1000")
    if unit == 5:
        return String("ValueError: w: point_drift takes one row (x, y, strength) for each well, got shape (2, 2)")
    if unit == 6:
        return String("ValueError: w: external_drift_x must be increasing")
    if unit == 7:
        return String("ValueError: w: drift term 'functional' calls Python functions")
    if unit == 8:
        return String("ValueError: w: unknown drift term 'foo'")
    if unit == 9:
        return String("ValueError: w: each specified drift needs one value per data point")
    if unit == 10:
        return String("ValueError: w: anisotropy is not compatible with geographic coordinates")
    if unit == 11:
        return String("ValueError: w: style must be 'grid', 'points' or 'masked'")
    if unit == 12:
        return String("ValueError: w: backend must be 'vectorized', 'loop' or 'C'")
    if unit <= 14:
        return String("ValueError: w: n_closest_points must be between 3 and the number of data points (10)")
    if unit == 15:
        return String("")
    if unit == 16:
        return String("ValueError: w: the covariance matrix of the data is not positive definite (order 3)")
    if unit == 17:
        return String("ValueError: w: the drift terms are linearly dependent at the data points")
    if unit == 18:
        return String("ValueError: vario_estimate: estimator must be 'matheron' or 'cressie'")
    if unit == 19:
        return String("ValueError: w: field has 5 values for 6 points")
    if unit == 20:
        return String("ValueError: w: no_data must be NaN")
    if unit == 21:
        return String("ValueError: w: pos must hold at least two points")
    if unit == 22:
        return String("ValueError: w: psill and nugget must be finite and non-negative")
    return String("ValueError: w: range must be positive")


def geostat_case(unit: Int) raises:
    var said = _words(unit)
    var want = _want(unit)
    if want.byte_length() == 0:
        require(said.byte_length() == 0, "row " + String(unit) + ": admitted values were refused: " + said)
        return
    require(said.startswith(want), "row " + String(unit) + ": expected '" + want + "...', got '" + said + "'")


def check_geostat_refusals() raises:
    check_cases("parity_a_geostat refusals", PARITY_GEOSTAT_CASES, geostat_case)


def run_checks() raises:
    check_geostat_refusals()
