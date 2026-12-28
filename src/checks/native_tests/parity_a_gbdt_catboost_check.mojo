# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GradientBoosting's CatBoost resolution rules in the core (audit parity-tests E, chunk 2, 2026-12-09).

Moved from the old package's tests at e8b04101e1^ (bindings/mojolearn/tests/test_gbdt_catboost_defaults.py and
test_gbdt_search_option_guards.py), each case's inputs and expected values as they were. The rules have no public
attribute of their own, so they are checked where the core decides them:

  auto_rate_cpu   the automatic learning rate on CatBoost's CPU rows (gbdt/gbdt_auto_rate_table.mojo
                  `gbdt_auto_rate_row(True, ...)`, gbdt/trees_gbdt_fit_run.mojo `gbdt_auto_rate`) equals, as float32,
                  the rate a CatBoost 1.2.10 CPU install reported from get_all_params() (5 features, no eval set).
  auto_rate_gpu   the GPU rows: Logloss 10000 rows 1000 iterations 0.029701, RMSE 200000 / 1000 0.080863; no row
                  for CrossEntropy, MAE, nor MultiClass with boost_from_average.
  leaf_iters      gbdt/gbdt_config_run.mojo `gbdt_fit_words` slot 16: under 200 iterations and under 20 features an
                  unset leaf_estimation_iterations is 1 (options_helper.cpp:290-307), else unset (-1); an explicit
                  value is kept.
  boosting_type   `gbdt_resolved_boosting` with the schema's thresholds (gbdt/gbdt_schema.mojo _ORDERED_MAX_ROWS,
                  _ORDERED_MIN_ITERATIONS): (1000, 49999) Ordered, (1000, 50000) Plain, (500, 100) Ordered,
                  (499, 100) Plain (catboost_options.cpp:802-807, defaults_helper.h:33-42).
  strength        gbdt/trees_gbdt_fit_run.mojo `gbdt_validate_search_options` with the schema's two defaults: unset is
                  1.0 under SymmetricTree with a noise-bearing score, 0.0 under L2 / NewtonL2 and under the
                  non-symmetric policies; 0, -0, 0.5, 1 and Float32.MAX_FINITE are kept in both searchers; inf, -inf,
                  -1 and the next float64 above Float32.MAX_FINITE are refused ("random_strength must be finite");
                  the pointwise searcher under a non-symmetric policy is refused ("OBLIVIOUS").

Every case is a scalar decision over a few words; the cases of each table run across the host cores (check_cases).
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from gbdt.gbdt_auto_rate_table import gbdt_auto_rate_row
from gbdt.trees_gbdt_fit_run import gbdt_auto_rate, GbdtSearchFacts, gbdt_validate_search_options
from gbdt.gbdt_config_run import GbdtConfig, gbdt_fit_words, gbdt_resolved_boosting
from gbdt.gbdt_schema import (
    _CATBOOST_RANDOM_STRENGTH, _LEGACY_RANDOM_STRENGTH, _ORDERED_MAX_ROWS, _ORDERED_MIN_ITERATIONS,
)

comptime _CPU_CASES = 8
comptime _GPU_CASES = 5
comptime _LEAF_CASES = 4
comptime _BOOST_CASES = 4
comptime _KEPT_STRENGTHS = 5
comptime _REFUSED_STRENGTHS = 4


# ---------------------------------------------------------------- the automatic learning rate


def _cpu_target(i: Int) -> String:
    return String("RMSE") if i < 4 else String("Logloss")


def _cpu_rows(i: Int) -> Int:
    var rows: List[Int] = [1000, 1000, 60000, 60000, 1000, 1000, 60000, 60000]
    return rows[i]


def _cpu_iterations(i: Int) -> Int:
    var iterations: List[Int] = [1000, 100, 20, 300, 1000, 100, 20, 300]
    return iterations[i]


def _cpu_reported(i: Int) -> Float64:
    var reported: List[Float64] = [
        0.040943000465631485, 0.2661829888820648, 0.5, 0.208078995347023,
        0.010301999747753143, 0.08510100096464157, 0.5, 0.17851899564266205,
    ]
    return reported[i]


def auto_rate_cpu_case(i: Int) raises:
    # use_best_model False; boost_from_average True for RMSE, False for Logloss (options_helper.cpp:353-374)
    var target = _cpu_target(i)
    var row = gbdt_auto_rate_row(True, target, False, target == "RMSE")
    require(row.found, target + ": the CPU table has no row")
    var rate = gbdt_auto_rate(row.a, row.b, row.c, row.d, Float64(_cpu_rows(i)), Float64(_cpu_iterations(i)))
    require(Float32(rate) == Float32(_cpu_reported(i)),
            target + " " + String(_cpu_rows(i)) + " rows " + String(_cpu_iterations(i)) + " iterations: rate "
            + String(Float32(rate)) + ", CatBoost CPU reported " + String(Float32(_cpu_reported(i))))


def auto_rate_gpu_case(i: Int) raises:
    if i == 0:
        var row = gbdt_auto_rate_row(False, String("Logloss"), False, False)
        require(row.found, "Logloss: the GPU table has no row")
        var rate = gbdt_auto_rate(row.a, row.b, row.c, row.d, 10000.0, 1000.0)
        require(rate == 0.029701, "Logloss 10000 / 1000: " + String(rate) + ", want 0.029701")
    elif i == 1:
        var row = gbdt_auto_rate_row(False, String("RMSE"), False, True)
        require(row.found, "RMSE: the GPU table has no row")
        var rate = gbdt_auto_rate(row.a, row.b, row.c, row.d, 200000.0, 1000.0)
        require(rate == 0.080863, "RMSE 200000 / 1000: " + String(rate) + ", want 0.080863")
    elif i == 2:
        require(not gbdt_auto_rate_row(False, String("CrossEntropy"), False, False).found,
                "CrossEntropy has no row (an Unknown target, options_helper.cpp:179-192)")
    elif i == 3:
        require(not gbdt_auto_rate_row(False, String("MAE"), False, True).found, "MAE has no row")
    else:
        require(not gbdt_auto_rate_row(False, String("MultiClass"), False, True).found,
                "MultiClass has no boost_from_average row")


def test_auto_rate_cpu() raises:
    check_cases("parity_gbdt_auto_rate_cpu", _CPU_CASES, auto_rate_cpu_case)


def test_auto_rate_gpu() raises:
    check_cases("parity_gbdt_auto_rate_gpu", _GPU_CASES, auto_rate_gpu_case)


# ---------------------------------------------------------------- leaf iterations and the boosting type


def leaf_iters_case(i: Int) raises:
    var estimators: List[Int] = [100, 100, 200, 100]
    var features: List[Int] = [19, 20, 5, 5]
    var given: List[Int] = [-1, -1, -1, 10]
    var want: List[Int] = [1, -1, -1, 10]
    var config = GbdtConfig()
    config.grow_symmetric = True
    config.n_estimators = estimators[i]
    config.leaf_iters = given[i]
    var words = gbdt_fit_words(config, 1000, features[i], 0, 0, 0, False)
    require(len(words.ints) >= 36, "the fixed layout has " + String(len(words.ints)) + " slots")
    require(words.ints[16] == want[i], String(estimators[i]) + " iterations, " + String(features[i])
            + " features, leaf_estimation_iterations " + String(given[i]) + ": slot 16 is "
            + String(words.ints[16]) + ", want " + String(want[i]))


def boosting_type_case(i: Int) raises:
    var estimators: List[Int] = [1000, 1000, 500, 499]
    var rows: List[Int] = [49999, 50000, 100, 100]
    var config = GbdtConfig()
    config.n_estimators = estimators[i]
    config.plain_forced = False
    config.ordered_max_rows = _ORDERED_MAX_ROWS
    config.ordered_min_iterations = _ORDERED_MIN_ITERATIONS
    var want = String("Ordered") if i == 0 or i == 2 else String("Plain")
    var got = gbdt_resolved_boosting(config, rows[i])
    require(got == want, String(estimators[i]) + " iterations on " + String(rows[i]) + " rows resolve " + got
            + ", want " + want)


def test_leaf_iterations() raises:
    check_cases("parity_gbdt_leaf_iterations", _LEAF_CASES, leaf_iters_case)


def test_boosting_type_default() raises:
    check_cases("parity_gbdt_boosting_type", _BOOST_CASES, boosting_type_case)


# ---------------------------------------------------------------- random_strength and the searcher


def _facts(pointwise: Bool, symmetric: Bool, l2: Bool, unset: Bool, strength: Float64) -> GbdtSearchFacts:
    var grow = String("'SymmetricTree'") if symmetric else String("'Depthwise'")
    var score = String("'L2'") if l2 else String("'Cosine'")
    return GbdtSearchFacts(pointwise, symmetric, grow, l2, score, unset, strength, String(strength),
                           _CATBOOST_RANDOM_STRENGTH, _LEGACY_RANDOM_STRENGTH)


def _kept_strength(i: Int) -> Float64:
    var kept: List[Float64] = [0.0, -0.0, 1.0, 0.5, 3.4028234663852886e38]
    return kept[i]


def _refused_strength(i: Int) -> Float64:
    if i == 0:
        return bitcast[DType.float64](UInt64(0x7FF0000000000000))   # inf
    if i == 1:
        return bitcast[DType.float64](UInt64(0xFFF0000000000000))   # -inf
    if i == 2:
        return -1.0
    return bitcast[DType.float64](UInt64(0x47EFFFFFE0000001))       # the next float64 above Float32.MAX_FINITE


def kept_strength_case(i: Int) raises:
    for pointwise in range(2):  # small-loop(the two searchers)
        var got = gbdt_validate_search_options(_facts(pointwise == 1, True, False, False, _kept_strength(i)))
        require(got == _kept_strength(i), "random_strength " + String(_kept_strength(i)) + " came back as "
                + String(got))


def refused_strength_case(i: Int) raises:
    var refused = False
    try:
        _ = gbdt_validate_search_options(_facts(False, True, False, False, _refused_strength(i)))
    except problem:
        refused = "random_strength must be finite" in String(problem)
    require(refused, "random_strength " + String(_refused_strength(i)) + " was not refused as not finite")


def test_default_strength() raises:
    require(gbdt_validate_search_options(_facts(False, True, False, True, 0.0)) == 1.0,
            "unset random_strength under SymmetricTree / Cosine is not 1.0")
    require(gbdt_validate_search_options(_facts(False, True, True, True, 0.0)) == 0.0,
            "unset random_strength under L2 is not 0.0")
    # (lane w1067) 0 under Depthwise and Lossguide: the noise leaves the greedy searcher's gain and would keep a
    # Lossguide fit at one leaf an iteration (gbdt/trees_gbdt_fit_run.mojo, the reason beside the default)
    require(gbdt_validate_search_options(_facts(False, False, False, True, 0.0)) == 0.0,
            "unset random_strength under a non-symmetric policy is not 0.0")
    require(gbdt_validate_search_options(_facts(False, False, False, False, 1.0)) == 1.0,
            "random_strength=1 given under a non-symmetric policy is not kept")


def test_kept_strengths() raises:
    check_cases("parity_gbdt_kept_strength", _KEPT_STRENGTHS, kept_strength_case)


def test_refused_strengths() raises:
    check_cases("parity_gbdt_refused_strength", _REFUSED_STRENGTHS, refused_strength_case)


def test_pointwise_needs_the_symmetric_policy() raises:
    var refused = False
    try:
        _ = gbdt_validate_search_options(_facts(True, False, False, True, 0.0))
    except problem:
        refused = "OBLIVIOUS" in String(problem)
    require(refused, "use_pointwise_searcher under Depthwise was not refused as an OBLIVIOUS searcher")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
