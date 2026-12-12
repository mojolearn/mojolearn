# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_ordered_suite.mojo and its wrapper
# parity_b_ordered_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""ORDERED RMSE AND SAVED SCALERS AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old
test_ordered_rmse_surface.py (ids 259-263) and test_scaler_device_boundary.py (457) rows with no successor check,
driven by name.

OrderedRMSE (X = arange(8) as 4 x 2, y = [8, 2, -1, 3], permutation [3, 1, 0, 2], sample_weight [2, 0, 1, 4];
n_estimators 3, max_depth 2, border_count 7, learning_rate 0.2, l2_leaf_reg 0, identical):
  check_ordered_fit             [262] two fits give one model_; loss_curve_ and best_iteration_ unset; n_features_in_ 2
                                (the C-order / Fortran-order / float64 layouts are the C root's one cast to float32
                                rows: the core sees one X)
  check_ordered_permutations    [260] [0, 0, 2, 3], [0, 1, 2], [-1, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 2^32 + 3]
                                refused "integer bijection" (the float, nested and bool lists are Python containers)
  check_ordered_options         [259] max_depth 9 / 2.5 / True, n_estimators 0, border_count 256, learning_rate 0 /
                                1e-100 / inf, l2_leaf_reg -1 / NaN refused
  check_ordered_unsupported     [263] loss, cat_features, boosting_type, bootstrap_type, permutation_count,
                                grow_policy refused (CatBoost-only options are not accepted silently)
  check_ordered_weights         [261] all-zero, negative, NaN and two-long sample_weight refused naming sample_weight
Scalers:
  check_saved_scaler_default    [457] StandardScaler and MinMaxScaler fitted with device 'cpu', saved and loaded: the
                                loaded device is None, it runs on the library's vendor, and transforms the same bytes

Light: four rows; serial.
"""
from std.math import nan, inf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_new_refusal, pb_free, pb_fit, pb_fit_weighted_kw, pb_call, pb_attr,
    pb_attr_refusal, pb_param, pb_save, pb_load, pb_used, f64s, det_x, fl, same_values, has_words, shown,
)


def _x() -> List[Float32]:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    return x^


def _y() -> List[Float32]:
    var y: List[Float32] = [8.0, 2.0, -1.0, 3.0]
    return y^


def _ordered_kw() -> Kw:
    var kw = Kw()
    kw.put_int(String("n_estimators"), 3)
    kw.put_int(String("max_depth"), 2)
    kw.put_int(String("border_count"), 7)
    kw.put_float(String("learning_rate"), 0.2)
    kw.put_float(String("l2_leaf_reg"), 0.0)
    kw.put_text(String("numeric_mode"), String("identical"))
    return kw^


def _perm(values: List[Float64]) -> Kw:
    var kw = Kw()
    kw.put_numbers(String("permutation"), values.copy())
    return kw^


def _ordered_fit() raises -> Int:
    var h = pb_new(String("OrderedRMSE"), _ordered_kw())
    try:
        var w: List[Float32] = [2.0, 0.0, 1.0, 4.0]
        pb_fit_weighted_kw(h, _x(), 4, 2, _y(), w, _perm(fl(3.0, 1.0, 0.0, 2.0)))
    except error:
        pb_free(h)
        raise error^
    return h


def _unset(h: Int, name: String) raises -> Bool:
    var said = pb_attr_refusal(h, name)
    if said.byte_length() > 0:
        return True
    return len(pb_attr(h, name)) == 0


def check_ordered_fit() raises:
    var a = _ordered_fit()
    var b = _ordered_fit()
    try:
        var model = pb_attr(a, String("model_"))
        require(len(model) > 0, "model_ is empty")
        require(same_values(pb_attr(b, String("model_")), model), "two fits gave two models")
        require(_unset(a, String("loss_curve_")), "loss_curve_ is set")
        require(_unset(a, String("best_iteration_")), "best_iteration_ is set")
        require(pb_attr(a, String("n_features_in_"))[0] == 2.0, "n_features_in_ is not 2")
    finally:
        pb_free(a)
        pb_free(b)


def check_ordered_permutations() raises:
    var perms = List[List[Float64]]()
    perms.append(fl(0.0, 0.0, 2.0, 3.0))
    perms.append(fl(0.0, 1.0, 2.0))
    perms.append(fl(-1.0, 1.0, 2.0, 3.0))
    perms.append(fl(0.0, 1.0, 2.0, 4.0))
    perms.append(fl(0.0, 1.0, 2.0, 4294967299.0))
    var failures = Failures()
    failures.ran = len(perms)
    for k in range(len(perms)):  # small-loop(five permutations)
        try:
            var h = pb_new0(String("OrderedRMSE"))
            var said = String("")
            try:
                var w = List[Float32](length=4, fill=Float32(1.0))
                pb_fit_weighted_kw(h, _x(), 4, 2, List[Float32](length=4, fill=Float32(0.0)), w, _perm(perms[k]))
            except error:
                said = String(error)
            pb_free(h)
            require(has_words(said, "integer bijection"), shown(perms[k]) + ": '" + said + "'")
        except error:
            failures.note(String("permutation ") + String(k), error)
    failures.raise_if_any(String("OrderedRMSE permutations"))


def check_ordered_options() raises:
    var failures = Failures()
    failures.ran = 10
    for which in range(10):  # small-loop(ten options)
        var kw = Kw()
        if which == 0:
            kw.put_int(String("max_depth"), 9)
        elif which == 1:
            kw.put_float(String("max_depth"), 2.5)
        elif which == 2:
            kw.put_bool(String("max_depth"), True)
        elif which == 3:
            kw.put_int(String("n_estimators"), 0)
        elif which == 4:
            kw.put_int(String("border_count"), 256)
        elif which == 5:
            kw.put_float(String("learning_rate"), 0.0)
        elif which == 6:
            kw.put_float(String("learning_rate"), 1e-100)
        elif which == 7:
            kw.put_float(String("learning_rate"), inf[DType.float64]())
        elif which == 8:
            kw.put_float(String("l2_leaf_reg"), -1.0)
        else:
            kw.put_float(String("l2_leaf_reg"), nan[DType.float64]())
        try:
            require(pb_new_refusal(String("OrderedRMSE"), kw).byte_length() > 0, "constructed")
        except error:
            failures.note(kw.keys[0] + " " + String(which), error)
    failures.raise_if_any(String("OrderedRMSE options"))


def check_ordered_unsupported() raises:
    var failures = Failures()
    failures.ran = 6
    for which in range(6):  # small-loop(six options)
        var kw = Kw()
        if which == 0:
            kw.put_text(String("loss"), String("Logloss"))
        elif which == 1:
            kw.put_numbers(String("cat_features"), fl(0.0))
        elif which == 2:
            kw.put_text(String("boosting_type"), String("Ordered"))
        elif which == 3:
            kw.put_text(String("bootstrap_type"), String("Bayesian"))
        elif which == 4:
            kw.put_int(String("permutation_count"), 2)
        else:
            kw.put_text(String("grow_policy"), String("Lossguide"))
        try:
            require(pb_new_refusal(String("OrderedRMSE"), kw).byte_length() > 0, "accepted silently")
        except error:
            failures.note(kw.keys[0], error)
    failures.raise_if_any(String("OrderedRMSE unsupported options"))


def check_ordered_weights() raises:
    var weights = List[List[Float32]]()
    weights.append(List[Float32](length=4, fill=Float32(0.0)))
    var neg: List[Float32] = [1.0, -1.0, 1.0, 1.0]
    weights.append(neg^)
    var with_nan: List[Float32] = [1.0, nan[DType.float32](), 1.0, 1.0]
    weights.append(with_nan^)
    var short: List[Float32] = [1.0, 2.0]
    weights.append(short^)
    var failures = Failures()
    failures.ran = 4
    for k in range(4):  # small-loop(four weight vectors)
        try:
            var h = pb_new0(String("OrderedRMSE"))
            var said = String("")
            try:
                pb_fit_weighted_kw(h, _x(), 4, 2, List[Float32](length=4, fill=Float32(0.0)), weights[k],
                                   _perm(fl(0.0, 1.0, 2.0, 3.0)))
            except error:
                said = String(error)
            pb_free(h)
            require(has_words(said, "sample_weight"), "'" + said + "'")
        except error:
            failures.note(String("weights ") + String(k), error)
    failures.raise_if_any(String("OrderedRMSE weights"))


def check_saved_scaler_default() raises:
    var probe = pb_new0(String("KMeans"))
    var vendor = pb_used(probe)[1]
    pb_free(probe)
    var x = det_x(40, 3, 2)
    var names: List[String] = ["StandardScaler", "MinMaxScaler"]
    for k in range(2):  # small-loop(two scalers)
        var kw = Kw()
        kw.put_text(String("device"), String("cpu"))
        var h = pb_new(names[k], kw)
        var loaded = 0
        try:
            pb_fit(h, x, 40, 3, List[Float32]())
            loaded = pb_load(pb_save(h))
            require(pb_param(loaded, String("device")).kind == SCHEMA_VALUE_NONE, names[k] + " loaded device not None")
            require(pb_used(loaded)[1] == vendor, names[k] + " loaded off the library's vendor")
            if pb_used(loaded)[2] == 1:
                require(same_values(f64s(pb_call(loaded, String("transform"), x, 40, 3)[0]),
                                    f64s(pb_call(h, String("transform"), x, 40, 3)[0])),
                        names[k] + ": the loaded scaler transforms other bytes")
        finally:
            pb_free(h)
            if loaded != 0:
                pb_free(loaded)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 6
    try:
        check_ordered_fit()
    except error:
        failures.note(String("ordered_fit"), error)
    try:
        check_ordered_permutations()
    except error:
        failures.note(String("ordered_permutations"), error)
    try:
        check_ordered_options()
    except error:
        failures.note(String("ordered_options"), error)
    try:
        check_ordered_unsupported()
    except error:
        failures.note(String("ordered_unsupported"), error)
    try:
        check_ordered_weights()
    except error:
        failures.note(String("ordered_weights"), error)
    try:
        check_saved_scaler_default()
    except error:
        failures.note(String("saved_scaler_default"), error)
    failures.raise_if_any(String("parity_b ordered"))


def test_ordered_fit() raises:
    check_ordered_fit()


def test_ordered_permutations() raises:
    check_ordered_permutations()


def test_ordered_options() raises:
    check_ordered_options()


def test_ordered_unsupported() raises:
    check_ordered_unsupported()


def test_ordered_weights() raises:
    check_ordered_weights()


def test_saved_scaler_default() raises:
    check_saved_scaler_default()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
