# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""SPLITTERS, CLASSICAL MDS AND THE SGD FIT LOOP AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): old rows with no
successor check (ids of checks-b-work/missing.tsv in brackets), driven by name. A LINKED check since lane
w11-checks-capi (2026-12-12): was checks/native_tests/parity_b_misc_suite.mojo and its wrapper parity_b_misc_check.mojo,
which compiled the core in; the steps are native.parity_b_common's over the built C library, same cases, same words:

  check_leave_p_out_order     [454] LeavePOut(2) on 10 rows: the test rows of each split in
                              itertools.combinations(range(10), 2) order, get_n_splits 45 (the module-owner half was
                              the old binding's, GONE)
  check_kfold_too_many_splits [455] KFold(n_splits=7).split of 6 rows refused naming n_splits
  check_classical_mds_refusal [452] ClassicalMDS(metric='minkowski', metric_params={'p': 0}) refused at fit_transform,
                              and a later ClassicalMDS(n_components=2) fit_transform in the process answers finite values
  check_sgd_fit_loop_after    [666] SGDClassifier, SGDRegressor, Perceptron, PassiveAggressiveClassifier /
                              Regressor (tol None, early_stopping False) and SGDOneClassSVM (tol None), max_iter 3:
                              fit_loop_ is (3, milliseconds >= 0) and its first item equals n_iter_
  check_sgd_fit_loop_before   [667] before fit, fit_loop_ is refused as n_iter_ is

Moved to the function conformance owner (item 2 of the RESULT): [453] cross_val_score is a function.

Light: at most 64 rows; serial.
"""
from std.math import isfinite
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_labels, pb_fit_transform, pb_call, pb_call_kw,
    pb_call_refusal, pb_attr, pb_attr_refusal, pb_field, f64s, det, det_x, fl, has_words, shown,
)


def check_leave_p_out_order() raises:
    var x = List[Float32](capacity=20)
    for i in range(20):  # small-loop(10 x 2)
        x.append(Float32(i))
    var kw = Kw()
    kw.put_int(String("p"), 2)
    var h = pb_new(String("LeavePOut"), kw)
    try:
        # split answers Python's list of (train, test) pairs as one nested RESULT (core/result_store.mojo "@nesting"):
        # split k's test rows are the field "k.1" (its train rows "k.0"); the flat train / test / *_ends form the
        # check read is the dst form's
        var got = pb_call(h, String("split"), x, 10, 2)
        var pairs = 0
        for i in range(len(got)):  # small-loop(the RESULT's fields)
            if got[i].name.endswith(".1"):
                pairs += 1
        require(pairs == 45, String(pairs) + " splits, want C(10, 2) = 45")
        var k = 0
        for a in range(10):  # small-loop(combinations)
            for b in range(a + 1, 10):
                var test = pb_field(got, String(k) + ".1")
                require(len(test) == 2 and test[0] == Float64(a) and test[1] == Float64(b),
                        "split " + String(k) + " is not (" + String(a) + ", " + String(b) + ")")
                k += 1
        var n = f64s(pb_call(h, String("get_n_splits"), x, 10, 2)[0])[0]
        require(n == 45.0, "get_n_splits " + String(n))
    finally:
        pb_free(h)


def check_kfold_too_many_splits() raises:
    var x = List[Float32](capacity=12)
    for i in range(12):  # small-loop(6 x 2)
        x.append(Float32(i))
    var kw = Kw()
    kw.put_int(String("n_splits"), 7)
    var h = pb_new(String("KFold"), kw)
    try:
        var said = pb_call_refusal(h, String("split"), x, 6, 2)
        require(has_words(said, "n_splits"), "KFold(7) of 6 rows: '" + said + "'")
    finally:
        pb_free(h)


def check_classical_mds_refusal() raises:
    var x = det_x(12, 3, 23)
    var kw = Kw()
    kw.put_text(String("metric"), String("minkowski"))
    var names: List[String] = ["p"]
    kw.put_dict(String("metric_params"), names, fl(0.0))
    kw.put_text(String("numeric_mode"), String("identical"))
    var said = String("")
    try:
        var h = pb_new(String("ClassicalMDS"), kw)
        try:
            _ = pb_fit_transform(h, x, 12, 3, List[Float32](), 2)
        except error:
            said = String(error)
        pb_free(h)
    except error:
        said = String(error)
    require(has_words(said, "ValueError"), "minkowski p=0: '" + said + "'")
    var ok = Kw()
    ok.put_int(String("n_components"), 2)
    ok.put_text(String("numeric_mode"), String("identical"))
    var h2 = pb_new(String("ClassicalMDS"), ok)
    try:
        var z = pb_fit_transform(h2, x, 12, 3, List[Float32](), 2)
        for i in range(24):  # small-loop(12 x 2)
            require(isfinite(z[i]), "a later ClassicalMDS answered a non-finite value")
    finally:
        pb_free(h2)


def _sgd_kw(which: Int, fitted: Bool) -> Kw:
    var kw = Kw()
    kw.put_int(String("max_iter"), 3)
    if fitted:
        kw.put_int(String("random_state"), 0)
    kw.put_none(String("tol"))
    if which != 5:
        kw.put_bool(String("early_stopping"), False)
    return kw^


def _sgd_name(which: Int) -> String:
    var names: List[String] = [
        "SGDClassifier", "SGDRegressor", "Perceptron", "PassiveAggressiveClassifier", "PassiveAggressiveRegressor",
        "SGDOneClassSVM",
    ]
    return names[which]


def check_sgd_fit_loop_after() raises:
    var x = List[Float32](capacity=256)
    for i in range(256):  # small-loop(64 x 4)
        x.append(Float32((det(i, 0) + 1.0) / 2.0))
    var labels = List[Float32](capacity=64)
    var targets = List[Float32](capacity=64)
    for i in range(64):  # small-loop(64 rows)
        labels.append(Float32(1.0) if x[i * 4] > 0.5 else Float32(0.0))
        targets.append(x[i * 4] + 2.0 * x[i * 4 + 1] + 3.0 * x[i * 4 + 2] + 4.0 * x[i * 4 + 3])
    var failures = Failures()
    failures.ran = 6
    for which in range(6):  # small-loop(six classes)
        try:
            var h = pb_new(_sgd_name(which), _sgd_kw(which, True))
            try:
                if which == 5:
                    pb_fit(h, x, 64, 4, List[Float32]())
                elif which == 1 or which == 4:
                    pb_fit(h, x, 64, 4, targets)
                else:
                    pb_fit_labels(h, x, 64, 4, labels, 1)
                var loop = pb_attr(h, String("fit_loop_"))
                require(len(loop) == 2, "fit_loop_ holds " + String(len(loop)) + " values")
                require(loop[0] == 3.0, "fit_loop_[0] is " + String(loop[0]) + ", not max_iter 3")
                require(loop[0] == pb_attr(h, String("n_iter_"))[0], "fit_loop_[0] is not n_iter_")
                require(loop[1] >= 0.0, "fit_loop_[1] " + String(loop[1]) + " ms")
            finally:
                pb_free(h)
        except error:
            failures.note(_sgd_name(which), error)
    failures.raise_if_any(String("fit_loop_ after fit"))


def check_sgd_fit_loop_before() raises:
    var failures = Failures()
    failures.ran = 6
    for which in range(6):  # small-loop(six classes)
        try:
            var h = pb_new(_sgd_name(which), _sgd_kw(which, False))
            try:
                var n_iter = pb_attr_refusal(h, String("n_iter_"))
                var loop = pb_attr_refusal(h, String("fit_loop_"))
                require(n_iter.byte_length() > 0, "n_iter_ answered before fit")
                require(loop.byte_length() > 0, "fit_loop_ answered before fit")
                var cut = n_iter.find(":")
                var n_class = n_iter.copy()
                if cut > 0:
                    n_class = String(StringSlice(unsafe_from_utf8=n_iter.as_bytes()[:cut]))
                require(has_words(loop, n_class), "fit_loop_ '" + loop + "' is not n_iter_'s class '" + n_class + "'")
            finally:
                pb_free(h)
        except error:
            failures.note(_sgd_name(which), error)
    failures.raise_if_any(String("fit_loop_ before fit"))


def run_checks() raises:
    var failures = Failures()
    failures.ran = 5
    try:
        check_leave_p_out_order()
    except error:
        failures.note(String("leave_p_out_order"), error)
    try:
        check_kfold_too_many_splits()
    except error:
        failures.note(String("kfold_too_many_splits"), error)
    try:
        check_classical_mds_refusal()
    except error:
        failures.note(String("classical_mds_refusal"), error)
    try:
        check_sgd_fit_loop_after()
    except error:
        failures.note(String("sgd_fit_loop_after"), error)
    try:
        check_sgd_fit_loop_before()
    except error:
        failures.note(String("sgd_fit_loop_before"), error)
    failures.raise_if_any(String("parity_b misc"))


def test_leave_p_out_order() raises:
    check_leave_p_out_order()


def test_kfold_too_many_splits() raises:
    check_kfold_too_many_splits()


def test_classical_mds_refusal() raises:
    check_classical_mds_refusal()


def test_sgd_fit_loop_after() raises:
    check_sgd_fit_loop_after()


def test_sgd_fit_loop_before() raises:
    check_sgd_fit_loop_before()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
