# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_svc_suite.mojo and its wrapper
# parity_b_svc_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""SVC MULTICLASS, POLY AND PROBABILITY AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_svc_multiclass.py
(ids 761-764, 768-770), test_svc_poly.py (771, 772) and test_svc_probability.py (777, 778) rows with no successor check,
driven by name with numeric labels encoded by the core (MEMBER_CLASSES_LABELS). Fixtures: four classes of 60 rows
round fixed centres (2.5 x a spread value per feature) plus unit spread noise, 5 features; poly: 300 x 4 with y =
(x0 x1 + 0.5 x2 > 0).

  check_ovo_pairs             [761] rbf gamma 0.1, ovo: decision (50, 6); column (i, j) == -(the binary SVC fitted on
                              rows of classes i and j with labels (y == j)) on the same queries, bit for bit
  check_gamma_scale           [762] gamma 'scale' = 1 / (n_features var(X)): an X of -3, -1, 1, 3 in equal numbers
                              (mean 0, variance 5 exactly) over 2 features gives gamma 0.1, so the 'scale' fit's
                              decision bytes equal the gamma=0.1 fit's
  check_layout                [764] ovo: n_support_ 4 counts summing to the support size; dual_coef_ (3, n_SV);
                              intercept_ 6; decision (n, 6); ovr with break_ties: decision (n, 4) and predict equals the
                              argmax of the ovr decision (scikit-learn's break_ties rule)
  check_linear_coef_shape     [763] kernel 'linear', C 0.5 on three classes: coef_ 3 x 5 (one row per pair)
  check_labels_and_weights    [770] text labels with class_weight 'balanced': classes_ a, b, c, d; class_weight {0: 2}
                              and a sample_weight each move dual_coef_
  check_repeat_and_save_load  [769] ovr + break_ties: repeated calls and a refit the same bytes; save / load keeps
                              dual_coef_, support_, support_vectors_, intercept_, n_support_ and the decision / predict
                              bytes
  check_precomputed_save_load [768] precomputed (integer Gram matrix), binary and three classes: save / load the same
                              decision bytes
  check_poly_repeat           [771] poly degree 3, gamma 0.25, coef0 1: a refit the same decision bytes
  check_poly_save_load        [772] poly degree 2, gamma 0.5, coef0 -0.75: the loaded model's kernel, degree, coef0
                              and decision bytes
  check_random_state_rule     [777] random_state 1 accepted without probability; probability with random_state -1
                              refused ("random_state")
  check_probability_save_load [778] probability=True: save / load keeps predict_proba's bytes
  check_ovo_save_load         four classes, ovo: save / load keeps every class pair's decision column, predict and
                              the pairs' dual_coef_ / support_ / support_vectors_ bytes (svm/archive_member_svm.mojo
                              `_slice`'s per-pair offsets)

Not written: the scikit-learn agreement halves of [763] [764] [771] (their references were fitted scikit-learn models
at test time; no stored fixture exists, and the core never imports scikit-learn); [762]'s private `_gamma` (no such
attribute: the decision bytes stand for it).

Moderate: at most 300 rows; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_labels, pb_fit_text_labels, pb_fit_labels_weighted,
    pb_made_fit_refusal, pb_call, pb_attr, pb_attr_texts, pb_param, pb_save, pb_load, f64s, det, fl, same_values,
    same_texts, shown_texts, has_words, shown, count_of,
)


def _data(n: Int, k: Int) -> List[Float32]:
    var x = List[Float32](capacity=n * 5)
    for i in range(n):  # small-loop(fixture rows)
        var c = i % k
        for j in range(5):  # small-loop(five features)
            x.append(Float32(2.5 * 2.0 * det(c * 5 + j, 55) + det(i * 5 + j, 57)))
    return x^


def _overlap_data(n: Int, k: Int) -> List[Float32]:
    """The classes OVERLAPPING (centres 2.5 det, noise 2 det: the old test's normal(2.5) centres and unit normal noise
    overlapped): points inside the margin hold dual coefficients at the bound C x weight, so a class or sample weight
    moves dual_coef_. `_data`'s classes are separated: no coefficient reaches the bound and a weight moves none."""
    var x = List[Float32](capacity=n * 5)
    for i in range(n):  # small-loop(fixture rows)
        var c = i % k
        for j in range(5):  # small-loop(five features)
            x.append(Float32(2.5 * det(c * 5 + j, 55) + 2.0 * det(i * 5 + j, 57)))
    return x^


def _labels(n: Int, k: Int) -> List[Float32]:
    var y = List[Float32](capacity=n)
    for i in range(n):  # small-loop(fixture rows)
        y.append(Float32(i % k))
    return y^


def _svc(kw: Kw, x: List[Float32], rows: Int, cols: Int, y: List[Float32]) raises -> Int:
    var h = pb_new(String("SVC"), kw)
    try:
        pb_fit_labels(h, x, rows, cols, y, 1)
    except error:
        pb_free(h)
        raise error^
    return h


def _rbf(shape: String) -> Kw:
    var kw = Kw()
    kw.put_text(String("kernel"), String("rbf"))
    kw.put_float(String("gamma"), 0.1)
    if shape.byte_length() > 0:
        kw.put_text(String("decision_function_shape"), shape)
    return kw^


def check_ovo_pairs() raises:
    var x = _data(240, 4)
    var y = _labels(240, 4)
    var m = _svc(_rbf(String("ovo")), x, 240, 5, y)
    try:
        var q = List[Float32](capacity=250)
        for i in range(250):  # small-loop(50 query rows)
            q.append(x[i])
        var ovo = f64s(pb_call(m, String("decision_function"), q, 50, 5)[0])
        require(len(ovo) == 300, "the ovo decision is not 50 x 6")
        var col = 0
        for i in range(4):  # small-loop(six pairs)
            for j in range(i + 1, 4):
                var px = List[Float32]()
                var py = List[Float32]()
                for r in range(240):  # small-loop(240 rows)
                    if Int(y[r]) == i or Int(y[r]) == j:
                        for f in range(5):
                            px.append(x[r * 5 + f])
                        py.append(Float32(1.0) if Int(y[r]) == j else Float32(0.0))
                var b = _svc(_rbf(String("")), px, len(py), 5, py)
                try:
                    var d = f64s(pb_call(b, String("decision_function"), q, 50, 5)[0])
                    for r in range(50):  # small-loop(50 queries)
                        require(Float32(ovo[r * 6 + col]) == Float32(-d[r]), "pair (" + String(i) + ", " + String(j)
                                + ") row " + String(r) + " is not -(the binary decision)")
                finally:
                    pb_free(b)
                col += 1
    finally:
        pb_free(m)


def check_gamma_scale() raises:
    var values: List[Float32] = [-3.0, -1.0, 1.0, 3.0]
    var x = List[Float32](capacity=80)
    var y = List[Float32](capacity=40)
    for i in range(40):  # small-loop(40 rows)
        x.append(values[i % 4])
        x.append(values[(i // 4 + i) % 4])
        y.append(Float32(1.0) if x[i * 2] + x[i * 2 + 1] > 0.0 else Float32(0.0))
    var s_kw = Kw()
    s_kw.put_text(String("gamma"), String("scale"))
    var g_kw = Kw()
    g_kw.put_float(String("gamma"), 0.1)
    var s = _svc(s_kw, x, 40, 2, y)
    var g = _svc(g_kw, x, 40, 2, y)
    try:
        require(same_values(f64s(pb_call(s, String("decision_function"), x, 40, 2)[0]),
                            f64s(pb_call(g, String("decision_function"), x, 40, 2)[0])),
                "gamma 'scale' is not 1 / (2 * 5) on X of variance 5")
    finally:
        pb_free(s)
        pb_free(g)


def check_layout() raises:
    var x = _data(240, 4)
    var y = _labels(240, 4)
    var kw = _rbf(String("ovo"))
    kw.put_float(String("tol"), 1e-4)
    var m = _svc(kw, x, 240, 5, y)
    try:
        var ns = pb_attr(m, String("n_support_"))
        require(len(ns) == 4, "n_support_ is not 4 counts")
        var total = 0.0
        for i in range(4):  # small-loop(four classes)
            total += ns[i]
        require(len(pb_attr(m, String("dual_coef_"))) == 3 * Int(total), "dual_coef_ is not (3, n_SV)")
        require(len(pb_attr(m, String("intercept_"))) == 6, "intercept_ is not 6 long")
        require(count_of(pb_call(m, String("decision_function"), x, 240, 5)[0]) == 240 * 6, "ovo decision shape")
    finally:
        pb_free(m)
    var t_kw = _rbf(String("ovr"))
    t_kw.put_float(String("tol"), 1e-4)
    t_kw.put_bool(String("break_ties"), True)
    var t = _svc(t_kw, x, 240, 5, y)
    try:
        var d = f64s(pb_call(t, String("decision_function"), x, 240, 5)[0])
        require(len(d) == 960, "ovr decision is not 240 x 4")
        var p = f64s(pb_call(t, String("predict"), x, 240, 5)[0])
        for r in range(240):  # small-loop(240 rows)
            var best = 0
            for c in range(1, 4):
                if d[r * 4 + c] > d[r * 4 + best]:
                    best = c
            require(p[r] == Float64(best), "break_ties predict is not the ovr argmax at " + String(r))
    finally:
        pb_free(t)


def check_linear_coef_shape() raises:
    var x = _data(240, 3)
    var kw = Kw()
    kw.put_text(String("kernel"), String("linear"))
    kw.put_float(String("C"), 0.5)
    kw.put_float(String("tol"), 1e-4)
    var m = _svc(kw, x, 240, 5, _labels(240, 3))
    try:
        require(len(pb_attr(m, String("coef_"))) == 15, "coef_ is not 3 x 5")
    finally:
        pb_free(m)


def check_labels_and_weights() raises:
    var x = _data(240, 4)
    var y = _labels(240, 4)
    var names: List[String] = ["a", "b", "c", "d"]
    var text = List[String](capacity=240)
    for i in range(240):  # small-loop(240 rows)
        text.append(names[i % 4])
    var bkw = Kw()
    bkw.put_text(String("class_weight"), String("balanced"))
    var m = pb_new(String("SVC"), bkw)
    try:
        pb_fit_text_labels(m, x, 240, 5, text)
        require(same_texts(pb_attr_texts(m, String("classes_")), names), "classes_ " +
                shown_texts(pb_attr_texts(m, String("classes_"))))
    finally:
        pb_free(m)
    var ckw = Kw()
    var no_names = List[String]()
    ckw.put_dict(String("class_weight"), no_names, fl(0.0, 2.0))
    x = _overlap_data(240, 4)
    var n = _svc(ckw, x, 240, 5, y)
    var s = _svc(Kw(), x, 240, 5, y)
    var s2 = pb_new0(String("SVC"))
    try:
        var w = List[Float32](capacity=240)
        for i in range(240):  # small-loop(240 rows)
            w.append(Float32(0.5 + 0.5 * Float64(i % 3)))
        var yt = List[String](capacity=240)
        for i in range(240):  # small-loop(240 rows)
            yt.append(String(i % 4))
        pb_fit_labels_weighted(s2, x, 240, 5, yt, w)
        var base = pb_attr(s, String("dual_coef_"))
        require(not same_values(pb_attr(n, String("dual_coef_")), base), "class_weight {0: 2} left dual_coef_")
        require(not same_values(pb_attr(s2, String("dual_coef_")), base), "sample_weight left dual_coef_")
    finally:
        pb_free(n)
        pb_free(s)
        pb_free(s2)


def check_repeat_and_save_load() raises:
    var x = _data(240, 4)
    var y = _labels(240, 4)
    var kw = Kw()
    kw.put_text(String("decision_function_shape"), String("ovr"))
    kw.put_bool(String("break_ties"), True)
    var m = _svc(kw, x, 240, 5, y)
    var m2 = _svc(kw, x, 240, 5, y)
    var back = 0
    try:
        var d = f64s(pb_call(m, String("decision_function"), x, 240, 5)[0])
        var p = f64s(pb_call(m, String("predict"), x, 240, 5)[0])
        require(same_values(f64s(pb_call(m, String("decision_function"), x, 240, 5)[0]), d), "a repeated decision")
        require(same_values(f64s(pb_call(m, String("predict"), x, 240, 5)[0]), p), "a repeated predict")
        require(same_values(pb_attr(m2, String("dual_coef_")), pb_attr(m, String("dual_coef_"))), "a refit")
        back = pb_load(pb_save(m))
        var names: List[String] = ["dual_coef_", "support_", "support_vectors_", "intercept_", "n_support_"]
        for k in range(5):  # small-loop(five fields)
            require(same_values(pb_attr(back, names[k]), pb_attr(m, names[k])), names[k] + " changed by save / load")
        require(same_values(f64s(pb_call(back, String("decision_function"), x, 240, 5)[0]), d), "loaded decision")
        require(same_values(f64s(pb_call(back, String("predict"), x, 240, 5)[0]), p), "loaded predict")
    finally:
        pb_free(m)
        pb_free(m2)
        if back != 0:
            pb_free(back)


def check_precomputed_save_load() raises:
    var a = List[Float32](capacity=480)
    for i in range(120):  # small-loop(120 rows)
        for j in range(4):  # small-loop(four features)
            a.append(Float32((i * 7 + j * 3) % 7 - 3 + 2 * (i % 3)))
    var gram = List[Float32](capacity=120 * 120)
    for i in range(120):  # small-loop(120 x 120 integer products)
        for j in range(120):
            var s = 0
            for f in range(4):
                s += Int(a[i * 4 + f]) * Int(a[j * 4 + f])
            gram.append(Float32(s))
    for form in range(2):  # small-loop(binary, three classes)
        var y = List[Float32](capacity=120)
        for i in range(120):  # small-loop(120 rows)
            var c = i % 3
            y.append(Float32(1.0 if c > 0 else 0.0) if form == 0 else Float32(c))
        var kw = Kw()
        kw.put_text(String("kernel"), String("precomputed"))
        kw.put_float(String("C"), 0.01)
        var m = _svc(kw, gram, 120, 120, y)
        var back = 0
        try:
            back = pb_load(pb_save(m))
            require(same_values(f64s(pb_call(back, String("decision_function"), gram, 120, 120)[0]),
                                f64s(pb_call(m, String("decision_function"), gram, 120, 120)[0])),
                    "the loaded precomputed decision differs (form " + String(form) + ")")
        finally:
            pb_free(m)
            if back != 0:
                pb_free(back)


def _poly_fixture() -> List[Float32]:
    var x = List[Float32](capacity=1200)
    for i in range(1200):  # small-loop(300 x 4)
        x.append(Float32(det(i, 11)))
    return x^


def _poly_y(x: List[Float32]) -> List[Float32]:
    var y = List[Float32](capacity=300)
    for i in range(300):  # small-loop(300 rows)
        y.append(Float32(1.0) if x[i * 4] * x[i * 4 + 1] + 0.5 * x[i * 4 + 2] > 0.0 else Float32(0.0))
    return y^


def _poly_kw(degree: Int, gamma: Float64, coef0: Float64) -> Kw:
    var kw = Kw()
    kw.put_float(String("C"), 1.0)
    kw.put_text(String("kernel"), String("poly"))
    kw.put_int(String("degree"), degree)
    kw.put_float(String("gamma"), gamma)
    kw.put_float(String("coef0"), coef0)
    return kw^


def check_poly_repeat() raises:
    var x = _poly_fixture()
    var y = _poly_y(x)
    var kw = _poly_kw(3, 0.25, 1.0)
    kw.put_int(String("max_iter"), -1)
    var a = _svc(kw, x, 300, 4, y)
    var b = _svc(kw, x, 300, 4, y)
    try:
        require(same_values(f64s(pb_call(a, String("decision_function"), x, 300, 4)[0]),
                            f64s(pb_call(b, String("decision_function"), x, 300, 4)[0])), "a poly refit differs")
    finally:
        pb_free(a)
        pb_free(b)


def check_poly_save_load() raises:
    var x = _poly_fixture()
    var m = _svc(_poly_kw(2, 0.5, -0.75), x, 300, 4, _poly_y(x))
    var back = 0
    try:
        back = pb_load(pb_save(m))
        require(pb_param(back, String("kernel")).text == "poly", "kernel is not 'poly' after load")
        require(pb_param(back, String("degree")).number == 2.0, "degree is not 2 after load")
        require(pb_param(back, String("coef0")).number == -0.75, "coef0 is not -0.75 after load")
        require(same_values(f64s(pb_call(back, String("decision_function"), x, 300, 4)[0]),
                            f64s(pb_call(m, String("decision_function"), x, 300, 4)[0])), "the loaded decision")
    finally:
        pb_free(m)
        if back != 0:
            pb_free(back)


def check_random_state_rule() raises:
    var kw = Kw()
    kw.put_int(String("random_state"), 1)
    var h = pb_new(String("SVC"), kw)
    try:
        require(pb_param(h, String("random_state")).number == 1.0, "random_state 1 not read back")
    finally:
        pb_free(h)
    var bad = Kw()
    bad.put_bool(String("probability"), True)
    bad.put_int(String("random_state"), -1)
    var two: List[Float32] = [0.0, 1.0]
    var y: List[Float32] = [0.0, 1.0]
    var said = String("")
    var m = 0
    try:
        m = pb_new(String("SVC"), bad)
        pb_fit_labels(m, two, 2, 1, y, 1)
    except error:
        said = String(error)
    if m != 0:
        pb_free(m)
    require(has_words(said, "random_state"), "probability with random_state -1: '" + said + "'")


def check_probability_save_load() raises:
    var x = _data(180, 3)
    var kw = _rbf(String(""))
    kw.put_bool(String("probability"), True)
    var m = _svc(kw, x, 180, 5, _labels(180, 3))
    var back = 0
    try:
        back = pb_load(pb_save(m))
        require(same_values(f64s(pb_call(back, String("predict_proba"), x, 180, 5)[0]),
                            f64s(pb_call(m, String("predict_proba"), x, 180, 5)[0])),
                "the loaded predict_proba differs")
    finally:
        pb_free(m)
        if back != 0:
            pb_free(back)


def check_ovo_save_load() raises:
    """Four classes, ovo (lane w21-audit, after svm/archive_member_svm.mojo:277): the loaded model's decision in every
    one of the six class-pair columns, its predict and every pair's dual coefficients, support indices and support
    vectors the fitted model's bytes. The joined pair members are sliced per pair at load: a pair read at another
    offset changes its column here (the ovr form of check_repeat_and_save_load mixes the pairs into four columns)."""
    var x = _data(240, 4)
    var m = _svc(_rbf(String("ovo")), x, 240, 5, _labels(240, 4))
    var back = 0
    try:
        back = pb_load(pb_save(m))
        var names: List[String] = ["dual_coef_", "support_", "support_vectors_", "intercept_", "n_support_"]
        for k in range(5):  # small-loop(five fields)
            require(same_values(pb_attr(back, names[k]), pb_attr(m, names[k])), names[k] + " changed by save / load")
        var d = f64s(pb_call(m, String("decision_function"), x, 240, 5)[0])
        var e = f64s(pb_call(back, String("decision_function"), x, 240, 5)[0])
        require(len(d) == 240 * 6 and len(e) == len(d), "the ovo decision is not 240 x 6")
        for col in range(6):  # small-loop(the six class pairs)
            for r in range(240):  # small-loop(240 rows)
                require(e[r * 6 + col] == d[r * 6 + col], "pair column " + String(col) + " row " + String(r)
                        + " differs after save / load")
        require(same_values(f64s(pb_call(back, String("predict"), x, 240, 5)[0]),
                            f64s(pb_call(m, String("predict"), x, 240, 5)[0])), "the loaded ovo predict differs")
    finally:
        pb_free(m)
        if back != 0:
            pb_free(back)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 12
    try:
        check_ovo_pairs()
    except error:
        failures.note(String("ovo_pairs"), error)
    try:
        check_gamma_scale()
    except error:
        failures.note(String("gamma_scale"), error)
    try:
        check_layout()
    except error:
        failures.note(String("layout"), error)
    try:
        check_linear_coef_shape()
    except error:
        failures.note(String("linear_coef_shape"), error)
    try:
        check_labels_and_weights()
    except error:
        failures.note(String("labels_and_weights"), error)
    try:
        check_repeat_and_save_load()
    except error:
        failures.note(String("repeat_and_save_load"), error)
    try:
        check_precomputed_save_load()
    except error:
        failures.note(String("precomputed_save_load"), error)
    try:
        check_poly_repeat()
    except error:
        failures.note(String("poly_repeat"), error)
    try:
        check_poly_save_load()
    except error:
        failures.note(String("poly_save_load"), error)
    try:
        check_random_state_rule()
    except error:
        failures.note(String("random_state_rule"), error)
    try:
        check_probability_save_load()
    except error:
        failures.note(String("probability_save_load"), error)
    try:
        check_ovo_save_load()
    except error:
        failures.note(String("ovo_save_load"), error)
    failures.raise_if_any(String("parity_b svc"))


def test_ovo_pairs() raises:
    check_ovo_pairs()


def test_gamma_scale() raises:
    check_gamma_scale()


def test_layout() raises:
    check_layout()


def test_linear_coef_shape() raises:
    check_linear_coef_shape()


def test_labels_and_weights() raises:
    check_labels_and_weights()


def test_repeat_and_save_load() raises:
    check_repeat_and_save_load()


def test_precomputed_save_load() raises:
    check_precomputed_save_load()


def test_poly_repeat() raises:
    check_poly_repeat()


def test_poly_save_load() raises:
    check_poly_save_load()


def test_random_state_rule() raises:
    check_random_state_rule()


def test_probability_save_load() raises:
    check_probability_save_load()


def test_ovo_save_load() raises:
    check_ovo_save_load()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
