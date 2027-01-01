# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_options_suite.mojo and its wrapper
# parity_b_options_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""OPTIONS ACCEPTED AND REFUSED, PROBABILITIES AND OUTPUT SHAPES (lane checks-b, 2026-12-09) of old tests with no
successor check (parity-audit-E chunks 7-8: test_scrublet test_refusals, test_umap_options, test_svc_probability,
test_xseq_device_boundary test_shapes_and_proba), driven by name (checks/native_tests/parity_b_common.mojo):

  check_scrublet_refusals   sim_doublet_ratio=0, expected_doublet_rate=1, stdev_doublet_rate=0, n_prin_comps 0 and
                            1000, n_neighbors=0, random_state=-1, threshold=NaN: each refused naming its parameter
                            (at construction or at the fit, whichever stage the schema gives it)
  check_umap_options        accepted: the metrics manhattan / cosine / chebyshev / sqeuclidean, local_connectivity
                            2.5, n_components 1 and 12, init random / pca / multi_component / tswspectral / recursive, a=1.5 with b=0.8,
                            densmap=True, output_metric='haversine'; refused with the class word:
                            output_metric='poincare' (umap-learn's distance without a gradient), dens_frac=1.5, metric='hellinger', a=1.0 alone, a=-1 with b=1,
                            init='laplacian', local_connectivity=-1, n_components=33 (ValueError)
  check_svc_probability     SVC(probability=True): predict_proba rows sum to 1 (1e-5) and exp(predict_log_proba) ==
                            predict_proba (rel 1e-5); a refit gives the same probabilities bit for bit
  check_mlp_shapes          MLPClassifier: predict_proba (n, 3) rows summing to 1 (1e-5) for three classes, (n, 2) for
                            two; MLPRegressor(max_iter=5): predict (n,) and n_iter_ == 5

Light: 30-row fixtures; serial.
"""
from std.math import nan
from checks.libm_ref import exp
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_new_refusal, pb_fit, pb_fit_codes, pb_made_fit_refusal, pb_call,
    pb_attr, f64s, same_values, has_words, shown,
)


def _counts() -> List[Float32]:
    """30 cells x 20 genes of small counts, three groups of ten with their own genes raised."""
    var x = List[Float32](length=600, fill=Float32(0.0))
    for i in range(30):  # small-loop(fixture)
        for j in range(20):  # small-loop(fixture)
            var base = Float32((i * 7 + j * 3) % 4)
            if j // 7 == i // 10:
                base += Float32(6.0)
            x[i * 20 + j] = base
    return x^


def check_scrublet_refusals() raises:
    var x = _counts()
    var failures = Failures()
    var keys: List[String] = [String("sim_doublet_ratio"), String("expected_doublet_rate"),
                              String("stdev_doublet_rate"), String("n_prin_comps"), String("n_prin_comps"),
                              String("n_neighbors"), String("random_state"), String("threshold")]
    for k in range(len(keys)):  # small-loop(eight refusals)
        failures.ran += 1
        try:
            var kw = Kw()
            if k == 0:
                kw.put_float(keys[k], 0.0)
            elif k == 1:
                kw.put_float(keys[k], 1.0)
            elif k == 2:
                kw.put_float(keys[k], 0.0)
            elif k == 3:
                kw.put_int(keys[k], 0)
            elif k == 4:
                kw.put_int(keys[k], 1000)
            elif k == 5:
                kw.put_int(keys[k], 0)
            elif k == 6:
                kw.put_int(keys[k], -1)
            else:
                kw.put_float(keys[k], nan[DType.float64]())
            var said = pb_made_fit_refusal(String("Scrublet"), kw, x, 30, 20, List[Float32]())
            require(has_words(said, keys[k]), "answered '" + said + "'")
        except error:
            failures.note(keys[k] + " case " + String(k), error)
    failures.raise_if_any(String("Scrublet refusals"))


def _umap_x() -> List[Float32]:
    var x = List[Float32](length=60, fill=Float32(0.0))
    for i in range(20):  # small-loop(fixture)
        for j in range(3):  # small-loop(fixture)
            x[i * 3 + j] = Float32((i * 5 + j * 7) % 9) * 0.5 + Float32(i // 10) * 4.0
    return x^


def check_umap_options() raises:
    var failures = Failures()
    var accepted = List[Kw]()
    var metrics: List[String] = [String("manhattan"), String("cosine"), String("chebyshev"), String("sqeuclidean")]
    for m in range(4):  # small-loop(four metrics)
        var kw = Kw()
        kw.put_text(String("metric"), metrics[m])
        accepted.append(kw^)
    var lc = Kw()
    lc.put_float(String("local_connectivity"), 2.5)
    accepted.append(lc^)
    var c1 = Kw()
    c1.put_int(String("n_components"), 1)
    accepted.append(c1^)
    var c12 = Kw()
    c12.put_int(String("n_components"), 12)
    accepted.append(c12^)
    var inits: List[String] = [String("random"), String("pca"), String("multi_component"), String("tswspectral"),
                               String("recursive")]
    for i in range(5):  # small-loop(five inits)
        var kw = Kw()
        kw.put_text(String("init"), inits[i])
        accepted.append(kw^)
    var ab = Kw()
    ab.put_float(String("a"), 1.5)
    ab.put_float(String("b"), 0.8)
    accepted.append(ab^)
    var dm = Kw()
    dm.put_bool(String("densmap"), True)
    accepted.append(dm^)
    var hv = Kw()
    hv.put_text(String("output_metric"), String("haversine"))
    accepted.append(hv^)
    for k in range(len(accepted)):  # small-loop(fifteen accepted options)
        failures.ran += 1
        var said = pb_new_refusal(String("UMAP"), accepted[k])
        if said.byte_length() > 0:
            failures.lines.append("accepted option " + String(k) + " (" + accepted[k].keys[0] + ") refused: " + said)
    var x = _umap_x()
    var refused = List[Kw]()
    var words = List[String]()
    var df = Kw()
    df.put_float(String("dens_frac"), 1.5)
    refused.append(df^)
    words.append(String("ValueError"))
    var om = Kw()
    om.put_text(String("output_metric"), String("poincare"))
    refused.append(om^)
    words.append(String("ValueError"))
    var hm = Kw()
    hm.put_text(String("metric"), String("hellinger"))
    refused.append(hm^)
    words.append(String("ValueError"))
    var a1 = Kw()
    a1.put_float(String("a"), 1.0)
    refused.append(a1^)
    words.append(String("ValueError"))
    var an = Kw()
    an.put_float(String("a"), -1.0)
    an.put_float(String("b"), 1.0)
    refused.append(an^)
    words.append(String("ValueError"))
    var ts = Kw()
    ts.put_text(String("init"), String("laplacian"))
    refused.append(ts^)
    words.append(String("ValueError"))
    var ln = Kw()
    ln.put_float(String("local_connectivity"), -1.0)
    refused.append(ln^)
    words.append(String("ValueError"))
    var c33 = Kw()
    c33.put_int(String("n_components"), 33)
    refused.append(c33^)
    words.append(String("ValueError"))
    for k in range(len(refused)):  # small-loop(eight refused options)
        failures.ran += 1
        var said = pb_made_fit_refusal(String("UMAP"), refused[k], x, 20, 3, List[Float32]())
        if not said.startswith(words[k]):
            failures.lines.append("refused option " + String(k) + " (" + refused[k].keys[0] + ") answered '" + said
                                  + "', want " + words[k])
    failures.raise_if_any(String("UMAP options"))


def _three_classes() -> List[Float32]:
    var x = List[Float32](length=60, fill=Float32(0.0))
    for i in range(30):  # small-loop(fixture)
        var c = i // 10
        x[i * 2] = Float32(c) * 3.0 + Float32((i * 7) % 5) * 0.3
        x[i * 2 + 1] = Float32((c * 2) % 3) * 2.0 + Float32((i * 3) % 4) * 0.3
    return x^


def _codes3() -> List[Int32]:
    var y = List[Int32](length=30, fill=Int32(0))
    for i in range(30):  # small-loop(fixture)
        y[i] = Int32(i // 10)
    return y^


def _rows_sum_to_one(p: List[Float64], k: Int, tol: Float64) -> Bool:
    var n = len(p) // k
    for r in range(n):  # small-loop(fixture rows)
        var total = 0.0
        for c in range(k):  # small-loop(classes)
            total += p[r * k + c]
        if abs(total - 1.0) > tol:
            return False
    return True


def _svc_proba() raises -> List[Float64]:
    var kw = Kw()
    kw.put_bool(String("probability"), True)
    kw.put_int(String("random_state"), 0)
    var h = pb_new(String("SVC"), kw)
    var out = List[Float64]()
    try:
        pb_fit_codes(h, _three_classes(), 30, 2, _codes3(), 3)
        out = f64s(pb_call(h, String("predict_proba"), _three_classes(), 30, 2)[0])
        var logp = f64s(pb_call(h, String("predict_log_proba"), _three_classes(), 30, 2)[0])
        require(len(logp) == len(out), "predict_log_proba holds " + String(len(logp)) + " values")
        for i in range(len(out)):  # small-loop(90 probabilities)
            require(abs(exp(logp[i]) - out[i]) <= 1e-5 * max(out[i], 1e-3), "exp(log proba)[" + String(i) + "] "
                    + String(exp(logp[i])) + " is not proba " + String(out[i]))
    finally:
        pb_free(h)
    return out^


def check_svc_probability() raises:
    var first = _svc_proba()
    require(len(first) == 90, "predict_proba holds " + String(len(first)) + " values, want 30 x 3")
    require(_rows_sum_to_one(first, 3, 1e-5), "predict_proba rows do not sum to 1")
    var second = _svc_proba()
    require(same_values(first, second), "a refit gives other probabilities")


def check_mlp_shapes() raises:
    var kw = Kw()
    kw.put_int(String("random_state"), 0)
    kw.put_int(String("max_iter"), 50)
    var h = pb_new(String("MLPClassifier"), kw)
    try:
        pb_fit_codes(h, _three_classes(), 30, 2, _codes3(), 3)
        var p = pb_call(h, String("predict_proba"), _three_classes(), 30, 2)
        require(p[0].rows == 30 and p[0].cols == 3, "predict_proba is (" + String(p[0].rows) + ", "
                + String(p[0].cols) + "), want (30, 3)")
        require(_rows_sum_to_one(f64s(p[0]), 3, 1e-5), "predict_proba rows do not sum to 1")
    finally:
        pb_free(h)
    var kw2 = Kw()
    kw2.put_int(String("random_state"), 0)
    kw2.put_int(String("max_iter"), 50)
    var h2 = pb_new(String("MLPClassifier"), kw2)
    try:
        var two = List[Int32](length=30, fill=Int32(0))
        for i in range(15, 30):  # small-loop(fixture)
            two[i] = 1
        pb_fit_codes(h2, _three_classes(), 30, 2, two, 2)
        var p2 = pb_call(h2, String("predict_proba"), _three_classes(), 30, 2)
        require(p2[0].rows == 30 and p2[0].cols == 2, "binary predict_proba is (" + String(p2[0].rows) + ", "
                + String(p2[0].cols) + "), want (30, 2)")
    finally:
        pb_free(h2)
    var rk = Kw()
    rk.put_int(String("random_state"), 0)
    rk.put_int(String("max_iter"), 5)
    var r = pb_new(String("MLPRegressor"), rk)
    try:
        var y = List[Float32](length=30, fill=Float32(0.0))
        for i in range(30):  # small-loop(fixture)
            y[i] = Float32(i % 7) * 0.5
        pb_fit(r, _three_classes(), 30, 2, y)
        var pred = pb_call(r, String("predict"), _three_classes(), 30, 2)
        require(pred[0].rows == 30 and pred[0].cols <= 1, "predict is not (30,)")
        var n_iter = pb_attr(r, String("n_iter_"))
        require(len(n_iter) == 1 and n_iter[0] == 5.0, "n_iter_ " + shown(n_iter) + ", want max_iter 5")
    finally:
        pb_free(r)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 4
    try:
        check_scrublet_refusals()
    except error:
        failures.note(String("scrublet_refusals"), error)
    try:
        check_umap_options()
    except error:
        failures.note(String("umap_options"), error)
    try:
        check_svc_probability()
    except error:
        failures.note(String("svc_probability"), error)
    try:
        check_mlp_shapes()
    except error:
        failures.note(String("mlp_shapes"), error)
    failures.raise_if_any(String("parity_b options"))


def test_scrublet_refusals() raises:
    check_scrublet_refusals()


def test_umap_options() raises:
    check_umap_options()


def test_svc_probability() raises:
    check_svc_probability()


def test_mlp_shapes() raises:
    check_mlp_shapes()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
