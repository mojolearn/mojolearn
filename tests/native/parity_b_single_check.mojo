# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_single_suite.mojo and its wrapper
# parity_b_single_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""SCRUBLET AND THE SPECTRAL ESTIMATORS AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_scrublet.py
(ids 486-490, 493, 494), test_spectral_embedding.py (697, 698, 701) and test_spectral_predict.py (707, 708) rows with no
successor check, driven by name. The kernels' exact values are checks/native_tests/x_prep_scrublet_check.mojo,
spectral_native.mojo and spectral_prediction_*; these are the estimators' attributes, forms and refusals.

Scrublet (counts: 240 cells x 30 genes, three cell types each with its own block of ten genes raised by 6 over a
fixed 0..2 background; n_prin_comps 8, threshold 0.25):
  check_scrublet_shapes        [488] doublet_scores_, doublet_errors_, z_scores_, predicted_doublets_ 240 each;
                               doublet_scores_sim_ and doublet_errors_sim_ 480 (sim_doublet_ratio 2); doublet_parents_
                               480 x 2 in 0 .. 239; calls in {0, 1} and = scores > 0.25; threshold_ 0.25;
                               n_neighbors_ = round(0.5 sqrt 240) = 8; n_features_in_ 30; detected_doublet_rate_ the
                               calls' mean
  check_scrublet_sim_higher    [494] the simulated doublets' median score is above the observed cells'
  check_scrublet_csr_twin      [486] a CSR fit gives the dense fit's scores and parents, bit for bit
  check_scrublet_seed          [493] random_state 3 twice the same scores; 4 other parents
  check_scrublet_fit_predict   [487] fit_predict == predicted_doublets_ of fit
  check_scrublet_gene_mask     [489] gene_mask of the first 20 genes with log_transform: 240 scores
  check_scrublet_mask_refusals [490] a mask one gene long ("gene_mask"); an all-False mask ("no gene") (the int64 mask's
                               TypeError is a numpy dtype at the adapter: no core form)
Spectral:
  check_embedding_eigen_tol    [697] eigen_tol 1e-5 and 'auto' give the default's bytes; 1e-2 finite; the same for
                               affinity='precomputed' on an 80-point affinity
  check_embedding_shape_repeat [698] fit_transform (150, 2) finite, == embedding_, n_neighbors_ 15; a second fit the
                               same bytes
  check_embedding_refusals     [701] twelve options refused naming "mojolearn SpectralEmbedding"
  check_predict_nearest        [707] SpectralClustering(3, n_neighbors 8, prediction_data): eigenvalues_ 3,
                               eigenvectors_ 120 x 3, degrees_ 120, centroids_ 3 x 3, none on a default fit; predict
                               120 labels; save / load predicts the same bytes; refusals: predict without prediction
                               data (AttributeError "has no attribute 'predict'"), before fit ("not fitted"), a 1-column query ("features"), a
                               NaN query ("NaN"), an unknown affinity
  check_predict_precomputed    [708] precomputed affinity: predict 120 labels; save / load the same bytes; a 50-column
                               affinity refused ("(n_new, 120)"); a negative ("negative") and a non-finite
                               ("non-finite") affinity refused

Not written: [709] `SpectralClustering in __all__` (a Python module listing); [707] the float64 query (a dtype the
adapter casts) and the hand-edited fitted eigenvalue (no attribute write).

Moderate: 240 x 30 and 150-point fixtures; serial.
"""
from std.math import isfinite, nan, inf
from checks.libm_ref import sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, Sparse, pb_new, pb_new0, pb_free, pb_fit, pb_fit_sparse, pb_fit_predict, pb_fit_transform,
    pb_made_fit_refusal, pb_call, pb_call_refusal, pb_attr, pb_attr_refusal, pb_save, pb_load, f64s, det, fl,
    same_values, has_words, shown, count_of,
)


# ---- Scrublet [486]-[490] [493] [494]

def _counts() -> List[Float32]:
    var c = List[Float32](capacity=240 * 30)
    for i in range(240):  # small-loop(240 cells)
        for g in range(30):  # small-loop(30 genes)
            var v = Float32((i * 7 + g * 3 + (i * g) % 5) % 3)
            if g // 10 == i % 3:
                v += 6.0
            c.append(v)
    return c^


def _scrublet_kw() -> Kw:
    var kw = Kw()
    kw.put_int(String("n_prin_comps"), 8)
    kw.put_float(String("threshold"), 0.25)
    return kw^


def _median(v: List[Float64]) -> Float64:
    var s = v.copy()
    for i in range(len(s)):  # small-loop(insertion sort of a check's values)
        var j = i
        while j > 0 and s[j - 1] > s[j]:
            var t = s[j]
            s[j] = s[j - 1]
            s[j - 1] = t
            j -= 1
    var n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def check_scrublet_shapes() raises:
    var h = pb_new(String("Scrublet"), _scrublet_kw())
    try:
        pb_fit(h, _counts(), 240, 30, List[Float32]())
        var names: List[String] = ["doublet_scores_", "doublet_errors_", "z_scores_", "predicted_doublets_"]
        for k in range(4):  # small-loop(four arrays)
            require(len(pb_attr(h, names[k])) == 240, names[k] + " is not 240 long")
        require(len(pb_attr(h, String("doublet_scores_sim_"))) == 480, "doublet_scores_sim_ is not 480 long")
        require(len(pb_attr(h, String("doublet_errors_sim_"))) == 480, "doublet_errors_sim_ is not 480 long")
        var parents = pb_attr(h, String("doublet_parents_"))
        require(len(parents) == 960, "doublet_parents_ is not 480 x 2")
        for i in range(960):  # small-loop(960 parents)
            require(parents[i] >= 0.0 and parents[i] < 240.0, "a parent outside 0 .. 239")
        var scores = pb_attr(h, String("doublet_scores_"))
        var calls = pb_attr(h, String("predicted_doublets_"))
        var called = 0.0
        for i in range(240):  # small-loop(240 cells)
            require(calls[i] == 0.0 or calls[i] == 1.0, "a call outside {0, 1}")
            var want = 1.0 if Float32(scores[i]) > Float32(0.25) else 0.0
            require(calls[i] == want, "call " + String(i) + " is not score > 0.25")
            called += calls[i]
        require(abs(pb_attr(h, String("threshold_"))[0] - 0.25) <= 1e-7, "threshold_ is not 0.25")
        require(pb_attr(h, String("n_neighbors_"))[0] == Float64(Int(0.5 * sqrt(240.0) + 0.5)), "n_neighbors_")
        require(pb_attr(h, String("n_features_in_"))[0] == 30.0, "n_features_in_ is not 30")
        require(abs(pb_attr(h, String("detected_doublet_rate_"))[0] - called / 240.0) <= 1e-6,
                "detected_doublet_rate_ is not the calls' mean")
    finally:
        pb_free(h)


def check_scrublet_sim_higher() raises:
    var h = pb_new(String("Scrublet"), _scrublet_kw())
    try:
        pb_fit(h, _counts(), 240, 30, List[Float32]())
        var sim = _median(pb_attr(h, String("doublet_scores_sim_")))
        var obs = _median(pb_attr(h, String("doublet_scores_")))
        require(sim > obs, "simulated median " + String(sim) + " is not above observed " + String(obs))
    finally:
        pb_free(h)


def check_scrublet_csr_twin() raises:
    var a = pb_new(String("Scrublet"), _scrublet_kw())
    var b = pb_new(String("Scrublet"), _scrublet_kw())
    try:
        pb_fit(a, _counts(), 240, 30, List[Float32]())
        var csr = Sparse(_counts(), 240, 30, False)
        pb_fit_sparse(b, csr, List[Float32](), List[Int32](), 0)
        require(same_values(pb_attr(b, String("doublet_scores_")), pb_attr(a, String("doublet_scores_"))),
                "the CSR fit's scores differ")
        require(same_values(pb_attr(b, String("doublet_parents_")), pb_attr(a, String("doublet_parents_"))),
                "the CSR fit's parents differ")
    finally:
        pb_free(a)
        pb_free(b)


def _seeded(seed: Int) raises -> Int:
    var kw = _scrublet_kw()
    kw.put_int(String("random_state"), seed)
    var h = pb_new(String("Scrublet"), kw)
    try:
        pb_fit(h, _counts(), 240, 30, List[Float32]())
    except error:
        pb_free(h)
        raise error^
    return h


def check_scrublet_seed() raises:
    var a = _seeded(3)
    var b = _seeded(3)
    var c = _seeded(4)
    try:
        require(same_values(pb_attr(a, String("doublet_scores_")), pb_attr(b, String("doublet_scores_"))),
                "random_state 3 twice differs")
        require(not same_values(pb_attr(a, String("doublet_parents_")), pb_attr(c, String("doublet_parents_"))),
                "random_state 4 drew random_state 3's parents")
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(c)


def check_scrublet_fit_predict() raises:
    var a = pb_new(String("Scrublet"), _scrublet_kw())
    var b = pb_new(String("Scrublet"), _scrublet_kw())
    try:
        var calls = pb_fit_predict(a, _counts(), 240, 30, List[Float32]())
        pb_fit(b, _counts(), 240, 30, List[Float32]())
        require(same_values(calls, pb_attr(b, String("predicted_doublets_"))), "fit_predict is not the fit's calls")
    finally:
        pb_free(a)
        pb_free(b)


def _mask(n: Int, first: Int) -> List[Float64]:
    var m = List[Float64](length=n, fill=0.0)
    for g in range(first):  # small-loop(the kept genes)
        m[g] = 1.0
    return m^


def check_scrublet_gene_mask() raises:
    var kw = Kw()
    kw.put_int(String("n_prin_comps"), 5)
    kw.put_float(String("threshold"), 0.25)
    kw.put_array(String("gene_mask"), _mask(30, 20), 0)
    kw.put_bool(String("log_transform"), True)
    var h = pb_new(String("Scrublet"), kw)
    try:
        pb_fit(h, _counts(), 240, 30, List[Float32]())
        require(len(pb_attr(h, String("doublet_scores_"))) == 240, "doublet_scores_ is not 240 long")
    finally:
        pb_free(h)


def check_scrublet_mask_refusals() raises:
    var long_kw = Kw()
    long_kw.put_array(String("gene_mask"), _mask(31, 31), 0)
    var said = pb_made_fit_refusal(String("Scrublet"), long_kw, _counts(), 240, 30, List[Float32]())
    require(has_words(said, "gene_mask"), "a 31-gene mask: '" + said + "'")
    var none_kw = Kw()
    none_kw.put_array(String("gene_mask"), _mask(30, 0), 0)
    var said2 = pb_made_fit_refusal(String("Scrublet"), none_kw, _counts(), 240, 30, List[Float32]())
    require(has_words(said2, "no gene"), "an all-False mask: '" + said2 + "'")


# ---- SpectralEmbedding [697] [698] [701]

def _blobs(n: Int) -> List[Float32]:
    var centres: List[Float64] = [0.0, 0.0, 8.0, 0.0, 0.0, 8.0]
    var x = List[Float32](capacity=n * 2)
    for i in range(n):  # small-loop(fixture rows)
        var c = i % 3
        for j in range(2):  # small-loop(two features)
            x.append(Float32(centres[c * 2 + j] + 0.7 * det(i * 2 + j, 9)))
    return x^


def _affinity(q: List[Float32], nq: Int, p: List[Float32], np_: Int) -> List[Float32]:
    """1 / (1 + d2) under the median of p's own squared distances, else 0 (the old `_affinity`)."""
    var own = List[Float64](capacity=np_ * np_)
    for i in range(np_):  # small-loop(fixture pairs)
        for j in range(np_):
            var d = 0.0
            for f in range(2):
                d += (Float64(p[i * 2 + f]) - Float64(p[j * 2 + f])) ** 2
            own.append(d)
    var t = _median(own)
    var a = List[Float32](capacity=nq * np_)
    for i in range(nq):  # small-loop(fixture pairs)
        for j in range(np_):
            var d = 0.0
            for f in range(2):
                d += (Float64(q[i * 2 + f]) - Float64(p[j * 2 + f])) ** 2
            a.append(Float32(1.0 / (1.0 + d)) if d < t else Float32(0.0))
    return a^


def _embed(kw: Kw, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:
    var h = pb_new(String("SpectralEmbedding"), kw)
    var got = List[Float64]()
    try:
        got = pb_fit_transform(h, x, rows, cols, List[Float32](), 2)
    finally:
        pb_free(h)
    return got^


def _se_kw(precomputed: Bool) -> Kw:
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    kw.put_int(String("random_state"), 5)
    if precomputed:
        kw.put_text(String("affinity"), String("precomputed"))
    return kw^


def check_embedding_eigen_tol() raises:
    var x = _blobs(150)
    var base = _embed(_se_kw(False), x, 150, 2)
    var tight = _se_kw(False)
    tight.put_float(String("eigen_tol"), 1e-5)
    require(same_values(_embed(tight, x, 150, 2), base), "eigen_tol 1e-5 is not the default's bytes")
    var auto = _se_kw(False)
    auto.put_text(String("eigen_tol"), String("auto"))
    require(same_values(_embed(auto, x, 150, 2), base), "eigen_tol 'auto' is not the default's bytes")
    var loose = _se_kw(False)
    loose.put_float(String("eigen_tol"), 1e-2)
    var l = _embed(loose, x, 150, 2)
    for i in range(len(l)):  # small-loop(300 values)
        require(isfinite(l[i]), "eigen_tol 1e-2 gave a non-finite value")
    var head = List[Float32](capacity=160)
    for i in range(160):  # small-loop(80 points)
        head.append(x[i])
    var a = _affinity(head, 80, head, 80)
    var g = _embed(_se_kw(True), a, 80, 80)
    var g5_kw = _se_kw(True)
    g5_kw.put_float(String("eigen_tol"), 1e-5)
    require(same_values(_embed(g5_kw, a, 80, 80), g), "precomputed eigen_tol 1e-5 is not the default's bytes")


def check_embedding_shape_repeat() raises:
    var x = _blobs(150)
    var h = pb_new(String("SpectralEmbedding"), _se_kw(False))
    try:
        var out = pb_fit_transform(h, x, 150, 2, List[Float32](), 2)
        require(len(out) == 300, "fit_transform is not 150 x 2")
        for i in range(300):  # small-loop(300 values)
            require(isfinite(out[i]), "a non-finite embedding value")
        require(same_values(pb_attr(h, String("embedding_")), out), "fit_transform is not embedding_")
        require(pb_attr(h, String("n_neighbors_"))[0] == 15.0, "n_neighbors_ is not 15")
        require(same_values(_embed(_se_kw(False), x, 150, 2), out), "a second fit gave other bytes")
    finally:
        pb_free(h)


def check_embedding_refusals() raises:
    var x: List[Float32] = [0.0, 1.0, 1.0, 0.0, 0.5, 0.5]
    var failures = Failures()
    failures.ran = 12
    for which in range(12):  # small-loop(twelve options)
        var kw = Kw()
        if which == 0:
            kw.put_text(String("affinity"), String("cosine"))
        elif which == 1:
            kw.put_float(String("gamma"), 1.0)
        elif which == 2:
            kw.put_text(String("eigen_solver"), String("dense"))
        elif which == 3:
            kw.put_text(String("eigen_solver"), String("arpack"))
        elif which == 4:
            kw.put_text(String("eigen_solver"), String("lobpcg"))
        elif which == 5:
            kw.put_text(String("eigen_solver"), String("amg"))
        elif which == 6:
            kw.put_float(String("eigen_tol"), 0.0)
        elif which == 7:
            kw.put_float(String("eigen_tol"), -1e-3)
        elif which == 8:
            kw.put_text(String("eigen_tol"), String("tight"))
        elif which == 9:
            kw.put_int(String("n_components"), 0)
        elif which == 10:
            kw.put_int(String("n_neighbors"), 0)
        else:
            kw.put_int(String("random_state"), -1)
        try:
            var said = pb_made_fit_refusal(String("SpectralEmbedding"), kw, x, 3, 2, List[Float32]())
            require(has_words(said, "mojolearn SpectralEmbedding"), "'" + said + "'")
        except error:
            failures.note(kw.keys[0], error)
    failures.raise_if_any(String("SpectralEmbedding refusals"))


# ---- SpectralClustering.predict [707] [708]

def _sc_kw(prediction_data: Bool, precomputed: Bool) -> Kw:
    var kw = Kw()
    kw.put_int(String("n_clusters"), 3)
    kw.put_int(String("random_state"), 3)
    if precomputed:
        kw.put_text(String("affinity"), String("precomputed"))
    else:
        kw.put_text(String("affinity"), String("nearest_neighbors"))  # lane w520-s3: the default is scikit-learn's 'rbf'
        kw.put_int(String("n_neighbors"), 8)
    if prediction_data:
        kw.put_bool(String("prediction_data"), True)
    return kw^


def _refusal_words(h: Int, x: List[Float32], rows: Int, cols: Int) raises -> String:
    return pb_call_refusal(h, String("predict"), x, rows, cols)


def check_predict_nearest() raises:
    var x = _blobs(120)
    var plain = pb_new(String("SpectralClustering"), _sc_kw(False, False))
    var m = pb_new(String("SpectralClustering"), _sc_kw(True, False))
    var loaded = 0
    try:
        pb_fit(plain, x, 120, 2, List[Float32]())
        pb_fit(m, x, 120, 2, List[Float32]())
        var unset = pb_attr_refusal(plain, String("eigenvalues_"))
        if unset.byte_length() == 0:
            require(len(pb_attr(plain, String("eigenvalues_"))) == 0, "a default fit stored prediction data")
        require(len(pb_attr(m, String("eigenvalues_"))) == 3, "eigenvalues_ is not 3 long")
        require(len(pb_attr(m, String("eigenvectors_"))) == 360, "eigenvectors_ is not 120 x 3")
        require(len(pb_attr(m, String("degrees_"))) == 120, "degrees_ is not 120 long")
        require(len(pb_attr(m, String("centroids_"))) == 9, "centroids_ is not 3 x 3")
        var p = f64s(pb_call(m, String("predict"), x, 120, 2)[0])
        require(len(p) == 120, "predict holds " + String(len(p)))
        loaded = pb_load(pb_save(m))
        require(same_values(f64s(pb_call(loaded, String("predict"), x, 120, 2)[0]), p),
                "the loaded model predicts other labels")
        # predict exists only with prediction_data (core/schema/spectral.json available_when, the public class's
        # @available_if): Python's AttributeError, not the old door's "prediction_data=True" words
        var no_data = _refusal_words(plain, x, 120, 2)
        require(has_words(no_data, "AttributeError") and has_words(no_data, "has no attribute 'predict'"),
                "predict without prediction data: '" + no_data + "'")
        var narrow = List[Float32](capacity=120)
        for i in range(120):  # small-loop(120 rows)
            narrow.append(x[i * 2])
        require(has_words(_refusal_words(m, narrow, 120, 1), "features"), "a 1-column query")
        var with_nan: List[Float32] = [x[0], x[1], nan[DType.float32](), x[3], x[4], x[5]]
        require(has_words(_refusal_words(m, with_nan, 3, 2), "NaN"), "a NaN query")
    finally:
        pb_free(plain)
        pb_free(m)
        if loaded != 0:
            pb_free(loaded)
    # predict before fit on a model that HAS predict (prediction_data=True): not fitted. A default SpectralClustering
    # has no predict at all (the AttributeError above, fitted or not), so the old SpectralClustering().predict row is
    # asked of the prediction_data model here
    var u = pb_new(String("SpectralClustering"), _sc_kw(True, False))
    try:
        require(has_words(_refusal_words(u, x, 120, 2), "not fitted"), "predict before fit")
    finally:
        pb_free(u)
    var bad = Kw()
    bad.put_text(String("affinity"), String("unknown"))
    require(pb_made_fit_refusal(String("SpectralClustering"), bad, x, 120, 2, List[Float32]()).byte_length() > 0,
            "affinity 'unknown' fitted")


def check_predict_precomputed() raises:
    var x = _blobs(120)
    var a = _affinity(x, 120, x, 120)
    var m = pb_new(String("SpectralClustering"), _sc_kw(True, True))
    var loaded = 0
    try:
        pb_fit(m, a, 120, 120, List[Float32]())
        var p = f64s(pb_call(m, String("predict"), a, 120, 120)[0])
        require(len(p) == 120, "predict on (n_new, n_train) holds " + String(len(p)))
        loaded = pb_load(pb_save(m))
        require(same_values(f64s(pb_call(loaded, String("predict"), a, 120, 120)[0]), p),
                "the loaded model predicts other labels")
        var narrow = List[Float32](capacity=120 * 50)
        for i in range(120):  # small-loop(120 rows)
            for j in range(50):
                narrow.append(a[i * 120 + j])
        require(has_words(_refusal_words(m, narrow, 120, 50), "(n_new, 120)"), "a 50-column affinity")
        var neg = List[Float32](capacity=240)
        for i in range(240):  # small-loop(two rows)
            neg.append(a[i])
        neg[3] = -0.5
        require(has_words(_refusal_words(m, neg, 2, 120), "negative"), "a negative affinity")
        var big = List[Float32](capacity=240)
        for i in range(240):  # small-loop(two rows)
            big.append(a[i])
        big[120] = inf[DType.float32]()
        require(has_words(_refusal_words(m, big, 2, 120), "non-finite"), "a non-finite affinity")
    finally:
        pb_free(m)
        if loaded != 0:
            pb_free(loaded)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 12
    try:
        check_scrublet_shapes()
    except error:
        failures.note(String("scrublet_shapes"), error)
    try:
        check_scrublet_sim_higher()
    except error:
        failures.note(String("scrublet_sim_higher"), error)
    try:
        check_scrublet_csr_twin()
    except error:
        failures.note(String("scrublet_csr_twin"), error)
    try:
        check_scrublet_seed()
    except error:
        failures.note(String("scrublet_seed"), error)
    try:
        check_scrublet_fit_predict()
    except error:
        failures.note(String("scrublet_fit_predict"), error)
    try:
        check_scrublet_gene_mask()
    except error:
        failures.note(String("scrublet_gene_mask"), error)
    try:
        check_scrublet_mask_refusals()
    except error:
        failures.note(String("scrublet_mask_refusals"), error)
    try:
        check_embedding_eigen_tol()
    except error:
        failures.note(String("embedding_eigen_tol"), error)
    try:
        check_embedding_shape_repeat()
    except error:
        failures.note(String("embedding_shape_repeat"), error)
    try:
        check_embedding_refusals()
    except error:
        failures.note(String("embedding_refusals"), error)
    try:
        check_predict_nearest()
    except error:
        failures.note(String("predict_nearest"), error)
    try:
        check_predict_precomputed()
    except error:
        failures.note(String("predict_precomputed"), error)
    failures.raise_if_any(String("parity_b single"))


def test_scrublet_shapes() raises:
    check_scrublet_shapes()


def test_scrublet_sim_higher() raises:
    check_scrublet_sim_higher()


def test_scrublet_csr_twin() raises:
    check_scrublet_csr_twin()


def test_scrublet_seed() raises:
    check_scrublet_seed()


def test_scrublet_fit_predict() raises:
    check_scrublet_fit_predict()


def test_scrublet_gene_mask() raises:
    check_scrublet_gene_mask()


def test_scrublet_mask_refusals() raises:
    check_scrublet_mask_refusals()


def test_embedding_eigen_tol() raises:
    check_embedding_eigen_tol()


def test_embedding_shape_repeat() raises:
    check_embedding_shape_repeat()


def test_embedding_refusals() raises:
    check_embedding_refusals()


def test_predict_nearest() raises:
    check_predict_nearest()


def test_predict_precomputed() raises:
    check_predict_precomputed()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
