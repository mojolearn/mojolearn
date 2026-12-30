# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_models_suite.mojo and its wrapper
# parity_b_models_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""DECOMPOSITION, SVM AND TREE-ENSEMBLE BEHAVIOURS (lane checks-b, 2026-12-09) of old tests with no successor check
(parity-audit-E chunks 6-8: test_pca_full_surface, test_pca_whitening_surface, test_spectral_embedding,
test_nmf_native_boundary, test_svc_multiclass, test_svc_poly, test_svc_probability, test_trees_nonfinite_refusals),
driven by name through the core (checks/native_tests/parity_b_common.mojo). Each reference is the old test's
expectation (a refusal's words as the core schema or member writes them, or an exact identity):

  check_pca_refusals             PCA(4, svd_solver='full') on 3 x 8 refused "cannot exceed min"; svd_solver='arpack'
                                 gives 'full''s two largest singular values and refuses n_components=3 of 3; tol=-1
                                 refused naming its range (any other is ignored, as scikit-learn's solvers but 'arpack'
                                 do); PCA(whiten=True) refuses a NaN X naming NaN
  check_truncated_svd_refusals   TruncatedSVD algorithm='arpack' gives 'randomized''s two largest singular values and
                                 refuses n_components=3 of 3; tol=-1 refused naming its range
  check_spectral_embedding_size  SpectralEmbedding(n_components=6) on 6 samples refused naming n_samples
  check_nmf_refusals             NMF solver='nope' and init='nope' refused naming the parameter
  check_svc_refusals             break_ties with 'ovo' refused in scikit-learn's rule; decision_function_shape='bogus'
                                 refused; a non-square precomputed X refused "needs the square"; one class refused;
                                 predict_proba without probability=True refused (AttributeError); SVR
                                 kernel='polynomial' refused "is not a kernel name"
  check_svc_unread_degree        SVC(kernel='sigmoid', degree=2) is SVC(kernel='sigmoid') bit for bit: degree is the
                                 'poly' kernel's, "ignored by all other kernels" (scikit-learn)
  check_svc_precomputed_is_linear  SVC(kernel='precomputed') on the exact Gram X X^T (small integers: exact in
                                 float32) gives SVC(kernel='linear')'s decision_function bit for bit, binary and
                                 three-class
  check_tree_nonfinite_refusals  RandomForestClassifier / RandomForestRegressor / ExtraTreesRegressor /
                                 IsolationForest fit and predict an X with a NaN (a missing value, as in scikit-learn)
                                 and refuse one with an infinity; GradientBoostingRegressor refuses an inf
                                 label; ExtraTreesClassifier(class_weight='balanced') fits and predicts

Light: a few rows per fixture; serial.
"""
from std.math import nan, inf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_new_refusal, pb_fit, pb_fit_codes, pb_fit_refusal,
    pb_fit_codes_refusal, pb_attr, pb_made_fit_refusal, pb_made_fit_codes_refusal, pb_call, pb_call_refusal, f64s,
    same_values, has_words, shown,
)


def _wide38() -> List[Float32]:
    var x = List[Float32](length=24, fill=Float32(0.0))
    for i in range(24):  # small-loop(fixture)
        x[i] = Float32((i * 7) % 11) * 0.5 - 1.0
    return x^


def _x63() -> List[Float32]:
    var x: List[Float32] = [1.0, 2.0, 0.5, 3.0, 2.5, 0.0, -1.0, 4.0, 0.25, 2.0, -0.5, 1.5, 0.0, 1.0, 2.0, 5.0, 1.0,
                            -2.0]
    return x^


def _spectrum(name: String, option: String, solver: String) raises -> List[Float64]:
    var kw = Kw()
    kw.put_text(option, solver)
    kw.put_int(String("n_components"), 2)
    kw.put_int(String("random_state"), 0)
    var h = pb_new(name, kw)
    try:
        pb_fit(h, _x63(), 6, 3, List[Float32]())
        return pb_attr(h, String("singular_values_"))
    finally:
        pb_free(h)


def _same_spectrum(name: String, option: String, solver: String, other: String) raises:
    """Two solvers of one matrix give its two largest singular values (to 1e-3 of the largest)."""
    var one = _spectrum(name, option, solver)
    var two = _spectrum(name, option, other)
    require(len(one) == 2 and len(two) == 2 and two[0] > 0.0, name + ": two singular values")
    for i in range(2):  # small-loop(two components)
        require(abs(one[i] - two[i]) <= 1e-3 * two[0], name + " '" + solver + "' singular value " + String(i) + " "
                + String(one[i]) + ", '" + other + "' " + String(two[i]))


def check_pca_refusals() raises:
    var full = Kw()
    full.put_int(String("n_components"), 4)
    full.put_text(String("svd_solver"), String("full"))
    var said = pb_made_fit_refusal(String("PCA"), full, _wide38(), 3, 8, List[Float32]())
    require(has_words(said, "cannot exceed min"), "PCA(4, 'full') on 3 x 8 answered '" + said + "'")
    var arpack = Kw()
    arpack.put_text(String("svd_solver"), String("arpack"))
    arpack.put_int(String("n_components"), 3)
    var said_a = pb_made_fit_refusal(String("PCA"), arpack, _x63(), 6, 3, List[Float32]())
    require(has_words(said_a, "must be strictly less than"), "PCA(3, 'arpack') on 6 x 3 answered '" + said_a + "'")
    _same_spectrum(String("PCA"), String("svd_solver"), String("arpack"), String("full"))
    var tol = Kw()
    tol.put_float(String("tol"), -1.0)
    var said_t = pb_made_fit_refusal(String("PCA"), tol, _x63(), 6, 3, List[Float32]())
    require(has_words(said_t, "range [0.0, inf)"), "tol=-1 answered '" + said_t + "'")
    var whiten = Kw()
    whiten.put_bool(String("whiten"), True)
    var x = _x63()
    x[4] = nan[DType.float32]()
    var said_w = pb_made_fit_refusal(String("PCA"), whiten, x, 6, 3, List[Float32]())
    require(has_words(said_w, "NaN"), "PCA(whiten=True) on a NaN X answered '" + said_w + "'")


def check_truncated_svd_refusals() raises:
    var arpack = Kw()
    arpack.put_text(String("algorithm"), String("arpack"))
    arpack.put_int(String("n_components"), 3)
    var said = pb_made_fit_refusal(String("TruncatedSVD"), arpack, _x63(), 6, 3, List[Float32]())
    require(has_words(said, "0 < k < min(A.shape)"), "TruncatedSVD(3, 'arpack') on 6 x 3 answered '" + said + "'")
    _same_spectrum(String("TruncatedSVD"), String("algorithm"), String("arpack"), String("randomized"))
    var tol = Kw()
    tol.put_float(String("tol"), -1.0)
    var said_t = pb_made_fit_refusal(String("TruncatedSVD"), tol, _x63(), 6, 3, List[Float32]())
    require(has_words(said_t, "range [0.0, inf)"), "tol=-1 answered '" + said_t + "'")


def check_spectral_embedding_size() raises:
    var kw = Kw()
    kw.put_int(String("n_components"), 6)
    var said = pb_made_fit_refusal(String("SpectralEmbedding"), kw, _x63(), 6, 3, List[Float32]())
    require(has_words(said, "n_samples"), "SpectralEmbedding(n_components=6) on 6 samples answered '" + said + "'")


def check_nmf_refusals() raises:
    var x: List[Float32] = [1.0, 2.0, 0.5, 3.0, 2.5, 0.0, 1.0, 4.0, 0.25, 2.0, 0.5, 1.5]
    var keys: List[String] = [String("solver"), String("init")]
    for k in range(2):  # small-loop(two parameters)
        var kw = Kw()
        kw.put_text(keys[k], String("nope"))
        var said = pb_made_fit_refusal(String("NMF"), kw, x, 4, 3, List[Float32]())
        require(has_words(said, keys[k]) or has_words(said, "nope"), "NMF(" + keys[k] + "='nope') answered '" + said
                + "'")


def _svc_x() -> List[Float32]:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 4.0, 4.0, 5.0, 4.0, 4.0, 5.0, 0.0, 4.0, 1.0, 5.0, 0.0, 5.0]
    return x^


def check_svc_refusals() raises:
    var codes: List[Int32] = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    var ovo = Kw()
    ovo.put_bool(String("break_ties"), True)
    ovo.put_text(String("decision_function_shape"), String("ovo"))
    var said = pb_made_fit_codes_refusal(String("SVC"), ovo, _svc_x(), 9, 2, codes, 3)
    require(has_words(said, "break_ties must be False when decision_function_shape is 'ovo'"),
            "break_ties with 'ovo' answered '" + said + "'")
    var shape = Kw()
    shape.put_text(String("decision_function_shape"), String("bogus"))
    var said_s = pb_made_fit_codes_refusal(String("SVC"), shape, _svc_x(), 9, 2, codes, 3)
    require(has_words(said_s, "decision_function_shape is 'ovo' or 'ovr'"), "decision_function_shape='bogus' answered '"
            + said_s + "'")
    var pre = Kw()
    pre.put_text(String("kernel"), String("precomputed"))
    var rect = List[Float32](length=12, fill=Float32(1.0))
    var two: List[Int32] = [0, 0, 1, 1]
    var said_p = pb_made_fit_codes_refusal(String("SVC"), pre, rect, 4, 3, two, 2)
    require(has_words(said_p, "needs the square"), "a 4 x 3 precomputed X answered '" + said_p + "'")
    var one: List[Int32] = [0, 0, 0, 0, 0, 0, 0, 0, 0]
    var said_o = pb_made_fit_codes_refusal(String("SVC"), Kw(), _svc_x(), 9, 2, one, 1)
    require(said_o.byte_length() > 0, "SVC fitted on one class")
    var h = pb_new0(String("SVC"))
    try:
        pb_fit_codes(h, _svc_x(), 9, 2, codes, 3)
        var said_q = pb_call_refusal(h, String("predict_proba"), _svc_x(), 9, 2)
        require(said_q.startswith("AttributeError") and has_words(said_q, "predict_proba"),
                "predict_proba without probability=True answered '" + said_q + "'")
    finally:
        pb_free(h)
    var poly = Kw()
    poly.put_text(String("kernel"), String("polynomial"))
    var said_k = pb_new_refusal(String("SVR"), poly)
    if said_k.byte_length() == 0:
        var y: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        said_k = pb_made_fit_refusal(String("SVR"), poly, _svc_x(), 9, 2, y)
    # the old package's refusal by name (bindings/mojolearn/_svm_impl.py _SVR_REFUSED_KERNELS, its test_svc_poly.py
    # `pytest.raises(NotImplementedError, match="poly")`): a NotImplementedError naming 'poly'
    require(said_k.startswith("NotImplementedError") and has_words(said_k, "'poly'"),
            "SVR(kernel='polynomial') answered '" + said_k + "'")


def check_svc_unread_degree() raises:
    var codes: List[Int32] = [0, 0, 0, 1, 1, 1]
    var answers = List[List[Float64]]()
    for degree in range(2, 4):  # small-loop(degree 2, and 3, the default)
        var kw = Kw()
        kw.put_text(String("kernel"), String("sigmoid"))
        kw.put_int(String("degree"), degree)
        var h = pb_new(String("SVC"), kw)
        try:
            pb_fit_codes(h, _svc_x(), 6, 2, codes, 2)
            answers.append(f64s(pb_call(h, String("decision_function"), _svc_x(), 6, 2)[0]))
        finally:
            pb_free(h)
    require(same_values(answers[0], answers[1]), "SVC(kernel='sigmoid', degree=2) " + shown(answers[0])
            + " differs from degree=3's " + shown(answers[1]))


def _gram(x: List[Float32], rows: Int, cols: Int, other: List[Float32], other_rows: Int) -> List[Float32]:
    """other X^T: (other_rows x rows), exact for these small integers."""
    var g = List[Float32](length=other_rows * rows, fill=Float32(0.0))
    for i in range(other_rows):  # small-loop(fixture)
        for j in range(rows):  # small-loop(fixture)
            var s = Float32(0.0)
            for k in range(cols):  # small-loop(two features)
                s += other[i * cols + k] * x[j * cols + k]
            g[i * rows + j] = s
    return g^


def check_svc_precomputed_is_linear() raises:
    var x = _svc_x()
    var failures = Failures()
    for classes in range(2, 4):  # small-loop(binary, three classes)
        failures.ran += 1
        try:
            var rows = 6 if classes == 2 else 9
            var codes = List[Int32](length=rows, fill=Int32(0))
            for i in range(rows):  # small-loop(fixture)
                codes[i] = Int32(i // 3)
            var lin = Kw()
            lin.put_text(String("kernel"), String("linear"))
            var a = pb_new(String("SVC"), lin)
            var base = List[Float64]()
            try:
                pb_fit_codes(a, x, rows, 2, codes, classes)
                base = f64s(pb_call(a, String("decision_function"), x, rows, 2)[0])
            finally:
                pb_free(a)
            var pre = Kw()
            pre.put_text(String("kernel"), String("precomputed"))
            var b = pb_new(String("SVC"), pre)
            try:
                var g = _gram(x, rows, 2, x, rows)
                pb_fit_codes(b, g, rows, rows, codes, classes)
                var got = f64s(pb_call(b, String("decision_function"), g, rows, rows)[0])
                require(same_values(got, base), "precomputed decision_function " + shown(got) + " differs from the "
                        + "linear kernel's " + shown(base))
            finally:
                pb_free(b)
        except error:
            failures.note(String("classes ") + String(classes), error)
    failures.raise_if_any(String("precomputed is the linear kernel"))


def check_tree_nonfinite_refusals() raises:
    var x = _x63()
    var bad = x.copy()
    bad[7] = nan[DType.float32]()
    var codes: List[Int32] = [0, 0, 0, 1, 1, 1]
    var y: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var failures = Failures()
    var infinite = x.copy()
    infinite[7] = inf[DType.float32]()
    var few = Kw()
    few.put_int(String("n_estimators"), 5)
    few.put_int(String("random_state"), 0)
    var names: List[String] = [String("RandomForestClassifier"), String("RandomForestRegressor"),
                               String("ExtraTreesRegressor"), String("IsolationForest")]
    for n in range(4):  # small-loop(four forests)
        failures.ran += 1
        try:
            var said: String
            if n == 0:
                said = pb_made_fit_codes_refusal(names[n], few, infinite, 6, 3, codes, 2)
            else:
                said = pb_made_fit_refusal(names[n], few, infinite, 6, 3, y.copy() if n < 3 else List[Float32]())
            require(has_words(said, "infinity"), "an infinite X answered '" + said + "'")
            var h = pb_new(names[n], few)
            try:
                if n == 0:
                    pb_fit_codes(h, bad, 6, 3, codes, 2)
                else:
                    pb_fit(h, bad, 6, 3, y.copy() if n < 3 else List[Float32]())
                var p = f64s(pb_call(h, String("predict"), bad, 6, 3)[0])
                require(len(p) == 6, "predict of rows with a NaN answered " + String(len(p)) + " values")
                for i in range(6):  # small-loop(six rows)
                    require(p[i] - p[i] == 0.0, "row " + String(i) + " predicts " + String(p[i]))
            finally:
                pb_free(h)
        except error:
            failures.note(names[n], error)
    failures.ran += 1
    try:
        var yinf = y.copy()
        yinf[2] = inf[DType.float32]()
        var said = pb_made_fit_refusal(String("GradientBoostingRegressor"), Kw(), x, 6, 3, yinf)
        require(said.byte_length() > 0, "an inf label was admitted")
    except error:
        failures.note(String("GradientBoostingRegressor"), error)
    failures.ran += 1
    try:
        var kw = Kw()
        kw.put_text(String("class_weight"), String("balanced"))
        kw.put_int(String("n_estimators"), 5)
        kw.put_int(String("random_state"), 0)
        var h = pb_new(String("ExtraTreesClassifier"), kw)
        try:
            var skew: List[Int32] = [0, 0, 0, 0, 0, 1]
            pb_fit_codes(h, x, 6, 3, skew, 2)
            var p = f64s(pb_call(h, String("predict"), x, 6, 3)[0])
            require(len(p) == 6, "predict answered " + String(len(p)) + " values")
        finally:
            pb_free(h)
    except error:
        failures.note(String("ExtraTreesClassifier(class_weight='balanced')"), error)
    failures.raise_if_any(String("tree nonfinite refusals"))


def run_checks() raises:
    var failures = Failures()
    var labels: List[String] = [String("pca_refusals"), String("truncated_svd_refusals"),
                                String("spectral_embedding_size"), String("nmf_refusals"), String("svc_refusals"),
                                String("svc_precomputed_is_linear"), String("svc_unread_degree"),
                                String("tree_nonfinite_refusals")]
    for i in range(len(labels)):  # small-loop(the family's checks)
        failures.ran += 1
        try:
            if i == 0:
                check_pca_refusals()
            elif i == 1:
                check_truncated_svd_refusals()
            elif i == 2:
                check_spectral_embedding_size()
            elif i == 3:
                check_nmf_refusals()
            elif i == 4:
                check_svc_refusals()
            elif i == 5:
                check_svc_precomputed_is_linear()
            elif i == 6:
                check_svc_unread_degree()
            else:
                check_tree_nonfinite_refusals()
        except error:
            failures.note(labels[i], error)
    failures.raise_if_any(String("parity_b models"))


def test_pca_refusals() raises:
    check_pca_refusals()


def test_truncated_svd_refusals() raises:
    check_truncated_svd_refusals()


def test_spectral_embedding_size() raises:
    check_spectral_embedding_size()


def test_nmf_refusals() raises:
    check_nmf_refusals()


def test_svc_refusals() raises:
    check_svc_refusals()


def test_svc_precomputed_is_linear() raises:
    check_svc_precomputed_is_linear()


def test_svc_unread_degree() raises:
    check_svc_unread_degree()


def test_tree_nonfinite_refusals() raises:
    check_tree_nonfinite_refusals()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
