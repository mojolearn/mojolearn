# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_names_suite.mojo and its wrapper
# parity_b_names_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""GET_FEATURE_NAMES_OUT (lane checks-b, 2026-12-09): the old test_feature_names_out tests with no successor check
(parity-audit-E chunk 5), through the core's one names answer (core/member_names.mojo `member_feature_names`, reached
by the schema method's NAMES op). References are scikit-learn's names rules for these inputs:

  check_one_to_one_names        StandardScaler on 3 columns: x0, x1, x2; input_features (a, b, c) given back; a
                                length of 2 refused "input_features should have length equal to number of features"
  check_class_prefixed_names    PCA(2): pca0, pca1; KMeans(3): kmeans0..2; TruncatedSVD(2): truncatedsvd0, 1;
                                RBFSampler(n_components=3): rbfsampler0..2; PCA's input_features of length 2 refused
  check_polynomial_names        PolynomialFeatures(2) on 2 columns: 1, x0, x1, x0^2, x0 x1, x1^2; interaction_only:
                                1, x0, x1, x0 x1
  check_selected_names          VarianceThreshold drops the constant column's name: x0, x2
  check_spline_names            SplineTransformer (5 knots, degree 3) on one column: x0_sp_0 .. x0_sp_6
  check_isotonic_name           IsotonicRegression: isotonicregression0
  check_imputer_drops_empty     SimpleImputer drops an all-NaN column's name: x0, x2
  check_not_fitted              six transformers refuse get_feature_names_out before fit (NotFittedError)

Light: a few rows per fixture; serial.
"""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_call_kw, texts_of, same_texts, shown_texts, has_words,
)


def _names(handle: Int, kw: Kw) raises -> List[String]:
    var out = pb_call_kw(handle, String("get_feature_names_out"), List[Float32](), 0, 0, kw)
    return texts_of(out[0])


def _names_refusal(handle: Int, kw: Kw) raises -> String:
    try:
        _ = _names(handle, kw)
    except error:
        return String(error)
    return String("")


def _x63() -> List[Float32]:
    var x: List[Float32] = [1.0, 2.0, 0.5, 3.0, 2.5, 0.0, -1.0, 4.0, 0.25, 2.0, -0.5, 1.5, 0.0, 1.0, 2.0, 5.0, 1.0,
                            -2.0]
    return x^


def _fitted_names(name: String, kw: Kw, x: List[Float32], rows: Int, cols: Int) raises -> List[String]:
    var h = pb_new(name, kw)
    var out = List[String]()
    try:
        pb_fit(h, x, rows, cols, List[Float32]())
        out = _names(h, Kw())
    finally:
        pb_free(h)
    return out^


def check_one_to_one_names() raises:
    var x = _x63()
    var h = pb_new0(String("StandardScaler"))
    try:
        pb_fit(h, x, 6, 3, List[Float32]())
        var plain = _names(h, Kw())
        var want: List[String] = [String("x0"), String("x1"), String("x2")]
        require(same_texts(plain, want), "StandardScaler names " + shown_texts(plain))
        var given = Kw()
        var abc: List[String] = [String("a"), String("b"), String("c")]
        given.put_texts(String("input_features"), abc)
        var named = _names(h, given)
        require(same_texts(named, abc), "input_features (a, b, c) gave " + shown_texts(named))
        var short = Kw()
        var two: List[String] = [String("a"), String("b")]
        short.put_texts(String("input_features"), two)
        var said = _names_refusal(h, short)
        require(has_words(said, "input_features should have length equal to number of features"),
                "input_features of length 2 answered '" + said + "'")
    finally:
        pb_free(h)


def _numbered(prefix: String, n: Int) -> List[String]:
    var out = List[String]()
    for i in range(n):  # small-loop(a few names)
        out.append(prefix + String(i))
    return out^


def check_class_prefixed_names() raises:
    var x = _x63()
    var failures = Failures()
    var names: List[String] = [String("PCA"), String("KMeans"), String("TruncatedSVD"), String("RBFSampler")]
    var keys: List[String] = [String("n_components"), String("n_clusters"), String("n_components"),
                              String("n_components")]
    var counts: List[Int] = [2, 3, 2, 3]
    for n in range(len(names)):  # small-loop(four classes)
        failures.ran += 1
        try:
            var kw = Kw()
            kw.put_int(keys[n], counts[n])
            var got = _fitted_names(names[n], kw, x, 6, 3)
            var want = _numbered(names[n].lower(), counts[n])
            require(same_texts(got, want), "names " + shown_texts(got) + ", want " + shown_texts(want))
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("class-prefixed names"))
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    var h = pb_new(String("PCA"), kw)
    try:
        pb_fit(h, x, 6, 3, List[Float32]())
        var short = Kw()
        var two: List[String] = [String("a"), String("b")]
        short.put_texts(String("input_features"), two)
        var said = _names_refusal(h, short)
        require(has_words(said, "input_features should have length equal to number of features"),
                "PCA input_features of length 2 answered '" + said + "'")
    finally:
        pb_free(h)


def check_polynomial_names() raises:
    var x: List[Float32] = [2.0, 3.0, 1.0, -1.0, 0.5, 4.0]
    var kw = Kw()
    kw.put_int(String("degree"), 2)
    var got = _fitted_names(String("PolynomialFeatures"), kw, x, 3, 2)
    var want: List[String] = [String("1"), String("x0"), String("x1"), String("x0^2"), String("x0 x1"),
                              String("x1^2")]
    require(same_texts(got, want), "PolynomialFeatures(2) names " + shown_texts(got))
    var io = Kw()
    io.put_int(String("degree"), 2)
    io.put_bool(String("interaction_only"), True)
    var got2 = _fitted_names(String("PolynomialFeatures"), io, x, 3, 2)
    var want2: List[String] = [String("1"), String("x0"), String("x1"), String("x0 x1")]
    require(same_texts(got2, want2), "interaction_only names " + shown_texts(got2))


def check_selected_names() raises:
    var x: List[Float32] = [0.0, 5.0, 1.0, 1.0, 5.0, 0.0, 2.0, 5.0, 1.0]
    var got = _fitted_names(String("VarianceThreshold"), Kw(), x, 3, 3)
    var want: List[String] = [String("x0"), String("x2")]
    require(same_texts(got, want), "VarianceThreshold names " + shown_texts(got))


def check_spline_names() raises:
    var x: List[Float32] = [0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 1.0]
    var got = _fitted_names(String("SplineTransformer"), Kw(), x, 8, 1)
    var want = _numbered(String("x0_sp_"), 7)
    require(same_texts(got, want), "SplineTransformer names " + shown_texts(got))


def check_isotonic_name() raises:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float32] = [0.0, 0.5, 0.4, 1.0, 2.0, 2.5]
    var h = pb_new0(String("IsotonicRegression"))
    try:
        pb_fit(h, x, 6, 1, y)
        var got = _names(h, Kw())
        var want: List[String] = [String("isotonicregression0")]
        require(same_texts(got, want), "IsotonicRegression names " + shown_texts(got))
    finally:
        pb_free(h)


def check_imputer_drops_empty() raises:
    var gap = nan[DType.float32]()
    var x: List[Float32] = [1.0, gap, 2.0, 3.0, gap, 4.0, 5.0, gap, 6.0]
    var got = _fitted_names(String("SimpleImputer"), Kw(), x, 3, 3)
    var want: List[String] = [String("x0"), String("x2")]
    require(same_texts(got, want), "SimpleImputer names with an all-NaN x1 " + shown_texts(got))


def check_not_fitted() raises:
    var names: List[String] = [String("StandardScaler"), String("MinMaxScaler"), String("PCA"),
                               String("PolynomialFeatures"), String("VarianceThreshold"), String("SimpleImputer")]
    var failures = Failures()
    for n in range(len(names)):  # small-loop(six transformers)
        failures.ran += 1
        try:
            var h = pb_new0(names[n])
            try:
                var said = _names_refusal(h, Kw())
                require(said.startswith("NotFittedError"), "get_feature_names_out before fit answered '" + said + "'")
            finally:
                pb_free(h)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("names before fit"))


def run_checks() raises:
    var failures = Failures()
    var labels: List[String] = [String("one_to_one"), String("class_prefixed"), String("polynomial"),
                                String("selected"), String("spline"), String("isotonic"), String("imputer"),
                                String("not_fitted")]
    for i in range(len(labels)):  # small-loop(the family's checks)
        failures.ran += 1
        try:
            if i == 0:
                check_one_to_one_names()
            elif i == 1:
                check_class_prefixed_names()
            elif i == 2:
                check_polynomial_names()
            elif i == 3:
                check_selected_names()
            elif i == 4:
                check_spline_names()
            elif i == 5:
                check_isotonic_name()
            elif i == 6:
                check_imputer_drops_empty()
            else:
                check_not_fitted()
        except error:
            failures.note(labels[i], error)
    failures.raise_if_any(String("parity_b names"))


def test_one_to_one_names() raises:
    check_one_to_one_names()


def test_class_prefixed_names() raises:
    check_class_prefixed_names()


def test_polynomial_names() raises:
    check_polynomial_names()


def test_selected_names() raises:
    check_selected_names()


def test_spline_names() raises:
    check_spline_names()


def test_isotonic_name() raises:
    check_isotonic_name()


def test_imputer_drops_empty() raises:
    check_imputer_drops_empty()


def test_not_fitted() raises:
    check_not_fitted()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
