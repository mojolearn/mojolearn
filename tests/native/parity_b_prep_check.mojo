# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_prep_suite.mojo and its wrapper
# parity_b_prep_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""PREPROCESSING, NAIVE BAYES AND DISCRIMINANT BEHAVIOURS (lane checks-b, 2026-12-09) of the old tests with no
successor (parity-audit-E chunk 6: test_prep_endpoints_p2, test_prep_public_coverage_p1), driven by name through the
core (checks/native_tests/parity_b_common.mojo). Small fixed inputs; each reference is the definition, stated beside
its check (scikit-learn's documented result for that input):

  check_minmax_inverse_round_trip   MinMaxScaler inverse_transform(transform(X)) == X to 1e-5; inverse before fit
                                    refused NotFittedError; inverse of another width refused naming features
  check_maxabs_values_and_nan       MaxAbsScaler: x / max|column| (NaN ignored by the fit), a NaN cell stays NaN
  check_binarizer_threshold         Binarizer(threshold=0.5): 1 where x > 0.5 else 0; transform before fit the same (stateless)
                                    NotFittedError; another width refused naming features
  check_normalizer_l2               Normalizer: each row / its l2 norm; norm='l3' refused in the core's words
  check_polynomial_values           PolynomialFeatures(degree=2): [1, a, b, a^2, a b, b^2]; interaction_only: [1, a, b, ab]
  check_variance_threshold          the constant column dropped (X[:, [0, 2]]); an all-constant X refused "No feature
                                    in X meets the variance threshold"; fit_transform == fit then transform
  check_select_k_best               k=9 > 3 features refused "k should be"; k=2: transform's columns are X's columns at
                                    get_support(indices=True)
  check_spline_partition_of_unity   SplineTransformer (degree 3, 5 knots, include_bias): each row's bases sum to 1;
                                    extrapolation='error' refuses a value beyond the knots in the core's words
  check_power_round_trip            PowerTransformer: inverse_transform(transform(X)) == X to 1e-3; box-cox on a zero
                                    refused "strictly positive"; method='log' refused "invalid method"
  check_quantile_unit_interval      QuantileTransformer: every output in [0, 1]; output_distribution='beta' refused
  check_kbins_uniform_ordinal       KBinsDiscretizer(3, ordinal, uniform) on 0..9: edges [0, 3, 6, 9], codes
                                    [0,0,0,1,1,1,2,2,2,2], inverse the bin centres 1.5 / 4.5 / 7.5; n_bins=1 refused
  check_simple_imputer_mean         SimpleImputer(mean): column means fill the NaN cells; fit_transform == fit then
                                    transform; strategy='mode' refused
  check_iterative_imputer           IterativeImputer(): finite output, observed cells kept, fit_transform == fit then
                                    transform
  check_gaussian_nb                 theta_ the per-class means (1e-4); partial_fit in two halves == fit (theta_ 1e-4,
                                    var_ 1e-3); priors (0.3, 0.3) refused "sum of the priors should be 1"
  check_categorical_nb_partial      CategoricalNB partial_fit in two halves predicts as fit
  check_scores_are_accuracy         score == accuracy of own predict for GaussianNB, MultinomialNB, LDA and QDA (1e-6);
                                    QDA on one class refused
  check_lda_fit_transform           LDA fit_transform == transform (1e-5)

Light: every fixture is a few rows. Serial: states are made from one thread.
"""
from std.math import isnan, isfinite, nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_new_refusal, pb_fit, pb_fit_codes, pb_partial_fit_codes,
    pb_fit_transform, pb_fit_transform_codes, pb_made_fit_refusal, pb_made_fit_codes_refusal, pb_call, pb_call_kw, pb_call_refusal,
    pb_score_codes, pb_attr, pb_attr_item, f64s, all_close, same_values, has_words, shown,
)

def _nan() -> Float32:
    return nan[DType.float32]()


def _x62() -> List[Float32]:
    var x: List[Float32] = [1.0, -2.0, 0.5, 3.0, 2.5, 0.0, -1.0, 4.0, 0.25, 2.0, -0.5, 1.5]
    return x^


def _blobs() -> List[Float32]:
    """Eight rows, two features: class 0 near (1, 1 / 3), class 1 near (6, 5); nonnegative (MultinomialNB)."""
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 0.5, 5.0, 5.0, 6.0, 4.0, 7.0, 6.0, 6.0, 5.0]
    return x^


def _blob_codes() -> List[Int32]:
    var y: List[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
    return y^


def check_minmax_inverse_round_trip() raises:
    var h = pb_new0(String("MinMaxScaler"))
    try:
        var x = _x62()
        var early = pb_call_refusal(h, String("inverse_transform"), x, 6, 2)
        require(early.startswith("NotFittedError"), "inverse_transform before fit answered '" + early + "'")
        pb_fit(h, x, 6, 2, List[Float32]())
        var t = pb_call(h, String("transform"), x, 6, 2)
        var tv = f64s(t[0])
        var back_in = List[Float32](capacity=12)
        for i in range(len(tv)):  # small-loop(twelve values)
            back_in.append(Float32(tv[i]))
        var back = f64s(pb_call(h, String("inverse_transform"), back_in, 6, 2)[0])
        var want = List[Float64](capacity=12)
        for i in range(12):  # small-loop(twelve values)
            want.append(Float64(x[i]))
        require(all_close(back, want, 1e-5), "inverse_transform(transform(X)) = " + shown(back))
        var wide: List[Float32] = [1.0, 2.0, 3.0]
        var said = pb_call_refusal(h, String("inverse_transform"), wide, 1, 3)
        require(has_words(said, "feature"), "inverse_transform of 3 columns answered '" + said + "'")
    finally:
        pb_free(h)


def check_maxabs_values_and_nan() raises:
    # columns: [2, -4, NaN] (max |.| 4 over the finite cells) and [1, 0.5, -2] (max 2)
    var x: List[Float32] = [2.0, 1.0, -4.0, 0.5, _nan(), -2.0]
    var h = pb_new0(String("MaxAbsScaler"))
    try:
        pb_fit(h, x, 3, 2, List[Float32]())
        var got = f64s(pb_call(h, String("transform"), x, 3, 2)[0])
        require(len(got) == 6, "MaxAbsScaler.transform answered " + String(len(got)) + " values")
        require(isnan(got[4]), "the NaN cell is " + String(got[4]) + ", not NaN (MaxAbsScaler allows NaN)")
        var want: List[Float64] = [0.5, 0.5, -1.0, 0.25, 0.0, -1.0]
        for i in range(6):  # small-loop(six cells)
            if i != 4:
                require(abs(got[i] - want[i]) <= 1e-6, "cell " + String(i) + " is " + String(got[i]) + ", want "
                        + String(want[i]))
    finally:
        pb_free(h)


def check_binarizer_threshold() raises:
    var kw = Kw()
    kw.put_float(String("threshold"), 0.5)
    var h = pb_new(String("Binarizer"), kw)
    try:
        var x: List[Float32] = [0.2, 0.5, 0.75, -1.0, 3.0, 0.5001]
        var want: List[Float64] = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
        # Binarizer is stateless (scikit-learn's requires_fit False, core/schema/prep.json sklearn_tags): transform
        # before fit answers the same values (validate_data reset=False checks no n_features_in_ yet), never a
        # NotFittedError (the old expectation contradicted the class's own tag and scikit-learn)
        var early = f64s(pb_call(h, String("transform"), x, 2, 3)[0])
        require(same_values(early, want), "Binarizer(0.5).transform before fit = " + shown(early))
        pb_fit(h, x, 2, 3, List[Float32]())
        var got = f64s(pb_call(h, String("transform"), x, 2, 3)[0])
        require(same_values(got, want), "Binarizer(0.5).transform = " + shown(got))
        var narrow: List[Float32] = [1.0, 2.0]
        var said = pb_call_refusal(h, String("transform"), narrow, 1, 2)
        require(has_words(said, "feature"), "transform of 2 columns answered '" + said + "'")
    finally:
        pb_free(h)


def check_normalizer_l2() raises:
    var h = pb_new0(String("Normalizer"))
    try:
        var x: List[Float32] = [3.0, 4.0, 1.0, 0.0]
        pb_fit(h, x, 2, 2, List[Float32]())
        var got = f64s(pb_call(h, String("transform"), x, 2, 2)[0])
        var want: List[Float64] = [0.6, 0.8, 1.0, 0.0]
        require(all_close(got, want, 1e-6), "Normalizer().transform = " + shown(got))
    finally:
        pb_free(h)
    var bad = Kw()
    bad.put_text(String("norm"), String("l3"))
    var x2: List[Float32] = [3.0, 4.0, 1.0, 0.0]
    var said = pb_made_fit_refusal(String("Normalizer"), bad, x2, 2, 2, List[Float32]())
    if said.byte_length() == 0:
        # a call-stage norm: the transform refuses it
        var h2 = pb_new(String("Normalizer"), bad)
        try:
            pb_fit(h2, x2, 2, 2, List[Float32]())
            said = pb_call_refusal(h2, String("transform"), x2, 2, 2)
        finally:
            pb_free(h2)
    require(has_words(said, "invalid norm"), "norm='l3' answered '" + said + "'")


def check_polynomial_values() raises:
    var x: List[Float32] = [2.0, 3.0, 1.0, -1.0]
    var kw = Kw()
    kw.put_int(String("degree"), 2)
    var h = pb_new(String("PolynomialFeatures"), kw)
    try:
        pb_fit(h, x, 2, 2, List[Float32]())
        var got = f64s(pb_call(h, String("transform"), x, 2, 2)[0])
        var want: List[Float64] = [1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
        require(same_values(got, want), "PolynomialFeatures(2).transform = " + shown(got))
    finally:
        pb_free(h)
    var io = Kw()
    io.put_int(String("degree"), 2)
    io.put_bool(String("interaction_only"), True)
    var h2 = pb_new(String("PolynomialFeatures"), io)
    try:
        pb_fit(h2, x, 2, 2, List[Float32]())
        var got2 = f64s(pb_call(h2, String("transform"), x, 2, 2)[0])
        var want2: List[Float64] = [1.0, 2.0, 3.0, 6.0, 1.0, 1.0, -1.0, -1.0]
        require(same_values(got2, want2), "PolynomialFeatures(2, interaction_only).transform = " + shown(got2))
    finally:
        pb_free(h2)


def check_variance_threshold() raises:
    var x: List[Float32] = [0.0, 5.0, 1.0, 1.0, 5.0, 0.0, 2.0, 5.0, 1.0]
    var want: List[Float64] = [0.0, 1.0, 1.0, 0.0, 2.0, 1.0]
    var h = pb_new0(String("VarianceThreshold"))
    try:
        pb_fit(h, x, 3, 3, List[Float32]())
        var got = f64s(pb_call(h, String("transform"), x, 3, 3)[0])
        require(same_values(got, want), "VarianceThreshold().transform = " + shown(got) + ", want X[:, [0, 2]]")
    finally:
        pb_free(h)
    var h2 = pb_new0(String("VarianceThreshold"))
    try:
        var ft = pb_fit_transform(h2, x, 3, 3, List[Float32](), 2)
        require(same_values(ft, want), "VarianceThreshold().fit_transform = " + shown(ft))
    finally:
        pb_free(h2)
    var flat: List[Float32] = [5.0, 1.0, 5.0, 1.0]
    var said = pb_made_fit_refusal(String("VarianceThreshold"), Kw(), flat, 2, 2, List[Float32]())
    require(has_words(said, "No feature in X meets the variance threshold"), "an all-constant X answered '" + said
            + "'")


def check_select_k_best() raises:
    # column 0 separates the classes, column 2 a little, column 1 is noise
    var x: List[Float32] = [0.0, 3.0, 1.0, 0.1, 1.0, 0.0, 0.2, 2.0, 1.0, 5.0, 3.0, 2.0, 5.1, 1.0, 3.0, 5.2, 2.0, 2.0]
    var y: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var nine = Kw()
    nine.put_int(String("k"), 9)
    var said = pb_made_fit_refusal(String("SelectKBest"), nine, x, 6, 3, y)
    require(has_words(said, "k should be"), "SelectKBest(k=9) on 3 features answered '" + said + "'")
    var two = Kw()
    two.put_int(String("k"), 2)
    var h = pb_new(String("SelectKBest"), two)
    try:
        pb_fit(h, x, 6, 3, y)
        var ikw = Kw()
        ikw.put_bool(String("indices"), True)
        var idx = f64s(pb_call_kw(h, String("get_support"), List[Float32](), 0, 0, ikw)[0])
        require(len(idx) == 2, "get_support(indices=True) answered " + shown(idx))
        var got = f64s(pb_call(h, String("transform"), x, 6, 3)[0])
        require(len(got) == 12, "transform answered " + String(len(got)) + " values, want 6 x 2")
        for r in range(6):  # small-loop(six rows)
            for c in range(2):  # small-loop(two kept columns)
                require(got[r * 2 + c] == Float64(x[r * 3 + Int(idx[c])]), "transform column " + String(c)
                        + " is not X's column " + String(Int(idx[c])))
    finally:
        pb_free(h)


def check_spline_partition_of_unity() raises:
    var x: List[Float32] = [0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 1.0]
    var h = pb_new0(String("SplineTransformer"))
    try:
        pb_fit(h, x, 8, 1, List[Float32]())
        var out = pb_call(h, String("transform"), x, 8, 1)
        var got = f64s(out[0])
        var width = out[0].cols
        require(width == 7, "SplineTransformer() of one feature answers " + String(width) + " bases, want 7")
        for r in range(8):  # small-loop(eight rows)
            var total = 0.0
            for c in range(width):  # small-loop(seven bases)
                total += got[r * width + c]
            require(abs(total - 1.0) <= 1e-5, "row " + String(r) + "'s bases sum to " + String(total))
    finally:
        pb_free(h)
    var err = Kw()
    err.put_text(String("extrapolation"), String("error"))
    var h2 = pb_new(String("SplineTransformer"), err)
    try:
        pb_fit(h2, x, 8, 1, List[Float32]())
        var far: List[Float32] = [2.0]
        var said = pb_call_refusal(h2, String("transform"), far, 1, 1)
        require(has_words(said, "beyond the limits of the knots"), "a value past the knots answered '" + said + "'")
    finally:
        pb_free(h2)


def check_power_round_trip() raises:
    var x: List[Float32] = [0.5, 1.0, 1.5, 2.0, 3.0, 1.0, 4.0, 0.25, 6.0, 2.5, 8.0, 3.5]
    var h = pb_new0(String("PowerTransformer"))
    try:
        pb_fit(h, x, 6, 2, List[Float32]())
        var tv = f64s(pb_call(h, String("transform"), x, 6, 2)[0])
        var t32 = List[Float32](capacity=12)
        for i in range(12):  # small-loop(twelve values)
            t32.append(Float32(tv[i]))
        var back = f64s(pb_call(h, String("inverse_transform"), t32, 6, 2)[0])
        for i in range(12):  # small-loop(twelve values)
            require(abs(back[i] - Float64(x[i])) <= 1e-3, "inverse_transform(transform(X))[" + String(i) + "] = "
                    + String(back[i]) + ", X is " + String(x[i]))
    finally:
        pb_free(h)
    var bc = Kw()
    bc.put_text(String("method"), String("box-cox"))
    var zero: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var said = pb_made_fit_refusal(String("PowerTransformer"), bc, zero, 4, 1, List[Float32]())
    require(has_words(said, "strictly positive"), "box-cox on a zero answered '" + said + "'")
    var lg = Kw()
    lg.put_text(String("method"), String("log"))
    var said_log = pb_made_fit_refusal(String("PowerTransformer"), lg, zero, 4, 1, List[Float32]())
    require(has_words(said_log, "invalid method"), "method='log' answered '" + said_log + "'")


def check_quantile_unit_interval() raises:
    var x = _x62()
    var kw = Kw()
    kw.put_int(String("n_quantiles"), 6)
    var h = pb_new(String("QuantileTransformer"), kw)
    try:
        pb_fit(h, x, 6, 2, List[Float32]())
        var got = f64s(pb_call(h, String("transform"), x, 6, 2)[0])
        require(len(got) == 12, "QuantileTransformer.transform answered " + String(len(got)) + " values")
        for i in range(12):  # small-loop(twelve values)
            require(got[i] >= 0.0 and got[i] <= 1.0, "output " + String(i) + " is " + String(got[i]))
    finally:
        pb_free(h)
    var beta = Kw()
    beta.put_text(String("output_distribution"), String("beta"))
    var said = pb_made_fit_refusal(String("QuantileTransformer"), beta, x, 6, 2, List[Float32]())
    require(has_words(said, "invalid output_distribution"), "output_distribution='beta' answered '" + said + "'")


def check_kbins_uniform_ordinal() raises:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    var kw = Kw()
    kw.put_int(String("n_bins"), 3)
    kw.put_text(String("encode"), String("ordinal"))
    kw.put_text(String("strategy"), String("uniform"))
    var h = pb_new(String("KBinsDiscretizer"), kw)
    try:
        pb_fit(h, x, 10, 1, List[Float32]())
        var edges = pb_attr_item(h, String("bin_edges_"), 0)  # a list of arrays, one per feature: feature 0's
        var want_edges: List[Float64] = [0.0, 3.0, 6.0, 9.0]
        require(all_close(edges, want_edges, 1e-6), "bin_edges_ = " + shown(edges))
        var codes = f64s(pb_call(h, String("transform"), x, 10, 1)[0])
        var want: List[Float64] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
        require(same_values(codes, want), "transform = " + shown(codes))
        var c32: List[Float32] = [0.0, 1.0, 2.0]
        var centres = f64s(pb_call(h, String("inverse_transform"), c32, 3, 1)[0])
        var want_c: List[Float64] = [1.5, 4.5, 7.5]
        require(all_close(centres, want_c, 1e-6), "inverse_transform([0, 1, 2]) = " + shown(centres))
    finally:
        pb_free(h)
    var one = Kw()
    one.put_int(String("n_bins"), 1)
    var said = pb_made_fit_refusal(String("KBinsDiscretizer"), one, x, 10, 1, List[Float32]())
    require(has_words(said, "n_bins"), "n_bins=1 answered '" + said + "'")


def check_simple_imputer_mean() raises:
    var x: List[Float32] = [1.0, _nan(), 3.0, 4.0, _nan(), 8.0]
    var want: List[Float64] = [1.0, 6.0, 3.0, 4.0, 2.0, 8.0]
    var h = pb_new0(String("SimpleImputer"))
    try:
        pb_fit(h, x, 3, 2, List[Float32]())
        var got = f64s(pb_call(h, String("transform"), x, 3, 2)[0])
        require(all_close(got, want, 1e-6), "SimpleImputer().transform = " + shown(got))
    finally:
        pb_free(h)
    var h2 = pb_new0(String("SimpleImputer"))
    try:
        var ft = pb_fit_transform(h2, x, 3, 2, List[Float32](), 2)
        require(all_close(ft, want, 1e-6), "SimpleImputer().fit_transform = " + shown(ft))
    finally:
        pb_free(h2)
    var mode = Kw()
    mode.put_text(String("strategy"), String("mode"))
    var said = pb_made_fit_refusal(String("SimpleImputer"), mode, x, 3, 2, List[Float32]())
    require(said.byte_length() > 0 and has_words(said, "mode"), "strategy='mode' answered '" + said + "'")


def check_iterative_imputer() raises:
    var x: List[Float32] = [1.0, 2.0, 2.0, _nan(), 3.0, 6.0, _nan(), 8.0, 5.0, 10.0, 6.0, 12.0]
    var h = pb_new0(String("IterativeImputer"))
    var first = List[Float64]()
    try:
        pb_fit(h, x, 6, 2, List[Float32]())
        first = f64s(pb_call(h, String("transform"), x, 6, 2)[0])
        require(len(first) == 12, "IterativeImputer.transform answered " + String(len(first)) + " values")
        for i in range(12):  # small-loop(twelve cells)
            require(isfinite(first[i]), "cell " + String(i) + " is not finite")
            if not isnan(x[i]):
                require(first[i] == Float64(x[i]), "observed cell " + String(i) + " changed to " + String(first[i]))
    finally:
        pb_free(h)
    var h2 = pb_new0(String("IterativeImputer"))
    try:
        var ft = pb_fit_transform(h2, x, 6, 2, List[Float32](), 2)
        require(all_close(ft, first, 1e-6), "fit_transform " + shown(ft) + " is not fit then transform "
                + shown(first))
    finally:
        pb_free(h2)


def check_gaussian_nb() raises:
    var x = _blobs()
    var codes = _blob_codes()
    var h = pb_new0(String("GaussianNB"))
    var theta = List[Float64]()
    var var_ = List[Float64]()
    try:
        pb_fit_codes(h, x, 8, 2, codes, 2)
        theta = pb_attr(h, String("theta_"))
        var_ = pb_attr(h, String("var_"))
        # class 0 rows (0,0) (1,1) (2,0) (1,0.5): means (1, 0.375); class 1 rows (5,5) (6,4) (7,6) (6,5): (6, 5)
        var want: List[Float64] = [1.0, 0.375, 6.0, 5.0]
        require(all_close(theta, want, 1e-4), "GaussianNB.theta_ = " + shown(theta))
    finally:
        pb_free(h)
    var hp = pb_new0(String("GaussianNB"))
    try:
        # two halves, each holding both classes: rows 0, 1, 4, 5 then rows 2, 3, 6, 7
        var xa: List[Float32] = [0.0, 0.0, 1.0, 1.0, 5.0, 5.0, 6.0, 4.0]
        var ya: List[Int32] = [0, 0, 1, 1]
        var xb: List[Float32] = [2.0, 0.0, 1.0, 0.5, 7.0, 6.0, 6.0, 5.0]
        var yb: List[Int32] = [0, 0, 1, 1]
        pb_partial_fit_codes(hp, xa, 4, 2, ya, 2, Kw())
        pb_partial_fit_codes(hp, xb, 4, 2, yb, 2, Kw())
        require(all_close(pb_attr(hp, String("theta_")), theta, 1e-4), "partial_fit halves' theta_ differs from fit's")
        require(all_close(pb_attr(hp, String("var_")), var_, 1e-3), "partial_fit halves' var_ differs from fit's")
    finally:
        pb_free(hp)
    var priors = Kw()
    var p: List[Float64] = [0.3, 0.3]
    priors.put_numbers(String("priors"), p^)
    var said = pb_made_fit_codes_refusal(String("GaussianNB"), priors, x, 8, 2, codes, 2)
    require(has_words(said, "sum of the priors should be 1"), "priors (0.3, 0.3) answered '" + said + "'")


def check_categorical_nb_partial() raises:
    var x: List[Float32] = [0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 2.0, 0.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0]
    var codes: List[Int32] = [0, 0, 0, 1, 1, 1, 0, 1]
    var h = pb_new0(String("CategoricalNB"))
    var whole = List[Float64]()
    try:
        pb_fit_codes(h, x, 8, 2, codes, 2)
        whole = f64s(pb_call(h, String("predict"), x, 8, 2)[0])
    finally:
        pb_free(h)
    var hp = pb_new0(String("CategoricalNB"))
    try:
        # rows 0-3 (classes 0, 0, 0, 1) then rows 4-7 (1, 1, 0, 1): every category of each feature in the first half
        var xa: List[Float32] = [0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 2.0, 0.0]
        var ya: List[Int32] = [0, 0, 0, 1]
        var xb: List[Float32] = [2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0]
        var yb: List[Int32] = [1, 1, 0, 1]
        pb_partial_fit_codes(hp, xa, 4, 2, ya, 2, Kw())
        pb_partial_fit_codes(hp, xb, 4, 2, yb, 2, Kw())
        var halves = f64s(pb_call(hp, String("predict"), x, 8, 2)[0])
        require(same_values(halves, whole), "partial_fit halves predict " + shown(halves) + ", fit " + shown(whole))
    finally:
        pb_free(hp)


def _accuracy(predicted: List[Float64], codes: List[Int32]) -> Float64:
    var right = 0
    for i in range(len(codes)):  # small-loop(eight rows)
        if predicted[i] == Float64(Int(codes[i])):
            right += 1
    return Float64(right) / Float64(len(codes))


def check_scores_are_accuracy() raises:
    var names: List[String] = [String("GaussianNB"), String("MultinomialNB"), String("LinearDiscriminantAnalysis"),
                               String("QuadraticDiscriminantAnalysis")]
    # a noisy copy of the blobs so the accuracy is below one for some
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0, 2.0, 0.0, 5.5, 4.5, 5.0, 5.0, 6.0, 4.0, 1.5, 1.0, 6.0, 5.0]
    var codes: List[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
    var failures = Failures()
    for n in range(len(names)):  # small-loop(four classifiers)
        failures.ran += 1
        try:
            var h = pb_new0(names[n])
            try:
                pb_fit_codes(h, x, 8, 2, codes, 2)
                var predicted = f64s(pb_call(h, String("predict"), x, 8, 2)[0])
                var score = pb_score_codes(h, x, 8, 2, codes)
                var acc = _accuracy(predicted, codes)
                require(abs(score - acc) <= 1e-6, "score " + String(score) + " is not the accuracy of its own "
                        + "predictions " + String(acc))
            finally:
                pb_free(h)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("scores are accuracy"))
    var ones: List[Int32] = [0, 0, 0, 0, 0, 0, 0, 0]
    var said = pb_made_fit_codes_refusal(String("QuadraticDiscriminantAnalysis"), Kw(), x, 8, 2, ones, 1)
    require(has_words(said, "class"), "QDA on one class answered '" + said + "'")


def check_lda_fit_transform() raises:
    var x = _blobs()
    var codes = _blob_codes()
    var h = pb_new0(String("LinearDiscriminantAnalysis"))
    try:
        pb_fit_codes(h, x, 8, 2, codes, 2)
        var t = List[Float64]()
        try:
            t = f64s(pb_call(h, String("transform"), x, 8, 2)[0])
        except error:
            # names the step (the run cpc1-0083 said only "a LinearDiscriminantAnalysis member has no transform")
            raise Error("transform of a fitted LDA: " + String(error))
        require(len(t) == 8, "LDA.transform of two classes answers one column, got " + String(len(t)) + " values")
        var h2 = pb_new0(String("LinearDiscriminantAnalysis"))
        try:
            # fit_transform on codes: a fit whose output is transform's (the dst one column)
            var t2 = List[Float64]()
            try:
                t2 = pb_fit_transform_codes(h2, x, 8, 2, codes, 2, 1)
            except error:
                raise Error("fit_transform of LDA: " + String(error))
            require(all_close(t2, t, 1e-5), "fit_transform " + shown(t2) + " is not transform " + shown(t))
        finally:
            pb_free(h2)
    finally:
        pb_free(h)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        String("minmax_inverse_round_trip"), String("maxabs_values_and_nan"), String("binarizer_threshold"),
        String("normalizer_l2"), String("polynomial_values"), String("variance_threshold"), String("select_k_best"),
        String("spline_partition_of_unity"), String("power_round_trip"), String("quantile_unit_interval"),
        String("kbins_uniform_ordinal"), String("simple_imputer_mean"), String("iterative_imputer"),
        String("gaussian_nb"), String("categorical_nb_partial"), String("scores_are_accuracy"),
        String("lda_fit_transform")]
    for i in range(len(names)):  # small-loop(the family's checks)
        failures.ran += 1
        try:
            if i == 0:
                check_minmax_inverse_round_trip()
            elif i == 1:
                check_maxabs_values_and_nan()
            elif i == 2:
                check_binarizer_threshold()
            elif i == 3:
                check_normalizer_l2()
            elif i == 4:
                check_polynomial_values()
            elif i == 5:
                check_variance_threshold()
            elif i == 6:
                check_select_k_best()
            elif i == 7:
                check_spline_partition_of_unity()
            elif i == 8:
                check_power_round_trip()
            elif i == 9:
                check_quantile_unit_interval()
            elif i == 10:
                check_kbins_uniform_ordinal()
            elif i == 11:
                check_simple_imputer_mean()
            elif i == 12:
                check_iterative_imputer()
            elif i == 13:
                check_gaussian_nb()
            elif i == 14:
                check_categorical_nb_partial()
            elif i == 15:
                check_scores_are_accuracy()
            else:
                check_lda_fit_transform()
        except error:
            failures.note(names[i], error)
    failures.raise_if_any(String("parity_b prep"))


def test_minmax_inverse_round_trip() raises:
    check_minmax_inverse_round_trip()


def test_maxabs_values_and_nan() raises:
    check_maxabs_values_and_nan()


def test_binarizer_threshold() raises:
    check_binarizer_threshold()


def test_normalizer_l2() raises:
    check_normalizer_l2()


def test_polynomial_values() raises:
    check_polynomial_values()


def test_variance_threshold() raises:
    check_variance_threshold()


def test_select_k_best() raises:
    check_select_k_best()


def test_spline_partition_of_unity() raises:
    check_spline_partition_of_unity()


def test_power_round_trip() raises:
    check_power_round_trip()


def test_quantile_unit_interval() raises:
    check_quantile_unit_interval()


def test_kbins_uniform_ordinal() raises:
    check_kbins_uniform_ordinal()


def test_simple_imputer_mean() raises:
    check_simple_imputer_mean()


def test_iterative_imputer() raises:
    check_iterative_imputer()


def test_gaussian_nb() raises:
    check_gaussian_nb()


def test_categorical_nb_partial() raises:
    check_categorical_nb_partial()


def test_scores_are_accuracy() raises:
    check_scores_are_accuracy()


def test_lda_fit_transform() raises:
    check_lda_fit_transform()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
