# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_names2_suite.mojo and its wrapper
# parity_b_names2_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""GET_FEATURE_NAMES_OUT, SECOND PART (lane checks-b, 2026-12-09): the old test_feature_names_out rows the first part
(parity_b_names_suite.mojo) did not write (ids 20 25 26 31 32 of checks-b-work/missing.tsv), through the core's names
answer (the schema method's NAMES op). References are scikit-learn's names rules, as the old test asserted them:

  check_one_name_per_output_column  [26] 24 fitted transformers (the old MAKERS: scalers, Normalizer, Binarizer,
                                    QuantileTransformer(10), PowerTransformer, PCA(2), TruncatedSVD(2),
                                    IncrementalPCA(2), NMF(2), FactorAnalysis(2), GaussianRandomProjection(2),
                                    Nystroem(5), RBFSampler(5), KMeans(3), Isomap(5, 2), VarianceThreshold,
                                    PolynomialFeatures(2), SplineTransformer(3, 2), KBinsDiscretizer(3, uniform),
                                    SimpleImputer, RandomTreesEmbedding(3, depth 2)): one name per transform column,
                                    all distinct
  check_one_hot_names               [25] OneHotEncoder on [[0, 1], [1, 1], [2, 0], [0.5, 0]]: x0_0.0 x0_0.5 x0_1.0
                                    x0_2.0 x1_0.0 x1_1.0; drop='first' with input_features (a, b): a_0.5 a_1.0 a_2.0
                                    b_1.0; min_frequency=2 on [0, 0, 0, 1, 2, 0]: x0_0.0 x0_infrequent_sklearn
  check_target_encoder_names        [31] TargetEncoder on one column: a binary y gives x0; three classes x0_0 x0_1 x0_2
  check_voting_names                [20] VotingRegressor([a: Ridge, b: LinearRegression]): votingregressor_a,
                                    votingregressor_b, one per transform column
  check_trees_embedding_names       [32] RandomTreesEmbedding(2 trees, max_depth 1, random_state 0): one stump per
                                    tree, its leaves nodes 1 and 2: randomtreesembedding_0_1 _0_2 _1_1 _1_2

Light: 24 x 3 fixtures; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_y_i64, pb_call, pb_call_kw, texts_of, same_texts,
    shown_texts, det,
    count_of,
)


def _names(handle: Int, kw: Kw) raises -> List[String]:
    var got = pb_call_kw(handle, String("get_feature_names_out"), List[Float32](), 0, 0, kw)
    return texts_of(got[0])


def _x() -> List[Float32]:
    """|spread| + 0.25 (the old _x: positive, so NMF and the chi2 samplers take it), 24 x 3."""
    var x = List[Float32](capacity=72)
    for i in range(72):  # small-loop(72 cells)
        x.append(Float32(abs(det(i, 3)) + 0.25))
    return x^


def _maker(which: Int, mut kw: Kw) -> String:
    """The old MAKERS entry `which`: its class name; its constructor values put into `kw`."""
    var name = String("")
    if which == 0:
        name = "StandardScaler"
    elif which == 1:
        name = "MinMaxScaler"
    elif which == 2:
        name = "MaxAbsScaler"
    elif which == 3:
        name = "RobustScaler"
    elif which == 4:
        name = "Normalizer"
    elif which == 5:
        name = "Binarizer"
    elif which == 6:
        name = "QuantileTransformer"
        kw.put_int(String("n_quantiles"), 10)
    elif which == 7:
        name = "PowerTransformer"
    elif which == 8:
        name = "PCA"
        kw.put_int(String("n_components"), 2)
    elif which == 9:
        name = "TruncatedSVD"
        kw.put_int(String("n_components"), 2)
    elif which == 10:
        name = "IncrementalPCA"
        kw.put_int(String("n_components"), 2)
    elif which == 11:
        name = "NMF"
        kw.put_int(String("n_components"), 2)
        kw.put_int(String("random_state"), 0)
        kw.put_int(String("max_iter"), 50)
    elif which == 12:
        name = "FactorAnalysis"
        kw.put_int(String("n_components"), 2)
    elif which == 13:
        name = "GaussianRandomProjection"
        kw.put_int(String("n_components"), 2)
        kw.put_int(String("random_state"), 0)
    elif which == 14:
        name = "Nystroem"
        kw.put_int(String("n_components"), 5)
        kw.put_int(String("random_state"), 0)
    elif which == 15:
        name = "RBFSampler"
        kw.put_int(String("n_components"), 5)
        kw.put_int(String("random_state"), 0)
    elif which == 16:
        name = "KMeans"
        kw.put_int(String("n_clusters"), 3)
        kw.put_int(String("n_init"), 1)
        kw.put_int(String("random_state"), 0)
    elif which == 17:
        name = "Isomap"
        kw.put_int(String("n_neighbors"), 5)
        kw.put_int(String("n_components"), 2)
    elif which == 18:
        name = "VarianceThreshold"
    elif which == 19:
        name = "PolynomialFeatures"
        kw.put_int(String("degree"), 2)
    elif which == 20:
        name = "SplineTransformer"
        kw.put_int(String("n_knots"), 3)
        kw.put_int(String("degree"), 2)
    elif which == 21:
        name = "KBinsDiscretizer"
        kw.put_int(String("n_bins"), 3)
        kw.put_text(String("strategy"), String("uniform"))
    elif which == 22:
        name = "SimpleImputer"
    else:
        name = "RandomTreesEmbedding"
        kw.put_int(String("n_estimators"), 3)
        kw.put_int(String("max_depth"), 2)
        kw.put_int(String("random_state"), 0)
        kw.put_bool(String("sparse_output"), False)  # (the columns are counted off the dense answer; the default is a CSR)
    return name^


def check_one_name_per_output_column() raises:
    var failures = Failures()
    failures.ran = 24
    var x = _x()
    for which in range(24):  # small-loop(24 transformers)
        var kw = Kw()
        var name = _maker(which, kw)
        try:
            var h = pb_new(name, kw)
            try:
                pb_fit(h, x, 24, 3, List[Float32]())
                var names = _names(h, Kw())
                var t = pb_call(h, String("transform"), x, 24, 3)
                var width = count_of(t[0]) // 24
                require(len(names) == width, String(len(names)) + " names for " + String(width) + " columns: "
                        + shown_texts(names))
                for i in range(len(names)):  # small-loop(a few names)
                    for j in range(i + 1, len(names)):  # small-loop(a few names)
                        require(names[i] != names[j], "the name " + names[i] + " repeats")
            finally:
                pb_free(h)
        except error:
            failures.note(name, error)
    failures.raise_if_any(String("one name per output column"))


def check_one_hot_names() raises:
    var x: List[Float32] = [0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.5, 0.0]
    var h = pb_new0(String("OneHotEncoder"))
    try:
        pb_fit(h, x, 4, 2, List[Float32]())
        var want: List[String] = ["x0_0.0", "x0_0.5", "x0_1.0", "x0_2.0", "x1_0.0", "x1_1.0"]
        var got = _names(h, Kw())
        require(same_texts(got, want), "OneHotEncoder names " + shown_texts(got))
    finally:
        pb_free(h)
    var kw = Kw()
    kw.put_text(String("drop"), String("first"))
    var d = pb_new(String("OneHotEncoder"), kw)
    try:
        pb_fit(d, x, 4, 2, List[Float32]())
        var given = Kw()
        var ab: List[String] = ["a", "b"]
        given.put_texts(String("input_features"), ab)
        var want: List[String] = ["a_0.5", "a_1.0", "a_2.0", "b_1.0"]
        var got = _names(d, given)
        require(same_texts(got, want), "drop='first' names " + shown_texts(got))
    finally:
        pb_free(d)
    var rare: List[Float32] = [0.0, 0.0, 0.0, 1.0, 2.0, 0.0]
    var fkw = Kw()
    fkw.put_int(String("min_frequency"), 2)
    var f = pb_new(String("OneHotEncoder"), fkw)
    try:
        pb_fit(f, rare, 6, 1, List[Float32]())
        var want: List[String] = ["x0_0.0", "x0_infrequent_sklearn"]
        var got = _names(f, Kw())
        require(same_texts(got, want), "min_frequency=2 names " + shown_texts(got))
    finally:
        pb_free(f)


def check_target_encoder_names() raises:
    var x = List[Float32](capacity=24)
    var binary = List[Float32](capacity=24)
    var three = List[Float32](capacity=24)
    var pattern: List[Float32] = [0.0, 1.0, 0.0, 1.0, 2.0, 2.0]
    for i in range(24):  # small-loop(24 rows)
        x.append(pattern[i % 6])
        binary.append(Float32(i % 2))
        three.append(Float32(i % 3))
    var b = pb_new0(String("TargetEncoder"))
    try:
        pb_fit(b, x, 24, 1, binary)
        var want: List[String] = ["x0"]
        var got = _names(b, Kw())
        require(same_texts(got, want), "binary TargetEncoder names " + shown_texts(got))
    finally:
        pb_free(b)
    var m = pb_new0(String("TargetEncoder"))
    # the old test's y is an int array (classes 0, 1, 2: names x0_0 ...); a float32 y's classes are 0.0, 1.0, 2.0 and
    # scikit-learn names them x0_0.0 ..., which the core answered for the float y this check passed
    var three_ints = List[Int64](capacity=24)
    for i in range(24):  # small-loop(24 rows)
        three_ints.append(Int64(Int(three[i])))
    try:
        # the int64 y AS GIVEN (target_type 'auto' takes y as targets: core/schema/prep.json y_by_param; a y marked as
        # labels is refused "TargetEncoder is not a classifier"), as the old test's TargetEncoder().fit(x, three)
        pb_fit_y_i64(m, x, 24, 1, three_ints)
        var want: List[String] = ["x0_0", "x0_1", "x0_2"]
        var got = _names(m, Kw())
        require(same_texts(got, want), "three-class TargetEncoder names " + shown_texts(got))
    finally:
        pb_free(m)


def check_voting_names() raises:
    var x = _x()
    var y = List[Float32](capacity=24)
    for i in range(24):  # small-loop(24 rows)
        y.append(x[i * 3] * 2.0)
    var a = pb_new0(String("Ridge"))
    var b = pb_new0(String("LinearRegression"))
    var v = 0
    try:
        var kw = Kw()
        var names: List[String] = ["a", "b"]
        var handles: List[Int] = [a, b]
        kw.put_estimators(String("estimators"), names, handles)
        v = pb_new(String("VotingRegressor"), kw)
        pb_fit(v, x, 24, 3, y)
        var want: List[String] = ["votingregressor_a", "votingregressor_b"]
        var got = _names(v, Kw())
        require(same_texts(got, want), "VotingRegressor names " + shown_texts(got))
        var t = pb_call(v, String("transform"), x, 24, 3)
        require(count_of(t[0]) // 24 == 2, "transform is not 2 columns wide")
    finally:
        if v != 0:
            pb_free(v)
        pb_free(a)
        pb_free(b)


def check_trees_embedding_names() raises:
    var kw = Kw()
    kw.put_int(String("n_estimators"), 2)
    kw.put_int(String("max_depth"), 1)
    kw.put_int(String("random_state"), 0)
    var h = pb_new(String("RandomTreesEmbedding"), kw)
    try:
        pb_fit(h, _x(), 24, 3, List[Float32]())
        var want: List[String] = [
            "randomtreesembedding_0_1", "randomtreesembedding_0_2", "randomtreesembedding_1_1",
            "randomtreesembedding_1_2",
        ]
        var got = _names(h, Kw())
        require(same_texts(got, want), "RandomTreesEmbedding names " + shown_texts(got))
    finally:
        pb_free(h)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 5
    try:
        check_one_name_per_output_column()
    except error:
        failures.note(String("one_name_per_output_column"), error)
    try:
        check_one_hot_names()
    except error:
        failures.note(String("one_hot_names"), error)
    try:
        check_target_encoder_names()
    except error:
        failures.note(String("target_encoder_names"), error)
    try:
        check_voting_names()
    except error:
        failures.note(String("voting_names"), error)
    try:
        check_trees_embedding_names()
    except error:
        failures.note(String("trees_embedding_names"), error)
    failures.raise_if_any(String("parity_b names2"))


def test_one_name_per_output_column() raises:
    check_one_name_per_output_column()


def test_one_hot_names() raises:
    check_one_hot_names()


def test_target_encoder_names() raises:
    check_target_encoder_names()


def test_voting_names() raises:
    check_voting_names()


def test_trees_embedding_names() raises:
    check_trees_embedding_names()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
