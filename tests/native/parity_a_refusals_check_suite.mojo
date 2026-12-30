# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Single-row refusals and boundary behaviours from several old tests (lane checks-a, 2026-12-09; suite module, no
`main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Rows the parity audit marked MISSING, each a case
here, each reached through the Mojo API (mojo_api/member.mojo by name, mojo_api/functions.mojo), so the words are the
core's. Old tests: archive/python-tests-disaster-20261209 python_capi/tests/test_parity_*.py.

    0  test_geostat_boundary `test_ordinary_kriging_refusals`: OrdinaryKriging(x, y, z, ...) refuses
       enable_plotting=True and an unknown coordinates_type in the schema's words (core/schema/geostat.json), and takes
       verbose, enable_statistics, pseudo_inv and coordinates_type='geographic'
    1  test_mf_del8_refusals `test_bagging_nonfinite_x_is_the_forest_doors_words`: BaggingClassifier.fit takes a NaN in
       X (its trees' missing value) and refuses an infinity
    2  test_prep_boundary `test_inf_refused_nan_allowed`: StandardScaler refuses inf in X at fit and at transform,
       refuses a NaN sample weight, and fits X with a NaN (NaN is ignored, as scikit-learn's)
    3  test_native_prep_no_callbacks `test_simple_imputer_never_calls_a_strategy_callable`: a callable strategy is
       refused naming the strategy; 'mean', 'median', 'most_frequent' and 'constant' with add_indicator fit and
       transform a (6, 2) X whose first column has a NaN into (6, 3) finite values
    4  test_device_rows_door_cv `test_nan_fold_reaches_a_nan_accepting_door`: cross_val_score(Ridge, X with NaN,
       error_score='raise') refuses naming NaN
    5  test_device_rows_door_cv `test_kmeans_fold_transform_is_sklearns_refusal`: cross_val_predict(KMeans,
       method='transform') refused in scikit-learn's words (model_selection/msel_refusal_words.mojo
       `msel_cvp_method_words`)
    6  test_device_rows_door_cv `test_kmeans_nan_fold_is_refused`: cross_val_predict(KMeans, X with NaN) refuses
       naming NaN
    7  test_mf_del8_refusals `test_calibrated_has_no_door_units`: CalibratedClassifierCV(LogisticRegression, cv=3)
       fits three classes end to end; predict_proba is (n, 3) and every row sums to 1
    8  test_prep_boundary `test_standard_nan_free_fit_is_the_binding_path`: StandardScaler fit and one partial_fit
       of the same X give the same mean_ / var_ bits; n_samples_seen_ is the row count
    9  test_prep_boundary `test_save_load_vector_counts`: a StandardScaler fitted on X with a NaN keeps per-feature
       n_samples_seen_ ([5, 6]) and its transform bits after save / load
    10 test_rfe_gbdt_fit_params `test_no_round_needs_no_importances`: RFE(GaussianNB, n_features_to_select=2) on two
       columns fits with no importances (no round runs) and predicts as GaussianNB fitted directly
    11 lane w52-core (wave51-cross A1; R test-standard_scaler.R:48, job 0105): StandardScaler fit given a RANK-1 strided
       X of 3 values with cols = MOJOLEARN_FEATURES_VECTOR (-1), R's form of a vector, through
       mojolearn_member_call_named, is refused in the admission's 1-D words (core/admission_array.mojo
       `admission_rank_text`), not the call's argument check "x: negative shape (3, -1)"
    12 lane w52-core (wave51-cross A2; R test-random_forest.R:56, job 0105): RandomForestClassifier fitted on R's 4-byte
       logical labels (MEMBER_BOOL32: FALSE x 6, TRUE x 6) presents classes_ (mojolearn_estimator_attribute_form word 5)
       as MEMBER_BOOL32, and the read in that dtype writes [0, 1] as int32 words (by hand: np.unique of the labels)
    13 lane w52-core (wave51-cross A3; R test-random_forest.R:121, job 0105): a truncated FLOAT outside int64 (2.0**64)
       is refused at fit "does not fit the member's int64 word", for a plain number param (RandomForestClassifier
       random_state, core/member_schema.mojo `_number`) and a union's number form (NMF n_components, `_union`, which
       packed it into the int64 word before)
    14 python_capi/tests/test_boundary_threads_warnings.py (git history) `test_a_weighted_bagging_without_bootstrap_warns_
       in_scikit_learns_words`: BaggingClassifier(n_estimators=2, bootstrap=False, random_state=0) fitted with sample
       weights leaves scikit-learn's UserWarning "When fitting BaggingClassifier with sample_weight it is recommended
       to use bootstrap=True, got False." among its notices (core/member_notices.mojo `member_bag_bootstrap_warning`);
       raising it as Python's UserWarning is the Python adapter's (test_stub_forms.py)
"""
from std.collections import Optional
from std.math import nan, inf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, expect_none, one_key, one_value, new_refusal, call, call_refusal, blobs_x, blobs_codes, blobs_codes3,
    line_y, same_f32, same_i32, fit_w,
)
from mojo_api.member import Member, named_text, named_int, named_bool, named_float, named_array, f32_matrix
from mojo_api.member import notice_category_name
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import StandardScaler, SimpleImputer, CalibratedClassifierCV, GaussianNB
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_F64, MEMBER_F32, MEMBER_OP_PREDICT, MEMBER_CLASSES_GIVEN, SCHEMA_VALUE_CALLABLE
from mojo_api.capi_extern import ADMIT_STRIDED_WORDS, MEMBER_LAYOUT_STRIDED, MEMBER_BOOL32
from mojo_api.capi_extern import mojolearn_estimator_attribute_form, mojolearn_estimator_attribute
from mojo_api.capi_pack import capi_check, c_text

comptime PARITY_REFUSALS_CASES = 15


def _kriging_values() -> Tuple[List[String], List[SchemaValue]]:
    var xs: List[Float64] = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]
    var ys: List[Float64] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    var zs: List[Float64] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    var keys: List[String] = ["x", "y", "z"]
    var values = List[SchemaValue]()
    values.append(named_array(xs, 0))
    values.append(named_array(ys, 0))
    values.append(named_array(zs, 0))
    return (keys^, values^)


def _kriging() raises:
    # lane w643 (2026-12-23, class C of docs/plans/refused_params_2026-12-23.tsv): verbose=True is accepted (it prints
    # nothing and does not change the result), so it left the refused flags and is checked as made below.
    # enable_statistics, pseudo_inv and coordinates_type='geographic' are served (their numbers: the verify tests
    # identity.judged.kriging-statistics*): made here
    var flags: List[String] = ["enable_plotting", "enable_statistics", "pseudo_inv"]
    for k in range(3):  # small-loop(the three flags)
        var kv = _kriging_values()
        var keys = kv[0].copy()
        var values = kv[1].copy()
        keys.append(flags[k])
        values.append(named_bool(True))
        var said = new_refusal(String("OrdinaryKriging"), keys, values)
        if k == 0:
            expect_words(said, "enable_plotting=True is not available", "OrdinaryKriging(enable_plotting)")
        else:
            expect_none(said, "OrdinaryKriging(" + flags[k] + "=True)")
    var kvv = _kriging_values()
    var vkeys = kvv[0].copy()
    var vvalues = kvv[1].copy()
    vkeys.append(String("verbose"))
    vvalues.append(named_bool(True))
    expect_none(new_refusal(String("OrdinaryKriging"), vkeys, vvalues), "OrdinaryKriging(verbose=True)")
    var kinds: List[String] = ["geographic", "polar"]
    for k in range(2):  # small-loop(a served coordinates_type and one that names none)
        var kv = _kriging_values()
        var keys = kv[0].copy()
        var values = kv[1].copy()
        keys.append(String("coordinates_type"))
        values.append(named_text(kinds[k]))
        var said = new_refusal(String("OrdinaryKriging"), keys, values)
        if k == 0:
            expect_none(said, "OrdinaryKriging(coordinates_type='geographic')")
        else:
            expect_words(said, "Only 'euclidean' and 'geographic' are valid values for coordinates-keyword.",
                         "OrdinaryKriging(coordinates_type='polar')")


def _fit_refusal(mut m: Member, x: List[Float32], rows: Int, cols: Int, y: List[Float64]) -> String:
    try:
        var ym = MemberMatrix()
        if len(y) > 0:
            ym = MemberMatrix(Int(y.unsafe_ptr()), rows, 1, MEMBER_F64)
        m.fit(f32_matrix(x, rows, cols, "X"), ym, MemberMatrix(), MEMBER_CLASSES_GIVEN)
        _ = len(y)
    except problem:
        return String(problem)
    return String("")


def _codes_f64(codes: List[Int32]) -> List[Float64]:
    var y = List[Float64](capacity=len(codes))
    for i in range(len(codes)):  # small-loop(fixture rows)
        y.append(Float64(codes[i]))
    return y^


def _bagging_nan() raises:
    var x = blobs_x()
    x[5] = nan[DType.float32]()
    var bag = Member(String("BaggingClassifier"), List[String](), List[SchemaValue]())
    # its trees take a NaN as a missing value, and refuse an infinity (scikit-learn's do)
    expect_none(_fit_refusal(bag, x, 12, 2, _codes_f64(blobs_codes())), "BaggingClassifier.fit with NaN in X")
    x[5] = inf[DType.float32]()
    var other = Member(String("BaggingClassifier"), List[String](), List[SchemaValue]())
    expect_words(_fit_refusal(other, x, 12, 2, _codes_f64(blobs_codes())), "infinity",
                 "BaggingClassifier.fit with an infinity in X")


def _scaler_inf_nan() raises:
    var bad = blobs_x()
    bad[3] = inf[DType.float32]()
    var problem = String("")
    try:
        var s = StandardScaler()
        s.fit(bad, 12, 2)
    except error:
        problem = String(error)
    expect_words(problem, "infinity", "StandardScaler.fit with inf in X")
    var clean = StandardScaler()
    clean.fit(blobs_x(), 12, 2)
    var at_transform = String("")
    try:
        _ = clean.transform(bad, 12, 2)
    except error:
        at_transform = String(error)
    expect_words(at_transform, "infinity", "StandardScaler.transform with inf in X")
    var weights = List[Float32](length=12, fill=1.0)
    weights[2] = nan[DType.float32]()
    var weighted = String("")
    try:
        var w = StandardScaler()
        w.fit(blobs_x(), 12, 2, weights)
    except error:
        weighted = String(error)
    require(weighted.byte_length() > 0, "StandardScaler.fit admitted a NaN sample weight")
    var holes = blobs_x()
    holes[4] = nan[DType.float32]()
    var allowed = StandardScaler()
    allowed.fit(holes, 12, 2)
    var mean = allowed.mean_()
    require(len(mean) == 2 and mean[0] == mean[0] and mean[1] == mean[1], "a NaN in X is not ignored by the fit")


def _imputer() raises:
    var x: List[Float32] = [1.0, 2.0, 0.0, 3.0, 4.0, 1.0, 2.0, 5.0, 3.0, 2.0, 1.0, 0.0]
    x[2] = nan[DType.float32]()
    # a callable strategy is accepted by name and refused at fit, its schema stage (prep.json SimpleImputer strategy,
    # as scikit-learn validates at fit), never called; the old door refused at construction
    var cb = SchemaValue(SCHEMA_VALUE_CALLABLE, 0.0, String("<function strategy>"))
    var with_cb = Member(String("SimpleImputer"), one_key("strategy"), one_value(cb^))
    var refused = String("")
    try:
        with_cb.fit(MemberMatrix(Int(x.unsafe_ptr()), 6, 2, MEMBER_F32), MemberMatrix(), MemberMatrix(), 0)
    except error:
        refused = String(error)
    expect_words(refused, "strategy", "SimpleImputer(strategy=<callable>).fit")
    var strategies: List[String] = ["mean", "median", "most_frequent", "constant"]
    for s in range(4):  # small-loop(the four strategies)
        var imp = SimpleImputer(strategy=strategies[s], fill_value=Optional[Float64](0.0), add_indicator=True)
        imp.fit(x, 6, 2)
        var t = imp.transform(x, 6, 2)
        require(len(t) == 18, strategies[s] + ": add_indicator does not answer (6, 3)")
        for i in range(18):  # small-loop(output values)
            require(t[i] == t[i], strategies[s] + ": transform answers NaN")


def _xy_nan() -> Tuple[List[Float32], List[Float64]]:
    var x = blobs_x()
    x[7] = nan[DType.float32]()
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i) * 0.5
    return (x^, y^)


def _cv_arrays(x: List[Float32], y: List[Float64], with_y: Bool) raises -> Tuple[List[String], List[FunctionArray]]:
    var keys: List[String] = ["X"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x.copy(), 12, 2))
    if with_y:
        keys.append(String("y"))
        arrays.append(FunctionArray.f64(y.copy(), 12, 0))
    return (keys^, arrays^)


def _cv_score_nan() raises:
    var data = _xy_nan()
    var ridge = Member(String("Ridge"), List[String](), List[SchemaValue]())
    var keys: List[String] = ["estimator", "error_score", "cv"]
    var values = List[SchemaValue]()
    values.append(ridge.estimator_value())
    values.append(named_text("raise"))
    values.append(named_int(3))
    var a = _cv_arrays(data[0], data[1], True)
    expect_words(call_refusal(String("model_selection.cross_val_score"), keys, values, a[0], a[1]), "NaN",
                 "cross_val_score(Ridge, X with NaN, error_score='raise')")
    _ = ridge.handle


def _cvp_transform() raises:
    var km = Member(String("KMeans"), one_key("n_clusters"), one_value(named_int(2)))
    var keys: List[String] = ["estimator", "method", "cv"]
    var values = List[SchemaValue]()
    values.append(km.estimator_value())
    values.append(named_text("transform"))
    values.append(named_int(3))
    var empty = List[Float64]()
    var a = _cv_arrays(blobs_x(), empty, False)
    expect_words(call_refusal(String("model_selection.cross_val_predict"), keys, values, a[0], a[1]),
                 "The 'method' parameter of cross_val_predict must be a str among {'decision_function', 'predict', "
                 + "'predict_log_proba', 'predict_proba'}. Got 'transform' instead.",
                 "cross_val_predict(KMeans, method='transform')")
    _ = km.handle


def _cvp_nan() raises:
    var data = _xy_nan()
    var km = Member(String("KMeans"), one_key("n_clusters"), one_value(named_int(2)))
    var keys: List[String] = ["estimator", "cv"]
    var values = List[SchemaValue]()
    values.append(km.estimator_value())
    values.append(named_int(3))
    var empty = List[Float64]()
    var a = _cv_arrays(data[0], empty, False)
    expect_words(call_refusal(String("model_selection.cross_val_predict"), keys, values, a[0], a[1]), "NaN",
                 "cross_val_predict(KMeans, X with NaN)")
    _ = km.handle


def _calibrated() raises:
    var n = 18
    var x = List[Float32](length=n * 2, fill=0.0)
    var y = List[Int32](length=n, fill=0)
    for i in range(n):  # small-loop(fixture rows)
        var c = i % 3
        y[i] = Int32(c)
        x[i * 2] = Float32(c * 5) + Float32((i * 7) % 5) * Float32(0.3)
        x[i * 2 + 1] = Float32(c * 3) + Float32((i * 3) % 4) * Float32(0.2)
    var lr = Member(String("LogisticRegression"), List[String](), List[SchemaValue]())
    var keys: List[String] = ["estimator", "cv"]
    var values = List[SchemaValue]()
    values.append(lr.estimator_value())
    values.append(named_int(3))
    var cal = CalibratedClassifierCV(wrapped=Member(String("CalibratedClassifierCV"), keys^, values^))
    cal.fit(x, y, n, 2, 3)
    var proba = cal.predict_proba(x, n, 2)
    require(len(proba) == n * 3, "CalibratedClassifierCV predict_proba is not (n, 3)")
    for i in range(n):  # small-loop(fixture rows)
        var total = proba[i * 3] + proba[i * 3 + 1] + proba[i * 3 + 2]
        require(abs(total - 1.0) < 1e-6, "CalibratedClassifierCV proba row " + String(i) + " does not sum to 1")
    _ = lr.handle


def _fit_vs_partial() raises:
    var a = StandardScaler()
    a.fit(blobs_x(), 12, 2)
    var b = StandardScaler()
    b.partial_fit(blobs_x(), 12, 2)
    require(same_f32(a.mean_(), b.mean_()) and same_f32(a.var_(), b.var_()), "fit and one partial_fit differ")
    var seen = a.member.attribute_as_f64(String("n_samples_seen_"))
    require(len(seen) >= 1 and seen[0] == 12.0, "n_samples_seen_ is not the row count 12")


def _scaler_save_load() raises:
    var x = blobs_x()
    x[0] = nan[DType.float32]()
    var s = StandardScaler()
    s.fit(x, 12, 2)
    var seen = s.member.attribute_as_f64(String("n_samples_seen_"))
    require(len(seen) == 2 and seen[0] == 11.0 and seen[1] == 12.0, "per-feature n_samples_seen_ is not [11, 12]")
    var back = StandardScaler.load(s.save_bytes())
    var again = back.member.attribute_as_f64(String("n_samples_seen_"))
    require(len(again) == 2 and again[0] == 11.0 and again[1] == 12.0, "n_samples_seen_ is not kept by load")
    var clean = blobs_x()
    require(same_f32(back.transform(clean, 12, 2), s.transform(clean, 12, 2)), "a loaded scaler transforms other bits")


def _rfe_no_round() raises:
    var x = blobs_x()
    var y = _codes_f64(blobs_codes3())
    var nb = Member(String("GaussianNB"), List[String](), List[SchemaValue]())
    var keys: List[String] = ["estimator", "n_features_to_select"]
    var values = List[SchemaValue]()
    values.append(nb.estimator_value())
    values.append(named_int(2))
    var rfe = Member(String("RFE"), keys^, values^)
    rfe.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(Int(y.unsafe_ptr()), 12, 1, MEMBER_F64), MemberMatrix(),
            MEMBER_CLASSES_GIVEN)
    var direct = GaussianNB()
    direct.fit(x, y, 12, 2)
    var by_rfe = List[Float64](length=12, fill=0.0)
    var by_nb = List[Float64](length=12, fill=0.0)
    _ = rfe.apply(MEMBER_OP_PREDICT, f32_matrix(x, 12, 2, "X"), MemberMatrix(Int(by_rfe.unsafe_ptr()), 12, 1, MEMBER_F64))
    _ = direct.member.apply(MEMBER_OP_PREDICT, f32_matrix(x, 12, 2, "X"),
                            MemberMatrix(Int(by_nb.unsafe_ptr()), 12, 1, MEMBER_F64))
    # w32-meta (refusals row 10): `x` was last named inside the second f32_matrix, so Mojo freed it before GaussianNB's
    # predict read X (AGENTS.md part 6): its admission refused the freed words "Input X contains NaN or infinity"
    _ = len(x)
    _ = len(y)
    for i in range(12):  # small-loop(fixture rows)
        require(by_rfe[i] == by_nb[i], "RFE(GaussianNB) keeping every column predicts other labels at row " + String(i))
    _ = nb.handle


def _scaler_vector_x() raises:
    # a rank-1 descriptor (capi/mojolearn_core.h mojolearn_strided: word 0 the data, 1 the dtype, 2 the rank, 6 the
    # extent, 14 the stride in bytes), as R's glue lays out c(1, 2, 3); cols -1 is MOJOLEARN_FEATURES_VECTOR
    var values: List[Float64] = [1.0, 2.0, 3.0]
    var desc = List[Int64](length=ADMIT_STRIDED_WORDS, fill=0)
    desc[0] = Int64(Int(values.unsafe_ptr()))
    desc[1] = Int64(MEMBER_F64)
    desc[2] = 1
    desc[6] = 3
    desc[14] = 8
    var problem = String("")
    try:
        var s = Member(String("StandardScaler"), List[String](), List[SchemaValue]())
        s.fit(MemberMatrix(Int(desc.unsafe_ptr()), 3, -1, MEMBER_F64 | MEMBER_LAYOUT_STRIDED), MemberMatrix(),
              MemberMatrix(), 0)
    except error:
        problem = String(error)
    _ = len(desc)  # (read through the descriptor during the fit: AGENTS.md part 6)
    _ = len(values)
    expect_words(problem, "Expected a 2D array for X, got a 1D array instead",
                 "StandardScaler.fit with a rank-1 strided X (cols MOJOLEARN_FEATURES_VECTOR)")


def _forest_bool32_classes() raises:
    var y = blobs_codes()  # R's logical storage: int32 0 / 1, FALSE rows 0-5, TRUE rows 6-11
    var keys: List[String] = ["n_estimators", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(5))
    values.append(named_int(3))
    var rf = Member(String("RandomForestClassifier"), keys^, values^)
    var x = blobs_x()
    rf.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(Int(y.unsafe_ptr()), 12, 1, MEMBER_BOOL32), MemberMatrix(),
           MEMBER_CLASSES_GIVEN)
    _ = len(x)  # (x and y read through their views during the fit: AGENTS.md part 6)
    _ = len(y)
    var cls = c_text("RandomForestClassifier")
    var name = c_text("classes_")
    var form = List[Int64](length=6, fill=0)
    capi_check(mojolearn_estimator_attribute_form(Int(cls.unsafe_ptr()), rf.handle, Int(name.unsafe_ptr()),
                                                  Int(form.unsafe_ptr())))
    require(Int(form[5]) == MEMBER_BOOL32, "classes_ of a fit on BOOL32 labels is presented as dtype "
            + String(form[5]) + ", not MEMBER_BOOL32 (22)")
    var got = List[Int32](length=2, fill=-1)
    var shape = List[Int64](length=3, fill=0)  # rows, cols, dtype
    var at = Int(shape.unsafe_ptr())
    capi_check(mojolearn_estimator_attribute(Int(cls.unsafe_ptr()), rf.handle, Int(name.unsafe_ptr()),
                                             Int(got.unsafe_ptr()), 8, MEMBER_BOOL32, at, at + 8, at + 16))
    require(Int(shape[0]) * Int(shape[1]) == 2 and got[0] == 0 and got[1] == 1,
            "classes_ read as BOOL32 is not [0, 1]: " + String(got[0]) + ", " + String(got[1]))
    # lane w60-live-state (box job cpc1-0003 row 12, "state ... is not a live Forest state"): `rf` was last named as
    # the argument `rf.handle` of the read above, so Mojo freed the forest (its Member's __del__) before the C call ran
    # (AGENTS.md part 6: a local goes at its last named use); named again here, after both C calls
    _ = rf.handle
    _ = len(cls)
    _ = len(name)
    _ = len(form)
    _ = len(shape)
    _ = len(got)


def _float_past_int64() raises:
    var huge = Float64(18446744073709551616.0)  # 2.0**64: finite, outside [-2**63, 2**63)
    var words = String("does not fit the member's int64 word")
    var forest = Member(String("RandomForestClassifier"), one_key("random_state"), one_value(named_float(huge)))
    expect_words(_fit_refusal(forest, blobs_x(), 12, 2, _codes_f64(blobs_codes())), words,
                 "RandomForestClassifier(random_state=2.0**64).fit")
    var nmf = Member(String("NMF"), one_key("n_components"), one_value(named_float(huge)))
    expect_words(_fit_refusal(nmf, blobs_x(), 12, 2, List[Float64]()), words, "NMF(n_components=2.0**64).fit")


def _bagging_weighted_no_bootstrap_notice() raises:
    var keys: List[String] = ["n_estimators", "bootstrap", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_bool(False))
    values.append(named_int(0))
    var bag = Member(String("BaggingClassifier"), keys^, values^)
    var w = List[Float32](length=12, fill=1.0)
    fit_w(bag, blobs_x(), 12, 2, _codes_f64(blobs_codes()), w)
    var want = String("When fitting BaggingClassifier with sample_weight it is recommended to use bootstrap=True, "
                      + "got False.")
    var found = bag.notices()
    var seen = False
    for k in range(found.count()):  # small-loop(the fit's notices: a few)
        if found.texts[k] == want and notice_category_name(found.categories[k]) == "UserWarning":
            seen = True
    require(seen, "BaggingClassifier(bootstrap=False).fit with sample_weight left no UserWarning '" + want + "' ("
            + String(found.count()) + " notices)")


def refusals_case(unit: Int) raises:
    if unit == 0:
        _kriging()
    elif unit == 1:
        _bagging_nan()
    elif unit == 2:
        _scaler_inf_nan()
    elif unit == 3:
        _imputer()
    elif unit == 4:
        _cv_score_nan()
    elif unit == 5:
        _cvp_transform()
    elif unit == 6:
        _cvp_nan()
    elif unit == 7:
        _calibrated()
    elif unit == 8:
        _fit_vs_partial()
    elif unit == 9:
        _scaler_save_load()
    elif unit == 10:
        _rfe_no_round()
    elif unit == 11:
        _scaler_vector_x()
    elif unit == 12:
        _forest_bool32_classes()
    elif unit == 13:
        _float_past_int64()
    else:
        _bagging_weighted_no_bootstrap_notice()


def run_checks() raises:
    check_cases_serial("parity_a refusals", PARITY_REFUSALS_CASES, refusals_case)


def test_single_row_refusals() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
