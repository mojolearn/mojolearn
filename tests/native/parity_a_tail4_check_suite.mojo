# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The single owed rows of checks-a run 4 (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests: python_capi/tests/test_parity_*.py on
origin/archive/python-tests-disaster-20261209 (the function named per case). Every reference is the old test's literal,
an invariant it asserted (equal bytes, a shape, a refusal's words) or a definition computed here in float64.

    0  oR111 test_parity_dbscan `test_precomputed_prediction_refusal_precedes_eps_validation`: DBSCAN(metric=
       'precomputed', algorithm='rbc', eps=-1, prediction_data=True).fit(zeros 5x5) is refused naming
       prediction_data=True with metric='precomputed' (that refusal comes before the eps check)
    1  oR159 test_parity_gbdt_options `test_ctr_lookup_unseen_seen_once_and_nan`: GradientBoosting.from_text (was
       HostGBDT) over the old CTR-table text
       predicts [1, 1, 0.5, 0.25, 0.25] for codes 0, 1, 2, 3, 40; NaN, 1.5 and -1 refused by name
    2  oR160 `test_tensor_combination_and_past_cardinality`: the tensor CTR text predicts [1, 1, 0.5, 0.5, 0.25];
       NaN refused "cannot quantize NaN"
    3  oR188 test_parity_geostat `test_vario_estimate_directional_shape`: two directions, one bin: gamma is (2, 1)
    4  oR211 test_parity_host_models `test_a_file_of_another_format_refuses_by_its_tag`: a model file whose format is
       'mojolearn-kmeans-0' is refused naming that tag (the file written by the core's archive writer)
    5  oR213 `test_saved_radius_sorted_ties_and_empty_rows`: NearestNeighbors(radius=1.5) (RadiusNeighbors until its
       merge, w520-s2) under euclidean, manhattan,
       chebyshev and minkowski p=3, saved and loaded: radius_neighbors(sort_results=True) of the loaded model has the
       fitted model's bytes; the far query's row is empty; the first query's first three indices are 0, 1, 2 (ties
       sorted by index)
    6  oR227 test_parity_iforest `test_host_column_loads_scores_and_resaves_a_saved_forest`: a loaded IsolationForest
       scores the query as the fitted one (after the training rows are overwritten), and so does a re-save
    7  oR255 test_parity_ivf_embedding `test_ivf_load_refuses_a_cast_and_a_shape`: a saved IVFIndex whose list_indices
       is int64 is refused "refusing to cast"; one with a list_indices one short is refused ("not")
    8  oR256 `test_ivf_search_refuses_a_metric_the_index_was_not_built_under`: an index fitted under 'euclidean' then
       set to 'sqeuclidean' does not answer a search: refused naming the metric (at set_params or at the search)
    9  oR263 test_parity_kde `test_kde_weighted_fit_outputs_and_refit`: weights [1, 2, 1]: score_samples has 3 values,
       score is one finite number, an unweighted refit fits
   10  oR275 test_parity_kernel_methods `test_kernel_ridge_matches_the_stored_scikit_learn_prediction`: KernelRidge
       chi2 (gamma None = 1.0, alpha 1) and additive_chi2 (alpha 400) predict the definition (K + alpha I)^-1 y
       solved in float64 here, rtol 2e-3 atol 2e-3 (the old tolerance)
   11  oR278 test_parity_kpca `test_kpca_public_method_shapes`: linear / rbf / precomputed: fit_transform (6, 2),
       transform of two rows (2, 2), refit fits; precomputed on K = X X^T matches linear on X by magnitude (w22-core)
   12  oR299 test_parity_linear_e3 `test_predict_is_float32_words_and_score_a_float`: Ridge and LinearRegression
       predict 5 values and score one finite number
   13  oR315 test_parity_verifier_gap_methods `test_theta_variant_public_batch_and_single_shapes`: DynamicTheta and
       OptimizedTheta: two series give a (2, 7) forecast, one series 7 values
   14  oR318 `test_residual_dropout_rejects_invalid_probability`: residual_dropout and its backward refuse p = -0.1
       and p = 1.0 (ValueError)
   15  oR327 test_parity_fit_loop `test_fit_loop_after_fit`: fit_loop_ is (iterations, milliseconds >= 0) and the
       iterations are n_iter_ and the cap, for NMF, FastICA, FactorAnalysis, AlternatingLeastSquares,
       LabelPropagation, LabelSpreading, TSNE (the old cases' settings)
   16  oR328 test_parity_cpu_training `test_gradient_boosting_rmse_seeds_a_bias_and_repeats`: GradientBoosting(loss=
       'RMSE', boost_from_average unset): two fits give the same model text and predictions, the text carries a
       "\\nbias " record and bias_ != 0
   17  oR350 test_parity_mlp `test_class_vocabulary_keeps_large_integers_distinct_from_rounded_float_labels`: int64
       classes 2**53 + 3 and 2**53 + 12 are two classes; a float label 2**53 + 4 is refused "not one of the fitted
       classes"; float classes are refused "classes must match"; the state is unchanged
   18  oR402 test_parity_cholesky_surface `test_cholesky_solve_outputs`: solve of a (24, 3) right-hand side is 72
       values, of one column 24 values, and (identical mode) that column's bits are the batch's column 0
   19  oR415 test_parity_lrsched `test_an_edit_the_admission_refuses_raises_at_the_call`: warmup_steps = 'not a number' (lane w690: peak_lr left with lane w662)
       never answers (refused at the edit or at the next lr_at); a valid edit then answers as a fresh schedule
   20  oR425 test_parity_manifold `test_ignored_target_is_still_checked`: ClassicalMDS, Isomap, LocallyLinearEmbedding,
       MDS and TSNE refuse an ignored y of 5 rows for 6 ("inconsistent numbers of samples"), an infinite y ("NaN or
       infinity") and a complex y ("omplex")
   21  oR560 test_parity_nativelayout `test_nearest_centroid_predicts_its_labels_of_every_kind`: labels int64 extremes,
       bool, float and non-ASCII text: predict answers [a, a, b] in the labels' own kind (the middle query is
       equidistant: the first class wins)
   22  oR562 test_parity_nativeowners `test_parallel_forest_predictor_snapshot_and_repeated_close` (GPU library):
       lane w540-p4 (NO_DUPLICATES P4): the retired forest predictor holder is the forest's own devices; RandomForestRegressor
       (devices=[0], what a C caller gives on one GPU: the ordinary path) fits and predicts the plain forest's bytes, twice,
       and follows a refit; the two-rank predict is the verify's multi-driver check of identity.forest-devices.predict. (close / close twice / predict after close: the language's release of the handle,
       C.)
   23  oR535 test_parity_msel `test_a_multi_gpu_driver_takes_the_default_and_the_gpu_member` (GPU library):
       Ridge(device=None, devices=(0,)) and Ridge(device='gpu', devices=(0,)) (the Gram driver of the estimator's own fit;
       was the function fit_gram_estimator, lane w520-d2) fit coef_ to Ridge.fit's bits
       (identical mode) and keeps the member's device
   24  oR199 test_parity_fingerprint `test_svm_fingerprint_kernel_refusals`: SVC(kernel='tanimoto') on packed bytes:
       float rows refused naming packbits, a narrower query refused naming packed bytes, saved and loaded
       it predicts the same labels, SVR(kernel='minmax') of negative counts refused, degree=2 ignored as scikit-learn's; set to 'rbf' it fits
       float rows and predicts 40 labels
   25  oR201 test_parity_gp_fingerprint `test_packed_words_are_their_bits`: a GPR(kernel='tanimoto') fitted on packed
       uint8 rows has n_features_in_ = the bit count, X_train_ the 0/1 rows and predicts the 0/1 fit's bits; a uint64
       view of the same words predicts the same; GPC on packed rows counts bits; int16 rows count their columns
   26  oR151 test_parity_gbdt_options `test_boost_from_average_bias_is_catboost_cpu_bits`: bias_ of MAE / Quantile
       0.25 / 0.5 / MAPE equals CatBoost 1.2.10 CPU's float64 bits on the 40 stored cases (the inputs are the old
       NumPy draw, written by tools/oracle/gen_parity_catboost_bias.py into fixtures/parity_catboost_bias; the bits
       are the old test's literals)
   27  oR89 test_parity_cnn `test_conv_repeat` / `test_pools_repeat` / `test_batchnorm_and_basic_block_repeat` /
       `test_graph_layers_repeat`: a big call, a small call and the big call again give the same bytes (Conv2d,
       MaxPool2d, AvgPool2d, BatchNorm2d + BasicBlock, GCNConv / SAGEConv; forward, backward and the gradients)
   28  oR90 `test_trainer_repeat`: CNNClassifier sgd and adam fits of 100 rows repeat to the same losses, weights and
       probabilities after a fit of 7 rows
   29  oR314 test_parity_numeric_profile `test_the_loader_refuses_a_profile_before_it_reads_the_path`: CausalLM.load of
       a missing path refuses 'nonsense_v9', 'int8_v1' ("not offered") and a profile dict naming 'no_such_part' before
       the path; none and 'fp32_v1' reach the missing path
   30  (lane w7-core) KernelPCA(fit_inverse_transform=True), scikit-learn's `_fit_inverse_transform` /
       `inverse_transform`: the linear closed form derived by hand (`_kpca_inverse_exact`: dual_coef_ and the round
       trip); rbf / poly / sigmoid / laplacian / cosine against the definition (K(Xt, Xt) + alpha I)^-1 X solved in
       float64 here from the model's X_transformed_fit_ (rtol 2e-3 atol 2e-3, case 10's); refusals: precomputed
       ("Cannot fit_inverse_transform with a precomputed kernel."), inverse_transform without the flag (scikit-learn's
       NotFittedError words), chi2 on the centered (negative) transformed rows
   31  lu_factor then lu_solve the way every language but Python and C calls them: lu_factor's outputs lu, piv, a and
       pair given back by name (the RESULT is freed when lu_factor returns, so lu_and_piv cannot be held). Both the
       plain pair and the kept pair's arrays solve [[4, 3], [6, 3]] x = [10, 12] to x = [1, 2] (float32, 1e-5); pair is
       0 or 1, and in identical 0 with no a on every column (the RESULT, and so its digest, is the CPU column's); pair 1
       without a, pairs 2 and 5, and lu_and_piv beside the arrays are refused in their words
   32  load_model of a saved IsolationForest (was host_model(path) by name, deleted 2026-12-17) answers a state on
       this library's column that predicts the fitted model's bits

Not written here: oR258 (`test_ivf_search_refuses_an_unordered_or_repeated_list`) is PRODUCT GAP 4 (checks-a-RESULT.md):
the core checks list_indices' dtype and length only (core/native_archive_reader.mojo:2294-2295), never its order or
repeats, and the host search reads it as given.
"""
from std.math import isfinite
from checks.libm_ref import exp, tanh, sqrt
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require, fixture_path, read_fixture_bytes, read_f32_file
from native.parity_a_public import (
    has, expect_words, expect_none, one_key, one_value, made, plain, fit_y, fit_refused, predict64, pseudo, same_f32,
    same_f64, same_i32, same_bytes, call, call_refusal, line_x, line_y, NdArg, nd_f32, nd_i64, nd_absent, admit_simple, fields_bytes,
    same_byte_lists, field_shape, shape_is, ints2, ints3, ints4, kv_add, linked_cpu, head_f32, adopt_output,
)
from native.parity_a_files import (
    tag_file, saved_members, saved_index, saved_bytes, i32_words, i64_payload_of_i32, codec_self_check, scratch_dir,
    drop_dir, write_bytes,
)
from mojo_api.member import (
    Member, Value, NamedOutputs, named_text, named_int, named_float, named_bool, named_none, named_array,
    named_integers, f32_matrix, apply_float64,
)
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import (
    GradientBoosting, NearestNeighbors, IsolationForest, IVFIndex, KernelDensity, KernelRidge, KernelPCA, Ridge,
    LinearRegression, Cholesky, ConstantWithWarmupLR, MLPClassifier, CNNClassifier,
)
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U64, MEMBER_I16, MEMBER_BOOL, MEMBER_C128,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_TRANSFORM, MEMBER_CLASSES_GIVEN, MODE_IDENTICAL,
)
from mojo_api.capi_pack import core_column
from mojo_api.member import named_dict

comptime PARITY_TAIL4_CASES = 33


def _keys(a: String, b: String) -> List[String]:
    var out: List[String] = [a, b]
    return out^


def _vals(var a: SchemaValue, var b: SchemaValue) -> List[SchemaValue]:
    var out = List[SchemaValue]()
    out.append(a^)
    out.append(b^)
    return out^


def _refused(problem: String, word: String, what: String) raises:
    expect_words(problem, word, what)


# ---- 0 DBSCAN


def _dbscan_precedence() raises:
    var keys: List[String] = ["eps", "min_samples", "metric", "algorithm", "prediction_data"]
    var values = List[SchemaValue]()
    values.append(named_float(-1.0))
    values.append(named_int(2))
    values.append(named_text("precomputed"))
    values.append(named_text("rbc"))
    values.append(named_bool(True))
    var problem = String("")
    try:
        var m = made(String("DBSCAN"), keys, values)
        var zeros = List[Float32](length=25, fill=0.0)
        problem = fit_refused(m, zeros, 5, 5, List[Float64](), 0, 0)
    except error:
        problem = String(error)
    _refused(problem, "prediction_data=True", "DBSCAN(precomputed, eps=-1, prediction_data=True)")
    _refused(problem, "precomputed", "DBSCAN(precomputed, eps=-1, prediction_data=True)")


# ---- 1 / 2 GradientBoosting.from_text (was HostGBDT) CTR texts (the old test's literals)


def _ctr_text() -> String:
    return (String("format mojolearn-model 2\n")
        + "features 1 0\ntrees 1\nlosses 0\nctr_columns 1\n"
        + "feature 0 folds 2 one_hot 0 type ctr nan as_is borders 2 0.05/3d4ccccd 0.2/3e4ccccd\n"
        + "ctr_table 0 source 0 type FeatureFreq prior_num 0/00000000 prior_denom 1/3f800000 "
        + "shift 0/00000000 scale 1/3f800000 denom 10 classes 0 target_border 0 entries 3\n"
        + "ctr_entry 0 0 6\nctr_entry 0 1 3\nctr_entry 0 2 1\n"
        + "tree 0 depth 2 dim 1 weights 0\nsplit 0 0 0 0\nsplit 0 1 0 1\n"
        + "leaf 0 0 0.25/3e800000\nleaf 0 1 0.5/3f000000\nleaf 0 2 0.75/3f400000\nleaf 0 3 1/3f800000\n")


def _tensor_text() -> String:
    return (String("format mojolearn-model 2\n")
        + "features 3 3\ntrees 1\nlosses 0\ntensor_ctr_registry 2 1\n"
        + "feature_freq_tensor 2 hash_hi 1728849600 hash_lo 1827803631 sources 2 0 1 cardinalities 2 2 2 splits 0 "
        + "classes 0 target_border -1 prior_bits 0 1065353216 denominator 10 counts 4 5 3 1 1\n"
        + "feature 0 folds 1 one_hot 1 type cat nan as_is borders 1 0.5/3f000000\n"
        + "feature 1 folds 1 one_hot 1 type cat nan as_is borders 1 0.5/3f000000\n"
        + "feature 2 folds 2 one_hot 0 type tensor_ctr nan as_is borders 2 0.05/3d4ccccd 0.2/3e4ccccd\n"
        + "tree 0 depth 2 dim 1 weights 0\nsplit 0 0 2 0\nsplit 0 1 2 1\n"
        + "leaf 0 0 0.25/3e800000\nleaf 0 1 0.5/3f000000\nleaf 0 2 0.75/3f400000\nleaf 0 3 1/3f800000\n")


def _host_gbdt(text: String, inputs: Int) raises -> GradientBoosting:
    """GradientBoosting.from_text (was HostGBDT) of a saved model text: the booster on this library's column."""
    var keys: List[String] = [String("loss_function"), String("text"), String("n_features_in"), String("approx_dim")]
    var values = List[SchemaValue]()
    values.append(named_text(String("RMSE")))
    values.append(named_text(text))
    values.append(named_int(inputs))
    values.append(named_int(1))
    return GradientBoosting.from_text(keys^, values^)


def _host_refusal(mut h: GradientBoosting, x: List[Float32], cols: Int) -> String:
    try:
        _ = h.predict(x, 1, cols)
    except problem:
        return String(problem)
    return String("")


def _ctr_lookup() raises:
    var h = _host_gbdt(_ctr_text(), 1)
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 40.0]
    var got = h.predict(x, 5, 1)
    var want: List[Float32] = [1.0, 1.0, 0.5, 0.25, 0.25]
    require(same_f32(got, want), "the CTR table text does not predict [1, 1, 0.5, 0.25, 0.25]")
    var nan: List[Float32] = [Float32(0.0) / Float32(0.0)]
    _refused(_host_refusal(h, nan, 1), "is not finite", "a NaN category code")
    var half: List[Float32] = [1.5]
    _refused(_host_refusal(h, half, 1), "exact non-negative integer code", "a category code 1.5")
    var negative: List[Float32] = [-1.0]
    _refused(_host_refusal(h, negative, 1), "outside the UInt32 code range", "a category code -1")


def _tensor_ctr() raises:
    var h = _host_gbdt(_tensor_text(), 2)
    var x: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 2.0, 0.0]
    var got = h.predict(x, 5, 2)
    var want: List[Float32] = [1.0, 1.0, 0.5, 0.5, 0.25]
    require(same_f32(got, want), "the tensor CTR text does not predict [1, 1, 0.5, 0.5, 0.25]")
    var nan: List[Float32] = [Float32(0.0) / Float32(0.0), 0.0]
    _refused(_host_refusal(h, nan, 2), "cannot quantize NaN", "a NaN source code of a tensor CTR")


# ---- 3 vario_estimate


def _vario_shape() raises:
    var pos: List[Float32] = [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # (dim 2, 4 points)
    var field: List[Float32] = [0.0, 1.0, 2.0, 5.0]
    var edges: List[Float32] = [0.5, 1.5]
    var direction: List[Float32] = [1.0, 0.0, 0.0, 2.0]  # two directions of dim 2
    var akeys: List[String] = ["pos", "field", "bin_edges", "direction"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(pos^, 2, 4))
    arrays.append(FunctionArray.f32(field^, 4, 0))
    arrays.append(FunctionArray.f32(edges^, 2, 0))
    arrays.append(FunctionArray.f32(direction^, 2, 2))
    var out = call(String("vario_estimate"), List[String](), List[SchemaValue](), akeys, arrays)
    var k = out.index(String("gamma"))
    require(k >= 0, "vario_estimate answered no gamma")
    require(out.rows[k] == 2 and out.cols[k] == 1 and len(out.values[k]) == 2,
            "gamma of two directions and one bin is not (2, 1): (" + String(out.rows[k]) + ", " + String(out.cols[k])
            + ")")


# ---- 4 a file of another format


def _other_format() raises:
    var bytes = tag_file(String("mojolearn-kmeans-0"), String("KMeans"))
    var problem = String("")
    try:
        var m = Member.load(bytes)
        _ = m.family()
    except error:
        problem = String(error)
    _refused(problem, "mojolearn-kmeans-0", "a KMeans file of format mojolearn-kmeans-0")


# ---- 5 NearestNeighbors(radius=) saved: sorted ties and empty rows


def _radius_one(metric: String, p: Float64) raises:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 2.0, 1.0, 1.0]
    var q: List[Float32] = [0.0, 0.0, 10.0, 10.0, 1.0, 0.0]
    # (w520-s2: RadiusNeighbors was merged into NearestNeighbors, plan P10; its radius rides in its model file)
    var model = NearestNeighbors(radius=1.5, metric=metric, p=p)
    model.fit(x, 5, 2)
    var back = NearestNeighbors.load(model.save_bytes())
    var want = model.radius_neighbors(q, 3, 2, sort_results=Optional[Bool](True))
    var got = back.radius_neighbors(q, 3, 2, sort_results=Optional[Bool](True))
    require(same_byte_lists(fields_bytes(got), fields_bytes(want)), metric + ": the loaded model's rows differ")
    var indptr = got.ints(String("indptr"))
    var indices = got.ints(String("indices"))
    require(len(indptr) == 4 and indptr[2] == indptr[1], metric + ": the far query's row is not empty")
    require(indptr[1] >= 3 and indices[0] == 0 and indices[1] == 1 and indices[2] == 2,
            metric + ": the first query's sorted row does not start 0, 1, 2")


def _radius_saved() raises:
    _radius_one(String("euclidean"), 2.0)
    _radius_one(String("manhattan"), 2.0)
    _radius_one(String("chebyshev"), 2.0)
    _radius_one(String("minkowski"), 3.0)


# ---- 6 IsolationForest save / load / re-save


def _iforest_saved() raises:
    var x = pseudo(200 * 3, 71)
    var q = pseudo(10 * 3, 72)
    var model = IsolationForest(n_estimators=8, max_samples=Optional[Value](Value.integer(64)),
                                contamination=Optional[Value](Value.number(0.1)), random_state=Optional[Int](13))
    model.fit(x, 200, 3)
    var before = model.score_samples(q, 10, 3)
    for i in range(len(x)):  # small-loop(fixture rows): the caller's rows are overwritten after the fit
        x[i] = 0.0
    var loaded = IsolationForest.load(model.save_bytes())
    require(same_f64(loaded.score_samples(q, 10, 3), before), "a loaded IsolationForest scores other bits")
    var again = IsolationForest.load(loaded.save_bytes())
    require(same_f64(again.score_samples(q, 10, 3), before), "a re-saved IsolationForest scores other bits")


# ---- 7 / 8 IVFIndex


def _ivf(metric: String) raises -> IVFIndex:
    var x = pseudo(64 * 4, 81)
    var m = IVFIndex(Optional[Value](Value.integer(4)), Optional[Value](Value.integer(4)),
                     metric=Optional[Value](Value.text(metric)))
    m.fit(x, 64, 4)
    return m^


def _ivf_load_refusal(bytes: List[UInt8]) -> String:
    try:
        var m = IVFIndex.load(bytes)
        _ = m.member.family()
    except problem:
        return String(problem)
    return String("")


def _ivf_load_refusals() raises:
    var m = _ivf(String("sqeuclidean"))
    var members = saved_members(m.save_bytes())
    var at = saved_index(members, String("list_indices"))
    var words = i32_words(members[at].payload)
    # int64 list_indices: the loader refuses the cast
    var cast = saved_members(m.save_bytes())
    cast[at].dtype = String("<i8")
    cast[at].width = 8
    cast[at].payload = i64_payload_of_i32(words)
    _refused(_ivf_load_refusal(saved_bytes(cast)), "refusing to cast", "an IVF file with int64 list_indices")
    # one row short
    var short = saved_members(m.save_bytes())
    var n = len(words)
    short[at].shape = [n - 1]
    short[at].payload.resize(4 * (n - 1), UInt8(0))
    _refused(_ivf_load_refusal(saved_bytes(short)), "not", "an IVF file whose list_indices is one short")


def _ivf_metric() raises:
    var m = _ivf(String("euclidean"))
    var q = pseudo(4, 82)
    var problem = String("")
    try:
        m.member.set_params(one_key("metric"), one_value(named_text("sqeuclidean")))
        var r = m.search(q, 1, 4)
        _ = r.result
    except error:
        problem = String(error)
    _refused(problem, "metric", "a search of an index fitted under 'euclidean' set to 'sqeuclidean'")


# ---- 9 KernelDensity weighted


def _kde_weighted() raises:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.5, -0.5, 1.0]
    var w: List[Float32] = [1.0, 2.0, 1.0]
    var m = KernelDensity()
    m.fit(x, 3, 2, w)
    require(len(m.score_samples(x, 3, 2)) == 3, "score_samples of three rows is not three values")
    require(isfinite(m.score(x, 3, 2)), "score is not one finite number")
    m.fit(x, 3, 2)
    require(len(m.score_samples(x, 3, 2)) == 3, "an unweighted refit does not score three rows")


# ---- 10 KernelRidge by its definition


def _chi2_rows() -> List[Float32]:
    """12 rows x 4 of |values| with every seventh row's column 2 set to 0 (as the old draw zeroed x[::7, 2])."""
    var x = pseudo(48, 91)
    for i in range(48):  # small-loop(fixture values)
        x[i] = abs(x[i])
    x[0 * 4 + 2] = 0.0
    x[7 * 4 + 2] = 0.0
    return x^


def _krr_reference(x: List[Float32], y: List[Float32], n: Int, d: Int, additive: Bool, gamma: Float64,
                   alpha: Float64) -> List[Float64]:
    """scikit-learn's KernelRidge on the training rows by its definition: K the chi2 kernel exp(-gamma * sum((a - b)^2
    / (a + b))) or the additive chi2 kernel -sum((a - b)^2 / (a + b)) (a term with a + b = 0 is 0), dual = (K + alpha
    I)^-1 y by Gaussian elimination with partial pivoting in float64, prediction = K dual."""
    var k = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(n):  # small-loop(fixture rows)
            var s = Float64(0.0)
            for c in range(d):  # small-loop(features)
                var a = Float64(x[i * d + c])
                var b = Float64(x[j * d + c])
                if a + b != 0.0:
                    s += (a - b) * (a - b) / (a + b)
            k[i * n + j] = -s if additive else exp(-gamma * s)
    var m = List[Float64](length=n * (n + 1), fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(n):  # small-loop(fixture rows)
            m[i * (n + 1) + j] = k[i * n + j] + (alpha if i == j else 0.0)
        m[i * (n + 1) + n] = Float64(y[i])
    for col in range(n):  # small-loop(elimination)
        var pivot = col
        for r in range(col + 1, n):  # small-loop(rows below)
            if abs(m[r * (n + 1) + col]) > abs(m[pivot * (n + 1) + col]):
                pivot = r
        if pivot != col:
            for c in range(n + 1):  # small-loop(the row)
                var t = m[col * (n + 1) + c]
                m[col * (n + 1) + c] = m[pivot * (n + 1) + c]
                m[pivot * (n + 1) + c] = t
        for r in range(n):  # small-loop(rows)
            if r != col:
                var f = m[r * (n + 1) + col] / m[col * (n + 1) + col]
                for c in range(col, n + 1):  # small-loop(the row)
                    m[r * (n + 1) + c] -= f * m[col * (n + 1) + c]
    var dual = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        dual[i] = m[i * (n + 1) + n] / m[i * (n + 1) + i]
    var pred = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        var s = Float64(0.0)
        for j in range(n):  # small-loop(fixture rows)
            s += k[i * n + j] * dual[j]
        pred[i] = s
    return pred^


def _krr_close(got: List[Float32], want: List[Float64], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " predictions")
    for i in range(len(want)):  # small-loop(fixture rows)
        var err = abs(Float64(got[i]) - want[i])
        require(err <= 2e-3 + 2e-3 * abs(want[i]), what + ": row " + String(i) + " predicts " + String(got[i])
                + ", the definition " + String(want[i]))


def _krr() raises:
    var x = _chi2_rows()
    var w: List[Float32] = [0.5, -1.0, 2.0, 0.25]
    var y = List[Float32](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        for c in range(4):  # small-loop(features)
            y[i] += x[i * 4 + c] * w[c]
    var chi2 = KernelRidge(1.0, kernel=String("chi2"))
    chi2.fit(x, y, 12, 4)
    _krr_close(chi2.predict(x, 12, 4), _krr_reference(x, y, 12, 4, False, 1.0, 1.0), "KernelRidge(chi2, gamma None)")
    var additive = KernelRidge(400.0, kernel=String("additive_chi2"))
    additive.fit(x, y, 12, 4)
    _krr_close(additive.predict(x, 12, 4), _krr_reference(x, y, 12, 4, True, 1.0, 400.0),
               "KernelRidge(additive_chi2, alpha 400)")


# ---- 11 KernelPCA shapes


def _kpca_rows() -> List[Float32]:
    var x: List[Float32] = [1, 2, 1, 3, 1, 2, 1, 1, 4, 2, 3, 1, 1, 2, 2, 4, 1, 1]
    return x^


def _kpca_one(kernel: String) raises -> List[Float32]:
    """fit_transform (6, 2) then transform of two rows (2, 2), appended in that order (16 values)."""
    var x = _kpca_rows()
    var source = x.copy()
    var width = 3
    if kernel == "precomputed":
        source = List[Float32](length=36, fill=0.0)
        for i in range(6):  # small-loop(fixture rows)
            for j in range(6):  # small-loop(fixture rows)
                var s = Float32(0.0)
                for c in range(3):  # small-loop(features)
                    s += x[i * 3 + c] * x[j * 3 + c]
                source[i * 6 + j] = s
        width = 6
    var m = KernelPCA(Optional[Int](2), kernel=kernel, numeric_mode=Optional[String](String("identical")))
    var result = m.fit_transform(source, 6, width)
    require(len(result) == 12, kernel + ": fit_transform is not (6, 2)")
    var two = List[Float32](capacity=2 * width)
    for i in range(2 * width):  # small-loop(two rows)
        two.append(source[i])
    var projected = m.transform(two, 2, width)
    require(len(projected) == 4, kernel + ": transform of two rows is not (2, 2)")
    for v in projected:  # small-loop(four values)
        result.append(v)
    m.fit(source, 6, width)
    return result^


def _kpca_shapes() raises:
    """Lane w22-core: beyond the shapes, kernel='precomputed' on K = X X^T (computed in this file, a square K at fit
    and the rectangular K(X[:2], X) at transform) is by definition KernelPCA(linear) on X: the same centered kernel,
    so the same eigenpairs and projections up to each component's sign (scikit-learn's svd_flip-free eigh). Compared
    per value by magnitude, atol 1e-3 + rtol 1e-3 (float32 kernels summed in different orders)."""
    var linear = _kpca_one(String("linear"))
    _ = _kpca_one(String("rbf"))
    var pre = _kpca_one(String("precomputed"))
    for i in range(16):  # small-loop(sixteen values)
        var a = abs(Float64(linear[i]))
        var b = abs(Float64(pre[i]))
        require(abs(a - b) <= 1e-3 + 1e-3 * a, "KernelPCA(precomputed) on X X^T differs from KernelPCA(linear) at "
            + String(i) + ": " + String(pre[i]) + " vs " + String(linear[i]))


# ---- 30 KernelPCA fit_inverse_transform (lane w7-core)


def _kp_kernel_value(kernel: String, a: List[Float32], i: Int, b: List[Float32], j: Int, width: Int,
                     gamma: Float64) -> Float64:
    """scikit-learn's pairwise kernels by their definitions (sklearn.metrics.pairwise), float64, degree 3, coef0 1:
    linear a.b; poly (gamma a.b + 1)^3; rbf exp(-gamma |a - b|^2); sigmoid tanh(gamma a.b + 1); laplacian
    exp(-gamma |a - b|_1); cosine a.b / (|a| |b|)."""
    var dot = Float64(0.0)
    var sq = Float64(0.0)
    var l1 = Float64(0.0)
    var na = Float64(0.0)
    var nb = Float64(0.0)
    for c in range(width):  # small-loop(features)
        var x = Float64(a[i * width + c])
        var y = Float64(b[j * width + c])
        dot += x * y
        sq += (x - y) * (x - y)
        l1 += abs(x - y)
        na += x * x
        nb += y * y
    if kernel == "poly":
        var base = gamma * dot + 1.0
        return base * base * base
    if kernel == "rbf":
        return exp(-gamma * sq)
    if kernel == "sigmoid":
        return tanh(gamma * dot + 1.0)
    if kernel == "laplacian":
        return exp(-gamma * l1)
    if kernel == "cosine":
        return dot / (sqrt(na) * sqrt(nb)) if na > 0.0 and nb > 0.0 else 0.0
    return dot


def _kp_close(got: List[Float32], want: List[Float64], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " values, want " + String(len(want)))
    for i in range(len(want)):  # small-loop(fixture values)
        var err = abs(Float64(got[i]) - want[i])
        require(err <= 2e-3 + 2e-3 * abs(want[i]), what + ": value " + String(i) + " is " + String(got[i])
                + ", the definition " + String(want[i]))


def _kp_preimage_reference(kernel: String, xt: List[Float32], n: Int, k: Int, x: List[Float32], d: Int,
                           gamma: Float64, alpha: Float64) -> List[Float64]:
    """scikit-learn's `KernelPCA._fit_inverse_transform` and `inverse_transform` by definition: dual_coef_ =
    (K(Xt, Xt) + alpha I)^-1 X by Gauss-Jordan elimination with partial pivoting in float64, then K(Xt, Xt) @
    dual_coef_. Answers dual_coef_ (n x d) then the round trip (n x d), row-major."""
    var kk = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(n):  # small-loop(fixture rows)
            kk[i * n + j] = _kp_kernel_value(kernel, xt, i, xt, j, k, gamma)
    var w = n + d
    var m = List[Float64](length=n * w, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(n):  # small-loop(fixture rows)
            m[i * w + j] = kk[i * n + j] + (alpha if i == j else 0.0)
        for c in range(d):  # small-loop(features)
            m[i * w + n + c] = Float64(x[i * d + c])
    for col in range(n):  # small-loop(elimination)
        var pivot = col
        for r in range(col + 1, n):  # small-loop(rows below)
            if abs(m[r * w + col]) > abs(m[pivot * w + col]):
                pivot = r
        if pivot != col:
            for c in range(w):  # small-loop(the row)
                var t = m[col * w + c]
                m[col * w + c] = m[pivot * w + c]
                m[pivot * w + c] = t
        for r in range(n):  # small-loop(rows)
            if r != col:
                var f = m[r * w + col] / m[col * w + col]
                for c in range(col, w):  # small-loop(the row)
                    m[r * w + c] -= f * m[col * w + c]
    var out = List[Float64](length=2 * n * d, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for c in range(d):  # small-loop(features)
            out[i * d + c] = m[i * w + n + c] / m[i * w + i]
    for i in range(n):  # small-loop(fixture rows)
        for c in range(d):  # small-loop(features)
            var s = Float64(0.0)
            for j in range(n):  # small-loop(fixture rows)
                s += kk[i * n + j] * out[j * d + c]
            out[n * d + i * d + c] = s
    return out^


def _kp_inverse_model(kernel: String, alpha: Float64) raises -> KernelPCA:
    return KernelPCA(Optional[Int](2), kernel=kernel, alpha=alpha, fit_inverse_transform=True,
                     numeric_mode=Optional[String](String("identical")))


def _kpca_inverse_exact() raises:
    """The closed form (derived by hand, scikit-learn semantics): X = [[0,0],[2,0],[0,2],[2,2]], linear kernel, both
    components kept. Xc = X - (1, 1) has orthogonal columns with Xc^T Xc = 4 I, the centered kernel is Kc = Xc Xc^T
    (eigenvalues 4, 4, 0, 0), and with both components kept K(Xt, Xt) = Xt Xt^T = Kc whatever eigenvector basis the
    solver picks. Kc 1 = 0 and Kc Xc = 4 Xc, so with alpha 1: dual_coef_ = (Kc + I)^-1 X = Xc / 5 + 1 (1, 1)^T =
    [[0.8,0.8],[1.2,0.8],[0.8,1.2],[1.2,1.2]], and inverse_transform(Xt) = Kc dual_coef_ = 4 Xc / 5 =
    [[-0.8,-0.8],[0.8,-0.8],[-0.8,0.8],[0.8,0.8]] (scikit-learn's pre-image does not restore the mean)."""
    var x: List[Float32] = [0, 0, 2, 0, 0, 2, 2, 2]
    var m = _kp_inverse_model(String("linear"), 1.0)
    var xt = m.fit_transform(x, 4, 2)
    require(len(xt) == 8, "KernelPCA(linear, fit_inverse_transform): fit_transform is not (4, 2)")
    require(same_f32(m.X_transformed_fit_(), xt), "KernelPCA(linear): X_transformed_fit_ is not fit_transform's bytes")
    var dual: List[Float64] = [0.8, 0.8, 1.2, 0.8, 0.8, 1.2, 1.2, 1.2]
    _kp_close(m.dual_coef_(), dual, "KernelPCA(linear, alpha 1) dual_coef_")
    var back: List[Float64] = [-0.8, -0.8, 0.8, -0.8, -0.8, 0.8, 0.8, 0.8]
    _kp_close(m.inverse_transform(xt, 4, 2), back, "KernelPCA(linear, alpha 1) inverse_transform(fit_transform(X))")


def _kpca_inverse_kernel(kernel: String) raises:
    """Every other kernel against the definition computed here from the model's own X_transformed_fit_ (the eigen
    basis is the solver's; the pre-image map is defined from it): gamma None = 1 / n_features, as float32."""
    var x = _kpca_rows()
    var alpha = 0.5
    var m = _kp_inverse_model(kernel, alpha)
    m.fit(x, 6, 3)
    var xt = m.X_transformed_fit_()
    require(len(xt) == 12, kernel + ": X_transformed_fit_ is not (6, 2)")
    var want = _kp_preimage_reference(kernel, xt, 6, 2, x, 3, Float64(Float32(1.0 / 3.0)), alpha)
    var dual_want = List[Float64](capacity=18)
    var back_want = List[Float64](capacity=18)
    for i in range(18):  # small-loop(fixture values)
        dual_want.append(want[i])
        back_want.append(want[18 + i])
    _kp_close(m.dual_coef_(), dual_want, "KernelPCA(" + kernel + ") dual_coef_")
    _kp_close(m.inverse_transform(xt, 6, 2), back_want, "KernelPCA(" + kernel + ") inverse_transform")


def _kpca_inverse_refusals() raises:
    var x = _kpca_rows()
    var problem = String("")
    try:
        var pre = _kp_inverse_model(String("precomputed"), 1.0)
        pre.fit(List[Float32](length=36, fill=1.0), 6, 6)
    except error:
        problem = String(error)
    _refused(problem, "Cannot fit_inverse_transform with a precomputed kernel", "KernelPCA(precomputed, inverse)")
    problem = String("")
    try:
        var plain_model = KernelPCA(Optional[Int](2), kernel=String("rbf"))
        plain_model.fit(x, 6, 3)
        _ = plain_model.inverse_transform(List[Float32](length=4, fill=0.0), 2, 2)
    except error:
        problem = String(error)
    _refused(problem, "fit_inverse_transform parameter was not set to True", "KernelPCA(rbf).inverse_transform")
    problem = String("")
    try:
        var chi2 = _kp_inverse_model(String("chi2"), 1.0)
        chi2.fit(x, 6, 3)
    except error:
        problem = String(error)
    # the transformed rows are centered (each column sums to 0), so they hold a negative value chi2 refuses
    _refused(problem, "negative", "KernelPCA(chi2, fit_inverse_transform)")


def _kpca_inverse() raises:
    _kpca_inverse_exact()
    var kernels: List[String] = ["rbf", "poly", "sigmoid", "laplacian", "cosine"]
    for i in range(len(kernels)):  # small-loop(kernels)
        _kpca_inverse_kernel(kernels[i])
    _kpca_inverse_refusals()


# ---- 12 linear predict / score


def _linear_outputs() raises:
    var x: List[Float32] = [0, 1, 1, 0, 1, 2, 2, -1, 3, 2]
    var y: List[Float32] = [1, 2, 4, 3, 8]
    var r = Ridge()
    r.fit(x, y, 5, 2)
    require(len(r.predict(x, 5, 2)) == 5 and isfinite(r.score(x, y, 5, 2)), "Ridge: predict / score")
    var l = LinearRegression()
    l.fit(x, y, 5, 2)
    require(len(l.predict(x, 5, 2)) == 5 and isfinite(l.score(x, y, 5, 2)), "LinearRegression: predict / score")


# ---- 13 Theta variants


def _theta_one(name: String) raises:
    var y = List[Float32](length=96, fill=0.0)
    for t in range(48):  # small-loop(observations)
        y[t] = Float32(20.0) + Float32(t) * Float32(0.1)
        y[48 + t] = Float32(30.0) + Float32(t) * Float32(0.2)
    var batch = made(name, _keys(String("season_length"), String("alpha")), _vals(named_int(1), named_float(0.3)))
    # the series as y (the schema's forecaster fit "y:F32[s,o]", no X; it was passed as X, refused as a missing y)
    batch.fit(MemberMatrix(), f32_matrix(y, 2, 48, "y"), MemberMatrix(), 0)
    var h_keys = one_key(String("h"))
    var r = batch.call_result(MEMBER_OP_PREDICT, -1, MemberMatrix(), MemberMatrix(), MemberMatrix(), h_keys,
                              one_value(named_int(7)))
    require(r.field_count() > 0, name + ": predict(7) answered nothing")
    var k = r.index(String("mean"))
    if k < 0:
        k = 0
    require(r.count_of(r.name_at(k)) == 14, name + ": two series do not forecast 2 x 7")
    var single = made(name, _keys(String("season_length"), String("alpha")), _vals(named_int(1), named_float(0.3)))
    var first = List[Float32](capacity=48)
    for t in range(48):  # small-loop(observations)
        first.append(y[t])
    single.fit(MemberMatrix(), f32_matrix(first, 1, 48, "y"), MemberMatrix(), 0)
    _ = len(first)  # viewed by the fit above (part 6)
    var s = single.call_result(MEMBER_OP_PREDICT, -1, MemberMatrix(), MemberMatrix(), MemberMatrix(), h_keys,
                               one_value(named_int(7)))
    var j = s.index(String("mean"))
    if j < 0:
        j = 0
    require(s.count_of(s.name_at(j)) == 7, name + ": one series does not forecast 7 values")


def _theta_shapes() raises:
    _theta_one(String("DynamicTheta"))
    _theta_one(String("OptimizedTheta"))


# ---- 14 residual_dropout


def _dropout_refusals() raises:
    var ps: List[Float64] = [-0.1, 1.0]
    for i in range(2):  # small-loop(the two probabilities)
        var forward_arrays = List[FunctionArray]()
        forward_arrays.append(FunctionArray.f32(List[Float32](length=6, fill=1.0), 2, 3))
        forward_arrays.append(FunctionArray.f32(List[Float32](length=6, fill=1.0), 2, 3))
        _refused(call_refusal(String("training.residual_dropout"), one_key("p"), one_value(named_float(ps[i])),
                              _keys(String("values"), String("residual")), forward_arrays),
                 "ValueError", "residual_dropout(p=" + String(ps[i]) + ")")
        var back_arrays = List[FunctionArray]()
        back_arrays.append(FunctionArray.f32(List[Float32](length=6, fill=1.0), 2, 3))
        _refused(call_refusal(String("training.residual_dropout_backward"), one_key("p"), one_value(named_float(ps[i])),
                              one_key(String("gradient")), back_arrays),
                 "ValueError", "residual_dropout_backward(p=" + String(ps[i]) + ")")


# ---- 15 fit_loop_


def _loop_of(m: Member, what: String, cap: Int, counted: Bool) raises:
    var loop = m.attribute_result(String("fit_loop_"))
    var iterations = loop.int_at(String("0"))
    var ms = loop.f64_at(String("1"))
    require(ms >= 0.0, what + ": fit_loop_ milliseconds " + String(ms))
    if counted:
        require(iterations == m.attribute_int(String("n_iter_")), what + ": fit_loop_ iterations are not n_iter_")
    if cap > 0:
        require(iterations == cap, what + ": fit_loop_ iterations " + String(iterations) + ", the cap " + String(cap))


def _unit_rows(n: Int, d: Int, seed: Int) -> List[Float32]:
    """[0, 1) rows (the old `default_rng().random`'s range)."""
    var x = pseudo(n * d, seed)
    for i in range(n * d):  # small-loop(fixture values)
        x[i] = (x[i] + Float32(1.0)) * Float32(0.5)
    return x^


def _fit_loops() raises:
    var none = List[Float64]()
    var k5: List[String] = ["n_components", "solver", "max_iter", "tol", "random_state"]
    var v5 = List[SchemaValue]()
    v5.append(named_int(2))
    v5.append(named_text("mu"))
    v5.append(named_int(4))
    v5.append(named_float(0.0))
    v5.append(named_int(0))
    var nmf = made(String("NMF"), k5, v5)
    fit_y(nmf, _unit_rows(30, 5, 1), 30, 5, none, 0, 0)
    _loop_of(nmf, "NMF", 4, True)
    var k4: List[String] = ["n_components", "max_iter", "tol", "random_state"]
    var v4 = List[SchemaValue]()
    v4.append(named_int(2))
    v4.append(named_int(4))
    v4.append(named_float(0.0))
    v4.append(named_int(0))
    var ica = made(String("FastICA"), k4, v4)
    fit_y(ica, _unit_rows(40, 3, 2), 40, 3, none, 0, 0)
    _loop_of(ica, "FastICA", 4, True)
    var k3: List[String] = ["n_components", "max_iter", "tol"]
    var v3 = List[SchemaValue]()
    v3.append(named_int(1))
    v3.append(named_int(4))
    v3.append(named_float(0.0))
    var fa = made(String("FactorAnalysis"), k3, v3)
    fit_y(fa, _unit_rows(40, 4, 3), 40, 4, none, 0, 0)
    _loop_of(fa, "FactorAnalysis", 0, True)
    var ka: List[String] = ["factors", "iterations", "random_state"]
    var va = List[SchemaValue]()
    va.append(named_int(2))
    va.append(named_int(3))
    va.append(named_int(0))
    var als = made(String("AlternatingLeastSquares"), ka, va)
    var inter = _unit_rows(20, 10, 4)
    for i in range(200):  # small-loop(fixture values)
        inter[i] = Float32(1.0) if inter[i] < Float32(0.3) else Float32(0.0)
    fit_y(als, inter, 20, 10, none, 0, 0)
    _loop_of(als, "AlternatingLeastSquares", 3, False)
    var semi_x = _unit_rows(60, 4, 5)
    var semi_y = List[Float64](length=60, fill=-1.0)
    for i in range(10):  # small-loop(the labelled rows)
        semi_y[i] = 1.0 if semi_x[i * 4] > Float32(0.5) else 0.0
    var kl: List[String] = ["kernel", "n_neighbors", "max_iter", "tol"]
    var names: List[String] = ["LabelPropagation", "LabelSpreading"]
    for which in range(2):  # small-loop(the two semi-supervised classes)
        var vl = List[SchemaValue]()
        vl.append(named_text("knn"))
        vl.append(named_int(3))
        vl.append(named_int(4))
        vl.append(named_float(0.0))
        var lp = made(names[which], kl, vl)
        fit_y(lp, semi_x, 60, 4, semi_y, 60, 1)
        _loop_of(lp, names[which], 4, True)
    var kt: List[String] = ["perplexity", "max_iter", "random_state"]
    var vt = List[SchemaValue]()
    vt.append(named_float(5.0))
    vt.append(named_int(250))
    vt.append(named_int(0))
    var tsne = made(String("TSNE"), kt, vt)
    fit_y(tsne, _unit_rows(30, 3, 6), 30, 3, none, 0, 0)
    _loop_of(tsne, "TSNE", 250, True)


# ---- 16 GradientBoosting RMSE seeds a bias


def _rmse_bias() raises:
    var x = line_x()
    var y = List[Float64](capacity=8)
    var yl = line_y()
    for i in range(8):  # small-loop(fixture rows)
        y.append(Float64(yl[i]) + 10.0)
    var keys: List[String] = ["iterations", "depth", "loss_function"]
    var texts = List[String]()
    var preds = List[List[Float64]]()
    var bias = Float64(0.0)
    for _ in range(2):  # small-loop(two fits)
        var values = List[SchemaValue]()
        values.append(named_int(3))
        values.append(named_int(3))
        values.append(named_text("RMSE"))
        var m = made(String("GradientBoosting"), keys, values)
        fit_y(m, x, 8, 2, y, 8, 1)
        texts.append(m.attribute_text(String("model_")))
        preds.append(predict64(m, x, 8, 2))
        bias = m.attribute_float(String("bias_"))
    require(texts[0] == texts[1] and same_f64(preds[0], preds[1]), "two RMSE fits returned different bytes")
    require(has(texts[0], "\nbias "), "an unset boost_from_average under RMSE wrote no bias record")
    require(bias != 0.0, "bias_ of an RMSE fit is 0")


# ---- 17 MLPClassifier int64 classes


def _mlp_int64() raises:
    var x = List[Float32](length=4, fill=1.0)
    var classes: List[Int64] = [Int64(9007199254740995), Int64(9007199254741004)]  # 2**53 + 3, 2**53 + 12
    var m = MLPClassifier(Optional[Value](Value.numbers([2.0])), random_state=Optional[Int](1))
    m.member.partial_fit(f32_matrix(x, 2, 2, "X"), MemberMatrix(Int(classes.unsafe_ptr()), 2, 1, MEMBER_I64),
                         MemberMatrix(), MEMBER_CLASSES_GIVEN, one_key(String("classes")),
                         one_value(named_integers(classes, 0)))
    require(len(m.classes_()) == 2, "the int64 classes 2**53 + 3 and 2**53 + 12 are not two classes")
    var before = m.member.digest()
    var label: List[Float64] = [9007199254740996.0]  # 2**53 + 4
    var problem = String("")
    var one_row = List[Float32](length=2, fill=1.0)  # one row of X (f32_matrix refuses x's 4 values as (1, 2))
    try:
        m.member.partial_fit(f32_matrix(one_row, 1, 2, "X"), MemberMatrix(Int(label.unsafe_ptr()), 1, 1, MEMBER_F64),
                             MemberMatrix(), MEMBER_CLASSES_GIVEN, List[String](), List[SchemaValue]())
    except error:
        problem = String(error)
    _ = len(label)
    _ = len(one_row)  # viewed by the partial_fit above; freed at its last named use otherwise (AGENTS.md part 6)
    _refused(problem, "not one of the fitted classes", "a float label 2**53 + 4")
    var floats: List[Float64] = [9007199254740995.0, 9007199254741004.0]
    problem = String("")
    try:
        m.member.partial_fit(f32_matrix(x, 2, 2, "X"), MemberMatrix(Int(classes.unsafe_ptr()), 2, 1, MEMBER_I64),
                             MemberMatrix(), MEMBER_CLASSES_GIVEN, one_key(String("classes")),
                             one_value(named_array(floats, 0)))
    except error:
        problem = String(error)
    _ = len(classes)
    _ = len(x)  # viewed by the partial_fit above (part 6)
    _refused(problem, "classes must match", "float classes after int64 classes")
    require(m.member.digest() == before, "a refused partial_fit changed the state")


# ---- 18 Cholesky solve


def _spd(n: Int) -> List[Float32]:
    """m m^T + n I of a fixed draw (well conditioned)."""
    var m = pseudo(n * n, 101)
    var a = List[Float32](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(matrix rows)
        for j in range(n):  # small-loop(matrix columns)
            var s = Float64(0.0)
            for k in range(n):  # small-loop(inner)
                s += Float64(m[i * n + k]) * Float64(m[j * n + k])
            a[i * n + j] = Float32(s + (Float64(n) if i == j else 0.0))
    return a^


def _cholesky_solve() raises:
    var n = 24
    var c = Cholesky(Optional[Float64](0.0))
    c.fit(_spd(n), n, n)
    var b = pseudo(n * 3, 102)
    var x = c.solve(b, n, 3)
    require(len(x) == n * 3, "solve of (24, 3) is not 72 values")
    var b0 = List[Float32](capacity=n)
    for i in range(n):  # small-loop(rows)
        b0.append(b[i * 3])
    var x1 = c.solve(b0, n, 1)
    require(len(x1) == n, "solve of one column is not 24 values")
    if c.runtime_numeric_mode() == "identical":
        for i in range(n):  # small-loop(rows)
            require(bitcast[DType.uint32](x1[i]) == bitcast[DType.uint32](x[i * 3]),
                    "the column alone differs from the batch's column 0 at row " + String(i))


# ---- 19 ConstantLR edit


def _lr_edit() raises:
    # lane w655 (task O): the warmup schedule is ConstantWithWarmupLR (ConstantLR is torch's factor schedule)
    # lane w690: ConstantWithWarmupLR(optimizer, warmup_steps) (lane w662): no peak_lr, the peak is the optimizer's
    # lr 1e-3; the edit the admission refuses is warmup_steps = 'not a number' (the schedule's one other setting)
    var opt = made(String("Adam"), one_key("lr"), one_value(named_float(1e-3)))
    var keys = _keys(String("optimizer"), String("warmup_steps"))
    var fresh = ConstantWithWarmupLR(wrapped=made(String("ConstantWithWarmupLR"), keys,
                                                  _vals(opt.estimator_value(), named_int(10))))
    var want = fields_bytes(fresh.lr_at(t=Optional[Int](1)))
    var edited = ConstantWithWarmupLR(wrapped=made(String("ConstantWithWarmupLR"), keys,
                                                   _vals(opt.estimator_value(), named_int(10))))
    var problem = String("")
    try:
        edited.member.set_params(one_key("warmup_steps"), one_value(named_text("not a number")))
        var r = edited.lr_at(t=Optional[Int](1))
        _ = r.result
    except error:
        problem = String(error)
    require(problem.byte_length() > 0, "warmup_steps = 'not a number' answered lr_at(1)")
    edited.member.set_params(one_key("warmup_steps"), one_value(named_int(10)))
    require(same_byte_lists(fields_bytes(edited.lr_at(t=Optional[Int](1))), want),
            "after a valid edit lr_at(1) is not a fresh schedule's")
    _ = opt.handle  # (held by both schedules; named after their last use)


# ---- 20 manifold: the ignored y is checked


def _manifold_fit(name: String, keys: List[String], values: List[SchemaValue], y: MemberMatrix) -> String:
    var x = List[Float32](length=24, fill=1.0)
    try:
        var m = made(name, keys, values)
        m.fit(f32_matrix(x, 6, 4, "X"), y, MemberMatrix(), MEMBER_CLASSES_GIVEN)
    except problem:
        return String(problem)
    _ = len(x)
    return String("")


def _manifold_one(name: String, keys: List[String], values: List[SchemaValue]) raises:
    var five = List[Float64](length=5, fill=0.0)
    _refused(_manifold_fit(name, keys, values, MemberMatrix(Int(five.unsafe_ptr()), 5, 1, MEMBER_F64)),
             "inconsistent numbers of samples", name + " with a y of 5 rows")
    _ = len(five)
    var inf = List[Float64](length=6, fill=Float64(1.0) / Float64(0.0))
    _refused(_manifold_fit(name, keys, values, MemberMatrix(Int(inf.unsafe_ptr()), 6, 1, MEMBER_F64)),
             "NaN or infinity", name + " with an infinite y")
    _ = len(inf)
    var complex = List[Float64](length=12, fill=1.0)  # six complex128 ones (interleaved pairs)
    for i in range(6):  # small-loop(the imaginary parts)
        complex[2 * i + 1] = 0.0
    _refused(_manifold_fit(name, keys, values, MemberMatrix(Int(complex.unsafe_ptr()), 6, 1, MEMBER_C128)),
             "omplex", name + " with a complex y")
    _ = len(complex)


def _manifold_targets() raises:
    _manifold_one(String("ClassicalMDS"), List[String](), List[SchemaValue]())
    _manifold_one(String("Isomap"), one_key("n_neighbors"), one_value(named_int(2)))
    _manifold_one(String("LocallyLinearEmbedding"), one_key("n_neighbors"), one_value(named_int(3)))
    _manifold_one(String("MDS"), _keys(String("max_iter"), String("n_init")), _vals(named_int(2), named_int(1)))
    var tk: List[String] = ["perplexity", "max_iter", "init"]
    var tv = List[SchemaValue]()
    tv.append(named_float(2.0))
    tv.append(named_int(2))
    tv.append(named_text("random"))
    _manifold_one(String("TSNE"), tk, tv)


# ---- 21 NearestCentroid labels of every kind


def _centroid_x() -> List[Float32]:
    var x: List[Float32] = [-3, -1, -3, 1, -1, -1, -1, 1, 1, -1, 1, 1, 3, -1, 3, 1]
    return x^


def _query() -> List[Float32]:
    var q: List[Float32] = [-2, 0, 0, 0, 2, 0]
    return q^


def _centroid_model(y: MemberMatrix) raises -> Member:
    var m = made(String("NearestCentroid"), one_key("priors"), one_value(named_text("uniform")))
    var x = _centroid_x()
    m.fit(f32_matrix(x, 8, 2, "X"), y, MemberMatrix(), MEMBER_CLASSES_GIVEN)
    _ = len(x)
    return m^


def _centroid_kinds() raises:
    var q = _query()
    # int64 extremes
    var lo = Int64.MIN
    var hi = Int64.MAX
    var yi = List[Int64](length=8, fill=lo)
    for i in range(4, 8):  # small-loop(fixture rows)
        yi[i] = hi
    var mi = _centroid_model(MemberMatrix(Int(yi.unsafe_ptr()), 8, 1, MEMBER_I64))
    _ = len(yi)
    var pi = List[Int64](length=3, fill=0)
    _ = mi.apply(MEMBER_OP_PREDICT, f32_matrix(q, 3, 2, "X"), MemberMatrix(Int(pi.unsafe_ptr()), 3, 1, MEMBER_I64))
    require(pi[0] == lo and pi[1] == lo and pi[2] == hi, "int64 extreme labels are not predicted as themselves")
    # bool
    var yb = List[UInt8](length=8, fill=0)
    for i in range(4, 8):  # small-loop(fixture rows)
        yb[i] = 1
    var mb = _centroid_model(MemberMatrix(Int(yb.unsafe_ptr()), 8, 1, MEMBER_BOOL))
    _ = len(yb)
    var pb = List[UInt8](length=3, fill=7)
    _ = mb.apply(MEMBER_OP_PREDICT, f32_matrix(q, 3, 2, "X"), MemberMatrix(Int(pb.unsafe_ptr()), 3, 1, MEMBER_BOOL))
    require(pb[0] == 0 and pb[1] == 0 and pb[2] == 1, "bool labels are not predicted as [False, False, True]")
    # float
    var yf = List[Float64](length=8, fill=-3.0)
    for i in range(4, 8):  # small-loop(fixture rows)
        yf[i] = 7.0
    var mf = _centroid_model(MemberMatrix(Int(yf.unsafe_ptr()), 8, 1, MEMBER_F64))
    _ = len(yf)
    var pf = predict64(mf, q, 3, 2)
    require(pf[0] == -3.0 and pf[1] == -3.0 and pf[2] == 7.0, "float labels are not predicted as [-3, -3, 7]")
    # non-ASCII text
    # a = 'é' (U+00E9) on rows 0-3 and b = the fox (U+1F98A) on rows 4-7, so a sorts first as in every other kind
    # (lo < hi, False < True, -3 < 7): the equidistant middle query answers the FIRST class of classes_ (scikit-learn's
    # argmin), which is a. Was the fox on rows 0-3, whose classes_ sort 'é' first, so the middle query is 'é' and the
    # expected [fox, fox, é] contradicted the case's own rule (box run 0098, tail4 row 21)
    var a = String("é")
    var b = String("\U0001F98A")
    var yt = List[String]()
    for i in range(8):  # small-loop(fixture rows)
        yt.append(a.copy() if i < 4 else b.copy())
    var mt = made(String("NearestCentroid"), one_key("priors"), one_value(named_text("uniform")))
    var x = _centroid_x()
    mt.fit_text(f32_matrix(x, 8, 2, "X"), yt, MemberMatrix(), List[String](), List[SchemaValue]())
    _ = len(x)
    var pt = mt.predict_text(MEMBER_OP_PREDICT, f32_matrix(q, 3, 2, "X"))
    _ = len(q)
    var shown = String("")
    for i in range(len(pt)):  # small-loop(the predicted labels, for the failure's words)
        shown += ("" if i == 0 else ", ") + "'" + pt[i] + "'"
    require(len(pt) == 3 and pt[0] == a and pt[1] == a and pt[2] == b,
            "text labels are not predicted as themselves: got [" + shown + "], want ['é', 'é', fox]")


# ---- 22 RandomForestRegressor(devices) predict, its groves over the devices (GPU library)


def _forest_devices() raises:
    # lane w540-p4 (NO_DUPLICATES P4): was the retired forest predictor holder(forest, devices=(0,)), a holder of its own copy of
    # the forest (n_estimators_ 3 after the forest was set to 5). The class is the forest's own `devices` now: its
    # predict over several devices runs a fitted copy made ONCE per fit and device list (parallel/parallel_devices_kept.mojo
    # `devices_forest_predict`). A linked check reaches the library only through its C functions, which bind no logical
    # ranks (integration finding 2026-12-20: the lane's form imported core.device_plan, outside a linked check's include
    # root), so the case gives what a C caller gives on one GPU, devices=[0], the ordinary path: the plain forest's bits,
    # twice, and the plain refit's after a refit. The two-rank fit and predict are judged against the one-device digest
    # by the verify's multi-driver check of identity.forest-devices.predict. GPU library only, as the old test
    if linked_cpu():
        return
    var x = List[Float32](length=24, fill=0.0)
    var y = List[Float64](length=12, fill=0.0)
    var y2 = List[Float64](length=12, fill=0.0)
    for i in range(24):  # small-loop(fixture values)
        x[i] = Float32(i)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(x[i * 2])
        y2[i] = Float64(12 - i) * 0.5
    var fk: List[String] = ["n_estimators", "max_depth", "numeric_mode", "inference_engine"]
    var fv = List[SchemaValue]()
    fv.append(named_int(3))
    fv.append(named_int(2))
    fv.append(named_text("identical"))
    fv.append(named_text("parallel_groves"))
    var forest = made(String("RandomForestRegressor"), fk, fv)
    fit_y(forest, x, 12, 2, y, 12, 1)
    var expected = predict64(forest, x, 12, 2)
    var sk = fk.copy()
    sk.append(String("devices"))
    var sv = fv.copy()
    sv.append(Value.integers([Int64(0)]).named())
    var spread = made(String("RandomForestRegressor"), sk, sv)
    fit_y(spread, x, 12, 2, y, 12, 1)
    require(same_f64(predict64(spread, x, 12, 2), expected),
            "RandomForestRegressor(devices=[0]) predicts other bits than the plain forest")
    require(same_f64(predict64(spread, x, 12, 2), expected),
            "RandomForestRegressor(devices=[0])'s second predict predicts other bits")
    fit_y(spread, x, 12, 2, y2, 12, 1)
    fit_y(forest, x, 12, 2, y2, 12, 1)
    require(same_f64(predict64(spread, x, 12, 2), predict64(forest, x, 12, 2)),
            "after a refit RandomForestRegressor(devices=[0]) predicts other bits than the plain refit")


# ---- 23 Ridge(devices=(0,)).fit, the Gram driver (GPU library)


def _fit_gram() raises:
    # lane w520-d2 (NO_DUPLICATES P1): was parallel_classical.fit_gram_estimator(member, X, y, devices=(0,)); `devices`
    # is the estimator's parameter now and its own fit reaches the Gram driver (core/member_devices.mojo). The CPU
    # library does not read devices, and a member of device 'gpu' is a GPU library's: the GPU library only, as before
    if linked_cpu():
        return
    var x = pseudo(8 * 3, 111)
    var y = pseudo(8, 112)
    var y64 = List[Float64](capacity=8)
    for k in range(8):  # small-loop(fixture values)
        y64.append(Float64(y[k]))
    var own = Ridge()
    own.fit(x, y, 8, 3)
    var devices: List[Optional[String]] = [Optional[String](None), Optional[String](String("gpu"))]
    for i in range(2):  # small-loop(the two member devices)
        var member = made(String("Ridge"), _keys(String("device"), String("devices")),
                          _vals(named_text(devices[i].value()) if devices[i] else named_none(),
                                Value.integers([Int64(0)]).named()))
        fit_y(member, x, 8, 3, y64, 8, 1)
        if own.runtime_numeric_mode() == "identical":
            require(same_f32(member.attribute_f32(String("coef_")), own.coef_()),
                    "Ridge(devices=(0,)).fit's coef_ differs from Ridge.fit's bits")
        var device = member.get_param(String("device"))
        if devices[i]:
            require(device.text == devices[i].value(), "the member's device is not kept")


# ---- 24 SVM fingerprint refusals


def _bits(n: Int, width: Int, seed: Int) -> List[UInt8]:
    """n rows of `width` 0/1 bytes (a fixed draw)."""
    var v = pseudo(n * width, seed)
    var out = List[UInt8](length=n * width, fill=0)
    for i in range(n * width):  # small-loop(fixture values)
        out[i] = UInt8(1) if v[i] > Float32(0.0) else UInt8(0)
    return out^


def _pack(bits: List[UInt8], n: Int, width: Int) -> List[UInt8]:
    """numpy.packbits(axis=1): eight bits per byte, the first bit the most significant."""
    var bytes = width // 8
    var out = List[UInt8](length=n * bytes, fill=0)
    for i in range(n):  # small-loop(fixture rows)
        for b in range(width):  # small-loop(the row's bits)
            if bits[i * width + b] != 0:
                out[i * bytes + b // 8] |= UInt8(128) >> UInt8(b % 8)
    return out^


def _member_fit_refusal(mut m: Member, x: MemberMatrix, y: MemberMatrix, classes: Int) -> String:
    try:
        m.fit(x, y, MemberMatrix(), classes)
    except problem:
        return String(problem)
    return String("")


def _svm_fingerprints() raises:
    var bits = _bits(40, 96, 43)
    var packed = _pack(bits, 40, 96)  # 40 x 12 bytes
    var y = List[Int32](length=40, fill=0)
    for i in range(40):  # small-loop(fixture rows)
        y[i] = Int32(i % 2)
    var ym = MemberMatrix(Int(y.unsafe_ptr()), 40, 1, MEMBER_I32)
    var clf = made(String("SVC"), one_key("kernel"), one_value(named_text("tanimoto")))
    clf.fit(MemberMatrix(Int(packed.unsafe_ptr()), 40, 12, MEMBER_U8), ym, MemberMatrix(), 2)
    var as_f32 = List[Float32](capacity=len(packed))
    for i in range(len(packed)):  # small-loop(fixture values)
        as_f32.append(Float32(packed[i]))
    var other = made(String("SVC"), one_key("kernel"), one_value(named_text("tanimoto")))
    _refused(_member_fit_refusal(other, f32_matrix(as_f32, 40, 12, "X"), ym, 2), "packbits", "float rows of a tanimoto SVC")
    var narrow = List[UInt8](capacity=40 * 8)
    for i in range(40):  # small-loop(fixture rows)
        for b in range(8):  # small-loop(the first eight bytes)
            narrow.append(packed[i * 12 + b])
    var dst = List[Int32](length=40, fill=0)
    var problem = String("")
    try:
        _ = clf.apply(MEMBER_OP_PREDICT, MemberMatrix(Int(narrow.unsafe_ptr()), 40, 8, MEMBER_U8),
                      MemberMatrix(Int(dst.unsafe_ptr()), 40, 1, MEMBER_I32))
    except error:
        problem = String(error)
    _ = len(narrow) + len(dst)
    _refused(problem, "packed bytes", "a query of 8 packed bytes on a model of 12")
    # its file holds the fitted fingerprint rows: the loaded model answers the same labels
    var back = Member.load(clf.save())
    var kept_labels = List[Int32](length=40, fill=-1)
    var back_labels = List[Int32](length=40, fill=-2)
    _ = clf.apply(MEMBER_OP_PREDICT, MemberMatrix(Int(packed.unsafe_ptr()), 40, 12, MEMBER_U8),
                  MemberMatrix(Int(kept_labels.unsafe_ptr()), 40, 1, MEMBER_I32))
    _ = back.apply(MEMBER_OP_PREDICT, MemberMatrix(Int(packed.unsafe_ptr()), 40, 12, MEMBER_U8),
                   MemberMatrix(Int(back_labels.unsafe_ptr()), 40, 1, MEMBER_I32))
    require(same_i32(kept_labels, back_labels), "a loaded tanimoto SVC does not predict the saved one's labels")
    var neg = List[Float32](length=18, fill=-1.0)
    var svr = made(String("SVR"), one_key("kernel"), one_value(named_text("minmax")))
    _refused(fit_refused(svr, neg, 6, 3, List[Float64](length=6, fill=0.0), 6, 1), "finite non-negative counts",
             "SVR(kernel='minmax') of negative counts")
    # scikit-learn's SVC documents degree as "Ignored by all other kernels" than 'poly' (2c4423ee9c; it was refused):
    # the fit is the default degree's, label for label
    var deg = made(String("SVC"), _keys(String("kernel"), String("degree")), _vals(named_text("tanimoto"), named_int(2)))
    deg.fit(MemberMatrix(Int(packed.unsafe_ptr()), 40, 12, MEMBER_U8), ym, MemberMatrix(), 2)
    var plain_labels = List[Int32](length=40, fill=-1)
    var deg_labels = List[Int32](length=40, fill=-2)
    _ = clf.apply(MEMBER_OP_PREDICT, MemberMatrix(Int(packed.unsafe_ptr()), 40, 12, MEMBER_U8),
                  MemberMatrix(Int(plain_labels.unsafe_ptr()), 40, 1, MEMBER_I32))
    _ = deg.apply(MEMBER_OP_PREDICT, MemberMatrix(Int(packed.unsafe_ptr()), 40, 12, MEMBER_U8),
                  MemberMatrix(Int(deg_labels.unsafe_ptr()), 40, 1, MEMBER_I32))
    require(same_i32(plain_labels, deg_labels), "SVC(kernel='tanimoto', degree=2) does not predict the default degree's"
            + " labels")
    _ = len(plain_labels) + len(deg_labels)
    clf.set_params(one_key("kernel"), one_value(named_text("rbf")))
    clf.fit(f32_matrix(as_f32, 40, 12, "X"), ym, MemberMatrix(), 2)
    require(len(predict64(clf, as_f32, 40, 12)) == 40, "the rbf refit does not predict 40 labels")
    _ = len(packed) + len(y)


# ---- 25 GP packed words


def _gp_predict(mut m: Member, x: MemberMatrix, rows: Int) raises -> List[Float32]:
    var dst = List[Float32](length=rows, fill=0.0)
    _ = m.apply(MEMBER_OP_PREDICT, x, MemberMatrix(Int(dst.unsafe_ptr()), rows, 1, MEMBER_F32))
    return dst^


def _gp_packed() raises:
    var bits = _bits(32, 64, 44)
    var packed = _pack(bits, 32, 64)  # 32 x 8 bytes
    var x = List[Float32](capacity=len(bits))
    for i in range(len(bits)):  # small-loop(fixture values)
        x.append(Float32(bits[i]))
    var y = List[Float64](length=32, fill=0.0)
    for i in range(32):  # small-loop(fixture rows)
        y[i] = Float64(i) / 8.0
    # the kernel is a TanimotoKernel specification (gp.json kernel: a spec state; the old test passed
    # ml.TanimotoKernel()), held for the case: the estimators copy its words at construction. It was the text
    # 'tanimoto', which the kernel param refuses in its kind words
    var tanimoto = made(String("TanimotoKernel"), List[String](), List[SchemaValue]())
    var a = made(String("GaussianProcessRegressor"), one_key("kernel"), one_value(tanimoto.estimator_value()))
    fit_y(a, x, 32, 64, y, 32, 1)
    var b = made(String("GaussianProcessRegressor"), one_key("kernel"), one_value(tanimoto.estimator_value()))
    b.fit(MemberMatrix(Int(packed.unsafe_ptr()), 32, 8, MEMBER_U8), MemberMatrix(Int(y.unsafe_ptr()), 32, 1, MEMBER_F64),
          MemberMatrix(), MEMBER_CLASSES_GIVEN)
    require(b.attribute_int(String("n_features_in_")) == 64, "a packed fit does not count 64 bits")
    require(same_f32(b.attribute_f32(String("X_train_")), x), "X_train_ of a packed fit is not the 0/1 rows")
    # w49-native (job 0104 tail4 row 25: "X holds 2048 values; shape (5, 64) needs 320"): the first five 0/1 rows,
    # as the packed query below reads the first five packed rows (f32_matrix views exactly rows x cols values)
    var want = predict64(a, head_f32(x, 5 * 64), 5, 64)
    var got = _gp_predict(b, MemberMatrix(Int(packed.unsafe_ptr()), 5, 8, MEMBER_U8), 5)
    for i in range(5):  # small-loop(query rows)
        require(Float64(got[i]) == want[i], "packed rows predict other bits than their 0/1 rows at row " + String(i))
    var wide = _gp_predict(b, MemberMatrix(Int(packed.unsafe_ptr()), 5, 1, MEMBER_U64), 5)
    require(same_f32(wide, got), "a uint64 view of the packed words predicts other bits")
    var labels = List[Int32](length=32, fill=0)
    for i in range(32):  # small-loop(fixture rows)
        labels[i] = Int32(i % 2)
    var c = made(String("GaussianProcessClassifier"), one_key("kernel"), one_value(tanimoto.estimator_value()))
    c.fit(MemberMatrix(Int(packed.unsafe_ptr()), 32, 8, MEMBER_U8), MemberMatrix(Int(labels.unsafe_ptr()), 32, 1, MEMBER_I32),
          MemberMatrix(), 2)
    require(c.attribute_int(String("n_features_in_")) == 64, "a packed GPC fit does not count 64 bits")
    var signed = List[Int16](capacity=len(packed))
    for i in range(len(packed)):  # small-loop(fixture values)
        signed.append(Int16(packed[i]))
    var s = made(String("GaussianProcessRegressor"), one_key("kernel"), one_value(tanimoto.estimator_value()))
    s.fit(MemberMatrix(Int(signed.unsafe_ptr()), 32, 8, MEMBER_I16), MemberMatrix(Int(y.unsafe_ptr()), 32, 1, MEMBER_F64),
          MemberMatrix(), MEMBER_CLASSES_GIVEN)
    require(s.attribute_int(String("n_features_in_")) == 8, "int16 rows are not counted as their 8 columns")
    _ = len(packed) + len(y) + len(labels) + len(signed)
    _ = tanimoto.family()  # the specification alive through the last construction


# ---- 26 CatBoost CPU bias bits (fixtures)


def _catboost_bias() raises:
    """The 40 cases of `_bias_cases` in their order: n in (37, 99, 100, 1000, 5003) x kind (cont, ties) x loss (MAE,
    Quantile 0.25, Quantile 0.5, MAPE); x.f32 holds each (n, kind)'s X (n x 4) and y.f32 its y, in that order;
    want.u64 the 40 stored bit patterns (CATBOOST_CPU_BIAS_BITS)."""
    var xs = read_f32_file(fixture_path("parity_catboost_bias", "x.f32"))
    var ys = read_f32_file(fixture_path("parity_catboost_bias", "y.f32"))
    var raw = read_fixture_bytes(fixture_path("parity_catboost_bias", "want.u64"))
    require(len(raw) == 40 * 8, "want.u64 does not hold 40 words")
    var ns: List[Int] = [37, 99, 100, 1000, 5003]
    var losses: List[String] = ["MAE", "Quantile", "Quantile", "MAPE"]
    var alphas: List[Float64] = [-1.0, 0.25, 0.5, -1.0]
    var at_x = 0
    var at_y = 0
    var at_case = 0
    for which in range(10):  # small-loop(the ten draws)
        var n = ns[which // 2]
        var x = List[Float32](capacity=n * 4)
        for i in range(n * 4):  # small-loop(a draw's values)
            x.append(xs[at_x + i])
        var y = List[Float64](capacity=n)
        for i in range(n):  # small-loop(a draw's rows)
            y.append(Float64(ys[at_y + i]))
        at_x += n * 4
        at_y += n
        for l in range(4):  # small-loop(the four losses)
            var keys: List[String] = ["iterations", "depth", "loss_function", "random_strength", "bootstrap_type"]
            var values = List[SchemaValue]()
            values.append(named_int(1))
            values.append(named_int(2))
            values.append(named_text(losses[l] + ":alpha=" + String(alphas[l]) if alphas[l] > 0.0 else losses[l]))
            values.append(named_float(0.0))
            values.append(named_text("No"))
            var m = made(String("GradientBoosting"), keys, values)
            fit_y(m, x, n, 4, y, n, 1)
            var got = bitcast[DType.uint64](m.attribute_float(String("bias_")))
            var want = UInt64(0)
            for b in range(8):  # small-loop(one little-endian word)
                want |= UInt64(raw[at_case * 8 + b]) << UInt64(8 * b)
            require(got == want, "case " + String(at_case) + " (" + losses[l] + ", n " + String(n)
                    + "): bias_ bits " + hex(got) + ", CatBoost CPU " + hex(want))
            at_case += 1
    require(at_x == len(xs) and at_y == len(ys), "the bias fixtures hold more values than the 40 cases")


# ---- 27 layer repeats (big, small, big)


def _layer(name: String, keys: List[String], values: List[SchemaValue]) raises -> Member:
    return made(name, keys, values)


def _conv_run(n: Int) raises -> List[List[UInt8]]:
    var keys: List[String] = ["in_channels", "out_channels", "kernel_size", "padding", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(5))
    values.append(named_int(7))
    values.append(named_int(3))
    values.append(named_int(1))
    values.append(named_int(1))
    var c = _layer(String("Conv2d"), keys, values)
    var x = pseudo(n * 5 * 12 * 12, n)
    var args = List[NdArg]()
    args.append(nd_f32(x, ints4(n, 5, 12, 12)))
    var out = fields_bytes(admit_simple(c, 0, args))
    var dy = pseudo(n * 7 * 12 * 12, n + 1)
    var back = List[NdArg]()
    back.append(nd_f32(dy, ints4(n, 7, 12, 12)))
    back.append(nd_f32(x, ints4(n, 5, 12, 12)))
    var dx = fields_bytes(admit_simple(c, 1, back))
    _ = len(x) + len(dy)
    for k in range(len(dx)):  # small-loop(the backward's fields)
        out.append(dx[k].copy())
    out.append(c.attribute(String("grad_weight_")))
    out.append(c.attribute(String("grad_bias_")))
    return out^


def _pools_run(n: Int) raises -> List[List[UInt8]]:
    var x = pseudo(n * 3 * 8 * 8, n)
    var out = List[List[UInt8]]()
    var maxp = _layer(String("MaxPool2d"), one_key("kernel_size"), one_value(named_int(2)))
    var avg_keys: List[String] = ["kernel_size", "stride", "padding"]
    var avg_values = List[SchemaValue]()
    avg_values.append(named_int(3))
    avg_values.append(named_int(2))
    avg_values.append(named_int(1))
    var avgp = _layer(String("AvgPool2d"), avg_keys, avg_values)
    var dy = pseudo(n * 3 * 4 * 4, 3)
    for which in range(2):  # small-loop(the two pools)
        var args = List[NdArg]()
        args.append(nd_f32(x, ints4(n, 3, 8, 8)))
        var back = List[NdArg]()
        back.append(nd_f32(dy, ints4(n, 3, 4, 4)))
        if which == 0:
            var y = fields_bytes(admit_simple(maxp, 0, args))
            var d = fields_bytes(admit_simple(maxp, 1, back))
            for k in range(len(y)):  # small-loop(fields)
                out.append(y[k].copy())
            for k in range(len(d)):  # small-loop(fields)
                out.append(d[k].copy())
        else:
            var y = fields_bytes(admit_simple(avgp, 0, args))
            var d = fields_bytes(admit_simple(avgp, 1, back))
            for k in range(len(y)):  # small-loop(fields)
                out.append(y[k].copy())
            for k in range(len(d)):  # small-loop(fields)
                out.append(d[k].copy())
    _ = len(x) + len(dy)
    return out^


def _bn_block_run(n: Int) raises -> List[List[UInt8]]:
    var x = pseudo(n * 4 * 6 * 6, n)
    var out = List[List[UInt8]]()
    var bn = _layer(String("BatchNorm2d"), one_key("num_features"), one_value(named_int(4)))
    var args = List[NdArg]()
    args.append(nd_f32(x, ints4(n, 4, 6, 6)))
    var y = fields_bytes(admit_simple(bn, 0, args))
    var dy = pseudo(n * 4 * 6 * 6, 5)
    var back = List[NdArg]()
    back.append(nd_f32(dy, ints4(n, 4, 6, 6)))
    var d = fields_bytes(admit_simple(bn, 1, back))
    var bkeys: List[String] = ["inplanes", "planes", "stride", "random_state"]
    var bvalues = List[SchemaValue]()
    bvalues.append(named_int(4))
    bvalues.append(named_int(6))
    bvalues.append(named_int(2))
    bvalues.append(named_int(2))
    var blk = _layer(String("BasicBlock"), bkeys, bvalues)
    var z = fields_bytes(admit_simple(blk, 0, args))
    var dz = pseudo(n * 6 * 3 * 3, 6)
    var zback = List[NdArg]()
    zback.append(nd_f32(dz, ints4(n, 6, 3, 3)))
    var dzx = fields_bytes(admit_simple(blk, 1, zback))
    _ = len(x) + len(dy) + len(dz)
    for k in range(len(y)):  # small-loop(fields)
        out.append(y[k].copy())
    for k in range(len(d)):  # small-loop(fields)
        out.append(d[k].copy())
    for k in range(len(z)):  # small-loop(fields)
        out.append(z[k].copy())
    for k in range(len(dzx)):  # small-loop(fields)
        out.append(dzx[k].copy())
    return out^


def _graph_run(n: Int) raises -> List[List[UInt8]]:
    var draw = pseudo(2 * 4 * n, n + 50)
    var e = List[Int64](length=2 * 4 * n, fill=0)
    for i in range(len(e)):  # small-loop(edges)
        e[i] = Int64(Int((draw[i] + Float32(1.0)) * Float32(0.5) * Float32(n)) % n)
    var h = pseudo(n * 5, n)
    var dy = pseudo(n * 3, 9)
    var out = List[List[UInt8]]()
    var names: List[String] = ["GCNConv", "SAGEConv"]
    for which in range(2):  # small-loop(the two graph layers)
        var keys: List[String] = ["in_channels", "out_channels", "random_state"]
        var values = List[SchemaValue]()
        values.append(named_int(5))
        values.append(named_int(3))
        values.append(named_int(0))
        var layer = _layer(names[which], keys, values)
        var args = List[NdArg]()
        args.append(nd_f32(h, ints2(n, 5)))
        args.append(nd_i64(e, ints2(2, 4 * n)))
        if which == 0:
            args.append(nd_absent())  # GCNConv's optional edge_weight (the declared block, absent)
        var y = fields_bytes(admit_simple(layer, 0, args))
        var back = List[NdArg]()
        back.append(nd_f32(dy, ints2(n, 3)))
        var d = fields_bytes(admit_simple(layer, 1, back))
        for k in range(len(y)):  # small-loop(fields)
            out.append(y[k].copy())
        for k in range(len(d)):  # small-loop(fields)
            out.append(d[k].copy())
    _ = len(e) + len(h) + len(dy)
    return out^


def _thrice(which: Int, big: Int, small: Int, what: String) raises:
    var first: List[List[UInt8]]
    var again: List[List[UInt8]]
    if which == 0:
        first = _conv_run(big)
        _ = _conv_run(small)
        again = _conv_run(big)
    elif which == 1:
        first = _pools_run(big)
        _ = _pools_run(small)
        again = _pools_run(big)
    elif which == 2:
        first = _bn_block_run(big)
        _ = _bn_block_run(small)
        again = _bn_block_run(big)
    else:
        first = _graph_run(big)
        _ = _graph_run(small)
        again = _graph_run(big)
    require(len(first) > 0 and same_byte_lists(first, again), what + ": the big call after a small one differs")


def _layer_repeats() raises:
    _thrice(0, 24, 2, "Conv2d")
    _thrice(1, 40, 1, "MaxPool2d / AvgPool2d")
    _thrice(2, 32, 2, "BatchNorm2d / BasicBlock")
    _thrice(3, 50, 3, "GCNConv / SAGEConv")


# ---- 28 CNNClassifier repeat


def _cnn_fit(n: Int, adam: Bool) raises -> List[List[Float64]]:
    var x = pseudo(n * 72, n)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        var a = Float32(0.0)
        var b = Float32(0.0)
        for c in range(36):  # small-loop(the two halves)
            a += x[i * 72 + c]
            b += x[i * 72 + 36 + c]
        y[i] = (1.0 if a > Float32(0.0) else 0.0) + (1.0 if b > Float32(0.0) else 0.0)
    var m = CNNClassifier(Optional[Tuple[Float64, Float64, Float64]]((2.0, 6.0, 6.0)),
                          Optional[List[Float64]]([3.0, 4.0]), batch_size=32, max_iter=2,
                          random_state=Optional[Int](0), optimizer=String("adam") if adam else String("sgd"),
                          learning_rate=0.01)
    m.fit(x, y, n, 72)
    var out = List[List[Float64]]()
    out.append(m.losses_())
    for k in range(m.weights_count()):  # small-loop(the trained arrays)
        out.append(m.weights(k))
    var p = m.predict_proba(x, n, 72)
    var pw = List[Float64](capacity=len(p))
    for i in range(len(p)):  # small-loop(probabilities)
        pw.append(Float64(p[i]))
    out.append(pw^)
    return out^


def _cnn_repeat() raises:
    for which in range(2):  # small-loop(sgd, adam)
        var adam = which == 1
        var first = _cnn_fit(100, adam)
        _ = _cnn_fit(7, adam)
        var again = _cnn_fit(100, adam)
        require(len(first) == len(again), "CNNClassifier: the repeat has other arrays")
        for k in range(len(first)):  # small-loop(the arrays)
            require(same_f64(first[k], again[k]), "CNNClassifier (optimizer " + String(which)
                    + "): array " + String(k) + " differs after a small fit")


# ---- 29 CausalLM.load profile refusals before the path


def _load_refusal(keys: List[String], values: List[SchemaValue]) -> String:
    try:
        var m = made(String("CausalLM.load"), keys, values)
        _ = m.family()
    except problem:
        return String(problem)
    return String("")


def _profile_before_path() raises:
    var missing = String("/nonexistent/mojolearn-parity-a4/no-such-model")
    var pk = _keys(String("path"), String("numeric_profile"))
    var nonsense = _load_refusal(pk, _vals(named_text(missing), named_text("nonsense_v9")))
    _refused(nonsense, "ValueError", "numeric_profile='nonsense_v9'")
    require(not has(nonsense, "FileNotFoundError"), "numeric_profile='nonsense_v9' reached the path first")
    _refused(_load_refusal(pk, _vals(named_text(missing), named_text("int8_v1"))), "not offered",
             "numeric_profile='int8_v1'")
    # the per-part profile as every adapter sends a dict, ONE TREE dict node (94eedf9cc7; mojo_api/capi_pack.mojo), its
    # parts read before the path (transformer/numeric_profile_spec.mojo `np_spec_from_value`)
    var profile_keys: List[String] = ["preset", "no_such_part"]
    var profile = named_dict(profile_keys, List[Float64](length=2, fill=0.0))
    profile.texts = ["fp32_v1", "fixed15_v1"]
    _refused(_load_refusal(pk, _vals(named_text(missing), profile^)), "no_such_part",
             "a profile naming no_such_part")
    var head_keys: List[String] = ["preset", "lm_head"]
    var head = named_dict(head_keys, List[Float64](length=2, fill=0.0))
    head.texts = ["fixed15_v1", "fp32_v1"]  # (the parameter's documented example)
    _refused(_load_refusal(pk, _vals(named_text(missing), head^)), "FileNotFoundError",
             "a missing path with a profile of two parts")
    var number = named_dict(head_keys, List[Float64](length=2, fill=3.0))
    number.texts = ["fp32_v1", ""]
    _refused(_load_refusal(pk, _vals(named_text(missing), number^)), "['lm_head'] must be a profile name",
             "a profile whose lm_head is a number")
    _refused(_load_refusal(one_key("path"), one_value(named_text(missing))), "FileNotFoundError",
             "a missing path with no profile")
    _refused(_load_refusal(pk, _vals(named_text(missing), named_text("fp32_v1"))), "FileNotFoundError",
             "a missing path with fp32_v1")


def _lu_solve_arrays(lu: List[Float64], piv: List[Float64], a: List[Float64], pair: Int, keys: List[String],
                     values: List[SchemaValue]) raises -> List[Float64]:
    """lu_solve(b=[10, 12], lu=, piv=, a= (when given), pair=) by name; x."""
    var lu32 = List[Float32]()
    for i in range(len(lu)):  # small-loop(the 2 x 2 factor)
        lu32.append(Float32(lu[i]))
    var piv32 = List[Int32]()
    for i in range(len(piv)):  # small-loop(two pivots)
        piv32.append(Int32(Int(piv[i])))
    var b: List[Float32] = [10.0, 12.0]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(lu32^, 2, 2))
    arrays.append(FunctionArray.i32(piv32^, 2, 0))
    arrays.append(FunctionArray.f32(b^, 2, 0))
    var array_keys: List[String] = ["lu", "piv", "b"]
    if len(a) > 0:
        var a32 = List[Float32]()
        for i in range(len(a)):  # small-loop(the 2 x 2 A)
            a32.append(Float32(a[i]))
        arrays.append(FunctionArray.f32(a32^, 2, 2))
        array_keys.append(String("a"))
    var all_keys = keys.copy()
    var all_values = values.copy()
    all_keys.append(String("pair"))
    all_values.append(named_int(pair))
    return call(String("linalg.lu_solve"), all_keys, all_values, array_keys, arrays).get(String("x"))


def _lu_pair_arrays() raises:
    var a_words: List[Float32] = [4.0, 3.0, 6.0, 3.0]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(a_words^, 2, 2))
    var array_keys: List[String] = ["a"]
    var factored = call(String("linalg.lu_factor"), List[String](), List[SchemaValue](), array_keys, arrays)
    var lu = factored.get(String("lu"))
    var piv = factored.get(String("piv"))
    var pair = Int(factored.get(String("pair"))[0])
    var kept_a = List[Float64]()
    var k = factored.index(String("a"))
    if k >= 0 and factored.present[k]:
        kept_a = factored.get(String("a"))
    require(pair == 0 or len(kept_a) == 4, "lu_factor answered pair " + String(pair) + " without its a")
    require(pair == 0 or pair == 1, "lu_factor answered pair " + String(pair) + " (0 or 1: what lu_solve computes)")
    if core_column()[2] == MODE_IDENTICAL:
        # the same RESULT on every column: in identical the solve never refines, so the pair is the plain one and no
        # a is kept, on the GPU columns (whose factor stays held on the device) as on the CPU (was pair 2 with a on
        # the GPU columns: lu_factor's digest differed from the CPU reference, AMD core verify 2026-12-17)
        require(pair == 0 and len(kept_a) == 0,
                "identical lu_factor answered pair " + String(pair) + " with " + String(len(kept_a))
                + " words of a; every column answers pair 0 and no a")
    var none_keys = List[String]()
    var none_values = List[SchemaValue]()
    var plain = _lu_solve_arrays(lu, piv, List[Float64](), 0, none_keys, none_values)
    require(len(plain) == 2 and abs(plain[0] - 1.0) < 1e-5 and abs(plain[1] - 2.0) < 1e-5,
            "lu_solve of the plain pair is not x = [1, 2]")
    var kept = _lu_solve_arrays(lu, piv, kept_a, pair, none_keys, none_values)
    require(len(kept) == 2 and abs(kept[0] - 1.0) < 1e-5 and abs(kept[1] - 2.0) < 1e-5,
            "lu_solve of the kept pair's arrays is not x = [1, 2]")
    var problem = String("")
    try:
        _ = _lu_solve_arrays(lu, piv, List[Float64](), 1, none_keys, none_values)
    except error:
        problem = String(error)
    _refused(problem, "needs the array a", "pair 1 without a")
    problem = String("")
    try:
        _ = _lu_solve_arrays(lu, piv, lu.copy(), 2, none_keys, none_values)
    except error:
        problem = String(error)
    _refused(problem, "pair must be 0 or 1", "pair 2")
    problem = String("")
    var some_a = kept_a.copy() if len(kept_a) == 4 else lu.copy()
    try:
        _ = _lu_solve_arrays(lu, piv, some_a, 5, none_keys, none_values)
    except error:
        problem = String(error)
    _refused(problem, "pair must be 0 or 1", "pair 5")
    problem = String("")
    try:
        _ = _lu_solve_arrays(lu, piv, List[Float64](), 0, one_key(String("lu_and_piv")), one_value(named_int(7)))
    except error:
        problem = String(error)
    _refused(problem, "not both", "lu_and_piv beside the arrays")


def _host_model_object() raises:
    """load_model of a saved IsolationForest (the C library's model load; host_model, which ran it on the CPU only, was
    deleted 2026-12-17): the loaded state, on this library's column, predicts the fitted model's bits."""
    var x = pseudo(200 * 3, 71)
    var q = pseudo(10 * 3, 72)
    var model = IsolationForest(n_estimators=8, max_samples=Optional[Value](Value.integer(64)),
                                contamination=Optional[Value](Value.number(0.1)), random_state=Optional[Int](13))
    model.fit(x, 200, 3)
    var want = predict64(model.member, q, 10, 3)
    var loaded = Member.load(model.save_bytes())
    require(same_f64(predict64(loaded, q, 10, 3), want), "load_model's model does not predict as the fitted one")


def tail4_case(index: Int) raises:
    if index == 0:
        _dbscan_precedence()
    elif index == 1:
        _ctr_lookup()
    elif index == 2:
        _tensor_ctr()
    elif index == 3:
        _vario_shape()
    elif index == 4:
        _other_format()
    elif index == 5:
        _radius_saved()
    elif index == 6:
        _iforest_saved()
    elif index == 7:
        _ivf_load_refusals()
    elif index == 8:
        _ivf_metric()
    elif index == 9:
        _kde_weighted()
    elif index == 10:
        _krr()
    elif index == 11:
        _kpca_shapes()
    elif index == 12:
        _linear_outputs()
    elif index == 13:
        _theta_shapes()
    elif index == 14:
        _dropout_refusals()
    elif index == 15:
        _fit_loops()
    elif index == 16:
        _rmse_bias()
    elif index == 17:
        _mlp_int64()
    elif index == 18:
        _cholesky_solve()
    elif index == 19:
        _lr_edit()
    elif index == 20:
        _manifold_targets()
    elif index == 21:
        _centroid_kinds()
    elif index == 22:
        _forest_devices()
    elif index == 23:
        _fit_gram()
    elif index == 24:
        _svm_fingerprints()
    elif index == 25:
        _gp_packed()
    elif index == 26:
        _catboost_bias()
    elif index == 27:
        _layer_repeats()
    elif index == 28:
        _cnn_repeat()
    elif index == 29:
        _profile_before_path()
    elif index == 30:
        _kpca_inverse()
    elif index == 31:
        _lu_pair_arrays()
    else:
        _host_model_object()


def run_checks() raises:
    check_cases_serial("parity_a tail4", PARITY_TAIL4_CASES, tail4_case)


def test_long_tail_four() raises:
    run_checks()


def test_check_codec_known_vectors() raises:
    """The check's own CRC-32 and stored-zip codec (the model-file edits) against its published vectors."""
    codec_self_check()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
