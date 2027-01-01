# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF mojolearn.tsml: the table "mojolearn.tsml.functions.v1", one entry on every column (tsml/function_rows_tsml.mojo
routes it; core/schema/functions/tsml*.json describe the public functions over it). The request's words: tsml/request.mojo.

THE OPERATIONS (the form is int TP_FORM, the distance int TP_KIND):
  0 distances (form 0 a pair: dtw, soft_dtw, gak; 1 the matrix: cdist_*), 1 alignment (dtw_path, soft_dtw_alignment), 2 distances_back
  (cdist_vjp), 3 envelope (lb_envelope), 4 keogh (lb_keogh; 1 lb_keogh_vjp), 5 barycenter (euclidean_barycenter,
  dtw_barycenter_averaging, softdtw_barycenter), 6 barycenter_back (dtw_barycenter_vjp, softdtw_barycenter_vjp), 7 cluster_fit, 8 cluster_apply (predict; 1
  transform), 9 neighbours_fit, 10 neighbours_apply (predict; 1 predict_proba; 2 kneighbors), 11 scale (by mean and deviation; 1 by least
  and greatest), 12 resize, 13 rocket_fit, 14 rocket_transform (1 rocket_vjp), 15 mini_fit (MiniRocket; 1 MultiRocket; 2
  mini_rocket_fit_vjp), 16 mini_transform (likewise; 2 multi_rocket_vjp), 17 shapelet_distances (shapelet_transform; 1 shapelet_vjp), 18 shapelets_fit, 19 shapelets_apply (predict; 1
  predict_proba), 20 stump, 21 mass, 22 motifs, 23 discords, 24 unfitted (what an object holds before its fit),
  25 chains (allc; 1 atsc), 26 snippets
Answers are float32 and int32; sums are binary64, or for the convolution kernels float32 with one rounding a term. An answer of a call
that was lent an array on the device stays there. CARE: once per call. No state: a second binary compiling this file holds nothing."""
from core.fn_entry_kit import FN_F32, FN_I32, FnF64Ptr, FnIntPtr, FnResult
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from tsml.chain_calls import chain_from, chains, snippets
from tsml.kernel_calls import (
    mini_fit, mini_fit_back, mini_transform, multi_back, resize, rocket_fit, rocket_transform, scale, shapelet_distances, shapelets_apply, shapelets_fit,
)
from tsml.metric_calls import (
    alignment, barycenter, barycenter_back, cluster_apply, cluster_fit, distances, distances_back, envelope, keogh, neighbours_apply,
    neighbours_fit,
)
from tsml.profile_calls import discords, mass, motifs, stump
from tsml.request import KIND_EUCLID, KIND_GAK, KIND_SOFT, Request, TP_FORM, TP_KIND, TS_ADDRESSES, TS_FLOATS, TS_INTS

comptime TSML_ABI = "mojolearn.tsml.functions.v1"
comptime TSML_OPERATION_COUNT = 27
comptime TSML_OPERATIONS = "0 distances -;1 alignment -;2 distances_back -;3 envelope -;4 keogh -;5 barycenter -;6 barycenter_back -;7 cluster_fit -;8 cluster_apply -;9 neighbours_fit -;10 neighbours_apply -;11 scale -;12 resize -;13 rocket_fit -;14 rocket_transform -;15 mini_fit -;16 mini_transform -;17 shapelet_distances -;18 shapelets_fit -;19 shapelets_apply -;20 stump -;21 mass -;22 motifs -;23 discords -;24 unfitted -;25 chains -;26 snippets -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime TSML_ADDRESSES = 12
comptime TSML_INTS = 150
comptime TSML_FLOATS = 8


def _unfitted() raises -> Int:
    """What an object of this module holds before its fit: every array a fit answers, empty."""
    var reals: List[String] = [
        String("cluster_centers_"), String("inertia_"), String("X_fit_"), String("biases_"), String("weights_"), String("biases_diff_"),
        String("shapelets_"), String("coef_"), String("intercept_"), String("loss_"),
    ]
    var wholes: List[String] = [
        String("labels_"), String("n_iter_"), String("y_fit_"), String("classes_"), String("parameters_"), String("channels_"),
        String("parameters_diff_"),
    ]
    var fields = FnResult(List[String](), List[Int]())
    for k in range(len(reals)):  # small-loop(the objects' arrays)
        var which = fields.named(reals[k].copy(), FN_F32)
        _ = fields.alloc(which, [0])
    for k in range(len(wholes)):  # small-loop(the objects' arrays)
        var which = fields.named(wholes[k].copy(), FN_I32)
        _ = fields.alloc(which, [0])
    return fields.mint()


def _who(operation: Int, form: Int, kind: Int) -> StaticString:
    """The public function's name, for a refusal's words."""
    if operation == 0:
        if kind == KIND_SOFT:
            return "tsml.soft_dtw" if form == 0 else "tsml.cdist_soft_dtw"
        if kind == KIND_GAK:
            return "tsml.gak" if form == 0 else "tsml.cdist_gak"
        return "tsml.dtw" if form == 0 else "tsml.cdist_dtw"
    if operation == 1:
        return "tsml.soft_dtw_alignment" if kind == KIND_SOFT else "tsml.dtw_path"
    if operation == 2:
        return "tsml.cdist_vjp"
    if operation == 3:
        return "tsml.lb_envelope"
    if operation == 4:
        return "tsml.lb_keogh" if form == 0 else "tsml.lb_keogh_vjp"
    if operation == 5:
        if kind == KIND_EUCLID:
            return "tsml.euclidean_barycenter"
        return "tsml.softdtw_barycenter" if kind == KIND_SOFT else "tsml.dtw_barycenter_averaging"
    if operation == 6:
        return "tsml.softdtw_barycenter_vjp" if kind == KIND_SOFT else "tsml.dtw_barycenter_vjp"
    if operation == 7 or operation == 8:
        return "tsml.TimeSeriesKMeans"
    if operation == 9 or operation == 10:
        return "tsml.KNeighborsTimeSeriesClassifier"
    if operation == 11:  # (by its form)
        return "tsml.time_series_scaler_mean_variance" if form == 0 else "tsml.time_series_scaler_min_max"
    if operation == 12:
        return "tsml.time_series_resampler"
    if operation == 13 or operation == 14:
        return "tsml.Rocket"
    if (operation == 15 or operation == 16) and form == 2:
        return "tsml.mini_rocket_fit_vjp" if operation == 15 else "tsml.multi_rocket_vjp"
    if operation == 15 or operation == 16:
        return "tsml.MiniRocket" if form == 0 else "tsml.MultiRocket"
    if operation == 17:
        return "tsml.shapelet_transform" if form == 0 else "tsml.shapelet_vjp"
    if operation == 18 or operation == 19:
        return "tsml.LearningShapelets"
    if operation == 20:
        return "tsml.stump"
    if operation == 21:
        return "tsml.mass"
    if operation == 22:
        return "tsml.motifs"
    if operation == 25:
        return "tsml.atsc" if form == 1 else "tsml.allc"
    if operation == 26:
        return "tsml.snippets"
    return "tsml.discords"


def tsml_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                     sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.tsml.functions.v1" (module note)."""
    comptime assert TSML_ADDRESSES == TS_ADDRESSES and TSML_INTS == TS_INTS and TSML_FLOATS == TS_FLOATS
    try:
        if na != TSML_ADDRESSES or np != TSML_INTS or nf != TSML_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.tsml entry: the request layout differs")
        if operation < 0 or operation >= TSML_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.tsml entry: unknown operation " + String(operation))
        var ints = FnIntPtr(unsafe_from_address=pp)
        var q = Request(FnIntPtr(unsafe_from_address=aa), ints, FnF64Ptr(unsafe_from_address=ff),
                        _who(operation, ints[unsafe_offset=TP_FORM], ints[unsafe_offset=TP_KIND]))
        var handle: Int
        if operation == 0:
            handle = distances(q)
        elif operation == 1:
            handle = alignment(q)
        elif operation == 2:
            handle = distances_back(q)
        elif operation == 3:
            handle = envelope(q)
        elif operation == 4:
            handle = keogh(q)
        elif operation == 5:
            handle = barycenter(q)
        elif operation == 6:
            handle = barycenter_back(q)
        elif operation == 7:
            handle = cluster_fit(q)
        elif operation == 8:
            handle = cluster_apply(q)
        elif operation == 9:
            handle = neighbours_fit(q)
        elif operation == 10:
            handle = neighbours_apply(q)
        elif operation == 11:
            handle = scale(q)
        elif operation == 12:
            handle = resize(q)
        elif operation == 13:
            handle = rocket_fit(q)
        elif operation == 14:
            handle = rocket_transform(q)
        elif operation == 15:
            handle = mini_fit_back(q) if q.whole(TP_FORM) == 2 else mini_fit(q)
        elif operation == 16:
            handle = multi_back(q) if q.whole(TP_FORM) == 2 else mini_transform(q)
        elif operation == 17:
            handle = shapelet_distances(q)
        elif operation == 18:
            handle = shapelets_fit(q)
        elif operation == 19:
            handle = shapelets_apply(q)
        elif operation == 20:
            handle = stump(q)
        elif operation == 21:
            handle = mass(q)
        elif operation == 22:
            handle = motifs(q)
        elif operation == 23:
            handle = discords(q)
        elif operation == 25:
            handle = chain_from(q) if q.whole(TP_FORM) == 1 else chains(q)
        elif operation == 26:
            handle = snippets(q)
        else:
            handle = _unfitted()
        FnIntPtr(unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
