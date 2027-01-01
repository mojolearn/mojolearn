# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.recsys behind the C interface: the table "mojolearn.recsys.functions.v1" (core/schema/functions/recsys.json; the request:
recsys/words.mojo). Names follow the library implicit (alternating least squares, BPR, logistic factors, neighbours, evaluation), Surprise
(SVD, SVD++) and fastFM (factorization machines).

   0 recommender_new           what an object holds before its fit: empty arrays
   1 als_fit, 2 als_recalculate_user and _item, 3 als_recalculate_vjp, 4 als_explain                     recsys/als_entry.mojo
   5 bpr_fit, 6 logistic_mf_fit, 7 svd_fit, 8 svdpp_fit, 9 svd_predict, 10 svd_predict_vjp, 11 bpr_loss, 12 bpr_loss_vjp   sgd_entry.mojo
  13 fm_regression_fit and fm_classification_fit, 14 fm_predict, fm_predict_proba and fm_classify, 15 fm_predict_vjp   fm_entry.mojo
  16 recommend, 17 similar_items and similar_users, 18 item_item_fit, 19 neighbor_recommend, 20 tfidf_weight and bm25_weight,
  21 the measures at K, 22 train_test_split and leave_k_out_split                                         rank_entry.mojo
  23 recommend_vjp and similar_vjp, 24 neighbor_recommend_vjp, 25 item_item_fit_vjp, 26 weight_vjp, 27 als_explain_vjp   back_entry.mojo
  28 svd_fit_vjp, 29 svdpp_fit_vjp, 30 fm_fit_vjp                                                         fit_back_entry.mojo

The column is chosen here, once: the host's cores, or the session's device. Python-free; no state: a second binary compiling this file holds
nothing."""
from cde.column import CdeColumn, CdeHost
from cde.column_device import CdeDevice
from cde.request import Answers
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_floats, f5_ints
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from recsys.als_entry import als_explain, als_fit, als_recalculate, als_recalculate_back
from recsys.back_entry import als_explain_back, lists_back, neighbours_back, neighbours_recommend_back, weighted_back
from recsys.fit_back_entry import fm_fit_back, rated_fit_back
from recsys.fm_entry import fm_fit, fm_predict, fm_predict_back
from recsys.rank_entry import measures, neighbours_fit, neighbours_recommend, recommend, similar, split, weighted
from recsys.sgd_entry import ranked_fit, rated_fit, rated_predict, rated_predict_back, triple_loss
from recsys.words import RS_FN_ADDRESSES, RS_FN_FLOATS, RS_FN_INTS

comptime RS_FN_ABI = "mojolearn.recsys.functions.v1"
comptime RS_FN_OPERATION_COUNT = 31
comptime RS_FN_OPERATIONS = "0 recommender_new -;1 als_fit -;2 als_recalculate -;3 als_recalculate_vjp -;4 als_explain -;5 bpr_fit -;6 logistic_mf_fit -;7 svd_fit -;8 svdpp_fit -;9 svd_predict -;10 svd_predict_vjp -;11 bpr_loss -;12 bpr_loss_vjp -;13 fm_fit -;14 fm_predict -;15 fm_predict_vjp -;16 recommend -;17 similar -;18 item_item_fit -;19 neighbor_recommend -;20 weight -;21 measures -;22 split -;23 lists_vjp -;24 neighbor_recommend_vjp -;25 item_item_fit_vjp -;26 weight_vjp -;27 als_explain_vjp -;28 svd_fit_vjp -;29 svdpp_fit_vjp -;30 fm_fit_vjp -"


def _nothing(result: Int) raises:
    """The arrays of a model that was not fitted: none holds a number."""
    var answers = Answers(False)
    var matrices: List[String] = [String("user_factors"), String("item_factors"), String("implicit_factors"), String("user_implicit"), String("V_"),
                                  String("similarities")]
    for k in range(len(matrices)):  # small-loop(the fields)
        _ = answers.numbers(matrices[k], MEMBER_F32, [0, 0])
    var vectors: List[String] = [String("user_biases"), String("item_biases"), String("global_mean"), String("w0_"), String("w_"), String("losses")]
    for k in range(len(vectors)):  # small-loop(the fields)
        _ = answers.numbers(vectors[k], MEMBER_F32, List[Int](length=1, fill=0))
    _ = answers.numbers(String("neighbors"), MEMBER_I32, [0, 0])
    answers.mint(result)


def _run[E: CdeColumn](mut col: E, operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == 0:
        _nothing(result)
    elif operation == 1:
        als_fit(col, a, q, f, result)
    elif operation == 2:
        als_recalculate(col, a, q, f, result)
    elif operation == 3:
        als_recalculate_back(col, a, q, f, result)
    elif operation == 4:
        als_explain(col, a, q, f, result)
    elif operation == 5 or operation == 6:
        ranked_fit(col, a, q, f, operation == 6, result)
    elif operation == 7 or operation == 8:
        rated_fit(col, a, q, f, operation == 8, result)
    elif operation == 9:
        rated_predict(col, a, q, result)
    elif operation == 10:
        rated_predict_back(col, a, q, result)
    elif operation == 11 or operation == 12:
        triple_loss(col, a, q, f, operation == 12, result)
    elif operation == 13:
        fm_fit(col, a, q, f, result)
    elif operation == 14:
        fm_predict(col, a, q, result)
    elif operation == 15:
        fm_predict_back(col, a, q, result)
    elif operation == 16:
        recommend(col, a, q, result)
    elif operation == 17:
        similar(col, a, q, result)
    elif operation == 18:
        neighbours_fit(col, a, q, f, result)
    elif operation == 19:
        neighbours_recommend(col, a, q, result)
    elif operation == 20:
        weighted(col, a, q, f, result)
    elif operation == 21:
        measures(col, a, q, result)
    elif operation == 22:
        split(col, a, q, f, result)
    elif operation == 23:
        lists_back(col, a, q, result)
    elif operation == 24:
        neighbours_recommend_back(col, a, q, result)
    elif operation == 25:
        neighbours_back(col, a, q, f, result)
    elif operation == 26:
        weighted_back(col, a, q, f, result)
    elif operation == 27:
        als_explain_back(col, a, q, f, result)
    elif operation == 28 or operation == 29:
        rated_fit_back(col, a, q, f, operation == 29, result)
    elif operation == 30:
        fm_fit_back(col, a, q, f, result)
    else:
        raise Error("RuntimeError: mojolearn.recsys entry: unknown operation " + String(operation))


def recsys_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                       sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.recsys.functions.v1" (module note)."""
    try:
        if na != RS_FN_ADDRESSES or np != RS_FN_INTS or nf != RS_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.recsys entry: the request layout differs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var col = CdeHost()
            _run(col, operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        else:
            var col = CdeDevice()
            _run(col, operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
