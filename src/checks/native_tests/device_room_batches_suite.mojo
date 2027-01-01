# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NO ANSWER DEPENDS ON HOW MUCH ONE BATCH HOLDS (lane w1383). Every operation whose batches follow the device's free memory
(core/device_room.mojo) runs twice through its public name: with the room of the library, in which these few items are one
batch, and under a bound of one byte (core/device_room_bound.mojo), which leaves the least batch there is: one item, or one
block of threads for the signal responses. Every byte of every answer is the same. Devices differ in free memory, so a word
that moved here would differ between two vendors.

A case fails too when the bound made no batch smaller: then the operation never asked, and the comparison would say nothing.
What an answer should BE is not judged here: each operation has its own checks and verify tests.

  both columns (the program's builder asks: `session_room`)
    0  stats.monte_carlo_test   twelve drawn samples of six values: a sample is drawn by its own number
    1  stats.power              two sample sizes of ten pairs, Yuen's test, whose samples are sorted a batch at a time
    2  stats.spearmanrho        twelve of the 720 arrangements of six pairs (PermutationMethod)
    3  stats.goodness_of_fit    eleven drawn samples of six values, each fitted anew
    4  stats.random_table.rvs   five tables of the margins (3, 4) and (2, 5) by Boyett's shuffle
    5  stats.multiscale_graphcorr  the observed arrangement, line 0 of the first batch alone, and six others
    6  rank_genes_groups        Wilcoxon's ranks of three genes, a gene a block
    7  HighlyVariableGenes      the genes' moments, a gene a block
  a GPU's own (`device_room`)
    8  conformal.cross_conformal_interval  CV+ of three test rows
    9  GaussianProcessClassifier  three one-vs-rest classes
   10  TSNE(metric='manhattan')   the neighbours of six rows
   11  signal.freqresp            300 frequencies of a system of three states: two ranges
   12  GradientBoosting           the borders of three columns, by GreedyLogSum and by the exact program of MinEntropy;
                                  then the score launches of both searchers under a monotone sign
   13  ExtraTreesClassifier       three trees: depth first, best first, and bootstrapped with a class weight a tree
   14  KernelExplainer            three rows of a linear model
   15  spatial_autocorr, nhood_enrichment, ripley through their entries (their drivers: device_room_check.mojo)
   16  GridSearchCV over four alphas of Ridge, three folds (lane w1426): the members of a fold fitted by one request, a
       fold group a queue under the bound (glm/impl/gram_members.mojo); every split's score and the refit's predictions.
       It fails too, as every case, where the request was never asked: then the members were fitted one by one
   17 to 20  that search over the Ridge members of the weighted entry (lane w1431; x_linear/ridge_members.mojo): with
       sample weights, over one column, over two targets, with positive=True
   21  GridSearchCV over four powers of TweedieRegressor, three folds (lane w1431; x_linear/glm_members.mojo): the
       members' Newton fits in rounds, a fold group a queue under the bound
   22  GridSearchCV over four values of C of LogisticRegression, three folds (lane w1431; glm/impl/qn/qn_members.mojo):
       the members' L-BFGS fits in rounds, a fold group a queue under the bound
  both columns again
   23  streaming.test_then_learn_values_vjp of an ARFRegressor of three trees whose errors weigh them (lane w1436): the
       tapes of every tree, or of one at a time (streaming/learn.mojo `_members_at_once`). `_STREAMED`: number 8 of the
       shared run
  a GPU's own again
   24  optimize.minimize_robust's launches over 2500 scenarios (lane w1432; optimize/robust_sets.mojo, asked directly: its program would have to be saved):
       a tail's mean and its slope, the tail in two parts, and the scenarios a set lacks, in one block of scenarios or in three
   25  GridSearchCV over n_clusters and n_init of KMeans, three folds (lane w1443; cluster/kmeans_members.mojo): the members'
       Lloyd loops in rounds, a fold group a queue under the bound. `_KMEANS`. An Apple library fits the members one by one
       (its loop reads the centers' shift home every iteration), so there the case judges the bytes alone
   26  GridSearchCV over max_depth and min_samples_split of DecisionTreeRegressor, three folds (lane w1443;
       ensemble/forest_members.mojo): the members' trees in the same rounds, a fold group a queue under the bound. `_TREES`.
       On an Apple library as case 25
   27, 28  cases 21 and 22 by the estimator's OWN score (lane w1445; x_linear/deviance_device.mojo, glm/qn_codes_members.mojo): a
       fold's models scored by one request, a model a queue under the bound. (Case 25 scores so too.) `_OWN_GLM`, `_OWN_LOGISTIC`

The rooms of a driver over several devices: checks/native_tests/parallel_rooms_device.mojo. The bound is one word of the
process, so the cases run in order. Light: no input has more than 24 values but the frequencies and 128 rows.
The cases of both columns are run by device_room_batches.mojo, a GPU's own by device_room_batches_device.mojo; no `main()`
here. Fault arms: tools/identity_lanes/native_faults.checks, the rows of the two."""
from checks.native_tests.parity_b_common import (
    Kw, pb_attr, pb_call, pb_fit, pb_fit_codes, pb_free, pb_new,
)
from checks.native_tests.parity_b_common import pb_field, pb_grid, pb_result  # case 16 (lane w1426)
from checks.native_tests.parity_b_common import pb_fit_weighted, pb_fit_y2  # cases 17 and 19 (lane w1431)
from checks.native_tests.parity_b_common import pb_fit_labels_i64  # case 22 (lane w1431)
from core.accelerator_target import TARGET_HAS_APPLE_GPU  # case 25 (lane w1443)
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SchemaValue
from checks.native_tests.parity_c_common import Block
from checks.native_tests.parity_c_common2 import fn_call
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.device_room_bound import room_bound_cut, room_bound_set
from core.result_store import ResultArray
from std.memory import bitcast
from autograd.program_literals import ProgramLiterals  # case 24 (lane w1432)
from optimize.robust_sets import RobustSets
from optimize.search_run import SearchRun
from usermodel.lower import UmRecord

comptime _BOTH = 8
comptime _CASES = 29
comptime _STREAMED = 23      # the case past the first eight that the library of either column runs
comptime _ROBUST = 24
comptime _KMEANS = 25
comptime _TREES = 26
comptime _OWN_GLM = 27
comptime _OWN_LOGISTIC = 28


def _bytes_of(fields: List[ResultArray], mut kept: List[UInt8]) raises:
    """Every field's bytes, in order."""
    require(len(fields) > 0, "no field was answered")
    for f in range(len(fields)):  # small-loop(a call's fields)
        kept.extend(fields[f].data.copy())


def _numbers_of(values: List[Float64], mut kept: List[UInt8]):
    """A fitted attribute's values as their own bytes."""
    for i in range(len(values)):  # small-loop(a check's few values)
        var word = bitcast[DType.uint64](values[i])
        for b in range(8):  # small-loop(a word's bytes)
            kept.append(UInt8((word >> UInt64(8 * b)) & UInt64(255)))


def _vector(mut block: Block, values: List[Float32]):
    var shape: List[Int] = [len(values)]
    block.f64(values, shape)


def _sampled(which: Int) raises -> List[UInt8]:
    """Cases 0 to 5: the resampled statistics."""
    var kw = Kw()
    var block = Block()
    var keys = List[String]()
    var kept = List[UInt8]()
    var x: List[Float32] = [0.5, 2.0, 1.0, 4.5, 3.0, 6.0]
    var y: List[Float32] = [1.0, 0.25, 3.0, 2.0, 5.0, 4.0]
    if which == 0:
        _vector(block, x)
        keys.append(String("data"))
        kw.put_text("rvs", "norm")
        kw.put_text("statistic", "skew")
        kw.put_int("n_resamples", 12)
        kw.put_int("rng", 0)
        kept_call(String("stats.monte_carlo_test"), kw, keys, block, kept)
    elif which == 1:
        var sizes: List[Float32] = [6.0, 8.0, 7.0, 6.0]  # the first samples' sizes, then the second's
        var shape: List[Int] = [2, 2]
        block.f64(sizes, shape)
        keys.append(String("n_observations"))
        kw.put_text("test", "ttest_ind")
        kw.put_text("rvs", "norm")
        kw.put_dict("kwargs", [String("trim")], [0.2])
        kw.put_int("n_resamples", 10)
        kw.put_int("rng", 0)
        kept_call(String("stats.power"), kw, keys, block, kept)
    elif which == 2:
        var of_method = Kw()
        of_method.put_int("n_resamples", 12)
        of_method.put_int("rng", 0)
        var method = pb_new("PermutationMethod", of_method)
        try:
            _vector(block, x)
            _vector(block, y)
            keys.append(String("x"))
            keys.append(String("y"))
            kw.put_estimator("method", method)
            kept_call(String("stats.spearmanrho"), kw, keys, block, kept)
        finally:
            pb_free(method)
    elif which == 3:
        _vector(block, x)
        keys.append(String("data"))
        kw.put_text("dist", "norm")
        kw.put_int("n_mc_samples", 11)
        kw.put_int("rng", 0)
        kept_call(String("stats.goodness_of_fit"), kw, keys, block, kept)
    elif which == 4:
        var row: List[Float32] = [3.0, 4.0]
        var col: List[Float32] = [2.0, 5.0]
        _vector(block, row)
        _vector(block, col)
        keys.append(String("row"))
        keys.append(String("col"))
        kw.put_int("size", 5)
        kw.put_text("method", "boyett")
        kw.put_int("random_state", 0)
        kept_call(String("stats.random_table.rvs"), kw, keys, block, kept)
    else:
        _vector(block, x)
        _vector(block, y)
        keys.append(String("x"))
        keys.append(String("y"))
        kw.put_int("reps", 6)
        kw.put_int("random_state", 0)
        kept_call(String("stats.multiscale_graphcorr"), kw, keys, block, kept)
    return kept^


def kept_call(name: String, kw: Kw, keys: List[String], mut block: Block, mut kept: List[UInt8]) raises:
    _bytes_of(fn_call(name, kw, keys, block), kept)


def _genes(selected: Bool) raises -> List[UInt8]:
    """Cases 6 and 7: eight cells by three genes."""
    var cells: List[Float32] = [0.5, 1.25, 0.0, 0.5, 1.25, 0.25, 0.75, 1.0, 0.25, 1.5, 0.25, 0.0, 1.5, 0.5, 0.125, 0.25, 1.75,
                                1.0, 0.25, 1.75, 1.125, 0.5, 1.5, 1.0]
    var kept = List[UInt8]()
    if selected:
        var of_genes = Kw()
        of_genes.put_text("flavor", "seurat")
        of_genes.put_int("n_top_genes", 2)
        var made = pb_new("HighlyVariableGenes", of_genes)
        try:
            pb_fit(made, cells, 8, 3, List[Float32]())
            _numbers_of(pb_attr(made, "means_"), kept)
            _numbers_of(pb_attr(made, "dispersions_"), kept)
            _numbers_of(pb_attr(made, "dispersions_norm_"), kept)
        finally:
            pb_free(made)
        return kept^
    var block = Block()
    var shape: List[Int] = [8, 3]
    block.f32(cells, shape)
    var groups: List[Int] = [0, 0, 0, 1, 1, 2, 2, 2]
    var rows: List[Int] = [8]
    block.i64(groups, rows)
    var kw = Kw()
    kw.put_text("method", "wilcoxon")
    kw.put_bool("tie_correct", True)
    kept_call(String("rank_genes_groups"), kw, [String("X"), String("groupby")], block, kept)
    return kept^


def _rows() -> List[Float32]:
    """Six rows of two columns, three classes of two."""
    return [0.0, 0.25, 0.5, 0.0, 3.0, 3.5, 3.25, 3.0, 6.0, 0.5, 6.5, 0.0]


def _codes() -> List[Int32]:
    return [0, 0, 1, 1, 2, 2]


def _classes_of(name: String, kw: Kw, mut kept: List[UInt8]) raises:
    """A classifier of the six rows: its probabilities of them."""
    var made = pb_new(name, kw)
    try:
        pb_fit_codes(made, _rows(), 6, 2, _codes(), 3)
        _bytes_of(pb_call(made, "predict_proba", _rows(), 6, 2), kept)
    finally:
        pb_free(made)


def _fitted(which: Int) raises -> List[UInt8]:
    """Cases 9, 10, 12 and 13: the estimators."""
    var kept = List[UInt8]()
    if which == 9:
        _classes_of("GaussianProcessClassifier", Kw(), kept)
    elif which == 10:
        var kw = Kw()
        kw.put_text("metric", "manhattan")
        kw.put_float("perplexity", 1.5)
        kw.put_int("n_components", 1)
        kw.put_float("learning_rate", 10.0)
        kw.put_int("max_iter", 2)
        kw.put_array("init", [-0.5, 0.5, -0.25, 0.25, -0.125, 0.125], 1)
        var made = pb_new("TSNE", kw)
        try:
            pb_fit(made, _rows(), 6, 2, List[Float32]())
            _numbers_of(pb_attr(made, "embedding_"), kept)
        finally:
            pb_free(made)
    elif which == 12:
        var x: List[Float32] = [0.0, 5.0, 1.0, 1.0, 3.0, 1.5, 2.0, 4.0, 0.5, 3.0, 1.0, 2.5, 4.0, 2.0, 3.5, 5.0, 0.0, 3.0, 6.0, 6.0,
                                4.5, 7.0, 7.0, 4.0]
        var y: List[Float32] = [0.0, 1.0, 0.5, 2.0, 3.0, 2.5, 4.0, 3.5]
        for kind in range(2):  # small-loop(the two searches)
            var kw = Kw()
            kw.put_text("loss_function", "RMSE")
            kw.put_int("iterations", 2)
            kw.put_int("depth", 2)
            kw.put_text("bootstrap_type", "No")
            kw.put_float("random_strength", 0.0)
            kw.put_int("random_seed", 0)
            kw.put_text("feature_border_type", String("GreedyLogSum") if kind == 0 else String("MinEntropy"))
            var made = pb_new("GradientBoosting", kw)
            try:
                pb_fit(made, x, 8, 3, y)
                _bytes_of(pb_call(made, "predict", x, 8, 3), kept)
            finally:
                pb_free(made)
        # a sign on the second column: 381 candidates, which are two blocks of the greedy searcher's score launch and three of
        # the pointwise one's, or one. The step at the middle of that column is the best split, candidate 190
        var wide = List[Float32](capacity=384)
        var steps = List[Float32](capacity=128)
        for i in range(128):  # small-loop(the rows)
            wide.append(Float32((37 * i) % 128))
            wide.append(Float32(i))
            wide.append(Float32((91 * i) % 128))
            steps.append(Float32((8 if i >= 64 else 0) + (37 * i) % 128 // 32))
        for kind in range(2):  # small-loop(the two searchers)
            var kw = Kw()
            kw.put_text("loss_function", "RMSE")
            kw.put_int("iterations", 1)
            kw.put_int("depth", 2)
            kw.put_int("border_count", 128)
            kw.put_text("grow_policy", "SymmetricTree")
            kw.put_text("boosting_type", "Plain")
            kw.put_text("score_function", "L2")
            kw.put_int("leaf_estimation_iterations", 1)
            kw.put_text("bootstrap_type", "No")
            kw.put_float("random_strength", 0.0)
            kw.put_bool("boost_from_average", False)
            kw.put_bool("use_pointwise_searcher", kind == 1)
            kw.put_text("monotone_constraints", "(0,1,0)")
            kw.put_int("random_seed", 0)
            var made = pb_new("GradientBoosting", kw)
            try:
                pb_fit(made, wide, 128, 3, steps)
                _bytes_of(pb_call(made, "predict", wide, 128, 3), kept)
            finally:
                pb_free(made)
    else:
        for kind in range(3):  # small-loop(the three growths)
            var kw = Kw()
            kw.put_int("n_estimators", 3)
            kw.put_int("random_state", 7)
            if kind == 1:
                kw.put_int("max_leaf_nodes", 3)
            elif kind == 2:
                kw.put_bool("bootstrap", True)
                kw.put_text("class_weight", "balanced_subsample")
            _classes_of("ExtraTreesClassifier", kw, kept)
    return kept^


def _plus() raises -> List[UInt8]:
    """Case 8."""
    var block = Block()
    var truth: List[Float32] = [1.25, 3.5, 2.25, 5.0, 4.5, 0.75]
    var out_of_fold: List[Float32] = [1.0, 4.0, 2.0, 4.5, 4.625, 1.25]
    var folds: List[Float32] = [0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    var new_rows: List[Float32] = [1.5, 2.5, 3.5, 1.25, 2.75, 4.0]
    _vector(block, truth)
    _vector(block, out_of_fold)
    _vector(block, folds)
    var shape: List[Int] = [2, 3]
    block.f64(new_rows, shape)
    var kw = Kw()
    kw.put_float("confidence_level", 0.5)
    kw.put_text("method", "plus")
    var kept = List[UInt8]()
    kept_call(String("conformal.cross_conformal_interval"), kw,
              [String("y_true"), String("y_pred_oof"), String("folds"), String("y_pred_folds")], block, kept)
    return kept^


def _response() raises -> List[UInt8]:
    """Case 11."""
    var block = Block()
    var a: List[Float32] = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -6.0, -11.0, -6.0]
    var b: List[Float32] = [0.0, 0.0, 1.0]
    var c: List[Float32] = [1.0, 0.0, 0.0]
    var d: List[Float32] = [1.0]
    var of_a: List[Int] = [3, 3]
    var of_b: List[Int] = [3, 1]
    var of_c: List[Int] = [1, 3]
    var of_d: List[Int] = [1, 1]
    block.f64(a, of_a)
    block.f64(b, of_b)
    block.f64(c, of_c)
    block.f64(d, of_d)
    var w = List[Float64](capacity=300)
    for i in range(300):  # small-loop(the frequencies)
        w.append(0.0625 * Float64(i))
    var kw = Kw()
    kw.put_numbers("w", w^)
    var kept = List[UInt8]()
    kept_call(String("signal.freqresp"), kw, [String("s0"), String("s1"), String("s2"), String("s3")], block, kept)
    return kept^


def _explained() raises -> List[UInt8]:
    """Case 14."""
    var x: List[Float32] = [0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0]
    var y: List[Float32] = [3.0, 7.0, 1.0, 5.0]
    var rows: List[Float32] = [0.0, 0.0, 3.0, 1.0, -1.0, 4.0]
    var kept = List[UInt8]()
    var model = pb_new("LinearRegression", Kw())
    try:
        pb_fit(model, x, 4, 2, y)
        var kw = Kw()
        kw.put_estimator("model", model)
        kw.put_array("data", [0.0, 0.0, 1.0, 1.0], 2)
        kw.put_int("random_state", 0)
        var made = pb_new("KernelExplainer", kw)
        try:
            _bytes_of(pb_call(made, "shap_values", rows, 3, 2), kept)
        finally:
            pb_free(made)
    finally:
        pb_free(model)
    return kept^


def _spatial(which: Int) raises -> List[UInt8]:
    """Case 15, one of its three functions: the path of four cells, or the cells' places."""
    var block = Block()
    var square: List[Int] = [4, 4]
    var pairs: List[Int] = [4, 2]
    var cells: List[Int] = [4]
    var path: List[Float32] = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    var places: List[Float32] = [1.0, 1.0, 1.0, 2.0, 3.0, 1.0, 3.0, 3.0]
    var clusters: List[Int] = [0, 0, 1, 1]
    var kw = Kw()
    kw.put_int("seed", 11)
    var kept = List[UInt8]()
    if which == 0:
        block.f32(places, pairs)
        block.f32(path, square)
        kw.put_int("n_perms", 9)
        kept_call(String("spatial_autocorr"), kw, [String("X"), String("connectivities")], block, kept)
    elif which == 1:
        block.i64(clusters, cells)
        block.f32(path, square)
        kw.put_int("n_perms", 9)
        kept_call(String("nhood_enrichment"), kw, [String("clusters"), String("connectivities")], block, kept)
    else:
        block.f32(places, pairs)
        block.i64(clusters, cells)
        kw.put_text("mode", "L")
        kw.put_int("n_simulations", 3)
        kw.put_int("n_observations", 8)
        kw.put_int("n_steps", 4)
        kept_call(String("ripley"), kw, [String("coords"), String("clusters")], block, kept)
    return kept^


def _searched(part: Int) raises -> List[UInt8]:
    """Case 16, its parts: 0 n_jobs None, 1 n_jobs=1, whose units went a wave each and so to no request (lane w1437). Six rows of two columns in three blocks of two (x1 = -1, 1; x2 = 0, 2, 4 a block; y = 3 x1 + 2 x2), so a
    fold of KFold(3) is a block. The twelve members' scores and the refit's answers, whose words must not depend on how
    many fold groups one queue of the device held."""
    var x: List[Float32] = [-1.0, 0.0, 1.0, 0.0, -1.0, 2.0, 1.0, 2.0, -1.0, 4.0, 1.0, 4.0]
    var y: List[Float32] = [-3.0, 3.0, 1.0, 7.0, 5.0, 11.0]
    var kept = List[UInt8]()
    var base = pb_new("Ridge", Kw())
    try:
        var kw = Kw()
        kw.put_estimator("estimator", base)
        kw.put_int("cv", 3)
        kw.put_text("scoring", "neg_mean_squared_error")
        if part == 1:
            kw.put_int("n_jobs", 1)
        var made = pb_new("GridSearchCV", kw)
        try:
            var alphas = List[SchemaValue]()
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 4.0, String("")))
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 12.0, String("")))
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 28.0, String("")))
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 60.0, String("")))
            pb_grid(made, 0, "alpha", alphas)
            pb_fit(made, x, 6, 2, y)
            var results = pb_result(made, "cv_results_")
            _numbers_of(pb_field(results, "split0_test_score"), kept)
            _numbers_of(pb_field(results, "split1_test_score"), kept)
            _numbers_of(pb_field(results, "split2_test_score"), kept)
            _bytes_of(pb_call(made, "predict", x, 6, 2), kept)
        finally:
            pb_free(made)
    finally:
        pb_free(base)
    return kept^


def _searched_entry(which: Int) raises -> List[UInt8]:
    """Cases 17 to 20 (lane w1431): case 16's search over the Ridge members whose lone fit is the weighted entry
    (x_linear/ridge_members.mojo): 17 sample weights (2 a row, the alphas doubled: the same models), 18 one column
    (x1 alone), 19 two targets (y and 2 y), 20 positive=True on y = 3 x1 - 2 x2, whose second coefficient the constraint
    holds at zero. The members' scores and the refit's answers, whose words must not depend on how many fold groups one
    queue of the device held."""
    var x2: List[Float32] = [-1.0, 0.0, 1.0, 0.0, -1.0, 2.0, 1.0, 2.0, -1.0, 4.0, 1.0, 4.0]
    var x1: List[Float32] = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
    var y: List[Float32] = [-3.0, 3.0, 1.0, 7.0, 5.0, 11.0]
    var both: List[Float32] = [-3.0, -6.0, 3.0, 6.0, 1.0, 2.0, 7.0, 14.0, 5.0, 10.0, 11.0, 22.0]
    var held: List[Float32] = [-3.0, 3.0, -7.0, -1.0, -11.0, -5.0]  # (case 20: 3 x1 - 2 x2)
    var weights: List[Float32] = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    var kept = List[UInt8]()
    var settings = Kw()
    if which == 20:
        settings.put_bool("positive", True)
    var base = pb_new("Ridge", settings)
    try:
        var kw = Kw()
        kw.put_estimator("estimator", base)
        kw.put_int("cv", 3)
        kw.put_text("scoring", "neg_mean_squared_error")
        var made = pb_new("GridSearchCV", kw)
        try:
            var scale = 2.0 if which == 17 else 1.0
            var alphas = List[SchemaValue]()
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 4.0 * scale, String("")))
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 12.0 * scale, String("")))
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 28.0 * scale, String("")))
            alphas.append(SchemaValue(SCHEMA_VALUE_FLOAT, 60.0 * scale, String("")))
            pb_grid(made, 0, "alpha", alphas)
            if which == 17:
                pb_fit_weighted(made, x2, 6, 2, y, weights)
            elif which == 18:
                pb_fit(made, x1, 6, 1, y)
            elif which == 19:
                pb_fit_y2(made, x2, 6, 2, both, 2)
            else:
                pb_fit(made, x2, 6, 2, held)
            var results = pb_result(made, "cv_results_")
            _numbers_of(pb_field(results, "split0_test_score"), kept)
            _numbers_of(pb_field(results, "split1_test_score"), kept)
            _numbers_of(pb_field(results, "split2_test_score"), kept)
            if which == 18:
                _bytes_of(pb_call(made, "predict", x1, 6, 1), kept)
            else:
                _bytes_of(pb_call(made, "predict", x2, 6, 2), kept)
        finally:
            pb_free(made)
    finally:
        pb_free(base)
    return kept^


def _searched_glm(own: Bool) raises -> List[UInt8]:
    """Case 21 (lane w1431), and with `own`, the estimator's score in the scorer's place, case 27:
    GridSearchCV over four powers of TweedieRegressor(alpha=0), three folds, on six rows of one
    binary column (x = 0, 1 a block; y = 1, 4, 3, 6, 5, 8): the members of a wave fitted in rounds by one request
    (x_linear/glm_members.mojo), a fold group a queue under the bound. The twelve members' scores and the refit's
    answers, whose words must not depend on how many fold groups one queue of the device held."""
    var x: List[Float32] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    var y: List[Float32] = [1.0, 4.0, 3.0, 6.0, 5.0, 8.0]
    var kept = List[UInt8]()
    var settings = Kw()
    settings.put_float("alpha", 0.0)
    var base = pb_new("TweedieRegressor", settings)
    try:
        var kw = Kw()
        kw.put_estimator("estimator", base)
        kw.put_int("cv", 3)
        if not own:
            kw.put_text("scoring", "neg_mean_squared_error")
        var made = pb_new("GridSearchCV", kw)
        try:
            var powers = List[SchemaValue]()
            powers.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.0, String("")))
            powers.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
            powers.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, String("")))
            powers.append(SchemaValue(SCHEMA_VALUE_FLOAT, 3.0, String("")))
            pb_grid(made, 0, "power", powers)
            pb_fit(made, x, 6, 1, y)
            var results = pb_result(made, "cv_results_")
            _numbers_of(pb_field(results, "split0_test_score"), kept)
            _numbers_of(pb_field(results, "split1_test_score"), kept)
            _numbers_of(pb_field(results, "split2_test_score"), kept)
            _bytes_of(pb_call(made, "predict", x, 6, 1), kept)
        finally:
            pb_free(made)
    finally:
        pb_free(base)
    return kept^


def _searched_logistic(own: Bool) raises -> List[UInt8]:
    """Case 22 (lane w1431), and with `own`, as `_searched_glm`, case 28:
    GridSearchCV over four values of C of LogisticRegression, three folds, on twelve rows of one
    binary column (core/schema/verify_lanes.d/members_together_w1431_logistic.json has the rows and their fits by
    hand): the members of a wave fitted in rounds by one request (glm/impl/qn/qn_members.mojo), a fold group a queue
    under the bound. The twelve members' scores and the refit's answers, whose words must not depend on how many fold
    groups one queue of the device held."""
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    var y: List[Int64] = [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0]
    var kept = List[UInt8]()
    var base = pb_new("LogisticRegression", Kw())
    try:
        var kw = Kw()
        kw.put_estimator("estimator", base)
        kw.put_int("cv", 3)
        if not own:
            kw.put_text("scoring", "accuracy")
        var made = pb_new("GridSearchCV", kw)
        try:
            var penalties = List[SchemaValue]()
            penalties.append(SchemaValue(SCHEMA_VALUE_FLOAT, 100.0, String("")))
            penalties.append(SchemaValue(SCHEMA_VALUE_FLOAT, 10.0, String("")))
            penalties.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
            penalties.append(SchemaValue(SCHEMA_VALUE_FLOAT, 0.1, String("")))
            pb_grid(made, 0, "C", penalties)
            pb_fit_labels_i64(made, x, 12, 1, y)
            var results = pb_result(made, "cv_results_")
            _numbers_of(pb_field(results, "split0_test_score"), kept)
            _numbers_of(pb_field(results, "split1_test_score"), kept)
            _numbers_of(pb_field(results, "split2_test_score"), kept)
            _bytes_of(pb_call(made, "decision_function", x, 12, 1), kept)
        finally:
            pb_free(made)
    finally:
        pb_free(base)
    return kept^


def _streamed() raises -> List[UInt8]:
    """Case 23 (`_STREAMED`): twelve rows of a step, so that a tree splits, and a gradient in every answer."""
    var kw = Kw()
    kw.put_int("n_features", 1)
    kw.put_int("n_models", 3)
    kw.put_float("lambda_value", 4.0)
    kw.put_text("aggregation_method", "mean")
    kw.put_bool("disable_weighted_vote", False)
    kw.put_int("grace_period", 8)
    kw.put_float("delta", 0.5)
    kw.put_text("leaf_prediction", "model")
    kw.put_float("leaf_learning_rate", 0.01)
    kw.put_int("max_leaves", 4)
    kw.put_int("seed", 7)
    var none = Block()
    var made = fn_call(String("streaming.arf_regressor"), kw, List[String](), none)
    var block = Block()
    for f in range(len(made)):  # small-loop(the model and no answer)
        if made[f].name == "model":
            block.raw(made[f].data, made[f].dtype, [made[f].count()])
    require(block.count() == 1, "streaming.arf_regressor answered no model")
    var x: List[Float32] = [0.0, 5.0, 0.5, 4.5, 1.0, 5.5, 0.25, 4.0, 0.75, 5.25, 0.0, 4.75]
    var y: List[Float32] = [1.0, 3.0, 1.5, 3.5, 0.5, 2.5, 1.0, 3.0, 1.25, 3.25, 0.75, 2.75]
    var bar: List[Float32] = [1.0, -1.0, 0.5, 2.0, 1.0, 0.25, -0.5, 1.0, 1.0, 1.0, -2.0, 1.0]
    block.f32(x, [12, 1])
    block.f32(y, [12])
    block.f32(bar, [12])
    var kept = List[UInt8]()
    kept_call(String("streaming.test_then_learn_values_vjp"), Kw(), [String("model"), String("X"), String("y"), String("grad_y_pred")], block, kept)
    return kept^


def _robust() raises -> List[UInt8]:
    """Case 24 (`_ROBUST`): f(x, u) = (x - u)^2, the program's record written out: two inputs of one number, a difference and its square."""
    var ints: List[Int64] = [1, 2, 1, 1, 1, 1, 0, 2, 3, 2, 0, 1, 0, 0, 4, 2, 2, 2, 0, 0, 1, 3, 1, 1]
    var floats = List[Float32]()
    var params: List[Float32] = [0.0]
    var record = UmRecord(ints^, floats^, params^, ProgramLiterals(), String("the check's program"))
    var rounded = ProgramLiterals()
    var plan = record.lowered(List[Int](), rounded)
    var scenarios = List[Float32](capacity=2500)
    for i in range(2500):  # small-loop(the check's scenarios)
        scenarios.append(Float32((i * 7) % 2500) * Float32(0.01))
    var kept = List[Float64]()
    var sums = RobustSets[True](1, 1, plan, List[Float32](), scenarios, False, False)
    sums.mass[0] = 600.0
    sums.lined(List[Float32](), List[Float32]())
    var solve = SearchRun[True](List[Float32](length=1, fill=Float32(0)), List[Int32](length=1, fill=Int32(0)), 8, 1, 1, 1)
    solve.write(0, [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sums.answer(0, solve, 0, 1)  # (a row: its kind, the point, a direction, then the value and the slope)
    var told = solve.words(3, 2)
    var level = Float32(0)
    var apart = 0
    require(sums.parted(0, [3.0], 600.0, level, apart), "the tail has no two parts")
    for k in range(len(sums.f)):  # small-loop(a set)
        kept.append(Float64(sums.f[k]))
    kept.append(Float64(level))
    kept.append(Float64(apart))
    kept.append(Float64(sums.crossed(0, [4.0], level)))
    var sets = RobustSets[True](1, 1, plan, List[Float32](), scenarios, True, False)
    sets.begin([3.0], 0, 0)
    for k in range(len(sets.f)):  # small-loop(a set)
        kept.append(Float64(sets.f[k]))
    kept.append(Float64(told[0]))
    kept.append(Float64(told[1]))
    var bytes = List[UInt8]()
    _numbers_of(kept, bytes)
    return bytes^


def _searched_kmeans() raises -> List[UInt8]:
    """Case 25 (`_KMEANS`): GridSearchCV over two values of n_clusters and two of n_init of KMeans, three folds, on twelve
    rows of one column (core/schema/verify_lanes.d/members_together_w1443_kmeans.json has the rows and their fits by
    hand). The twelve members' scores and the refit's distances, whose words must not depend on how many fold groups one
    queue of the device held."""
    var x: List[Float32] = [-1.0, 1.0, 99.0, 101.0, 3.0, 5.0, 103.0, 105.0, 7.0, 9.0, 107.0, 109.0]
    var kept = List[UInt8]()
    var settings = Kw()
    settings.put_int("random_state", 0)
    var base = pb_new("KMeans", settings)
    try:
        var kw = Kw()
        kw.put_estimator("estimator", base)
        kw.put_int("cv", 3)
        var made = pb_new("GridSearchCV", kw)
        try:
            var clusters = List[SchemaValue]()
            clusters.append(SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")))
            clusters.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
            var restarts = List[SchemaValue]()
            restarts.append(SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")))
            restarts.append(SchemaValue(SCHEMA_VALUE_INT, 3.0, Int64(3), String("")))
            pb_grid(made, 0, "n_clusters", clusters)
            pb_grid(made, 0, "n_init", restarts)
            pb_fit(made, x, 12, 1, List[Float32]())
            var results = pb_result(made, "cv_results_")
            _numbers_of(pb_field(results, "split0_test_score"), kept)
            _numbers_of(pb_field(results, "split1_test_score"), kept)
            _numbers_of(pb_field(results, "split2_test_score"), kept)
            _bytes_of(pb_call(made, "transform", x, 12, 1), kept)
        finally:
            pb_free(made)
    finally:
        pb_free(base)
    return kept^


def _searched_trees() raises -> List[UInt8]:
    """Case 26 (`_TREES`): GridSearchCV over two depths and two least split sizes of DecisionTreeRegressor, three folds, on
    twelve rows of two binary columns (core/schema/verify_lanes.d/members_together_w1443_trees.json has the rows and their
    trees by hand). The twelve members' scores and the refit's answers, whose words must not depend on how many fold
    groups one queue of the device held."""
    var x: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                            1.0, 0.0, 1.0, 1.0]
    var y: List[Float32] = [0.0, 2.0, 8.0, 10.0, 3.0, 5.0, 11.0, 13.0, 6.0, 8.0, 14.0, 16.0]
    var kept = List[UInt8]()
    var settings = Kw()
    settings.put_int("random_state", 0)
    var base = pb_new("DecisionTreeRegressor", settings)
    try:
        var kw = Kw()
        kw.put_estimator("estimator", base)
        kw.put_int("cv", 3)
        kw.put_text("scoring", "neg_mean_squared_error")
        var made = pb_new("GridSearchCV", kw)
        try:
            var depths = List[SchemaValue]()
            depths.append(SchemaValue(SCHEMA_VALUE_INT, 1.0, Int64(1), String("")))
            depths.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
            var least = List[SchemaValue]()
            least.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
            least.append(SchemaValue(SCHEMA_VALUE_INT, 9.0, Int64(9), String("")))
            pb_grid(made, 0, "max_depth", depths)
            pb_grid(made, 0, "min_samples_split", least)
            pb_fit(made, x, 12, 2, y)
            var results = pb_result(made, "cv_results_")
            _numbers_of(pb_field(results, "split0_test_score"), kept)
            _numbers_of(pb_field(results, "split1_test_score"), kept)
            _numbers_of(pb_field(results, "split2_test_score"), kept)
            _bytes_of(pb_call(made, "predict", x, 12, 2), kept)
        finally:
            pb_free(made)
    finally:
        pb_free(base)
    return kept^


def _answer(which: Int, part: Int) raises -> List[UInt8]:
    if which == _OWN_GLM:
        return _searched_glm(True)
    if which == _OWN_LOGISTIC:
        return _searched_logistic(True)
    if which == _TREES:
        return _searched_trees()
    if which == _KMEANS:
        return _searched_kmeans()
    if which == _ROBUST:
        return _robust()
    if which == _STREAMED:
        return _streamed()
    if which == 22:
        return _searched_logistic(False)
    if which == 21:
        return _searched_glm(False)
    if which >= 17:
        return _searched_entry(which)
    if which == 16:
        return _searched(part)
    if which < 6:
        return _sampled(which)
    if which < 8:
        return _genes(which == 7)
    if which == 8:
        return _plus()
    if which == 11:
        return _response()
    if which == 14:
        return _explained()
    if which == 15:
        return _spatial(part)
    return _fitted(which)


def body(which: Int) raises:
    for part in range(3 if which == 15 else (2 if which == 16 else 1)):  # small-loop(a case's functions)
        var whole = _answer(which, part)
        require(len(whole) > 0, "nothing was answered")
        var split = List[UInt8]()
        var cut = 0
        room_bound_set(1)
        try:
            split = _answer(which, part)
            cut = room_bound_cut()
        finally:
            room_bound_set(0)
        # (lane w1431: case 21's request is served on every vendor now, Apple too, so every case asks for its room but, on
        # an Apple library, cases 25 and 26: lane w1443)
        require(cut > 0 or ((which == _KMEANS or which == _TREES) and TARGET_HAS_APPLE_GPU), "no batch was made smaller: the operation did not ask for its room")
        require(len(split) == len(whole), String(len(whole)) + " bytes in one batch, " + String(len(split)) + " in several")
        for i in range(len(whole)):  # small-loop(a case's few bytes)
            require(whole[i] == split[i], "byte " + String(i) + " of " + String(len(whole)) + " is " + String(whole[i])
                    + " in one batch and " + String(split[i]) + " in several")


def _device_body(which: Int) raises:
    try:
        body(_BOTH + which)
    except error:
        raise Error("case " + String(_BOTH + which) + ": " + String(error))


def _shared_body(which: Int) raises:
    """Cases 0 to 7, and `_STREAMED` as number 8 of them."""
    body(which if which < _BOTH else _STREAMED)


def run_shared_cases() raises:
    """Cases 0 to 7 and `_STREAMED`."""
    check_cases_serial("device_room_batches", _BOTH + 1, _shared_body)


def run_device_cases() raises:
    """Cases 8 to 28."""
    check_cases_serial("device_room_batches_device", _CASES - _BOTH, _device_body)
