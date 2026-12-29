# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RandomStream GIVEN AS A SEED, THROUGH THE C FUNCTIONS (core/seed_stream.mojo): `random_state=RandomStream(42)`
gives different splits in a reproducible sequence, on one rule for every class.

The outside reference: philox4x32-10 of counter 0 and key 0 is 6627e8d5 e169c58d bc57ac4c 9b00dbd8 (Random123's known
answers, kat_vectors). The first seed of RandomStream(0) is integers(0, 2**31) over block 0 of stream id 0: the 64-bit
word 0xe169c58d6627e8d5 times 2**31, its high 64 bits, i.e. 0xe169c58d >> 1 = 1890902726.

  test_the_first_seed_by_hand      RandomStream(0).integers(0, 2**31) is 1890902726, and KFold's first split from
                                   RandomStream(0) is KFold(random_state=1890902726)'s
  test_splits_are_a_sequence       two splits from one stream differ; each is the split of the integer the stream's twin
                                   draws; the stream put back to its first state repeats both; get_n_splits and
                                   get_params leave the stream where it is; a refused split has used its draw
  test_every_splitter_draws        the other eight splitters: the second split differs from the first, the counter up
                                   by one a call
  test_integer_and_none_unchanged  random_state=42: the same split every call; None: a new one
  test_fits_draw_one_seed          KMeans(init='random') fitted twice: the seeds of the twin's integers, one each
  test_clone_shares_the_stream     a clone goes on with the sequence of its original; a loaded one with a stream of
                                   its own from the saved position
  test_search_order_and_workers    GridSearchCV with a stream in its cv and one in its estimator (3 candidates, 3 folds):
                                   one seed for the folds, then one per fit candidate-major and the refit's (10); each
                                   unit's score is the fold's score of the tree given its twin integer; the same at 1
                                   worker and at 4; the second fit draws the next ones
  test_integer_seed_every_fit_the_same  an integer gives every fold of every candidate that integer
  test_functions                   train_test_split, KernelDensity.sample and cross_validate (the cv's seed, then one
                                   per fold's fit) draw from the stream
  test_child_stream                RandomStream(seed=parent) reads its seed when it is made
  test_stream_outlives_its_handle  the caller frees the stream: the splitter goes on with it
  test_two_threads_two_places      eight splits on four threads over one stream are the first eight of the sequence
                                   (none lost, none repeated)
  test_three_rows                  Andrew's three rows on KFold(shuffle=True), ShuffleSplit and train_test_split: None
                                   differs between calls, 42 repeats, RandomStream(42) gives two different results and
                                   the same sequence from a fresh RandomStream(42), and the stream's saved state repeats
  test_mixture_sample_draws        GaussianMixture: a fit and each sample one draw, repeated from the saved state
  test_conformal_draws             SplitConformalRegressor: fit and conformalize one draw each, predict none
  test_explainer_draws             PermutationExplainer.shap_values: one draw a call, repeated from the saved state
  test_match_draws                 NearestNeighborMatch(shuffle=True).match: one draw a call, repeated
  test_stream_as_grid_value        a grid of two streams: each candidate's 3 fits draw from its own, then one refit draw
                                   from each; the same seeds again give the same scores
  test_clone_of_three_nested_metas  Pipeline > VotingClassifier > Pipeline > tree(stream): the clone's fit draws at the
                                   deepest level and fits as the original does from the same place
  test_set_params_keeps_explicit_folds  a search's own explicit folds stay held across set_params (fails without the
                                   member_state_hold_callers fix: the second set_params refused its cv)
  test_freed_stream_refused_in_words  a stream freed before it is given is refused in words

Fault arm core/sabotage/seed_stream_stands_still.patch (a seed drawn for random_state does not advance the stream) fails
test_splits_are_a_sequence here, and the verify tests identity.random-stream-seeds.kfold-second and .kmeans-second-fit
catch it too (tools/identity_lanes/native_faults.checks). Fault arm core/sabotage/seed_stream_one_seed_per_search.patch
(every unit of a search fits with the first unit's seed) fails test_search_order_and_workers and test_functions (each
fold's score against its own twin integer) here, its row in tools/identity_lanes/native_faults.checks (this file is a
linked driver of tools/ops/native_fault_runner.py). The meta-estimators' nested fits:
tests/native/random_stream_nested_check.mojo.

Light: a dozen rows; serial but for the threaded case, whose point is the threads.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_threads, require
from mojo_api.capi_extern import SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE
from mojo_api.values import SchemaValue
from native.parity_b_common import (
    pb_admit_xy,
    Kw, ResultArray, pb_new, pb_free, pb_fit, pb_fit_codes, pb_call_kw, pb_call_refusal, pb_attr, pb_param,
    pb_set_params, pb_field, pb_test_rows, pb_clone, pb_grid, pb_result, pb_state_save, pb_state_load, f64s, same_values, det_x,
    pb_call, pb_new_refusal, pb_set_params_refusal,
)
from mojo_api.member import TreeValue
from native.parity_c_common import Block
from native.parity_c_common2 import fn_call


def _stream(seed: Int, stream: Int = 0) raises -> Int:
    var kw = Kw()
    kw.put_int(String("seed"), seed)
    kw.put_int(String("stream"), stream)
    return pb_new(String("RandomStream"), kw)


def _next_seed(stream: Int) raises -> Int:
    """The stream's public integers(0, 2**31): the twin a drawn seed is compared with."""
    var kw = Kw()
    kw.put_int(String("low"), 0)
    kw.put_int(String("high"), 2147483648)
    return Int(f64s(pb_call_kw(stream, String("integers"), List[Float32](), 0, 0, kw)[0])[0])


def _counter(stream: Int) raises -> Int:
    var state = pb_call_kw(stream, String("state_dict"), List[Float32](), 0, 0, Kw())
    return Int(pb_field(state, String("counter"))[0])


def _back_to_start(stream: Int, seed: Int) raises:
    var kw = Kw()
    var names: List[String] = ["seed", "stream", "counter"]
    var words: List[Float64] = [Float64(seed), 0.0, 0.0]
    kw.put_dict(String("state"), names, words^)
    _ = pb_call_kw(stream, String("load_state_dict"), List[Float32](), 0, 0, kw)


def _kfold(stream: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_splits"), 3)
    kw.put_bool(String("shuffle"), True)
    kw.put_estimator(String("random_state"), stream)
    return pb_new(String("KFold"), kw)


def _kfold_int(seed: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_splits"), 3)
    kw.put_bool(String("shuffle"), True)
    kw.put_int(String("random_state"), seed)
    return pb_new(String("KFold"), kw)


def _split(splitter: Int, rows: Int = 12) raises -> List[Float64]:
    return pb_test_rows(pb_call_kw(splitter, String("split"), det_x(rows, 2, 1), rows, 2, Kw()))


def _split_of(seed: Int) raises -> List[Float64]:
    var kf = _kfold_int(seed)
    try:
        return _split(kf)
    finally:
        pb_free(kf)


def test_the_first_seed_by_hand() raises:
    var twin = _stream(0)
    var rng = _stream(0)
    var kf = _kfold(rng)
    try:
        require(_next_seed(twin) == 1890902726, "RandomStream(0).integers(0, 2**31) is not 0xe169c58d >> 1")
        require(same_values(_split(kf), _split_of(1890902726)), "the first split is not that of the first seed")
    finally:
        pb_free(kf)
        pb_free(rng)
        pb_free(twin)


def test_splits_are_a_sequence() raises:
    var rng = _stream(42)
    var twin = _stream(42)
    var kf = _kfold(rng)
    try:
        var first = _split(kf)
        var second = _split(kf)
        require(not same_values(first, second), "two splits from one stream are the same split")
        require(same_values(first, _split_of(_next_seed(twin))), "the first split is not the twin's first seed's")
        require(same_values(second, _split_of(_next_seed(twin))), "the second split is not the twin's second seed's")
        require(_counter(rng) == 2, "two splits advanced the stream by " + String(_counter(rng)))
        _ = pb_call_kw(kf, String("get_n_splits"), List[Float32](), 0, 0, Kw())
        var given = pb_param(kf, String("random_state"))
        require(given.kind == SCHEMA_VALUE_ESTIMATOR and Int(given.integer) == rng,
                "get_params()['random_state'] is not the stream given")
        require(_counter(rng) == 2, "get_n_splits or get_params moved the stream")
        require(pb_call_refusal(kf, String("split"), det_x(2, 2, 1), 2, 2).byte_length() > 0,
                "3 folds of 2 rows were not refused")
        # a refused call has used its draw: nothing is given back (core/seed_stream_words.mojo NO GIVING BACK)
        require(_counter(rng) == 3, "a refused split did not use its draw: " + String(_counter(rng)))
        _back_to_start(rng, 42)
        require(same_values(_split(kf), first) and same_values(_split(kf), second),
                "the stream put back to its first state does not repeat the sequence")
    finally:
        pb_free(kf)
        pb_free(twin)
        pb_free(rng)


def test_every_splitter_draws() raises:
    var names: List[String] = [
        "StratifiedKFold", "GroupKFold", "StratifiedGroupKFold", "ShuffleSplit", "GroupShuffleSplit",
        "StratifiedShuffleSplit", "RepeatedKFold", "RepeatedStratifiedKFold",
    ]
    var x = det_x(24, 2, 1)
    for s in range(len(names)):  # small-loop(eight splitters)
        var rng = _stream(7)
        var kw = Kw()
        var grouped = names[s].find("Group") >= 0
        var folds = names[s].find("KFold") >= 0
        kw.put_int(String("n_splits"), 3)
        if folds and names[s].find("Repeated") < 0:
            kw.put_bool(String("shuffle"), True)
        if names[s].find("Repeated") >= 0:
            kw.put_int(String("n_repeats"), 2)
        kw.put_estimator(String("random_state"), rng)
        var h = pb_new(names[s], kw)
        try:
            var call = Kw()
            if grouped:
                var groups = List[Float64](capacity=24)
                for i in range(24):  # small-loop(24 rows: 12 groups of 2)
                    groups.append(Float64(i // 2))
                call.put_numbers(String("groups"), groups^)
            var y = List[Float32](capacity=24)
            for i in range(24):  # small-loop(24 rows: two classes)
                y.append(Float32(i % 2))
            var a = pb_test_rows(_split_y(h, x, y, call))
            var b = pb_test_rows(_split_y(h, x, y, call))
            require(not same_values(a, b), names[s] + ": two splits from one stream are the same split")
            require(_counter(rng) == 2, names[s] + ": two splits are not two draws")
        finally:
            pb_free(h)
            pb_free(rng)


def _split_y(h: Int, x: List[Float32], y: List[Float32], kw: Kw) raises -> List[ResultArray]:
    from native.parity_b_common import _adopt, _give_back, _method_call
    from mojo_api.values import MemberMatrix
    from mojo_api.capi_extern import MEMBER_F32
    var m = _adopt(h)
    var fields = List[ResultArray]()
    try:
        fields = _method_call(m, String("split"), MemberMatrix(Int(x.unsafe_ptr()), len(y), 2, MEMBER_F32),
                              MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F32), kw)
    finally:
        _give_back(m)
    _ = len(x)  # read through their addresses during the call
    _ = len(y)
    return fields^


def test_integer_and_none_unchanged() raises:
    var fixed = _kfold_int(42)
    var kw = Kw()
    kw.put_int(String("n_splits"), 3)
    kw.put_bool(String("shuffle"), True)
    kw.put_none(String("random_state"))
    var fresh = pb_new(String("KFold"), kw)
    try:
        require(same_values(_split(fixed), _split(fixed)), "random_state=42 gave two splits")
        # 48 rows: two equal permutations of them have probability 1 / 48!
        require(not same_values(_split(fresh, 48), _split(fresh, 48)), "random_state=None repeated a split")
    finally:
        pb_free(fixed)
        pb_free(fresh)


def _kmeans(seed: Int, stream: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_clusters"), 4)
    kw.put_text(String("init"), String("random"))
    kw.put_int(String("n_init"), 1)
    kw.put_int(String("max_iter"), 1)
    if stream != 0:
        kw.put_estimator(String("random_state"), stream)
    else:
        kw.put_int(String("random_state"), seed)
    return pb_new(String("KMeans"), kw)


def _centers_of(seed: Int, x: List[Float32]) raises -> List[Float64]:
    var km = _kmeans(seed, 0)
    try:
        pb_fit(km, x, 40, 2, List[Float32]())
        return pb_attr(km, String("cluster_centers_"))
    finally:
        pb_free(km)


def test_fits_draw_one_seed() raises:
    var rng = _stream(5)
    var twin = _stream(5)
    var km = _kmeans(0, rng)
    var x = det_x(40, 2, 3)
    try:
        require(_counter(rng) == 0, "the construction drew from the stream")
        pb_fit(km, x, 40, 2, List[Float32]())
        var first = pb_attr(km, String("cluster_centers_"))
        pb_fit(km, x, 40, 2, List[Float32]())
        var second = pb_attr(km, String("cluster_centers_"))
        require(_counter(rng) == 2, "two fits are not two draws")
        require(same_values(first, _centers_of(_next_seed(twin), x)), "the first fit is not the first seed's")
        require(same_values(second, _centers_of(_next_seed(twin), x)), "the second fit is not the second seed's")
    finally:
        pb_free(km)
        pb_free(twin)
        pb_free(rng)


def test_clone_shares_the_stream() raises:
    var rng = _stream(42)
    var twin = _stream(42)
    var kf = _kfold(rng)
    var copy = pb_clone(kf)
    var restored = 0
    try:
        require(_counter(rng) == 0, "clone drew from the stream")
        require(same_values(_split(kf), _split_of(_next_seed(twin))), "the original's split is not the first seed's")
        var second = _next_seed(twin)
        require(same_values(_split(copy), _split_of(second)), "the clone does not go on with the sequence")
        restored = pb_state_load(pb_state_save(copy))
        var held = pb_param(restored, String("random_state"))
        require(held.kind == SCHEMA_VALUE_ESTIMATOR and Int(held.integer) != rng,
                "a loaded state does not hold a stream of its own")
        require(same_values(_split(restored), _split_of(_next_seed(twin))),
                "the loaded splitter does not go on where the saved one was")
        require(_counter(rng) == 2, "save, load or the loaded splitter drew from the caller's stream")
    finally:
        if restored != 0:
            pb_free(restored)
        pb_free(copy)
        pb_free(kf)
        pb_free(twin)
        pb_free(rng)


def _search(tree: Int, cv: Int, workers: Int) raises -> Int:
    var kw = Kw()
    kw.put_estimator(String("estimator"), tree)
    kw.put_estimator(String("cv"), cv)
    kw.put_int(String("n_jobs"), workers)
    var h = pb_new(String("GridSearchCV"), kw)
    var depths = List[SchemaValue]()
    for d in range(1, 4):  # small-loop(three candidates)
        depths.append(SchemaValue(SCHEMA_VALUE_INT, Float64(d), Int64(d), String("")))
    pb_grid(h, 0, String("max_depth"), depths)
    return h


def _scores(search: Int) raises -> List[Float64]:
    var fields = pb_result(search, String("cv_results_"))
    var collected = List[Float64]()
    for s in range(3):  # small-loop(three folds)
        var one = pb_field(fields, "split" + String(s) + "_test_score")
        for k in range(len(one)):  # small-loop(three candidates)
            collected.append(one[k])
    return collected^


def _tree(seed: Int, stream: Int) raises -> Int:
    var kw = Kw()
    kw.put_text(String("splitter"), String("random"))
    if stream != 0:
        kw.put_estimator(String("random_state"), stream)
    else:
        kw.put_int(String("random_state"), seed)
    return pb_new(String("DecisionTreeClassifier"), kw)


def _codes(x: List[Float32], rows: Int, cols: Int) -> List[Int32]:
    var codes = List[Int32](capacity=rows)
    for i in range(rows):  # small-loop(a check's rows)
        codes.append(Int32(1) if x[i * cols] + x[i * cols + 1] > 0.0 else Int32(0))
    return codes^


def _tree_depth(seed: Int, depth: Int) raises -> Int:
    var kw = Kw()
    kw.put_text(String("splitter"), String("random"))
    kw.put_int(String("max_depth"), depth)
    kw.put_int(String("random_state"), seed)
    return pb_new(String("DecisionTreeClassifier"), kw)


def _fold_score(estimator: Int, cv_seed: Int, fold: Int, x: List[Float32], codes: List[Int32]) raises -> Float64:
    """Fold `fold`'s test score of `estimator` (an integer seed) over KFold(3, shuffle=True, random_state=cv_seed): the
    one unit of a search or cross_validate that fold names."""
    var y = List[Float32](capacity=len(codes))
    for i in range(len(codes)):  # small-loop(30 rows)
        y.append(Float32(Int(codes[i])))
    var cv = _kfold_int(cv_seed)
    try:
        return _cross_validate(estimator, cv, x, y)[fold]
    finally:
        pb_free(cv)


def test_search_order_and_workers() raises:
    # EVERY FIT DRAWS (core/seed_stream.mojo): the cv's seed, then one seed per (candidate, fold), candidate-major, then
    # the refit's; all before any worker, so 1 and 4 workers give the same scores
    var x = det_x(30, 3, 2)
    var codes = _codes(x, 30, 3)
    var by_workers = List[List[Float64]]()
    for w in range(2):  # small-loop(1 worker, then 4)
        var folds = _stream(11)
        var trees = _stream(12)
        var folds_twin = _stream(11)
        var trees_twin = _stream(12)
        var cv = _kfold(folds)
        var tree = _tree(0, trees)
        var search = _search(tree, cv, 1 if w == 0 else 4)
        try:
            # the caller's handles go at once: the search holds the splitter and both streams
            pb_free(tree)
            pb_free(cv)
            require(_counter(folds) == 0 and _counter(trees) == 0, "the search's construction drew")
            var both = List[Float64]()
            for fit in range(2):  # small-loop(two fits)
                pb_fit_codes(search, x, 30, 3, codes, 2)
                var got = _scores(search)
                require(_counter(folds) == fit + 1, "one fit of a search is not one draw of its cv's stream")
                require(_counter(trees) == 10 * (fit + 1), "one fit of a search over 3 candidates and 3 folds is not "
                        + "10 draws of its estimator's stream (9 fits and the refit): " + String(_counter(trees)))
                var cv_seed = _next_seed(folds_twin)
                for c in range(3):  # small-loop(three candidates)
                    for f in range(3):  # small-loop(three folds)
                        var unit = _tree_depth(_next_seed(trees_twin), c + 1)
                        try:
                            require(got[f * 3 + c] == _fold_score(unit, cv_seed, f, x, codes),
                                    "fit " + String(fit) + ", candidate " + String(c) + ", fold " + String(f)
                                    + " did not fit with its own seed, drawn candidate-major")
                        finally:
                            pb_free(unit)
                _ = _next_seed(trees_twin)  # (the refit's)
                for k in range(len(got)):  # small-loop(nine scores)
                    both.append(got[k])
            by_workers.append(both^)
        finally:
            pb_free(search)
            pb_free(folds)
            pb_free(trees)
            pb_free(folds_twin)
            pb_free(trees_twin)
    require(same_values(by_workers[0], by_workers[1]), "the search's folds or fits depend on the worker count")


def test_integer_seed_every_fit_the_same() raises:
    # an integer keeps giving every fit the same seed: each unit's score is that of the one integer
    var x = det_x(30, 3, 2)
    var codes = _codes(x, 30, 3)
    var cv = _kfold_int(7)
    var tree = _tree(21, 0)
    var search = _search(tree, cv, 2)
    try:
        pb_fit_codes(search, x, 30, 3, codes, 2)
        var got = _scores(search)
        for c in range(3):  # small-loop(three candidates)
            var unit = _tree_depth(21, c + 1)
            try:
                for f in range(3):  # small-loop(three folds)
                    require(got[f * 3 + c] == _fold_score(unit, 7, f, x, codes),
                            "an integer seed did not fit every fold with that integer")
            finally:
                pb_free(unit)
    finally:
        pb_free(search)
        pb_free(tree)
        pb_free(cv)


def _train_rows(stream: Int, seed: Int) raises -> List[Float64]:
    var b = Block()
    var rows = List[Float32](capacity=20)
    for i in range(20):  # small-loop(20 rows, each its own number)
        rows.append(Float32(i))
    var shape: List[Int] = [20]
    b.f32(rows, shape)
    var keys: List[String] = ["arrays"]
    var kw = Kw()
    if stream != 0:
        kw.put_estimator(String("random_state"), stream)
    else:
        kw.put_int(String("random_state"), seed)
    var collected = List[Float64]()
    var fields = fn_call(String("model_selection.train_test_split"), kw, keys, b)
    for f in range(len(fields)):  # small-loop(the call's fields)
        var one = f64s(fields[f])
        for k in range(len(one)):  # small-loop(20 rows)
            collected.append(one[k])
    return collected^


def _cross_validate(estimator: Int, cv: Int, x: List[Float32], y: List[Float32]) raises -> List[Float64]:
    var b = Block()
    var xs: List[Int] = [30, 3]
    var ys: List[Int] = [30]
    b.f32(x, xs)
    b.f32(y, ys)
    var keys: List[String] = ["X", "y"]
    var kw = Kw()
    kw.put_estimator(String("estimator"), estimator)
    kw.put_estimator(String("cv"), cv)
    return pb_field(fn_call(String("model_selection.cross_validate"), kw, keys, b), String("test_score"))


def test_functions() raises:
    var rng = _stream(3)
    var twin = _stream(3)
    var cv = _kfold(rng)
    var tree = _tree(0, rng)
    var kde = pb_new(String("KernelDensity"), Kw())
    try:
        var first = _train_rows(rng, 0)
        var second = _train_rows(rng, 0)
        require(not same_values(first, second), "train_test_split gave one split twice from one stream")
        require(same_values(first, _train_rows(0, _next_seed(twin))), "train_test_split's first is not the twin's")
        require(same_values(second, _train_rows(0, _next_seed(twin))), "train_test_split's second is not the twin's")
        var x = det_x(30, 3, 2)
        pb_fit(kde, x, 30, 3, List[Float32]())
        var ask = Kw()
        ask.put_int(String("n_samples"), 5)
        ask.put_estimator(String("random_state"), rng)
        var same = Kw()
        same.put_int(String("n_samples"), 5)
        same.put_int(String("random_state"), _next_seed(twin))
        require(same_values(f64s(pb_call_kw(kde, String("sample"), List[Float32](), 0, 0, ask)[0]),
                            f64s(pb_call_kw(kde, String("sample"), List[Float32](), 0, 0, same)[0])),
                "KernelDensity.sample(random_state=stream) is not the sample of the twin's integer")
        # cross_validate: the cv's seed first (the folds are made before any fit), then one seed per fold's fit
        var y = List[Float32](capacity=30)
        var codes = _codes(x, 30, 3)
        for i in range(30):  # small-loop(30 rows)
            y.append(Float32(Int(codes[i])))
        var got = _cross_validate(tree, cv, x, y)
        require(_counter(rng) == 7, "cross_validate over 3 folds is not one seed for the folds and one per fit: "
                + String(_counter(rng)))
        var cv_seed = _next_seed(twin)
        for f in range(3):  # small-loop(three folds)
            var int_tree = _tree(_next_seed(twin), 0)
            try:
                require(got[f] == _fold_score(int_tree, cv_seed, f, x, codes),
                        "cross_validate's fold " + String(f) + " did not fit with its own seed")
            finally:
                pb_free(int_tree)
    finally:
        pb_free(kde)
        pb_free(tree)
        pb_free(cv)
        pb_free(twin)
        pb_free(rng)


def test_child_stream() raises:
    var parent = _stream(9)
    var twin = _stream(9)
    var kw = Kw()
    kw.put_estimator(String("seed"), parent)
    var child = pb_new(String("RandomStream"), kw)
    try:
        require(_counter(parent) == 1 and _counter(child) == 0, "a child stream's seed is not one draw of its parent")
        var held = pb_param(child, String("seed"))
        require(held.kind == SCHEMA_VALUE_INT and Int(held.integer) == _next_seed(twin),
                "a child stream's seed is not the parent's next integer")
    finally:
        pb_free(child)
        pb_free(twin)
        pb_free(parent)


def test_stream_outlives_its_handle() raises:
    var rng = _stream(42)
    var twin = _stream(42)
    var kf = _kfold(rng)
    pb_free(rng)
    try:
        require(same_values(_split(kf), _split_of(_next_seed(twin))), "a freed stream's splitter lost its first split")
        require(same_values(_split(kf), _split_of(_next_seed(twin))), "a freed stream's splitter lost its second split")
        # another integer in its place: the stream is out of the parameter
        var kw = Kw()
        kw.put_int(String("random_state"), 42)
        pb_set_params(kf, kw)
        require(same_values(_split(kf), _split_of(42)), "set_params(random_state=42) did not replace the stream")
    finally:
        pb_free(kf)
        pb_free(twin)


def _two_splits(unit: Int, context: Int) raises:
    """One thread of test_two_threads_two_places, a file-scope `ThreadBody` (checks/native_tests/testsuite_base.mojo):
    two splits, on its own splitters, over the one stream. `context`: the address of two words, the splitters' and the
    answers' lists. A refused split fails the unit (check_cases_threads names it)."""
    var words = Pointer[Int, MutAnyOrigin](unsafe_from_address=context)
    var splitters_at = words[unsafe_offset=0]
    var got_at = words[unsafe_offset=1]
    for k in range(2 * unit, 2 * unit + 2):  # small-loop(this thread's two splitters)
        var h = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=splitters_at)[k]
        MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=got_at)[k] = _split(h)


def test_two_threads_two_places() raises:
    var rng = _stream(42)
    var twin = _stream(42)
    var splitters = List[Int](capacity=8)
    for _ in range(8):  # small-loop(eight splitters)
        splitters.append(_kfold(rng))
    var got = List[List[Float64]](length=8, fill=List[Float64]())
    # the body's two words (the splitters, the answers), read by `_two_splits` through their address until
    # check_cases_threads returns
    var words = List[Int](length=2, fill=0)
    words[0] = Int(splitters.unsafe_ptr())
    words[1] = Int(got.unsafe_ptr())
    try:
        check_cases_threads(String("random stream: four threads"), 4, _two_splits, Int(words.unsafe_ptr()))
        _ = len(words)
        _ = len(splitters)
        _ = len(got)
        require(_counter(rng) == 8, "eight splits on four threads are not eight draws")
        var taken = List[Bool](length=8, fill=False)
        for place in range(8):  # small-loop(the first eight seeds of the sequence)
            var want = _split_of(_next_seed(twin))
            var found = False
            for k in range(8):  # small-loop(the eight answers)
                if not taken[k] and not found and same_values(got[k], want):
                    taken[k] = True
                    found = True
            require(found, "no thread has the split of place " + String(place))
    finally:
        for k in range(8):  # small-loop(eight splitters)
            pb_free(splitters[k])
        pb_free(twin)
        pb_free(rng)


# ---------------------------------------------------------------- the three rows (Andrew, 2026-12-16)

comptime _GIVEN_NONE = 0
comptime _GIVEN_INT = 1
comptime _GIVEN_STREAM = 2


def _state_of(stream: Int) raises -> List[Float64]:
    """The stream's state_dict words (seed, stream, counter): its saved state."""
    var state = pb_call_kw(stream, String("state_dict"), List[Float32](), 0, 0, Kw())
    var words: List[Float64] = [pb_field(state, String("seed"))[0], pb_field(state, String("stream"))[0],
                                pb_field(state, String("counter"))[0]]
    return words^


def _load_state(stream: Int, words: List[Float64]) raises:
    var kw = Kw()
    var names: List[String] = ["seed", "stream", "counter"]
    kw.put_dict(String("state"), names, words.copy())
    _ = pb_call_kw(stream, String("load_state_dict"), List[Float32](), 0, 0, kw)


def _put_seed(mut kw: Kw, given: Int, value: Int) raises:
    if given == _GIVEN_NONE:
        kw.put_none(String("random_state"))
    elif given == _GIVEN_INT:
        kw.put_int(String("random_state"), value)
    else:
        kw.put_estimator(String("random_state"), value)


def _row_splitter(kind: Int, given: Int, value: Int) raises -> Int:
    """kind 0 KFold(3, shuffle=True), 1 ShuffleSplit(2, test_size=0.25); 2 is train_test_split (no object: 0)."""
    if kind == 2:
        return 0
    var kw = Kw()
    kw.put_int(String("n_splits"), 3 if kind == 0 else 2)
    if kind == 0:
        kw.put_bool(String("shuffle"), True)
    else:
        kw.put_float(String("test_size"), 0.25)
    _put_seed(kw, given, value)
    return pb_new(String("KFold") if kind == 0 else String("ShuffleSplit"), kw)


def _row_call(kind: Int, given: Int, value: Int, splitter: Int) raises -> List[Float64]:
    """One call of the row's object: a split of 48 rows, or train_test_split of 48 rows (its outputs end to end)."""
    if kind < 2:
        return _split(splitter, 48)
    var b = Block()
    var rows = List[Float32](capacity=48)
    for i in range(48):  # small-loop(48 rows, each its own number)
        rows.append(Float32(i))
    var shape: List[Int] = [48]
    b.f32(rows, shape)
    var keys: List[String] = ["arrays"]
    var kw = Kw()
    _put_seed(kw, given, value)
    var collected = List[Float64]()
    var fields = fn_call(String("model_selection.train_test_split"), kw, keys, b)
    for f in range(len(fields)):  # small-loop(the call's fields)
        var one = f64s(fields[f])
        for k in range(len(one)):  # small-loop(48 rows)
            collected.append(one[k])
    return collected^


def test_three_rows() raises:
    # random_state=None: fresh randomness; =42: the same split every call; =RandomStream(42): different splits in a
    # reproducible sequence, the same from a fresh RandomStream(42), and again from the stream's saved state
    var names: List[String] = ["KFold(shuffle=True)", "ShuffleSplit", "train_test_split"]
    for kind in range(3):  # small-loop(the three objects)
        var unseeded = _row_splitter(kind, _GIVEN_NONE, 0)
        var fixed = _row_splitter(kind, _GIVEN_INT, 42)
        var rng = _stream(42)
        var fresh = _stream(42)
        var by_stream = _row_splitter(kind, _GIVEN_STREAM, rng)
        var by_fresh = _row_splitter(kind, _GIVEN_STREAM, fresh)
        try:
            # 48 rows: two equal draws have probability 1 / 48! (a permutation) or less
            require(not same_values(_row_call(kind, _GIVEN_NONE, 0, unseeded),
                                    _row_call(kind, _GIVEN_NONE, 0, unseeded)),
                    names[kind] + ": random_state=None gave the same rows twice")
            require(same_values(_row_call(kind, _GIVEN_INT, 42, fixed), _row_call(kind, _GIVEN_INT, 42, fixed)),
                    names[kind] + ": random_state=42 gave two different results")
            var first = _row_call(kind, _GIVEN_STREAM, rng, by_stream)
            var second = _row_call(kind, _GIVEN_STREAM, rng, by_stream)
            require(not same_values(first, second), names[kind] + ": RandomStream(42) gave the same rows twice")
            require(same_values(_row_call(kind, _GIVEN_STREAM, fresh, by_fresh), first)
                    and same_values(_row_call(kind, _GIVEN_STREAM, fresh, by_fresh), second),
                    names[kind] + ": a fresh RandomStream(42) does not give the same sequence")
            var saved = _state_of(rng)
            var third = _row_call(kind, _GIVEN_STREAM, rng, by_stream)
            var fourth = _row_call(kind, _GIVEN_STREAM, rng, by_stream)
            _load_state(rng, saved)
            require(same_values(_row_call(kind, _GIVEN_STREAM, rng, by_stream), third)
                    and same_values(_row_call(kind, _GIVEN_STREAM, rng, by_stream), fourth),
                    names[kind] + ": the stream's saved state does not repeat what followed it")
        finally:
            var made: List[Int] = [unseeded, fixed, by_stream, by_fresh]
            for i in range(len(made)):  # small-loop(the four objects: none for train_test_split)
                if made[i] != 0:
                    pb_free(made[i])
            pb_free(rng)
            pb_free(fresh)


# ---------------------------------------------------------------- the calls w420 left unchecked


def _sample(gm: Int) raises -> List[Float64]:
    var kw = Kw()
    kw.put_int(String("n_samples"), 6)
    return f64s(pb_call_kw(gm, String("sample"), List[Float32](), 0, 0, kw)[0])


def test_mixture_sample_draws() raises:
    var rng = _stream(8)
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    kw.put_estimator(String("random_state"), rng)
    var gm = pb_new(String("GaussianMixture"), kw)
    var x = det_x(40, 2, 5)
    try:
        pb_fit(gm, x, 40, 2, List[Float32]())
        require(_counter(rng) == 1, "a GaussianMixture fit is not one draw")
        var saved = _state_of(rng)
        var a = _sample(gm)
        var b = _sample(gm)
        require(_counter(rng) == 3, "two samples are not two draws: " + String(_counter(rng)))
        require(not same_values(a, b), "two samples from one stream are the same rows")
        _load_state(rng, saved)
        require(same_values(_sample(gm), a) and same_values(_sample(gm), b),
                "the restored stream does not repeat the samples")
    finally:
        pb_free(gm)
        pb_free(rng)


def _ramp(rows: Int) -> List[Float32]:
    var y = List[Float32](capacity=rows)
    for i in range(rows):  # small-loop(a check's rows)
        y.append(Float32(i % 7) * 0.5 + Float32(i // 7))
    return y^


def test_conformal_draws() raises:
    # SplitConformalClassifier: fit draws (its own seed and its estimator's), conformalize draws its own
    var rng = _stream(4)
    var lr = pb_new(String("LogisticRegression"), Kw())
    var kw = Kw()
    kw.put_estimator(String("estimator"), lr)
    kw.put_float(String("confidence_level"), 0.9)
    kw.put_estimator(String("random_state"), rng)
    kw.put_bool(String("prefit"), False)
    var scr = pb_new(String("SplitConformalClassifier"), kw)
    var x = det_x(40, 2, 7)
    var y = List[Float32](capacity=40)
    for i in range(40):  # small-loop(a check's rows, two classes)
        y.append(Float32(i % 2))
    try:
        # (queries 1 and 2 of src/core/schema/conformal.json: fit and conformalize name their arrays themselves)
        pb_admit_xy(scr, 1, String("X_train"), x, 40, 2, String("y_train"), y)
        require(_counter(rng) == 1, "a conformal fit is not one draw: " + String(_counter(rng)))
        pb_admit_xy(scr, 2, String("X_conformalize"), x, 40, 2, String("y_conformalize"), y)
        require(_counter(rng) == 2, "conformalize is not one draw: " + String(_counter(rng)))
        var interval = Kw()
        _ = pb_call_kw(scr, String("predict"), x, 40, 2, interval)
        require(_counter(rng) == 2, "predict drew from the stream")
    finally:
        pb_free(scr)
        pb_free(lr)
        pb_free(rng)


def test_explainer_draws() raises:
    # PermutationExplainer.shap_values: one draw a call, repeated from the saved state
    var rng = _stream(6)
    var lr = pb_new(String("LinearRegression"), Kw())
    var x = det_x(24, 3, 1)
    pb_fit(lr, x, 24, 3, _ramp(24))
    var kw = Kw()
    kw.put_estimator(String("model"), lr)
    var background = List[Float64](capacity=12)
    for i in range(12):  # small-loop(4 background rows of 3)
        background.append(Float64(x[i]))
    kw.put_array(String("data"), background^, 3)
    kw.put_estimator(String("random_state"), rng)
    var ex = pb_new(String("PermutationExplainer"), kw)
    try:
        require(_counter(rng) == 0, "the explainer's construction drew")
        var saved = _state_of(rng)
        var first = f64s(pb_call_kw(ex, String("shap_values"), x, 6, 3, Kw())[0])
        var second = f64s(pb_call_kw(ex, String("shap_values"), x, 6, 3, Kw())[0])
        require(_counter(rng) == 2, "two shap_values calls are not two draws: " + String(_counter(rng)))
        _load_state(rng, saved)
        require(same_values(f64s(pb_call_kw(ex, String("shap_values"), x, 6, 3, Kw())[0]), first)
                and same_values(f64s(pb_call_kw(ex, String("shap_values"), x, 6, 3, Kw())[0]), second),
                "the restored stream does not repeat the explanations")
    finally:
        pb_free(ex)
        pb_free(lr)
        pb_free(rng)


def _match_pairs(m: Int) raises -> List[Float64]:
    var scores: List[Float32] = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8]
    var kw = Kw()
    var treated: List[Float64] = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    kw.put_array(String("treatment"), treated^, 0)
    var fields = pb_call_kw(m, String("match"), scores, 10, 1, kw)
    var collected = List[Float64]()
    for f in range(len(fields)):  # small-loop(the call's fields)
        var one = f64s(fields[f])
        for k in range(len(one)):  # small-loop(the pairs)
            collected.append(one[k])
    _ = len(scores)
    return collected^


def test_match_draws() raises:
    # NearestNeighborMatch(shuffle=True).match: one draw a call, repeated from the saved state
    var rng = _stream(9)
    var kw = Kw()
    kw.put_none(String("caliper"))
    kw.put_bool(String("replace"), False)
    kw.put_bool(String("shuffle"), True)
    kw.put_estimator(String("random_state"), rng)
    var m = pb_new(String("NearestNeighborMatch"), kw)
    try:
        var saved = _state_of(rng)
        var first = _match_pairs(m)
        var second = _match_pairs(m)
        require(_counter(rng) == 2, "two matches are not two draws: " + String(_counter(rng)))
        _load_state(rng, saved)
        require(same_values(_match_pairs(m), first) and same_values(_match_pairs(m), second),
                "the restored stream does not repeat the matches")
    finally:
        pb_free(m)
        pb_free(rng)


def test_stream_as_grid_value() raises:
    # GridSearchCV(tree, {random_state: [A, B]}, cv=3): each candidate's fits draw from its own stream, 3 each, then the
    # refit one from each; the same streams again give the same scores
    var x = det_x(30, 3, 2)
    var codes = _codes(x, 30, 3)
    var runs = List[List[Float64]]()
    for _ in range(2):  # small-loop(two searches over fresh streams of the same seeds)
        var a = _stream(31)
        var b = _stream(32)
        var kw = Kw()
        kw.put_text(String("splitter"), String("random"))
        var tree = pb_new(String("DecisionTreeClassifier"), kw)
        var skw = Kw()
        skw.put_estimator(String("estimator"), tree)
        skw.put_int(String("cv"), 3)
        var search = pb_new(String("GridSearchCV"), skw)
        try:
            var streams = List[SchemaValue]()
            var given: List[Int] = [a, b]
            for i in range(len(given)):  # small-loop(two streams)
                var handles: List[Int64] = [Int64(given[i])]
                streams.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]()))
            pb_grid(search, 0, String("random_state"), streams)
            pb_fit_codes(search, x, 30, 3, codes, 2)
            require(_counter(a) == 4 and _counter(b) == 4, "a grid of two streams over 3 folds is not 3 fits and one "
                    + "refit draw from each: " + String(_counter(a)) + ", " + String(_counter(b)))
            runs.append(_scores_of(search, 2))
        finally:
            pb_free(search)
            pb_free(tree)
            pb_free(a)
            pb_free(b)
    require(same_values(runs[0], runs[1]), "the same streams in the grid gave other scores")


def _scores_of(search: Int, candidates: Int) raises -> List[Float64]:
    var fields = pb_result(search, String("cv_results_"))
    var collected = List[Float64]()
    for s in range(3):  # small-loop(three folds)
        var one = pb_field(fields, "split" + String(s) + "_test_score")
        for k in range(min(len(one), candidates)):  # small-loop(the candidates)
            collected.append(one[k])
    return collected^


def _named(name: String, key: String, names: List[String], handles: List[Int]) raises -> Int:
    var kw = Kw()
    kw.put_estimators(key, names, handles)
    return pb_new(name, kw)


def test_clone_of_three_nested_metas() raises:
    # Pipeline([("v", VotingClassifier([("p", Pipeline([("t", tree(random_state=stream))]))]))]): its clone's fit draws
    # from the stream at the deepest level, and gives what the original's fit gives from the same place
    var rng = _stream(5)
    var tree = _tree(0, rng)
    var t_names: List[String] = ["t"]
    var p_names: List[String] = ["p"]
    var v_names: List[String] = ["v"]
    var t_handles: List[Int] = [tree]
    var inner = _named(String("Pipeline"), String("steps"), t_names, t_handles)
    var p_handles: List[Int] = [inner]
    var vote = _named(String("VotingClassifier"), String("estimators"), p_names, p_handles)
    var v_handles: List[Int] = [vote]
    var outer = _named(String("Pipeline"), String("steps"), v_names, v_handles)
    var copy = pb_clone(outer)
    var x = det_x(30, 3, 2)
    var codes = _codes(x, 30, 3)
    try:
        require(_counter(rng) == 0, "clone drew from the stream")
        pb_fit_codes(copy, x, 30, 3, codes, 2)
        require(_counter(rng) == 1, "the clone's fit did not draw from the stream three levels down: "
                + String(_counter(rng)))
        var by_copy = f64s(pb_call(copy, String("predict"), x, 30, 3)[0])
        _back_to_start(rng, 5)
        pb_fit_codes(outer, x, 30, 3, codes, 2)
        require(same_values(f64s(pb_call(outer, String("predict"), x, 30, 3)[0]), by_copy),
                "the clone and its original do not fit alike from the same place of the stream")
    finally:
        pb_free(copy)
        pb_free(outer)
        pb_free(vote)
        pb_free(inner)
        pb_free(tree)
        pb_free(rng)


def test_nested_handles_freed_before_the_fit() raises:
    # the same three levels, every inner handle freed right after it is given: the outer model keeps them, so its fit
    # still draws, and predicts what it does with them alive
    var x = det_x(30, 3, 2)
    var codes = _codes(x, 30, 3)
    var runs = List[List[Float64]]()
    for early in range(2):  # small-loop(the handles alive, then freed)
        var rng = _stream(5)
        var tree = _tree(0, rng)
        var t_names: List[String] = ["t"]
        var p_names: List[String] = ["p"]
        var v_names: List[String] = ["v"]
        var t_handles: List[Int] = [tree]
        var inner = _named(String("Pipeline"), String("steps"), t_names, t_handles)
        var p_handles: List[Int] = [inner]
        var vote = _named(String("VotingClassifier"), String("estimators"), p_names, p_handles)
        var v_handles: List[Int] = [vote]
        var outer = _named(String("Pipeline"), String("steps"), v_names, v_handles)
        if early == 1:
            pb_free(tree)
            pb_free(inner)
            pb_free(vote)
        try:
            for fit in range(2):  # small-loop(two fits: two places of the stream)
                pb_fit_codes(outer, x, 30, 3, codes, 2)
                require(_counter(rng) == fit + 1, "fit " + String(fit) + " did not draw once: " + String(_counter(rng)))
            runs.append(f64s(pb_call(outer, String("predict"), x, 30, 3)[0]))
        finally:
            pb_free(outer)
            if early == 0:
                pb_free(tree)
                pb_free(inner)
                pb_free(vote)
            pb_free(rng)
    require(same_values(runs[0], runs[1]), "freeing the inner handles changed the fit")


# ---------------------------------------------------------------- set_params, lifetimes


def _explicit_folds(n: Int) raises -> SchemaValue:
    """cv as explicit folds, a TREE of three (train, test) pairs over n rows (the C library's form): the search owns the
    folds splitter its construction makes of it."""
    var tree = TreeValue()
    tree.list(3)
    for f in range(3):  # small-loop(three folds)
        var train = List[Int]()
        var test = List[Int]()
        for i in range(n):  # small-loop(a check's rows)
            if i % 3 == f:
                test.append(i)
            else:
                train.append(i)
        tree.tuple(2)
        tree.list(len(train))
        for i in range(len(train)):  # small-loop(the fold's train rows)
            tree.integer(train[i])
        tree.list(len(test))
        for i in range(len(test)):  # small-loop(the fold's test rows)
            tree.integer(test[i])
    return tree.value()


def test_set_params_keeps_explicit_folds() raises:
    # member_state_hold_callers: a search's own explicit folds stay held across set_params naming something else; the
    # first set_params let them go before, so the second refused its own cv ("is not a live member state")
    var tree = _tree(3, 0)
    var kw = Kw()
    kw.put_estimator(String("estimator"), tree)
    kw.put_value(String("cv"), _explicit_folds(30))
    var search = pb_new(String("GridSearchCV"), kw)
    var x = det_x(30, 3, 2)
    var codes = _codes(x, 30, 3)
    try:
        var depths = List[SchemaValue]()
        for d in range(1, 3):  # small-loop(two candidates)
            depths.append(SchemaValue(SCHEMA_VALUE_INT, Float64(d), Int64(d), String("")))
        pb_grid(search, 0, String("max_depth"), depths)
        var jobs: List[Int] = [2, 1, 3]
        for i in range(len(jobs)):  # small-loop(three set_params, each naming n_jobs only)
            var change = Kw()
            change.put_int(String("n_jobs"), jobs[i])
            var words = pb_set_params_refusal(search, change)
            require(words.byte_length() == 0, "set_params(n_jobs=" + String(jobs[i]) + ") after another one refused: "
                    + words)
        pb_fit_codes(search, x, 30, 3, codes, 2)
        require(len(_scores_of(search, 2)) == 6, "the search did not fit over its three explicit folds")
    finally:
        pb_free(search)
        pb_free(tree)


def test_freed_stream_refused_in_words() raises:
    # a stream freed BEFORE it is given is refused in words; one freed after is kept alive by its holder
    # (test_stream_outlives_its_handle), never read from freed memory
    var rng = _stream(2)
    pb_free(rng)
    var kw = Kw()
    kw.put_int(String("n_splits"), 3)
    kw.put_bool(String("shuffle"), True)
    kw.put_estimator(String("random_state"), rng)
    require(pb_new_refusal(String("KFold"), kw).byte_length() > 0, "a freed stream was taken as a seed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
