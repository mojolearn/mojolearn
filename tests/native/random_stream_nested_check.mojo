# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEED OF EVERY NESTED FIT, THROUGH THE C FUNCTIONS (core/seed_fit_words.mojo THE RULE): a meta-estimator gives
each fit it makes of a nested estimator given a RandomStream a seed of its own, in the order the fits would run one
after another; a nested meta-estimator's fit is given one seed and its own fits take theirs from a RandomStream started
from it. For each kind: the members differ (each against its own twin integer where one member's output can be read),
a fresh equal stream repeats the fit, 1 and N workers (or devices) agree, an integer gives every member that integer.

  test_ovr_each_class_its_seed           OneVsRestClassifier(SGDClassifier(shuffle, stream)), 3 classes: 3 draws; class
                                         j's decision column is SGDClassifier(random_state=seed j) fitted on class j's
                                         indicator; n_jobs 1 and 4 agree; random_state=7: every column that of 7
  test_multioutput_each_output_its_seed  MultiOutputRegressor(SGDRegressor(shuffle, stream)), 2 outputs: output o's
                                         predict is SGDRegressor(random_state=seed o) on that column; an integer too
  test_calibration_each_fold_its_seed    CalibratedClassifierCV(cv=3): 3 draws (ensemble=True), 4 (ensemble=False); a
                                         fresh stream repeats predict_proba; n_jobs 1 and 4 agree
  test_stacking_each_fit_its_seed        StackingClassifier of two members given one stream, cv=3: 8 draws (each
                                         member's full fit and 3 fold fits); repeated; n_jobs 1 and 4 agree
  test_voting_each_member_its_seed       VotingClassifier of two trees given one stream: the vote of tree(seed 0) and
                                         tree(seed 1)
  test_rfe_each_round_its_seed           RFE(SGDClassifier(stream), 4 features to 1, step 1): 3 rounds and the final
                                         fit, 4 draws; repeated from a fresh stream
  test_search_over_a_pipeline_step       GridSearchCV(Pipeline([("t", tree(stream))]), 3 depths, 3 folds): 10 draws; the
                                         unit (candidate c, fold f) fits its tree with the first seed of
                                         RandomStream(that unit's draw) (worked out with a twin), at 1 and 4 workers
  test_bagging_member_stream_unused      Bagging sets its members' random_state from its own (scikit-learn's
                                         `_set_random_states`): a stream its member names is not drawn
  test_bagging_over_a_meta_base          Bagging(Pipeline(tree(stream))): the stream below is not drawn, the members'
                                         trees take seeds from the Bagging's own (not the stream's packed 0; another
                                         stream gives the same fit); n_jobs 1 and 4 agree
  test_parallel_cross_val_score_folds    cross_val_score(tree(stream), cv=3, devices=...): 3 draws in fold
                                         order; fold f's score is tree(seed f)'s; devices (0,) and (0, 1) agree
  test_parallel_cross_val_score_of_a_search  the same over GridSearchCV(tree(stream)): 3 draws, one per fold,
                                         made before any fold is fitted; devices (0,) and (0, 1) agree (this
                                         CPU library reads no devices: a GPU library's two ranks against one are
                                         capi/tests/verify_lane_faults.mojo test_devices_fits, the lane
                                         distributed.driver_cross_val_score_stream)
                                         (fault arm model_selection/sabotage/seed_stream_nested_search_shared.patch)
  test_a_search_below_carriers           MultiOutputRegressor(GridSearchCV(tree(stream))), 2 outputs, fitted twice: 2
                                         draws a fit; output o's predict is the search's by itself on RandomStream(seed
                                         o); with a VotingRegressor between them, on RandomStream of the first seed of
                                         RandomStream(seed o)
                                         (fault arm model_selection/sabotage/w859_carrier_search_shared.patch)

Fault arm ensemble/sabotage/seed_stream_nested_one_seed.patch (the seeds are drawn and none is set on the nested fits)
fails test_ovr_each_class_its_seed, test_multioutput_each_output_its_seed and test_voting_each_member_its_seed here
(tools/identity_lanes/native_faults.checks, a linked driver). Fault arm ensemble/sabotage/seed_stream_bag_meta_one_seed
.patch (a Bagging over a meta-estimator gives its members no keys) fails test_bagging_over_a_meta_base.

Light: 30 to 40 rows of 3 or 4 features; serial but for the n_jobs and device cases, whose point is the workers."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_INT
from mojo_api.values import SchemaValue
from native.parity_b_common import (
    Kw, pb_new, pb_free, pb_fit, pb_fit_codes, pb_fit_y2, pb_call, pb_call_kw, pb_attr, pb_field, pb_grid, pb_result,
    f64s, same_values, det_x,
)
from native.parity_c_common import Block
from native.parity_c_common2 import fn_call


# ---------------------------------------------------------------- the stream and its twin


def _stream(seed: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("seed"), seed)
    kw.put_int(String("stream"), 0)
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


def _derived(key: Int) raises -> Int:
    """The first seed of RandomStream(key): what a nested meta-estimator given `key` gives its first fit."""
    var s = _stream(key)
    try:
        return _next_seed(s)
    finally:
        pb_free(s)


# ---------------------------------------------------------------- fixtures and members


def _classes3(x: List[Float32], rows: Int, cols: Int) -> List[Int32]:
    var codes = List[Int32](capacity=rows)
    for i in range(rows):  # small-loop(a check's rows)
        var s = x[i * cols] + x[i * cols + 1]
        codes.append(Int32(0) if s < -0.33 else (Int32(1) if s < 0.33 else Int32(2)))
    return codes^


def _classes2(x: List[Float32], rows: Int, cols: Int) -> List[Int32]:
    var codes = List[Int32](capacity=rows)
    for i in range(rows):  # small-loop(a check's rows)
        codes.append(Int32(1) if x[i * cols] + x[i * cols + 1] > 0.0 else Int32(0))
    return codes^


def _indicator(codes: List[Int32], j: Int) -> List[Int32]:
    var out = List[Int32](capacity=len(codes))
    for i in range(len(codes)):  # small-loop(a check's rows)
        out.append(Int32(1) if Int(codes[i]) == j else Int32(0))
    return out^


def _labels(codes: List[Int32]) -> List[Float32]:
    var y = List[Float32](capacity=len(codes))
    for i in range(len(codes)):  # small-loop(a check's rows)
        y.append(Float32(Int(codes[i])))
    return y^


def _seed_kw(mut kw: Kw, seed: Int, stream: Int) raises:
    if stream != 0:
        kw.put_estimator(String("random_state"), stream)
    else:
        kw.put_int(String("random_state"), seed)


def _sgd(seed: Int, stream: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("max_iter"), 5)
    kw.put_none(String("tol"))
    kw.put_bool(String("shuffle"), True)
    _seed_kw(kw, seed, stream)
    return pb_new(String("SGDClassifier"), kw)


def _sgd_reg(seed: Int, stream: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("max_iter"), 5)
    kw.put_none(String("tol"))
    kw.put_bool(String("shuffle"), True)
    _seed_kw(kw, seed, stream)
    return pb_new(String("SGDRegressor"), kw)


def _tree(seed: Int, stream: Int, depth: Int = 3) raises -> Int:
    var kw = Kw()
    kw.put_text(String("splitter"), String("random"))
    kw.put_int(String("max_depth"), depth)
    _seed_kw(kw, seed, stream)
    return pb_new(String("DecisionTreeClassifier"), kw)


def _wrap(name: String, key: String, nested: Int, jobs: Int) raises -> Int:
    var kw = Kw()
    kw.put_estimator(key, nested)
    if jobs > 0:
        kw.put_int(String("n_jobs"), jobs)
    return pb_new(name, kw)


def _list_of(name: String, names: List[String], handles: List[Int], jobs: Int, cv: Int) raises -> Int:
    var kw = Kw()
    kw.put_estimators(String("estimators"), names, handles)
    if jobs > 0:
        kw.put_int(String("n_jobs"), jobs)
    if cv > 0:
        kw.put_int(String("cv"), cv)
    return pb_new(name, kw)


def _out(h: Int, method: String, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:
    return f64s(pb_call(h, method, x, rows, cols)[0])


# ---------------------------------------------------------------- the kinds


def _ovr_labels(seed: Int, stream: Int, jobs: Int, x: List[Float32], codes: List[Int32]) raises -> List[Float64]:
    """OneVsRestClassifier's predictions (it offers no decision_function): the class of the largest of its members'
    decisions."""
    var sgd = _sgd(seed, stream)
    var ovr = _wrap(String("OneVsRestClassifier"), String("estimator"), sgd, jobs)
    try:
        pb_fit_codes(ovr, x, 40, 3, codes, 3)
        return _out(ovr, String("predict"), x, 40, 3)
    finally:
        pb_free(ovr)
        pb_free(sgd)


def _binary_decision(seed: Int, x: List[Float32], codes: List[Int32], j: Int) raises -> List[Float64]:
    var one = _sgd(seed, 0)
    try:
        pb_fit_codes(one, x, 40, 3, _indicator(codes, j), 2)
        return _out(one, String("decision_function"), x, 40, 3)
    finally:
        pb_free(one)


def _labels_of(decisions: List[List[Float64]]) -> List[Float64]:
    """The label of each row: the first class with the largest decision."""
    var labels = List[Float64]()
    for i in range(len(decisions[0])):  # small-loop(a check's rows)
        var best = 0
        for j in range(1, len(decisions)):  # small-loop(three classes)
            if decisions[j][i] > decisions[best][i]:
                best = j
        labels.append(Float64(best))
    return labels^


def _column(values: List[Float64], width: Int, j: Int) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(values) // width):  # small-loop(a check's rows)
        out.append(values[i * width + j])
    return out^


def test_ovr_each_class_its_seed() raises:
    var x = det_x(40, 3, 4)
    var codes = _classes3(x, 40, 3)
    var rng = _stream(21)
    var twin = _stream(21)
    try:
        var dec = _ovr_labels(0, rng, 1, x, codes)
        require(_counter(rng) == 3, "a OneVsRest fit over 3 classes is not 3 draws: " + String(_counter(rng)))
        var members = List[List[Float64]]()
        for j in range(3):  # small-loop(three classes)
            members.append(_binary_decision(_next_seed(twin), x, codes, j))
        require(same_values(dec, _labels_of(members)), "the classes were not fitted with the stream's seeds in order")
        var fresh = _stream(21)
        var four = _stream(21)
        try:
            require(same_values(_ovr_labels(0, fresh, 1, x, codes), dec), "a fresh equal stream did not repeat it")
            require(same_values(_ovr_labels(0, four, 4, x, codes), dec), "n_jobs=4 fits other seeds than n_jobs=1")
        finally:
            pb_free(fresh)
            pb_free(four)
        var fixed = _ovr_labels(7, 0, 4, x, codes)
        var sevens = List[List[Float64]]()
        for j in range(3):  # small-loop(three classes)
            sevens.append(_binary_decision(7, x, codes, j))
        require(same_values(fixed, _labels_of(sevens)), "random_state=7 did not give every class the seed 7")
    finally:
        pb_free(twin)
        pb_free(rng)


def _targets2(x: List[Float32], rows: Int, cols: Int) -> List[Float32]:
    var y = List[Float32](capacity=2 * rows)
    for i in range(rows):  # small-loop(a check's rows)
        y.append(x[i * cols] + 2.0 * x[i * cols + 1])
        y.append(x[i * cols + 1] - x[i * cols + 2])
    return y^


def _multi_predict(seed: Int, stream: Int, jobs: Int, x: List[Float32], y: List[Float32]) raises -> List[Float64]:
    var sgd = _sgd_reg(seed, stream)
    var multi = _wrap(String("MultiOutputRegressor"), String("estimator"), sgd, jobs)
    try:
        pb_fit_y2(multi, x, 40, 3, y, 2)
        return _out(multi, String("predict"), x, 40, 3)
    finally:
        pb_free(multi)
        pb_free(sgd)


def _single_predict(seed: Int, x: List[Float32], y: List[Float32], o: Int) raises -> List[Float64]:
    var col = List[Float32](capacity=40)
    for i in range(40):  # small-loop(a check's rows)
        col.append(y[i * 2 + o])
    var one = _sgd_reg(seed, 0)
    try:
        pb_fit(one, x, 40, 3, col)
        return _out(one, String("predict"), x, 40, 3)
    finally:
        pb_free(one)


def test_multioutput_each_output_its_seed() raises:
    var x = det_x(40, 3, 5)
    var y = _targets2(x, 40, 3)
    var rng = _stream(22)
    var twin = _stream(22)
    var four = _stream(22)
    try:
        var got = _multi_predict(0, rng, 1, x, y)
        require(_counter(rng) == 2, "a MultiOutput fit over 2 outputs is not 2 draws: " + String(_counter(rng)))
        for o in range(2):  # small-loop(two outputs)
            require(same_values(_column(got, 2, o), _single_predict(_next_seed(twin), x, y, o)),
                    "output " + String(o) + " was not fitted with the stream's seed " + String(o))
        require(same_values(_multi_predict(0, four, 4, x, y), got), "n_jobs=4 fits other seeds than n_jobs=1")
        var fixed = _multi_predict(7, 0, 1, x, y)
        for o in range(2):  # small-loop(two outputs)
            require(same_values(_column(fixed, 2, o), _single_predict(7, x, y, o)),
                    "random_state=7 did not give output " + String(o) + " the seed 7")
    finally:
        pb_free(four)
        pb_free(twin)
        pb_free(rng)


def _calibrated(stream: Int, ensemble: Bool, jobs: Int, x: List[Float32], codes: List[Int32]) raises -> List[Float64]:
    var sgd = _sgd(0, stream)
    var kw = Kw()
    kw.put_estimator(String("estimator"), sgd)
    kw.put_int(String("cv"), 3)
    kw.put_bool(String("ensemble"), ensemble)
    kw.put_int(String("n_jobs"), jobs)
    var cal = pb_new(String("CalibratedClassifierCV"), kw)
    try:
        pb_fit_codes(cal, x, 40, 3, codes, 2)
        return _out(cal, String("predict_proba"), x, 40, 3)
    finally:
        pb_free(cal)
        pb_free(sgd)


def test_calibration_each_fold_its_seed() raises:
    var x = det_x(40, 3, 6)
    var codes = _classes2(x, 40, 3)
    var a = _stream(23)
    var b = _stream(23)
    var c = _stream(23)
    var d = _stream(23)
    try:
        var first = _calibrated(a, True, 1, x, codes)
        require(_counter(a) == 3, "a calibration over 3 folds is not 3 draws: " + String(_counter(a)))
        require(same_values(_calibrated(b, True, 1, x, codes), first), "a fresh equal stream did not repeat it")
        require(same_values(_calibrated(c, True, 4, x, codes), first), "n_jobs=4 fits other seeds than n_jobs=1")
        _ = _calibrated(d, False, 1, x, codes)
        require(_counter(d) == 4, "ensemble=False (3 folds and the full fit) is not 4 draws: " + String(_counter(d)))
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(c)
        pb_free(d)


def _stack_two(stream: Int, jobs: Int, x: List[Float32], codes: List[Int32]) raises -> List[Float64]:
    var sgd = _sgd(0, stream)
    var tree = _tree(0, stream)
    var names: List[String] = ["a", "b"]
    var handles: List[Int] = [sgd, tree]
    var stack = _list_of(String("StackingClassifier"), names, handles, jobs, 3)
    try:
        pb_fit_codes(stack, x, 40, 3, codes, 2)
        return _out(stack, String("predict_proba"), x, 40, 3)
    finally:
        pb_free(stack)
        pb_free(tree)
        pb_free(sgd)


def test_stacking_each_fit_its_seed() raises:
    var x = det_x(40, 3, 7)
    var codes = _classes2(x, 40, 3)
    var a = _stream(24)
    var b = _stream(24)
    var c = _stream(24)
    try:
        var first = _stack_two(a, 1, x, codes)
        require(_counter(a) == 8, "a stack of 2 members given one stream over 3 folds is not 8 draws (each member's "
                + "full fit and its 3 fold fits): " + String(_counter(a)))
        require(same_values(_stack_two(b, 1, x, codes), first), "a fresh equal stream did not repeat it")
        require(same_values(_stack_two(c, 4, x, codes), first), "n_jobs=4 fits other seeds than n_jobs=1")
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(c)


def _vote(first: Int, second: Int, stream: Int, x: List[Float32], codes: List[Int32]) raises -> List[Float64]:
    var t0 = _tree(first, stream)
    var t1 = _tree(second, stream)
    var names: List[String] = ["a", "b"]
    var handles: List[Int] = [t0, t1]
    var kw = Kw()
    kw.put_estimators(String("estimators"), names, handles)
    kw.put_text(String("voting"), String("soft"))
    var vote = pb_new(String("VotingClassifier"), kw)
    try:
        pb_fit_codes(vote, x, 40, 3, codes, 2)
        return _out(vote, String("predict_proba"), x, 40, 3)
    finally:
        pb_free(vote)
        pb_free(t1)
        pb_free(t0)


def test_voting_each_member_its_seed() raises:
    var x = det_x(40, 3, 8)
    var codes = _classes2(x, 40, 3)
    var rng = _stream(25)
    var twin = _stream(25)
    try:
        var got = _vote(0, 0, rng, x, codes)
        require(_counter(rng) == 2, "a vote of 2 members given one stream is not 2 draws: " + String(_counter(rng)))
        var s0 = _next_seed(twin)
        var s1 = _next_seed(twin)
        require(same_values(got, _vote(s0, s1, 0, x, codes)), "the members were not fitted with seeds 0 and 1 in order")
    finally:
        pb_free(twin)
        pb_free(rng)


def _rfe(stream: Int, x: List[Float32], codes: List[Int32]) raises -> List[Float64]:
    var sgd = _sgd(0, stream)
    var kw = Kw()
    kw.put_estimator(String("estimator"), sgd)
    kw.put_int(String("n_features_to_select"), 1)
    kw.put_int(String("step"), 1)
    var rfe = pb_new(String("RFE"), kw)
    try:
        pb_fit_codes(rfe, x, 30, 4, codes, 2)
        var out = pb_attr(rfe, String("ranking_"))
        var dec = _out(rfe, String("predict"), x, 30, 4)
        for i in range(len(dec)):  # small-loop(30 rows)
            out.append(dec[i])
        return out^
    finally:
        pb_free(rfe)
        pb_free(sgd)


def test_rfe_each_round_its_seed() raises:
    var x = det_x(30, 4, 9)
    var codes = _classes2(x, 30, 4)
    var a = _stream(26)
    var b = _stream(26)
    try:
        var first = _rfe(a, x, codes)
        require(_counter(a) == 4, "RFE from 4 features to 1 by 1 (3 rounds and the final fit) is not 4 draws: "
                + String(_counter(a)))
        require(same_values(_rfe(b, x, codes), first), "a fresh equal stream did not repeat it")
    finally:
        pb_free(a)
        pb_free(b)


def _kfold_int(seed: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_splits"), 3)
    kw.put_bool(String("shuffle"), True)
    kw.put_int(String("random_state"), seed)
    return pb_new(String("KFold"), kw)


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


def _pipeline_search(stream: Int, cv: Int, workers: Int) raises -> Int:
    var tree = _tree(0, stream)
    var names: List[String] = ["t"]
    var handles: List[Int] = [tree]
    var kw = Kw()
    kw.put_estimators(String("steps"), names, handles)
    var pipe = pb_new(String("Pipeline"), kw)
    var skw = Kw()
    skw.put_estimator(String("estimator"), pipe)
    skw.put_estimator(String("cv"), cv)
    skw.put_int(String("n_jobs"), workers)
    var search = pb_new(String("GridSearchCV"), skw)
    pb_free(pipe)
    pb_free(tree)
    var depths = List[SchemaValue]()
    for d in range(1, 4):  # small-loop(three candidates)
        depths.append(SchemaValue(SCHEMA_VALUE_INT, Float64(d), Int64(d), String("")))
    pb_grid(search, 0, String("t__max_depth"), depths)
    return search


def _search_scores(search: Int) raises -> List[Float64]:
    var fields = pb_result(search, String("cv_results_"))
    var collected = List[Float64]()
    for s in range(3):  # small-loop(three folds)
        var one = pb_field(fields, "split" + String(s) + "_test_score")
        for k in range(len(one)):  # small-loop(three candidates)
            collected.append(one[k])
    return collected^


def test_search_over_a_pipeline_step() raises:
    var x = det_x(30, 3, 2)
    var codes = _classes2(x, 30, 3)
    var y = _labels(codes)
    var by_workers = List[List[Float64]]()
    for w in range(2):  # small-loop(1 worker, then 4)
        var rng = _stream(27)
        var twin = _stream(27)
        var cv = _kfold_int(7)
        var search = _pipeline_search(rng, cv, 1 if w == 0 else 4)
        try:
            pb_fit_codes(search, x, 30, 3, codes, 2)
            require(_counter(rng) == 10, "a search over a Pipeline whose step names a stream (3 candidates, 3 folds) "
                    + "is not 10 draws (each fit of the Pipeline one, the refit one): " + String(_counter(rng)))
            var got = _search_scores(search)
            for c in range(3):  # small-loop(three candidates)
                for f in range(3):  # small-loop(three folds)
                    var unit = _tree(_derived(_next_seed(twin)), 0, c + 1)
                    try:
                        require(got[f * 3 + c] == _cross_validate(unit, cv, x, y)[f],
                                "candidate " + String(c) + ", fold " + String(f) + " did not fit its step with the "
                                + "first seed of RandomStream(its own draw)")
                    finally:
                        pb_free(unit)
            by_workers.append(got^)
        finally:
            pb_free(search)
            pb_free(cv)
            pb_free(twin)
            pb_free(rng)
    require(same_values(by_workers[0], by_workers[1]), "the search's fits depend on the worker count")


def _bagging(member_seed: Int, stream: Int, x: List[Float32], codes: List[Int32]) raises -> List[Float64]:
    var tree = _tree(member_seed, stream)
    var kw = Kw()
    kw.put_estimator(String("estimator"), tree)
    kw.put_int(String("n_estimators"), 3)
    kw.put_int(String("random_state"), 5)
    var bag = pb_new(String("BaggingClassifier"), kw)
    try:
        pb_fit_codes(bag, x, 40, 3, codes, 2)
        return _out(bag, String("predict_proba"), x, 40, 3)
    finally:
        pb_free(bag)
        pb_free(tree)


def test_bagging_member_stream_unused() raises:
    var x = det_x(40, 3, 11)
    var codes = _classes2(x, 40, 3)
    var rng = _stream(29)
    try:
        var got = _bagging(0, rng, x, codes)
        require(_counter(rng) == 0, "Bagging drew from its member's stream (its own random_state sets the members'): "
                + String(_counter(rng)))
        require(same_values(got, _bagging(99, 0, x, codes)), "Bagging's members did not take its own seeds")
    finally:
        pb_free(rng)


def _bagging_meta(member_seed: Int, stream: Int, jobs: Int, x: List[Float32],
                  codes: List[Int32]) raises -> List[Float64]:
    """BaggingClassifier(Pipeline([("t", tree(stream or member_seed))]), 3 members, random_state=5, n_jobs=jobs)."""
    var tree = _tree(member_seed, stream)
    var names: List[String] = ["t"]
    var handles: List[Int] = [tree]
    var pkw = Kw()
    pkw.put_estimators(String("steps"), names, handles)
    var pipe = pb_new(String("Pipeline"), pkw)
    var kw = Kw()
    kw.put_estimator(String("estimator"), pipe)
    kw.put_int(String("n_estimators"), 3)
    kw.put_int(String("random_state"), 5)
    if jobs > 0:
        kw.put_int(String("n_jobs"), jobs)
    var bag = pb_new(String("BaggingClassifier"), kw)
    try:
        pb_fit_codes(bag, x, 40, 3, codes, 2)
        return _out(bag, String("predict_proba"), x, 40, 3)
    finally:
        pb_free(bag)
        pb_free(pipe)
        pb_free(tree)


def test_bagging_over_a_meta_base() raises:
    var x = det_x(40, 3, 13)
    var codes = _classes2(x, 40, 3)
    var a = _stream(31)
    var b = _stream(77)
    var c = _stream(31)
    try:
        var got = _bagging_meta(0, a, 1, x, codes)
        require(_counter(a) == 0, "Bagging over a Pipeline drew from the stream below it (its own random_state sets "
                + "its members'): " + String(_counter(a)))
        # an undrawn stream packs as 0: the members' trees took seeds of their own, from the Bagging's seed
        require(not same_values(got, _bagging_meta(0, 0, 1, x, codes)),
                "the members' trees below the Pipeline all fitted with the stream's packed integer")
        require(same_values(_bagging_meta(0, b, 1, x, codes), got),
                "another stream below the Pipeline changed the fit (the Bagging's own seed decides)")
        require(same_values(_bagging_meta(0, c, 4, x, codes), got), "n_jobs=4 fits other seeds than n_jobs=1")
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(c)


def _parallel_scores(estimator: Int, x: List[Float32], y: List[Float32],
                     var devices: List[Float64]) raises -> List[Float64]:
    var b = Block()
    var xs: List[Int] = [30, 3]
    var ys: List[Int] = [30]
    b.f32(x, xs)
    b.f32(y, ys)
    var keys: List[String] = ["X", "y"]
    var kw = Kw()
    kw.put_estimator(String("estimator"), estimator)
    kw.put_int(String("cv"), 3)
    kw.put_numbers(String("devices"), devices^)
    # lane w520-d2 (NO_DUPLICATES P3): cross_val_score's own `devices` (was parallel_model_selection.cross_val_score)
    return pb_field(fn_call(String("model_selection.cross_val_score"), kw, keys, b), String("scores"))


def _int_folds(estimator: Int, x: List[Float32], y: List[Float32]) raises -> List[Float64]:
    var b = Block()
    var xs: List[Int] = [30, 3]
    var ys: List[Int] = [30]
    b.f32(x, xs)
    b.f32(y, ys)
    var keys: List[String] = ["X", "y"]
    var kw = Kw()
    kw.put_estimator(String("estimator"), estimator)
    kw.put_int(String("cv"), 3)
    return pb_field(fn_call(String("model_selection.cross_validate"), kw, keys, b), String("test_score"))


def test_parallel_cross_val_score_folds() raises:
    var x = det_x(30, 3, 12)
    var y = _labels(_classes2(x, 30, 3))
    var one = _stream(30)
    var two = _stream(30)
    var twin = _stream(30)
    var t1 = _tree(0, one)
    var t2 = _tree(0, two)
    try:
        var on_one: List[Float64] = [0.0]
        var got = _parallel_scores(t1, x, y, on_one^)
        require(_counter(one) == 3, "a cross_val_score over 3 folds is not 3 draws: " + String(_counter(one)))
        for f in range(3):  # small-loop(three folds)
            var unit = _tree(_next_seed(twin), 0)
            try:
                require(got[f] == _int_folds(unit, x, y)[f],
                        "fold " + String(f) + " was not fitted with the stream's seed " + String(f))
            finally:
                pb_free(unit)
        var on_two: List[Float64] = [0.0, 1.0]
        require(same_values(_parallel_scores(t2, x, y, on_two^), got), "two devices fit other seeds than one")
    finally:
        pb_free(t2)
        pb_free(t1)
        pb_free(twin)
        pb_free(two)
        pb_free(one)


def _fold_search(stream: Int) raises -> Int:
    """GridSearchCV(tree(stream), max_depth in (1, 2), cv=2): the estimator of a parallel cross_val_score."""
    var tree = _tree(0, stream)
    var kw = Kw()
    kw.put_estimator(String("estimator"), tree)
    kw.put_int(String("cv"), 2)
    var search = pb_new(String("GridSearchCV"), kw)
    pb_free(tree)
    var depths = List[SchemaValue]()
    for d in range(1, 3):  # small-loop(two candidates)
        depths.append(SchemaValue(SCHEMA_VALUE_INT, Float64(d), Int64(d), String("")))
    pb_grid(search, 0, String("max_depth"), depths)
    return search


def test_parallel_cross_val_score_of_a_search() raises:
    var x = det_x(30, 3, 14)
    var y = _labels(_classes2(x, 30, 3))
    var one = _stream(32)
    var two = _stream(32)
    var s1 = _fold_search(one)
    var s2 = _fold_search(two)
    try:
        var on_one: List[Float64] = [0.0]
        var got = _parallel_scores(s1, x, y, on_one^)
        # each fold's search is one fit of the cross-validation: one seed, drawn in fold order before any fold is fitted,
        # from which its own fits take theirs (core/seed_fit_words.mojo THE RULE). (It drew 5, its own 4 fits' and its
        # refit's, at one admission, and the three folds shared them.)
        require(_counter(one) == 3,
                "a cross_val_score of a search over 3 folds is not 3 draws: " + String(_counter(one)))
        var on_two: List[Float64] = [0.0, 1.0]
        require(same_values(_parallel_scores(s2, x, y, on_two^), got), "two devices fit other seeds than one")
    finally:
        pb_free(s2)
        pb_free(s1)
        pb_free(two)
        pb_free(one)


def _tree_search(stream: Int) raises -> Int:
    """GridSearchCV(DecisionTreeRegressor(splitter='random', random_state=stream), max_depth in (1, 2), cv=2)."""
    var kw = Kw()
    kw.put_text(String("splitter"), String("random"))
    kw.put_estimator(String("random_state"), stream)
    var tree = pb_new(String("DecisionTreeRegressor"), kw)
    var skw = Kw()
    skw.put_estimator(String("estimator"), tree)
    skw.put_int(String("cv"), 2)
    var search = pb_new(String("GridSearchCV"), skw)
    pb_free(tree)
    var depths = List[SchemaValue]()
    for d in range(1, 3):  # small-loop(two candidates)
        depths.append(SchemaValue(SCHEMA_VALUE_INT, Float64(d), Int64(d), String("")))
    pb_grid(search, 0, String("max_depth"), depths)
    return search


def _search_alone(seed: Int, x: List[Float32], y: List[Float32], o: Int) raises -> List[Float64]:
    """What `_tree_search` predicts for output `o` fitted by itself on RandomStream(seed): its fits draw from that
    stream one after another, which are the seeds a fit of it given `seed` takes."""
    var col = List[Float32](capacity=40)
    for i in range(40):  # small-loop(a check's rows)
        col.append(y[i * 2 + o])
    var own = _stream(seed)
    var search = _tree_search(own)
    try:
        pb_fit(search, x, 40, 3, col)
        return _out(search, String("predict"), x, 40, 3)
    finally:
        pb_free(search)
        pb_free(own)


def test_a_search_below_carriers() raises:
    var x = det_x(40, 3, 16)
    var y = _targets2(x, 40, 3)
    for deep in range(2):  # small-loop(the search is the MultiOutputRegressor's estimator; a VotingRegressor's member)
        var rng = _stream(33)
        var twin = _stream(33)
        var base = _tree_search(rng)
        if deep == 1:
            var names: List[String] = ["s"]
            var handles: List[Int] = [base]
            var vote = _list_of(String("VotingRegressor"), names, handles, 0, 0)
            pb_free(base)
            base = vote
        var multi = _wrap(String("MultiOutputRegressor"), String("estimator"), base, 1)
        pb_free(base)
        try:
            for fit in range(2):  # small-loop(the second fit admits the search again and draws the next seeds)
                pb_fit_y2(multi, x, 40, 3, y, 2)
                require(_counter(rng) == 2 * (fit + 1), "fit " + String(fit) + ": a search below a MultiOutputRegressor "
                        + "of 2 outputs is not 2 draws a fit: " + String(_counter(rng)))
                var got = _out(multi, String("predict"), x, 40, 3)
                for o in range(2):  # small-loop(two outputs)
                    var seed = _next_seed(twin)
                    if deep == 1:
                        seed = _derived(seed)
                    require(same_values(_column(got, 2, o), _search_alone(seed, x, y, o)), "fit " + String(fit)
                            + ", output " + String(o) + ": the search's fits did not take their seeds from its own")
        finally:
            pb_free(multi)
            pb_free(twin)
            pb_free(rng)


def main() raises:
    var suite = TestSuite()
    suite.test[test_ovr_each_class_its_seed]()
    suite.test[test_multioutput_each_output_its_seed]()
    suite.test[test_calibration_each_fold_its_seed]()
    suite.test[test_stacking_each_fit_its_seed]()
    suite.test[test_voting_each_member_its_seed]()
    suite.test[test_rfe_each_round_its_seed]()
    suite.test[test_search_over_a_pipeline_step]()
    suite.test[test_bagging_member_stream_unused]()
    suite.test[test_bagging_over_a_meta_base]()
    suite.test[test_parallel_cross_val_score_folds]()
    suite.test[test_parallel_cross_val_score_of_a_search]()
    suite.test[test_a_search_below_carriers]()
    suite^.run()
