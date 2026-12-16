# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# native-check: cpu
"""A RandomStream GIVEN AS A SEED, THROUGH THE C FUNCTIONS (core/seed_stream.mojo): `random_state=RandomStream(42)`
gives different splits in a reproducible sequence, on one rule for every class.

The outside reference: philox4x32-10 of counter 0 and key 0 is 6627e8d5 e169c58d bc57ac4c 9b00dbd8 (Random123's known
answers, kat_vectors). The first seed of RandomStream(0) is integers(0, 2**31) over block 0 of stream id 0: the 64-bit
word 0xe169c58d6627e8d5 times 2**31, its high 64 bits, i.e. 0xe169c58d >> 1 = 1890902726.

  test_the_first_seed_by_hand      RandomStream(0).integers(0, 2**31) is 1890902726, and KFold's first split from
                                   RandomStream(0) is KFold(random_state=1890902726)'s
  test_splits_are_a_sequence       two splits from one stream differ; each is the split of the integer the stream's twin
                                   draws; the stream put back to its first state repeats both; get_n_splits, get_params
                                   and a refused split leave the stream where it is
  test_every_splitter_draws        the other eight splitters: the second split differs from the first, the counter up
                                   by one a call
  test_integer_and_none_unchanged  random_state=42: the same split every call; None: a new one
  test_fits_draw_one_seed          KMeans(init='random') fitted twice: the seeds of the twin's integers, one each
  test_clone_shares_the_stream     a clone goes on with the sequence of its original; a saved state holds the integer
  test_search_order_and_workers    GridSearchCV with a stream in its cv and one in its estimator: one seed each, the
                                   scores of the search given those integers, the same at 1 worker and at 4; the second
                                   fit draws the next ones
  test_functions                   train_test_split, KernelDensity.sample and cross_validate draw from the stream
  test_child_stream                RandomStream(seed=parent) reads its seed when it is made
  test_stream_outlives_its_handle  the caller frees the stream: the splitter goes on with it
  test_two_threads_two_places      eight splits on four threads over one stream are the first eight of the sequence

Fault arm core/sabotage/seed_stream_stands_still.patch (a seed drawn for random_state does not advance the stream) fails
test_splits_are_a_sequence here, and the verify tests identity.random-stream-seeds.kfold-second and .kmeans-second-fit
catch it too (tools/identity_lanes/native_faults.checks).

Light: a dozen rows; serial but for the threaded case, whose point is the threads.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.host_parallel import host_parallelize
from mojo_api.capi_extern import SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE
from mojo_api.values import SchemaValue
from native.parity_b_common import (
    Kw, ResultArray, pb_new, pb_free, pb_fit, pb_fit_codes, pb_call_kw, pb_call_refusal, pb_attr, pb_param,
    pb_set_params, pb_field, pb_clone, pb_grid, pb_result, pb_state_save, pb_state_load, f64s, same_values, det_x,
)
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
    return pb_field(pb_call_kw(splitter, String("split"), det_x(rows, 2, 1), rows, 2, Kw()), String("test"))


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
        require(pb_call_refusal(kf, String("split"), det_x(2, 2, 1), 2, 2).byte_length() > 0,
                "3 folds of 2 rows were not refused")
        require(_counter(rng) == 2, "get_n_splits, get_params or a refused split moved the stream")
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
            var a = pb_field(_split_y(h, x, y, call), String("test"))
            var b = pb_field(_split_y(h, x, y, call), String("test"))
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
        require(held.kind == SCHEMA_VALUE_INT and Int(held.integer) == second,
                "a saved state does not hold the seed last drawn")
        require(_counter(rng) == 2, "save or load drew from the stream")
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
    var out = List[Float64]()
    for s in range(3):  # small-loop(three folds)
        var one = pb_field(fields, "split" + String(s) + "_test_score")
        for k in range(len(one)):  # small-loop(three candidates)
            out.append(one[k])
    return out^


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


def test_search_order_and_workers() raises:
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
                require(_counter(folds) == fit + 1 and _counter(trees) == fit + 1,
                        "one fit of a search is not one draw of each stream")
                var int_cv = _kfold_int(_next_seed(folds_twin))
                var int_tree = _tree(_next_seed(trees_twin), 0)
                var plain = _search(int_tree, int_cv, 1)
                try:
                    pb_fit_codes(plain, x, 30, 3, codes, 2)
                    require(same_values(got, _scores(plain)), "fit " + String(fit)
                            + " is not the search given the integers its streams draw")
                finally:
                    pb_free(plain)
                    pb_free(int_tree)
                    pb_free(int_cv)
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
    var out = List[Float64]()
    var fields = fn_call(String("model_selection.train_test_split"), kw, keys, b)
    for f in range(len(fields)):  # small-loop(the call's fields)
        var one = f64s(fields[f])
        for k in range(len(one)):  # small-loop(20 rows)
            out.append(one[k])
    return out^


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
        # cross_validate: the estimator's seed first, then the cv's (the order of its parameters)
        var y = List[Float32](capacity=30)
        var codes = _codes(x, 30, 3)
        for i in range(30):  # small-loop(30 rows)
            y.append(Float32(Int(codes[i])))
        var got = _cross_validate(tree, cv, x, y)
        require(_counter(rng) == 5, "cross_validate is not one seed for the estimator and one for the folds")
        var int_tree = _tree(_next_seed(twin), 0)
        var int_cv = _kfold_int(_next_seed(twin))
        try:
            require(same_values(got, _cross_validate(int_tree, int_cv, x, y)),
                    "cross_validate does not run with the integers its stream draws")
        finally:
            pb_free(int_tree)
            pb_free(int_cv)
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


def test_two_threads_two_places() raises:
    var rng = _stream(42)
    var twin = _stream(42)
    var splitters = List[Int](capacity=8)
    for _ in range(8):  # small-loop(eight splitters)
        splitters.append(_kfold(rng))
    var got = List[List[Float64]](length=8, fill=List[Float64]())
    var got_at = Int(got.unsafe_ptr())
    var splitters_at = Int(splitters.unsafe_ptr())

    def task(t: Int) {imm got_at, imm splitters_at}:
        # two splits a thread, on its own splitters, over the one stream
        for k in range(2 * t, 2 * t + 2):
            try:
                var h = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=splitters_at)[k]
                MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=got_at)[k] = _split(h)
            except:
                pass  # (an empty answer: not among the sequence below)

    host_parallelize(task, 4)
    _ = len(splitters)
    try:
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
