# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_meta_suite.mojo and its wrapper
# parity_b_meta_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""META-ESTIMATORS AND RECURRENT SCORES AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): old rows with no successor
check (parity-audit-E chunks 5 to 8; ids of checks-b-work/missing.tsv in brackets), driven by name with nested
estimators passed as state handles (checks/native_tests/parity_b_common.mojo `Kw.put_estimator(s)`).

  check_recurrent_classifier_score   [12] LSTM / GRU / RNN classifiers (hidden_size 4, batch_size 16, max_epochs 2) on
                                     a rank-3 X (32 x 4 x 3): score == accuracy of their own predict (1e-6); a y one
                                     row short refused (old test_estimator_score_p2)
  check_recurrent_regressor_score    [13] the three regressors: score == R^2 of their own predict (1e-3), the
                                     definition 1 - SS_res / SS_tot; a short y refused
  check_stacking_fit_transform       [16] StackingRegressor([a: tree depth 3, b: tree depth 5], final tree depth 3,
                                     cv=3): fit_transform is (n, 2), column 0 equals a depth-3 tree fitted alone on
                                     the whole X (scikit-learn refits each member on all of X: 1e-6), transform(X)
                                     the same bytes, a 2-column X refused
  check_stacking_n_jobs              [15] n_jobs=2 fit_transform == the serial one, bit for bit
  check_meta_device_default          [952] the nine classes' device parameter defaults to None (get_params)
  check_meta_device_words            [947] set_params(device='tpu') and device=0 refused "device must be 'gpu', 'cpu'
                                     or None"
  check_meta_device_cpu              [951] set_params(device='cpu') admitted, get_params reads 'cpu' (every column)
  check_search_hands_device          [950] GridSearchCV(VotingClassifier([a: tree], device='cpu'), {voting: [hard]},
                                     cv=2): the refit best_estimator_ keeps device 'cpu'
  check_iterimp_one_step             [993] IterativeImputer(DecisionTreeRegressor(splitter='random',
                                     random_state=0), max_iter=1, skip_complete=True): the missing cells of column 1
                                     equal the same tree fitted alone on the complete rows, bit for bit (float32); the
                                     observed cells unchanged; n_iter_ 1
  check_iterimp_transform_repeats    [995] max_iter=3 over a 4-column X with missing cells: fit_transform finite and
                                     transform(X) the same bytes
  check_iterimp_classifier_step      [994] a DecisionTreeClassifier(splitter='random') step imputes class values
                                     only ({0, 1, 2}); transform == fit_transform

Not written (the lane brief: never pin a GPU build refusing device='cpu'; decided item 8): [948] [949] a member made
with device='gpu' under a meta given device='cpu', refused on a GPU column; [953] device='gpu' refused on a CPU-only
installation.

Light: a few dozen rows; serial.
"""
from std.math import isfinite, nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_codes, pb_call, pb_set_params, pb_set_params_refusal,
    pb_param, pb_fit_transform, pb_fit_transform_f64, pb_fit_steps, pb_fit_codes_steps, pb_call_steps,
    pb_score_steps, pb_score_codes_steps, pb_result, pb_call_refusal, f64s, det, det_x,
    same_values, all_close, has_words, shown,
)
from native.parity_a_public import grid_texts


# ---- recurrent scores [12] [13]

def _seq() -> List[Float32]:
    return det_x(32, 12, 2)  # 32 x 4 steps x 3 features


def _seq_y() -> List[Float32]:
    """y = X[:, -1, 0] + 0.5 X[:, -2, 1] (the old test's target)."""
    var x = _seq()
    var y = List[Float32](capacity=32)
    for i in range(32):  # small-loop(32 rows)
        y.append(x[i * 12 + 9] + Float32(0.5) * x[i * 12 + 7])
    return y^


def _seq_kw() -> Kw:
    var kw = Kw()
    kw.put_int(String("hidden_size"), 4)
    kw.put_int(String("batch_size"), 16)
    kw.put_int(String("max_epochs"), 2)
    return kw^


def r2_of(y: List[Float32], p: List[Float64]) -> Float64:
    """R^2 = 1 - SS_res / SS_tot (scikit-learn's r2_score, one output)."""
    var mean = 0.0
    for i in range(len(y)):  # small-loop(a check's targets)
        mean += Float64(y[i])
    mean /= Float64(len(y))
    var res = 0.0
    var tot = 0.0
    for i in range(len(y)):  # small-loop(a check's targets)
        res += (Float64(y[i]) - p[i]) ** 2
        tot += (Float64(y[i]) - mean) ** 2
    return 1.0 - res / tot


def check_recurrent_classifier_score() raises:
    var y = _seq_y()
    var codes = List[Int32](capacity=32)
    for i in range(32):  # small-loop(32 rows)
        codes.append(Int32(1) if y[i] > 0.0 else Int32(0))
    var names: List[String] = ["LSTMClassifier", "GRUClassifier", "RNNClassifier"]
    for n in range(3):  # small-loop(three classes)
        var h = pb_new(names[n], _seq_kw())
        try:
            pb_fit_codes_steps(h, _seq(), 32, 4, 3, codes, 2)
            var pred = f64s(pb_call_steps(h, String("predict"), _seq(), 32, 4, 3)[0])
            require(len(pred) == 32, names[n] + " predict holds " + String(len(pred)) + " values")
            var hits = 0
            for i in range(32):  # small-loop(32 rows)
                if pred[i] == Float64(Int(codes[i])):
                    hits += 1
            var got = pb_score_codes_steps(h, _seq(), 32, 4, 3, codes, 32)
            require(abs(got - Float64(hits) / 32.0) <= 1e-6, names[n] + " score " + String(got) + " is not accuracy "
                    + String(Float64(hits) / 32.0))
            var refused = False
            try:
                _ = pb_score_codes_steps(h, _seq(), 32, 4, 3, codes, 31)
            except:
                refused = True
            require(refused, names[n] + " scored a y one row short")
        finally:
            pb_free(h)


def check_recurrent_regressor_score() raises:
    var y = _seq_y()
    var names: List[String] = ["LSTMRegressor", "GRURegressor", "RNNRegressor"]
    for n in range(3):  # small-loop(three classes)
        var h = pb_new(names[n], _seq_kw())
        try:
            pb_fit_steps(h, _seq(), 32, 4, 3, y)
            var pred = f64s(pb_call_steps(h, String("predict"), _seq(), 32, 4, 3)[0])
            require(len(pred) == 32, names[n] + " predict holds " + String(len(pred)) + " values")
            var got = pb_score_steps(h, _seq(), 32, 4, 3, y, 32)
            var want = r2_of(y, pred)
            require(abs(got - want) <= 1e-3, names[n] + " score " + String(got) + " is not R^2 " + String(want))
            var refused = False
            try:
                _ = pb_score_steps(h, _seq(), 32, 4, 3, y, 31)
            except:
                refused = True
            require(refused, names[n] + " scored a y one row short")
        finally:
            pb_free(h)


# ---- stacking [15] [16]

def _reg_x() -> List[Float32]:
    return det_x(60, 4, 1)


def _reg_y() -> List[Float32]:
    """y = 2 x0 - x1 + 0.1 noise (the old test's target, a fixed spread for the noise)."""
    var x = _reg_x()
    var y = List[Float32](capacity=60)
    for i in range(60):  # small-loop(60 rows)
        y.append(Float32(2.0) * x[i * 4] - x[i * 4 + 1] + Float32(0.1 * det(i, 9)))
    return y^


def _tree(name: String, depth: Int) raises -> Int:
    var kw = Kw()
    kw.put_int(String("max_depth"), depth)
    return pb_new(name, kw)


def _stacking(n_jobs: Int, two: Bool, mut owned: List[Int]) raises -> Int:
    var a = _tree(String("DecisionTreeRegressor"), 3)
    owned.append(a)
    var names: List[String] = ["a"]
    var handles: List[Int] = [a]
    if two:
        var b = _tree(String("DecisionTreeRegressor"), 5)
        owned.append(b)
        names.append(String("b"))
        handles.append(b)
    var kw = Kw()
    kw.put_estimators(String("estimators"), names, handles)
    if two:
        var f = _tree(String("DecisionTreeRegressor"), 3)
        owned.append(f)
        kw.put_estimator(String("final_estimator"), f)
        kw.put_int(String("cv"), 3)
    if n_jobs != 0:
        kw.put_int(String("n_jobs"), n_jobs)
    return pb_new(String("StackingRegressor"), kw)


def _free_all(handles: List[Int]):
    for i in range(len(handles)):  # small-loop(a few states)
        pb_free(handles[i])


def check_stacking_fit_transform() raises:
    var owned = List[Int]()
    var m = 0
    var alone = 0
    try:
        m = _stacking(0, True, owned)
        var z = pb_fit_transform_f64(m, _reg_x(), 60, 4, _reg_y(), 2)
        alone = _tree(String("DecisionTreeRegressor"), 3)
        pb_fit(alone, _reg_x(), 60, 4, _reg_y())
        var p = f64s(pb_call(alone, String("predict"), _reg_x(), 60, 4)[0])
        for i in range(60):  # small-loop(60 rows)
            require(abs(z[i * 2] - p[i]) <= 1e-6, "column 0 row " + String(i) + " " + String(z[i * 2])
                    + " is not the member's prediction " + String(p[i]))
        var t = f64s(pb_call(m, String("transform"), _reg_x(), 60, 4)[0])
        require(same_values(t, z), "transform(X) is not fit_transform's bytes")
        var narrow = det_x(60, 2, 1)
        var said = pb_call_refusal(m, String("transform"), narrow, 60, 2)
        require(said.byte_length() > 0, "transform of a 2-column X answered")
    finally:
        if m != 0:
            pb_free(m)
        if alone != 0:
            pb_free(alone)
        _free_all(owned)


def check_stacking_n_jobs() raises:
    var owned = List[Int]()
    var serial = 0
    var parallel = 0
    try:
        serial = _stacking(0, False, owned)
        parallel = _stacking(2, False, owned)
        var a = pb_fit_transform_f64(serial, _reg_x(), 60, 4, _reg_y(), 1)
        var b = pb_fit_transform_f64(parallel, _reg_x(), 60, 4, _reg_y(), 1)
        require(same_values(a, b), "n_jobs=2 " + shown(b) + " is not the serial fit_transform " + shown(a))
    finally:
        if serial != 0:
            pb_free(serial)
        if parallel != 0:
            pb_free(parallel)
        _free_all(owned)


# ---- the meta classes' device parameter [947] [950] [951] [952]

comptime _META_COUNT = 9


def _meta_name(which: Int) -> String:
    var names: List[String] = [
        "VotingClassifier", "VotingRegressor", "StackingClassifier", "StackingRegressor", "MultiOutputClassifier",
        "MultiOutputRegressor", "OneVsRestClassifier", "CalibratedClassifierCV", "OneClassSVM",
    ]
    return names[which]


def _meta(which: Int, mut owned: List[Int]) raises -> Int:
    """The old test's BUILD: each meta class over a depth-2 tree (OneClassSVM alone)."""
    var name = _meta_name(which)
    if name == "OneClassSVM":
        return pb_new0(name)
    var classifier = has_words(name, "Classifier") or name == "CalibratedClassifierCV"
    var member = _tree(String("DecisionTreeClassifier") if classifier else String("DecisionTreeRegressor"), 2)
    owned.append(member)
    var kw = Kw()
    if has_words(name, "Voting") or has_words(name, "Stacking"):
        var names: List[String] = ["a"]
        var handles: List[Int] = [member]
        kw.put_estimators(String("estimators"), names, handles)
    else:
        kw.put_estimator(String("estimator"), member)
    if has_words(name, "Stacking") or name == "CalibratedClassifierCV":
        kw.put_int(String("cv"), 2)
    return pb_new(name, kw)


def check_meta_device_default() raises:
    for w in range(_META_COUNT):  # small-loop(nine classes)
        var owned = List[Int]()
        var h = 0
        try:
            h = _meta(w, owned)
            require(pb_param(h, String("device")).kind == SCHEMA_VALUE_NONE,
                    _meta_name(w) + " device does not default to None")
        finally:
            if h != 0:
                pb_free(h)
            _free_all(owned)


def check_meta_device_words() raises:
    for w in range(_META_COUNT):  # small-loop(nine classes)
        var owned = List[Int]()
        var h = 0
        try:
            h = _meta(w, owned)
            var tpu = Kw()
            tpu.put_text(String("device"), String("tpu"))
            var said = pb_set_params_refusal(h, tpu)
            require(has_words(said, "device must be 'gpu', 'cpu' or None"), _meta_name(w) + " 'tpu': '" + said + "'")
            var zero = Kw()
            zero.put_int(String("device"), 0)
            var said0 = pb_set_params_refusal(h, zero)
            require(has_words(said0, "device must be 'gpu', 'cpu' or None"), _meta_name(w) + " 0: '" + said0 + "'")
        finally:
            if h != 0:
                pb_free(h)
            _free_all(owned)


def check_meta_device_cpu() raises:
    for w in range(_META_COUNT):  # small-loop(nine classes)
        var owned = List[Int]()
        var h = 0
        try:
            h = _meta(w, owned)
            var cpu = Kw()
            cpu.put_text(String("device"), String("cpu"))
            pb_set_params(h, cpu)
            require(pb_param(h, String("device")).text == "cpu", _meta_name(w) + " device='cpu' not read back")
        finally:
            if h != 0:
                pb_free(h)
            _free_all(owned)


def check_search_hands_device() raises:
    var owned = List[Int]()
    var voting = 0
    var search = 0
    var best = 0
    try:
        var member = _tree(String("DecisionTreeClassifier"), 2)
        owned.append(member)
        var vkw = Kw()
        var names: List[String] = ["a"]
        var handles: List[Int] = [member]
        vkw.put_estimators(String("estimators"), names, handles)
        vkw.put_text(String("device"), String("cpu"))
        voting = pb_new(String("VotingClassifier"), vkw)
        var skw = Kw()
        skw.put_estimator(String("estimator"), voting)
        skw.put_int(String("cv"), 2)
        # the param_grid {voting: [hard]} given at construction, as a caller gives it (a TREE value the core reads at
        # construction); was the in-place grid entry added after it (core/member_host_door.mojo member_host_grid)
        var hard: List[String] = ["hard"]
        skw.put_value(String("param_grid"), grid_texts(String("voting"), hard))
        search = pb_new(String("GridSearchCV"), skw)
        var x = det_x(24, 3, 0)
        var codes = List[Int32](capacity=24)
        for i in range(24):  # small-loop(24 rows)
            codes.append(Int32(1) if x[i * 3] > 0.0 else Int32(0))
        pb_fit_codes(search, x, 24, 3, codes, 2)
        var fields = pb_result(search, String("best_estimator_"))
        best = Int(f64s(fields[0])[0])
        require(pb_param(best, String("device")).text == "cpu", "best_estimator_ lost device='cpu'")
    finally:
        if best != 0:
            pb_free(best)
        if search != 0:
            pb_free(search)
        if voting != 0:
            pb_free(voting)
        _free_all(owned)


# ---- IterativeImputer over a random-splitter tree [993] [994] [995]

def _random_tree(name: String) raises -> Int:
    var kw = Kw()
    kw.put_text(String("splitter"), String("random"))
    kw.put_int(String("random_state"), 0)
    return pb_new(name, kw)


def _imputer(member: Int, max_iter: Int, skip_complete: Bool) raises -> Int:
    var kw = Kw()
    kw.put_estimator(String("estimator"), member)
    kw.put_int(String("max_iter"), max_iter)
    kw.put_bool(String("skip_complete"), skip_complete)
    kw.put_int(String("random_state"), 0)
    return pb_new(String("IterativeImputer"), kw)


def check_iterimp_one_step() raises:
    # column 0 a fixed spread a, column 1 = 2 a + 0.1 noise, missing in every fourth row
    var n = 40
    var x = List[Float32](capacity=n * 2)
    var complete_a = List[Float32]()
    var complete_b = List[Float32]()
    var missing_a = List[Float32]()
    for i in range(n):  # small-loop(40 rows)
        var a = Float32(det(i, 3))
        var b = Float32(2.0) * a + Float32(0.1 * det(i, 4))
        x.append(a)
        if i % 4 == 0:
            x.append(nan[DType.float32]())
            missing_a.append(a)
        else:
            x.append(b)
            complete_a.append(a)
            complete_b.append(b)
    var member = _random_tree(String("DecisionTreeRegressor"))
    var imp = 0
    var alone = 0
    try:
        imp = _imputer(member, 1, True)
        var got = pb_fit_transform(imp, x, n, 2, List[Float32](), 2)
        alone = _random_tree(String("DecisionTreeRegressor"))
        pb_fit(alone, complete_a, len(complete_a), 1, complete_b)
        var want = f64s(pb_call(alone, String("predict"), missing_a, len(missing_a), 1)[0])
        var k = 0
        for i in range(n):  # small-loop(40 rows)
            require(got[i * 2] == Float64(x[i * 2]), "row " + String(i) + " column 0 changed")
            if i % 4 == 0:
                require(Float32(got[i * 2 + 1]) == Float32(want[k]), "row " + String(i) + " imputed "
                        + String(got[i * 2 + 1]) + ", the tree alone " + String(want[k]))
                k += 1
            else:
                require(got[i * 2 + 1] == Float64(x[i * 2 + 1]), "row " + String(i) + " column 1 changed")
    finally:
        if imp != 0:
            pb_free(imp)
        if alone != 0:
            pb_free(alone)
        pb_free(member)


def check_iterimp_transform_repeats() raises:
    var x = det_x(60, 4, 6)
    for i in range(60 * 4):  # small-loop(240 cells)
        if (i * 37) % 7 == 0:
            x[i] = nan[DType.float32]()
    var member = _random_tree(String("DecisionTreeRegressor"))
    var imp = 0
    try:
        imp = _imputer(member, 3, False)
        var first = pb_fit_transform(imp, x, 60, 4, List[Float32](), 4)
        for i in range(len(first)):  # small-loop(240 cells)
            require(isfinite(first[i]), "fit_transform left a non-finite cell at " + String(i))
        var again = f64s(pb_call(imp, String("transform"), x, 60, 4)[0])
        require(same_values(again, first), "transform(X) is not fit_transform's bytes")
    finally:
        if imp != 0:
            pb_free(imp)
        pb_free(member)


def check_iterimp_classifier_step() raises:
    var n = 60
    var x = List[Float32](capacity=n * 3)
    for i in range(n):  # small-loop(60 rows)
        var label = (i * 7 + 3) % 3
        x.append(nan[DType.float32]() if i % 3 == 1 and i % 2 == 0 else Float32(label))
        x.append(Float32(label + 1))
        x.append(Float32(label % 2))
    var member = _random_tree(String("DecisionTreeClassifier"))
    var imp = 0
    try:
        imp = _imputer(member, 2, True)
        var got = pb_fit_transform(imp, x, n, 3, List[Float32](), 3)
        for i in range(n):  # small-loop(60 rows)
            var v = got[i * 3]
            require(v == 0.0 or v == 1.0 or v == 2.0, "row " + String(i) + " imputed " + String(v)
                    + ", not a class value")
        var again = f64s(pb_call(imp, String("transform"), x, n, 3)[0])
        require(same_values(again, got), "transform(X) is not fit_transform's bytes")
    finally:
        if imp != 0:
            pb_free(imp)
        pb_free(member)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 11
    try:
        check_recurrent_classifier_score()
    except error:
        failures.note(String("recurrent_classifier_score"), error)
    try:
        check_recurrent_regressor_score()
    except error:
        failures.note(String("recurrent_regressor_score"), error)
    try:
        check_stacking_fit_transform()
    except error:
        failures.note(String("stacking_fit_transform"), error)
    try:
        check_stacking_n_jobs()
    except error:
        failures.note(String("stacking_n_jobs"), error)
    try:
        check_meta_device_default()
    except error:
        failures.note(String("meta_device_default"), error)
    try:
        check_meta_device_words()
    except error:
        failures.note(String("meta_device_words"), error)
    try:
        check_meta_device_cpu()
    except error:
        failures.note(String("meta_device_cpu"), error)
    try:
        check_search_hands_device()
    except error:
        failures.note(String("search_hands_device"), error)
    try:
        check_iterimp_one_step()
    except error:
        failures.note(String("iterimp_one_step"), error)
    try:
        check_iterimp_transform_repeats()
    except error:
        failures.note(String("iterimp_transform_repeats"), error)
    try:
        check_iterimp_classifier_step()
    except error:
        failures.note(String("iterimp_classifier_step"), error)
    failures.raise_if_any(String("parity_b meta"))


def test_recurrent_classifier_score() raises:
    check_recurrent_classifier_score()


def test_recurrent_regressor_score() raises:
    check_recurrent_regressor_score()


def test_stacking_fit_transform() raises:
    check_stacking_fit_transform()


def test_stacking_n_jobs() raises:
    check_stacking_n_jobs()


def test_meta_device_default() raises:
    check_meta_device_default()


def test_meta_device_words() raises:
    check_meta_device_words()


def test_meta_device_cpu() raises:
    check_meta_device_cpu()


def test_search_hands_device() raises:
    check_search_hands_device()


def test_iterimp_one_step() raises:
    check_iterimp_one_step()


def test_iterimp_transform_repeats() raises:
    check_iterimp_transform_repeats()


def test_iterimp_classifier_step() raises:
    check_iterimp_classifier_step()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
