# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_repeat_suite.mojo and its wrapper
# parity_b_repeat_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""REPEATED RUNS, THE SEQUENCE ESTIMATORS' DEVICE ROWS AND A UMAP OPTION AT THE CORE'S BOUNDARY (lane checks-b,
2026-12-09): the old test_x_prep_twice.py (id 996), test_xseq_device_boundary.py (1007, 1008, 1010, 1011) and
test_umap_options.py (924) rows with no successor check, driven by name.

  check_prep_twice             [996] nineteen preprocessing / naive Bayes / discriminant / selection outputs computed
                               twice in one process (RobustScaler, MaxAbsScaler, QuantileTransformer(50),
                               PowerTransformer, OneHotEncoder, OrdinalEncoder, TargetEncoder fit_transform,
                               SimpleImputer, IterativeImputer(3), KBinsDiscretizer(4, ordinal), SplineTransformer,
                               PolynomialFeatures(2), GaussianNB proba and predict, MultinomialNB, CategoricalNB, LDA and
                               QDA proba, SelectKBest(2) scores_): the second pass equals the first byte for byte (the
                               old device-context hang on a second call; mutual_info_classif is a function: item 2)
  check_seq_cpu_device         [1007] MLPRegressor, MLPClassifier (two and three classes), LSTMRegressor, GRUClassifier
                               with device 'cpu': vendor cpu, one prediction per row, a regressor's score one value
  check_seq_default_device     [1008] the default fit runs on the library's vendor; device reads None; one prediction
                               per row
  check_mlp_multi_output       [1010] MLPRegressor(device 'cpu') on two targets (y, -y): predict 96 x 2, score one value
  check_seq_save_and_clone     [1011] device 'cpu' (GPU column) or None: a saved and loaded fit keeps the device,
                               predicts the same bytes on the same vendor; a clone keeps the device
  check_umap_target_metric     [924] UMAP(target_metric='hamming', n_neighbors 2) refused at a fit with y

Light: 96-row tables and 48 short sequences; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_y2, pb_fit_labels, pb_fit_transform, pb_fit_steps,
    pb_fit_codes_steps, pb_call, pb_call_steps, pb_score, pb_attr, pb_param, pb_state_save, pb_state_load, pb_clone, pb_used,
    pb_made_fit_refusal, pb_score_y2, f64s, det, det_x, fl, same_values, has_words, shown,
)
from std.math import nan, isfinite
from native.parity_b_common import ResultArray


def _same_outputs(a: List[List[Float64]], b: List[List[Float64]]) -> Int:
    """The first output index whose values differ, -1 when every output is equal (float32 / int answers widened to
    float64 exactly, so equal values are equal bytes; no output here holds a NaN)."""
    if len(a) != len(b):
        return 0
    for i in range(len(a)):  # small-loop(19 outputs)
        if not same_values(a[i], b[i]):
            return i
    return -1


def _prep_x() -> List[Float32]:
    """120 x 4 `det` values whose columns step through the hash at different rates (column j at row i takes index
    i * (2j + 1) + j). det_x(120, 4, 7) steps every column by the same 4 * 7919 per row, so column j is column 0 minus
    a constant (mod the hash's wrap): within one class the columns were affine copies of each other and QDA refused
    the class's singular covariance ("not full rank", scikit-learn's own refusal; box job cpc1-0098). The pass-to-pass
    comparison does not depend on the values."""
    var x = List[Float32](capacity=480)
    for i in range(120):  # small-loop(120 rows)
        for j in range(4):  # small-loop(four columns)
            x.append(Float32(det(i * (2 * j + 1) + j, 7)))
    return x^


def _run_prep() raises -> List[List[Float64]]:
    var x = _prep_x()
    var y = List[Float32](capacity=120)
    var c = List[Float32](capacity=480)
    var xn = x.copy()
    for i in range(120):  # small-loop(120 rows)
        var label = (1 if x[i * 4] + x[i * 4 + 1] > 0.0 else 0) + (1 if x[i * 4 + 2] > 0.5 else 0)
        y.append(Float32(label))
        for j in range(4):
            c.append(Float32(Int(abs(x[i * 4 + j]) * 2.0)))
    for i in range(0, 120, 9):  # small-loop(every ninth row)
        xn[i * 4 + 1] = nan[DType.float32]()
    var out = List[List[Float64]]()
    var names: List[String] = [
        "RobustScaler", "MaxAbsScaler", "QuantileTransformer", "PowerTransformer", "OneHotEncoder", "OrdinalEncoder",
        "SimpleImputer", "IterativeImputer", "KBinsDiscretizer", "SplineTransformer", "PolynomialFeatures",
    ]
    for k in range(len(names)):  # small-loop(eleven transformers)
        var kw = Kw()
        var data = x.copy()
        if k == 2:
            kw.put_int(String("n_quantiles"), 50)
        elif k == 4 or k == 5:
            data = c.copy()
            if k == 4:
                kw.put_bool(String("sparse_output"), False)
        elif k == 6:
            data = xn.copy()
        elif k == 7:
            kw.put_int(String("max_iter"), 3)
            kw.put_int(String("random_state"), 0)
            data = xn.copy()
        elif k == 8:
            kw.put_int(String("n_bins"), 4)
            kw.put_text(String("encode"), String("ordinal"))
        elif k == 10:
            kw.put_int(String("degree"), 2)
        var h = pb_new(names[k], kw)
        try:
            try:
                pb_fit(h, data, 120, 4, List[Float32]())
                out.append(f64s(pb_call(h, String("transform"), data, 120, 4)[0]))
            except error:
                # names the transformer (the run cpc1-0083 said only "the output buffer holds 12 values per row")
                raise Error(names[k] + ": " + String(error))
        finally:
            pb_free(h)
    var te_kw = Kw()
    te_kw.put_int(String("random_state"), 0)
    var te = pb_new(String("TargetEncoder"), te_kw)
    try:
        # y holds three integral classes (0, 1, 2), so target_type 'auto' is multiclass (scikit-learn's
        # type_of_target): one encoding per feature and class, 4 x 3 = 12 columns (was a 4-column dst, refused "the
        # output buffer holds 12 values per row of X")
        out.append(pb_fit_transform(te, c, 120, 4, y, 12))
    finally:
        pb_free(te)
    var clf_names: List[String] = [
        "GaussianNB", "MultinomialNB", "CategoricalNB", "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis",
    ]
    for k in range(len(clf_names)):  # small-loop(five classifiers)
        var data = c.copy() if k == 1 or k == 2 else x.copy()
        var h = pb_new0(clf_names[k])
        try:
            pb_fit_labels(h, data, 120, 4, y, 1)
            out.append(f64s(pb_call(h, String("predict_proba"), data, 120, 4)[0]))
            if k == 0:
                out.append(f64s(pb_call(h, String("predict"), data, 120, 4)[0]))
        finally:
            pb_free(h)
    var sk_kw = Kw()
    sk_kw.put_int(String("k"), 2)
    var sk = pb_new(String("SelectKBest"), sk_kw)
    try:
        pb_fit_labels(sk, x, 120, 4, y, 1)
        out.append(pb_attr(sk, String("scores_")))
    finally:
        pb_free(sk)
    return out^


def check_prep_twice() raises:
    var first = _run_prep()
    var second = _run_prep()
    require(len(first) == 19, String(len(first)) + " outputs, want 19")
    var at = _same_outputs(first, second)
    require(at < 0, "output " + String(at) + " of the second pass differs from the first")


# ---- the sequence estimators' device rows [1007] [1008] [1010] [1011]

def _table() -> List[Float32]:
    var x = List[Float32](capacity=96 * 6)
    for i in range(96 * 6):  # small-loop(fixture cells)
        x.append(Float32((det(i, 3) + 1.0) / 2.0))
    return x^


def _target() -> List[Float32]:
    var x = _table()
    var y = List[Float32](capacity=96)
    for i in range(96):  # small-loop(96 rows)
        var s = Float32(0.0)
        for j in range(6):
            s += x[i * 6 + j] * Float32(j + 1)
        y.append(s)
    return y^


def _classes(k: Int) -> List[Float32]:
    """Two classes above / below the median target, or three by its terciles (ranks of the 96 targets)."""
    var y = _target()
    var out = List[Float32](capacity=96)
    for i in range(96):  # small-loop(96 rows)
        var rank = 0
        for j in range(96):
            if y[j] < y[i] or (y[j] == y[i] and j < i):
                rank += 1
        out.append(Float32(rank * k // 96))
    return out^


def _series() -> List[Float32]:
    return det_x(48, 15, 5)  # 48 x 5 steps x 3 features


def _series_y() -> List[Float32]:
    var x = _series()
    var y = List[Float32](capacity=48)
    for i in range(48):  # small-loop(48 rows)
        y.append(x[i * 15 + 12] + Float32(0.5) * x[i * 15 + 10])
    return y^


def _seq_name(k: Int) -> String:
    var names: List[String] = ["MLPRegressor", "MLPClassifier", "MLPClassifier", "LSTMRegressor", "GRUClassifier"]
    return names[k]


def _seq(k: Int, device: String) raises -> Int:
    var kw = Kw()
    if k < 3:
        kw.put_numbers(String("hidden_layer_sizes"), fl(8.0))
        kw.put_int(String("max_iter"), 6)
    else:
        kw.put_int(String("hidden_size"), 6)
        kw.put_int(String("max_epochs"), 3)
        kw.put_int(String("batch_size"), 16)
    kw.put_int(String("random_state"), 7)
    if device.byte_length() > 0:
        kw.put_text(String("device"), device)
    var h = pb_new(_seq_name(k), kw)
    try:
        if k == 0:
            pb_fit(h, _table(), 96, 6, _target())
        elif k == 1 or k == 2:
            pb_fit_labels(h, _table(), 96, 6, _classes(k + 1), 1)
        elif k == 3:
            pb_fit_steps(h, _series(), 48, 5, 3, _series_y())
        else:
            var codes = List[Int32](capacity=48)
            var sy = _series_y()
            for i in range(48):  # small-loop(48 rows)
                codes.append(Int32(1) if sy[i] > 0.0 else Int32(0))
            pb_fit_codes_steps(h, _series(), 48, 5, 3, codes, 2)
    except error:
        pb_free(h)
        raise error^
    return h


def _predict(h: Int, k: Int) raises -> List[Float64]:
    if k >= 3:
        return f64s(pb_call_steps(h, String("predict"), _series(), 48, 5, 3)[0])
    return f64s(pb_call(h, String("predict"), _table(), 96, 6)[0])


def _rows(k: Int) -> Int:
    return 48 if k >= 3 else 96


def check_seq_cpu_device() raises:
    var failures = Failures()
    failures.ran = 5
    for k in range(5):  # small-loop(five cases)
        try:
            var h = _seq(k, String("cpu"))
            try:
                require(pb_used(h)[1] == 0, "device 'cpu' runs off the CPU")
                require(len(_predict(h, k)) >= _rows(k), "fewer predictions than rows")
                if k == 0:
                    _ = pb_score(h, _table(), 96, 6, _target())
            finally:
                pb_free(h)
        except error:
            failures.note(_seq_name(k) + " " + String(k), error)
    failures.raise_if_any(String("sequence estimators on device 'cpu'"))


def check_seq_default_device() raises:
    var probe = pb_new0(String("KMeans"))
    var vendor = pb_used(probe)[1]
    pb_free(probe)
    var failures = Failures()
    failures.ran = 5
    for k in range(5):  # small-loop(five cases)
        try:
            var h = _seq(k, String(""))
            try:
                require(pb_used(h)[1] == vendor, "the default fit runs off the library's vendor")
                require(pb_param(h, String("device")).kind == SCHEMA_VALUE_NONE, "device does not read None")
                require(len(_predict(h, k)) >= _rows(k), "fewer predictions than rows")
            finally:
                pb_free(h)
        except error:
            failures.note(_seq_name(k) + " " + String(k), error)
    failures.raise_if_any(String("sequence estimators' default device"))


def check_mlp_multi_output() raises:
    var kw = Kw()
    kw.put_numbers(String("hidden_layer_sizes"), fl(8.0))
    kw.put_int(String("max_iter"), 6)
    kw.put_int(String("random_state"), 7)
    kw.put_text(String("device"), String("cpu"))
    var h = pb_new(String("MLPRegressor"), kw)
    try:
        var y = _target()
        var both = List[Float32](capacity=192)
        for i in range(96):  # small-loop(96 rows)
            both.append(y[i])
            both.append(-y[i])
        pb_fit_y2(h, _table(), 96, 6, both, 2)
        require(len(f64s(pb_call(h, String("predict"), _table(), 96, 6)[0])) == 192, "predict is not 96 x 2")
        # y as the 96 x 2 matrix it was fitted on (pb_call_y handed the 192 values as one 192-row column, so the
        # member saw a one-column y against its two outputs); the core's composed R^2 scores both targets
        var s = pb_score_y2(h, _table(), 96, 6, both, 2)
        require(isfinite(s), "score is not one finite value: " + String(s))
    finally:
        pb_free(h)


def check_seq_save_and_clone() raises:
    var probe = pb_new0(String("KMeans"))
    var gpu_column = pb_used(probe)[1] != 0
    pb_free(probe)
    var device = String("cpu") if gpu_column else String("")
    var failures = Failures()
    failures.ran = 5
    for k in range(5):  # small-loop(five cases)
        try:
            var h = _seq(k, device)
            var back = 0
            var twin = 0
            try:
                back = pb_state_load(pb_state_save(h))  # the old test's pickle: the state blob
                var d = pb_param(back, String("device"))
                if gpu_column:
                    require(d.text == "cpu", "the loaded fit lost device 'cpu'")
                else:
                    require(d.kind == SCHEMA_VALUE_NONE, "the loaded fit's device is not None")
                require(same_values(_predict(back, k), _predict(h, k)), "the loaded fit predicts other bytes")
                require(pb_used(back)[1] == pb_used(h)[1], "the loaded fit runs on another vendor")
                twin = pb_clone(h)
                var dt = pb_param(twin, String("device"))
                require((gpu_column and dt.text == "cpu") or (not gpu_column and dt.kind == SCHEMA_VALUE_NONE),
                        "the clone lost the device")
            finally:
                pb_free(h)
                if back != 0:
                    pb_free(back)
                if twin != 0:
                    pb_free(twin)
        except error:
            failures.note(_seq_name(k) + " " + String(k), error)
    failures.raise_if_any(String("sequence estimators' save and clone"))


# ---- UMAP [924]

def check_umap_target_metric() raises:
    var x = List[Float32](capacity=20)
    var y = List[Float32](capacity=10)
    for i in range(10):  # small-loop(ten rows)
        x.append(Float32(i))
        x.append(Float32(i % 3))
        y.append(Float32(i % 3))
    var kw = Kw()
    kw.put_text(String("target_metric"), String("hamming"))
    kw.put_int(String("n_neighbors"), 2)
    var said = pb_made_fit_refusal(String("UMAP"), kw, x, 10, 2, y)
    require(said.byte_length() > 0, "target_metric='hamming' fitted")


def run_checks() raises:
    var failures = Failures()
    failures.ran = 6
    try:
        check_prep_twice()
    except error:
        failures.note(String("prep_twice"), error)
    try:
        check_seq_cpu_device()
    except error:
        failures.note(String("seq_cpu_device"), error)
    try:
        check_seq_default_device()
    except error:
        failures.note(String("seq_default_device"), error)
    try:
        check_mlp_multi_output()
    except error:
        failures.note(String("mlp_multi_output"), error)
    try:
        check_seq_save_and_clone()
    except error:
        failures.note(String("seq_save_and_clone"), error)
    try:
        check_umap_target_metric()
    except error:
        failures.note(String("umap_target_metric"), error)
    failures.raise_if_any(String("parity_b repeat"))


def test_prep_twice() raises:
    check_prep_twice()


def test_seq_cpu_device() raises:
    check_seq_cpu_device()


def test_seq_default_device() raises:
    check_seq_default_device()


def test_mlp_multi_output() raises:
    check_mlp_multi_output()


def test_seq_save_and_clone() raises:
    check_seq_save_and_clone()


def test_umap_target_metric() raises:
    check_umap_target_metric()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
