# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_devices2_suite.mojo and its wrapper
# parity_b_devices2_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words. device='cpu' on a GPU library is
# served by the CPU column's library beside it (the C entries' forward), as every language sees it.
"""DEVICE ROWS OF THE TREE ENSEMBLES AND THE TIME-SERIES ESTIMATORS AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09):
the old test_trees_boost_device_boundary.py (ids 838, 840, 842, 843, 846, 847, 849, 851, 852) and
test_tsa_arima_device_boundary.py / test_tsa_hw_device_boundary.py (881-885, 887-889, 891, 894, 895) rows with no
successor check, driven by name. "vendor_used" is the state's route (parity_b_common `pb_used`: vendor 0 is the CPU);
"the library's vendor" is a default construction's. Every device request is served (decided item 8): a check that
needs two devices runs on a GPU column and returns on a CPU column, where device='cpu' is the column itself.

Tree ensembles (240 x 6 fixture; classifiers on x0 + x1 > 1, regressors on x . (1 .. 6); n_estimators 6, random_state 5):
  check_ensemble_default_device   [842] Bagging / AdaBoost classifier and regressor: the library's vendor, device None,
                                  one answer per row
  check_ensemble_cpu_device       [840] device 'cpu': vendor cpu, one answer per row; every estimators_ member carries
                                  device 'cpu'
  check_member_follows_ensemble   [838] a member tree given with no device under device 'cpu': the given estimator
                                  stays device None, every fitted member reads 'cpu'
  check_gbdt_cpu_device           [843] GradientBoosting(RMSE) / Regressor / Classifier with device 'cpu': vendor cpu
  check_later_cpu_device          [847] DARTRegressor, DARTClassifier (8 trees, 7 leaves), RandomTreesEmbedding: device
                                  'cpu' runs on the CPU and reads back 'cpu'
  check_two_devices_same_bits     [852] GPU column: an identical ensemble fitted on the GPU and on device 'cpu' answers
                                  the same bits
  check_set_params_moves_fit      [849] [846] GPU column: set_params(device='cpu') moves the next fit to the CPU with the
                                  same bits (ensembles), to the CPU (gradient boosting)
  check_explainer_cpu_model       [851] TreeExplainer of a RandomForestRegressor(device='cpu') with 32 background rows:
                                  8 x 6 finite SHAP values
Time series (three AR(1) series of 96 around 5; Holt-Winters: four seasonal series of 48):
  check_arima_cpu                 [883] ARIMA(1, 0, 1, device 'cpu') forecasts 3 x 4 on the CPU
  check_autoarima_cpu             [884] AutoARIMA(device 'cpu'): search then fit, a 4-step forecast
  check_fitted_on_other_device    [881] [882] [885] GPU column: ARIMA, AutoARIMA and ExponentialSmoothing (add and
                                  mul) fitted on the GPU, saved and loaded on the CPU device, forecast the same bytes;
                                  the original's forecast is unchanged after the twin is freed (the old in-process
                                  `_check_both` twin is the core's load on the other device; AutoARIMA, which has
                                  no model file, by its state blob)
  check_hw_cpu_device             [888] device 'cpu': vendor cpu, forecast (5, 4), predict(0, 50) (50, 4)
  check_hw_default_device         [889] the default fit runs on the library's vendor
  check_hw_explicit_gpu           [891] GPU column: device 'gpu' runs on the library's vendor
  check_hw_interleave             [895] a GPU and a CPU model, forecasts interleaved three times: each its own bytes
  check_hw_construct_again        [887] a model made again with device None after a 'cpu' one runs on the library's
                                  vendor (a constructor run again is a new state at the core)
  check_hw_saved_model            [894] a 'cpu' fit saved and loaded forecasts the same bytes
Every device class (lane w73-parity-b-device, 2026-12-14: the SERVED half of parity_b_device's other-column row; that
check drives the route itself, which on a GPU column answers device='cpu' in the forward words the C entries catch):
  check_column_cpu_words          GPU column: the 23 classes the old device tests named, made with device='cpu':
                                  get_params answers 'cpu' and the state runs on the CPU
  check_scaler_cpu_bytes          GPU column: the four scalers with device='cpu', and moved there and back by
                                  set_params, transform the same bytes as device=None on the GPU (the CPU column's bits
                                  are the GPU column's)
  check_select_cpu_device         GPU column: RFE and IterativeImputer with device='cpu' read back 'cpu' and are made
                                  and fitted on the CPU; set_params(device='cpu') moves a device=None one there

Not written: [837] the member-device conflict refusal on a GPU column (the lane brief: never pin a GPU build refusing
device='cpu'); [839] `_check_both.on_device` (a Python helper; its core form is check_fitted_on_other_device); [850] the
adapter's `_new_learner` (a Python internal).

Moderate: 240-row ensembles and short series; serial.
"""
from std.math import isfinite
from checks.libm_ref import sin
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_labels, pb_fit_kw, pb_fit_ymat, pb_partial_fit_kw,
    pb_fit_transform, pb_call, pb_call_kw, pb_attr, pb_param, pb_set_params, pb_save, pb_load, pb_load_on, pb_used,
    pb_result, f64s, det, fl, same_values, has_words, shown, count_of, pb_state_save, pb_state_load_on,
)


def _library_vendor() raises -> Int:
    var h = pb_new0(String("KMeans"))
    var v = pb_used(h)[1]
    pb_free(h)
    return v


def _gpu_column() raises -> Bool:
    return _library_vendor() != 0


# ---- tree ensembles [838] [840] [842] [843] [846] [847] [849] [851] [852]

def _ex() -> List[Float32]:
    var x = List[Float32](capacity=240 * 6)
    for i in range(240 * 6):  # small-loop(fixture cells)
        x.append(Float32((det(i, 3) + 1.0) / 2.0))
    return x^


def _ey(classifier: Bool) -> List[Float32]:
    var x = _ex()
    var y = List[Float32](capacity=240)
    for i in range(240):  # small-loop(240 rows)
        if classifier:
            y.append(Float32(1.0) if x[i * 6] + x[i * 6 + 1] > 1.0 else Float32(0.0))
        else:
            var s = Float32(0.0)
            for j in range(6):
                s += x[i * 6 + j] * Float32(j + 1)
            y.append(s)
    return y^


def _ensemble_name(k: Int) -> String:
    var names: List[String] = ["BaggingClassifier", "AdaBoostClassifier", "BaggingRegressor", "AdaBoostRegressor"]
    return names[k]


def _ensemble(k: Int, kw: Kw) raises -> Int:
    var full = kw.copy()
    full.put_int(String("n_estimators"), 6)
    full.put_int(String("random_state"), 5)
    var h = pb_new(_ensemble_name(k), full)
    try:
        if k < 2:
            pb_fit_labels(h, _ex(), 240, 6, _ey(True), 1)
        else:
            pb_fit(h, _ex(), 240, 6, _ey(False))
    except error:
        pb_free(h)
        raise error^
    return h


def _answer(h: Int, k: Int) raises -> List[Float64]:
    return f64s(pb_call(h, String("predict_proba") if k < 2 else String("predict"), _ex(), 240, 6)[0])


def _cpu_kw() -> Kw:
    var kw = Kw()
    kw.put_text(String("device"), String("cpu"))
    return kw^


def check_ensemble_default_device() raises:
    var vendor = _library_vendor()
    for k in range(4):  # small-loop(four classes)
        var h = _ensemble(k, Kw())
        try:
            require(pb_used(h)[1] == vendor, _ensemble_name(k) + " runs off the library's vendor")
            require(pb_param(h, String("device")).kind == SCHEMA_VALUE_NONE, _ensemble_name(k) + " device is not None")
            require(len(_answer(h, k)) >= 240, _ensemble_name(k) + " answers fewer than 240 rows")
        finally:
            pb_free(h)


def _member_devices(h: Int) raises -> List[String]:
    """The device parameter of every fitted member (estimators_, a RESULT of new states this caller frees)."""
    var fields = pb_result(h, String("estimators_"))
    var handles = f64s(fields[0])
    var devices = List[String]()
    for i in range(len(handles)):  # small-loop(a few members)
        var m = Int(handles[i])
        try:
            var d = pb_param(m, String("device"))
            devices.append(d.text.copy() if d.kind != SCHEMA_VALUE_NONE else String("None"))
        finally:
            pb_free(m)
    return devices^


def check_ensemble_cpu_device() raises:
    for k in range(4):  # small-loop(four classes)
        var h = _ensemble(k, _cpu_kw())
        try:
            require(pb_used(h)[1] == 0, _ensemble_name(k) + " device 'cpu' runs off the CPU")
            require(len(_answer(h, k)) >= 240, _ensemble_name(k) + " answers fewer than 240 rows")
            var devices = _member_devices(h)
            require(len(devices) > 0, _ensemble_name(k) + " has no members")
            for i in range(len(devices)):  # small-loop(a few members)
                require(devices[i] == "cpu", _ensemble_name(k) + " member " + String(i) + " device " + devices[i])
        finally:
            pb_free(h)


def check_member_follows_ensemble() raises:
    for k in range(4):  # small-loop(four classes)
        var mkw = Kw()
        mkw.put_int(String("max_depth"), 3)
        var base = pb_new(String("DecisionTreeClassifier") if k < 2 else String("DecisionTreeRegressor"), mkw)
        var h = 0
        try:
            var kw = _cpu_kw()
            kw.put_estimator(String("estimator"), base)
            h = _ensemble(k, kw)
            require(pb_param(base, String("device")).kind == SCHEMA_VALUE_NONE, "the given estimator was changed")
            var devices = _member_devices(h)
            for i in range(len(devices)):  # small-loop(a few members)
                require(devices[i] == "cpu", _ensemble_name(k) + " member " + String(i) + " device " + devices[i])
        finally:
            if h != 0:
                pb_free(h)
            pb_free(base)


def _gbdt_name(k: Int) -> String:
    var names: List[String] = ["GradientBoosting", "GradientBoostingRegressor", "GradientBoostingClassifier"]
    return names[k]


def _gbdt(k: Int, kw: Kw) raises -> Int:
    var full = kw.copy()
    if k == 0:
        full.put_text(String("loss"), String("RMSE"))
    full.put_int(String("n_estimators"), 8)
    full.put_int(String("max_depth"), 3)
    full.put_float(String("learning_rate"), 0.1)
    var h = pb_new(_gbdt_name(k), full)
    try:
        if k == 2:
            pb_fit_labels(h, _ex(), 240, 6, _ey(True), 1)
        else:
            pb_fit(h, _ex(), 240, 6, _ey(False))
    except error:
        pb_free(h)
        raise error^
    return h


def check_gbdt_cpu_device() raises:
    for k in range(3):  # small-loop(three classes)
        var h = _gbdt(k, _cpu_kw())
        try:
            require(pb_used(h)[1] == 0, _gbdt_name(k) + " device 'cpu' runs off the CPU")
            require(pb_param(h, String("device")).text == "cpu", _gbdt_name(k) + " device is not read back")
        finally:
            pb_free(h)


def check_later_cpu_device() raises:
    var names: List[String] = ["DARTRegressor", "DARTClassifier", "RandomTreesEmbedding"]
    for k in range(3):  # small-loop(three classes)
        var kw = _cpu_kw()
        kw.put_int(String("random_state"), 5)
        if k == 2:
            kw.put_int(String("n_estimators"), 6)
            kw.put_int(String("max_depth"), 3)
        else:
            kw.put_int(String("n_estimators"), 8)
            kw.put_int(String("num_leaves"), 7)
        var h = pb_new(names[k], kw)
        try:
            if k == 0:
                pb_fit(h, _ex(), 240, 6, _ey(False))
                require(len(f64s(pb_call(h, String("predict"), _ex(), 240, 6)[0])) == 240, "predict rows")
            elif k == 1:
                pb_fit_labels(h, _ex(), 240, 6, _ey(True), 1)
                require(len(f64s(pb_call(h, String("predict"), _ex(), 240, 6)[0])) == 240, "predict rows")
            else:
                pb_fit(h, _ex(), 240, 6, List[Float32]())
                var t = pb_call(h, String("transform"), _ex(), 240, 6)
                require(t[0].rows == 240, "transform rows")
            require(pb_used(h)[1] == 0, names[k] + " device 'cpu' runs off the CPU")
            require(pb_param(h, String("device")).text == "cpu", names[k] + " device is not read back")
        finally:
            pb_free(h)


def check_two_devices_same_bits() raises:
    if not _gpu_column():
        return  # a CPU column: one device
    for k in range(4):  # small-loop(four classes)
        var ikw = Kw()
        ikw.put_text(String("numeric_mode"), String("identical"))
        var ckw = ikw.copy()
        ckw.put_text(String("device"), String("cpu"))
        var gpu = _ensemble(k, ikw)
        var cpu = _ensemble(k, ckw)
        try:
            require(pb_used(gpu)[1] != 0 and pb_used(cpu)[1] == 0, "the two devices")
            require(same_values(_answer(gpu, k), _answer(cpu, k)), _ensemble_name(k) + ": gpu and cpu differ")
        finally:
            pb_free(gpu)
            pb_free(cpu)


def check_set_params_moves_fit() raises:
    if not _gpu_column():
        return  # a CPU column: one device
    for k in range(4):  # small-loop(four classes)
        var ikw = Kw()
        ikw.put_text(String("numeric_mode"), String("identical"))
        var h = _ensemble(k, ikw)
        try:
            var on_gpu = _answer(h, k)
            pb_set_params(h, _cpu_kw())
            if k < 2:
                pb_fit_labels(h, _ex(), 240, 6, _ey(True), 1)
            else:
                pb_fit(h, _ex(), 240, 6, _ey(False))
            require(pb_used(h)[1] == 0, _ensemble_name(k) + " did not move to the CPU")
            require(same_values(_answer(h, k), on_gpu), _ensemble_name(k) + ": the CPU refit differs")
        finally:
            pb_free(h)
    for k in range(3):  # small-loop(three gradient boosting classes)
        var h = _gbdt(k, Kw())
        try:
            require(pb_used(h)[1] != 0, _gbdt_name(k) + " default is not on the GPU")
            pb_set_params(h, _cpu_kw())
            if k == 2:
                pb_fit_labels(h, _ex(), 240, 6, _ey(True), 1)
            else:
                pb_fit(h, _ex(), 240, 6, _ey(False))
            require(pb_used(h)[1] == 0, _gbdt_name(k) + " did not move to the CPU")
        finally:
            pb_free(h)


def check_explainer_cpu_model() raises:
    var kw = _cpu_kw()
    kw.put_int(String("n_estimators"), 4)
    kw.put_int(String("max_depth"), 3)
    kw.put_int(String("random_state"), 0)
    var model = pb_new(String("RandomForestRegressor"), kw)
    var e = 0
    try:
        var x = _ex()
        pb_fit(model, x, 240, 6, _ey(False))
        var bg = List[Float64](capacity=32 * 6)
        for i in range(32 * 6):  # small-loop(32 background rows)
            bg.append(Float64(x[i]))
        var ekw = Kw()
        ekw.put_estimator(String("model"), model)
        ekw.put_array(String("data"), bg^, 6)
        e = pb_new(String("TreeExplainer"), ekw)
        var q = List[Float32](capacity=48)
        for i in range(48):  # small-loop(eight rows)
            q.append(x[i])
        var v = f64s(pb_call(e, String("shap_values"), q, 8, 6)[0])
        require(len(v) == 48, "shap_values is not 8 x 6")
        for i in range(48):  # small-loop(48 values)
            require(isfinite(v[i]), "a non-finite SHAP value")
        _ = pb_call(e, String("close"), List[Float32](), 0, 0)
    finally:
        if e != 0:
            pb_free(e)
        pb_free(model)


# ---- time series [881]-[885] [887]-[889] [891] [894] [895]

def _ar_series() -> List[Float32]:
    var y = List[Float32](length=3 * 96, fill=Float32(0.0))
    for b in range(3):  # small-loop(three series)
        for t in range(1, 96):  # small-loop(96 steps)
            y[b * 96 + t] = Float32(0.6) * y[b * 96 + t - 1] + Float32(det(b * 96 + t, 3))
    for i in range(3 * 96):  # small-loop(288 values)
        y[i] += 5.0
    return y^


def _as_array(y: List[Float32]) -> List[Float64]:
    var a = List[Float64](capacity=len(y))
    for i in range(len(y)):  # small-loop(series values)
        a.append(Float64(y[i]))
    return a^


def _arima(device: String) raises -> Int:
    var kw = Kw()
    kw.put_numbers(String("order"), fl(1.0, 0.0, 1.0))
    if device.byte_length() > 0:
        kw.put_text(String("device"), device)
    var h = pb_new(String("ARIMA"), kw)
    try:
        pb_fit_ymat(h, _ar_series(), 3, 96, Kw())
    except error:
        pb_free(h)
        raise error^
    return h


def _forecast(h: Int, key: String, steps: Int) raises -> List[Float64]:
    var kw = Kw()
    kw.put_int(key, steps)
    return f64s(pb_call_kw(h, String("forecast"), List[Float32](), 0, 0, kw)[0])


def check_arima_cpu() raises:
    var h = _arima(String("cpu"))
    try:
        require(len(_forecast(h, String("steps"), 4)) == 12, "forecast(4) is not 3 x 4")
        require(pb_used(h)[1] == 0, "ARIMA device 'cpu' runs off the CPU")
    finally:
        pb_free(h)


def _autoarima(device: String) raises -> Int:
    var kw = Kw()
    kw.put_array(String("endog"), _as_array(_ar_series()), 96)
    if device.byte_length() > 0:
        kw.put_text(String("device"), device)
    var h = pb_new(String("AutoARIMA"), kw)
    try:
        var s = Kw()
        s.put_numbers(String("d"), fl(0.0, 1.0))
        s.put_numbers(String("D"), fl(0.0))
        s.put_numbers(String("p"), fl(1.0))
        s.put_numbers(String("q"), fl(0.0, 1.0))
        s.put_numbers(String("P"), fl(0.0))
        s.put_numbers(String("Q"), fl(0.0))
        pb_partial_fit_kw(h, s)
        pb_fit_kw(h, List[Float32](), 0, 0, List[Float32](), Kw())
    except error:
        pb_free(h)
        raise error^
    return h


def check_autoarima_cpu() raises:
    var h = _autoarima(String("cpu"))
    try:
        var f = _forecast(h, String("nsteps"), 4)
        require(len(f) > 0 and len(f) % 4 == 0, "forecast(4) holds " + String(len(f)) + " values")
    finally:
        pb_free(h)


def _hw_series(ts_num: Int) -> List[Float32]:
    var y = List[Float32](capacity=ts_num * 48)
    for i in range(ts_num * 48):  # small-loop(series values)
        y.append(Float32(sin(Float64(i) * 0.5) + 3.0 + 0.05 * (det(i, 5) + 1.0) / 2.0))
    return y^


def _hw(device: String, seasonal: String) raises -> Int:
    var kw = Kw()
    kw.put_array(String("endog"), _as_array(_hw_series(4)), 48)
    kw.put_text(String("seasonal"), seasonal)
    kw.put_int(String("seasonal_periods"), 4)
    kw.put_int(String("ts_num"), 4)
    if device.byte_length() > 0:
        kw.put_text(String("device"), device)
    var h = pb_new(String("ExponentialSmoothing"), kw)
    try:
        pb_fit_kw(h, List[Float32](), 0, 0, List[Float32](), Kw())
    except error:
        pb_free(h)
        raise error^
    return h


def _other_device_twin(h: Int, key: String, steps: Int, blob: Bool = False) raises:
    """The fitted state loaded on the CPU device answers the original's forecast bytes; the original is unchanged
    after the twin is freed. `blob`: carried by the state blob (a class with no model file: AutoARIMA, whose save is
    refused by design, core/member_meta_archive.mojo `archive_save_settings_refused`), else by the model file."""
    var before = _forecast(h, key, steps)
    var twin = pb_state_load_on(pb_state_save(h), True) if blob else pb_load_on(pb_save(h), True)
    try:
        require(pb_used(twin)[1] == 0, "the twin is not on the CPU")
        require(same_values(_forecast(twin, key, steps), before), "the twin forecasts other bytes")
        require(same_values(_forecast(h, key, steps), before), "the original changed while the twin lived")
    finally:
        pb_free(twin)
    require(same_values(_forecast(h, key, steps), before), "the original changed after the twin was freed")


def check_fitted_on_other_device() raises:
    if not _gpu_column():
        return  # a CPU column: one device
    var failures = Failures()
    failures.ran = 4
    try:
        var a = _arima(String(""))
        try:
            _other_device_twin(a, String("steps"), 5)
        finally:
            pb_free(a)
    except error:
        failures.note(String("ARIMA"), error)
    try:
        var a = _autoarima(String(""))
        try:
            _other_device_twin(a, String("nsteps"), 4, blob=True)  # AutoARIMA has no model file: its state blob
        finally:
            pb_free(a)
    except error:
        failures.note(String("AutoARIMA"), error)
    var seasonal: List[String] = ["add", "mul"]
    for s in range(2):  # small-loop(two seasonal forms)
        try:
            var h = _hw(String(""), seasonal[s])
            try:
                _other_device_twin(h, String("h"), 6)
            finally:
                pb_free(h)
        except error:
            failures.note(String("ExponentialSmoothing ") + seasonal[s], error)
    failures.raise_if_any(String("fitted state on the other device"))


def check_hw_cpu_device() raises:
    var h = _hw(String("cpu"), String("add"))
    try:
        require(pb_used(h)[1] == 0, "device 'cpu' runs off the CPU")
        require(len(_forecast(h, String("h"), 5)) == 20, "forecast(5) is not 5 x 4")
        var kw = Kw()
        kw.put_int(String("start"), 0)
        kw.put_int(String("end"), 50)
        require(len(f64s(pb_call_kw(h, String("predict"), List[Float32](), 0, 0, kw)[0])) == 200,
                "predict(0, 50) is not 50 x 4")
    finally:
        pb_free(h)


def check_hw_default_device() raises:
    var vendor = _library_vendor()
    var h = _hw(String(""), String("add"))
    try:
        require(pb_used(h)[1] == vendor, "the default fit runs off the library's vendor")
    finally:
        pb_free(h)


def check_hw_explicit_gpu() raises:
    if not _gpu_column():
        return  # device='gpu' needs a GPU column (decided item 8: a request this column cannot serve is not pinned)
    var vendor = _library_vendor()
    var h = _hw(String("gpu"), String("add"))
    try:
        require(pb_used(h)[1] == vendor, "device 'gpu' runs off the library's vendor")
    finally:
        pb_free(h)


def check_hw_interleave() raises:
    var gpu = _hw(String(""), String("add"))
    var cpu = _hw(String("cpu"), String("add"))
    try:
        var g = _forecast(gpu, String("h"), 3)
        var c = _forecast(cpu, String("h"), 3)
        for _ in range(3):  # small-loop(three rounds)
            require(same_values(_forecast(cpu, String("h"), 3), c), "the CPU model's forecast moved")
            require(same_values(_forecast(gpu, String("h"), 3), g), "the default model's forecast moved")
        require(pb_used(cpu)[1] == 0, "the 'cpu' model runs off the CPU")
    finally:
        pb_free(gpu)
        pb_free(cpu)


def check_hw_construct_again() raises:
    var vendor = _library_vendor()
    var first = _hw(String("cpu"), String("add"))
    try:
        require(pb_used(first)[1] == 0, "the 'cpu' model runs off the CPU")
    finally:
        pb_free(first)
    var again = _hw(String(""), String("add"))
    try:
        require(pb_param(again, String("device")).kind == SCHEMA_VALUE_NONE, "device is not None")
        require(pb_used(again)[1] == vendor, "made again with None: off the library's vendor")
    finally:
        pb_free(again)


def check_hw_saved_model() raises:
    var h = _hw(String("cpu"), String("add"))
    var loaded = 0
    try:
        loaded = pb_load(pb_save(h))
        require(same_values(_forecast(loaded, String("h"), 3), _forecast(h, String("h"), 3)),
                "the loaded model forecasts other bytes")
    finally:
        pb_free(h)
        if loaded != 0:
            pb_free(loaded)


# ---- device='cpu' of every device class on a GPU column (the served half of parity_b_device's other-column row)

def _device_classes() -> List[String]:
    """The classes the old device tests named (checks/native_tests/parity_b_device_suite.mojo `_required`)."""
    return [String("StandardScaler"), String("MinMaxScaler"), String("MaxAbsScaler"), String("RobustScaler"),
            String("KMeans"), String("GaussianMixture"), String("BayesianGaussianMixture"), String("DBSCAN"),
            String("HDBSCAN"), String("KernelDensity"), String("PLSRegression"), String("PLSCanonical"),
            String("CCA"), String("MLPClassifier"), String("MLPRegressor"), String("ExponentialSmoothing"),
            String("ARIMA"), String("AutoARIMA"), String("GradientBoostingRegressor"),
            String("RandomForestClassifier"), String("Sequential"), String("CNNClassifier"),
            String("LSTMRegressor")]


def _device_base(name: String) -> Kw:
    """The values a class cannot be made without (parity_b_device_suite.mojo `_base`, the same values)."""
    var kw = Kw()
    if name == "ExponentialSmoothing":
        var series = List[Float64](capacity=24)
        for i in range(24):  # small-loop(a short seasonal series)
            series.append(10.0 + Float64(i % 4) + 0.1 * Float64(i))
        kw.put_array(String("endog"), series^, 0)
    elif name == "AutoARIMA":
        var batch = List[Float64](capacity=24)
        for i in range(24):  # small-loop(one series of 24 observations)
            batch.append(5.0 + 0.5 * Float64(i % 5) + 0.05 * Float64(i))
        kw.put_array(String("endog"), batch^, 24)  # (batch_size 1, n_obs 24)
    elif name == "CNNClassifier":
        kw.put_numbers(String("input_shape"), [1.0, 4.0, 4.0])
    return kw^


def check_column_cpu_words() raises:
    """GPU column: every class the old device tests named, made with device='cpu', is served (the C entries forward
    it to the CPU column's library beside this one): made, get_params answers 'cpu', and it runs on the CPU."""
    if not _gpu_column():
        return  # a CPU column: device='cpu' is the column itself (parity_b_device's own-word row)
    var names = _device_classes()
    var failures = Failures()
    for n in range(len(names)):  # small-loop(23 classes)
        failures.ran += 1
        try:
            var kw = _device_base(names[n])
            kw.put_text(String("device"), String("cpu"))
            var h = pb_new(names[n], kw)
            try:
                var got = pb_param(h, String("device"))
                require(got.kind == SCHEMA_VALUE_TEXT and got.text == "cpu",
                        "get_params device after device='cpu' is '" + got.text + "'")
                require(pb_used(h)[1] == 0, "device='cpu' runs off the CPU")
            finally:
                pb_free(h)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("device='cpu' on a GPU column"))


def _scaler_rows() -> List[Float32]:
    var x: List[Float32] = [1.0, -2.0, 0.5, 3.0, 2.5, 0.0, -1.0, 4.0, 0.25, 2.0, -0.5, 1.5]
    return x^


def _scaler_bytes(h: Int) raises -> List[Float64]:
    var x = _scaler_rows()
    pb_fit(h, x, 6, 2, List[Float32]())
    return f64s(pb_call(h, String("transform"), x, 6, 2)[0])


def check_scaler_cpu_bytes() raises:
    """GPU column: StandardScaler, MinMaxScaler, MaxAbsScaler and RobustScaler fitted with device='cpu' (the CPU
    column's library), and moved there and back by set_params, transform the same bytes as device=None on the GPU:
    the CPU column's bits are the GPU column's (the `identical` contract)."""
    if not _gpu_column():
        return  # a CPU column: one device (parity_b_device `check_scaler_device_bytes` holds its own word)
    var names: List[String] = [String("StandardScaler"), String("MinMaxScaler"), String("MaxAbsScaler"),
                               String("RobustScaler")]
    var failures = Failures()
    for n in range(len(names)):  # small-loop(four scalers)
        failures.ran += 1
        try:
            var plain = pb_new0(names[n])
            var base = List[Float64]()
            try:
                require(pb_used(plain)[1] != 0, "device=None runs off the GPU")
                base = _scaler_bytes(plain)
            finally:
                pb_free(plain)
            var cpu = pb_new(names[n], _cpu_kw())
            try:
                require(pb_used(cpu)[1] == 0, "device='cpu' runs off the CPU")
                require(same_values(_scaler_bytes(cpu), base), "device='cpu' transforms other bytes than the GPU")
            finally:
                pb_free(cpu)
            var moved = pb_new0(names[n])
            try:
                pb_set_params(moved, _cpu_kw())
                require(pb_used(moved)[1] == 0, "set_params(device='cpu') did not move it to the CPU")
                require(same_values(_scaler_bytes(moved), base), "after set_params(device='cpu') other bytes")
                var home = Kw()
                home.put_none(String("device"))
                pb_set_params(moved, home)
                require(pb_used(moved)[1] != 0, "set_params(device=None) did not bring it back to the GPU")
                require(same_values(_scaler_bytes(moved), base), "after set_params(device=None) other bytes")
            finally:
                pb_free(moved)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("scaler bytes on the two columns"))


def _select_name(k: Int) -> String:
    var names: List[String] = ["RFE", "IterativeImputer"]
    return names[k]


def _select_kw(k: Int, base: Int) raises -> Kw:
    """RFE over the given tree, three of the six features kept; IterativeImputer with its default estimator."""
    var kw = Kw()
    if k == 0:
        kw.put_estimator(String("estimator"), base)
        kw.put_int(String("n_features_to_select"), 3)
    return kw^


def _select_fit(h: Int, k: Int) raises:
    if k == 0:
        pb_fit_labels(h, _ex(), 240, 6, _ey(True), 1)
    else:
        pb_fit(h, _ex(), 240, 6, List[Float32]())


def check_select_cpu_device() raises:
    """GPU column (lane w73a-devices, the sibling of the Bagging / AdaBoost fix): RFE and IterativeImputer made with
    device='cpu' (model_selection/meta_admit_select.mojo now asks the estimator's own device of this column, as the
    vote and boost kinds do, so the C entries forward it) read back 'cpu' and run on the CPU, before and after a fit;
    one made with device None runs on the GPU and set_params(device='cpu') moves it to the CPU. Before the fix both
    were made and fitted on the GPU with device='cpu' read back."""
    if not _gpu_column():
        return  # a CPU column: device='cpu' is the column itself
    var failures = Failures()
    for k in range(2):  # small-loop(two classes)
        failures.ran += 1
        var mkw = Kw()
        mkw.put_int(String("max_depth"), 3)
        var base = pb_new(String("DecisionTreeClassifier"), mkw)
        try:
            var kw = _select_kw(k, base)
            kw.put_text(String("device"), String("cpu"))
            var h = pb_new(_select_name(k), kw)
            try:
                var got = pb_param(h, String("device"))
                require(got.kind == SCHEMA_VALUE_TEXT and got.text == "cpu",
                        "get_params device after device='cpu' is '" + got.text + "'")
                require(pb_used(h)[1] == 0, "device='cpu' is made off the CPU")
                _select_fit(h, k)
                require(pb_used(h)[1] == 0, "device='cpu' fits off the CPU")
            finally:
                pb_free(h)
            var moved = pb_new(_select_name(k), _select_kw(k, base))
            try:
                require(pb_used(moved)[1] != 0, "device=None runs off the GPU")
                pb_set_params(moved, _cpu_kw())
                require(pb_used(moved)[1] == 0, "set_params(device='cpu') did not move it to the CPU")
                _select_fit(moved, k)
            finally:
                pb_free(moved)
        except error:
            failures.note(_select_name(k), error)
        pb_free(base)
    failures.raise_if_any(String("RFE / IterativeImputer device='cpu' on a GPU column"))


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        "ensemble_default_device", "ensemble_cpu_device", "member_follows_ensemble", "gbdt_cpu_device",
        "later_cpu_device", "two_devices_same_bits", "set_params_moves_fit", "explainer_cpu_model", "arima_cpu",
        "autoarima_cpu", "fitted_on_other_device", "hw_cpu_device", "hw_default_device", "hw_explicit_gpu",
        "hw_interleave", "hw_construct_again", "hw_saved_model", "column_cpu_words", "scaler_cpu_bytes",
        "select_cpu_device",
    ]
    failures.ran = len(names)
    for k in range(len(names)):  # small-loop(20 checks)
        try:
            if k == 0:
                check_ensemble_default_device()
            elif k == 1:
                check_ensemble_cpu_device()
            elif k == 2:
                check_member_follows_ensemble()
            elif k == 3:
                check_gbdt_cpu_device()
            elif k == 4:
                check_later_cpu_device()
            elif k == 5:
                check_two_devices_same_bits()
            elif k == 6:
                check_set_params_moves_fit()
            elif k == 7:
                check_explainer_cpu_model()
            elif k == 8:
                check_arima_cpu()
            elif k == 9:
                check_autoarima_cpu()
            elif k == 10:
                check_fitted_on_other_device()
            elif k == 11:
                check_hw_cpu_device()
            elif k == 12:
                check_hw_default_device()
            elif k == 13:
                check_hw_explicit_gpu()
            elif k == 14:
                check_hw_interleave()
            elif k == 15:
                check_hw_construct_again()
            elif k == 16:
                check_hw_saved_model()
            elif k == 17:
                check_column_cpu_words()
            elif k == 18:
                check_scaler_cpu_bytes()
            else:
                check_select_cpu_device()
        except error:
            failures.note(names[k], error)
    failures.raise_if_any(String("parity_b devices2"))


def test_ensemble_default_device() raises:
    check_ensemble_default_device()


def test_ensemble_cpu_device() raises:
    check_ensemble_cpu_device()


def test_member_follows_ensemble() raises:
    check_member_follows_ensemble()


def test_gbdt_cpu_device() raises:
    check_gbdt_cpu_device()


def test_later_cpu_device() raises:
    check_later_cpu_device()


def test_two_devices_same_bits() raises:
    check_two_devices_same_bits()


def test_set_params_moves_fit() raises:
    check_set_params_moves_fit()


def test_explainer_cpu_model() raises:
    check_explainer_cpu_model()


def test_arima_cpu() raises:
    check_arima_cpu()


def test_autoarima_cpu() raises:
    check_autoarima_cpu()


def test_fitted_on_other_device() raises:
    check_fitted_on_other_device()


def test_hw_cpu_device() raises:
    check_hw_cpu_device()


def test_hw_default_device() raises:
    check_hw_default_device()


def test_hw_explicit_gpu() raises:
    check_hw_explicit_gpu()


def test_hw_interleave() raises:
    check_hw_interleave()


def test_hw_construct_again() raises:
    check_hw_construct_again()


def test_hw_saved_model() raises:
    check_hw_saved_model()


def test_column_cpu_words() raises:
    check_column_cpu_words()


def test_scaler_cpu_bytes() raises:
    check_scaler_cpu_bytes()


def test_select_cpu_device() raises:
    check_select_cpu_device()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
