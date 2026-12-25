# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The device parameter at the public boundary (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). From the old package's device-boundary tests
(test_trees_device_boundary, test_byte_lm_device_boundary, test_session_device_boundary,
test_logistic_device_boundary, test_linear_device_boundary, test_gp_device_boundary, test_decomp_device_boundary,
test_kernel_methods_device_boundary, test_msel_device_boundary, test_embedding_device_boundary, test_device_parameter,
test_als_device_boundary, test_stats `test_device_word`, test_geostat_boundary `test_device_word_refused`): the rows
the parity audit marked MISSING whose behaviour the core has. The rows that pin the GPU column refusing
device='cpu' are PRODUCT GAPS (decided item 8: CPU and GPU requests are both served) and are not pinned here: the
CPU half of each runs on the host column only (the linked library's column, parity_a_public.mojo `linked_cpu`).

The rule and its words: core/device_route.mojo (the device words) and core/member_route_rule.mojo
`member_route_device_refusal` (this library's column); the constructor's value check is the schema's
(`SCHEMA_TEXT_<CLASS>_DEVICE_KIND0/1/2/ENUM`: "ValueError: device must be 'gpu', 'cpu' or None, got {repr}").

    0  an unknown device value is refused at construction in the core's words, for every class tested by the old
       tests (LogisticRegression, LinearRegression, Ridge, RandomForestClassifier, Session,
       LanguageModelTrainer, GridSearchCV, GaussianProcessRegressor, PCA; Embedding's constructor needs
       its sizes first, owed) and the values
       'tpu', 'GPU', ' cpu', '', 'None', 'CPU', 'cuda' (repr quoted), 0 and True / False (their repr)
    1  device defaults to None (get_params) on the same classes, and stays None after a fit
    2  an explicit device='gpu': refused on the CPU column with DEVICE_GPU_ABSENT_TEXT (its class word and stable
       clauses checked in every class's refusal as the library answers it); on a GPU column it fits and
       vendor_used names the column's vendor
    3  device=<this column's device> fits and answers: LogisticRegression binary and three-class (proba rows sum to
       1, score a float in [0, 1]), LinearRegression and Ridge (predict shape, score), RandomForestClassifier,
       GaussianProcessRegressor; vendor_used is the column's vendor ('cpu' on the CPU column)
    4  the default device is this installation's: vendor_used equals the column's vendor word, before and after fit
       (the route answers before fit), numeric_mode_used is the library's mode
    5  device='cpu' with numeric_mode='fast' on the CPU column runs (an identical library answers fast with its
       identical kernels: core/member_route_rule.mojo `member_route_mode_refusal`); the old refusal "runs in
       identical mode only" is core/device_route.mojo `device_cpu_fast`, reached only beside a device set
    6  an unknown numeric_mode is refused at fit, its stage ("numeric_mode must be fast, identical or None");
       set_params(numeric_mode='identical') after a fit (on an identical library) answers 'identical' and the same
       vendor, and predict still runs
    7  a saved model does not depend on the device: RandomForestClassifier (random_state 0) saved from device=None
       and from device=<column> gives the same bytes; the loaded model's device is None and it predicts the same
       labels; LinearRegression, LogisticRegression and GaussianProcessRegressor load with device None and answer
       the same values
    8  function device words: ttest_ind(device='tpu') and vario_estimate(device='tpu') refused in the device words
    9  AlternatingLeastSquares made with this column's device: made, its device kept
    10 a Session on this column's device computes (tensor, matmul); a closed one refuses tensor() ("this session is
       closed")
    11 MinCovDet / EllipticEnvelope on one feature: precision_ (1, 1), one finite mahalanobis / decision value per
       row, labels +-1 with the far row an outlier
    12 PCA: device='cpu' with fast on the CPU column runs; the default device is the column's; save/load keeps device
       None and the transform bits
"""
from std.collections import Optional
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    has, expect_words, expect_none, new_refusal, one_key, one_value, call_refusal, is_none, is_text,
    blobs_x, blobs_codes, blobs_codes3, line_x, line_y, same_bytes, same_f32, same_i32, linked_cpu, linked_vendor,
    linked_identical, linked_mode_name, linked_device_word, byte_lm_schedule_json, grid_reals,
)
from mojo_api.member import (
    Member, Value, TreeValue, named_text, named_int, named_bool, named_none, named_array, f32_matrix,
)
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import (
    LogisticRegression, LinearRegression, Ridge, RandomForestClassifier, GaussianProcessRegressor, Session,
    MinCovDet, EllipticEnvelope, PCA, KernelRidge,
)
from mojo_api.values import SchemaValue, member_used_vendor_name

comptime PARITY_DEVICE_CASES = 13
#: LanguageModelTrainer's default model's flat parameter count (parity_a_lm_check_suite.mojo N_DEFAULT)
comptime _BYTE_LM_PARAMETERS = 34944

#: The stable words of core/device_route.mojo DEVICE_GPU_ABSENT_TEXT (the CPU column's refusal of device='gpu'):
#: its class word and the clauses that say what is wrong and what to use, checked in every class's refusal as the
#: library answers it at run time. This program links the library and compiles no core module; a copied literal of
#: the whole text would go stale silently (cxa-parity).
comptime _GPU_ABSENT_CLASS = "ValueError: device='gpu' "


def _gpu_absent_words() -> List[String]:
    var words: List[String] = ["needs a GPU build", "CPU only", "Use device='cpu'", "device=None"]
    return words^


def _classes() -> List[String]:
    var names: List[String] = [
        "LogisticRegression", "LinearRegression", "Ridge", "RandomForestClassifier", "Session",
        "LanguageModelTrainer", "GridSearchCV", "GaussianProcessRegressor", "PCA",
    ]
    return names^


def _byte_lm_schedule() -> SchemaValue:
    """A valid data_schedule: its C form, the JSON object text (parity_a_public.mojo `byte_lm_schedule_json`)."""
    return named_text(byte_lm_schedule_json())


def _required(cls: String, mut keys: List[String], mut values: List[SchemaValue], held: Member):
    """The keywords `cls` requires before any other: LanguageModelTrainer's constructor requires `parameters`
    and `data_schedule` (Python binds them before its body reads device, and the old test passed them);
    GridSearchCV requires `estimator` and `param_grid` (scikit-learn's two positional arguments: the schema's
    required, ensemble_search.json; `held` is the estimator, kept alive by the caller past the construction); every
    other class none. (Was nothing for every class: that trainer was refused for its missing `parameters` before its
    device was read, box run 0083; GridSearchCV for its missing `estimator`, box run 0098, parity_a device rows 0-2.)"""
    if cls == "LanguageModelTrainer":
        keys.append(String("parameters"))
        values.append(named_array(List[Float64](length=_BYTE_LM_PARAMETERS, fill=0.0), 0))
        keys.append(String("data_schedule"))
        values.append(_byte_lm_schedule())
    elif cls == "GridSearchCV":
        keys.append(String("estimator"))
        values.append(held.estimator_value())
        keys.append(String("param_grid"))
        var cs: List[Float64] = [0.5, 1.0]
        values.append(grid_reals(String("C"), cs))


def _made_refusal(cls: String, key: String, var value: SchemaValue) -> String:
    """The construction refusal of `cls` with its required keywords and `key` = `value` ("" when made)."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    try:
        var held = Member(String("LogisticRegression"), List[String](), List[SchemaValue]())
        _required(cls, keys, values, held)
        keys.append(key.copy())
        values.append(value^)
        var refusal = new_refusal(cls, keys, values)
        _ = held.handle  # named by the construction above (AGENTS.md part 6)
        return refusal^
    except problem:
        return String("the held LogisticRegression was not made: ") + String(problem)


def _bad_texts() -> List[String]:
    var words: List[String] = ["tpu", "GPU", " cpu", "", "None", "CPU", "cuda"]
    return words^


def _column_vendor() raises -> String:
    return member_used_vendor_name(linked_vendor())


def _unknown_device_refused() raises:
    var classes = _classes()
    var words = _bad_texts()
    for c in range(len(classes)):  # small-loop(the classes the old tests named)
        for w in range(len(words)):  # small-loop(the bad words)
            var problem = _made_refusal(classes[c], String("device"), named_text(words[w]))
            expect_words(problem, "device must be 'gpu', 'cpu' or None, got '" + words[w] + "'",
                         classes[c] + "(device='" + words[w] + "')")
        expect_words(_made_refusal(classes[c], String("device"), named_int(0)),
                     "device must be 'gpu', 'cpu' or None, got 0", classes[c] + "(device=0)")
        expect_words(_made_refusal(classes[c], String("device"), named_bool(True)),
                     "device must be 'gpu', 'cpu' or None, got True", classes[c] + "(device=True)")
        expect_words(_made_refusal(classes[c], String("device"), named_bool(False)),
                     "device must be 'gpu', 'cpu' or None, got False", classes[c] + "(device=False)")


def _default_none() raises:
    var classes = _classes()
    for c in range(len(classes)):  # small-loop(the classes the old tests named)
        var keys = List[String]()
        var values = List[SchemaValue]()
        var held = Member(String("LogisticRegression"), List[String](), List[SchemaValue]())
        _required(classes[c], keys, values, held)
        var made = Member(classes[c], keys^, values^)
        _ = held.handle  # named by the construction above (AGENTS.md part 6)
        require(is_none(made.get_param("device")), classes[c] + ": device does not default to None")
    var model = LogisticRegression()
    model.fit(blobs_x(), blobs_codes(), 12, 2, 2)
    require(is_none(model.member.get_param("device")), "LogisticRegression: device is not None after fit")


def _explicit_gpu() raises:
    var name = String("gpu")
    if linked_cpu():
        var classes = _classes()
        var words = _gpu_absent_words()
        for c in range(len(classes)):  # small-loop(the classes)
            var problem = _made_refusal(classes[c], String("device"), named_text(name))
            var what = classes[c] + "(device='gpu') on the CPU column"
            require(problem.startswith(_GPU_ABSENT_CLASS), what + ": refused as \"" + problem + "\", not \""
                    + _GPU_ABSENT_CLASS + "...\"")
            for w in range(len(words)):  # small-loop(the refusal's stable clauses)
                expect_words(problem, words[w], what)
    else:
        var forest = RandomForestClassifier(10, random_state=0, device=Optional[String](name))
        forest.fit(blobs_x(), blobs_codes(), 12, 2, 2)
        require(forest.runtime_vendor() == _column_vendor() and forest.runtime_vendor() != "cpu",
                "RandomForestClassifier(device='gpu') on a GPU column ran on " + forest.runtime_vendor())
        require(is_text(forest.member.get_param("device"), name), "device='gpu' is not kept")


def _column_device_runs() raises:
    var device = Optional[String](linked_device_word())
    var vendor = _column_vendor()
    var x = blobs_x()
    var binary = LogisticRegression(device=device)
    binary.fit(x, blobs_codes(), 12, 2, 2)
    var proba = binary.predict_proba(x, 12, 2)
    require(len(proba) == 24, "LogisticRegression binary predict_proba is not (12, 2)")
    for i in range(12):  # small-loop(fixture rows)
        var total = proba[i * 2] + proba[i * 2 + 1]
        require(abs(total - 1.0) < 1e-6, "LogisticRegression binary proba row " + String(i) + " does not sum to 1")
    var s = binary.score(x, blobs_codes(), 12, 2, 2)
    require(s >= 0.0 and s <= 1.0, "LogisticRegression score is not in [0, 1]")
    require(binary.runtime_vendor() == vendor, "LogisticRegression ran on " + binary.runtime_vendor())
    var three = LogisticRegression(device=device)
    three.fit(x, blobs_codes3(), 12, 2, 3)
    require(len(three.predict_proba(x, 12, 2)) == 36, "LogisticRegression three-class proba is not (12, 3)")
    require(len(three.classes_()) == 3, "LogisticRegression three-class classes_ is not 3 long")
    var lx = line_x()
    var ly = line_y()
    var linear = LinearRegression(device=device)
    linear.fit(lx, ly, 8, 2)
    require(len(linear.predict(lx, 8, 2)) == 8, "LinearRegression predict is not 8 long")
    require(linear.score(lx, ly, 8, 2) > 0.999, "LinearRegression does not fit an exact line")
    require(linear.runtime_vendor() == vendor, "LinearRegression ran on " + linear.runtime_vendor())
    var ridge = Ridge(1.0, device=device)
    ridge.fit(lx, ly, 8, 2)
    require(len(ridge.predict(lx, 8, 2)) == 8, "Ridge predict is not 8 long")
    require(ridge.runtime_vendor() == vendor, "Ridge ran on " + ridge.runtime_vendor())
    var forest = RandomForestClassifier(10, random_state=0, device=device)
    forest.fit(x, blobs_codes(), 12, 2, 2)
    require(same_i32(forest.predict(x, 12, 2), blobs_codes()), "RandomForestClassifier misses separated blobs")
    var gp = GaussianProcessRegressor(device=device)
    gp.fit(lx, ly, 8, 2)
    require(len(gp.predict(lx, 8, 2)) == 8, "GaussianProcessRegressor predict is not 8 long")
    require(gp.runtime_vendor() == vendor, "GaussianProcessRegressor ran on " + gp.runtime_vendor())


def _default_device() raises:
    var vendor = _column_vendor()
    var model = LogisticRegression()
    require(model.runtime_vendor() == vendor, "LogisticRegression before fit answers " + model.runtime_vendor())
    require(model.runtime_numeric_mode() == linked_mode_name(),
            "LogisticRegression before fit answers mode " + model.runtime_numeric_mode())
    model.fit(blobs_x(), blobs_codes3(), 12, 2, 3)
    require(model.runtime_vendor() == vendor, "LogisticRegression after fit answers " + model.runtime_vendor())
    var gp = GaussianProcessRegressor()
    gp.fit(line_x(), line_y(), 8, 2)
    require(gp.runtime_vendor() == vendor, "GaussianProcessRegressor answers " + gp.runtime_vendor())
    # test_kernel_methods_device_boundary `test_default_device_is_this_installations_device`: KernelRidge fits and
    # predicts finite values on this installation's device
    var kr = KernelRidge(1.0, kernel=String("rbf"))
    require(kr.runtime_vendor() == vendor, "KernelRidge before fit answers " + kr.runtime_vendor())
    kr.fit(line_x(), line_y(), 8, 2)
    var pred = kr.predict(line_x(), 8, 2)
    require(len(pred) == 8 and _finite(pred), "KernelRidge predict is not 8 finite values")
    require(kr.runtime_vendor() == vendor, "KernelRidge after fit answers " + kr.runtime_vendor())


def _cpu_fast() raises:
    if linked_cpu():
        var forest = RandomForestClassifier(10, random_state=0, numeric_mode=Optional[String](String("fast")),
                                            device=Optional[String](String("cpu")))
        forest.fit(blobs_x(), blobs_codes(), 12, 2, 2)
        require(forest.runtime_vendor() == "cpu", "device='cpu' numeric_mode='fast' ran on " + forest.runtime_vendor())


def _numeric_mode() raises:
    # refused at fit, its schema stage (logistic.json numeric_mode "stage": "fit", as scikit-learn validates its
    # parameters at fit; the old door refused at construction)
    var problem = String("")
    try:
        var exact = LogisticRegression(numeric_mode=Optional[String](String("exact")))
        exact.fit(blobs_x(), blobs_codes(), 12, 2, 2)
    except error:
        problem = String(error)
    expect_words(problem, "numeric_mode must be fast, identical or None", "LogisticRegression(numeric_mode='exact')")
    if linked_identical():
        var linear = LinearRegression()
        linear.fit(line_x(), line_y(), 8, 2)
        var vendor = linear.runtime_vendor()
        linear.member.set_params(one_key("numeric_mode"), one_value(named_text("identical")))
        require(linear.runtime_numeric_mode() == "identical", "set_params(numeric_mode='identical') answers "
                + linear.runtime_numeric_mode())
        require(linear.runtime_vendor() == vendor, "set_params(numeric_mode) moved the vendor")
        require(len(linear.predict(line_x(), 8, 2)) == 8, "predict after set_params(numeric_mode) does not run")
        # test_gp_device_boundary `test_a_changed_numeric_mode_resolves_the_route_again`
        var gp = GaussianProcessRegressor()
        gp.fit(line_x(), line_y(), 8, 2)
        gp.member.set_params(one_key("numeric_mode"), one_value(named_text("identical")))
        require(gp.runtime_numeric_mode() == "identical", "GP set_params(numeric_mode) answers " + gp.runtime_numeric_mode())
        require(len(gp.predict(line_x(), 8, 2)) == 8, "GP predict after set_params(numeric_mode) does not run")


def _saved_device_free() raises:
    var x = blobs_x()
    var plain = RandomForestClassifier(10, random_state=0)
    plain.fit(x, blobs_codes(), 12, 2, 2)
    var placed = RandomForestClassifier(10, random_state=0, device=Optional[String](linked_device_word()))
    placed.fit(x, blobs_codes(), 12, 2, 2)
    var bytes = plain.save_bytes()
    require(same_bytes(bytes, placed.save_bytes()), "RandomForestClassifier: the saved file depends on the device")
    var loaded = RandomForestClassifier.load(bytes)
    require(is_none(loaded.member.get_param("device")), "a loaded forest carries a device")
    require(same_i32(loaded.predict(x, 12, 2), plain.predict(x, 12, 2)), "a loaded forest predicts other labels")
    var lx = line_x()
    var ly = line_y()
    var linear = LinearRegression(device=Optional[String](linked_device_word()))
    linear.fit(lx, ly, 8, 2)
    var back = LinearRegression.load(linear.save_bytes())
    require(is_none(back.member.get_param("device")), "a loaded LinearRegression carries a device")
    require(same_f32(back.predict(lx, 8, 2), linear.predict(lx, 8, 2)), "a loaded LinearRegression answers other bits")
    var logistic = LogisticRegression(device=Optional[String](linked_device_word()))
    logistic.fit(x, blobs_codes(), 12, 2, 2)
    var again = LogisticRegression.load(logistic.save_bytes())
    require(is_none(again.member.get_param("device")), "a loaded LogisticRegression carries a device")
    require(same_f32(again.decision_function(x, 12, 2), logistic.decision_function(x, 12, 2)),
            "a loaded LogisticRegression answers other bits")
    var gp = GaussianProcessRegressor()
    gp.fit(lx, ly, 8, 2)
    var gp_back = GaussianProcessRegressor.load(gp.save_bytes())
    require(is_none(gp_back.member.get_param("device")), "a loaded GaussianProcessRegressor carries a device")
    require(same_f32(gp_back.predict(lx, 8, 2), gp.predict(lx, 8, 2)), "a loaded GP answers other bits")


def _function_device_words() raises:
    var a: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var b: List[Float32] = [2.0, 3.0, 5.0, 7.0]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(a.copy(), 4, 0))
    arrays.append(FunctionArray.f32(b.copy(), 4, 0))
    var akeys: List[String] = ["a", "b"]
    var problem = call_refusal(String("stats.ttest_ind"), one_key("device"), one_value(named_text("tpu")), akeys, arrays)
    expect_words(problem, "device must be 'gpu', 'cpu' or None, got 'tpu'", "ttest_ind(device='tpu')")
    # vario_estimate over 1-D positions (pos [1, 5]), a field and two bins: otherwise admitted
    var pos: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0]
    var field: List[Float32] = [1.0, 2.0, 1.5, 3.0, 2.5]
    var edges: List[Float32] = [0.0, 1.5, 3.0]
    var v_arrays = List[FunctionArray]()
    v_arrays.append(FunctionArray.f32(pos.copy(), 1, 5))
    v_arrays.append(FunctionArray.f32(field.copy(), 5, 0))
    v_arrays.append(FunctionArray.f32(edges.copy(), 3, 0))
    var v_keys: List[String] = ["pos", "field", "bin_edges"]
    var vario = call_refusal(String("vario_estimate"), one_key("device"), one_value(named_text("tpu")), v_keys,
                             v_arrays)
    expect_words(vario, "device must be 'gpu', 'cpu' or None, got 'tpu'", "vario_estimate(device='tpu')")


def _als_device() raises:
    var made = Member(String("AlternatingLeastSquares"), one_key("device"),
                      one_value(named_text(linked_device_word())))
    require(is_text(made.get_param("device"), linked_device_word()),
            "AlternatingLeastSquares does not keep device='" + linked_device_word() + "'")


def _session_on_column() raises:
    """A Session made with this column's device computes (two tensors, their matmul a new tensor id); a closed
    session refuses tensor() in the session's words (autograd/session_member.mojo "this session is closed")."""
    var s = Session(device=Optional[String](linked_device_word()))
    require(is_text(s.member.get_param("device"), linked_device_word()), "Session does not keep its device")
    var a: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var wa = List[Int64]()
    _ = s.tensor(wa, f32_matrix(a, 2, 2, "x"))
    var wb = List[Int64]()
    _ = s.tensor(wb, f32_matrix(a, 2, 2, "x"))
    var wc = List[Int64]()
    _ = s.matmul(wc, input=Optional[Int](Int(wa[0])), other=Optional[Int](Int(wb[0])))
    require(len(wc) == 1 and wc[0] != wa[0] and wc[0] != wb[0], "Session.matmul answered no new tensor")
    _ = s.close()
    var closed = String("")
    try:
        var wd = List[Int64]()
        _ = s.tensor(wd, f32_matrix(a, 2, 2, "x"))
    except problem:
        closed = String(problem)
    _ = len(a)  # viewed by the tensor calls above (AGENTS.md part 6)
    expect_words(closed, "this session is closed", "tensor() of a closed Session")


def _finite(values: List[Float32]) -> Bool:
    for i in range(len(values)):  # small-loop(a small output)
        var v = values[i]
        if v != v or v - v != 0.0:
            return False
    return True


def _mcd_one_feature() raises:
    """MinCovDet / EllipticEnvelope fitted on ONE feature (test_decomp_device_boundary `test_mcd_one_feature_queries`):
    precision_ is (1, 1), mahalanobis / predict / decision_function answer one finite value per row."""
    var x: List[Float32] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 40.0]
    var mcd = MinCovDet(random_state=0)
    mcd.fit(x, 10, 1)
    require(len(mcd.precision_()) == 1, "MinCovDet one feature: precision_ is not (1, 1)")
    var d = mcd.mahalanobis(x, 10, 1)
    require(len(d) == 10 and _finite(d), "MinCovDet one feature: mahalanobis is not 10 finite values")
    var env = EllipticEnvelope(random_state=0)
    env.fit(x, 10, 1)
    require(len(env.precision_()) == 1, "EllipticEnvelope one feature: precision_ is not (1, 1)")
    var labels = env.predict(x, 10, 1)
    require(len(labels) == 10, "EllipticEnvelope one feature: predict is not 10 long")
    for i in range(10):  # small-loop(fixture rows)
        require(labels[i] == 1 or labels[i] == -1, "EllipticEnvelope predict answers a label other than +-1")
    var score = env.decision_function(x, 10, 1)
    require(len(score) == 10 and _finite(score), "EllipticEnvelope decision_function is not 10 finite values")
    require(labels[9] == -1, "EllipticEnvelope does not flag the far row 40.0 as an outlier")


def _pca_route() raises:
    """PCA: device=<column> with numeric_mode='fast' runs on the CPU column; a saved PCA loads with device None and
    transforms to the same bits (test_decomp_device_boundary `test_cpu_device_refuses_fast_in_words`,
    `test_a_loaded_model_runs_this_installations_device`, `test_fit_row_default_device_is_this_installations_device`)."""
    var x = line_x()
    if linked_cpu():
        var fast = PCA(Optional[Value](Value.integer(1)), numeric_mode=Optional[String](String("fast")),
                       device=Optional[String](String("cpu")))
        fast.fit(x, 8, 2)
        require(fast.runtime_vendor() == "cpu", "PCA(device='cpu', numeric_mode='fast') ran on " + fast.runtime_vendor())
    var pca = PCA(Optional[Value](Value.integer(1)))
    pca.fit(x, 8, 2)
    require(is_none(pca.member.get_param("device")), "PCA: device is not None after fit")
    require(pca.runtime_vendor() == _column_vendor(), "PCA default device ran on " + pca.runtime_vendor())
    var back = PCA.load(pca.save_bytes())
    require(is_none(back.member.get_param("device")), "a loaded PCA carries a device")
    require(same_f32(back.transform(x, 8, 2), pca.transform(x, 8, 2)), "a loaded PCA transforms to other bits")


def device_case(unit: Int) raises:
    if unit == 10:
        _session_on_column()
    elif unit == 11:
        _mcd_one_feature()
    elif unit == 12:
        _pca_route()
    elif unit == 0:
        _unknown_device_refused()
    elif unit == 1:
        _default_none()
    elif unit == 2:
        _explicit_gpu()
    elif unit == 3:
        _column_device_runs()
    elif unit == 4:
        _default_device()
    elif unit == 5:
        _cpu_fast()
    elif unit == 6:
        _numeric_mode()
    elif unit == 7:
        _saved_device_free()
    elif unit == 8:
        _function_device_words()
    else:
        _als_device()


def run_checks() raises:
    check_cases_serial("parity_a device", PARITY_DEVICE_CASES, device_case)


def test_device_boundary() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
