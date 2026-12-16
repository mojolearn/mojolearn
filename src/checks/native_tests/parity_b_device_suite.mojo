# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE PARAMETER OF EVERY ESTIMATOR (lane checks-b, 2026-12-09): the old device-boundary tests with no
successor check (parity-audit-E chunks 5-8: test_neighbors_cluster_device_boundary, test_neural_block_device_boundary,
test_scaler_device_boundary, test_sequential_device_boundary, test_trees_boost_device_boundary,
test_tsa_arima_device_boundary, test_tsa_hw_device_boundary, test_xcnn_device_boundary, test_xseq_device_boundary,
test_pls_device_boundary, test_vdf_meta_device), as the core answers them for every language. The conformance cases
hold one device row (device=True) for some classes only; this walks the whole schema.

`check_device_words`: every schema estimator with a `device` parameter (its enum text "device must be 'gpu', 'cpu' or
None") that the C path serves and that constructs with its defaults:
  - get_params device is None by default (the old "device is a constructor parameter with default None");
  - 'tpu', 'GPU', ' cpu', '' and 'None' are refused at construction in the shared words
    "ValueError: device must be 'gpu', 'cpu' or None, got ..." (the old "unknown device is refused in words");
  - the other column's word is refused at construction by this column's ROUTE in the core's words
    (core/member_route_rule.mojo `member_route_device_refusal`: DEVICE_GPU_ABSENT_TEXT on the CPU column, the old
    "explicit gpu is refused in words on a cpu-only installation"; on a GPU column MEMBER_ROUTE_CPU_FORWARD_TEXT, the
    words the GPU library's C entries catch to forward device='cpu' to the CPU column's library. This check calls the
    route directly, with no C entry in front of it; the served call, through the C library, is
    tests/native/parity_b_devices2_check.mojo `check_column_cpu_words` and `check_scaler_cpu_bytes`);
  - this column's own word constructs and get_params answers it as given;
  - set_params(device='tpu') is refused and leaves get_params device None (the old "set_params refusal leaves the
    estimator unchanged").
  The classes the old tests named must be among those checked (`_REQUIRED`).

`check_scaler_device_bytes`: StandardScaler, MinMaxScaler, MaxAbsScaler and RobustScaler fitted with device=None, with
this column's word, and moved there and back by set_params, transform the same bytes (the old "cpu device runs the cpu
binary", "set_params moves the estimator", "default device is this installation's device").

Reference: the parameter's definition (core/schema/*.json "type": "device") and the route rule's texts. Light: one
construction per word per estimator and four six-row scaler fits. Serial: states are made from one thread (the C
header's THREADS rule; the state table is process-wide).
"""
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_new_refusal, pb_fit, pb_call, pb_param, pb_set_params,
    pb_set_params_refusal, f64s, same_values, has_words,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_table import SCHEMA_ESTIMATOR_COUNT
from core.member_schema_types import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_STAGE_CONSTRUCT, SCHEMA_ESTIMATOR_SPEC
from core.member_schema import schema_find
from core.member_host_door import member_host_named_refusal
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_CPU_FORWARD_TEXT

comptime _UNKNOWN_WORDS = "device must be 'gpu', 'cpu' or None, got"


def _own_word() -> String:
    return String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")


def _other_word() -> String:
    return String("gpu") if MEMBER_ROUTE_COLUMN_HOST else String("cpu")


def _other_words() -> String:
    """The other column's refusal by this column's ROUTE (core/device_route.mojo DEVICE_GPU_ABSENT_TEXT on the CPU
    column; on a GPU column core/member_route_rule.mojo MEMBER_ROUTE_CPU_FORWARD_TEXT, the words a GPU library's C
    entries catch to forward the call to the CPU column's library: fad6756f5f replaced MEMBER_ROUTE_CPU_ELSEWHERE_TEXT
    with them; the served call through the C library is parity_b_devices2_check `check_column_cpu_words`)."""
    if MEMBER_ROUTE_COLUMN_HOST:
        return String("ValueError: device='gpu' needs a GPU build of mojolearn")
    return String(MEMBER_ROUTE_CPU_FORWARD_TEXT)


def _required() -> List[String]:
    """The classes the old device tests named that have a `device` parameter in the schema (checked by
    member_schema_table.mojo's SCHEMA_TEXT_<NAME>_DEVICE_ENUM, 2026-12-09)."""
    return [String("StandardScaler"), String("MinMaxScaler"), String("MaxAbsScaler"), String("RobustScaler"),
            String("KMeans"), String("GaussianMixture"), String("BayesianGaussianMixture"), String("DBSCAN"),
            String("HDBSCAN"), String("KernelDensity"), String("PLSRegression"), String("PLSCanonical"),
            String("CCA"), String("MLPClassifier"), String("MLPRegressor"), String("ExponentialSmoothing"),
            String("ARIMA"), String("AutoARIMA"), String("GradientBoostingRegressor"),
            String("RandomForestClassifier"), String("Sequential"), String("CNNClassifier"),
            String("LSTMRegressor")]


def _has_device_param(index: Int) raises -> Bool:
    ref e = schema_estimator_ref(index)[]
    for p in range(len(e.params)):  # small-loop(one estimator's parameters)
        if e.params[p].name == "device":
            # a construct-stage device (265 of the schema's 312 device parameters, 2026-12-09); a fit- or call-stage
            # device (Binarizer, Normalizer, ...) is refused at that stage, which this walk does not reach
            # an ALIAS's fixed device (HostStandardScaler's 'cpu', spec C9: not a keyword of the alias) is no device
            # parameter of the alias
            return (e.params[p].enum_text.find(_UNKNOWN_WORDS) >= 0 and e.params[p].stage == SCHEMA_STAGE_CONSTRUCT
                    and not e.params[p].alias_fixed)
    return False


def _base(name: String) -> Kw:
    """The values a required class cannot be made without (the old device tests made these with data: an endog series,
    an input shape); empty for every other class. Without them the walk skipped three of `_required`'s classes."""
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


def _with(base: Kw, key: String, word: String) -> Kw:
    var kw = base.copy()
    kw.put_text(key, word)
    return kw^


def _one_estimator(name: String) raises:
    """The device-word rules on one estimator (see the module note)."""
    var base = _base(name)
    var handle = pb_new(name, base)
    try:
        var given = pb_param(handle, String("device"))
        require(given.kind == SCHEMA_VALUE_NONE, "get_params device is not None by default")
        var tpu = Kw()
        tpu.put_text(String("device"), String("tpu"))
        var said = pb_set_params_refusal(handle, tpu)
        # a class with no set_params in Python (the copulas, the optimizers, Session, RandomStream, the Mamba blocks:
        # core/member_host_door.mojo `member_host_set_params_refusal`) answers Python's AttributeError for any
        # set_params; the set_params rule is the old test's for the classes that have one
        # (wave-5 audit: the escape is held to the classes the rule names, SPECIFICATION states; an estimator, layer or
        # transformer answering the AttributeError is a lost set_params and fails here)
        var no_set_params = has_words(said, "object has no attribute 'set_params'")
        if no_set_params:
            require(schema_estimator_ref(schema_find(name))[].role == SCHEMA_ESTIMATOR_SPEC,
                    name + " is not a specification class but answered set_params with '" + said + "'")
        if not no_set_params:
            require(has_words(said, _UNKNOWN_WORDS), "set_params(device='tpu') answered '" + said + "'")
            var after = pb_param(handle, String("device"))
            require(after.kind == SCHEMA_VALUE_NONE, "a refused set_params(device='tpu') changed device")
    finally:
        pb_free(handle)
    var unknown: List[String] = [String("tpu"), String("GPU"), String(" cpu"), String(""), String("None")]
    for k in range(len(unknown)):  # small-loop(five unknown words)
        var refused = pb_new_refusal(name, _with(base, String("device"), unknown[k]))
        require(refused.startswith("ValueError") and has_words(refused, _UNKNOWN_WORDS),
                "device='" + unknown[k] + "' answered '" + refused + "'")
    var said_other = pb_new_refusal(name, _with(base, String("device"), _other_word()))
    require(said_other.startswith(_other_words()), "device='" + _other_word() + "' (the other column) answered '"
            + said_other + "'")
    var made = pb_new(name, _with(base, String("device"), _own_word()))
    try:
        var got = pb_param(made, String("device"))
        require(got.kind == SCHEMA_VALUE_TEXT and got.text == _own_word(),
                "get_params device after device='" + _own_word() + "' is '" + got.text + "'")
    finally:
        pb_free(made)


def check_device_words() raises:
    var required = _required()
    var seen = List[Bool](length=len(required), fill=False)
    var failures = Failures()
    var checked = 0
    for i in range(SCHEMA_ESTIMATOR_COUNT):  # driver-loop: over the schema's estimators (once per check)
        if not _has_device_param(i):
            continue
        ref e = schema_estimator_ref(i)[]
        if member_host_named_refusal(e).byte_length() > 0 or e.family == MEMBER_FAMILY_ENSEMBLE:
            continue
        var name = e.name.copy()
        if pb_new_refusal(name, _base(name)).byte_length() > 0:
            continue  # needs a value to be made (a model path, a nested estimator): not a device question
        checked += 1
        for r in range(len(required)):  # small-loop(the required names)
            if required[r] == name:
                seen[r] = True
        failures.ran += 1
        try:
            _one_estimator(name)
        except error:
            failures.note(name, error)
    for r in range(len(required)):  # small-loop(the required names)
        if not seen[r]:
            failures.lines.append(required[r] + ": not checked (no device parameter, not served, or its default "
                                  + "construction refused)")
    if checked < len(required):
        failures.lines.append("only " + String(checked) + " estimators with a device parameter were checked")
    failures.raise_if_any(String("device words"))


def _scaler_x() -> List[Float32]:
    var x: List[Float32] = [1.0, -2.0, 0.5, 3.0, 2.5, 0.0, -1.0, 4.0, 0.25, 2.0, -0.5, 1.5]
    return x^


def _transform_bytes(handle: Int) raises -> List[Float64]:
    var x = _scaler_x()
    pb_fit(handle, x, 6, 2, List[Float32]())
    var out = pb_call(handle, String("transform"), x, 6, 2)
    return f64s(out[0])


def check_scaler_device_bytes() raises:
    var names: List[String] = [String("StandardScaler"), String("MinMaxScaler"), String("MaxAbsScaler"),
                               String("RobustScaler")]
    var failures = Failures()
    for n in range(len(names)):  # small-loop(four scalers)
        failures.ran += 1
        try:
            var plain = pb_new0(names[n])
            var base = List[Float64]()
            try:
                base = _transform_bytes(plain)
            finally:
                pb_free(plain)
            var own = Kw()
            own.put_text(String("device"), _own_word())
            var explicit = pb_new(names[n], own)
            try:
                require(same_values(_transform_bytes(explicit), base),
                        "device='" + _own_word() + "' transforms other bytes than device=None")
                var back = Kw()
                back.put_none(String("device"))
                pb_set_params(explicit, back)
                require(pb_param(explicit, String("device")).kind == SCHEMA_VALUE_NONE, "set_params(device=None)")
                require(same_values(_transform_bytes(explicit), base), "after set_params(device=None) other bytes")
                var again = Kw()
                again.put_text(String("device"), _own_word())
                pb_set_params(explicit, again)
                require(same_values(_transform_bytes(explicit), base), "after set_params(device='" + _own_word()
                        + "') other bytes")
            finally:
                pb_free(explicit)
        except error:
            failures.note(names[n], error)
    failures.raise_if_any(String("scaler device bytes"))


def run_checks() raises:
    var failures = Failures()
    failures.ran = 2
    try:
        check_device_words()
    except error:
        failures.note(String("check_device_words"), error)
    try:
        check_scaler_device_bytes()
    except error:
        failures.note(String("check_scaler_device_bytes"), error)
    failures.raise_if_any(String("parity_b device"))
