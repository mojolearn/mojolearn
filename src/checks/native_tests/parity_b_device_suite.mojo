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

`check_host_scaler_file` (w470a, 2026-12-17): a "mojolearn-meta-1" file saved from the deleted CPU-only aliases
HostStandardScaler / HostMinMaxScaler (built from a fitted scaler's meta-1 walk with the class name replaced) loads as
the scaler with device='cpu' and numeric_mode='identical' (core/member_meta_archive.mojo `_read_settings`).

Reference: the parameter's definition (core/schema/*.json "type": "device") and the route rule's texts. Light: one
construction per word per estimator and four six-row scaler fits. Serial: states are made from one thread (the C
header's THREADS rule; the state table is process-wide).
"""
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_new_refusal, pb_fit, pb_call, pb_param, pb_set_params,
    pb_set_params_refusal, f64s, same_values, has_words, pb_load_on,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_table import SCHEMA_ESTIMATOR_COUNT
from core.member_schema_types import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_STAGE_CONSTRUCT, SCHEMA_ESTIMATOR_SPEC
from core.member_schema import schema_find
from core.member_host_door import member_host_named_refusal
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_CPU_FORWARD_TEXT, MEMBER_ROUTE_CPU_FORWARD_MARK,
)
from core.member_meta_archive import meta_archive_save
from core.member_state_table import member_state_find
from core.member_host_params import member_host_class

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
            # (w470, 2026-12-17: no alias fixes a device any more; HostStandardScaler's fixed 'cpu' was the last)
            return e.params[p].enum_text.find(_UNKNOWN_WORDS) >= 0 and e.params[p].stage == SCHEMA_STAGE_CONSTRUCT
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


def _word_at(bytes: List[UInt8], at: Int) -> Int:
    var value = UInt64(0)
    for k in range(8):  # small-loop(the 8 bytes of one word, little-endian)
        value |= UInt64(bytes[at + k]) << UInt64(8 * k)
    return Int(value)


def _renamed(bytes: List[UInt8], name: String) -> List[UInt8]:
    """A "mojolearn-meta-1" file (core/member_meta_archive.mojo `_open_file`: the 16-byte tag, the version word, the
    length word at 24; then the top NAMED's class name at 32: its length word, its bytes, zeros to a multiple of 8)
    with the top class name replaced by `name` and the length word made the new length: the file an older library
    wrote for a state of the class `name`, the same settings and walk."""
    var old_end = 40 + ((_word_at(bytes, 32) + 7) // 8) * 8
    var out = List[UInt8]()
    for k in range(32):  # small-loop(the tag, version and length words)
        out.append(bytes[k])
    var span = name.as_bytes()
    var length = len(span)
    for k in range(8):  # small-loop(the 8 bytes of the name's length word)
        out.append(UInt8((length >> (8 * k)) & 255))
    for k in range(length):  # small-loop(the bytes of one class name)
        out.append(span[k])
    while len(out) % 8 != 0:  # small-loop(at most 7 zero bytes)
        out.append(UInt8(0))
    for k in range(old_end, len(bytes)):  # small-loop(the rest of a six-row scaler's file: a few hundred bytes)
        out.append(bytes[k])
    var total = len(out)
    for k in range(8):  # small-loop(the 8 bytes of the length word)
        out[24 + k] = UInt8((total >> (8 * k)) & 255)
    return out^


def _load_words(bytes: List[UInt8]) -> String:
    """The words a load of `bytes` (with the install's device) is refused in; "" when it loads (the state then freed)."""
    try:
        var h = pb_load_on(bytes, False)
        pb_free(h)
        return String("")
    except error:
        return String(error)


def check_host_scaler_file() raises:
    """w470a (2026-12-17; core/member_meta_archive.mojo `_read_settings`): a "mojolearn-meta-1" file saved from the
    deleted CPU-only aliases HostStandardScaler / HostMinMaxScaler loads as StandardScaler / MinMaxScaler with
    device='cpu' and numeric_mode='identical'. The old file is built from a fitted scaler's own meta-1 walk
    (`meta_archive_save`, the form such a file had: the alias had no model file of its own) with the class name
    replaced (`_renamed`). On the CPU column it loads as the scaler, get_params answers the two values the alias
    fixed, and it transforms the fixture to the bytes the saved scaler gave. On a GPU column the load reaches this
    column's route with device='cpu' and is refused in the words the C root catches to forward it to the CPU column's
    library (MEMBER_ROUTE_CPU_FORWARD_MARK; the served load is the C library's). Any other unknown name
    ("HostRobustScaler", never a class) is still refused as a class this library does not describe. Fail-proof: drop
    the two names' mapping in `_read_settings` (refused "does not describe"), or its two `_put_value`s (device None on
    the CPU column; no forward words on a GPU column), or `not s.host_scaler` in `meta_archive_load` (refused "is
    saved in its own format"). Light: two six-row fits, three loads each."""
    var names: List[String] = [String("StandardScaler"), String("MinMaxScaler")]
    var failures = Failures()
    var x = _scaler_x()
    for n in range(len(names)):  # small-loop(two scalers)
        failures.ran += 1
        try:
            var kw = Kw()
            if MEMBER_ROUTE_COLUMN_HOST:
                kw.put_text(String("numeric_mode"), String("identical"))
            var plain = pb_new(names[n], kw)
            var base = List[Float64]()
            var saved = List[UInt8]()
            try:
                base = _transform_bytes(plain)
                var entry = member_state_find(plain)
                saved = meta_archive_save(entry[].plan, entry[].record, entry[].state)
            finally:
                pb_free(plain)
            require(_word_at(saved, 32) == names[n].byte_length(), "the meta-1 file's top class name is at byte 32")
            var old = _renamed(saved, "Host" + names[n])
            var stray = _load_words(_renamed(saved, String("HostRobustScaler")))
            require(has_words(stray, "which this library does not describe"),
                    "a file naming HostRobustScaler (never a class) is refused as unknown, got: " + stray)
            if not MEMBER_ROUTE_COLUMN_HOST:
                var words = _load_words(old)
                require(has_words(words, String(MEMBER_ROUTE_CPU_FORWARD_MARK)),
                        "Host" + names[n] + "'s file loads with device='cpu' (forwarded by the C root), got: " + words)
            else:
                var h = pb_load_on(old, False)
                try:
                    require(member_host_class(member_state_find(h)[].record) == names[n],
                            "Host" + names[n] + "'s file loads as " + names[n])
                    var device = pb_param(h, String("device"))
                    require(device.kind == SCHEMA_VALUE_TEXT and device.text == "cpu", "its device is 'cpu'")
                    var mode = pb_param(h, String("numeric_mode"))
                    require(mode.kind == SCHEMA_VALUE_TEXT and mode.text == "identical",
                            "its numeric_mode is 'identical'")
                    var out = pb_call(h, String("transform"), x, 6, 2)
                    require(same_values(f64s(out[0]), base),
                            "the loaded file transforms other bytes than the saved scaler")
                finally:
                    pb_free(h)
        except error:
            failures.note(names[n], error)
    _ = len(x)
    failures.raise_if_any(String("host scaler file"))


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
    failures.ran += 1
    try:
        check_host_scaler_file()
    except error:
        failures.note(String("check_host_scaler_file"), error)
    failures.raise_if_any(String("parity_b device"))
