# SPDX-License-Identifier: Apache-2.0
# IsolationForest's public operations in one native call each
# (python/mojolearn/_iforest_impl.py): `fit`, `score_samples`,
# `decision_function`, `predict` and `fit_predict`. This is the Python
# orchestration those methods ran, step for step: `_validate_params` with its
# wording, the float32 X, the device finite scan probe and its refusal, the
# resident forest token (IDN_IF_RESIDENT), the `iforest_run` launch with its
# sixteen (or seventeen) params, and `offset_` / `max_samples_` read back.
# The kernel and its arguments are the ones the Python path launched, so the
# forest, the scores and the labels keep their bits.
#
# The resident forest's release (formerly `weakref.finalize` plus a Python
# `__del__`) is a TreesResident lifetime: the binding's
# `iforest_resident_release` runs when the estimator drops it (a refit, a new
# token, the estimator's end). Lane perf-trees-owed (2026-11-06): the token,
# the training matrix it was minted for and that lifetime are one native side
# record of the estimator (bindings/trees_side_records.mojo), no longer the
# `_if_token` / `_if_lifetime` fields: scoring leaves `__dict__` unchanged
# (before, the first score after an unpickle or copy added the token), and a
# pickle or copy never carries a process-local handle; it mints its own on
# first use. The forest is a pure function of the seed and the X bits, so a
# re-minted forest scores bit for bit as the one it replaces.
#
# Round trips removed against the Python path: one native call replaces each
# method's Python sequence (validation, conversion, probes, buffers, launch,
# read-back); `fit_predict` is ONE `iforest_run` (fit a fresh forest and
# predict X with it) instead of the fit's one-row run and a second run for
# predict, and X is converted and handed over once.
from core.mode_answer import MODE_FAMILY_IFOREST, answer_mode_word
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_setattr, py_fields
from bindings.py_typed_call import py_call_typed
from core.host_parallel_copy import host_parallel_copy_bytes
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.trees_public_inputs_door import (
    trees_builtins, trees_table, trees_entry, trees_address, trees_call,
)
from bindings.admitted_input_unpack import AdmittedX, admit_f32, admitted_words, admitted_vector, classical_view, admitted_dtype
from bindings.classical_arrays_door import classical_address
from bindings.admitted_family_door import admitted_array as family_uninit_array
from bindings.classical_arrays_door import classical_is_f32, classical_c_order
from core.host_finite_scan import host_all_finite_f32
# TOMBSTONE: trees_f32 / trees_all_finite / TreesMatrix / trees_vector / trees_empty uses and _copied (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
from bindings.trees_lifetime_door import trees_resident_new
from bindings.trees_side_records_unpack import trees_side_get, trees_side_put, trees_side_drop, trees_finite_known
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.native_array_storage_door import native_scratch_bytes, native_scratch_address
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.metrics_native_support_door import metric_is_integral, metric_is_bool
from bindings.trees_keys_unpack import trees_keys
from bindings.forest_fit_loop_pack import forest_fit_loop_store
from bindings.py_balanced import py_item
from std.python._cpython import GILReleased
from core.entry_table import EntryRef
from core.iforest_entry import (
    IFForestRunRequest, IFForestSpans, IFRunRequest, IF_CAP_DEVICE_SCAN, IF_CAP_RESIDENT, IF_CAP_SCORES_F64,
    IF_EXPORT_INFO, if_entry_caps, if_entry_export, if_entry_forest_run, if_entry_ref, if_entry_run,
)

comptime _WANT_SCORE_SAMPLES = 0
comptime _WANT_DECISION_FUNCTION = 1
comptime _WANT_PREDICT = 2
comptime _PREFIX = "mojolearn IsolationForest: "
comptime _NONFINITE = "mojolearn IsolationForest: X contains NaN or infinity"
comptime _TOKEN_SLOT = "trees_iforest_resident_v1"
# Lane restore-iforest-kde (2026-11-13, history audit row 3): a fit on a
# binary that keeps the forest resident borrows a float32 C-order X as 0.8.55
# did (no copy). See `_fit`.
# TOMBSTONE: MOJOLEARN_IDN_IF_FIT_OWN_X (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 0a98ac1ae9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_IF_FIT_OWN_X.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_IF_FIT_OWN_X (LOSER: the fit owning a parallel copy of a borrowed float32 X, fit istella 197 -> 267 ms (1.36), taxi 149 -> 171 (1.15), infer 1.00-1.02; NV L40S ab4 2026-11-18, job nvc-ab-20261118T201200Z-d21ba0) deleted 2026-11-19 by lane/fx-old-arms-triage; code recoverable at a7c89e7558.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_IF_FIT_OWN_X.fx-old-arms-triage.patch; record in docs/TOMBSTONES.md.
# Lane forests-regression (2026-11-14): `fit` is ONE `iforest_run` (the
# 0.8.55 and ba08dac006 structure: a fresh forest scored on one row, kept
# resident under its token), and `save()` / pickle read the forest out when
# they run (`iforest_export_forest`: the resident forest the scores use, no
# refit while its record lives).
# TOMBSTONE: MOJOLEARN_IDN_IF_FIT_EXPORT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at cfce0d30ce.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_IF_FIT_EXPORT.patch; record in docs/TOMBSTONES.md.
# Lane restore-iforest-kde (history audit row 4): `want` + 3 asks a binary
# whose typed entry caps (if_entry_caps) carry the float64-scores bit
# (bindings/_mojolearn_iforest.mojo `_IF_WIDE_ROUTE`; the svm binding's until lane binding-split-1).
comptime _WANT_WIDE_BASE = 3
# Lane fix-iforest-save-device-forest (2026-11-13): the fitted forest itself,
# as the compact host form (isolation_forest/forest_io.mojo): a tuple of five
# Arrays (offsets <i4 n_trees + 1, feature <i4, threshold <f4, left <i4,
# right <i4). `save()` and pickle write it in place of the training matrix
# (the training matrix of a resident fit is the caller's borrowed buffer
# since restore-iforest-kde, so an in-place edit after fit reached the saved
# model); a loaded or unpickled estimator holds it instead of `_x` and
# scores it through IF_OP_FOREST_RUN (core/iforest_entry.mojo), with no fit.
comptime _FOREST_FIELD = "_if_forest"


def _repr(value: PythonObject) raises -> String:
    return String(py_call(trees_builtins().repr, value))


def _field(fields: PythonObject, model: PythonObject, key: PythonObject, name: String,
           context: PythonObject) raises -> PythonObject:
    """`self.<name>` of a stored constructor parameter; `key` is the held key
    of `name` (lane bw3-trees: a str was built from the name per call)."""
    var nk = trees_keys()
    var value = py_get(fields, key, py_item(context, nk[].k_trees_missing))
    if value is py_item(context, nk[].k_trees_missing):
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '" + name + "'")
    if name != "n_jobs" and name != "output_type":
        host_inference_scalar(value, context, True)
    return value


def iforest_validate(model: PythonObject, fields: PythonObject, context: PythonObject) raises:
    """`IsolationForest._validate_params()`: the parameter checks, in order,
    with their wording; each resolved knob is stored as it is checked."""
    var b = trees_builtins()
    var nk = trees_keys()
    var n_estimators = py_call_typed(b.int, _field(fields, model, nk[].k_n_estimators, "n_estimators", context))
    if Bool(py=n_estimators < PythonObject(1)):
        raise Error(_PREFIX + "n_estimators must be at least 1, got " + _repr(n_estimators))
    var max_samples = _field(fields, model, nk[].k_max_samples, "max_samples", context)
    if Bool(py=py_call(b.isinstance, max_samples, b.str)):
        if String(py_call(max_samples.lower)) != "auto":
            raise Error(_PREFIX + "max_samples=" + _repr(max_samples) + " is not a name; it is 'auto', a positive int, "
                        + "or a float in (0.0, 1.0]")
        py_setitem(fields, nk[].k__max_samples_mode, PythonObject(0))
        py_setitem(fields, nk[].k__max_samples_int, PythonObject(256))
        py_setitem(fields, nk[].k__max_samples_frac, PythonObject(1.0))
    elif metric_is_bool(max_samples, context):
        raise Error(_PREFIX + "max_samples must be 'auto', an int, or a float, not a bool")
    elif metric_is_integral(max_samples, context):
        var count = py_call_typed(b.int, max_samples)
        if Bool(py=count <= PythonObject(0)):
            raise Error(_PREFIX + "max_samples must be a positive integer, got " + _repr(max_samples))
        py_setitem(fields, nk[].k__max_samples_mode, PythonObject(1))
        py_setitem(fields, nk[].k__max_samples_int, count)
        py_setitem(fields, nk[].k__max_samples_frac, PythonObject(1.0))
    else:
        var v = Float64(py=py_call_typed(b.float, max_samples))
        if not (v > 0.0 and v <= 1.0):
            raise Error(_PREFIX + "float max_samples must be in (0.0, 1.0], got " + _repr(max_samples))
        py_setitem(fields, nk[].k__max_samples_mode, PythonObject(2))
        py_setitem(fields, nk[].k__max_samples_int, PythonObject(256))
        py_setitem(fields, nk[].k__max_samples_frac, PythonObject(v))
    var max_depth = _field(fields, model, nk[].k_max_depth, "max_depth", context)
    if max_depth is None:
        py_setitem(fields, nk[].k__max_depth, PythonObject(-1))
    else:
        var depth = py_call_typed(b.int, max_depth)
        py_setitem(fields, nk[].k__max_depth, depth)
        if Bool(py=depth < PythonObject(1)):
            raise Error(_PREFIX + "max_depth is None (their auto) or a positive int, got " + _repr(max_depth))
    var max_features = _field(fields, model, nk[].k_max_features, "max_features", context)
    if metric_is_bool(max_features, context):
        raise Error(_PREFIX + "max_features must be an int or a float, not a bool")
    var features_error = String(_PREFIX + "max_features must be an int in [1, n_features] or a float in (0.0, 1.0], got ")
    if metric_is_integral(max_features, context):
        var count = py_call_typed(b.int, max_features)
        if Bool(py=count < PythonObject(1)):
            raise Error(features_error + _repr(max_features))
        py_setitem(fields, nk[].k__max_features_mode, PythonObject(1))
        py_setitem(fields, nk[].k__max_features_int, count)
        py_setitem(fields, nk[].k__max_features_frac, PythonObject(1.0))
    else:
        var v = Float64(py=py_call_typed(b.float, max_features))
        if not (v > 0.0 and v <= 1.0):
            raise Error(features_error + _repr(max_features))
        py_setitem(fields, nk[].k__max_features_mode, PythonObject(0))
        py_setitem(fields, nk[].k__max_features_int, PythonObject(0))
        py_setitem(fields, nk[].k__max_features_frac, PythonObject(v))
    var contamination = _field(fields, model, nk[].k_contamination, "contamination", context)
    var contamination_error = String(_PREFIX + "contamination must be 'auto' or a float in the range (0.0, 0.5], got ")
    if Bool(py=py_call(b.isinstance, contamination, b.str)):
        if String(py_call(contamination.lower)) != "auto":
            raise Error(contamination_error + _repr(contamination))
        py_setitem(fields, nk[].k__contamination_auto, PythonObject(True))
        py_setitem(fields, nk[].k__contamination, PythonObject(0.0))
    else:
        var v = Float64(py=py_call_typed(b.float, contamination))
        if not (v > 0.0 and v <= 0.5):
            raise Error(contamination_error + _repr(contamination))
        py_setitem(fields, nk[].k__contamination_auto, PythonObject(False))
        py_setitem(fields, nk[].k__contamination, PythonObject(v))
    var random_state = _field(fields, model, nk[].k_random_state, "random_state", context)
    var seed = PythonObject(0)
    if random_state is not None:
        seed = py_call_typed(b.int, random_state)
        if Bool(py=seed < PythonObject(0)) or Bool(py=seed > PythonObject(4294967295)):
            raise Error(_PREFIX + "expected 0 <= random_state <= 2**32 - 1, got " + _repr(random_state))
    if Bool(py=py_call(b.bool, _field(fields, model, nk[].k_warm_start, "warm_start", context))):
        raise Error("NotImplementedError: " + _PREFIX + "warm_start=True is not supported "
                    + "(cuML raises UnsupportedOnGPU for it too)")
    if _field(fields, model, nk[].k_n_jobs, "n_jobs", context) is not None:
        raise Error("NotImplementedError: " + _PREFIX + "n_jobs is refused; it is "
                    + "scikit-learn's CPU thread count and there is no CPU path in "
                    + "this library to spread")
    if Bool(py=py_call(b.bool, _field(fields, model, nk[].k_verbose, "verbose", context))):
        raise Error("NotImplementedError: " + _PREFIX + "verbose is refused; this implementation "
                    + "prints no log lines, so accepting it would be accepting-"
                    + "and-ignoring")
    if _field(fields, model, nk[].k_output_type, "output_type", context) is not None:
        raise Error("NotImplementedError: " + _PREFIX + "output_type is a cuML-internal "
                    + "array-type selector; this package returns mojolearn Arrays")
    py_setitem(fields, nk[].k__n_estimators, n_estimators)
    py_setitem(fields, nk[].k__bootstrap, PythonObject(Bool(py=py_call(b.bool, _field(fields, model, nk[].k_bootstrap, "bootstrap", context)))))
    py_setitem(fields, nk[].k__seed, seed)


def _mode(fields: PythonObject, context: PythonObject) raises -> String:
    """The tier `NumericModeMixin._bind` resolves: `numeric_mode`, or the
    process default."""
    var b = trees_builtins()
    var nk = trees_keys()
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    host_inference_scalar(mode, context)
    if not Bool(py=py_call(b.isinstance, mode, b.str)):
        raise Error("numeric_mode must be fast, identical or None")
    var clean = String(py_call(py_call(mode.strip).lower))
    if clean != "fast" and clean != "identical":
        raise Error("numeric_mode must be fast, identical or None")
    answer_mode_word(clean, MODE_FAMILY_IFOREST)
    return clean


def _request(model: PythonObject, fields: PythonObject, n_train: Int, n_features: Int, n_query: Int, want: Int,
             context: PythonObject) raises -> IFRunRequest:
    """`IsolationForest._params`: the typed request of one fit-and-score
    (core/iforest_entry.mojo; the former sixteen `iforest_run` slots),
    addresses and the resident form left to the caller."""
    var nk = trees_keys()
    if not py_contains(fields, nk[].k__seed):  # an instance assembled without fit or load
        iforest_validate(model, fields, context)
    var b = trees_builtins()
    var r = IFRunRequest()
    r.n_train = n_train
    r.n_features = n_features
    r.n_query = n_query
    r.n_estimators = Int(py=py_item(fields, nk[].k__n_estimators))
    r.max_samples_mode = Int(py=py_item(fields, nk[].k__max_samples_mode))
    r.max_samples_int = Int(py=py_item(fields, nk[].k__max_samples_int))
    r.max_samples_frac = Float64(py=py_item(fields, nk[].k__max_samples_frac))
    r.max_depth = Int(py=py_item(fields, nk[].k__max_depth))
    r.max_features_mode = Int(py=py_item(fields, nk[].k__max_features_mode))
    r.max_features_int = Int(py=py_item(fields, nk[].k__max_features_int))
    r.max_features_frac = Float64(py=py_item(fields, nk[].k__max_features_frac))
    r.bootstrap = Bool(py=py_call(b.bool, py_item(fields, nk[].k__bootstrap)))
    r.random_state = Int(py=py_item(fields, nk[].k__seed))
    r.contamination_auto = Bool(py=py_call(b.bool, py_item(fields, nk[].k__contamination_auto)))
    r.contamination = Float64(py=py_item(fields, nk[].k__contamination))
    r.want = want
    return r^


# TOMBSTONE: _params (the sixteen Python-list slots of the Python binding `iforest_forest_export`; the export now takes the typed request, IF_OP_EXPORT of core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees round 4; code recoverable at 0b76d181f1.


def _release(model: PythonObject, fields: PythonObject) raises:
    """`_release_resident()`: drop the resident forest's record (its
    lifetime releases it in the binding). Fields an older build stored in
    the instance dictionary are dropped too."""
    trees_side_drop(_TOKEN_SLOT, model)
    var nk = trees_keys()
    if py_contains(fields, nk[].k__if_token):
        _ = py_call(fields.pop, "_if_token", PythonObject(0))
    if py_contains(fields, nk[].k__if_lifetime):
        _ = py_call(fields.pop, "_if_lifetime", PythonObject(None))


def _iforest_entry(svm: PythonObject) raises -> EntryRef:
    """The native iforest entry (core/iforest_entry.mojo) of the iforest image
    the bridge connected for this tier (its `iforest_native_key`), resolved
    once per operation: one dictionary read and the table's slot read, no
    CPython call."""
    var key = py_get(svm, trees_keys()[].k_iforest_native_key)
    if key is None:
        raise Error("ImportError: mojolearn: the iforest binding publishes no native iforest entry")
    return if_entry_ref(Int(py=key[0]), Int(py=key[1]))


def _train_words(train: PythonObject, context: PythonObject) raises -> AdmittedX:
    """The fitted training matrix `_x` as the C-order float32 rows the image
    reads through `request.train` (IFRunRequest has no layout or dtype word).
    edge-hunt-trees round 2 (2026-12-02): `_x` is stored state a pickle, a
    load or a caller may replace; an F-order, float64 or strided `_x` was read
    as C-order float32 rows (wrong scores, or reads past its end) and any
    storage that is not an exact Array failed on `_addr`. The fit's own `_x`
    (an exact C-order float32 Array) is borrowed as before: four O(1) reads
    per call, no copy; any other `_x` is copied once into C-order float32 for
    the call (admit_f32). `_x` itself is unchanged, so the resident token
    keyed on its identity is too."""
    var nk = trees_keys()
    if (py_type(train) is py_item(context, nk[].k_array_class) and Int(py=train.ndim) == 2
            and classical_is_f32(train, context) and classical_c_order(train, context)):
        return admitted_words(train, trees_address(train), Int(py=train.shape[0]), Int(py=train.shape[1]))
    return admit_f32(train, 2, "IsolationForest fitted samples", context, finite=False)


def _as_array(x: AdmittedX, context: PythonObject) raises -> PythonObject:
    """The float32 C-order X as a mojolearn Array (what `as_f32_c`
    returned): the converted copy, the caller's Array, or a zero-copy Array
    view of the caller's buffer (`Array.from_buffer`)."""
    var b = trees_builtins()
    var nk = trees_keys()
    if py_type(x.array) is py_item(context, nk[].k_array_class):
        return x.array
    var view = x.array
    var array = native_storage_allocate(py_item(context, nk[].k_array_class))
    py_setattr(array, "_store", view.obj)
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", view)
    py_setattr(array, "_mv", py_call(py_call(view.cast, "B").cast, "f"))
    py_setattr(array, "_addr", PythonObject(x.address))
    py_setattr(array, "_readonly", view.readonly)
    py_setattr(array, "shape", Python.tuple(x.rows, x.cols))
    py_setattr(array, "dtype", PythonObject("<f4"))
    py_setattr(array, "ndim", PythonObject(2))
    py_setattr(array, "size", PythonObject(x.rows * x.cols))
    py_setattr(array, "nbytes", PythonObject(x.rows * x.cols * 4))
    py_setattr(array, "itemsize", PythonObject(4))
    py_setattr(array, "strides", Python.tuple(x.cols * 4, 4))
    py_setattr(array, "order", PythonObject("C"))
    return array


def _device_scan(fields: PythonObject, context: PythonObject) raises -> Bool:
    """A binary that scans the uploaded X on the device (IF_CAP_DEVICE_SCAN:
    the former `iforest_device_scan` or `iforest_device_finite_scan`)."""
    var svm = trees_table(context, _mode(fields, context), "_mojolearn_iforest")
    return (if_entry_caps(_iforest_entry(svm)) & IF_CAP_DEVICE_SCAN) != 0


def iforest_device_scan(model: PythonObject, context: PythonObject) raises -> Bool:
    """True when the model's binary tests every X it uploads on the device
    (the fit's training matrix and the query rows of score_samples /
    decision_function / predict: `_raise_first_nonfinite_device`), so a
    door may defer its finite test of a borrowed X to it (lane a7c). The
    CPU column's host query tests nothing: False there."""
    return _device_scan(py_fields(model), context)


def iforest_forest_words(forest: PythonObject, context: PythonObject) raises -> PythonObject:
    """UNPACK: `(words, views)` of a saved forest tuple: the seven words
    IF_OP_FOREST_RUN takes (five addresses, trees, nodes) after the
    dtype, layout and length checks, and the views that keep the five
    buffers alive through the native call. The node-level checks run in
    the binding (`if_forest_check`)."""
    var b = trees_builtins()
    if py_type(forest) is not b.tuple or len(forest) != 5:
        raise Error(_PREFIX + "the saved forest must be a tuple of five arrays")
    var names = Python.tuple("offsets", "feature", "threshold", "left", "right")
    var types = Python.tuple("<i4", "<i4", "<f4", "<i4", "<i4")
    var words = Python.list()
    var views = Python.list()
    var sizes = List[Int]()
    for i in range(5):  # driver-loop: over fixed call structure, small-loop(names): the five forest arrays
        # Admitted here (an unpickled or loaded state is caller data).
        var view = classical_view(forest[i], context, String(names[i]))
        if (Int(py=view.ndim) != 1 or admitted_dtype(view, context) != String(types[i])
                or not classical_c_order(view, context)):
            raise Error(_PREFIX + "the saved forest's " + String(names[i]) + " must be a flat " + String(types[i]) + " array")
        _ = py_call(words.append, classical_address(view))
        _ = py_call(views.append, view)
        sizes.append(Int(py=view.size))
    var n_trees = sizes[0] - 1
    var total = sizes[1]
    if n_trees < 1 or sizes[2] != total or sizes[3] != total or sizes[4] != total:
        raise Error(_PREFIX + "the saved forest's arrays do not have matching lengths")
    _ = py_call(words.append, PythonObject(n_trees))
    _ = py_call(words.append, PythonObject(total))
    return Python.tuple(words, views)


def iforest_member_words(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> List[Float64]:
    """UNPACK for the member admit (providers/python/
    member_isolation_forest_boundary_door.mojo): the estimator's own
    parameter checks (`iforest_validate`, its words and refusals) on a
    SCRATCH copy of the instance dictionary (the admit never writes the
    caller's unfitted template), then the thirteen NEW words of
    core/isolation_forest_member.mojo, then two more: the tier and vendor of
    the iforest image the bridge connected for the estimator's tier (its
    `iforest_native_key`). One dictionary copy per admit (once per member
    estimator at a caller's UNPACK, never per fold)."""
    var scratch = py_call(trees_builtins().dict, fields)
    iforest_validate(model, scratch, context)
    var r = _request(model, scratch, 0, 0, 0, 0, context)
    var svm = trees_table(context, _mode(scratch, context), "_mojolearn_iforest")
    var key = py_get(svm, trees_keys()[].k_iforest_native_key)
    if key is None:
        raise Error("ImportError: mojolearn: the iforest binding publishes no native iforest entry")
    var words: List[Float64] = [
        0.0, Float64(r.n_estimators), Float64(r.max_samples_mode), Float64(r.max_samples_int), r.max_samples_frac,
        Float64(r.max_depth), Float64(r.max_features_mode), Float64(r.max_features_int), r.max_features_frac,
        1.0 if r.bootstrap else 0.0, Float64(r.random_state), 1.0 if r.contamination_auto else 0.0,
        r.contamination, Float64(Int(py=key[0])), Float64(Int(py=key[1])),
    ]
    _ = scratch
    return words^


def iforest_member_pack_fields(model: PythonObject, fields: PythonObject, forest: PythonObject, offset: Float64,
                               max_samples: Int, n_features: Int, context: PythonObject) raises:
    """PACK for the member (providers/python/member_isolation_forest_boundary_door.mojo):
    the fitted attributes a LOADED estimator holds (`host_archive_public_iforest`'s
    fields): the resolved knobs (`iforest_validate`, on this estimator, the
    caller's clone), the saved forest `_if_forest` (five Arrays), `offset_`
    (the float32 offset as a float, as the fit door writes it),
    `max_samples_` and `n_features_in_`; no training matrix and no resident
    record (the first score uploads the forest, as after a load)."""
    _ = iforest_forest_words(forest, context)  # the saved-forest refusals, once
    iforest_validate(model, fields, context)
    _release(model, fields)
    var nk = trees_keys()
    if py_contains(fields, nk[].k__x):
        _ = py_call(fields.pop, "_x", PythonObject(None))
    py_setitem(fields, _FOREST_FIELD, forest)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(n_features))
    py_setitem(fields, nk[].k_offset_, PythonObject(Float64(Float32(offset))))
    py_setitem(fields, nk[].k_max_samples_, PythonObject(max_samples))

# Wave 4 of Python out of the core (lane typed-core-L3): IsolationForest's public fit, fit_predict,
# score_samples, decision_function, predict, save/pickle export and __getstate__ run the IsolationForest
# member (providers/python/member_isolation_forest_boundary_door.mojo `iforest_operation_with_source`,
# `iforest_export_forest`, `iforest_getstate`). This door's `_fit`, `_score`, `_run`, `_run_on`, `_run_forest`,
# `_keep_token`, `_held`, `iforest_forest_spans`, `iforest_export_forest`, `iforest_getstate`,
# `iforest_operation_with_source` and `iforest_operation` were deleted; recoverable at 65fe8d3ef0. What stays
# here is the UNPACK they share (`iforest_validate`, `_request`, `_train_words`, `_as_array`, the saved-forest
# checks) and the meta member's admission words.
