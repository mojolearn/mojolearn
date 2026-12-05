# SPDX-License-Identifier: Apache-2.0
# CPU IsolationForest rebuilds and scores through its existing numerical ABI.
# Preparation, resolved controls, state readback and output publication stay native.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.sequential_admission_door import _one_of
from bindings.classical_arrays_door import classical_input, classical_address, classical_is_array, classical_is_f32, classical_c_order, classical_kind, classical_f64
from bindings.host_array_native_pack import host_archive_typed
from bindings.host_kernel_inference_native_unpack import _kernel_entry
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.host_inference_features_unpack import host_inference_feature_names
from bindings.host_svc_native_door import _svc_input
from bindings.host_kde_fit_native_door import _kde_cast
from bindings.host_sparse_native_door import host_sparse_format
from bindings.host_tree_native_door import host_tree_wide
from bindings.native_numpy_metadata_unpack import native_numpy_dtype
from bindings.classical_pandas_door import classical_admit_value
from bindings.trees_lifetime_door import trees_resident_new
from bindings.trees_side_records_unpack import trees_side_get, trees_side_put
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable_any
from bindings.py_optional import py_present
from bindings.host_tree_archive_keys_unpack import host_tree_archive_keys
from bindings.host_iforest_run import (
    HostIForestKnob, host_iforest_check_trees, host_iforest_samples_auto, host_iforest_samples_count,
    host_iforest_samples_fraction, host_iforest_check_depth, host_iforest_features_count, host_iforest_features_fraction,
    host_iforest_contamination_auto, host_iforest_contamination, host_iforest_check_seed, host_iforest_refuse_option,
    HOST_IFOREST_WARM_START, HOST_IFOREST_N_JOBS, HOST_IFOREST_VERBOSE, HOST_IFOREST_OUTPUT_TYPE, host_iforest_route,
    HOST_IFOREST_ROUTE_FOREST, host_iforest_check_width, host_iforest_check_train_shape, host_iforest_check_dims,
    host_iforest_forest_trees, host_iforest_check_forest_fitted, host_iforest_labels, host_iforest_info_words,
    host_iforest_widen, host_iforest_token_replaced, host_iforest_forest_token_replaced, host_iforest_offset,
    host_iforest_max_samples, host_iforest_kernel_error,
)
from bindings.py_balanced import py_item
from std.python._cpython import GILReleased
from core.entry_table import EntryRef
from core.iforest_entry import (
    IFForestRunRequest, IFForestSpans, IFRunRequest, IF_CAP_RESIDENT, if_entry_caps, if_entry_forest_run, if_entry_ref,
    if_entry_run,
)

comptime _HOST_TOKEN_SLOT = "trees_iforest_host_resident_v1"


def host_iforest_admit_option(value: PythonObject, context: PythonObject) raises:
    var nk = host_tree_archive_keys()
    # Fit retains the original options by identity, including native NumPy
    # Unicode and numeric aliases that have distinct types from int64/float64.
    # Scoring uses the separately admitted resolved controls; do not reject a
    # successful fit merely because its unused original option is an alias.
    if py_get(context, nk[].k_ndarray) is not None:
        var kind = py_type(value)
        var types = host_iforest_alias_types(context)
        for i in range(1, len(types)):  # driver-loop: exact original native option aliases
            if kind is types[i]:
                return
    classical_admit_value(value, context)


def host_iforest_alias_types(context: PythonObject) raises -> PythonObject:
    """`(dtype constructor, type of 'q', 'Q', 'g', 'U', 'S')`, built once per
    connected NumPy dtype constructor and kept in the context (p3-trees: the
    five np.dtype() calls ran for each option on every scoring call)."""
    var nk = host_tree_archive_keys()
    var constructor = native_numpy_dtype(context)
    var held = py_get(context, nk[].k__host_iforest_alias_types)
    if held is not None and held[0] is constructor:
        return held
    var aliases = Python.tuple("q", "Q", "g", "U", "S")
    var types = Python.list(constructor)
    for i in range(len(aliases)):  # driver-loop: exact original native option aliases
        _ = py_call(types.append, py_call(constructor, aliases[i]).type)
    var record = py_call(builtin_types()[].t_tuple, types)
    py_setitem(context, nk[].k__host_iforest_alias_types, record)
    return record


def _iforest_resolve(fields: PythonObject, context: PythonObject) raises:
    var nk = host_tree_archive_keys()
    # A fitted instance assembled without a resolved seed historically resolves
    # its constructor knobs on first score. Resolve exactly those stored options.
    var bt = builtin_types()
    var native_int = py_type(PythonObject(0))
    var native_float = py_type(PythonObject(Float64(0.0)))
    var names = Python.tuple("n_estimators", "max_samples", "max_depth", "max_features", "bootstrap", "contamination", "random_state", "warm_start", "verbose")
    for i in range(len(names)):  # driver-loop: fixed constructor scalar fields
        host_inference_scalar(fields[names[i]], context, String(names[i]) == "bootstrap" or String(names[i]) == "warm_start" or String(names[i]) == "verbose")
    # UNPACK reads each stored option in the old order; RUN (bindings/host_iforest_run.mojo) resolves and refuses
    # it at the same point; the resolved words are written back as before.
    var trees = Int(py=py_call(native_int, py_item(fields, nk[].k_n_estimators)))
    host_iforest_check_trees(trees)  # RUN
    var samples = py_item(fields, nk[].k_max_samples)
    var samples_knob = HostIForestKnob(0, 0, 0.0)
    if py_type(samples) is bt[].t_str:
        samples_knob = host_iforest_samples_auto(String(py_call(samples.lower)) == "auto")  # RUN
    elif _one_of(py_type(samples), py_get(context, nk[].k_bool_types, Python.tuple(bt[].t_bool))):
        raise Error("IsolationForest max_samples cannot be a bool")
    elif _one_of(py_type(samples), py_item(context, nk[].k_integer_types)):
        samples_knob = host_iforest_samples_count(Int(py=py_call(native_int, samples)))  # RUN
    else:
        samples_knob = host_iforest_samples_fraction(Float64(py=py_call(native_float, samples)))  # RUN
    py_setitem(fields, nk[].k__max_samples_mode, samples_knob.mode)
    py_setitem(fields, nk[].k__max_samples_int, samples_knob.count)
    py_setitem(fields, nk[].k__max_samples_frac, samples_knob.fraction)
    var depth = -1 if py_item(fields, nk[].k_max_depth) is None else Int(py=py_call(native_int, py_item(fields, nk[].k_max_depth)))
    py_setitem(fields, nk[].k__max_depth, depth)
    host_iforest_check_depth(py_item(fields, nk[].k_max_depth) is not None, depth)  # RUN
    var features = py_item(fields, nk[].k_max_features)
    if _one_of(py_type(features), py_get(context, nk[].k_bool_types, Python.tuple(bt[].t_bool))):
        raise Error("IsolationForest max_features cannot be a bool")
    var features_knob = HostIForestKnob(0, 0, 0.0)
    if _one_of(py_type(features), py_item(context, nk[].k_integer_types)):
        features_knob = host_iforest_features_count(Int(py=py_call(native_int, features)))  # RUN
    else:
        features_knob = host_iforest_features_fraction(Float64(py=py_call(native_float, features)))  # RUN
    py_setitem(fields, nk[].k__max_features_mode, features_knob.mode)
    py_setitem(fields, nk[].k__max_features_int, features_knob.count)
    py_setitem(fields, nk[].k__max_features_frac, features_knob.fraction)
    var contamination = py_item(fields, nk[].k_contamination)
    if py_type(contamination) is bt[].t_str:
        host_iforest_contamination_auto(String(py_call(contamination.lower)) == "auto")  # RUN
        py_setitem(fields, nk[].k__contamination_auto, True)
        py_setitem(fields, nk[].k__contamination, 0.0)
    else:
        var fraction = host_iforest_contamination(Float64(py=py_call(native_float, contamination)))  # RUN
        py_setitem(fields, nk[].k__contamination_auto, False)
        py_setitem(fields, nk[].k__contamination, fraction)
    var seed = 0 if py_item(fields, nk[].k_random_state) is None else Int(py=py_call(native_int, py_item(fields, nk[].k_random_state)))
    host_iforest_check_seed(seed)  # RUN
    host_iforest_refuse_option(HOST_IFOREST_WARM_START, Bool(py=py_item(fields, nk[].k_warm_start)))  # RUN
    host_iforest_refuse_option(HOST_IFOREST_N_JOBS, py_item(fields, nk[].k_n_jobs) is not None)  # RUN
    host_iforest_refuse_option(HOST_IFOREST_VERBOSE, Bool(py=py_item(fields, nk[].k_verbose)))  # RUN
    host_iforest_refuse_option(HOST_IFOREST_OUTPUT_TYPE, py_item(fields, nk[].k_output_type) is not None)  # RUN
    py_setitem(fields, nk[].k__n_estimators, trees)
    py_setitem(fields, nk[].k__bootstrap, Bool(py=py_item(fields, nk[].k_bootstrap)))
    py_setitem(fields, nk[].k__seed, seed)


def host_iforest_admit_state(fields: PythonObject, context: PythonObject) raises:
    var nk = host_tree_archive_keys()
    var names = Python.tuple("_n_estimators", "_max_samples_mode", "_max_samples_int", "_max_samples_frac", "_max_depth", "_max_features_mode", "_max_features_int", "_max_features_frac", "_seed", "_contamination")
    for i in range(len(names)):  # driver-loop: fixed resolved native ABI controls
        if py_contains(fields, names[i]):
            host_inference_scalar(fields[names[i]], context)
    var flags = Python.tuple("_bootstrap", "_contamination_auto")
    for i in range(len(flags)):  # driver-loop: fixed native truth controls
        if py_contains(fields, flags[i]):
            host_inference_scalar(fields[flags[i]], context, True)
    var train = py_get(fields, nk[].k__x)
    if py_type(train) is py_get(context, nk[].k_ndarray) and classical_kind(train, context) == "O":
        raise Error("TypeError: IsolationForest training state requires native numeric storage")


def host_iforest_owned_x(fields: PythonObject) raises -> Bool:
    """The fitted `_x` is the fit's own read-only float32 copy
    (`input_copied_` True and its read-only flag set by the fit): the only
    training storage a resident forest may mirror (lesson 10)."""
    var nk = host_tree_archive_keys()
    var copied = py_get(fields, nk[].k_input_copied_)
    if copied is None or not Bool(py=copied):
        return False
    var x = py_get(fields, nk[].k__x)
    if x is None or not fitted_is_freezable_any(x):
        return False
    return Bool(py=x._readonly)


def host_iforest_entry() raises -> EntryRef:
    """The CPU image's native iforest entry (core/iforest_entry.mojo;
    `_mojolearn_iforest_host` publishes it under identical / CPU, the only tier
    that image builds), resolved once per operation: the table's slot read,
    no CPython call."""
    return if_entry_ref(1, 0)


def host_iforest_request(fields: PythonObject, n_train: Int, n_features: Int, n_query: Int,
                         want: Int) raises -> IFRunRequest:
    """UNPACK: the fit's knobs from the resolved fields into the typed
    request (the former sixteen `iforest_run` slots); addresses and the
    resident form are the caller's."""
    var nk = host_tree_archive_keys()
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
    r.bootstrap = Bool(py=py_item(fields, nk[].k__bootstrap))
    r.random_state = Int(py=py_item(fields, nk[].k__seed))
    r.contamination_auto = Bool(py=py_item(fields, nk[].k__contamination_auto))
    r.contamination = Float64(py=py_item(fields, nk[].k__contamination))
    r.want = want
    return r^


def host_iforest_run(entry: EntryRef, request: IFRunRequest) raises:
    """One fit-and-score through the native entry with the GIL released (as
    inside the former Python binding `iforest_run`); the caller keeps every
    lent buffer alive."""
    with GILReleased(Python()):
        _ = if_entry_run(entry, request)


def _host_resident_entries(entry: PythonObject, context: PythonObject) raises -> PythonObject:
    """The `(iforest_resident_release,)` entry of the binary that serves
    `entry` (the CPU image's fixed `iforest_resident_release`) when
    that binary keeps the fitted forest resident between calls
    (IF_CAP_RESIDENT of its native iforest entry); None otherwise. Read from
    the minting module's dictionary (no module __getattr__), and refused
    unless it is a fixed native entry."""
    var nk = host_tree_archive_keys()
    if entry is None:
        return PythonObject(None)
    var owner = entry.__self__
    if owner is None or py_type(owner) is not py_item(context, nk[].k_host_iforest_module_type):
        return PythonObject(None)
    var table = py_fields(owner)
    var release = py_get(table, nk[].k_iforest_resident_release)
    if release is None:
        return PythonObject(None)
    if py_type(release) is not py_item(context, nk[].k_host_tree_entry_type):
        raise Error("TypeError: explicit CPU inference requires a fixed native entry")
    if (if_entry_caps(host_iforest_entry()) & IF_CAP_RESIDENT) == 0:
        return PythonObject(None)
    return Python.tuple(release)


def _host_forest_words(forest: PythonObject, context: PythonObject) raises -> PythonObject:
    """UNPACK: `(words, views)` of a held saved forest: five flat native
    arrays (offsets int32 of n_trees + 1, feature int32, threshold float32,
    left int32, right int32, equal node counts), their addresses, the tree
    and node counts; the views keep the buffers alive through the call. The
    node-level checks run in the binding (`if_forest_check`)."""
    var b = builtin_types()
    if py_type(forest) is not b[].t_tuple or len(forest) != 5:
        raise Error("IsolationForest saved forest must be a tuple of five arrays")
    var kinds = Python.tuple("i", "i", "f", "i", "i")
    var words = Python.list()
    var views = Python.list()
    var sizes = List[Int]()
    for i in range(5):  # driver-loop: the five fixed forest arrays
        var view = classical_input(forest[i], context, "IsolationForest saved forest")
        if (Int(py=view.ndim) != 1 or classical_kind(view, context) != String(kinds[i])
                or Int(py=view.itemsize) != 4 or not classical_c_order(view, context)
                or (not classical_is_array(view, context) and not Bool(py=view.dtype.isnative))):
            raise Error("IsolationForest saved forest requires flat native 32-bit storage")
        _ = py_call(words.append, classical_address(view))
        _ = py_call(views.append, view)
        sizes.append(Int(py=view.size))
    var total = sizes[1]
    var trees = host_iforest_forest_trees(sizes[0], total, sizes[2], sizes[3], sizes[4])  # RUN
    _ = py_call(words.append, PythonObject(trees))
    _ = py_call(words.append, PythonObject(total))
    return Python.tuple(words, views)


def _host_forest_inference(model: PythonObject, fields: PythonObject, query: PythonObject, rows: Int, features: Int,
                           want: Int, name: PythonObject, context: PythonObject, public: Bool) raises -> PythonObject:
    """A saved forest (`mojolearn-iforest-2`, held as `_if_forest`, no
    training matrix) scored on the CPU (lane fix-iforest-save-device-forest):
    IF_OP_FOREST_RUN (core/iforest_entry.mojo) walks the same four node arrays the host export
    writes, so the scores are those of the fit that saved them, on every
    column. A resident binary keeps the imported forest under a token, the
    record anchored on the held forest tuple."""
    var nk = host_tree_archive_keys()
    var forest = py_item(fields, nk[].k__if_forest)
    var unpacked = _host_forest_words(forest, context)
    var entry = _kernel_entry("iforest_resident_release", context)
    host_iforest_check_forest_fitted(py_contains(fields, nk[].k_max_samples_), py_contains(fields, nk[].k_offset_))  # RUN
    var labels = host_iforest_labels(want)  # RUN
    var out = host_archive_typed(Python.tuple(rows), "<i4" if labels else "<f4", py_item(context, nk[].k_output_context))
    var info = host_archive_typed(Python.tuple(4), "<f8", py_item(context, nk[].k_output_context))
    var resident = _host_resident_entries(entry, context)
    var record = Optional[PythonObject]()
    var held = 0
    var same = False
    if resident is not None:
        record = py_present(trees_side_get(_HOST_TOKEN_SLOT, model))
        same = Bool(record) and record.value()[1] is forest
        if same:
            held = Int(py=record.value()[0])
    var bt = builtin_types()
    var w = unpacked[0]
    var out_address = Int(py=classical_address(out))
    var request = IFForestRunRequest(
        IFForestSpans(Int(py=w[0]), Int(py=w[1]), Int(py=w[2]), Int(py=w[3]), Int(py=w[4]), Int(py=w[5]), Int(py=w[6])),
        Int(py=classical_address(query)), out_address if not labels else 0, out_address if labels else 0,
        Int(py=classical_address(info)), features, rows, Int(py=py_call(bt[].t_int, py_item(fields, nk[].k_max_samples_))),
        Float64(py=py_call(bt[].t_float, py_item(fields, nk[].k_offset_))), want, held,
    )
    try:
        # The import and the scoring run with the GIL released, as inside
        # the former Python binding `iforest_forest_run`.
        with GILReleased(Python()):
            _ = if_entry_forest_run(host_iforest_entry(), request)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = unpacked
        _ = out
        _ = info
        _ = resident
        _ = forest
        raise Error(host_iforest_kernel_error(String(error), String(name)))  # RUN
    _ = unpacked  # keep the forest views alive through the native call above
    _ = query
    if resident is not None:
        var token = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(info)))[3])
        if host_iforest_forest_token_replaced(token, held, same):  # RUN
            var lifetime = record.value()[2] if Bool(record) and token == Int(py=record.value()[0]) else trees_resident_new(resident[0], token)
            _ = trees_side_put(_HOST_TOKEN_SLOT, model, Python.list(PythonObject(token), forest, lifetime))
    _ = info^
    if host_iforest_widen(want, public):  # RUN
        out = host_tree_wide(out, context)
    return classical_input(out, context, "isolation forest result") if public and py_get(context, nk[].k_ndarray) is not None else out


def host_iforest_inference(model: PythonObject, fields: PythonObject, source: PythonObject, want: Int,
                           context: PythonObject, public: Bool) raises -> PythonObject:
    var nk = host_tree_archive_keys()
    var b = builtin_types()
    var name = py_call(py_item(b[].t_type.__dict__, nk[].k___name__).__get__, py_type(model))
    if host_sparse_format(source).byte_length() > 0:
        raise Error("TypeError: Sparse data was passed for X, but dense data is required. Use '.toarray()' to convert to a dense numpy array. (" + String(name) + " takes dense X only.)")
    var has_train = py_contains(fields, nk[].k__x)
    var forest_only = host_iforest_route(has_train, not has_train and py_contains(fields, nk[].k__if_forest)) == HOST_IFOREST_ROUTE_FOREST  # RUN
    var query = _svc_input(source, context)
    var rows = Int(py=query.shape[0])
    var features = Int(py=py_item(fields, nk[].k_n_features_in_))
    host_iforest_check_width(Int(py=query.shape[1]), features)  # RUN
    if not Bool(py=py_get(fields, nk[].k__mojolearn_fitting, False)):
        host_inference_feature_names(model, fields, context)
    if forest_only:
        return _host_forest_inference(model, fields, query, rows, features, want, name, context, public)
    var train = classical_input(py_item(fields, nk[].k__x), context, "IsolationForest fitted samples")
    var train_ndim = Int(py=train.ndim)
    # shape[1] is read only for a 2-D block (the old `or` never read it for another rank); a statement, not a raising
    # call inside a conditional expression (AGENTS.md part 6 / tc-audit compile rule).
    var train_columns = -1
    if train_ndim == 2:
        train_columns = Int(py=train.shape[1])
    host_iforest_check_train_shape(train_ndim, train_columns, features)  # RUN
    if not classical_is_f32(train, context) or (not classical_is_array(train, context) and not Bool(py=train.dtype.isnative)):
        raise Error("IsolationForest fitted samples require native float32 storage")
    # edge-hunt-trees (2026-12-02): the run reads `request.train` as row-major words (IFRunRequest carries no layout
    # word), but a Fortran-order `_x` (a saved buffer reassigned or restored in F order) was accepted as it is and its
    # column-major bytes scored as rows: silently wrong scores for any `_x` with more than one row and column. Such a
    # buffer (or a strided one, refused before) is now copied once into C-order float32 (_kde_cast, the fit's own
    # cast) for this call; `_x` itself is unchanged, so the resident token keyed on it is too. A C-order `_x` (every
    # fit's and load's) takes no copy: the same borrow as before.
    if not classical_c_order(train, context):
        train = _kde_cast(train, context, "IsolationForest fitted samples")
    var count = Int(py=train.shape[0])
    host_iforest_check_dims(features, count)  # RUN
    var labels = host_iforest_labels(want)  # RUN
    var out = host_archive_typed(Python.tuple(rows), "<i4" if labels else "<f4", py_item(context, nk[].k_output_context))
    if not py_contains(fields, nk[].k__seed):
        _iforest_resolve(fields, context)
    var request = host_iforest_request(fields, count, features, rows, want)
    var resident = _host_resident_entries(_kernel_entry("iforest_resident_release", context), context)
    if resident is not None and not host_iforest_owned_x(fields):
        resident = PythonObject(None)
    var held = 0
    var record = Optional[PythonObject]()
    var same_train = False
    if resident is not None:
        record = py_present(trees_side_get(_HOST_TOKEN_SLOT, model))
        same_train = Bool(record) and record.value()[1] is py_item(fields, nk[].k__x)
        if same_train:
            held = Int(py=record.value()[0])
        request.resident = True
        request.token = held
    var info = host_archive_typed(Python.tuple(host_iforest_info_words(resident is not None)), "<f8", py_item(context, nk[].k_output_context))  # RUN
    request.train = Int(py=classical_address(train))
    request.query = Int(py=classical_address(query))
    request.out_f32 = Int(py=classical_address(out)) if not labels else 0
    request.out_i32 = Int(py=classical_address(out)) if labels else 0
    request.info = Int(py=classical_address(info))
    try:
        host_iforest_run(host_iforest_entry(), request)
    except error:
        raise Error(host_iforest_kernel_error(String(error), String(name)))  # RUN
    _ = train^
    _ = query^
    py_setitem(fields, nk[].k_offset_, host_iforest_offset(classical_f64(info, 0)))  # RUN
    py_setitem(fields, nk[].k_max_samples_, host_iforest_max_samples(classical_f64(info, 1)))  # RUN
    if resident is not None:
        var token = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(info)))[3])
        if host_iforest_token_replaced(token, held, same_train):  # RUN
            # A fresh forest replaced the held one (the store also evicts
            # past its cap). Replacing the record drops the old lifetime,
            # which releases the old token; a reissued equal token keeps its
            # lifetime. A model without weak references keeps no record, so
            # its token is released at once.
            var lifetime = record.value()[2] if Bool(record) and token == Int(py=record.value()[0]) else trees_resident_new(resident[0], token)
            _ = trees_side_put(_HOST_TOKEN_SLOT, model, Python.list(PythonObject(token), py_item(fields, nk[].k__x), lifetime))
    _ = info^
    if host_iforest_widen(want, public):  # RUN
        out = host_tree_wide(out, context)
    return classical_input(out, context, "isolation forest result") if public and py_get(context, nk[].k_ndarray) is not None else out
