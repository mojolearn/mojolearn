# SPDX-License-Identifier: Apache-2.0
# The gradient-boosting public operations' shared UNPACK pieces (the
# numeric mode binding, the gbdt table and entry, the fitted-field reads, the
# loss tests, the CPU tree owner's context), the tree metadata inspection and
# the OrderedRMSE and FeatureFreq fits. The public predicts of GradientBoosting
# and its scikit-learn adapters run on the Gbdt member since wave 4f
# (providers/python/member_gbdt_public_door.mojo).
from core.mode_answer import MODE_FAMILY_GBDT, answer_mode_word
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from gbdt.trees_gbdt_fit_run import (
    gbdt_feature_freq_check, gbdt_weights_check, gbdt_ordered_rows_check, gbdt_ordered_target_check,
    gbdt_ordered_order, GBDT_ORDERED_BIJECTION,
)
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.params_metadata_native_door import _resolved
from bindings.native_instance_item_pack import native_instance_item
from bindings.py_typed_call import py_call_typed
from bindings.classical_exceptions_door import classical_not_fitted_class
from std.math import isfinite
from std.memory import unsafe_memcpy, bitcast
from core.trees_gbdt_metadata import gbdt_tree_metadata
from bindings.trees_public_inputs_door import trees_builtins, trees_table, trees_address
from bindings.trees_public_inputs_run import trees_finite_f32
from bindings.admitted_input_unpack import AdmittedX, admit_f32, admit_ids, admitted_vector
from bindings.py_optional import py_present
from gbdt.trees_gbdt_run import gbdt_mode_checked, gbdt_text_has_ctr, _type_or_value
from bindings.py_cpython_table import cpython_table
from bindings.cpython_utf8_unpack import cpython_utf8
from core.trees_entry_table import TreesEntryKey
from core.entry_table import EntryRef, entry_ref_vendor, entry_ref_mode
from gbdt.fit_calls import xg_ref, xg_resident
from gbdt.gbdt_member import GB_FLAG_TEXT_FIT_REQUEST, GB_FLAG_TEXT_LEND
from bindings.gbdt_importances_pack import gbdt_importances_store
from bindings.trees_keys_unpack import trees_keys
from bindings.host_tree_native_door import host_tree_key
from bindings.member_held_view_door import member_held_key, member_held_object_keep, member_held_view_identify
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.gbdt_config_run import GbdtConfig, gbdt_config_words
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.member_families import MEMBER_FAMILY_GBDT
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_free, member_new, member_call, member_resolve_family, MEMBER_OP_FIT,
    MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_I64,
    MEMBER_EXPORT_BYTES, MEMBER_OP_IMPORT, MEMBER_U8,
)
from core.shared_slot import SharedSlot
from bindings.py_balanced import py_item
# TOMBSTONE: trees_f32 / trees_forest_layout / trees_all_finite / TreesMatrix / trees_view / trees_check_rank / trees_vector / trees_empty uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# --------------------------------------------------------------- binding


def _repr(value: PythonObject) raises -> String:
    return String(py_call(trees_builtins().repr, value))


def gbdt_mode(fields: PythonObject, context: PythonObject) raises -> String:
    """`NumericModeMixin._bind`'s mode: the estimator's `numeric_mode`, or
    the process default, checked as `_backend.binding` checks it."""
    var b = trees_builtins()
    var nk = trees_keys()
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    if py_type(mode) is b.str:
        # Already clean (the usual case): no isinstance/strip/lower calls
        # (p3-trees).
        var exact = String(py=mode)
        if exact == "fast" or exact == "identical":
            answer_mode_word(exact, MODE_FAMILY_GBDT)
            return exact
    if not Bool(py=py_call(b.isinstance, mode, b.str)):
        raise Error("numeric_mode must be fast, identical or None")
    var checked = gbdt_mode_checked(String(py_call(py_call(mode.strip).lower)))
    answer_mode_word(checked, MODE_FAMILY_GBDT)
    return checked


def gbdt_table(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    return trees_table(context, gbdt_mode(fields, context), "_mojolearn_gbdt")


def gbdt_entry_of(table: PythonObject) raises -> EntryRef:
    """The gbdt entry, resolved once per operation (lane
    entry-table-zero-alloc), of the image this table connected (the bridge
    records it at import as `gbdt_native_key`): the fits, the predicts, the
    probes and the model dimension run through that image's published
    native entry (gbdt/fit_calls.mojo), not through Python entries. The
    ref carries the image's vendor word (`entry_ref_vendor`, 0 = the host
    image) and its compiled tier (`entry_ref_mode`, 0 = fast), both checked
    against the publication when it is resolved: no door asks the binary
    for either again."""
    var nk = trees_keys()
    var key = py_get(table, nk[].k_gbdt_native_key)
    if key is None:
        raise Error("ImportError: mojolearn: the gbdt binding publishes no native entry table")
    return xg_ref(TreesEntryKey(Int(py=key[0]), Int(py=key[1])))


def _text_span(text: PythonObject, mut nbytes: Int) raises -> Int:
    """UNPACK of the model text: the address and byte count of the UTF-8
    bytes CPython holds in the str (no copy; the image copies them once, as
    its Python entry did). The span lives as long as `text`, which the
    caller keeps named past the native call."""
    # cpython_utf8 (bindings/cpython_utf8_unpack.mojo): the size read back
    # through a volatile slot; the former `Int(MutPointer(to=size))` form
    # handed the image a byte count of 0 (lane sr-gbdt).
    var table = cpython_table()
    var address = cpython_utf8(table, text._obj_ptr, nbytes)
    if address == 0:
        table[].PyErr_Clear()
        raise Error("TypeError: mojolearn: model_ must be a str")
    return address


def gbdt_has_ctr(text: PythonObject) raises -> Bool:
    """`ensemble._has_ctr_records`: a CTR table or tensor CTR registry."""
    var b = trees_builtins()
    var names: List[String] = ["ctr_columns", "ctr_table", "tensor_ctr_registry"]
    if py_type(text) is b.str:
        # Searched in place (lane perf-sweep-trees, 2026-11-05): the model
        # text can be megabytes, and every predict used to copy it whole.
        for i in range(3):  # driver-loop: over fixed call structure, small-loop(names): the three fixed record names
            if py_contains(text, PythonObject("\n" + names[i] + " ")):
                return True
            if Bool(py=py_call(text.startswith, PythonObject(names[i] + " "))):
                return True
        return False
    return gbdt_text_has_ctr(String(py_call(b.str, text)))


struct GbdtHostOwner(Defaultable, Movable):
    """The CPU tree owner's context, resolved once per process by the first
    CPU CTR predict (lane pv-lazy-connect, 2026-11-22). Immutable after
    `ready`: the connected `host_tree_context` dictionary only."""
    var ready: Bool
    var context: PythonObject

    def __init__(out self):
        self.ready = False
        self.context = PythonObject(None)


comptime _GBDT_HOST_OWNER = SharedSlot[GbdtHostOwner, "MojolearnGbdtHostOwnerV1"]


def gbdt_host_tree_context() raises -> PythonObject:
    """The CPU tree owner's context (`linear_model._CLASSICAL`'s
    `host_tree_context`), connected on first use and held in this door's
    slot: later calls are one flag test.

    The first call imports `mojolearn._forest_host`, the module that owns the
    tree twins: its import connects the context (through the family-neutral
    `_host_common`) and registers the forest and gradient-boosting rows this
    door needs, and it holds the classical context under the name `_CLASSICAL`.
    Until lane host-glue-finish-1 (2026-11-28) the door imported
    `mojolearn._classical_host`, which had to import `_forest_host` for this
    read and so loaded the trees glue with every host family. (The connection
    is the import-time glue `ensemble.py` ran on every
    `import mojolearn` before, about 0.25 s; cfd5db273f, removed here). Only a
    device='cpu' model with CTR records reaches this, so `import mojolearn`
    no longer pays for it. Thread safety: every step runs with the GIL held;
    two threads racing the first call both import (the import lock makes the
    second wait for the first and return the same module) and store the same
    dictionary, and the flag is set only after the store, so no reader sees
    a half-built slot. No spin lock is held across the import (it may release
    the GIL). An image without the host surface refuses by name, as before."""
    var g = _GBDT_HOST_OWNER.get_or_create_ptr()
    if g[].ready:
        return g[].context
    var nk = trees_keys()
    var module = PythonObject(None)
    try:
        module = Python.import_module("mojolearn._forest_host")
    except e:
        raise Error("ImportError: mojolearn: the CPU tree owner is not connected (" + String(e) + ")")
    var classical = py_get(py_fields(module), nk[].k__CLASSICAL)
    var host = py_get(classical, nk[].k_host_tree_context) if classical is not None else PythonObject(None)
    if host is None:
        raise Error("ImportError: mojolearn: the CPU tree owner is not connected")
    g[].context = host
    g[].ready = True
    return host


def _field(fields: PythonObject, model: PythonObject, key: PythonObject, name: String) raises -> PythonObject:
    """An attribute the model holds (instance first, then its class), or
    the AttributeError Python's attribute read raised. `key` is the held key
    of `name` (`nk[].k_<name>`; lane bw3-trees: up to three str were built
    from the name per call); `name` is for the error text."""
    var missing = Python.tuple()
    var cls = py_type(model)
    var member = _resolved(cls, key, missing)
    if member is not missing and _resolved(py_type(member), "__get__", missing) is not missing:
        raise Error("TypeError: native GBDT fields cannot invoke Python property/descriptor hooks")
    if py_contains(fields, key):
        return native_instance_item(fields, key)
    if member is not missing:
        return member
    raise Error("AttributeError: '" + String(cls.__name__) + "' object has no attribute '" + name + "'")


def _int(value: PythonObject) raises -> Int:
    return Int(py=py_call_typed(trees_builtins().int, value))


# THE PUBLIC PREDICTS moved onto the Gbdt member (lane typed-core-L3, wave 4f): `gbdt_predict`,
# `gbdt_predict_proba`, `gbdt_predict_classes` and the adapters' `adapter_*` are
# providers/python/member_gbdt_public_door.mojo; the resident copy this door held in `_resident`
# (`gbdt_resident`), its `GbdtApply` UNPACK / RUN, `_fitted_x` (moved there as `_gbdt_x`) and the
# CPU CTR route (`host_tree_ctr_predict`, now the member's `_apply_host_ctr`) were deleted here.


# ------------------------------------------------- the public member plan
# (wave 4f) GradientBoosting's public fit and predicts hold ONE Gbdt member
# state per fitted model (providers/python/member_gbdt_public_door.mojo, the
# hold; bindings/trees_public_gbdt_fit_door.mojo, the fit): its plan is made
# here, once per fit or hold miss.

#: `route.flags` of the public plan: the image holds resident models (X is admitted in either order).
comptime GBDT_ROUTE_RESIDENT = 1
#: `route.flags`: the model carries a category map (X is coded by the caller's admission).
comptime GBDT_ROUTE_CODED = 2


def gbdt_public_plan(model: PythonObject, fields: PythonObject, entry: EntryRef) raises -> MemberPlan:
    """The booster's member plan (kind 1) on the gbdt image `entry` names: the route (its mode, vendor and
    resident capability, read once here) and NEW's words, a config carrying the model's loss (the member's
    predicts read the loss and the model text; the fit's request is the door's own), no feature lists."""
    var nk = trees_keys()
    var vendor = entry_ref_vendor(entry)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = entry_ref_mode(entry)
    route.vendor = vendor
    route.entry = entry
    route.flags = GBDT_ROUTE_RESIDENT if xg_resident(entry) else 0
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_GBDT
    plan.kind = 1
    plan.route = route
    plan.member = member_resolve_family(MEMBER_FAMILY_GBDT, plan.route)
    var config = GbdtConfig()
    config.loss = String(py=_field(fields, model, nk[].k_loss, "loss"))
    var words: List[Float64] = [1.0]
    words.extend(gbdt_config_words(config))
    words.append(0.0)
    words.append(0.0)
    plan.params = words^
    return plan^


def gbdt_public_route(mut plan: MemberPlan, text: PythonObject, category_map: PythonObject,
    table: PythonObject) raises -> PythonObject:
    """The fitted model's part of the plan: the coded flag for a model with a category map, and on the host
    image (vendor 0) for a model with CTR records the CPU tree owner's forest host entry (`route.fourth`: the
    member's CPU CTR apply, the door's `host_tree_ctr_predict`, connected on first use as the door did).
    Returns the pins the hold's owner keeps: the table, the text and the map (their identities are the hold's
    keys) and the CPU tree owner's context when connected."""
    if category_map is not None:
        plan.route.flags |= GBDT_ROUTE_CODED
    if plan.route.vendor == 0 and gbdt_has_ctr(text):
        var host = gbdt_host_tree_context()
        plan.route.fourth = host_tree_key(host)
        plan.route.has_fourth = True
        return Python.tuple(table, text, category_map, host)
    return Python.tuple(table, text, category_map)


def gbdt_public_keep(model: PythonObject, plan: MemberPlan, state: Int, text: PythonObject,
    category_map: PythonObject, pins: PythonObject, table: PythonObject) raises -> PythonObject:
    """Hand `state` to `model`'s held owner, keyed by the text's and the map's identities (both pinned: THE
    OBJECT FORM's case (b), address 0 on both sides; wave 5 lane L3d) and by the table (plan key and context).
    Frees `state` when no owner could be made. Returns the owner.

    THE LENT TEXT (wave 7b TREE-D D1; gbdt/gbdt_member.mojo GB_FLAG_TEXT_LEND): first, while `state` is still
    this call's alone (not yet published, so no other thread reads its text), the state is lent the UTF-8
    bytes of `text` (the `model_` str the owner pins below for as long as it holds the state, the same bytes
    the state's text holds: the fit's PACK copied them into it, a miss imported them from it) and frees its
    own copy, so the model text lives once on the host, in the str, as with the old door. Per fit or miss:
    one UTF-8 address read (CPython caches it in the str; no copy for an ASCII model text) and one member
    call; nothing per predict."""
    var nbytes = 0
    var address = _text_span(text, nbytes)
    var lend = MemberCall(plan.route, state)
    lend.block = MEMBER_BLOCK_FAMILY
    lend.x = MemberMatrix(address, 1, nbytes, MEMBER_U8)
    lend.flags = GB_FLAG_TEXT_LEND
    try:
        _ = member_call(plan.member, MEMBER_OP_IMPORT, lend)
    except error:
        member_free(plan, lend)
        raise error^
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, table, table, pins, plan, state, List[Float64]())
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^
    var keys = List[Int](capacity=4)
    member_held_key(keys, text, 0)
    member_held_key(keys, category_map, 0)
    member_held_view_identify(owner, keys, List[Int]())
    return owner


def _is_multi_output(loss: PythonObject) raises -> Bool:
    return Bool(py=loss == PythonObject("MultiClass")) or Bool(py=loss == PythonObject("MultiClassOneVsAll"))


def _is_binary(loss: PythonObject) raises -> Bool:
    return Bool(py=loss == PythonObject("Logloss")) or Bool(py=loss == PythonObject("CrossEntropy"))


def _multi_output_symmetric(fields: PythonObject, model: PythonObject) raises -> Bool:
    """Whether a multi-output classifier grows symmetric trees: its
    `grow_policy` is 'SymmetricTree' or None. None (the default, "choose for
    me") resolves to a non-symmetric policy only with a split constraint
    (bindings/trees_public_gbdt_fit_door.mojo, `_grow_resolved`), and the
    split constraints are refused with every multi-output loss, so for these
    models None is SymmetricTree. One field read, as before."""
    var nk = trees_keys()
    var grow = _field(fields, model, nk[].k_grow_policy, "grow_policy")
    return grow is None or Bool(py=grow == PythonObject("SymmetricTree"))


# ------------------------------------------------------------- adapters


def _adapter_fitted(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_GBDTAdapter._check_fitted`: the fitted learner, or NotFittedError."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var learner = py_get(fields, nk[].k__learner_)
    var fitted = learner is not None and py_get(py_fields(learner), nk[].k_model_) is not None
    if not fitted:
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: " + String(py_type(model).__name__) + " is not fitted")
    return learner


# -------------------------------------------------------- tree metadata


def gbdt_tree_metadata_op(model: PythonObject, which: String, context: PythonObject) raises -> PythonObject:
    """`get_tree_leaf_counts` (uint32 per tree) / `get_leaf_values`
    (float64, tree-major then leaf-major) from the model text."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var text = _field(fields, model, nk[].k_model_, "model_")
    if text is None:
        raise Error("RuntimeError: mojolearn: tree inspection before fit()")
    var parsed = gbdt_tree_metadata(String(py_call(trees_builtins().str, text)))
    if which == "counts":
        var n = len(parsed.counts)
        var out = admitted_vector(n, "<u4", context)
        if n:
            unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=trees_address(out)),
                   src=parsed.counts.unsafe_ptr(), count=n)
            _ = out  # keep the Python object alive through the native call above
        return out
    var n = len(parsed.values)
    var out = admitted_vector(n, "<f8", context)
    if n:
        unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=trees_address(out)),
               src=parsed.values.unsafe_ptr(), count=n)
        _ = out  # keep the Python object alive through the native call above
    return out


# ------------------------------------------------- OrderedRMSE / FeatureFreq


def _is_bool(value: PythonObject) raises -> Bool:
    var t = py_type(value)
    return t is trees_builtins().bool or String(t.__name__) == "bool_"


def _isinstance(value: PythonObject, cls: PythonObject) raises -> Bool:
    return Bool(py=py_call(trees_builtins().isinstance, value, cls))


def _ordered_options(fields: PythonObject, model: PythonObject, context: PythonObject) raises:
    """`OrderedRMSE._ordered_options` over the stored settings."""
    var b = trees_builtins()
    var names: List[String] = ["n_estimators", "max_depth", "border_count"]
    var upper: List[Int] = [2147483647, 8, 255]
    var nk = trees_keys()
    for i in range(3):  # driver-loop: over fixed call structure, small-loop(names): the three integer settings
        var value = _field(fields, model, PythonObject(names[i]), names[i])
        var ok = not _is_bool(value) and _isinstance(value, py_item(context, nk[].k_trees_integral_type))
        if ok:
            ok = Bool(py=value >= PythonObject(1)) and Bool(py=value <= PythonObject(upper[i]))
        if not ok:
            raise Error("mojolearn: " + names[i] + " must be an integer in 1.." + String(upper[i]))
    var reals: List[String] = ["learning_rate", "l2_leaf_reg"]
    for i in range(2):  # driver-loop: over fixed call structure, small-loop(reals): the two real settings
        var value = _field(fields, model, PythonObject(reals[i]), reals[i])
        var positive = i == 0
        var ok = not _is_bool(value) and _isinstance(value, py_item(context, nk[].k_trees_real_type))
        if ok:
            var f = Float64(py=py_call_typed(b.float, value))
            ok = isfinite(f) and abs(f) <= 3.4028234663852886e+38 and f >= 0 and not (positive and Float32(f) <= 0)
        if not ok:
            raise Error("mojolearn: " + reals[i] + " must be finite float32 and "
                        + ("positive" if positive else "non-negative"))


def ordered_option_values(settings: PythonObject, context: PythonObject) raises:
    """`OrderedRMSE._ordered_options(n_estimators, max_depth, border_count,
    learning_rate, l2_leaf_reg)` over the constructor's arguments, in that
    order: the same checks and wording as `_ordered_options` above.
    DEVIATION 2336: `numbers.Real` is every Python and NumPy int and float;
    the float32 bound is the literal `np.finfo(np.float32).max`; the float32
    cast sends 1e-100 to 0.0, which is refused as non-positive."""
    var b = trees_builtins()
    var names: List[String] = ["n_estimators", "max_depth", "border_count"]
    var upper: List[Int] = [2147483647, 8, 255]
    var nk = trees_keys()
    for i in range(3):  # driver-loop: over fixed call structure, small-loop(names): the three integer settings
        var value = settings[i]
        var ok = not _is_bool(value) and _isinstance(value, py_item(context, nk[].k_trees_integral_type))
        if ok:
            ok = Bool(py=value >= PythonObject(1)) and Bool(py=value <= PythonObject(upper[i]))
        if not ok:
            raise Error("mojolearn: " + names[i] + " must be an integer in 1.." + String(upper[i]))
    var reals: List[String] = ["learning_rate", "l2_leaf_reg"]
    for i in range(2):  # driver-loop: over fixed call structure, small-loop(reals): the two real settings
        var value = settings[3 + i]
        var positive = i == 0
        var ok = not _is_bool(value) and _isinstance(value, py_item(context, nk[].k_trees_real_type))
        if ok:
            var f = Float64(py=py_call_typed(b.float, value))
            ok = isfinite(f) and abs(f) <= 3.4028234663852886e+38 and f >= 0 and not (positive and Float32(f) <= 0)
        if not ok:
            raise Error("mojolearn: " + reals[i] + " must be finite float32 and "
                        + ("positive" if positive else "non-negative"))


def _checked_weights(source: PythonObject, n: Int, wrap: Bool, context: PythonObject) raises -> AdmittedX:
    """The OrderedRMSE / FeatureFreq weight checks: one value per row,
    finite, non-negative, a positive sum."""
    var w: AdmittedX
    try:
        w = admit_f32(source, 1, "sample_weight", context, finite=False)
    except error:
        if wrap and _type_or_value(error):
            raise Error("mojolearn: sample_weight must have one value per row")
        raise error^
    if w.rows != n:
        raise Error("mojolearn: sample_weight must have one value per row")
    # THE ONE BODY of the weight checks (gbdt/trees_gbdt_fit_run.mojo `gbdt_weights_check`, lane mf-meta5).
    gbdt_weights_check(w.address, n)
    return w^


def _fitted_text(fields: PythonObject, model: PythonObject, n_features: Int, iteration: PythonObject) raises:
    var nk = trees_keys()
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(n_features))
    py_setitem(fields, nk[].k_approx_dim_, PythonObject(1))
    py_setitem(fields, nk[].k_n_classes_, PythonObject(None))
    py_setitem(fields, nk[].k_bias_, PythonObject(0.0))
    py_setitem(fields, nk[].k_best_iteration_, iteration)
    py_setitem(fields, nk[].k_stopped_early_, PythonObject(False))
    py_setitem(fields, nk[].k_loss_curve_, PythonObject(None))
    py_setitem(fields, nk[].k_test_loss_curve_, PythonObject(None))


struct GbdtTextFit(Movable):
    """An OrderedRMSE or two-level FeatureFreq fit as UNPACK leaves it. RUN
    (`xg_ordered_fit` / `xg_feature_freq_fit`, gbdt/fit_calls.mojo) reads
    the plain words only; the `held_*` fields own what the addresses point
    into until PACK returns.

    Fields:
        entry: the native entry of the gbdt image of the estimator's run
            context.
        x, y, weights: float32 blocks (X column-major); `weights` is y's
            address when `n_weights` is 0, as the entries always took it.
        extra, n_extra: the UInt32 permutation (one id per row) or the
            UInt32 source columns.
        n_estimators, max_depth, border_count: OrderedRMSE's settings.
        random_seed: FeatureFreq's `random_state`.
    """
    var entry: EntryRef
    var x: Int
    var y: Int
    var weights: Int
    var extra: Int
    var n_rows: Int
    var n_features: Int
    var n_weights: Int
    var n_extra: Int
    var n_estimators: Int
    var max_depth: Int
    var border_count: Int
    var learning_rate: Float64
    var l2_leaf_reg: Float64
    var random_seed: Int
    var held_x: AdmittedX
    var held_y: AdmittedX
    var held_weights: Optional[AdmittedX]
    var held_extra: PythonObject
    # OrderedRMSE (lane mf-hostent5): the uint32 order `gbdt_ordered_order` built (`extra` is its address).
    var held_order: List[UInt32]
    # The gbdt table of the run context (wave 4h: the member hold's plan key and context).
    var table: PythonObject

    def __init__(out self, entry: EntryRef, weights: Int, n_weights: Int, extra: Int, n_extra: Int,
                 var held_x: AdmittedX, var held_y: AdmittedX, var held_weights: Optional[AdmittedX],
                 held_extra: PythonObject):
        self.entry = entry
        self.x = held_x.address
        self.y = held_y.address
        self.weights = weights
        self.extra = extra
        self.n_rows = held_x.rows
        self.n_features = held_x.cols
        self.n_weights = n_weights
        self.n_extra = n_extra
        self.n_estimators = 0
        self.max_depth = 0
        self.border_count = 0
        self.learning_rate = 0.0
        self.l2_leaf_reg = 0.0
        self.random_seed = 0
        self.held_x = held_x^
        self.held_y = held_y^
        self.held_weights = held_weights^
        self.held_extra = held_extra
        self.held_order = List[UInt32]()
        self.table = PythonObject(None)


def _real_setting(fields: PythonObject, model: PythonObject, key: PythonObject, name: String) raises -> Float64:
    """`float(self.<name>)` of a stored setting."""
    return Float64(py=py_call_typed(trees_builtins().float, _field(fields, model, key, name)))


def ordered_rmse_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`OrderedRMSE.fit(X, y, permutation=, sample_weight=)`: UNPACK
    (`ordered_rmse_unpack`: every check in the former order and words), RUN
    (the fit in the gbdt image of the estimator's run context, through its
    native entry: plain words, no Python object), PACK (the model text and
    the fitted attributes). RUN and PACK are the Gbdt member's (wave 4h, `_text_fit_member`)."""
    var call = ordered_rmse_unpack(model, args, context)
    _text_fit_member(model, call, False, PythonObject(None), context)
    return model


def _text_fit_member(model: PythonObject, call: GbdtTextFit, feature_freq: Bool, iteration: PythonObject,
    context: PythonObject) raises:
    """RUN and PACK of an OrderedRMSE or FeatureFreq fit on the Gbdt member (wave 4h): NEW (the booster's public
    plan, `gbdt_public_plan`), FIT with GB_FLAG_TEXT_FIT_REQUEST (the member runs the door's former RUN on this
    request's words: `xg_ordered_fit` / `xg_feature_freq_fit`, then `xg_importances` on the fit's column-major
    X, as `_text_fit_importances` did; the GIL released around the call, as the door's entries released it),
    then PACK from the state's blocks (the model text, the door's `_fitted_text` attributes,
    `feature_importances_`) and the state handed to the model's
    held owner (keyed by the new `model_` str), so the next predict is a hit instead of an import. Per fit,
    against the door: one member NEW and FIT call, fifteen request words, three block exports; the model text is
    copied once into Python, as before."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var plan = gbdt_public_plan(model, fields, call.entry)
    var mcall = member_new(plan)
    var state = mcall.state
    var words = List[Int64](length=15, fill=0)
    words[0] = 1 if feature_freq else 0
    words[1] = Int64(call.x)
    words[2] = Int64(call.y)
    words[3] = Int64(call.weights)
    words[4] = Int64(call.extra)
    words[5] = Int64(call.n_rows)
    words[6] = Int64(call.n_features)
    words[7] = Int64(call.n_weights)
    words[8] = Int64(call.n_extra)
    words[9] = Int64(call.n_estimators)
    words[10] = Int64(call.max_depth)
    words[11] = Int64(call.border_count)
    words[12] = Int64(call.random_seed)
    words[13] = bitcast[DType.int64](call.learning_rate)
    words[14] = bitcast[DType.int64](call.l2_leaf_reg)
    mcall.dst = MemberMatrix(Int(words.unsafe_ptr()), 1, 15, MEMBER_I64)
    mcall.flags = GB_FLAG_TEXT_FIT_REQUEST
    var text: PythonObject
    var pins: PythonObject
    try:
        # THE GIL (audit w7 R1-TREE): the door's `xg_ordered_fit` / `xg_feature_freq_fit` / `xg_importances` ran
        # with the GIL released by the gbdt entry (`gbdt_entry_releases`); the member marks its entry GIL-free
        # (`_fit_text_request`), so the release is here, around the GIL-free member call, as `gbdt_fit_member`.
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, mcall)
        _ = len(words)  # read through its address by the fit above (`call` keeps the request's buffers alive)
        var scalars = _text_export(plan, state, MEMBER_BLOCK_SCALARS)
        var nbytes = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)[7])
        # The text's own bytes (MEMBER_EXPORT_BYTES: no int32 copy of the text in the state).
        var block = _text_export(plan, state, MEMBER_BLOCK_FAMILY, MEMBER_EXPORT_BYTES)
        var view = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=block.data), length=nbytes)
        text = PythonObject(StringSlice(unsafe_from_utf8=view))
        py_setitem(fields, nk[].k_model_, text)
        _fitted_text(fields, model, call.n_features, iteration)
        var imp = _text_export(plan, state, MEMBER_BLOCK_FEATURE_IMPORTANCES)
        var n = imp.rows * imp.cols
        var importances = List[Float32](length=n, fill=Float32(0.0))
        if n > 0:
            unsafe_memcpy(dest=importances.unsafe_ptr(),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=imp.data), count=n)
        gbdt_importances_store(fields, importances, context)
        pins = gbdt_public_route(plan, text, PythonObject(None), call.table)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        member_free(plan, mcall)
        raise error^
    _ = gbdt_public_keep(model, plan, state, text, PythonObject(None), pins, call.table)


def _text_export(plan: MemberPlan, state: Int, block: Int, flags: Int = 0) raises -> MemberMatrix:
    var call = MemberCall(plan.route, state)
    call.block = block
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def ordered_rmse_unpack(model: PythonObject, args: PythonObject, context: PythonObject) raises -> GbdtTextFit:
    """UNPACK of `OrderedRMSE.fit`: the settings, X, y, the permutation and
    the weights admitted and checked, the request's plain words."""
    var b = trees_builtins()
    var fields = py_fields(model)
    _ordered_options(fields, model, context)
    var x = admit_f32(args[0], 2, "X", context, order="F", finite=False)
    var n = x.rows
    # THE ONE BODY of the X checks (gbdt/trees_gbdt_fit_run.mojo, lane mf-hostent5): the member's kind runs it.
    gbdt_ordered_rows_check(x.address, n, x.cols)
    _ = x  # keep the Python object alive through the native calls above
    var y: AdmittedX
    try:
        y = admit_f32(args[1], 1, "y", context, finite=False)
    except error:
        if _type_or_value(error):
            raise Error("mojolearn: y must be one-dimensional with one value per row")
        raise error^
    if y.rows != n:
        raise Error("mojolearn: y must be one-dimensional with one value per row")
    gbdt_ordered_target_check(y.address, n)
    var nk = trees_keys()
    var order64 = ordered_permutation_ids(args[2], context)
    var m = Int(py=order64.size)
    var ids = trees_address(order64)
    # THE ONE BODY of the bijection check and the uint32 cast (the member's kind runs it too); the GIL is
    # released around it as it was around the index helper it replaces.
    var order = List[UInt32]()
    var refused = False
    try:
        with GILReleased(Python()):
            try:
                order = gbdt_ordered_order(ids, m, n)
            except:
                refused = True
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = order64
        _ = x
        raise released_error^
    _ = order64  # keep the Python object alive through the native call above
    if refused:
        raise Error(GBDT_ORDERED_BIJECTION)
    var w_addr = y.address
    var n_weights = 0
    var weights: Optional[AdmittedX] = None
    if args[3] is not None:
        weights = _checked_weights(args[3], n, True, context)
        w_addr = weights.value().address
        n_weights = n
    var table = gbdt_table(fields, context)
    var entry = gbdt_entry_of(table)
    var n_estimators = _int(_field(fields, model, nk[].k_n_estimators, "n_estimators"))
    var max_depth = _int(_field(fields, model, nk[].k_max_depth, "max_depth"))
    var border_count = _int(_field(fields, model, nk[].k_border_count, "border_count"))
    var learning_rate = _real_setting(fields, model, nk[].k_learning_rate, "learning_rate")
    var l2_leaf_reg = _real_setting(fields, model, nk[].k_l2_leaf_reg, "l2_leaf_reg")
    # x, y (the float32 target copy the fit reads), the weights and the
    # UInt32 order stay alive in the request until PACK returns.
    var call = GbdtTextFit(entry, w_addr, n_weights, 0, n, x^, y^, weights^, PythonObject(None))
    call.held_order = order^
    call.table = table
    call.extra = Int(call.held_order.unsafe_ptr())
    call.n_estimators = n_estimators
    call.max_depth = max_depth
    call.border_count = border_count
    call.learning_rate = learning_rate
    call.l2_leaf_reg = l2_leaf_reg
    return call^


def ordered_permutation_ids(permutation: PythonObject, context: PythonObject) raises -> PythonObject:
    """UNPACK of OrderedRMSE's `permutation` (the door's and the Gbdt member boundary's one admission, lane
    mf-hostent5): its element type checks in the door's order and words, then the C-order int64 vector
    (`trees_view_i64`). The bijection over the fit's rows is checked by `gbdt_ordered_order` (one body)."""
    var b = trees_builtins()
    var bijection = String(GBDT_ORDERED_BIJECTION)
    var nk = trees_keys()
    if py_type(permutation) is b.list or py_type(permutation) is b.tuple:
        # An exact int is integral and not a bool: only other items take the
        # isinstance checks (lane perf-trees-owed; the connected integral
        # type was also looked up in the context once per item).
        var int_t = b.int
        var integral = py_item(context, nk[].k_trees_integral_type)
        for i in range(len(permutation)):  # cpu-route: user permutation Python list type check [py-data-loop]
            var v = permutation[i]
            if py_type(v) is int_t:
                continue
            if _is_bool(v) or not _isinstance(v, integral):
                raise Error(bijection)
    elif py_type(permutation) is py_item(context, nk[].k_array_class):
        var letter = String(String(permutation.dtype)[byte=1:2])
        if letter != "i" and letter != "u":
            raise Error(bijection)
    else:
        # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
        var view = Optional[PythonObject]()
        try:
            view = py_present(py_call(b.memoryview, permutation))
        except:
            view = Optional[PythonObject]()
        if Bool(view):
            var fmt = String(view.value().format)
            var code = String(fmt[byte=fmt.byte_length() - 1:fmt.byte_length()])
            if code == "?" or code == "f" or code == "d" or code == "e" or code == "O":
                raise Error(bijection)
    try:
        return trees_view_i64(permutation, context)
    except error:
        if _type_or_value(error) or String(error).startswith("OverflowError:"):
            raise Error(bijection)
        raise error^


def trees_view_i64(source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_buffer.as_i64_c(source, ndim=1, name="permutation")`: a C-order
    int64 vector (the input itself, or one converted copy)."""
    var b = trees_builtins()
    var prepared = source
    if py_type(source) is b.range:
        # `_materialize` lists a range's ints (a C iteration).
        prepared = py_call(b.list, source)
    # The one integer admission (admit_ids: a TypeError for a float or
    # text input, which the caller refuses as a non-bijection).
    return admit_ids(prepared, "permutation", context)


def _source_columns(sources: PythonObject) raises -> List[Int]:
    """UNPACK of `sources`: the named source columns as native ints, read
    once; every check of them runs on this list."""
    var cols = List[Int](capacity=len(sources))
    for i in range(len(sources)):  # driver-loop: over the named source columns, unpacked once
        cols.append(_int(sources[i]))
    return cols^


def feature_freq_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`ExperimentalTwoLevelFeatureFreq.fit(X, y, sample_weight=)`: UNPACK
    (`feature_freq_unpack`), RUN (the fit in the gbdt image of the
    estimator's run context, through its native entry), PACK (the model
    text and the fitted attributes)."""
    var call = feature_freq_unpack(model, args, context)
    _text_fit_member(model, call, True, PythonObject(0), context)
    return model


def feature_freq_unpack(model: PythonObject, args: PythonObject, context: PythonObject) raises -> GbdtTextFit:
    """UNPACK of the FeatureFreq fit: reads X, `sources`, y and
    sample_weight into native values; every admission check after it runs
    on those typed values (column numbers, pointers and `HpStat` answers),
    never on Python objects."""
    var fields = py_fields(model)
    var x = admit_f32(args[0], 2, "X", context, order="F", finite=False)
    var n = x.rows
    var d = x.cols
    var nk = trees_keys()
    var sources = List[Int]()
    if n > 0 and d >= 2:
        sources = _source_columns(_field(fields, model, nk[].k_sources, "sources"))
    # THE ONE BODY of the X checks (lane mf-meta5; gbdt/trees_gbdt_fit_run.mojo
    # `gbdt_feature_freq_check`, which the member's fit runs too): in this
    # door's order and words, over the column-major X, every column scanned on
    # the host workers.
    gbdt_feature_freq_check(x.address, n, d, sources)
    _ = x  # keep the Python object alive through the native check above
    var y = admit_f32(args[1], 1, "y", context, finite=False)
    if y.rows != n or not trees_finite_f32(y.address, n):
        raise Error("mojolearn: y must be finite with one value per row")
    _ = y  # keep the Python object alive through the native calls above
    var w_addr = y.address
    _ = y  # keep the Python object alive through the native call above
    var n_weights = 0
    var weights: Optional[AdmittedX] = None
    if args[2] is not None:
        weights = _checked_weights(args[2], n, False, context)
        w_addr = weights.value().address
        _ = y  # keep the Python object alive through the native call above
        n_weights = n
    var k = len(sources)
    var source_array = admitted_vector(k, "<u4", context)
    var sp = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=trees_address(source_array))
    _ = source_array  # keep the Python object alive through the native call above
    for i in range(k):  # driver-loop: over the named source columns
        sp[i] = UInt32(sources[i])
        _ = source_array  # keep the Python object alive through the native call above
    var table = gbdt_table(fields, context)
    var entry = gbdt_entry_of(table)
    var learning_rate = _real_setting(fields, model, nk[].k_learning_rate, "learning_rate")
    var l2_leaf_reg = _real_setting(fields, model, nk[].k_l2_leaf_reg, "l2_leaf_reg")
    var random_seed = _int(_field(fields, model, nk[].k_random_state, "random_state"))
    # x, y, the weights and the UInt32 source columns stay alive in the
    # request until PACK returns.
    var call = GbdtTextFit(entry, w_addr, n_weights, trees_address(source_array), k, x^, y^, weights^, source_array)
    call.learning_rate = learning_rate
    call.l2_leaf_reg = l2_leaf_reg
    call.random_seed = random_seed
    call.table = table
    return call^
