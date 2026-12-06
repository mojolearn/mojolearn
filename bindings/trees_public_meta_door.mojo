# SPDX-License-Identifier: Apache-2.0
# The meta-estimators' public operations in one native call each:
# VotingClassifier/VotingRegressor, StackingClassifier/StackingRegressor,
# MultiOutputRegressor/MultiOutputClassifier, OneVsRestClassifier and
# CalibratedClassifierCV (bindings/mojolearn/_expansion_trees.py). This is the
# Python orchestration those methods ran, step for step: the parameter checks
# with their wording, the member clones, the cv folds, the x_trees glue
# kernels in the same order with the same arguments, and the fitted state.
#
# Members are exact built-in mojolearn estimators with connected ABI plans.
# Clone, fit and prediction call those compiled operations directly; Python
# methods, constructors, property hooks and custom splitters never execute.
#
# Round trips removed against the Python path: X is converted to float32
# once per operation and handed to every member; the fold rows are copied
# out of the one device fold buffer as int32 Arrays (no memoryview list).
#
# CalibratedClassifierCV(GaussianNB) no longer takes the x_prep one-program
# fit (MOJOLEARN_CALIB_GNB_FOLDS, FAST + Apple only): that program was
# assembled by the prep family's Python program builder, so the native
# driver takes the reference route (one GaussianNB fit per fold through its
# native entry, the same calibrators). IDENTICAL never took it; the x_prep
# kernels stay in place for the prep family.
from std.python import Python, PythonObject
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_setattr, py_fields
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.py_attr import py_attr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_typed_call import py_call_typed
from bindings.classical_arrays_door import classical_wrap_array, _store_code
from bindings.py_admitted_registry import (
    admitted_scope_begin, admitted_scope_end, admitted_scope_open, admitted_hold, admitted_hold_deferred,
    admitted_hold_rows_of, admitted_is_held,
)
from bindings.py_admitted_registry import admitted_held_index
from bindings.admitted_meta_scope_unpack import admitted_held_verify
from core.trees_public_inputs_run import trees_finite_f32
from core.admitted_refusals import admitted_finite_refuse
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.family_common_pack import family_call
from bindings.trees_public_inputs_door import (
    TreesLabels,
    trees_builtins,
    trees_table,
    trees_entry,
    trees_reshape,
    trees_address,
    trees_itemsize,
    trees_encode_labels,
    trees_decode_labels,
    trees_cast,
)
from bindings.admitted_input_run import AdmittedXView
from bindings.admitted_input_unpack import (
    AdmittedX, admit_f32, admit_weight_words, admit_ids, admitted_words, admitted_array, admitted_vector,
    admit_c_view, admitted_dtype, admitted_unfilled,
)
from bindings.classical_arrays_door import classical_address
# TOMBSTONE: TreesView / _view_of_array / trees_view / trees_check_rank / trees_f32 / trees_check_sample_weight / trees_all_finite / trees_vector / trees_empty uses and _place_view (the trees admission aliases; internal Arrays are read as themselves) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
from xtrees.trees_meta_run import CalibratedProgram, meta_binary_column_check
from xtrees.trees_forest_run import trees_check_features
from bindings.trees_public_forest_door import (
    _check_mode,
    _repr,
    _str,
    _truthy,
    _is_bool,
    _is_integral,
    forest_kind,
)
from xtrees.trees_forest_run import (
    _refuse,
    _classifier,
)
from bindings.trees_public_boost_common_door import _mode, _xt, _xr, _x_f32, _argmax
from bindings.trees_public_boost_door import (
    _as_array, _arange, _class_major, _gather,
    _member_codes,
)
from bindings.trees_public_score_door import trees_r2, trees_class_codes
from bindings.classical_labels_door import labels_accuracy, _classification_encoded as score_classification_encoded
from bindings.member_set_door import (
    MemberSet, member_set_admit_or_raise, member_set_own_block, member_set_run, member_set_pack, member_set_release,
    member_set_notices, member_set_reads_given, member_set_given, member_set_refusal,
    member_set_resident, member_set_resident_inputs, member_set_pins_return,
)
from bindings.member_given_y_unpack import member_given_y
from core.member_unit_classes import member_unit_classes, member_unit_recode
from core.member_abi import (
    MemberMatrix, MEMBER_F64,
    MEMBER_F32, MEMBER_I32, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION,
    MEMBER_CAN_DECISION, MEMBER_CAN_PREDICT_PROBA, member_kind_capabilities,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE,
)
from core.member_abi import MEMBER_CAN_SAMPLE_WEIGHT
from bindings.member_scope_door import member_pin_take, member_pin_return, member_scope_word
from xtrees.trees_calibrated_fit_run import cal_fold_place, meta_cal_place_scores, cal_cv_check, CAL_LOO_WORDS
from bindings.msel_split_spec_unpack import msel_cv_fold_words
from bindings.member_set_door import (
    member_set_tests, member_held_open, member_held_run, member_held_close, MemberHeldCall,
)
from xtrees.trees_meta_vote_run import (
    VoteMember, VoteRows, VOTE_ALL_ANSWERED,
    ovr_assemble_run, ovr_binary_proba_run, multioutput_codes_run, multioutput_proba_run, stack_place_run,
    STACK_PREDICT, STACK_PROBA, STACK_DECISION,
    # nn-integrate (compile fix): lane bm-meta-3's calibrated predict RUN names, used below and never imported
    CalPair, CalFit, calibrated_proba_run,
)
# Lane FW-ENS (wave 6): the door's own arithmetic, moved unchanged into a Python-free run file.
from core.ensemble_meta_run import meta_vote_dispatch, meta_f64_zero, META_VOTE_REGRESS, meta_given_rows
from core.ensemble_meta_run import meta_cal_apply_one, meta_cal_finish
from bindings.prep_native_estimator_door import (
    prep_estimator_admit, prep_estimator_clone, prep_estimator_call, prep_estimator_has,
    prep_estimator_plan, prep_native_context, prep_native_split, prep_estimator_predict_internal,
)
from bindings.classical_labels_door import _label_list, classical_score_from_codes
from bindings.member_owner_unpack import member_mark
from bindings.trees_meta_device_door import meta_members_device, meta_member_device_set, meta_device_origin
from bindings.member_xneighbors_boundary_door import xneighbors_kind_reads_marker, xneighbors_marker_index
from core.ensemble_member import META_CAL_BINARY_MARKER_WORDS
from bindings.p3_labels_metrics_native_door import p3_interleave_columns
from bindings.metrics_cls_native_unpack import metrics_cls_operation
from core.operation_names_mcls import MCLS_OPN_FAMILY_MCLS_R2
from bindings.classifier_public_lifecycle_door import classifier_label_list
from bindings.classical_pandas_door import native_pandas_exact
from bindings.native_unit_threads_unpack import native_unit_jobs, native_unit_device_workers
from bindings.device_rows_door import DoorRows, door_is_device_rows
from xtrees.meta_fold_rows import meta_rows_index, meta_rows_compose, meta_rows_take_u32
from std.python._cpython import GILReleased
from std.ffi import c_int, external_call
from bindings.native_array_storage_door import native_array_from_values
from bindings.msel_inputs_unpack import msel_admit, msel_input_count
from bindings.trees_meta_admission_door import meta_admit_configuration
# THE META ROUTE (lane typed-core-L7, wave 4h).
from bindings.member_boundary_door import member_admit_labeled
from bindings.member_owner_unpack import MemberOwner, member_labels_hold
from bindings.member_held_door import member_held_adopt
from bindings.member_ensemble_boundary_door import ensemble_member_pack_leaves, MetaPackLeaves
from bindings.member_ensemble_boundary_door import META_PUBLIC_UNITS, META_PUBLIC_RIDGE
from bindings.member_ensemble_boundary_door import META_PUBLIC_UNITS_WEIGHTED
from core.ensemble_member import META_BLOCK_NESTED, META_EXPORT_RELEASE, meta_nonfinite_member
from core.ensemble_member import META_CAL_NO_SCORES, meta_state_fail_notices
from core.ensemble_member import MetaMultiRidge, META_MULTI_RIDGE_FIT, meta_ridge_store_take
from core.ensemble_member import MetaMultiHeld, META_MULTI_HELD_FIT
from core.ensemble_member import MetaStackFit, META_STACK_FOLDS_FIT, META_VOTE_REFS_FIT
from core.member_set_run import MemberGilHooks
from bindings.py_cpython_table import cpython_table
from bindings.member_fit_notices_pack import member_fit_notices_raise
from core.member_abi import (
    MemberCall, member_new, member_call, member_free, MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_OP_CAPABILITIES,
    MEMBER_X_UNTESTED, MEMBER_Y_UNTESTED, MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_Y_COLUMNS, MEMBER_READS_Y_GIVEN,
)
from core.member_families import MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES
from bindings.trees_staged_input_door import trees_stage_members, trees_stage_wanted, trees_stage_tables, trees_unstage
from bindings.trees_side_records_unpack import trees_side_get, trees_side_put
from bindings.base_helpers_key_unpack import base_helpers_key
from bindings.base_helpers_released_unpack import (
    base_check_indices_i64, base_bincount_i64, base_reduce_stat_int, base_equal_elements,
)
from core.linear_entry_table import LinearEntryKey
from core.entry_table import EntryRef
from xtrees.linear_multi_calls import ridge_multi_ref, ridge_multi_available, rm_predict, rm_predict_slot
from core.entry_table import entry_ref_word
from core.arena_cache_run import arena_cache_free
# Lane ENS2 (wave 6, item 2b): the resident scope's two operations called in the cache door directly (`_cal_scope_op`).
from bindings.arena_cache_release_door import arena_cache_release_operation
from bindings.arena_resident_native_door import arena_rows_error_raise
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_connect_factory_once,
)
from x_prep.transport_abi import XP_TRANSPORT_ABI, XP_OP_COUNT
from xtrees.glue_calls import (
    xt_accumulate, xt_scatter, xt_device_folds, xt_transpose_f64,
    xt_stack_w64, xt_rows_any_unset, xt_indicator_codes, xt_binary_proba, xt_normalize_rows,
    xt_ovr_assemble, xt_calibrated_proba, xt_scale,
)
from bindings.trees_keys_unpack import trees_keys
# Lane mf-refuse5: the constructor refusals, ONE body with the META kind's admission.
from bindings.trees_meta_validate_unpack import (
    meta_jobs as _jobs,
    meta_cv_value as _cv_value,
    meta_stacking_validate as _stacking_validate,
    meta_calibrated_validate as _calibrated_validate,
    meta_voting_validate,
    meta_voting_weights,
    MetaActive as Active,
    meta_active as _active,
)
from bindings.py_balanced import py_item


comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
# TOMBSTONE: MOJOLEARN_CALIB_FAST_HOST_FOLDS (NOISE: NV L40S 4 cells, median 1.00, 0.97..1.04) deleted 2026-11-24 by lane/ab-outcome-3 (o3-trees); code recoverable at c23cb55fda.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CALIB_FAST_HOST_FOLDS.ab-outcome-3.patch
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


# ------------------------------------------------------------- utilities


comptime _META_KIND_SLOT = "trees_meta_kind_v1"


# ------------------------------------------------------------ member calls
# THE member call of the meta door (lane dw-trees-boost, 2026-11-21). A member
# of a meta-estimator is an estimator of any connected family: its fit and
# its predictions are that family's public operations, reached through the
# preprocessing door's estimator call. Every such call of this file passes
# through `meta_member_call` (21 sites: 17 method calls, 4 internal float32
# predicts), so the one shared member interface (core/, the shared-files
# lane: a member's device, its run context and its typed operations) replaces
# these three bodies and nothing else here. Until it exists a member runs
# where ITS OWN stored `device` says, which is why no meta class carries the
# `_mojolearn_device` marker: a device="cpu" meta-estimator must not report
# cpu while its members run on the GPU.
# Nothing is added to a call: each overload is the former call expression.


@always_inline
def meta_member_call(member: PythonObject, method: String, args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    """`member.<method>(*args)` of a connected estimator."""
    return prep_estimator_call(member, method, args, context)


@always_inline
def meta_member_call(member: PythonObject, method: String, args: PythonObject, context: PythonObject,
                     keywords: PythonObject) raises -> PythonObject:
    """`member.<method>(*args, **keywords)` (the member fits)."""
    return prep_estimator_call(member, method, args, context, keywords)


@always_inline
def meta_member_call(member: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A regressor member's internal float32 predict
    (`prep_estimator_predict_internal`)."""
    return prep_estimator_predict_internal(member, args, context)


def meta_kind(model: PythonObject, context: PythonObject) raises -> String:
    """The connected meta schema of the model's class (or an ancestor).
    Once per class (lane ne2-b-members, N072; the forest_kind scheme): every
    public call walked the class ancestry with one table probe per ancestor.
    The record, kept weakly on the class in the native side table, holds the
    connected table, the class's `__mro__` tuple and the answer; a
    reconnection (a new table) or a `__bases__` assignment (a new `__mro__`
    tuple) walks again."""
    var b = trees_builtins()
    var nk = trees_keys()
    var table = py_item(context, nk[].k_trees_meta_classes)
    var cls = py_type(model)
    var mro = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    var held = trees_side_get(_META_KIND_SLOT, cls)
    if held is not None and held[0] is table and held[1] is mro:
        return String(held[2])
    for i in range(len(mro)):  # driver-loop: over the class ancestry metadata
        var kind = py_get(table, mro[i])
        if kind is not None:
            _ = trees_side_put(_META_KIND_SLOT, cls, Python.tuple(table, mro, kind))
            return String(kind)
    raise Error("TypeError: the native meta-estimator owner requires a connected meta-estimator class")


def _attr(owner: PythonObject, key: PythonObject, default: PythonObject) raises -> PythonObject:
    """`getattr(owner, name, default)` with the held key of the name
    (`nk[].k_<name>`; lane bw3-trees: a str was built from the name per call)."""
    return py_call(trees_builtins().getattr, owner, key, default)


def _has(owner: PythonObject, key: PythonObject) raises -> Bool:
    """`hasattr(owner, name)` with the held key of the name."""
    return Bool(py=py_call(trees_builtins().hasattr, owner, key))


def _call_kw(callable: PythonObject, args: PythonObject, kwargs: PythonObject) raises -> PythonObject:
    """`callable(*args, **kwargs)` of a Python tuple and dict, borrowing both."""
    ref cpy = Python().cpython()
    var result = cpy.PyObject_Call(callable._obj_ptr, args._obj_ptr, kwargs._obj_ptr)
    if not result:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=result)


def _owner(model: PythonObject) raises -> String:
    return String(py_type(model).__name__)


def _copy_block(array: PythonObject, start: Int, stop: Int, typestr: String, context: PythonObject) raises -> PythonObject:
    """`array[start:stop]` of a flat Array as a new Array: one block copy in C from the source's address.
    TFIX2-TREES (2026-12-05): it read `memoryview(array._store)`, and a read-only view of a member state's block
    has no `_store` (a forest's five model arrays since wave 4d, 7b019d6288: a Bagging-as-one-forest's
    `estimators_` refused "memoryview: a bytes-like object is required, not 'NoneType'"). The address reads a
    stored Array and a view alike; the copy is one memcpy into an unfilled Array (it was a memoryview slice, a
    `tobytes` copy and a `frombytes` copy)."""
    var item = trees_itemsize(typestr)
    var count = stop - start
    var shape = List[Int](length=1, fill=count)
    var block = admitted_unfilled(shape, typestr, context)
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=block.addr),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=trees_address(array) + start * item),
                      count=count * item)
    _ = array  # the source words stay alive through the copy above
    return block.keep


def _f64_word(array: PythonObject, index: Int) raises -> Float64:
    return _F64P(unsafe_from_address=trees_address(array))[index]


def _x_array(X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`as_f32_c(X, ndim=2, name="X")` as the Array the members read. Inside
    the operation's hold scope (meta_admitted_operation) the matrix is held
    once with its finite test deferred (bindings/py_admitted_registry.mojo
    `admitted_hold_deferred`): every member door reads it as admitted, with
    no second view or check; a door that tests in its kernel entry scans
    nothing, and the first door that needs a host verdict scans X once for
    the whole call (admitted_held_verify records it)."""
    if admitted_is_held(X):
        return X
    var m = _x_f32(X, context)
    # fb-boost-copy (2026-11-17): `_as_array` is now the zero-copy view this
    # door's `_x_view_array` (fb-infer/C, deleted) built; one helper for both doors.
    var Xa = _as_array(m, Python.tuple(m.rows, m.cols), context)
    _hold_deferred(Xa)
    return Xa


def _hold_deferred(Xa: PythonObject) raises:
    """Hold the float32 C-order Array `Xa` for the members with its finite
    test deferred (lane s2's form, as model selection holds its X).
    fb12-rows (2026-11-17): this scanned X on the host before every
    meta-estimator fit and prediction (`trees_finite_f32`, one pass over X
    per call that 0.8.55 never made) and held only a finite X; a member that
    tests the words it uploads (Ridge / LinearRegression predict,
    providers/python/linear_predict_boundary_unpack.mojo) then paid that
    pass for nothing. Now a deferring door reads X untested, a door that
    needs a host verdict proves it once for the whole call (and for every
    fold held as rows of X), and a non-finite X is refused by the first
    member door, in its own words, as before. The scan cost is per word, so
    the saving holds for every shape."""
    if not admitted_scope_open() or admitted_is_held(Xa):
        return
    var rows = _rows(Xa)
    var cols = _cols(Xa)
    if rows < 1 or cols < 1:
        return
    admitted_hold_deferred(Xa, trees_address(Xa), rows, cols, PythonObject(None))


def _rows(array: PythonObject) raises -> Int:
    return Int(py=array.shape[0])


def _cols(array: PythonObject) raises -> Int:
    return Int(py=array.shape[1])


def _i32_vec(value: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`as_i32_c(value, ndim=1, name=name)` of a member's predicted codes."""
    var view = admit_c_view(value, name, context)
    if Int(py=view.ndim) != 1:
        raise Error("mojolearn: " + name + " must be 1-D, got " + String(Int(py=view.ndim)) + "-D")
    var n = Int(py=view.shape[0])
    var out = admitted_vector(n, "<i4", context)
    trees_cast(Int(py=classical_address(view)), admitted_dtype(view, context), trees_address(out), "<i4", n, context)
    _ = out  # keep the Python object alive through the native call above
    _ = view  # keep the Python object alive through the native call above
    _ = view^
    return out


def _f32_array(value: PythonObject, ndim: Int, name: String, context: PythonObject) raises -> PythonObject:
    """`as_f32_c(value, ndim=ndim, name=name)` as an Array."""
    var m = admit_f32(value, ndim, name, context, finite=False)
    var shape = Python.tuple(m.rows, m.cols) if ndim == 2 else Python.tuple(m.rows)
    return _as_array(m, shape, context)


def _out2d(x: PythonObject, n: Int, context: PythonObject) raises -> AdmittedX:
    """`_trees_output_2d(x, n)`: a member's output as a float32 (n, c) block
    (a 1-D output is c = 1)."""
    var nk = trees_keys()
    var shape = _attr(x, nk[].k_shape, Python.tuple())
    if len(shape) == 2:
        return admit_f32(x, 2, "output", context, finite=False)
    var v = admit_f32(x, 1, "output", context, finite=False)
    if v.rows != n:
        raise Error("cannot reshape Array of size " + String(v.rows) + " into shape (" + String(n) + ", 1)")
    var _keep_ret_v = admitted_words(v.array, v.address, n, 1)
    _ = v  # keep the Python object alive through the native call above
    return _keep_ret_v^


def _int_list(values: PythonObject) raises -> PythonObject:
    return py_call(trees_builtins().list, py_call(trees_builtins().map, trees_builtins().int, values))


def _codes_array(var values: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Array.from_list([int(c) for c in values], "<i4")`."""
    var b = trees_builtins()
    # A fitted native classifier may expose ClassLabels. Read its verified
    # list storage instead of asking it for a buffer or invoking list hooks.
    values = classifier_label_list(values, context)
    var listed = values if py_type(values) is b.list or py_type(values) is b.tuple else _label_list(values, context)
    var nk = trees_keys()
    var store = py_call(py_item(context, nk[].k_array_type), PythonObject("i"), _int_list(listed))
    return classical_wrap_array(store, Python.tuple(len(store)), "<i4", "C", context)


comptime _MEMBER_CODES_SLOT = "trees_meta_member_codes_v1"


def _member_class_codes(member: PythonObject, context: PythonObject) raises -> PythonObject:
    """`(classes_, listed classes, int32 code Array, index of 1 or -1,
    classes are 0..k-1)` of a
    fitted member, kept per member in the native side table (lane
    perf2-trees, 2026-11-06: every soft-vote, stacking, multi-output and
    calibrated predict rebuilt the int32 Array, one `int()` per class plus an
    `array('i')`, for every member on every call). The record is reused while
    the member's `classes_` is the recorded object and its listed labels are
    the recorded objects one by one (identity only), so a refit, a replaced
    or an in-place edited `classes_` rebuilds it. The Array is only read by
    the glue kernels (`x_trees_accumulate_cols`, the calibrated fusion), never
    written. Same values as before: no bits change."""
    var b = trees_builtins()
    var nk = trees_keys()
    var classes = _attr(member, nk[].k_classes_, PythonObject(None))
    var values = classifier_label_list(classes, context)
    var listed = values if py_type(values) is b.list or py_type(values) is b.tuple else _label_list(values, context)
    var held = trees_side_get(_MEMBER_CODES_SLOT, member)
    if held is not None and held[0] is classes and len(held[1]) == len(listed):
        var same = True
        for i in range(len(listed)):  # driver-loop: over the member's fitted classes (identity only)
            if not (held[1][i] is listed[i]):
                same = False
                break
        if same:
            return held
    var subs = _int_list(listed)
    var store = py_call(py_item(context, nk[].k_array_type), PythonObject("i"), subs)
    var array = classical_wrap_array(store, Python.tuple(len(store)), "<i4", "C", context)
    var at = -1
    for i in range(len(subs)):  # driver-loop: over the member's fitted classes
        if Int(py=subs[i]) == 1:
            at = i
            break
    # [4]: the classes are 0 .. k-1 in order (a member's code is the
    # ensemble's code).
    var identity = True
    for i in range(len(subs)):  # driver-loop: over the member's fitted classes
        if Int(py=subs[i]) != i:
            identity = False
            break
    var record = Python.tuple(classes, py_call(b.list, listed), array, PythonObject(at), PythonObject(identity))
    _ = trees_side_put(_MEMBER_CODES_SLOT, member, record)
    return record


def _sub_cols(member: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_trees_sub_cols`: a member's classes (the ensemble's codes) as int32."""
    return _member_class_codes(member, context)[2]


def _index_of_one(member: PythonObject, context: PythonObject) raises -> Int:
    """`[int(c) for c in member.classes_].index(1)`, or -1 when 1 is absent."""
    return Int(py=_member_class_codes(member, context)[3])


def _one_col(xt: PythonObject, p: AdmittedXView, j: Int, context: PythonObject) raises -> PythonObject:
    """Column j of a float32 (n, c) block as an (n, 1) Array (`_gather`)."""
    var rows = _arange(xt, p.rows, context)
    var col = _codes_array(Python.list(PythonObject(j)), context)
    return _gather(xt, p.address, p.rows, p.cols, rows, col, context)


# ------------------------------------------------------------- x_trees glue


# REMOVED (audit A7, wave 5; dead code, no caller in any .mojo or .py file): `_acc_cols_w`, `_predict32`,
# `_has_buffer` (the voting / multi-output door routes that called them were replaced by their native RUNs);
# recoverable at e6c31eb7bc.


def _acc_w(xt: PythonObject, acc: PythonObject, x: PythonObject, n: Int, weight: Float64,
           context: PythonObject) raises:
    var xa = admit_f32(x, 1, "sub-estimator output", context, finite=False)
    var glue = _xr(xt)
    _ = xt_accumulate(glue, trees_address(acc), xa.address, n, weight)
    _ = xa  # keep the Python object alive through the native call above
    _ = xa^


def _place(xt: PythonObject, dst: PythonObject, n_rows: Int, n_cols: Int, blk: AdmittedXView, rows: PythonObject,
           col0: Int) raises -> Int:
    """`_TreesWrapperBase._place`: the block's columns into dst (an Array)
    at col0, at the rows of `rows` (an int32 Array)."""
    var glue = _xr(xt)
    _ = xt_scatter(glue, trees_address(dst), blk.address, trees_address(rows), n_rows, n_cols,
                   Int(py=rows.shape[0]), blk.cols, col0)
    _ = dst
    _ = rows
    return blk.cols


def _zeros(count: Int, context: PythonObject) raises -> PythonObject:
    return admitted_vector(count, "<f8", context)


def _class_zero(xt: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`_class_major([0.0], n)`: a zero-filled buffer (`trees_empty` fills
    zero bytes, +0.0), without the separate fill program it used to run
    (lane perf-sweep-trees, 2026-11-05). Same bits."""
    _ = xt
    return admitted_vector(n, "<f8", context)


# ---------------------------------------------------------------- members


def _require_member(est: PythonObject, owner: String, context: PythonObject) raises:
    prep_estimator_admit(est, owner, context)


def _clone(est: PythonObject, device: PythonObject, origin: String, context: PythonObject) raises -> PythonObject:
    """A member clone for one fit. `device` is the meta-estimator's stored
    word, read once per fit: None keeps the member's own device (today's
    route, one identity compare); an explicit word is stored on a clone that
    names none, with `origin`, the meta-estimator it came from
    (bindings/trees_meta_device_door.mojo; the members were admitted by
    `meta_members_device` first)."""
    var clone = prep_estimator_clone(est, context)
    if device is not None:
        meta_member_device_set(device, origin, clone)
    return clone


def _forest_classifier_member(member: PythonObject, context: PythonObject) raises -> Bool:
    """True when `member`'s class (or an ancestor) is a connected forest
    classifier (random forest, extra trees, decision tree): its predict is
    the forest owner's `forest_predict`, whose codes `forest_predict_codes`
    returns before the decode."""
    try:
        return _classifier(forest_kind(member, context))
    except:
        return False


def _member_label_codes(member: PythonObject, Xa: PythonObject, context: PythonObject) raises -> PythonObject:
    """`as_i32_c(member.predict(Xa))` of a fitted member whose classes are
    the ensemble's int codes (a hard vote, a stacking final estimator, a
    binary OneVsRest member, a MultiOutput column). A forest member is asked
    for its codes (`forest_predict_codes` through trees_public_boost
    `_member_codes`, the AdaBoost member route): no label decode and int32
    re-cast per member per call (lane ne2-b-members, N075 / N076); the
    int32 values are the decoded labels' in every case, so no bits move.
    Every other member predicts through its compiled plan as before."""
    if _forest_classifier_member(member, context):
        return _member_codes(member, Xa, context)
    # A member of a published family: its codes from the state it holds
    # (`_member_native`: only when its classes are 0 .. k-1 in order, so its
    # code is the ensemble's). int32 codes are the answer; int64 ones are
    # narrowed once, as the door's labels were.
    var native = _member_native(member, Xa, MEMBER_OP_PREDICT, True, context)
    if native is not None:
        if String(native.dtype) == "<i4":
            return native
        return _i32_vec(native, "codes", context)
    return _i32_vec(meta_member_call(member, "predict", Python.tuple(Xa), context), "codes", context)


def _given_rows(view: MemberMatrix, rows_of: PythonObject, column: Int, unit_n: Int) raises -> List[Float64]:
    """THE GIVEN y of one unit (lane mf-tail5; bindings/member_given_y_unpack.mojo):
    the `unit_n` rows `rows_of` (int64 or int32 row numbers Array; None: every
    row) of column `column` (-1: a one-column view) of the given `view`, as
    float64 words (exact for float64, int32 and |int64| <= 2^53), the rows
    split across the host's workers. Empty when the rows do not match.
    UNPACK here (the row-number Array's count, dtype and address); the gather is
    core/ensemble_meta_run.mojo `meta_given_rows` (lane FW-ENS, wave 6: this
    function's former body, moved unchanged)."""
    var out = List[Float64]()
    var width = view.cols
    var col = column if column >= 0 else 0
    if col >= width:
        return out^
    var rows_at = 0
    var wide = True
    if rows_of is not None:
        if Int(py=rows_of.shape[0]) != unit_n:
            return out^
        var typestr = String(py=rows_of.dtype)
        if typestr == "<i4" or typestr == "int32":
            wide = False
        elif not (typestr == "<i8" or typestr == "int64"):
            return out^
        rows_at = trees_address(rows_of)
    elif view.rows != unit_n:
        return out^
    out = meta_given_rows(view.data, view.dtype, width, col, rows_at, wide, unit_n)
    _ = rows_of  # read through its address above
    return out^


def _unit_given(mut set: MemberSet, given: PythonObject, unit_n: Int, context: PythonObject,
                mut given_blocks: List[List[Float64]], mut given_rows_last: PythonObject) raises:
    """THE GIVEN y of one unit of `_fit_units` (lane mf-tail5): one
    gather per distinct row set (the members of one fold share it)."""
    var source = given[0]
    var rows_of = given[1]
    var column = Int(py=given[2])
    var array_class = context["array_class"]
    var view = MemberMatrix()
    if source is not None and py_type(source) is array_class:
        var ndim = Int(py=source.ndim)
        view = member_given_y(source, Int(py=source.shape[0]), 1 if ndim == 1 else Int(py=source.shape[1]),
                              array_class)
    if view.given():
        if rows_of is None and column < 0 and view.cols == 1 and view.rows == unit_n:
            member_set_given(set, view.data, view.dtype)  # a view: every row of a 1-D y
        elif column >= 0 or rows_of is not None:
            if rows_of is None or not (rows_of is given_rows_last):
                given_blocks.append(_given_rows(view, rows_of, column, unit_n))
                given_rows_last = rows_of
            var last = len(given_blocks) - 1
            if last >= 0 and len(given_blocks[last]) == unit_n:
                member_set_given(set, Int(given_blocks[last].unsafe_ptr()), MEMBER_F64)
    _ = source  # the view reads its buffer through member_set_given above


# DELETED (lane L7d, wave 6): `_fit_members_x` (the MultiOutputClassifier member-set route, its last caller: the
# class is on the META route, `_multioutput_classifier_fit`); recoverable at e302448748. RESTORED by audit L7e
# (wave 6): `_fit_units` and `_fit_members`, deleted beside it, are still called by Stacking's final-estimator fit
# (`_stacking_fit`, `_fit_members(_repeat(final_, 1), meta32, ...)`): text identical to e302448748. RESTORED by
# audit L7f (wave 6): `_fit_members_x` (f2ed0dbf1e text), the door's route of a MultiOutputClassifier fit whose
# META admission is refused where the door's own admissions admit every output (`_multioutput_classifier_fit`).


def _fit_members_x(clones: PythonObject, mx: _MetaX, targets: PythonObject, float_targets: Bool,
                   weights: PythonObject, counts: PythonObject, jobs: Int, context: PythonObject,
                   givens: PythonObject) raises:
    """`_fit_members` over `mx` (THE FOLD IN PLACE): every member reads
    `mx.x` with the fold's rows as its draw; `targets` (per member, fold
    rows), `weights` (fold rows, or None) and THE GIVEN y tuples of every
    fold row are put at the base rows once per distinct object."""
    var m = len(clones)
    if mx.draw is None:
        _fit_members(clones, mx.x, mx.n, mx.d, targets, float_targets, weights, counts, jobs, context, givens)
        return
    var base_targets = Python.list()
    # No PythonObject carried across iterations (an owned object reassigned in
    # the loop lowered to "operand #1 does not dominate this use", as
    # bindings/msel_estimator_native_door.mojo did in round 6): the last
    # distinct target is named by its index, its take read back from the list.
    var last = -1
    for i in range(m):  # driver-loop: over members (one take per distinct target object)
        if last < 0 or not (targets[i] is targets[last]):
            last = i
            _ = py_call(base_targets.append, _meta_take(mx, targets[i], context))
        else:
            _ = py_call(base_targets.append, base_targets[i - 1])
    var base_givens = PythonObject(None)
    if givens is not None:
        base_givens = Python.list()
        for i in range(m):  # driver-loop: over members
            var g = givens[i]
            if g is None:
                _ = py_call(base_givens.append, g)
            else:
                # THE GIVEN y of every fold row, read at the base rows through `inv`.
                _ = py_call(base_givens.append, Python.tuple(g[0], mx.inv, g[2]))
    _ = _fit_units_drawn(clones, _repeat(mx.x, m), mx.d, base_targets, float_targets,
                         _repeat(_meta_take(mx, weights, context), m), counts, jobs, context, base_givens,
                         _repeat(mx.draw, m), False)


def _fit_units(clones: PythonObject, xs: PythonObject, d: Int, targets: PythonObject, float_targets: Bool,
               weights: PythonObject, counts: PythonObject, jobs: Int, context: PythonObject,
               givens: PythonObject) raises:
    """`_fit_units_drawn` with no row draws and no kind masks asked."""
    _ = _fit_units_drawn(clones, xs, d, targets, float_targets, weights, counts, jobs, context, givens,
                         PythonObject(None), False)


def _fit_units_drawn(clones: PythonObject, xs: PythonObject, d: Int, targets: PythonObject, float_targets: Bool,
                     weights: PythonObject, counts: PythonObject, jobs: Int, context: PythonObject,
                     givens: PythonObject, draws: PythonObject, ask_kinds: Bool) raises -> List[Int]:
    """Fit the unfitted `clones` as ONE NATIVE MEMBER SET (core/member_abi.mojo,
    bindings/member_set_door.mojo): every unit admitted once, the fits run
    with the GIL released on host workers (independent units in parallel,
    at most `jobs`; one worker when a member's route is a GPU), the fitted
    states written into the clones as their own fit writes them.

    NO FIT DOOR IS LEFT (lane mf-del8, 2026-11-23; deleted: `_fit_member`,
    the door loop this function fell back to, and `_fit_units_native`'s
    False answers). Every refusal is raised before any fit, in the words of
    whoever refuses: a class the set does not take (`member_set_admit_or_raise`:
    a foreign class, a family's refused admission in its own words, a
    configuration with no native member fit), a non-finite X or float target
    (scikit-learn's check_array words, `admitted_finite_refuse`), a resident
    scope that holds something else; and after it a member's refused fit or
    publication in its own words (`member_set_run` / `member_set_pack`).

    Unit i: `xs[i]` its float32 C-order X Array of `d` columns (read by view:
    no copy; members of one cv fold share the fold's block), `targets[i]`
    its target Array of as many values, float32 (`float_targets`) or the
    int32 class codes 0 .. counts[i]-1 (`counts`: one class count per unit;
    None for regressors), `weights[i]` its float32 sample weights Array or
    None. `givens` (lane mf-tail5; None: none): per regressor unit None or
    (the y the door was GIVEN, the int64 row numbers of the unit's targets
    in it, or None for every row): THE GIVEN y (core/member_abi.mojo
    `MemberCall.y_given`) handed only to a member whose kind reads it, its
    rows gathered once per distinct row set.

    THE UNIT CLASSES (core/member_unit_classes.mojo): a classifier unit whose
    rows lack a class of the ensemble (a cv fold) is fitted on the classes it
    holds, as its fit door fitted it: its codes re-coded once per distinct
    target onto them, its member packed labelled with the ensemble codes it
    holds, so the callers' own checks (stacking's output width between
    folds) still fire. That pass is the set's class-cover pass
    (`skip_lacking`: the set makes no second one).

    THE ROW DRAWS (lane vdf-meta3): `draws` None, or per unit None or the
    int32 row numbers Array of the unit's rows in `xs[i]`, which is then
    the set's X (`xs[0]`, every drawn unit reads the same block) and whose
    `targets[i]` / `weights[i]` / THE GIVEN y cover every row of it: the
    draw selects X, the targets and the weights alike. A member whose kind
    reads a row index gets the index (inside `resident()` its device takes
    the rows out of the one resident X), any other member's worker gathers
    its rows: the door makes no fold copy. `ask_kinds`: the answer is each
    unit's kind-exact capability mask (`member_kind_capabilities`, one
    state minted per unit: ask it for a set of one unit per member, once
    per fit); empty otherwise."""
    var b = trees_builtins()
    var m = len(clones)
    var kinds = List[Int]()
    if m == 0:
        return kinds^
    var set = MemberSet(trees_address(xs[0]), Int(py=xs[0].shape[0]), d, MEMBER_F32 if float_targets else MEMBER_I32,
                        MEMBER_I32)
    set.run.cap = jobs
    # The members keep their fitted states: this door's predict sites read
    # them (`_member_native`), so a member's first predict imports nothing.
    set.adopt = True
    # THE UNIT CLASSES below read every classifier unit's classes once.
    set.run.skip_lacking = counts is not None
    var given_blocks = List[List[Float64]]()  # THE GIVEN y's gathered rows (lane mf-tail5), FIT only
    var given_rows_last = PythonObject(None)
    # THE UNIT CLASSES: per distinct target object, its held classes (empty:
    # every class) and, for a lacking one, its re-coded codes.
    var recoded = List[List[Int32]]()
    var unit_labels = Python.list()  # per unit: the labels its codes stand for (None for regressors)
    # The distinct target is keyed by its codes' address and length (the same
    # words give the same classes), and its labels are kept in a list that is
    # never re-bound: a loop-carried PythonObject re-bound under an `is` test
    # beside this loop's raising calls failed LLVM lowering with "operand #1
    # does not dominate this use" (Mojo 1.2.0; w3-integrate-3 build b1dee7d88c,
    # the same bug as ~/mojolearn-evidence/upstream/mojo-return-in-except-loop-dominance/).
    var classes_last_address = -1
    var classes_last_n = -1
    var held_last = List[Int32]()
    var recoded_last = -1
    var labels_seen = Python.list()  # per distinct target: its labels (the last is the current one)
    var classes_last_draw = 0
    for i in range(m):  # driver-loop: over the units (admission, once each)
        var classes = 0
        var target_address = trees_address(targets[i])
        set.labels = PythonObject(None)
        var labels = PythonObject(None)
        # THE ROW DRAWS: the unit's int32 row numbers in the set's X (0: every row of its own block).
        var draw = 0
        var draw_n = 0
        if draws is not None and draws[i] is not None:
            draw = trees_address(draws[i])
            draw_n = Int(py=draws[i].shape[0])
        if counts is not None:
            classes = Int(py=counts[i])
            var target_n = Int(py=targets[i].shape[0])
            if (target_address != classes_last_address or target_n != classes_last_n
                    or draw != classes_last_draw):
                # A drawn unit's held classes are those of its drawn rows (int32 row numbers).
                held_last = member_unit_classes(target_address, draw, False, draw_n if draw != 0 else target_n,
                                                classes)
                classes_last_address = target_address
                classes_last_n = target_n
                classes_last_draw = draw
                recoded_last = -1
                if len(held_last) > 0:
                    recoded.append(member_unit_recode(target_address, target_n, classes, held_last))
                    recoded_last = len(recoded) - 1
                    var held_labels = Python.list()
                    for c in range(len(held_last)):  # driver-loop: over the unit's held classes (a few labels)
                        _ = py_call(held_labels.append, PythonObject(Int(held_last[c])))
                    _ = py_call(labels_seen.append, held_labels)
                else:
                    _ = py_call(labels_seen.append, py_call(b.list, py_call(b.range, PythonObject(classes))))
            labels = labels_seen[len(labels_seen) - 1]
            if recoded_last >= 0:
                target_address = Int(recoded[recoded_last].unsafe_ptr())
                classes = len(held_last)
                # A class_weight dict is read over the ensemble codes the unit holds (its fit door's labels).
                set.labels = labels
        _ = py_call(unit_labels.append, labels)
        var w_address = 0
        if weights[i] is not None:
            w_address = trees_address(weights[i])
        member_set_admit_or_raise(set, clones[i], target_address, w_address, draw, draw_n, 0, 0, classes, context, b)
        if draw == 0:
            member_set_own_block(set, trees_address(xs[i]), Int(py=xs[i].shape[0]))
        if ask_kinds:
            kinds.append(member_kind_capabilities(set.run.plans[len(set.run.plans) - 1]))
        if float_targets and givens is not None and givens[i] is not None and member_set_reads_given(set):
            _unit_given(set, givens[i], Int(py=targets[i].shape[0]), context, given_blocks, given_rows_last)
        # Inside `resident()` a member that reads a scope keeps its X block
        # on the device (bindings/member_set_door.mojo, THE RESIDENT SCOPE).
        # A scope read that raises raises its own doors' words (nothing fitted).
        member_set_resident(set, xs[i], context)
        # THE PER-INPUT PINS (bindings/member_set_door.mojo
        # `member_set_resident_inputs`): the unit's target object only when
        # the member reads its own words (never a re-coded copy), and its
        # weights' object.
        if target_address == trees_address(targets[i]):
            member_set_resident_inputs(set, targets[i], weights[i], context)
        else:
            member_set_resident_inputs(set, PythonObject(None), weights[i], context)
    set.labels = PythonObject(None)
    # WHO REFUSES A NON-FINITE X OR y. X is held with its finite test
    # deferred to the members (`_hold_deferred`). A member whose kind tests
    # its rows (`member_set_tests`, MEMBER_CAN_TEST_ROWS) refuses them in its
    # own fit, from the pass its kernel already makes: nothing is scanned
    # here for it. For every other member each distinct X block and float
    # target it reads is proven here (a held block's recorded verdict, else
    # one host scan) and a non-finite one is refused before any fit in
    # scikit-learn's check_array words (lane mf-del8: no fit door is left to
    # refuse it).
    var proved_x = PythonObject(None)
    var proved_y = PythonObject(None)
    for i in range(m):  # driver-loop: over the units (one verdict per distinct block a non-testing member reads)
        if member_set_tests(set, i):
            continue
        if not (xs[i] is proved_x):
            if not _x_finite(xs[i], d):
                member_set_release(set)
                admitted_finite_refuse(1, String(py_type(clones[i]).__name__), "X")
            proved_x = xs[i]
        if float_targets and not (targets[i] is proved_y):
            var finite_y = trees_finite_f32(trees_address(targets[i]), Int(py=targets[i].shape[0]))
            _ = targets  # keep the Python objects alive through the scan above
            if not finite_y:
                member_set_release(set)
                admitted_finite_refuse(1, String(py_type(clones[i]).__name__), "y")
            proved_y = targets[i]
    # A failing unit releases every state and raises its member's own words.
    member_set_run(set)
    _ = xs  # keep the Python objects alive through the member fits above
    _ = targets
    _ = weights
    _ = givens
    _ = len(given_blocks)  # read through their addresses by the fits above (FIT only)
    try:
        for i in range(m):  # driver-loop: over the units (publication)
            _ = member_set_pack(set, i, unit_labels[i], b)
    except error:
        member_set_release(set)  # a failing publication leaves no state behind; its family's words
        raise error^
    # Every member's fit notices, once the whole set is published.
    member_set_notices(set)
    member_set_release(set)
    # THE LIFETIME RULE (core/member_abi.mojo): every block, target and weight
    # a member's fit was handed lives until its state was packed (exported,
    # and made to own its rows when adopted) or released: to here. A
    # borrowing member read its re-coded codes again at its pack.
    _ = xs
    _ = targets
    _ = weights
    _ = draws  # the row draws are read through their addresses by the fits above
    _ = len(recoded)
    return kinds^


struct _MetaX(Movable):
    """THE FOLD IN PLACE (lane vdf-meta3): the X a meta fit's members read.
    `x`: the float32 C-order Array (X itself, or the WHOLE host base of a
    model-selection fold, `_arena_io.DeviceRows`); `draw`: None, or the
    fold's int32 row numbers in `x`; `inv`: None, or the int64 fold
    position of each row of `x` (0 for a row outside the fold, never
    drawn); `n` the operation's rows, `d` the columns, `base_rows` x's rows."""
    var x: PythonObject
    var draw: PythonObject
    var inv: PythonObject
    var n: Int
    var d: Int
    var base_rows: Int

    def __init__(out self, x: PythonObject, draw: PythonObject, inv: PythonObject, n: Int, d: Int,
                 base_rows: Int):
        self.x = x
        self.draw = draw
        self.inv = inv
        self.n = n
        self.d = d
        self.base_rows = base_rows


def _meta_x_fit(X: PythonObject, context: PythonObject) raises -> _MetaX:
    """UNPACK of a meta fit's X, once per fit. A DeviceRows fold on a GPU
    route (the meta classes opt in with `_mojolearn_device_rows`, as the
    estimators do) is read IN PLACE: its host base is the members' X (the
    one model selection keeps resident: inside its `resident()` scope a
    member that reads a row index takes the fold's rows on the device out
    of it) and its rows are every member's row draw; the fold's targets and
    weights are put at their base rows (`_meta_take`). Nothing of the fold
    is gathered here. Any other X (and a fold on the CPU run context, the
    device="cpu" convention: its host rows) is admitted as before
    (`_x_array`)."""
    var nk = trees_keys()
    if not (py_get(context, nk[].k_device_cpu_context) is context) and door_is_device_rows(X, context):
        var door = DoorRows(X, context)
        var base = _x_array(door.base, context)
        var base_rows = _rows(base)
        var n = door.rows
        if n > 0 and base_rows > 0 and base_rows <= 2147483647 and _cols(base) > 0:
            var wide = _index_i64(door.indices, context)
            var draw = admitted_vector(n, "<i4", context)
            var inv = admitted_vector(base_rows, "<i8", context)
            meta_rows_index(trees_address(wide), n, base_rows, trees_address(draw), trees_address(inv))
            _ = wide  # read through its address above
            return _MetaX(base, draw, inv, n, _cols(base), base_rows)
        _ = door^
    var Xa = _x_array(X, context)
    return _MetaX(Xa, PythonObject(None), PythonObject(None), _rows(Xa), _cols(Xa), _rows(Xa))


def _meta_take(mx: _MetaX, values: PythonObject, context: PythonObject) raises -> PythonObject:
    """`values` (one 4-byte word per fold row: int32 codes, float32 targets
    or weights; None stays None) at the base rows of `mx`'s fold
    (core/meta_fold_rows.mojo `meta_rows_take_u32`), so the members' draws
    read the fold's own words. `values` itself when `mx` holds no fold."""
    if values is None or mx.inv is None:
        return values
    var typestr = String(py=values.dtype)
    var out = admitted_vector(mx.base_rows, "<i4" if typestr == "<i4" or typestr == "int32" else "<f4", context)
    meta_rows_take_u32(trees_address(values), trees_address(mx.inv), mx.base_rows, trees_address(out))
    _ = values  # read through its address above
    _ = mx.inv
    return out


def _meta_compose(mx: _MetaX, rows: PythonObject, context: PythonObject) raises -> PythonObject:
    """THE FOLD IN PLACE: int32 fold positions `rows` (a cv split of the
    fold) as rows of `mx.x` (core/meta_fold_rows.mojo `meta_rows_compose`:
    the inner fold composed inside the outer one, index words only); `rows`
    itself when `mx` holds no fold."""
    if mx.draw is None:
        return rows
    var count = Int(py=rows.shape[0])
    var out = admitted_vector(count, "<i4", context)
    meta_rows_compose(trees_address(rows), count, trees_address(mx.draw), trees_address(out))
    _ = rows  # read through its address above
    _ = mx.draw
    return out


def _fit_members(clones: PythonObject, X: PythonObject, n: Int, d: Int, targets: PythonObject, float_targets: Bool,
                 weights: PythonObject, counts: PythonObject, jobs: Int, context: PythonObject,
                 givens: PythonObject) raises:
    """`_fit_units` for members that all read the one X (`n` x `d`) and the
    one sample-weight Array (or None)."""
    var m = len(clones)
    _fit_units(clones, _repeat(X, m), d, targets, float_targets, _repeat(weights, m), counts, jobs, context, givens)


def _x_finite(Xa: PythonObject, d: Int) raises -> Bool:
    """The finite verdict of the float32 C-order Array `Xa` (`d` columns)
    for a native member call, which reads admitted words and runs no member
    door: the recorded verdict of a held block (proved once for the whole
    operation and for every fold held as rows of it,
    `admitted_held_verify`), else one host scan (SIMD tasks across the
    cores), after which a finite block is held for the rest of the open
    scope so that it is scanned once, not once per member."""
    var held = admitted_held_index(Xa)
    if held >= 0:
        return admitted_held_verify(held)
    var n = _rows(Xa)
    var finite = trees_finite_f32(trees_address(Xa), n * d)
    _ = Xa  # keep the Python object alive through the native call above
    if finite and n > 0 and d > 0 and admitted_scope_open():
        admitted_hold(Xa, trees_address(Xa), n, d)
    return finite


def meta_member_open(member: PythonObject, operation: Int, classifier: Bool, context: PythonObject,
                     regressor_width: Int, skip_trees: Bool) -> MemberHeldCall:
    """THE X-FREE MEMBER UNPACK (lane mf-shap3, 2026-11-23): one fitted member's `operation` opened on the state
    it holds (bindings/member_set_door.mojo `member_held_open`), reading no rows: `served` only when its class
    carries a member mark and its family serves the call at the width the meta-estimator reads (a classifier's
    predict: its int codes, served only when its classes are 0 .. k-1 in order, a member's code then being the
    ensemble's; its predict_proba: its class count; a regressor: `regressor_width`, 0 any). `skip_trees`: a tree,
    forest or extra-trees member is not served (a public predict stages one device copy of X for those; the
    explainers' synthetic rows have none and call every member). Never raises. The caller proves its rows
    (`opened.tests`, else a finite scan) and closes it with `member_held_close`. `_member_open` is this plus the
    rows part of a public predict; Kernel and Permutation SHAP call it as it is
    (bindings/trees_agnostic_native_door.mojo)."""
    # TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    try:
        var plan = prep_estimator_plan(member, context)
        if plan is None or py_get(plan, "member") is None:
            return MemberHeldCall()
        var width = regressor_width
        if classifier:
            width = 0
            var record = _member_class_codes(member, context)
            if operation == MEMBER_OP_PREDICT:
                if not Bool(py=record[4]):
                    return MemberHeldCall()
                width = 1
            elif operation == MEMBER_OP_PREDICT_PROBA:
                width = len(record[1])
        return member_held_open(member, operation, classifier, width, skip_trees, context, trees_builtins())
    except:
        return MemberHeldCall()


def _member_open(member: PythonObject, X: PythonObject, operation: Int, classifier: Bool,
                 context: PythonObject, regressor_width: Int = 0) -> MemberHeldCall:
    """UNPACK of one fitted member's `operation` over X (`_member_native`):
    the X-free open (`meta_member_open`, trees not served), then the rows
    part: `served` only when X is proven for it (a member that tests its
    rows: nothing scanned; any other: `_x_finite`). An unserved answer is
    closed already. Never raises. `regressor_width`: the columns a regressor
    must write (0: any). The caller runs it (`member_held_run`, or a typed
    RUN with its plan and state) and closes it with `member_held_close`."""
    # TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    try:
        # Only an exact mojolearn Array is served (its shape, dtype and order
        # are native reads). A resident DeviceRows fold side goes to the
        # member's door, which resolves it natively; reading its Python
        # properties here ran Python inside CalibratedClassifierCV.fit
        # (9b369cd34f made them properties; test_native_meta_public_boundary).
        var nk = trees_keys()
        if py_type(X) is not py_item(context, nk[].k_array_class):
            return MemberHeldCall()
        var n = _rows(X)
        var d = _cols(X)
        if n <= 0 or d <= 0 or String(py=X.dtype) != "<f4" or String(py=X.order) != "C":
            return MemberHeldCall()
        var opened = meta_member_open(member, operation, classifier, context, regressor_width, True)
        var proven = False
        if opened.served:
            try:
                proven = opened.tests or _x_finite(X, d)
            except:
                proven = False
        if not proven:
            member_held_close(opened)
        return opened^
    except:
        return MemberHeldCall()


def _member_native(member: PythonObject, X: PythonObject, operation: Int, classifier: Bool,
                   context: PythonObject) -> PythonObject:
    """A fitted member's `operation` (MEMBER_OP_PREDICT, _PREDICT_PROBA,
    _DECISION) over X through the member state it holds
    (bindings/member_set_door.mojo `member_held_open`: a hit after the
    first use, and the state a native fit left with it; one member call, the
    GIL released, written into a new Array), or None when it is not served
    and the caller runs the member's own door (the fallback rule). Never
    raises. X is the float32 C-order Array every caller of this door reads
    (`_x_array`, a fold gather, the stacked meta features).

    A regressor (`classifier` False): its float32 predictions, (n,) for one
    output, (n, outputs) for more. A classifier: predict = its int32 or int64
    class codes, served only when its classes are 0 .. k-1 in order (a
    member's code is then the ensemble's code, the value its door's decoded
    label had); predict_proba = (n, its class count) columns in its class
    order, as its door's; decision_function = (n,) for one column, else
    (n, columns). The element type is the one the member's OUTPUTS answers.

    A NON-FINITE X: a member whose kind tests its rows (MEMBER_CAN_TEST_ROWS)
    refuses it in its own kernel pass (no host scan here), the call answers
    None and the member's door raises the estimator's words. For any other
    member X's finite verdict is read first (`_x_finite`: the held block's
    recorded verdict, else one host scan, then held); not finite = None and
    the door refuses it.

    NOT SERVED HERE, by rule: a class without a member mark; a tree, forest
    or extra-trees member (its door predicts from the one device copy of X
    this door stages for all of them, bindings/trees_staged_input_door.mojo;
    a member call would upload X once per member, and its route is not known
    before the hold's import; its fitted state is not kept at the native
    fit either). Once per member per public operation."""
    var opened = _member_open(member, X, operation, classifier, context)
    var result = PythonObject(None)
    if opened.served:
        try:
            result = member_held_run(opened, trees_address(X), _rows(X), _cols(X), context)
        except:
            result = PythonObject(None)
    member_held_close(opened)
    _ = X  # the rows are read through the whole member call
    return result


def _member_scores(member: PythonObject, method: String, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """A fitted classifier member's `predict_proba` or `decision_function`
    of X: through its held native member state when its family serves it
    (`_member_native`), else its own door (`meta_member_call`), which also
    raises the estimator's own words for a method it does not have."""
    if method == "predict_proba" or method == "decision_function":
        var native = _member_native(member, X, MEMBER_OP_PREDICT_PROBA if method == "predict_proba"
                                    else MEMBER_OP_DECISION, True, context)
        if native is not None:
            return native
    return meta_member_call(member, method, Python.tuple(X), context)


def _repeat(value: PythonObject, m: Int) raises -> PythonObject:
    """`[value] * m`: one target (or class count) shared by m members."""
    var items = Python.list()
    for _ in range(m):  # driver-loop: over members
        _ = py_call(items.append, value)
    return items


def _takes_weights(est: PythonObject, context: PythonObject) raises -> Bool:
    var plan = prep_estimator_plan(est, context)
    if plan is None:
        return False
    var nk = trees_keys()
    var keywords = py_get(py_get(plan, nk[].k_keywords, Python.dict()), nk[].k_fit, Python.tuple())
    return py_contains(keywords, PythonObject("sample_weight"))


def _member_weights(names: PythonObject, ests: PythonObject, sample_weight: PythonObject, n: Int,
                    context: PythonObject) raises -> PythonObject:
    """`_trees_member_weights`: None stays None; otherwise every member must
    take `sample_weight`, and the weights are checked once against X."""
    if sample_weight is None:
        return PythonObject(None)
    for i in range(len(ests)):  # driver-loop: over members
        if not _takes_weights(ests[i], context):
            var who = String("") if names[i] is None else " " + _str(names[i])
            raise Error("Underlying estimator" + who + " does not support sample weights.")
    var w = admit_weight_words(sample_weight, n, context)
    return _as_array(w, Python.tuple(n), context)


def _named(names: PythonObject, fitted: PythonObject) raises -> PythonObject:
    var out = Python.dict()
    for i in range(len(fitted)):  # driver-loop: over members
        py_setitem(out, names[i], fitted[i])
    return out


def _set(model: PythonObject, name: String, value: PythonObject) raises:
    py_setattr(model, name, value)


def _check_x(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_TreesWrapperBase._check_X`."""
    var nk = trees_keys()
    if not _truthy(_attr(model, nk[].k__fitted, PythonObject(False))):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var Xa = _x_array(X, context)
    var fitted = Int(py=_attr(model, nk[].k_n_features_in_, PythonObject(0)))
    trees_check_features(_cols(Xa), fitted)
    return Xa


# ------------------------------------------------------------------ cv folds


def _index_i64(v: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_trees_index_i64`: a cv index list as an int64 Array."""
    try:
        var view = admit_c_view(v, "cv rows", context)
        var n = Int(py=view.size)
        var out = admitted_vector(n, "<i8", context)
        trees_cast(Int(py=classical_address(view)), admitted_dtype(view, context), trees_address(out), "<i8", n,
                   context)
        _ = view  # keep the Python object alive through the native call above
        return out
    except:
        var nk = trees_keys()
        var store = py_call(py_item(context, nk[].k_array_type), PythonObject("q"), v)
        return classical_wrap_array(store, Python.tuple(len(store)), "<i8", "C", context)


def _native_folds(xt: PythonObject, n_splits: Int, n: Int, codes: PythonObject, n_classes: Int,
                  context: PythonObject) raises -> PythonObject:
    """`_trees_native_folds`: the fold rows the device made, each fold's
    (train rows, test rows) as int32 Arrays."""
    var counts = admitted_vector(n_splits + 1, "<i4", context)
    var rows = admitted_vector(n_splits * n, "<i4", context)
    var c32 = counts
    var k = 0
    if codes is not None:
        c32 = codes
        k = n_classes
    var glue = _xr(xt)
    var status = xt_device_folds(glue, trees_address(c32), trees_address(rows), trees_address(counts),
                                 n, n_splits, k)
    _ = c32  # keep the Python object alive through the native call above
    _ = rows  # keep the Python object alive through the native call above
    _ = counts  # keep the Python object alive through the native call above
    if status == 1:
        raise Error("n_splits=" + String(n_splits) + " cannot be greater than the number of members in each class")
    _ = c32  # keep the Python object alive through the native calls above
    _ = rows  # keep the Python object alive through the native calls above
    _ = counts  # keep the Python object alive through the native calls above
    if status != 0:
        raise Error("y codes outside [0, n_classes)")
    _ = c32  # keep the Python object alive through the native calls above
    _ = rows  # keep the Python object alive through the native calls above
    _ = counts  # keep the Python object alive through the native calls above
    var cnt = _I32P(unsafe_from_address=trees_address(counts))
    _ = counts  # keep the Python object alive through the native call above
    var used = 0
    for i in range(n_splits):  # driver-loop: over the cv folds
        if Int(cnt[i]) > 0:
            used = i
        _ = counts  # keep the Python object alive through the native calls above
    used += 1
    var out = Python.list()
    for i in range(used):  # driver-loop: over the cv folds
        var c = Int(cnt[i])
        _ = counts  # keep the Python object alive through the native call above
        var base = i * n
        var tr = _copy_block(rows, base, base + n - c, "<i4", context)
        var te = _copy_block(rows, base + n - c, base + n, "<i4", context)
        _ = py_call(out.append, Python.tuple(tr, te))
    return out


def _splits(xt: PythonObject, cv: PythonObject, X: PythonObject, y: PythonObject, n: Int, codes: PythonObject,
            partition: Bool, n_classes: Int, context: PythonObject) raises -> PythonObject:
    """`_trees_splits`: [(train rows, test rows)] as int32 Arrays.

    A DeviceRows X (a model-selection fold handed to an opted-in meta fit;
    lane vdf-meta4): its row count is X's (`DoorRows.rows`, no host word of
    the fold read), and a mojolearn splitter is handed `range(rows)` for X,
    which is what its split reads of X (bindings/msel_split_door.mojo
    `msel_split`: "Split algorithms consume only X's row count"; the
    stratified kinds read y alone). The splits are fold positions, which the
    meta fit composes inside the fold (`_meta_compose`). Before, the fold
    reached `msel_input_count` and the splitter, which admit no DeviceRows
    (a TypeError)."""
    var b = trees_builtins()
    var c = _cv_value(cv, context)
    var x_rows = X
    if door_is_device_rows(X, context):
        x_rows = py_call(b.range, PythonObject(DoorRows(X, context).rows))
    var n_x = msel_input_count(x_rows, prep_native_context(context))
    var n_y = n
    if codes is not None:
        var codes_view = codes
        n_y = Int(py=codes_view.shape[0])
    if n != n_x or n != n_y or n_x != n_y:
        raise Error("Found input variables with inconsistent numbers of samples: [" + String(n_x) + ", "
                    + String(n_y) + "]")
    if py_type(c) is b.int:
        return _native_folds(xt, Int(py=c), n, codes, n_classes, context)
    var pairs = c
    var nk = trees_keys()
    if py_contains(py_item(prep_native_context(context), nk[].k_family_msel_splitter_layouts), py_type(c)):
        pairs = prep_native_split(c, x_rows, y, context)
    var out = Python.list()
    var seen = admitted_vector(n if n > 1 else 1, "<i8", context)
    var seen_addr = trees_address(seen)
    var bkey = base_helpers_key(py_item(context, nk[].k_trees_helpers))
    for pair in pairs:  # api-bound-loop: over the folds the user's cv splitter yields (public type: iterable of (train, test) pairs); one tuple unpack and one native index read per fold
        var both = py_call(b.tuple, pair)
        if len(both) != 2:
            raise Error("each cv split must be a (train, test) pair")
        var tr = _index_i64(both[0], context)
        var te = _index_i64(both[1], context)
        var ntr = Int(py=tr.size)
        var nte = Int(py=te.size)
        if ntr == 0 or nte == 0:
            raise Error("every cv split needs train and test rows")
        var tr_addr = trees_address(tr)
        var te_addr = trees_address(te)
        if base_check_indices_i64(bkey, tr_addr, ntr, n) == 1:
            raise Error("a cv index is outside [0, " + String(n) + ")")
        if base_check_indices_i64(bkey, te_addr, nte, n) == 1:
            raise Error("a cv index is outside [0, " + String(n) + ")")
        _ = base_bincount_i64(bkey, te_addr, 3, nte, n, seen_addr, True)
        _ = tr  # keep the index store alive through the native calls above
        _ = te  # keep the index store alive through the native calls above
        _ = seen  # keep the count store alive through the native call above
        var tr32 = admitted_vector(ntr, "<i4", context)
        var te32 = admitted_vector(nte, "<i4", context)
        trees_cast(trees_address(tr), "<i8", trees_address(tr32), "<i4", ntr, context)
        _ = tr32  # keep the Python object alive through the native call above
        _ = tr  # keep the Python object alive through the native call above
        trees_cast(trees_address(te), "<i8", trees_address(te32), "<i4", nte, context)
        _ = te32  # keep the Python object alive through the native call above
        _ = te  # keep the Python object alive through the native call above
        _ = py_call(out.append, Python.tuple(tr32, te32))
    if len(out) == 0:
        raise Error("cv produced no splits")
    if partition:
        var m = n if n > 1 else 1
        var low = base_reduce_stat_int(bkey, seen_addr, 3, m, 0)
        var high = base_reduce_stat_int(bkey, seen_addr, 3, m, 1)
        if low != 1 or high != 1:
            raise Error("cross_val_predict only works for partitions: every row must be in exactly one test set")
        _ = seen  # keep the Python object alive through the native calls above
    return out


# ------------------------------------------------------------------ Voting


def _voting_weights(model: PythonObject) raises -> PythonObject:
    """`VotingClassifier._weights`: one float per fitted member."""
    var nk = trees_keys()
    var m = len(_attr(model, nk[].k_estimators_, Python.list()))
    # One body with the META kind's admission (lane mf-refuse5).
    return meta_voting_weights(_attr(model, nk[].k_weights, PythonObject(None)), m)


def _voting_fit(model: PythonObject, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
                classifier: Bool, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var owner = _owner(model)
    var nk = trees_keys()
    # The voting value, then n_jobs / verbose: one body with the META kind's admission (lane mf-refuse5).
    _ = meta_voting_validate(model, classifier)
    # THE FOLD IN PLACE (lane vdf-meta3): a DeviceRows fold is read out of its base (`_meta_x_fit`). Read
    # once, handed to the one route; X before y, as the old door refused them (audit A7, wave 5: wave 4i
    # had moved X after the labels and the admission; the admission reads no X, so the order costs nothing).
    var mx = _meta_x_fit(X, context)
    var n = mx.n
    var target = y
    if classifier:
        var labels = trees_encode_labels(y, labels_scope(model, context))
        _set(model, "classes_", labels.classes)
        _set(model, "n_classes_", PythonObject(len(labels.classes)))
        target = labels.codes
    var active = _active(_attr(model, nk[].k_estimators, PythonObject(None)), owner, context)
    # The members run on the ensemble's device (bindings/trees_meta_device_door.mojo): read once per fit.
    var device = py_get(fields, "device")
    var origin = meta_device_origin(model, device)
    meta_members_device(device, active.ests, owner, origin, context, trees_builtins())
    # THE META ADMISSION (wave 4i): from the configuration alone (no X, y or weights read).
    var classes_of = _attr(model, PythonObject("classes_"), Python.list()) if classifier else PythonObject(None)
    var adm = _meta_fit_admit(model, fields, classes_of, context)
    var weights = _member_weights(active.names, active.ests, sample_weight, n, context)
    # The old door's empty member list, set before any fit (audit A7, wave 5: a failed fit leaves it).
    _set(model, "estimators_", Python.list())
    # A regressor's float32 y and its length check (audit R2-MSE, wave 7): before the nested refusal, as the
    # old door converted y and compared its rows before its member set admitted any clone (f2ed0dbf1e
    # `_voting_fit`); the converted y is handed on as the targets, so it is converted once per fit.
    var y32 = PythonObject(None)
    if not classifier:
        y32 = _f32_array(y, 1, "y", context)
        if _rows(y32) != n:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: ["
                        + String(n) + ", " + String(_rows(y32)) + "]")
    # THE META ROUTE (lane typed-core-L7, wave 4h; the only fit route since wave 4i): one META member NEW,
    # FIT and PACK (every nested member fitted by its own member in the META's nested set, each adopted
    # into its clone's hold). The admission serves every configuration the door's clone set fitted (a
    # member with a native fit, predict or not); what it refuses raises the clone set's words
    # (`_meta_refuse`). The door's clone-set route is deleted.
    if not adm.owner.published:
        _meta_refuse_admitted(adm, active.ests, len(classes_of) if classifier else 0, owner, context, PythonObject(None))
    # THE PIN REFERENCES (audit R1-MSE, wave 7; core `META_VOTE_REFS_FIT`): inside a resident scope one reference
    # per member on each token, so every image's cache may keep X, as the door's member set took one per member.
    var refs = MetaStackFit(mx.n)
    var units = _MultiUnits()
    _meta_member_fit_units(adm, model, fields, classifier, mx, target if classifier else y32, y,
                           weights, classes_of, active, context, PythonObject(None), units, False, 0,
                           Int(UnsafePointer(to=refs)))
    _ = refs.pin_refs  # read and written through `call.params` by the FIT and the settle
    if classifier:
        _ = _voting_weights(model)
    _ = fields
    return model


struct _MetaAdmitted(Movable):
    """THE META ADMISSION of a public fit (wave 4i): `owner` (published: the META member serves this
    configuration) and `context`, the META family context its PACK reads (`plan["context"]`).
    `failure` (audit A7, wave 5): the words of an admission that RAISED (empty otherwise), so a caller
    whose old door raised them itself (CalibratedClassifierCV's cv list, which its old fit read with `_splits`)
    raises them instead of the clone set's words. Failure path only."""
    var owner: MemberOwner
    var context: PythonObject
    var failure: String

    def __init__(out self, var owner: MemberOwner, context: PythonObject):
        self.owner = owner^
        self.context = context
        self.failure = String("")


def _meta_fit_admit(model: PythonObject, fields: PythonObject, classes: PythonObject,
                    context: PythonObject, public_fit: Int = 0) raises -> _MetaAdmitted:
    """THE META ADMISSION of a vote / unit fit from the estimator's configuration alone (wave 4i): no X, y
    or weights are read. `classes`: the labels the codes stand for (None: a regressor). An answer it does not
    serve, or an admission that raises, answers unpublished: the caller raises the refusal's words.
    REMOVED (audit A7, wave 5): the cached refusal (`meta_member_refused` / `_keep` on a generation stamp,
    an identity record or the model's member record). It served Stacking's door fallback; every caller left
    raises on a refusal, so it saved nothing on a success path, and on Python 3.10 / 3.11 a member fixed in
    place without set_params kept the stale refusal, so a now-valid fit raised "no native member fit".

    Per site: loop = one public fit; old = the clone admissions of the door's member set; new = one META
    admission walking the same members; no added X read. `public_fit` (lane 7 wave 5; a word since audit
    A7b: META_PUBLIC_UNITS / META_PUBLIC_RIDGE, 0 for the other fits): handed to the ensemble admission
    (`ensemble_member_admit`), which lets a public MultiOutputRegressor fit admit a plain Ridge base, as a
    ridge-only plan with no unit admission when the fit took the one-program ridge route."""
    var b = trees_builtins()
    var plan = prep_estimator_plan(model, context)
    if plan is None or py_get(plan, "member") is None:
        return _MetaAdmitted(MemberOwner(), PythonObject(None))
    var meta_context = plan["context"]
    var owner = MemberOwner()
    try:
        owner = member_admit_labeled(model, fields, plan, meta_context, b, classes, False, public_fit)
    except error:
        var refused = _MetaAdmitted(MemberOwner(), meta_context)
        refused.failure = String(error)  # failure path only: the words the caller may raise
        return refused^
    return _MetaAdmitted(owner^, meta_context)


def _meta_refuse(ests: PythonObject, classes: Int, owner: String, context: PythonObject,
                 labels: PythonObject) raises:
    """THE META REFUSAL (wave 4i; failure path only): the META admission answered False, so the nested
    estimators hold one the door's clone set refused; raise ITS words, the first in member order
    (bindings/member_set_door.mojo `member_set_refusal`: a foreign class, a family's own refusal, no
    native fit, not a classifier), as the deleted clone-set route raised them before any fit. `classes`:
    the class count each clone was fitted on (0: a regressor). `labels` (audit A7, wave 5): the set's
    labels as the deleted route set them (None: the codes, as Voting's and OneVsRest's sets; a
    CalibratedClassifierCV's set read its base's class_weight over `classes_`, or an empty list for an
    unlabeled-marker base)."""
    var b = trees_builtins()
    var set = MemberSet(0, 0, 0, MEMBER_I32 if classes > 0 else MEMBER_F32, MEMBER_I32)
    set.labels = labels
    for i in range(len(ests)):  # driver-loop: over the nested estimators (failure path only)
        var words = member_set_refusal(set, ests[i], 0, classes, context, b)
        if not words.startswith("RuntimeError: member_set_admit refused"):
            raise Error(words)
    raise Error("NotImplementedError: " + owner + " with these estimators has no native member fit, so it cannot"
                + " be fitted. Use members that Mojolearn fits natively.")


def _meta_refuse_admitted(adm: _MetaAdmitted, ests: PythonObject, classes: Int, owner: String,
                          context: PythonObject, labels: PythonObject) raises:
    """THE META REFUSAL of an unpublished admission (failure path only): an admission that RAISED raises its
    own words (`adm.failure`: a nested estimator's device refused by the device view, a class_weight its
    estimator refuses, ...), as `_meta_fit_admit` says its caller does and CalibratedClassifierCV's fit does;
    else the clone set's words (`_meta_refuse`). Lane TFIX2-TREES: Voting, OneVsRest and MultiOutput raised the
    clone set's words over a raised admission, so `VotingClassifier([("s", Stacking([... device='gpu']))],
    device='cpu').fit` said "no native member fit" where the nested device rule's words belong."""
    if adm.failure.byte_length() > 0:
        raise Error(adm.failure)
    _meta_refuse(ests, classes, owner, context, labels)


struct _MultiUnits(Movable):
    """THE UNIT CLASSES of a public MultiOutputClassifier fit (lane L7d, wave 6), read by its UNPACK before
    the admission (`_multioutput_unit_classes`): `given` (False for every other fit: nothing here is read);
    per output `held` (the codes its rows hold when they lack one, else empty), `counts` (the class count its
    unit fits on: the held count, else k_j), `table` (its column's address in THE COLUMN TABLE: the re-coded
    codes in `recoded` for a lacking output, else its column taken to the base rows) and `lacking`."""
    var given: Bool
    var held: List[List[Int32]]
    var recoded: List[List[Int32]]
    var counts: List[Int]
    var table: List[Int]
    var lacking: List[Bool]

    def __init__(out self):
        self.given = False
        self.held = List[List[Int32]]()
        self.recoded = List[List[Int32]]()
        self.counts = List[Int]()
        self.table = List[Int]()
        self.lacking = List[Bool]()


def _meta_member_fit(adm: _MetaAdmitted, model: PythonObject, fields: PythonObject, classifier: Bool, mx: _MetaX,
                    codes: PythonObject, y: PythonObject, weights: PythonObject, classes: PythonObject,
                    active: Active, context: PythonObject, columns: PythonObject,
                    fold_codes: Bool = False) raises:
    """`_meta_member_fit_units` with no unit classes (every caller but the public MultiOutputClassifier fit)."""
    var units = _MultiUnits()
    _meta_member_fit_units(adm, model, fields, classifier, mx, codes, y, weights, classes, active, context, columns,
                           units, fold_codes)


def _meta_member_fit_units(adm: _MetaAdmitted, model: PythonObject, fields: PythonObject, classifier: Bool,
                           mx: _MetaX, codes: PythonObject, y: PythonObject, weights: PythonObject,
                           classes: PythonObject, active: Active, context: PythonObject, columns: PythonObject,
                           mut units: _MultiUnits, fold_codes: Bool = False, stack_box: Int = 0,
                           refs_box: Int = 0) raises:
    """THE META ROUTE of a vote / stack / unit fit (lane typed-core-L7, wave 4h; wave 4i: the admission
    is the caller's `_meta_fit_admit`, made before X was admitted, published):
    UNPACK (X as `mx`: a fold's whole base with its rows as the row index,
    the targets and weights at the base rows, THE GIVEN y of a regressor),
    RUN (one META FIT, the GIL released when every nested kind allows it),
    PACK (`ensemble_member_pack_leaves`: the door's attribute names) and THE
    NESTED ADOPTION (each leaf state into its clone's hold, released from
    the META state, as the door's set adopted them).

    THE COLUMN TABLE (lane 7 wave 5; `columns` not None: the public
    MultiOutputRegressor fit): `columns` the per-output float32 columns, each
    of the fold's rows, taken to the base rows one by one (`_meta_take`, as the
    door's deleted `_fit_members_x` took each distinct target) and handed as
    MEMBER_Y_COLUMNS: nothing is interleaved or copied again. The public
    MultiOutputClassifier fit (lane L7d, wave 6; `units.given`) hands its int32
    code columns already taken, its table (a lacking output's re-coded codes),
    each unit's class count and THE UNIT CLASSES (`META_MULTI_HELD_FIT`); a
    re-coded output's column is offered no pin. A regressor's
    GIVEN y is gathered per output (`_given_rows`, column j) only when the
    META state reads it (its MEMBER_READS_Y_GIVEN), as the door's set
    gathered it only for a member that reads it; the caller checked the
    targets' rows in its own words. `codes` and `y`'s 1-D reads are skipped.

    THE GIVEN y is built after the META state answers whether it reads it
    (lane 7 wave 5): before, a fold's given y was gathered for every
    regressor fit, read or not (the door's set gathered it only for a member
    that reads it).

    Per site: loop = one public fit; old = a host finite scan of X / y when
    a member does not test its rows, m packs and m adoptions; new = the
    same scan inside the META FIT (G1: only when a nested kind does not test
    its rows; X only when not held proved, y only for a regressor), m packs,
    m adoptions; no added call, copy or scan."""
    var b = trees_builtins()
    var meta_context = adm.context
    var n = mx.base_rows
    var multi = columns is not None
    var targets = codes
    var yt = PythonObject(None)
    # THE COLUMN TABLE: each output's column at the base rows, and their addresses (the table the FIT reads).
    var taken = Python.list()
    var table = List[Int]()
    if multi and units.given:
        # THE UNIT CLASSES (lane L7d, wave 6): the caller took each column to the base rows and re-coded the
        # lacking ones before its admission; its table is THE COLUMN TABLE.
        taken = columns
        table = units.table.copy()
    elif multi:
        for j in range(len(columns)):  # driver-loop: over the outputs (one take per column, as the door's set)
            var col = _meta_take(mx, columns[j], context)
            _ = py_call(taken.append, col)
            table.append(trees_address(col))
    else:
        # (`codes` given for a regressor: its float32 targets, already admitted by its caller: the public
        # Stacking fit's `y32`, lane L7e wave 6, so they are not converted twice.)
        if not classifier and codes is None:
            targets = _f32_array(y, 1, "y", context)
        # scikit-learn's check_consistent_length: a regressor's float32 y, and (audit A7, wave 5) a classifier's
        # codes, whose length the old Voting / OneVsRest doors never compared with X's (the member then read
        # past them; Calibrated checks first in its own words). One compare per fit.
        if _rows(targets) != mx.n:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: ["
                        + String(mx.n) + ", " + String(_rows(targets)) + "]")
        yt = _meta_take(mx, targets, context)
    var wt = _meta_take(mx, weights, context)
    var given_store = List[Float64]()
    var given_columns = List[List[Float64]]()
    var given_table = List[Int]()
    var pin = 0
    var y_pin = 0
    var w_pin = 0
    var y_tokens = List[Int]()  # THE COLUMN PINS (THE COLUMN TABLE): one token per output column, or none
    var held_box = MetaMultiHeld(List[List[Int32]]())  # THE UNIT CLASSES the FIT reads (filled when given)
    if units.given:
        held_box.held = units.held.copy()
    # The box whose counts settle the pin references (THE PIN REFERENCES): the Stacking fit's, else a public
    # Voting fit's (audit R1-MSE, wave 7), else none (one reference, `call.pin_kept`).
    var refs_at = stack_box if stack_box != 0 else refs_box
    # THE GIL HOOKS (wave 7b lane MSE-D): a public Voting or Stacking fit's box (read by the FIT through
    # `call.params`, never with THE COLUMN TABLE) carries CPython's two thread calls; the FIT is then called with
    # the GIL held (below) and releases it only in the old door's windows.
    var hooked = refs_at != 0 and not multi
    if hooked:
        var gil_box = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=refs_at)
        gil_box[].gil = _meta_gil_hooks()
    if stack_box != 0:
        # THE DOOR'S ROUTE ON A MEMBER'S REFUSAL (audit L7f; a public Stacking fit): True from here until the
        # FIT returned, so a META NEW / FIT that raises sends the public fit to the door's route whole.
        var fit_running = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=stack_box)
        fit_running[].fit_failed = True
    var call = member_new(adm.owner.plan)
    try:
        # The META state's capabilities (the GIL decision below, and whether it reads THE GIVEN y), read
        # once per fit before any input is built.
        var mask = member_call(adm.owner.plan.member, MEMBER_OP_CAPABILITIES, call)
        call.x = MemberMatrix(trees_address(mx.x), n, mx.d)
        if multi:
            call.y = MemberMatrix(Int(table.unsafe_ptr()), n, len(table), MEMBER_I32 if classifier else MEMBER_F32)
            call.flags = MEMBER_Y_COLUMNS
            if units.given:
                # THE UNIT CLASSES: each unit's class count (held or k_j) and the held codes the FIT keeps for the
                # PACK (core `META_MULTI_HELD_FIT`: no second cover pass).
                call.class_counts = Int(units.counts.unsafe_ptr())
                call.params = Int(UnsafePointer(to=held_box))
                call.param_count = META_MULTI_HELD_FIT
        else:
            call.y = MemberMatrix(trees_address(yt), n, 1, MEMBER_I32 if classifier else MEMBER_F32)
            if stack_box != 0:
                # THE DOOR'S FOLDS (lane L7e, wave 6; core `META_STACK_FOLDS_FIT`): the public Stacking fit's
                # folds and its final estimator's inputs, read by the stack FIT through `call.params`.
                call.params = stack_box
                call.param_count = META_STACK_FOLDS_FIT
            elif refs_box != 0:
                # THE PIN REFERENCES of a public Voting fit (audit R1-MSE; core `META_VOTE_REFS_FIT`).
                call.params = refs_box
                call.param_count = META_VOTE_REFS_FIT
        if wt is not None:
            call.weights = MemberMatrix(trees_address(wt), n, 1)
        if mx.draw is not None:
            call.row_index = MemberMatrix(trees_address(mx.draw), mx.n, 1, MEMBER_I32)
        if classifier:
            call.classes = len(classes)
        # THE FOLD'S OWN CODES (audit A7, wave 5; `fold_codes`: CalibratedClassifierCV only): with a fold read
        # in place the META calibrated FIT reads the fold's n codes in index order (its folds, cv checks and
        # scores' targets), which `codes` already are, so it gathers nothing (core/ensemble_member.mojo
        # `_cal_fold_codes`); the old door handed its RUN the same codes. Never for a kind that gathers its
        # rows by the index (y_given would be read as base rows there).
        if fold_codes and classifier and mx.draw is not None:
            call.y_given = MemberMatrix(trees_address(codes), mx.n, 1, MEMBER_I32)
        # THE GIVEN y (lane mf-tail5): y as given, every row (at the base rows of a fold); only when the
        # META state reads it.
        var reads_given = (mask & MEMBER_READS_Y_GIVEN) != 0
        if reads_given and not classifier and y is not None and py_type(y) is context["array_class"]:
            var view = member_given_y(y, Int(py=y.shape[0]), 1 if Int(py=y.ndim) == 1 else Int(py=y.shape[1]),
                                      context["array_class"])
            if multi:
                # THE COLUMN TABLE: output j's given column at the base rows (every row without a fold).
                if view.given() and view.cols == len(table):
                    for j in range(len(table)):  # driver-loop: over the outputs (one gather each, as the door)
                        given_columns.append(_given_rows(view, mx.inv, j, n))
                        if len(given_columns[j]) != n:
                            given_columns = List[List[Float64]]()
                            break
                    if len(given_columns) == len(table):
                        for j in range(len(given_columns)):  # small-loop(the outputs' given column addresses)
                            given_table.append(Int(given_columns[j].unsafe_ptr()))
                        call.y_given = MemberMatrix(Int(given_table.unsafe_ptr()), n, len(table), MEMBER_F64)
            elif view.given() and view.cols == 1:
                if mx.inv is None and view.rows == n:
                    call.y_given = view
                elif mx.inv is not None:
                    given_store = _given_rows(view, mx.inv, -1, n)
                    if len(given_store) == n:
                        call.y_given = MemberMatrix(Int(given_store.unsafe_ptr()), n, 1, MEMBER_F64)
                if stack_box != 0 and view.rows == mx.n:
                    # THE DOOR'S FOLDS: the final estimator's GIVEN y, every row of the fit as given (the door's
                    # `whole_given`: the view itself, no gather).
                    var box = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=stack_box)
                    box[].given_fold = view.data
                    box[].given_dtype = view.dtype
        # THE RESIDENT SCOPE (the door's set offered it, bindings/member_set_door.mojo
        # `member_set_resident`): inside the thread's `resident()` scope the META FIT
        # hands the scope and X's, y's and the weights' pins on to the nested members
        # that keep X resident (core/ensemble_member.mojo `_offer_scope`). One read.
        # THE COLUMN PINS (audit A7b, wave 5): under THE COLUMN TABLE `call.y_pin` is a table of one token per
        # output column (core/member_abi.mojo MEMBER_Y_COLUMNS), as the door's member set offered each unit its
        # own target's reference (`member_set_resident_inputs`); the FIT zeroes the ones a cache took and
        # `_meta_column_pins_settle` returns the rest.
        call.scope = member_scope_word(prep_native_context(context)["family_msel_rows_context"])
        if call.scope != MEMBER_SCOPE_NONE:
            # THE PIN REFERENCES (audit L7f; THE DOOR'S FOLDS only): one reference per nested member on each
            # token, as the door's member sets took one per member (`member_set_pins_take`), so each image's
            # cache may keep one; the stack FIT counts those taken (core `MetaStackFit.pin_refs`).
            # (audit R1-MSE, wave 7: a public Voting fit's `refs_box` takes them the same way.)
            var refs = 1
            if refs_at != 0:
                refs = max(len(active.ests), 1)
                var stack_refs = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=refs_at)
                stack_refs[].pin_refs = refs
            pin = member_pin_take(mx.x, refs)
            if multi:
                for j in range(len(taken)):  # driver-loop: over the outputs (one reference on each column)
                    # A re-coded output's unit reads its re-coded codes, not the column: no reference (the door's
                    # set offered a re-coded unit no target object, `member_set_resident_inputs`).
                    if units.given and units.lacking[j]:
                        y_tokens.append(0)
                    else:
                        y_tokens.append(member_pin_take(taken[j], 1))
            else:
                y_pin = member_pin_take(yt, refs)
            w_pin = member_pin_take(wt, refs) if wt is not None else 0
            call.pin = pin
            call.y_pin = Int(y_tokens.unsafe_ptr()) if multi else y_pin
            call.weights_pin = w_pin
        # THE NESTED FINITE PROOF (G1; split wave 4i): X is scanned only when it is not a held block
        # already proved for this operation, and a regressor's float y under its own flag, so each is
        # scanned at most once per fit, as the door's `_fit_units_drawn` scanned them.
        var held = admitted_held_index(mx.x)
        if held < 0 or not admitted_held_verify(held):
            call.flags = call.flags | MEMBER_X_UNTESTED
        if not classifier:
            call.flags = call.flags | MEMBER_Y_UNTESTED
        try:
            if hooked:
                # THE GIL HOOKS (wave 7b lane MSE-D): a public Voting / Stacking FIT runs with the GIL held and
                # releases it itself in the windows the door's member sets released it at f2ed0dbf1e
                # (bindings/member_set_door.mojo `member_set_run` :572-612: each set's worker phase and
                # GIL_DOOR turns) and around each stacked placement of GIL-free members (the door's
                # `_stack_place`), holding it for the held turns, the X gathers, scans and class passes.
                _ = member_call(adm.owner.plan.member, MEMBER_OP_FIT, call)
            elif (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0:
                with GILReleased(Python()):
                    _ = member_call(adm.owner.plan.member, MEMBER_OP_FIT, call)
            else:
                _ = member_call(adm.owner.plan.member, MEMBER_OP_FIT, call)
        except error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = wt
            _ = yt
            _ = taken
            _ = b
            _meta_pins_settle(call, pin, y_pin, w_pin, refs_at)
            _meta_column_pins_settle(y_tokens)
            pin = 0
            y_pin = 0
            w_pin = 0
            if stack_box != 0:
                # THE DOOR'S ROUTE ON A MEMBER'S REFUSAL (audit L7f): the public Stacking fit runs the door's route
                # whole (its words, its order, its warnings), so nothing is translated or raised here first.
                raise error^
            var hit = meta_nonfinite_member(String(error))
            if hit[0] >= 0 and hit[0] < len(active.ests):
                admitted_finite_refuse(1, String(py_type(active.ests[hit[0]]).__name__), hit[1])
            # CalibratedClassifierCV (wave 4j; failure path only): a base without the scores' native call in
            # the deleted `_cal_native`'s words, and the lacking folds' warnings before a failed fit's words
            # (`meta_state_fail_notices`: the state is still the caller's here, freed below).
            if len(active.ests) > 0:
                meta_cal_scores_refuse(String(error), active.ests[0], context)
            var fails = meta_state_fail_notices(call.state)
            for i in range(len(fails)):  # small-loop(one warning per lacking fold, failure path only)
                member_fit_notices_raise(fails[i], prep_native_context(context))
            # A nested tester's own entry refusal (wave 4j) arrives here as META_NONFINITE with THE
            # nested member that refused (core/ensemble_member.mojo `_fit_set`), named above.
            raise error^
        if stack_box != 0:
            var fit_done = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=stack_box)
            fit_done[].fit_failed = False
        _meta_pins_settle(call, pin, y_pin, w_pin, refs_at)
        _meta_column_pins_settle(y_tokens)
        pin = 0
        y_pin = 0
        w_pin = 0
        call.flags = 0
        if classifier:
            member_labels_hold(fields, classes)
        var leaves = ensemble_member_pack_leaves(model, fields, meta_context, b, adm.owner.plan, call.state)
        _meta_adopt(adm.owner, call.state, leaves)
    finally:
        if pin != 0 or y_pin != 0 or w_pin != 0:
            _meta_pins_settle(call, pin, y_pin, w_pin, refs_at)
        _meta_column_pins_settle(y_tokens)
        member_free(adm.owner.plan, call)
    _ = mx.x  # every view above was read through its address until the pack and the adoptions
    _ = mx.draw
    _ = yt
    _ = wt
    _ = y
    _ = codes  # THE FOLD'S OWN CODES (Calibrated) were read through `call.y_given` by the FIT
    _ = taken  # THE COLUMN TABLE's columns, read in place by the FIT and by the nested states until their pack
    _ = columns
    _ = len(table)
    _ = len(y_tokens)  # written by the FIT through its address (THE COLUMN PINS), settled above
    _ = len(given_store)
    _ = len(given_columns)
    _ = len(given_table)
    _ = len(held_box.held)  # THE UNIT CLASSES, read through `call.params` by the FIT
    _ = len(units.recoded)  # the re-coded columns, read in place by the FIT and the nested states until their pack
    _ = len(units.counts)
    _ = adm.owner.published  # the owner's pins keep the images loaded through the calls above


def _meta_gil_hooks() raises -> MemberGilHooks:
    """THE GIL HOOKS (wave 7b lane MSE-D; core/member_set_run.mojo `MemberGilHooks`): CPython's
    PyEval_SaveThread / PyEval_RestoreThread from the process's one table (resolved once per process), for a
    META FIT this door calls with the GIL held so that the FIT releases it only where the door at f2ed0dbf1e
    released it. Per site: once per public fit; one table read, no lookup by name."""
    var table = cpython_table()
    return MemberGilHooks(table[].PyEval_SaveThread, table[].PyEval_RestoreThread)


def _meta_pins_settle(mut call: MemberCall, pin: Int, y_pin: Int, w_pin: Int, stack_box: Int = 0):
    """After the META FIT returned or raised: each pin reference no nested cache took is dropped
    (THE PIN RULE, as `member_set_pins_return` drops the set's). THE PIN REFERENCES (audit L7f; `stack_box`
    nonzero, a public Stacking fit): the caller took `pin_refs` references on each token and the FIT counted
    the ones the caches took, so the rest are returned (once: the counts are cleared)."""
    if stack_box != 0:
        var held = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=stack_box)
        var refs = held[].pin_refs
        if pin != 0 and refs > held[].pin_taken:
            member_pin_return(pin, refs - held[].pin_taken)
        if y_pin != 0 and refs > held[].y_pin_taken:
            member_pin_return(y_pin, refs - held[].y_pin_taken)
        if w_pin != 0 and refs > held[].weights_pin_taken:
            member_pin_return(w_pin, refs - held[].weights_pin_taken)
        held[].pin_refs = 0
        held[].pin_taken = 0
        held[].y_pin_taken = 0
        held[].weights_pin_taken = 0
        call.pin = 0
        call.y_pin = 0
        call.weights_pin = 0
        return
    if pin != 0 and call.pin_kept == 0:
        member_pin_return(pin, 1)
    if y_pin != 0 and call.y_pin_kept == 0:
        member_pin_return(y_pin, 1)
    if w_pin != 0 and call.weights_pin_kept == 0:
        member_pin_return(w_pin, 1)
    call.pin = 0
    call.y_pin = 0
    call.weights_pin = 0


def _meta_column_pins_settle(mut tokens: List[Int]):
    """THE COLUMN PINS (audit A7b, wave 5) after the META FIT returned or raised: each output column's
    reference no nested cache took (the FIT zeroed the taken ones) is dropped, once (THE PIN RULE, as
    `member_set_pins_return` dropped the door's set's per-unit target references)."""
    for j in range(len(tokens)):  # driver-loop: over the outputs (one reference each, scope fits only)
        if tokens[j] != 0:
            member_pin_return(tokens[j], 1)
            tokens[j] = 0


def _meta_adopt(owner: MemberOwner, state: Int, leaves: MetaPackLeaves) raises:
    """THE NESTED ADOPTION (wave 4h, G2): each packed leaf state becomes its
    clone's held state (`member_held_adopt`, after its pack), and an adopted
    one is released from META state `state` (`META_EXPORT_RELEASE`: its
    handle word 0, nothing freed), so the first predict imports nothing. A
    tree, forest or extra-trees state is not adopted (its own door predicts
    it from the staged X, as the door's set skipped it); a state not adopted
    stays with the META state and is freed with it."""
    for i in range(len(leaves.states)):  # driver-loop: over the nested members (one adoption each)
        var family = leaves.plans[i].family
        if family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES:
            continue
        var u = leaves.indices[i]
        var kept = False
        try:
            kept = member_held_adopt(leaves.clones[i], leaves.entry_plans[i], leaves.contexts[i],
                                     owner.pins[leaves.pin_slots[i]],
                                     leaves.plans[i], leaves.states[i])
        except:
            kept = False
        if kept:
            var release = MemberCall(owner.plan.route, state)
            release.block = META_BLOCK_NESTED
            release.flags = META_EXPORT_RELEASE
            release.classes = u
            _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, release)


# THE VOTE SPLIT (lane bm-meta, 2026-11-22). predict, predict_proba and
# transform of Voting* are UNPACK (`_vote_unpack`: the weights, the class
# count and one typed `VoteMember` per member, read once), RUN
# (xtrees/trees_meta_vote_run.mojo: the native members' calls and the fold,
# no Python) and PACK (the Arrays the caller returns, allocated before RUN so
# that RUN writes into them). Before the split the fold ran here over the
# members' Python outputs: one Array per native member's answer, the same
# glue ops in the same order. A member its family does not serve (a tree,
# forest or extra-trees member, a class without a member mark) answers
# through its door in UNPACK, as before.

comptime _VOTE_SOFT = 0       # predict_proba columns, placed at the member's classes
comptime _VOTE_HARD = 1       # int32 class codes
comptime _VOTE_REGRESS = META_VOTE_REGRESS    # one float32 prediction per row (2; the RUN selector's word)
comptime _VOTE_BLOCK = 3      # a transform block: float32 (n, c) predictions


struct _VoteUnpack(Movable):
    """What `_vote_unpack` read: the typed members, the held native states
    they point into (closed by `_vote_close`; every one may run with no
    GIL), and the Python owners of the door blocks. `blocks`: per member,
    the Python object of its door block (its codes Array for a hard vote),
    None for a native member."""
    var members: List[VoteMember]
    var opened: List[MemberHeldCall]
    var keep: PythonObject
    var blocks: PythonObject
    var native: Int

    def __init__(out self) raises:
        self.members = List[VoteMember]()
        self.opened = List[MemberHeldCall]()
        self.keep = Python.list()
        self.blocks = Python.list()
        self.native = 0


def _vote_door(member: PythonObject, kind: Int, Xa: PythonObject, n: Int, weight: Float64, keep: PythonObject,
               context: PythonObject, answer: PythonObject) raises -> VoteMember:
    """One member's block from its own door (the old per-member path, which
    raises the estimator's own words), its owners kept in `keep`. `answer`:
    the Array its held native state already wrote (`member_held_run`), else
    None and the door is called."""
    if kind == _VOTE_SOFT:
        var scores = answer if answer is not None else meta_member_call(member, "predict_proba", Python.tuple(Xa),
                                                                         context)
        var xa = admit_f32(scores, 2, "sub-estimator output", context, finite=False)
        var cols = _sub_cols(member, context)
        _ = py_call(keep.append, xa.array)
        _ = py_call(keep.append, cols)
        var out = VoteMember(xa.address, Int(py=cols.shape[0]), trees_address(cols), weight)
        _ = xa^
        return out^
    if kind == _VOTE_HARD:
        var codes: PythonObject
        if answer is not None:
            codes = answer if String(answer.dtype) == "<i4" else _i32_vec(answer, "codes", context)
        elif _forest_classifier_member(member, context):
            codes = _member_codes(member, Xa, context)
        else:
            codes = _i32_vec(meta_member_call(member, "predict", Python.tuple(Xa), context), "codes", context)
        _ = py_call(keep.append, codes)
        return VoteMember(trees_address(codes), 1, 0, weight)
    if kind == _VOTE_REGRESS:
        var xa = admit_f32(answer if answer is not None else meta_member_call(member, Python.tuple(Xa), context), 1,
                           "sub-estimator output", context, finite=False)
        _ = py_call(keep.append, xa.array)
        var out = VoteMember(xa.address, 1, 0, weight)
        _ = xa^
        return out^
    var blk = _out2d(answer if answer is not None else meta_member_call(member, Python.tuple(Xa), context), n,
                     context)
    _ = py_call(keep.append, blk.array)
    var out = VoteMember(blk.address, blk.cols, 0, weight)
    _ = blk^
    return out^


def _vote_unpack(model: PythonObject, Xa: PythonObject, kind: Int, classifier: Bool, weights: PythonObject,
                 context: PythonObject) raises -> _VoteUnpack:
    """UNPACK of a vote: per fitted member its held native state when its
    family serves the operation (`_member_open`), else its door's block."""
    var nk = trees_keys()
    return _vote_unpack_of(_attr(model, nk[].k_estimators_, Python.list()), Xa, kind, classifier, weights, context)


def _vote_unpack_of(members: PythonObject, Xa: PythonObject, kind: Int, classifier: Bool, weights: PythonObject,
                    context: PythonObject) raises -> _VoteUnpack:
    """`_vote_unpack` over the fitted `members` (a list)."""
    var n = _rows(Xa)
    var got = _VoteUnpack()
    try:
        _vote_unpack_members(got, members, Xa, n, kind, classifier, weights, context)
        # The native members' plans by address, now that `got.opened` is
        # final: RUN reads them in place.
        for i in range(len(got.members)):  # driver-loop: over members
            if got.members[i].native:
                got.members[i].plan = Int(UnsafePointer(to=got.opened[got.members[i].plan].held.plan))
    except e:
        _vote_close(got)
        raise e^
    return got^


def _vote_unpack_members(mut got: _VoteUnpack, members: PythonObject, Xa: PythonObject, n: Int, kind: Int,
                         classifier: Bool, weights: PythonObject, context: PythonObject) raises:
    var operation = MEMBER_OP_PREDICT_PROBA if kind == _VOTE_SOFT else MEMBER_OP_PREDICT
    for i in range(len(members)):  # driver-loop: over members (admission, once each)
        var e = members[i]
        var weight = Float64(py=weights[i]) if weights is not None else 1.0
        # A classifier's float32 transform block is its door's (its predict
        # labels as float32), as before.
        var native = not (kind == _VOTE_BLOCK and classifier)
        if native:
            var opened = _member_open(e, Xa, operation, classifier and kind != _VOTE_BLOCK, context,
                                      1 if kind == _VOTE_REGRESS else 0)
            if opened.served and not opened.gil_free:
                # A kind that must run with the GIL held answers here, on the
                # public thread with the GIL held, as before the split; RUN
                # then holds no lock any member call released before.
                var answer = PythonObject(None)
                try:
                    answer = member_held_run(opened, trees_address(Xa), n, _cols(Xa), context)
                finally:
                    member_held_close(opened)
                got.members.append(_vote_door(e, kind, Xa, n, weight, got.keep, context, answer))
                _ = py_call(got.blocks.append, got.keep[len(got.keep) - 1])
                continue
            if opened.served:
                var class_cols = 0
                if kind == _VOTE_SOFT:
                    var cols = _sub_cols(e, context)
                    _ = py_call(got.keep.append, cols)
                    class_cols = trees_address(cols)
                # The plan's address is set once every member is opened
                # (`_vote_plans`): `got.opened` may still grow here.
                got.members.append(VoteMember(len(got.opened), opened.held.state, operation, opened.cols,
                                              opened.dtype, class_cols, weight))
                got.native += 1
                got.opened.append(opened^)
                _ = py_call(got.blocks.append, PythonObject(None))
                continue
        got.members.append(_vote_door(e, kind, Xa, n, weight, got.keep, context, PythonObject(None)))
        _ = py_call(got.blocks.append, got.keep[len(got.keep) - 1])


def _vote_close(mut got: _VoteUnpack):
    for i in range(len(got.opened)):  # driver-loop: over the opened native members
        member_held_close(got.opened[i])


def _vote_run(model: PythonObject, Xa: PythonObject, kind: Int, classifier: Bool, soft: Bool, k: Int,
              weights: PythonObject, glue: EntryRef, acc: Int, codes: Int, width: Int,
              context: PythonObject) raises:
    """UNPACK, RUN with the GIL released when any member is native (each is
    of a kind that may run without it: the others answered in UNPACK), and
    the fallback rule: a native member that refuses is asked through its door
    (which raises the estimator's words) and the vote runs again."""
    var got = _vote_unpack(model, Xa, kind, classifier, weights, context)
    var rows = VoteRows(trees_address(Xa), _rows(Xa), _cols(Xa))
    var nk = trees_keys()
    var members = _attr(model, nk[].k_estimators_, Python.list())
    while True:  # driver-loop: over refusals (at most one round per native member)
        var refused = VOTE_ALL_ANSWERED
        try:
            if got.native > 0:
                with GILReleased(Python()):
                    refused = meta_vote_dispatch(glue, rows, got.members, kind, soft, k, acc, codes, width)
            else:
                refused = meta_vote_dispatch(glue, rows, got.members, kind, soft, k, acc, codes, width)
        except e:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = members
            _ = got
            _vote_close(got)
            raise e^
        if refused == VOTE_ALL_ANSWERED:
            break
        var weight = got.members[refused].weight
        got.members[refused] = _vote_door(members[refused], kind, Xa, rows.n, weight, got.keep, context,
                                          PythonObject(None))
        got.native -= 1
        meta_f64_zero(acc, rows.n * (width if width > 0 else (1 if kind == _VOTE_REGRESS else k)))
    _vote_close(got)
    _ = Xa  # the rows are read through RUN
    _ = got.keep  # the door blocks are read through RUN


def _check_meta_x(model: PythonObject, X: PythonObject, context: PythonObject) raises -> _MetaX:
    """`_check_x` of a predict / transform / score whose X may be a
    model-selection fold (lane vdf-meta4): fitted check, then `_meta_x_fit`
    (a DeviceRows fold on a GPU route: its host base and its rows, nothing
    gathered), then the feature count."""
    var nk = trees_keys()
    if not _truthy(_attr(model, nk[].k__fitted, PythonObject(False))):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var mx = _meta_x_fit(X, context)
    trees_check_features(mx.d, Int(py=_attr(model, nk[].k_n_features_in_, PythonObject(0))))
    return mx^


def _fold_scope(mx: _MetaX, context: PythonObject) raises -> Int:
    """THE FOLD FROM THE STORE (lane vdf-meta5): the resident scope a
    predict / transform / score over `mx` reads its fold in, model
    selection's (`family_msel_rows_context`), or MEMBER_SCOPE_NONE when `mx`
    holds no fold (nothing is indexed). One slot read per public operation."""
    if mx.draw is None:
        return MEMBER_SCOPE_NONE
    return member_scope_word(py_item(prep_native_context(context), PythonObject("family_msel_rows_context")))


def _fold_open(mut got: _VoteUnpack, member: PythonObject, x: PythonObject, operation: Int, classifier: Bool,
               regressor_width: Int, class_cols: Int, weight: Float64, check_kind: Bool,
               context: PythonObject) -> Bool:
    """THE FOLD FROM THE STORE (lane vdf-meta5; the admission vdf-meta4's
    `_vote_run_indexed` made inline, now shared by every meta predict that
    reads a fold by number): one fitted member opened on its held native
    state over the fold's base `x` and appended to `got` as a native
    `VoteMember`, True; False, with nothing appended and the opened state
    closed, when its family does not serve it without the GIL or (when
    `check_kind`: once per member per public operation) its kind does not
    read a row index and a scope (`member_kind_capabilities`, kind-exact).
    The caller then admits the fold's rows and runs its gathered path.
    Never raises."""
    var opened = _member_open(member, x, operation, classifier, context, regressor_width)
    if not (opened.served and opened.gil_free):
        if opened.served:
            member_held_close(opened)
        return False
    if check_kind:
        var mask = 0
        try:
            mask = member_kind_capabilities(opened.held.plan)
        except:
            mask = 0
        if (mask & MEMBER_CAN_ROW_INDEX) == 0 or (mask & MEMBER_CAN_SCOPE) == 0:
            member_held_close(opened)
            return False
    got.members.append(VoteMember(len(got.opened), opened.held.state, operation, opened.cols, opened.dtype,
                                  class_cols, weight))
    got.native += 1
    got.opened.append(opened^)
    return True


def _fold_plans(mut got: _VoteUnpack):
    """The native members' plans by address, once `got.opened` is final
    (RUN reads them in place)."""
    for i in range(len(got.members)):  # driver-loop: over members
        if got.members[i].native:
            got.members[i].plan = Int(UnsafePointer(to=got.opened[got.members[i].plan].held.plan))


struct _FoldPin(Movable):
    """THE PIN RULE, ONE REFERENCE PER CALL (lane vdf-meta4's accounting,
    shared by every indexed meta RUN since lane vdf-meta5): `calls`
    references on the owner of X's host words, one per member call of the
    RUN, each member's answer in its own byte (`VoteRows.took_each`);
    `settle` returns the references no cache took, after the RUN, whether it
    returned or raised."""
    var took: List[UInt8]
    var pin: Int
    var calls: Int

    def __init__(out self, source: PythonObject, calls: Int):
        self.calls = calls
        self.took = List[UInt8](length=max(calls, 1), fill=UInt8(0))
        self.pin = member_pin_take(source, calls)

    def rows(self, x: Int, base_rows: Int, d: Int, index: Int, count: Int, scope: Int) -> VoteRows:
        """THE INDEXED ROWS: `count` int32 row numbers at `index` of the base
        at `x` (`base_rows` x `d`), the scope and this pin offered on every
        member call, one answer byte per member."""
        var rows = VoteRows(x, base_rows, d, index, count, scope, self.pin,
                            Int(self.took.unsafe_ptr()) if self.pin != 0 else 0)
        rows.took_each = True
        return rows^

    def settle(mut self):
        var taken = 0
        for j in range(self.calls):  # driver-loop: over the member calls (one answer byte each)
            if self.took[j] != UInt8(0):
                taken += 1
        member_pin_return(self.pin, self.calls - taken)
        self.pin = 0
        self.calls = 0


def _vote_run_indexed(model: PythonObject, mx: _MetaX, kind: Int, classifier: Bool, soft: Bool, k: Int,
                      weights: PythonObject, glue: EntryRef, acc: Int, codes: Int, width: Int, scope: Int,
                      context: PythonObject) raises -> Bool:
    """THE FOLD FROM THE STORE (lane vdf-meta4): a vote over a fold `mx`
    (its host base and int32 rows) with every member opened on its held
    native state over the base and handed the fold's row index, the
    resident `scope` and one pin reference per member call
    (xtrees/trees_meta_vote_run.mojo THE INDEXED ROWS, `took_each`), so its
    device takes the fold's rows out of the base model selection keeps
    resident: no row of the fold is gathered on the host. Asked only when
    every member is served natively without the GIL and its kind reads a row
    index and a scope (`_fold_open`); False, with `acc` zeroed and nothing
    else written, otherwise or when a member call refuses: the caller then
    admits the fold's rows (`_x_array`) and runs the vote as before (the
    fallback rule, whose doors raise the members' own words). Same rows in
    the same order as the gathered block: same bits."""
    if kind == _VOTE_BLOCK and classifier:
        return False  # a classifier's transform block is its door's
    var nk = trees_keys()
    var members = _attr(model, nk[].k_estimators_, Python.list())
    var operation = MEMBER_OP_PREDICT_PROBA if kind == _VOTE_SOFT else MEMBER_OP_PREDICT
    var got = _VoteUnpack()
    var answered = False
    try:
        var opened_all = True
        for i in range(len(members)):  # driver-loop: over members (admission, once each)
            var e = members[i]
            var weight = Float64(py=weights[i]) if weights is not None else 1.0
            var class_cols = 0
            if kind == _VOTE_SOFT:
                var cols = _sub_cols(e, context)
                _ = py_call(got.keep.append, cols)
                class_cols = trees_address(cols)
            if not _fold_open(got, e, mx.x, operation, classifier and kind != _VOTE_BLOCK,
                              1 if kind == _VOTE_REGRESS else 0, class_cols, weight, True, context):
                opened_all = False
                break
        if opened_all:
            _fold_plans(got)
            var pin = _FoldPin(mx.x, len(got.members))
            var rows = pin.rows(trees_address(mx.x), mx.base_rows, mx.d, trees_address(mx.draw), mx.n, scope)
            var refused = VOTE_ALL_ANSWERED
            try:
                try:
                    with GILReleased(Python()):
                        refused = meta_vote_dispatch(glue, rows, got.members, kind, soft, k, acc, codes, width)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = got
                    raise released_error^
            finally:
                pin.settle()
            answered = refused == VOTE_ALL_ANSWERED
    except e:
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = mx.x  # the rows are read through RUN
    _ = mx.draw
    _ = got.keep  # the class columns are read through RUN
    if not answered:
        meta_f64_zero(acc, mx.n * (width if width > 0 else (1 if kind == _VOTE_REGRESS else k)))
    return answered


def _vote_run_x(model: PythonObject, X: PythonObject, mx: _MetaX, kind: Int, classifier: Bool, soft: Bool, k: Int,
                weights: PythonObject, glue: EntryRef, acc: Int, codes: Int, width: Int,
                context: PythonObject) raises:
    """`_vote_run` over `_check_meta_x`'s `mx` (lane vdf-meta4): a fold
    inside model selection's resident scope is voted FROM THE STORE
    (`_vote_run_indexed`); a fold it does not serve has its rows admitted
    (`_x_array`, the host gather every opted-in meta predict made before);
    any other X is `mx.x` itself. `codes` (vote_codes_run) is written last by
    the RUN, so a refused indexed round leaves nothing there to undo."""
    if mx.draw is None:
        _vote_run(model, mx.x, kind, classifier, soft, k, weights, glue, acc, codes, width, context)
        return
    var scope = _fold_scope(mx, context)
    if scope != MEMBER_SCOPE_NONE and _vote_run_indexed(model, mx, kind, classifier, soft, k, weights, glue, acc,
                                                        codes, width, scope, context):
        return
    _vote_run(model, _x_array(X, context), kind, classifier, soft, k, weights, glue, acc, codes, width, context)


# MOVED (lane FW-ENS, wave 6): `_vote_zero` and `_vote_dispatch`, unchanged, to core/ensemble_meta_run.mojo
# (`meta_f64_zero`, which core `_zero_dst` also calls now; `meta_vote_dispatch`); the door calls them.


def _voting_predict_proba(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    if String(_attr(model, nk[].k_voting, PythonObject(""))) == "hard":
        raise Error("AttributeError: predict_proba is not available when voting='hard'")
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta4)
    var xt = _xt(py_fields(model), context)
    var k = Int(py=_attr(model, nk[].k_n_classes_, PythonObject(0)))
    var n = mx.n
    var acc = _class_zero(xt, n * k, context)
    _vote_run_x(model, X, mx, _VOTE_SOFT, True, True, k, _voting_weights(model), _xr(xt), trees_address(acc), 0, 0,
                context)
    return trees_reshape(acc, Python.tuple(n, k), context)


def _voting_predict(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    return trees_decode_labels(_attr(model, nk[].k_classes_, PythonObject(None)), _voting_codes(model, X, context), context)


def _voting_codes(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`VotingClassifier.predict` before its decode: int32 codes into
    `classes_`."""
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta4)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var nk = trees_keys()
    var k = Int(py=_attr(model, nk[].k_n_classes_, PythonObject(0)))
    var soft = String(_attr(model, nk[].k_voting, PythonObject(""))) == "soft"
    var acc = _class_zero(xt, n * k, context)
    var out = admitted_vector(n, "<i4", context)
    _vote_run_x(model, X, mx, _VOTE_SOFT if soft else _VOTE_HARD, True, soft, k, _voting_weights(model), _xr(xt),
                trees_address(acc), trees_address(out), 0, context)
    _ = acc  # the scratch is written through RUN
    return out


def _voting_transform(model: PythonObject, X: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta4)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var nk = trees_keys()
    var m = len(_attr(model, nk[].k_estimators_, Python.list()))
    var soft = classifier and String(_attr(model, nk[].k_voting, PythonObject(""))) == "soft"
    var k = Int(py=_attr(model, nk[].k_n_classes_, PythonObject(0))) if classifier else 1
    var width = m * k if soft else m
    var out = _zeros(n * width, context)
    _vote_run_x(model, X, mx, _VOTE_SOFT if soft else _VOTE_BLOCK, classifier, soft, k, PythonObject(None),
                _xr(xt), trees_address(out), 0, width, context)
    return trees_reshape(out, Python.tuple(n, width), context)


def _voting_regress(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`VotingRegressor.predict`: the weighted average of the members'
    predictions."""
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta4)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var acc = _zeros(n, context)
    _vote_run_x(model, X, mx, _VOTE_REGRESS, False, False, 1, _voting_weights(model), _xr(xt), trees_address(acc), 0,
                0, context)
    return acc


# ---------------------------------------------------------------- Stacking


def _stack_method(model: PythonObject, est: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    """`_StackingBase._method`."""
    var nk = trees_keys()
    var method = _attr(model, nk[].k_stack_method, PythonObject("auto"))
    if String(method) != "auto":
        return method
    if classifier:
        if prep_estimator_has(est, "predict_proba", context):
            return PythonObject("predict_proba")
        if prep_estimator_has(est, "decision_function", context):
            return PythonObject("decision_function")
    return PythonObject("predict")


def _stack_kind(method: String) -> Int:
    if method == "predict_proba":
        return STACK_PROBA
    if method == "decision_function":
        return STACK_DECISION
    return STACK_PREDICT


def _stack_door(member: PythonObject, kind: Int, Xs: PythonObject, n: Int, class_cols: Int, keep: PythonObject,
                answer: PythonObject, context: PythonObject) raises -> VoteMember:
    """One member's float32 (n, c) block from its own door (`_StackingBase._out`
    before the column choice: the internal float32 predict door, or the
    named method's door, which raises the estimator's own words), or from
    the Array its held state already wrote (`answer`)."""
    var out = answer
    if out is None:
        if kind == STACK_PREDICT:
            out = meta_member_call(member, Python.tuple(Xs), context)
        else:
            out = meta_member_call(member, "predict_proba" if kind == STACK_PROBA else "decision_function",
                                   Python.tuple(Xs), context)
    var blk = _out2d(out, n, context)
    _ = py_call(keep.append, blk.array)
    var got = VoteMember(blk.address, blk.cols, class_cols, 1.0)
    _ = blk^
    return got


def _stack_place(glue: EntryRef, members: PythonObject, kinds: List[Int], Xs: PythonObject, k: Int, binary: Bool,
                 meta: Int, meta_rows: Int, width: Int, place: Int, col0: Int, with_classes: Bool,
                 context: PythonObject) raises -> List[Int]:
    """UNPACK of the stacked outputs of `members` over the rows `Xs` (a
    float32 C-order Array): per member its held native state when its family
    serves the call (`_member_open`: predict as a regressor's float32
    predict, `_predict32`; predict_proba / decision_function as a
    classifier's, `_member_scores`), else its door's block; a kind that
    needs the GIL answers here. RUN `stack_place_run` (the GIL released when
    a member is native) into `meta` at the rows `place`; the fallback rule
    on a refusal. `with_classes`: each member's class columns and count are
    read (a cv fold's members, which may lack a class); a member fitted on
    every row saw every class. Answers the columns each member took."""
    var n = _rows(Xs)
    var got = _VoteUnpack()
    var counts = List[Int](capacity=len(members))
    var widths = List[Int](capacity=len(members))
    try:
        for i in range(len(members)):  # driver-loop: over members (admission, once each)
            var e = members[i]
            var kind = kinds[i]
            var classifier = kind != STACK_PREDICT
            var class_cols = 0
            var count = 0
            if classifier and with_classes:
                var cols = _sub_cols(e, context)
                _ = py_call(got.keep.append, cols)
                class_cols = trees_address(cols)
                count = Int(py=cols.shape[0])
            counts.append(count)
            var operation = MEMBER_OP_PREDICT if kind == STACK_PREDICT else (
                MEMBER_OP_PREDICT_PROBA if kind == STACK_PROBA else MEMBER_OP_DECISION)
            var opened = _member_open(e, Xs, operation, classifier, context)
            if opened.served and opened.gil_free:
                got.members.append(VoteMember(len(got.opened), opened.held.state, operation, opened.cols,
                                              opened.dtype, class_cols, 1.0))
                got.native += 1
                got.opened.append(opened^)
                continue
            var answer = PythonObject(None)
            if opened.served:
                try:
                    answer = member_held_run(opened, trees_address(Xs), n, _cols(Xs), context)
                finally:
                    member_held_close(opened)
            got.members.append(_stack_door(e, kind, Xs, n, class_cols, got.keep, answer, context))
        for i in range(len(got.members)):  # driver-loop: over members
            if got.members[i].native:
                got.members[i].plan = Int(UnsafePointer(to=got.opened[got.members[i].plan].held.plan))
        var rows = VoteRows(trees_address(Xs), n, _cols(Xs))
        var start = 0
        while True:  # driver-loop: over refusals (at most one round per native member)
            var refused = VOTE_ALL_ANSWERED
            if got.native > 0:
                with GILReleased(Python()):
                    refused = stack_place_run(glue, rows, got.members, kinds, counts, k, binary, meta, meta_rows,
                                              width, place, col0, widths, start)
            else:
                refused = stack_place_run(glue, rows, got.members, kinds, counts, k, binary, meta, meta_rows,
                                          width, place, col0, widths, start)
            if refused == VOTE_ALL_ANSWERED:
                break
            got.members[refused] = _stack_door(members[refused], kinds[refused], Xs, n,
                                               got.members[refused].class_cols, got.keep, PythonObject(None),
                                               context)
            got.native -= 1
            start = refused
    except e:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = got
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = Xs  # the rows are read through RUN
    _ = got.keep  # the door blocks and class columns are read through RUN
    return widths^


def _stack_place_indexed(glue: EntryRef, members: PythonObject, kinds: List[Int], Xa: PythonObject, n: Int, d: Int,
                         rows_at: PythonObject, place: PythonObject, scope: Int, k: Int, binary: Bool, meta: Int,
                         meta_rows: Int, width: Int, mut widths: List[Int], check_kind: Bool,
                         context: PythonObject) raises -> Bool:
    """THE FOLD ROWS BY NUMBER (lane vdf-meta3): `_stack_place` of the rows
    `rows_at` (int32 row numbers of the whole X `Xa`, `n` x `d`: a cv fold's
    test rows inside fit, a model-selection fold's rows at predict, lane
    vdf-meta5) without gathering them: every member is opened on its held
    native state and handed X, the row index, the resident `scope` and one
    pin reference per member call (xtrees/trees_meta_vote_run.mojo THE
    INDEXED ROWS, `_FoldPin`), so its device takes the rows out of the X the
    scope keeps resident. `check_kind`: each member's kind is asked whether
    it reads a row index and a scope (`_fold_open`); False when the caller
    already asked (fit: its mask, once per fit). False, with nothing placed
    that a gathered `_stack_place` does not place again, when a member is
    not served natively without the GIL or a member call refuses: the caller
    then gathers the rows and runs `_stack_place` (the fallback rule, whose
    doors raise the members' own words). Same rows in the same order as the
    gathered block: same bits. `place`: the int32 rows of the meta block the
    outputs go to (the fold's positions; `rows_at` is the same rows in X as
    the members read them)."""
    var count = Int(py=rows_at.shape[0])
    var got = _VoteUnpack()
    var counts = List[Int](capacity=len(members))
    var placed = False
    try:
        for i in range(len(members)):  # driver-loop: over members (admission, once each)
            var e = members[i]
            var kind = kinds[i]
            var classifier = kind != STACK_PREDICT
            var class_cols = 0
            var held = 0
            if classifier:
                var cols = _sub_cols(e, context)
                _ = py_call(got.keep.append, cols)
                class_cols = trees_address(cols)
                held = Int(py=cols.shape[0])
            counts.append(held)
            var operation = MEMBER_OP_PREDICT if kind == STACK_PREDICT else (
                MEMBER_OP_PREDICT_PROBA if kind == STACK_PROBA else MEMBER_OP_DECISION)
            if not _fold_open(got, e, Xa, operation, classifier, 0, class_cols, 1.0, check_kind, context):
                _vote_close(got)
                return False
        _fold_plans(got)
        var pin = _FoldPin(Xa, len(got.members))
        var rows = pin.rows(trees_address(Xa), n, d, trees_address(rows_at), count, scope)
        var place_at = trees_address(place)
        var refused = VOTE_ALL_ANSWERED
        try:
            try:
                with GILReleased(Python()):
                    refused = stack_place_run(glue, rows, got.members, kinds, counts, k, binary, meta, meta_rows, width,
                                              place_at, 0, widths, 0)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = got
                raise released_error^
        finally:
            pin.settle()
        placed = refused == VOTE_ALL_ANSWERED
    except e:
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = Xa  # the rows are read through RUN
    _ = rows_at
    _ = place
    _ = got.keep  # the class columns are read through RUN
    return placed


def _meta_rows_resident(Xa: PythonObject, n: Int, d: Int, context: PythonObject) raises -> Bool:
    """UNPACK, once per fit (lane vdf-meta3): whether a meta fit that reads
    its cv folds BY ROW NUMBER (`_fit_units_drawn`) runs inside a resident
    scope of its own, as CalibratedClassifierCV's (`_cal_rows_resident`): X
    a non-empty float32 C-order block and the fit on a GPU route. A member
    whose image reads a row index and keeps X resident then reads X once for
    the whole fit and takes each fold's rows on the device; a host image's
    member gathers its rows on its worker. device="cpu" beside a GPU set (the
    CPU run context) enters none: same rows, same order."""
    if n <= 0 or d <= 0 or String(py=Xa.dtype) != "<f4" or String(py=Xa.order) != "C":
        return False
    var nk = trees_keys()
    return not (py_get(context, nk[].k_device_cpu_context) is context)


def _stacking_fit(model: PythonObject, X: PythonObject, y_full: PythonObject, codes: Bool, splits: PythonObject,
                  final: PythonObject, sample_weight: PythonObject, classifier: Bool, y_given: PythonObject,
                  context: PythonObject) raises -> PythonObject:
    """`_StackingBase._fit_stack`. `y_full` is the int32 codes (classifier)
    or the float32 targets (regressor). `y_given` (a regressor; None for a
    classifier): y as the door was given it, THE GIVEN y of a member that
    reads it (lane mf-tail5).

    THE FOLD ROWS BY NUMBER (lane vdf-meta3): the cv folds' train rows are
    the member set's row draws over the one X (`_fit_units_drawn`) and the
    test rows the stacking RUN's row index (`_stack_place_indexed`), inside
    one resident scope (`_meta_rows_resident`): X goes up once for the
    whole fit and nothing comes down between the folds. Before, each fold's
    train and test sides were `_gather` (all of X uploaded, the rows
    gathered and DOWNLOADED, per fold, then uploaded again by every member).
    Same rows in the same order: no bit change.

    THE ONE DECISION (lane L7e, wave 6; orchestrator decision of wave 6): one META admission per fit, from
    the configuration alone (no row read), before X: when it serves every base (each base's member has the
    stack method its `stack_method` names, and the final estimator a native fit), the fit is ONE META member
    FIT with the door's folds and routes moved in (`_stacking_member_fit`, core/ensemble_member.mojo
    `_fit_stack` under `META_STACK_FOLDS_FIT`); otherwise (a base whose family has no native stack method,
    served through its own public method: ADAPTER work) the door's route below, whole and unchanged. Never a
    mix inside one fit."""
    # THE ONE DECISION: the admission's failure is swallowed (`_meta_fit_admit`): the door's route then raises
    # its own words in its own order.
    var fields = py_fields(model)
    var labels = _attr(model, PythonObject("classes_"), Python.list()) if classifier else PythonObject(None)
    var adm = _meta_fit_admit(model, fields, labels, context)
    var served = adm.owner.published
    if served and sample_weight is not None:
        # Sample weights: every nested kind must take them (the META kind mask: all of them, core `_kind_mask`),
        # as the door's member sets asked each member (`member_set_admit` needs MEMBER_CAN_SAMPLE_WEIGHT and
        # refuses in its words): else the door's route, whose set raises those words. One kind question per
        # weighted fit (one META state minted, asked, released); no answer: the door's route.
        try:
            served = (member_kind_capabilities(adm.owner.plan) & MEMBER_CAN_SAMPLE_WEIGHT) != 0
        except:
            served = False
    # THE FOLD IN PLACE (lane vdf-meta3): a DeviceRows fold is read out of its base (`_meta_x_fit`); the cv
    # folds' rows are then composed inside it (`_meta_compose`).
    var mx = _meta_x_fit(X, context)
    var mctx = PythonObject(None)
    var scope = PythonObject(None)
    var scoped = _meta_rows_resident(mx.x, mx.base_rows, mx.d, context)
    if scoped:
        mctx = prep_native_context(context)
        # Inside model selection's own `resident()` scope (a fold read in place: its base is already resident
        # there) no second scope is entered: the members find the base in the caller's.
        if member_scope_word(py_item(mctx, PythonObject("family_msel_rows_context"))) == MEMBER_SCOPE_NONE:
            scope = _cal_scope_open(mctx)
    try:
        # THE DOOR'S ROUTE ON A MEMBER'S REFUSAL (audit L7f): a META NEW / FIT that raised (`_stacking_member_fit`
        # answers False, nothing fitted) sends this fit to the door's route whole, in the same scope.
        if not served or not _stacking_member_fit(adm, model, fields, mx, y_full, splits, final, sample_weight,
                                                  classifier, y_given, scoped, context):
            _ = _stacking_fit_run(model, mx, y_full, codes, splits, final, sample_weight, classifier, y_given,
                                  scoped, context)
    finally:
        if scope is not None:
            _cal_scope_close(scope, mctx)
    return model


def _stacking_member_fit(adm: _MetaAdmitted, model: PythonObject, fields: PythonObject, mx: _MetaX,
                         y_full: PythonObject, splits: PythonObject, final: PythonObject, sample_weight: PythonObject,
                         classifier: Bool, y_given: PythonObject, scoped: Bool, context: PythonObject) raises -> Bool:
    """THE META ROUTE of a public Stacking fit (lane L7e, wave 6; THE ONE DECISION in `_stacking_fit`): UNPACK
    in the door's order (`_stacking_fit_run` at e9704b4913: the members, the final estimator's member check,
    the device, the weights, `estimators_` emptied, n_jobs' words), the door's folds (`splits`, read once by
    `_splits` in the public UNPACK, fold positions) and the final estimator's inputs handed in THE DOOR'S
    FOLDS (`MetaStackFit`) -> one META FIT (`_meta_member_fit_units`: X as `mx`, a fold's whole base read by
    its row index, the targets and weights at its rows, THE GIVEN y of a regressor, the resident scope and the
    pins) -> PACK and THE NESTED ADOPTION. Routes, door (e9704b4913) -> member (core/ensemble_member.mojo):
    the fold rows by number in the resident scope (`_fit_units_drawn` draws + `member_set_resident`) ->
    `_fit_stack` `_set_of_call` / `_stack_fit_offered` (THE PIN REFERENCES, audit L7f: one reference per
    member on each token, every image's cache offered, as `member_set_pins_take`); the test rows read by number
    (`_stack_place_indexed`) -> `_fit_stack` THE TEST ROWS BY NUMBER (`VoteRows` with the index, scope and
    the pin, one answer byte per member call, as `_FoldPin`); the fold in place (`_meta_compose`,
    `_meta_take`) -> `_stack_reads_index` + the composed rows; the `_splits` row check and fold refusals ->
    unchanged, in the public UNPACK before X (the FIT computes none).

    THE DOOR'S ROUTE ON A MEMBER'S REFUSAL (audit L7f, wave 6): answers False when the META NEW / FIT raised
    (`MetaStackFit.fit_failed`): nothing was fitted or written but the door's own empty `estimators_`, and the
    caller then runs the door's route whole, which fits what the door fitted (a member call refused mid-run:
    the door asked the estimator's public method, `_stack_door`) and refuses in its words, in its order, leaving
    the attributes it set before its failure (`stack_method_`, `_widths_`, `named_estimators_`,
    `final_estimator_`). No configuration-only admission can know these (they depend on the rows): the width
    probe's or a fold's gathered placement's refused member call (core `_fit_stack` `_raise_member`), a nested
    fit's refusal (`_fit_set`), a non-finite X / y / meta block (`_prove_nested_finite`, the final's proof).

    Per site: loop = one public fit; old = the door's member sets (one admission per member and per fold
    unit, their scans, fits, packs and adoptions), its head and fold gathers and placements; new = one META
    admission (made by `_stacking_fit` for the decision), the same scans (X once), fits, gathers and
    placements in the FIT, m + 1 packs and adoptions; no added copy, scan or upload. A failing META FIT
    (failure path) then pays the door's route too."""
    var owner = _owner(model)
    var nk = trees_keys()
    var active = _active(_attr(model, nk[].k_estimators, PythonObject(None)), owner, context)
    _require_member(final, owner, context)
    var all_names = py_call(trees_builtins().list, active.names)
    var all_ests = py_call(trees_builtins().list, active.ests)
    _ = py_call(all_names.append, PythonObject("final_estimator"))
    _ = py_call(all_ests.append, final)
    # The members and the final estimator run on the ensemble's device (bindings/trees_meta_device_door.mojo):
    # read once per fit, checked before any fit, as the door.
    var device = py_get(fields, "device")
    var origin = meta_device_origin(model, device)
    meta_members_device(device, all_ests, owner, origin, context, trees_builtins())
    var sw = _member_weights(all_names, all_ests, sample_weight, mx.n, context)
    _set(model, "estimators_", Python.list())  # the door's empty member list, set before any fit
    _ = native_unit_jobs(_attr(model, nk[].k_n_jobs, PythonObject(None)), owner)  # its words only (the META FIT runs its own workers)
    # THE DOOR'S FOLDS: the fold positions of `splits` (alive to the end of this call) and the final
    # estimator's own targets and weights (the fold's rows, as the door's final fit read them).
    var box = MetaStackFit(mx.n)
    for f in range(len(splits)):  # driver-loop: over the cv folds (their fold positions' addresses, once each)
        var tr = splits[f][0]
        var te = splits[f][1]
        box.train_at.append(trees_address(tr))
        box.train_n.append(Int(py=tr.shape[0]))
        box.test_at.append(trees_address(te))
        box.test_n.append(Int(py=te.shape[0]))
    box.y_fold = trees_address(y_full)
    box.w_fold = trees_address(sw) if sw is not None else 0
    box.resident = scoped
    var classes = _attr(model, PythonObject("classes_"), Python.list()) if classifier else PythonObject(None)
    var units = _MultiUnits()
    var box_at = Int(UnsafePointer(to=box))
    var fitted = True
    try:
        _meta_member_fit_units(adm, model, fields, classifier, mx, y_full, y_full if classifier else y_given, sw,
                               classes, Active(all_names, all_ests), context, PythonObject(None), units, False,
                               box_at)
    except error:
        # THE DOOR'S ROUTE ON A MEMBER'S REFUSAL (audit L7f): the META NEW / FIT raised (failure path only).
        var flag = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=box_at)
        if not flag[].fit_failed:
            raise error^
        fitted = False
    _ = splits  # the fold positions were read through THE DOOR'S FOLDS by the FIT
    _ = y_full
    _ = sw
    _ = y_given
    _ = len(box.train_at)  # read through `call.params` by the FIT
    _ = box.n
    return fitted


def _stacking_fit_run(model: PythonObject, mx: _MetaX, y_full: PythonObject, codes: Bool, splits: PythonObject,
                      final: PythonObject, sample_weight: PythonObject, classifier: Bool, y_given: PythonObject,
                      scoped: Bool, context: PythonObject) raises -> PythonObject:
    """`_stacking_fit`'s body over the admitted X `mx` (X, or a fold's base
    with its rows); `scoped`: inside the resident scope `_stacking_fit`
    entered. The cv folds' rows (`splits`, fold positions) are composed
    into rows of `mx.x` for every read of X; the meta features, the final
    estimator's fit and the placement keep fold positions."""
    var owner = _owner(model)
    var xt = _xt(py_fields(model), context)
    # This call owns the admitted X, y and optional weight storage. Member
    # fits cannot replace these local owners. A subsequent fit admits afresh.
    var Xa = mx.x
    var x_view = Xa
    var n = mx.n
    var d = mx.d
    var nb = mx.base_rows  # rows of X as the members read it (a fold's whole base)
    var nk = trees_keys()
    var active = _active(_attr(model, nk[].k_estimators, PythonObject(None)), owner, context)
    _require_member(final, owner, context)
    var all_names = py_call(trees_builtins().list, active.names)
    var all_ests = py_call(trees_builtins().list, active.ests)
    _ = py_call(all_names.append, PythonObject("final_estimator"))
    _ = py_call(all_ests.append, final)
    # The members and the final estimator run on the ensemble's device
    # (bindings/trees_meta_device_door.mojo): read once per fit, checked before any fit.
    var device = py_get(py_fields(model), "device")
    var origin = meta_device_origin(model, device)
    meta_members_device(device, all_ests, owner, origin, context, trees_builtins())
    var sw = _member_weights(all_names, all_ests, sample_weight, n, context)
    var fitted = Python.list()
    _set(model, "estimators_", fitted)
    var n_members = len(active.ests)
    # Class counts of the code targets (None for regressors): the native
    # member sets fit every member on the ensemble's codes.
    var counts = PythonObject(None)
    var final_counts = PythonObject(None)
    if codes:
        var k_classes = PythonObject(len(_attr(model, PythonObject("classes_"), Python.list())))
        counts = _repeat(k_classes, n_members)
        final_counts = _repeat(k_classes, 1)
    var full = Python.list()
    for i in range(n_members):  # driver-loop: over members
        _ = py_call(full.append, _clone(active.ests[i], device, origin, context))
    var jobs = native_unit_jobs(_attr(model, nk[].k_n_jobs, PythonObject(None)), owner)
    var whole_given = PythonObject(None)  # THE GIVEN y of every row (lane mf-tail5)
    if not codes and y_given is not None:
        whole_given = Python.tuple(y_given, PythonObject(None), PythonObject(-1))
    # The members' targets, weights and THE GIVEN y at the rows of `mx.x` (the fold's own words for a fold
    # read in place; the same objects otherwise). The final estimator reads the fold's.
    var y_view = _meta_take(mx, y_full, context)
    var sw_rows = _meta_take(mx, sw, context)
    var given_rows = whole_given
    if whole_given is not None and mx.inv is not None:
        given_rows = Python.tuple(y_given, mx.inv, PythonObject(-1))
    var full_draws = PythonObject(None)
    if mx.draw is not None:
        full_draws = _repeat(mx.draw, n_members)
    # The full fit answers each member's kind-exact mask once per fit (one unit per member): whether every
    # member reads its test rows by number inside the scope (`indexable`).
    var member_kinds = _fit_units_drawn(full, _repeat(Xa, n_members), d, _repeat(y_view, n_members), not codes,
                                        _repeat(sw_rows, n_members), counts, jobs, context,
                                        _repeat(given_rows, n_members), full_draws, True)
    for i in range(n_members):  # driver-loop: over members
        _ = py_call(fitted.append, full[i])
    var scope_word = MEMBER_SCOPE_NONE
    if scoped:
        scope_word = member_scope_word(py_item(prep_native_context(context), PythonObject("family_msel_rows_context")))
    var indexable = scope_word != MEMBER_SCOPE_NONE and n_members > 0
    for i in range(len(member_kinds)):  # driver-loop: over members (one mask each)
        if (member_kinds[i] & MEMBER_CAN_ROW_INDEX) == 0 or (member_kinds[i] & MEMBER_CAN_SCOPE) == 0:
            indexable = False
    var methods = Python.list()
    var kinds = List[Int]()
    for i in range(len(fitted)):  # driver-loop: over members
        var method = _stack_method(model, fitted[i], classifier, context)
        _ = py_call(methods.append, method)
        kinds.append(_stack_kind(String(method)))
    _set(model, "stack_method_", methods)
    var binary = _truthy(_attr(model, nk[].k__binary, PythonObject(False)))
    var passthrough = _truthy(_attr(model, nk[].k_passthrough, PythonObject(False)))
    var head_n = n if n < 2 else 2
    var head = _gather(xt, trees_address(x_view), nb, d, _meta_compose(mx, _arange(xt, head_n, context), context),
                       _arange(xt, d, context), context)
    _ = Xa  # keep the Python object alive through the native call above
    var widths = Python.list()
    var k_classes = len(_attr(model, PythonObject("classes_"), Python.list())) if classifier else 0
    var glue = _xr(xt)
    # The width probe over the first rows: the stacking RUN with no meta
    # block (`stack_place_run`, meta 0) answers the columns each member takes.
    var native_widths = _stack_place(glue, fitted, kinds, head, k_classes, binary, 0, 0, 0, 0, 0, False, context)
    _ = Xa  # keep the Python object alive through the native call above
    var total = 0
    for i in range(len(native_widths)):  # driver-loop: over members
        _ = py_call(widths.append, PythonObject(native_widths[i]))
        total += native_widths[i]
    var width = total + (d if passthrough else 0)
    var meta = _zeros(n * width, context)
    var meta_view = meta
    var cols_view = _arange(xt, d, context)
    # The cv folds x members are independent fits: fitted as ONE unit set per
    # wave of folds (lane ma-callers round 2; was one fold after another,
    # only a fold's members together). A wave holds as many folds' train
    # blocks as its workers can use at once: ceil(workers / members) folds on
    # a CPU route (workers = the cores, bounded by n_jobs), one fold on a GPU
    # (its member fits share the one device), so the memory held is one train
    # block per fold of the wave and nothing is held that no worker reads.
    # The gathers and the members' test outputs stay one after another: they
    # share this owner's `xt` program state (and the one device).
    var n_folds = len(splits)
    var wave = max(1, (native_unit_device_workers(jobs, context) + n_members - 1) // max(n_members, 1))
    var f0 = 0
    while f0 < n_folds:  # driver-loop: over waves of cv folds
        var f1 = min(n_folds, f0 + wave)
        var unit_members = Python.list()
        var unit_x = Python.list()
        var unit_y = Python.list()
        var unit_w = Python.list()
        var unit_given = Python.list()
        var unit_draws = Python.list()
        for f in range(f0, f1):  # driver-loop: over the wave's cv folds (their train row numbers)
            # THE FOLD ROWS BY NUMBER (lane vdf-meta3): every member of the
            # fold reads X, y, the weights and THE GIVEN y of every row, its
            # draw the fold's int32 train rows (the set selects all of them
            # with it): no fold block is copied here. Members never write
            # their inputs (the scikit-learn fit contract).
            var tr_rows = _meta_compose(mx, splits[f][0], context)
            for i in range(n_members):  # driver-loop: over members
                _ = py_call(unit_members.append, _clone(active.ests[i], device, origin, context))
                _ = py_call(unit_x.append, Xa)
                _ = py_call(unit_y.append, y_view)
                _ = py_call(unit_w.append, sw_rows)
                _ = py_call(unit_given.append, given_rows)
                _ = py_call(unit_draws.append, tr_rows)
        var unit_counts = PythonObject(None)
        if codes:
            unit_counts = _repeat(final_counts[0], len(unit_members))
        _ = _fit_units_drawn(unit_members, unit_x, d, unit_y, not codes, unit_w, unit_counts, jobs, context,
                             unit_given, unit_draws, False)
        _ = py_call(unit_x.clear)
        _ = py_call(unit_y.clear)
        _ = py_call(unit_w.clear)
        _ = py_call(unit_draws.clear)
        for f in range(f0, f1):  # driver-loop: over the wave's cv folds (test outputs)
            var te_view = splits[f][1]
            var te_rows = _meta_compose(mx, te_view, context)  # the test rows in X as the members read it
            var fold_members = Python.list()
            for i in range(n_members):  # driver-loop: over members
                _ = py_call(fold_members.append, unit_members[(f - f0) * n_members + i])
            # The fold's stacked outputs, typed (`stack_place_run`): a fold
            # whose training rows lack a class places its members' columns
            # at their classes (scikit-learn `_enforce_prediction_order`).
            # THE FOLD ROWS BY NUMBER: every member reads its test rows by
            # number out of the resident X (`_stack_place_indexed`); else
            # (a member that does not, a door member, a refusal) the fold's
            # test block is gathered as before.
            var got = List[Int]()
            var placed = False
            if indexable:
                placed = _stack_place_indexed(glue, fold_members, kinds, Xa, nb, d, te_rows, te_view, scope_word,
                                              k_classes, binary, trees_address(meta_view), n, width, got, False, context)
            if not placed:
                var Xte = _gather(xt, trees_address(x_view), nb, d, te_rows, cols_view, context)
                _ = Xa  # keep the Python object alive through the native call above
                if admitted_is_held(Xa):
                    admitted_hold_rows_of(Xa, Xte, trees_address(Xte), Int(py=te_view.shape[0]), d)
                got = _stack_place(glue, fold_members, kinds, Xte, k_classes, binary, trees_address(meta_view), n,
                                   width, trees_address(te_view), 0, True, context)
            _ = meta_view  # written through the RUN above
            _ = te_view  # the rows are read through the RUN above
            _ = te_rows
            for i in range(n_members):  # driver-loop: over members
                if got[i] != native_widths[i]:
                    raise Error("a member's output width changed between folds")
        f0 = f1
    if passthrough:
        # The fold's own rows of X (a fold read in place: gathered once here, for the passthrough columns).
        var x_fold = Xa
        if mx.draw is not None:
            x_fold = _gather(xt, trees_address(x_view), nb, d, mx.draw, cols_view, context)
        var xb = admitted_words(x_fold, trees_address(x_fold), n, d)
        _ = Xa  # keep the Python object alive through the native call above
        _ = _place(xt, meta_view, n, width, xb.view(), _arange(xt, n, context), total)
        _ = x_fold
        _ = Xa  # keep the Python object alive through the native call above
        _ = xb^
        _ = Xa  # keep the Python object alive through the native call above
    _ = x_view
    _ = y_view
    _set(model, "_widths_", widths)
    _set(model, "named_estimators_", _named(active.names, fitted))
    var final_ = _clone(final, device, origin, context)
    _set(model, "final_estimator_", final_)
    var meta32 = _f32_array(trees_reshape(meta, Python.tuple(n, width), context), 2, "meta", context)
    _fit_members(_repeat(final_, 1), meta32, n, width, _repeat(y_full, 1), not codes, sw, final_counts, jobs,
                 context, _repeat(whole_given, 1))
    _set(model, "n_features_in_", PythonObject(d))
    _set(model, "_fitted", PythonObject(True))
    return model


struct StackLayout(Movable):
    """X-FREE UNPACK of a fitted Stacking estimator's meta features (lane mf-shap3, 2026-11-23;
    `_stacking_transform` and Kernel / Permutation SHAP): its members (`estimators_`), what each is asked for
    (`stack_method_` as STACK_*), the class count (0 for a regressor), `_binary`, `passthrough` and the meta
    features' width (the members' `_widths_`, then X's `d` columns under passthrough)."""
    var members: PythonObject
    var kinds: List[Int]
    var k: Int
    var binary: Bool
    var passthrough: Bool
    var width: Int

    def __init__(out self, members: PythonObject, var kinds: List[Int], k: Int, binary: Bool, passthrough: Bool,
                 width: Int):
        self.members = members
        self.kinds = kinds^
        self.k = k
        self.binary = binary
        self.passthrough = passthrough
        self.width = width


def stacking_layout(model: PythonObject, d: Int, context: PythonObject) raises -> StackLayout:
    """`StackLayout` of the fitted `model` over rows of `d` features."""
    var nk = trees_keys()
    var widths = _attr(model, nk[].k__widths_, Python.list())
    var total = 0
    for i in range(len(widths)):  # driver-loop: over members
        total += Int(py=widths[i])
    var passthrough = _truthy(_attr(model, nk[].k_passthrough, PythonObject(False)))
    var binary = _truthy(_attr(model, nk[].k__binary, PythonObject(False)))
    var members = _attr(model, nk[].k_estimators_, Python.list())
    var methods = _attr(model, nk[].k_stack_method_, Python.list())
    var kinds = List[Int]()
    for i in range(len(members)):  # driver-loop: over members
        kinds.append(_stack_kind(String(methods[i])))
    var k = len(_attr(model, nk[].k_classes_, Python.list()))  # 0 for a regressor
    return StackLayout(members, kinds^, k, binary, passthrough, total + (d if passthrough else 0))


def _stacking_transform(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_StackingBase.transform`: the meta features (float64).

    THE FOLD FROM THE STORE (lane vdf-meta5; the classes opt in with
    `_mojolearn_device_rows`): a model-selection fold (`_check_meta_x`) is
    stacked by number (`_stack_place_indexed` over its host base and its
    rows, inside model selection's resident scope): each member's device
    takes the fold's rows out of the resident base, no row is gathered on
    the host. A member that is not served that way, or a refusal, admits
    the fold's rows (`_x_array`, the gather every call made before) and
    stacks them as before; passthrough reads the admitted rows (the meta
    block is host float64 by the members' output ABI). Same rows in the
    same order: same bits."""
    var mx = _check_meta_x(model, X, context)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var d = mx.d
    var layout = stacking_layout(model, d, context)
    var passthrough = layout.passthrough
    var width = layout.width
    var meta = _zeros(n * width, context)
    var meta_view = meta
    var rows_view = _arange(xt, n, context)
    var binary = layout.binary
    var col0 = 0
    var members = layout.members
    var k = layout.k
    var indexed = False
    if len(members) > 0:
        var scope = _fold_scope(mx, context)
        if scope != MEMBER_SCOPE_NONE:
            var widths = List[Int]()
            indexed = _stack_place_indexed(_xr(xt), members, layout.kinds, mx.x, mx.base_rows, d, mx.draw,
                                           rows_view, scope, k, binary, trees_address(meta_view), n, width, widths,
                                           True, context)
            if indexed:
                for i in range(len(widths)):  # driver-loop: over members
                    col0 += widths[i]
    var Xa = mx.x
    if mx.draw is not None and ((len(members) > 0 and not indexed) or passthrough):
        Xa = _x_array(X, context)  # the fold's rows, admitted as before
    # Lane bm-meta-3: UNPACK + RUN `stack_place_run` (members fitted on
    # every row saw every class: no class columns read).
    if len(members) > 0 and not indexed:
        var got = _stack_place(_xr(xt), members, layout.kinds, Xa, k, binary, trees_address(meta_view), n,
                               width, trees_address(rows_view), 0, False, context)
        for i in range(len(got)):  # driver-loop: over members
            col0 += got[i]
    _ = meta_view  # written through the RUN above
    _ = rows_view  # read through the RUN above
    _ = mx.x
    _ = mx.draw
    if passthrough:
        var xb = admitted_words(Xa, trees_address(Xa), n, d)
        _ = Xa  # keep the Python object alive through the native call above
        _ = _place(xt, meta_view, n, width, xb.view(), rows_view, col0)
        _ = Xa  # keep the Python object alive through the native call above
        _ = xb^
        _ = Xa  # keep the Python object alive through the native call above
    return trees_reshape(meta, Python.tuple(n, width), context)


# TOMBSTONE (plain door path, no define): `_stacking_member_fit` (the Stacking fit's META route, lane
# typed-core-L7 wave 4h) deleted 2026-12-04 by audit A7 (wave 5): the public Stacking fit is the door's
# route again (`_stacking_classifier_fit`, the reason there); code recoverable at 0eaddd17c7.


def _stacking_classifier_fit(model: PythonObject, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
                             context: PythonObject) raises -> PythonObject:
    _stacking_validate(model, context)
    var labels = trees_encode_labels(y, labels_scope(model, context))
    _set(model, "classes_", labels.classes)
    var k = len(labels.classes)
    _set(model, "_binary", PythonObject(k == 2))
    # THE ONE DECISION (lane L7e, wave 6; audits A7 and L7f): `_stacking_fit` takes ONE META FIT when every
    # base has its member stack method, with this route's measured parts moved into core `_fit_stack` (THE
    # FOLD ROWS BY NUMBER in the resident scope, the test rows read by number, THE FOLD IN PLACE, one pin
    # reference per member); else, or when that FIT raises, the door's route whole. `_splits`' X / y row
    # check stays here, before X.
    var xt = _xt(py_fields(model), context)
    var nk = trees_keys()
    var splits = _splits(xt, _attr(model, nk[].k_cv, PythonObject(None)), X, y, labels.n, labels.codes, True, k, context)
    var final = _attr(model, nk[].k_final_estimator, PythonObject(None))
    if final is None:
        final = prep_estimator_clone(py_item(py_item(context, nk[].k_native_estimator_defaults), nk[].k_LogisticRegression), context)
    return _stacking_fit(model, X, labels.codes, True, splits, final, sample_weight, True, PythonObject(None), context)


def _stacking_regressor_fit(model: PythonObject, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    _stacking_validate(model, context)
    # THE ONE DECISION in `_stacking_fit` (see `_stacking_classifier_fit`).
    var y32 = _f32_array(y, 1, "y", context)
    var xt = _xt(py_fields(model), context)
    var nk = trees_keys()
    var splits = _splits(xt, _attr(model, nk[].k_cv, PythonObject(None)), X, y, _rows(y32), PythonObject(None), True, 0,
                         context)
    var final = _attr(model, nk[].k_final_estimator, PythonObject(None))
    if final is None:
        final = prep_estimator_clone(py_item(py_item(context, nk[].k_native_estimator_defaults), nk[].k_Ridge), context)
    return _stacking_fit(model, X, y32, False, splits, final, sample_weight, False, y, context)


def _stacking_meta32(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    return _f32_array(_stacking_transform(model, X, context), 2, "meta", context)


def _stacking_predict(model: PythonObject, X: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    var final_ = _attr(model, nk[].k_final_estimator_, PythonObject(None))
    var Xm = _stacking_meta32(model, X, context)
    if not classifier:
        return meta_member_call(final_, "predict", Python.tuple(Xm), context)
    return trees_decode_labels(_attr(model, nk[].k_classes_, PythonObject(None)),
                               _codes_of(Python.list(final_), Xm, context)[0], context)


def _stacking_codes(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`StackingClassifier.predict` before its decode: the final estimator's
    int32 codes into `classes_`."""
    var nk = trees_keys()
    var final_ = _attr(model, nk[].k_final_estimator_, PythonObject(None))
    return _codes_of(Python.list(final_), _stacking_meta32(model, X, context), context)[0]


def _stacking_predict_proba(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    var final_ = _attr(model, nk[].k_final_estimator_, PythonObject(None))
    var ks: List[Int] = [len(_attr(model, nk[].k_classes_, Python.list()))]
    var Xm = _stacking_meta32(model, X, context)
    return _probas_of(model, Python.list(final_), ks, Xm, context)[0]


# ------------------------------------------------------------- MultiOutput


def _multioutput_y(Y: PythonObject) raises:
    """`_trees_multioutput_y`: scikit-learn's refusal of a 1-D target."""
    var b = trees_builtins()
    var nk = trees_keys()
    var nd = _attr(Y, nk[].k_ndim, PythonObject(None))
    if nd is None and Bool(py=py_call(b.isinstance, Y, Python.tuple(b.list, b.tuple))):
        var nested = len(Y) > 0 and Bool(py=py_call(b.isinstance, Y[0], Python.tuple(b.list, b.tuple)))
        nd = PythonObject(2 if nested else 1)
    if nd is not None and Int(py=py_call(b.int, nd)) < 2:
        raise Error("y must have at least two dimensions for multi-output regression but has only one.")


def _ridge_multi_entry(model: PythonObject, est: PythonObject, sample_weight: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """`_multiout_ridge_entry`: the estimators binding table when it has the
    one-program ridge (FAST + Apple builds) and `est` is a plain Ridge, else
    None."""
    var nk = trees_keys()
    var ridge = py_type(py_item(py_item(context, nk[].k_native_estimator_defaults), nk[].k_Ridge))
    var plain = py_type(est) is ridge
    if plain:
        # Ridge checks its parameters at fit; this route skips Ridge.fit.
        _ = meta_member_call(est, "validate_params", Python.tuple(), context)
    if sample_weight is not None or not plain or _truthy(_attr(est, nk[].k_normalize, PythonObject(False))):
        return PythonObject(None)
    # The one-program ridge runs on the process's device table. A member
    # constructed with device="cpu" keeps its own route: each output is then
    # fitted by the member's fit, through the classical owner's CPU table
    # (lane pilot-ridge-device; read once per fit, never per row).
    var member_device = _attr(est, PythonObject("device"), PythonObject(None))
    if member_device is not None and String(member_device) == "cpu":
        return PythonObject(None)
    try:
        var table = trees_table(context, _mode(py_fields(est), context), "_mojolearn_estimators")
        if not ridge_multi_available(_estimators_key(table)):
            return PythonObject(None)
        return table
    except:
        return PythonObject(None)


def _estimators_key(table: PythonObject) raises -> LinearEntryKey:
    """UNPACK: the connected estimators image's ridge multi table key, which
    the trees bridge recorded at import (`estimators_native_key`)."""
    var key = py_get(table, PythonObject("estimators_native_key"))
    if key is None:
        raise Error("RuntimeError: mojolearn: the estimators binding has no native table key")
    return LinearEntryKey(Int(py=key[0]), Int(py=key[1]))


def _multioutput_ridge_member_fit(adm: _MetaAdmitted, model: PythonObject, table: PythonObject, mx: _MetaX,
                                  Ya: PythonObject, est: PythonObject, device: PythonObject, origin: String,
                                  context: PythonObject) raises -> PythonObject:
    """`MultiOutputRegressor._fit_ridge_multi` on THE META ROUTE (lane typed-core-L7, wave 5): every target in
    one ridge program (glm/impl/ridge_multi.mojo), RUN by the META FIT's one-program ridge
    (core/ensemble_member.mojo `_fit_multi_ridge`, `META_MULTI_RIDGE_FIT`: the door's
    `_multioutput_ridge_fit` / `_ridge_store_fit` RUN, moved there unchanged). UNPACK here, as the door's:
    the dimensions, the base's alpha and intercept, the image's entry, the store entry of a model-selection
    fold (THE FOLD FROM THE STORE: the fold's rows taken in the estimators store, else gathered once), and the
    buffers the RUN writes, allocated here and published in PACK (the door's PACK, unchanged). Deleted with
    this move: `_multioutput_ridge_fit`, `_ridge_store_fit` (recoverable at bc608bea74).

    Per site: loop = one public fit; old = the door's UNPACK, store take or gather, the four programs, PACK;
    new = the same UNPACK, one META NEW + FIT (the same store take or gather and the same four programs, the
    GIL released once around them), the same PACK. Added: one META state NEW / FREE per fit (no copy, no
    upload: the outputs are the door's own buffers, written in place)."""
    # UNPACK: the dimensions, the member's two parameters, the image's entry
    # and the buffers RUN writes (allocated here, published in PACK).
    var n = mx.n
    var d = mx.d
    var m = _cols(Ya)
    var nk = trees_keys()
    var intercept = _truthy(_attr(est, nk[].k_fit_intercept, PythonObject(True)))
    # the member's alpha as Python's float() reads it
    var alpha = Float64(py=py_call_typed(trees_builtins().float, _attr(est, nk[].k_alpha, PythonObject(1.0))))
    var key = ridge_multi_ref(_estimators_key(table))  # resolved once for the fit
    var xm = admitted_vector(d, "<f4", context)
    var coef = admitted_vector(m * d, "<f4", context)
    var ymean = admitted_vector(m, "<f4", context)
    var icpt32 = admitted_vector(m, "<f4", context)
    var ridge = MetaMultiRidge(key, trees_address(Ya), m, alpha, intercept)
    ridge.x_mean = trees_address(xm)
    ridge.coef = trees_address(coef)
    ridge.y_mean = trees_address(ymean)
    ridge.icpt = trees_address(icpt32)
    # THE FOLD FROM THE STORE (lane vdf-meta5): a model-selection fold's base is kept ONCE per scope in the
    # estimators image's resident store and the fold's rows are taken there on the device; the four programs
    # read that slot. A fold with no store (an image without `estimators_store_v1`, no resident scope) is
    # gathered once by the glue. The store's provider is pinned through the fit; THE PIN RULE: one reference
    # on X's owner, offered to the store's cache, returned unless it took it (as the door's take did).
    # THE GIL HOOKS (wave 7b lane MSE-D): read once, before the META NEW (audit R3-MSE: the table read is declared
    # raising).
    ridge.gil = _meta_gil_hooks()
    var scope = MEMBER_SCOPE_NONE
    var store_provider = PythonObject(None)
    var pin = 0
    if mx.draw is not None:
        scope = _fold_scope(mx, context)
        if scope != MEMBER_SCOPE_NONE:
            try:
                var store_got = _estimators_store(table)
                ridge.store = store_got[0]
                ridge.has_store = True
                store_provider = store_got[1]
            except:
                ridge.has_store = False
    var call = member_new(adm.owner.plan)
    try:
        call.x = MemberMatrix(trees_address(mx.x), mx.base_rows, d)
        if mx.draw is not None:
            call.row_index = MemberMatrix(trees_address(mx.draw), n, 1, MEMBER_I32)
        call.scope = scope
        # THE PIN RULE: the reference is taken here, after the META NEW and the address reads that may raise, so
        # the `finally` below always returns what the store's cache did not take (audit R3-MSE: taken before the
        # NEW, a NEW that raised kept it).
        if ridge.has_store:
            pin = member_pin_take(mx.x, 1)
        call.pin = pin
        call.params = Int(UnsafePointer(to=ridge))
        call.param_count = META_MULTI_RIDGE_FIT
        # RUN: the image's programs on plain values, the GIL released once for all of them (the door's rule).
        # THE GIL HOOKS (wave 7b lane MSE-D): the FIT is called with the GIL held and releases it around the
        # four programs only, so a fold's store take or gather of X runs with it held, as the door's
        # `_ridge_store_take` / `_gather` at f2ed0dbf1e did (the hooks were read above).
        try:
            _ = member_call(adm.owner.plan.member, MEMBER_OP_FIT, call)
        finally:
            if pin != 0:
                member_pin_return(pin, 0 if call.pin_kept != 0 else 1)
                pin = 0
    finally:
        member_free(adm.owner.plan, call)
    _ = ridge.m  # read through its address by the FIT above
    _ = store_provider  # the store's provider, pinned through the fit
    _ = mx.x  # keep the stores alive through the native calls above
    _ = mx.draw
    _ = Ya
    _ = adm.owner.published  # the owner's pins keep the images loaded through the calls above
    # PACK: one fitted ridge per output column and the batched state (the door's, unchanged)
    var fitted = Python.list()
    var ym = _F32P(unsafe_from_address=trees_address(ymean))
    _ = ymean  # keep the Python object alive through the native call above
    var ic = _F32P(unsafe_from_address=trees_address(icpt32))
    _ = icpt32  # keep the Python object alive through the native call above
    for j in range(m):  # driver-loop: over the output columns (one fitted ridge each)
        var e = _clone(est, device, origin, context)
        _set(e, "solver_", PythonObject("eig"))
        _set(e, "coef_", _copy_block(coef, j * d, (j + 1) * d, "<f4", context))
        _set(e, "_x_mean", xm)
        _set(e, "_y_mean", PythonObject(Float64(ym[j]) if intercept else 0.0))
        _ = ymean  # keep the Python object alive through the native call above
        _set(e, "intercept_", PythonObject(Float64(ic[j]) if intercept else 0.0))
        _ = icpt32  # keep the Python object alive through the native call above
        _set(e, "n_features_in_", PythonObject(d))
        _ = py_call(fitted.append, e)
    _set(model, "estimators_", fitted)
    _set(model, "_multi_ridge", Python.tuple(coef, icpt32, m))
    _set(model, "n_features_in_", PythonObject(d))
    _set(model, "_fitted", PythonObject(True))
    return model


def _multioutput_regressor_fit(model: PythonObject, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
                               context: PythonObject) raises -> PythonObject:
    """MultiOutputRegressor.fit on THE META ROUTE (lane typed-core-L7, wave 5): UNPACK (the door's, in its
    order) -> one META member FIT -> PACK. The two routes are the META member's: THE ONE-PROGRAM RIDGE (FAST
    and Apple builds, a plain Ridge base, no sample weights: `_multioutput_ridge_member_fit`) and one unit per
    output (`_meta_member_fit` with THE COLUMN TABLE: each output's column as the door's member set read it,
    the fold read in place, the resident scope, THE GIVEN y per output, the nested finite proof, the units
    adopted into their clones' holds). Deleted: the door's member-set route (`_fit_members_x` over the
    columns) and its ridge RUN (recoverable at bc608bea74).

    Per site: loop = one public fit; old = per-output column gathers, the set's m admissions, scans, fits,
    packs and adoptions; new = the same gathers, one META admission walking the one base, the same fits in
    the META FIT, the same packs and adoptions; no added copy, scan or upload."""
    _ = _jobs(model, False)  # its words only, first, as the door read it (the META FIT runs its own workers)
    var fields = py_fields(model)
    var xt = _xt(fields, context)
    # THE FOLD IN PLACE (lane vdf-meta4; the class opts in with `_mojolearn_device_rows`): a DeviceRows fold is
    # read out of its base (`_meta_x_fit`): the units draw the fold's rows, a row-index member taking them on
    # the device out of the base model selection keeps resident.
    var mx = _meta_x_fit(X, context)
    _multioutput_y(y)
    var Ya = _f32_array(y, 2, "y", context)
    if _rows(Ya) != mx.n:
        raise Error("y has " + String(_rows(Ya)) + " rows, X has " + String(mx.n))
    var nk = trees_keys()
    var est = _attr(model, nk[].k_estimator, PythonObject(None))
    _require_member(est, _owner(model), context)
    # The member runs on the ensemble's device (bindings/trees_meta_device_door.mojo): read once per fit.
    # The one-program ridge reads its table from this estimator's run context (`context`).
    var device = py_get(fields, "device")
    var origin = meta_device_origin(model, device)
    meta_members_device(device, Python.list(est), _owner(model), origin, context, trees_builtins())
    var weights = _member_weights(Python.list(PythonObject(None)), Python.list(est), sample_weight, mx.n, context)
    _set(model, "_multi_ridge", PythonObject(None))
    var table = _ridge_multi_entry(model, est, weights, context)
    var m = _cols(Ya)
    if m == 0:
        # No output column: the door's set fitted no unit (nothing admitted, nothing scanned); the same
        # attributes.
        _set(model, "estimators_", Python.list())
        _set(model, "n_features_in_", PythonObject(mx.d))
        _set(model, "_fitted", PythonObject(True))
        return model
    # THE META ADMISSION (the public fit's, told which route it takes: on the one-program ridge route a plain
    # Ridge base is a RIDGE-ONLY plan with no unit admitted, as the door's ridge route admitted none; on the
    # units route the base is admitted as any base).
    var adm = _meta_fit_admit(model, fields, PythonObject(None), context,
                              META_PUBLIC_RIDGE if table is not None else META_PUBLIC_UNITS)
    if table is not None:
        # The one-program ridge (FAST + Apple only, glm/impl/ridge_multi.mojo MULTIOUT_RIDGE).
        if not adm.owner.published:
            _meta_refuse_admitted(adm, Python.list(est), 0, _owner(model), context, PythonObject(None))
        return _multioutput_ridge_member_fit(adm, model, table, mx, Ya, est, device, origin, context)
    # The door's empty member list, set before the units' admission (audit R2-MSE, wave 7: f2ed0dbf1e set it
    # before its member set admitted any clone, so a refused refit leaves [] and not the last fit's members).
    _set(model, "estimators_", Python.list())
    if not adm.owner.published:
        # The units route refused: the member set's words, as the door's set raised them before any fit.
        _meta_refuse_admitted(adm, Python.list(est), 0, _owner(model), context, PythonObject(None))
    var n = mx.n
    var rows = _arange(xt, n, context)
    var columns = Python.list()
    for j in range(m):  # driver-loop: over the output columns (one target column each, as the door)
        var col = _codes_array(Python.list(PythonObject(j)), context)
        var yj = trees_reshape(_gather(xt, trees_address(Ya), n, m, rows, col, context), Python.tuple(n), context)
        _ = Ya  # keep the Python object alive through the native call above
        _ = py_call(columns.append, yj)
    _meta_member_fit(adm, model, fields, False, mx, PythonObject(None), y, weights, PythonObject(None),
                     Active(Python.list(PythonObject(None)), Python.list(est)), context, columns)
    return model


def _estimators_store(table: PythonObject) raises -> Tuple[EntryRef, PythonObject]:
    """UNPACK, once per operation (lane vdf-meta5): the estimators image's
    resident store as a scope transport entry (`estimators_store_v1`,
    core/estimators_store.mojo; the connection KernelDensity's member
    boundary makes, providers/python/family_store_route_door.mojo) and its
    provider, which the caller keeps through every call. Raises when the
    image has no store (a CPU image) or no native key."""
    var factory = trees_entry(table, "estimators_store_v1")
    if factory is None:
        raise Error("the estimators image has no resident store")
    var key = _estimators_key(table)
    var provider = neural_descriptor_connect_factory_once(factory, String(XP_TRANSPORT_ABI), XP_OP_COUNT)
    var entry = provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry
    return (EntryRef(entry, entry_ref_word(key.mode, key.vendor, XP_OP_COUNT)), provider)


def _ridge_store_take(store: EntryRef, mx: _MetaX, scope: Int, context: PythonObject) -> Int:
    """THE FOLD FROM THE STORE (lane vdf-meta5) of the ridge predict: a model-selection fold `mx`'s rows in
    the estimators store, by the one body core/ensemble_member.mojo `meta_ridge_store_take` (the META FIT's
    ridge route reads the same; lane 7 wave 5 moved the body there). THE PIN RULE: one reference on the
    base's owner, kept by the cache when it took it, else returned. -1 when the store refuses (the caller
    admits the fold as before). Never raises."""
    var pin = 0
    var kept = False
    var slot = -1
    try:
        pin = member_pin_take(mx.x, 1)
        slot = meta_ridge_store_take(store, trees_address(mx.x), mx.base_rows, mx.d, trees_address(mx.draw), mx.n,
                                     scope, pin, kept)
    except:
        slot = -1
    if pin != 0:
        member_pin_return(pin, 0 if kept else 1)
    _ = mx.x
    _ = mx.draw
    return slot


def multioutput_ridge_ref(members: PythonObject, context: PythonObject) raises -> EntryRef:
    """X-FREE UNPACK of a MultiOutputRegressor fitted as one multi-output ridge (`_multi_ridge`; lane mf-shap3,
    2026-11-23: `_multioutput_regressor_predict` and Kernel / Permutation SHAP): the ridge multi entry of the
    estimators image its first member's tier names, resolved once per operation."""
    var table = trees_table(context, _mode(py_fields(members[0]), context), "_mojolearn_estimators")
    return ridge_multi_ref(_estimators_key(table))


def _ridge_store_predict(members: PythonObject, mr: PythonObject, mx: _MetaX, scope: Int, outputs: Int,
                        context: PythonObject) raises -> PythonObject:
    """THE FOLD FROM THE STORE (lane vdf-meta5): the one-program ridge's
    predict over a model-selection fold `mx`, its rows taken in the
    estimators store (`_ridge_store_take`) and read there
    (`rm_predict_slot`, the kernel of `rm_predict`). None when the image
    has no store or the store refuses (the caller admits the fold)."""
    var table = trees_table(context, _mode(py_fields(members[0]), context), "_mojolearn_estimators")
    var store_got: Tuple[EntryRef, PythonObject]
    try:
        store_got = _estimators_store(table)
    except:
        return PythonObject(None)
    var slot = _ridge_store_take(store_got[0], mx, scope, context)
    if slot < 0:
        return PythonObject(None)
    var n = mx.n
    var out = admitted_array(Python.tuple(n, outputs), "<f4", context)
    try:
        var rm_key = multioutput_ridge_ref(members, context)
        var p_coef = trees_address(mr[0])
        var p_icpt = trees_address(mr[1])
        var p_out = trees_address(out)
        var d = mx.d
        try:
            with GILReleased(Python()):
                rm_predict_slot(rm_key, slot, p_coef, p_icpt, p_out, n, d, outputs)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = out
            raise released_error^
    finally:
        arena_cache_free(store_got[0], slot)
    _ = mr  # keep the coef and intercept stores alive through the native call above
    _ = store_got[1]  # the store's provider, pinned through the call
    return out


def _multioutput_regressor_predict(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta4)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var nk = trees_keys()
    var members = _attr(model, nk[].k_estimators_, Python.list())
    var m = len(members)
    var mr = _attr(model, nk[].k__multi_ridge, PythonObject(None))
    if mr is not None:
        # The one-program ridge (FAST + Apple). THE FOLD FROM THE STORE (lane vdf-meta5): a model-selection
        # fold is predicted from the estimators store's slot of its rows (`rm_predict_slot`, as the fit); a
        # fold with no store is admitted as before.
        var outputs = Int(py=mr[2])
        if mx.draw is not None:
            var scope = _fold_scope(mx, context)
            if scope != MEMBER_SCOPE_NONE:
                var got = _ridge_store_predict(members, mr, mx, scope, outputs, context)
                if got is not None:
                    return got
        var Xa = mx.x
        if mx.draw is not None:
            Xa = _x_array(X, context)
        var out = admitted_array(Python.tuple(n, outputs), "<f4", context)
        var rm_key = multioutput_ridge_ref(members, context)
        var p_x = trees_address(Xa)
        var p_coef = trees_address(mr[0])
        var p_icpt = trees_address(mr[1])
        var p_out = trees_address(out)
        var p_cols = _cols(Xa)
        try:
            with GILReleased(Python()):  # the former ridge_predict_multi export released it
                rm_predict(rm_key, p_x, p_coef, p_icpt, p_out, n, p_cols, outputs)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = out
            _ = xt
            _ = mr
            _ = mx
            _ = Xa
            raise released_error^
        _ = mr  # keep the coef and intercept stores alive through the native call above
        _ = out  # keep the Python object alive through the native call above
        _ = Xa  # keep the Python object alive through the native call above
        return out
    # THE MULTIOUTPUT SPLIT (lane bm-meta-2, 2026-11-22): the members'
    # predictions side by side are VotingRegressor.transform's body, so this
    # is that UNPACK / RUN (`_vote_run`, kind _VOTE_BLOCK; RUN
    # xtrees/trees_meta_vote_run.mojo `vote_transform_run`): each member's
    # held native state (its float32 predict, the GIL released) or its door's
    # float32 block (`_out2d` of its internal predict, as before), placed at
    # column j by the same glue scatter over the same rows. Before the split
    # this loop asked each member through `_predict32`, made a new Array of
    # its answer and placed it here (fb12-rows, 2026-11-17: the float32
    # internal predict, never the public float64 widening): the same values
    # in the same order, so no bits change.
    var out = _zeros(n * m, context)
    _vote_run_x(model, X, mx, _VOTE_BLOCK, False, False, 1, PythonObject(None), _xr(xt), trees_address(out), 0, m,
                context)
    return trees_reshape(out, Python.tuple(n, m), context)


def _label_columns(Y: PythonObject, xt: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_trees_label_words(Y)` then its native transpose: a numeric 2-D label
    buffer as `(T, n, m)`, T the (m, n) 8-byte words (float64 for a float
    dtype, int64 for an integer one) whose rows are the label columns; None
    for anything else (bool, str, object, nested lists, uint64), which keeps
    the Python rows."""
    var b = trees_builtins()
    var nk = trees_keys()
    var dtype = _attr(Y, nk[].k_dtype, PythonObject(None))
    var nd = _attr(Y, nk[].k_ndim, PythonObject(None))
    if nd is None or not Bool(py=nd == PythonObject(2)):
        return PythonObject(None)
    var kind = _attr(dtype, nk[].k_kind, PythonObject(None))
    if kind is None:
        if py_type(dtype) is not b.str:
            return PythonObject(None)
        kind = py_call(py_attr(py_call(dtype.lstrip, "<>=|"), "__getitem__"), py_call(b.slice, PythonObject(0), PythonObject(1)))
    var k = String(kind)
    if k != "f" and k != "i" and k != "u":
        return PythonObject(None)
    var target = String("<f8") if k == "f" else String("<i8")
    var glue = _xr(xt)
    try:
        # Y in C order (admit_c_view: an F-ordered or strided Y is one
        # C-order copy, so the column-major arm is gone).
        var view = admit_c_view(Y, "Y", context)
        var vt = admitted_dtype(view, context)
        if Int(py=view.ndim) != 2:
            return PythonObject(None)
        if k != "f" and vt != "<i1" and vt != "<i4" and vt != "<i8" and vt != "<u1" and vt != "<u2" and vt != "<u4":
            return PythonObject(None)
        var n = Int(py=view.shape[0])
        var m = Int(py=view.shape[1])
        var T = admitted_vector(m * n, target, context)
        if vt == target:
            # fb-boost-copy (2026-11-17): Y already holds the 8-byte words the
            # transpose reads; it was cast float64->float64 (int64->int64)
            # into a zero-filled n x m copy first on every fit (O(n m)).
            _ = xt_transpose_f64(glue, Int(py=classical_address(view)), trees_address(T), n, m)
        else:
            var W = admitted_vector(n * m, target, context)
            trees_cast(Int(py=classical_address(view)), vt, trees_address(W), target, n * m, context)
            _ = xt_transpose_f64(glue, trees_address(W), trees_address(T), n, m)
            _ = W  # keep the Python object alive through the native call above
        _ = view  # keep the Python object alive through the native calls above
        _ = T  # keep the Python object alive through the native call above
        _ = view^
        return Python.tuple(T, n, m)
    except:
        return PythonObject(None)


def _multioutput_classifier_fit(model: PythonObject, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
                                context: PythonObject) raises -> PythonObject:
    """MultiOutputClassifier.fit on THE META ROUTE (lane L7d, wave 6): UNPACK (the door's, in its order: X, the
    y checks, the base, the device, the weights, each output's label encoding, then THE UNIT CLASSES of each
    output on the fit's rows, moved from the door's `_fit_units_drawn` unchanged) -> one META admission over
    each output's labels (a class_weight dict read over them, a META base admitted per output, a kind whose fit
    reads no target: `_admit_multi_outputs`) -> one META member FIT (THE COLUMN TABLE: each output's codes, a
    lacking output's re-coded; its class count; no second cover pass) -> PACK (each output's member labelled
    with the codes its rows hold, the units adopted). A refused admission takes the door's route
    (`_fit_members_x`, restored by audit L7f), whose set fits what the door fitted and raises the door's words
    for what it refused (audit R1-MSE, wave 7: no replay of its admissions first).

    Per site: loop = one public fit; old = m clones, per output a take, a class pass (and a re-code for a
    lacking output), an admission, then the set's scans, fits, packs and adoptions; new = the same takes,
    class passes and re-codes, one META admission (one leaf admission and m class_weight tables, or m
    admissions of a META base, as the door), the same scans, fits, packs and adoptions, m clones in the PACK;
    no added copy, scan or upload."""
    var b = trees_builtins()
    # Its words first, as the door read it (the META FIT runs its own workers; the door's route reads it).
    var jobs = _jobs(model, False)
    # THE FOLD IN PLACE (lane vdf-meta3): a DeviceRows fold is read out of its base (`_meta_x_fit`).
    var mx = _meta_x_fit(X, context)
    var n = mx.n
    var target = y
    var listed = py_type(y) is b.list or py_type(y) is b.tuple
    if not listed and native_pandas_exact(y):
        target = _label_list(y, context)
    var nk = trees_keys()
    var nd = _attr(target, nk[].k_ndim, PythonObject(None))
    if nd is not None and Bool(py=nd == PythonObject(1)):
        raise Error("y must have at least two dimensions for multi-output classification but has only one.")
    _multioutput_y(target)
    var est = _attr(model, nk[].k_estimator, PythonObject(None))
    _require_member(est, _owner(model), context)
    # The member runs on the ensemble's device (bindings/trees_meta_device_door.mojo): read once per fit.
    var device = py_get(py_fields(model), "device")
    var origin = meta_device_origin(model, device)
    meta_members_device(device, Python.list(est), _owner(model), origin, context, b)
    var weights = _member_weights(Python.list(PythonObject(None)), Python.list(est), sample_weight, n, context)
    var fitted = Python.list()
    var classes = Python.list()
    # One encoded code column and one class count per output column; the
    # columns are independent units fitted together below (their clones are
    # made by the PACK, one per output, as the door made them here).
    var code_columns = Python.list()
    var counts = Python.list()
    # The label steps run on the estimator's device (labels_scope), read once.
    var label_context = labels_scope(model, context)
    var columns = _label_columns(target, _xt(py_fields(model), context), context)
    if columns is not None:
        var T = columns[0]
        var rows_n = Int(py=columns[1])
        var m = Int(py=columns[2])
        if rows_n != n:
            raise Error("Y has " + String(rows_n) + " rows, X has " + String(n))
        _set(model, "estimators_", fitted)
        _set(model, "classes_", classes)
        for j in range(m):  # driver-loop: over the output columns (one member each)
            var labels = trees_encode_labels(_copy_block(T, j * rows_n, (j + 1) * rows_n, String(T.dtype), context), label_context)
            _ = py_call(code_columns.append, labels.codes)
            _ = py_call(counts.append, PythonObject(len(labels.classes)))
            _ = py_call(classes.append, labels.classes)
    else:
        var rows = Python.list()
        if _has(target, nk[].k_tolist):
            rows = _label_list(target, context)  # cpu-route: label objects (str/mixed) no Array holds, one output column at a time
        else:
            rows = py_call(b.list, py_call(b.map, b.list, target))  # cpu-route: label objects (str/mixed) no Array holds
        if len(rows) != n:
            raise Error("y has " + String(len(rows)) + " rows, X has " + String(n))
        if len(rows) > 0 and not _has(rows[0], nk[].k___len__):
            raise Error("y must have at least two dimensions for multi-output classification but has only one.")
        var m = len(rows[0])
        _set(model, "estimators_", fitted)
        _set(model, "classes_", classes)
        var getter = native_loaded_module("operator").itemgetter
        for j in range(m):  # driver-loop: over the output columns (one member each)
            var column = py_call(b.list, py_call(b.map, py_call(getter, PythonObject(j)), rows))  # cpu-route: label objects (str/mixed) no Array holds, one output column at a time
            var labels = trees_encode_labels(column, label_context)
            _ = py_call(code_columns.append, labels.codes)
            _ = py_call(counts.append, PythonObject(len(labels.classes)))
            _ = py_call(classes.append, labels.classes)
    var m = len(code_columns)
    if m == 0:
        # No output column: the door's set fitted no unit (nothing admitted, nothing scanned).
        _set(model, "n_features_in_", PythonObject(mx.d))
        _set(model, "_fitted", PythonObject(True))
        return model
    # THE UNIT CLASSES (the door's `_fit_units_drawn` pass, moved): each output's column at the base rows, its
    # held classes on the fit's rows, a lacking one re-coded; and the labels each output's unit is admitted and
    # packed over.
    var units = _MultiUnits()
    var read = _multioutput_unit_classes(mx, code_columns, counts, context, units)
    var taken = read[0]
    var unit_labels = read[1]
    var fields = py_fields(model)
    var adm = _meta_fit_admit(model, fields, unit_labels, context,
                              META_PUBLIC_UNITS_WEIGHTED if weights is not None else META_PUBLIC_UNITS)
    if not adm.owner.published:
        # THE DOOR'S ROUTE (audit L7f, wave 6; item d of the brief): the META admission was refused (for something
        # only it needs: the x_trees image's native key, `_finish` -> `_trees_key`, or for something the door's
        # own set refuses too): its member set over the output columns, whole (`_fit_members_x`, e302448748 /
        # f2ed0dbf1e), one clone per output, the same attributes. Its set admits every output before any fit and
        # raises the first refusal in the words of whoever refuses, in output order (`member_set_admit_or_raise`,
        # the same arguments per output), so a configuration the door refused is refused in the door's words.
        # (audit R1-MSE, wave 7: straight here; before, the door's admissions were first replayed on m clones of
        # their own (`_multioutput_classifier_refuse`, deleted) and then made again by this set: m clones and m
        # admissions twice per fit on this route. Recoverable at the parent of the commit that deleted it.)
        var clones = Python.list()
        for j in range(m):  # driver-loop: over the output columns (one clone each, as the door)
            _ = py_call(clones.append, _clone(est, device, origin, context))
        _fit_members_x(clones, mx, code_columns, False, weights, counts, jobs, context, PythonObject(None))
        for j in range(len(clones)):  # driver-loop: over the output columns (one member each)
            _ = py_call(fitted.append, clones[j])
        _set(model, "n_features_in_", PythonObject(mx.d))
        _set(model, "_fitted", PythonObject(True))
        return model
    _meta_member_fit_units(adm, model, fields, True, mx, PythonObject(None), y, weights, classes,
                           Active(Python.list(PythonObject(None)), Python.list(est)), context, taken, units)
    _ = taken  # the columns at the base rows, read in place by the FIT through THE COLUMN TABLE
    _ = len(units.recoded)
    return model


def _multioutput_unit_classes(mx: _MetaX, code_columns: PythonObject, counts: PythonObject, context: PythonObject,
                              mut units: _MultiUnits) raises -> PythonObject:
    """THE UNIT CLASSES of a public MultiOutputClassifier fit (lane L7d, wave 6; the door's `_fit_units_drawn`
    pass, f2ed0dbf1e :726-763, moved here unchanged): per output its int32 codes taken to the base rows
    (`_meta_take`, as `_fit_members_x` took each target), the classes its rows hold (core/member_unit_classes.mojo
    `member_unit_classes` at the fold's row draw: a lacking output's held codes, else empty) and, for a lacking
    one, its codes re-coded onto them (`member_unit_recode`, the base rows). Fills `units` (the column table,
    each unit's class count and held codes) and answers (the taken columns, per output the labels its unit is
    admitted and packed over: the held codes, else 0 .. k_j-1). Each pass splits its rows across the host cores.

    Per site: loop = one public fit, over the outputs; old = one take, one class pass and (lacking) one re-code
    per output; new = the same."""
    var b = trees_builtins()
    var taken = Python.list()
    var labels = Python.list()
    units.given = True
    var draw = trees_address(mx.draw) if mx.draw is not None else 0
    for j in range(len(code_columns)):  # driver-loop: over the outputs (one take, one class pass each)
        var col = _meta_take(mx, code_columns[j], context)
        _ = py_call(taken.append, col)
        var k = Int(py=counts[j])
        var col_n = Int(py=col.shape[0])
        var address = trees_address(col)
        # A drawn unit's held classes are those of its drawn rows (int32 row numbers).
        var held = member_unit_classes(address, draw, False, mx.n if draw != 0 else col_n, k)
        _ = col  # read through its address above
        if len(held) > 0:
            units.recoded.append(member_unit_recode(address, col_n, k, held))
            units.table.append(Int(units.recoded[len(units.recoded) - 1].unsafe_ptr()))
            units.counts.append(len(held))
            units.lacking.append(True)
            var held_labels = Python.list()
            for c in range(len(held)):  # driver-loop: over the unit's held classes (a few labels)
                _ = py_call(held_labels.append, PythonObject(Int(held[c])))
            _ = py_call(labels.append, held_labels)
        else:
            units.table.append(address)
            units.counts.append(k)
            units.lacking.append(False)
            _ = py_call(labels.append, py_call(b.list, py_call(b.range, PythonObject(k))))
        units.held.append(held^)
    _ = mx.draw  # read through its address above
    return Python.tuple(taken, labels)


# DELETED (audit R1-MSE, wave 7): `_multioutput_classifier_refuse` (the door's admissions replayed on m clones of
# their own before the door's route, which then made the same m clones and admissions again); its one caller goes
# straight to that route, whose set raises the same words in the same order (`_multioutput_classifier_fit`).


def _multioutput_member_codes(model: PythonObject, X: PythonObject, mx: _MetaX,
                              context: PythonObject) raises -> PythonObject:
    """Each output's member codes (int32, into that output's `classes_[j]`;
    the members were fitted on the column codes), lane bm-meta-3: UNPACK
    `_vote_unpack` (kind _VOTE_HARD: per member its held native state, else
    its door's codes, `_member_label_codes`'s routes in its order), RUN
    `multioutput_codes_run` (no Python; the GIL released when a member is
    native) into one int32 Array per output allocated here (PACK), which the
    native call writes directly, as `member_held_run`'s new Array was.
    THE FOLD FROM THE STORE (lane vdf-meta5): over a model-selection fold
    `mx` the members read the fold by number (`_codes_fold`); a fold they
    do not serve is admitted (`_x_array`) as before."""
    var nk = trees_keys()
    return _codes_of_x(_attr(model, nk[].k_estimators_, Python.list()), X, mx, context)


def _codes_of_x(members: PythonObject, X: PythonObject, mx: _MetaX, context: PythonObject) raises -> PythonObject:
    """`_codes_of` over `_check_meta_x`'s `mx`: a fold inside model
    selection's resident scope FROM THE STORE (`_codes_fold`), else the
    fold's rows admitted (`_x_array`), else `mx.x` itself."""
    if mx.draw is None:
        return _codes_of(members, mx.x, context)
    var scope = _fold_scope(mx, context)
    if scope != MEMBER_SCOPE_NONE:
        var got = _codes_fold(members, mx, scope, context)
        if got is not None:
            return got
    return _codes_of(members, _x_array(X, context), context)


def _codes_fold(members: PythonObject, mx: _MetaX, scope: Int, context: PythonObject) raises -> PythonObject:
    """THE FOLD FROM THE STORE (lane vdf-meta5): `_codes_of` over a fold
    `mx` with every member opened on its held native state over the base
    (`_fold_open`) and handed the fold's row index, `scope` and one pin
    reference per call (`_FoldPin`): its device takes the fold's rows out of
    the resident base. None, nothing published, when a member is not served
    that way or a call refuses: the caller admits the fold's rows and asks
    `_codes_of` (whose doors raise the members' words). Same rows, same
    order: same codes."""
    var got = _VoteUnpack()
    var out = Python.list()
    var answered = False
    try:
        var opened_all = True
        for i in range(len(members)):  # driver-loop: over members (admission, once each)
            if not _fold_open(got, members[i], mx.x, MEMBER_OP_PREDICT, True, 0, 0, 1.0, True, context):
                opened_all = False
                break
        if opened_all:
            _fold_plans(got)
            var dst = List[Int](capacity=len(got.members))
            for j in range(len(got.members)):  # driver-loop: over members (outputs)
                var col = admitted_vector(mx.n, "<i4", context)
                _ = py_call(out.append, col)
                dst.append(trees_address(col))
            var pin = _FoldPin(mx.x, len(got.members))
            var rows = pin.rows(trees_address(mx.x), mx.base_rows, mx.d, trees_address(mx.draw), mx.n, scope)
            var refused = VOTE_ALL_ANSWERED
            try:
                try:
                    with GILReleased(Python()):
                        refused = multioutput_codes_run(rows, got.members, dst, 0)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = out
                    _ = got
                    raise released_error^
            finally:
                pin.settle()
            answered = refused == VOTE_ALL_ANSWERED
    except e:
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = mx.x  # the rows are read through RUN
    _ = mx.draw
    if not answered:
        return PythonObject(None)
    return out


def _codes_of(members: PythonObject, Xa: PythonObject, context: PythonObject) raises -> PythonObject:
    """The int32 codes of each fitted classifier member of `members` (its
    classes are the ensemble's int codes): UNPACK `_vote_unpack_of`, RUN
    `multioutput_codes_run`; one int32 Array per member (a MultiOutput
    column, a Stacking final estimator)."""
    var got = _vote_unpack_of(members, Xa, _VOTE_HARD, True, PythonObject(None), context)
    var n = _rows(Xa)
    var out = Python.list()
    var dst = List[Int](capacity=len(got.members))
    try:
        for j in range(len(got.members)):  # driver-loop: over members (outputs)
            var col = got.blocks[j]
            if got.members[j].native:
                col = admitted_vector(n, "<i4", context)
            _ = py_call(out.append, col)
            dst.append(trees_address(col))
        var rows = VoteRows(trees_address(Xa), n, _cols(Xa))
        var start = 0
        while True:  # driver-loop: over refusals (at most one round per native member)
            var refused = VOTE_ALL_ANSWERED
            if got.native > 0:
                with GILReleased(Python()):
                    refused = multioutput_codes_run(rows, got.members, dst, start)
            else:
                refused = multioutput_codes_run(rows, got.members, dst, start)
            if refused == VOTE_ALL_ANSWERED:
                break
            # The fallback rule: the refusing member's door raises its words.
            got.members[refused] = _vote_door(members[refused], _VOTE_HARD, Xa, n, 1.0, got.keep, context,
                                              PythonObject(None))
            py_setitem(out, PythonObject(refused), got.keep[len(got.keep) - 1])
            dst[refused] = got.members[refused].address
            got.native -= 1
            start = refused + 1
    except e:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = got
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = Xa  # the rows are read through RUN
    _ = got.keep  # the door blocks are read through RUN
    return out


def _multioutput_classifier_predict(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta5)
    return _multioutput_assemble(model, mx.n, _multioutput_member_codes(model, X, mx, context), context)


def _multioutput_assemble(model: PythonObject, n: Int, codes: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    """`MultiOutputClassifier.predict` from each output's member codes (`n`
    rows): the decoded columns stacked into one (n, m) Array, or per-row
    label lists for label objects no Array holds."""
    var b = trees_builtins()
    var xt = _xt(py_fields(model), context)
    var nk = trees_keys()
    var classes = _attr(model, nk[].k_classes_, Python.list())
    var cols = Python.list()
    var stacked = True
    var all_int = True
    for j in range(len(codes)):  # driver-loop: over members
        var col = trees_decode_labels(classes[j], codes[j], context)
        _ = py_call(cols.append, col)
        if py_type(col) is not py_item(context, nk[].k_array_class):
            stacked = False
        elif String(col.dtype) != "<i8":
            all_int = False
            if String(col.dtype) != "<f8":
                stacked = False
    var glue = _xr(xt)
    if stacked:
        var kind = String("<i8") if all_int else String("<f8")
        var addrs = List[Int]()
        var keep = Python.list()
        for j in range(len(cols)):  # driver-loop: over members
            var col = cols[j]
            if String(col.dtype) != kind:
                var wide = admitted_vector(n, kind, context)
                trees_cast(trees_address(col), String(col.dtype), trees_address(wide), kind, n, context)
                _ = wide  # keep the Python object alive through the native call above
                _ = col  # keep the Python object alive through the native call above
                col = wide
            _ = py_call(keep.append, col)
            addrs.append(trees_address(col))
            _ = col  # keep the Python object alive through the native call above
        var out = admitted_vector(n * len(cols), kind, context)
        var stack_addrs: List[Int] = [trees_address(out)]
        for j in range(len(addrs)):  # driver-loop: over the column address words
            stack_addrs.append(addrs[j])
        _ = xt_stack_w64(glue, stack_addrs, n)
        _ = out  # keep the Python object alive through the native call above
        _ = keep
        return trees_reshape(out, Python.tuple(n, len(cols)), context)
    # label objects (str, mixed) no Array holds: row tuples of them
    var lists = Python.list()
    for j in range(len(cols)):  # driver-loop: over members
        var col = cols[j]
        _ = py_call(lists.append, col if py_type(col) is b.list or py_type(col) is b.tuple else _label_list(col, context))
    var ints = True
    for j in range(len(lists)):  # driver-loop: over members (each column's first label)
        if len(lists[j]) > 0 and not Bool(py=py_call(b.isinstance, lists[j][0], b.int)):
            ints = False
    # Pack exact int/float/bool label objects (bool classes) into one numeric
    # store as before. Any other label object (str, mixed) cannot live in a
    # numeric Array: native_array_from_values refuses it. Those outputs are
    # returned as the per-row label lists (one list of m labels per row), the
    # same label objects the single-output classifiers return for str classes.
    # Lane p2-labels-lists-arrays: the row-major labels are filled in C
    # (p3_interleave_columns: one slice assignment per column); the extend
    # per row is gone. The per-row label lists are built only when the
    # numeric store refuses the labels, by C zip/map over the columns: one
    # new list per row is Python object output a kernel file cannot build,
    # main's recorded debt (tools/hooks/compute_in_shells_baseline.txt).
    var flat = p3_interleave_columns(lists, n)
    var store = PythonObject(None)
    try:
        store = native_array_from_values("q" if ints else "d", flat)
    except:
        var zipped = py_call(b.list, py_call(b.map, b.list, _call_kw(b.zip, py_call(b.tuple, lists), Python.dict())))  # cpu-route: label objects (str/mixed) no Array holds
        return zipped
    return classical_wrap_array(store, Python.tuple(n, len(cols)), "<i8" if ints else "<f8", "C", context)


def _multioutput_classifier_proba(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`MultiOutputClassifier.predict_proba` (lane bm-meta-3): UNPACK
    `_vote_unpack` (kind _VOTE_SOFT: per member its held native state, else
    its door's float32 probabilities and class columns, `_member_scores`'s
    routes), RUN `multioutput_proba_run` into one float64 zero block per
    output allocated here, PACK the (n, k_j) views of them."""
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta5)
    var nk = trees_keys()
    var ks = List[Int]()
    var classes = _attr(model, nk[].k_classes_, Python.list())
    for j in range(len(classes)):  # driver-loop: over members (outputs)
        ks.append(len(classes[j]))
    var members = _attr(model, nk[].k_estimators_, Python.list())
    if mx.draw is None:
        return _probas_of(model, members, ks, mx.x, context)
    var scope = _fold_scope(mx, context)
    if scope != MEMBER_SCOPE_NONE:
        var got = _probas_fold(model, members, ks, mx, scope, context)
        if got is not None:
            return got
    return _probas_of(model, members, ks, _x_array(X, context), context)


def _probas_fold(model: PythonObject, members: PythonObject, ks: List[Int], mx: _MetaX, scope: Int,
                 context: PythonObject) raises -> PythonObject:
    """THE FOLD FROM THE STORE (lane vdf-meta5): `_probas_of` over a fold
    `mx`, every member reading the fold by number out of the resident base
    (`_fold_open`, `_FoldPin`; RUN `multioutput_proba_run`). None, nothing
    published, when a member is not served that way or a call refuses (the
    caller admits the fold's rows and asks `_probas_of`). Same rows, same
    order, same accumulation: same bits."""
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var got = _VoteUnpack()
    var blocks = Python.list()
    var answered = False
    try:
        var opened_all = True
        for i in range(len(members)):  # driver-loop: over members (admission, once each)
            var cols = _sub_cols(members[i], context)
            _ = py_call(got.keep.append, cols)
            if not _fold_open(got, members[i], mx.x, MEMBER_OP_PREDICT_PROBA, True, 0, trees_address(cols), 1.0,
                              True, context):
                opened_all = False
                break
        if opened_all:
            _fold_plans(got)
            var accs = List[Int](capacity=len(got.members))
            for j in range(len(got.members)):  # driver-loop: over members (outputs)
                var acc = _zeros(n * ks[j], context)
                _ = py_call(blocks.append, acc)
                accs.append(trees_address(acc))
            var glue = _xr(xt)
            var pin = _FoldPin(mx.x, len(got.members))
            var rows = pin.rows(trees_address(mx.x), mx.base_rows, mx.d, trees_address(mx.draw), n, scope)
            var refused = VOTE_ALL_ANSWERED
            try:
                try:
                    with GILReleased(Python()):
                        refused = multioutput_proba_run(glue, rows, got.members, ks, accs, 0)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = blocks
                    _ = got
                    raise released_error^
            finally:
                pin.settle()
            answered = refused == VOTE_ALL_ANSWERED
    except e:
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = mx.x  # the rows are read through RUN
    _ = mx.draw
    _ = got.keep  # the class columns are read through RUN
    if not answered:
        return PythonObject(None)
    var out = Python.list()
    for j in range(len(blocks)):  # driver-loop: over members (outputs)
        _ = py_call(out.append, trees_reshape(blocks[j], Python.tuple(n, ks[j]), context))
    return out


def _probas_of(model: PythonObject, members: PythonObject, ks: List[Int], Xa: PythonObject,
               context: PythonObject) raises -> PythonObject:
    """Each fitted classifier member's probabilities placed at its class
    columns of a float64 (n, ks[j]) block (a MultiOutput column, a
    Stacking final estimator): UNPACK `_vote_unpack_of`, RUN
    `multioutput_proba_run`."""
    var xt = _xt(py_fields(model), context)
    var n = _rows(Xa)
    var got = _vote_unpack_of(members, Xa, _VOTE_SOFT, True, PythonObject(None), context)
    var blocks = Python.list()
    var accs = List[Int](capacity=len(got.members))
    try:
        for j in range(len(got.members)):  # driver-loop: over members (outputs)
            var acc = _zeros(n * ks[j], context)
            _ = py_call(blocks.append, acc)
            accs.append(trees_address(acc))
        var rows = VoteRows(trees_address(Xa), n, _cols(Xa))
        var glue = _xr(xt)
        var start = 0
        while True:  # driver-loop: over refusals (at most one round per native member)
            var refused = VOTE_ALL_ANSWERED
            if got.native > 0:
                with GILReleased(Python()):
                    refused = multioutput_proba_run(glue, rows, got.members, ks, accs, start)
            else:
                refused = multioutput_proba_run(glue, rows, got.members, ks, accs, start)
            if refused == VOTE_ALL_ANSWERED:
                break
            # The fallback rule: the refusing member's door raises its words.
            got.members[refused] = _vote_door(members[refused], _VOTE_SOFT, Xa, n, 1.0, got.keep, context,
                                              PythonObject(None))
            got.native -= 1
            start = refused
    except e:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = blocks
        _ = got
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = Xa  # the rows are read through RUN
    _ = got.keep  # the door blocks are read through RUN
    var out = Python.list()
    for j in range(len(blocks)):  # driver-loop: over members (outputs)
        _ = py_call(out.append, trees_reshape(blocks[j], Python.tuple(n, ks[j]), context))
    return out


def _multioutput_classifier_score(model: PythonObject, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
                                  context: PythonObject) raises -> PythonObject:
    """`MultiOutputClassifier.score`: the (weighted) fraction of rows whose
    every output matches."""
    var b = trees_builtins()
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta5)
    var codes = _multioutput_member_codes(model, X, mx, context)
    var pred = _multioutput_assemble(model, mx.n, codes, context)
    var nk = trees_keys()
    if py_type(pred) is not py_item(context, nk[].k_array_class):
        # Label objects no Array holds (str classes): scored in codes.
        return _multioutput_score_codes(model, codes, mx.n, y, sample_weight, context)
    var truth = admit_c_view(y, "y", context)
    var shown = py_call(b.tuple, pred.shape)
    var truth_shape = Python.list()
    for k in range(Int(py=truth.ndim)):  # driver-loop: over array rank metadata
        _ = py_call(truth_shape.append, PythonObject(Int(py=truth.shape[k])))
    if not Bool(py=py_call(b.tuple, truth_shape) == shown):
        raise Error("y has shape " + _repr(py_call(b.tuple, truth_shape)) + ", the predictions have shape " + _repr(shown))
    var n = _rows(pred)
    var m = _cols(pred)
    # One equality flag per cell (the base binding's elementwise compare at
    # one exact dtype), one any-mismatch flag per row (`x_trees_rows_any_unset`),
    # then the (weighted) accuracy of those flags.
    var pdt = String(pred.dtype)
    var tdt = admitted_dtype(truth, context)
    var t_int = tdt == "<i4" or tdt == "<i8" or tdt == "<u4" or tdt == "<u1" or tdt == "<u2" or tdt == "<i1"
    var p_int = pdt == "<i8"
    var size = n * m
    var eq = py_call(py_item(context, nk[].k_array_type), PythonObject("B"), py_call(py_item(context, nk[].k_native_bytes_type), size))
    var eq_addr = Int(py=py_call(eq.buffer_info)[0])  # UNPACK: the flag store's address (Python array)
    var bkey = base_helpers_key(py_item(context, nk[].k_trees_helpers))
    var tc = admitted_vector(size, "<i8" if t_int else "<f8", context)
    trees_cast(Int(py=classical_address(truth)), tdt, trees_address(tc), "<i8" if t_int else "<f8", size, context)
    _ = tc  # keep the Python object alive through the native call above
    _ = truth  # keep the Python object alive through the native call above
    if t_int == p_int:
        _ = base_equal_elements(bkey, trees_address(tc), trees_address(pred), 3 if p_int else 1, size, eq_addr)
        _ = eq  # keep the flag store alive through the native call above
        _ = tc  # keep the Python object alive through the native call above
        _ = pred  # keep the Python object alive through the native call above
    else:
        var ints = tc if t_int else pred
        var flts = pred if t_int else tc
        _ = base_equal_elements(bkey, trees_address(ints), trees_address(flts), 9, size, eq_addr)
        _ = eq  # keep the flag store alive through the native call above
        _ = flts  # keep the Python object alive through the native call above
        _ = ints  # keep the Python object alive through the native call above
    _ = truth^
    return _multioutput_rows_score(model, eq, n, m, False, sample_weight, context)


def _multioutput_rows_score(model: PythonObject, eq: PythonObject, n: Int, m: Int, col_major: Bool,
                            sample_weight: PythonObject, context: PythonObject) raises -> PythonObject:
    """The (weighted) fraction of rows whose m equality flags (`eq`, an
    array('B') of n * m cells) are all set. One native pass writes each
    row's any-mismatch flag (`x_trees_rows_any_unset`; lane ne2-b-members,
    N081: before it a bytes translate to flip the flags, an int32 cast, the
    x_neighbors row test and an `array('i', [1]) * n` of fake labels). The
    accuracy of those flags against zeros counts exactly the rows the
    all-match flags against ones counted, with the same weights: the same
    score bits."""
    var xt = _xt(py_fields(model), context)
    var miss = admitted_vector(n, "<i4", context)
    var glue = _xr(xt)
    _ = xt_rows_any_unset(glue, Int(py=py_call(eq.buffer_info)[0]), trees_address(miss), n, m,
                          1 if col_major else 0)
    _ = eq  # keep the flag store alive through the native call above
    _ = miss  # keep the Python object alive through the native call above
    var zero = admitted_vector(n, "<i4", context)
    var nk = trees_keys()
    var mode = py_get(py_fields(model), nk[].k_numeric_mode)
    return PythonObject(labels_accuracy(zero, miss, sample_weight, mode, labels_scope(model, context)))


def _multioutput_score_codes(model: PythonObject, codes: PythonObject, n: Int, y: PythonObject,
                             sample_weight: PythonObject, context: PythonObject) raises -> PythonObject:
    """`MultiOutputClassifier.score` for outputs whose classes are label
    objects (str): each truth column encoded once against that output's
    fitted classes (-1 for a label it never saw, which never matches) and
    compared with the member's codes (lane ne2-b-members, N084: this score
    raised before, the predicted label lists have no buffer). A label
    matches exactly when it is the predicted class."""
    var b = trees_builtins()
    var nk = trees_keys()
    var classes = _attr(model, nk[].k_classes_, Python.list())
    var m = len(codes)
    var rows = Python.list()
    if _has(y, nk[].k_tolist):
        rows = _label_list(y, context)  # cpu-route: label objects (str/mixed) no Array holds, the explicit label input step
    else:
        rows = py_call(b.list, py_call(b.map, b.list, y))  # cpu-route: label objects (str/mixed) no Array holds
    var width = len(rows[0]) if len(rows) > 0 and _has(rows[0], nk[].k___len__) else 0
    if len(rows) != n or width != m:
        raise Error("y has shape " + _repr(Python.tuple(len(rows), width)) + ", the predictions have shape "
                    + _repr(Python.tuple(n, m)))
    # The label steps run on the estimator's device (labels_scope), read once.
    var label_context = labels_scope(model, context)
    var eq = py_call(py_item(context, nk[].k_array_type), PythonObject("B"), py_call(py_item(context, nk[].k_native_bytes_type), n * m))
    var base = Int(py=py_call(eq.buffer_info)[0])
    var bkey = base_helpers_key(py_item(context, nk[].k_trees_helpers))
    var getter = native_loaded_module("operator").itemgetter
    for j in range(m):  # driver-loop: over the output columns (one member each)
        var column = py_call(b.list, py_call(b.map, py_call(getter, PythonObject(j)), rows))  # cpu-route: label objects (str/mixed) no Array holds, one output column at a time
        var listed = classifier_label_list(classes[j], context)
        if py_type(listed) is not b.list and py_type(listed) is not b.tuple:
            listed = _label_list(listed, context)
        var truth = trees_class_codes(score_classification_encoded(column, "y", context), listed, label_context)
        var pred = codes[j]
        _ = base_equal_elements(bkey, trees_address(truth), trees_address(pred), 2, n, base + j * n)
        _ = eq  # keep the flag store alive through the native call above
        _ = truth  # keep the Python object alive through the native call above
        _ = pred  # keep the Python object alive through the native call above
    return _multioutput_rows_score(model, eq, n, m, True, sample_weight, context)


# --------------------------------------------------------------- OneVsRest


def _ovr_fit(model: PythonObject, X: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    _ = _jobs(model, True)  # its words only (the META FIT runs its own workers)
    # THE FOLD IN PLACE (lane vdf-meta3): a DeviceRows fold is read out of its base (`_meta_x_fit`). Read
    # once, handed to the one route; X before y, as the old door refused them (audit A7, wave 5).
    var mx = _meta_x_fit(X, context)
    var labels = trees_encode_labels(y, labels_scope(model, context))
    _set(model, "classes_", labels.classes)
    var k = len(labels.classes)
    if k < 2:
        raise Error("y has fewer than 2 classes")
    var nk = trees_keys()
    var est = _attr(model, nk[].k_estimator, PythonObject(None))
    _require_member(est, _owner(model), context)
    # The member runs on the ensemble's device (bindings/trees_meta_device_door.mojo): read once per fit.
    var device = py_get(py_fields(model), "device")
    var origin = meta_device_origin(model, device)
    meta_members_device(device, Python.list(est), _owner(model), origin, context, trees_builtins())
    # THE META ADMISSION (wave 4i): from the configuration alone (no X or y read).
    var adm = _meta_fit_admit(model, py_fields(model), labels.classes, context)
    # The old door's empty member list, set before any fit (audit A7, wave 5: a failed fit leaves it).
    _set(model, "estimators_", Python.list())
    # THE META ROUTE (lane typed-core-L7, wave 4h): one META_OVR member (core/ensemble_member.mojo `_fit_ovr`:
    # the same units on the codes or the class indicators), each unit adopted into its clone's hold; the
    # only fit route since wave 4i (the door's clone-set route deleted). Per site: loop = one public fit;
    # old = k indicator Arrays and k clone admissions in one set; new = one META admission (its base once),
    # the indicators inside the META FIT; no added call, copy or scan.
    if not adm.owner.published:
        _meta_refuse_admitted(adm, Python.list(est), 2, _owner(model), context, PythonObject(None))
    _meta_member_fit(adm, model, py_fields(model), True, mx, labels.codes, y, PythonObject(None),
                     labels.classes, Active(Python.list(PythonObject(None)), Python.list(est)), context,
                     PythonObject(None))
    return model


def _proba_positive(xt: PythonObject, e: PythonObject, Xa: PythonObject, context: PythonObject) raises -> PythonObject:
    """`OneVsRestClassifier._proba_positive`: predict_proba's column for
    code 1 (zeros when the member never saw it), float32 (n,)."""
    var n = _rows(Xa)
    var p = _out2d(_member_scores(e, "predict_proba", Xa, context), n, context)
    var at = _index_of_one(e, context)
    if at < 0:
        _ = p^
        return admitted_vector(n, "<f4", context)
    var col = _one_col(xt, p.view(), at, context)
    _ = p^
    return trees_reshape(col, Python.tuple(n), context)


def _positive(xt: PythonObject, e: PythonObject, Xa: PythonObject, context: PythonObject) raises -> PythonObject:
    """`OneVsRestClassifier._positive`: decision_function when the member
    has one, else predict_proba's column for code 1."""
    if prep_estimator_has(e, "decision_function", context):
        return _f32_array(_member_scores(e, "decision_function", Xa, context), 1, "score", context)
    return _proba_positive(xt, e, Xa, context)


def _ovr_door(member: PythonObject, decision: Bool, Xa: PythonObject, n: Int, keep: PythonObject,
              context: PythonObject, answer: PythonObject) raises -> VoteMember:
    """One OneVsRest member's float32 block from its own door (the path that
    raises the estimator's own words): its decision column, else its
    predict_proba block. `answer`: the Array its held native state already
    wrote (`member_held_run`), else None and the door is called."""
    if decision:
        var given = answer if answer is not None else meta_member_call(member, "decision_function",
                                                                       Python.tuple(Xa), context)
        var blk = _out2d(_f32_array(given, 1, "score", context), n, context)
        _ = py_call(keep.append, blk.array)
        var out = VoteMember(blk.address, blk.cols, 0, 1.0)
        _ = blk^
        return out^
    var p = _out2d(answer if answer is not None else meta_member_call(member, "predict_proba", Python.tuple(Xa),
                                                                      context), n, context)
    _ = py_call(keep.append, p.array)
    var out = VoteMember(p.address, p.cols, 0, 1.0)
    _ = p^
    return out^


def ovr_member_words(member: PythonObject, decision: Bool, context: PythonObject) raises -> Tuple[Bool, Int]:
    """X-FREE UNPACK of one OneVsRest member (lane mf-shap3, 2026-11-23; `_ovr_fused` and Kernel / Permutation
    SHAP): whether it scores by decision_function (`decision` asked and it has one) and its positive column (0
    for a decision column; else its predict_proba column of code 1, -1 when it never saw code 1)."""
    var by_decision = decision and prep_estimator_has(member, "decision_function", context)
    return (by_decision, 0 if by_decision else _index_of_one(member, context))


def _ovr_fused(xt: PythonObject, members: PythonObject, Xa: PythonObject, n: Int, k: Int,
               decision: Bool, finish: Int, context: PythonObject) raises -> PythonObject:
    """The k > 2 OneVsRest epilogue (THE OVR SPLIT, lane bm-meta-2,
    2026-11-22). UNPACK: per member whether it scores by decision_function
    (when `decision` and it has one) and its positive column, then its held
    native state when its family serves the operation (`_member_open`; a kind
    that must run with the GIL held answers here, as before), else its door's
    block (`_ovr_door`). RUN: xtrees/trees_meta_vote_run.mojo
    `ovr_assemble_run` (the native calls, then the one `x_trees_ovr_assemble`
    program), the GIL released when a member is native. PACK: `out`,
    allocated here. A native member that refuses is asked through its door
    and RUN runs again (the fallback rule). Before the split this loop made
    one Array per member answer: the same blocks, the same program."""
    var out = admitted_vector(n, "<i4", context) if finish == 2 else admitted_vector(n * k, "<f8", context)
    var got = _VoteUnpack()
    var at = List[Int]()
    var uses_decision = List[Bool]()
    try:
        for j in range(len(members)):  # driver-loop: over members (admission, once each)
            var member = members[j]
            var words = ovr_member_words(member, decision, context)
            var by_decision = words[0]
            uses_decision.append(by_decision)
            at.append(words[1])
            var operation = MEMBER_OP_DECISION if by_decision else MEMBER_OP_PREDICT_PROBA
            var opened = _member_open(member, Xa, operation, True, context)
            if opened.served and not opened.gil_free:
                var answer = PythonObject(None)
                try:
                    answer = member_held_run(opened, trees_address(Xa), n, _cols(Xa), context)
                finally:
                    member_held_close(opened)
                got.members.append(_ovr_door(member, by_decision, Xa, n, got.keep, context, answer))
                continue
            if opened.served:
                got.members.append(VoteMember(len(got.opened), opened.held.state, operation, opened.cols,
                                              opened.dtype, 0, 1.0))
                got.native += 1
                got.opened.append(opened^)
                continue
            got.members.append(_ovr_door(member, by_decision, Xa, n, got.keep, context, PythonObject(None)))
        for i in range(len(got.members)):  # driver-loop: over members (the native plans by address, now final)
            if got.members[i].native:
                got.members[i].plan = Int(UnsafePointer(to=got.opened[got.members[i].plan].held.plan))
    except e:
        _vote_close(got)
        raise e^
    var rows = VoteRows(trees_address(Xa), n, _cols(Xa))
    var glue = _xr(xt)
    var address = trees_address(out)
    while True:  # driver-loop: over refusals (at most one round per native member)
        var refused = VOTE_ALL_ANSWERED
        try:
            if got.native > 0:
                with GILReleased(Python()):
                    refused = ovr_assemble_run(glue, rows, got.members, at, k, finish, address)
            else:
                refused = ovr_assemble_run(glue, rows, got.members, at, k, finish, address)
        except e:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = got
            _vote_close(got)
            raise e^
        if refused == VOTE_ALL_ANSWERED:
            break
        got.members[refused] = _ovr_door(members[refused], uses_decision[refused], Xa, n, got.keep, context,
                                         PythonObject(None))
        got.native -= 1
    _vote_close(got)
    _ = Xa  # the rows are read through RUN
    _ = got.keep  # the door blocks are read through RUN
    _ = out
    return out


def _ovr_fused_fold(xt: PythonObject, members: PythonObject, mx: _MetaX, scope: Int, k: Int, decision: Bool,
                    finish: Int, context: PythonObject) raises -> PythonObject:
    """THE FOLD FROM THE STORE (lane vdf-meta5): `_ovr_fused` over a fold
    `mx`, every member reading the fold by number out of the resident base
    (`_fold_open`, `_FoldPin`; RUN `ovr_assemble_run`, the same program over
    the same blocks). None, nothing published, when a member is not served
    that way or a call refuses: the caller admits the fold's rows and runs
    `_ovr_fused` (whose doors raise the members' words)."""
    var n = mx.n
    var out = admitted_vector(n, "<i4", context) if finish == 2 else admitted_vector(n * k, "<f8", context)
    var got = _VoteUnpack()
    var at = List[Int]()
    var answered = False
    try:
        var opened_all = True
        for j in range(len(members)):  # driver-loop: over members (admission, once each)
            var words = ovr_member_words(members[j], decision, context)
            at.append(words[1])
            var operation = MEMBER_OP_DECISION if words[0] else MEMBER_OP_PREDICT_PROBA
            if not _fold_open(got, members[j], mx.x, operation, True, 0, 0, 1.0, True, context):
                opened_all = False
                break
        if opened_all:
            _fold_plans(got)
            var glue = _xr(xt)
            var address = trees_address(out)
            var pin = _FoldPin(mx.x, len(got.members))
            var rows = pin.rows(trees_address(mx.x), mx.base_rows, mx.d, trees_address(mx.draw), n, scope)
            var refused = VOTE_ALL_ANSWERED
            try:
                try:
                    with GILReleased(Python()):
                        refused = ovr_assemble_run(glue, rows, got.members, at, k, finish, address)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = got
                    raise released_error^
            finally:
                pin.settle()
            answered = refused == VOTE_ALL_ANSWERED
    except e:
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = mx.x  # the rows are read through RUN
    _ = mx.draw
    if not answered:
        return PythonObject(None)
    return out


def _ovr_binary_fold(xt: PythonObject, member: PythonObject, mx: _MetaX, scope: Int,
                     context: PythonObject) raises -> PythonObject:
    """THE FOLD FROM THE STORE (lane vdf-meta5): binary OneVsRest
    predict_proba over a fold `mx`: the one member's predict_proba read by
    number out of the resident base, its column of code 1 (zeros when it
    never saw code 1) and the rows (1 - p, p) (RUN `ovr_binary_proba_run`:
    `_proba_positive` and `_trees_binary_proba` over the same words). None
    when the member is not served that way or refuses."""
    var n = mx.n
    var out = admitted_vector(2 * n, "<f8", context)
    var got = _VoteUnpack()
    var answered = False
    try:
        var at = _index_of_one(member, context)
        if _fold_open(got, member, mx.x, MEMBER_OP_PREDICT_PROBA, True, 0, 0, 1.0, True, context):
            _fold_plans(got)
            var glue = _xr(xt)
            var address = trees_address(out)
            var pin = _FoldPin(mx.x, 1)
            var rows = pin.rows(trees_address(mx.x), mx.base_rows, mx.d, trees_address(mx.draw), n, scope)
            var refused = VOTE_ALL_ANSWERED
            try:
                try:
                    with GILReleased(Python()):
                        refused = ovr_binary_proba_run(glue, rows, got.members[0], at, address)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = out
                    _ = got
                    raise released_error^
            finally:
                pin.settle()
            answered = refused == VOTE_ALL_ANSWERED
    except e:
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = mx.x  # the rows are read through RUN
    _ = mx.draw
    if not answered:
        return PythonObject(None)
    return trees_reshape(out, Python.tuple(n, 2), context)


def _ovr_predict(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    return trees_decode_labels(_attr(model, nk[].k_classes_, PythonObject(None)), _ovr_codes(model, X, context), context)


def _ovr_codes(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`OneVsRestClassifier.predict` before its decode: int32 codes into
    `classes_`. THE FOLD FROM THE STORE (lane vdf-meta5): a model-selection
    fold is read by number out of its resident base (`_codes_fold` for the
    binary member, `_ovr_fused_fold` for k members); a fold its members do
    not serve that way is admitted (`_x_array`) as before."""
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta5)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var nk = trees_keys()
    var classes = _attr(model, nk[].k_classes_, PythonObject(None))
    var k = len(classes)
    var members = _attr(model, nk[].k_estimators_, Python.list())
    var scope = _fold_scope(mx, context)
    if scope != MEMBER_SCOPE_NONE:
        if k == 2:
            var codes = _codes_fold(Python.list(members[0]), mx, scope, context)
            if codes is not None:
                return codes[0]
        elif len(members) == k:
            var codes = _ovr_fused_fold(xt, members, mx, scope, k, True, 2, context)
            if codes is not None:
                return codes
    var Xa = mx.x if mx.draw is None else _x_array(X, context)
    if k == 2:
        return _member_label_codes(members[0], Xa, context)
    if len(members) == k:
        return _ovr_fused(xt, members, Xa, n, k, True, 2, context)
    var acc = _class_zero(xt, n * k, context)
    var rows = _arange(xt, n, context)
    for j in range(len(members)):  # driver-loop: over members
        var blk = _out2d(_positive(xt, members[j], Xa, context), n, context)
        _ = _place(xt, acc, n, k, blk.view(), rows, j)
        _ = blk^
    return _argmax(xt, acc, n, k, context)


def _ovr_predict_proba(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta5)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var nk = trees_keys()
    var k = len(_attr(model, nk[].k_classes_, Python.list()))
    var members = _attr(model, nk[].k_estimators_, Python.list())
    var glue = _xr(xt)
    var scope = _fold_scope(mx, context)
    if scope != MEMBER_SCOPE_NONE:
        if k == 2:
            var proba = _ovr_binary_fold(xt, members[0], mx, scope, context)
            if proba is not None:
                return proba
        elif len(members) == k:
            var proba = _ovr_fused_fold(xt, members, mx, scope, k, False, 1, context)
            if proba is not None:
                return trees_reshape(proba, Python.tuple(n, k), context)
    var Xa = mx.x if mx.draw is None else _x_array(X, context)
    if k == 2:
        # `_trees_binary_proba`: rows (1 - p, p) of the positive column
        var p = _f32_array(_proba_positive(xt, members[0], Xa, context), 1, "p", context)
        var out = admitted_vector(2 * n, "<f8", context)
        _ = xt_binary_proba(glue, trees_address(p), trees_address(out), n)
        _ = out  # keep the Python object alive through the native call above
        _ = p  # keep the Python object alive through the native call above
        return trees_reshape(out, Python.tuple(n, 2), context)
    if len(members) == k:
        return trees_reshape(_ovr_fused(xt, members, Xa, n, k, False, 1, context), Python.tuple(n, k), context)
    var acc = _class_zero(xt, n * k, context)
    var rows = _arange(xt, n, context)
    for j in range(len(members)):  # driver-loop: over members
        var blk = _out2d(_proba_positive(xt, members[j], Xa, context), n, context)
        _ = _place(xt, acc, n, k, blk.view(), rows, j)
        _ = blk^
    _ = xt_normalize_rows(glue, trees_address(acc), n, k)
    _ = acc  # keep the Python object alive through the native call above
    return trees_reshape(acc, Python.tuple(n, k), context)


# ------------------------------------------------------------- Calibration


def _cal_scores(model: PythonObject, xt: PythonObject, e: PythonObject, Xa: PythonObject,
                context: PythonObject, ensemble: Bool, mut calibrate: List[Int], rows: Int = -1) raises -> PythonObject:
    """`CalibratedClassifierCV._scores`: (n, c) float64 scores, c = 1 when
    binary, else one column per class, placed by THE PLACEMENT RULE
    (xtrees/trees_calibrated_fit_run.mojo `cal_fold_place`, the native RUN's
    own rule; lane mf-cal3b: scikit-learn's placement of a member that lacks
    a class, its refusals in its words); `calibrate` gets the columns that
    are calibrated (ensemble). `rows`: the row count when the caller knows it
    (a resident DeviceRows fold side, whose `shape` is a Python property of
    `_arena_io.DeviceRows` since 9b369cd34f: reading it from here ran Python
    inside the fit)."""
    var n = rows if rows >= 0 else _rows(Xa)
    var nk = trees_keys()
    var k = len(_attr(model, nk[].k_classes_, Python.list()))
    var decision = prep_estimator_has(e, "decision_function", context)
    var out: PythonObject
    if decision:
        out = _member_scores(e, "decision_function", Xa, context)
    else:
        out = _member_scores(e, "predict_proba", Xa, context)
    var blk = _out2d(out, n, context)
    var glue = _xr(xt)
    # The member's classes as ensemble codes (`_sub_cols`), then the rule.
    var sub_cols = _sub_cols(e, context)
    var ks = len(_attr(e, nk[].k_classes_, Python.list()))
    var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=trees_address(sub_cols))
    var held = List[Int32](capacity=ks)
    for c in range(ks):  # driver-loop: over the member's class codes (a few words)
        held.append(codes[c])
    _ = sub_cols  # read through `codes` above
    var place = cal_fold_place(k, held, MEMBER_OP_DECISION if decision else MEMBER_OP_PREDICT_PROBA, blk.cols,
                               ensemble, n)
    calibrate = place.calibrate.copy()
    # The scores' storage is allocated here (PACK: the Array returned); the placement is the typed RUN
    # xtrees/trees_calibrated_fit_run.mojo `meta_cal_place_scores` (lane FW-ENS, wave 6: this function's
    # arithmetic, moved unchanged; lane ENS2: one body with the fit RUN's folds; no iota passed: it makes
    # arange(blk_rows) itself, as `_one_col` did).
    var acc: PythonObject
    if k == 2:
        acc = _zeros(n, context)
    else:
        acc = _class_zero(xt, n * k, context)
    meta_cal_place_scores(glue, place, blk.address, blk.rows, blk.cols, n, k, trees_address(acc))
    _ = acc  # keep the Python object alive through the native calls above
    _ = blk^
    return trees_reshape(acc, Python.tuple(n, 1 if k == 2 else k), context)


def _calibrated_probs(model: PythonObject, xt: PythonObject, e: PythonObject, cals: PythonObject, Xa: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    """`CalibratedClassifierCV._calibrated`: the flat (n, k) probabilities of
    one (member, calibrators) pair."""
    var n = _rows(Xa)
    var nk = trees_keys()
    var k = len(_attr(model, nk[].k_classes_, Python.list()))
    var which = List[Int]()
    var S = _cal_scores(model, xt, e, Xa, context, True, which)
    var c = _cols(S)
    var w = 2 if k == 2 else k
    var acc = admitted_vector(n * w, "<f8", context)
    var glue = _xr(xt)
    # UNPACK: calibrator j's words (Platt's a, b; isotonic knots), then RUN: core/ensemble_meta_run.mojo
    # `meta_cal_apply_one` before calibrator j + 1 is read (the old interleaved order, no list or keep list per
    # pair; lane ENS2 audit), then `meta_cal_finish` (lane FW-ENS, wave 6: this function's glue ops, moved
    # unchanged, in the same order).
    var s_at = trees_address(S)
    var acc_at = trees_address(acc)
    for j in range(len(cals)):  # driver-loop: over the class columns (one calibrator each)
        var entry = cals[j]
        var par = entry[1]
        if String(entry[0]) == "sigmoid":
            meta_cal_apply_one(glue, s_at, c, acc_at, n, k, j,
                               CalFit(False, Float64(py=par[0]), Float64(py=par[1]), 0, 0, 0))
        else:
            var knots_x = par[0]
            var knots_y = par[1]
            meta_cal_apply_one(glue, s_at, c, acc_at, n, k, j,
                               CalFit(True, 0.0, 0.0, trees_address(knots_x), trees_address(knots_y), Int(py=par[2])))
            _ = knots_x
            _ = knots_y
    meta_cal_finish(glue, acc_at, n, k)
    _ = S  # keep the Python object alive through the native calls above
    _ = acc  # keep the Python object alive through the native calls above
    return acc


def _cal_scope_op(obj: PythonObject, op: String, args: PythonObject, mctx: PythonObject) raises:
    """One `_arena_io` resident-scope operation ("scope_enter" / "scope_exit"), called directly in the cache
    door that serves it (bindings/arena_cache_release_door.mojo `arena_cache_release_operation`, the function
    the rows door's C function `arena_rows_c` dispatches these two operations to; the direct form
    bindings/prep_classify_native_door.mojo `resident_enter_min` already uses). Lane ENS2 (wave 6, item 2b):
    it replaces the boxed by-name call of that C function (`family_call(family_msel_rows_entry, obj, op, args,
    rows context)`: an argument tuple, an operation string, a call into another image and a string dispatch
    per operation). The same rows context, the same state (core/arena_state.mojo ARENA_SCOPES, one named
    registry per process; this door's image already compiles the cache door). A failure raises what the C
    function raised: its one error ladder (`arena_rows_error_raise`), held as the pending exception, as the
    by-name call's `stash_python_error` left it.
    Audit lane AIMP (wave 6): the direct call stands for the by-name one only when the context's rows entry IS
    that C function (a builtin function, the test model selection's twin `_rows_scope_call` makes,
    bindings/msel_cv_door.mojo); any other entry (a build whose rows binding is not loaded) is called by name
    as before, so it raises (or runs) exactly what the old call did, never a scope the old door refused to
    open. One dict read and one type compare per scope operation, as the old call read the entry."""
    var nk = trees_keys()
    var entry = py_item(mctx, nk[].k_family_msel_rows_entry)
    var rows_context = py_item(mctx, nk[].k_family_msel_rows_context)
    if py_type(entry) is not py_type(trees_builtins().len):
        _ = family_call(entry, obj, PythonObject(op), args, rows_context)
        return
    try:
        _ = arena_cache_release_operation(obj, op, args, rows_context)
    except error:
        _ = arena_rows_error_raise(error)
        var stashed = stash_python_error()  # a temporary: the call result cannot alias the caught error (compile)
        raise stashed^


def _cal_rows_resident(base: PythonObject, Xa: PythonObject, n: Int, d: Int, context: PythonObject) raises -> Bool:
    """UNPACK, once per fit (THE RESIDENT ROWS, lane mf-cal7): whether the
    fit runs inside a resident scope of its own: the base's class takes
    DeviceRows (its plan's `device_rows` word: the naive Bayes and
    discriminant classifiers) and X is a non-empty float32 C-order block.
    Whether the fold members then read X by row index is their member's
    answer on its image (`_cal_native`: MEMBER_CAN_ROW_INDEX and
    MEMBER_CAN_SCOPE); a host image's member keeps the gathered rows."""
    if n <= 0 or d <= 0 or String(py=Xa.dtype) != "<f4" or String(py=Xa.order) != "C":
        return False
    var nk = trees_keys()
    # device="cpu" beside a GPU set (lane vdf-meta): this fit runs in the CPU
    # run context (bindings/trees_route_boundary_door.mojo `trees_cpu_context`,
    # the context that names itself), its base on the host images, which keep
    # the gathered rows: no device scope is entered. Same rows, same order.
    if py_get(context, nk[].k_device_cpu_context) is context:
        return False
    var plan = prep_estimator_plan(base, context)
    return plan is not None and _truthy(py_get(plan, nk[].k_device_rows, PythonObject(False)))


def _cal_scope_open(mctx: PythonObject) raises -> PythonObject:
    """Enter a resident scope (`_arena_io.resident`) on this thread with the
    DeviceRows floor: only a row-indexed base (the fold rows taken on the
    device out of it) stays resident, no other program input across folds,
    as model selection's `msel_rows_scope_open` enters its own. The caller
    leaves it with `_cal_scope_close` on every path."""
    var nk = trees_keys()
    var b = trees_builtins()
    var opened = native_storage_allocate(family_call(b.getattr, py_item(mctx, nk[].k_family_msel_arena_io),
                                                     PythonObject("resident")))
    # the floor goes to the native scope state with the enter call
    _cal_scope_op(opened, "scope_enter", Python.tuple(PythonObject(1 << 62)), mctx)
    return opened


def _cal_scope_close(scope: PythonObject, mctx: PythonObject) raises:
    """Leave a scope `_cal_scope_open` entered: its caches and the references
    they took are released."""
    _cal_scope_op(scope, "scope_exit", Python.tuple(PythonObject(None), PythonObject(None), PythonObject(None)), mctx)


# TOMBSTONE (plain door path, no define): `_cal_native`, `_cal_pack`, `_cal_f64`, `_cal_fit_words` and
# `_cal_warn_lacking` (CalibratedClassifierCV's typed-RUN fit in the public door: its member set, the cv splits,
# the resident scoring pins, the fold-in-place indexes, the scores' method refusals and the lacking-fold
# warnings) deleted 2026-12-04 by lane typed-core-L7 wave 4j: the fit is ONE META_CALIBRATED member FIT
# (core/ensemble_member.mojo `_fit_cal`, which gained every one of them); code recoverable at 70f55a0c0e.
# TOMBSTONE (plain door path, no define): `_CalUnits`, `_cal_units_thread`,
# `_cal_units_run`, `_CAL_DONE` and `_CAL_NOT_MEMBER` (CalibratedClassifierCV's
# door fold units and the answer that sent a base to them) deleted 2026-11-23
# by lane mf-del8: every base is the typed RUN's (`_cal_native`), or refused
# there in its refuser's words; code recoverable at f1385f8f1c.


def _cal_marker(base: PythonObject, classes: PythonObject, context: PythonObject, b: PythonObject) raises -> Int:
    """UNPACK (lane mf-meta5b): the code of the unlabeled marker among `classes` when the base is a
    LabelPropagation / LabelSpreading member (its fit reads -1 as unlabeled), else -1."""
    var plan = prep_estimator_plan(base, context)
    if plan is None or py_get(plan, "member") is None:
        return -1
    var mark = member_mark(plan, b)
    if not xneighbors_kind_reads_marker(mark.family, mark.kind):
        return -1
    return xneighbors_marker_index(classes)


def _cal_cv_first(model: PythonObject, codes: PythonObject, n: Int, k: Int, context: PythonObject) raises:
    """THE CV REFUSALS FIRST (audit R2-MSE, wave 7; failure path only): scikit-learn's two cv refusals
    (`cal_cv_check`: the fold count against the smallest class, LeaveOneOut), raised when they apply, as the
    old door ran them before anything else it refused (f2ed0dbf1e `_calibrated_fit`, guarded the same way: only
    when y's rows are X's). Returns when they do not apply. Never called on a fit that refuses nothing."""
    if Int(py=codes.shape[0]) != n:
        return
    var nk = trees_keys()
    var cv_words = msel_cv_fold_words(_attr(model, nk[].k_cv, PythonObject(None)), prep_native_context(context))
    cal_cv_check(trees_address(codes), n, k, cv_words[0], cv_words[1])
    _ = codes  # keep the Python object alive through the native count above


def _cal_cv_words(text: String) -> Bool:
    """Whether `text` is one of `cal_cv_check`'s two refusals (xtrees/trees_calibrated_fit_run.mojo: the fold
    count against a class, LeaveOneOut). Failure path only."""
    return (text == CAL_LOO_WORDS or (text.startswith("Requesting ")
                                      and text.find("-fold cross-validation but provided less than ") >= 0))


def _cal_pairs_restore(fields: PythonObject, key: PythonObject, had: Bool, prior: PythonObject) raises:
    """The pair list as the old door left it after a refusal it raised before writing it (audit R2-MSE, wave 7;
    failure path only): the prior value back, or no attribute when the estimator had none."""
    if had:
        py_setitem(fields, key, prior)
    else:
        _ = py_call(fields.pop, key, PythonObject(None))


def meta_cal_scores_refuse(text: String, base: PythonObject, context: PythonObject) raises:
    """THE SCORES' METHOD (lane typed-core-L7, wave 4j; failure path only): a META calibrated FIT's
    `META_CAL_NO_SCORES` status raised in the deleted `_cal_native`'s words, in the base's name: a hard
    VotingClassifier base, or a base whose kind and class have neither decision_function nor predict_proba,
    in scikit-learn 1.9's `_check_response_method` AttributeError; a base whose kind lacks the native call
    its class answers, natively refused naming the gap. Returns for any other text."""
    if not text.startswith(META_CAL_NO_SCORES):
        return
    var name = String(py_type(base).__name__)
    var digit = String(text[byte=String(META_CAL_NO_SCORES).byte_length():])
    if digit == "0" or (digit == "1" and not prep_estimator_has(base, "predict_proba", context)):
        raise Error("AttributeError: " + name
                    + " has none of the following attributes: decision_function, predict_proba.")
    var decision = prep_estimator_has(base, "decision_function", context)
    raise Error("NotImplementedError: CalibratedClassifierCV: " + name + "'s native member has no "
                + ("decision_function" if decision else "predict_proba")
                + " call, which the calibration scores read. Use a base whose member serves it.")


def _calibrated_fit(model: PythonObject, X: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    """CalibratedClassifierCV.fit as ONE META_CALIBRATED member (lane typed-core-L7, wave 4j;
    core/ensemble_member.mojo `_fit_cal`: the cv folds, one unit per fold over its train rows (and one over
    every row for ensemble=False), the scores and the calibrators in one RUN, `calibrated_fit_run`), packed
    as the door packed it (`calibrated_classifiers_`, each pair's clone adopting its unit's state).
    THE FOLD IN PLACE: a DeviceRows fold's base and rows go to the FIT as X and its row index (`_meta_x_fit`).
    THE RESIDENT ROWS (fb12-rows, a measured winner kept): for a base whose class takes DeviceRows the fit
    runs inside one resident scope (`_cal_scope_open`), whose word and X's pin the META FIT hands its units'
    fits and every fold's scoring call (`_meta_member_fit`, `CalFitPlan.resident`).

    Per site: loop = one public fit; old = the door's splitter run, (folds + 1) clone admissions into one set,
    one pin reference per fold, the RUN, the pack of each clone; new = one META admission (the base once),
    the same RUN inside the META FIT (its own folds: no splitter run here), one X pin reference (one cache
    takes it at most once), the same packs and adoptions. With a fold in place the FIT reads the fold's n
    codes the door holds (`call.y_given`, audit A7 wave 5: the wave-4j gather of them is gone); nothing
    added."""
    _calibrated_validate(model, context)
    # THE FOLD IN PLACE (lane vdf-meta4): a DeviceRows fold (the class opts in with `_mojolearn_device_rows`)
    # is read out of its host base (`_meta_x_fit`).
    var mx = _meta_x_fit(X, context)
    var labels = trees_encode_labels(y, labels_scope(model, context))
    _set(model, "classes_", labels.classes)
    var k = len(labels.classes)
    if k < 2:
        raise Error("y has fewer than 2 classes")
    var nk = trees_keys()
    var base = PythonObject(None)
    var ensemble = True
    var adm = _MetaAdmitted(MemberOwner(), PythonObject(None))
    try:
        base = _attr(model, nk[].k_estimator, PythonObject(None))
        if base is None:
            base = prep_estimator_clone(py_item(py_item(context, nk[].k_native_estimator_defaults),
                                                nk[].k_LinearSVC), context)
        _require_member(base, _owner(model), context)
        # The base runs on the calibration's device (bindings/trees_meta_device_door.mojo): read once per fit.
        var device = py_get(py_fields(model), "device")
        var origin = meta_device_origin(model, device)
        meta_members_device(device, Python.list(base), _owner(model), origin, context, trees_builtins())
        # Inconsistent X and y rows, in the door's `_splits` words (scikit-learn's `indexable`).
        var codes_view = labels.codes
        var n_y = Int(py=codes_view.shape[0])
        _ = codes_view
        if n_y != mx.n:
            raise Error("Found input variables with inconsistent numbers of samples: [" + String(mx.n) + ", "
                        + String(n_y) + "]")
    except error:
        # THE CV REFUSALS FIRST (audit R2-MSE, wave 7; failure path only): the old door ran scikit-learn's two
        # cv refusals (`cal_cv_check`) right after the label encode, before the base, its member check, the
        # device, the rows and the member refusals (f2ed0dbf1e `_calibrated_fit`); the META FIT runs them
        # (core `_fit_cal`), after those. When one of those refuses, the cv refusal the old door would have
        # raised first is raised instead; a fit that refuses nothing here pays nothing (no second count).
        _cal_cv_first(model, labels.codes, mx.n, k, context)
        raise error^
    # The old door's empty pair list, set before any fit (audit A7, wave 5: a failed fit leaves it, as before).
    # The prior value is kept for THE CV REFUSALS FIRST below (the old door raised them before this write).
    var cal_fields = py_fields(model)
    var cal_key = PythonObject("calibrated_classifiers_")
    var had_pairs = py_contains(cal_fields, cal_key)
    var prior_pairs = py_get(cal_fields, cal_key)
    _set(model, "calibrated_classifiers_", Python.list())
    try:
        ensemble = _truthy(_attr(model, nk[].k_ensemble, PythonObject(True)))
        # THE UNLABELED MARKER with two classes and ensemble=False (lane mf-ens6): scikit-learn's own fit fails,
        # in its words, before any fit (the admission would answer unpublished on them).
        if not ensemble and k == 2 and _cal_marker(base, labels.classes, context, trees_builtins()) >= 0:
            raise Error(META_CAL_BINARY_MARKER_WORDS)
        adm = _meta_fit_admit(model, py_fields(model), labels.classes, context)
        if not adm.owner.published:
            # Failure path only (audit A7, wave 5). An admission that RAISED raises its words: a cv index list the
            # admission reads (`_user_folds`: "each cv split must be a (train, test) pair", "cv produced no
            # splits"), as the old door's `_splits` raised them. Otherwise the base's refusal over the old set's
            # labels: `classes_` (its class_weight read over them), an empty list for an unlabeled-marker base.
            if adm.failure.byte_length() > 0:
                # The old door's `_splits` raised these before it wrote the pair list (audit R2-MSE, wave 7).
                _cal_pairs_restore(cal_fields, cal_key, had_pairs, prior_pairs)
                raise Error(adm.failure)
            var set_labels = labels.classes
            if _cal_marker(base, labels.classes, context, trees_builtins()) >= 0:
                set_labels = Python.list()
            _meta_refuse(Python.list(base), k, _owner(model), context, set_labels)
    except error:
        # THE CV REFUSALS FIRST (above; failure path only), with the pair list as the old door left it when they
        # refused: it had not written it yet.
        try:
            _cal_cv_first(model, labels.codes, mx.n, k, context)
        except cv_error:
            _cal_pairs_restore(cal_fields, cal_key, had_pairs, prior_pairs)
            raise cv_error^
        raise error^
    var mctx = PythonObject(None)
    var scope = PythonObject(None)
    if _cal_rows_resident(base, mx.x, mx.base_rows, mx.d, context):
        mctx = prep_native_context(context)
        # Inside model selection's own `resident()` scope (a fold read in place: its base is resident there
        # already) no second scope is entered: the units find the base in the caller's (as stacking).
        if member_scope_word(py_item(mctx, PythonObject("family_msel_rows_context"))) == MEMBER_SCOPE_NONE:
            scope = _cal_scope_open(mctx)
    try:
        try:
            _meta_member_fit(adm, model, py_fields(model), True, mx, labels.codes, y, PythonObject(None),
                             labels.classes, Active(Python.list(PythonObject(None)), Python.list(base)), context,
                             PythonObject(None), True)
        except fit_error:
            # The FIT's cv refusals (`cal_cv_check`, core `_fit_cal`) were the old door's first refusals, raised
            # before it wrote the pair list (audit R2-MSE, wave 7; failure path only: one prefix compare).
            if _cal_cv_words(String(fit_error)):
                _cal_pairs_restore(cal_fields, cal_key, had_pairs, prior_pairs)
            raise fit_error^
    finally:
        if scope is not None:
            _cal_scope_close(scope, mctx)
    _set(model, "n_features_in_", PythonObject(mx.d))
    _set(model, "_fitted", PythonObject(True))
    return model


def _cal_door(e: PythonObject, decision: Bool, Xa: PythonObject, n: Int, class_cols: Int, keep: PythonObject,
             answer: PythonObject, context: PythonObject) raises -> VoteMember:
    """One pair member's float32 score block from its door (or the Array its
    held state already wrote, `answer`), as `_out2d` admitted it."""
    var out = answer
    if out is None:
        out = meta_member_call(e, "decision_function" if decision else "predict_proba", Python.tuple(Xa), context)
    var blk = _out2d(out, n, context)
    _ = py_call(keep.append, blk.array)
    var got = VoteMember(blk.address, blk.cols, class_cols, 1.0)
    _ = blk^
    return got


def _cal_member_decision(e: PythonObject, context: PythonObject) -> Bool:
    """scikit-learn's `hasattr(e, "decision_function")` for a fitted pair
    member of CalibratedClassifierCV (its predict reads the scores the fit
    calibrated, `_cal_native`'s rule): `prep_estimator_has`, which answers
    a MEMBER-ONLY plan (no method recipes: the Host* classes of lane
    mf-cal3b) from its class, as the fit reads it (lane w3f2-cv; REMOVED: the
    X-free member probe this predict made for a member-only plan, which the
    fit no longer matches). Read once per pair per predict, at UNPACK. Never
    raises (False: the predict_proba scores)."""
    try:
        return prep_estimator_has(e, "decision_function", context)
    except:
        return False


def calibrated_pair_codes(e: PythonObject, k: Int, keep: PythonObject,
                          context: PythonObject) raises -> Tuple[Int, Int]:
    """X-FREE UNPACK of one calibrated pair's member (lane mf-shap3, 2026-11-23; `_calibrated_fused` and Kernel /
    Permutation SHAP): for k > 2 the address of its class codes (int32, `_sub_cols`, its owner kept in `keep`)
    and its class count; (0, 0) for two classes."""
    if k == 2:
        return (0, 0)
    var nk = trees_keys()
    var sub_cols = _sub_cols(e, context)
    _ = py_call(keep.append, sub_cols)
    return (trees_address(sub_cols), len(_attr(e, nk[].k_classes_, Python.list())))


def calibrated_pair_words(e: PythonObject, fitted: PythonObject, k: Int, member_cols: Int, var cols_addr: Int,
                          var ks: Int, keep: PythonObject, mut cal_pairs: List[CalPair], mut cals: List[CalFit],
                          context: PythonObject) raises:
    """X-FREE UNPACK of one calibrated pair's words once its member's score columns (`member_cols`) are known
    (lane mf-shap3, 2026-11-23; `_calibrated_fused` and Kernel / Permutation SHAP): its positive column, its
    class codes and count (`calibrated_pair_codes`), and its calibrators (Platt's a, b; isotonic knots kept in
    `keep`), appended as one `CalPair` and its `CalFit`s."""
    var at = 0
    var used = len(fitted)
    if k == 2 and member_cols != 1:
        at = _index_of_one(e, context)
        meta_binary_column_check(at)
    if k != 2 and ks != k:
        # lane mf-cal3b: a member that lacks a class is placed by THE
        # PLACEMENT RULE (xtrees/trees_calibrated_fit_run.mojo
        # `cal_fold_place`, the fit's own rule: scikit-learn's
        # `_CalibratedClassifier.predict_proba`): its placed columns as int32
        # codes (kept in `keep`), its calibrators the last of them. Only such
        # a member pays this (one small array per call); a member holding
        # every class reads its class codes as before.
        var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cols_addr)
        var held = List[Int32](capacity=ks)
        for c in range(ks):  # driver-loop: over the member's class codes (a few words)
            held.append(codes[c])
        var operation = MEMBER_OP_DECISION if member_cols == 1 else MEMBER_OP_PREDICT_PROBA
        var place = cal_fold_place(k, held, operation, member_cols, True, 0)
        # scikit-learn's predict zips the score columns with the calibrators: a pair fitted with more
        # calibrators than its member's columns place (ensemble=False's full fit with the unlabeled marker,
        # lane mf-meta5b) reads the first of them.
        if len(place.calibrate) > len(fitted):
            raise Error("ValueError: mojolearn: CalibratedClassifierCV: a pair holds " + String(len(fitted))
                        + " calibrators for a member placed at " + String(len(place.calibrate)) + " columns")
        used = len(place.calibrate)
        var placed = admitted_vector(len(place.place), "<i4", context)
        var to = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=trees_address(placed))
        for i in range(len(place.place)):  # driver-loop: over the placed columns (a few words)
            to[i] = place.place[i]
        _ = py_call(keep.append, placed)
        cols_addr = trees_address(placed)
        ks = len(place.place)
    cal_pairs.append(CalPair(at, cols_addr, ks, len(cals), used))
    for j in range(used):  # driver-loop: over the class columns (one calibrator each)
        var par = fitted[j][1]
        if String(fitted[j][0]) == "sigmoid":
            cals.append(CalFit(False, Float64(py=par[0]), Float64(py=par[1]), 0, 0, 0))
        else:
            _ = py_call(keep.append, par[0])
            _ = py_call(keep.append, par[1])
            cals.append(CalFit(True, 0.0, 0.0, trees_address(par[0]), trees_address(par[1]), Int(py=par[2])))


def _calibrated_fused(model: PythonObject, xt: PythonObject, pairs: PythonObject,
                      Xa: PythonObject, n: Int, k: Int, context: PythonObject) raises -> PythonObject:
    """`_calibrated_proba` through `x_trees_calibrated_proba`: the members'
    scores, then the whole epilogue (scores, calibrators, complement or
    normalization, float32 narrowing, the mean) as one device program with
    one readback (lane perf-sweep-trees, 2026-11-05; xtrees/calibrated_apply.mojo).

    Lane bm-meta-3 (2026-11-23): UNPACK here (per pair its member opened on
    its held state when its family serves it, else its door's block; the
    positive column, class codes and calibrator parameters read once), RUN
    `calibrated_proba_run` (no Python; the GIL released when a member is
    native), the fallback rule on a refusal. Same words: no bit moves."""
    var acc = admitted_vector(n * k, "<f8", context)
    var nk = trees_keys()
    var got = _VoteUnpack()
    var cal_pairs = List[CalPair](capacity=len(pairs))
    var cals = List[CalFit]()
    var decisions = List[Bool](capacity=len(pairs))
    try:
        for i in range(len(pairs)):  # driver-loop: over the (member, calibrators) pairs (admission, once each)
            var e = pairs[i][0]
            var fitted = pairs[i][1]
            var decision = _cal_member_decision(e, context)
            decisions.append(decision)
            var codes = calibrated_pair_codes(e, k, got.keep, context)
            var operation = MEMBER_OP_DECISION if decision else MEMBER_OP_PREDICT_PROBA
            var opened = _member_open(e, Xa, operation, True, context)
            var member: VoteMember
            if opened.served and opened.gil_free:
                member = VoteMember(len(got.opened), opened.held.state, operation, opened.cols, opened.dtype,
                                    codes[0], 1.0)
                got.native += 1
                got.opened.append(opened^)
            else:
                var answer = PythonObject(None)
                if opened.served:
                    try:
                        answer = member_held_run(opened, trees_address(Xa), n, _cols(Xa), context)
                    finally:
                        member_held_close(opened)
                member = _cal_door(e, decision, Xa, n, codes[0], got.keep, answer, context)
            got.members.append(member)
            calibrated_pair_words(e, fitted, k, member.cols, codes[0], codes[1], got.keep, cal_pairs, cals, context)
        for i in range(len(got.members)):  # driver-loop: over members
            if got.members[i].native:
                got.members[i].plan = Int(UnsafePointer(to=got.opened[got.members[i].plan].held.plan))
        var glue = _xr(xt)
        var rows = VoteRows(trees_address(Xa), n, _cols(Xa))
        # the address is read here, with the GIL held: inside GILReleased the trees_address call ran Python
        # without the GIL (segfault in verify --self-test, CalibratedClassifierCV.score; nn-integrate, lane
        # bm-meta-3's RUN)
        var acc_at = trees_address(acc)
        while True:  # driver-loop: over refusals (at most one round per native member)
            var refused = VOTE_ALL_ANSWERED
            if got.native > 0:
                with GILReleased(Python()):
                    refused = calibrated_proba_run(glue, rows, got.members, cal_pairs, cals, k, acc_at)
            else:
                refused = calibrated_proba_run(glue, rows, got.members, cal_pairs, cals, k, acc_at)
            if refused == VOTE_ALL_ANSWERED:
                break
            got.members[refused] = _cal_door(pairs[refused][0], decisions[refused], Xa, n,
                                             got.members[refused].class_cols, got.keep, PythonObject(None), context)
            got.native -= 1
    except e:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = acc
        _ = got
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = acc  # keep the Python object alive through the native call above
    _ = Xa  # the rows are read through RUN
    _ = got.keep  # the members' blocks, class codes and knots are read through RUN
    return trees_reshape(acc, Python.tuple(n, k), context)


def _calibrated_fused_fold(model: PythonObject, xt: PythonObject, pairs: PythonObject, mx: _MetaX, scope: Int,
                           k: Int, context: PythonObject) raises -> PythonObject:
    """THE FOLD FROM THE STORE (lane vdf-meta5): `_calibrated_fused` over a
    model-selection fold `mx`, every pair's member reading the fold by
    number out of the resident base (`_fold_open`, `_FoldPin`; RUN
    `calibrated_proba_run`, the same program over the same blocks). None,
    nothing published, when a member is not served that way or a call
    refuses: the caller admits the fold's rows and runs `_calibrated_fused`
    (whose doors raise the members' words)."""
    var n = mx.n
    var acc = admitted_vector(n * k, "<f8", context)
    var got = _VoteUnpack()
    var cal_pairs = List[CalPair](capacity=len(pairs))
    var cals = List[CalFit]()
    var answered = False
    try:
        var opened_all = True
        for i in range(len(pairs)):  # driver-loop: over the (member, calibrators) pairs (admission, once each)
            var e = pairs[i][0]
            var fitted = pairs[i][1]
            var decision = _cal_member_decision(e, context)
            var codes = calibrated_pair_codes(e, k, got.keep, context)
            var operation = MEMBER_OP_DECISION if decision else MEMBER_OP_PREDICT_PROBA
            if not _fold_open(got, e, mx.x, operation, True, 0, codes[0], 1.0, True, context):
                opened_all = False
                break
            calibrated_pair_words(e, fitted, k, got.members[len(got.members) - 1].cols, codes[0], codes[1], got.keep,
                                  cal_pairs, cals, context)
        if opened_all:
            _fold_plans(got)
            var glue = _xr(xt)
            var acc_at = trees_address(acc)  # read with the GIL held
            var pin = _FoldPin(mx.x, len(got.members))
            var rows = pin.rows(trees_address(mx.x), mx.base_rows, mx.d, trees_address(mx.draw), n, scope)
            var refused = VOTE_ALL_ANSWERED
            try:
                try:
                    with GILReleased(Python()):
                        refused = calibrated_proba_run(glue, rows, got.members, cal_pairs, cals, k, acc_at)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = acc
                    _ = got
                    raise released_error^
            finally:
                pin.settle()
            answered = refused == VOTE_ALL_ANSWERED
    except e:
        _vote_close(got)
        raise e^
    _vote_close(got)
    _ = acc  # written through RUN
    _ = mx.x  # the rows are read through RUN
    _ = mx.draw
    _ = got.keep  # the class codes and knots are read through RUN
    if not answered:
        return PythonObject(None)
    return trees_reshape(acc, Python.tuple(n, k), context)


def _scale(xt: PythonObject, acc: PythonObject, divisor: Float64) raises:
    # The mean over the calibrated pairs (moved here from trees_public_boost_door when lane mf-oob3 deleted its
    # other users there; this is its one caller).
    var glue = _xr(xt)
    _ = xt_scale(glue, trees_address(acc), Int(py=acc.size), divisor)
    _ = acc


def _calibrated_proba(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`CalibratedClassifierCV.predict_proba`. THE FOLD FROM THE STORE (lane
    vdf-meta5): a model-selection fold is scored by number out of its
    resident base (`_calibrated_fused_fold`); a fold its members do not
    serve that way is admitted (`_x_array`) as before."""
    var mx = _check_meta_x(model, X, context)  # a fold from the store (lane vdf-meta5)
    var xt = _xt(py_fields(model), context)
    var n = mx.n
    var nk = trees_keys()
    var k = len(_attr(model, nk[].k_classes_, Python.list()))
    var pairs = _attr(model, nk[].k_calibrated_classifiers_, Python.list())
    if k >= 2:
        var scope = _fold_scope(mx, context)
        if scope != MEMBER_SCOPE_NONE:
            var proba = _calibrated_fused_fold(model, xt, pairs, mx, scope, k, context)
            if proba is not None:
                return proba
    var Xa = mx.x if mx.draw is None else _x_array(X, context)
    if k >= 2:
        return _calibrated_fused(model, xt, pairs, Xa, n, k, context)
    var acc = _class_zero(xt, n * k, context)
    for i in range(len(pairs)):  # driver-loop: over the (member, calibrators) pairs
        var p = _calibrated_probs(model, xt, pairs[i][0], pairs[i][1], Xa, context)
        _acc_w(xt, acc, p, n * k, 1.0, context)
    _scale(xt, acc, Float64(len(pairs)))
    return trees_reshape(acc, Python.tuple(n, k), context)


def _calibrated_predict(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    return trees_decode_labels(_attr(model, nk[].k_classes_, PythonObject(None)), _calibrated_codes(model, X, context),
                               context)


def _calibrated_codes(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`CalibratedClassifierCV.predict` before its decode: the row argmax of
    the calibrated probabilities, int32 codes into `classes_`."""
    var p = _calibrated_proba(model, X, context)
    var xt = _xt(py_fields(model), context)
    var nk = trees_keys()
    var classes = _attr(model, nk[].k_classes_, PythonObject(None))
    return _argmax(xt, p, _rows(p), len(classes), context)


# ------------------------------------------------------------------- score


def _regressor_score(model: PythonObject, prediction: PythonObject, y: PythonObject, sample_weight: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    """`RegressorScoreMixin.score`: the float32 R^2 of the prediction."""
    var nk = trees_keys()
    var mode = py_get(py_fields(model), nk[].k_numeric_mode)
    var truth = admit_f32(y, -1, "y", context, finite=False)
    var pred = admit_f32(prediction, -1, "prediction", context, finite=False)
    if len(_attr(pred.array, nk[].k_shape, Python.tuple(0))) == 2 or len(_attr(truth.array, nk[].k_shape, Python.tuple(0))) == 2:
        # 2-D targets: the metrics family's public r2_score (its multioutput
        # program), on the same float32 blocks.
        var metrics = py_item(context, nk[].k_native_meta_metrics)
        var selected = mode if mode is not None else py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
        var binding = metrics[1][selected]
        if py_type(binding) is trees_builtins().str:
            raise Error(String(binding))
        # pyout-metrics-cnn (2026-11-11): the metrics owner's body, called natively (no CPython call of
        # its family door through `prep_entry_call`); metrics[0] is the family context that door received.
        var result = metrics_cls_operation(PythonObject(None), MCLS_OPN_FAMILY_MCLS_R2,
                                           Python.tuple(binding, truth.array, pred.array, sample_weight,
                                                        "uniform_average", True, mode), metrics[0])
        _ = truth^
        _ = pred^
        return result
    var result = trees_r2(truth.array, pred.array, sample_weight, mode, context)
    _ = truth^
    _ = pred^
    return PythonObject(result)


def _meta_class_codes(model: PythonObject, kind: String, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """A single-output meta classifier's prediction before its decode:
    int32 codes into its `classes_` (`predict` decodes exactly these)."""
    if kind == "voting_classifier":
        return _voting_codes(model, X, context)
    if kind == "stacking_classifier":
        return _stacking_codes(model, X, context)
    if kind == "ovr":
        return _ovr_codes(model, X, context)
    if kind == "calibrated":
        return _calibrated_codes(model, X, context)
    raise Error("unknown meta classifier schema " + kind)


def _meta_predict(model: PythonObject, kind: String, X: PythonObject, context: PythonObject) raises -> PythonObject:
    if kind == "voting_classifier":
        return _voting_predict(model, X, context)
    if kind == "voting_regressor":
        return _voting_regress(model, X, context)
    if kind == "stacking_classifier":
        return _stacking_predict(model, X, True, context)
    if kind == "stacking_regressor":
        return _stacking_predict(model, X, False, context)
    if kind == "multioutput_regressor":
        return _multioutput_regressor_predict(model, X, context)
    if kind == "multioutput_classifier":
        return _multioutput_classifier_predict(model, X, context)
    if kind == "ovr":
        return _ovr_predict(model, X, context)
    if kind == "calibrated":
        return _calibrated_predict(model, X, context)
    raise Error("unknown meta-estimator schema " + kind)


def _meta_fit(model: PythonObject, kind: String, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
              context: PythonObject) raises -> PythonObject:
    if kind == "voting_classifier":
        return _voting_fit(model, X, y, sample_weight, True, context)
    if kind == "voting_regressor":
        return _voting_fit(model, X, y, sample_weight, False, context)
    if kind == "stacking_classifier":
        return _stacking_classifier_fit(model, X, y, sample_weight, context)
    if kind == "stacking_regressor":
        return _stacking_regressor_fit(model, X, y, sample_weight, context)
    if kind == "multioutput_regressor":
        return _multioutput_regressor_fit(model, X, y, sample_weight, context)
    if kind == "multioutput_classifier":
        return _multioutput_classifier_fit(model, X, y, sample_weight, context)
    if kind == "ovr":
        return _ovr_fit(model, X, y, context)
    if kind == "calibrated":
        return _calibrated_fit(model, X, y, context)
    raise Error("unknown meta-estimator schema " + kind)


def _meta_transform(model: PythonObject, kind: String, X: PythonObject, context: PythonObject) raises -> PythonObject:
    if kind == "voting_classifier":
        return _voting_transform(model, X, True, context)
    if kind == "voting_regressor":
        return _voting_transform(model, X, False, context)
    if kind == "stacking_classifier" or kind == "stacking_regressor":
        return _stacking_transform(model, X, context)
    raise Error("AttributeError: '" + _owner(model) + "' object has no attribute 'transform'")


def _fit_params_weight(fit_params: PythonObject) raises -> PythonObject:
    """`fit(X, y, **fit_params)`: only `sample_weight` is a fit parameter."""
    var b = trees_builtins()
    var keys = py_call(b.list, fit_params)
    for i in range(len(keys)):  # driver-loop: over fixed call structure, small-loop(keyword arguments): the caller's fit parameters
        if String(keys[i]) != "sample_weight":
            raise Error("TypeError: fit() got an unexpected keyword argument '" + String(keys[i]) + "'")
    return py_get(fit_params, PythonObject("sample_weight"))


def meta_operation(model: PythonObject, operation: String, args: PythonObject,
                   context: PythonObject) raises -> PythonObject:
    """The meta-estimators' methods (`trees_meta_*`) reached directly (a
    composed estimator's plan, cross-validation): admit, then run."""
    prep_estimator_admit(model, "native meta-estimator", context)
    meta_admit_configuration(model, context)
    msel_admit(args, prep_native_context(context))
    return meta_admitted_operation(model, meta_kind(model, context), operation, args, context)


def _member_list(model: PythonObject, kind: String) raises -> PythonObject:
    """The fitted members a prediction of `model` runs on X itself."""
    var nk = trees_keys()
    if kind == "calibrated":
        var pairs = _attr(model, nk[].k_calibrated_classifiers_, Python.list())
        var members = Python.list()
        for i in range(len(pairs)):  # driver-loop: over the (member, calibrators) pairs
            _ = py_call(members.append, pairs[i][0])
        return members
    return _attr(model, nk[].k_estimators_, Python.list())


def _staged_input(model: PythonObject, kind: String, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`(Xa, staged)`: X converted once (`_check_x`, which every prediction
    path runs first; on the converted Array it returns that Array) and staged
    as the one device copy its forest members share (bindings/trees_staged_input.mojo).
    Any refusal here leaves `(X, [])`: the operation then raises it itself,
    in its own order and words.

    THE FOLD FROM THE STORE (lane vdf-meta5): a model-selection fold
    (DeviceRows on a GPU route) is left UNREAD when no forest binary would
    be staged (`trees_stage_wanted`, at the fitted width): the operation
    then reads it out of its host base (`_check_meta_x`) and its native
    members take the fold's rows on the device. Before, this admission
    gathered every fold on the host first, so no meta predict ever saw the
    fold (vdf-meta4's Voting / MultiOutputRegressor predicts from the store
    included). A fold that two or more forest members predict through is
    admitted and staged once, as before."""
    var nk = trees_keys()
    if not (py_get(context, nk[].k_device_cpu_context) is context) and door_is_device_rows(X, context):
        var wanted = Python.list()
        try:
            wanted = trees_stage_wanted(_member_list(model, kind),
                                        Int(py=_attr(model, nk[].k_n_features_in_, PythonObject(0))), context)
        except:
            return Python.tuple(X, Python.list())
        if len(wanted) == 0:
            return Python.tuple(X, Python.list())
        var Xf: PythonObject
        try:
            Xf = _check_x(model, X, context)
        except:
            return Python.tuple(X, Python.list())
        return Python.tuple(Xf, trees_stage_tables(wanted, trees_address(Xf), _rows(Xf), _cols(Xf)))
    var Xa: PythonObject
    try:
        Xa = _check_x(model, X, context)
    except:
        return Python.tuple(X, Python.list())
    # Staging never leaves a binary staged on a refusal: a failed stage is
    # unstaged inside trees_stage_members, and the caller unstages the rest.
    return Python.tuple(Xa, trees_stage_members(_member_list(model, kind), trees_address(Xa), _rows(Xa), _cols(Xa),
                                                context))


def meta_admitted_operation(model: PythonObject, kind: String, operation: String, args: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    """`meta_operation` after its admission. The public door
    (bindings/trees_public_meta_lifecycle.mojo) has already admitted the
    model, its constructor configuration (a native clone of the meta-estimator
    and every member) and the arguments, and read `kind`; it calls this
    directly (lane perf-meta-estimators, 2026-11-05: every public call used
    to pay that admission twice, the second time inside meta_operation).
    A prediction (predict, predict_proba, transform, score) stages X once
    for its forest members (lane perf-sweep-trees, 2026-11-05)."""
    # X is admitted once for the whole operation (lane A1
    # admit-trees-labels): the matrices the meta-estimator admits inside this
    # scope are held for its members' doors and dropped when it ends.
    var mark = admitted_scope_begin()
    var result = PythonObject(None)
    try:
        if (operation == "trees_meta_predict" or operation == "trees_meta_predict_proba"
                or operation == "trees_meta_transform" or operation == "trees_meta_score"):
            var prepared = _staged_input(model, kind, args[0], context)
            var call = Python.list(prepared[0])
            for i in range(1, len(args)):  # driver-loop: over fixed call structure, small-loop(args): the call's remaining positional arguments
                _ = py_call(call.append, args[i])
            try:
                result = _meta_dispatch(model, kind, operation, py_call(trees_builtins().tuple, call), context)
            finally:
                trees_unstage(prepared[1])
        else:
            result = _meta_dispatch(model, kind, operation, args, context)
    finally:
        admitted_scope_end(mark)
    return result


def _meta_dispatch(model: PythonObject, kind: String, operation: String, args: PythonObject,
                   context: PythonObject) raises -> PythonObject:
    if operation == "trees_meta_fit":
        return _meta_fit(model, kind, args[0], args[1], args[2], context)
    if operation == "trees_meta_predict":
        return _meta_predict(model, kind, args[0], context)
    if operation == "trees_meta_predict_proba":
        if kind == "voting_classifier":
            return _voting_predict_proba(model, args[0], context)
        if kind == "stacking_classifier":
            return _stacking_predict_proba(model, args[0], context)
        if kind == "multioutput_classifier":
            return _multioutput_classifier_proba(model, args[0], context)
        if kind == "ovr":
            return _ovr_predict_proba(model, args[0], context)
        if kind == "calibrated":
            return _calibrated_proba(model, args[0], context)
        raise Error("AttributeError: '" + _owner(model) + "' object has no attribute 'predict_proba'")
    if operation == "trees_meta_transform":
        return _meta_transform(model, kind, args[0], context)
    if operation == "trees_meta_fit_transform":
        var fitted = _meta_fit(model, kind, args[0], args[1], _fit_params_weight(args[2]), context)
        _ = fitted
        # The transform half stages X for its forest members like transform.
        var prepared = _staged_input(model, kind, args[0], context)
        var result = PythonObject(None)
        try:
            result = _meta_transform(model, kind, prepared[0], context)
        finally:
            trees_unstage(prepared[1])
        return result
    if operation == "trees_meta_score":
        var X = args[0]
        var y = args[1]
        var sample_weight = args[2]
        if kind == "multioutput_classifier":
            return _multioutput_classifier_score(model, X, y, sample_weight, context)
        if kind.endswith("_regressor"):
            var prediction = _meta_predict(model, kind, X, context)
            return _regressor_score(model, prediction, y, sample_weight, context)
        # Scored in codes (lane ne2-b-members, N082): the predicted codes
        # and `classes_` go to the shared score from codes (y encoded once
        # against `classes_`, bindings/classical_labels_door.mojo
        # `classical_score_from_codes`, lane ne1-h-labels) instead of a decode
        # to labels (a Python list of n objects for str classes) that the
        # accuracy then re-encoded. Same refusals, same match count and
        # weight sums: the same bits.
        var nk = trees_keys()
        var mode = py_get(py_fields(model), nk[].k_numeric_mode)
        var codes = _meta_class_codes(model, kind, X, context)
        return PythonObject(classical_score_from_codes(y, _attr(model, nk[].k_classes_, PythonObject(None)), codes,
                                                       sample_weight, mode, labels_scope(model, context)))
    raise Error("unknown meta-estimator operation " + operation)
