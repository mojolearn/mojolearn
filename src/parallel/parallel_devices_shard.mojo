# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHARD DRIVERS OF THE ESTIMATOR'S `devices` (lane w520-d2, 2026-12-20; docs/plans/NO_DUPLICATES_2026-12-20.md
section 2.1, P1). Moved, body for body, out of the deleted function entries parallel/parallel_fn_entry.mojo
(`mojolearn.parallel.functions.v1`: fit_forest, fit_scaler / transform_scaler, the Gaussian process classifier,
the forecasters' predict / forecast) and parallel/parallel_classical_fn_entry.mojo (transform_rbf_sampler, the
forecasters' series-split fits), recoverable at the lane's base commit. What changed is where their inputs come from:
the estimator's own C call (core/member_devices.mojo `MemberDevicesRequest`: the prepared MemberCall, its keywords, the
sized dst) instead of a function request; the shard widths are the estimator's named values (`trees_per_shard`,
`columns_per_shard`, `rows_per_shard`, `series_per_shard`, with the functions' defaults). parallel/
parallel_devices_entry.mojo chooses these drivers by the estimator's class and method.

  driver                 the split (core/parallel_drive.mojo: units on the host's workers together, a TWIN per device)
  devices_fit_forest     whole global tree-ID ranges of trees_per_shard trees, range r on device r mod D, each a fresh
                         forest fitted from its first global tree ID; the model arrays joined in ID order
  devices_fit_scaler     column blocks of columns_per_shard columns, each a fresh scaler; statistics placed per column
  devices_fit_gpc        the one-vs-rest binary fits in contiguous class ranges, one per device; per-fit blocks joined
  devices_rows_call      a method answered by row blocks (rows_per_shard rows, or one block per device), each device's
                         FITTED TWIN (placed once per fit and reused) writing its rows of the caller's dst: RBFSampler's
                         transform, the scalers' transform / inverse_transform, the classifier's predict / predict_proba
  devices_fit_arima_split / devices_fit_es_split
                         whole series in series_per_shard ranges, range r on device r mod D, each fitted by a fresh
                         copy; every fitted array placed at its series offset and imported into the state
  devices_series_call    the forecasters' predict / forecast by series ranges, each a SERIES TWIN on its device

Bits: every unit is the estimator's own operation on its shard and the merges place bytes, so the answer is the
one-device answer (as before: the same bodies, the same partition and join order).

CARE: once per call: the admissions, a twin per device (fitted twins cached per fit), the merges' byte moves; the
loops are driver loops over devices, shards, fitted blocks, trees and statistics, never over rows, time steps or elements:
a matrix cut or joined by columns is cut and joined on the first device (core/column_parts_device.mojo; lane w1142). No
state of its own (the twin cache is
core/par_twin_cache.mojo's): a CPU and a GPU library may both compile this file.
"""
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_block_view, member_call, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, MEMBER_EXPORT_OWN, MEMBER_HOME_HOST,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, member_dtype_bytes
from core.abi.abi_series import MEMBER_SERIES_MAJOR
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.member_labels import MEMBER_CLASSES_LABELS, MEMBER_LABELS_TEXT, MemberLabels, member_labels_encode
from core.member_state_entry import MemberStatePtr
from core.member_host_make import MemberNamed, member_host_new_named
from core.host_door_api import member_host_fit, member_host_fit_checks, member_host_call
from core.host_door_make_api import member_host_clone
from core.member_host_cast import member_host_cast, member_host_as_given, MEMBER_LAYOUT_COLUMN_MAJOR
from core.member_host_sparse import MemberSparseHeld, member_host_sparse_x
from core.sparse_admit import sparse_given, sparse_refuse_text
from core.member_present import member_present_take_y_matrix
from core.member_convert import member_convert_published
from core.member_schema_state import MemberFitKept
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_ESTIMATOR_CLASSIFIER
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_find, schema_attribute_read, schema_attribute_copy
from core.result_store import ResultArray
from ensemble.forest_member_flags import FM_FLAG_TREE_START  # lane untangle2-meta: the word, not the forest run
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS  # the node counts' block number (the words leaf)
from ensemble.forest_member_flags import FM_BLOCK_MISSING_LEFT, FM_BLOCK_NODE_MOMENTS  # lane w1101: the missing sides (the same leaf)
from ensemble.forest_missing import missing_sides_of
from gaussian_process.gp_class_range_words import GP_FIT_CLASS_RANGE, GP_CLASS_RANGE_SPAN  # lane untangle3
from sequence.forecast_x_words import FX_BLOCK_HW_COMPS, FX_BLOCK_HW_STATS, FX_BLOCK_HW_FLAGS, FX_FIT_SERIES_GIVEN
from sequence.forecast_x_words import FX_BLOCK_HW_RESIDENT, FX_SERIES_THERE
from tsa.exog_rows import forecast_exog_rows
# lane w1142: the operations that cut and join a matrix by columns on the devices, by the state's own route
from core.device_plan import device_plan_release
from core.entry_table import entry_ref_call
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.member_host_cast import member_publish_view
from core.prep_entry_table import xp_transport_call
from core.scaler_native_api import SCALER_FIT_COLUMN_BLOCK, SCALER_OP_COLUMN_BLOCKS
from core.transport_abi import XP_DEV_FREE
from preprocessing.scaler_seen import (
    SCALER_COUNTS_BLOCK, SCALER_SEEN_BLOCK, SCALER_SEEN_FLOAT, SCALER_SEEN_FLOAT_ROW, SCALER_SEEN_INT_ROW,
)
from tsa.tsa_entry_table import tsa_hw_series_words
from holtwinters.tsa_hw_run import tsa_hw_parts_cut_run, tsa_hw_parts_join_run, tsa_hw_resident_release_run
from parallel.parallel_drive import (
    ParIntP, ParF64P, ParU8P, ParStrP, par_named_admit, par_width, par_twin_unfitted, par_twin_free, par_dispatch,
    par_unit_enter, par_unit_exit, par_errors_raise, par_hold_device, par_shards, par_place_stats, par_rebase_offsets,
    par_epoch, par_twin_sweep, par_twin_take, par_twin_put, par_twin_give, par_twin_heap, par_twin_heap_free, par_cut,
    par_halves, par_rows_call, par_twin_cached_all, PAR_TWIN_CACHE_LIMIT, PAR_TWIN_SERIES,
)
from parallel.parallel_shard_common_run import shard_bounds
from parallel.parallel_shard_native_run import (
    room_cells, shard_positive_admit, forest_count_admit, SHARD_INT32_LIMIT,
)

comptime _IntP = ParIntP
comptime _F64P = ParF64P

#: the ARIMA member's fitted blocks by name (tsa/forecast_member.mojo FITTED-STATE BLOCKS: SCALARS [kind, series,
#: observations, n_exog, N], FAMILY the series (series x observations), +1 the regressors, +2 params_ (series x N))
comptime _ARIMA_Y = MEMBER_BLOCK_FAMILY
comptime _ARIMA_EXOG = MEMBER_BLOCK_FAMILY + 1
comptime _ARIMA_PARAMS = MEMBER_BLOCK_FAMILY + 2
#: from this block on (the statistics, the flags, the criteria) a block is two halves of a word per series; told by
#: name: a range of one series of a two-parameter model has a 1 x 2 params_ too
comptime _ARIMA_HALVES = MEMBER_BLOCK_FAMILY + 5
#: the five model arrays and the scalars of a forest's export, in index order (core/forest_member_run.mojo)
comptime _FOREST_MODEL_BLOCKS = 6
#: GaussianProcessClassifier's per-binary-fit blocks by index (gaussian_process/gp_member.mojo CLASSIFIER BLOCKS):
#: bits 2, 3, 4, 5, 8, 9 and 10 (9 the kept modes and 10 the fits' own kernels: 0 rows a range after a fit, lane w708a)
comptime _GPC_PER_FIT_BLOCKS = 1852


# ------------------------------------------------------------ the shared reads


def devices_value_at(entry: MemberStatePtr, key: String) -> Int:
    """The index of the state's named value `key` (-1: not given, the default)."""
    for i in range(len(entry[].record.keys)):  # small-loop(the estimator's named values, once per call)
        if entry[].record.keys[i] == key:
            return i
    return -1


def devices_param(entry: MemberStatePtr, key: String) -> SchemaValue:
    """The state's value of parameter `key` (given, else its schema default; NONE when the state was not made by name
    or has no such parameter). Model-sized scans, once per read; read only by a call with several devices. (Moved here
    from parallel/parallel_devices_entry.mojo `_param` by lane w540-p4, so that the entry and the kept-state drivers of
    parallel/parallel_devices_kept.mojo read one body; the deleted PARALLEL holders' `_param` was the same scan.)"""
    ref record = entry[].record
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] == key:
            return record.values[k].copy()
    if not record.named():
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    try:
        ref e = schema_estimator_ref(record.index)[]
        for j in range(len(e.params)):  # small-loop(the estimator's parameters)
            if e.params[j].name == key:
                return e.params[j].default_value.copy()
    except:
        pass  # an index outside the table: no default
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def devices_int_value(entry: MemberStatePtr, key: String, default: Int) -> Int:
    """An int named value of the state, else `default` (the constructor's; a value given None: the default)."""
    var at = devices_value_at(entry, key)
    if at < 0 or entry[].record.values[at].kind == SCHEMA_VALUE_NONE:
        return default
    return Int(entry[].record.values[at].integer)


def _attr_f64(entry: MemberStatePtr, name: String, default: Float64) raises -> Float64:
    """A scalar attribute of the fitted state (its schema's attribute read), else `default`. Once per call."""
    if not entry[].record.named():
        return default
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    if which < 0:
        return default
    var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    var value = Float64(0)
    schema_attribute_copy(attr, Int(MutPointer(to=value)), 8, MEMBER_F64)
    return value


def _classifier(entry: MemberStatePtr) -> Bool:
    return entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER


def devices_host_operand(view: MemberMatrix, what: String, est: String) raises:
    """`view` (`what`, an operand of `est`'s call, already through the core's admission) as a host matrix the drivers
    may cut by pointer arithmetic, else a refusal. A strided array is one dense copy before it reaches a driver (the C
    front's `_strided_in`), a column-major one is reordered by the caller (`member_host_as_given`), a sparse X is made
    dense by `devices_x_dense`; a device array is refused as every estimator refuses it. One compare chain per
    operand."""
    if sparse_given(view):
        raise Error(sparse_refuse_text(est))
    if view.home != MEMBER_HOME_HOST:
        raise Error("TypeError: " + what + " is a device array: " + est + " over several devices reads and writes host "
            + "arrays; copy it to the host first (PyTorch: .cpu(), CuPy: .get(), JAX: jax.device_get)")
    if view.offset != 0 or (view.rows > 1 and view.stride != view.cols):
        raise Error("RuntimeError: mojolearn core: " + what + " of " + est + " over several devices is not the dense "
            + "matrix the admission makes")


def devices_x_dense(entry: MemberStatePtr, operation: Int, query: Int, mut call: MemberCall,
                    mut held: MemberSparseHeld) raises:
    """A SPARSE X of a call the drivers cut into blocks, through the estimator's own sparse rule
    (core/member_host_sparse.mojo `member_host_sparse_x`, which the one-device call applies): the exact dense float32
    X where the rule makes one (RBFSampler, the neighbors, KernelDensity), held in `held`, which the caller keeps alive
    past the units; an estimator that takes no sparse X refuses it in scikit-learn's words. The answers are then the
    one-device answers. One bit test for a dense X; once per call."""
    if not sparse_given(call.x):
        return
    ref record = entry[].record
    if record.index >= 0:
        member_host_sparse_x(schema_estimator_ref(record.index)[], entry[].plan.family, record.words, operation, query,
                             call, held)
    if sparse_given(call.x):
        raise Error(sparse_refuse_text(record.name))


def devices_x_f32(view: MemberMatrix, est: String, mut held: List[Float32]) raises -> MemberMatrix:
    """X as the shard drivers' gathers read it: dense row-major float32, cast once into `held` when it is not
    (core/member_host_door.mojo `member_host_cast`)."""
    if sparse_given(view):
        raise Error(sparse_refuse_text(est))
    var cast = member_host_cast(view, True, held)
    devices_host_operand(cast, "X", est)
    if (cast.dtype & 255) != MEMBER_F32:
        raise Error("TypeError: " + est + " over several devices reads X as numbers (float32, float64, int32 or int64)")
    return cast


def _y_vector(mut y: MemberMatrix) -> Bool:
    """y as one value per row (the y-matrix bit taken off its dtype word, as the plain fit takes it); False for a
    y of several columns (a multi-output fit, which the shard drivers do not split)."""
    var matrix = member_present_take_y_matrix(y)
    return y.cols <= 1 and not (matrix and y.cols > 1)


# ------------------------------------------------------------ fitted blocks: export, import


struct DevicesBlocks(Movable):
    """One shard's exported fitted blocks, owned (the twin that held them is freed): the block's name (the walk's
    answer), its rows, columns, MEMBER dtype and bytes."""
    var names: List[Int]
    var rows: List[Int]
    var cols: List[Int]
    var dtypes: List[Int]
    var data: List[List[UInt8]]

    def __init__(out self):
        self.names = List[Int]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.dtypes = List[Int]()
        self.data = List[List[UInt8]]()


def _export_all(plan: MemberPlan, state: Int) raises -> DevicesBlocks:
    """Every fitted block of a state (a shard's twin, or the forest a warm fit adds trees to), by index (the save walk),
    copied out. Once per shard."""
    var out = DevicesBlocks()
    var probe = MemberCall(plan.route, state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)
    var count = probe.out_cols
    for i in range(count):  # driver-loop: over the shard's fitted blocks
        var ask = MemberCall(plan.route, state)
        ask.block = i
        ask.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
        var view = ask.dst
        if view.rows > 1 and (view.stride != view.cols or view.offset != 0):
            raise Error("RuntimeError: mojolearn core C API: a shard's fitted block " + String(i)
                + " is not a dense row-major view")
        var bytes = view.rows * view.cols * view.element_bytes()
        var held = List[UInt8](length=max(bytes, 1), fill=UInt8(0))
        if bytes > 0:
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(held.unsafe_ptr())),
                          src=ParU8P(unsafe_from_address=view.data), count=bytes)
        out.names.append(ask.block)
        out.rows.append(view.rows)
        out.cols.append(view.cols)
        out.dtypes.append(view.dtype)
        out.data.append(held^)
    return out^


def _import_block(entry: MemberStatePtr, name: Int, rows: Int, cols: Int, dtype: Int, data: Int, done: Bool,
                  classes: Int) raises:
    """One block imported into the caller's state by its name (mojolearn_member_import's member call)."""
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = name
    call.flags = MEMBER_IMPORT_DONE if done else 0
    call.classes = classes
    call.x = MemberMatrix(data, rows, cols, dtype)
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)


def _with_int(entry: MemberStatePtr, key: String, value: Int, mut keys: List[String], mut values: List[SchemaValue]):
    """The state's named values with `key` set to the int `value` (replaced, or added when the default was used)."""
    keys = entry[].record.keys.copy()
    values = entry[].record.values.copy()
    var at = -1
    for i in range(len(keys)):  # small-loop(the estimator's named values, once per shard)
        if keys[i] == key:
            at = i
    var given = SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))
    if at < 0:
        keys.append(key)
        values.append(given^)
    else:
        values[at] = given^


# ------------------------------------------------------------ the forests' fit: tree-ID ranges


def _warm_held(entry: MemberStatePtr) raises -> Int:
    """The trees a warm fit of the forest keeps (word 1 of its SCALARS), 0 for every other fit. Once per fit."""
    if not entry[].record.fitted or devices_int_value(entry, "warm_start", 0) == 0:
        return 0
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.block = 5  # (the walk's SCALARS: `_forest_publish`)
    ask.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
    if ask.dst.dtype != MEMBER_F64 or ask.dst.cols < 5:
        raise Error("RuntimeError: mojolearn core C API: a forest fit over several devices: the fitted forest holds no "
            + "scalars")
    return Int(_F64P(unsafe_from_address=ask.dst.data)[unsafe_offset=1])


def devices_forest_unchanged(entry: MemberStatePtr) raises -> Bool:
    """A warm fit that grows no tree: n_estimators as it is (scikit-learn's warning) or fewer (its ValueError). The
    estimator's own fit answers both before it reads a row."""
    var held = _warm_held(entry)
    return held > 0 and devices_int_value(entry, "n_estimators", 100) <= held


def _warm_alike(entry: MemberStatePtr, kept: DevicesBlocks, grown: DevicesBlocks) raises:
    """The refusal of new trees that cannot join the kept ones (another feature, output or class count), in the
    one-device warm fit's words, before anything of the state changes."""
    if len(kept.names) < _FOREST_MODEL_BLOCKS or len(grown.names) < _FOREST_MODEL_BLOCKS:
        raise Error("RuntimeError: mojolearn core C API: a forest fit over several devices: a tree range exported no "
            + "model")
    var a = _F64P(unsafe_from_address=Int(kept.data[5].unsafe_ptr()))
    var b = _F64P(unsafe_from_address=Int(grown.data[5].unsafe_ptr()))
    # (words 0 the features, 3 the outputs a leaf, 4 the classes)
    if (a[unsafe_offset=0] != b[unsafe_offset=0] or a[unsafe_offset=3] != b[unsafe_offset=3]
            or a[unsafe_offset=4] != b[unsafe_offset=4]):
        raise Error("ValueError: " + entry[].record.name + " warm_start=True: the fitted forest has "
            + String(Int(a[unsafe_offset=0])) + " features and " + String(Int(a[unsafe_offset=3]))
            + " outputs a leaf but this fit has " + String(Int(b[unsafe_offset=0])) + " and "
            + String(Int(b[unsafe_offset=3])) + "; fit with warm_start=False to grow a new forest")


def devices_fit_forest(entry: MemberStatePtr, mut call: MemberCall, devices: List[Int]) raises -> Bool:
    """The forest's fit over the devices (was parallel_ensemble.fit_forest): trees_per_shard, the tree count, then
    whole global tree-ID ranges, range r on device r mod D, each a fresh forest of the estimator's parameters with the
    range's tree count fitted from its first global tree ID (the forest member's tree-start fit, FM_FLAG_TREE_START:
    a tree is a pure function of its global ID); the model arrays joined in ID order, the node offsets rebased, the
    first range's metadata with the joined counts, imported into the caller's state. The joined forest is the
    one-device forest. False (nothing done) for a y of several columns: the multi-output fit runs on one device."""
    var y = call.y
    if not _y_vector(y):
        return False
    var width = devices_int_value(entry, "trees_per_shard", 1)
    shard_positive_admit(True, width, "trees_per_shard must be a positive integer")
    par_named_admit(entry, "fit")
    # a forest's out-of-bag outputs need the whole forest, so a tree-ID range never fits with oob_score (the old
    # door's words, bindings/trees_public_forest_door.mojo:1222 forest_shard_prepare). Lane w848: the ExtraTrees too,
    # which serve oob_score since lane w520-s4a: each range scored its own trees and the joined forest held no score
    if devices_int_value(entry, "oob_score", 0) != 0:
        raise Error("auxiliary outputs require a complete forest, not a tree-ID shard")
    var count = devices_int_value(entry, "n_estimators", 100)
    forest_count_admit(count)
    # a warm fit of a fitted forest keeps its `held` trees and grows the global tree IDs held .. count - 1, as the
    # one-device warm fit does (ensemble/forest_member_run.mojo THE WARM START); `devices_forest_unchanged` left the
    # counts that grow no tree to the estimator's own fit
    var held = _warm_held(entry)
    var bounds = shard_bounds(count - held, width, "")
    var n_dev = len(devices)
    var n_shards = len(bounds) // 2
    var parts = List[DevicesBlocks](capacity=n_shards)
    for _ in range(n_shards):  # driver-loop: one export slot per tree range
        parts.append(DevicesBlocks())
    var kept = MemberFitKept()
    var errors = List[String](length=n_dev, fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var bounds_at = Int(bounds.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var x = call.x
    var w = call.weights
    var labels = MEMBER_CLASSES_LABELS if _classifier(entry) else 0

    def _unit(dev: Int) {imm parts_at, imm kept_at, imm errors_at, imm bounds_at, imm devices_at, imm entry_at,
                         imm n_dev, imm n_shards, imm x, imm y, imm w, imm labels, imm held}:
        try:
            if dev >= n_shards:
                return
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IntP(unsafe_from_address=bounds_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[unsafe_offset=dev])
            try:
                for r in range(dev, n_shards, n_dev):  # driver-loop: over this device's tree ranges
                    var lo = b[unsafe_offset=2 * r]
                    var hi = b[unsafe_offset=2 * r + 1]
                    var keys = List[String]()
                    var values = List[SchemaValue]()
                    _with_int(src, "n_estimators", hi - lo, keys, values)
                    var twin = member_host_new_named(src[].record.index, keys, values)
                    try:
                        var unit = MemberCall(twin.plan.route, twin.state)
                        unit.x = x
                        unit.y = y
                        unit.classes = labels
                        unit.weights = w
                        unit.flags = FM_FLAG_TREE_START
                        unit.value = Float64(held + lo)
                        var mine = MemberFitKept()
                        member_host_fit(twin.plan, twin.record, unit, List[String](), List[SchemaValue](), mine)
                        (MutPointer[DevicesBlocks, MutUntrackedOrigin](unsafe_from_address=parts_at).unsafe_offset(r))[] = (
                            _export_all(twin.plan, twin.state))
                        if r == 0:
                            swap(MutPointer[MemberFitKept, MutUntrackedOrigin](unsafe_from_address=kept_at)[], mine)
                    finally:
                        par_twin_free(twin)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(dev))[] = String(error)

    par_dispatch(_unit, n_dev)
    _ = len(bounds)
    _ = len(devices)
    par_errors_raise(errors)
    if held > 0:
        # the kept trees first, then the new ones, as scikit-learn's estimators_.extend
        var joined = List[DevicesBlocks](capacity=n_shards + 1)
        joined.append(_export_all(entry[].plan, entry[].state))
        _warm_alike(entry, joined[0], parts[0])
        for p in range(n_shards):  # driver-loop: over the new tree ranges
            var part = DevicesBlocks()
            swap(part, parts[p])
            joined.append(part^)
        swap(joined, parts)
    _forest_publish(entry, parts, count)
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True
    return True


def _forest_publish(entry: MemberStatePtr, mut parts: List[DevicesBlocks], count: Int) raises:
    """The joined model imported into the caller's state: offsets rebased, colid / quesval / left_child and leaves
    joined in range order, the node counts joined the same way (`_join_node_counts`), the first range's SCALARS with
    the joined tree and node counts."""
    if len(parts) == 0 or len(parts[0].names) < _FOREST_MODEL_BLOCKS:
        raise Error("RuntimeError: mojolearn core C API: a forest fit over several devices: a tree range exported no "
            + "model")
    var offsets = List[List[Int32]]()
    var nodes = 0
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        var block = parts[p].cols[0]
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(parts[p].data[0].unsafe_ptr()))
        var table = List[Int32](capacity=max(block, 1))
        for t in range(block):  # driver-loop: over one range's tree boundaries
            table.append(src[unsafe_offset=t])
        offsets.append(table^)
        nodes += parts[p].cols[1]
    var joined = par_rebase_offsets(offsets)
    entry[].record.forget_fit()
    _import_block(entry, parts[0].names[0], 1, len(joined), MEMBER_I32, Int(joined.unsafe_ptr()), False, 0)
    _ = len(joined)
    for k in range(1, 4):  # small-loop(the three flat node arrays: colid, quesval, left_child)
        var item = member_dtype_bytes(parts[0].dtypes[k])
        var flat = List[UInt8](length=max(nodes * item, 1), fill=UInt8(0))
        var at = 0
        for p in range(len(parts)):  # driver-loop: over the tree ranges
            var bytes = parts[p].cols[k] * item
            if bytes > 0:
                unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(flat.unsafe_ptr()) + at),
                              src=ParU8P(unsafe_from_address=Int(parts[p].data[k].unsafe_ptr())), count=bytes)
            at += bytes
        _import_block(entry, parts[0].names[k], 1, nodes, parts[0].dtypes[k], Int(flat.unsafe_ptr()), False, 0)
        _ = len(flat)
    var outputs = parts[0].cols[4]
    var leaf_item = member_dtype_bytes(parts[0].dtypes[4])
    var leaves = List[UInt8](length=max(nodes * outputs * leaf_item, 1), fill=UInt8(0))
    var at = 0
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        var bytes = parts[p].rows[4] * parts[p].cols[4] * leaf_item
        if bytes > 0:
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(leaves.unsafe_ptr()) + at),
                          src=ParU8P(unsafe_from_address=Int(parts[p].data[4].unsafe_ptr())), count=bytes)
        at += bytes
    _import_block(entry, parts[0].names[4], nodes, outputs, parts[0].dtypes[4], Int(leaves.unsafe_ptr()), False, 0)
    _ = len(leaves)
    _join_node_counts(entry, parts, nodes)
    _join_missing_sides(entry, parts, nodes)
    # SCALARS (float64): word 1 the trees, word 2 the nodes, word 4 the classes (the import's class count)
    var words = parts[0].cols[5]
    var scalars = List[Float64](length=max(words, 1), fill=0.0)
    var src5 = _F64P(unsafe_from_address=Int(parts[0].data[5].unsafe_ptr()))
    for k in range(words):  # small-loop(the forest's scalar words)
        scalars[k] = src5[unsafe_offset=k]
    if words > 2:
        scalars[1] = Float64(count)
        scalars[2] = Float64(nodes)
        if words > 6 and Int(scalars[5]) >= 1:
            scalars[6] = Float64(count)  # the metadata's tree count, as the one-device forest's
    var classes = Int(scalars[4]) if words > 4 else 0
    _import_block(entry, parts[0].names[5], 1, words, MEMBER_F64, Int(scalars.unsafe_ptr()), True, classes)
    _ = len(scalars)


def _counts_index(part: DevicesBlocks) -> Int:
    """The walk position of a range's node counts block (FM_BLOCK_NODE_COUNTS), or -1 when the range holds none."""
    for i in range(len(part.names)):  # small-loop(one range's fitted blocks: under a dozen)
        if part.names[i] == FM_BLOCK_NODE_COUNTS:
            return i
    return -1


def _join_node_counts(entry: MemberStatePtr, parts: List[DevicesBlocks], nodes: Int) raises:
    """THE NODE COUNTS (2026-12-15): each node's training row count, joined in range order like colid and imported
    before the completing scalars, so the joined state holds exactly what the forest's fit keeps."""
    var first = _counts_index(parts[0])
    for p in range(1, len(parts)):  # driver-loop: over the tree ranges
        if (_counts_index(parts[p]) < 0) != (first < 0):
            var which = String(" holds no node counts while range 0 does")
            if first < 0:
                which = String(" holds node counts while range 0 does not")
            raise Error("RuntimeError: mojolearn core C API: a forest fit over several devices: tree range "
                + String(p) + which)
    if first < 0:
        return
    var flat = List[Int32](length=max(nodes, 1), fill=Int32(0))
    var at = 0
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        var k = _counts_index(parts[p])
        var count = parts[p].rows[k] * parts[p].cols[k]
        if count != parts[p].cols[1] or at + count > nodes:
            raise Error("RuntimeError: mojolearn core C API: a forest fit over several devices: tree range "
                + String(p) + " holds " + String(count) + " node counts for " + String(parts[p].cols[1]) + " nodes")
        if count > 0:
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(flat.unsafe_ptr()) + 4 * at),
                          src=ParU8P(unsafe_from_address=Int(parts[p].data[k].unsafe_ptr())), count=4 * count)
        at += count
    _import_block(entry, FM_BLOCK_NODE_COUNTS, 1, nodes, MEMBER_I32, Int(flat.unsafe_ptr()), False, 0)
    _ = len(flat)


def _block_index(part: DevicesBlocks, block: Int) -> Int:
    """The walk position of the range's block `block`, or -1 when the range holds none."""
    for i in range(len(part.names)):  # small-loop(one range's fitted blocks: under a dozen)
        if part.names[i] == block:
            return i
    return -1


def _block_words[D: DType](part: DevicesBlocks, at: Int) -> List[Scalar[D]]:
    """The words of the range's block at walk position `at` (-1: none), one copy: the range keeps its own."""
    if at < 0:
        return List[Scalar[D]]()
    var count = part.rows[at] * part.cols[at]
    var words = List[Scalar[D]](length=count, fill=Scalar[D](0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(),
                      src=MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=Int(part.data[at].unsafe_ptr())),
                      count=count)
    return words^


def _join_missing_sides(entry: MemberStatePtr, mut parts: List[DevicesBlocks], nodes: Int) raises:
    """THE MISSING SIDES (ensemble/forest_member_flags.mojo FM_BLOCK_MISSING_LEFT, one byte a node, of a fit whose X held
    a NaN), joined in range order like the node counts and imported before the completing scalars: the joined forest
    sends a NaN as the one-device fit does. The ranges read the same X, so all hold them or none does; a warm fit's kept
    trees (the first part) and its new ones may differ, and the part without them goes by its nodes' rows, as the
    one-device warm fit's (ensemble/forest_missing.mojo `missing_sides_of`). Nothing for a fit without a NaN but the look
    at the parts' block names."""
    var any = False
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        any = any or _block_index(parts[p], FM_BLOCK_MISSING_LEFT) >= 0
    if not any:
        return
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        if _block_index(parts[p], FM_BLOCK_MISSING_LEFT) >= 0:
            continue
        var sides = missing_sides_of(
            List[UInt8](), _block_words[DType.int32](parts[p], 0), _block_words[DType.int32](parts[p], 3),
            _block_words[DType.float64](parts[p], _block_index(parts[p], FM_BLOCK_NODE_MOMENTS)),
            _block_words[DType.int32](parts[p], _block_index(parts[p], FM_BLOCK_NODE_COUNTS)))
        parts[p].names.append(FM_BLOCK_MISSING_LEFT)
        parts[p].rows.append(1)
        parts[p].cols.append(len(sides))
        parts[p].dtypes.append(MEMBER_U8)
        parts[p].data.append(sides^)
    var flat = List[UInt8](length=max(nodes, 1), fill=UInt8(0))
    var at = 0
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        for k in range(len(parts[p].names)):  # small-loop(one range's fitted blocks: under a dozen)
            if parts[p].names[k] != FM_BLOCK_MISSING_LEFT:
                continue
            var count = parts[p].rows[k] * parts[p].cols[k]
            if count != parts[p].cols[1] or at + count > nodes:
                raise Error("RuntimeError: mojolearn core C API: a forest fit over several devices: tree range "
                    + String(p) + " holds " + String(count) + " missing sides for " + String(parts[p].cols[1])
                    + " nodes")
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(flat.unsafe_ptr()) + at),
                          src=ParU8P(unsafe_from_address=Int(parts[p].data[k].unsafe_ptr())), count=count)
            at += count
    if at != nodes:
        raise Error("RuntimeError: mojolearn core C API: a forest fit over several devices: the tree ranges hold "
            + String(at) + " missing sides for " + String(nodes) + " nodes")
    _import_block(entry, FM_BLOCK_MISSING_LEFT, 1, nodes, MEMBER_U8, Int(flat.unsafe_ptr()), False, 0)
    _ = len(flat)


# ------------------------------------------------------------ the scalers' fit: column blocks


def devices_fit_scaler(entry: MemberStatePtr, mut call: MemberCall, devices: List[Int]) raises:
    """StandardScaler / MinMaxScaler fit over the devices (was parallel_preprocessing.fit_scaler): X's rules, then
    column blocks of columns_per_shard columns, block r on device r mod D fitted by a fresh scaler of the estimator's
    parameters (its columns gathered, and StandardScaler's sample_weight, the same weight per row for every block),
    every per-column statistic placed at its block's column offset, the scalars of the first block with
    n_features_in_ = d and n_samples_seen_ over all of them (`_scaler_seen`), imported into the caller's state. Every
    kernel and program of a block's fit runs on the block's device (x_prep/program_place.mojo). Each statistic is per
    column (a weighted one too: the weights are per row), so the joined state is the one-device fit. (Lane w520-d2a, item 4: the deleted function
    refused sample_weight, which StandardScaler's own fit takes; MinMaxScaler's fit takes none and its member refuses
    a weight in its own words.)"""
    var held = List[Float32]()
    var x = devices_x_f32(call.x, entry[].record.name, held)
    var n = x.rows
    var d = x.cols
    if n < 1 or d < 1:
        raise Error("ValueError: Scaler requires a nonempty two-dimensional input")
    if n * d > SHARD_INT32_LIMIT:
        raise Error("ValueError: Scaler exceeds the native Int32 indexing bound")
    var bounds = shard_bounds(d, par_width(devices_int_value(entry, "columns_per_shard", 16), "columns_per_shard"), "")
    par_named_admit(entry, "fit")
    var n_dev = len(devices)
    var n_shards = len(bounds) // 2
    var parts = List[DevicesBlocks](capacity=n_shards)
    for _ in range(n_shards):  # driver-loop: one export slot per column block
        parts.append(DevicesBlocks())
    var kept = MemberFitKept()
    var errors = List[String](length=n_dev, fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var bounds_at = Int(bounds.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var w = call.weights  # StandardScaler's sample_weight (rows 0: none), the caller's words for the whole call
    # THE COLUMN BLOCKS (preprocessing/column_blocks_device.mojo): X up, the blocks' columns on their own devices before the
    # units run, each in a slot of the member store there that its unit frees (-1 before and after)
    var slots = List[Int](length=n_shards, fill=-1)
    var slots_at = Int(slots.unsafe_ptr())

    def _unit(dev: Int) {imm parts_at, imm kept_at, imm errors_at, imm bounds_at, imm devices_at, imm entry_at,
                         imm n_dev, imm n_shards, imm slots_at, imm n, imm w}:
        try:
            if dev >= n_shards:
                return
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IntP(unsafe_from_address=bounds_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[unsafe_offset=dev])
            try:
                for r in range(dev, n_shards, n_dev):  # driver-loop: over this device's column blocks
                    var lo = b[unsafe_offset=2 * r]
                    var hi = b[unsafe_offset=2 * r + 1]
                    var block = _IntP(unsafe_from_address=slots_at)
                    if block[unsafe_offset=r] < 0:
                        continue  # a block of another round
                    var twin = par_twin_unfitted(src)
                    try:
                        var unit = MemberCall(twin.plan.route, twin.state)
                        unit.x = MemberMatrix(block[unsafe_offset=r], n, hi - lo, MEMBER_F32)
                        unit.x.home = MEMBER_HOME_HANDOFF
                        unit.weights = w  # the same rows: each column block's weighted statistics
                        unit.flags = SCALER_FIT_COLUMN_BLOCK
                        var mine = MemberFitKept()
                        member_host_fit(twin.plan, twin.record, unit, List[String](), List[SchemaValue](), mine)
                        (MutPointer[DevicesBlocks, MutUntrackedOrigin](unsafe_from_address=parts_at).unsafe_offset(r))[] = (
                            _export_all(twin.plan, twin.state))
                        if r == 0:
                            swap(MutPointer[MemberFitKept, MutUntrackedOrigin](unsafe_from_address=kept_at)[], mine)
                    finally:
                        par_twin_free(twin)
                        _scaler_block_free(src, block.unsafe_offset(r))
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(dev))[] = String(error)

    var done = 0
    while done < n_shards:  # driver-loop: over the rounds (one, unless the devices have no memory for their share of X)
        done = _scaler_blocks(entry, x, bounds, devices, slots, done)
        par_dispatch(_unit, n_dev)
        for r in range(done):  # driver-loop: over the blocks no unit reached (a unit refused before them)
            if slots[r] >= 0:
                var freeing = par_hold_device(devices[r % n_dev])
                _scaler_block_free(entry, _IntP(unsafe_from_address=slots_at).unsafe_offset(r))
                device_plan_release(freeing)
        par_errors_raise(errors)
    _ = len(held)  # X's cast, read by the cuts above
    _ = len(bounds)
    _ = len(slots)
    _ = len(devices)
    _scaler_publish(entry, parts, bounds, d)
    if kept.shape_set and len(kept.shape) > 0:
        kept.shape[0] = d
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True


def _scaler_blocks(entry: MemberStatePtr, x: MemberMatrix, bounds: List[Int], devices: List[Int], mut slots: List[Int],
                   done: Int) raises -> Int:
    """The column blocks of a scaler's fit from block `done` on, cut on the first device (core/scaler_native_api.mojo
    SCALER_OP_COLUMN_BLOCKS), block r on device r mod D; their slots, for as many of them as the devices take now: the block
    after the last of those. X's words are read by the one call. Once a round."""
    var blocks = len(slots) - done
    var first = List[Int](capacity=blocks)
    var width = List[Int](capacity=blocks)
    var on = List[Int](capacity=blocks)
    for r in range(done, len(slots)):  # driver-loop: over the column blocks (their ranges)
        first.append(bounds[2 * r])
        width.append(bounds[2 * r + 1] - bounds[2 * r])
        on.append(devices[r % len(devices)])
    var a: List[Int] = [x.data, Int(first.unsafe_ptr()), Int(width.unsafe_ptr()), Int(on.unsafe_ptr()),
                        Int(slots.unsafe_ptr()) + 8 * done]
    var p: List[Int] = [x.rows, x.cols, blocks, room_cells()]
    var cutting = par_hold_device(devices[0])
    try:
        _ = entry_ref_call(entry[].plan.route.entry, SCALER_OP_COLUMN_BLOCKS, a, p, List[Float64]())
    finally:
        device_plan_release(cutting)
    _ = len(first)  # read through their addresses by the call
    _ = len(width)
    _ = len(on)
    var upto = done
    while upto < len(slots) and slots[upto] >= 0:  # driver-loop: over the column blocks placed
        upto += 1
    if upto == done:
        raise Error("RuntimeError: mojolearn core: a scaler's fit over several devices placed no column block")
    return upto


def _scaler_block_free(entry: MemberStatePtr, slot: _IntP):
    """Free a column block's slot on the calling thread's device, which holds it (best effort, as every release)."""
    try:
        var ids: List[Int] = [slot[]]
        slot[] = -1
        _ = xp_transport_call(entry[].plan.route.fifth, XP_DEV_FREE, List[Int](), ids)
    except:
        pass


struct _ScalerSeen(Movable):
    """StandardScaler's n_samples_seen_ over the column blocks (`_scaler_seen`): `kind` one of preprocessing/scaler_seen.mojo's
    rows, its row, and the exact counts of the int64 one; `kind` -1: every block's one number is the same, and the first
    block's stands (MinMaxScaler's always)."""
    var kind: Int
    var row: List[Float32]
    var counts: List[Int64]

    def __init__(out self):
        self.kind = -1
        self.row = List[Float32]()
        self.counts = List[Int64]()


def _scaler_seen(parts: List[DevicesBlocks], bounds: List[Int], d: Int) raises -> _ScalerSeen:
    """The one-device fit keeps one number where every column has seen as many samples (or as much weight), else a row of them.
    A block knows its own columns alone, so blocks of one number each, but not the same one, make a row, and so does a block
    with a row (a NaN in some of its columns). Before (lane w1142's audit) the first block's stood for all of them, and a
    first block with a row had the others' absent rows copied beside it."""
    var seen = _ScalerSeen()
    var scalars_at = -1
    var row_at = -1
    for i in range(len(parts[0].names)):  # small-loop(a scaler's few blocks)
        if parts[0].names[i] == MEMBER_BLOCK_SCALARS:
            scalars_at = i
        elif parts[0].names[i] == MEMBER_BLOCK_FAMILY + SCALER_SEEN_BLOCK:
            row_at = i
    if scalars_at < 0 or row_at < 0:
        return seen^
    var head = _F64P(unsafe_from_address=Int(parts[0].data[scalars_at].unsafe_ptr()))
    var rowed = False
    var weighted = False
    for p in range(len(parts)):  # driver-loop: over the column blocks
        var words = _F64P(unsafe_from_address=Int(parts[p].data[scalars_at].unsafe_ptr()))
        var kind = Int(words[unsafe_offset=1])
        weighted = weighted or kind == SCALER_SEEN_FLOAT or kind == SCALER_SEEN_FLOAT_ROW
        rowed = rowed or kind >= SCALER_SEEN_INT_ROW or words[unsafe_offset=2] != head[unsafe_offset=2]
    if not rowed:
        return seen^
    seen.kind = SCALER_SEEN_FLOAT_ROW if weighted else SCALER_SEEN_INT_ROW
    seen.row = List[Float32](length=d, fill=Float32(0.0))
    for p in range(len(parts)):  # driver-loop: over the column blocks
        var lo = bounds[2 * p]
        var hi = bounds[2 * p + 1]
        var words = _F64P(unsafe_from_address=Int(parts[p].data[scalars_at].unsafe_ptr()))
        if Int(words[unsafe_offset=1]) >= SCALER_SEEN_INT_ROW:
            if parts[p].cols[row_at] != hi - lo:
                raise Error("RuntimeError: mojolearn core C API: a scaler's fit over several devices: the column block "
                    + String(p) + " counts " + String(parts[p].cols[row_at]) + " columns of " + String(hi - lo))
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(seen.row.unsafe_ptr()) + 4 * lo),
                          src=ParU8P(unsafe_from_address=Int(parts[p].data[row_at].unsafe_ptr())), count=4 * (hi - lo))
        else:
            for c in range(lo, hi):  # driver-loop: over the block's columns (its one number)
                seen.row[c] = Float32(words[unsafe_offset=2])
    if not weighted:
        seen.counts = List[Int64](length=d, fill=Int64(0))
        for c in range(d):  # driver-loop: over the columns (the fit's own narrowing of its Float32 counts)
            seen.counts[c] = Int64(Int(seen.row[c]))
    return seen^


def _scaler_publish(entry: MemberStatePtr, parts: List[DevicesBlocks], bounds: List[Int], d: Int) raises:
    """Every block of the first column block's walk joined: a per-column block placed at each block's offset (d
    columns); SCALARS the first block's with n_features_in_ = d; n_samples_seen_ as `_scaler_seen` states it. Imported in
    walk order, the last with MEMBER_IMPORT_DONE."""
    var count = len(parts[0].names)
    var seen = _scaler_seen(parts, bounds, d)
    entry[].record.forget_fit()
    for i in range(count):  # driver-loop: over the scaler's fitted blocks
        var name = parts[0].names[i]
        var rows = parts[0].rows[i]
        var cols0 = parts[0].cols[i]
        var dtype = parts[0].dtypes[i]
        var item = member_dtype_bytes(dtype)
        var width0 = bounds[1] - bounds[0]
        var last = i == count - 1
        if name == MEMBER_BLOCK_SCALARS:
            var words = List[Float64](length=max(cols0 * max(rows, 1), 1), fill=0.0)
            var src = _F64P(unsafe_from_address=Int(parts[0].data[i].unsafe_ptr()))
            for k in range(cols0 * max(rows, 1)):  # small-loop(the scaler's scalar words)
                words[k] = src[unsafe_offset=k]
            words[0] = Float64(d)
            if seen.kind >= 0:
                words[1] = Float64(seen.kind)
                words[2] = 0.0  # (a row has no one number)
            _import_block(entry, name, rows, cols0, dtype, Int(words.unsafe_ptr()), last, 0)
            _ = len(words)
        elif seen.kind >= 0 and name == MEMBER_BLOCK_FAMILY + SCALER_SEEN_BLOCK:
            _import_block(entry, name, 1, d, MEMBER_F32, Int(seen.row.unsafe_ptr()), last, 0)
        elif seen.kind >= 0 and name == MEMBER_BLOCK_FAMILY + SCALER_COUNTS_BLOCK:
            # (weighted: no counts, and the first block's empty view)
            var counted = len(seen.counts)
            _import_block(entry, name, 1, counted, MEMBER_I64,
                          Int(seen.counts.unsafe_ptr()) if counted > 0 else Int(parts[0].data[i].unsafe_ptr()), last, 0)
        elif cols0 == width0 and cols0 > 0:
            var joined = List[UInt8](length=max(rows * d * item, 1), fill=UInt8(0))
            for p in range(len(parts)):  # driver-loop: over the column blocks
                var lo = bounds[2 * p]
                var w = bounds[2 * p + 1] - lo
                par_place_stats(Int(joined.unsafe_ptr()), rows, d, lo, Int(parts[p].data[i].unsafe_ptr()), w, item)
            _import_block(entry, name, rows, d, dtype, Int(joined.unsafe_ptr()), last, 0)
            _ = len(joined)
        else:
            _import_block(entry, name, rows, cols0, dtype, Int(parts[0].data[i].unsafe_ptr()), last, 0)
    _ = seen^  # its rows are read through their addresses by the imports


# ------------------------------------------------------------ the Gaussian process classifier's fit: class ranges


def devices_fit_gpc(entry: MemberStatePtr, mut call: MemberCall, devices: List[Int]) raises -> Bool:
    """GaussianProcessClassifier fit over the devices (was parallel_gaussian_process.fit_gaussian_process_classifier):
    the labels ENCODED ONCE here (core/member_labels.mojo `member_labels_encode`, the same classes and codes the
    member's fit makes); the one-vs-rest binary fits (one for two classes, else one per class: m) cut into contiguous
    class ranges, one per device, each fitted ON ITS DEVICE by a fresh copy through the GP member's ONE-CLASS FIT FORM
    (GP_FIT_CLASS_RANGE); their per-fit blocks joined in class order and imported into the caller's state. Each binary
    fit is a function of its class column alone, so the state is the one-device fit. False for a y of several columns."""
    var y = call.y
    if not _y_vector(y):
        return False
    par_named_admit(entry, "fit")
    var held = List[Float32]()
    var x = devices_x_f32(call.x, String("GaussianProcessClassifier"), held)
    var n = x.rows
    var d = x.cols
    if y.rows != n:  # the one-device fit's words (gaussian_process/gp_member.mojo): y is read for n rows below
        raise Error("GaussianProcessClassifier: y has " + String(y.rows) + " entries, X has " + String(n) + " rows")
    var codes = List[Int32]()
    var labels = member_labels_encode(MemberMatrix(y.data, n, 1, y.dtype), String("GaussianProcessClassifier"), codes)
    var k = labels.count()
    if k < 2:
        raise Error("ValueError: GaussianProcessClassifier requires 2 or more distinct classes; got " + String(k)
            + " class")
    var m = 1 if k == 2 else k
    if k > 2 and devices_param(entry, "multi_class").text == "one_vs_one":
        m = k * (k - 1) // 2  # lane w849: ranges of the class pairs, their blocks joined the same way
    var n_dev = len(devices)
    var used = min(n_dev, m)
    var parts = List[DevicesBlocks](capacity=used)
    for _ in range(used):  # driver-loop: one export slot per class range
        parts.append(DevicesBlocks())
    var kept = MemberFitKept()
    var errors = List[String](length=used, fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var codes_at = Int(codes.unsafe_ptr())
    var x_at = x.data

    def _unit(u: Int) {imm parts_at, imm kept_at, imm errors_at, imm devices_at, imm entry_at, imm codes_at, imm x_at,
                       imm n, imm d, imm k, imm m, imm used}:
        try:
            var c0 = par_cut(u, m, used)
            var c1 = par_cut(u + 1, m, used)
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[unsafe_offset=u])
            try:
                var twin = par_twin_unfitted(src)
                try:
                    var unit = MemberCall(twin.plan.route, twin.state)
                    unit.x = MemberMatrix(x_at, n, d, MEMBER_F32)
                    unit.y = MemberMatrix(codes_at, n, 1, MEMBER_I32)
                    unit.classes = k
                    unit.flags = GP_FIT_CLASS_RANGE
                    unit.value = Float64(c0 * GP_CLASS_RANGE_SPAN + c1)
                    var mine = MemberFitKept()
                    member_host_fit(twin.plan, twin.record, unit, List[String](), List[SchemaValue](), mine)
                    (MutPointer[DevicesBlocks, MutUntrackedOrigin](unsafe_from_address=parts_at).unsafe_offset(u))[] = (
                        _export_all(twin.plan, twin.state))
                    if u == 0:
                        swap(MutPointer[MemberFitKept, MutUntrackedOrigin](unsafe_from_address=kept_at)[], mine)
                finally:
                    par_twin_free(twin)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(u))[] = String(error)

    par_dispatch(_unit, used)
    _ = len(devices)
    _ = len(codes)
    _ = len(held)  # X's cast, read by the units
    par_errors_raise(errors)
    _gpc_publish(entry, parts, m)
    # the classes encoded here are the fit's (the twins fitted on their codes)
    kept.labels_set = True
    kept.labels = List[MemberLabels]()
    kept.labels.append(labels^)
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True
    return True


def _gpc_publish(entry: MemberStatePtr, parts: List[DevicesBlocks], m: Int) raises:
    """The class ranges' blocks joined into the caller's state: every per-fit block end to end in range order, the
    scalars of the first range with word 4 = m, X_train_ and the kernel of the first; imported in the walk's order, the
    last with MEMBER_IMPORT_DONE and the class count."""
    var count = len(parts[0].names)
    entry[].record.forget_fit()
    var classes = 0
    for i in range(count):  # driver-loop: over the classifier's fitted blocks
        var last = i == count - 1
        var name = parts[0].names[i]
        var dtype = parts[0].dtypes[i]
        if i == 0:
            var words = List[Float64](length=max(parts[0].cols[0] * max(parts[0].rows[0], 1), 1), fill=0.0)
            var src = _F64P(unsafe_from_address=Int(parts[0].data[0].unsafe_ptr()))
            for w in range(len(words)):  # small-loop(the sixteen scalar words)
                words[w] = src[unsafe_offset=w]
            if len(words) > 4:
                words[4] = Float64(m)
            classes = Int(words[3]) if len(words) > 3 else 0
            _import_block(entry, name, parts[0].rows[0], parts[0].cols[0], MEMBER_F64, Int(words.unsafe_ptr()), last,
                          classes)
            _ = len(words)
        elif ((_GPC_PER_FIT_BLOCKS >> i) & 1) != 0:
            var item = member_dtype_bytes(dtype)
            var rows = 0
            for p in range(len(parts)):  # driver-loop: over the class ranges
                rows += parts[p].rows[i]
            var cols = parts[0].cols[i]
            var joined = List[UInt8](length=max(rows * cols * item, 1), fill=UInt8(0))
            var at = 0
            for p in range(len(parts)):  # driver-loop: over the class ranges, in class order
                var bytes = parts[p].rows[i] * parts[p].cols[i] * item
                if bytes > 0:
                    unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(joined.unsafe_ptr()) + at),
                                  src=ParU8P(unsafe_from_address=Int(parts[p].data[i].unsafe_ptr())), count=bytes)
                at += bytes
            _import_block(entry, name, rows, cols, dtype, Int(joined.unsafe_ptr()), last, classes)
            _ = len(joined)
        else:
            _import_block(entry, name, parts[0].rows[i], parts[0].cols[i], dtype,
                          Int(parts[0].data[i].unsafe_ptr()), last, classes)


# ------------------------------------------------------------ THE ROW-BLOCK METHODS (every row independent)


def devices_rows_call(entry: MemberStatePtr, handle: Int, operation: Int, mut call: MemberCall, keys: List[String],
                      values: List[SchemaValue], second: MemberMatrix, devices: List[Int], width: Int) raises -> Bool:
    """A method answered by row blocks over the devices (was transform_rbf_sampler, transform_scaler and
    predict_gaussian_process_classifier): the blocks of `width` rows (0: one block per device) dealt to the devices,
    each device's FITTED TWIN (core/parallel_drive.mojo `par_rows_call`: placed once per fit and reused) answering its
    blocks with the call's keywords into rows [lo, hi) of the caller's sized dst (a column-major dst of several
    columns: a row-major buffer of its dtype, written into it once after). Every row's answer is the estimator's own:
    the one-device answer. A sparse X goes through the estimator's sparse rule first (`devices_x_dense`). False (nothing
    done) for an unfitted state, one not made by name, an X of no rows and a call without an output buffer: the
    estimator's own call refuses each in its words."""
    if not entry[].record.fitted or not entry[].record.named() or not call.x.given() or not call.dst.given():
        return False
    var asked = call.x  # the caller's own view: put back below, as the dense copy ends with this frame
    var sparse = MemberSparseHeld()
    devices_x_dense(entry, operation, call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1, call, sparse)
    var xg = List[UInt8]()
    var x = member_host_as_given(call.x, xg)  # a column-major X reordered once, in its own dtype
    var dst = call.dst
    devices_host_operand(x, "X", entry[].record.name)
    devices_host_operand(dst, "the output", entry[].record.name)
    var column_major = (dst.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and dst.rows > 1 and dst.cols > 1
    var dtype = dst.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var held = List[UInt8]()
    var out = MemberMatrix(dst.data, dst.rows, dst.cols, dtype)
    if column_major:
        held = List[UInt8](length=max(dst.rows * dst.cols * member_dtype_bytes(dtype), 1), fill=UInt8(0))
        out = MemberMatrix(Int(held.unsafe_ptr()), dst.rows, dst.cols, dtype)
    var shards = List[Int]()
    var none = List[List[ResultArray]]()
    if x.rows > 0:
        par_rows_call(entry, handle, devices, operation, call.flags, call.block, keys, values, x.data, x.rows, x.cols,
                      x.dtype, out, second, width, False, shards, none)
    if column_major:
        member_convert_published(Int(held.unsafe_ptr()), dtype, dst.cols, dst.data, dtype, dst.rows, dst.cols, True)
    _ = len(xg)  # X's reorder, read by the units
    _ = len(held)
    call.x = asked
    _ = len(sparse.dense)  # a sparse X's dense copy, read by the units
    return True


# ------------------------------------------------------------ the forecasters' fits: THE SERIES SPLIT


def _join_rows(parts: List[DevicesBlocks], i: Int, widths: List[Int]) raises -> List[UInt8]:
    """Block i of every series range joined: a block of one row per series end to end in range order; a 1 x 2w block
    of two halves per series (ARIMA's [llf, fx], [n_iter, retcode], [aic, bic]) as the first halves end to end, then
    the second halves. One copy of each range's block."""
    var item = member_dtype_bytes(parts[0].dtypes[i])
    var total = 0
    for p in range(len(parts)):  # driver-loop: over the series ranges
        total += parts[p].rows[i] * parts[p].cols[i] * item
    var joined = List[UInt8](length=max(total, 1), fill=UInt8(0))
    var base = Int(joined.unsafe_ptr())
    if parts[0].names[i] < _ARIMA_HALVES:
        var at = 0
        for p in range(len(parts)):  # driver-loop: over the series ranges, in series order
            var bytes = parts[p].rows[i] * parts[p].cols[i] * item
            if bytes > 0:
                unsafe_memcpy(dest=ParU8P(unsafe_from_address=base + at),
                              src=ParU8P(unsafe_from_address=Int(parts[p].data[i].unsafe_ptr())), count=bytes)
            at += bytes
        return joined^
    var series = 0
    for p in range(len(parts)):  # driver-loop: over the series ranges
        series += widths[p]
    var at = 0
    for p in range(len(parts)):  # driver-loop: over the series ranges (their first halves, then their second)
        var w = widths[p]
        par_halves(base, series, at, Int(parts[p].data[i].unsafe_ptr()), w, item)
        at += w
    return joined^


def devices_fit_arima_split(entry: MemberStatePtr, mut call: MemberCall, devices: List[Int], keys: List[String],
                            values: List[SchemaValue]) raises -> Bool:
    """THE SERIES SPLIT of ARIMA's fit (was parallel_classical.fit_arima over several devices): whole series in
    series_per_shard ranges, range r on device r mod D, each fitted ON ITS DEVICE by a fresh copy of the estimator
    (the old worker's plain fit of its shard), the devices together; every fitted array joined at its series offset,
    imported into the caller's state with MEMBER_SERIES_MAJOR and then owned. Every series is fitted alone: the
    batch fit's bits. The regressors are split as the series are: a range takes its series' rows of the (series x
    observations) x n_exog block. False (nothing done) for one series: one unit, fitted under the plan as one call;
    and for regressors of another shape, which the estimator's own fit refuses in its words. A column-major y or
    regressors are reordered once (`member_host_as_given`), as the one-device fit reorders them. `keys` / `values`: the fit's keywords
    (truncate, start_params), every range's own; a row of start_params for each series is refused by a range, which has
    fewer series than rows: give one row for all of them, or pass devices=None."""
    var y = call.y
    _ = member_present_take_y_matrix(y)
    if y.rows < 2:
        return False
    var yg = List[UInt8]()
    var xg = List[UInt8]()
    y = member_host_as_given(y, yg)
    var x = member_host_as_given(call.x, xg)
    devices_host_operand(y, "y", String("ARIMA"))
    if x.given():
        devices_host_operand(x, "exog", String("ARIMA"))
    var obs = y.cols
    if x.given():
        x = forecast_exog_rows(x, y.rows * obs, y.rows)
        if x.rows != y.rows * obs:
            return False
    par_named_admit(entry, "fit")
    var width = par_width(devices_int_value(entry, "series_per_shard", 1), "series_per_shard")
    var batch = y.rows
    var ranges = par_shards(batch, width, len(devices))
    var n_ranges = len(ranges) // 2
    var n_dev = len(devices)
    var units = min(n_dev, n_ranges)
    var parts = List[DevicesBlocks](capacity=n_ranges)
    var widths = List[Int](capacity=n_ranges)
    for r in range(n_ranges):  # driver-loop: one export slot per series range
        parts.append(DevicesBlocks())
        widths.append(ranges[2 * r + 1] - ranges[2 * r])
    var kept = MemberFitKept()
    var errors = List[String](length=max(units, 1), fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var keys_at = Pointer(to=keys)
    var values_at = Pointer(to=values)

    def _unit(u: Int) {imm parts_at, imm kept_at, imm errors_at, imm ranges_at, imm devices_at, imm entry_at, imm y,
                       imm x, imm obs, imm units, imm n_ranges, imm keys_at, imm values_at}:
        try:
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IntP(unsafe_from_address=ranges_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[unsafe_offset=u])
            try:
                for r in range(u, n_ranges, units):  # driver-loop: over this device's series ranges
                    var lo = b[unsafe_offset=2 * r]
                    var hi = b[unsafe_offset=2 * r + 1]
                    var twin = member_host_clone(src[].record)
                    try:
                        var unit = MemberCall(twin.plan.route, twin.state)
                        unit.y = y.rows_from(lo, hi - lo)
                        if x.rows > 0:
                            unit.x = x.rows_from(lo * obs, (hi - lo) * obs)
                        unit.flags = 0
                        unit.fit_output = 0
                        var mine = MemberFitKept()
                        member_host_fit(twin.plan, twin.record, unit, keys_at[], values_at[], mine)
                        (MutPointer[DevicesBlocks, MutUntrackedOrigin](unsafe_from_address=parts_at).unsafe_offset(r))[] = (
                            _export_all(twin.plan, twin.state))
                        if r == 0:
                            swap(MutPointer[MemberFitKept, MutUntrackedOrigin](unsafe_from_address=kept_at)[], mine)
                    finally:
                        par_twin_free(twin)
            finally:
                par_unit_exit()
        except error:
            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at).unsafe_offset(u))[] = String(error)

    par_dispatch(_unit, units)
    _ = len(ranges)
    _ = len(devices)
    _ = len(yg)  # the reordered y and regressors, read by the units
    _ = len(xg)
    par_errors_raise(errors)
    # the joined blocks, imported in the walk's order with MEMBER_SERIES_MAJOR (borrowed: `joined` alive until owned)
    entry[].record.forget_fit()
    var count = len(parts[0].names)
    var joined = List[List[UInt8]](capacity=count)
    for i in range(count):  # driver-loop: over the forecaster's fitted blocks
        if i == 0:
            # SCALARS (float64 [kind, series, observations, n_exog, N]): the batch's series count
            var words = List[UInt8](length=max(len(parts[0].data[0]), 8), fill=UInt8(0))
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(words.unsafe_ptr())),
                          src=ParU8P(unsafe_from_address=Int(parts[0].data[0].unsafe_ptr())), count=len(parts[0].data[0]))
            (_F64P(unsafe_from_address=Int(words.unsafe_ptr())).unsafe_offset(1))[] = Float64(batch)
            joined.append(words^)
        elif parts[0].rows[i] == 0:
            joined.append(List[UInt8](length=8, fill=UInt8(0)))  # no regressors: the empty block as exported
        else:
            joined.append(_join_rows(parts, i, widths))
    for i in range(count):  # driver-loop: over the forecaster's fitted blocks (the import)
        var rows = parts[0].rows[i]
        var cols = parts[0].cols[i]
        if i == 0 or rows == 0:
            pass
        elif parts[0].names[i] >= _ARIMA_HALVES:
            cols = 2 * batch
        else:
            rows = 0
            for p in range(len(parts)):  # driver-loop: over the series ranges (their rows)
                rows += parts[p].rows[i]
        var imp = MemberCall(entry[].plan.route, entry[].state)
        imp.block = parts[0].names[i]
        imp.flags = MEMBER_SERIES_MAJOR | (MEMBER_IMPORT_DONE if i == count - 1 else 0)
        imp.classes = 0
        imp.x = MemberMatrix(Int(joined[i].unsafe_ptr()), rows, cols, parts[0].dtypes[i])
        _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, imp)
    var own = MemberCall(entry[].plan.route, entry[].state)
    own.flags = MEMBER_EXPORT_OWN
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, own)
    _ = len(joined)  # borrowed by the imports until the state owned its copies
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True
    return True


def devices_fit_es_split(entry: MemberStatePtr, devices: List[Int]) raises -> Bool:
    """THE SERIES SPLIT of ExponentialSmoothing's fit (was parallel_classical.fit_exponential_smoothing over several
    devices): the constructor's endog (the state's lent float32 copy: series x observations) in series_per_shard
    series ranges, range r on device r mod D, each fitted ON ITS DEVICE by a fresh copy through the member's SERIES FIT
    (FX_FIT_SERIES_GIVEN), the devices together. A range's components stay on its device (FX_SERIES_THERE): the whole
    matrix, which the state's attributes and its file read, is joined on the first device and comes home once
    (holtwinters/series_parts_device.mojo: 4 bytes a word, as many as the ranges' own downloads were), the statistics and
    flags are placed at their series, and the copies are kept as the SERIES TWINS of this fit, so its predictions send
    nothing up. (lane w1142: the components were placed by a host loop over the time steps, and went up again at the first
    predict.) False (nothing done) for one series: the fit then runs under the plan as one call."""
    # the plain fit's parameter checks, in its order and words, once on the caller's state before any range is fitted
    member_host_fit_checks(entry[].record, MEMBER_OP_FIT)
    ref aux = entry[].record.aux
    ref aux_parts = entry[].record.aux_parts
    if len(aux_parts) < 4:
        raise Error("ValueError: mojolearn ExponentialSmoothing: endog is empty")
    var batch = aux_parts[2]
    if batch < 2:
        return False
    par_named_admit(entry, "fit")
    var width = par_width(devices_int_value(entry, "series_per_shard", 1), "series_per_shard")
    var n_obs = aux_parts[3]
    var endog = MemberMatrix(Int(aux.unsafe_ptr()) + 4 * aux_parts[1], batch, n_obs, MEMBER_F32)
    var ranges = par_shards(batch, width, len(devices))
    var n_ranges = len(ranges) // 2
    var n_dev = len(devices)
    var units = min(n_dev, n_ranges)
    var parts = List[DevicesBlocks](capacity=n_ranges)
    for _ in range(n_ranges):  # driver-loop: one export slot per series range
        parts.append(DevicesBlocks())
    var errors = List[String](length=max(units, 1), fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var twins = List[Int](length=n_ranges, fill=0)  # the ranges' fitted copies, on their devices
    var twins_at = Int(twins.unsafe_ptr())

    def _unit(u: Int) {imm parts_at, imm errors_at, imm ranges_at, imm devices_at, imm entry_at, imm endog,
                       imm units, imm n_ranges, imm twins_at}:
        try:
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IntP(unsafe_from_address=ranges_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[unsafe_offset=u])
            try:
                var names: List[Int] = [MEMBER_BLOCK_SCALARS, FX_BLOCK_HW_RESIDENT, FX_BLOCK_HW_STATS, FX_BLOCK_HW_FLAGS]
                for r in range(u, n_ranges, units):  # driver-loop: over this device's series ranges
                    var lo = b[unsafe_offset=2 * r]
                    var hi = b[unsafe_offset=2 * r + 1]
                    var twin = member_host_clone(src[].record)
                    try:
                        var unit = MemberCall(twin.plan.route, twin.state)
                        unit.y = endog.rows_from(lo, hi - lo)
                        unit.flags = MEMBER_SEEDS_LENT | FX_FIT_SERIES_GIVEN | FX_SERIES_THERE
                        unit.fit_output = 0
                        _ = member_call(twin.plan.member, MEMBER_OP_FIT, unit)
                        var blocks = DevicesBlocks()
                        for i in range(len(names)):  # small-loop(the four blocks read of a range)
                            var ask = MemberCall(twin.plan.route, twin.state)
                            ask.block = names[i]
                            ask.flags = 0
                            _ = member_call(twin.plan.member, MEMBER_OP_EXPORT, ask)
                            var bytes = ask.dst.rows * ask.dst.cols * ask.dst.element_bytes()
                            var held = List[UInt8](length=max(bytes, 1), fill=UInt8(0))
                            if bytes > 0:
                                unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(held.unsafe_ptr())),
                                              src=ParU8P(unsafe_from_address=ask.dst.data), count=bytes)
                            blocks.names.append(names[i])
                            blocks.rows.append(ask.dst.rows)
                            blocks.cols.append(ask.dst.cols)
                            blocks.dtypes.append(ask.dst.dtype)
                            blocks.data.append(held^)
                        (MutPointer[DevicesBlocks, MutUntrackedOrigin](unsafe_from_address=parts_at).unsafe_offset(r))[] = blocks^
                    except refused:
                        par_twin_free(twin)
                        raise refused^
                    _IntP(unsafe_from_address=twins_at)[unsafe_offset=r] = par_twin_heap(twin^)
            finally:
                par_unit_exit()
        except error:
            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at).unsafe_offset(u))[] = String(error)

    par_dispatch(_unit, units)
    try:
        par_errors_raise(errors)
        _es_publish(entry, parts, ranges, endog, devices[0])
    except error:
        for r in range(n_ranges):  # driver-loop: over the ranges fitted before the refusal
            _series_twin_drop(twins[r], devices[r % units])
        raise error^
    # the fitted copies are this fit's SERIES TWINS (THE TWIN CACHE: as many as it keeps past its next sweep)
    par_twin_sweep()
    var epoch = par_epoch(entry)
    for r in range(n_ranges):  # driver-loop: over the series ranges (their copies)
        var kept = r < PAR_TWIN_CACHE_LIMIT
        if kept:
            ref twin = MutPointer[MemberNamed, MutUntrackedOrigin](unsafe_from_address=twins[r])[]
            twin.record.fitted = True
            twin.record.fitted_shape = entry[].record.fitted_shape.copy()
            kept = par_twin_put(entry[].handle, epoch, devices[r % units], PAR_TWIN_SERIES, ranges[2 * r], ranges[2 * r + 1],
                                twins[r])
        if kept:
            par_twin_give(twins[r], True)
        else:
            _series_twin_drop(twins[r], devices[r % units])
    _ = len(ranges)
    _ = len(devices)
    _ = len(aux)  # read through `endog` by the units and the import
    return True


def _series_twin_drop(twin: Int, device: Int):
    """Free a series range's copy no call reads, held on its device (0: none; best effort, as every release)."""
    if twin == 0:
        return
    try:
        var freeing = par_hold_device(device)
        par_twin_heap_free(twin)
        device_plan_release(freeing)
    except:
        pass


def _es_publish(entry: MemberStatePtr, parts: List[DevicesBlocks], ranges: List[Int], endog: MemberMatrix,
                root: Int) raises:
    """The ranges' fits as the caller's state: the components joined on the first device `root` (one download), the four
    statistics and two flags of each range at its series, the scalars of the first with the batch's series count, and the
    batch's own series; imported."""
    var batch = endog.rows
    var n_obs = endog.cols
    var n_ranges = len(parts)
    var sw = _F64P(unsafe_from_address=Int(parts[0].data[0].unsafe_ptr()))
    var steps3 = tsa_hw_series_words(n_obs, Int(sw[unsafe_offset=3]))  # (word 3: the seasonal period)
    var comps = List[UInt8](length=max(steps3 * batch * 4, 1), fill=UInt8(0))
    var stats = List[UInt8](length=max(4 * batch * 4, 1), fill=UInt8(0))
    var flags = List[UInt8](length=max(2 * batch * 4, 1), fill=UInt8(0))
    var handles = List[Int](capacity=n_ranges)
    var first = List[Int](capacity=n_ranges)
    for r in range(n_ranges):  # driver-loop: over the series ranges
        var lo = ranges[2 * r]
        var w = ranges[2 * r + 1] - lo
        first.append(lo)
        handles.append(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(parts[r].data[1].unsafe_ptr()))[]))
        par_place_stats(Int(stats.unsafe_ptr()), 4, batch, lo, Int(parts[r].data[2].unsafe_ptr()), w, 4)
        par_place_stats(Int(flags.unsafe_ptr()), 2, batch, lo, Int(parts[r].data[3].unsafe_ptr()), w, 4)
    var joining = par_hold_device(root)
    try:
        _ = tsa_hw_parts_join_run(entry[].plan.route, handles, first, Int(comps.unsafe_ptr()), steps3, batch, room_cells())
    finally:
        device_plan_release(joining)
    var words = List[Float64](length=max(parts[0].cols[0], 4), fill=0.0)
    for i in range(parts[0].cols[0]):  # small-loop(the scalar words)
        words[i] = sw[unsafe_offset=i]
    words[1] = Float64(batch)
    # the imports below replace the fit: the fit epoch moves, so a device's cached SERIES TWIN of the old fit is never
    # reused after this refit
    entry[].record.fit_epoch += 1
    _import_to(entry, MEMBER_BLOCK_SCALARS, MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_F64), False)
    _import_to(entry, MEMBER_BLOCK_FAMILY, endog, False)  # (the series as the ranges read them: the state's own copy)
    _import_to(entry, FX_BLOCK_HW_COMPS, MemberMatrix(Int(comps.unsafe_ptr()), steps3, batch, MEMBER_F32), False)
    _import_to(entry, FX_BLOCK_HW_STATS, MemberMatrix(Int(stats.unsafe_ptr()), 4, batch, MEMBER_F32), False)
    _import_to(entry, FX_BLOCK_HW_FLAGS, MemberMatrix(Int(flags.unsafe_ptr()), 2, batch, MEMBER_I32), True)
    _ = len(words)
    _ = len(comps)
    _ = len(stats)
    _ = len(flags)
    entry[].record.fitted = True


def _import_to(entry: MemberStatePtr, block: Int, view: MemberMatrix, done: Bool) raises:
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = block
    call.flags = MEMBER_IMPORT_DONE if done else 0
    call.classes = 0
    call.x = view
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)


# ------------------------------------------------------------ the forecasters' predict / forecast: SERIES TWINS


struct _SeriesSource(Copyable, Movable):
    """The fitted forecaster's blocks a series twin is cut from (views, exported ONCE per call on the calling thread:
    valid until the state's next fit, import or free; every twin made from them is keyed by the fit epoch)."""
    var arima: Bool
    var scalars: MemberMatrix
    var series: MemberMatrix
    var exog: MemberMatrix
    var params: MemberMatrix
    var comps: MemberMatrix

    def __init__(out self, arima: Bool):
        self.arima = arima
        self.scalars = MemberMatrix()
        self.series = MemberMatrix()
        self.exog = MemberMatrix()
        self.params = MemberMatrix()
        self.comps = MemberMatrix()


def _series_source(entry: MemberStatePtr, arima: Bool) raises -> _SeriesSource:
    var s = _SeriesSource(arima)
    s.scalars = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_SCALARS)
    if arima:
        s.series = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_FAMILY)
        s.exog = member_block_view(entry[].plan, entry[].state, _ARIMA_EXOG)
        s.params = member_block_view(entry[].plan, entry[].state, _ARIMA_PARAMS)
    else:
        s.comps = member_block_view(entry[].plan, entry[].state, FX_BLOCK_HW_COMPS)
    return s^


def _twin_import(twin: MemberNamed, block: Int, view: MemberMatrix, flags: Int, done: Bool, classes: Int) raises:
    var call = MemberCall(twin.plan.route, twin.state)
    call.block = block
    call.flags = flags | (MEMBER_IMPORT_DONE if done else 0)
    call.classes = classes
    call.x = view
    _ = member_call(twin.plan.member, MEMBER_OP_IMPORT, call)


def _series_twin(src: MemberStatePtr, s: _SeriesSource, lo: Int, hi: Int, there: _IntP) raises -> MemberNamed:
    """THE SERIES TWIN: a fresh copy of the forecaster holding only series [lo, hi) of the fit. ARIMA: its series,
    regressors and params_ rows BORROWED in place (IMPORT with MEMBER_SERIES_MAJOR, `classes` 1), no copy.
    ExponentialSmoothing: its components, which already lie on the unit's device (`_series_cut`), by their handle at
    `there`, which the twin owns from then on (0 there): nothing else of the fit is read by predict and forecast. Made on
    the unit's thread (its device), once per fit per device and range (THE TWIN CACHE)."""
    var twin = member_host_clone(src[].record)
    try:
        var w = hi - lo
        var words = List[Float64](length=s.scalars.cols * max(s.scalars.rows, 1), fill=0.0)
        var sw = _F64P(unsafe_from_address=s.scalars.data)
        for i in range(len(words)):  # small-loop(the forecaster's scalar words)
            words[i] = sw[unsafe_offset=i]
        words[1] = Float64(w)
        var scalars = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_F64)
        if s.arima:
            var obs = s.series.cols
            _twin_import(twin, MEMBER_BLOCK_SCALARS, scalars, MEMBER_SERIES_MAJOR, False, 0)
            _twin_import(twin, _ARIMA_Y, s.series.rows_from(lo, w), MEMBER_SERIES_MAJOR, False, 0)
            if s.exog.rows > 0:
                _twin_import(twin, _ARIMA_EXOG, s.exog.rows_from(lo * obs, w * obs), MEMBER_SERIES_MAJOR, False, 0)
            _twin_import(twin, _ARIMA_PARAMS, s.params.rows_from(lo, w), MEMBER_SERIES_MAJOR, True, 1)
        else:
            var handle: List[Int64] = [Int64(there[])]
            _twin_import(twin, MEMBER_BLOCK_SCALARS, scalars, 0, False, 0)
            _twin_import(twin, FX_BLOCK_HW_RESIDENT, MemberMatrix(Int(handle.unsafe_ptr()), 1, 1, MEMBER_I64), 0, True, 0)
            there[] = 0
            _ = len(handle)  # read by the import: alive past it
        _ = len(words)
    except error:
        par_twin_free(twin)
        raise error^
    twin.record.fitted = True
    twin.record.fitted_shape = src[].record.fitted_shape.copy()
    return twin^


def _series_cut(entry: MemberStatePtr, handle: Int, epoch: Int, s: _SeriesSource, ranges: List[Int], devices: List[Int],
                units: Int, mut twins: List[Int], mut there: List[Int]) raises:
    """ExponentialSmoothing's series ranges before the units run: a range's cached twin of this fit, taken (`twins`: a fit
    over these devices left them all); the others' components (`there`: their handles) cut from the state's host words,
    which go up once however many ranges there are, and put on their devices (holtwinters/series_parts_device.mojo). Before
    (lane w1142) each range's columns were copied out of them by a host loop over the time steps, then sent up."""
    var first = List[Int]()
    var width = List[Int]()
    var on = List[Int]()
    var missing = List[Int]()
    for r in range(len(twins)):  # driver-loop: over the series ranges
        var lo = ranges[2 * r]
        twins[r] = par_twin_take(handle, epoch, devices[r % units], PAR_TWIN_SERIES, lo, ranges[2 * r + 1])
        if twins[r] == 0:
            first.append(lo)
            width.append(ranges[2 * r + 1] - lo)
            on.append(devices[r % units])
            missing.append(r)
    if len(missing) == 0:
        return
    var made = List[Int](length=len(missing), fill=0)
    var sw = _F64P(unsafe_from_address=s.scalars.data)  # (words 1 to 3: the series, the observations, the period)
    var cutting = par_hold_device(devices[0])
    try:
        _ = tsa_hw_parts_cut_run(entry[].plan.route, s.comps.data, first, width, on, made, Int(sw[unsafe_offset=2]),
                                 Int(sw[unsafe_offset=1]), Int(sw[unsafe_offset=3]), room_cells())
    finally:
        device_plan_release(cutting)
    for i in range(len(missing)):  # driver-loop: over the ranges cut
        there[missing[i]] = made[i]


def _series_answers(entry: MemberStatePtr, answers: List[Int], ranges: List[Int], dst: MemberMatrix, dtype: Int,
                    column_major: Bool, root: Int) raises:
    """The ranges' answers, each steps x its series on its device, side by side on the first device `root` and home in one
    piece: into the caller's own array where it is dense float32, else through one of this call's, converted once."""
    var steps = dst.rows
    var batch = dst.cols
    var direct = dtype == MEMBER_F32 and not column_major
    var held = List[Float32](length=0 if direct else steps * batch, fill=Float32(0.0))
    var into = dst.data if direct else Int(held.unsafe_ptr())
    var first = List[Int](capacity=len(answers))
    for r in range(len(answers)):  # driver-loop: over the series ranges
        first.append(ranges[2 * r])
    var joining = par_hold_device(root)
    try:
        _ = tsa_hw_parts_join_run(entry[].plan.route, answers, first, into, steps, batch, room_cells())
    finally:
        device_plan_release(joining)
    if direct:
        member_publish_view(MemberMatrix(into, steps, batch, MEMBER_F32))
    else:
        member_convert_published(into, MEMBER_F32, batch, dst.data, dtype, steps, batch, column_major)
    _ = len(held)  # read through its address above


def _handles_release(entry: MemberStatePtr, handles: List[Int], root: Int):
    """Free the handles that are not 0, whatever device each lies on (best effort, as every release)."""
    for r in range(len(handles)):  # driver-loop: over the series ranges
        if handles[r] == 0:
            continue
        try:
            var freeing = par_hold_device(root)
            try:
                tsa_hw_resident_release_run(entry[].plan.route, handles[r])
            finally:
                device_plan_release(freeing)
        except:
            pass


def _keyword_int(keys: List[String], values: List[SchemaValue], name: String) -> Int:
    """The int value of the call's keyword `name`, -1 when it is not given (or given None). Once per call."""
    for k in range(min(len(keys), len(values))):  # small-loop(the call's keywords: a handful)
        if keys[k] == name and values[k].kind != SCHEMA_VALUE_NONE:
            return Int(values[k].integer)
    return -1


def devices_series_call(entry: MemberStatePtr, handle: Int, mut call: MemberCall, keys: List[String],
                        values: List[SchemaValue], devices: List[Int], arima: Bool) raises -> Bool:
    """THE SERIES SPLIT of a forecaster's predict or forecast (was parallel_forecasting.predict_arima, forecast_arima,
    predict_exponential_smoothing, forecast_exponential_smoothing): whole series in series_per_shard ranges, range r on
    device r mod D, each answered by its device's SERIES TWIN (placed once per fit and reused) with the call's
    keywords, the devices together; each range's answer placed at its series in the caller's sized dst: ARIMA series x
    steps (rows, a view); ExponentialSmoothing time-major steps x series, each range's answer left on its device and all of
    them joined on the first one, one download (`_series_answers`; lane w1142: each came home and a host loop over the
    steps placed it). An `index` keyword (ExponentialSmoothing's one series): the twin that holds it, steps x 1, alone
    (False where no device keeps it and the model is no more than a room). Every
    series is its own: the one-device answer. False (nothing done) for a state not fitted or not made by name, one series
    (one unit: the forecaster's own call under the plan), an index past the batch or a dst of another shape or none (the
    forecaster's own call refuses them in its words). A column-major dst is written from a row-major buffer once after,
    column-major regressors are reordered once. ARIMA's future regressors are split as its series are (a range
    takes its series' rows of the (series x steps) x n_exog block); the ones of another shape, and the ones given to a
    model without any, go to the forecaster's own call, which refuses them."""
    if not entry[].record.fitted or not entry[].record.named():
        return False
    var batch = Int(_attr_f64(entry, "batch_size_", 1.0)) if arima else devices_int_value(entry, "ts_num", 1)
    if batch < 2:
        return False
    var who = String("ARIMA") if arima else String("ExponentialSmoothing")
    if not arima and call.x.given():
        return False  # ExponentialSmoothing's predict takes no X: its own call refuses it in its words
    var dst = call.dst
    if not dst.given():
        return False
    var xg = List[UInt8]()
    var x = member_host_as_given(call.x, xg)
    devices_host_operand(dst, "the output", who)
    if x.given():
        devices_host_operand(x, "exog", who)
    var ahead = 0  # the future rows of one series
    if x.given():
        var n_exog = Int(_attr_f64(entry, "n_exog_", 0.0))
        var words = x.rows * x.cols
        if n_exog < 1 or words % (batch * n_exog) != 0:
            return False
        ahead = words // (batch * n_exog)
        x = forecast_exog_rows(x, batch * ahead, batch)
        if x.rows != batch * ahead or x.cols != n_exog:
            return False
    var index = -1 if arima else _keyword_int(keys, values, "index")
    if index >= batch:
        return False  # an index past the batch: the forecaster's own call refuses it in its words
    var steps = dst.cols if arima else dst.rows
    if arima and dst.rows != batch:
        return False
    if not arima and index < 0 and dst.cols != batch:
        return False
    var width = par_width(devices_int_value(entry, "series_per_shard", 1), "series_per_shard")
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    # the twins' keywords: the call's own, `index` counted in the range that holds that series (below)
    var twin_keys = List[String]()
    var twin_values = List[SchemaValue]()
    for k in range(min(len(keys), len(values))):  # small-loop(the call's keywords: a handful)
        if keys[k] != "index":
            twin_keys.append(keys[k].copy())
            twin_values.append(values[k].copy())
    var column_major = (dst.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and dst.rows > 1 and dst.cols > 1
    var dtype = dst.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var item = member_dtype_bytes(dtype)
    if not arima and dtype != MEMBER_F32 and dtype != MEMBER_F64:
        return False  # no output type of the forecaster: its own call refuses it in its words
    var address = dst.data
    var held = List[UInt8]()
    if column_major and arima:
        held = List[UInt8](length=max(dst.rows * dst.cols * item, 1), fill=UInt8(0))
        address = Int(held.unsafe_ptr())
    var n_dev = len(devices)
    var ranges = par_shards(batch, width, n_dev)
    var ranks = devices.copy()
    if index >= 0:
        # one series is one unit: the range that holds it, on that range's device, asked for the series' place in it
        for r in range(len(ranges) // 2):  # driver-loop: over the series ranges
            var lo = ranges[2 * r]
            var hi = ranges[2 * r + 1]
            if index >= lo and index < hi:
                twin_keys.append(String("index"))
                twin_values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(index - lo),
                                               Int64(index - lo), String("")))
                ranks = [devices[r % min(n_dev, len(ranges) // 2)]]
                ranges = [lo, hi]
                break
    var n_ranges = len(ranges) // 2
    var units = min(len(ranks), n_ranges)
    par_twin_sweep()
    var epoch = par_epoch(entry)
    var source = _series_source(entry, arima)
    if (index >= 0 and source.comps.rows * source.comps.cols <= room_cells()
            and not par_twin_cached_all(handle, epoch, ranks, PAR_TWIN_SERIES, ranges[0], ranges[1])):
        # no device keeps that range, and the whole model is no more than a room: the forecaster's own call sends it up once
        # for every series asked after this one, where a cut sends it up at each range's first (a larger model is cut)
        return False
    # ExponentialSmoothing: each range's twin, or its components on its device, then its answer there (handles, 0 none)
    var twins = List[Int](length=n_ranges, fill=0)
    var there = List[Int](length=n_ranges, fill=0)
    var answers = List[Int](length=n_ranges, fill=0)
    if not arima:
        try:
            _series_cut(entry, handle, epoch, source, ranges, ranks, units, twins, there)
        except error:
            for r in range(n_ranges):  # driver-loop: over the twins taken before the refusal
                if twins[r] != 0:
                    par_twin_give(twins[r], True)
            raise error^
    var twins_at = Int(twins.unsafe_ptr())
    var there_at = Int(there.unsafe_ptr())
    var answers_at = Int(answers.unsafe_ptr())
    var errors = List[String](length=max(units, 1), fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var devices_at = Int(ranks.unsafe_ptr())
    var keys_at = Int(MutPointer(to=twin_keys))
    var values_at = Int(MutPointer(to=twin_values))
    var source_at = Int(MutPointer(to=source))
    var entry_at = Int(entry)
    var one = index >= 0

    def _unit(u: Int) {imm errors_at, imm ranges_at, imm devices_at, imm keys_at, imm values_at, imm source_at,
                       imm entry_at, imm handle, imm epoch, imm units, imm n_ranges, imm arima, imm query, imm steps,
                       imm address, imm one, imm dtype, imm item, imm x, imm ahead, imm twins_at, imm there_at,
                       imm answers_at}:
        try:
            var device = _IntP(unsafe_from_address=devices_at)[unsafe_offset=u]
            var b = _IntP(unsafe_from_address=ranges_at)
            ref k = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=keys_at)[]
            ref v = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=values_at)[]
            ref s = MutPointer[_SeriesSource, MutUntrackedOrigin](unsafe_from_address=source_at)[]
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            par_unit_enter(device)
            try:
                for r in range(u, n_ranges, units):  # driver-loop: over this device's series ranges
                    var lo = b[unsafe_offset=2 * r]
                    var hi = b[unsafe_offset=2 * r + 1]
                    var w = hi - lo
                    var cached = True
                    var taken = _IntP(unsafe_from_address=twins_at).unsafe_offset(r)
                    var at = par_twin_take(handle, epoch, device, PAR_TWIN_SERIES, lo, hi) if arima else taken[]
                    taken[] = 0  # (this unit gives it back)
                    if at == 0:
                        at = par_twin_heap(_series_twin(src, s, lo, hi, _IntP(unsafe_from_address=there_at).unsafe_offset(r)))
                        cached = par_twin_put(handle, epoch, device, PAR_TWIN_SERIES, lo, hi, at)
                    try:
                        ref twin = MutPointer[MemberNamed, MutUntrackedOrigin](unsafe_from_address=at)[]
                        var unit = MemberCall(twin.plan.route, twin.state)
                        unit.flags = 0
                        if query >= 0:
                            unit.flags = MEMBER_FAMILY_QUERY
                            unit.block = query
                        var extra = List[ResultArray]()
                        if arima:
                            # series x steps, row-major: the range's rows are a view of the answer
                            unit.dst = MemberMatrix(address + lo * steps * item, w, steps, dtype)
                            if ahead > 0:
                                unit.x = x.rows_from(lo * ahead, w * ahead)
                            member_host_call(twin.plan, twin.record, MEMBER_OP_PREDICT, unit, k, v, MemberMatrix(),
                                             extra)
                        elif one:
                            unit.dst = MemberMatrix(address, steps, 1, dtype)
                            member_host_call(twin.plan, twin.record, MEMBER_OP_PREDICT, unit, k, v, MemberMatrix(),
                                             extra)
                        else:
                            # time-major steps x w for the range, left on its device (`_series_answers` joins them)
                            unit.flags |= FX_SERIES_THERE
                            unit.dst = MemberMatrix(0, steps, w, MEMBER_F32)
                            unit.dst.home = MEMBER_HOME_HANDOFF
                            member_host_call(twin.plan, twin.record, MEMBER_OP_PREDICT, unit, k, v, MemberMatrix(),
                                             extra)
                            _IntP(unsafe_from_address=answers_at)[unsafe_offset=r] = Int(unit.value)
                    finally:
                        par_twin_give(at, cached)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(u))[] = String(error)

    par_dispatch(_unit, units)
    _ = len(ranges)
    _ = len(ranks)
    _ = len(twin_keys)
    _ = len(twin_values)
    _ = source.arima  # read through source_at by the units: alive past the dispatch
    _ = len(xg)  # the reordered regressors, read by the units
    if arima:
        par_errors_raise(errors)
        if column_major:
            member_convert_published(address, dtype, dst.cols, dst.data, dtype, dst.rows, dst.cols, True)
        _ = len(held)
        return True
    try:
        par_errors_raise(errors)
        if not one:
            _series_answers(entry, answers, ranges, dst, dtype, column_major, devices[0])
    finally:
        for r in range(n_ranges):  # driver-loop: over the ranges no unit reached (a unit refused before them)
            if twins[r] != 0:
                par_twin_give(twins[r], True)
        _handles_release(entry, there, devices[0])
        _handles_release(entry, answers, devices[0])
    return True
