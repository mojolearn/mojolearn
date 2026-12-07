# SPDX-License-Identifier: Apache-2.0
"""THE PARALLEL MEMBER FAMILY (lane P1b MULTI-GPU-REST, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.4 and row P1b of
section 7): the four holder classes of the multi-GPU modules as MEMBERS (core/member_abi.mojo), their drivers in core:

  kind 1  parallel_ensemble.ParallelForestPredictor   a fitted RandomForest / ExtraTrees COPIED at construction (the old
                                                     snapshot); predict / predict_proba run the copy's own predict
                                                     under the device plan bound to the tuple (the old cooperative
                                                     driver `forest_predict`: the parallel_groves pool on the devices,
                                                     ensemble/forest_inference_pool.mojo, reads the plan)
  kind 2  parallel_neighbors.ParallelQueries         a fitted neighbors or KernelDensity estimator HELD (its state kept
                                                     alive: member_state_hold, the old holder's reference); query's row
                                                     blocks of rows_per_shard rows go to the devices, each answered by
                                                     that device's copy of the estimator's current fit
  kind 3  parallel_neighbors_reference.ReferenceShardedNeighbors
                                                     a fitted brute-force k-NN estimator HELD; kneighbors / predict /
                                                     predict_proba over row blocks of query_rows_per_shard rows (see
                                                     REFERENCE BLOCKS below)
  kind 4  parallel_ivf.DistributedIVFIndex           a fitted IVFIndex COPIED at construction (from_index's snapshot);
                                                     search's row blocks over the devices, each device's copy of the
                                                     index answering its blocks

NEW WORDS (core/schema/parallel.json): [0] kind, [1] rows_per_shard / query_rows_per_shard, [2] reference_rows_per_shard
(0: None), [3] the devices' count, then the device indices (count_tail). The ESTIMATOR (the `estimator` value; `index`
for DistributedIVFIndex) is a state handle held in the state's named values (core/member_schema.mojo: a handle is never
packed into NEW words); `parallel_member_attach` reads it once, right after NEW, before the state is minted (the C
construction's hook: WIRING of ~/mojolearn-evidence/briefs-20261207/p1b-RESULT.md) and refuses, in the old doors' words,
everything the old constructors refused.

REFERENCE BLOCKS (an honest limit, lane RESULT "still not served"): the old ReferenceShardedNeighbors and
DistributedIVFIndex kept only a BLOCK OF THE FITTED ROWS (or of the candidate lists) on each GPU, so an index larger than
one GPU fitted; their answers are the estimator's own. Here each device answers ROW BLOCKS OF THE QUERIES against a
whole copy of the fitted state: the same answers (every query row's answer is the estimator's own), the work spread over
the devices, but no memory split of the reference set. The memory split needs the neighbors / IVF members' reference
range (a fitted-row range option of their search) and its merge: owed to those members.

OUTPUTS: ParallelQueries.query answers a RESULT (its fields by the method asked: kneighbors `distances` and `indices`,
predict / predict_proba / score_samples `values`), each an export block of the holder after the call
(PAR_BLOCK_DISTANCES / _INDICES / _VALUES); the other methods write the caller's dst (and kneighbors' indices into the
member's second output, call.y). `last_shards_` is PAR_BLOCK_SHARDS: int64 rows [lo, hi, device] of the last call.

CARE: once per construction: the admissions and one copy of a snapshot; once per call: one twin per device (a copy of
the fitted blocks, as the old door shipped its snapshot to each worker), the row blocks as views of the caller's X and
dst (no copy), the holder's answers of a query (one buffer per field). Nothing per row here.
State: one heap ParallelHolder per member state (its address is the state word), freed by FREE.
"""
from std.memory import alloc, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_call_from_spans, member_unsupported,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA,
    MEMBER_CAN_EXPORT, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_FAMILY, MEMBER_F32, MEMBER_F64,
    MEMBER_I64, member_dtype_bytes,
)
from core.member_host_door import MemberNamed, member_host_outputs, member_host_call
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_ESTIMATOR_CLASSIFIER,
)
from core.member_state_table import MemberStatePtr, member_state_hold, member_state_unhold
from core.parallel_plan_run import plan_indices_admit
from core.parallel_shard_native_run import reference_algorithm_admit
from core.result_store import ResultArray
from core.parallel_drive import (
    par_state, par_class_admit, par_fitted_admit, par_identical_admit, par_width, par_route_admit, par_coop_enter,
    par_coop_exit, par_twin_fitted, par_twin_free, par_rows_call, par_parallel_kind,
)

comptime PAR_KIND_FOREST_PREDICTOR = 1
comptime PAR_KIND_QUERIES = 2
comptime PAR_KIND_REFERENCE = 3
comptime PAR_KIND_IVF = 4

comptime PAR_W_KIND = 0
comptime PAR_W_WIDTH = 1
comptime PAR_W_REF_WIDTH = 2
comptime PAR_W_DEVICES = 3
comptime PAR_WORDS = 4

#: the holder's export blocks (by name; the index walk exports none: a holder is no model to save)
comptime PAR_BLOCK_DISTANCES = MEMBER_BLOCK_FAMILY
comptime PAR_BLOCK_INDICES = MEMBER_BLOCK_FAMILY + 1
comptime PAR_BLOCK_VALUES = MEMBER_BLOCK_FAMILY + 2
comptime PAR_BLOCK_SHARDS = MEMBER_BLOCK_FAMILY + 3
comptime PAR_BLOCK_ESTIMATORS = MEMBER_BLOCK_FAMILY + 4

#: ParallelQueries.query (core/schema/parallel.json: op PREDICT, query PAR_QUERY_QUERY); its option words: [0] the
#: method code (0 the estimator's first method, 1 kneighbors, 2 radius_neighbors, 3 predict, 4 predict_proba,
#: 5 score_samples), [1] n_neighbors (-1: None), [2] return_distance
comptime PAR_QUERY_QUERY = 1
#: the neighbors members' kneighbors query and the IVF index's search query (core/schema/neighbors.json: kneighbors
#: query 1, IVFIndex search query 5)
comptime _NB_QUERY_KNEIGHBORS = 1
comptime _NB_QUERY_IVF_SEARCH = 5

comptime _CAPABILITIES = MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_EXPORT

comptime _QUERY_CLASS_TEXT = "TypeError: parallel queries require an exact neighbors or KernelDensity estimator"
comptime _REFERENCE_CLASS_TEXT = "TypeError: reference shards require a brute-force KNN estimator"
comptime _FOREST_CLASS_TEXT = "TypeError: ParallelForestPredictor requires a mojolearn RandomForest or ExtraTrees estimator"
comptime _IVF_CLASS_TEXT = "TypeError: from_index requires a fitted mojolearn IVFIndex"

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct _Held(Movable):
    """One answer the holder keeps for its export (a query's field)."""
    var data: List[UInt8]
    var rows: Int
    var cols: Int
    var dtype: Int

    def __init__(out self):
        self.data = List[UInt8]()
        self.rows = 0
        self.cols = 0
        self.dtype = MEMBER_F32

    def take(mut self, rows: Int, cols: Int, dtype: Int) -> Int:
        """Room for rows x cols elements of `dtype` (the old buffer dropped): its address."""
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.data = List[UInt8](length=max(rows * max(cols, 1) * member_dtype_bytes(dtype), 8), fill=UInt8(0))
        return Int(self.data.unsafe_ptr())


struct ParallelHolder(Movable):
    """One PARALLEL member state (module note)."""
    var kind: Int
    var width: Int
    var ref_width: Int
    var devices: List[Int]
    var source: Int      # a HELD table state's handle (queries, reference): 0 none
    var snapshot: Int    # a heap MemberNamed (forest predictor, IVF): the copy, 0 none
    var closed: Bool
    var classifier: Bool
    var estimators: Int
    var shards: List[Int64]
    var distances: _Held
    var indices: _Held
    var values: _Held

    def __init__(out self, kind: Int, width: Int, ref_width: Int, var devices: List[Int]):
        self.kind = kind
        self.width = width
        self.ref_width = ref_width
        self.devices = devices^
        self.source = 0
        self.snapshot = 0
        self.closed = False
        self.classifier = False
        self.estimators = 0
        self.shards = List[Int64]()
        self.distances = _Held()
        self.indices = _Held()
        self.values = _Held()


comptime _HolderPtr = MutPointer[ParallelHolder, MutUntrackedOrigin]
comptime _NamedPtr = MutPointer[MemberNamed, MutUntrackedOrigin]


def _holder(state: Int) raises -> _HolderPtr:
    if state == 0:
        raise Error("RuntimeError: mojolearn core: a PARALLEL member call names no state")
    return _HolderPtr(unsafe_from_address=state)


def _kind_name(kind: Int) -> String:
    if kind == PAR_KIND_FOREST_PREDICTOR:
        return String("ParallelForestPredictor")
    if kind == PAR_KIND_QUERIES:
        return String("ParallelQueries")
    if kind == PAR_KIND_REFERENCE:
        return String("ReferenceShardedNeighbors")
    return String("DistributedIVFIndex")


# ------------------------------------------------------------ construction


def _new(call: _CallPtr) raises -> Int:
    if call[].param_count < PAR_WORDS or not call[].params:
        raise Error("member ABI: a PARALLEL member takes at least " + String(PAR_WORDS) + " words")
    var w = _F64P(unsafe_from_address=call[].params)
    var kind = Int(w[PAR_W_KIND])
    if kind < PAR_KIND_FOREST_PREDICTOR or kind > PAR_KIND_IVF:
        raise Error("member ABI: unknown PARALLEL member kind " + String(kind))
    var count = Int(w[PAR_W_DEVICES])
    if count < 0 or PAR_WORDS + count > call[].param_count:
        raise Error("member ABI: a PARALLEL member's device words do not match their count")
    var devices = List[Int](capacity=max(count, 1))
    for i in range(count):  # small-loop(the device indices of one construction)
        devices.append(Int(w[PAR_WORDS + i]))
    var made = alloc[ParallelHolder](1)
    made.unsafe_write(ParallelHolder(kind, Int(w[PAR_W_WIDTH]), Int(w[PAR_W_REF_WIDTH]), devices^))
    return Int(made)


def _value_handle(values: List[SchemaValue], keys: List[String], key: String) -> Int:
    """The handle of the ESTIMATOR value `key` (0: not given or not an estimator)."""
    for i in range(len(keys)):  # small-loop(the construction's named values)
        if keys[i] == key and values[i].kind == SCHEMA_VALUE_ESTIMATOR and len(values[i].handles) > 0:
            return Int(values[i].handles[0])
    return 0


def _text_value(entry: MemberStatePtr, key: String, default: String) -> String:
    for i in range(len(entry[].record.keys)):  # small-loop(the wrapped estimator's named values)
        if entry[].record.keys[i] == key and entry[].record.values[i].kind == SCHEMA_VALUE_TEXT:
            return entry[].record.values[i].text.copy()
    return default.copy()


def _int_value(entry: MemberStatePtr, key: String, default: Int) -> Int:
    for i in range(len(entry[].record.keys)):  # small-loop(the wrapped estimator's named values)
        if entry[].record.keys[i] == key and entry[].record.values[i].kind == SCHEMA_VALUE_INT:
            return Int(entry[].record.values[i].integer)
    return default


def _keep_snapshot(holder: _HolderPtr, entry: MemberStatePtr) raises:
    var copy = par_twin_fitted(entry)
    var kept = alloc[MemberNamed](1)
    kept.unsafe_write(copy^)
    holder[].snapshot = Int(kept)


def parallel_member_attach(state: Int, mut record: MemberSchemaRecord, keys: List[String],
                           values: List[SchemaValue]) raises:
    """THE CONSTRUCTION'S SECOND HALF (module note), called by the C construction by name right after NEW, before the
    state is minted (a refusal frees the NEW state there): the wrapped estimator resolved from its handle and admitted
    in the old constructors' words and order (bindings/parallel_public_native_door.mojo `_predictor` INIT,
    bindings/parallel_shard_native_door.mojo `_holder_init` and `_ivf_from_index`), then copied (a snapshot) or held.
    `record` is the new state's: the snapshot's classes and fitted shape are kept there (classes_, n_features_in_)."""
    var holder = _holder(state)
    var kind = holder[].kind
    if kind == PAR_KIND_IVF:
        var handle = _value_handle(values, keys, "index")
        var entry = par_state(handle, String(_IVF_CLASS_TEXT))
        var ivf: List[String] = [String("IVFIndex")]
        par_class_admit(entry, ivf, String(_IVF_CLASS_TEXT))
        par_fitted_admit(entry, "ValueError: from_index requires a fitted index")
        par_identical_admit("parallel neighbors require IDENTICAL numeric mode")
        plan_indices_admit(holder[].devices)
        par_route_admit(holder[].devices, "DistributedIVFIndex", False)
        _keep_snapshot(holder, entry)
        record.fitted_shape = entry[].record.fitted_shape.copy()
        record.fitted = True
        return
    var handle = _value_handle(values, keys, "estimator")
    if kind == PAR_KIND_FOREST_PREDICTOR:
        var entry = par_state(handle, String(_FOREST_CLASS_TEXT))
        var forests: List[String] = [String("RandomForestClassifier"), String("RandomForestRegressor"),
                                     String("ExtraTreesClassifier"), String("ExtraTreesRegressor")]
        par_class_admit(entry, forests, String(_FOREST_CLASS_TEXT))
        par_fitted_admit(entry, "RuntimeError: ParallelForestPredictor requires a fitted estimator")
        par_identical_admit("ParallelForestPredictor requires IDENTICAL numeric mode")
        if _text_value(entry, "inference_engine", "sequential") != "parallel_groves":
            raise Error("ValueError: ParallelForestPredictor requires inference_engine='parallel_groves'")
        plan_indices_admit(holder[].devices)
        if len(holder[].devices) > 64:
            raise Error("ValueError: ParallelForestPredictor supports at most 64 devices")
        holder[].classifier = entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER
        holder[].estimators = _int_value(entry, "n_estimators", 100)
        _keep_snapshot(holder, entry)
        record.labels = entry[].record.labels.copy()
        record.fitted_shape = entry[].record.fitted_shape.copy()
        record.fitted = True
        return
    if kind == PAR_KIND_QUERIES:
        var entry = par_state(handle, String(_QUERY_CLASS_TEXT))
        var queried: List[String] = [String("NearestNeighbors"), String("RadiusNeighbors"),
                                     String("KNeighborsClassifier"), String("KNeighborsRegressor"),
                                     String("KernelDensity")]
        par_class_admit(entry, queried, String(_QUERY_CLASS_TEXT))
        par_identical_admit("parallel neighbors require IDENTICAL numeric mode")
        _ = par_width(holder[].width, "rows_per_shard")
        plan_indices_admit(holder[].devices)
        par_route_admit(holder[].devices, "ParallelQueries", False)
        member_state_hold(handle)
        holder[].source = handle
        return
    var entry = par_state(handle, String(_REFERENCE_CLASS_TEXT))
    var knn: List[String] = [String("NearestNeighbors"), String("KNeighborsClassifier"),
                             String("KNeighborsRegressor")]
    par_class_admit(entry, knn, String(_REFERENCE_CLASS_TEXT))
    var algorithm = _text_value(entry, "algorithm", "auto")
    reference_algorithm_admit(True, algorithm)
    par_identical_admit("parallel neighbors require IDENTICAL numeric mode")
    if holder[].ref_width != 0:
        _ = par_width(holder[].ref_width, "reference_rows_per_shard")
    _ = par_width(holder[].width, "query_rows_per_shard")
    plan_indices_admit(holder[].devices)
    par_route_admit(holder[].devices, "ReferenceShardedNeighbors", False)
    member_state_hold(handle)
    holder[].source = handle
    holder[].classifier = entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER


def _free(state: Int):
    if state == 0:
        return
    var holder = _HolderPtr(unsafe_from_address=state)
    if holder[].snapshot != 0:
        var kept = _NamedPtr(unsafe_from_address=holder[].snapshot)
        par_twin_free(kept[])
        kept.unsafe_deinit_pointee()
        kept.free()
        holder[].snapshot = 0
    if holder[].source != 0:
        member_state_unhold(holder[].source)
        holder[].source = 0
    holder.unsafe_deinit_pointee()
    holder.free()


# ------------------------------------------------------------ the wrapped state of a call


def _source(holder: _HolderPtr) raises -> MemberStatePtr:
    """A held table state (queries, reference), fitted (the old holders' "fit the estimator before querying")."""
    var entry = par_state(holder[].source, "RuntimeError: " + _kind_name(holder[].kind) + " holds no estimator")
    par_fitted_admit(entry, "ValueError: fit the estimator before querying")
    return entry


def _open_admit(holder: _HolderPtr) raises:
    if holder[].closed:
        if holder[].kind == PAR_KIND_FOREST_PREDICTOR:
            raise Error("RuntimeError: pooled forest predictor is closed")
        raise Error("RuntimeError: " + _kind_name(holder[].kind) + " is closed")
    if holder[].kind == PAR_KIND_FOREST_PREDICTOR or holder[].kind == PAR_KIND_IVF:
        if holder[].snapshot == 0:
            raise Error("RuntimeError: " + _kind_name(holder[].kind) + " is not initialized")
    elif holder[].source == 0:
        raise Error("RuntimeError: " + _kind_name(holder[].kind) + " is not initialized")


def _shards_keep(holder: _HolderPtr, shards: List[Int]):
    holder[].shards = List[Int64](capacity=len(shards))
    for i in range(len(shards)):  # small-loop(the call's block records)
        holder[].shards.append(Int64(shards[i]))


def _outputs(holder: _HolderPtr, call: _CallPtr) raises:
    """MEMBER_OP_OUTPUTS of the wrapped estimator, its answer handed back (the holder's answers are the estimator's)."""
    var plan = MemberPlan()
    var state = 0
    if holder[].snapshot != 0:
        var kept = _NamedPtr(unsafe_from_address=holder[].snapshot)
        plan = kept[].plan.copy()
        state = kept[].state
    else:
        var entry = _source(holder)
        plan = entry[].plan.copy()
        state = entry[].state
    var inner = MemberCall(plan.route, state)
    inner.flags = call[].flags
    inner.block = call[].block
    inner.params = call[].params
    inner.param_count = call[].param_count
    inner.x = call[].x
    inner.dst = call[].dst
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, inner)
    call[].out_cols = inner.out_cols
    call[].classes = inner.classes
    call[].out_dtype = inner.out_dtype
    call[].dst = inner.dst


# ------------------------------------------------------------ the calls


def _forest_predict(holder: _HolderPtr, operation: Int, call: _CallPtr) raises:
    """bindings/parallel_public_native_door.mojo `_predictor` PREDICT / PREDICT_PROBA: open, a classifier for
    predict_proba, then the copy's own predict under the plan (`forest_predict`)."""
    if operation == MEMBER_OP_PREDICT_PROBA and not holder[].classifier:
        raise Error("ValueError: predict_proba requires a classifier")
    var kept = _NamedPtr(unsafe_from_address=holder[].snapshot)
    var inner = MemberCall(kept[].plan.route, kept[].state)
    inner.x = call[].x
    inner.dst = call[].dst
    inner.flags = 0
    var extra = List[ResultArray]()
    par_coop_enter(holder[].devices, "forest_predict")
    try:
        # the snapshot's own named call (core/member_host_door.mojo `member_host_call`): its casts, admission, label
        # decoding and output conversion
        member_host_call(kept[].plan, kept[].record, operation, inner, List[String](), List[SchemaValue](),
                         MemberMatrix(), extra)
    finally:
        par_coop_exit()
    call[].dst = inner.dst


def _rows(holder: _HolderPtr, operation: Int, flags: Int, block: Int, keys: List[String], values: List[SchemaValue],
          x: MemberMatrix, dst: MemberMatrix, second: MemberMatrix) raises:
    """The row-block form over the wrapped estimator (core/parallel_drive.mojo `par_rows_call`): a held state's or the
    snapshot's twins, one per device; `last_shards_` kept."""
    var shards = List[Int]()
    if holder[].snapshot != 0:
        var kept = _NamedPtr(unsafe_from_address=holder[].snapshot)
        par_rows_call(Int(MutPointer(to=kept[].plan)), kept[].state, Int(MutPointer(to=kept[].record)), False,
                      holder[].devices, operation, flags, block, keys, values, x.data, x.rows, x.cols, x.dtype, dst,
                      second, holder[].width, shards)
    else:
        var entry = _source(holder)
        par_rows_call(Int(MutPointer(to=entry[].plan)), entry[].state, Int(MutPointer(to=entry[].record)),
                      par_parallel_kind(entry), holder[].devices, operation, flags, block, keys, values, x.data,
                      x.rows, x.cols, x.dtype, dst, second, holder[].width, shards)
    _shards_keep(holder, shards)


def _int_key(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def _bool_key(value: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String(""))


def _query(holder: _HolderPtr, call: _CallPtr) raises:
    """ParallelQueries.query (bindings/parallel_shard_native_door.mojo `_parallel_queries`): the method (None: the
    estimator's first), fitted, the feature count (the member's), then the estimator's own method over row blocks; the
    answers kept as the holder's export blocks (a RESULT)."""
    var entry = _source(holder)
    var name = entry[].record.name.copy()
    var method = 0
    var k_given = -1
    var return_distance = True
    if call[].params != 0:
        var w = _F64P(unsafe_from_address=call[].params)
        if call[].param_count > 0:
            method = Int(w[0])
        if call[].param_count > 1:
            k_given = Int(w[1])
        if call[].param_count > 2:
            return_distance = w[2] != 0.0
    if method == 0:
        # the first method the estimator answers (the old `_METHODS` table's order)
        if name == "KernelDensity":
            method = 5
        elif name == "RadiusNeighbors":
            method = 2
        else:
            method = 1
    var allowed = (method == 1 and name != "RadiusNeighbors" and name != "KernelDensity") or (
        method == 2 and name == "RadiusNeighbors") or (
        method == 3 and (name == "KNeighborsClassifier" or name == "KNeighborsRegressor")) or (
        method == 4 and name == "KNeighborsClassifier") or (method == 5 and name == "KernelDensity")
    if not allowed:
        raise Error("ValueError: unsupported parallel query method: " + _query_method_name(method))
    if method == 2:
        raise Error("NotImplementedError: mojolearn core C API: ParallelQueries.query(method='radius_neighbors') "
            + "answers ragged rows, which this holder does not join yet (RadiusNeighbors.radius_neighbors answers them "
            + "on one device)")
    var x = call[].x
    var rows = x.rows
    var keys = List[String]()
    var values = List[SchemaValue]()
    if method == 1:
        var k = k_given if k_given > 0 else _int_value(entry, "n_neighbors", 5)
        if k_given > 0:
            keys.append(String("n_neighbors"))
            values.append(_int_key(k_given))
        keys.append(String("return_distance"))
        values.append(_bool_key(return_distance))
        var distances = MemberMatrix(holder[].distances.take(rows, k, MEMBER_F32), rows, k, MEMBER_F32)
        var indices = MemberMatrix(holder[].indices.take(rows, k, MEMBER_I64), rows, k, MEMBER_I64)
        holder[].values = _Held()
        _rows(holder, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, _NB_QUERY_KNEIGHBORS, keys, values, x, distances,
              indices)
        return
    var operation = MEMBER_OP_PREDICT if method == 3 else (MEMBER_OP_PREDICT_PROBA if method == 4
                                                           else MEMBER_OP_SCORE_SAMPLES)
    var answer = member_host_outputs(entry[].plan, entry[].record, entry[].state, operation, x.cols, 0, rows)
    var width = answer[0] if answer[0] > 0 else 1
    var dtype = answer[1] if answer[1] >= 0 else (MEMBER_F64 if method != 3 else MEMBER_I64)
    var out = MemberMatrix(holder[].values.take(rows, width, dtype), rows, width, dtype)
    holder[].distances = _Held()
    holder[].indices = _Held()
    _rows(holder, operation, 0, 0, keys, values, x, out, MemberMatrix())


def _query_method_name(method: Int) -> String:
    if method == 1:
        return String("kneighbors")
    if method == 2:
        return String("radius_neighbors")
    if method == 3:
        return String("predict")
    if method == 4:
        return String("predict_proba")
    return String("score_samples")


def _reference(holder: _HolderPtr, operation: Int, call: _CallPtr) raises:
    """ReferenceShardedNeighbors.kneighbors / predict / predict_proba (bindings/parallel_shard_native_door.mojo
    `_reference_query`): the estimator's own query over row blocks of query_rows_per_shard rows (REFERENCE BLOCKS)."""
    if operation == MEMBER_OP_PREDICT_PROBA and not holder[].classifier:
        raise Error("ValueError: predict_proba requires a KNeighborsClassifier")
    var query = (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == _NB_QUERY_KNEIGHBORS
    var keys = List[String]()
    var values = List[SchemaValue]()
    if query:
        var w = _F64P(unsafe_from_address=call[].params)
        if call[].param_count > 0 and Int(w[0]) > 0:
            keys.append(String("n_neighbors"))
            values.append(_int_key(Int(w[0])))
        if call[].param_count > 1:
            keys.append(String("return_distance"))
            values.append(_bool_key(w[1] != 0.0))
        _rows(holder, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, _NB_QUERY_KNEIGHBORS, keys, values, call[].x,
              call[].dst, call[].y)
        return
    _rows(holder, operation, 0, 0, keys, values, call[].x, call[].dst, MemberMatrix())


def _ivf_search(holder: _HolderPtr, call: _CallPtr) raises:
    """DistributedIVFIndex.search (bindings/parallel_shard_native_door.mojo `_ivf_search`): the index's own search
    (its n_neighbors and n_probes) over row blocks (REFERENCE BLOCKS); distances into dst, ids into the second
    output."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    _rows(holder, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, _NB_QUERY_IVF_SEARCH, keys, values, call[].x, call[].dst,
          call[].y)


def _export(holder: _HolderPtr, call: _CallPtr) raises:
    """A block by name: a query's fields, `last_shards_` (int64 rows [lo, hi, device]) or `n_estimators_` (float64);
    the index walk exports none (a holder is no model to save)."""
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        call[].out_cols = 0
        call[].dst = MemberMatrix()
        return
    var block = call[].block
    if block == PAR_BLOCK_SHARDS:
        var rows = len(holder[].shards) // 3
        call[].dst = MemberMatrix(Int(holder[].shards.unsafe_ptr()), rows, 3, MEMBER_I64)
        return
    if block == PAR_BLOCK_ESTIMATORS:
        holder[].values = _Held()
        var at = holder[].values.take(1, 1, MEMBER_F64)
        _F64P(unsafe_from_address=at)[] = Float64(holder[].estimators)
        call[].dst = MemberMatrix(at, 1, 1, MEMBER_F64)
        return
    if block == PAR_BLOCK_DISTANCES:
        call[].dst = MemberMatrix(Int(holder[].distances.data.unsafe_ptr()), holder[].distances.rows,
                                  holder[].distances.cols, holder[].distances.dtype)
        return
    if block == PAR_BLOCK_INDICES:
        call[].dst = MemberMatrix(Int(holder[].indices.data.unsafe_ptr()), holder[].indices.rows,
                                  holder[].indices.cols, holder[].indices.dtype)
        return
    if block == PAR_BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(holder[].values.data.unsafe_ptr()), holder[].values.rows,
                                  holder[].values.cols, holder[].values.dtype)
        return
    raise Error("ValueError: mojolearn core: " + _kind_name(holder[].kind) + " has no block " + String(block))


def _parallel_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        call[].state = _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    var holder = _holder(call[].state)
    var kind = holder[].kind
    if operation == MEMBER_OP_EXPORT:
        _export(holder, call)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(holder, call)
        return 0
    if operation != MEMBER_OP_PREDICT and operation != MEMBER_OP_PREDICT_PROBA:
        member_unsupported(_kind_name(kind), operation)
    _open_admit(holder)
    if kind == PAR_KIND_FOREST_PREDICTOR:
        _forest_predict(holder, operation, call)
    elif kind == PAR_KIND_QUERIES:
        if operation != MEMBER_OP_PREDICT or (call[].flags & MEMBER_FAMILY_QUERY) == 0 or call[].block != PAR_QUERY_QUERY:
            member_unsupported(_kind_name(kind), operation)
        _query(holder, call)
    elif kind == PAR_KIND_REFERENCE:
        _reference(holder, operation, call)
    else:
        if operation != MEMBER_OP_PREDICT:
            member_unsupported(_kind_name(kind), operation)
        _ivf_search(holder, call)
    return 0


def parallel_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the PARALLEL family (schema `MEMBER_ABI`)."""
    try:
        var word = _parallel_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
