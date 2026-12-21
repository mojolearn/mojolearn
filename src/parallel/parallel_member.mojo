# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PARALLEL MEMBER FAMILY (lane P1b MULTI-GPU-REST, 2026-12-07; lane p1b2 the same day: the memory split, the placed
device copies, the radius rows; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.4 and row P1b of section 7): the four holder
classes of the multi-GPU modules as MEMBERS (core/member_abi.mojo), their drivers in core:

  kind 1  parallel_ensemble.ParallelForestPredictor   a fitted RandomForest / ExtraTrees COPIED at construction (the old
                                                     snapshot); predict / predict_proba run the copy's own predict
                                                     under the device plan bound to the tuple (the old cooperative
                                                     driver `forest_predict`: the parallel_groves pool on the devices,
                                                     ensemble/forest_inference_pool.mojo, reads the plan)
  kind 2  parallel_neighbors.ParallelQueries         a fitted neighbors or KernelDensity estimator HELD (its state kept
                                                     alive: member_state_hold, the old holder's reference); query's row
                                                     blocks of rows_per_shard rows go to the devices, each answered by
                                                     THAT DEVICE'S COPY of the estimator's fit, placed once per fit and
                                                     reused by every later query (core/parallel_drive.mojo THE TWIN
                                                     CACHE: the old holder's resident snapshots); radius_neighbors'
                                                     ragged rows joined as one CSR answer
  kind 3  parallel_neighbors_reference.ReferenceShardedNeighbors
                                                     a fitted brute-force k-NN estimator HELD; THE REFERENCE BLOCKS
                                                     (below): every device holds only ITS blocks of the fitted rows
  kind 4  parallel_ivf.DistributedIVFIndex           a fitted IVFIndex SHARDED at construction (from_index's plan): every
                                                     device holds only ITS contiguous stored rows (THE IVF SHARDS below)

NEW WORDS (core/schema/parallel.json): [0] kind, [1] rows_per_shard / query_rows_per_shard, [2] reference_rows_per_shard
(0: None), [3] the devices' count, then the device indices (count_tail). The ESTIMATOR (the `estimator` value; `index`
for DistributedIVFIndex) is a state handle held in the state's named values (core/member_schema.mojo: a handle is never
packed into NEW words); `parallel_member_attach` reads it once, right after NEW, before the state is minted (the C
construction's hook: WIRING of ~/mojolearn-evidence/briefs-20261207/p1b-RESULT.md) and refuses, in the old doors' words,
everything the old constructors refused.

THE REFERENCE BLOCKS (bindings/parallel_shard_native_door.mojo `_reference_query`, the old driver, in its order): the
fitted rows cut into blocks of reference_rows_per_shard rows (None: an even split over the devices, capped by the int32
cell limit: `reference_width`), block r on device r mod D, each a brute-force NearestNeighbors fitted on its rows ON
ITS DEVICE (the old worker's stored block; here placed ONCE PER FIT of the estimator and reused by every later call,
where the old door stored them once per call: core/parallel_drive.mojo PAR_TWIN_BLOCK). A call: every block answers
min(k, its rows) candidates for every query row block of query_rows_per_shard rows (the devices together), the
candidates merged per query row by the base image's top-k merge (core/array_helpers_run.mojo
`shard_topk_merge_f32_host_run`: (distance bits, global row) order, the old `_merge_candidates`), over row chunks on the
host's workers; predict / predict_proba vote on the merged neighbours with the estimator's own vote (the neighbors
table's `knn_vote_classify_run` / `knn_vote_regress_run` over its targets, the old REFERENCE_VOTE). An index larger
than one GPU fits: no device holds more than its blocks. The answers are the estimator's own.

THE IVF SHARDS (bindings/parallel_shard_native_door.mojo `_ivf_from_index` / `_ivf_search`): at construction the index's
five arrays are exported once and cut by its own plan (ivf/index_arrays_impl.mojo `ivf_shard_plan_host`: min(D, n)
contiguous parts of the stored rows, each part's list offsets and local ids, the global-id map), each part PREPARED on
its device (core/ivf_entry_table.mojo `ivf_index_prepare_call`, the partial form the old worker used), and only the map
and the parts' handles are kept. A search: every part's partial search on its device (together), merged per query row
by (distance, original id) (`ivf_merge_shards_host`, over row chunks on the host's workers), cosine distances finalized
(`ivf_finalize_distances_host`), the candidate counts kept as `n_candidates_`.

OUTPUTS: ParallelQueries.query answers a RESULT (its fields by the method asked: kneighbors `distances` and `indices`,
radius_neighbors `indptr`, `indices` and `distances` (CSR: query i's neighbours are entries indptr[i] .. indptr[i+1]),
predict / predict_proba / score_samples `values`), each an export block of the holder after the call
(PAR_BLOCK_DISTANCES / _INDICES / _VALUES / _INDPTR); the other methods write the caller's dst (and kneighbors' indices
into the member's second output, call.y). `last_shards_` is PAR_BLOCK_SHARDS: int64 rows [lo, hi, device] of the last
call (ReferenceShardedNeighbors: [query start, query end, reference start, reference end, reference bytes, device],
the old diagnostic record's words in its key order).

CARE: once per construction: the admissions, one copy of a snapshot (forest), the IVF plan and its parts' preparation
(one export of the index); once per call: the admissions, the cache lookups (one lock each), the row blocks as views of
the caller's X and dst (no copy), the merges (one pass per query row, over the host's workers), the holder's answers of
a query (one buffer per field). A device's copy of the estimator or of a reference block is made once per fit of the
estimator, never per call. Nothing per row in a serial loop.
State: one heap ParallelHolder per member state (its address is the state word), freed by FREE.
"""
from std.memory import alloc, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import MEMBER_GIL_FREE
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_call_from_spans, member_unsupported,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA,
    MEMBER_CAN_EXPORT, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_F32,
    MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, member_dtype_bytes,
)
from core.sha256 import Sha256
from core.member_host_door import MemberNamed, member_host_outputs, member_host_call, member_host_new_named, member_host_fit
from core.member_schema_state import MemberSchemaRecord, MemberFitKept
from core.member_host_surface import member_host_shape
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ESTIMATOR, SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_REGRESSOR,
)
from core.member_schema_cache import schema_estimator_ref, schema_find_cached
from core.member_state_table import MemberStatePtr, member_state_hold, member_state_unhold, member_state_find_held
from core.member_labels import member_labels_decode_rows, member_labels_decode_columns
from core.member_convert import member_convert
from parallel.parallel_plan_run import plan_indices_admit
from parallel.parallel_shard_common_run import shard_bounds
from parallel.parallel_shard_native_run import (
    reference_algorithm_admit, reference_k_admit, reference_cell_limit, reference_width, reference_block_k,
    reference_merge_admit, reference_block_bytes, shard_features_admit, ivf_parts_count, ivf_part_start, ivf_offsets_admit, ivf_queries_admit,
    ivf_features_admit, ivf_merge_admit, ivf_cosine_finalize,
)
from core.result_store import ResultArray
from core.host_parallel import host_parallelize
from parallel.array_helpers_run import shard_topk_merge_f32_host_run
from ivf.ivf_entry_table import (
    IvfIndexWords, IvfIndexSpans, ivf_index_prepare_call, ivf_index_search_call, ivf_index_release_call,
)
from ivf.index_arrays_impl import ivf_shard_plan_host, ivf_merge_shards_host, ivf_finalize_distances_host
from neighbors.neighbors_knn_run import knn_vote_classify_run, knn_vote_regress_run
from parallel.parallel_drive import (
    ParIntP, ParStrP, par_state, par_class_admit, par_fitted_admit, par_width, par_route_admit,
    par_coop_enter, par_coop_exit, par_twin_fitted, par_twin_free, par_rows_call, par_dispatch, par_unit_enter,
    par_unit_exit, par_errors_raise, par_epoch, par_twin_sweep, par_twin_take, par_twin_put, par_twin_give,
    par_twin_heap, par_csr_starts, PAR_TWIN_BLOCK,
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
#: lane p1b2: radius_neighbors' row starts (int32, n_queries + 1) and DistributedIVFIndex's `n_candidates_` (int32)
comptime PAR_BLOCK_INDPTR = MEMBER_BLOCK_FAMILY + 5
comptime PAR_BLOCK_CANDIDATES = MEMBER_BLOCK_FAMILY + 6
#: lane parity-main G02: DistributedIVFIndex's search words as origin/main's holder mirrored them on the instance
#: (bindings/parallel_shard_native_door.mojo `_ivf_from_index`: n_features_in_, n_neighbors, metric_code_): float64
#: [n_features, n_neighbors, metric code], set once by from_index; and its `devices` (the NEW words' device indices,
#: int64)
comptime PAR_BLOCK_IVF_WORDS = MEMBER_BLOCK_FAMILY + 7
comptime PAR_BLOCK_DEVICES = MEMBER_BLOCK_FAMILY + 8
#: lane rt4r2-trees: ParallelForestPredictor's copied forest, its five model arrays (`_offsets`, `_colid`, `_quesval`,
#: `_left_child`, `_leaves`: core/schema/parallel.json), PAR_BLOCK_FOREST + k the copy's own export of
#: MEMBER_BLOCK_FAMILY + k (core/forest_member_run.mojo `_export`: a view of the copy's words, no copy), by name only,
#: so the core's digest (core/member_digest.mojo) hashes the trees the holder predicts with. One export per read.
comptime PAR_BLOCK_FOREST = MEMBER_BLOCK_FAMILY + 9
#: lane rt4r2-rest (2026-12-08): DistributedIVFIndex's `_index_sha256`, the SHA-256 of the source index's five arrays
#: (computed on the first ask and kept: `_ivf_index_sha`, audit2-trees), MEMBER_U8 1 x 65 (64 hex digits, NUL-ended), by name only, so the
#: core's digest (core/member_digest.mojo) hashes the index content the searches answer from. Refused for other kinds.
#: FAMILY + 14: PAR_BLOCK_FOREST .. PAR_BLOCK_FOREST + 4 hold FAMILY + 9 .. + 13.
comptime PAR_BLOCK_INDEX_SHA = MEMBER_BLOCK_FAMILY + 14

#: ParallelQueries.query (core/schema/parallel.json: op PREDICT, query PAR_QUERY_QUERY); its option words: [0] the
#: method code (0 the estimator's first method, 1 kneighbors, 2 radius_neighbors, 3 predict, 4 predict_proba,
#: 5 score_samples), [1] n_neighbors (-1: None), [2] return_distance, [3] radius (-1: None), [4] sort_results
comptime PAR_QUERY_QUERY = 1
#: the neighbors members' kneighbors and radius_neighbors queries and the IVF index's search query
#: (core/schema/neighbors.json: kneighbors query 1, radius_neighbors query 8, IVFIndex search query 5)
comptime _NB_QUERY_KNEIGHBORS = 1
comptime _NB_QUERY_RADIUS = 8
comptime _NB_QUERY_IVF_SEARCH = 5
#: the k-NN member's fitted blocks (core/neighbors_member.mojo "Fitted-state blocks"): the points, the targets
comptime _NB_BLOCK_POINTS = MEMBER_BLOCK_FAMILY
comptime _NB_BLOCK_TARGETS = MEMBER_BLOCK_FAMILY + 1
#: the IVFIndex member form's fitted blocks (cluster/ann_member_form.mojo ANN_BLOCK_*: FAMILY + offset)
comptime _IVF_BLOCK_CENTERS = MEMBER_BLOCK_FAMILY
comptime _IVF_BLOCK_OFFSETS = MEMBER_BLOCK_FAMILY + 1
comptime _IVF_BLOCK_INDICES = MEMBER_BLOCK_FAMILY + 2
comptime _IVF_BLOCK_NORMS = MEMBER_BLOCK_FAMILY + 8
comptime _IVF_BLOCK_LIST_DATA = MEMBER_BLOCK_FAMILY + 13
#: query rows per merge task (the host's workers take the chunks)
comptime _MERGE_ROWS = 256

comptime _CAPABILITIES = MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_EXPORT

comptime _QUERY_CLASS_TEXT = "TypeError: parallel queries require an exact neighbors or KernelDensity estimator"
comptime _REFERENCE_CLASS_TEXT = "TypeError: reference shards require a brute-force KNN estimator"
comptime _FOREST_CLASS_TEXT = "TypeError: ParallelForestPredictor requires a mojolearn RandomForest or ExtraTrees estimator"
comptime _IVF_CLASS_TEXT = "TypeError: from_index requires a fitted mojolearn IVFIndex"

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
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
    var snapshot: Int    # a heap MemberNamed (forest predictor): the copy, 0 none
    var closed: Bool
    var classifier: Bool
    var estimators: Int
    var shards: List[Int64]
    var shard_cols: Int
    var distances: _Held
    var indices: _Held
    var values: _Held
    var indptr: _Held
    # THE IVF SHARDS (kind 4): the source's plan (its IVF table: route.third), one prepared handle per part and the
    # part's device, rows and first stored row, the global-id map (int32, n), the search words
    var ivf_plan: MemberPlan
    var part_handles: List[Int]
    var part_devices: List[Int]
    var part_rows: List[Int]
    var part_starts: List[Int]
    var id_map: List[Int32]
    var n_features: Int
    var n_lists: Int
    var metric: Int
    var k: Int
    var n_probes: Int
    var ivf_words: List[Float64]  # PAR_BLOCK_IVF_WORDS: [n_features, n_neighbors, metric], set by from_index
    # PAR_BLOCK_INDEX_SHA (lane rt4r2-rest): the source index's SHA-256, 64 hex digits NUL-ended in U8 words; empty
    # until its first ask (audit2-trees: `_ivf_index_sha`, no longer hashed by every from_index); freed with the holder
    var index_sha: List[UInt64]
    # the source index that hash is taken from (audit2-trees): its C handle and its fit epoch at from_index, so the
    # first ask hashes the content the parts were built from. `sha_held`: from_index HOLDS the source state (core
    # member_state_hold, the nested-state hold: a reference, no copy) until the hash is stored or this holder is freed,
    # so a caller's free of the source is deferred and the first ask still reads it. `sha_epoch` -2: the source was
    # refitted before the first ask (refused in words; the hold let go)
    var sha_source: Int
    var sha_epoch: Int
    var sha_held: Bool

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
        self.shard_cols = 3
        self.distances = _Held()
        self.indices = _Held()
        self.values = _Held()
        self.indptr = _Held()
        self.ivf_plan = MemberPlan()
        self.part_handles = List[Int]()
        self.part_devices = List[Int]()
        self.part_rows = List[Int]()
        self.part_starts = List[Int]()
        self.id_map = List[Int32]()
        self.n_features = 0
        self.n_lists = 0
        self.metric = 0
        self.k = 0
        self.n_probes = 0
        self.ivf_words = List[Float64]()
        self.index_sha = List[UInt64]()
        self.sha_source = 0
        self.sha_epoch = -1
        self.sha_held = False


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


def _param(entry: MemberStatePtr, key: String) -> SchemaValue:
    """The wrapped estimator's value of parameter `key` (get_params()[key]: given, else its schema default; NONE when
    neither). A scan of its few named values, once per read."""
    ref record = entry[].record
    for i in range(len(record.keys)):  # small-loop(the wrapped estimator's named values)
        if record.keys[i] == key:
            return record.values[i].copy()
    if record.named():
        try:
            ref e = schema_estimator_ref(record.index)[]
            for j in range(len(e.params)):  # small-loop(the estimator's parameters)
                if e.params[j].name == key:
                    return e.params[j].default_value.copy()
        except:
            pass
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _text_value(entry: MemberStatePtr, key: String, default: String) -> String:
    var v = _param(entry, key)
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.copy()
    return default.copy()


def _int_value(entry: MemberStatePtr, key: String, default: Int) -> Int:
    var v = _param(entry, key)
    if v.kind == SCHEMA_VALUE_INT:
        return Int(v.integer)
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
    bindings/parallel_shard_native_door.mojo `_holder_init` and `_ivf_from_index`), then copied (a snapshot), held, or
    sharded over the devices (DistributedIVFIndex). `record` is the new state's: the snapshot's classes and fitted
    shape are kept there (classes_, n_features_in_)."""
    var holder = _holder(state)
    var kind = holder[].kind
    if kind == PAR_KIND_IVF:
        var handle = _value_handle(values, keys, "index")
        var entry = par_state(handle, String(_IVF_CLASS_TEXT))
        var ivf: List[String] = [String("IVFIndex")]
        par_class_admit(entry, ivf, String(_IVF_CLASS_TEXT))
        par_fitted_admit(entry, "ValueError: from_index requires a fitted index")
        # fast-kernels (2026-12-07): no mode refusal; each part is prepared and searched by the index's own route in
        # this library's mode, and the parts' candidates merge exactly by (distance, id) (`_ivf_merge`).
        plan_indices_admit(holder[].devices)
        par_route_admit(holder[].devices, "DistributedIVFIndex", False)
        _ivf_shard(holder, entry)
        _ivf_sha_let_go(holder)  # an earlier attach's hold, if any (once)
        holder[].index_sha = List[UInt64]()
        holder[].sha_source = handle  # audit2-trees: `_index_sha256` is hashed on its first ask (`_ivf_index_sha`)
        holder[].sha_epoch = entry[].record.fit_epoch
        member_state_hold(handle)  # the source stays readable until the hash is stored (`_ivf_sha_let_go`) or FREE
        holder[].sha_held = True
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
        # fast-kernels (2026-12-07): no mode refusal; the snapshot's own predict under the plan, whose groves pool
        # (ensemble/forest_inference_pool.mojo) runs in a fast library since fast-refusals.
        if _text_value(entry, "inference_engine", "sequential") != "parallel_groves":
            raise Error("ValueError: ParallelForestPredictor requires inference_engine='parallel_groves'")
        plan_indices_admit(holder[].devices)
        if len(holder[].devices) > 64:
            raise Error("ValueError: ParallelForestPredictor supports at most 64 devices")
        holder[].classifier = entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER
        holder[].estimators = _int_value(entry, "n_estimators", 100)
        _keep_snapshot(holder, entry)
        record.labels = entry[].record.labels.copy()
        # lane w73-parallel-shape (GPU job nvc1-0003, parity_a tail4 row 22: n_features_in_ refused "no fitted-shape
        # reading for the Parallel member family"): the Forest family reads its shape from its own SCALARS
        # (core/member_host_surface.mojo `member_host_shape`; `member_host_shape_from_fit` False), so the door keeps
        # none on the source's record and copying `record.fitted_shape` left this (from-fit) holder with none. Read the
        # source's own shape, [features, outputs, classes], and keep it. One export view, once per construction
        var source_shape = member_host_shape(entry[].plan, entry[].state, entry[].record.mask, entry[].record.kind,
                                             entry[].record.fitted_shape)
        var kept = List[Int](length=3, fill=0)
        for k in range(3):  # small-loop(the three fitted-shape entries)
            kept[k] = source_shape[k]
        record.fitted_shape = kept^
        record.fitted = True
        return
    if kind == PAR_KIND_QUERIES:
        var entry = par_state(handle, String(_QUERY_CLASS_TEXT))
        # (w520-s2: RadiusNeighbors was merged into NearestNeighbors, plan P10: its radius_neighbors is NearestNeighbors')
        var queried: List[String] = [String("NearestNeighbors"),
                                     String("KNeighborsClassifier"), String("KNeighborsRegressor"),
                                     String("KernelDensity")]
        par_class_admit(entry, queried, String(_QUERY_CLASS_TEXT))
        # fast-refusals (2026-12-07): no mode refusal; ParallelQueries answers each block of query rows with the
        # source estimator's own query in this library's mode, and a row's answer is its own (was par_identical_admit
        # "parallel neighbors require IDENTICAL numeric mode", fast only). fast-kernels: the IVF, forest and reference holders too.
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
    # fast-kernels (2026-12-07): no mode refusal; each reference block answers with the estimator's own kneighbors in
    # this library's mode and `_topk_merge` merges by (distance bits, global row), exactly as in identical.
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
    _ivf_release(holder)
    if holder[].source != 0:
        member_state_unhold(holder[].source)
        holder[].source = 0
    _ivf_sha_let_go(holder)  # audit2-trees: a source still held for an un-asked `_index_sha256`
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
        if holder[].kind == PAR_KIND_IVF:
            raise Error("RuntimeError: distributed IVF index is closed")
        raise Error("RuntimeError: " + _kind_name(holder[].kind) + " is closed")
    if holder[].kind == PAR_KIND_FOREST_PREDICTOR:
        if holder[].snapshot == 0:
            raise Error("RuntimeError: " + _kind_name(holder[].kind) + " is not initialized")
    elif holder[].kind == PAR_KIND_IVF:
        if len(holder[].part_handles) == 0:
            raise Error("RuntimeError: " + _kind_name(holder[].kind) + " is not initialized")
    elif holder[].source == 0:
        raise Error("RuntimeError: " + _kind_name(holder[].kind) + " is not initialized")


def _shards_keep(holder: _HolderPtr, shards: List[Int], cols: Int):
    holder[].shards = List[Int64](capacity=len(shards))
    for i in range(len(shards)):  # small-loop(the call's block records)
        holder[].shards.append(Int64(shards[i]))
    holder[].shard_cols = cols


def _outputs(holder: _HolderPtr, call: _CallPtr) raises:
    """MEMBER_OP_OUTPUTS of the wrapped estimator, its answer handed back (the holder's answers are the estimator's)."""
    var plan = MemberPlan()
    var state = 0
    if holder[].snapshot != 0:
        var kept = _NamedPtr(unsafe_from_address=holder[].snapshot)
        plan = kept[].plan.copy()
        state = kept[].state
    elif holder[].kind == PAR_KIND_IVF:
        # the IVF search's own answer: distances float32 n_queries x k (the indices, the second output, take the same
        # shape), k the holder's n_neighbors as `_ivf_search` reads it. The rows are the queries' (as IVFPQIndex.search
        # answers them, cluster/neighbors_member.mojo NB_QUERY_IVF_SEARCH): the core sizes a query only from the rows
        # its member answers (core/member_host_door.mojo `member_host_call_result`), and without them every search
        # with no dsts was refused "DistributedIVFIndex.search's output is not sized by the core" (AMD core verify
        # 2026-12-17: DistributedIVFIndex.from_index, identity.ivf-distributed). Once per sizing call
        call[].dst.rows = call[].x.rows
        call[].out_cols = holder[].k
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return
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
          x: MemberMatrix, dst: MemberMatrix, second: MemberMatrix, results: Bool,
          mut block_results: List[List[ResultArray]]) raises:
    """The row-block form over the held estimator (core/parallel_drive.mojo `par_rows_call`): each device's twin of
    its fit, placed once per fit; `last_shards_` kept."""
    var shards = List[Int]()
    var entry = _source(holder)
    par_rows_call(entry, holder[].source, holder[].devices, operation, flags, block, keys, values, x.data, x.rows,
                  x.cols, x.dtype, dst, second, holder[].width, results, shards, block_results)
    _shards_keep(holder, shards, 3)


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
    var radius = -1.0
    var sort_results = False
    if call[].params != 0:
        var w = _F64P(unsafe_from_address=call[].params)
        if call[].param_count > 0:
            method = Int(w[0])
        if call[].param_count > 1:
            k_given = Int(w[1])
        if call[].param_count > 2:
            return_distance = w[2] != 0.0
        if call[].param_count > 3:
            radius = w[3]
        if call[].param_count > 4:
            sort_results = w[4] != 0.0
    if method == 0:
        # the first method the estimator answers (the old `_METHODS` table's order)
        if name == "KernelDensity":
            method = 5
        else:
            method = 1
    # (w520-s2, plan P10: radius_neighbors is NearestNeighbors' query, RadiusNeighbors being merged into it)
    var allowed = (method == 1 and name != "KernelDensity") or (
        method == 2 and name == "NearestNeighbors") or (
        method == 3 and (name == "KNeighborsClassifier" or name == "KNeighborsRegressor")) or (
        method == 4 and name == "KNeighborsClassifier") or (method == 5 and name == "KernelDensity")
    if not allowed:
        raise Error("ValueError: unsupported parallel query method: " + _query_method_name(method))
    var x = call[].x
    if not x.given():
        # lane parity-large-a (G02, origin/main bindings/parallel_shard_native_door.mojo:1307-1310 `_parallel_queries`):
        # X=None with radius_neighbors queries the estimator's fitted rows, handed to every block as an explicit X (the
        # old door's `source = index`; no row leaves itself out, as the old per-block call had X given). A view of the
        # fitted points block, valid while the holder holds the state; once per query, no copy
        if method != 2:
            raise Error("TypeError: mojolearn core: ParallelQueries.query takes X for method '"
                        + _query_method_name(method) + "' (X=None queries the fitted rows for radius_neighbors only)")
        x = _export_named(entry, _NB_BLOCK_POINTS)
        if not x.given() or x.dtype != MEMBER_F32:
            raise Error("ValueError: fit the estimator before querying")
    var rows = x.rows
    var keys = List[String]()
    var values = List[SchemaValue]()
    var none = List[List[ResultArray]]()
    if method == 1:
        var k = k_given if k_given > 0 else _int_value(entry, "n_neighbors", 5)
        if k_given > 0:
            keys.append(String("n_neighbors"))
            values.append(_int_key(k_given))
        keys.append(String("return_distance"))
        values.append(_bool_key(return_distance))
        # return_distance=False: no distances buffer (the answer holds none: the method's "when" output), so each
        # block's own kneighbors keeps them off the host on a device column (cluster/neighbors_member.mojo)
        var distances = MemberMatrix()
        if return_distance:
            distances = MemberMatrix(holder[].distances.take(rows, k, MEMBER_F32), rows, k, MEMBER_F32)
        else:
            holder[].distances = _Held()
        var indices = MemberMatrix(holder[].indices.take(rows, k, MEMBER_I64), rows, k, MEMBER_I64)
        holder[].values = _Held()
        holder[].indptr = _Held()
        _rows(holder, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, _NB_QUERY_KNEIGHBORS, keys, values, x, distances,
              indices, False, none)
        return
    if method == 2:
        _radius_query(holder, x, radius, return_distance, sort_results)
        return
    var operation = MEMBER_OP_PREDICT if method == 3 else (MEMBER_OP_PREDICT_PROBA if method == 4
                                                           else MEMBER_OP_SCORE_SAMPLES)
    var answer = member_host_outputs(entry[].plan, entry[].record, entry[].state, operation, x.cols, 0, rows)
    var width = answer[0] if answer[0] > 0 else 1
    var dtype = answer[1] if answer[1] >= 0 else (MEMBER_F64 if method != 3 else MEMBER_I64)
    var out = MemberMatrix(holder[].values.take(rows, width, dtype), rows, width, dtype)
    holder[].distances = _Held()
    holder[].indices = _Held()
    holder[].indptr = _Held()
    _rows(holder, operation, 0, 0, keys, values, x, out, MemberMatrix(), False, none)


def _radius_query(holder: _HolderPtr, x: MemberMatrix, radius: Float64, return_distance: Bool,
                  sort_results: Bool) raises:
    """radius_neighbors over row blocks (lane p1b2; was refused): every block answers the estimator's own CSR rows on
    its device's twin, then the blocks are JOINED in input order as the old holder joined them (`_join(..., ragged)`:
    the ragged rows chained): `indptr` the blocks' row starts each shifted by the entries before the block,
    `indices` / `distances` the blocks' entries end to end. One copy of each block's entries (the join)."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    if radius >= 0.0:
        keys.append(String("radius"))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, radius, String("")))
    keys.append(String("return_distance"))
    values.append(_bool_key(return_distance))
    keys.append(String("sort_results"))
    values.append(_bool_key(sort_results))
    var blocks = List[List[ResultArray]]()
    _rows(holder, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, _NB_QUERY_RADIUS, keys, values, x, MemberMatrix(),
          MemberMatrix(), True, blocks)
    var rows = x.rows
    var total = 0
    for r in range(len(blocks)):  # driver-loop: over the row blocks (their entry counts)
        total += len(blocks[r][_field_at(blocks[r], "indices")].data) // 8
    var indptr = _I32P(unsafe_from_address=holder[].indptr.take(1, rows + 1, MEMBER_I32))
    var ids = _I64P(unsafe_from_address=holder[].indices.take(1, max(total, 0), MEMBER_I64))
    # return_distance=False: the blocks' RESULTs hold no distances (the method's "when" output) and neither does this
    # answer (ParallelQueries.query's own "when"): nothing joined, nothing held
    # (an address, not a pointer: a Pointer cannot be null, and the first compile of this refused the null one)
    var dist_at = 0
    if return_distance:
        dist_at = holder[].distances.take(1, max(total, 0), MEMBER_F32)
    else:
        holder[].distances = _Held()
    holder[].values = _Held()
    var row = 0
    var at = 0
    indptr[0] = 0
    for r in range(len(blocks)):  # driver-loop: over the row blocks, in input order (the old join)
        var starts_at = Int(blocks[r][_field_at(blocks[r], "indptr")].data.unsafe_ptr())
        var n_rows = len(blocks[r][_field_at(blocks[r], "indptr")].data) // 4 - 1
        var ids_from = Int(blocks[r][_field_at(blocks[r], "indices")].data.unsafe_ptr())
        var count = len(blocks[r][_field_at(blocks[r], "indices")].data) // 8
        var which = _field_at(blocks[r], "distances") if return_distance else -1
        par_csr_starts(Int(indptr), row, at, starts_at, n_rows)
        if count > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(ids) + 8 * at), src=_U8P(unsafe_from_address=ids_from),
                          count=8 * count)
            if which >= 0 and len(blocks[r][which].data) // 4 == count:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dist_at + 4 * at),
                              src=_U8P(unsafe_from_address=Int(blocks[r][which].data.unsafe_ptr())), count=4 * count)
        row += n_rows
        at += count
    if row != rows:
        raise Error("RuntimeError: mojolearn core: the radius blocks answered " + String(row) + " rows of " + String(rows))
    _ = len(blocks)


def _field_at(fields: List[ResultArray], name: StaticString) raises -> Int:
    """The index of a block's RESULT field by name (the member's radius_neighbors outputs)."""
    for i in range(len(fields)):  # small-loop(a block's few fields)
        if fields[i].name == name:
            return i
    raise Error("RuntimeError: mojolearn core: a radius block answered no field '" + String(name) + "'")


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


# ------------------------------------------------------------ THE REFERENCE BLOCKS (kind 3)


def _export_named(entry: MemberStatePtr, block: Int) raises -> MemberMatrix:
    """A fitted block of the wrapped state by name (a view valid until its next fit, import or free: the holder holds
    the state, and every device copy made from it is keyed by its fit epoch)."""
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.block = block
    ask.flags = 0
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
    return ask.dst


def _block_values(entry: MemberStatePtr, k: Int, mut keys: List[String], mut values: List[SchemaValue]):
    """A reference block's NearestNeighbors construction, the old door's params: n_neighbors k, the estimator's metric,
    p and query_tile (its effective values: given or default), algorithm 'brute'."""
    keys.append(String("n_neighbors"))
    values.append(_int_key(k))
    var names: List[String] = [String("metric"), String("p"), String("query_tile")]
    for i in range(len(names)):  # small-loop(the three carried parameters)
        var v = _param(entry, names[i])
        if v.kind != SCHEMA_VALUE_NONE:
            keys.append(names[i].copy())
            values.append(v^)
    keys.append(String("algorithm"))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("brute")))


def _reference(holder: _HolderPtr, operation: Int, call: _CallPtr) raises:
    """ReferenceShardedNeighbors.kneighbors / predict / predict_proba (bindings/parallel_shard_native_door.mojo
    `_reference_query`, in its order): the class's method, fitted, the features, k, return_distance, the reference
    width; then THE REFERENCE BLOCKS (module note)."""
    var entry = _source(holder)
    var name = entry[].record.name.copy()
    var query = (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == _NB_QUERY_KNEIGHBORS
    if not query:
        if name != "KNeighborsClassifier" and name != "KNeighborsRegressor":
            raise Error("TypeError: prediction requires a classifier or regressor")
        if operation == MEMBER_OP_PREDICT_PROBA and name != "KNeighborsClassifier":
            raise Error("TypeError: predict_proba requires a classifier")
    var points = _export_named(entry, _NB_BLOCK_POINTS)
    var n = points.rows
    var d = points.cols
    var x = call[].x
    shard_features_admit(x.cols, d)
    var k = _int_value(entry, "n_neighbors", 5)
    var return_distance = True
    if query and call[].params != 0:
        var w = _F64P(unsafe_from_address=call[].params)
        if call[].param_count > 0 and Int(w[0]) > 0:
            k = Int(w[0])
        if call[].param_count > 1:
            return_distance = w[1] != 0.0
    reference_k_admit(True, k, n)
    _ = return_distance  # the merged distances are written whenever the caller gave their buffer
    var cell_limit = reference_cell_limit(n, d)
    var n_dev = len(holder[].devices)
    var width = reference_width(cell_limit, n, n_dev, holder[].ref_width != 0, holder[].ref_width)
    var ranges = shard_bounds(n, width, "")
    var n_ranges = len(ranges) // 2
    var rows = x.rows
    var step = holder[].width
    # every block's candidates for every query row: block r is min(k, its rows) wide
    var widths = List[Int](capacity=n_ranges)
    var cand_d = List[List[Float32]](capacity=n_ranges)
    var cand_i = List[List[Int64]](capacity=n_ranges)
    var k_block = k
    for r in range(n_ranges):  # driver-loop: one candidate buffer pair per reference block
        var kb = reference_block_k(k, ranges[2 * r], ranges[2 * r + 1])
        widths.append(kb)
        k_block = min(k_block, kb)
        cand_d.append(List[Float32](length=max(rows * kb, 1), fill=Float32(0.0)))
        cand_i.append(List[Int64](length=max(rows * kb, 1), fill=Int64(0)))
    par_twin_sweep()
    var epoch = par_epoch(entry)
    var keys = List[String]()
    var values = List[SchemaValue]()
    # rt4 (2026-12-08): the blocks' construction n_neighbors is the narrowest block's width (every query passes its own
    # block's kb, so it is never read for a result): a last block with fewer rows than k (12 rows in blocks of 5: 5, 5,
    # 2) was refused by the NearestNeighbors fit's n_neighbors <= n_samples_fit check ("must be in [1, 2], got 3"),
    # which the old door's Python NearestNeighbors fit did not make. Once per call, in the loop already there
    _block_values(entry, k_block, keys, values)
    var errors = List[String](length=n_dev, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var widths_at = Int(widths.unsafe_ptr())
    var cand_d_at = Int(cand_d.unsafe_ptr())
    var cand_i_at = Int(cand_i.unsafe_ptr())
    var devices_at = Int(holder[].devices.unsafe_ptr())
    var keys_at = Int(MutPointer(to=keys))
    var values_at = Int(MutPointer(to=values))
    var nn_index = schema_find_cached(String("NearestNeighbors"))
    if nn_index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'NearestNeighbors' in this library's schema")
    var source = holder[].source
    var points_data = points.data
    var x_data = x.data

    def _unit(dev: Int) {imm errors_at, imm ranges_at, imm widths_at, imm cand_d_at, imm cand_i_at, imm devices_at,
                         imm keys_at, imm values_at, imm nn_index, imm source, imm epoch, imm n_dev, imm n_ranges,
                         imm points_data, imm d, imm x_data, imm rows, imm step}:
        try:
            if dev >= n_ranges:
                return  # block r is device r mod D's: a device past the last block has none
            var device = ParIntP(unsafe_from_address=devices_at)[dev]
            var b = ParIntP(unsafe_from_address=ranges_at)
            ref keys_u = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=keys_at)[]
            ref values_u = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=values_at)[]
            par_unit_enter(device)
            try:
                for r in range(dev, n_ranges, n_dev):  # driver-loop: over this device's reference blocks
                    var lo = b[2 * r]
                    var hi = b[2 * r + 1]
                    var kb = ParIntP(unsafe_from_address=widths_at)[r]
                    # THE DEVICE'S BLOCK: placed once per fit of the estimator (module note)
                    var cached = True
                    var at = par_twin_take(source, epoch, device, PAR_TWIN_BLOCK, lo, hi)
                    if at == 0:
                        var made = member_host_new_named(nn_index, keys_u, values_u)
                        var fit = MemberCall(made.plan.route, made.state)
                        fit.x = MemberMatrix(points_data + lo * d * 4, hi - lo, d, MEMBER_F32)
                        fit.flags = 0
                        var kept = MemberFitKept()
                        try:
                            member_host_fit(made.plan, made.record, fit, List[String](), List[SchemaValue](), kept)
                        except fit_error:
                            par_twin_free(made)
                            raise fit_error^
                        made.record.keep_fit(kept)
                        made.record.fitted = True
                        at = par_twin_heap(made^)
                        cached = par_twin_put(source, epoch, device, PAR_TWIN_BLOCK, lo, hi, at)
                    try:
                        ref twin = _NamedPtr(unsafe_from_address=at)[]
                        var qkeys: List[String] = [String("n_neighbors"), String("return_distance")]
                        var qvalues = List[SchemaValue]()
                        qvalues.append(_int_key(kb))
                        qvalues.append(_bool_key(True))
                        var dist_at = Int((MutPointer[List[Float32], MutUntrackedOrigin](
                            unsafe_from_address=cand_d_at) + r)[].unsafe_ptr())
                        var ids_at = Int((MutPointer[List[Int64], MutUntrackedOrigin](
                            unsafe_from_address=cand_i_at) + r)[].unsafe_ptr())
                        var first = 0
                        while first < rows:  # driver-loop: over the query row blocks (query_rows_per_shard)
                            var end = min(rows, first + step)
                            var q = MemberCall(twin.plan.route, twin.state)
                            q.x = MemberMatrix(x_data + first * d * 4, end - first, d, MEMBER_F32)
                            q.dst = MemberMatrix(dist_at + first * kb * 4, end - first, kb, MEMBER_F32)
                            q.flags = MEMBER_FAMILY_QUERY
                            q.block = _NB_QUERY_KNEIGHBORS
                            var extra = List[ResultArray]()
                            member_host_call(twin.plan, twin.record, MEMBER_OP_PREDICT, q, qkeys, qvalues,
                                             MemberMatrix(ids_at + first * kb * 8, end - first, kb, MEMBER_I64), extra)
                            first = end
                    finally:
                        par_twin_give(at, cached)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at) + dev)[] = String(error)

    par_dispatch(_unit, n_dev)
    _ = len(ranges)  # read through their addresses by the units: alive past the dispatch
    _ = len(widths)
    _ = len(keys)
    _ = len(values)
    par_errors_raise(errors)
    # the merged neighbours: float32 distance bits and uint32 global rows, rows x k
    var merged_d = List[UInt32](length=max(rows * k, 1), fill=UInt32(0))
    var merged_i = List[UInt32](length=max(rows * k, 1), fill=UInt32(0))
    _topk_merge(cand_d, cand_i, ranges, widths, rows, k, Int(merged_d.unsafe_ptr()), Int(merged_i.unsafe_ptr()))
    _ = len(cand_d)
    _ = len(cand_i)
    # last_shards_: one record per (query block, reference block), the old diagnostic's words
    var shards = List[Int]()
    var first = 0
    while first < rows:  # driver-loop: over the query row blocks (their records)
        var end = min(rows, first + step)
        for r in range(n_ranges):  # driver-loop: over the reference blocks
            shards.append(first)
            shards.append(end)
            shards.append(ranges[2 * r])
            shards.append(ranges[2 * r + 1])
            # lane parity-main G02: the old record's reference_bytes word (bindings/parallel_shard_native_door.mojo
            # :1133, origin/main), before the device, as that record ordered its keys
            shards.append(reference_block_bytes(ranges[2 * r], ranges[2 * r + 1], d))
            shards.append(holder[].devices[r % n_dev])
        first = end
    _shards_keep(holder, shards, 6)
    if query:
        _kneighbors_out(call, merged_d, merged_i, rows, k)
        return
    _vote(entry, operation, call, merged_d, merged_i, rows, k, n)


def _topk_merge(cand_d: List[List[Float32]], cand_i: List[List[Int64]], ranges: List[Int], widths: List[Int],
                rows: Int, k: Int, od: Int, oi: Int) raises:
    """Every query row's k nearest among the blocks' candidates (the base image's `shard_topk_merge_f32`: the
    (distance bits, global row) order, refusing a local id outside its block and a row with fewer than k), over chunks
    of _MERGE_ROWS query rows on the host's workers: each chunk its own table of the blocks' five words (addresses
    moved to the chunk's first row). One pass per query row."""
    var count = len(widths)
    var tasks = (rows + _MERGE_ROWS - 1) // _MERGE_ROWS
    if tasks < 1:
        return
    var status = List[Int](length=tasks, fill=0)
    var status_at = Int(status.unsafe_ptr())
    var d_at = Int(cand_d.unsafe_ptr())
    var i_at = Int(cand_i.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var widths_at = Int(widths.unsafe_ptr())

    def _chunk(t: Int) {imm status_at, imm d_at, imm i_at, imm ranges_at, imm widths_at, imm count, imm rows, imm k,
                        imm od, imm oi}:
        var lo = t * _MERGE_ROWS
        var hi = min(rows, lo + _MERGE_ROWS)
        var table = List[Int64](length=5 * count, fill=Int64(0))
        var b = ParIntP(unsafe_from_address=ranges_at)
        var w = ParIntP(unsafe_from_address=widths_at)
        for r in range(count):  # small-loop(the reference blocks: a few)
            var kb = w[r]
            table[5 * r] = Int64(Int((MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=d_at)
                                      + r)[].unsafe_ptr()) + lo * kb * 4)
            table[5 * r + 1] = Int64(Int((MutPointer[List[Int64], MutUntrackedOrigin](unsafe_from_address=i_at)
                                          + r)[].unsafe_ptr()) + lo * kb * 8)
            table[5 * r + 2] = Int64(b[2 * r])
            table[5 * r + 3] = Int64(b[2 * r + 1])
            table[5 * r + 4] = Int64(kb)
        var rc = 0
        try:
            rc = shard_topk_merge_f32_host_run(Int(table.unsafe_ptr()), count, hi - lo, k, od + lo * k * 4,
                                               oi + lo * k * 4)
        except:
            rc = 3
        _ = len(table)
        (ParIntP(unsafe_from_address=status_at) + t)[] = rc

    host_parallelize(_chunk, tasks)
    for t in range(tasks):  # driver-loop: over the merge chunks' outcomes
        if status[t] == 3:
            raise Error("RuntimeError: mojolearn core: the reference blocks' top-k merge was refused")
        reference_merge_admit(status[t])


def _kneighbors_out(call: _CallPtr, merged_d: List[UInt32], merged_i: List[UInt32], rows: Int, k: Int) raises:
    """kneighbors' answer: the merged distances (their float32 bits) into the caller's dst, the global rows widened
    into the second output (int64, or int32 as asked). One pass."""
    var dst = call[].dst
    if dst.given():
        if not dst.dense_host(MEMBER_F32) or dst.rows != rows or dst.cols != k:
            raise Error("ValueError: kneighbors writes its distances as float32 n_queries x n_neighbors")
        unsafe_memcpy(dest=_U8P(unsafe_from_address=dst.data), src=_U8P(unsafe_from_address=Int(merged_d.unsafe_ptr())),
                      count=4 * rows * k)
    var ids = call[].y
    if ids.given():
        if ids.rows != rows or ids.cols != k:
            raise Error("ValueError: kneighbors writes its indices as n_queries x n_neighbors")
        member_convert(Int(merged_i.unsafe_ptr()), MEMBER_I32, k, ids.data, ids.dtype, rows, k, False)
    _ = len(merged_d)
    _ = len(merged_i)


def _vote(entry: MemberStatePtr, operation: Int, call: _CallPtr, merged_d: List[UInt32], merged_i: List[UInt32],
          rows: Int, k: Int, n: Int) raises:
    """predict / predict_proba on the merged neighbours: the estimator's own vote (the neighbors table of its route,
    neighbors/neighbors_knn_run.mojo `knn_vote_classify_run` / `knn_vote_regress_run`: the old REFERENCE_VOTE), its
    targets the state's (block FAMILY+1, outputs x rows), its weights word its NEW word 4; a classifier's codes decoded
    to its labels as its own predict decodes them. One vote call."""
    var targets = _export_named(entry, _NB_BLOCK_TARGETS)
    var outputs = max(targets.rows, 1)
    var weights = Int(entry[].plan.params[4]) if len(entry[].plan.params) > 4 else 0
    var vote_entry = entry[].plan.route.entry.call
    var dist_at = Int(merged_d.unsafe_ptr())
    var ids_at = Int(merged_i.unsafe_ptr())
    var dst = call[].dst
    if entry[].record.role == SCHEMA_ESTIMATOR_REGRESSOR:
        var held = List[Float32](length=max(rows * outputs, 1), fill=Float32(0.0))
        knn_vote_regress_run(vote_entry, dist_at, ids_at, targets.data, Int(held.unsafe_ptr()), n, rows, k, outputs,
                             weights)
        member_convert(Int(held.unsafe_ptr()), MEMBER_F32, outputs, dst.data, dst.dtype, rows, outputs, False)
        _ = len(held)
        _ = len(merged_d)
        _ = len(merged_i)
        return
    ref labels = entry[].record.labels
    var counts = List[Int]()
    if len(labels) > 0:
        for o in range(len(labels)):  # small-loop(the outputs' class sets)
            counts.append(labels[o].count())
    elif len(entry[].plan.class_counts) > 0:
        counts = entry[].plan.class_counts.copy()
    else:
        # audit fix-trees-meta I (smoke 193a89cbe1 psd-reference-proba, ReferenceShardedNeighbors: "precomputed
        # neighbors: class counts must be positive"): a classifier fitted on class codes keeps no labels and its plan
        # no class count (the plan is the construction's); the count its last fit saw is the record's fitted shape
        # [features, outputs, classes]. Once per call
        var kept = entry[].plan.classes
        if kept < 1 and len(entry[].record.fitted_shape) >= 3:
            kept = entry[].record.fitted_shape[2]
        counts.append(kept)
    var total = 0
    for o in range(len(counts)):  # small-loop(the outputs)
        total += counts[o]
    var codes = List[Int32](length=max(rows * outputs, 1), fill=Int32(0))
    var proba = List[Float32](length=max(rows * total, 1), fill=Float32(0.0))
    var uniq = List[Int32](length=max(total, 1), fill=Int32(0))
    knn_vote_classify_run(vote_entry, dist_at, ids_at, targets.data, Int(codes.unsafe_ptr()), Int(proba.unsafe_ptr()),
                          Int(uniq.unsafe_ptr()), n, rows, k, operation == MEMBER_OP_PREDICT_PROBA, counts, weights)
    if operation == MEMBER_OP_PREDICT_PROBA:
        member_convert(Int(proba.unsafe_ptr()), MEMBER_F32, total, dst.data, dst.dtype, rows, total, False)
    elif len(labels) > 1:
        member_labels_decode_columns(labels, Int(codes.unsafe_ptr()), dst.data, dst.dtype, rows, outputs, False,
                                     MEMBER_I32)
    elif len(labels) == 1:
        member_labels_decode_rows(labels[0], Int(codes.unsafe_ptr()), dst.data, dst.dtype, rows, outputs, False,
                                  MEMBER_I32)
    else:
        member_convert(Int(codes.unsafe_ptr()), MEMBER_I32, outputs, dst.data, dst.dtype, rows, outputs, False)
    _ = len(codes)
    _ = len(proba)
    _ = len(uniq)
    _ = len(merged_d)
    _ = len(merged_i)


# ------------------------------------------------------------ THE IVF SHARDS (kind 4)


def _ivf_shard(holder: _HolderPtr, entry: MemberStatePtr) raises:
    """from_index (module note THE IVF SHARDS): the index's arrays exported once, its plan, each part prepared on its
    device (the devices together); only the parts' handles and the id map are kept."""
    var scalars = _export_named(entry, MEMBER_BLOCK_SCALARS)
    var s = _F64P(unsafe_from_address=scalars.data)
    var n = Int(s[0])
    var n_lists = Int(s[1])
    var metric = Int(s[7])
    var centers = _export_named(entry, _IVF_BLOCK_CENTERS)
    var dim = centers.cols
    var offsets = _export_named(entry, _IVF_BLOCK_OFFSETS)
    var indices = _export_named(entry, _IVF_BLOCK_INDICES)
    var norms = _export_named(entry, _IVF_BLOCK_NORMS)
    var data = _export_named(entry, _IVF_BLOCK_LIST_DATA)
    var probes = _param(entry, "n_probes")
    if probes.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: from_index requires the index's n_probes (an int)")
    holder[].n_probes = Int(probes.integer)
    holder[].k = _int_value(entry, "n_neighbors", 8)
    holder[].n_features = dim
    holder[].n_lists = n_lists
    holder[].metric = metric
    # once per construction: the three search words origin/main's holder mirrored on the instance
    var words: List[Float64] = [Float64(dim), Float64(holder[].k), Float64(metric)]
    holder[].ivf_words = words^
    # `_index_sha256` is no longer hashed here (audit2-trees, 2026-12-09): every from_index paid a serial SHA-256 over
    # the whole index for a value only a digest / attribute read asks for; `_ivf_index_sha` hashes on the first ask
    holder[].ivf_plan = entry[].plan.copy()
    var parts = ivf_parts_count(len(holder[].devices), n)
    var l1 = n_lists + 1
    var soff = List[Int32](length=max(parts * l1, 1), fill=Int32(0))
    var local = List[Int32](length=max(n, 1), fill=Int32(0))
    holder[].id_map = List[Int32](length=max(n, 1), fill=Int32(0))
    var status = ivf_shard_plan_host(_I32P(unsafe_from_address=indices.data), _I32P(unsafe_from_address=offsets.data),
                                     _I32P(unsafe_from_address=Int(soff.unsafe_ptr())),
                                     _I32P(unsafe_from_address=Int(local.unsafe_ptr())),
                                     _I32P(unsafe_from_address=Int(holder[].id_map.unsafe_ptr())), n, n_lists, parts)
    ivf_offsets_admit(status)
    holder[].part_handles = List[Int](length=parts, fill=0)
    holder[].part_devices = List[Int](capacity=parts)
    holder[].part_rows = List[Int](capacity=parts)
    holder[].part_starts = List[Int](capacity=parts)
    for p in range(parts):  # driver-loop: over the parts (their rows and devices)
        var lo = ivf_part_start(p, n, parts)
        var hi = ivf_part_start(p + 1, n, parts)
        holder[].part_starts.append(lo)
        holder[].part_rows.append(hi - lo)
        holder[].part_devices.append(holder[].devices[p])
    var errors = List[String](length=parts, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var holder_at = Int(holder)
    var soff_at = Int(soff.unsafe_ptr())
    var local_at = Int(local.unsafe_ptr())
    var centers_at = centers.data
    var norms_at = norms.data
    var data_at = data.data

    def _prepare(p: Int) {imm errors_at, imm holder_at, imm soff_at, imm local_at, imm centers_at, imm norms_at,
                          imm data_at, imm dim, imm n_lists, imm metric, imm l1}:
        var h = _HolderPtr(unsafe_from_address=holder_at)
        try:
            par_unit_enter(h[].part_devices[p])
            try:
                var lo = h[].part_starts[p]
                var rows = h[].part_rows[p]
                var spans = IvfIndexSpans(centers_at, norms_at, soff_at + 4 * p * l1, local_at + 4 * lo,
                                          data_at + 4 * lo * dim)
                h[].part_handles[p] = ivf_index_prepare_call(h[].ivf_plan.route.third.call, spans,
                                                             IvfIndexWords(rows, dim, n_lists, metric), True)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at) + p)[] = String(error)

    par_dispatch(_prepare, parts)
    _ = len(soff)  # read by the preparation through its address: alive past the dispatch
    _ = len(local)
    try:
        par_errors_raise(errors)
    except error:
        _ivf_release(holder)
        raise error^


def _ivf_index_sha(holder: _HolderPtr) raises:
    """`_index_sha256` (PAR_BLOCK_INDEX_SHA, lane rt4r2-rest; modelled on core/forest_member_run.mojo
    FM_BLOCK_MODEL_SHA), computed on its FIRST ask and kept (audit2-trees, 2026-12-09: from_index no longer pays it):
    one SHA-256 over the source index's arrays the searches answer from, in a fixed order (centers, offsets, indices,
    norms, list data), each its element bytes; the global-id map is a function of offsets and indices, so it adds
    nothing. The holder keeps no index content, so the core's digest (core/member_digest.mojo) hashes this.
    The arrays are the source index's own, read through the state from_index HOLDS (`sha_held`: the core's nested-state
    hold, a reference and no copy; a caller's free of the source is deferred until the hold goes), so a source the
    caller freed is still read here. MEMORY: the hold keeps the source's fitted arrays alive until this first ask or
    this holder's free, the same memory the caller's own handle held; it is let go as soon as the hash is stored.
    A REFIT of the source before the first ask (its fit epoch moved) is refused in words: a refit replaces the state's
    fitted arrays and frees the old ones (cluster/ann_member_form.mojo: `f = fitted^`), and the hold is on the state,
    not on those arrays, so the content the parts were built from is gone. Serial by nature: one SHA-256 stream. Once
    per holder; never per search."""
    if len(holder[].index_sha) > 0:
        return
    var refit_words = String("ValueError: mojolearn core: DistributedIVFIndex._index_sha256: the source IVFIndex was "
        + "refitted after from_index and before this first read, so it no longer holds the content the parts answer "
        + "from; call from_index again")
    if holder[].sha_epoch == -2 or not holder[].sha_held:
        raise Error(refit_words)
    var entry = member_state_find_held(holder[].sha_source)
    if entry[].record.fit_epoch != holder[].sha_epoch:
        holder[].sha_epoch = -2
        _ivf_sha_let_go(holder)
        raise Error(refit_words)
    var hashed: List[MemberMatrix] = [
        _export_named(entry, _IVF_BLOCK_CENTERS), _export_named(entry, _IVF_BLOCK_OFFSETS),
        _export_named(entry, _IVF_BLOCK_INDICES), _export_named(entry, _IVF_BLOCK_NORMS),
        _export_named(entry, _IVF_BLOCK_LIST_DATA),
    ]
    var hash = Sha256()
    for a in range(len(hashed)):  # driver-loop: over the five index arrays (one SHA-256 stream, in order)
        hash.update(hashed[a].data, hashed[a].rows * hashed[a].cols * member_dtype_bytes(hashed[a].dtype))
    var digest = hash.hexdigest()
    var nhex = digest.byte_length()
    var words = List[UInt64](length=nhex // 8 + 1, fill=0)
    var sha_into = _U8P(unsafe_from_address=Int(words.unsafe_ptr()))
    var sha_src = _U8P(unsafe_from_address=Int(digest.unsafe_ptr()))
    unsafe_memcpy(dest=sha_into, src=sha_src, count=nhex)
    _ = digest.byte_length()  # keep the digest alive past the read through `sha_src`
    holder[].index_sha = words^
    _ivf_sha_let_go(holder)  # the hash is stored: the source is no longer needed


def _ivf_sha_let_go(holder: _HolderPtr):
    """Release from_index's hold on the source index (once: after the hash is stored, on a refit refusal, or at FREE).
    The last holder of a source the caller already freed frees it now (core member_state_unhold). Never raises."""
    if holder[].sha_held:
        holder[].sha_held = False
        member_state_unhold(holder[].sha_source)


def _ivf_release(holder: _HolderPtr):
    """Release every prepared part on its device (best effort), once (FREE, or a refused construction)."""
    for p in range(len(holder[].part_handles)):  # driver-loop: over the parts (one release each)
        var handle = holder[].part_handles[p]
        if handle == 0:
            continue
        try:
            par_unit_enter(holder[].part_devices[p])
            try:
                ivf_index_release_call(holder[].ivf_plan.route.third.call, handle)
            finally:
                par_unit_exit()
        except:
            pass  # a release has nothing to report: the call's own outcome stands
        holder[].part_handles[p] = 0
    holder[].part_handles = List[Int]()


def _ivf_search(holder: _HolderPtr, call: _CallPtr) raises:
    """DistributedIVFIndex.search (bindings/parallel_shard_native_door.mojo `_ivf_search`, in its order): open, the
    queries, the features; every part's partial search on its device (together), the parts merged per query row,
    cosine distances finalized; distances into dst, the original ids into the second output, the candidate counts kept
    as `n_candidates_`."""
    var x = call[].x
    ivf_queries_admit(x.rows)
    ivf_features_admit(x.cols, holder[].n_features)
    var m = x.rows
    var k = holder[].k
    var parts = len(holder[].part_handles)
    var dist = List[List[Float32]](capacity=parts)
    var ids = List[List[Int32]](capacity=parts)
    var counts = List[List[Int32]](capacity=parts)
    for _ in range(parts):  # driver-loop: one answer buffer set per part
        dist.append(List[Float32](length=max(m * k, 1), fill=Float32(0.0)))
        ids.append(List[Int32](length=max(m * k, 1), fill=Int32(0)))
        counts.append(List[Int32](length=max(m, 1), fill=Int32(0)))
    var errors = List[String](length=parts, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var holder_at = Int(holder)
    var dist_at = Int(dist.unsafe_ptr())
    var ids_at = Int(ids.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())
    var q_at = x.data

    def _part(p: Int) {imm errors_at, imm holder_at, imm dist_at, imm ids_at, imm counts_at, imm q_at, imm m, imm k}:
        var h = _HolderPtr(unsafe_from_address=holder_at)
        try:
            par_unit_enter(h[].part_devices[p])
            try:
                ivf_index_search_call(h[].ivf_plan.route.third.call, h[].part_handles[p], q_at,
                    Int((MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=dist_at) + p)[].unsafe_ptr()),
                    Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=ids_at) + p)[].unsafe_ptr()),
                    Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=counts_at) + p)[].unsafe_ptr()),
                    0, IvfIndexWords(h[].part_rows[p], h[].n_features, h[].n_lists, h[].metric), m, k, h[].n_probes,
                    True)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at) + p)[] = String(error)

    par_dispatch(_part, parts)
    par_errors_raise(errors)
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != m or call[].dst.cols != k:
        raise Error("ValueError: search writes its distances as float32 n_queries x n_neighbors")
    var od = call[].dst.data
    var oi = List[Int32](length=max(m * k, 1), fill=Int32(0))
    var oc = holder[].values.take(1, m, MEMBER_I32)
    _ivf_merge(holder, dist, ids, counts, m, k, od, Int(oi.unsafe_ptr()), oc)
    _ = len(dist)
    _ = len(ids)
    _ = len(counts)
    if ivf_cosine_finalize(holder[].metric):
        _ivf_finalize(od, m * k, holder[].metric)
    if call[].y.given():
        member_convert(Int(oi.unsafe_ptr()), MEMBER_I32, k, call[].y.data, call[].y.dtype, m, k, False)
    _ = len(oi)


def _ivf_merge(holder: _HolderPtr, dist: List[List[Float32]], ids: List[List[Int32]], counts: List[List[Int32]],
               m: Int, k: Int, od: Int, oi: Int, oc: Int) raises:
    """The parts' candidates merged per query row by (distance, original id) (`ivf_merge_shards_host`), over chunks of
    _MERGE_ROWS query rows on the host's workers (each chunk's part addresses moved to its first row)."""
    var parts = len(dist)
    var tasks = (m + _MERGE_ROWS - 1) // _MERGE_ROWS
    var status = List[Int](length=max(tasks, 1), fill=0)
    var status_at = Int(status.unsafe_ptr())
    var dist_at = Int(dist.unsafe_ptr())
    var ids_at = Int(ids.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())
    # (audit-par) the parts' id-map addresses and row counts are the same for every chunk: built ONCE per search here
    # and read by every chunk through their addresses (was: two lists rebuilt per 256-row chunk)
    var sm = List[Int](capacity=parts)
    var sn = List[Int](capacity=parts)
    for p in range(parts):  # small-loop(the parts: one per device)
        sm.append(Int(holder[].id_map.unsafe_ptr()) + 4 * holder[].part_starts[p])
        sn.append(holder[].part_rows[p])
    var sm_at = Int(MutPointer(to=sm))
    var sn_at = Int(MutPointer(to=sn))

    def _chunk(t: Int) {imm status_at, imm dist_at, imm ids_at, imm counts_at, imm sm_at, imm sn_at, imm parts, imm m,
                        imm k, imm od, imm oi, imm oc}:
        var lo = t * _MERGE_ROWS
        var hi = min(m, lo + _MERGE_ROWS)
        ref sm_c = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=sm_at)[]
        ref sn_c = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=sn_at)[]
        var sd = List[Int](capacity=parts)
        var si = List[Int](capacity=parts)
        var sc = List[Int](capacity=parts)
        for p in range(parts):  # small-loop(the parts: one per device; this chunk's first-row addresses)
            sd.append(Int((MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=dist_at) + p)[]
                          .unsafe_ptr()) + 4 * lo * k)
            si.append(Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=ids_at) + p)[]
                          .unsafe_ptr()) + 4 * lo * k)
            sc.append(Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=counts_at) + p)[]
                          .unsafe_ptr()) + 4 * lo)
        var rc = 0
        try:
            var merged = ivf_merge_shards_host(_F32P(unsafe_from_address=od + 4 * lo * k),
                                               _I32P(unsafe_from_address=oi + 4 * lo * k),
                                               _I32P(unsafe_from_address=oc + 4 * lo), sd, si, sc, sm_c, sn_c, parts,
                                               hi - lo, k)
            rc = merged[0]
        except:
            rc = 5
        (ParIntP(unsafe_from_address=status_at) + t)[] = rc

    if tasks > 0:
        host_parallelize(_chunk, tasks)
    _ = len(sm)  # read through sm_at / sn_at by the chunks: alive past the dispatch
    _ = len(sn)
    for t in range(tasks):  # driver-loop: over the merge chunks' outcomes
        ivf_merge_admit(status[t])


def _ivf_finalize(od: Int, count: Int, metric: Int) raises:
    """Cosine distances finalized in place (`ivf_finalize_distances_host`), over chunks on the host's workers."""
    var chunk = _MERGE_ROWS * 64
    var tasks = (count + chunk - 1) // chunk
    var failed = List[Int](length=max(tasks, 1), fill=0)
    var failed_at = Int(failed.unsafe_ptr())

    def _part(t: Int) {imm failed_at, imm od, imm count, imm chunk, imm metric}:
        var lo = t * chunk
        var hi = min(count, lo + chunk)
        try:
            ivf_finalize_distances_host(od + 4 * lo, hi - lo, metric)
        except:
            (ParIntP(unsafe_from_address=failed_at) + t)[] = 1

    if tasks > 0:
        host_parallelize(_part, tasks)
    for t in range(tasks):  # driver-loop: over the chunks' outcomes
        if failed[t] != 0:
            raise Error("RuntimeError: mojolearn core: the IVF distances' finalization was refused")


def _export(holder: _HolderPtr, call: _CallPtr) raises:
    """A block by name: a query's fields, `last_shards_` (int64 rows of the kind's record), `n_estimators_` (float64),
    `n_candidates_` (int32, DistributedIVFIndex); the index walk exports none (a holder is no model to save)."""
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        call[].out_cols = 0
        call[].dst = MemberMatrix()
        return
    var block = call[].block
    if block == PAR_BLOCK_SHARDS:
        var cols = holder[].shard_cols
        var rows = len(holder[].shards) // cols
        call[].dst = MemberMatrix(Int(holder[].shards.unsafe_ptr()), rows, cols, MEMBER_I64)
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
    if block == PAR_BLOCK_VALUES or block == PAR_BLOCK_CANDIDATES:
        if block == PAR_BLOCK_CANDIDATES and holder[].kind != PAR_KIND_IVF:
            raise Error("AttributeError: 'DistributedIVFIndex' object has no attribute 'n_candidates_'")
        if block == PAR_BLOCK_CANDIDATES and holder[].values.rows == 0:
            # lane parity-main G02: before the first search origin/main's n_candidates_ is None
            # (bindings/parallel_shard_native_door.mojo:1472): an empty block, the schema's none_sentinel reads None
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_I32)  # the schema's dtype, so the reader's dtype check passes
            return
        call[].dst = MemberMatrix(Int(holder[].values.data.unsafe_ptr()), holder[].values.rows,
                                  holder[].values.cols, holder[].values.dtype)
        return
    if block == PAR_BLOCK_INDPTR:
        call[].dst = MemberMatrix(Int(holder[].indptr.data.unsafe_ptr()), holder[].indptr.rows,
                                  holder[].indptr.cols, holder[].indptr.dtype)
        return
    if block == PAR_BLOCK_IVF_WORDS:
        # lane parity-main G02: n_features_in_ / n_neighbors / metric_code_ of a DistributedIVFIndex (a view, no copy)
        if holder[].kind != PAR_KIND_IVF or len(holder[].ivf_words) != 3:
            raise Error("AttributeError: '" + _kind_name(holder[].kind) + "' object has no attribute 'n_features_in_'")
        call[].dst = MemberMatrix(Int(holder[].ivf_words.unsafe_ptr()), 1, 3, MEMBER_F64)
        return
    if block == PAR_BLOCK_DEVICES:
        # the device indices (Int words: int64 on every 64-bit target), a view of the holder's own list
        call[].dst = MemberMatrix(Int(holder[].devices.unsafe_ptr()), 1, len(holder[].devices), MEMBER_I64)
        return
    if block >= PAR_BLOCK_FOREST and block <= PAR_BLOCK_FOREST + 4:
        # lane rt4r2-trees: the copied forest's model array, the copy's own view (modelled on `_export_named`)
        if holder[].kind != PAR_KIND_FOREST_PREDICTOR or holder[].snapshot == 0:
            raise Error("AttributeError: '" + _kind_name(holder[].kind) + "' object holds no forest")
        var kept = _NamedPtr(unsafe_from_address=holder[].snapshot)
        var ask = MemberCall(kept[].plan.route, kept[].state)
        ask.block = MEMBER_BLOCK_FAMILY + (block - PAR_BLOCK_FOREST)
        ask.flags = 0
        _ = member_call(kept[].plan.member, MEMBER_OP_EXPORT, ask)
        call[].dst = ask.dst
        return
    if block == PAR_BLOCK_INDEX_SHA:
        # lane rt4r2-rest: the source index's SHA-256, hashed on the first ask and kept (`_ivf_index_sha`, audit2-trees;
        # a view of the holder's words, no copy)
        if holder[].kind != PAR_KIND_IVF or holder[].sha_epoch == -1:
            raise Error("ValueError: mojolearn core: " + _kind_name(holder[].kind) + " has no block " + String(block))
        _ivf_index_sha(holder)
        call[].dst = MemberMatrix(Int(holder[].index_sha.unsafe_ptr()), 1, 65, MEMBER_U8)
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
        # PAR_QUERY_QUERY is a query id of `call.block` (with MEMBER_FAMILY_QUERY), never a `call.flags` bit: the flag
        # test and the block test are read on their own lines (hand-numbers, 2026-12-08)
        var family_query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
        if operation != MEMBER_OP_PREDICT or not family_query or call[].block != PAR_QUERY_QUERY:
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
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock, the twin cache (core/par_twin_cache.mojo) its lock word (a lookup or an insert, never across
            # a member call), the shard switches are test words set before a run. The states it holds
            # (member_state_hold) are forest, neighbors, KernelDensity and IVF states, kinds that carry MEMBER_GIL_FREE
            # themselves: the process lock never ordered a holder against them, so dropping it here changes no order
            # (a refit of a held state during a query stays the caller's to prevent, as before). So its C calls take
            # no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
