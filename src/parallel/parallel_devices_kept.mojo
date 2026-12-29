# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# TOMBSTONE: ParallelForestPredictor, ParallelQueries, ReferenceShardedNeighbors, DistributedIVFIndex (NO_DUPLICATES P4: merged into the estimators' devices=, their bodies moved here) deleted 2026-12-20 by lane/w540-p4@2e19b39666; code recoverable at d0395fab68.
# Restore: git apply ~/mojolearn-evidence/w540-p4/PARALLEL_HOLDERS_AND_BYTE_TRAINER.patch onto lane/w540-p4@2e19b39666 (the orchestrator moves it to the patch store); record in docs/TOMBSTONES.md.
"""THE ESTIMATOR'S `devices`: THE DRIVERS THAT KEEP STATE BETWEEN CALLS (lane w540-p4, 2026-12-20; Andrew: "I DO NOT
WANT DUPLICATES." "things that can should be parameters should be parameters."; docs/plans/NO_DUPLICATES_2026-12-20.md
P4 and section 6: "P4: merged into devices=, keeping reusable state").

WHAT IT REPLACES. Four public classes that were an existing estimator spread over several GPUs, each a holder of the
PARALLEL member family (parallel/parallel_member.mojo, deleted with them; recoverable at d0395fab68, the lane's base):

  deleted class                                   now                                         its body, moved here
  the retired forest predictor holder(estimator, devices)     RandomForest* / ExtraTrees* (devices=)       `devices_forest_predict`
                                                  .predict, .predict_proba
  the retired parallel query holder(estimator, devices,             NearestNeighbors, KNeighborsClassifier,      `devices_neighbors_call`
                  rows_per_shard).query(method)   KNeighborsRegressor, KernelDensity           (row blocks, the radius
                                                  (devices=, rows_per_shard=): kneighbors,     rows joined)
                                                  radius_neighbors, predict, predict_proba,
                                                  score_samples
  the retired reference-sharded k-NN holder(estimator, devices,   the three k-NN estimators (devices=,         `_reference` (THE
      reference_rows_per_shard,                   reference_rows_per_shard=, rows_per_shard=)  REFERENCE BLOCKS)
      query_rows_per_shard)                       .kneighbors, .predict, .predict_proba
  the retired distributed IVF holder.from_index(index, devices)  IVFIndex(devices=).search                    `devices_ivf_search`
                                                                                               (THE IVF PARTS)

The answers are the estimator's own (each holder's documented contract), so a merged call gives the bits the deleted
class gave on the same inputs: the same bodies, the same partition and the same merge order.

STATE REUSED ACROSS CALLS (the decision of section 6; AGENTS.md "No refactor adds cost on a hot path"). Every holder
kept per-device state between calls; the estimator now keeps the same state in the parallel twin cache
(core/par_twin_cache.mojo, parallel/parallel_drive.mojo), keyed by the state, its fit epoch and its devices, built at the
first multi-device call after a fit and reused by every later call of that fit, freed with the state
(core/member_state_ops.mojo `member_state_free`) or by the cache's sweep once stale:
  holder kept                                         the estimator keeps
  a COPY of the fitted forest made at construction,   a fitted copy (PAR_TWIN_POOLED, one per fit and device list)
  whose groves pool on the devices was built at its   whose groves pool is built at its first predict under the
  first predict and reused                            list's plan and reused (the copy is the old snapshot)
  each device's copy of the held estimator's fit,     the same (PAR_TWIN_FITTED, `par_rows_call`), unchanged
  placed once per fit (the retired parallel query holder)
  each device's NearestNeighbors over ITS reference   the same (PAR_TWIN_BLOCK), unchanged
  blocks, placed once per fit
  the index's parts prepared on their devices at      the same parts (PAR_TWIN_IVF, a ParIvfShards record), prepared
  from_index                                          at the first search of each fit and reused

NEVER SILENTLY ON ONE DEVICE. A call these drivers cannot spread is refused in words naming the reason and devices=None:
a forest whose inference_engine is not 'parallel_groves' (its sequential engine's fold is one device's), kneighbors or
radius_neighbors with X=None (the fitted rows leave themselves out, which row blocks of an explicit X cannot), a
radius_neighbors with the fitted rows split (reference blocks answer kneighbors only), an IVF search with a filter.

Each holder's diagnostic attributes (`last_shards_`, `n_candidates_`, `_index_sha256`, the holders' copies of the
index's words) are not estimator attributes: the placement of every multi-device call is the library's placement record
(`device_plan_log`), and the estimator's own attributes and digest are its fit's.

CARE: once per call: the admissions, one cache lookup (one lock), the row blocks as views of the caller's X and output
(no copy), the merges (one pass per query row, over the host's workers). A device's copy, block or part is made once
per fit, never per call. Nothing per row in a serial loop. State: none of its own (the twin cache is
core/par_twin_cache.mojo's): a CPU and a GPU library may both compile this file (the CPU library never reaches it:
core/member_devices.mojo resolves `devices` to nothing there).
"""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberMatrix, member_block_view, member_call, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_IMPORT, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32,
    MEMBER_I32,
    MEMBER_I64, member_dtype_bytes,
)
from core.member_state_entry import MemberStatePtr
from core.member_host_door import (
    MemberNamed, member_host_call, member_host_new_named, member_host_fit, member_host_as_given,
)
from core.member_schema_state import MemberFitKept
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NONE,
    SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_REGRESSOR,
)
from core.member_schema_cache import schema_find_cached
from core.member_labels import member_labels_decode_rows, member_labels_decode_columns
from core.member_route_rule import MEMBER_ROUTE_MODE  # audit w540-p4a: a fast library's inference_engine='auto'
from core.member_convert import member_convert
from core.result_store import ResultArray
from core.host_parallel import host_parallelize
from parallel.parallel_drive import (
    ParIntP, ParStrP, par_epoch, par_twin_sweep, par_twin_take, par_twin_put, par_twin_give, par_twin_heap,
    par_twin_fitted, par_twin_free, par_coop_enter, par_coop_exit, par_dispatch, par_unit_enter, par_unit_exit,
    par_errors_raise, par_rows_call, par_csr_starts, par_twin_take_on, par_twin_put_on, PAR_TWIN_BLOCK, PAR_TWIN_POOLED, PAR_TWIN_IVF,
)
from core.member_host_sparse import MemberSparseHeld
from parallel.parallel_devices_shard import (
    devices_param, devices_int_value, devices_rows_call, devices_x_dense, devices_x_f32, devices_host_operand,
)
from parallel.parallel_shard_common_run import shard_bounds
from parallel.parallel_shard_native_run import (
    reference_algorithm_admit, reference_k_admit, reference_cell_limit, reference_width, reference_block_k,
    reference_merge_admit, shard_features_admit, ivf_parts_count, ivf_part_start, ivf_offsets_admit,
    ivf_queries_admit, ivf_features_admit, ivf_merge_admit, ivf_cosine_finalize,
)
from parallel.array_helpers_run import shard_topk_merge_f32_host_run
from parallel.parallel_ivf_parts import ParIvfShardsP, par_ivf_shards_heap, par_ivf_shards_free, par_ivf_shards_release
from ivf.ivf_entry_table import IvfIndexWords, IvfIndexSpans, ivf_index_prepare_call, ivf_index_search_call
from ivf.index_arrays_impl import ivf_shard_plan_host, ivf_merge_shards_host, ivf_finalize_distances_host
from neighbors.neighbors_knn_run import knn_vote_classify_run, knn_vote_regress_run

#: the neighbors members' kneighbors and radius_neighbors queries and the IVF index's search query
#: (core/schema/neighbors.json: kneighbors query 1, radius_neighbors query 8, IVFIndex search query 5)
comptime _NB_QUERY_KNEIGHBORS = 1
comptime _NB_QUERY_RADIUS = 8
comptime DEVICES_IVF_SEARCH = 5
#: the k-NN member's fitted blocks (neighbors member "Fitted-state blocks"): the points, the targets
comptime _NB_BLOCK_POINTS = MEMBER_BLOCK_FAMILY
comptime _NB_BLOCK_TARGETS = MEMBER_BLOCK_FAMILY + 1
#: lane w709 (cluster/neighbors_member.mojo NEIGHBORS_BLOCK_SPACE_POINTS, NB_QUERY_SPACE_ROWS): a state with
#: metric_params: its rows in the metric's space, and the query that moves other rows there
comptime _NB_BLOCK_SPACE_POINTS = MEMBER_BLOCK_FAMILY + 25
comptime _NB_QUERY_SPACE_ROWS = 11
#: the IVFIndex member form's fitted blocks (cluster/ann_member_form.mojo ANN_BLOCK_*: FAMILY + offset)
comptime _IVF_BLOCK_CENTERS = MEMBER_BLOCK_FAMILY
comptime _IVF_BLOCK_OFFSETS = MEMBER_BLOCK_FAMILY + 1
comptime _IVF_BLOCK_INDICES = MEMBER_BLOCK_FAMILY + 2
comptime _IVF_BLOCK_NORMS = MEMBER_BLOCK_FAMILY + 8
comptime _IVF_BLOCK_LIST_DATA = MEMBER_BLOCK_FAMILY + 13
comptime _IVF_BLOCK_CANDIDATES = MEMBER_BLOCK_FAMILY + 5  # ANN_BLOCK_CANDIDATES: `n_candidates_` (audit w540-p4a)
#: query rows per merge task (the host's workers take the chunks)
comptime _MERGE_ROWS = 256
#: the neighbors' query rows per block when `rows_per_shard` is None (the retired parallel query holder' and the retired reference-sharded k-NN holder'
#: default, 128)
comptime DEVICES_NEIGHBORS_ROWS = 128
#: the forests' groves pool spans at most this many devices (ensemble/forest_inference_pool.mojo `forest_device_count`;
#: the retired forest predictor holder's limit)
comptime _FOREST_MAX_DEVICES = 64

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _NamedP = MutPointer[MemberNamed, MutUntrackedOrigin]


def devices_forest_class(name: String) -> Bool:
    """The four forests whose predict / predict_proba spread their groves over the devices."""
    return (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "ExtraTreesClassifier"
            or name == "ExtraTreesRegressor")


def devices_neighbors_class(name: String) -> Bool:
    """The four neighbors estimators whose queries are answered by row blocks (the retired parallel query holder' classes)."""
    return (name == "NearestNeighbors" or name == "KNeighborsClassifier" or name == "KNeighborsRegressor"
            or name == "KernelDensity")


def _int_key(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def _bool_key(value: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String(""))


def _keyword(keys: List[String], values: List[SchemaValue], name: String) -> Int:
    """The index of the call's keyword `name` given and not None (-1: absent or None)."""
    for k in range(min(len(keys), len(values))):  # small-loop(the call's few keywords)
        if keys[k] == name and values[k].kind != SCHEMA_VALUE_NONE:
            return k
    return -1


def _width(entry: MemberStatePtr, key: String, default: Int) raises -> Int:
    """A `*_per_shard` named value of the estimator (None: `default`); the constructor's rule already refused one
    below 1, so a value read here is positive."""
    var width = devices_int_value(entry, key, default)
    if width < 1:
        raise Error("ValueError: " + key + " must be a positive integer")
    return width


def _several(name: String, what: String) -> Error:
    """THE REFUSAL of a call several devices cannot spread (module note NEVER SILENTLY ON ONE DEVICE)."""
    return Error("NotImplementedError: " + name + " " + what + " over several devices; pass devices=None to run it "
        + "on one device")


# ------------------------------------------------------------ THE FORESTS' PREDICT (was the retired forest predictor holder)


def devices_forest_predict(entry: MemberStatePtr, handle: Int, operation: Int, mut call: MemberCall,
                           keys: List[String], values: List[SchemaValue], second: MemberMatrix,
                           mut kept: List[ResultArray], x_inout: Bool, decided: Bool,
                           devices: List[Int]) raises -> Bool:
    """predict / predict_proba of a fitted forest over the devices (was bindings/parallel_public_native_door.mojo
    `_predictor`, then parallel/parallel_member.mojo `_forest_predict`): the forest's FITTED COPY for this fit and
    device list (PAR_TWIN_POOLED: made once, the old holder's snapshot), whose own predict runs under the list's plan,
    so its groves pool (ensemble/forest_inference_pool.mojo) deals the groves to the devices; the pool is built at
    the copy's first predict and kept by the copy, so every later call of this fit reuses it. The answer is the
    forest's own parallel_groves answer. False (nothing done) for an unfitted state or one not made by name: the
    forest's own call refuses it in its words."""
    if not entry[].record.fitted or not entry[].record.named():
        return False
    ref name = entry[].record.name
    if len(devices) > _FOREST_MAX_DEVICES:
        raise Error("ValueError: " + name + " predicts over at most " + String(_FOREST_MAX_DEVICES) + " devices")
    var engine = devices_param(entry, "inference_engine")
    var engine_text = engine.text.copy() if engine.kind == SCHEMA_VALUE_TEXT else String("auto")
    var grove_engine = engine_text == "parallel_groves"
    comptime if MEMBER_ROUTE_MODE == 0:
        # (audit w540-p4a) a fast library's 'auto' IS 'parallel_groves' (core/schema/forest.json fast_spellings, the
        # engine word core/member_schema.mojo packs), so its predict spreads as the explicit spelling does
        grove_engine = grove_engine or engine_text == "auto"
    if not grove_engine:
        # (the retired forest predictor holder refused the same: "requires inference_engine='parallel_groves'") the sequential
        # engine keeps one fold order of the trees, which one device runs. WHY devices does not SELECT the grove engine
        # (audit w540-p4a, item 6): the groves' fixed 32-grove fold (ensemble/forest_inference_pool.mojo: "not
        # equivalence to legacy host prediction") gives other bits than the sequential engine, so choosing it here
        # would make this forest's predict with devices differ from its predict with devices=None, against the
        # parameter's contract ("the answers are the one-device answers"); running the sequential engine on the root
        # alone would ignore the devices the caller named. The refusal names both ways out
        raise Error("NotImplementedError: " + name + " predicts over several devices with inference_engine="
            + "'parallel_groves' (its groves are dealt to the devices); this forest's inference_engine is '"
            + engine_text + "': set inference_engine='parallel_groves', or pass devices=None to predict on one device")
    par_twin_sweep()
    var epoch = par_epoch(entry)
    var cached = True
    var at = par_twin_take_on(handle, epoch, PAR_TWIN_POOLED, devices)
    if at == 0:
        at = par_twin_heap(par_twin_fitted(entry))
        cached = par_twin_put_on(handle, epoch, PAR_TWIN_POOLED, devices, at)
    try:
        ref twin = _NamedP(unsafe_from_address=at)[]
        var inner = MemberCall(twin.plan.route, twin.state)
        inner.x = call.x
        inner.dst = call.dst
        inner.flags = call.flags
        inner.block = call.block
        par_coop_enter(devices)
        try:
            # the copy's own named call (core/member_host_door.mojo `member_host_call`): its casts, admission, label
            # decoding and output conversion
            member_host_call(twin.plan, twin.record, operation, inner, keys, values, second, kept, x_inout, decided)
        finally:
            par_coop_exit()
        call.dst = inner.dst
    finally:
        par_twin_give(at, cached)
    return True


# ------------------------------------------------------------ THE NEIGHBORS' QUERIES (was the retired parallel query holder and
# the retired reference-sharded k-NN holder)


def devices_neighbors_call(entry: MemberStatePtr, handle: Int, operation: Int, mut call: MemberCall,
                           keys: List[String], values: List[SchemaValue], second: MemberMatrix,
                           mut kept: List[ResultArray], devices: List[Int]) raises -> Bool:
    """A query of a fitted neighbors estimator over the devices (module note): kneighbors, predict, predict_proba
    (the reference blocks when `reference_rows_per_shard` is given, else row blocks), radius_neighbors (row blocks,
    the rows joined) and KernelDensity's score_samples (row blocks). False for any other method (its ordinary call)
    and for an unfitted state or one not made by name (the estimator's own call refuses it in its words)."""
    ref name = entry[].record.name
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    var kneighbors = query == _NB_QUERY_KNEIGHBORS
    var radius = query == _NB_QUERY_RADIUS
    var plain = query < 0 and (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
                               or operation == MEMBER_OP_SCORE_SAMPLES)
    if not (kneighbors or radius or plain):
        return False
    if not entry[].record.fitted or not entry[].record.named():
        return False
    if not call.x.given():
        # X=None: the fitted rows leave themselves out (scikit-learn's kneighbors() / radius_neighbors()), which no
        # row block of an explicit X does; the retired parallel query holder answered the fitted rows with themselves in, a different
        # answer from the estimator's own. WHY refused, not run (audit w540-p4a, item 6): the leave-itself-out rule
        # (query k + 1, drop the row itself, or the first column when a duplicate hides it) is the member's own X=None
        # body, which takes the WHOLE fitted set; a block of fitted rows would need that rule again here with its global
        # row offset (a second copy of the body: AGENTS.md "One body per operation"), and running the member's body on
        # the root alone would ignore the devices named (lane w520-d2a item 4: never silently on one device)
        raise _several(name, "kneighbors or radius_neighbors with X=None (each fitted row leaving itself out)")
    var asked = call.x  # the caller's own view: put back below, as the dense copy ends with this frame
    var sparse = MemberSparseHeld()
    devices_x_dense(entry, operation, query, call, sparse)
    var done = _neighbors_admitted(entry, handle, operation, call, keys, values, second, kept, devices, kneighbors,
                                   radius)
    call.x = asked
    _ = len(sparse.dense)  # a sparse X's dense copy, read by the units
    return done


def _neighbors_admitted(entry: MemberStatePtr, handle: Int, operation: Int, mut call: MemberCall,
                        keys: List[String], values: List[SchemaValue], second: MemberMatrix,
                        mut kept: List[ResultArray], devices: List[Int], kneighbors: Bool, radius: Bool) raises -> Bool:
    """`devices_neighbors_call` of an admitted X: the reference blocks, the radius rows or the row blocks."""
    ref name = entry[].record.name
    var width = _width(entry, "rows_per_shard", DEVICES_NEIGHBORS_ROWS)
    var ref_width = devices_int_value(entry, "reference_rows_per_shard", 0)
    if ref_width > 0 and name != "KernelDensity":
        if radius:
            raise _several(name, "radius_neighbors with its fitted rows split by reference_rows_per_shard (the "
                + "reference blocks answer kneighbors, predict and predict_proba)")
        _reference(entry, handle, operation, kneighbors, call, keys, values, second, devices, ref_width, width)
        return True
    if radius:
        _radius(entry, handle, call, keys, values, kept, devices, width)
        return True
    return devices_rows_call(entry, handle, operation, call, keys, values, second, devices, width)


def _field_at(fields: List[ResultArray], name: StaticString) raises -> Int:
    """The index of a block's RESULT field by name (the member's radius_neighbors outputs)."""
    for i in range(len(fields)):  # small-loop(a block's few fields)
        if fields[i].name == name:
            return i
    raise Error("RuntimeError: mojolearn core: a radius block answered no field '" + String(name) + "'")


def _joined(var data: List[UInt8], like: ResultArray, count: Int) -> ResultArray:
    """A joined radius field of `count` elements, shaped as the block's field it joins (a vector, or one row)."""
    var field = ResultArray(like.name.copy(), like.dtype, like.rank, count, 0, data^)
    if like.rank >= 2:
        field.rows = 1
        field.cols = count
    return field^


def _radius(entry: MemberStatePtr, handle: Int, mut call: MemberCall, keys: List[String], values: List[SchemaValue],
            mut kept: List[ResultArray], devices: List[Int], width: Int) raises:
    """radius_neighbors over row blocks (was parallel/parallel_member.mojo `_radius_query`): every block answers the
    estimator's own CSR rows on its device's fitted twin (`par_rows_call`, placed once per fit), then the blocks are
    JOINED in input order: `indptr` the blocks' row starts each shifted by the entries before the block, `indices` and
    `distances` the blocks' entries end to end, appended to the call's kept outputs as the one-device call appends
    them. One copy of each block's entries (the join)."""
    var xg = List[UInt8]()
    var x = member_host_as_given(call.x, xg)
    devices_host_operand(x, "X", entry[].record.name)
    var shards = List[Int]()
    var blocks = List[List[ResultArray]]()
    if x.rows > 0:
        par_rows_call(entry, handle, devices, MEMBER_OP_PREDICT, call.flags, call.block, keys, values, x.data, x.rows,
                      x.cols, x.dtype, MemberMatrix(), MemberMatrix(), width, True, shards, blocks)
    _ = len(xg)  # X's reorder, read by the units
    var rows = x.rows
    if len(blocks) == 0:
        # no query row: the one-device call's empty answer
        member_host_call(entry[].plan, entry[].record, MEMBER_OP_PREDICT, call, keys, values, MemberMatrix(), kept)
        return
    var p0 = _field_at(blocks[0], "indptr")
    var i0 = _field_at(blocks[0], "indices")
    var d0 = -1
    for f in range(len(blocks[0])):  # small-loop(a block's few fields)
        if blocks[0][f].name == "distances":
            d0 = f
    var total = 0
    for r in range(len(blocks)):  # driver-loop: over the row blocks (their entry counts)
        total += len(blocks[r][_field_at(blocks[r], "indices")].data) // 8
    var indptr = List[UInt8](length=4 * (rows + 1), fill=UInt8(0))
    var ids = List[UInt8](length=max(8 * total, 8), fill=UInt8(0))
    var dist = List[UInt8](length=max(4 * total, 4), fill=UInt8(0))
    var row = 0
    var at = 0
    var starts = Int(indptr.unsafe_ptr())
    for r in range(len(blocks)):  # driver-loop: over the row blocks, in input order (the old join)
        ref fields = blocks[r]
        var p = _field_at(fields, "indptr")
        var i = _field_at(fields, "indices")
        var n_rows = len(fields[p].data) // 4 - 1
        var count = len(fields[i].data) // 8
        par_csr_starts(starts, row, at, Int(fields[p].data.unsafe_ptr()), n_rows)
        if count > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(ids.unsafe_ptr()) + 8 * at),
                          src=_U8P(unsafe_from_address=Int(fields[i].data.unsafe_ptr())), count=8 * count)
            if d0 >= 0:
                var d = _field_at(fields, "distances")
                if len(fields[d].data) // 4 == count:
                    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(dist.unsafe_ptr()) + 4 * at),
                                  src=_U8P(unsafe_from_address=Int(fields[d].data.unsafe_ptr())), count=4 * count)
        row += n_rows
        at += count
    if row != rows:
        raise Error("RuntimeError: mojolearn core: the radius blocks answered " + String(row) + " rows of "
                    + String(rows))
    # the joined fields in the first block's order (the member's own order of its outputs)
    for f in range(len(blocks[0])):  # small-loop(a block's few fields)
        if f == p0:
            kept.append(_joined(indptr.copy(), blocks[0][f], rows + 1))
        elif f == i0:
            kept.append(_joined(ids.copy(), blocks[0][f], total))
        elif f == d0:
            kept.append(_joined(dist.copy(), blocks[0][f], total))
        else:
            raise Error("RuntimeError: mojolearn core: a radius block answered the field '" + blocks[0][f].name
                        + "', which the row blocks do not join")
    _ = len(blocks)


# ------------------------------------------------------------ THE REFERENCE BLOCKS (was the retired reference-sharded k-NN holder)


def _block_values(entry: MemberStatePtr, k: Int, mut keys: List[String], mut values: List[SchemaValue]):
    """A reference block's NearestNeighbors construction, the old door's params: n_neighbors k, the estimator's metric,
    p and query_tile (its effective values: given or default), algorithm 'brute'. With metric_params (lane w709) the
    block's rows are already in the metric's space (`_reference`), so it is made with the metric that space searches by:
    'euclidean' for 'seuclidean' and 'mahalanobis', else the metric with the p in force (the estimator's NEW word 3:
    metric_params' p wins over the parameter)."""
    keys.append(String("n_neighbors"))
    values.append(_int_key(k))
    var names: List[String] = [String("metric"), String("p"), String("query_tile")]
    if devices_param(entry, "metric_params").kind != SCHEMA_VALUE_NONE:
        var metric = devices_param(entry, "metric")
        var name = metric.text.lower() if metric.kind == SCHEMA_VALUE_TEXT else String("minkowski")
        if name == "seuclidean" or name == "mahalanobis":
            name = String("euclidean")
        keys.append(String("metric"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, name.copy()))
        if (name == "minkowski" or name == "lp") and len(entry[].plan.params) > 3:
            keys.append(String("p"))
            values.append(SchemaValue(SCHEMA_VALUE_FLOAT, entry[].plan.params[3], String("")))
        names = [String("query_tile")]
    for i in range(len(names)):  # small-loop(the three carried parameters)
        var v = devices_param(entry, names[i])
        if v.kind != SCHEMA_VALUE_NONE:
            keys.append(names[i].copy())
            values.append(v^)
    keys.append(String("algorithm"))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("brute")))


def _reference(entry: MemberStatePtr, handle: Int, operation: Int, query: Bool, mut call: MemberCall,
               keys: List[String], values: List[SchemaValue], second: MemberMatrix, devices: List[Int],
               ref_width: Int, step: Int) raises:
    """kneighbors / predict / predict_proba with the FITTED ROWS SPLIT over the devices (was
    bindings/parallel_shard_native_door.mojo `_reference_query`, then parallel/parallel_member.mojo `_reference`, in
    its order): the algorithm (brute force only), the features, k, the reference width; the fitted rows cut into blocks
    of `reference_rows_per_shard` rows, block r on device r mod D, each a brute-force NearestNeighbors fitted on its
    rows ON ITS DEVICE (PAR_TWIN_BLOCK: placed once per fit of the estimator, reused by every later call); a call:
    every block answers min(k, its rows) candidates for every query row block of `rows_per_shard` rows (the devices
    together), the candidates merged per query row by (distance bits, global row) (`_topk_merge`); predict /
    predict_proba vote on the merged neighbours with the estimator's own vote. No device holds more than its blocks of
    the fitted rows. The answers are the estimator's own."""
    var algorithm = devices_param(entry, "algorithm")
    reference_algorithm_admit(True, algorithm.text.copy() if algorithm.kind == SCHEMA_VALUE_TEXT else String("auto"))
    var points = member_block_view(entry[].plan, entry[].state, _NB_BLOCK_POINTS)
    var n = points.rows
    var d = points.cols
    var held = List[Float32]()
    var x = devices_x_f32(call.x, entry[].record.name, held)
    shard_features_admit(x.cols, d)
    var k_value = devices_param(entry, "n_neighbors")
    var k = Int(k_value.integer) if k_value.kind == SCHEMA_VALUE_INT else 5
    if query:
        var at_k = _keyword(keys, values, "n_neighbors")
        if at_k >= 0 and values[at_k].kind == SCHEMA_VALUE_INT and Int(values[at_k].integer) > 0:
            k = Int(values[at_k].integer)
    reference_k_admit(True, k, n)
    var cell_limit = reference_cell_limit(n, d)
    var n_dev = len(devices)
    var width = reference_width(cell_limit, n, n_dev, True, ref_width)
    var ranges = shard_bounds(n, width, "")
    var n_ranges = len(ranges) // 2
    var rows = x.rows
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
    var block_keys = List[String]()
    var block_values = List[SchemaValue]()
    # the blocks' construction n_neighbors is the narrowest block's width (every query passes its own block's kb, so it
    # is never read for a result): a last block with fewer rows than k must still fit
    _block_values(entry, k_block, block_keys, block_values)
    var errors = List[String](length=n_dev, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var widths_at = Int(widths.unsafe_ptr())
    var cand_d_at = Int(cand_d.unsafe_ptr())
    var cand_i_at = Int(cand_i.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var keys_at = Int(MutPointer(to=block_keys))
    var values_at = Int(MutPointer(to=block_values))
    var nn_index = schema_find_cached(String("NearestNeighbors"))
    if nn_index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'NearestNeighbors' in this library's schema")
    var source = handle
    var points_data = points.data
    var x_data = x.data
    # lane w709: a state with metric_params splits its rows as it searches them, moved into the metric's space by the one
    # map of its fit, and the queries are moved by the same map once here (a block that made its own map would round
    # differently). One export asked per call; nothing moved without metric_params
    var moved = member_block_view(entry[].plan, entry[].state, _NB_BLOCK_SPACE_POINTS)
    var moved_x = List[Float32]()
    if moved.rows > 0:
        points_data = moved.data
        moved_x = List[Float32](length=max(rows * d, 1), fill=Float32(0.0))
        var move = MemberCall(entry[].plan.route, entry[].state)
        move.x = MemberMatrix(x_data, rows, d, MEMBER_F32)
        move.dst = MemberMatrix(Int(moved_x.unsafe_ptr()), rows, d, MEMBER_F32)
        move.flags = MEMBER_FAMILY_QUERY
        move.block = _NB_QUERY_SPACE_ROWS
        _ = member_call(entry[].plan.member, MEMBER_OP_PREDICT, move)
        x_data = Int(moved_x.unsafe_ptr())

    def _unit(dev: Int) {imm errors_at, imm ranges_at, imm widths_at, imm cand_d_at, imm cand_i_at, imm devices_at,
                         imm keys_at, imm values_at, imm nn_index, imm source, imm epoch, imm n_dev, imm n_ranges,
                         imm points_data, imm d, imm x_data, imm rows, imm step}:
        try:
            if dev >= n_ranges:
                return  # block r is device r mod D's: a device past the last block has none
            var device = ParIntP(unsafe_from_address=devices_at)[unsafe_offset=dev]
            var b = ParIntP(unsafe_from_address=ranges_at)
            ref keys_u = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=keys_at)[]
            ref values_u = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=values_at)[]
            par_unit_enter(device)
            try:
                for r in range(dev, n_ranges, n_dev):  # driver-loop: over this device's reference blocks
                    var lo = b[unsafe_offset=2 * r]
                    var hi = b[unsafe_offset=2 * r + 1]
                    var kb = ParIntP(unsafe_from_address=widths_at)[unsafe_offset=r]
                    # THE DEVICE'S BLOCK: placed once per fit of the estimator (module note)
                    var cached = True
                    var at = par_twin_take(source, epoch, device, PAR_TWIN_BLOCK, lo, hi)
                    if at == 0:
                        var made = member_host_new_named(nn_index, keys_u, values_u)
                        var fit = MemberCall(made.plan.route, made.state)
                        fit.x = MemberMatrix(points_data + lo * d * 4, hi - lo, d, MEMBER_F32)
                        fit.flags = 0
                        var fitted = MemberFitKept()
                        try:
                            member_host_fit(made.plan, made.record, fit, List[String](), List[SchemaValue](), fitted)
                        except fit_error:
                            par_twin_free(made)
                            raise fit_error^
                        made.record.keep_fit(fitted)
                        made.record.fitted = True
                        at = par_twin_heap(made^)
                        cached = par_twin_put(source, epoch, device, PAR_TWIN_BLOCK, lo, hi, at)
                    try:
                        ref twin = _NamedP(unsafe_from_address=at)[]
                        var qkeys: List[String] = [String("n_neighbors"), String("return_distance")]
                        var qvalues = List[SchemaValue]()
                        qvalues.append(_int_key(kb))
                        qvalues.append(_bool_key(True))
                        var dist_at = Int((MutPointer[List[Float32], MutUntrackedOrigin](
                            unsafe_from_address=cand_d_at).unsafe_offset(r))[].unsafe_ptr())
                        var ids_at = Int((MutPointer[List[Int64], MutUntrackedOrigin](
                            unsafe_from_address=cand_i_at).unsafe_offset(r))[].unsafe_ptr())
                        var first = 0
                        while first < rows:  # driver-loop: over the query row blocks (rows_per_shard)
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
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(dev))[] = String(error)

    par_dispatch(_unit, n_dev)
    _ = len(ranges)  # read through their addresses by the units: alive past the dispatch
    _ = len(widths)
    _ = len(block_keys)
    _ = len(block_values)
    _ = len(held)  # X's cast, read by the units
    _ = len(moved_x)  # the moved queries, read by the units
    par_errors_raise(errors)
    # the merged neighbours: float32 distance bits and uint32 global rows, rows x k
    var merged_d = List[UInt32](length=max(rows * k, 1), fill=UInt32(0))
    var merged_i = List[UInt32](length=max(rows * k, 1), fill=UInt32(0))
    _topk_merge(cand_d, cand_i, ranges, widths, rows, k, Int(merged_d.unsafe_ptr()), Int(merged_i.unsafe_ptr()))
    _ = len(cand_d)
    _ = len(cand_i)
    if query:
        _kneighbors_out(call, second, merged_d, merged_i, rows, k)
        return
    _vote(entry, operation, call, merged_d, merged_i, rows, k, n)


def _topk_merge(cand_d: List[List[Float32]], cand_i: List[List[Int64]], ranges: List[Int], widths: List[Int],
                rows: Int, k: Int, od: Int, oi: Int) raises:
    """Every query row's k nearest among the blocks' candidates (the base image's `shard_topk_merge_f32`: the
    (distance bits, global row) order, refusing a local id outside its block and a row with fewer than k), over chunks
    of _MERGE_ROWS query rows on the host's workers: each chunk its own table of the blocks' five words (addresses
    moved to the chunk's first row). One pass per query row. (Moved unchanged from parallel/parallel_member.mojo.)"""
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
            var kb = w[unsafe_offset=r]
            table[5 * r] = Int64(Int((MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=d_at)
                                      .unsafe_offset(r))[].unsafe_ptr()) + lo * kb * 4)
            table[5 * r + 1] = Int64(Int((MutPointer[List[Int64], MutUntrackedOrigin](unsafe_from_address=i_at)
                                          .unsafe_offset(r))[].unsafe_ptr()) + lo * kb * 8)
            table[5 * r + 2] = Int64(b[unsafe_offset=2 * r])
            table[5 * r + 3] = Int64(b[unsafe_offset=2 * r + 1])
            table[5 * r + 4] = Int64(kb)
        var rc = 0
        try:
            rc = shard_topk_merge_f32_host_run(Int(table.unsafe_ptr()), count, hi - lo, k, od + lo * k * 4,
                                               oi + lo * k * 4)
        except:
            rc = 3
        _ = len(table)
        (ParIntP(unsafe_from_address=status_at).unsafe_offset(t))[] = rc

    host_parallelize(_chunk, tasks, 32 * rows * k * count)  # a row: its k candidates of every block ordered
    for t in range(tasks):  # driver-loop: over the merge chunks' outcomes
        if status[t] == 3:
            raise Error("RuntimeError: mojolearn core: the reference blocks' top-k merge was refused")
        reference_merge_admit(status[t])


def _kneighbors_out(mut call: MemberCall, second: MemberMatrix, merged_d: List[UInt32], merged_i: List[UInt32],
                    rows: Int, k: Int) raises:
    """kneighbors' answer: the merged distances (their float32 bits) into the caller's dst (none with
    return_distance=False), the global rows widened into the second output (int64, or int32 as asked). One pass."""
    var dst = call.dst
    if dst.given():
        if not dst.dense_host(MEMBER_F32) or dst.rows != rows or dst.cols != k:
            raise Error("ValueError: kneighbors writes its distances as float32 n_queries x n_neighbors")
        unsafe_memcpy(dest=_U8P(unsafe_from_address=dst.data), src=_U8P(unsafe_from_address=Int(merged_d.unsafe_ptr())),
                      count=4 * rows * k)
    var ids = second if second.given() else call.y
    if ids.given():
        if ids.rows != rows or ids.cols != k:
            raise Error("ValueError: kneighbors writes its indices as n_queries x n_neighbors")
        member_convert(Int(merged_i.unsafe_ptr()), MEMBER_I32, k, ids.data, ids.dtype, rows, k, False)
    _ = len(merged_d)
    _ = len(merged_i)


def _vote(entry: MemberStatePtr, operation: Int, mut call: MemberCall, merged_d: List[UInt32],
          merged_i: List[UInt32], rows: Int, k: Int, n: Int) raises:
    """predict / predict_proba on the merged neighbours: the estimator's own vote (the neighbors table of its route,
    neighbors/neighbors_knn_run.mojo `knn_vote_classify_run` / `knn_vote_regress_run`), its targets the state's (block
    FAMILY+1, outputs x rows), its weights word its NEW word 4; a classifier's codes decoded to its labels as its own
    predict decodes them. One vote call. (Moved unchanged from parallel/parallel_member.mojo.)"""
    var targets = member_block_view(entry[].plan, entry[].state, _NB_BLOCK_TARGETS)
    var outputs = max(targets.rows, 1)
    var weights = Int(entry[].plan.params[4]) if len(entry[].plan.params) > 4 else 0
    var vote_entry = entry[].plan.route.entry.call
    var dist_at = Int(merged_d.unsafe_ptr())
    var ids_at = Int(merged_i.unsafe_ptr())
    var dst = call.dst
    if entry[].record.role == SCHEMA_ESTIMATOR_REGRESSOR:
        var values_held = List[Float32](length=max(rows * outputs, 1), fill=Float32(0.0))
        knn_vote_regress_run(vote_entry, dist_at, ids_at, targets.data, Int(values_held.unsafe_ptr()), n, rows, k,
                             outputs, weights)
        member_convert(Int(values_held.unsafe_ptr()), MEMBER_F32, outputs, dst.data, dst.dtype, rows, outputs, False)
        _ = len(values_held)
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
        # a classifier fitted on class codes keeps no labels and its plan no class count (the plan is the
        # construction's); the count its last fit saw is the record's fitted shape [features, outputs, classes]
        var classes = entry[].plan.classes
        if classes < 1 and len(entry[].record.fitted_shape) >= 3:
            classes = entry[].record.fitted_shape[2]
        counts.append(classes)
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


# ------------------------------------------------------------ THE IVF PARTS (was the retired distributed IVF holder)


def _ivf_shard(entry: MemberStatePtr, shards: ParIvfShardsP, devices: List[Int]) raises:
    """The index cut over the devices (was parallel/parallel_member.mojo `_ivf_shard`, the old from_index): the index's
    arrays exported once, its plan (ivf/index_arrays_impl.mojo `ivf_shard_plan_host`: min(D, n) contiguous parts of the
    stored rows, each part's list offsets and local ids, the global-id map), each part PREPARED on its device (the
    devices together); only the parts' handles and the id map are kept, in `shards`. Once per fit and device list."""
    var scalars = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_SCALARS)
    var s = _F64P(unsafe_from_address=scalars.data)
    var n = Int(s[unsafe_offset=0])
    var n_lists = Int(s[unsafe_offset=1])
    var metric = Int(s[unsafe_offset=7])
    var centers = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_CENTERS)
    var dim = centers.cols
    var offsets = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_OFFSETS)
    var indices = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_INDICES)
    var norms = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_NORMS)
    var data = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_LIST_DATA)
    var probes = devices_param(entry, "n_probes")
    if probes.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: IVFIndex search over several devices requires the index's n_probes (an int)")
    var k_value = devices_param(entry, "n_neighbors")
    shards[].n_probes = Int(probes.integer)
    shards[].k = Int(k_value.integer) if k_value.kind == SCHEMA_VALUE_INT else 8
    shards[].n_features = dim
    shards[].n_lists = n_lists
    shards[].metric = metric
    shards[].ivf_plan = entry[].plan.copy()
    var parts = ivf_parts_count(len(devices), n)
    var l1 = n_lists + 1
    var soff = List[Int32](length=max(parts * l1, 1), fill=Int32(0))
    var local = List[Int32](length=max(n, 1), fill=Int32(0))
    shards[].id_map = List[Int32](length=max(n, 1), fill=Int32(0))
    var status = ivf_shard_plan_host(_I32P(unsafe_from_address=indices.data), _I32P(unsafe_from_address=offsets.data),
                                     _I32P(unsafe_from_address=Int(soff.unsafe_ptr())),
                                     _I32P(unsafe_from_address=Int(local.unsafe_ptr())),
                                     _I32P(unsafe_from_address=Int(shards[].id_map.unsafe_ptr())), n, n_lists, parts)
    ivf_offsets_admit(status)
    shards[].part_handles = List[Int](length=parts, fill=0)
    shards[].part_devices = List[Int](capacity=parts)
    shards[].part_rows = List[Int](capacity=parts)
    shards[].part_starts = List[Int](capacity=parts)
    for p in range(parts):  # driver-loop: over the parts (their rows and devices)
        var lo = ivf_part_start(p, n, parts)
        var hi = ivf_part_start(p + 1, n, parts)
        shards[].part_starts.append(lo)
        shards[].part_rows.append(hi - lo)
        shards[].part_devices.append(devices[p])
    var errors = List[String](length=parts, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var shards_at = Int(shards)
    var soff_at = Int(soff.unsafe_ptr())
    var local_at = Int(local.unsafe_ptr())
    var centers_at = centers.data
    var norms_at = norms.data
    var data_at = data.data

    def _prepare(p: Int) {imm errors_at, imm shards_at, imm soff_at, imm local_at, imm centers_at, imm norms_at,
                          imm data_at, imm dim, imm n_lists, imm metric, imm l1}:
        var h = ParIvfShardsP(unsafe_from_address=shards_at)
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
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(p))[] = String(error)

    par_dispatch(_prepare, parts)
    _ = len(soff)  # read by the preparation through its address: alive past the dispatch
    _ = len(local)
    try:
        par_errors_raise(errors)
    except error:
        par_ivf_shards_release(shards)
        raise error^


def devices_ivf_search(entry: MemberStatePtr, handle: Int, mut call: MemberCall, second: MemberMatrix,
                       devices: List[Int]) raises -> Bool:
    """IVFIndex.search over the devices (was bindings/parallel_shard_native_door.mojo `_ivf_search`, then
    parallel/parallel_member.mojo `_ivf_search`, in its order): the index's PARTS for this fit and device list
    (PAR_TWIN_IVF: cut and prepared at the first search, `_ivf_shard`, and reused by every later search); the queries,
    the features; every part's partial search on its device (together, with the index's n_neighbors and n_probes), the
    parts merged per query row by (distance, original id), cosine distances finalized; the distances into dst, the
    original ids into the second output. False for an unfitted state or one not made by name (the index's own search
    refuses it in its words)."""
    if not entry[].record.fitted or not entry[].record.named() or not call.x.given():
        return False
    if call.array_count > 0:
        raise _several(entry[].record.name, "search with a filter")
    var held = List[Float32]()
    var x = devices_x_f32(call.x, entry[].record.name, held)
    par_twin_sweep()
    var epoch = par_epoch(entry)
    var cached = True
    var at = par_twin_take_on(handle, epoch, PAR_TWIN_IVF, devices)
    if at == 0:
        at = par_ivf_shards_heap()
        try:
            _ivf_shard(entry, ParIvfShardsP(unsafe_from_address=at), devices)
        except error:
            par_ivf_shards_free(at)
            raise error^
        cached = par_twin_put_on(handle, epoch, PAR_TWIN_IVF, devices, at)
    var merged_counts = List[Int32]()
    try:
        _ivf_search(ParIvfShardsP(unsafe_from_address=at), x, call, second, merged_counts)
    finally:
        if cached:
            par_twin_give(at, True)
        else:
            par_ivf_shards_free(at)  # another call cached the same parts meanwhile: this call's own go
    _ = len(held)
    # audit w540-p4a: the index's `n_candidates_` is this search's (the parts' counts merged per query), as after a
    # search on one device; the lane left the last one-device search's counts in place, so a read after a search over
    # devices answered another search's (cluster/ann_member_form.mojo `ann_member_set_candidates`). One member call
    var give = MemberCall(entry[].plan.route, entry[].state)
    give.block = _IVF_BLOCK_CANDIDATES
    give.flags = 0
    give.x = MemberMatrix(Int(merged_counts.unsafe_ptr()), 1, x.rows, MEMBER_I32)
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, give)
    _ = len(merged_counts)  # read through its address above (AGENTS.md part 6)
    return True


def _ivf_search(shards: ParIvfShardsP, x: MemberMatrix, mut call: MemberCall, second: MemberMatrix,
                mut merged_counts: List[Int32]) raises:
    """One search over the kept parts (module note THE IVF PARTS)."""
    ivf_queries_admit(x.rows)
    ivf_features_admit(x.cols, shards[].n_features)
    var m = x.rows
    var k = shards[].k
    var parts = len(shards[].part_handles)
    var dist = List[List[Float32]](capacity=parts)
    var ids = List[List[Int32]](capacity=parts)
    var counts = List[List[Int32]](capacity=parts)
    for _ in range(parts):  # driver-loop: one answer buffer set per part
        dist.append(List[Float32](length=max(m * k, 1), fill=Float32(0.0)))
        ids.append(List[Int32](length=max(m * k, 1), fill=Int32(0)))
        counts.append(List[Int32](length=max(m, 1), fill=Int32(0)))
    var errors = List[String](length=parts, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var shards_at = Int(shards)
    var dist_at = Int(dist.unsafe_ptr())
    var ids_at = Int(ids.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())
    var q_at = x.data

    def _part(p: Int) {imm errors_at, imm shards_at, imm dist_at, imm ids_at, imm counts_at, imm q_at, imm m, imm k}:
        var h = ParIvfShardsP(unsafe_from_address=shards_at)
        try:
            par_unit_enter(h[].part_devices[p])
            try:
                ivf_index_search_call(h[].ivf_plan.route.third.call, h[].part_handles[p], q_at,
                    Int((MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=dist_at).unsafe_offset(p))[].unsafe_ptr()),
                    Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=ids_at).unsafe_offset(p))[].unsafe_ptr()),
                    Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=counts_at).unsafe_offset(p))[].unsafe_ptr()),
                    0, IvfIndexWords(h[].part_rows[p], h[].n_features, h[].n_lists, h[].metric), m, k, h[].n_probes,
                    True)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(p))[] = String(error)

    par_dispatch(_part, parts)
    par_errors_raise(errors)
    if not call.dst.dense_host(MEMBER_F32) or call.dst.rows != m or call.dst.cols != k:
        raise Error("ValueError: search writes its distances as float32 n_queries x n_neighbors")
    var od = call.dst.data
    var oi = List[Int32](length=max(m * k, 1), fill=Int32(0))
    # the merged candidate counts, one per query: the caller hands them to the index (its `n_candidates_`)
    merged_counts = List[Int32](length=max(m, 1), fill=Int32(0))
    _ivf_merge(shards, dist, ids, counts, m, k, od, Int(oi.unsafe_ptr()), Int(merged_counts.unsafe_ptr()))
    _ = len(dist)
    _ = len(ids)
    _ = len(counts)
    _ = len(merged_counts)
    if ivf_cosine_finalize(shards[].metric):
        _ivf_finalize(od, m * k, shards[].metric)
    var out_ids = second if second.given() else call.y
    if out_ids.given():
        member_convert(Int(oi.unsafe_ptr()), MEMBER_I32, k, out_ids.data, out_ids.dtype, m, k, False)
    _ = len(oi)


def _ivf_merge(shards: ParIvfShardsP, dist: List[List[Float32]], ids: List[List[Int32]], counts: List[List[Int32]],
               m: Int, k: Int, od: Int, oi: Int, oc: Int) raises:
    """The parts' candidates merged per query row by (distance, original id) (`ivf_merge_shards_host`), over chunks of
    _MERGE_ROWS query rows on the host's workers (each chunk's part addresses moved to its first row). (Moved unchanged
    from parallel/parallel_member.mojo.)"""
    var parts = len(dist)
    var tasks = (m + _MERGE_ROWS - 1) // _MERGE_ROWS
    var status = List[Int](length=max(tasks, 1), fill=0)
    var status_at = Int(status.unsafe_ptr())
    var dist_at = Int(dist.unsafe_ptr())
    var ids_at = Int(ids.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())
    # the parts' id-map addresses and row counts are the same for every chunk: built ONCE per search here and read by
    # every chunk through their addresses
    var sm = List[Int](capacity=parts)
    var sn = List[Int](capacity=parts)
    for p in range(parts):  # small-loop(the parts: one per device)
        sm.append(Int(shards[].id_map.unsafe_ptr()) + 4 * shards[].part_starts[p])
        sn.append(shards[].part_rows[p])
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
            sd.append(Int((MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=dist_at).unsafe_offset(p))[]
                          .unsafe_ptr()) + 4 * lo * k)
            si.append(Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=ids_at).unsafe_offset(p))[]
                          .unsafe_ptr()) + 4 * lo * k)
            sc.append(Int((MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=counts_at).unsafe_offset(p))[]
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
        (ParIntP(unsafe_from_address=status_at).unsafe_offset(t))[] = rc

    if tasks > 0:
        host_parallelize(_chunk, tasks, 32 * m * k * parts)
    _ = len(sm)  # read through sm_at / sn_at by the chunks: alive past the dispatch
    _ = len(sn)
    for t in range(tasks):  # driver-loop: over the merge chunks' outcomes
        ivf_merge_admit(status[t])


def _ivf_finalize(od: Int, count: Int, metric: Int) raises:
    """Cosine distances finalized in place (`ivf_finalize_distances_host`), over chunks on the host's workers. (Moved
    unchanged from parallel/parallel_member.mojo.)"""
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
            (ParIntP(unsafe_from_address=failed_at).unsafe_offset(t))[] = 1

    if tasks > 0:
        host_parallelize(_part, tasks, 8 * count)
    for t in range(tasks):  # driver-loop: over the chunks' outcomes
        if failed[t] != 0:
            raise Error("RuntimeError: mojolearn core: the IVF distances' finalization was refused")
