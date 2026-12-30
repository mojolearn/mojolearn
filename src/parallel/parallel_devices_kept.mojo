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
(no copy), the merges (the reference blocks' and the IVF parts': one launch on the first device,
neighbors/parts_merge_device.mojo, lane w1139). A device's copy, block or part is made once
per fit, never per call. Nothing per row in a serial loop. State: none of its own (the twin cache is
core/par_twin_cache.mojo's): a CPU and a GPU library may both compile this file (the CPU library never reaches it:
core/member_devices.mojo resolves `devices` to nothing there).
"""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberMatrix, member_block_view, member_call, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_IMPORT, MEMBER_OP_EXPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F32,
    MEMBER_I32,
    MEMBER_I64, member_dtype_bytes,
)
from core.member_state_entry import MemberStatePtr
from core.member_host_door import (
    MemberNamed, member_host_call, member_host_new_named, member_host_fit, member_host_as_given,
)
from core.member_schema_state import MemberFitKept
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NONE,
    SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_REGRESSOR,
)
from core.member_schema_cache import schema_find_cached
from core.member_labels import member_labels_decode_rows, member_labels_decode_columns
from core.device_plan import DevicePlanHold, device_plan_hold, device_plan_release
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_route_rule import MEMBER_ROUTE_MODE  # audit w540-p4a: a fast library's inference_engine='auto'
from core.member_convert import member_convert
from core.result_store import ResultArray
from parallel.parallel_drive import (
    ParIntP, ParStrP, par_epoch, par_twin_sweep, par_twin_take, par_twin_put, par_twin_give, par_twin_heap,
    par_twin_fitted, par_twin_free, par_coop_enter, par_coop_exit, par_dispatch, par_unit_enter, par_unit_exit,
    par_errors_raise, par_rows_call, par_twin_take_on, par_twin_put_on, PAR_TWIN_BLOCK, PAR_TWIN_POOLED, PAR_TWIN_IVF,
)
from core.member_host_sparse import MemberSparseHeld
from parallel.parallel_devices_shard import (
    devices_param, devices_int_value, devices_rows_call, devices_x_dense, devices_x_f32, devices_host_operand,
)
from parallel.parallel_shard_common_run import shard_bounds
from parallel.parallel_shard_native_run import (
    reference_algorithm_admit, reference_k_admit, reference_cell_limit, reference_width, reference_block_k,
    shard_features_admit, ivf_parts_count, ivf_queries_admit, ivf_features_admit,
)
from parallel.parallel_ivf_parts import ParIvfShardsP, par_ivf_shards_heap, par_ivf_shards_free, par_ivf_shards_release
from ivf.ivf_entry_table import (
    IvfIndexWords, IvfIndexSpans, ivf_parts_admit_call, ivf_part_prepare_call, ivf_parts_room_call, ivf_part_search_call,
    ivf_parts_merge_call, ivf_parts_room_free_call, ivf_part_start,
)
from neighbors.fp_words import KNN_DIST_FP_TANIMOTO
from neighbors.neighbors_entry_table import (
    nb_room_close_call, nb_room_merge_call, nb_room_open_call, nb_row_starts_join_call,
)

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
#: lane w1139 (cluster/neighbors_member.mojo NB_QUERY_KNEIGHBORS_ROOM, NB_QUERY_VOTE_ROOM): a block's nearest rows into a
#: room of the first device, and the estimator's vote on the rows merged there
comptime _NB_QUERY_KNEIGHBORS_ROOM = 12
comptime _NB_QUERY_VOTE_ROOM = 13
#: the most candidates one room holds, eight bytes each (a float32 distance and a uint32 row); a search with more takes its
#: queries in stretches, a room each. WHY A BOUND: the room lies beside the first device's own fitted rows and its size is
#: the caller's queries times parts times k, so without one a long list of queries takes all the memory that is left. WHY
#: 2^27 (one GiB): what a stretch costs besides its candidates is fixed (one more room, two waits, one merge launch: under
#: a millisecond), while a full room's candidates alone take tens of milliseconds to cross a PCIe link, so a larger room
#: would save about one part in a hundred; and one GiB fits beside the rows on the smallest device we serve (eight GiB). It
#: is a bound on bytes: no count of queries, parts or neighbors is special, and a merge's int32 cell index is far above it
comptime _ROOM_CELLS = 1 << 27
#: the IVFIndex member form's fitted blocks (cluster/ann_member_form.mojo ANN_BLOCK_*: FAMILY + offset)
comptime _IVF_BLOCK_CENTERS = MEMBER_BLOCK_FAMILY
comptime _IVF_BLOCK_OFFSETS = MEMBER_BLOCK_FAMILY + 1
comptime _IVF_BLOCK_INDICES = MEMBER_BLOCK_FAMILY + 2
comptime _IVF_BLOCK_NORMS = MEMBER_BLOCK_FAMILY + 8
comptime _IVF_BLOCK_LIST_DATA = MEMBER_BLOCK_FAMILY + 13
comptime _IVF_BLOCK_CANDIDATES = MEMBER_BLOCK_FAMILY + 5  # ANN_BLOCK_CANDIDATES: `n_candidates_` (audit w540-p4a)
comptime _IVF_BLOCK_RESIDENT = MEMBER_BLOCK_FAMILY + 15  # ANN_BLOCK_RESIDENT: the handle of the index on a device, or 0
#: the neighbors' query rows per block when `rows_per_shard` is None (the retired parallel query holder' and the retired reference-sharded k-NN holder'
#: default, 128)
comptime DEVICES_NEIGHBORS_ROWS = 128
#: the forests' groves pool spans at most this many devices (ensemble/forest_inference_pool.mojo `forest_device_count`;
#: the retired forest predictor holder's limit)
comptime _FOREST_MAX_DEVICES = 64

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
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
    JOINED in input order: `indptr` the blocks' row starts each shifted by the entries before the block (on the first
    device, one launch: lane w1139; a host loop over the rows before), `indices` and `distances` the blocks' entries end
    to end, appended to the call's kept outputs as the one-device call appends them. One copy of each block's fields."""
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
    # the blocks' row starts end to end, each from 0, and their lengths: joined on the first device below
    var raw = List[Int32](length=rows + len(blocks), fill=Int32(0))
    var lengths = List[Int64](capacity=len(blocks))
    var ids = List[UInt8](length=max(8 * total, 8), fill=UInt8(0))
    var dist = List[UInt8](length=max(4 * total, 4), fill=UInt8(0))
    var row = 0
    var at = 0
    for r in range(len(blocks)):  # driver-loop: over the row blocks, in input order (one copy a field)
        ref fields = blocks[r]
        var p = _field_at(fields, "indptr")
        var i = _field_at(fields, "indices")
        var n_rows = len(fields[p].data) // 4 - 1
        var count = len(fields[i].data) // 8
        if row + n_rows > rows:
            raise Error("RuntimeError: mojolearn core: the radius blocks answered more than " + String(rows) + " rows")
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(raw.unsafe_ptr()) + 4 * (row + r)),
                      src=_U8P(unsafe_from_address=Int(fields[p].data.unsafe_ptr())), count=4 * (n_rows + 1))
        lengths.append(Int64(n_rows + 1))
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
    var joining = _first_device(devices[0])
    try:
        nb_row_starts_join_call(entry[].plan.route.entry.call, Int(raw.unsafe_ptr()), len(raw), Int(lengths.unsafe_ptr()),
                                len(lengths), Int(indptr.unsafe_ptr()), rows + 1)
    finally:
        device_plan_release(joining)
    _ = len(raw)  # read through their addresses by the call
    _ = len(lengths)
    # the joined fields in the first block's order (the member's own order of its outputs)
    for f in range(len(blocks[0])):  # small-loop(a block's few fields)
        if f == p0:
            var starts = List[UInt8]()
            swap(starts, indptr)  # the joined words themselves, not a copy of them (each field is appended once)
            kept.append(_joined(starts^, blocks[0][f], rows + 1))
        elif f == i0:
            var joined_ids = List[UInt8]()
            swap(joined_ids, ids)
            kept.append(_joined(joined_ids^, blocks[0][f], total))
        elif f == d0:
            var joined_dist = List[UInt8]()
            swap(joined_dist, dist)
            kept.append(_joined(joined_dist^, blocks[0][f], total))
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
    together) into its place in a room on the first device, device to device, and the first device merges them per query
    row by (the distance the search selects by, the fitted row) (neighbors/parts_merge_device.mojo, the merge of the IVF
    parts too): kneighbors' answer is downloaded from there; predict / predict_proba vote on the merged neighbours where
    they lie with the estimator's own vote. No candidate and no merged neighbour of a vote passes through this function.
    No device holds more than its blocks of the fitted rows, the first device the room beside them (`_room_rows`). The
    answers are the estimator's own (lane w1139: the candidates of every block were downloaded and merged by the host's
    workers, and a vote uploaded the merged neighbours again)."""
    var algorithm = devices_param(entry, "algorithm")
    reference_algorithm_admit(True, algorithm.text.copy() if algorithm.kind == SCHEMA_VALUE_TEXT else String("auto"))
    var metric = Int(entry[].plan.params[2])  # (NEW word 2)
    # a fingerprint metric's rows are read as the fit's walk gives them, rows x features (by name they are one row of words:
    # lane w1139; the reference blocks of a fingerprint fit were refused for their feature count)
    var points = _fingerprint_rows(entry) if metric >= KNN_DIST_FP_TANIMOTO else member_block_view(
        entry[].plan, entry[].state, _NB_BLOCK_POINTS)
    var n = points.rows
    var d = points.cols
    var held = List[Float32]()
    var xg = List[UInt8]()
    var x = MemberMatrix()
    if metric == KNN_DIST_FP_TANIMOTO:
        # packed bits in the caller's own words: every block's search admits them and their width (`_fp_x`)
        x = member_host_as_given(call.x, xg)
        devices_host_operand(x, "X", entry[].record.name)
    else:
        x = devices_x_f32(call.x, entry[].record.name, held)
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
    var answer = _ReferenceAnswer(entry, operation, query, call, second, rows, k)
    if rows < 1:
        return
    # block r answers min(k, its rows) candidates of every query row
    var widths = List[Int](capacity=n_ranges)
    var k_block = k
    for r in range(n_ranges):  # driver-loop: over the reference blocks (their widths)
        var kb = reference_block_k(k, ranges[2 * r], ranges[2 * r + 1])
        widths.append(kb)
        k_block = min(k_block, kb)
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
    var devices_at = Int(devices.unsafe_ptr())
    var keys_at = Int(MutPointer(to=block_keys))
    var values_at = Int(MutPointer(to=block_values))
    var nn_index = schema_find_cached(String("NearestNeighbors"))
    if nn_index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'NearestNeighbors' in this library's schema")
    var source = handle
    # lane w709: a state with metric_params splits its rows as it searches them, moved into the metric's space by the one
    # map of its fit, and the queries are moved by the same map once here (a block that made its own map would round
    # differently). One export asked per call; nothing moved without metric_params
    var moved = member_block_view(entry[].plan, entry[].state, _NB_BLOCK_SPACE_POINTS)
    var moved_x = List[Float32]()
    if moved.rows > 0:
        points = MemberMatrix(moved.data, n, d, MEMBER_F32)
        moved_x = List[Float32](length=max(rows * d, 1), fill=Float32(0.0))
        var move = MemberCall(entry[].plan.route, entry[].state)
        move.x = x
        move.dst = MemberMatrix(Int(moved_x.unsafe_ptr()), rows, d, MEMBER_F32)
        move.flags = MEMBER_FAMILY_QUERY
        move.block = _NB_QUERY_SPACE_ROWS
        _ = member_call(entry[].plan.member, MEMBER_OP_PREDICT, move)
        x = MemberMatrix(Int(moved_x.unsafe_ptr()), rows, d, MEMBER_F32)
    # the queries of one room: all of them, or a stretch of them where their candidates pass the room's bound
    var stretch = _room_rows(n_ranges, k, step)
    # what the units of one dispatch read: the room's first query, its queries, its number
    var now: List[Int] = [0, 0, 0]
    var now_at = Int(now.unsafe_ptr())

    def _unit(dev: Int) {imm errors_at, imm ranges_at, imm widths_at, imm devices_at, imm keys_at, imm values_at,
                         imm nn_index, imm source, imm epoch, imm n_dev, imm n_ranges, imm points, imm x, imm step,
                         imm now_at}:
        try:
            if dev >= n_ranges:
                return  # block r is device r mod D's: a device past the last block has none
            var from_row = ParIntP(unsafe_from_address=now_at)[unsafe_offset=0]
            var m = ParIntP(unsafe_from_address=now_at)[unsafe_offset=1]
            var room = ParIntP(unsafe_from_address=now_at)[unsafe_offset=2]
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
                        fit.x = points.rows_from(lo, hi - lo)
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
                        # k, the room, the block's place in it, the first query's row there, the block's first fitted row
                        var words: List[Int64] = [Int64(kb), Int64(room), Int64(r), Int64(0), Int64(lo)]
                        var first = 0
                        while first < m:  # driver-loop: over the query row blocks (rows_per_shard)
                            var end = min(m, first + step)
                            words[3] = Int64(first)
                            var q = MemberCall(twin.plan.route, twin.state)
                            q.x = x.rows_from(from_row + first, end - first)
                            q.y = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_I64)
                            q.flags = MEMBER_FAMILY_QUERY
                            q.block = _NB_QUERY_KNEIGHBORS_ROOM
                            _ = member_call(twin.plan.member, MEMBER_OP_PREDICT, q)
                            first = end
                        _ = len(words)  # read through its address by the member
                    finally:
                        par_twin_give(at, cached)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(dev))[] = String(error)

    var root = devices[0]
    while now[0] < rows:  # driver-loop: over the rooms (one, unless the candidates pass its bound)
        now[1] = min(rows - now[0], stretch)
        now[2] = _room_open(entry, root, n_ranges, now[1], k)
        try:
            par_dispatch(_unit, n_dev)
            par_errors_raise(errors)
            answer.take(entry, root, now[2], metric, x, now[0], now[1])
        finally:
            _room_free(entry, root, now[2])
        now[0] += now[1]
    _ = len(ranges)  # read through their addresses by the units: alive past the dispatches
    _ = len(widths)
    _ = len(block_keys)
    _ = len(block_values)
    _ = len(held)  # X's cast or reorder, read by the units
    _ = len(xg)
    _ = len(moved_x)  # the moved queries, read by the units
    answer.finish(entry)


def _fingerprint_rows(entry: MemberStatePtr) raises -> MemberMatrix:
    """A fingerprint fit's rows as its walk's first block gives them (cluster/neighbors_member.mojo, lane w1087): packed
    bytes, or MinMax's float32 counts, rows x features; a view, valid until the state's next fit. One member call."""
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.block = 0
    ask.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
    return ask.dst


def _room_rows(parts: Int, k: Int, step: Int) -> Int:
    """The queries one room takes: as many as keep its parts x queries x k candidates, eight bytes each, within
    _ROOM_CELLS (its note), in whole blocks of `step` queries where one fits. At least one query."""
    var fit = max(_ROOM_CELLS // (parts * k), 1)
    return fit // step * step if fit >= step else fit


def _room_open(entry: MemberStatePtr, root: Int, parts: Int, m: Int, k: Int) raises -> Int:
    """The room of one search, on the first device (neighbors/shard_room_device.mojo); its number."""
    var room = 0
    var opening = _first_device(root)
    try:
        room = nb_room_open_call(entry[].plan.route.entry.call, parts, m, k)
    finally:
        device_plan_release(opening)
    return room


def _room_free(entry: MemberStatePtr, root: Int, room: Int):
    """Free a search's room on its device (best effort, as `_ivf_room_free`). Once per room."""
    try:
        var closing = _first_device(root)
        try:
            nb_room_close_call(entry[].plan.route.entry.call, room)
        finally:
            device_plan_release(closing)
    except:
        pass


struct _ReferenceAnswer(Movable):
    """Where the answer of a search over reference blocks goes, resolved once per call: the caller's own arrays where they
    hold the words the first device writes, else this call's, converted once at the end (`finish`: a classifier's codes to
    its labels, row numbers to the caller's integer type). A room's queries [first, first + m) fill their rows
    (`take`)."""
    var dst: MemberMatrix
    var ids: MemberMatrix
    var query: Bool
    var proba: Bool
    var codes: Bool
    var columns: Int
    var values_at: Int
    var ids_at: Int
    var values: List[Float32]
    var words: List[Int32]

    def __init__(out self, entry: MemberStatePtr, operation: Int, query: Bool, call: MemberCall, second: MemberMatrix,
                 rows: Int, k: Int) raises:
        self.dst = call.dst
        self.ids = MemberMatrix()
        self.query = query
        self.proba = not query and operation == MEMBER_OP_PREDICT_PROBA
        self.codes = not query and not self.proba and entry[].record.role != SCHEMA_ESTIMATOR_REGRESSOR
        self.columns = k
        self.values_at = 0
        self.ids_at = 0
        self.values = List[Float32]()
        self.words = List[Int32]()
        if query:
            if self.dst.given():
                if not self.dst.dense_host(MEMBER_F32) or self.dst.rows != rows or self.dst.cols != k:
                    raise Error("ValueError: kneighbors writes its distances as float32 n_queries x n_neighbors")
                self.values_at = self.dst.data
            self.ids = second if second.given() else call.y
            if self.ids.given():
                if self.ids.rows != rows or self.ids.cols != k:
                    raise Error("ValueError: kneighbors writes its indices as n_queries x n_neighbors")
                if self.ids.dense_host(MEMBER_I32):
                    self.ids_at = self.ids.data
                else:
                    self.words = List[Int32](length=max(rows * k, 1), fill=Int32(0))
                    self.ids_at = Int(self.words.unsafe_ptr())
            return
        # predict: one column an output (the targets' block is outputs x fitted rows); predict_proba: the caller's columns
        self.columns = (self.dst.cols if self.proba
                        else max(member_block_view(entry[].plan, entry[].state, _NB_BLOCK_TARGETS).rows, 1))
        if self.codes:
            self.words = List[Int32](length=max(rows * self.columns, 1), fill=Int32(0))
            self.values_at = Int(self.words.unsafe_ptr())
        elif self.dst.dense_host(MEMBER_F32) and self.dst.rows == rows and self.dst.cols == self.columns:
            self.values_at = self.dst.data
        else:
            self.values = List[Float32](length=max(rows * self.columns, 1), fill=Float32(0.0))
            self.values_at = Int(self.values.unsafe_ptr())

    def take(mut self, entry: MemberStatePtr, root: Int, room: Int, metric: Int, x: MemberMatrix, first: Int, m: Int) raises:
        """The blocks' answers in `room` merged on the first device: kneighbors' rows downloaded into place, or the
        estimator's own vote on them there (cluster/neighbors_member.mojo NB_QUERY_VOTE_ROOM: its output checks, its class
        columns). One merge a room, and one vote."""
        var there = entry[].plan.route.entry.call
        var merging = _first_device(root)
        try:
            if self.query:
                # (an inner product's distances are turned back into products there)
                nb_room_merge_call(there, room, metric,
                                   self.values_at + 4 * first * self.columns if self.values_at != 0 else 0,
                                   self.ids_at + 4 * first * self.columns if self.ids_at != 0 else 0)
            else:
                nb_room_merge_call(there, room, metric, 0, 0)
                var words: List[Int64] = [Int64(room), Int64(1 if self.proba else 0)]
                var vote = MemberCall(entry[].plan.route, entry[].state)
                vote.x = x.rows_from(first, m)
                vote.y = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_I64)
                vote.dst = MemberMatrix(self.values_at + 4 * first * self.columns, m, self.columns,
                                        MEMBER_I32 if self.codes else MEMBER_F32)
                vote.flags = MEMBER_FAMILY_QUERY
                vote.block = _NB_QUERY_VOTE_ROOM
                _ = member_call(entry[].plan.member, MEMBER_OP_PREDICT, vote)
                _ = len(words)  # read through its address by the member
        finally:
            device_plan_release(merging)

    def finish(mut self, entry: MemberStatePtr) raises:
        """The caller's own types, once per call, over row tasks: nothing where the device wrote its arrays."""
        if self.query:
            if len(self.words) > 0:
                member_convert(self.ids_at, MEMBER_I32, self.columns, self.ids.data, self.ids.dtype, self.ids.rows,
                               self.columns, False)
        elif self.codes:
            ref labels = entry[].record.labels
            var rows = len(self.words) // self.columns
            if len(labels) > 1:
                member_labels_decode_columns(labels, self.values_at, self.dst.data, self.dst.dtype, rows, self.columns,
                                             False, MEMBER_I32)
            elif len(labels) == 1:
                member_labels_decode_rows(labels[0], self.values_at, self.dst.data, self.dst.dtype, rows, self.columns,
                                          False, MEMBER_I32)
            else:
                member_convert(self.values_at, MEMBER_I32, self.columns, self.dst.data, self.dst.dtype, rows,
                               self.columns, False)
        elif len(self.values) > 0:
            member_convert(self.values_at, MEMBER_F32, self.columns, self.dst.data, self.dst.dtype,
                           len(self.values) // self.columns, self.columns, False)
        _ = len(self.words)  # read through their addresses above
        _ = len(self.values)


# ------------------------------------------------------------ THE IVF PARTS (was the retired distributed IVF holder)


def _ivf_shard(entry: MemberStatePtr, shards: ParIvfShardsP, devices: List[Int], resident: Int) raises:
    """The index cut over the devices: min(D, n) contiguous parts of the stored rows, each made ON ITS DEVICE (the devices
    together; ivf/parts_device.mojo `ivf_part_prepare_run`) from the index that lies on a device (`resident`, its
    handle: the list vectors are not read back) or, for a loaded or an extended index (0), from its arrays in host memory,
    admitted once on the first device. Only the parts' handles are kept, in `shards`. Once per fit and device list."""
    var scalars = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_SCALARS)
    var s = _F64P(unsafe_from_address=scalars.data)
    var n = Int(s[unsafe_offset=0])
    var n_lists = Int(s[unsafe_offset=1])
    var metric = Int(s[unsafe_offset=7])
    var centers = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_CENTERS)
    var dim = centers.cols
    shards[].n_features = dim
    shards[].n_lists = n_lists
    shards[].metric = metric
    shards[].ivf_plan = entry[].plan.copy()
    var parts = ivf_parts_count(len(devices), n)
    shards[].part_handles = List[Int](length=parts, fill=0)
    shards[].part_devices = List[Int](capacity=parts)
    shards[].part_rows = List[Int](capacity=parts)
    for p in range(parts):  # driver-loop: over the parts (their rows and devices)
        shards[].part_rows.append(ivf_part_start(p + 1, n, parts) - ivf_part_start(p, n, parts))
        shards[].part_devices.append(devices[p])
    # the host arrays, for an index that lies in host memory only (their addresses are read by the calls below)
    var centers_at = 0
    var norms_at = 0
    var offsets_at = 0
    var indices_at = 0
    var data_at = 0
    if resident == 0:
        centers_at = centers.data
        norms_at = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_NORMS).data
        offsets_at = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_OFFSETS).data
        indices_at = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_INDICES).data
        data_at = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_LIST_DATA).data
        var first = _first_device(devices[0])
        try:
            ivf_parts_admit_call(shards[].ivf_plan.route.third.call,
                                 IvfIndexSpans(centers_at, norms_at, offsets_at, indices_at, data_at),
                                 IvfIndexWords(n, dim, n_lists, metric))
        finally:
            device_plan_release(first)
    var errors = List[String](length=parts, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var shards_at = Int(shards)

    def _prepare(p: Int) {imm errors_at, imm shards_at, imm resident, imm centers_at, imm norms_at, imm offsets_at,
                          imm indices_at, imm data_at, imm n, imm dim, imm n_lists, imm metric, imm parts}:
        var h = ParIvfShardsP(unsafe_from_address=shards_at)
        try:
            par_unit_enter(h[].part_devices[p])
            try:
                h[].part_handles[p] = ivf_part_prepare_call(h[].ivf_plan.route.third.call, resident,
                    IvfIndexSpans(centers_at, norms_at, offsets_at, indices_at, data_at),
                    IvfIndexWords(n, dim, n_lists, metric), parts, p)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(p))[] = String(error)

    par_dispatch(_prepare, parts)
    try:
        par_errors_raise(errors)
    except error:
        par_ivf_shards_release(shards)
        raise error^


def devices_ivf_search(entry: MemberStatePtr, handle: Int, mut call: MemberCall, second: MemberMatrix,
                       devices: List[Int]) raises -> Bool:
    """IVFIndex.search over the devices: the index's PARTS for this fit and device list (PAR_TWIN_IVF: cut and prepared
    at the first search, `_ivf_shard`, and reused by every later search), then `_ivf_search` with the index's own
    n_neighbors and n_probes: every part searched on its device, the parts merged per query by (squared distance, original
    id) and rooted on the first device; the distances into dst, the original ids into the second output: the one-device
    answer. False for an unfitted state or one not made by name (the index's own search refuses it in its words)."""
    if not entry[].record.fitted or not entry[].record.named() or not call.x.given():
        return False
    if call.array_count > 0:
        raise _several(entry[].record.name, "search with a filter")
    # the index where it lies (0: in host memory); a metric set after the fit is refused here, in the member's words
    var lies = member_block_view(entry[].plan, entry[].state, _IVF_BLOCK_RESIDENT)
    var resident = Int(_I64P(unsafe_from_address=lies.data)[])
    var probes = devices_param(entry, "n_probes")
    if probes.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: IVFIndex search over several devices requires the index's n_probes (an int)")
    var k = devices_int_value(entry, "n_neighbors", 8)
    if k < 1:
        raise Error("ValueError: n_neighbors must be positive")
    var held = List[Float32]()
    var x = devices_x_f32(call.x, entry[].record.name, held)
    par_twin_sweep()
    var epoch = par_epoch(entry)
    var cached = True
    var at = par_twin_take_on(handle, epoch, PAR_TWIN_IVF, devices)
    if at == 0:
        at = par_ivf_shards_heap()
        try:
            _ivf_shard(entry, ParIvfShardsP(unsafe_from_address=at), devices, resident)
        except error:
            par_ivf_shards_free(at)
            raise error^
        cached = par_twin_put_on(handle, epoch, PAR_TWIN_IVF, devices, at)
    var merged_counts = List[Int32]()
    try:
        _ivf_search(ParIvfShardsP(unsafe_from_address=at), x, k, Int(probes.integer), call, second, merged_counts)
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


def _ivf_search(shards: ParIvfShardsP, x: MemberMatrix, k: Int, n_probes: Int, mut call: MemberCall,
                second: MemberMatrix, mut merged_counts: List[Int32]) raises:
    """One search over the kept parts (module note THE IVF PARTS; the bodies are ivf/parts_device.mojo's): the room on
    the first part's device, every part's search on its own device (together), its answer copied device to device into the
    room, then one merge there that writes the caller's arrays. No candidate passes through this function. A search whose
    candidates pass the room's bound takes its queries in stretches, a room each (`_room_rows`): a query's answer reads no
    other query, so the stretches give the words of one room."""
    ivf_queries_admit(x.rows)
    ivf_features_admit(x.cols, shards[].n_features)
    var m = x.rows
    if not call.dst.dense_host(MEMBER_F32) or call.dst.rows != m or call.dst.cols != k:
        raise Error("ValueError: search writes its distances as float32 n_queries x n_neighbors")
    var parts = len(shards[].part_handles)
    var root = shards[].part_devices[0]
    # the merged candidate counts, one per query: the caller hands them to the index (its `n_candidates_`)
    merged_counts = List[Int32](length=m, fill=Int32(0))
    var counts_at = Int(merged_counts.unsafe_ptr())
    # the ids go straight to the second output where it is int32 (the member's own ids), else through one cast
    var out_ids = second if second.given() else call.y
    if out_ids.given() and (out_ids.rows != m or out_ids.cols != k):
        raise Error("ValueError: search writes its indices as n_queries x n_neighbors")
    var direct = out_ids.given() and out_ids.dense_host(MEMBER_I32)
    var cast = List[Int32](length=1 if direct else m * k, fill=Int32(0))
    var ids_at = out_ids.data if direct else Int(cast.unsafe_ptr())
    var errors = List[String](length=parts, fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var shards_at = Int(shards)
    var q_at = x.data
    # the queries of one room (as `_reference`'s); what the parts of one dispatch read: its first query, its queries, its
    # number
    var stretch = _room_rows(parts, k, 1)
    var now: List[Int] = [0, 0, 0]
    var now_at = Int(now.unsafe_ptr())

    def _part(p: Int) {imm errors_at, imm shards_at, imm q_at, imm now_at, imm n_probes}:
        var h = ParIvfShardsP(unsafe_from_address=shards_at)
        try:
            var from_row = ParIntP(unsafe_from_address=now_at)[unsafe_offset=0]
            var room = ParIntP(unsafe_from_address=now_at)[unsafe_offset=2]
            par_unit_enter(h[].part_devices[p])
            try:
                _ = ivf_part_search_call(h[].ivf_plan.route.third.call, h[].part_handles[p], room, p,
                    q_at + 4 * from_row * h[].n_features,
                    IvfIndexWords(h[].part_rows[p], h[].n_features, h[].n_lists, h[].metric), n_probes)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(p))[] = String(error)

    while now[0] < m:  # driver-loop: over the rooms (one, unless the candidates pass its bound)
        now[1] = min(m - now[0], stretch)
        now[2] = _ivf_room_open(shards, root, parts, now[1], k)
        try:
            par_dispatch(_part, parts)
            par_errors_raise(errors)
            var merging = _first_device(root)
            try:
                ivf_parts_merge_call(shards[].ivf_plan.route.third.call, now[2], shards[].metric,
                                     call.dst.data + 4 * now[0] * k, ids_at + 4 * now[0] * k, counts_at + 4 * now[0])
            finally:
                device_plan_release(merging)
        finally:
            _ivf_room_free(shards, now[2], root)
        now[0] += now[1]
    if out_ids.given() and not direct:
        member_convert(ids_at, MEMBER_I32, k, out_ids.data, out_ids.dtype, m, k, False)
    _ = len(cast)  # written and read through their addresses above
    _ = len(merged_counts)


def _ivf_room_open(shards: ParIvfShardsP, root: Int, parts: Int, m: Int, k: Int) raises -> Int:
    """The room of `m` queries of one search, on the first part's device (ivf/parts_device.mojo); its number."""
    var room = 0
    var opening = _first_device(root)
    try:
        room = ivf_parts_room_call(shards[].ivf_plan.route.third.call, parts, m, k)
    finally:
        device_plan_release(opening)
    return room


def _ivf_room_free(shards: ParIvfShardsP, room: Int, root: Int):
    """Free a search's room on its device (best effort: a release has nothing to report; the search's own outcome
    stands). Once per search."""
    try:
        var closing = _first_device(root)
        try:
            ivf_parts_room_free_call(shards[].ivf_plan.route.third.call, room)
        finally:
            device_plan_release(closing)
    except:
        pass


def _first_device(device: Int) raises -> DevicePlanHold:
    """The calling thread held on `device`, the one that admits a host index and merges, for one call
    (`device_plan_release` after it). A held plan, not a unit's (`par_unit_enter`): the placement log records the parts,
    and a merge logged beside them would make a search over one part read as spread (core/verify_run.mojo
    `_multi_driver_check` counts the logged units)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return DevicePlanHold()
    else:
        return device_plan_hold(device)
