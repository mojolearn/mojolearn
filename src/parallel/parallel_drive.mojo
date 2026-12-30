# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTI-GPU DRIVERS IN CORE (lane P1b MULTI-GPU-REST, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.4 and the
P1b row of section 7): the drivers of the old Python doors (bindings/parallel_public_native_door.mojo,
bindings/parallel_shard_native_door.mojo, bindings/parallel_forecast_native_door.mojo,
bindings/parallel_cv_native_door.mojo), Python-free, on the estimator STATES of the C state table. The typed function
entry of the estimators' `devices` (parallel/parallel_devices_entry.mojo, parallel_devices_shard.mojo; lane w520-d2;
parallel_devices_kept.mojo, lane w540-p4, which took the bodies of the deleted PARALLEL member) calls these bodies;
nothing here imports an adapter.

IN C ONE LIBRARY IS ONE COLUMN (spec 5.4): the devices of a call are devices of this library's column, its
process-lifetime contexts. The old doors ran a worker PROCESS per device; the core runs the same units IN PROCESS:

  THE COOPERATIVE ROUTE (`par_coop_enter` / `par_coop_exit`): the device tuple is bound to the calling thread
    (core/device_plan.mojo `device_plan_enter`, every owner family, as the old cooperative worker's environment set
    every family's device count: bindings/parallel_plan_specs.mojo `par_spec_families` = DEVICE_PLAN_WORKER) around
    the estimator's own member operation; the family entry reads the plan once (`device_plan_current`) and splits
    its rows, histograms or trees over the devices itself, exactly as the plain owner did under the old door's plan.
    The CPU column binds nothing: `devices` is resolved to nothing there (core/member_devices.mojo) and the
    estimator's own fit and calls run on the host.
  THE SHARD ROUTE (`par_run_devices`): the old door's shards (tree ranges, column blocks, row blocks, folds), dealt to
    the devices as the old pool dealt them (shard r to device r mod D), each device's shards run by ONE unit that
    binds that one device to its thread (its contexts open on that device: core/neural_context.mojo `process_ctx`
    takes the plan's root) and holds its own copy of the estimator (a TWIN: `par_twin_unfitted` /
    `par_twin_fitted`, the old worker's estimator; a copy of a FITTED state is placed once per fit and reused: THE
    TWIN CACHE below). The units run on the host's workers TOGETHER for every kind (lane p1b2, `par_dispatch`:
    each unit owns its states; MEMBER_GIL_FREE is a CPython rule this library does not have). The CPU column
    runs the same units on the host (the old CPU-only install's host pool: one worker per index), so every shard
    driver has a CPU form there.

Bits: every unit is the estimator's own operation on its shard, and the merges place bytes (row blocks, column
blocks, tree ranges with their node offsets rebased): the result is the one-device result, on every column.

CARE: everything here is once per public call (an admission, a plan bound, a twin made per device) or once per shard
(one member call on a view of the caller's rows: no copy of X for a row block; one column gather per column block,
the old door's `_columns`). The loops below are driver loops over devices and shards (`# driver-loop`), never over
rows or elements, except the column gathers and the tree-offset rebase, which are the old doors' own byte moves.
"""
from std.memory.alloc import unsafe_alloc
from std.math import floor
from std.memory import unsafe_memcpy
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.par_twin_cache import _CachedTwin, ParTwinCache, _TWIN_CACHE, _cache_lock  # lane split-seams-a (moved unchanged)
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER
from parallel.parallel_plan_run import plan_indices_admit, PLAN_DEVICES_REFUSAL
from parallel.parallel_shard_common_run import shard_bounds, shard_width_admit
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.device_route import VENDOR_METAL, VENDOR_CUDA, VENDOR_HIP
from core.member_state_entry import member_state_find, MemberStatePtr, MEMBER_STATE_LIBRARY
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_BY_INDEX,
    MEMBER_F32, MEMBER_F64,
    MEMBER_I32, MEMBER_I64, member_dtype_bytes,
)
from core.member_host_door import MemberNamed, member_host_call
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.result_store import ResultArray
from core.meta_fitted_copy import meta_fitted_copy  # lane untangle2-meta: the same body, moved out of ensemble/
from core.member_meta_archive import meta_clone  # lane w39-owners: the one clone of every state made by name
from core.member_meta_archive import meta_walk_copy_named
from core.meta_words import meta_search_renews
# lane w60a-live-state: a META twin of a meta-estimator that renews its search keeps the nested states its load made
from core.meta_children import meta_children_orphaned, meta_children_free
from core.member_state_drop import member_state_unmade  # a twin's member state and its own plan store entry
from core.host_parallel import host_parallelize
from parallel.parallel_ivf_parts import par_ivf_shards_free  # lane w540-p4: the PAR_TWIN_IVF entries' release

comptime ParIntP = MutPointer[Int, MutUntrackedOrigin]
comptime ParF64P = MutPointer[Float64, MutUntrackedOrigin]
comptime ParF32P = MutPointer[Float32, MutUntrackedOrigin]
comptime ParU8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime ParStrP = MutPointer[String, MutUntrackedOrigin]

#: The words of a refusal whose estimator is not made by name (a twin is made from the state's named values).
comptime PAR_NAMED_TEXT = (" needs an estimator made by name (mojolearn_estimator_new_named): each device's copy is "
    + "made from its parameters, as the old door's worker built its estimator")


# ------------------------------------------------------------ admission (once per public call)


def par_vendor_name() -> String:
    """The installed vendor's word: this library's column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return String("cpu")
    if MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        return String("metal")
    if MEMBER_ROUTE_VENDOR == VENDOR_CUDA:
        return String("cuda")
    if MEMBER_ROUTE_VENDOR == VENDOR_HIP:
        return String("hip")
    return String("cpu")


def par_devices(words: Int, count: Int) raises -> List[Int]:
    """The `devices=` value the call lends (an int_list: float64 words at `words`, `count` of them) as indices, in the
    old doors' words: at least one, each a nonnegative integer, none repeated (`plan_indices_admit`; an index that is
    no whole number is no integer index). Once per call; a handful of words."""
    var out = List[Int](capacity=max(count, 1))
    if words == 0 or count <= 0:
        raise Error(PLAN_DEVICES_REFUSAL)
    var src = ParF64P(unsafe_from_address=words)
    for i in range(count):  # driver-loop: over the selected device indices
        var w = src[i]
        if w != w or w != floor(w) or w < 0.0 or w > 9.0e15:
            raise Error(PLAN_DEVICES_REFUSAL)
        out.append(Int(w))
    plan_indices_admit(out)
    return out^


# fast-kernels (2026-12-07): `par_identical_admit` (the drivers' IDENTICAL rule: a `fast` library refused in the
# driver's words, compile time) is deleted. Its last callers (distributed IVF, the retired forest predictor holder, reference
# shards, the cooperative GBDT / graph fits and the IsolationForest / UMAP queries) run in a `fast` library now, each
# family with its one-device fast kernel per owner; its decision was the bit contract alone.


def par_state(handle: Int, refusal: String) raises -> MemberStatePtr:
    """The live state of `handle` made by THIS library, else the driver's class refusal (`refusal`, the old door's
    words for an object of another class: what a non-estimator value is to it)."""
    if handle <= 0:
        raise Error(refusal)
    var found = 0
    try:
        found = Int(member_state_find(handle))
    except:
        raise Error(refusal)
    var entry = MemberStatePtr(unsafe_from_address=found)
    if entry[].library != MEMBER_STATE_LIBRARY:
        raise Error(refusal)
    return entry


def par_class(entry: MemberStatePtr) -> String:
    """The state's class name (its schema estimator's; empty for a state made from raw NEW words)."""
    return entry[].record.name.copy()


def par_class_admit(entry: MemberStatePtr, names: List[String], refusal: String) raises:
    """The state is one of `names` (the old plan's exact classes), else `refusal`. Once per call."""
    var name = par_class(entry)
    for i in range(len(names)):  # small-loop(the driver's few admitted classes)
        if names[i] == name:
            return
    raise Error(refusal)


def par_fitted_admit(entry: MemberStatePtr, refusal: String) raises:
    """The state holds a fit, else `refusal` (the old door's "not fitted" words)."""
    if not entry[].record.fitted:
        raise Error(refusal)


def par_named_admit(entry: MemberStatePtr, operation: String) raises:
    """A state the shard route copies per device must be made by name (`member_host_clone`)."""
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core C API: " + operation + PAR_NAMED_TEXT)


def par_width(value: Int, name: String) raises -> Int:
    """A `*_per_shard` int, in the old doors' words (`shard_width_admit`)."""
    shard_width_admit(True, value, name)
    return value


# ------------------------------------------------------------ THE COOPERATIVE ROUTE


def par_coop_enter(devices: List[Int]) raises:
    """Bind the device tuple, admitted by the drivers' entry (parallel/parallel_devices_entry.mojo `_devices`), to the
    calling thread for a cooperative driver. The CPU column binds nothing: `devices` means nothing there
    (core/member_devices.mojo), so the estimator's own call runs on the host. Pair every enter with `par_coop_exit` in
    a `finally`."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_plan_enter(devices, DEVICE_PLAN_WORKER)


def par_coop_exit() raises:
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_plan_exit()


# ------------------------------------------------------------ TWINS: one device's copy of the estimator


def par_twin_unfitted(src: MemberStatePtr) raises -> MemberNamed:
    """An unfitted copy of the state's estimator, made from its named values (scikit-learn's clone: the old worker's
    `type(estimator)(**params)`), on the CALLING thread's device (its plan root). The caller frees it (`par_twin_free`).
    Lane w39-owners: THE ONE CLONE of every state made by name (core/member_meta_archive.mojo `meta_clone`: a META, or a
    state holding a grid or folds, through the settings hand-over with its own plan store entry; every other state
    `member_host_clone` as before, one compare chain more). Was `member_host_clone`, which refuses a META in words, so a
    ParallelPredictor over a fitted VotingClassifier, Pipeline or search was refused (the old worker unpickled any
    estimator).
    THE DEVICE (lane w41-audit, w39's doubt): both forms make the twin BY NAME, on this thread, from the state's
    settings: a leaf through `member_host_new_named(record.keys, record.values)`, a META through
    `meta_archive_load(ARCHIVE_DEVICE_DEFAULT)`, which leaves the saved settings' `device` as it was and makes the class
    and each nested estimator by name (`_construct`). So the column is the state's own `device` setting in both (the
    library's own when it names none), and the GPU the twin's calls run on is this worker's bound plan root in both:
    the META twin is not placed differently from a leaf's."""
    return meta_clone(src[].plan, src[].record, src[].state)


def par_twin_fitted(src: MemberStatePtr) raises -> MemberNamed:
    """A FITTED copy of the state (the old worker's unpickled estimator): an unfitted clone with every fitted block of
    `src` copied in (core/meta_admit_result.mojo `meta_fitted_copy`, the save / restore walk) and the record's fitted
    facts (labels, fitted shape, call-stage refusal) copied, so the copy answers every call as the state does. Once per
    device per call; one copy of the fitted blocks (the old door shipped the snapshot to each worker once)."""
    return par_twin_copy(src[].plan, src[].state, src[].record)


def par_twin_copy(plan: MemberPlan, state: Int, record: MemberSchemaRecord) raises -> MemberNamed:
    """`par_twin_fitted` of a fitted member state held outside the state table (a PARALLEL holder's snapshot). The
    unfitted copy is `meta_clone`'s (lane w39-owners, as `par_twin_unfitted`); `meta_fitted_copy` gives a state that
    owns states (a META, a held family) nested states of its own (the model file's walk), so the twin and `src` never
    free each other's."""
    var twin = meta_clone(plan, record, state)
    try:
        if meta_search_renews(plan):  # (its nested member is the best candidate's: the copy is made as a load makes it)
            meta_walk_copy_named(plan, state, twin)
        else:
            meta_fitted_copy(plan, state, twin.plan, twin.state)
    except error:
        par_twin_free(twin)
        raise error^
    twin.record.labels = record.labels.copy()
    twin.record.fitted_shape = record.fitted_shape.copy()
    twin.record.call_refusal = record.call_refusal.copy()
    twin.record.y_labels = record.y_labels
    twin.record.fitted = True
    return twin^


def par_twin_free(twin: MemberNamed):
    """Release a twin's member state (best effort: the first refusal of the call is the one reported), then a META
    twin's plan store entry (lane w39-owners: `meta_clone` made it its own; core/member_meta_archive.mojo
    `meta_fitted_meta_clone` frees a made state the same way; a plan of another family pays one compare)."""
    member_state_unmade(twin.plan, twin.state)
    # lane w60a-live-state: the nested states the settings hand-over kept for a twin of a meta-estimator that renews its
    # search per fit (core/member_meta_archive.mojo `_construct`; a twin is never minted, so nothing holds them): freed
    # with it. One length compare for a twin that is not a meta-estimator; once per twin free
    meta_children_free(meta_children_orphaned(twin.record))


def par_epoch(entry: MemberStatePtr) -> Int:
    """The state's fit epoch (core/member_schema_state.mojo `MemberSchemaRecord.fit_epoch`: bumped by every fit,
    forget and import; WIRING W8 of p1b2-RESULT.md): what a device's cached twin of it is keyed by."""
    return entry[].record.fit_epoch


# ------------------------------------------------------------ THE SHARD ROUTE: units over the devices


def par_dispatch[FuncType: def(Int) -> None](ref func: FuncType, n: Int):
    """Run `func(d)` for every device unit d ON THE HOST'S WORKERS TOGETHER (lane p1b2, item 5; AGENTS.md hard rules:
    devices run in parallel). Every unit works on ITS OWN member states (its twins, made on its own thread) and binds
    its own device: two units never share a state, so the member kind's MEMBER_GIL_FREE bit (a CPython rule: whether
    a kind's registries may be touched without the GIL, core/member_abi.mojo:232-240) does not apply in this library,
    which has no GIL; what two units do share is guarded by its own lock: every member store's mint / free / lookup
    (core/shared_slot.mojo `shared_slot_lock`), the state table's lock, and the device-work lock per device
    (core/device_work_lock.mojo: a unit binding device d owns device d's record; on the calling thread's device it is a
    guest of the lent lock, one at a time on that device). Was: the units of a kind without MEMBER_GIL_FREE ran one
    after the other (lane p1b's doubt D4). Each unit catches its own refusal into the caller's error list
    (`par_errors_raise`). One unit runs inline (host_parallelize's single task), its own splits then parallel."""
    host_parallelize(func, n)


def par_unit_enter(device: Int) raises:
    """A unit binds its ONE device to its own thread (a GPU column; the CPU column's unit is a host worker and binds
    nothing). Pair with `par_unit_exit`."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var one = List[Int](length=1, fill=device)
        device_plan_enter(one, DEVICE_PLAN_WORKER)


def par_unit_exit() raises:
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_plan_exit()


def par_errors_raise(errors: List[String]) raises:
    """The first unit's refusal, in device order (the old pool raised the first failed shard's error)."""
    for d in range(len(errors)):  # driver-loop: over the device units' outcomes
        if errors[d].byte_length() > 0:
            raise Error(errors[d])


def par_shards(count: Int, width: Int, devices: Int) raises -> List[Int]:
    """The shard bounds [lo0, hi0, lo1, hi1, ...] of `count` units in `width` blocks (`shard_bounds`); width 0: one
    block per device (the old drivers' even split when no width is given: `-(-count // devices)` rows each)."""
    var w = width
    if w <= 0:
        w = (count + devices - 1) // devices if devices > 0 else count
        if w < 1:
            w = 1
    return shard_bounds(count, w, "")


# ------------------------------------------------------------ THE TWIN CACHE (lane p1b2, item 2)
#
# A device's copy of a fitted state is PLACED ONCE and reused by every later call while the state's fit is unchanged,
# as the old Python drivers kept their worker snapshots resident (bindings/parallel_shard_native_door.mojo
# `_parallel_queries`: "kept resident until the fitted state or the pool changes"; bindings/parallel_forecast_native_door
# .mojo: one stored generation per fit). Was (lane p1b, doubt D3): a fresh copy of the fitted blocks per device per
# call. Keyed by (the state's handle, its fit epoch, the device, what the twin holds: PAR_TWIN_*, its range lo / hi).
# One process-wide table under its own lock word, held only for a lookup or an insert (never across a member call).
# A twin in use is BUSY: a second call that wants it meanwhile makes its own uncached twin (never two threads on one
# state). STALE entries (their state freed or refitted: its handle no longer finds it, or its epoch moved) and the
# least recently used past PAR_TWIN_CACHE_LIMIT are released by `par_twin_sweep` at the start of the next call, each
# on a thread bound to ITS device (a twin's resident words live on the device its unit bound), so a refit frees the
# old device copies at the next parallel call of the process. Cost: one lock and a scan of at most the limit's
# entries per call (`par_twin_sweep`) and per unit (`par_twin_take`); nothing per row.

comptime PAR_TWIN_FITTED = 0     # a fitted copy of the whole state (`par_twin_copy`)
comptime PAR_TWIN_SERIES = 1     # a forecaster's series [lo, hi) (parallel/parallel_devices_shard.mojo `_series_twin`)
comptime PAR_TWIN_BLOCK = 2      # a reference block [lo, hi) of a k-NN state (parallel/parallel_devices_neighbors.mojo
                                 # THE REFERENCE BLOCKS)
# lane w540-p4 (NO_DUPLICATES P4: the Parallel* / Distributed* holders merged into the estimators' `devices`): the two
# kinds of state a holder kept that an estimator with devices now keeps here, keyed like every twin by its state's fit
# epoch and its exact device list (`par_twin_take_on` / `par_twin_put_on`: the whole list compared), so a refit or a new device list makes the old one stale and the free of
# the state releases it
comptime PAR_TWIN_POOLED = 3     # a fitted copy whose own predict runs over the whole device list (the forests: their
                                 # groves pool, built once at the copy's first predict under the list's plan; was
                                 # the retired forest predictor holder's snapshot)
comptime PAR_TWIN_IVF = 4        # NOT a MemberNamed: a heap ParIvfShards (parallel/parallel_ivf_parts.mojo), the IVF
                                 # index's parts on the devices (was the retired distributed IVF holder's holder)
comptime PAR_TWIN_CACHE_LIMIT = 64

comptime _NamedP = MutPointer[MemberNamed, MutUntrackedOrigin]


# lane split-seams-a: the cache's entry, slot and lock moved unchanged to core/par_twin_cache.mojo (a split front asks
# `par_twin_held` there at a free); imported at the top


def par_twin_heap(var twin: MemberNamed) -> Int:
    """A twin moved to the heap (its address is what the cache keeps and a unit reads)."""
    var kept = unsafe_alloc[MemberNamed](1)
    kept.unsafe_write(twin^)
    return Int(kept)


def par_twin_take_on(handle: Int, epoch: Int, tag: Int, devices: List[Int]) raises -> Int:
    """The cached state of `handle`'s fit `epoch` built for EXACTLY the device list `devices` (lane w540-p4:
    PAR_TWIN_POOLED, PAR_TWIN_IVF; the whole list is the key, compared element by element: two different lists never
    share an entry), marked busy (its heap address), or 0: none cached, or in use by another call."""
    var cache = _TWIN_CACHE.get_or_create_ptr()
    var lock = _cache_lock(cache)
    shared_slot_lock(lock)
    var found = 0
    for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
        ref c = cache[].entries[i]
        if c.handle == handle and c.epoch == epoch and c.tag == tag and not c.busy and c.spans(devices):
            c.busy = True
            cache[].clock += 1
            c.stamp = cache[].clock
            found = c.twin
            break
    shared_slot_unlock(lock)
    return found


def par_twin_put_on(handle: Int, epoch: Int, tag: Int, devices: List[Int], twin: Int) raises -> Bool:
    """Keep a state just built for the device list `devices` (`par_twin_take_on`'s key; busy until given back); False
    when the same key is cached meanwhile: the caller then frees its own after use. The entry's `device` is the
    list's root (its release binds it)."""
    var cache = _TWIN_CACHE.get_or_create_ptr()
    var lock = _cache_lock(cache)
    shared_slot_lock(lock)
    var kept = True
    for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
        ref c = cache[].entries[i]
        if c.handle == handle and c.epoch == epoch and c.tag == tag and c.spans(devices):
            kept = False
            break
    if kept:
        cache[].clock += 1
        cache[].entries.append(_CachedTwin(handle, epoch, devices[0] if len(devices) > 0 else 0, tag, 0, 0, twin,
                                           cache[].clock, devices.copy()))
    shared_slot_unlock(lock)
    return kept


def par_twin_free_tagged(address: Int, tag: Int):
    """Free a cached entry's state by its tag: a heap ParIvfShards (PAR_TWIN_IVF: each part released on its own
    device), else a heap twin (`par_twin_heap_free`, on the thread bound to its device)."""
    if tag == PAR_TWIN_IVF:
        par_ivf_shards_free(address)
        return
    par_twin_heap_free(address)


def par_twin_heap_free(address: Int):
    """Free a heap twin's member state and its record (on the thread bound to its device)."""
    if address == 0:
        return
    var kept = _NamedP(unsafe_from_address=address)
    par_twin_free(kept[])
    kept.unsafe_deinit_pointee()
    kept.unsafe_free()


def par_twin_take(handle: Int, epoch: Int, device: Int, tag: Int, lo: Int, hi: Int) raises -> Int:
    """The cached twin of this key, marked busy (its heap address), or 0: none cached, or in use by another call."""
    var cache = _TWIN_CACHE.get_or_create_ptr()
    var lock = _cache_lock(cache)
    shared_slot_lock(lock)
    var found = 0
    for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
        ref c = cache[].entries[i]
        if (c.handle == handle and c.epoch == epoch and c.device == device and c.tag == tag and c.lo == lo
                and c.hi == hi and not c.busy):
            c.busy = True
            cache[].clock += 1
            c.stamp = cache[].clock
            found = c.twin
            break
    shared_slot_unlock(lock)
    return found


def par_twin_put(handle: Int, epoch: Int, device: Int, tag: Int, lo: Int, hi: Int, twin: Int) raises -> Bool:
    """Keep a twin this unit just made (busy until `par_twin_give`); False when the key is cached meanwhile (another
    call made it at the same time): the caller then frees its own after use."""
    var cache = _TWIN_CACHE.get_or_create_ptr()
    var lock = _cache_lock(cache)
    shared_slot_lock(lock)
    var kept = True
    for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
        ref c = cache[].entries[i]
        if (c.handle == handle and c.epoch == epoch and c.device == device and c.tag == tag and c.lo == lo
                and c.hi == hi):
            kept = False
            break
    if kept:
        cache[].clock += 1
        cache[].entries.append(_CachedTwin(handle, epoch, device, tag, lo, hi, twin, cache[].clock, List[Int]()))
    shared_slot_unlock(lock)
    return kept


def par_twin_give(twin: Int, cached: Bool):
    """A unit is done with a twin: a cached one is no longer busy; an uncached one is freed (the unit's device is
    still bound)."""
    if not cached:
        par_twin_heap_free(twin)
        return
    try:
        var cache = _TWIN_CACHE.get_or_create_ptr()
        var lock = _cache_lock(cache)
        shared_slot_lock(lock)
        for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
            if cache[].entries[i].twin == twin:
                cache[].entries[i].busy = False
                break
        shared_slot_unlock(lock)
    except:
        pass


def _live_epoch(handle: Int) -> Int:
    """The fit epoch of a live state (-1: freed or never this library's)."""
    try:
        var entry = member_state_find(handle)
        if not entry[].live:
            return -1
        return par_epoch(entry)
    except:
        return -1


def par_twin_sweep() raises:
    """Release the stale cached twins (their state freed or refitted) and the least recently used past the limit,
    none in use, each freed on a thread bound to its device (the calling thread binds each in turn: a rare, short
    release). Once per public call that may cache."""
    var cache = _TWIN_CACHE.get_or_create_ptr()
    var lock = _cache_lock(cache)
    var gone = List[_CachedTwin]()
    shared_slot_lock(lock)
    var keep = List[_CachedTwin](capacity=len(cache[].entries))
    for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
        ref c = cache[].entries[i]
        if not c.busy and _live_epoch(c.handle) != c.epoch:
            gone.append(c.copy())
        else:
            keep.append(c.copy())
    while len(keep) > PAR_TWIN_CACHE_LIMIT:  # small-loop(the entries past the limit: a few)
        var oldest = -1
        for i in range(len(keep)):  # small-loop(the cached twins)
            if not keep[i].busy and (oldest < 0 or keep[i].stamp < keep[oldest].stamp):
                oldest = i
        if oldest < 0:
            break
        gone.append(keep[oldest].copy())
        _ = keep.pop(oldest)
    cache[].entries = keep^
    shared_slot_unlock(lock)
    _twins_release(gone)


def _twins_release(gone: List[_CachedTwin]):
    """Free released cache entries' twins, each on a thread bound to its device (the calling thread binds each in
    turn: a rare, short release)."""
    for i in range(len(gone)):  # driver-loop: over the released twins (each on its own device)
        if gone[i].tag == PAR_TWIN_IVF:
            # lane w540-p4: an IVF parts record binds each part's own device as it releases it
            par_ivf_shards_free(gone[i].twin)
            continue
        try:
            par_unit_enter(gone[i].device)
            par_twin_heap_free(gone[i].twin)
            par_unit_exit()
        except:
            pass  # a release has nothing to report: the call's own outcome stands


def par_twin_release_handle(handle: Int):
    """THE RELEASE AT FREE (audit-par; lane p1b2's doubt: "copies of a freed state keep GPU memory until the next
    parallel call"): every cached twin of the table state `handle` that no call is using leaves the cache and is
    freed on its device, called once by the state's free (core/member_state_ops.mojo `member_state_free`). A twin in
    use (a misuse: a free racing a parallel call on the same state) stays for that call's give and the next sweep.
    Cost per free: one lock and a scan of at most PAR_TWIN_CACHE_LIMIT entries; nothing when no twin of it exists."""
    var gone = List[_CachedTwin]()
    try:
        var cache = _TWIN_CACHE.get_or_create_ptr()
        var lock = _cache_lock(cache)
        shared_slot_lock(lock)
        var found = False
        for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
            if cache[].entries[i].handle == handle and not cache[].entries[i].busy:
                found = True
                break
        if found:
            var keep = List[_CachedTwin](capacity=len(cache[].entries))
            for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
                ref c = cache[].entries[i]
                if c.handle == handle and not c.busy:
                    gone.append(c.copy())
                else:
                    keep.append(c.copy())
            cache[].entries = keep^
        shared_slot_unlock(lock)
    except:
        return  # no cache slot: nothing was cached
    _twins_release(gone)


def par_twin_cached_all(handle: Int, epoch: Int, devices: List[Int], tag: Int, lo: Int, hi: Int) raises -> Bool:
    """Whether every device already has a twin of this key cached (then no unit copies anything)."""
    var cache = _TWIN_CACHE.get_or_create_ptr()
    var lock = _cache_lock(cache)
    shared_slot_lock(lock)
    var all = True
    for d in range(len(devices)):  # small-loop(the call's devices)
        var seen = False
        for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
            ref c = cache[].entries[i]
            if (c.handle == handle and c.epoch == epoch and c.device == devices[d] and c.tag == tag and c.lo == lo
                    and c.hi == hi):
                seen = True
                break
        if not seen:
            all = False
            break
    shared_slot_unlock(lock)
    return all


def par_export_warm(plan: MemberPlan, state: Int) raises:
    """One export walk of a fitted state ON THE CALLING THREAD before units copy it together: a member whose first
    export of a block copies it into the state once (the neighbors member's LIFETIME rule) then answers every later
    export as a plain view, so the units' concurrent exports (`par_twin_copy`) only read. One member call per block,
    once per call that has a twin to make."""
    var probe = MemberCall(plan.route, state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)
    for i in range(probe.out_cols):  # driver-loop: over the state's fitted blocks (once per call)
        var ask = MemberCall(plan.route, state)
        ask.block = i
        ask.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)


def par_fitted_twin(src: MemberStatePtr, handle: Int, epoch: Int, device: Int, mut cached: Bool) raises -> Int:
    """THE DEVICE'S FITTED TWIN of a table state (inside a unit bound to `device`): the cached one of this fit, else a
    copy made now (`par_twin_copy`: one copy of the fitted blocks per device PER FIT) and kept. Give it back with
    `par_twin_give(twin, cached)`."""
    var twin = par_twin_take(handle, epoch, device, PAR_TWIN_FITTED, 0, 0)
    if twin != 0:
        cached = True
        return twin
    twin = par_twin_heap(par_twin_copy(src[].plan, src[].state, src[].record))
    cached = par_twin_put(handle, epoch, device, PAR_TWIN_FITTED, 0, 0, twin)
    return twin


# ------------------------------------------------------------ THE ROW-BLOCK QUERY (every row independent)


def par_query_rows(src: MemberStatePtr, handle: Int, devices: List[Int], operation: Int, x: Int, rows: Int,
                   cols: Int, x_dtype: Int, dst: Int, dst_cols: Int, dst_dtype: Int, width: Int,
                   mut shards_out: List[Int]) raises:
    """`operation` (MEMBER_OP_PREDICT, _PREDICT_PROBA, _TRANSFORM, _INVERSE_TRANSFORM, _SCORE_SAMPLES, _DECISION) of the
    fitted table state `handle` over `rows` rows of X into the row-major `dst` (`dst_cols` columns of `dst_dtype`): the
    plain form of `par_rows_call` (no keyword, no query block, no second output)."""
    var none = List[List[ResultArray]]()
    par_rows_call(src, handle, devices, operation, 0, 0, List[String](), List[SchemaValue](), x, rows, cols, x_dtype,
                  MemberMatrix(dst, rows, dst_cols, dst_dtype), MemberMatrix(), width, False, shards_out, none)


def par_rows_call(src: MemberStatePtr, handle: Int, devices: List[Int], operation: Int, flags: Int, block: Int,
                  keys: List[String], values: List[SchemaValue], x: Int, rows: Int, cols: Int, x_dtype: Int,
                  dst: MemberMatrix, second: MemberMatrix, width: Int, results: Bool, mut shards_out: List[Int],
                  mut block_results: List[List[ResultArray]]) raises:
    """THE ROW-BLOCK QUERY: `operation` of the fitted table state `handle` (`src`) over `rows` rows of X (row-major,
    `cols` columns, MEMBER dtype `x_dtype`), the row blocks of `width` rows (0: one block per device) dealt to the
    devices (block r to device r mod D, the old pool's deal), each device's blocks answered by ITS twin of the state
    (`par_fitted_twin`: placed once per fit, reused by every later call) with the call's flags, query block and
    keywords (core/member_host_door.mojo `member_host_call`, the named call of the C library) into rows [lo, hi) of
    `dst` and of `second` (a method's second output: kneighbors' indices; rows 0 none): every row's answer is the
    estimator's own, so they are the one-device answer. `results`: a RESULT method (radius_neighbors' ragged rows):
    each block's ResultArrays land in `block_results[r]`, which the caller joins. `shards_out` gets [lo, hi, device]
    per block (the old holders' `last_shards_`). The devices run together (`par_dispatch`). Views only: no copy of X
    or of the answers."""
    var n_dev = len(devices)
    var bounds = par_shards(rows, width, n_dev)
    var n_blocks = len(bounds) // 2
    shards_out = List[Int](capacity=3 * n_blocks)
    for r in range(n_blocks):  # driver-loop: over the row blocks (their record)
        shards_out.append(bounds[2 * r])
        shards_out.append(bounds[2 * r + 1])
        shards_out.append(devices[r % n_dev])
    if results:
        block_results = List[List[ResultArray]](capacity=n_blocks)
        for _ in range(n_blocks):  # driver-loop: one answer slot per row block
            block_results.append(List[ResultArray]())
    par_twin_sweep()
    var epoch = par_epoch(src)
    if not par_twin_cached_all(handle, epoch, devices, PAR_TWIN_FITTED, 0, 0):
        par_export_warm(src[].plan, src[].state)
    var errors = List[String](length=n_dev, fill=String(""))
    var held_keys = keys.copy()
    var held_values = values.copy()
    var errors_at = Int(errors.unsafe_ptr())
    var bounds_at = Int(bounds.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var keys_at = Int(MutPointer(to=held_keys))
    var values_at = Int(MutPointer(to=held_values))
    var answers_at = Int(block_results.unsafe_ptr()) if results else 0
    var src_at = Int(src)
    var x_item = member_dtype_bytes(x_dtype)
    var out = dst
    var two = second

    def _unit(d: Int) {imm errors_at, imm bounds_at, imm devices_at, imm keys_at, imm values_at, imm src_at,
                       imm handle, imm epoch, imm n_dev, imm n_blocks, imm operation, imm flags, imm block, imm x,
                       imm cols, imm x_dtype, imm x_item, imm out, imm two, imm answers_at}:
        try:
            if d >= n_blocks:
                return  # block r goes to device r mod D: a device past the last block has none
            var b = ParIntP(unsafe_from_address=bounds_at)
            var device = ParIntP(unsafe_from_address=devices_at)[unsafe_offset=d]
            par_unit_enter(device)
            try:
                var cached = False
                var at = par_fitted_twin(MemberStatePtr(unsafe_from_address=src_at), handle, epoch, device, cached)
                try:
                    ref twin = _NamedP(unsafe_from_address=at)[]
                    ref k = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=keys_at)[]
                    ref v = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=values_at)[]
                    for r in range(d, n_blocks, n_dev):  # driver-loop: over this device's row blocks
                        var lo = b[unsafe_offset=2 * r]
                        var hi = b[unsafe_offset=2 * r + 1]
                        var call = MemberCall(twin.plan.route, twin.state)
                        call.x = MemberMatrix(x + lo * cols * x_item, hi - lo, cols, x_dtype)
                        if out.given():
                            call.dst = out.rows_from(lo, hi - lo)
                        call.flags = flags
                        call.block = block
                        var other = two.rows_from(lo, hi - lo) if two.given() else MemberMatrix()
                        var extra = List[ResultArray]()
                        member_host_call(twin.plan, twin.record, operation, call, k, v, other, extra)
                        if answers_at != 0:
                            swap((MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=answers_at)
                                  .unsafe_offset(r))[], extra)
                finally:
                    par_twin_give(at, cached)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at).unsafe_offset(d))[] = String(error)

    par_dispatch(_unit, n_dev)
    _ = len(bounds)  # read through bounds_at by the units: alive past the dispatch
    _ = len(devices)
    _ = len(held_keys)
    _ = len(held_values)
    _ = len(block_results)
    par_errors_raise(errors)


# ------------------------------------------------------------ byte placement of the merges


def par_gather_cols(src: Int, rows: Int, cols: Int, lo: Int, width: Int, item: Int) -> List[UInt8]:
    """Columns [lo, lo + width) of a row-major (rows, cols) block of `item`-byte elements, as a C-ordered copy (the old
    door's `_columns`, `forecast_gather_cols`). Once per column block: one row copy per row."""
    var out = List[UInt8](length=max(rows * width * item, 1), fill=UInt8(0))
    var dst = Int(out.unsafe_ptr())
    for i in range(rows):  # driver-loop: over the rows of one column block (the old door's gather)
        unsafe_memcpy(dest=ParU8P(unsafe_from_address=dst + i * width * item),
                      src=ParU8P(unsafe_from_address=src + (i * cols + lo) * item), count=width * item)
    return out^


def par_place_cols(dst: Int, rows: Int, cols: Int, lo: Int, src: Int, width: Int, item: Int):
    """A C-ordered (rows, width) block at `src` into columns [lo, lo + width) of the row-major (rows, cols) `dst`
    (the old door's `forecast_scatter_cols`)."""
    for i in range(rows):  # driver-loop: over the rows of one column block (the old door's scatter)
        unsafe_memcpy(dest=ParU8P(unsafe_from_address=dst + (i * cols + lo) * item),
                      src=ParU8P(unsafe_from_address=src + i * width * item), count=width * item)


def par_cut(part: Int, count: Int, parts: Int) -> Int:
    """The first unit of `part` when `count` units are cut into `parts` contiguous ranges, balanced to one unit
    (part p is [par_cut(p), par_cut(p + 1))): fit_gaussian_process_classifier's class ranges. One word."""
    return part * count // parts


def par_halves(dst: Int, total: Int, at: Int, src: Int, width: Int, item: Int):
    """One range's two-halves block (1 x 2 width: `width` words, then `width` more, of `item` bytes: ARIMA's [llf, fx],
    [n_iter, retcode], [aic, bic]) into the joined 1 x 2 total block at series `at`: its first half at word `at`, its
    second at word total + at (the old door's `shard_concat` of each array). Once per range."""
    unsafe_memcpy(dest=ParU8P(unsafe_from_address=dst + at * item), src=ParU8P(unsafe_from_address=src),
                  count=width * item)
    unsafe_memcpy(dest=ParU8P(unsafe_from_address=dst + (total + at) * item),
                  src=ParU8P(unsafe_from_address=src + width * item), count=width * item)


def par_csr_starts(dst: Int, row: Int, at: Int, src: Int, n_rows: Int):
    """One row block's int32 row starts (`n_rows` + 1 words at `src`, from 0) into the joined CSR table at `dst` from
    row `row`: each shifted by the entries of the blocks before it (`at`): dst[row + i + 1] = at + src[i + 1] (the old
    holder's ragged join, the retired parallel query holder' radius_neighbors). Once per block: one word per row."""
    var d = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
    var s = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)
    for i in range(n_rows):  # driver-loop: over one block's row starts (the join's per-row offsets)
        d[unsafe_offset=row + i + 1] = Int32(at) + s[unsafe_offset=i + 1]


def par_rebase_offsets(parts: List[List[Int32]]) -> List[Int32]:
    """The shards' int32 node-offset tables joined into one (the old door's `_rebase_offsets` over the base image's
    `msel_rebase_offsets_i32`): every table starts with 0 and ends with its node count; the joined table is 0, then
    each shard's later entries shifted by the nodes of the shards before it (1 + sum(sizes) - shards entries)."""
    var total = 1
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        total += len(parts[p]) - 1
    var out = List[Int32](capacity=max(total, 1))
    out.append(Int32(0))
    var base = Int32(0)
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        var n = len(parts[p])
        for t in range(1, n):  # driver-loop: over one range's tree boundaries (the old rebase)
            out.append(parts[p][t] + base)
        if n > 0:
            base = base + parts[p][n - 1]
    return out^
