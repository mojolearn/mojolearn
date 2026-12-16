# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's resident weights on the host executor (lane fp16-storage-1, 2026-11-29): the CPU column's side of
sequence/model_resident_device.mojo.

A Sequential predict names the model's resident weight block in its options (bindings/sequential_execution_pack.mojo
`_sequential_resident_block`: the model's identity word, the record's token, the parameter count, and the kind's
mark, autograd/model_descriptor.mojo). params_ is read-only from the first predict on, and a new token is minted
whenever the parameters change (fit, a replaced params_ or layer list, load_state_dict, to(), any model field
assignment), so a block named by a token is never stale.

  - The float32 block on the host is params_ itself: the predict reads it in place. Before, every float32 predict
    on the host executor allocated n_params floats and copied params_ into them; now it copies nothing.
  - The float16 block (Sequential.predict(X, dtype='float16') and the float16 sliding window): before, every call
    copied params_ and rounded the float16-compute layers' ranges again (one copy and one rounding pass a layer,
    every call). Now the first float16 predict since the parameters changed copies and rounds them once
    (model_half_params_build, the body the device block and the per-call path run, so the words are the same) and
    keeps the block here; every later call reads it in place.

The host store mirrors the device store (sequence/perf3_seq_resident.mojo): key = the model's identity word plus
SEQ_RESIDENT_HALF_KEY, at most _SLOTS blocks and _KEEP_BYTES bytes (least recently used unpinned block freed past
either; memory reasoning, not any model or data shape), one lock word, a block PINNED from its lookup until the
predict that reads it has run (model_resident_host_unpin), and a model's death freeing its block: the records
module's dead-key ring is pulled from this store's own sequence word (core/records_death_ring.mojo
`records_dead_keys_since`, the ring the device store pulls with its own word), before every lookup; the death of a
pinned block is retried at the next pull.

Module state (Care 5): one SharedSlot (`_STORE`, named per numeric tier). Every binary that holds the host model
dispatch (the host sequential, catalog and x_sequence host bindings) reaches the same process-wide instance by
name, built from this one source, so the layout is the same; no other module variable.
"""
from std.atomic import Atomic, Ordering
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from sequence.records_death_ring import records_dead_keys_since, records_death_seq
from core.shared_slot import SharedSlot
from sequence.ops import FP
from sequence.exec import HostExec
from autograd.model_descriptor import NativeModelRequest
from autograd.model import parse_model, model_half_params_build
from autograd.model_execution import model_float_words
from sequence.perf3_seq_resident_words import SEQ_RESIDENT_HALF_KEY

comptime _SLOTS = 64
comptime _KEEP_BYTES = 1 << 30


struct _HostResidentStore(Defaultable, Movable):
    var owners: List[Int]
    var tokens: List[Int]
    var counts: List[Int]
    var used: List[Int]
    var pins: List[Int]
    var blocks: List[List[Float32]]
    var tick: Int
    var bytes: Int
    # the records module's dead-key sequence word this store pulled to, and the owners whose pinned block outlived
    # its model (retried at the next pull)
    var seen: Int
    var dead: List[Int]
    var lock: List[Int64]

    def __init__(out self):
        self.owners = List[Int]()
        self.tokens = List[Int]()
        self.counts = List[Int]()
        self.used = List[Int]()
        self.pins = List[Int]()
        self.blocks = List[List[Float32]]()
        self.tick = 0
        self.bytes = 0
        self.seen = records_death_seq()
        self.dead = List[Int]()
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _STORE_NAME = (
    "MojolearnSequentialHostResidentIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnSequentialHostResidentFastV1"
)
comptime _STORE = SharedSlot[_HostResidentStore, _STORE_NAME]


def _store() raises -> UnsafePointer[_HostResidentStore, MutAnyOrigin]:
    return _STORE.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _lock(store: UnsafePointer[_HostResidentStore, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    while True:  # driver-loop: spin on the store's lock word (held for one lookup or eviction)
        var expected = Int64(0)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, Int64(1)):
            return


def _unlock(store: UnsafePointer[_HostResidentStore, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(0))


def _free_locked(store: UnsafePointer[_HostResidentStore, MutAnyOrigin], i: Int):
    """Free slot i (unpinned: the caller checked). Non-raising."""
    store[].bytes -= store[].counts[i] * 4
    _ = store[].owners.pop(i)
    _ = store[].tokens.pop(i)
    _ = store[].counts.pop(i)
    _ = store[].used.pop(i)
    _ = store[].pins.pop(i)
    _ = store[].blocks.pop(i)


def _drop_locked(store: UnsafePointer[_HostResidentStore, MutAnyOrigin], owner: Int):
    var key = owner + SEQ_RESIDENT_HALF_KEY
    for i in range(len(store[].owners)):  # driver-loop: over kept host blocks (at most _SLOTS), owner lookup
        if store[].owners[i] == key:
            if store[].pins[i] > 0:
                store[].dead.append(owner)  # a predict is between its lookup and its run: retried at the next pull
            else:
                _free_locked(store, i)
            return


def _drain_locked(store: UnsafePointer[_HostResidentStore, MutAnyOrigin]):
    """Free the blocks of every model released since the last pull (every unpinned block when the ring overflowed
    since then). Non-raising."""
    var released = List[Int]()
    var now = records_dead_keys_since(store[].seen, released)
    if now < 0:
        store[].seen = -now
        var i = len(store[].owners) - 1
        while i >= 0:  # driver-loop: over kept host blocks (at most _SLOTS), last first so a pop keeps lower indices
            if store[].pins[i] == 0:
                _free_locked(store, i)
            i -= 1
    else:
        store[].seen = now
    if len(store[].dead) > 0:
        var retry = store[].dead.copy()
        store[].dead.clear()
        for j in range(len(retry)):  # driver-loop: over deaths of blocks that were pinned at the last pull
            _drop_locked(store, retry[j])
    for j in range(len(released)):  # driver-loop: over models released since the last pull
        _drop_locked(store, released[j])


def _find_locked(store: UnsafePointer[_HostResidentStore, MutAnyOrigin], key: Int, token: Int, n: Int) -> Int:
    """The kept block's address (PINNED) when the key holds (`token`, `n`); 0 when none (a stale unpinned block of
    the key is freed); -1 when the key's stale block is pinned by another thread's predict. The caller holds the
    lock and has advanced the tick. Non-raising."""
    for i in range(len(store[].owners)):  # driver-loop: over kept host blocks (at most _SLOTS), owner lookup
        if store[].owners[i] == key:
            if store[].tokens[i] == token and store[].counts[i] == n:
                store[].used[i] = store[].tick
                store[].pins[i] += 1  # released by model_resident_host_unpin after the predict has run
                return Int(store[].blocks[i].unsafe_ptr())
            if store[].pins[i] > 0:
                return -1
            _free_locked(store, i)  # new weights of this model
            break
    return 0


def _room_locked(store: UnsafePointer[_HostResidentStore, MutAnyOrigin], n: Int) -> Bool:
    """Free least recently used unpinned blocks until `n` floats fit the caps; False when every block left is
    pinned. Non-raising."""
    while len(store[].owners) > 0 and (len(store[].owners) >= _SLOTS or store[].bytes + n * 4 > _KEEP_BYTES):
        var oldest = -1
        for i in range(len(store[].used)):  # driver-loop: over kept host blocks (at most _SLOTS), least recently used
            if store[].pins[i] == 0 and (oldest < 0 or store[].used[i] < store[].used[oldest]):
                oldest = i
        if oldest < 0:
            return False
        _free_locked(store, oldest)
    return True


def _lookup(key: Int, token: Int, n: Int) raises -> Int:
    var store = _store()
    _lock(store)
    _drain_locked(store)
    store[].tick += 1
    var found = _find_locked(store, key, token, n)
    _unlock(store)
    return found


def _adopt(key: Int, token: Int, n: Int, var block: List[Float32]) raises -> Int:
    """Keep `block` (n floats, rounded) under (`key`, `token`), PINNED; its address. Another thread's block kept
    first is returned instead (pinned) and `block` is freed; 0 when nothing can be kept (every slot pinned)."""
    var store = _store()
    _lock(store)
    _drain_locked(store)
    store[].tick += 1
    var found = _find_locked(store, key, token, n)
    if found == 0 and _room_locked(store, n):
        var address = _append_locked(store, key, token, n, block^)
        _unlock(store)
        return address
    _unlock(store)
    _ = block^
    return found if found > 0 else 0


def _append_locked(store: UnsafePointer[_HostResidentStore, MutAnyOrigin], key: Int, token: Int, n: Int,
                   var block: List[Float32]) -> Int:
    """Keep `block` as the key's slot, PINNED; its address. The caller holds the lock and made room. Non-raising
    (the body of sequence/perf3_seq_resident.mojo _append_locked, for a host block)."""
    var address = Int(block.unsafe_ptr())
    store[].owners.append(key)
    store[].tokens.append(token)
    store[].counts.append(n)
    store[].used.append(store[].tick)
    store[].pins.append(1)  # released by model_resident_host_unpin after the predict has run
    store[].bytes += n * 4
    # the move goes through an untracked pointer to the list, as the last use of the store (the store pointer
    # carries MutAnyOrigin, which may alias every local)
    var blocks = UnsafePointer(to=store[].blocks).unsafe_origin_cast[MutUntrackedOrigin]()
    blocks[].append(block^)
    return address


def model_resident_host_resolve(mut ex: HostExec, mut request: NativeModelRequest) raises -> Int:
    """A predict that names its resident block, on the host executor: `request.resident` True and addresses[1] the
    block (params_ itself for the float32 block; the kept float16 block, built once on a miss). Returns the key now
    PINNED (the caller calls model_resident_host_unpin with it after the predict, on every path), or 0 when nothing
    is pinned (the float32 block, or a float16 predict that keeps none this call: it copies and rounds its own
    copy, as before)."""
    if not request.resident_half:
        # params_ is read-only from the first predict on and the binding holds it through the call: read in place
        request.resident = True
        return 0
    var token = request.resident_token
    var n = request.resident_count
    if n <= 0 or n * 4 > _KEEP_BYTES or len(request.addresses) < 2 or request.addresses[1] == 0:
        return 0
    var key = request.resident_owner + SEQ_RESIDENT_HALF_KEY
    var address = _lookup(key, token, n)
    if address < 0:
        return 0
    if address == 0:
        # the model's first float16 predict since its parameters last changed: copy and round once
        var spec = parse_model(request.program, model_float_words(request.floats))
        if spec.n_params != n:
            return 0  # the predict's own admission refuses it (model_predict_native _resident_admit)
        var block = List[Float32](length=n, fill=Float32(0))
        var at = FP(unsafe_from_address=Int(block.unsafe_ptr()))
        ex.upload(at, FP(unsafe_from_address=request.addresses[1]), n)
        # the plan's refusal (a layer with no float16 form) raises here with predict's own words; `block` goes
        model_half_params_build(ex, spec, at)
        address = _adopt(key, token, n, block^)
        if address == 0:
            return 0
    request.addresses[1] = address
    request.resident = True
    return key


def model_resident_host_unpin(key: Int):
    """Drop the pin model_resident_host_resolve took (0: none). Non-raising."""
    if key == 0:
        return
    try:
        var store = _store()
        _lock(store)
        for i in range(len(store[].owners)):  # driver-loop: over kept host blocks (at most _SLOTS), owner lookup
            if store[].owners[i] == key:
                if store[].pins[i] > 0:
                    store[].pins[i] -= 1
                break
        _unlock(store)
    except:
        pass
