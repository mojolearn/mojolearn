# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Pooled float32 device buffers kept between calls (lane
gap-neural-overhead2, 2026-10-02).

An entry that allocated its large device buffers fresh on every call (the
cross-entropy host entry: logits, dlogits, shift, expo, weights and the
workspace, 256 MB each at the board's 8,192 x 8,192) paid an allocation and
a free per buffer per call; freeing device memory waits on the device and
cost milliseconds per buffer on CUDA (DEVIATION 5718 measured eighteen
frees at 12.3 ms on the RTX 4090). `pool_take` hands out an owned buffer
of EXACTLY `n` floats ON THE CALLER'S CONTEXT, moved out of the pool when an
idle one of that context fits, else a new one; `pool_give` moves it back. A
caller that raises between the two simply frees its buffer, as before (no
slot is left marked busy). The pool is a `_Global` per name (one per
binding and tier, as the contexts), capped at POOL_KEEP_BYTES of idle
buffers. A taken buffer's words are whatever the last holder left, as a
fresh allocation's are unspecified: callers write before they read.
Storage only: no bit moves.

THE CONTEXT KEY (lane final-core, lock-fix2 item 2(a)): the pool matched by
size only, so a named pool used by a family whose context follows the
calling thread's plan root (kernel_methods `_family_ctx` = neural_ctx) could
hand device 0's buffer to a call on device 1 (a kernel on one GPU writing
another GPU's memory). Every buffer this module hands out is recorded at
`pool_take` with its context's key (core/ctx_key.mojo `ctx_cache_key`: the
context handle, as every keyed cache here uses) in ONE process-wide table
(`_POOL_KEYS`, address -> key), and an idle buffer is reused only for a
caller whose context has the same key. The table is separate from the
per-name pools so their layout (and the V3 names every caller passes) is
unchanged and the decision stays in this one file: no caller changes.
Why a lookup by address is sound: every buffer in a pool came through
`pool_take`, which (re)writes its address's key before handing it out, so a
reused device address always carries the key of its current owner. Entries of
buffers freed elsewhere (a caller that raised, an eviction) are dropped at
eviction or replaced when the address comes back; the table is capped
(POOL_KEYS_CAP, oldest first), and a missing key never matches (that idle
buffer is not reused and is evicted in its turn). Lock order: a pool's lock,
then the table's, never the reverse. Cost per take: the scan of the idle
buffers it always made, plus one table scan per idle buffer of the right size;
a fresh allocation adds one table write. Per call, never per element."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.ctx_key import ctx_cache_key

comptime POOL_KEEP_BYTES = 2 * 1024 * 1024 * 1024
# V2 adds the metadata lock; V3 (genfix3, 2026-12-08) is the layout changed since d32396e823 (the hand-number
# check's rule: every slot name's V<n> and this version move together); callers use V3 names. Unchanged by lane
# final-core (the context keys live in `_POOL_KEYS`).
comptime DEVICE_POOL_LAYOUT = 3
#: The most buffer addresses `_POOL_KEYS` remembers (oldest dropped first): far above the live pooled buffers of a
#: process (a few dozen names, each a handful of buffers under POOL_KEEP_BYTES).
comptime POOL_KEYS_CAP = 4096


struct _DevPool(Defaultable, Movable):
    var bufs: List[DeviceBuffer[DType.float32]]
    var bytes: Int
    var lock: List[Int64]

    def __init__(out self):
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.bytes = 0
        self.lock = List[Int64](length=1, fill=0)


struct _PoolKeys(Defaultable, Movable):
    """Device address of every buffer `pool_take` handed out -> its context's key (parallel lists), and the lock."""
    var addresses: List[Int]
    var keys: List[Int]
    var lock: List[Int64]

    def __init__(out self):
        self.addresses = List[Int]()
        self.keys = List[Int]()
        self.lock = List[Int64](length=1, fill=0)


comptime _POOL_KEYS = SharedSlot[_PoolKeys, "MojolearnDevicePoolKeysV1", 1]


def _buffer_address(b: DeviceBuffer[DType.float32]) -> Int:
    return Int(b.unsafe_ptr())


def _key_of(address: Int) raises -> Int:
    """The context key recorded for `address`, or -1 (never a key: a handle address is positive). Takes the table's
    lock (called under a pool's lock: the one lock order)."""
    var t = _POOL_KEYS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](t[].lock.unsafe_ptr())
    var key = -1
    shared_slot_lock(lock)
    for i in range(len(t[].addresses)):  # driver-loop: the recorded buffer addresses
        if t[].addresses[i] == address:
            key = t[].keys[i]
            break
    shared_slot_unlock(lock)
    return key


def _record(address: Int, key: Int) raises:
    """Record (or replace) `address` -> `key`; the oldest entry is dropped past POOL_KEYS_CAP."""
    var t = _POOL_KEYS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](t[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    var at = -1
    for i in range(len(t[].addresses)):  # driver-loop: the recorded buffer addresses
        if t[].addresses[i] == address:
            at = i
            break
    if at >= 0:
        t[].keys[at] = key
    else:
        if len(t[].addresses) >= POOL_KEYS_CAP:
            _ = t[].addresses.pop(0)
            _ = t[].keys.pop(0)
        t[].addresses.append(address)
        t[].keys.append(key)
    shared_slot_unlock(lock)


def _forget(address: Int) raises:
    """Drop `address`'s entry (an evicted buffer: freed after the locks)."""
    var t = _POOL_KEYS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](t[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    for i in range(len(t[].addresses)):  # driver-loop: the recorded buffer addresses
        if t[].addresses[i] == address:
            _ = t[].addresses.pop(i)
            _ = t[].keys.pop(i)
            break
    shared_slot_unlock(lock)


def pool_take[name: StaticString](ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.float32]:
    """An idle pooled buffer of exactly `n` floats (at least one) made on `ctx`'s context (its `ctx_cache_key`),
    else a fresh allocation on `ctx`. Its words are unspecified, as a fresh one's are."""
    comptime SLOT = SharedSlot[_DevPool, name, DEVICE_POOL_LAYOUT]
    var p = SLOT.get_or_create_ptr()
    var need = n if n > 0 else 1
    var key = ctx_cache_key(ctx)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](p[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        for i in range(len(p[].bufs)):  # driver-loop: idle buffer ownership records
            if len(p[].bufs[i]) == need and _key_of(_buffer_address(p[].bufs[i])) == key:
                var buffer = p[].bufs.pop(i)
                p[].bytes -= need * 4
                return buffer^
    finally:
        shared_slot_unlock(lock)
    # A fresh allocation owns no pool metadata. Other callers can keep
    # taking/giving independent buffers while the device allocates this one.
    var fresh = ctx.enqueue_create_buffer[DType.float32](need)
    _record(_buffer_address(fresh), key)
    return fresh^


def pool_give[name: StaticString](var b: DeviceBuffer[DType.float32]) raises:
    """Return a taken buffer; the caller has waited on every use of it. Over
    POOL_KEEP_BYTES the oldest idle buffers are freed first. Its context key
    stays as `pool_take` recorded it."""
    comptime SLOT = SharedSlot[_DevPool, name, DEVICE_POOL_LAYOUT]
    var p = SLOT.get_or_create_ptr()
    var nb = len(b) * 4
    if nb > POOL_KEEP_BYTES:
        _forget(_buffer_address(b))
        _ = b^
        return
    var retired = List[DeviceBuffer[DType.float32]]()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](p[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        if len(p[].bufs) > 0 and p[].bytes + nb > POOL_KEEP_BYTES:
            # Reserve ownership records before removing any buffer. Moving
            # evictions here retains FIFO policy without freeing under lock.
            retired = List[DeviceBuffer[DType.float32]](capacity=len(p[].bufs))
        while len(p[].bufs) > 0 and p[].bytes + nb > POOL_KEEP_BYTES:
            var old_bytes = len(p[].bufs[0]) * 4
            _forget(_buffer_address(p[].bufs[0]))
            retired.append(p[].bufs.pop(0))
            p[].bytes -= old_bytes
        p[].bufs.append(b^)
        p[].bytes += nb
    finally:
        shared_slot_unlock(lock)
        # DeviceBuffer destruction can wait for device work. Keep retired
        # owners alive until metadata is unlocked, including error unwinding.
        _ = retired^
