# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RESIDENT SEQUENCE TENSORS: float32 arrays that live on the shared
sequence context (`sequence_ctx`) between binding calls (lane
gap-neural-io, 2026-10-08; plan plan gaps-2026-10-08 (git history) Section 4;
device binding only).

The board's torch columns for the optimizer and LayerNorm lanes are
kernel-only clocks with every tensor already on the device; ours copied the
caller's host arrays inside every call (an optimizer step moved P and G up
and P down, 3 x 67 MB at 16,777,216 floats, around ~1 ms of kernels; a
LayerNorm fit moved five 67 MB arrays). A Python `SequenceDeviceTensor`
(`python/mojolearn/_x_sequence_device.py`) holds one handle of this pool:
`seq_tensor_alloc` once, `seq_tensor_upload` / `seq_tensor_download` when
the caller moves data, and the device forms of the entries
(`opt_resident_step_dev_py`, `lamb_resident_step_dev_py`,
`adafactor_resident_step_dev_py`, `layer_norm_dev_py`) read and write the
buffers in place. The kernels are the per-call entries' launches on the same
values: no bit moves. Storage is `std.ffi._Global`, one pool per numeric
tier (as `_ResPool`); a freed handle's slot is reused. The Python entries
(`seq_tensor_alloc_py` ...) are `providers/python/sequence_seq_tensor_pyapi.mojo`'s; this
file takes typed handles and addresses only."""
from max.gpu.host import DeviceBuffer

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.session_context import sequence_ctx  # the leaf that holds it: this file compiles no executor (lane w713)
from core.f32_pointer import FP
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.nan_canon import NAN_CANON_ON, nan_canon_f32


struct _SeqTensorPool(Defaultable, Movable):
    #: V4 (lane w1439; the design: ~/mojolearn-evidence/w1421/design_optimizer_pool.md sections 2 and 3, corrected by audit
    #: w1437): a handle is a SLICE of an ARENA. `seq_tensor_alloc` makes an arena of one handle (one buffer, as V3's);
    #: `seq_tensor_alloc_many` makes one arena for several handles, one behind another with no gap, so that an optimizer's
    #: step over them is one run (sequence/opt_resident.mojo `_run_from`: tensors whose ends touch).
    #: The owners, one per arena (a 1-float placeholder for a closed arena)
    var arenas: List[DeviceBuffer[DType.float32]]
    #: per arena: the handles still open in it (0: the arena is closed and its place may be taken)
    var opened: List[Int]
    #: per handle: its arena, and its first float there
    var of: List[Int]
    var at: List[Int]
    #: floats per handle (0 marks a free handle)
    var n: List[Int]
    #: per handle: a kernel may have written its cells (THE COMPUTED WORD, below)
    var computed: List[Bool]
    #: the pool's lock word (lane leftovers-a, concurrency latent item: an alloc's append moved the three lists
    #: while another thread read them, safe only while every caller held device 0's work lock; V3). Held for the
    #: lists' reads and writes only, never across a device wait.
    var lock: List[Int64]

    def __init__(out self):
        self.arenas = List[DeviceBuffer[DType.float32]]()
        self.opened = List[Int]()
        self.of = List[Int]()
        self.at = List[Int]()
        self.n = List[Int]()
        self.computed = List[Bool]()
        self.lock = List[Int64](length=1, fill=Int64(0))


# THE COMPUTED WORD (lane gs-fix-4, 2026-11-26). The download made every NaN word canonical (core/nan_canon.mojo:
# a COMPUTED NaN is a different word on each vendor). It did so for cells no kernel ever wrote as well: a caller's
# array put by `to_device` and read back came home with its NaN payloads and signaling bits rewritten, where the
# CPU column (no resident tensors: `to_device` hands the array back) returns the caller's words. So the same call
# gave different bits on the host column and on a GPU, and every NumPy cast of the read-back array differed
# (test_sequence_{array,object,scalar_cast,string}_* on the L40S). A handle's cells are host words, moved by byte
# copies only, until a kernel is handed its device address: `seq_tensor_ptr` / `seq_tensor_view` are the only two
# ways out of this file, and each sets the word. Upload over the whole tensor clears it. The download canonicalizes
# exactly the handles whose word is set: computed results are unchanged, uploaded words are the same bytes on every column. Per call: one Bool store or load, never a pass over cells.
# (V2: the pool gained a field; an image of another layout must not share the slot. V3: the lock word. V4: arenas and
# slices, lane w1439.)
# A LOAD WIDER THAN ONE FLOAT from a handle's address must walk a scalar head to its own boundary by the address itself
# (sequence/ops.mojo `sumsq_fold` does): a slice begins at any float of its arena, aligned to 4 bytes and no more.
comptime _SEQ_TENSOR_NAME = "MojolearnXSequenceTensorsIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSequenceTensorsFastV4"
comptime _SEQ_TENSORS = SharedSlot[_SeqTensorPool, _SEQ_TENSOR_NAME, 4]


def _lock_of(pool: MutPointer[_SeqTensorPool, MutUntrackedOrigin]) -> MutPointer[Int64, MutUntrackedOrigin]:
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](pool[].lock.unsafe_ptr())


def _pool() raises -> MutPointer[_SeqTensorPool, MutUntrackedOrigin]:
    return rebind[MutPointer[_SeqTensorPool, MutUntrackedOrigin]](_SEQ_TENSORS.get_or_create_ptr())


def _count_locked(pool: MutPointer[_SeqTensorPool, MutUntrackedOrigin], h: Int) -> Int:
    """Handle h's float count, 0 when it is not open; the caller holds the pool's lock."""
    if h < 1 or h > len(pool[].n):
        return 0
    return pool[].n[h - 1]


def _tensor(h: Int) raises -> Int:
    """Checks handle h is open; returns its float count."""
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    var have = _count_locked(pool, h)
    shared_slot_unlock(lock)
    if have == 0:
        raise Error("seq_tensor: handle " + String(h) + " is not open")
    return have


def _sub_buffer(h: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """A view of handle h's first n floats, taken under the pool's lock (the buffer list never moves under it)."""
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    try:
        if _count_locked(pool, h) < n:
            raise Error("seq_tensor: handle " + String(h) + " is not open")
        return pool[].arenas[pool[].of[h - 1]].create_sub_buffer[DType.float32](pool[].at[h - 1], n)
    finally:
        shared_slot_unlock(lock)


def seq_tensor_ptr(h: Int, n: Int, what: String) raises -> FP:
    """The device address of open handle `h`, which must hold exactly
    n floats (the entry's shape check)."""
    var have = _tensor(h)
    if have != n:
        raise Error("seq_tensor: " + what + " holds " + String(have) + " floats, the call needs " + String(n))
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    # a kernel is handed the cells: they may be computed from here on (THE COMPUTED WORD)
    pool[].computed[h - 1] = True
    # (V4: the arena's address and the slice's place in it: one addition more than V3's, under the same lock)
    var address = Int(pool[].arenas[pool[].of[h - 1]].unsafe_ptr()) + 4 * pool[].at[h - 1]
    shared_slot_unlock(lock)
    return FP(unsafe_from_address=address)


def seq_tensor_alloc(n: Int, zero: Bool) raises -> Int:
    """A new resident tensor of n >= 1 floats; zero fills it with +0.0
    on the device (else its contents are unspecified until written).
    Returns the handle (>= 1)."""
    if n < 1:
        raise Error("seq_tensor_alloc: n must be >= 1")
    var ctx = sequence_ctx()
    var buf = ctx.enqueue_create_buffer[DType.float32](n)
    if zero:
        buf.enqueue_fill(Float32(0.0))
    # the fill is ordered before every later use on the one in-order
    # context, so nothing here waits (lane fb15-sync-counts, 2026-11-18: the
    # wait cost one cuStreamSynchronize per tensor: 3 per device LayerNorm
    # forward (y, mean, rstd), 1 per `to_device`, whose upload waits anyway).
    # An allocation failure raises from `enqueue_create_buffer` itself; a
    # failed fill surfaces at the next wait on the context (every read of a
    # resident tensor waits: download, copy, free).
    return _place(buf^, n)


def seq_tensor_adopt(address: Int, n: Int) raises -> Int:
    """A handle over `n` floats of device memory the CALLER owns (a CUDA /
    ROCm tensor given to an optimizer's step, lane w701b): a non-owning view,
    nothing allocated or copied. The caller gives it back with
    `seq_tensor_disown` before its call returns: the memory is only lent for
    the call. Returns the handle (>= 1)."""
    if n < 1 or address == 0:
        raise Error("seq_tensor_adopt: a device address and n >= 1 floats")
    return _place(DeviceBuffer[DType.float32](
        sequence_ctx(), MutPointer[Float32, MutAnyOrigin](unsafe_from_address=address), n, owning=False), n)


def seq_tensor_disown(handles: List[Int]) raises:
    """Every `seq_tensor_adopt` handle of one call closed after ONE wait (a
    queued launch may still use the memory). The non-owning view stays in its
    closed slot, unread (`_tensor` refuses a slot of 0 floats), until the slot
    is reused: dropping it frees nothing."""
    if len(handles) == 0:
        return
    sequence_ctx().synchronize()
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    for k in range(len(handles)):  # small-loop(the call's tensors)
        if pool[].n[handles[k] - 1] != 0:
            pool[].opened[pool[].of[handles[k] - 1]] = 0  # (an adopted tensor is an arena of its own: its place is free)
        pool[].n[handles[k] - 1] = 0
        pool[].computed[handles[k] - 1] = False
    shared_slot_unlock(lock)


def _place(var buf: DeviceBuffer[DType.float32], n: Int) raises -> Int:
    """`buf` of `n` floats as an arena of one handle, in a free place of the pool (or a new one); its handle."""
    var one: List[Int] = [n]
    var made = _place_many(buf^, one)
    return made[0]


def _place_many(var buf: DeviceBuffer[DType.float32], sizes: List[Int]) raises -> List[Int]:
    """`buf` as one ARENA whose slices are `sizes` floats each, one behind another with no gap: the arena in the lowest
    closed place (or a new one), each slice the lowest free handle (or a new one). The handles, in `sizes`' order."""
    var made = List[Int](capacity=len(sizes))
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    var a = -1
    for j in range(len(pool[].opened)):  # small-loop(pool: the arenas): closed arena search, no data
        if pool[].opened[j] == 0 and a < 0:
            a = j
    if a < 0:
        pool[].arenas.append(buf^)
        pool[].opened.append(len(sizes))
        a = len(pool[].opened) - 1
    else:
        pool[].arenas[a] = buf^
        pool[].opened[a] = len(sizes)
    var first = 0
    var look = 0
    for k in range(len(sizes)):  # small-loop(the arena's slices): a free handle each, no data
        var h = -1
        while look < len(pool[].n) and h < 0:  # small-loop(pool: resident tensor handles): free handle search
            if pool[].n[look] == 0:
                h = look
            look += 1
        if h < 0:
            pool[].of.append(a)
            pool[].at.append(first)
            pool[].n.append(sizes[k])
            pool[].computed.append(False)
            h = len(pool[].n) - 1
        else:
            pool[].of[h] = a
            pool[].at[h] = first
            pool[].n[h] = sizes[k]
            pool[].computed[h] = False
        made.append(h + 1)
        first += sizes[k]
    shared_slot_unlock(lock)
    return made^


def seq_tensor_alloc_many(sizes: List[Int], zero: Bool) raises -> List[Int]:
    """Several resident tensors in ONE allocation (lane w1439): tensor k of sizes[k] >= 1 floats, one behind another, so
    that a step of an optimizer over them in this order is one run, and one wait frees them (`seq_tensor_free_many`).
    `zero` fills all of them with +0.0 by one fill. The handles, in order. The memory goes back when the LAST of them is
    freed: a caller that keeps one keeps the allocation."""
    var total = 0
    for k in range(len(sizes)):  # small-loop(the call's tensors)
        if sizes[k] < 1:
            raise Error("seq_tensor_alloc_many: every size must be >= 1")
        total += sizes[k]
    if total < 1:
        raise Error("seq_tensor_alloc_many: at least one tensor")
    var ctx = sequence_ctx()
    var buf = ctx.enqueue_create_buffer[DType.float32](total)
    if zero:
        buf.enqueue_fill(Float32(0.0))
    return _place_many(buf^, sizes)


def _close(handles: List[Int]) raises:
    """Close every open handle of `handles` under ONE lock; an arena whose last handle this closes is given back, after
    ONE wait for all of them (a queued launch may still read the memory) and outside the lock. A close that empties no
    arena waits for nothing: nothing is given back. While its owner is being given back an arena's count is -1: its
    place is not taken until the owner has left it. A handle that is not open is passed over."""
    var pool = _pool()
    var lock = _lock_of(pool)
    var emptied = List[Int]()
    shared_slot_lock(lock)
    for k in range(len(handles)):  # small-loop(the call's tensors)
        var h = handles[k]
        if _count_locked(pool, h) == 0:
            continue
        var a = pool[].of[h - 1]
        pool[].n[h - 1] = 0
        pool[].computed[h - 1] = False
        pool[].opened[a] -= 1
        if pool[].opened[a] == 0:
            pool[].opened[a] = -1
            emptied.append(a)
    shared_slot_unlock(lock)
    if len(emptied) == 0:
        return
    var swapped = 0
    try:
        var ctx = sequence_ctx()
        ctx.synchronize()
        for k in range(len(emptied)):  # small-loop(the arenas this call emptied)
            var placeholder = ctx.enqueue_create_buffer[DType.float32](1)
            shared_slot_lock(lock)
            swap(pool[].arenas[emptied[k]], placeholder)
            pool[].opened[emptied[k]] = 0
            shared_slot_unlock(lock)
            _ = placeholder^  # the freed buffer released after the lock
            swapped = k + 1
    except refused:
        # lane w1446 (audit w1445, F5): where the wait or the one-float buffer is refused, the arenas not yet swapped were
        # left at -1 for ever: their places and their memory were never given back. They are free places again: the next
        # allocation takes one and its assignment frees the owner. Error path only
        shared_slot_lock(lock)
        for k in range(swapped, len(emptied)):  # small-loop(the arenas not yet given back)
            pool[].opened[emptied[k]] = 0
        shared_slot_unlock(lock)
        raise refused^


def seq_tensor_free(h: Int) raises -> Int:
    """Release a handle. Its memory is given back when it is its allocation's last open handle, after the queue drains
    (a queued launch may still read it); a handle of `seq_tensor_alloc` is always that. Returns h."""
    _ = _tensor(h)
    var one: List[Int] = [h]
    _close(one)
    return h


def seq_tensor_free_many(handles: List[Int]) raises:
    """Release several handles with ONE wait at most (lane w1439): every handle must be open."""
    for k in range(len(handles)):  # small-loop(the call's tensors)
        _ = _tensor(handles[k])
    _close(handles)


def seq_tensor_span(handles: List[Int]) raises -> List[Int]:
    """Whether open `handles` are slices of ONE arena that lie one behind another in this order (lane w1439): [the
    arena's number, the first float of the first, the floats in all], or [-1, 0, 0] where they are not. One lock for
    the whole list. Two adopted tensors are never one arena, even where their addresses touch."""
    var apart: List[Int] = [-1, 0, 0]
    if len(handles) == 0:
        return apart^
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    var arena = -1
    var first = 0
    var count = 0
    var joined = True
    for k in range(len(handles)):  # small-loop(the call's tensors)
        var h = handles[k]
        if _count_locked(pool, h) == 0:
            joined = False
            break
        if k == 0:
            arena = pool[].of[h - 1]
            first = pool[].at[h - 1]
        elif pool[].of[h - 1] != arena or pool[].at[h - 1] != first + count:
            joined = False
            break
        count += pool[].n[h - 1]
    shared_slot_unlock(lock)
    if not joined:
        return apart^
    var span: List[Int] = [arena, first, count]
    return span^


def seq_tensor_upload_many(handles: List[Int], addresses: List[Int], sizes: List[Int]) raises:
    """The caller's arrays into several handles, whole (sizes[k] floats at addresses[k] into handles[k], which holds
    exactly that many), with ONE wait for all of them (lane w1439; `seq_tensor_upload` waits a tensor). The caller's
    arrays may change once this returns."""
    var ctx = sequence_ctx()
    var views = List[DeviceBuffer[DType.float32]](capacity=len(handles))
    try:
        for k in range(len(handles)):  # small-loop(the call's tensors): a queued copy each
            var have = _tensor(handles[k])
            if sizes[k] != have:
                raise Error("seq_tensor_upload_many: tensor " + String(k) + " holds " + String(have)
                            + " floats, the array given holds " + String(sizes[k]))
            if addresses[k] == 0:
                raise Error("seq_tensor_upload: null host buffer")
            views.append(_sub_buffer(handles[k], have))
            ctx.enqueue_copy(dst_buf=views[k], src_ptr=FP(unsafe_from_address=addresses[k]))
    finally:
        # (on the way out of a refusal too: a queued copy still reads the caller's array)
        ctx.synchronize()
    _ = len(views)  # the views are held past the wait
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    for k in range(len(handles)):  # small-loop(the call's tensors): every cell is the caller's word again
        pool[].computed[handles[k] - 1] = False
    shared_slot_unlock(lock)


def seq_tensor_upload(h: Int, a: Int, n: Int) raises -> Int:
    """The caller's n floats at address `a` into the handle's first n
    cells, then a wait (the caller's array may change once this returns).
    Returns n."""
    var have = _tensor(h)
    if n < 1 or n > have:
        raise Error("seq_tensor_upload: n must lie in [1, " + String(have) + "]")
    if a == 0:
        raise Error("seq_tensor_upload: null host buffer")
    var ctx = sequence_ctx()
    var view = _sub_buffer(h, n)
    ctx.enqueue_copy(dst_buf=view, src_ptr=FP(unsafe_from_address=a))
    ctx.synchronize()
    _ = view^
    if n == have:
        # every cell is the caller's word again (THE COMPUTED WORD)
        var pool = _pool()
        var lock = _lock_of(pool)
        shared_slot_lock(lock)
        pool[].computed[h - 1] = False
        shared_slot_unlock(lock)
    return n


def seq_tensor_download(h: Int, a: Int, n: Int) raises -> Int:
    """The handle's first n cells into the caller's array at address `a`,
    after every queued launch (one wait). Returns n."""
    var have = _tensor(h)
    if n < 1 or n > have:
        raise Error("seq_tensor_download: n must lie in [1, " + String(have) + "]")
    if a == 0:
        raise Error("seq_tensor_download: null host buffer")
    var ctx = sequence_ctx()
    var view = _sub_buffer(h, n)
    ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=a), src_buf=view)
    ctx.synchronize()
    _ = view^
    var pool = _pool()
    var lock = _lock_of(pool)
    shared_slot_lock(lock)
    var computed = pool[].computed[h - 1]
    shared_slot_unlock(lock)
    # A resident tensor holds float32 cells a model computed, and this is
    # where they leave the device: NAN_CANON_ON
    # (default on; core/nan_canon.mojo) makes every NaN word the one
    # canonical word, across the host's cores. Under _OFF, this is nothing.
    # Only where a kernel may have written the cells (THE COMPUTED WORD): words a caller uploaded and no kernel
    # was handed come back as the bytes that went up, as on the CPU column.
    comptime if NAN_CANON_ON:
        if computed:
            _ = nan_canon_f32(FP(unsafe_from_address=a), n)
    return n


def seq_tensor_view(h: Int, n: Int, what: String) raises -> DeviceBuffer[DType.float32]:
    """A view of open handle `h`'s n floats (exactly its size), for a
    device-to-device copy."""
    _ = seq_tensor_ptr(h, n, what)
    return _sub_buffer(h, n)
