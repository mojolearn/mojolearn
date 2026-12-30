# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Device-resident word buffers named by an integer id (lane py-shared,
2026-09-28): the shared store behind `mojolearn._arena_io.DeviceCache`.

A Python loop that hands a binding the same array call after call (a
cross-validation scorer, an imputer round, an optimizer's state, a model's
weights) uploads it once into a `DeviceStore` slot and passes the id; the
binding copies device to device, or launches on the slot's pointer. A slot
holds 4-byte WORDS (float32, or int32 bits: every copy is a byte copy, so
what a slot holds is exactly the bytes the host gave it).

EACH BINDING OWNS ITS OWN STORE, next to its own DeviceContext, because a
device buffer belongs to the context that made it:

    comptime MY_STORE = SharedSlot[DeviceStore, "MojolearnMyStore<Tier>V1"]
    var s = MY_STORE.get_or_create_ptr()
    var id = s[].put(my_ctx(), host_addr, n_words)

and exports `<prefix>_dev_put(addr, n_words) -> id`, `<prefix>_dev_free(id)`
and `<prefix>_dev_live() -> count` (x_metrics/resident.mojo is the pattern,
three lines each), which `DeviceCache` calls by that prefix. A binding that
takes device-rows input (`mojolearn._arena_io.DeviceRows`, lane cpu4-misc)
also exports `<prefix>_dev_take_rows(src_id, row_words, idx_addr, n_idx) -> id`:
a new slot gathered on the device out of a resident one (`take_rows`).

FREED DETERMINISTICALLY: `free` waits for the context (so no queued launch
still reads the slot), then drops the buffer at once (the slot keeps a
shared one-word placeholder), and the slot is reused under a new
generation (STORE_ID_SLOT_BITS: an old id is refused). Outside FAST a large
freed buffer is kept as a spare for the next put of its length (G2,
STORE_SLOT_POOL, capped at STORE_POOL_KEEP_BYTES). Where bytes live moves
no bit.
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
# TOMBSTONE: MOJOLEARN_XPREP_PINNED_UPLOAD_OFF (slower) deleted 2026-10-09 by fd7e86b46; code recoverable at fd7e86b46^.
# Restore: git apply experiments/removed/MOJOLEARN_XPREP_PINNED_UPLOAD.patch; record in docs/TOMBSTONES.md.
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast

from checks.kernel_matrix import TARGET_COLUMN, COLUMN_APPLE
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.device_zero import enqueue_fill
from core.shared_slot import shared_slot_lock, shared_slot_unlock

#: TOMBSTONE G1 (lane fg-knn-nb pinned upload stage, `MOJOLEARN_XPREP_PINNED_UPLOAD`;
#: deleted 2026-10-09 by lane postmerge-act-1, code recoverable at main 432d6e8ff):
#: `put`/`write` of >= 1M words went through a store-lifetime pinned stage of
#: two 32 MB halves (host memcpy of chunk i overlapping the DMA of chunk
#: i - 1). Post-merge A/B (one run per arm) found the plain pageable copy
#: FASTER on both vendors, gaussian-nb default -> `_OFF`: istella NV 129.8 ->
#: 88.7 ms (0.68x), AMD 46.4 -> 27.9 (0.60x); taxi NV 20.9 -> 19.3 (0.92x), AMD
#: 14.1 -> 12.9 (0.91x); same digests. The host memcpy into the stage plus
#: the pinned allocation cost more than the DMA gain. Every upload is one
#: `enqueue_copy` from the caller's pointer; both defines are refused by
#: core/six_lane_experiment_guards.mojo. No bit moves.

#: G2 (lane fg-knn-nb, slot half; the arena half is x_prep/device.mojo
#: X_PREP_POOL_ARENA): a freed slot's buffer of at least STORE_POOL_MIN_WORDS
#: is kept as a SPARE and handed to the next `put` of exactly its length
#: instead of a free now and a fresh allocation then. Cost reasoning: a
#: program's direct X slot is put and freed once per fit, so a repeated fit
#: of one shape paid a device allocation and a device free of the whole X
#: per call (tens of ms per GB on CUDA, more on ROCm, plus first-touch page
#: mapping). Idle spares are capped at STORE_POOL_KEEP_BYTES (2 GB, the
#: policy cap of core/device_pool.mojo), oldest dropped first. A spare's
#: words are whatever the last slot held; `put` overwrites all of them before
#: any read. Not in FAST (untouched by this lane). DEFAULT ON (storage only,
#: no bit moves).
# TOMBSTONE: MOJOLEARN_XPREP_ARENA_POOL_OFF (old path: the free-at-once store; EXP:1787 CONFIRMED the pool default) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at 9907fddc3f.
# Restore: git apply experiments/removed/MOJOLEARN_XPREP_ARENA_POOL_OFF.patch; record in docs/TOMBSTONES.md.
comptime STORE_SLOT_POOL = GLOBAL_NUMERIC_MODE != NUMERIC_FAST
comptime STORE_POOL_MIN_WORDS = 1 << 20
comptime STORE_POOL_KEEP_BYTES = 2 * 1024 * 1024 * 1024

comptime StoreWP = MutPointer[Float32, MutAnyOrigin]
comptime _StoreU32 = MutPointer[UInt32, MutAnyOrigin]
comptime _StoreI64 = MutPointer[Int64, MutAnyOrigin]
comptime _StoreI32 = MutPointer[Int32, MutAnyOrigin]
comptime STORE_TPB = 256
comptime STORE_MAX_BLOCKS = 65535


def _store_take_kernel(
    src: _StoreU32, n_src: Int64, words: Int64, idx: _StoreI64, n_idx: Int64, dst: _StoreU32,
    status: _StoreI32,
):
    """dst[r, :] = src[idx[r], :] over rows of `words` 4-byte words: one
    thread per output word (grid-stride). A byte copy, so no bit moves; an
    out-of-range index sets status[0] and leaves its row unwritten."""
    var w = Int(words)
    var total = Int(n_idx) * w
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < total:
        var r = t // w
        var c = t - r * w
        var s = Int(idx.unsafe_load(r))
        if s < 0 or s >= Int(n_src):
            status.unsafe_store(0, Int32(1))
        else:
            dst.unsafe_store(t, src.unsafe_load(s * w + c))
        t += step


def _store_cols_kernel(
    src: _StoreU32, d: Int64, cols: _StoreI32, k: Int64, n: Int64, dst: _StoreU32, total: Int64, offset: Int64,
    weight: Float32, scale: Int32,
):
    """dst[r, offset + j] = src[r, cols[j]] over n rows of src (d words a row) into dst rows of `total` words: one
    thread per output word (grid-stride). A word copy (no bit moves), or with `scale` the float32 product
    `src * weight` (one rounded multiply: the host's `res * weight` of the union kind, ensemble/meta_union_run.mojo
    `_weighted`, the same bits). THE DEVICE HAND-OFF's column gather and side-by-side placement (lane w29-device-io)."""
    var kk = Int(k)
    var count = Int(n) * kk
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < count:
        var r = t // kk
        var j = t - r * kk
        var word = src.unsafe_load(r * Int(d) + Int(cols.unsafe_load(j)))
        if scale != 0:
            word = bitcast[DType.uint32](bitcast[DType.float32](word) * weight)
        dst.unsafe_store(r * Int(total) + Int(offset) + j, word)
        t += step


def _store_grid(total: Int) -> Int:
    var b = (total + STORE_TPB - 1) // STORE_TPB
    if b < 1:
        return 1
    if b > STORE_MAX_BLOCKS:
        return STORE_MAX_BLOCKS
    return b


#: A store id is `generation << STORE_ID_SLOT_BITS | slot` (lane
#: gd-device-store, 2026-11-25; the numbering of core/msel_convert.mojo
#: MSEL_ID_SLOT_BITS): a freed slot is handed out again with its generation
#: raised, so an id kept past its free (a second free, a read after free, a
#: wrong caller's id) is refused as not live instead of reading, gathering
#: from or releasing the slot's next holder. Generations start at 1, so
#: every id is positive (a fold X word `-(id + 1)` stays negative).
#:
#: EVERY ID FITS AN INT32 (lane gs-fix, 2026-11-25). Ids travel in Int32
#: words: the arena range triples' `src` (x_prep/arena_io.mojo
#: `upload_ranges`, laid out as List[Int32] by
#: bindings/arena_prog_native_door.mojo) and a slot output's CNT word
#: `-id - 2`. With 32 slot bits the first id was 1 << 32, which an Int32
#: carrier cut to slot 0 with no generation: "device store: id 0 is not
#: live" on every resident x_prep / x_metrics program of the GPU install
#: (15 fn-* / x-prep / splitter lanes, L40S smoke of main 3cd641b37e). So
#: 20 slot bits (1,048,576 live slots a store) and a generation in
#: [1, STORE_ID_GEN_MAX] that wraps back to 1: the largest id is
#: 2047 * 2^20 - 1 = 2^31 - 2^20 - 1, so `id`, `-(id + 1)` and `-id - 2` all
#: fit an Int32. A wrapped generation refuses a stale id unless the slot
#: was reused exactly 2046 times in between.
comptime STORE_ID_SLOT_BITS = 20
comptime STORE_ID_SLOT_MASK = (1 << STORE_ID_SLOT_BITS) - 1
comptime STORE_ID_GEN_MAX = 2046


struct _DeviceStoreTable(Movable):
    """The store's shared state, in heap storage of its own (the
    `DeviceStore` note, THE TABLE IS BEHIND A POINTER). Every method is
    called with the store's lock held."""
    var bufs: List[DeviceBuffer[DType.float32]]
    #: words held by each slot; -1 for a freed slot
    var words: List[Int]
    var released: List[Int]
    #: generation of each slot, raised on every reuse (STORE_ID_SLOT_BITS)
    var gens: List[Int]
    var live: Int
    #: G2: freed slot buffers kept for a put of the same length, and their bytes.
    var spare: List[DeviceBuffer[DType.float32]]
    var spare_bytes: Int

    def __init__(out self):
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.words = List[Int]()
        self.released = List[Int]()
        self.gens = List[Int]()
        self.live = 0
        self.spare = List[DeviceBuffer[DType.float32]]()
        self.spare_bytes = 0

    def slot_of(self, id: Int, need: Int) raises -> Int:
        """The slot of a live `id` holding at least `need` words; raises
        for a freed slot, a stale generation or a short slot."""
        var slot = id & STORE_ID_SLOT_MASK
        if (id < 0 or slot >= len(self.words) or self.words[slot] < 0
                or self.gens[slot] != (id >> STORE_ID_SLOT_BITS)):
            raise Error(String("device store: id ", id, " is not live"))
        if self.words[slot] < need:
            raise Error(String("device store: id ", id, " holds ", self.words[slot], " words, ", need, " read"))
        return slot

    def take_spare(mut self, n_words: Int) -> Int:
        """G2: the index of an idle spare of exactly `n_words`, or -1."""
        comptime if STORE_SLOT_POOL:
            for i in range(len(self.spare)):  # small-loop(idle spare slot buffers): a few buffer handles, never data
                if len(self.spare[i]) == n_words:
                    return i
        return -1

    def add(mut self, var buf: DeviceBuffer[DType.float32], n_words: Int) raises -> Int:
        """Files `buf` (n_words words) under a fresh or released slot; the
        id names the slot's new generation (it wraps past STORE_ID_GEN_MAX,
        so every id fits an Int32)."""
        var slot: Int
        if len(self.released) > 0:
            slot = self.released.pop()
            self.bufs[slot] = buf^
            self.words[slot] = n_words
            self.gens[slot] = 1 if self.gens[slot] >= STORE_ID_GEN_MAX else self.gens[slot] + 1
        else:
            if len(self.words) > STORE_ID_SLOT_MASK:
                raise Error(String("device store: more than ", STORE_ID_SLOT_MASK + 1, " live slots"))
            self.bufs.append(buf^)
            self.words.append(n_words)
            self.gens.append(1)
            slot = len(self.words) - 1
        self.live += 1
        return (self.gens[slot] << STORE_ID_SLOT_BITS) | slot


# THE STORE'S LOCK (lane linalg-owner, 2026-11-22). A store is one process
# slot per binding and the doors release the GIL around put / free /
# take_rows and the program runs that read slots, so two calls at once
# appended to (reallocated) `bufs` under each other and a free replaced a
# slot another call was indexing. Every public method takes `lock` around
# its List steps; an upload, a gather, a device allocation and a buffer
# drop run with the lock released (a put's buffer is filed only after its
# copy; a gather reads a buffer reference copied out under the lock).
#
# THE TABLE IS BEHIND A POINTER (lane gd-device-store, 2026-11-25; the
# pattern of core/msel_host.mojo, lane r2-known 11-22). The lists used to be
# fields of the store read through `self`: the compiler may load such a
# field (a List's data pointer and length) once before the lock and keep the
# snapshot, so two threads could pop the SAME released id (two folds filed
# under one id: "id 1 holds 318 words, 324 read", "take_rows index out of
# range"), and a free wrote through a stale list ("fold slot was not freed:
# device store: id N is not live", SIGSEGV in cross_val_score /
# cross_validate; proving and verify --all on the L40S, 2026-11-25). The
# lists now live in `_DeviceStoreTable`, the one element of the heap List
# `cell`, reached through `_table()` after `shared_slot_lock`; memory reached
# through a pointer the method loads is ordered by the acquire
# compare-and-swap. A new field of shared state goes into
# `_DeviceStoreTable`, never into the store struct.
struct DeviceStore(Defaultable, Movable):
    #: word 0 guards everything in the table
    var lock: List[Int64]
    #: exactly one `_DeviceStoreTable`, never grown, so its address is stable
    var cell: List[_DeviceStoreTable]

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.cell = List[_DeviceStoreTable]()
        self.cell.append(_DeviceStoreTable())

    def _word(self) -> MutPointer[Int64, MutUntrackedOrigin]:
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self.lock.unsafe_ptr()))

    def _table(self) -> MutPointer[_DeviceStoreTable, MutUntrackedOrigin]:
        return MutPointer[_DeviceStoreTable, MutUntrackedOrigin](unsafe_from_address=Int(self.cell.unsafe_ptr()))

    def live_count(self) -> Int:
        """Ids held now, read under the lock (the transport's LIVE readout)."""
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        var n = table[].live
        shared_slot_unlock(word)
        return n

    def _held(self, id: Int, need: Int) raises -> DeviceBuffer[DType.float32]:
        """A reference to id `id`'s buffer, copied out under the lock (it
        keeps the device memory alive past a concurrent free)."""
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            var slot = table[].slot_of(id, need)
            return table[].bufs[slot].copy()
        finally:
            shared_slot_unlock(word)

    def _new_buffer(self, ctx: DeviceContext, n_words: Int) raises -> DeviceBuffer[DType.float32]:
        """G2: a spare of exactly `n_words` when one is idle (taken under
        the lock), else a fresh allocation (made after it). Its words are
        unspecified either way.

        THE SPARE'S DEVICE (lane w1142). A store whose slots lie on each
        caller's own device (x_prep/prep_member_store.mojo) handed a spare
        freed on one device to a slot of another. A spare taken is compared
        with `ctx`'s device after the unlock, one compare of two ids; one of
        another device is put back, which a process on one device never does."""
        comptime if STORE_SLOT_POOL:
            if n_words >= STORE_POOL_MIN_WORDS:
                var table = self._table()
                var word = self._word()
                var others = List[DeviceBuffer[DType.float32]]()  # (empty: no allocation)
                while True:  # small-loop(the idle spares of this length: the first, unless another device's)
                    shared_slot_lock(word)
                    var at = table[].take_spare(n_words)
                    if at < 0:
                        shared_slot_unlock(word)
                        break
                    table[].spare_bytes -= n_words * 4
                    var spare = table[].spare.pop(at)
                    shared_slot_unlock(word)
                    if spare.context().id() == ctx.id():
                        self._spares_back(others, n_words)
                        return spare^
                    others.append(spare^)
                self._spares_back(others, n_words)
        return ctx.enqueue_create_buffer[DType.float32](n_words)

    def _spares_back(self, mut others: List[DeviceBuffer[DType.float32]], n_words: Int):
        """`_new_buffer`'s spares of another device, each of `n_words`, idle again (none on one device)."""
        if len(others) == 0:
            return
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        while len(others) > 0:  # small-loop(the spares taken)
            table[].spare.append(others.pop())
            table[].spare_bytes += n_words * 4
        shared_slot_unlock(word)

    def _upload(self, ctx: DeviceContext, dst: DeviceBuffer[DType.float32], src_addr: Int, n_words: Int) raises:
        """The `n_words` host words at `src_addr` into `dst[0, n_words)`;
        waits. One copy from the caller's pointer (the G1 pinned stage was
        deleted 2026-10-09: slower on both vendors, see the TOMBSTONE above)."""
        if n_words <= 0:
            ctx.synchronize()
            return
        if n_words == len(dst):
            ctx.enqueue_copy(dst_buf=dst, src_ptr=StoreWP(unsafe_from_address=src_addr))
        else:
            ctx.enqueue_copy(
                dst_buf=dst.create_sub_buffer[DType.float32](0, n_words),
                src_ptr=StoreWP(unsafe_from_address=src_addr),
            )
        ctx.synchronize()

    # TOMBSTONE: `stage_upload` (x_prep G3 host spans, MOJOLEARN_XPREP_NO_SLOT_HOP) deleted 2026-10-09
    # (lane postmerge-act-2): G3 slower on the average, gaussian-nb istella NV 1.25x / AMD 1.00x,
    # taxi 1.02x / 1.03x (nv n0630, amd a1090); code recoverable at main 5c137b55e.

    def check(self, id: Int, need: Int) raises:
        """Raises unless `id` is live and holds at least `need` words."""
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            _ = table[].slot_of(id, need)
        finally:
            shared_slot_unlock(word)

    def _file(self, var buf: DeviceBuffer[DType.float32], n_words: Int) raises -> Int:
        """Files `buf` under the lock; its id."""
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            return table[].add(buf^, n_words)
        finally:
            shared_slot_unlock(word)

    def put(self, ctx: DeviceContext, src_addr: Int, n_words: Int) raises -> Int:
        """A new slot holding the `n_words` host words at `src_addr`; waits
        for the copy (the host memory may change after this returns)."""
        if n_words < 1 or src_addr == 0:
            raise Error("device store: put needs at least one word at a non-null address")
        var buf = self._new_buffer(ctx, n_words)
        self._upload(ctx, buf, src_addr, n_words)
        return self._file(buf^, n_words)

    def create(self, ctx: DeviceContext, n_words: Int) raises -> Int:
        """A new slot of `n_words` words with no upload, for a device stage
        that writes every word before any read (lane vdf-xm-kernels: a
        resident label vector's codes). Its words are unspecified."""
        if n_words < 1:
            raise Error("device store: create needs at least one word")
        var buf = self._new_buffer(ctx, n_words)
        return self._file(buf^, n_words)

    def take_rows(
        self, ctx: DeviceContext, src_id: Int, row_words: Int, idx_addr: Int, n_idx: Int
    ) raises -> Int:
        """A new slot holding rows `idx` (the `n_idx` host int64 words at
        `idx_addr`) of slot `src_id`, read as rows of `row_words` words:
        one device gather (lane cpu4-misc, device-rows input). Only the
        index words cross the bus; the rows never visit the host. Raises
        on an out-of-range index (one status word read back); waits."""
        if n_idx < 1 or row_words < 1 or idx_addr == 0:
            raise Error("device store: take_rows needs at least one index and one word a row")
        var src = self._held(src_id, 0)
        var n_src = len(src) // row_words
        var total = n_idx * row_words
        var d_idx = ctx.enqueue_create_buffer[DType.int64](n_idx)
        ctx.enqueue_copy(dst_buf=d_idx, src_ptr=_StoreI64(unsafe_from_address=idx_addr))
        var d_status = ctx.enqueue_create_buffer[DType.int32](2)
        enqueue_fill(ctx, d_status, Int32(0))
        var gathered = ctx.enqueue_create_buffer[DType.float32](total)
        ctx.enqueue_function[_store_take_kernel](
            src.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n_src), Int64(row_words),
            d_idx.unsafe_ptr(), Int64(n_idx), gathered.unsafe_ptr().unsafe_bitcast[UInt32](), d_status.unsafe_ptr(),
            grid_dim=_store_grid(total), block_dim=STORE_TPB,
        )
        var h = ctx.enqueue_create_host_buffer[DType.int32](2)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_status)
        ctx.synchronize()
        var bad = Int(h.unsafe_ptr()[unsafe_offset=0])
        _ = h^
        _ = d_idx^
        _ = d_status^
        _ = src^  # keep the source slot's buffer alive through the gather above
        if bad != 0:
            raise Error("device store: take_rows index out of range")
        return self._file(gathered^, total)

    def columns(self, ctx: DeviceContext, src_id: Int, n: Int, d: Int, cols_addr: Int, k: Int, dst_id: Int,
                total: Int, offset: Int, weight: Float32, scale: Bool) raises:
        """Columns `cols` (the `k` host int32 words at `cols_addr`, each in [0, d)) of slot `src_id`'s n rows of d
        words into columns [offset, offset + k) of slot `dst_id`'s n rows of `total` words, times `weight` in float32
        when `scale` (lane w29-device-io, THE DEVICE HAND-OFF: a union's column gather and placement). Only the
        column words cross the bus. Two distinct slots (one buffer is never passed twice to one launch). Waits."""
        if n < 1 or k < 1:
            return
        if src_id == dst_id or d < 1 or offset < 0 or offset + k > total or cols_addr == 0:
            raise Error("device store: columns needs two slots, a column list and a range inside the destination")
        var cp = _StoreI32(unsafe_from_address=cols_addr)
        for j in range(k):  # small-loop(the column list: a handful of words, checked once per call)
            if Int(cp[unsafe_offset=j]) < 0 or Int(cp[unsafe_offset=j]) >= d:
                raise Error("device store: columns index out of range")
        var src = self._held(src_id, n * d)
        var dst = self._held(dst_id, n * total)
        var d_cols = ctx.enqueue_create_buffer[DType.int32](k)
        ctx.enqueue_copy(dst_buf=d_cols, src_ptr=cp)
        ctx.enqueue_function[_store_cols_kernel](
            src.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(d), d_cols.unsafe_ptr(), Int64(k), Int64(n),
            dst.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(total), Int64(offset), weight, Int32(1 if scale else 0),
            grid_dim=_store_grid(n * k), block_dim=STORE_TPB,
        )
        ctx.synchronize()
        _ = d_cols^
        _ = src^  # both slots' buffers stay referenced past the launch
        _ = dst^

    def write(self, ctx: DeviceContext, id: Int, src_addr: Int, n_words: Int) raises:
        """Overwrite the slot's first `n_words` words from the host; waits."""
        var held = self._held(id, n_words)
        if n_words > 0:
            var view = held.create_sub_buffer[DType.float32](0, n_words)
            self._upload(ctx, view, src_addr, n_words)
            _ = view^
        ctx.synchronize()
        _ = held^

    def read(self, ctx: DeviceContext, id: Int, dst_addr: Int, n_words: Int) raises:
        """The slot's first `n_words` words into host memory, after every
        launch queued before it; waits."""
        var held = self._held(id, n_words)
        if n_words > 0:
            ctx.enqueue_copy(
                dst_ptr=StoreWP(unsafe_from_address=dst_addr),
                src_buf=held.create_sub_buffer[DType.float32](0, n_words),
            )
        ctx.synchronize()
        _ = held^

    def copy_into(self, ctx: DeviceContext, id: Int, dst: DeviceBuffer[DType.float32], at: Int, n_words: Int) raises:
        """Enqueue a device-to-device copy of the slot's first `n_words`
        words into `dst[at, at + n_words)` (no wait: stream order)."""
        var held = self._held(id, n_words)
        if n_words > 0:
            ctx.enqueue_copy(
                dst_buf=dst.create_sub_buffer[DType.float32](at, n_words),
                src_buf=held.create_sub_buffer[DType.float32](0, n_words),
            )
        _ = held^  # the queued copy holds its own reference

    def copy_from[T: DType, //](self, ctx: DeviceContext, id: Int, src: DeviceBuffer[T], n_words: Int) raises:
        """Enqueue a device-to-device copy of `src`'s first `n_words` words
        into the slot's first `n_words` (no wait: stream order; lane
        vdf-scope-linear4, an addition: a device stage's result kept as a
        slot, e.g. LinearRegression's prepared X). T, a four-byte type: the
        words are copied between views of it (int32 codes as integers)."""
        var held = self._held(id, n_words)
        if n_words > 0:
            ctx.enqueue_copy(
                dst_buf=held.create_sub_buffer[T](0, n_words),
                src_buf=src.create_sub_buffer[T](0, n_words),
            )
        _ = held^  # the queued copy holds its own reference

    def store_from[T: DType, //](self, ctx: DeviceContext, id: Int, src: DeviceBuffer[T], n_words: Int) raises:
        """`copy_from` for a `src` another family's context `ctx` owns, WAITED: the slot holds the words on return.
        METAL COPIES ONLY INTO THE ENQUEUING CONTEXT'S OWN BUFFER (2026-12-17: "device context does not match context
        of dst", so a Pipeline of a scaler and a linear model failed on an Apple GPU): there `ctx` is waited on (src is
        complete), then the slot's own context copies and is waited on. CUDA and HIP take the one copy on `ctx`."""
        comptime if TARGET_COLUMN == COLUMN_APPLE:
            ctx.synchronize()
            var held = self._held(id, n_words)
            if n_words > 0:
                var dst = held.create_sub_buffer[T](0, n_words)
                var own = dst.context()
                own.enqueue_copy(dst_buf=dst, src_buf=src.create_sub_buffer[T](0, n_words))
                own.synchronize()
            _ = held^
        else:
            self.copy_from(ctx, id, src, n_words)
            ctx.synchronize()

    def lend(self, ctx: DeviceContext, address: Int, n_words: Int) raises -> Int:
        """A slot over `n_words` device words at `address` that another owner keeps until `lent_back` (lane w891: a
        function's array lent where it lies, read by the runs that take a slot): no copy, no allocation, no wait. `ctx` is
        the store's context, on whose queue the words were written (core/session_queue.mojo)."""
        if n_words < 1 or address == 0:
            raise Error("device store: lend needs at least one word at a non-null address")
        return self._file(DeviceBuffer[DType.float32](ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=address),
                                                      n_words, owning=False), n_words)

    def lent_back(self, ctx: DeviceContext, id: Int) raises:
        """The end of a `lend`, once every run that read the slot has waited: the slot freed, its words untouched and never
        kept as a spare (`free` keeps a slot's buffer; these words are another owner's)."""
        var held = ctx.enqueue_create_buffer[DType.float32](1)
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            var slot = table[].slot_of(id, 0)
            swap(table[].bufs[slot], held)
            table[].words[slot] = -1
            table[].released.append(slot)
            table[].live -= 1
        finally:
            shared_slot_unlock(word)
        _ = held^  # the view of the lent words: dropped outside the lock

    def ptr(self, id: Int, need: Int) raises -> StoreWP:
        """The slot's device pointer, for a binding's own launches."""
        var held = self._held(id, need)
        var address = Int(held.unsafe_ptr())
        _ = held^
        return StoreWP(unsafe_from_address=address)

    def free(self, ctx: DeviceContext, id: Int) raises:
        """Release the slot now: wait for the context, drop the buffer (or
        keep it as a G2 spare). The one-word placeholder is made and the
        dropped buffers are released outside the lock; a second free of the
        same id, or a free of a stale one, raises and touches nothing."""
        ctx.synchronize()
        # The placeholder before the swap, the slot's old buffer after it.
        var held = ctx.enqueue_create_buffer[DType.float32](1)
        var dropped = List[DeviceBuffer[DType.float32]]()
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            var slot = table[].slot_of(id, 0)
            swap(table[].bufs[slot], held)
            table[].words[slot] = -1
            table[].released.append(slot)
            table[].live -= 1
            comptime if STORE_SLOT_POOL:
                # G2: keep the freed buffer as a spare; over STORE_POOL_KEEP_BYTES the
                # oldest spares are dropped first (after the unlock).
                var n = len(held)
                var nb = n * 4
                if n >= STORE_POOL_MIN_WORDS and nb <= STORE_POOL_KEEP_BYTES:
                    while len(table[].spare) > 0 and table[].spare_bytes + nb > STORE_POOL_KEEP_BYTES:  # small-loop(idle spares, oldest first)
                        table[].spare_bytes -= len(table[].spare[0]) * 4
                        dropped.append(table[].spare.pop(0))
                    table[].spare_bytes += nb
                    # A second reference (a handle copy, no device work): the spare keeps
                    # the memory when `held` is dropped below.
                    table[].spare.append(held.copy())
        finally:
            shared_slot_unlock(word)
        _ = dropped^
        _ = held^
