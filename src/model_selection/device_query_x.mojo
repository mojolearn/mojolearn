# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The X of a device kernel entry: uploaded from host words or read out of
a device slot (a hand-off X, or a model-selection fold's rows taken on the
device: core/member_fold_x.mojo), with the finite status word read back with
the entry's result (lane a7a-device-x-svm-gp-krr, 2026-11-09).

The SVM, Gaussian-process and KernelRidge query entries each uploaded X and
then tested it with a synchronising first-non-finite scan and their own
refusal text (svm `check_finite_device`, DEVIATION 636; gp
`_gpc_check_finite`, DEVIATION 1768). Here one value does both forms of
the one admission path:

    var qx = DeviceQueryX(ctx, x_addr, rows, cols)

  host words  one enqueued copy of `rows x cols` float32 from `x_addr`,
              then `enqueue_finite_status` over the copy
              (core/admitted_finite_status.mojo): no synchronisation.
  a slot      (`x_addr` THE FOLD X WORD, negative) the slot's own words,
              where they lie, for a family on the session's queue
              (core/fold_x_device.mojo `fold_x_here`: the kernel SVMs and the
              Gaussian processes), one device copy for any other; then the
              same status test. The entry reads X and never writes it.

Either way the status words are copied into host words right after X, on
the same stream, so they are valid after the entry's next synchronisation
(the one before it hands its result back): the entry returns them and the
caller refuses in scikit-learn's wording 'Input X contains NaN or infinity
(<est>).' The second word is always 0 (a fold's row numbers are tested where
the fold is taken).

An entry whose kernels raise on a non-finite result (the SVM's NaN
decision check, DEVIATION 637) calls `qx.flagged(ctx)` in its error path:
a flagged X is the input's fault, and the door's refusal wins.

Numerics: none. The same bytes reach the same kernels; the tests are
predicates on bits.

HELD (lane fix-svc-query-resident, 2026-11-14; core/query_x_held.mojo). The
buffers live in a `QueryXBuffers`. A resident model's predict asks
`resident_query_x(store, ctx, lease, ...)`: with a live lease
it reuses the lease's held buffers (no device or pinned allocation, no fill
launch; a prefix view when the call has fewer rows than the largest seen)
and `resident_query_x_done` gives them back after the call's
synchronisation. Lease 0 takes the per-call buffers above. Read the words through `finite_word()`
and `range_word()` (a held word is compared with the call's mark).
"""
from core.fold_x_device import fold_x_fill, fold_x_here, fold_x_view
from max.gpu.host import DeviceBuffer, DeviceContext
from core.admitted_finite_status import enqueue_finite_status
from core.query_x_held import QueryXBuffers
from core.ctx_key import ctx_cache_key
from core.fitted_resident_store import FittedResidentStore, fitted_query_put, fitted_query_take


struct DeviceQueryX(Movable):
    """The query X on the device (`x`, rows x cols float32, C order) and its
    buffers (`bufs`: the status words, 0 finite, and their host copy), see
    the module note. `x` is `bufs.x` itself, for held buffers larger than
    this call its first rows x cols floats, or a slot's words where they lie
    (`bufs.x` is then not read)."""
    var x: DeviceBuffer[DType.float32]
    var bufs: QueryXBuffers
    var rows: Int
    var cols: Int

    def __init__(out self, ctx: DeviceContext, x_addr: Int, rows: Int, cols: Int) raises:
        """Per-call buffers (the form every fit X uses)."""
        if rows <= 0 or cols <= 0:
            raise Error("device query X: rows and columns must be positive, got "
                        + String(rows) + " x " + String(cols))
        if x_addr == 0:
            raise Error("device query X: the query has a null address")
        var n = rows * cols
        # THE FOLD X WORD (core/fold_x_device.mojo): a negative address names a device slot, read where it lies when this
        # context is the slots' own, else one device copy
        var here = fold_x_here(ctx, x_addr)
        # x, status (filled 0) and the pinned pair (core/query_x_held.mojo).
        var bufs = QueryXBuffers(ctx, 1 if here else n, False)
        var x: DeviceBuffer[DType.float32]
        if here:
            x = fold_x_view(x_addr, n)
        else:
            x = bufs.x.copy()
            fold_x_fill(ctx, x, x_addr, n)
        enqueue_finite_status(ctx, x.unsafe_ptr(), n, bufs.status.unsafe_ptr(), 0)
        # Read back with the entry's result: valid after its next
        # synchronisation (the stream orders this copy before the kernels).
        ctx.enqueue_copy(dst_ptr=bufs.words.unsafe_ptr(), src_buf=bufs.status)
        self.x = x^
        self.bufs = bufs^
        self.rows = rows
        self.cols = cols

    def __init__(out self, *, var x: DeviceBuffer[DType.float32], var bufs: QueryXBuffers, rows: Int, cols: Int):
        self.x = x^
        self.bufs = bufs^
        self.rows = rows
        self.cols = cols

    @staticmethod
    def held(ctx: DeviceContext, x_addr: Int, rows: Int, cols: Int, var prior: Optional[QueryXBuffers]) raises -> DeviceQueryX:
        """Host words at `x_addr` into held buffers: `prior` (a model's held
        buffers, when it has some for this context and at least this many
        floats) or new ones of exactly this call's size (they replace
        `prior`: grow only). One H2D copy, the status kernel with this
        call's mark, one D2H copy of the pair; no allocation, no fill. A
        slot's words (`fold_x_here`) are read where they lie: the held
        buffers of any size serve their status words."""
        if rows <= 0 or cols <= 0:
            raise Error("device query X: rows and columns must be positive, got "
                        + String(rows) + " x " + String(cols))
        if x_addr == 0:
            raise Error("device query X: the query has a null address")
        var n = rows * cols
        var device = ctx_cache_key(ctx)
        var here = fold_x_here(ctx, x_addr)
        var need = 1 if here else n
        var reuse = False
        if prior:
            reuse = prior.value().fits(device, need)
        var bufs: QueryXBuffers
        if reuse:
            bufs = prior.take()
        else:
            # Another context, or more rows than held: the old buffers go.
            _ = prior^
            bufs = QueryXBuffers(ctx, need, True)
        bufs.next_mark()
        var x: DeviceBuffer[DType.float32]
        if here:
            x = fold_x_view(x_addr, n)
        else:
            if n == bufs.capacity:
                x = bufs.x.copy()
            else:
                x = bufs.x.create_sub_buffer[DType.float32](0, n)
            fold_x_fill(ctx, x, x_addr, n)  # host words, or a slot of another context
        enqueue_finite_status(ctx, x.unsafe_ptr(), n, bufs.status.unsafe_ptr(), 0, bufs.mark)
        ctx.enqueue_copy(dst_ptr=bufs.words.unsafe_ptr(), src_buf=bufs.status)
        return DeviceQueryX(x=x^, bufs=bufs^, rows=rows, cols=cols)

    def finite_word(self) -> Int32:
        """1 when X held a NaN or an infinity (after a synchronisation)."""
        return self.bufs.finite_word()

    def range_word(self) -> Int32:
        """The second status word: 0 (module note)."""
        return self.bufs.range_word()

    def flag_value(self) -> Int32:
        """What a status kernel stores on a hit in this call (the held
        buffers' mark, else 1): an entry's own device test into word
        QUERY_X_DECISION_SLOT (core/query_x_held.mojo) passes it."""
        return self.bufs.flag_value()

    def decision_word(self) -> Int32:
        """1 when the entry flagged its decisions NaN (after a
        synchronisation)."""
        return self.bufs.decision_word()

    def status_buffer(self) -> DeviceBuffer[DType.int32]:
        """A handle copy of the device status words (the same memory)."""
        return self.bufs.status.copy()

    def words_addr(self) -> Int:
        """The pinned status pair's host address (per-call buffers: a
        nonzero word is flagged)."""
        return Int(self.bufs.words.unsafe_ptr())

    def flagged(self, ctx: DeviceContext) raises -> Bool:
        """Synchronise and report a flagged X: an entry's error path asks
        this before it re-raises a kernel's own refusal."""
        ctx.synchronize()
        return self.finite_word() != 0 or self.range_word() != 0

    def release(deinit self) -> QueryXBuffers:
        """The buffers, for the holder to keep (the x view goes first)."""
        _ = self.x^
        return self.bufs^


comptime _FittedStorePtr = Pointer[FittedResidentStore, MutAnyOrigin]


def resident_query_x(store: _FittedStorePtr, ctx: DeviceContext, lease: Int, x_addr: Int, rows: Int,
                     cols: Int) raises -> DeviceQueryX:
    """The query of a resident model's predict: the lease's held buffers
    under a live lease, else per-call buffers. Pair with `resident_query_x_done` after the call's
    synchronisation."""
    # TOMBSTONE: MOJOLEARN_IDN_QUERY_X_HELD_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    if lease > 0:
        return DeviceQueryX.held(ctx, x_addr, rows, cols, fitted_query_take(store, lease))
    return DeviceQueryX(ctx, x_addr, rows, cols)


def resident_query_x_done(store: _FittedStorePtr, lease: Int, var qx: DeviceQueryX):
    """Give held buffers back to `lease` (after the call's synchronisation,
    its words read); per-call buffers are freed. Never raises."""
    if qx.bufs.held():
        fitted_query_put(store, lease, qx^.release())
    else:
        _ = qx^
