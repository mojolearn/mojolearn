# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`WorkingSet`: which `n_ws` training vectors the next block solve gets.

Reference: `cuml/cpp/src/svm/workingset.h` + `workingset.cuh` (cuML
v26.08.00): `SetSize`, `Select` (the FIFO arm), `SimpleSelect`,
`GatherAvailable`, `Initialize`, `AllocateBuffers`. NOT implemented:
`PrioritySelect`, `SelectPrevWs`, `ws_priority*` -- the `FIFO_strategy =
false` arm, which the reference header marks untested ("note that only FIFO is
tested so far", `workingset.h:36`) and nothing dispatches to; see
`svm/NOT_IMPLEMENTED.tsv`. The `n_train = 2 * n_rows` SVR doubling is carried as a
variable and is always `n_rows` in rung 1.

THE CUB CALLS AND WHAT STANDS IN (svm/README.md section 2):

    cub::DeviceRadixSort::SortPairs(f, f_idx)   -> twiddle_keys_kernel +
                                                   core/fast_radix_sort.mojo::
                                                   fast_radix_sort_pairs_u32
                                                   (stable LSD, 32 bits)
    thrust::copy(permutation_iterator(avail))   -> gather_u8_by_u32_kernel
    cub::DeviceSelect::Flagged                  -> SelectScratch.select_*
    raft::copy / cudaMemset / range             -> copy_i32 / fill / range

# =========================================================================
# DEVIATION 631: the selection order is SPELLED as the total order
# (twiddled f bits, then training index). Theirs gets the same order from
# cub's STABILITY over `f_idx = range(n)`, a property of the library that
# their file does not state. The radix sort imported here is stable too
# (`checks/radix_sort_check.mojo` gates it separately from sortedness),
# and the gate for THIS file is the duplicated-rows fixture in
# `svm/checks/svc_check.mojo` (`check_ws_sequence_is_pure_in_f_and_index`)
# plus the sabotage below, which reverses the index half of the order and
# must fail it.
# =========================================================================
"""

from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext

from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from svm.impl.fast_ws_select import (
    FWS_ANY,
    FWS_LOWER,
    FWS_NEGATIVE,
    FWS_NU_STAGES,
    FWS_POSITIVE,
    FWS_STAGES,
    FWS_T,
    FWS_UPPER,
    fws_flags_kernel,
    fws_mark_kernel,
    fws_count_kernel,
    fws_pick_kernel,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_zero import enqueue_fill_n
from svm.checks.device_select import (
    SEL_TPB,
    SelectScratch,
    copy_i32_kernel,
    gather_u8_by_u32_kernel,
    range_i32_kernel,
    twiddle_keys_kernel,
)
from svm.impl.svm_parameter import svm_is_nu, svm_is_svr
from svm.impl.ws_util import (
    WS_TPB,
    set_lower_kernel,
    set_unavailable_kernel,
    set_upper_kernel,
)


#: SABOTAGE (svc_check "break the ws tie-break"): the (key, index) pairs are
#: handed to the stable sort in REVERSED position, so equal f values come
#: out in DESCENDING index order. Must FAIL
#: `check_ws_sequence_is_pure_in_f_and_index` on the duplicated-rows
#: fixture; must not move a fixture with no equal f.
comptime SAB_WS_TIE = is_defined["MOJOLEARN_SVM_SABOTAGE_WS_TIE"]()
#: Apple, FAST and (since lane/apple-identical-neural, 2026-09-26) IDENTICAL:
#: the working-set sort takes `core/fast_radix_sort.mojo`
#: (8-bit digits, 12 launches) instead of the one-bit sort (128 launches).
#: Both are stable sorts by the full key, so the order is the same.
#: EVERY GPU since lane/gap-classical-nv (2026-10-02): NVIDIA and AMD ran
#: the one-bit sort (128 launches per working-set pick) and the host-counted
#: gathers (a drain per gather). Same stable sort by the full key, same
#: picks, so no bit moves. `fws_pick_kernel` ballots at the hardware wave
#: width (AMD wave64).
# TOMBSTONE: MOJOLEARN_SVM_FAST_SORT_OFF (unmeasured old path beside the Apple fast default, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 7684b61797.
# Restore: git apply experiments/removed/MOJOLEARN_SVM_FAST_SORT_OFF.patch; record in docs/TOMBSTONES.md.
comptime FAST_WS_SORT = True
#: FAST on Apple: the three gathers keep their counts on the device
#: (`svm/impl/fast_ws_select.mojo`), no drain per gather. Same working set.
#: `-D MOJOLEARN_SVM_FAST_WS_SELECT_OFF` restores the host-counted gathers.
# TOMBSTONE: MOJOLEARN_SVM_WS1024 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at a4bd9fe9ae.
# Restore: git apply experiments/removed/MOJOLEARN_SVM_WS1024.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_SVM_WS1024: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
comptime SVM_WS_MAX = 2048 if (
    FAST_WS_SORT and GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
) else 1024
"""FAST on Apple: a working set of up to 2048 (the grid solve carries it
over eight blocks of 256, `smoblocksolve.mojo`), half
the SMO outer iterations of 1024 on a hard problem. Taken from
SVM_WS_BIG_MIN training rows: the larger set needs at least SVM_WS_MAX rows
to fill (kernel limit, not a board window)."""
# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_SVM_WS (old path, EXP:1344 NEUTRAL, not merged; the SVM_WS_MAX floor is the default) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at ab40e72f25.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_SVM_WS.patch; record in docs/TOMBSTONES.md.
comptime SVM_WS_BIG_MIN = SVM_WS_MAX


def svm_ws_cap(n_train: Int) -> Int:
    return SVM_WS_MAX if n_train >= SVM_WS_BIG_MIN else 1024
comptime FAST_WS_SELECT = FAST_WS_SORT and not is_defined[
    "MOJOLEARN_SVM_FAST_WS_SELECT_OFF"
]()


def _grid(n: Int) -> Int:
    return (n + SEL_TPB - 1) // SEL_TPB


def twiddle_keys_reversed_kernel(
    f: MutPointer[Float32, MutAnyOrigin],
    keys: MutPointer[UInt32, MutAnyOrigin],
    values: MutPointer[UInt32, MutAnyOrigin],
    n_in: Int32,
):
    """SABOTAGE ONLY (`SAB_WS_TIE`): the same keys and payload, presented
    to the stable sort in REVERSED position (`p = n - 1 - i`), so equal
    keys come out in DESCENDING index order. Correct indices, wrong tie
    order: exactly the defect the gate is for."""
    from max.gpu import block_dim, block_idx, thread_idx
    from std.memory import bitcast

    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if i < n:
        var bits = bitcast[DType.uint32](f.unsafe_load(i))
        var key: UInt32
        if bits & UInt32(0x80000000) != UInt32(0):
            key = ~bits
        else:
            key = bits | UInt32(0x80000000)
        keys.unsafe_store(n - 1 - i, key)
        values.unsafe_store(n - 1 - i, UInt32(i))


struct WorkingSet(Movable):
    """`WorkingSet<math_t>`; one per `Solve`."""

    var firstcall: Bool
    var n_train: Int
    var n_rows: Int
    var n_ws: Int
    var svmType: Int

    # Buffers for the domain size [n_train]
    var f_keys: DeviceBuffer[DType.uint32]
    """Twiddled `f` bits: the radix sort's key column (`f_sorted` after)."""
    var f_idx_sorted: DeviceBuffer[DType.uint32]
    """`f_idx` before the sort, `f_idx_sorted` after (sorted in place)."""
    var tmp_keys: DeviceBuffer[DType.uint32]
    var tmp_vals: DeviceBuffer[DType.uint32]
    var sort_offsets: DeviceBuffer[DType.int32]
    var idx_tmp: DeviceBuffer[DType.int32]
    var available: DeviceBuffer[DType.uint8]
    var available_sorted: DeviceBuffer[DType.uint8]

    # working set buffers size [n_ws]
    var idx: DeviceBuffer[DType.int32]
    """`idx`: the working set. `GetIndices()`."""
    var ws_idx_save: DeviceBuffer[DType.int32]

    var select: SelectScratch
    var fws_state: DeviceBuffer[DType.int32]
    """FAST_WS_SELECT's per-stage counts (one slot a stage: 3, NU 5)."""
    var fws_bc: DeviceBuffer[DType.int32]
    """FAST_WS_SELECT's per-chunk candidate counts (one per FWS_T chunk)."""

    def __init__(
        out self,
        ctx: DeviceContext,
        n_rows: Int,
        n_ws: Int,
        svmType: Int,
    ) raises:
        """`WorkingSet(handle, stream, n_rows, n_ws = 1024, svmType)`."""
        self.firstcall = True
        self.n_rows = n_rows
        self.svmType = svmType
        self.n_train = n_rows * 2 if svm_is_svr(svmType) else n_rows
        # SetSize(n_train, n_ws):
        var ws = n_ws
        if ws == 0 or ws > self.n_train:
            ws = self.n_train
        var cap = svm_ws_cap(self.n_train)
        if ws > cap:
            ws = cap
        self.n_ws = ws
        var nt = self.n_train
        if nt < 1:
            nt = 1
        # AllocateBuffers
        self.f_keys = ctx.enqueue_create_buffer[DType.uint32](nt)
        self.f_idx_sorted = ctx.enqueue_create_buffer[DType.uint32](nt)
        self.tmp_keys = ctx.enqueue_create_buffer[DType.uint32](nt)
        self.tmp_vals = ctx.enqueue_create_buffer[DType.uint32](nt)
        # the sort's (digit, tile) count table
        var n_off = nt
        if frs_counts_len(nt) > n_off:
            n_off = frs_counts_len(nt)
        self.sort_offsets = ctx.enqueue_create_buffer[DType.int32](n_off)
        self.idx_tmp = ctx.enqueue_create_buffer[DType.int32](nt)
        self.available = ctx.enqueue_create_buffer[DType.uint8](nt)
        self.available_sorted = ctx.enqueue_create_buffer[DType.uint8](nt)
        var nw = ws
        if nw < 1:
            nw = 1
        self.idx = ctx.enqueue_create_buffer[DType.int32](nw)
        self.ws_idx_save = ctx.enqueue_create_buffer[DType.int32](nw)
        self.select = SelectScratch(ctx, nt)
        self.fws_state = ctx.enqueue_create_buffer[DType.int32](FWS_NU_STAGES if svm_is_nu(svmType) else FWS_STAGES)
        self.fws_bc = ctx.enqueue_create_buffer[DType.int32]((nt + FWS_T - 1) // FWS_T)
        ctx.synchronize()
        self.initialize(ctx)

    def initialize(mut self, ctx: DeviceContext) raises:
        """`Initialize`: `range(f_idx, n_train)`, `range(idx, n_ws)`. The
        `f_idx` half is re-issued by `twiddle_keys_kernel` before every
        sort (the sort reorders it in place)."""
        ctx.enqueue_function[range_i32_kernel](
            self.idx.unsafe_ptr(), Int32(self.n_ws),
            grid_dim=_grid(self.n_ws), block_dim=SEL_TPB,
        )
        ctx.synchronize()

    def get_size(self) -> Int:
        return self.n_ws

    def select_ws[NU: Bool](
        mut self,
        ctx: DeviceContext,
        mut f: DeviceBuffer[DType.float32],
        mut alpha: DeviceBuffer[DType.float32],
        mut y: DeviceBuffer[DType.float32],
        mut C: DeviceBuffer[DType.float32],
    ) raises:
        """`Select(f, alpha, y, C)`, the FIFO arm
        (reference: `workingset.h:157-189`). `NU`: a nu problem's gathers, an
        upper and a lower one per sign of y (svm/impl/fast_ws_select.mojo
        NU); compiled out of the other problems."""
        if self.n_ws >= self.n_train:
            # All elements are selected, we have initialized idx to cover
            # this case
            return
        var nc = self.n_ws // 4
        var n_selected = 0
        if self.firstcall:
            if nc >= 1:
                self.firstcall = False
            # else: n_ws < 4, stays in firstcall mode (SimpleSelect only)
        else:
            # keep 1/2 of the old working set -- FIFO selection following
            # ThunderSVM: raft::copy(idx, ws_idx_save + 2*nc, 2*nc)
            ctx.enqueue_function[copy_i32_kernel](
                self.idx.unsafe_ptr(), self.ws_idx_save.unsafe_ptr(),
                Int32(0), Int32(2 * nc), Int32(2 * nc),
                grid_dim=_grid(2 * nc), block_dim=SEL_TPB,
            )
            n_selected = nc * 2
        self.simple_select[NU](ctx, f, alpha, y, C, n_selected)
        # raft::copy(ws_idx_save, idx, n_ws)
        ctx.enqueue_function[copy_i32_kernel](
            self.ws_idx_save.unsafe_ptr(), self.idx.unsafe_ptr(),
            Int32(0), Int32(0), Int32(self.n_ws),
            grid_dim=_grid(self.n_ws), block_dim=SEL_TPB,
        )

    def simple_select[NU: Bool](
        mut self,
        ctx: DeviceContext,
        mut f: DeviceBuffer[DType.float32],
        mut alpha: DeviceBuffer[DType.float32],
        mut y: DeviceBuffer[DType.float32],
        mut C: DeviceBuffer[DType.float32],
        n_already_selected_in: Int,
    ) raises:
        """`SimpleSelect` (`workingset.cuh:54-104`). The `ws_priority`
        memset is the unimplemented priority arm's and is omitted with it."""
        var n_already_selected = n_already_selected_in
        var n_needed = self.n_ws - n_already_selected
        var nt = self.n_train

        # cub::DeviceRadixSort::SortPairs(f, f_sorted, f_idx, f_idx_sorted,
        #                                 n_train, 0, 8*sizeof(math_t))
        comptime if SAB_WS_TIE:
            ctx.enqueue_function[twiddle_keys_reversed_kernel](
                f.unsafe_ptr(), self.f_keys.unsafe_ptr(),
                self.f_idx_sorted.unsafe_ptr(), Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
        else:
            ctx.enqueue_function[twiddle_keys_kernel](
                f.unsafe_ptr(), self.f_keys.unsafe_ptr(),
                self.f_idx_sorted.unsafe_ptr(), Int32(nt),
                grid_dim=_grid(nt), block_dim=SEL_TPB,
            )
        # The one-bit sort that stood in the else of FAST_WS_SORT (true in
        # both tiers, so never compiled) and its block-sums buffer are gone.
        fast_radix_sort_pairs_u32(
            ctx, nt, self.f_keys, self.f_idx_sorted,
            self.tmp_keys, self.tmp_vals, self.sort_offsets,
        )

        # the host-counted gathers below know no sign of y: a nu problem takes
        # the device-counted ones in every build
        comptime if FAST_WS_SELECT or NU:
            self._fast_select[NU](ctx, alpha, y, C, n_already_selected)
            return
        # Select n_ws/2 elements from the upper set with the smallest f value
        ctx.enqueue_function[set_upper_kernel](
            self.available.unsafe_ptr(), Int32(nt), alpha.unsafe_ptr(),
            y.unsafe_ptr(), C.unsafe_ptr(),
            grid_dim=(nt + WS_TPB - 1) // WS_TPB, block_dim=WS_TPB,
        )
        n_already_selected += self.gather_available(
            ctx, n_already_selected, n_needed // 2, True
        )

        # Select n_ws/2 elements from the lower set with the highest f values
        ctx.enqueue_function[set_lower_kernel](
            self.available.unsafe_ptr(), Int32(nt), alpha.unsafe_ptr(),
            y.unsafe_ptr(), C.unsafe_ptr(),
            grid_dim=(nt + WS_TPB - 1) // WS_TPB, block_dim=WS_TPB,
        )
        n_already_selected += self.gather_available(
            ctx, n_already_selected, self.n_ws - n_already_selected, False
        )

        # In case we could not find enough elements, then we just fill using
        # the still available elements.
        if n_already_selected < self.n_ws:
            enqueue_fill_n(ctx, self.available, nt, UInt8(1))
            n_already_selected += self.gather_available(
                ctx, n_already_selected, self.n_ws - n_already_selected, True
            )

    def _fast_select[NU: Bool](
        mut self,
        ctx: DeviceContext,
        mut alpha: DeviceBuffer[DType.float32],
        mut y: DeviceBuffer[DType.float32],
        mut C: DeviceBuffer[DType.float32],
        n_fifo: Int,
    ) raises:
        """The upper / lower / fill gathers of `simple_select` with the
        counts on the device (FAST_WS_SELECT). `available` holds the
        per-sorted-position flags, `available_sorted` the selected map."""
        ctx.enqueue_memset(self.available_sorted, UInt8(0))
        if n_fifo > 0:
            ctx.enqueue_function[fws_mark_kernel](
                self.available_sorted.unsafe_ptr(), self.idx.unsafe_ptr(),
                Int32(n_fifo), grid_dim=_grid(n_fifo), block_dim=SEL_TPB,
            )
        comptime if NU:
            # lane w732: a nu pair has one sign of y, so each sign gets its
            # own upper and lower gather (svm/impl/fast_ws_select.mojo NU)
            self._fast_stage[False, True](ctx, alpha, y, C, n_fifo, FWS_UPPER + FWS_POSITIVE, 0)
            self._fast_stage[True, True](ctx, alpha, y, C, n_fifo, FWS_LOWER + FWS_POSITIVE, 1)
            self._fast_stage[False, True](ctx, alpha, y, C, n_fifo, FWS_UPPER + FWS_NEGATIVE, 2)
            self._fast_stage[True, True](ctx, alpha, y, C, n_fifo, FWS_LOWER + FWS_NEGATIVE, 3)
            self._fast_stage[False, True](ctx, alpha, y, C, n_fifo, FWS_ANY, 4)
        else:
            self._fast_stage[False, False](ctx, alpha, y, C, n_fifo, FWS_UPPER, 0)
            self._fast_stage[True, False](ctx, alpha, y, C, n_fifo, FWS_LOWER, 1)
            self._fast_stage[False, False](ctx, alpha, y, C, n_fifo, FWS_ANY, 2)

    @always_inline
    def _fast_stage[FROM_END: Bool, NU: Bool](
        mut self,
        ctx: DeviceContext,
        mut alpha: DeviceBuffer[DType.float32],
        mut y: DeviceBuffer[DType.float32],
        mut C: DeviceBuffer[DType.float32],
        n_fifo: Int,
        mode: Int,
        stage: Int,
    ) raises:
        """One gather of `_fast_select`: the candidate flags, then their
        counts and the pick, one block per FWS_T chunk (lane/cgr-kernel; was
        one block walking the whole sorted list)."""
        var nt = self.n_train
        ctx.enqueue_function[fws_flags_kernel[NU]](
            self.available.unsafe_ptr(), self.f_idx_sorted.unsafe_ptr(),
            Int32(nt), alpha.unsafe_ptr(), y.unsafe_ptr(), C.unsafe_ptr(),
            self.available_sorted.unsafe_ptr(), Int32(mode),
            grid_dim=_grid(nt), block_dim=SEL_TPB,
        )
        var nb = (nt + FWS_T - 1) // FWS_T
        ctx.enqueue_function[fws_count_kernel[FROM_END]](
            self.available.unsafe_ptr(), Int32(nt), self.fws_bc.unsafe_ptr(),
            grid_dim=nb, block_dim=FWS_T,
        )
        ctx.enqueue_function[fws_pick_kernel[FROM_END, NU]](
            self.available.unsafe_ptr(), self.f_idx_sorted.unsafe_ptr(),
            Int32(nt), Int32(nb), self.fws_bc.unsafe_ptr(), self.idx.unsafe_ptr(),
            self.available_sorted.unsafe_ptr(), self.fws_state.unsafe_ptr(),
            Int32(n_fifo), Int32(self.n_ws), Int32(stage),
            grid_dim=nb, block_dim=FWS_T,
        )

    def gather_available(
        mut self,
        ctx: DeviceContext,
        n_already_selected: Int,
        n_needed: Int,
        copy_front: Bool,
    ) raises -> Int:
        """`GatherAvailable` (`workingset.cuh:189-248`)."""
        var nt = self.n_train
        # First we update the mask to ignore already selected elements
        if n_already_selected > 0:
            ctx.enqueue_function[set_unavailable_kernel](
                self.available.unsafe_ptr(), Int32(nt),
                self.idx.unsafe_ptr(), Int32(n_already_selected),
                grid_dim=(nt + WS_TPB - 1) // WS_TPB, block_dim=WS_TPB,
            )
        # Map the mask to the sorted indices
        ctx.enqueue_function[gather_u8_by_u32_kernel](
            self.available_sorted.unsafe_ptr(), self.available.unsafe_ptr(),
            self.f_idx_sorted.unsafe_ptr(), Int32(nt),
            grid_dim=_grid(nt), block_dim=SEL_TPB,
        )
        # Select the available elements (cub::DeviceSelect::Flagged)
        var n_selected = self.select.select_u32_as_i32(
            ctx, self.f_idx_sorted, self.available_sorted, self.idx_tmp, nt
        )
        # Copy to output
        var n_copy = n_needed if n_selected > n_needed else n_selected
        if n_copy > 0:
            var src_off = 0 if copy_front else n_selected - n_copy
            ctx.enqueue_function[copy_i32_kernel](
                self.idx.unsafe_ptr(), self.idx_tmp.unsafe_ptr(),
                Int32(n_already_selected), Int32(src_off), Int32(n_copy),
                grid_dim=_grid(n_copy), block_dim=SEL_TPB,
            )
        return n_copy
