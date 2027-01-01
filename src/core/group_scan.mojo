# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REFUSAL SCANS OF ONE STEP'S STATE, FOUR LAUNCHES AND ONE WAIT (lane w1359).

A byte-LM step admits its tokens (inputs, then targets) and refuses a state it has just written (parameters, first moments,
second moments, then a negative second moment). Each of those was a launch, a readback and a wait of its own, and the two
token scans allocated a device buffer and a pinned host buffer each at every step. The scans read different buffers and
decide nothing about one another, so they go down together: the same kernels at the same geometry
(core/device_scan.mojo), each into its own part of one kept buffer, one copy, one wait, and the host reads the answers in the
order the separate scans refused in. The first refusal is therefore the one reported before, with the same index."""
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_scan import (
    NONFINITE_NONE, SCAN_BLOCKS, SCAN_TPB, _scan_blocks, negative_partial_kernel, nonfinite_partial_kernel,
    token_oob_partial_kernel,
)
from core.step_phase import step_count_d2h, step_count_device_alloc, step_count_host_alloc, step_count_launch, step_count_sync

comptime GROUP_SCANS = 4
"""The scans one group holds: the three state arrays and the sign of the third."""


@fieldwise_init
struct StateFaults(Copyable, Movable):
    """The first bad flat index of each scan of a state, -1 where there is none."""

    var params: Int
    var first: Int
    var second: Int
    var negative: Int


struct DeviceGroupScan(Movable):
    """The kept partials of a group of scans and their pinned mirror, `SCAN_BLOCKS` words a scan."""

    var part: DeviceBuffer[DType.int32]
    var host: HostBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext) raises:
        step_count_device_alloc()
        self.part = ctx.enqueue_create_buffer[DType.int32](GROUP_SCANS * SCAN_BLOCKS)
        step_count_host_alloc()
        self.host = ctx.enqueue_create_host_buffer[DType.int32](GROUP_SCANS * SCAN_BLOCKS)

    def _finite(mut self, ctx: DeviceContext, slot: Int, mut buf: DeviceBuffer[DType.float32], n: Int) raises:
        step_count_launch()
        ctx.enqueue_function[nonfinite_partial_kernel](
            self.part.unsafe_ptr().unsafe_offset(slot * SCAN_BLOCKS), buf.unsafe_ptr(), Int32(n),
            grid_dim=(_scan_blocks(n), 1, 1), block_dim=(SCAN_TPB, 1, 1),
        )

    def _tokens(
        mut self, ctx: DeviceContext, slot: Int, mut ids: DeviceBuffer[DType.int32], n: Int, vocab: Int,
    ) raises:
        step_count_launch()
        ctx.enqueue_function[token_oob_partial_kernel](
            self.part.unsafe_ptr().unsafe_offset(slot * SCAN_BLOCKS), ids.unsafe_ptr(), Int32(n), Int32(vocab),
            grid_dim=(_scan_blocks(n), 1, 1), block_dim=(SCAN_TPB, 1, 1),
        )

    def _read(mut self, ctx: DeviceContext, scans: Int) raises:
        """The partials of the first `scans` scans on the host: the group's one wait."""
        var view = self.part.create_sub_buffer[DType.int32](0, scans * SCAN_BLOCKS)
        step_count_d2h()
        ctx.enqueue_copy(dst_ptr=self.host.unsafe_ptr(), src_buf=view)
        step_count_sync()
        ctx.synchronize()
        _ = view^

    def _first(mut self, slot: Int, n: Int) -> Int:
        """The smallest index scan `slot` of `n` values reported, -1 for none."""
        var best = NONFINITE_NONE
        for i in range(_scan_blocks(n)):  # small-loop(block partials, at most 512 whatever the data): one integer minimum
            best = min(best, self.host.unsafe_ptr().unsafe_load(slot * SCAN_BLOCKS + i))
        return -1 if best == NONFINITE_NONE else Int(best)

    def state(
        mut self, ctx: DeviceContext, mut param: DeviceBuffer[DType.float32], n_param: Int,
        mut m: DeviceBuffer[DType.float32], mut v: DeviceBuffer[DType.float32], n: Int,
    ) raises -> StateFaults:
        """`param[0:n_param]`, `m[0:n]` and `v[0:n]` scanned for a value that is not finite, and `v[0:n]` for a negative
        one. Every count is at least 1."""
        self._finite(ctx, 0, param, n_param)
        self._finite(ctx, 1, m, n)
        self._finite(ctx, 2, v, n)
        step_count_launch()
        ctx.enqueue_function[negative_partial_kernel](
            self.part.unsafe_ptr().unsafe_offset(3 * SCAN_BLOCKS), v.unsafe_ptr(), Int32(n),
            grid_dim=(_scan_blocks(n), 1, 1), block_dim=(SCAN_TPB, 1, 1),
        )
        self._read(ctx, 4)
        return StateFaults(self._first(0, n_param), self._first(1, n), self._first(2, n), self._first(3, n))

    def pair(
        mut self, ctx: DeviceContext, mut a: DeviceBuffer[DType.float32], mut b: DeviceBuffer[DType.float32], n: Int,
    ) raises -> Tuple[Int, Int]:
        """The first index of a value that is not finite in `a[0:n]` and in `b[0:n]` (n at least 1), -1 for none."""
        self._finite(ctx, 0, a, n)
        self._finite(ctx, 1, b, n)
        self._read(ctx, 2)
        return (self._first(0, n), self._first(1, n))

    def tokens(
        mut self, ctx: DeviceContext, mut ids: DeviceBuffer[DType.int32], mut targets: DeviceBuffer[DType.int32],
        n: Int, vocab: Int,
    ) raises -> Bool:
        """Whether one of the `n` inputs or the `n` targets (n at least 1) lies outside `[0, vocab)`."""
        self._tokens(ctx, 0, ids, n, vocab)
        self._tokens(ctx, 1, targets, n, vocab)
        self._read(ctx, 2)
        return self._first(0, n) >= 0 or self._first(1, n) >= 0
