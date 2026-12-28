# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two warp-width pieces of the FAST Lanczos step (`LANCZOS_FAST`, lanczos.mojo), for every GPU column
(lane fast-3-classical, 2026-12-02).

`LANCZOS_FAST` was Apple only (`TARGET_HAS_APPLE_GPU`). Its block sum wrote one partial per 32 threads after a
hardware warp sum, and its SpMV gave each long CSR row 32 lanes and a hardware warp sum: on an AMD wave of 64
lanes the warp sum adds two 32-lane groups, so every partial was counted twice and two rows were summed
together. Here the width is the hardware's (`WARP_SIZE`: 32 on Apple and NVIDIA, 64 on AMD), so the same
kernels are right on every column: Apple and NVIDIA compile the very same arithmetic as before (Apple's fast bits
do not move), AMD gets one partial per 64-lane wave and 64 lanes per row. The NVIDIA and AMD fast set takes the
route by `CF_LANCZOS_FAST` (core/classical_fast_nvamd.mojo; Andrew 2026-12-02, no A/B). Fast-only: nothing in
an identical build reaches these functions.
"""

from max.gpu import WARP_SIZE, block_idx, thread_idx
from max.gpu.primitives.warp import sum as _fl_warp_sum
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

#: Threads per block of the FAST step's reductions (a multiple of every warp width).
comptime FL_TPB = 256


@always_inline
def _fl_block_sum(v: Float32) -> Float32:
    """The block's sum of `v`, valid in thread 0: a hardware warp sum, one partial per warp in shared memory,
    then thread 0 adds the `FL_TPB // WARP_SIZE` partials in warp order. Every thread of the block calls it."""
    comptime assert FL_TPB % WARP_SIZE == 0, "lanczos_fast_wave: FL_TPB must hold whole warps"
    comptime NW = FL_TPB // WARP_SIZE
    var red = stack_allocation[NW, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var s = _fl_warp_sum(v)
    if t % WARP_SIZE == 0:
        red[unsafe_offset=t // WARP_SIZE] = s
    barrier()
    var tot = Float32(0)
    if t == 0:
        for w in range(NW):
            tot += red[unsafe_offset=w]
    return tot


def fl_spmv_warp_kernel[ROWS: Int](
    result: MutPointer[Float32, MutAnyOrigin],
    indptr: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`result[r] = sum_j vals[j] x[cols[j]]` over CSR row r, one hardware warp per row (`ROWS` rows per block,
    block_dim = ROWS * WARP_SIZE): the warp's lanes stride the row, then a warp sum."""
    var t = Int(thread_idx.x)
    var r = Int(block_idx.x) * ROWS + t // WARP_SIZE
    var lane = t % WARP_SIZE
    var acc = Float32(0.0)
    if r < Int(n_in):
        var lo = Int(indptr[unsafe_offset=r])
        var hi = Int(indptr[unsafe_offset=r + 1])
        var j = lo + lane
        while j < hi:
            acc += vals[unsafe_offset=j] * x[unsafe_offset=Int(cols[unsafe_offset=j])]
            j += WARP_SIZE
    var s = _fl_warp_sum(acc)
    if lane == 0 and r < Int(n_in):
        result[unsafe_offset=r] = s
