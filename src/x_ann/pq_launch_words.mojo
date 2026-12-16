# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IVF-PQ DEVICE BUILD'S LAUNCH WORDS (lane untangle3, 2026-12-09: SPLIT out of x_ann/ivf_pq_device.mojo with their
statements unchanged; that module imports them back): the threads per block, the thread index, a device buffer's
address as the kernels' pointer type and the grid size. The cluster family's PQ codebook training
(cluster/pq_codebooks_device.mojo, which holds the subspace gather kernel and the subspaces' k-means loop since this lane)
launches with the same words. A leaf of the nbr stack: it imports only max.gpu."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer

comptime TPB = 128


def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _dp[dt: DType](mut b: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A device buffer's address as the kernels' pointer type."""
    return b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _grid(count: Int) -> Int:
    return (count + TPB - 1) // TPB
