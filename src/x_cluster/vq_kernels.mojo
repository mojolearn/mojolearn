# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.cluster.vq's device kernels (lane w780): one thread per cell of x_cluster/vq_bodies.mojo. Only the GPU
column imports this file (x_cluster/device_ops.mojo `DeviceOps.vq_*`)."""
from max.gpu import block_dim, block_idx, thread_idx
from x_cluster.bodies import FPtr
from x_cluster.vq_bodies import vq_mean_cell, vq_square_part, vq_spread_cell


@always_inline
def _vq_tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def vq_mean_kernel(sums: FPtr, k: Int32, d: Int32, codes: FPtr):
    var t = _vq_tid()
    if t < Int(k) * Int(d):
        vq_mean_cell(sums, Int(d), codes, t)


def vq_square_part_kernel(z: FPtr, n: Int32, d: Int32, np: Int32, parts: FPtr):
    var t = _vq_tid()
    if t < Int(np) * Int(d):
        vq_square_part(z, Int(n), Int(d), Int(np), parts, t)


def vq_spread_kernel(parts: FPtr, n: Int32, d: Int32, np: Int32, dst: FPtr):
    var f = _vq_tid()
    if f < Int(d):
        vq_spread_cell(parts, Int(n), Int(d), Int(np), dst, f)
