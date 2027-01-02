# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""x_decomp/rr_svd.mojo's round on the device: one block a pair, RS_TPB
lanes folding its three sums in shared memory, then every lane rotating its
rows. The driver is `DevExec.svd` (x_decomp/device.mojo)."""
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.width_words import ugt, unum, uplus, uroot
from x_decomp.cells import QrWords
from x_decomp.rr_svd import RS_TPB, rs_apply_lane, rs_decide, rs_lane3, rs_lane_sq, rs_pair


def rs_round_kernel[W: DType](
    rt: QrWords[W], vt: QrWords[W], flag: QrWords[DType.float32], n_in: Int32, m_in: Int32, round_in: Int32, tol: Scalar[W]
):
    """Pair block_idx.x of round `round_in`; flag[pair] = 1 when it rotated
    (a sweep's flags are cleared before its first round)."""
    var n = Int(n_in)
    var b = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var pq = rs_pair(Int(round_in), b, Int(m_in))
    if pq[1] >= n:
        return
    var s0 = stack_allocation[RS_TPB, Scalar[W], address_space = AddressSpace.SHARED]()
    var s1 = stack_allocation[RS_TPB, Scalar[W], address_space = AddressSpace.SHARED]()
    var s2 = stack_allocation[RS_TPB, Scalar[W], address_space = AddressSpace.SHARED]()
    var l = rs_lane3(rt, n, pq[0], pq[1], t)
    s0[unsafe_offset=t] = l[0]
    s1[unsafe_offset=t] = l[1]
    s2[unsafe_offset=t] = l[2]
    barrier()
    var w = RS_TPB // 2
    while w > 0:
        if t < w:
            s0[unsafe_offset=t] = uplus(s0[unsafe_offset=t], s0[unsafe_offset=t + w])
            s1[unsafe_offset=t] = uplus(s1[unsafe_offset=t], s1[unsafe_offset=t + w])
            s2[unsafe_offset=t] = uplus(s2[unsafe_offset=t], s2[unsafe_offset=t + w])
        barrier()
        w = w // 2
    var d = rs_decide(s0[unsafe_offset=0], s1[unsafe_offset=0], s2[unsafe_offset=0], tol)
    if ugt(d[0], unum[W, 0.0]()):
        rs_apply_lane(rt, vt, n, pq[0], pq[1], d[1], d[2], t)
        if t == 0:
            flag.unsafe_store(b, Float32(1.0))


def rs_norm_kernel[W: DType](rt: QrWords[W], s: QrWords[W], n_in: Int32):
    """s[j] = ||row j of R^T|| (block j, the pair fold's lanes and tree)."""
    var n = Int(n_in)
    var j = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var s0 = stack_allocation[RS_TPB, Scalar[W], address_space = AddressSpace.SHARED]()
    s0[unsafe_offset=t] = rs_lane_sq(rt, n, j, t)
    barrier()
    var w = RS_TPB // 2
    while w > 0:
        if t < w:
            s0[unsafe_offset=t] = uplus(s0[unsafe_offset=t], s0[unsafe_offset=t + w])
        barrier()
        w = w // 2
    if t == 0:
        s.unsafe_store(j, uroot(s0[unsafe_offset=0]))


# TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (NOISE: NV L40S 8 cells, median 1.00, 0.97..1.05) deleted 2026-11-24 by lane/o3-decomp (ab-outcome-3); code recoverable at c23cb55fda.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.ab-outcome-3.patch
# (`rs_block_gated_kernel`, the Jacobi as ONE block a problem, and its RS_SLOT_LANES / RS_VLANES / RS_SLOTS /
# `_rs_tree8`: the solve of the executor op `svd_op_tall`, which ran only under that arm.)
