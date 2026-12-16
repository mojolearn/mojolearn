# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CAGRA's FAST entry to the IVF k-NN graph (`cg_ivfg_enqueue`), cut unchanged
from `x_ann/cagra_fast_knn.mojo`: the size rule that decides whether IVFG is
taken, then the shared graph build (`ivf_graph_enqueue`, which every build
compiles for the public k-NN graph). `cagra_knn_enqueue` imports it inside
`comptime if CAGRA_FAST_IVFG` (x_ann/cagra_device.mojo).
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from x_ann.cagra_fast_knn import IVFG_MAX_LISTS, IVFG_ROWS, ivf_graph_enqueue


def cg_ivfg_enqueue[
    PROBES: Int
](
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], n: Int, d: Int, k: Int,
    mut dnd: DeviceBuffer[DType.float32], mut dni: DeviceBuffer[DType.int32],
) raises -> Bool:
    """IVFG: the approximate k-NN graph into dnd / dni. False (nothing
    written) when n is under 2 * PROBES * IVFG_ROWS or a probe pool is too small: the
    caller then builds the exact graph."""
    # lane apple-fast-no-narrow-2 (2026-10-04): IVFG_MIN_N (65536) is
    # removed as benchmark-tuned (a row count picked between board sizes),
    # replacement UNMEASURED. The rule is now total work: IVFG scores about
    # n * PROBES * IVFG_ROWS candidate pairs against the exact graph's n^2,
    # so it is taken only when it scores at most half of them
    # (n >= 2 * PROBES * IVFG_ROWS).
    # TOMBSTONE: MOJOLEARN_LEGACY_NARROW_IVFG_MIN_N (old path, EXP:1335 A/B owed and never run) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 58964eb313.
    # Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_IVFG_MIN_N.patch; record in docs/TOMBSTONES.md.
    if n < 2 * PROBES * IVFG_ROWS:
        return False
    var nlist = n // IVFG_ROWS
    if nlist > IVFG_MAX_LISTS:
        nlist = IVFG_MAX_LISTS
    if nlist < PROBES:
        return False
    return ivf_graph_enqueue(ctx, dx, n, d, k, nlist, PROBES, 0, dnd, dni)
