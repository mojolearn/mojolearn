# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Mamba block forwards' projection GEMM on ONE retained workspace
(lane fam-lm, 2026-10-04; IDENTICAL, default ON).

Main's Mamba-1/2/3 forwards call `identical_gemm[False]` for every
projection (in_proj, x_proj, dt_proj, out_proj): each call allocates its
own workspace, launches, WAITS and frees it (the wait is load-bearing there
only because the workspace is freed at its last use). `mamba_proj_gemm`
keeps one workspace per device context, grown to the largest call, and launches
through the asynchronous `identical_gemm_into[False]`: no allocation, no
free and no wait per projection. It is `GemmWorkspace.run[False]`'s logic
(the transformer block's route) with the buffer held here, because the
Mamba stage structs are built per call.

Same dispatcher, same plan, same kernels: no bit moves on any column.

Lifetime: the operands are stage, state and weight buffers (or arena
views) that every caller keeps alive to the block forward's final wait;
the per-context workspace lives for the process. Growth waits first, so a
queued GEMM never loses the workspace it is using. Different device contexts
use distinct buffers keyed by core/ctx_key.mojo.

FAST builds take `identical_gemm[False]`, as before, except a product the
matrix-units route takes (gemm/fast_matrix_units.mojo, the `fast` build on
NVIDIA and AMD): the workspace-less entry allocated a workspace, waited and
freed it for every such product (m k floats for an OP_TN), so those products
run on the same retained workspace, grown to the route's need, and keep
their wait (lane fx-percall-copies, 2026-11-20). Same route, same kernels,
same result.
"""
from core.host_column import HOST_COLUMN
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.ctx_key import ctx_cache_key, ctx_cache_find, ctx_cache_lock, ctx_cache_unlock, CTX_CACHE_RESERVE
from core.ctx_key import ctx_cache_full, CTX_CACHE_FULL_TEXT
from core.step_phase import step_count_device_alloc, step_count_sync
from gemm.neural_dispatch import (
    identical_gemm,
    identical_gemm_into,
    identical_gemm_workspace_max_floats,
)
from gemm.experiments.neural_profile import neural_validate
from gemm.fast_matrix_units import (
    GEMM_FAST_MATRIX_UNITS,
    matrix_units_takes,
    matrix_units_workspace_floats,
)
from core.shared_slot import SharedSlot

from autograd.neural_fast_nvamd import NF_MAMBA_GEMM_WS  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime IDN_MAMBA_GEMM_WS = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_MAMBA_GEMM_WS)
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
    # TOMBSTONE: MOJOLEARN_IDN_MAMBA_GEMM_WS_OFF (unmeasured old path beside the retained-workspace default) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 23341493ec.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA_GEMM_WS_OFF.patch
    # TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (the IDENTICAL old-path umbrella; resident defaults kept, EXP:2438) deleted 2026-11-15 by lane/expdel2-27-neural (non-owner); code recoverable at 67448f09b2.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-27-neural.patch
)


# TOMBSTONE: MOJOLEARN_NN40_WS_HEADROOM (unmeasured opt-in arm: 25% workspace grow-ahead headroom) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 340d379a3c.
# Restore: git apply experiments/removed/MOJOLEARN_NN40_WS_HEADROOM.patch


struct _MambaGemmWs(Defaultable, Movable):
    # lane/fam2-lm: one workspace per device context (`ids[i]` is the key of
    # `bufs[i]`, core/ctx_key.mojo), not one per process.
    # audit-driver (2026-12-08): the lists reserve CTX_CACHE_RESERVE entries and a context's first use appends under
    # `lock` (core/ctx_key.mojo CONCURRENT CONTEXTS): a multi-GPU fit's ranks run their projections at once, each on
    # its own context's entry (was: appended and grown without a lock, so the mamba block kinds were refused there).
    var ids: List[Int]
    var bufs: List[DeviceBuffer[DType.float32]]
    var lock: List[Int64]

    def __init__(out self):
        self.ids = List[Int](capacity=CTX_CACHE_RESERVE)
        self.bufs = List[DeviceBuffer[DType.float32]](capacity=CTX_CACHE_RESERVE)
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _MAMBA_GEMM_WS = SharedSlot[_MambaGemmWs, "MojolearnMambaGemmWsV3", 3]


def _mamba_ws_slot(
    g: UnsafePointer[_MambaGemmWs, MutUntrackedOrigin], ctx: DeviceContext, required: Int
) raises -> Int:
    """The context's workspace entry in `g` (the slot, looked up once by the caller), made (`required` floats) on its
    first use, under the lock (core/ctx_key.mojo CONCURRENT CONTEXTS); a later use is one scan, no lock."""
    var key = ctx_cache_key(ctx)
    var si = ctx_cache_find(g[].ids, key)
    if si >= 0:
        return si
    step_count_device_alloc()
    var made = ctx.enqueue_create_buffer[DType.float32](max(required, 1))  # outside the lock (it may raise)
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](g[].lock.unsafe_ptr())
    ctx_cache_lock(word)
    si = ctx_cache_find(g[].ids, key)
    if si < 0 and ctx_cache_full(len(g[].ids)):
        ctx_cache_unlock(word)  # lane concurrency: never append past the reserve (core/ctx_key.mojo)
        raise Error(CTX_CACHE_FULL_TEXT)
    if si < 0:
        g[].bufs.append(made^)
        g[].ids.append(key)  # after its buffer (core/ctx_key.mojo)
        si = len(g[].ids) - 1
    else:
        _ = made^
    ctx_cache_unlock(word)
    return si


def mamba_gemm_ws_place(ctx: DeviceContext) raises:
    """audit-driver (2026-12-08): make the context's workspace entry now, before a multi-GPU fit's ranks run their
    projections at once (autograd/block_step_ops.mojo `block_kernels_place`, once a placement). The workspace grows
    to the first projection as before."""
    comptime if not HOST_COLUMN:
        comptime if IDN_MAMBA_GEMM_WS or GEMM_FAST_MATRIX_UNITS:
            _ = _mamba_ws_slot(_MAMBA_GEMM_WS.get_or_create_ptr(), ctx, 1)


def _mamba_ws_gemm(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
    required: Int,
) raises:
    """One projection GEMM on the context's retained workspace of at least
    `required` floats: asynchronous, no allocation, free or wait per call
    once the workspace has grown to the largest call."""
    var g = _MAMBA_GEMM_WS.get_or_create_ptr()
    var si = _mamba_ws_slot(g, ctx, required)
    if len(g[].bufs[si]) < required:
        # Queued GEMMs may still use the allocation being replaced.
        step_count_sync()
        ctx.synchronize()
        step_count_device_alloc()
        g[].bufs[si] = ctx.enqueue_create_buffer[DType.float32](required)
    var ws = g[].bufs[si].create_sub_buffer[DType.float32](0, len(g[].bufs[si]))
    identical_gemm_into[False](ctx, c, a, b, ws, m, n, k, op)


def mamba_proj_gemm(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises:
    """`identical_gemm[False](ctx, c, a, b, m, n, k, op)`; under
    IDN_MAMBA_GEMM_WS asynchronous on the retained workspace (the caller's
    final wait covers it); a product the `fast` matrix-units route takes
    runs on the same retained workspace and waits, as that entry does."""
    comptime if HOST_COLUMN:
        # the host column: the profile's oracle (gemm/host/column_gemm.mojo); an
        # if/else, so a host build never compiles the workspace route's kernels
        identical_gemm[False](ctx, c, a, b, m, n, k, op)
    else:
        comptime if IDN_MAMBA_GEMM_WS:
            _mamba_ws_gemm(ctx, c, a, b, m, n, k, op, identical_gemm_workspace_max_floats(m, n, k))
        else:
            comptime if GEMM_FAST_MATRIX_UNITS:
                if matrix_units_takes(m, n, k):
                    neural_validate(m, n, k, op)
                    _mamba_ws_gemm(ctx, c, a, b, m, n, k, op,
                                   max(identical_gemm_workspace_max_floats(m, n, k),
                                       matrix_units_workspace_floats(m, n, k, op)))
                    # The wait `identical_gemm` makes after every product stays: the `fast` forwards carry no
                    # final wait of their own (the IDENTICAL ones do, under IDN_MAMBA_GEMM_WS), so the product is
                    # complete when this returns, as before. What goes is the allocation and free per product.
                    step_count_sync()
                    ctx.synchronize()
                    return
            identical_gemm[False](ctx, c, a, b, m, n, k, op)
