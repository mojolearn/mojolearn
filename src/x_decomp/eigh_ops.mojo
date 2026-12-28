# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device eigh as executor step ops (lane n7-device-linalg-ops,
2026-11-08; plan EXECUTOR_N7_OPS (git history)). The host twins are in
x_decomp/eigh_ops_host.mojo.

Two ops, one algorithm each on every column (NVIDIA, AMD, Apple, the host):

  `eigh_op_dense`    a batch of dense symmetric k x k problems: the
                     round-robin Jacobi of x_decomp/rr.mojo, one block per
                     problem (`rr_batch_kernel`: the sweeps, the convergence
                     test, the sign flip and the ascending order all on the
                     device), after the power-of-two range scale
                     (x_decomp/eigh_scale.mojo). Host twin:
                     `host_eigh_rr_sorted`, problem by problem.
  (`eigh_op_sym`, the one dense problem read-free, is deleted: lane
                     perf-decomp-eigh, 2026-11-13; see the TOMBSTONE at the
                     end. `DevExec.eigh_into` is the dense solve.)
  `eigh_op_tridiag`  one symmetric tridiagonal T (diagonal d, off-diagonal
                     e; a Lanczos or Householder T): Sturm bisection in df64
                     and twisted-factorization vectors
                     (x_decomp/eigh_tridiag_cells.mojo `td_bisect_item`,
                     `td_gap_item`, `td_vec_item`), then the sign flip and
                     the ascending order. A refusal (a gap below
                     TD_GAP_MIN_REL max |lambda|, a nonfinite T or vector
                     norm) is decided on the device and falls back, on the
                     device, to the dense Jacobi of T: both are enqueued,
                     the Jacobi's blocks return at once unless the
                     tridiagonal solve refused, and one commit kernel takes
                     the answer that holds.

Neither op reads anything back or drains. Each writes the caller's w, v and
status only while the gate is open (word 0 of `gate`: the loop's done word,
or `step_gate_open_word` outside a loop); everything else it writes is the
caller's `scratch`, held by the caller to its own wait. `status[0]` is the number of
problems that did not converge (0: every answer holds), so
`step_fail_joins_loop(ctx, registers.words, status, it)` stops a loop on an
unconverged solve, and outside a loop the family reads it at its own sync.

Outputs: w (batch x n) ascending; v (batch x n x n, row major) with
eigenvector c in COLUMN c, sign-flipped (the largest-magnitude entry of each
column positive; `host_sign_flip`).

BITS. The dense op is the Jacobi at every n: `DevExec.eigh` takes the
tridiagonal route from n = TD_MIN_N, so a family moving its dense solve onto
this op at n >= TD_MIN_N changes bits (every column with it; the host twin is
the same Jacobi). A family moving a host LAPACK/NumPy eigh of a Lanczos T
onto `eigh_op_tridiag` changes bits on every column together.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import ftz
from core.device_zero import enqueue_fill_addr
from core.step_gate import StepI32, step_fail_joins_loop
from x_decomp.jacobi_eigh_device import JACOBI_TOL
from x_decomp.pca import SIGNFLIP_TPB, sign_flip_kernel
from x_decomp.spectrum_order_device import enqueue_eigh_ascending
from x_decomp.cells import F32Ptr, I32Ptr, eo_flush_item, eo_tridiag_cell
from x_decomp.eigh_scale import enqueue_es_scale_rect_into, enqueue_es_unscale_ptr, es_rect_words
from x_decomp.eigh_tridiag import td_pad, td_solve_enqueue
from x_decomp.rr import RR_EIGH_SWEEPS, RR_OFF_TPB
from x_decomp.rr_batch import rr_batch_gated_kernel, rrb_cs_len, rrb_part_len

comptime EO_TPB = 256


@always_inline
def _eo_blocks(count: Int) -> Int:
    return (count + EO_TPB - 1) // EO_TPB if count > 0 else 1


@always_inline
def _fp(buf: DeviceBuffer[DType.float32]) -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _ip(buf: DeviceBuffer[DType.int32]) -> I32Ptr:
    return I32Ptr(unsafe_from_address=Int(buf.unsafe_ptr()))


# ---------------------------------------------------------------- kernels


def eo_commit_kernel(gate: StepI32, src: F32Ptr, dst: F32Ptr, count_in: Int32):
    """dst[t] = src[t] while the gate is open (a bit copy)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count_in):
        return
    if gate.unsafe_load(0) != Int32(0):
        return
    dst.unsafe_store(t, src.unsafe_load(t))


def eo_status_zero_kernel(gate: StepI32, status: StepI32):
    """One thread: status[0] = 0 while the gate is open."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    if gate.unsafe_load(0) != Int32(0):
        return
    status.unsafe_store(0, Int32(0))


def eo_status_count_kernel(gate: StepI32, marks: F32Ptr, status: StepI32, batch_in: Int32):
    """Thread b: problem b's mark (`rr_batch_kernel` info[2 b]: 1 converged,
    0 not, -1 its block never ran) adds one to status[0] unless it is 1.
    An integer count: the same word in any order."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b >= Int(batch_in):
        return
    if gate.unsafe_load(0) != Int32(0):
        return
    if marks.unsafe_load(2 * b) != Float32(1.0):
        _ = Atomic.fetch_add(status, Int32(1))


def eo_ftz_copy_kernel(d: F32Ptr, e: F32Ptr, dd: F32Ptr, ee: F32Ptr, n_in: Int32):
    """The tridiagonal's words flushed (the denormal policy of
    x_decomp/eigh_tridiag_cells.mojo; a subnormal input must mean the same
    on a column that flushes on load): dd = ftz(d), ee = ftz(e) (n - 1
    off-diagonal words; ee[n - 1] = 0)."""
    var n = Int(n_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return
    eo_flush_item(d, e, dd, ee, i, n)


def eo_tridiag_dense_kernel(dd: F32Ptr, ee: F32Ptr, t_out: F32Ptr, n_in: Int32):
    """Cell (i, j) of the dense T (the Jacobi fallback's input)."""
    var n = Int(n_in)
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= n * n:
        return
    t_out.unsafe_store(c, eo_tridiag_cell(dd, ee, c, n))


def eo_fallback_skip_kernel(gate: StepI32, td_info: F32Ptr, skip: StepI32):
    """One thread: the Jacobi fallback runs (skip = 0) only while the gate
    is open and the tridiagonal solve refused (td_info[2] != 0)."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    var run = gate.unsafe_load(0) == Int32(0) and td_info.unsafe_load(2) != Float32(0.0)
    skip.unsafe_store(0, Int32(0) if run else Int32(1))


def eo_tridiag_commit_kernel(
    gate: StepI32, td_info: F32Ptr, jmarks: F32Ptr,
    w_td: F32Ptr, z_td: F32Ptr, w_j: F32Ptr, z_j: F32Ptr,
    w: F32Ptr, z: F32Ptr, status: StepI32, n_in: Int32,
):
    """Cell t of the answer while the gate is open: the tridiagonal solve's
    unless it refused, the Jacobi's otherwise; thread 0 writes status[0]
    (1 when the solve refused and the Jacobi did not converge). Loads go
    through branches, never through a pointer select (the Metal rule of
    autograd/ops.mojo `_ld_right`)."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= n * n:
        return
    if gate.unsafe_load(0) != Int32(0):
        return
    var refused = td_info.unsafe_load(2) != Float32(0.0)
    if refused:
        z.unsafe_store(t, z_j.unsafe_load(t))
        if t < n:
            w.unsafe_store(t, w_j.unsafe_load(t))
    else:
        z.unsafe_store(t, z_td.unsafe_load(t))
        if t < n:
            w.unsafe_store(t, w_td.unsafe_load(t))
    if t == 0:
        var bad = refused and jmarks.unsafe_load(0) != Float32(1.0)
        status.unsafe_store(0, Int32(1) if bad else Int32(0))


# ---------------------------------------------------------------- the ops


def _eo_jacobi_words(batch: Int, n: Int) -> Int:
    return (
        td_pad(batch * n * n) + td_pad(batch * rrb_cs_len(n)) + td_pad(batch * rrb_part_len(n)) + td_pad(batch * n)
        + es_rect_words(batch, n)
    )


def _eo_jacobi_enqueue(
    ctx: DeviceContext, skip: I32Ptr, a: F32Ptr, batch: Int, n: Int, bw: F32Ptr, bv: F32Ptr, marks: F32Ptr,
    scratch: F32Ptr,
) raises:
    """The batched Jacobi into op scratch bw (batch x n), bv (batch x n x n)
    and marks (2 batch: converged, sweeps), its blocks skipped when
    skip[0] != 0. `a` is consumed (range-scaled in place); `scratch` holds
    `_eo_jacobi_words(batch, n)`."""
    var dcs = scratch.unsafe_offset(td_pad(batch * n * n))
    var dpart = dcs.unsafe_offset(td_pad(batch * rrb_cs_len(n)))
    var ddg = dpart.unsafe_offset(td_pad(batch * rrb_part_len(n)))
    var dfac = ddg.unsafe_offset(td_pad(batch * n))
    enqueue_es_scale_rect_into(ctx, a, batch, n, n, dfac)
    enqueue_fill_addr[DType.float32](ctx, Int(marks), 2 * batch, Float32(-1.0))
    ctx.enqueue_function[rr_batch_gated_kernel](
        skip, a, scratch, dcs, dpart, ddg, marks, bw, bv, Int32(n),
        Int32(RR_EIGH_SWEEPS), Float32(JACOBI_TOL), grid_dim=batch, block_dim=RR_OFF_TPB,
    )
    enqueue_es_unscale_ptr(ctx, bw, dfac, batch, n)


def eigh_op_dense_words(batch: Int, n: Int) -> Int:
    """Float32 words the `scratch` of `eigh_op_dense` holds."""
    return td_pad(batch * n) + td_pad(batch * n * n) + td_pad(2 * batch) + _eo_jacobi_words(batch, n)


def eigh_op_tridiag_words(n: Int) -> Int:
    """Float32 words the `scratch` of `eigh_op_tridiag` holds."""
    return 9 * td_pad(n) + 4 * td_pad(n * n) + max(4 * n * n, _eo_jacobi_words(1, n))


def eigh_op_dense(
    ctx: DeviceContext,
    mut gate: DeviceBuffer[DType.int32],
    mut a: DeviceBuffer[DType.float32],
    mut w: DeviceBuffer[DType.float32],
    mut v: DeviceBuffer[DType.float32],
    mut status: DeviceBuffer[DType.int32],
    batch: Int,
    n: Int,
    scratch: F32Ptr,
) raises:
    """`batch` dense symmetric n x n problems stacked in `a` (row major,
    both triangles; CONSUMED: range-scaled and rotated in place) into w
    (batch x n, ascending) and v (batch x n x n, eigenvector c in column c),
    status[0] = problems not converged in RR_EIGH_SWEEPS sweeps. Enqueued
    only; w, v and status are written only while the gate is open. `scratch`
    (device words, `eigh_op_dense_words(batch, n)`) is the CALLER's: its
    buffer is named past the caller's own wait, like every other argument's
    (lane w697d: was this op's own buffers, released with it still queued)."""
    if n < 1 or batch < 1:
        raise Error("eigh_op_dense: n and batch must be positive, got n=" + String(n) + " batch=" + String(batch))
    if len(a) < batch * n * n or len(w) < batch * n or len(v) < batch * n * n or len(status) < 1:
        raise Error("eigh_op_dense: a buffer is shorter than batch=" + String(batch) + " problems of n=" + String(n))
    var bw = scratch
    var bv = bw.unsafe_offset(td_pad(batch * n))
    var marks = bv.unsafe_offset(td_pad(batch * n * n))
    var gp = _ip(gate)
    # the gate is the skip word: a done loop runs no sweep
    _eo_jacobi_enqueue(ctx, gp, _fp(a), batch, n, bw, bv, marks, marks.unsafe_offset(td_pad(2 * batch)))
    ctx.enqueue_function[eo_commit_kernel](
        gp, bw, _fp(w), Int32(batch * n), grid_dim=_eo_blocks(batch * n), block_dim=EO_TPB
    )
    ctx.enqueue_function[eo_commit_kernel](
        gp, bv, _fp(v), Int32(batch * n * n), grid_dim=_eo_blocks(batch * n * n), block_dim=EO_TPB
    )
    ctx.enqueue_function[eo_status_zero_kernel](  # small-launch(one word): the op's status word
        gp, _ip(status), grid_dim=(1, 1, 1), block_dim=(1, 1, 1)
    )
    ctx.enqueue_function[eo_status_count_kernel](
        gp, marks, _ip(status), Int32(batch), grid_dim=_eo_blocks(batch), block_dim=EO_TPB
    )


def eigh_op_tridiag(
    ctx: DeviceContext,
    mut gate: DeviceBuffer[DType.int32],
    mut d: DeviceBuffer[DType.float32],
    mut e: DeviceBuffer[DType.float32],
    mut w: DeviceBuffer[DType.float32],
    mut z: DeviceBuffer[DType.float32],
    mut status: DeviceBuffer[DType.int32],
    n: Int,
    scratch: F32Ptr,
) raises:
    """The symmetric tridiagonal T with diagonal d (n) and off-diagonal e
    (e[i] = T[i, i + 1], n - 1 words read) into w (n, ascending) and z
    (n x n, eigenvector c in column c), status[0] = 1 when neither the
    tridiagonal solve nor its Jacobi fallback holds. d and e are only read.
    Enqueued only; w, z and status are written only while the gate is open.
    `scratch` (device words, `eigh_op_tridiag_words(n)`) is the caller's, as
    `eigh_op_dense`'s; solves queued one after another may share it."""
    if n < 1:
        raise Error("eigh_op_tridiag: n must be positive, got " + String(n))
    if len(d) < n or (n > 1 and len(e) < n - 1) or len(w) < n or len(z) < n * n or len(status) < 1:
        raise Error("eigh_op_tridiag: a buffer is shorter than n = " + String(n))
    var nn = n * n
    # `eigh_op_tridiag_words`: nine n-word parts (the small words share the last one: td_pad(n) >= 64), four n x n
    # parts, then the solve's D+ / D- and after them, in queue order, the Jacobi's own scratch over the same words
    var ns = td_pad(n)
    var dd = scratch
    var ee = dd.unsafe_offset(ns)
    var wh = ee.unsafe_offset(ns)
    var wl = wh.unsafe_offset(ns)
    var wt = wl.unsafe_offset(ns)
    var w_td = wt.unsafe_offset(ns)
    var jw = w_td.unsafe_offset(ns)
    var pos = I32Ptr(unsafe_from_address=Int(jw.unsafe_offset(ns)))
    var small = jw.unsafe_offset(2 * ns)
    var td_info = small
    var jmarks = small.unsafe_offset(16)
    var skip = I32Ptr(unsafe_from_address=Int(small.unsafe_offset(32)))
    var ms = td_pad(nn)
    var zt = jw.unsafe_offset(3 * ns)
    var z_td = zt.unsafe_offset(ms)
    var tm = z_td.unsafe_offset(ms)
    var jv = tm.unsafe_offset(ms)
    var inner = jv.unsafe_offset(ms)
    var gp = _ip(gate)
    ctx.enqueue_function[eo_ftz_copy_kernel](
        _fp(d), _fp(e), dd, ee, Int32(n), grid_dim=_eo_blocks(n), block_dim=EO_TPB
    )
    # 1. the tridiagonal solve (td_info[0] = the scale, td_info[2] = refused)
    enqueue_fill_addr[DType.float32](ctx, Int(td_info), 4, Float32(0.0))
    td_solve_enqueue(ctx, dd, ee, td_info, wh, wl, wt, zt, n, inner)
    # the tail every eigh route shares: the sign flip, the ascending order
    ctx.enqueue_function[sign_flip_kernel](zt, Int32(n), grid_dim=(n, 1, 1), block_dim=(SIGNFLIP_TPB, 1, 1))
    enqueue_eigh_ascending(ctx, wt, zt, n, pos, w_td, z_td)
    # 2. the Jacobi of the dense T, every block skipped unless refused
    ctx.enqueue_function[eo_fallback_skip_kernel](  # small-launch(one word): the fallback's gate
        gp, td_info, skip, grid_dim=(1, 1, 1), block_dim=(1, 1, 1)
    )
    ctx.enqueue_function[eo_tridiag_dense_kernel](dd, ee, tm, Int32(n), grid_dim=_eo_blocks(nn), block_dim=EO_TPB)
    _eo_jacobi_enqueue(ctx, skip, tm, 1, n, jw, jv, jmarks, inner)
    # 3. the one commit
    ctx.enqueue_function[eo_tridiag_commit_kernel](
        gp, td_info, jmarks, w_td, z_td, jw, jv, _fp(w), _fp(z), _ip(status), Int32(n),
        grid_dim=_eo_blocks(nn), block_dim=EO_TPB,
    )


def eigh_op_status_joins_loop(
    ctx: DeviceContext, mut words: DeviceBuffer[DType.int32], mut status: DeviceBuffer[DType.int32], it: Int,
) raises:
    """An unconverged eigh (status[0] > 0) stops the loop at iteration `it`
    (`LoopRegisters.failure()` holds the count). Enqueue it right after the
    op."""
    step_fail_joins_loop(ctx, words, status, it)


# TOMBSTONE: `eigh_op_sym` and `_eo_sym_td` (ONE dense problem by `DevExec.eigh`'s route, read-free: the tridiagonal
# solve with the one-block Jacobi as its device-decided fallback, the one-block Jacobi below TD_MIN_N) deleted
# 2026-11-13 by lane perf-decomp-eigh; code recoverable at origin/main bc85d7e247. Measured against 0.8.66: the
# one-block Jacobi on a refused (singular) 220-wide covariance made min-cov-det/istella fit 8.91x on NVIDIA (AMD
# smoke timeout); `DevExec.eigh_into` (x_decomp/device.mojo) runs the 0.8.66 host-driven route with resident outputs.
# The host twin `eigh_op_sym_host` (x_decomp/eigh_ops_host.mojo) stays: it is `HostExec.eigh`'s route.
