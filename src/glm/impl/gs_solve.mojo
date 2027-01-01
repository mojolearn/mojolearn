# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE EQUILIBRATED CHOLESKY SOLVE of a symmetric d x d system on the device, (G + alpha I) w = c: the solve of the
centered-Gram fit (glm/impl/gram_solve.mojo, whose module note says why each step is as it is) and of the logistic
Newton step (glm/impl/qn/newton.mojo). A = S (G + alpha I) S and b = S c with the power-of-two scales of
`ols_equilibration_scale`, the Cholesky a launch a column, the trust gate, the two triangular solves a launch a column,
and w = S w'. The cells are glm/impl/gram_solve_cells.mojo's; the host column is glm/host/gs_solve_host.mojo.

(lane w1289: moved here from gram_solve.mojo unchanged, so that a second user reads this file and not the Gram fit.)"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from checks.numerics import ftz, identical_mul, identical_mul_add
from glm.impl.gram_solve_cells import (
    gs_chol_row, gs_equilibrated_cell, gs_pivot_trusted, gs_regularized_diag, gs_scaled_rhs,
)
from glm.impl.ols_cells import ols_equilibration_scale
from x_decomp.cells import F32Ptr, div0

comptime GS_TPB = 128


def _gs_blocks(count: Int) -> Int:
    return (count + GS_TPB - 1) // GS_TPB if count > 0 else 1


@always_inline
def gs_scale_of(g: F32Ptr, i: Int, d: Int, alpha: Float32) -> Float32:
    """The equilibration scale of column i (`ols_equilibration_scale` of the
    regularized diagonal)."""
    return ols_equilibration_scale(gs_regularized_diag(g.unsafe_load(i * d + i), alpha))


def gs_equilibrate_kernel(g: F32Ptr, c: F32Ptr, a: F32Ptr, adiag: F32Ptr, b: F32Ptr, sv: F32Ptr, d_in: Int32, alpha: Float32):
    """One thread per cell of A; the diagonal threads also write the
    equilibrated diagonal copy (the trust gate reads it after the Cholesky
    overwrote A), the scaled right-hand side and the scale vector."""
    var d = Int(d_in)
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= d * d:
        return
    var i = q // d
    var j = q - i * d
    var si = gs_scale_of(g, i, d, alpha)
    var sj = gs_scale_of(g, j, d, alpha)
    var v = gs_equilibrated_cell(g, i, j, d, alpha, si, sj)
    a.unsafe_store(q, v)
    if i == j:
        adiag.unsafe_store(i, v)
        b.unsafe_store(i, gs_scaled_rhs(c, i, si))
        sv.unsafe_store(i, si)


def gs_info_init_kernel(info: F32Ptr):
    if block_idx.x == 0 and thread_idx.x == 0:
        info.unsafe_store(0, Float32(0))


def gs_chol_step_kernel(a: F32Ptr, adiag: F32Ptr, info: F32Ptr, j: Int32, n: Int32):
    """Column step j of `chol_serial`, one thread per row i >= j (the
    statements of x_decomp/device.mojo `chol_step_kernel`: row j's thread is
    `chol_diag`; every row i > j re-forms the same pivot chain and runs
    `chol_col_elem`'s statements with it). The chain starts from `adiag[j]`,
    the equilibrated diagonal's untouched copy, which is the word a[j, j]
    holds when the step starts (only this step's row-j thread ever writes
    a[j, j]): the same value, read from a word no thread of the step writes."""
    var jj = Int(j)
    var nn = Int(n)
    var i = jj + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= nn:
        return
    gs_chol_row(a, adiag, info, i, jj, nn)


def gs_trust_kernel(l: F32Ptr, adiag: F32Ptr, info: F32Ptr, flag: F32Ptr, d_in: Int32):
    """flag[0] = 1 when the factor is trusted (info 0 and every pivot passes
    the gate), else 0. One thread over the d pivots (d = the feature count;
    the whole launch is d loads)."""
    if block_idx.x != 0 or thread_idx.x != 0:
        return
    var d = Int(d_in)
    var ok = info.unsafe_load(0) == Float32(0)
    for j in range(d):
        if not gs_pivot_trusted(l.unsafe_load(j * d + j), adiag.unsafe_load(j)):
            ok = False
    flag.unsafe_store(0, Float32(1) if ok else Float32(0))


def gs_forward_step_kernel(l: F32Ptr, b: F32Ptr, z: F32Ptr, j: Int32, n: Int32):
    """Forward solve L z = b, column step j: z_j = b_j / L[j, j] (every
    thread forms the same quotient), rows i > j take b_i -= L[i, j] z_j;
    thread j stores z_j into `z` (a separate vector, so no thread of the
    step writes a word another thread of the step reads)."""
    var jj = Int(j)
    var nn = Int(n)
    var i = jj + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= nn:
        return
    var zj = div0(ftz(b.unsafe_load(jj)), l.unsafe_load(jj * nn + jj))
    if i == jj:
        z.unsafe_store(jj, zj)
    else:
        b.unsafe_store(i, ftz(identical_mul_add(-ftz(l.unsafe_load(i * nn + jj)), zj, ftz(b.unsafe_load(i)))))


def gs_backward_step_kernel(l: F32Ptr, z: F32Ptr, w: F32Ptr, j: Int32, n: Int32):
    """Backward solve L^T w = z, column step j (descending): w_j = z_j /
    L[j, j], rows i < j take z_i -= L[j, i] w_j; thread j stores w_j into
    `w` (reads and writes of the step are disjoint, as above)."""
    var jj = Int(j)
    var nn = Int(n)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i > jj:
        return
    var wj = div0(ftz(z.unsafe_load(jj)), l.unsafe_load(jj * nn + jj))
    if i == jj:
        w.unsafe_store(jj, wj)
    else:
        z.unsafe_store(i, ftz(identical_mul_add(-ftz(l.unsafe_load(jj * nn + i)), wj, ftz(z.unsafe_load(i)))))


def gs_unscale_kernel(w: F32Ptr, sv: F32Ptr, d_in: Int32):
    """w_i = s_i w'_i (exact power-of-two scaling, flushed)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(d_in):
        w.unsafe_store(i, ftz(identical_mul(ftz(sv.unsafe_load(i)), ftz(w.unsafe_load(i)))))


def _p(buf: DeviceBuffer[DType.float32]) -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(buf.unsafe_ptr()))


struct GsSolve(Movable):
    """The solve's buffers for one size d, made once and used by every solve of that size. The launches of `solve` read
    them: the owner names this struct after the wait that ends them."""

    var d: Int
    var a: DeviceBuffer[DType.float32]
    var adiag: DeviceBuffer[DType.float32]
    var b: DeviceBuffer[DType.float32]
    var z: DeviceBuffer[DType.float32]
    var s: DeviceBuffer[DType.float32]
    var info: DeviceBuffer[DType.float32]
    var flag: DeviceBuffer[DType.float32]
    var home: HostBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, d: Int) raises:
        self.d = d
        self.a = ctx.enqueue_create_buffer[DType.float32](d * d)
        self.adiag = ctx.enqueue_create_buffer[DType.float32](d)
        self.b = ctx.enqueue_create_buffer[DType.float32](d)
        self.z = ctx.enqueue_create_buffer[DType.float32](d)
        self.s = ctx.enqueue_create_buffer[DType.float32](d)
        self.info = ctx.enqueue_create_buffer[DType.float32](1)
        self.flag = ctx.enqueue_create_buffer[DType.float32](1)
        self.home = ctx.enqueue_create_host_buffer[DType.float32](1)

    def solve(mut self, ctx: DeviceContext, mut g: DeviceBuffer[DType.float32], mut c: DeviceBuffer[DType.float32],
              alpha: Float32, mut w: DeviceBuffer[DType.float32]) raises -> Bool:
        """w = (G + alpha I)^-1 c, enqueued; False, with `w` untouched, when the factor is not trusted. One wait, for the
        verdict. Its two halves in order with that wait between them (lane w1426: `factor`, `trusted`, `back`, which a
        caller with several systems in one queue calls itself, one wait for all their verdicts): the same launches, and
        the same statements here (the three are inlined)."""
        self.factor(ctx, g, c, alpha)
        ctx.synchronize()
        if not self.trusted():
            return False
        self.back(ctx, w)
        return True

    @always_inline
    def factor(mut self, ctx: DeviceContext, mut g: DeviceBuffer[DType.float32], mut c: DeviceBuffer[DType.float32],
               alpha: Float32) raises:
        """A = S (G + alpha I) S, b = S c, the Cholesky and its verdict, whose word is copied home: enqueued, NO wait. The
        caller waits for the context, then asks `trusted`."""
        var d = self.d
        ctx.enqueue_function[gs_equilibrate_kernel](
            _p(g), _p(c), _p(self.a), _p(self.adiag), _p(self.b), _p(self.s), Int32(d), alpha,
            grid_dim=_gs_blocks(d * d), block_dim=GS_TPB,
        )
        ctx.enqueue_function[gs_info_init_kernel](_p(self.info), grid_dim=1, block_dim=1)
        for j in range(d):  # driver-loop: over the columns of the factor
            ctx.enqueue_function[gs_chol_step_kernel](
                _p(self.a), _p(self.adiag), _p(self.info), Int32(j), Int32(d), grid_dim=_gs_blocks(d - j), block_dim=GS_TPB
            )
        ctx.enqueue_function[gs_trust_kernel](
            _p(self.a), _p(self.adiag), _p(self.info), _p(self.flag), Int32(d), grid_dim=1, block_dim=1
        )
        ctx.enqueue_copy(dst_buf=self.home, src_buf=self.flag)

    @always_inline
    def trusted(mut self) -> Bool:
        """The verdict of `factor`, after the wait that ends its launches: one host word."""
        return self.home.unsafe_ptr().unsafe_load(0) != Float32(0)

    @always_inline
    def back(mut self, ctx: DeviceContext, mut w: DeviceBuffer[DType.float32]) raises:
        """The two triangular solves of a trusted factor and w = S w', enqueued: NO wait."""
        var d = self.d
        for j in range(d):  # driver-loop: over the columns of the factor
            ctx.enqueue_function[gs_forward_step_kernel](
                _p(self.a), _p(self.b), _p(self.z), Int32(j), Int32(d), grid_dim=_gs_blocks(d - j), block_dim=GS_TPB
            )
        for jj in range(d):  # driver-loop: over the columns of the factor
            var j = d - 1 - jj
            ctx.enqueue_function[gs_backward_step_kernel](
                _p(self.a), _p(self.z), _p(w), Int32(j), Int32(d), grid_dim=_gs_blocks(j + 1), block_dim=GS_TPB
            )
        ctx.enqueue_function[gs_unscale_kernel](_p(w), _p(self.s), Int32(d), grid_dim=_gs_blocks(d), block_dim=GS_TPB)
