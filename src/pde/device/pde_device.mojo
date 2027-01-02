# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The PDE family on the device (lane nf-pde, 2026-12-01); the arithmetic is pde/pde_body.mojo's, the host column is
pde/host/pde_host.mojo (the same sequence of the same bodies, the same words).

ONE UPLOAD, ONE DOWNLOAD. The inputs go up once; every step of the method runs on the device, one launch per stage
over every grid point at once (one thread per point, mode or cell); the result comes down once. The host does no
arithmetic on values between the upload and the download: the coefficients were made before the upload
(pde/pde_plan.mojo), and every scalar of an iteration (the conjugate-gradient ratios, the adaptive shallow-water
step) is made on the device by a one-thread launch of the same body the host calls, into a small scalar block that
the point kernels read. The loops over time steps, iterations and tree levels are the method's driver loops.

THE REDUCTIONS (hazard row 2): `pde_reduce1_kernel` / `pde_reduce2_kernel` fold block k of PDE_RB words in shared
memory at strides PDE_RB / 2 .. 1, exactly the pairs of the host's `_host_level`; the levels repeat until one word
is left, which lands in its slot of the scalar block.

FIELDS ON THE DEVICE (lane w912): a field a session lends is read where it lies (`_input`; one the steps write over is copied
on the device first, `_field`) and the answer stays there (`_answer`, `_real_answer`): no upload, no download. The lending is
core/device_lent.mojo's.

THE CONTEXT is the FFT family's, FFT_CTX_SLOT, one of the session's queue (core/session_queue.mojo): the spectral solvers run
that family's device pass (x_fft/device/fft_device.mojo `fft_device_pass`), whose kept tables live in its process store and are
made per context, so an fft and a spectral solve of one length share a table.
The FFT passes keep their work buffers in `hold` until a synchronize; the Burgers loop drains it every
PDE_HOLD_STEPS steps so the held memory stays bounded.

THE WORD W of a call (lanes S10b, S10c; pde/pde_plan.mojo A FLOAT64 CALL): every kernel, buffer and answer of the solvers is over it,
chosen once (`pde_run_device`).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from core.device_lent import device_answer_end, device_view
from core.hostptr import f32_ptr
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import FFT_CTX_SLOT
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from core.launch_log import activity_downloaded
from core.width_words import unum
from x_fft.fft_plan import FftPassOf, fft_one_over
from x_fft.device.fft_device import fft_device_pass
from pde.pde_body import (
    PdePtr, PdeWords, PDE_RB, PDE_RED_SUM, PDE_RED_MAX, PDE_TERM_VALUE, PDE_TERM_SQ, PDE_TERM_DOT, PDE_TERM_SPEED,
    pde_tree_combine, pde_reduce_term, pde_heat_point, pde_jacobi_point, pde_cg_start_point, pde_cg_residual_point,
    pde_cg_product_point, pde_cg_update_point, pde_cg_direction_point, pde_cg_ratio, pde_upwind_point,
    pde_lax_wendroff_point, pde_wave_start_point, pde_leapfrog_point, pde_copy_point, pde_fill_point, pde_sw_point,
    pde_sw_step_scalars, pde_real_to_complex_point, pde_complex_real_point, pde_square_point, pde_poisson_point,
    pde_heat_spectral_point, pde_dealias_point, pde_burgers_point,
)
from pde.pde_plan import (
    PdeRequest, PDE_OP_HEAT, PDE_OP_ADVECTION, PDE_OP_WAVE, PDE_OP_SHALLOW_WATER, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_OP_BURGERS_SPECTRAL, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI, PDE_ADV_UPWIND,
    PDE_SW_ADAPTIVE, PC_R0, PC_G, PC_DIAG, PC_INV_DIAG, PC_NU0, PC_H0, PC_Q0, PC_K01, PC_K02, PC_K12, PC_S0, PC_HS0,
    PC_DT, PC_GRAV, PC_HALF_G, PC_DX, PC_DY, PC_SW_DT, PC_CFL, PC_DMIN, PC_KF0, PC_DT_TOTAL, PC_HALF_DT, PC_NU_DT,
    PDE_STAYS, PC_HR0, PDE_COEFFICIENT_BIT, PdeStepOf,
)
from pde.pde_run import pde_refuse_coefficient
from pde.device.pde_varied import (
    pde_heat_varied_kernel, pde_varied_residual_kernel, pde_varied_product_kernel, pde_varied_jacobi_kernel,
    pde_upwind_varied_kernel, pde_leapfrog_varied_kernel, pde_heat_varied_first_kernel, pde_varied_residual_first_kernel,
    pde_varied_jacobi_first_kernel, pde_upwind_varied_first_kernel, pde_wave_varied_first_kernel,
)

#: Threads per block of every point launch; the reduction blocks are PDE_RB threads.
comptime PDE_TPB = 256

#: Burgers steps between the drains of the FFT passes' held work buffers.
comptime PDE_HOLD_STEPS = 8

#: The staging pool of the downloads.
comptime _PDE_POOL = "MojolearnXPdeDownloadV1"

#: The scalar block's words: [0..4] the conjugate-gradient rho, pq, alpha, rho', beta; the shallow-water step's
#: [speed max, dt, dt / dx, dt / dy, t] reuse slots 0..4.
comptime PDE_SCALARS = 8


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(total: Int) -> Int:
    return (total + PDE_TPB - 1) // PDE_TPB


# ---------------------------------------------------------------- the point kernels


def pde_copy_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32):
    var i = _gid()
    if i >= Int(total):
        return
    pde_copy_point(src, dst, i)


def pde_fill_kernel[W: DType](dst: PdeWords[W], total: Int32, value: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_fill_point(dst, i, value)


def pde_heat_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                    bc: Int32, g: Scalar[W], r0: Scalar[W], r1: Scalar[W], r2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_heat_point(src, dst, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), g, r0, r1, r2)


def pde_jacobi_kernel[W: DType](b: PdeWords[W], x: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32,
                      first: Int32, bc: Int32, g: Scalar[W], inv_diag: Scalar[W], r0: Scalar[W], r1: Scalar[W], r2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_jacobi_point(b, x, dst, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), g, inv_diag, r0, r1, r2)


def pde_cg_start_kernel[W: DType](b: PdeWords[W], x: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                        bc: Int32, g: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_cg_start_point(b, x, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), g)


def pde_cg_residual_kernel[W: DType](b: PdeWords[W], x: PdeWords[W], r: PdeWords[W], p: PdeWords[W], total: Int32, n0: Int32, n1: Int32,
                           n2: Int32, first: Int32, bc: Int32, diag: Scalar[W], r0: Scalar[W], r1: Scalar[W], r2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_cg_residual_point(b, x, r, p, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), diag, r0, r1, r2)


def pde_cg_product_kernel[W: DType](p: PdeWords[W], q: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                          bc: Int32, diag: Scalar[W], r0: Scalar[W], r1: Scalar[W], r2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_cg_product_point(p, q, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), diag, r0, r1, r2)


def pde_cg_update_kernel[W: DType](x: PdeWords[W], r: PdeWords[W], p: PdeWords[W], q: PdeWords[W], s: PdeWords[W], total: Int32):
    """x += alpha p, r -= alpha q; alpha = s[2], made on the device by `pde_cg_scalar_kernel`."""
    var i = _gid()
    if i >= Int(total):
        return
    pde_cg_update_point(x, r, p, q, i, s[unsafe_offset=2])


def pde_cg_direction_kernel[W: DType](r: PdeWords[W], p: PdeWords[W], s: PdeWords[W], total: Int32):
    """p = r + beta p; beta = s[4]."""
    var i = _gid()
    if i >= Int(total):
        return
    pde_cg_direction_point(r, p, i, s[unsafe_offset=4])


def pde_cg_scalar_kernel[W: DType](s: PdeWords[W], which: Int32):
    """One thread: which 0, alpha = s[2] = ratio(rho = s[0], pq = s[1]); which 1, beta = s[4] = ratio(rho' = s[3],
    rho = s[0]), then rho = rho' (the host column's order)."""
    if _gid() != 0:
        return
    if which == 0:
        s[unsafe_offset=2] = pde_cg_ratio(s[unsafe_offset=0], s[unsafe_offset=1])
    else:
        s[unsafe_offset=4] = pde_cg_ratio(s[unsafe_offset=3], s[unsafe_offset=0])
        s[unsafe_offset=0] = s[unsafe_offset=3]


def pde_upwind_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                      bc: Int32, g: Scalar[W], u0: Scalar[W], u1: Scalar[W], u2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_upwind_point(src, dst, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), g, u0, u1, u2)


def pde_lax_wendroff_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32,
                            bc: Int32, g: Scalar[W], h0: Scalar[W], h1: Scalar[W], h2: Scalar[W], q0: Scalar[W], q1: Scalar[W],
                            q2: Scalar[W], k01: Scalar[W], k02: Scalar[W], k12: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_lax_wendroff_point(src, dst, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), g, h0, h1, h2, q0, q1, q2,
                           k01, k02, k12)


def pde_wave_start_kernel[W: DType](src: PdeWords[W], vel: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32,
                          first: Int32, bc: Int32, g: Scalar[W], dt: Scalar[W], hs0: Scalar[W], hs1: Scalar[W],
                          hs2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_wave_start_point(src, vel, dst, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), g, dt, hs0, hs1, hs2)


def pde_leapfrog_kernel[W: DType](prev: PdeWords[W], cur: PdeWords[W], dst: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32,
                        first: Int32, bc: Int32, g: Scalar[W], s0: Scalar[W], s1: Scalar[W], s2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_leapfrog_point(prev, cur, dst, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), g, s0, s1, s2)


def pde_sw_pack_kernel[W: DType](h: PdeWords[W], hu: PdeWords[W], hv: PdeWords[W], state: PdeWords[W], cells: Int32):
    """The three input planes into the state buffer."""
    var j = _gid()
    if j >= Int(cells):
        return
    var c = Int(cells)
    state[unsafe_offset=j] = h[unsafe_offset=j]
    state[unsafe_offset=c + j] = hu[unsafe_offset=j]
    state[unsafe_offset=2 * c + j] = hv[unsafe_offset=j]


def pde_sw_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], s: PdeWords[W], ny: Int32, nx: Int32, bc: Int32, grav: Scalar[W],
                  half_g: Scalar[W]):
    """One finite-volume step of every cell; ly = s[3], lx = s[2] (the step's scalars)."""
    var j = _gid()
    if j >= Int(ny) * Int(nx):
        return
    pde_sw_point(src, dst, j, Int(ny), Int(nx), Int(bc), grav, half_g, s[unsafe_offset=3], s[unsafe_offset=2])


def pde_sw_scalar_kernel[W: DType](s: PdeWords[W], adaptive: Int32, cfl: Scalar[W], dmin: Scalar[W], dx: Scalar[W], dy: Scalar[W]):
    """One thread: the step's dt, ratios and time (`pde_sw_step_scalars`, the host's one call per step)."""
    if _gid() != 0:
        return
    pde_sw_step_scalars(s, adaptive != 0, cfl, dmin, dx, dy)


def pde_r2c_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32):
    var i = _gid()
    if i >= Int(total):
        return
    pde_real_to_complex_point(src, dst, i)


def pde_c2r_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32):
    var i = _gid()
    if i >= Int(total):
        return
    pde_complex_real_point(src, dst, i)


def pde_square_kernel[W: DType](src: PdeWords[W], dst: PdeWords[W], total: Int32):
    var i = _gid()
    if i >= Int(total):
        return
    pde_square_point(src, dst, i)


def pde_poisson_kernel[W: DType](z: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32, k0: Scalar[W],
                       k1: Scalar[W], k2: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_poisson_point(z, i, Int(n0), Int(n1), Int(n2), Int(first), k0, k1, k2)


def pde_heat_spectral_kernel[W: DType](z: PdeWords[W], total: Int32, n0: Int32, n1: Int32, n2: Int32, first: Int32, k0: Scalar[W],
                             k1: Scalar[W], k2: Scalar[W], dt_total: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_heat_spectral_point(z, i, Int(n0), Int(n1), Int(n2), Int(first), k0, k1, k2, dt_total)


def pde_dealias_kernel[W: DType](z: PdeWords[W], total: Int32):
    var i = _gid()
    if i >= Int(total):
        return
    pde_dealias_point(z, i, Int(total))


def pde_burgers_kernel[W: DType](z: PdeWords[W], q: PdeWords[W], total: Int32, kf: Scalar[W], half_dt: Scalar[W], nu_dt: Scalar[W]):
    var i = _gid()
    if i >= Int(total):
        return
    pde_burgers_point(z, q, i, Int(total), kf, half_dt, nu_dt)


# ---------------------------------------------------------------- the reductions


def pde_reduce1_kernel[W: DType](a: PdeWords[W], part: PdeWords[W], n: Int32, off: Int32, kind: Int32, term: Int32, n0: Int32,
                       n1: Int32, n2: Int32, first: Int32, bc: Int32, grav: Scalar[W]):
    """Block k: the tree of words k PDE_RB .. k PDE_RB + PDE_RB - 1 of `term` over a (zero padded) into
    part[off + k]."""
    var vals = stack_allocation[PDE_RB, Scalar[W], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var k = Int(block_idx.x)
    var i = k * PDE_RB + t
    var v = unum[W, 0.0]()
    if i < Int(n):
        v = pde_reduce_term(Int(term), a, a, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), grav)
    vals[unsafe_offset=t] = v
    barrier()
    # the shared-memory tree of hazard row 2: strides PDE_RB / 2 .. 1, word t with word t + stride, the host's
    # `_host_level` pairs; every thread of the block reaches every barrier (no early return before them)
    var w = PDE_RB // 2
    while w >= 1:
        if t < w:
            vals[unsafe_offset=t] = pde_tree_combine(Int(kind), vals[unsafe_offset=t], vals[unsafe_offset=t + w])
        barrier()
        w = w // 2
    if t == 0:
        part[unsafe_offset=Int(off) + k] = vals[unsafe_offset=0]


def pde_reduce2_kernel[W: DType](a: PdeWords[W], b: PdeWords[W], part: PdeWords[W], n: Int32, off: Int32, kind: Int32, term: Int32,
                       n0: Int32, n1: Int32, n2: Int32, first: Int32, bc: Int32):
    """As `pde_reduce1_kernel` for a term of two vectors (the weighted inner product)."""
    var vals = stack_allocation[PDE_RB, Scalar[W], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var k = Int(block_idx.x)
    var i = k * PDE_RB + t
    var v = unum[W, 0.0]()
    if i < Int(n):
        v = pde_reduce_term(Int(term), a, b, i, Int(n0), Int(n1), Int(n2), Int(first), Int(bc), unum[W, 0.0]())
    vals[unsafe_offset=t] = v
    barrier()
    # the shared-memory tree of hazard row 2: strides PDE_RB / 2 .. 1, word t with word t + stride, the host's
    # `_host_level` pairs; every thread of the block reaches every barrier (no early return before them)
    var w = PDE_RB // 2
    while w >= 1:
        if t < w:
            vals[unsafe_offset=t] = pde_tree_combine(Int(kind), vals[unsafe_offset=t], vals[unsafe_offset=t + w])
        barrier()
        w = w // 2
    if t == 0:
        part[unsafe_offset=Int(off) + k] = vals[unsafe_offset=0]


def _blocks(n: Int) -> Int:
    return (n + PDE_RB - 1) // PDE_RB


def _reduce_levels[W: DType, //](ctx: DeviceContext, first_part: PdeWords[W], other: PdeWords[W], count0: Int, kind: Int, s: PdeWords[W],
                   off: Int) raises:
    """Levels 1.. of the tree: `count0` block words in `first_part` folded until one word lands in s[off]."""
    var src = first_part
    var dst = other
    var count = count0
    while True:  # driver-loop: over the tree's levels (a function of n only)
        var nb = _blocks(count)
        if nb == 1:
            ctx.enqueue_function[pde_reduce1_kernel[W]](
                src, s, Int32(count), Int32(off), Int32(kind), Int32(PDE_TERM_VALUE), Int32(1), Int32(1),
                Int32(count), Int32(2), Int32(0), unum[W, 0.0](),
                grid_dim=(1, 1, 1), block_dim=(PDE_RB, 1, 1),
            )
            return
        ctx.enqueue_function[pde_reduce1_kernel[W]](
            src, dst, Int32(count), Int32(0), Int32(kind), Int32(PDE_TERM_VALUE), Int32(1), Int32(1), Int32(count),
            Int32(2), Int32(0), unum[W, 0.0](),
            grid_dim=(nb, 1, 1), block_dim=(PDE_RB, 1, 1),
        )
        var t = src
        src = dst
        dst = t
        count = nb


def _reduce1[W: DType, //](ctx: DeviceContext, a: PdeWords[W], n: Int, term: Int, kind: Int, s: PdeWords[W], off: Int, p1: PdeWords[W],
             p2: PdeWords[W], r: PdeRequest, grav: Scalar[W]) raises:
    """The tree of `term` over a into s[off] (p1, p2: the level buffers, _blocks(n) words each)."""
    var nb = _blocks(n)
    # if/else, each launch with its own pointer: a conditional expression between two device pointers reads zeros
    # on Metal (trap sub-lane E, 2026-12-01)
    if nb == 1:
        ctx.enqueue_function[pde_reduce1_kernel[W]](
            a, s, Int32(n), Int32(off), Int32(kind), Int32(term), Int32(r.n0), Int32(r.n1),
            Int32(r.n2), Int32(r.first()), Int32(r.bc), grav,
            grid_dim=(nb, 1, 1), block_dim=(PDE_RB, 1, 1),
        )
    else:
        ctx.enqueue_function[pde_reduce1_kernel[W]](
            a, p1, Int32(n), Int32(0), Int32(kind), Int32(term), Int32(r.n0), Int32(r.n1),
            Int32(r.n2), Int32(r.first()), Int32(r.bc), grav,
            grid_dim=(nb, 1, 1), block_dim=(PDE_RB, 1, 1),
        )
    if nb > 1:
        _reduce_levels(ctx, p1, p2, nb, kind, s, off)


def _reduce2[W: DType, //](ctx: DeviceContext, a: PdeWords[W], b: PdeWords[W], n: Int, s: PdeWords[W], off: Int, p1: PdeWords[W], p2: PdeWords[W],
             r: PdeRequest) raises:
    """The weighted inner product <a, b> into s[off]."""
    var nb = _blocks(n)
    if nb == 1:  # if/else, not a conditional pointer expression (reads zeros on Metal)
        ctx.enqueue_function[pde_reduce2_kernel[W]](
            a, b, s, Int32(n), Int32(off), Int32(PDE_RED_SUM), Int32(PDE_TERM_DOT), Int32(r.n0),
            Int32(r.n1), Int32(r.n2), Int32(r.first()), Int32(r.bc),
            grid_dim=(nb, 1, 1), block_dim=(PDE_RB, 1, 1),
        )
    else:
        ctx.enqueue_function[pde_reduce2_kernel[W]](
            a, b, p1, Int32(n), Int32(0), Int32(PDE_RED_SUM), Int32(PDE_TERM_DOT), Int32(r.n0),
            Int32(r.n1), Int32(r.n2), Int32(r.first()), Int32(r.bc),
            grid_dim=(nb, 1, 1), block_dim=(PDE_RB, 1, 1),
        )
    if nb > 1:
        _reduce_levels(ctx, p1, p2, nb, PDE_RED_SUM, s, off)


# ---------------------------------------------------------------- the runs


@always_inline
def _p[W: DType, //](mut buf: DeviceBuffer[W]) -> PdeWords[W]:
    """The kernel pointer of a buffer the caller holds in a `var` (AGENTS.md part 6: never from a temporary or an
    immutable borrow)."""
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _member[W: DType]() -> Int:
    """The MEMBER dtype of an answer's words W."""
    return MEMBER_F64 if W == DType.uint64 else MEMBER_F32


def _upload[W: DType](ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[W]:
    return transfer_upload_ptr[W](ctx, MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=addr), n, n)


def _download[W: DType, //](ctx: DeviceContext, buf: DeviceBuffer[W], n: Int, addr: Int) raises:
    """The first n words of `buf` at `addr`. Waits."""
    comptime if W == DType.uint64:
        activity_downloaded(8 * n)
        var head = buf.create_sub_buffer[W](0, n)
        ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=addr), src_buf=head)
        ctx.synchronize()
        _ = head^  # a view, read by the copy the wait ended
    else:
        transfer_download_f32_into[_PDE_POOL](ctx, rebind[DeviceBuffer[DType.float32]](buf), n, f32_ptr(addr))  # waits inside


def _input[W: DType = DType.float32](ctx: DeviceContext, r: PdeRequest, k: Int, addr: Int, n: Int) raises -> DeviceBuffer[W]:
    """Input k, which the run only reads: the lent words where they lie, or the one upload."""
    if (r.there & (1 << k)) != 0:
        return device_view[W](ctx, addr, n)
    return _upload[W](ctx, addr, n)


def _field[W: DType](ctx: DeviceContext, r: PdeRequest, n: Int) raises -> DeviceBuffer[W]:
    """The first input in words the steps write over: a lent field, its owner's, is copied on the device."""
    if (r.there & 1) == 0:
        return _upload[W](ctx, r.in0, n)
    var own = ctx.enqueue_create_buffer[W](n)
    var lent = device_view[W](ctx, r.in0, n)
    ctx.enqueue_copy(dst_buf=own, src_buf=lent)
    return own^


def _answer[W: DType, //](ctx: DeviceContext, r: PdeRequest, mut buf: DeviceBuffer[W], n: Int, addr: Int) raises:
    """The end of an output field: `buf`'s words at `addr`, the RESULT's host words or its device words. Waits."""
    if (r.there & PDE_STAYS) != 0:
        var there = device_view[W](ctx, addr, n)
        ctx.enqueue_copy(dst_buf=there, src_buf=buf)
        device_answer_end(ctx, addr, n, _member[W]())
        _ = there^  # a view: the RESULT owns the words
    else:
        _download(ctx, buf, n, addr)


def _real_answer[W: DType, //](ctx: DeviceContext, r: PdeRequest, z: PdeWords[W], mut source: DeviceBuffer[W], n: Int) raises:
    """The end of a spectral run: the real part of `z`, straight into the RESULT's device words, or into the uploaded
    field's buffer (its words are no longer read) and down once. Waits."""
    var grid = _grid(n)
    if (r.there & PDE_STAYS) != 0:
        var there = device_view[W](ctx, r.out0, n)
        ctx.enqueue_function[pde_c2r_kernel[W]](z, _p(there), Int32(n), grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
        device_answer_end(ctx, r.out0, n, _member[W]())
        _ = there^
    else:
        ctx.enqueue_function[pde_c2r_kernel[W]](z, _p(source), Int32(n), grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
        _download(ctx, source, n, r.out0)


def _coefficient[W: DType = DType.float32](ctx: DeviceContext, r: PdeRequest) raises -> DeviceBuffer[W]:
    """The coefficient field's planes, which a run only reads."""
    return _input[W](ctx, r, PDE_COEFFICIENT_BIT, r.coefficient, r.planes * r.size())


def _marked[W: DType = DType.float32](ctx: DeviceContext) raises -> DeviceBuffer[W]:
    """One word at 0: a run's first launch over a coefficient field makes it 1 where the field holds a value refused."""
    var mark = ctx.enqueue_create_buffer[W](1)
    ctx.enqueue_function[pde_fill_kernel[W]](_p(mark), Int32(1), unum[W, 0.0](), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    return mark^


def _refused[W: DType, //](ctx: DeviceContext, r: PdeRequest, mark: DeviceBuffer[W]) raises:
    """The refusal `mark` asks for. Waits, once, at the end of a run with a coefficient field."""
    var home = List[Scalar[W]](length=1, fill=unum[W, 0.0]())
    _download(ctx, mark, 1, Int(home.unsafe_ptr()))
    pde_refuse_coefficient(home[0], r.op)
    _ = len(home)


@always_inline
def _implicit_step[W: DType, //, varied: Bool, looks: Bool](
    ctx: DeviceContext, r: PdeRequest, w: PdeStepOf[W], k: PdeWords[W], mark: PdeWords[W], rhs: PdeWords[W], mut x: PdeWords[W],
    mut y: PdeWords[W], p: PdeWords[W], q: PdeWords[W], s: PdeWords[W], l1: PdeWords[W], l2: PdeWords[W], g: Scalar[W],
) raises:
    """One backward-Euler step, A x = rhs with g on held edges, by the scheme's fixed iterations; on return `x` names the
    solution (Jacobi exchanges x and y). `varied`: A has the coefficient field k, and `looks` its first reader looks at the
    field's values (`mark`; read for that alone). The solver's step, and the backward's (pde/device/pde_adjoint.mojo), whose
    transposed solve is the same one with g = 0. `w`: r's numbers (`PdeRequest.step`)."""
    var n = w.n
    var total = Int32(n)
    var n0 = Int32(w.n0)
    var n1 = Int32(w.n1)
    var n2 = Int32(w.n2)
    var first = Int32(w.first)
    var bc = Int32(w.bc)
    var c0 = w.coef[PC_R0]
    var c1 = w.coef[PC_R0 + 1]
    var c2 = w.coef[PC_R0 + 2]
    var h0 = w.coef[PC_HR0]
    var h1 = w.coef[PC_HR0 + 1]
    var h2 = w.coef[PC_HR0 + 2]
    var diag = w.coef[PC_DIAG]
    var inv_diag = w.coef[PC_INV_DIAG]
    var grid = _grid(n)
    if w.scheme == PDE_HEAT_JACOBI:
        ctx.enqueue_function[pde_copy_kernel[W]](rhs, x, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
        var start = 0
        comptime if looks:  # (the first sweep, with the look; there is one: the iterations are >= 1)
            ctx.enqueue_function[pde_varied_jacobi_first_kernel[W]](
                rhs, x, k, y, mark, total, n0, n1, n2, first, bc, g, h0, h1, h2,
                grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
            var t0 = x
            x = y
            y = t0
            start = 1
        for _ in range(start, w.iters):  # driver-loop: over the fixed Jacobi sweeps
            comptime if varied:
                ctx.enqueue_function[pde_varied_jacobi_kernel[W]](
                    rhs, x, k, y, total, n0, n1, n2, first, bc, g, h0, h1, h2,
                    grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
            else:
                ctx.enqueue_function[pde_jacobi_kernel[W]](
                    rhs, x, y, total, n0, n1, n2, first, bc, g, inv_diag, c0, c1, c2,
                    grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
            var tj = x
            x = y
            y = tj
        return
    ctx.enqueue_function[pde_cg_start_kernel[W]](
        rhs, x, total, n0, n1, n2, first, bc, g, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
    )
    comptime if looks:
        ctx.enqueue_function[pde_varied_residual_first_kernel[W]](
            rhs, x, k, y, p, mark, total, n0, n1, n2, first, bc, h0, h1, h2,
            grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    elif varied:
        ctx.enqueue_function[pde_varied_residual_kernel[W]](
            rhs, x, k, y, p, total, n0, n1, n2, first, bc, h0, h1, h2,
            grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[pde_cg_residual_kernel[W]](
            rhs, x, y, p, total, n0, n1, n2, first, bc, diag, c0, c1, c2,
            grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    _reduce1(ctx, y, n, PDE_TERM_SQ, PDE_RED_SUM, s, 0, l1, l2, r, unum[W, 0.0]())
    for _ in range(w.iters):  # driver-loop: over the fixed conjugate-gradient iterations
        comptime if varied:
            ctx.enqueue_function[pde_varied_product_kernel[W]](
                p, k, q, total, n0, n1, n2, first, bc, h0, h1, h2,
                grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[pde_cg_product_kernel[W]](
                p, q, total, n0, n1, n2, first, bc, diag, c0, c1, c2,
                grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        _reduce2(ctx, p, q, n, s, 1, l1, l2, r)
        ctx.enqueue_function[pde_cg_scalar_kernel[W]](s, Int32(0), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        ctx.enqueue_function[pde_cg_update_kernel[W]](
            x, y, p, q, s, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
        _reduce1(ctx, y, n, PDE_TERM_SQ, PDE_RED_SUM, s, 3, l1, l2, r, unum[W, 0.0]())
        ctx.enqueue_function[pde_cg_scalar_kernel[W]](s, Int32(1), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        ctx.enqueue_function[pde_cg_direction_kernel[W]](
            y, p, s, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )


def _device_heat[varied: Bool, W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    """`varied`: the diffusivity is times a coefficient field (decided once, `pde_run_device`)."""
    var now = r.step[W]()
    var n = r.size()
    var total = Int32(n)
    var n0 = Int32(r.n0)
    var n1 = Int32(r.n1)
    var n2 = Int32(r.n2)
    var first = Int32(r.first())
    var bc = Int32(r.bc)
    var g = now.coef[PC_G]
    var c0 = now.coef[PC_R0]
    var c1 = now.coef[PC_R0 + 1]
    var c2 = now.coef[PC_R0 + 2]
    var grid = _grid(n)
    var ba = _field[W](ctx, r, n)
    var bb = ctx.enqueue_create_buffer[W](n)
    var a = _p(ba)
    var b = _p(bb)
    var held = List[DeviceBuffer[W]]()  # the coefficient field and the word its look leaves, where there is one
    var k = a
    var mark = a
    comptime if varied:
        held.append(_coefficient[W](ctx, r))
        held.append(_marked[W](ctx))
        k = _p(held[0])
        mark = _p(held[1])
    if r.scheme == PDE_HEAT_EXPLICIT:
        var in_a = True
        comptime if varied:
            var h0 = now.coef[PC_HR0]
            var h1 = now.coef[PC_HR0 + 1]
            var h2 = now.coef[PC_HR0 + 2]
            if r.steps > 0:  # (the first step, with the look at the field)
                ctx.enqueue_function[pde_heat_varied_first_kernel[W]](
                    a, k, b, mark, total, n0, n1, n2, first, bc, g, h0, h1, h2,
                    grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
                in_a = False
            for _ in range(1, r.steps):  # driver-loop: over the time steps after the first
                if in_a:  # if/else, as below
                    ctx.enqueue_function[pde_heat_varied_kernel[W]](
                        a, k, b, total, n0, n1, n2, first, bc, g, h0, h1, h2,
                        grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                    )
                else:
                    ctx.enqueue_function[pde_heat_varied_kernel[W]](
                        b, k, a, total, n0, n1, n2, first, bc, g, h0, h1, h2,
                        grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                    )
                in_a = not in_a
            _refused(ctx, r, held[1])
        else:
            for _ in range(r.steps):  # driver-loop: over the time steps
                if in_a:  # if/else, not a conditional pointer expression (reads zeros on Metal)
                    ctx.enqueue_function[pde_heat_kernel[W]](
                        a, b, total, n0, n1, n2, first, bc, g, c0, c1, c2,
                        grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                    )
                else:
                    ctx.enqueue_function[pde_heat_kernel[W]](
                        b, a, total, n0, n1, n2, first, bc, g, c0, c1, c2,
                        grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                    )
                in_a = not in_a
        if in_a:
            _answer(ctx, r, ba, n, r.out0)
        else:
            _answer(ctx, r, bb, n, r.out0)
        _ = ba^
        _ = bb^
        _ = held^
        return
    var bx = ctx.enqueue_create_buffer[W](n)
    var by = ctx.enqueue_create_buffer[W](n)
    var bp = ctx.enqueue_create_buffer[W](n)
    var bq = ctx.enqueue_create_buffer[W](n)
    var bs = ctx.enqueue_create_buffer[W](PDE_SCALARS)
    var bl1 = ctx.enqueue_create_buffer[W](_blocks(n))
    var bl2 = ctx.enqueue_create_buffer[W](_blocks(n))
    # the right-hand side is the uploaded field (a); b is spare; every role below is a pointer swapped by name
    var rhs = a
    var x = _p(bx)
    var y = _p(by)
    var p = _p(bp)
    var q = _p(bq)
    var s = _p(bs)
    var l1 = _p(bl1)
    var l2 = _p(bl2)
    var w = now
    var start = 0
    comptime if varied:
        if r.steps > 0:  # (the first step, with the look at the field)
            _implicit_step[True, True](ctx, r, w, k, mark, rhs, x, y, p, q, s, l1, l2, g)
            var t0 = rhs
            rhs = x
            x = t0
            start = 1
    for _ in range(start, r.steps):  # driver-loop: over the time steps
        _implicit_step[varied, False](ctx, r, w, k, mark, rhs, x, y, p, q, s, l1, l2, g)
        # this step's solution is the next step's right-hand side
        var tr = rhs
        rhs = x
        x = tr
    comptime if varied:
        _refused(ctx, r, held[1])
    # rhs names one of the buffers a, x or y (b is never a role of the implicit loop): copied into b, which is
    # the answer
    ctx.enqueue_function[pde_copy_kernel[W]](rhs, b, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
    _answer(ctx, r, bb, n, r.out0)
    _ = ba^
    _ = bb^
    _ = bx^
    _ = by^
    _ = bp^
    _ = bq^
    _ = bs^
    _ = bl1^
    _ = bl2^
    _ = held^


def _device_upwind_varied[W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    """The upwind steps of a velocity times a coefficient field (pde/pde_fn_entry.mojo refuses one with the other scheme)."""
    var now = r.step[W]()
    var n = r.size()
    var grid = _grid(n)
    var ba = _field[W](ctx, r, n)
    var bb = ctx.enqueue_create_buffer[W](n)
    var bk = _coefficient[W](ctx, r)
    var bm = _marked[W](ctx)
    var k = _p(bk)
    var src = _p(ba)
    var dst = _p(bb)
    var total = Int32(n)
    var n0 = Int32(r.n0)
    var n1 = Int32(r.n1)
    var n2 = Int32(r.n2)
    var first = Int32(r.first())
    var bc = Int32(r.bc)
    var g = now.coef[PC_G]
    var plane = Int32(r.plane())
    var u0 = now.coef[PC_NU0]
    var u1 = now.coef[PC_NU0 + 1]
    var u2 = now.coef[PC_NU0 + 2]
    var in_a = True
    if r.steps > 0:  # (the first step, with the look at the field)
        ctx.enqueue_function[pde_upwind_varied_first_kernel[W]](
            src, k, dst, _p(bm), total, n0, n1, n2, first, bc, g, Int32(r.planes), plane, u0, u1, u2,
            grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
        var t0 = src
        src = dst
        dst = t0
        in_a = False
    for _ in range(1, r.steps):  # driver-loop: over the time steps after the first
        ctx.enqueue_function[pde_upwind_varied_kernel[W]](
            src, k, dst, total, n0, n1, n2, first, bc, g, plane, u0, u1, u2,
            grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
        var t = src
        src = dst
        dst = t
        in_a = not in_a
    _refused(ctx, r, bm)
    if in_a:
        _answer(ctx, r, ba, n, r.out0)
    else:
        _answer(ctx, r, bb, n, r.out0)
    _ = ba^
    _ = bb^
    _ = bk^
    _ = bm^


def _device_advection[W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    var now = r.step[W]()
    var n = r.size()
    var total = Int32(n)
    var n0 = Int32(r.n0)
    var n1 = Int32(r.n1)
    var n2 = Int32(r.n2)
    var first = Int32(r.first())
    var bc = Int32(r.bc)
    var g = now.coef[PC_G]
    var grid = _grid(n)
    var ba = _field[W](ctx, r, n)
    var bb = ctx.enqueue_create_buffer[W](n)
    var a = _p(ba)
    var b = _p(bb)
    var in_a = True
    for _ in range(r.steps):  # driver-loop: over the time steps
        # if/else per buffer order, not a conditional pointer expression (reads zeros on Metal)
        if r.scheme == PDE_ADV_UPWIND:
            if in_a:
                ctx.enqueue_function[pde_upwind_kernel[W]](
                    a, b, total, n0, n1, n2, first, bc, g, now.coef[PC_NU0], now.coef[PC_NU0 + 1], now.coef[PC_NU0 + 2],
                    grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
            else:
                ctx.enqueue_function[pde_upwind_kernel[W]](
                    b, a, total, n0, n1, n2, first, bc, g, now.coef[PC_NU0], now.coef[PC_NU0 + 1], now.coef[PC_NU0 + 2],
                    grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
        else:
            if in_a:
                ctx.enqueue_function[pde_lax_wendroff_kernel[W]](
                    a, b, total, n0, n1, n2, first, bc, g, now.coef[PC_H0], now.coef[PC_H0 + 1], now.coef[PC_H0 + 2],
                    now.coef[PC_Q0], now.coef[PC_Q0 + 1], now.coef[PC_Q0 + 2], now.coef[PC_K01], now.coef[PC_K02],
                    now.coef[PC_K12], grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
            else:
                ctx.enqueue_function[pde_lax_wendroff_kernel[W]](
                    b, a, total, n0, n1, n2, first, bc, g, now.coef[PC_H0], now.coef[PC_H0 + 1], now.coef[PC_H0 + 2],
                    now.coef[PC_Q0], now.coef[PC_Q0 + 1], now.coef[PC_Q0 + 2], now.coef[PC_K01], now.coef[PC_K02],
                    now.coef[PC_K12], grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
                )
        in_a = not in_a
    if in_a:
        _answer(ctx, r, ba, n, r.out0)
    else:
        _answer(ctx, r, bb, n, r.out0)
    _ = ba^
    _ = bb^


def _velocity[W: DType = DType.float32](ctx: DeviceContext, r: PdeRequest, n: Int) raises -> DeviceBuffer[W]:
    """The wave's initial velocity, or n words the caller fills with zeros (no velocity given)."""
    if r.in1 == 0:
        return ctx.enqueue_create_buffer[W](n)
    return _input[W](ctx, r, 1, r.in1, n)


def _device_wave[varied: Bool, W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    """`varied`: the speed is times a coefficient field (decided once, `pde_run_device`)."""
    var now = r.step[W]()
    var n = r.size()
    var total = Int32(n)
    var n0 = Int32(r.n0)
    var n1 = Int32(r.n1)
    var n2 = Int32(r.n2)
    var first = Int32(r.first())
    var bc = Int32(r.bc)
    var g = now.coef[PC_G]
    var grid = _grid(n)
    var ba = _field[W](ctx, r, n)
    if r.steps == 0:
        _answer(ctx, r, ba, n, r.out0)
        _ = ba^
        return
    var bb = ctx.enqueue_create_buffer[W](n)
    var bc3 = ctx.enqueue_create_buffer[W](n)
    # the initial velocity, or a field of zeros (the start step of a field at rest reads v = 0 at every point)
    var bv = _velocity[W](ctx, r, n)
    if r.in1 == 0:
        ctx.enqueue_function[pde_fill_kernel[W]](_p(bv), total, unum[W, 0.0](), grid_dim=(grid, 1, 1),
                                              block_dim=(PDE_TPB, 1, 1))
    var prev = _p(ba)
    var cur = _p(bb)
    var nxt = _p(bc3)
    var held = List[DeviceBuffer[W]]()  # the coefficient field and the word its look leaves, where there is one
    var k = prev
    comptime if varied:
        held.append(_coefficient[W](ctx, r))
        held.append(_marked[W](ctx))
        k = _p(held[0])
        ctx.enqueue_function[pde_wave_varied_first_kernel[W]](
            prev, _p(bv), k, cur, _p(held[1]), total, n0, n1, n2, first, bc, g, now.coef[PC_DT], now.coef[PC_HS0],
            now.coef[PC_HS0 + 1], now.coef[PC_HS0 + 2], grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[pde_wave_start_kernel[W]](
            prev, _p(bv), cur, total, n0, n1, n2, first, bc, g, now.coef[PC_DT], now.coef[PC_HS0], now.coef[PC_HS0 + 1],
            now.coef[PC_HS0 + 2], grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    var where_cur = 1  # which of (ba, bb, bc3) holds `cur`
    for _ in range(1, r.steps):  # driver-loop: over the time steps after the first
        comptime if varied:
            ctx.enqueue_function[pde_leapfrog_varied_kernel[W]](
                prev, cur, k, nxt, total, n0, n1, n2, first, bc, g, now.coef[PC_S0], now.coef[PC_S0 + 1],
                now.coef[PC_S0 + 2], grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[pde_leapfrog_kernel[W]](
                prev, cur, nxt, total, n0, n1, n2, first, bc, g, now.coef[PC_S0], now.coef[PC_S0 + 1], now.coef[PC_S0 + 2],
                grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
            )
        var t = prev
        prev = cur
        cur = nxt
        nxt = t
        where_cur = (where_cur + 1) % 3
    comptime if varied:
        _refused(ctx, r, held[1])
    if where_cur == 0:
        _answer(ctx, r, ba, n, r.out0)
    elif where_cur == 1:
        _answer(ctx, r, bb, n, r.out0)
    else:
        _answer(ctx, r, bc3, n, r.out0)
    _ = ba^
    _ = bb^
    _ = bc3^
    _ = bv^
    _ = held^


def _device_shallow_water[W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    var now = r.step[W]()
    var ny = r.n1
    var nx = r.n2
    var cells = ny * nx
    var grid = _grid(cells)
    var bh = _input[W](ctx, r, 0, r.in0, cells)
    var bhu = _input[W](ctx, r, 1, r.in1, cells)
    var bhv = _input[W](ctx, r, 2, r.in2, cells)
    var bu = ctx.enqueue_create_buffer[W](3 * cells)
    var bw = ctx.enqueue_create_buffer[W](3 * cells)
    # the scalar block starts as [0, dt (fixed), 0, 0, t = 0, ...]: written from the host words in the upload
    var init = List[Scalar[W]](length=PDE_SCALARS, fill=unum[W, 0.0]())
    init[1] = now.coef[PC_SW_DT]
    var bs = _upload[W](ctx, Int(init.unsafe_ptr()), PDE_SCALARS)
    _ = len(init)  # read in place by the upload above (it waits inside)
    var bl1 = ctx.enqueue_create_buffer[W](_blocks(cells))
    var bl2 = ctx.enqueue_create_buffer[W](_blocks(cells))
    ctx.enqueue_function[pde_sw_pack_kernel[W]](
        _p(bh), _p(bhu), _p(bhv), _p(bu), Int32(cells), grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
    )
    var adaptive = r.scheme == PDE_SW_ADAPTIVE
    var grav = now.coef[PC_GRAV]
    var u = _p(bu)
    var w = _p(bw)
    var s = _p(bs)
    var in_u = True
    for _ in range(r.steps):  # driver-loop: over the time steps
        if adaptive:
            _reduce1(ctx, u, cells, PDE_TERM_SPEED, PDE_RED_MAX, s, 0, _p(bl1), _p(bl2), r, grav)
        ctx.enqueue_function[pde_sw_scalar_kernel[W]](
            s, Int32(1 if adaptive else 0), now.coef[PC_CFL], now.coef[PC_DMIN], now.coef[PC_DX], now.coef[PC_DY],
            grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        ctx.enqueue_function[pde_sw_kernel[W]](
            u, w, s, Int32(ny), Int32(nx), Int32(r.bc), grav, now.coef[PC_HALF_G],
            grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
        var t = u
        u = w
        w = t
        in_u = not in_u
    var final_buf = bw.copy()  # if, not a conditional expression between two buffers
    if in_u:
        final_buf = bu.copy()
    var p0 = final_buf.create_sub_buffer[W](0, cells)
    var p1 = final_buf.create_sub_buffer[W](cells, cells)
    var p2 = final_buf.create_sub_buffer[W](2 * cells, cells)
    var ts = bs.create_sub_buffer[W](4, 1)
    _answer(ctx, r, p0, cells, r.out0)
    _answer(ctx, r, p1, cells, r.out1)
    _answer(ctx, r, p2, cells, r.out2)
    _download(ctx, ts, 1, r.out_t)
    _ = p0^
    _ = p1^
    _ = p2^
    _ = ts^
    _ = final_buf^
    _ = bh^
    _ = bhu^
    _ = bhv^
    _ = bu^
    _ = bw^
    _ = bs^
    _ = bl1^
    _ = bl2^


def _device_passes[W: DType, //](ctx: DeviceContext, mut a: PdeWords[W], mut b: PdeWords[W], dims: List[Int], inverse: Bool,
                   mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """The complex transform of every axis, in axis order (pde/host/pde_host.mojo `_host_passes`, the same passes);
    on return `a` names the result."""
    for ax in range(len(dims)):  # driver-loop: over the grid's axes
        var nlen = dims[ax]
        var scaled = inverse and nlen > 1
        fft_device_pass(ctx, a, False, dims, FftPassOf[W](ax, nlen, nlen, inverse, False, fft_one_over[W](nlen if scaled else 1), scaled),
                        False, False, False, b, hold)
        var t = a
        a = b
        b = t


def _device_spectral[W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    var now = r.step[W]()
    var n = r.size()
    var total = Int32(n)
    var grid = _grid(n)
    var dims = r.dims()
    var hold = List[DeviceBuffer[DType.float32]]()  # (the passes' buffers are counted in 32-bit words)
    var bsrc = _input[W](ctx, r, 0, r.in0, n)
    var bz = ctx.enqueue_create_buffer[W](2 * n)
    var bw = ctx.enqueue_create_buffer[W](2 * n)
    var z = _p(bz)
    var w = _p(bw)
    ctx.enqueue_function[pde_r2c_kernel[W]](_p(bsrc), z, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
    _device_passes(ctx, z, w, dims, False, hold)
    if r.op == PDE_OP_POISSON_SPECTRAL:
        ctx.enqueue_function[pde_poisson_kernel[W]](
            z, total, Int32(r.n0), Int32(r.n1), Int32(r.n2), Int32(r.first()), now.coef[PC_KF0], now.coef[PC_KF0 + 1],
            now.coef[PC_KF0 + 2], grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[pde_heat_spectral_kernel[W]](
            z, total, Int32(r.n0), Int32(r.n1), Int32(r.n2), Int32(r.first()), now.coef[PC_KF0], now.coef[PC_KF0 + 1],
            now.coef[PC_KF0 + 2], now.coef[PC_DT_TOTAL], grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
    _device_passes(ctx, z, w, dims, True, hold)
    _real_answer(ctx, r, z, bsrc, n)
    _ = hold^
    _ = bsrc^
    _ = bz^
    _ = bw^


def _device_burgers[W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    var now = r.step[W]()
    var n = r.size()
    var total = Int32(n)
    var grid = _grid(n)
    var dims = r.dims()
    var kf = now.coef[PC_KF0 + 2]
    var half_dt = now.coef[PC_HALF_DT]
    var nu_dt = now.coef[PC_NU_DT]
    var hold = List[DeviceBuffer[DType.float32]]()
    var bsrc = _input[W](ctx, r, 0, r.in0, n)
    var bz = ctx.enqueue_create_buffer[W](2 * n)
    var by = ctx.enqueue_create_buffer[W](2 * n)
    var bw = ctx.enqueue_create_buffer[W](2 * n)
    var bq = ctx.enqueue_create_buffer[W](2 * n)
    var z = _p(bz)
    var y = _p(by)
    var w = _p(bw)
    var q = _p(bq)
    ctx.enqueue_function[pde_r2c_kernel[W]](_p(bsrc), y, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
    var inv_pass = FftPassOf[W](0, n, n, True, False, fft_one_over[W](n), n > 1)
    var fwd_pass = FftPassOf[W](0, n, n, False, False, fft_one_over[W](1), False)
    fft_device_pass(ctx, y, False, dims, fwd_pass, False, False, False, z, hold)
    ctx.enqueue_function[pde_dealias_kernel[W]](z, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
    for step in range(r.steps):  # driver-loop: over the time steps
        fft_device_pass(ctx, z, False, dims, inv_pass, False, False, False, y, hold)
        ctx.enqueue_function[pde_square_kernel[W]](y, w, total, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1))
        fft_device_pass(ctx, w, False, dims, fwd_pass, False, False, False, q, hold)
        ctx.enqueue_function[pde_burgers_kernel[W]](
            z, q, total, kf, half_dt, nu_dt, grid_dim=(grid, 1, 1), block_dim=(PDE_TPB, 1, 1),
        )
        if (step + 1) % PDE_HOLD_STEPS == 0:
            # the passes' work buffers of the last PDE_HOLD_STEPS steps: drained, then released
            ctx.synchronize()
            hold = List[DeviceBuffer[DType.float32]]()
    fft_device_pass(ctx, z, False, dims, inv_pass, False, False, False, y, hold)
    _real_answer(ctx, r, y, bsrc, n)
    _ = hold^
    _ = bsrc^
    _ = bz^
    _ = by^
    _ = bw^
    _ = bq^


def _device_solve[W: DType](ctx: DeviceContext, r: PdeRequest) raises:
    """The solvers in the call's word."""
    var varied = r.coefficient != 0  # (the one compare a constant coefficient pays)
    if r.op == PDE_OP_HEAT:
        if varied:
            _device_heat[True, W](ctx, r)
        else:
            _device_heat[False, W](ctx, r)
    elif r.op == PDE_OP_ADVECTION:
        if varied:
            _device_upwind_varied[W](ctx, r)
        else:
            _device_advection[W](ctx, r)
    elif r.op == PDE_OP_WAVE:
        if varied:
            _device_wave[True, W](ctx, r)
        else:
            _device_wave[False, W](ctx, r)
    elif r.op == PDE_OP_SHALLOW_WATER:
        _device_shallow_water[W](ctx, r)
    elif r.op == PDE_OP_BURGERS_SPECTRAL:
        _device_burgers[W](ctx, r)
    else:
        _device_spectral[W](ctx, r)


def pde_run_device(r: PdeRequest) raises:
    """RUN on the device: the request's operation, one upload, the steps, one download (none where the fields are lent)."""
    var ctx = process_ctx[FFT_CTX_SLOT]()
    if r.op >= PDE_OP_HEAT and r.op <= PDE_OP_BURGERS_SPECTRAL:
        if r.wide:
            _device_solve[DType.uint64](ctx, r)
        else:
            _device_solve[DType.float32](ctx, r)
    else:
        raise Error("RuntimeError: pde: unknown operation " + String(r.op))
