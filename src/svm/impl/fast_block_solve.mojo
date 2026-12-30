# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FAST-only SMO block solve with several working-set elements per thread (Apple).

The grid solve (`smoblocksolve.mojo` `smo_grid_solve_kernel`) gives every
working-set element its own thread, so a 1024-element set is 32 simdgroups and
every inner iteration's barriers and folds span all of them. Here one block of
`THREADS` threads holds `EPT` elements each in registers (element
`p = e * THREADS + tid`, so the kernel-row loads stay coalesced); a selection
folds first inside the thread over its elements, then through
`fast_smo_reduce.mojo` over `THREADS / 32` warps.

Every selection is the same total order as the grid solve's (value, then the
smaller training index; the position decides between padding only) and every
per-element update the same expression in the same precision, so the solve
picks the same pairs. C_SVC and EPSILON_SVR only: a nu problem's pair is two
rows of one sign (the grid solve's `NU`).

THE WIDTHS. One thread an element up to 512 of them, in the smallest block that
holds the set, then 512 threads by 2 or 4: a wider block has more simdgroups
under every barrier and one more step in the fold across them, while an element
more a thread is one more compare in a register. The rule is the block's cost,
at any set size.

THE MEASUREMENTS (Apple M4, svc, same solution in both arms): the fused butterfly
folds at every width took the block solve from 5.1 to 1.4 s (2088ea16d3, taxi
20k), two elements a thread from 1.8 to 1.07 s where four took 1.14 .. 1.40
(cab3224b15, taxi 20k), and the 2048-element set as 512 threads by 4 the fit from
6.4 s (1024 by 2) to 5.2 .. 6.0 s (30c3e7579a, taxi 50k). It went in d27b22d74b and
2d6be18c17 with the one-block kernels the grid solve replaced, without a
measurement of its own on Apple; lane w1141 brought it back beside the grid.
"""

from max.gpu import thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.math import inf
from std.memory import stack_allocation

from checks.numerics import ftz, identical_mul_add
from svm.impl.fast_smo_reduce import fast_argmax, fast_argmin_argmax, fast_beats
from svm.impl.smo_sets import in_lower, in_upper

comptime _ETA_EPS = Float32(1.0e-12)
comptime _PAD = Int32(2147483647)

#: The widest block (module note, THE WIDTHS).
comptime FAST_SOLVE_THREADS = 512


def smo_block_solve_ept_kernel[
    THREADS: Int, EPT: Int
](
    y_array: MutPointer[Float32, MutAnyOrigin],
    alpha: MutPointer[Float32, MutAnyOrigin],
    n_ws_in: Int32,
    delta_alpha: MutPointer[Float32, MutAnyOrigin],
    f_array: MutPointer[Float32, MutAnyOrigin],
    kernel: MutPointer[Float32, MutAnyOrigin],
    ws_idx: MutPointer[Int32, MutAnyOrigin],
    C_vec: MutPointer[Float32, MutAnyOrigin],
    eps: Float32,
    return_buff: MutPointer[Float32, MutAnyOrigin],
    max_iter_in: Int32,
):
    """Launch ONE block of `THREADS` threads; `n_ws <= THREADS * EPT`."""
    comptime WSIZE = THREADS * EPT
    comptime FW = 2 * (THREADS // 32)
    var n_ws = Int(n_ws_in)
    var max_iter = Int(max_iter_in)
    var tid = Int(thread_idx.x)

    var Kd = stack_allocation[WSIZE, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sh_tmp = stack_allocation[2, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var fa_v = stack_allocation[FW, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var fa_k = stack_allocation[FW, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var fa_t = stack_allocation[FW, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var fb_v = stack_allocation[FW, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var fb_k = stack_allocation[FW, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var fb_t = stack_allocation[FW, Scalar[DType.int32], address_space = AddressSpace.SHARED]()

    var idx = Array[Int, EPT](fill=0)
    var y = Array[Float32, EPT](fill=Float32(0.0))
    var f = Array[Float32, EPT](fill=Float32(0.0))
    var a = Array[Float32, EPT](fill=Float32(0.0))
    var C = Array[Float32, EPT](fill=Float32(0.0))
    var key = Array[Int32, EPT](fill=_PAD)
    var a_save = Array[Float32, EPT](fill=Float32(0.0))

    comptime for e in range(EPT):
        var p = e * THREADS + tid
        if p < n_ws:
            idx[e] = Int(ws_idx.unsafe_load(p))
            y[e] = y_array.unsafe_load(idx[e])
            f[e] = f_array.unsafe_load(idx[e])
            a[e] = alpha.unsafe_load(idx[e])
            C[e] = C_vec.unsafe_load(idx[e])
            Kd[unsafe_offset=p] = kernel.unsafe_load(p + p * n_ws)
            key[e] = Int32(idx[e])
        a_save[e] = a[e]
    if tid == 0:
        sh_tmp[unsafe_offset=0] = Float32(0.0)
        sh_tmp[unsafe_offset=1] = Float32(0.0)
    barrier()

    var n_iter = 0
    var diff_end = Float32(0.0)
    var pos_inf = inf[DType.float32]()
    var neg_inf = -inf[DType.float32]()

    while n_iter < max_iter:
        # the thread's own argmin over X_upper and argmax over X_lower
        var mv = pos_inf
        var mk = _PAD
        var mp = _PAD
        var xv = neg_inf
        var xk = _PAD
        var xp = _PAD
        comptime for e in range(EPT):
            var p = Int32(e * THREADS + tid)
            var live = Int(p) < n_ws
            var ft = pos_inf
            if live and in_upper(a[e], y[e], C[e]):
                ft = f[e]
            var fl = neg_inf
            if live and in_lower(a[e], y[e], C[e]):
                fl = f[e]
            if fast_beats[False](ft, key[e], p, mv, mk, mp):
                mv = ft
                mk = key[e]
                mp = p
            if fast_beats[True](fl, key[e], p, xv, xk, xp):
                xv = fl
                xk = key[e]
                xp = p
        var rf = fast_argmin_argmax[THREADS](mv, mk, mp, xv, xk, xp, fa_v, fa_k, fa_t)
        var f_u = rf[0]
        var u = Int(rf[1])
        var f_max = rf[2]

        var diff = ftz(f_max - f_u)
        if n_iter == 0:
            if tid == 0:
                return_buff.unsafe_store(0, diff)
            var d10 = ftz(Float32(0.1) * diff)
            diff_end = eps if eps > d10 else d10
        if diff < diff_end:
            break

        var Kui = Array[Float32, EPT](fill=Float32(0.0))
        var lv = neg_inf
        var lk = _PAD
        var lp = _PAD
        var Kdu = Kd[unsafe_offset=u]
        comptime for e in range(EPT):
            var p = e * THREADS + tid
            var ft = neg_inf
            if p < n_ws:
                Kui[e] = kernel.unsafe_load(u * n_ws + p)
                if f_u < f[e] and in_lower(a[e], y[e], C[e]):
                    var eta_ui = ftz(ftz(Kd[unsafe_offset=p] + Kdu) - ftz(Float32(2.0) * Kui[e]))
                    if eta_ui < _ETA_EPS:
                        eta_ui = _ETA_EPS
                    var d = ftz(f_u - f[e])
                    ft = ftz(ftz(d * d) / eta_ui)
            if fast_beats[True](ft, key[e], Int32(p), lv, lk, lp):
                lv = ft
                lk = key[e]
                lp = Int32(p)
        var l = fast_argmax[THREADS](lv, lk, lp, fb_v, fb_k, fb_t)

        # Update alpha: the owners of u and l publish their bounds
        comptime for e in range(EPT):
            var p = e * THREADS + tid
            if p == u:
                sh_tmp[unsafe_offset=0] = C[e] - a[e] if y[e] > Float32(0.0) else a[e]
            if p == l:
                var tmp_l = a[e] if y[e] > Float32(0.0) else C[e] - a[e]
                # Kui == Kul for this element
                var eta_ul = ftz(ftz(Kdu + Kd[unsafe_offset=l]) - ftz(Float32(2.0) * Kui[e]))
                if eta_ul < _ETA_EPS:
                    eta_ul = _ETA_EPS
                var q_l = ftz(ftz(f[e] - f_u) / eta_ul)
                sh_tmp[unsafe_offset=1] = tmp_l if tmp_l < q_l else q_l
        barrier()
        var tmp_u = sh_tmp[unsafe_offset=0]
        var tmp_l2 = sh_tmp[unsafe_offset=1]
        var q = tmp_u if tmp_u < tmp_l2 else tmp_l2
        comptime for e in range(EPT):
            var p = e * THREADS + tid
            if p < n_ws:
                if p == u:
                    a[e] = ftz(a[e] + q * y[e])
                if p == l:
                    a[e] = ftz(a[e] - q * y[e])
                var Kli = kernel.unsafe_load(l * n_ws + p)
                f[e] = ftz(identical_mul_add(q, ftz(Kui[e] - Kli), f[e]))
        if q == Float32(0.0):
            break
        n_iter += 1

    comptime for e in range(EPT):
        var p = e * THREADS + tid
        if p < n_ws:
            alpha.unsafe_store(idx[e], a[e])
            delta_alpha.unsafe_store(p, ftz(ftz(a[e] - a_save[e]) * y[e]))
    if tid == 0:
        return_buff.unsafe_store(1, Float32(n_iter))


@always_inline
def _launch[THREADS: Int, EPT: Int](
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut alpha: DeviceBuffer[DType.float32],
    n_ws: Int,
    mut delta_alpha: DeviceBuffer[DType.float32],
    mut f: DeviceBuffer[DType.float32],
    mut kernel_tile: DeviceBuffer[DType.float32],
    mut ws_idx: DeviceBuffer[DType.int32],
    mut C_vec: DeviceBuffer[DType.float32],
    eps: Float32,
    mut return_buff: DeviceBuffer[DType.float32],
    max_iter: Int,
) raises:
    ctx.enqueue_function[smo_block_solve_ept_kernel[THREADS, EPT]](
        y.unsafe_ptr(), alpha.unsafe_ptr(), Int32(n_ws), delta_alpha.unsafe_ptr(), f.unsafe_ptr(),
        kernel_tile.unsafe_ptr(), ws_idx.unsafe_ptr(), C_vec.unsafe_ptr(), eps, return_buff.unsafe_ptr(),
        Int32(max_iter), grid_dim=1, block_dim=THREADS,
    )


def fast_block_solve(
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut alpha: DeviceBuffer[DType.float32],
    n_ws: Int,
    mut delta_alpha: DeviceBuffer[DType.float32],
    mut f: DeviceBuffer[DType.float32],
    mut kernel_tile: DeviceBuffer[DType.float32],
    mut ws_idx: DeviceBuffer[DType.int32],
    mut C_vec: DeviceBuffer[DType.float32],
    eps: Float32,
    mut return_buff: DeviceBuffer[DType.float32],
    max_iter: Int,
) raises:
    """One launch of the solve for a working set of at most 4 * FAST_SOLVE_THREADS rows (module note, THE WIDTHS)."""
    comptime T = FAST_SOLVE_THREADS
    if n_ws <= T // 8:
        _launch[T // 8, 1](ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff, max_iter)
    elif n_ws <= T // 4:
        _launch[T // 4, 1](ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff, max_iter)
    elif n_ws <= T // 2:
        _launch[T // 2, 1](ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff, max_iter)
    elif n_ws <= T:
        _launch[T, 1](ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff, max_iter)
    elif n_ws <= 2 * T:
        _launch[T, 2](ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff, max_iter)
    else:
        _launch[T, 4](ctx, y, alpha, n_ws, delta_alpha, f, kernel_tile, ws_idx, C_vec, eps, return_buff, max_iter)
