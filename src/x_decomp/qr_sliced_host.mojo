# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SLICED geqrf / orgqr, THE HOST REPLAY (lane hr-qr, 2026-10-02): the host
column's (and a CPU-only install's) run of x_decomp/qr_sliced.mojo's order,
the same chains as x_decomp/qr_sliced_device.mojo bit for bit.

The reflector products run row-streaming: a host task owns whole slices,
and walks each slice's rows once, advancing the chains of every column of
the slice side by side (a row of A is contiguous, so the columns' chains
step W lanes at a time with `identical_mul_add_simd` and `ftz_lanes`, the
scalar fma and flush lane by lane). Each (slice, column) chain is the
device thread's: the same operands, rows ascending, from 0. The norms, the
trees, the reflector and the updates are the shared cells.

The lanes are of float32 words; a row of binary64 ones (lane S10e) is walked by the scalar step that ends a float32 row.
"""
from checks.numerics import identical_mul_add_simd
from core.host_lanes import F32V, HOST_FW, ftz_lanes, host_row_tasks
from core.host_parallel import host_parallelize
from core.width_words import ueq, ufma, uflush, unum
from x_decomp.qr_cells import F32Ptr, QrWords, geqrf_scale_elem, geqrf_update_elem, orgqr_init_elem, orgqr_update_elem
from x_decomp.qr_sliced import QS_ROWS, qs_dot_finish, qs_head, qs_slice_hi, qs_slice_lo, qs_slice_ssq, qs_slices

comptime _W = HOST_FW


@always_inline
def _at[W: DType](words: List[Scalar[W]]) -> QrWords[W]:
    """The words of a list the caller names again after the pointer's last use."""
    return QrWords[W](unsafe_from_address=Int(words.unsafe_ptr()))


def _partials[W: DType](
    x: QrWords[W], xs: Int, y: QrWords[W], ys: Int, k: Int, m: Int, j0: Int, ncols: Int, ns: Int, part: QrWords[W], pstride: Int
):
    """part[c * pstride + jo] = slice c's chain of ftz(x[i, k]) ftz(y[i, j0 + jo])
    (rows ascending, from 0), every slice c < ns and column jo < ncols."""
    var tasks = host_row_tasks(ns, QS_ROWS * ncols)
    var chunk = (ns + tasks - 1) // tasks

    def _t(task: Int) {imm x, imm xs, imm y, imm ys, imm k, imm m, imm j0, imm ncols, imm ns, imm part, imm pstride, imm chunk}:
        var c_lo = task * chunk
        var c_hi = min(c_lo + chunk, ns)
        for c in range(c_lo, c_hi):
            var acc = part.unsafe_offset(c * pstride)
            for jo in range(ncols):
                acc.unsafe_store(jo, unum[W, 0.0]())
            for i in range(qs_slice_lo(k, c), qs_slice_hi(k, c, m)):
                var v = uflush(x.unsafe_load(i * xs + k))
                var row = y.unsafe_offset(i * ys + j0)
                var jo = 0
                comptime if W == DType.float32:
                    var vv = F32V(rebind[Float32](v))
                    var to = rebind[F32Ptr](acc)
                    var source = rebind[F32Ptr](row)
                    while jo + _W <= ncols:
                        var old = to.unsafe_load[width=_W](jo)
                        to.unsafe_store(jo, ftz_lanes(identical_mul_add_simd[_W](vv, ftz_lanes(source.unsafe_load[width=_W](jo)), old)))
                        jo += _W
                while jo < ncols:
                    acc.unsafe_store(jo, ufma(v, uflush(row.unsafe_load(jo)), acc.unsafe_load(jo)))
                    jo += 1

    if tasks <= 1:
        _t(0)
    else:
        host_parallelize(_t, tasks)


def _folds[W: DType](
    y: QrWords[W], ys: Int, k: Int, j0: Int, ncols: Int, ns: Int, part: QrWords[W], pstride: Int, col: QrWords[W], w: QrWords[W]
):
    """w[j0 + jo] = `qs_dot_finish`(y[k, j0 + jo], column jo's slice partials)."""
    for jo in range(ncols):
        for c in range(ns):
            col.unsafe_store(c, part.unsafe_load(c * pstride + jo))
        w.unsafe_store(j0 + jo, qs_dot_finish(y.unsafe_load(k * ys + j0 + jo), col, ns))


def qs_geqrf_host[W: DType](a: QrWords[W], tau: QrWords[W], m: Int, n: Int):
    """geqrf in the sliced order, in place (x_decomp/qr_sliced.mojo)."""
    var kk = m if m < n else n
    var nsmax = max(qs_slices(m - 1), 1)
    var zero = unum[W, 0.0]()
    var ps = List[Scalar[W]](length=nsmax, fill=zero)
    var pq = List[Scalar[W]](length=nsmax, fill=zero)
    var col = List[Scalar[W]](length=nsmax, fill=zero)
    var part = List[Scalar[W]](length=nsmax * max(n, 1), fill=zero)
    var w = List[Scalar[W]](length=max(n, 1), fill=zero)
    # Native List, not Array: an Array local whose address escapes only as an Int is
    # neither initialised for nor read back from the callee in an optimized Mojo 1.2
    # build (reproduced on the Mac, smoke-triage C01 pattern).
    var scal = List[Scalar[W]](length=2, fill=zero)
    var psp = _at[W](ps)
    var pqp = _at[W](pq)
    var colp = _at[W](col)
    var pp = _at[W](part)
    var wp = _at[W](w)
    var sp = _at[W](scal)
    for k in range(kk):
        var ns = qs_slices(m - k - 1)
        for c in range(ns):
            var r = qs_slice_ssq(a, n, k, qs_slice_lo(k, c), qs_slice_hi(k, c, m))
            psp.unsafe_store(c, r[0])
            pqp.unsafe_store(c, r[1])
        qs_head(a, tau, sp, psp, pqp, k, n, ns)
        if ueq(sp.unsafe_load(1), zero):
            continue
        for i in range(k + 1, m):
            geqrf_scale_elem(a, sp, k, i, n)
        var cols = n - k - 1
        if cols <= 0:
            continue
        _partials(a, n, a, n, k, m, k + 1, cols, ns, pp, cols)
        _folds(a, n, k, k + 1, cols, ns, pp, cols, colp, wp)
        var rows = m - k
        var tasks = host_row_tasks(rows, cols)
        var chunk = (rows + tasks - 1) // tasks

        def _u(task: Int) {imm a, imm tau, imm sp, imm wp, imm k, imm m, imm n, imm chunk}:
            var r0 = k + task * chunk
            var r1 = min(r0 + chunk, m)
            for i in range(r0, r1):
                for j in range(k + 1, n):
                    geqrf_update_elem(a, tau, sp, k, i, j, n, wp.unsafe_load(j))

        if tasks <= 1:
            _u(0)
        else:
            host_parallelize(_u, tasks)
    _ = ps^
    _ = pq^
    _ = col^
    _ = part^
    _ = w^
    _ = scal^


def qs_orgqr_host[W: DType](h: QrWords[W], tau: QrWords[W], q: QrWords[W], m: Int, n: Int, kk: Int, qc: Int):
    """The first qc columns of Q = H_0 ... H_{kk-1} in the sliced order."""
    if qc <= 0:
        return
    for t in range(m * qc):
        orgqr_init_elem(q, t // qc, t % qc, qc)
    var zero = unum[W, 0.0]()
    var nsmax = max(qs_slices(m - 1), 1)
    var col = List[Scalar[W]](length=nsmax, fill=zero)
    var part = List[Scalar[W]](length=nsmax * qc, fill=zero)
    var w = List[Scalar[W]](length=qc, fill=zero)
    var colp = _at[W](col)
    var pp = _at[W](part)
    var wp = _at[W](w)
    for r in range(kk):
        var k = kk - 1 - r
        if ueq(uflush(tau.unsafe_load(k)), zero):
            continue
        var ns = qs_slices(m - k - 1)
        _partials(h, n, q, qc, k, m, 0, qc, ns, pp, qc)
        _folds(q, qc, k, 0, qc, ns, pp, qc, colp, wp)
        var rows = m - k
        var tasks = host_row_tasks(rows, qc)
        var chunk = (rows + tasks - 1) // tasks

        def _u(task: Int) {imm h, imm tau, imm q, imm wp, imm k, imm m, imm n, imm qc, imm chunk}:
            var r0 = k + task * chunk
            var r1 = min(r0 + chunk, m)
            for i in range(r0, r1):
                for j in range(qc):
                    orgqr_update_elem(h, tau, q, k, i, j, n, qc, wp.unsafe_load(j))

        if tasks <= 1:
            _u(0)
        else:
            host_parallelize(_u, tasks)
    _ = col^
    _ = part^
    _ = w^
