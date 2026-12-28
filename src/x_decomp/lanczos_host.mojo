# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column's Lanczos steps (lane cpu2-l8-decomp, 2026-10-04): the
twin of x_decomp/lanczos_dev.mojo `dev_lanczos_py` on host buffers, the
same products through HostExec's gemm (the words of the device's
launch_gemm) and the same scalar steps (x_decomp/lanczos_step.mojo), in the
same order. Registered as `x_decomp_lanczos` by the host binding."""
from x_decomp.cells import F32Ptr
from x_decomp.host import HostExec
from x_decomp.eigh_ops_host import eigh_op_tridiag_host
from x_decomp.lanczos_step import (
    LZ_BREAK_SALT, LZ_EXHAUSTED, lz_alpha, lz_beta, lz_break_inv, lz_break_word, lz_inv, lz_kept, lz_q, lz_w,
)


def lanczos_host(pa: F32Ptr, pq: F32Ptr, pab: F32Ptr, n: Int, j0: Int, j1: Int, cap: Int) raises:
    """Steps j0 .. j1-1: pa n x n, pq (cap + 1) x n (rows 0 .. j0 hold
    q_0 .. q_j0), pab 2 cap floats (alphas, then betas). A step whose beta
    is a breakdown (x_decomp/lanczos_step.mojo `lz_kept`) writes the
    breakdown vector as the next row (`lanczos_breakdown_host`); an exhausted
    basis stores LZ_EXHAUSTED and ends the batch there."""
    var scratch = List[Float32](length=3 * n + cap + 1, fill=Float32(0))
    var pw = F32Ptr(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var pt = pw.unsafe_offset(n)
    var pd = pw.unsafe_offset(2 * n)
    var pc = pw.unsafe_offset(2 * n).unsafe_offset(1)
    for j in range(j0, j1):
        HostExec.gemm(pa, pq.unsafe_offset(j * n), pw, n, n, 1, False, False)
        for h in range(2):
            HostExec.gemm(pq, pw, pc, j + 1, n, 1, False, False)
            HostExec.gemm(pq, pc, pt, n, j + 1, 1, True, False)
            for i in range(n):
                pw.unsafe_store(i, lz_w(pw.unsafe_load(i), pt.unsafe_load(i)))
            pab.unsafe_store(j, lz_alpha(pab.unsafe_load(j), pc.unsafe_load(j), h != 0))
        HostExec.gemm(pw, pw, pd, 1, n, 1, True, False)
        var beta_prev = pab.unsafe_load(cap + j - 1) if j > 0 else Float32(0)
        var b = lz_kept(lz_beta(pd.unsafe_load(0)), pab.unsafe_load(j), beta_prev)
        pab.unsafe_store(cap + j, b)
        var s = lz_inv(b)
        var qn = pq.unsafe_offset((j + 1) * n)
        for i in range(n):
            qn.unsafe_store(i, lz_q(pw.unsafe_load(i), s))
        if b == Float32(0) and j + 1 < n:
            if not lanczos_breakdown_host(pq, pw, pt, pd, pc, n, j):
                pab.unsafe_store(cap + j, LZ_EXHAUSTED)
                break
    _ = len(scratch)        # the pointers above read it: alive to here


def lanczos_breakdown_host(pq: F32Ptr, pw: F32Ptr, pt: F32Ptr, pd: F32Ptr, pc: F32Ptr, n: Int, j: Int) raises -> Bool:
    """Row j + 1 of pq = the breakdown vector for slot j + 1, orthogonalized
    twice against rows 0 .. j and normalized (the device's
    `_dev_breakdown`, the same products and scalar steps). False (row left as
    it was) when the basis is exhausted."""
    var seed = LZ_BREAK_SALT + UInt64(j + 1)
    for i in range(n):
        pw.unsafe_store(i, lz_break_word(seed, i))
    for _ in range(2):
        HostExec.gemm(pq, pw, pc, j + 1, n, 1, False, False)
        HostExec.gemm(pq, pc, pt, n, j + 1, 1, True, False)
        for i in range(n):
            pw.unsafe_store(i, lz_w(pw.unsafe_load(i), pt.unsafe_load(i)))
    HostExec.gemm(pw, pw, pd, 1, n, 1, True, False)
    var s = lz_break_inv(pd.unsafe_load(0))
    if s == Float32(0):
        return False
    var qn = pq.unsafe_offset((j + 1) * n)
    for i in range(n):
        qn.unsafe_store(i, lz_q(pw.unsafe_load(i), s))
    return True


def lanczos_run(pa: F32Ptr, pq: F32Ptr, pab: F32Ptr, n: Int, j0: Int, j1: Int, cap: Int) raises -> Int:
    """`lanczos_py`'s typed body: the range check, the steps, the step count."""
    if j1 > cap or j0 > j1 or j0 < 0 or n < 1 or (cap + 1) * n > 2147483647:
        raise Error("x_decomp: lanczos steps out of range")
    lanczos_host(pa, pq, pab, n, j0, j1, cap)
    return j1 - j0


def eigh_tridiag_host_run(pab: F32Ptr, pw: F32Ptr, pz: F32Ptr, j: Int, cap: Int) raises -> Int:
    """`x_decomp/lanczos_dev.mojo` `dev_eigh_tridiag_run` on host memory: T
    of alphas pab[0, j) and betas pab[cap, cap + j - 1) through
    `eigh_op_tridiag_host` (the device op's algorithm and words) into w (j,
    ascending) and z (j x j, eigenvector c in column c). Raises when
    neither the tridiagonal solve nor its Jacobi fallback holds."""
    if j < 1 or j > cap:
        raise Error("x_decomp: the Lanczos projected solve needs 1 <= j <= cap, got j=" + String(j) + " cap=" + String(cap))
    if eigh_op_tridiag_host(pab, pab.unsafe_offset(cap), pw, pz, j) != 0:
        raise Error(
            "x_decomp: the Lanczos projected tridiagonal solve (j = " + String(j) + ") did not hold on the"
            " bisection route nor on its Jacobi fallback. An unconverged decomposition is not returned as if"
            " it were one; check the input for NaN or infinity and rescale columns of very different size."
        )
    return j
