# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one-sided Jacobi SVD of the decomp kit in the ROUND-ROBIN order
(cgr-decomp, 2026-10-03). The cyclic kernels (`one_sided_svd2_chunk_kernel`,
`svd_of_r`) ran every rotation of a sweep one after another on ONE block;
here a sweep is m - 1 rounds of the circle method on the n columns (m = n
or n + 1, the odd one a bye), the m / 2 pairs of a round DISJOINT, one block
each, all at once.

A pair (p, q) of round r: its three sums (||r_p||^2, ||r_q||^2, r_p . r_q)
over the n rows of R^T, lane t of RS_TPB accumulating rows t, t + RS_TPB,
... ascending (fma), then the pairwise tree over the lanes; the rotation
when |r_p . r_q| > tol ||r_p|| ||r_q|| and it is significant
(`svd_rotation_significant`), (c, s) = `jacobi_rotation_cs`, applied to the
two rows of R^T and of V^T (`rr_sub` / `rr_add`). A sweep with no rotation
is converged. The singular values are the rows' norms (the same fold), V =
(V^T)^T. These cells are the device kernels' (x_decomp/rr_svd_device.mojo)
and the host column's (`host_rr_svd`), so the words are the same. No GPU
import.

Over the word W (lane S10e, 2027-01-02; core/width_words.mojo): float32, or binary64 in 64 bits by the same rounds."""
from core.width_words import uabs, ufma, uflush, ugt, unum, uplus, uroot, utimes
from x_decomp.jacobi_eigh_device import jacobi_rotation_cs
from x_decomp.cells import QrWords, svd_rotation_significant
from x_decomp.rr import pj_first, pj_second, rr_add, rr_sub

# TOMBSTONE: MOJOLEARN_XD_JACOBI (superseded: `one_sided_svd2_kernel` and its chunk form, the cyclic SVD on one block) deleted 2026-12-30 by 45a9682446 (lane w1161); code recoverable at 45a9682446^.
# Restore: git apply experiments/removed/MOJOLEARN_XD_JACOBI.patch; record in docs/TOMBSTONES.md.
comptime RS_TPB = 256
"""Lanes of a pair's fold (the block width of `rs_round_kernel`)."""


@always_inline
def rs_pair(r: Int, b: Int, m: Int) -> Tuple[Int, Int]:
    """Pair b of round r, (p, q) with p < q (q >= n is the bye)."""
    var a0 = pj_first(r, b, m)
    var a1 = pj_second(r, b, m)
    return (min(a0, a1), max(a0, a1))


@always_inline
def rs_lane3[W: DType](rt: QrWords[W], n: Int, p: Int, q: Int, t: Int) -> SIMD[W, 4]:
    """Lane t's (pp, qq, pq, 0) over rows t, t + RS_TPB, ... ascending."""
    var pp = unum[W, 0.0]()
    var qq = unum[W, 0.0]()
    var pq = unum[W, 0.0]()
    var i = t
    while i < n:
        var xp = uflush(rt.unsafe_load(p * n + i))
        var xq = uflush(rt.unsafe_load(q * n + i))
        pp = ufma(xp, xp, pp)
        qq = ufma(xq, xq, qq)
        pq = ufma(xp, xq, pq)
        i += RS_TPB
    return SIMD[W, 4](pp, qq, pq, unum[W, 0.0]())


@always_inline
def rs_lane_sq[W: DType](rt: QrWords[W], n: Int, j: Int, t: Int) -> Scalar[W]:
    var acc = unum[W, 0.0]()
    var i = t
    while i < n:
        var x = uflush(rt.unsafe_load(j * n + i))
        acc = ufma(x, x, acc)
        i += RS_TPB
    return acc


@always_inline
def rs_decide[W: DType](pp: Scalar[W], qq: Scalar[W], pq: Scalar[W], tol: Scalar[W]) -> SIMD[W, 4]:
    """(rotate 1 / 0, c, s, 0) of a pair from its folded sums."""
    var zero = unum[W, 0.0]()
    var one = unum[W, 1.0]()
    var thresh = utimes(tol, utimes(uroot(pp), uroot(qq)))
    if ugt(uabs(pq), thresh) and svd_rotation_significant(pp, qq):
        var cs = jacobi_rotation_cs(pp, qq, pq)
        return SIMD[W, 4](one, cs[0], cs[1], zero)
    return SIMD[W, 4](zero, one, zero, zero)


@always_inline
def rs_apply_lane[W: DType](rt: QrWords[W], vt: QrWords[W], n: Int, p: Int, q: Int, c: Scalar[W], s: Scalar[W], t: Int):
    """Lane t's rows of the rotation of rows p and q of R^T and V^T."""
    var i = t
    while i < n:
        var xp = rt.unsafe_load(p * n + i)
        var xq = rt.unsafe_load(q * n + i)
        rt.unsafe_store(p * n + i, rr_sub(c, xp, s, xq))
        rt.unsafe_store(q * n + i, rr_add(s, xp, c, xq))
        var vp = vt.unsafe_load(p * n + i)
        var vq = vt.unsafe_load(q * n + i)
        vt.unsafe_store(p * n + i, rr_sub(c, vp, s, vq))
        vt.unsafe_store(q * n + i, rr_add(s, vp, c, vq))
        i += RS_TPB


def _host_tree4[W: DType](mut so: List[SIMD[W, 4]]) -> SIMD[W, 4]:
    var w = RS_TPB // 2
    while w > 0:
        for t in range(w):
            so[t] = SIMD[W, 4](
                uplus(so[t][0], so[t + w][0]), uplus(so[t][1], so[t + w][1]), uplus(so[t][2], so[t + w][2]), unum[W, 0.0]()
            )
        w = w // 2
    return so[0]


def host_rr_svd[W: DType](rt: QrWords[W], vt: QrWords[W], s: QrWords[W], n: Int, sweeps: Int, tol: Scalar[W]) -> Tuple[Bool, Int]:
    """The device's rounds on the host: rt = R^T (consumed), vt = V^T (set
    to I here, rotated), s = the rows' norms. Returns (converged, sweeps)."""
    var zero = unum[W, 0.0]()
    var m = n + (n % 2)
    var h = m // 2
    for i in range(n):
        for j in range(n):
            vt.unsafe_store(i * n + j, unum[W, 1.0]() if i == j else zero)
    var lanes = List[SIMD[W, 4]](length=RS_TPB, fill=SIMD[W, 4](zero))
    var converged = n < 2
    var executed = 0
    while not converged and executed < sweeps:
        executed += 1
        var any = False
        for rd in range(m - 1):
            for b in range(h):
                var pq = rs_pair(rd, b, m)
                if pq[1] >= n:
                    continue
                for t in range(RS_TPB):
                    lanes[t] = rs_lane3(rt, n, pq[0], pq[1], t)
                var tot = _host_tree4(lanes)
                var d = rs_decide(tot[0], tot[1], tot[2], tol)
                if ugt(d[0], zero):
                    any = True
                    for t in range(RS_TPB):
                        rs_apply_lane(rt, vt, n, pq[0], pq[1], d[1], d[2], t)
        if not any:
            converged = True
    for j in range(n):
        for t in range(RS_TPB):
            lanes[t] = SIMD[W, 4](rs_lane_sq(rt, n, j, t), zero, zero, zero)
        s.unsafe_store(j, uroot(_host_tree4(lanes)[0]))
    return (converged, executed)
