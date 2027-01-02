# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SLICED geqrf / orgqr (lane hr-qr, 2026-10-02): the order of every fold of
the unblocked Householder QR (DEVIATION 5320) and the scalar steps shared by
the device kernels (x_decomp/qr_sliced_device.mojo) and their host replay
(x_decomp/qr_sliced_host.mojo). No GPU import: the CPU binding compiles
this file.

WHY. `geqrf_serial` / `orgqr_col` folded every reflector norm and every
reflector product w = v^T x as ONE dependent chain over all the rows below
the diagonal: on the device one thread per column per step, m dependent
multiply-adds long (17 s at 200,000 x 220 on the M4, 16.7 s on the MI325X
at the board's istella shape). This order replaced it on every column and
retired the host walk AMD and Apple had taken for m >= 65,536.

THE ORDER, a pure function of the shape (m, k) and of nothing on the
machine. At step k the rows below the diagonal, k + 1 .. m - 1, are cut
into ns = ceil((m - k - 1) / QS_ROWS) SLICES of QS_ROWS rows (the last
takes the remainder); slice c is rows [k + 1 + c QS_ROWS, ...):

  * a reflector product w = x[k] + sum_{i > k} v_i x[i]: slice c's partial
    is the chain p_c = ftz(fma(ftz(v_i), ftz(x_i), p_c)) from 0, rows
    ascending; the ns partials are folded by `qs_tree` (a fixed binary
    tree, below); then w = ftz(ftz(x[k]) + tree). (`x` is a column of A for
    geqrf, of Q for orgqr; v_i the stored reflector below the diagonal.)
  * a reflector norm ||(alpha, a[k+1:, k])||: slice c's partial is the
    pair (s_c, q_c), s_c = its largest |ftz(a_i)| and q_c the chain of
    (ftz(a_i / s_c))^2 ascending from 0 (q_c = 0 when s_c = 0); the pairs
    are folded by the same tree with `qs_pair` (LAPACK dlassq's rescaled
    combine, the larger scale kept, a tie keeps the left); alpha's pair
    (|alpha|, 1) is combined last; nrm = ftz(sqrt(q) * s). The tree's s is
    also the sub-diagonal's largest |entry|: 0 means H_k = I (tau = 0), as
    dlarfg.
  * `qs_tree` over p[0 .. ns): for stride h = 1, 2, 4, ... while h < ns,
    p[a] = ftz(p[a] + p[a + h]) for a = 0, 2h, 4h, ... with a + h < ns; the
    result is p[0]. No slice count changes a bit except through the shape.

Everything else is DEVIATION 5320's cells verbatim: dlarfg's sign, tau,
the multipliers v_i = a_i / (alpha - beta) (`geqrf_scale_elem`), and the
updates (`geqrf_update_elem`, `orgqr_update_elem`), every cell its own
thread on the device. Reflectors go to A in order k ascending, to Q's
columns in order k descending.

OVER THE WORD W (lane S10e, 2027-01-02; x_decomp/qr_cells.mojo): the float32 words, or binary64 ones in 64 bits by the same order. The
slices and the launches are counted in rows and multiply-adds, not in bytes, so the order of a shape is one for both.
"""
from core.width_words import uabs, ueq, ufma, uflush, uge, ugt, uminus, uneg, unum, uover, uplus, utimes
from x_decomp.qr_cells import QrWords, div0, sqrt0

#: rows per slice of a reflector fold
comptime QS_ROWS = 512
#: multiply-adds per device launch (macOS silently cuts a long Metal
#: command buffer; every launch is sliced to about this much work)
comptime QS_LAUNCH_CELLS = 1 << 27


@always_inline
def qs_slices(rows: Int) -> Int:
    """The slice count of a fold over `rows` rows (0 when there are none)."""
    return (rows + QS_ROWS - 1) // QS_ROWS if rows > 0 else 0


@always_inline
def qs_slice_lo(k: Int, c: Int) -> Int:
    """Slice c's first row at step k."""
    return k + 1 + c * QS_ROWS


@always_inline
def qs_slice_hi(k: Int, c: Int, m: Int) -> Int:
    var hi = k + 1 + (c + 1) * QS_ROWS
    return hi if hi < m else m


def qs_tree[W: DType](p: QrWords[W], ns: Int) -> Scalar[W]:
    """The fixed binary tree over p[0 .. ns) (in place); 0 when ns is 0."""
    if ns <= 0:
        return unum[W, 0.0]()
    var h = 1
    while h < ns:
        var a = 0
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C24_TREE4 (its use here: the four-way tree) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at 76a22a63df.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C24_TREE4.expdel2-17-decomposition.patch.
        while a + h < ns:
            p.unsafe_store(a, uplus(p.unsafe_load(a), p.unsafe_load(a + h)))
            a += 2 * h
        h *= 2
    return p.unsafe_load(0)


@always_inline
def qs_pair[W: DType](s1: Scalar[W], q1: Scalar[W], s2: Scalar[W], q2: Scalar[W]) -> SIMD[W, 2]:
    """(s, q) of two scaled sums of squares s1^2 q1 and s2^2 q2: the larger
    scale kept (a tie keeps the left), the other's q rescaled by the square
    of the ratio; a zero scale contributes nothing."""
    var bs = s1
    var bq = q1
    var ss = s2
    var sq = q2
    if ugt(s2, s1):
        bs = s2
        bq = q2
        ss = s1
        sq = q1
    if ueq(ss, unum[W, 0.0]()):
        return SIMD[W, 2](bs, bq)
    var r = uover(ss, bs)
    return SIMD[W, 2](bs, ufma(utimes(r, r), sq, bq))


def qs_pair_tree[W: DType](s: QrWords[W], q: QrWords[W], ns: Int) -> SIMD[W, 2]:
    """`qs_tree`'s shape over the pairs (s[c], q[c]) with `qs_pair` (in
    place); (0, 0) when ns is 0."""
    if ns <= 0:
        return SIMD[W, 2](unum[W, 0.0](), unum[W, 0.0]())
    var h = 1
    while h < ns:
        var a = 0
        while a + h < ns:
            var r = qs_pair(s.unsafe_load(a), q.unsafe_load(a), s.unsafe_load(a + h), q.unsafe_load(a + h))
            s.unsafe_store(a, r[0])
            q.unsafe_store(a, r[1])
            a += 2 * h
        h *= 2
    return SIMD[W, 2](s.unsafe_load(0), q.unsafe_load(0))


def qs_slice_ssq[W: DType](a: QrWords[W], n: Int, col: Int, lo: Int, hi: Int) -> SIMD[W, 2]:
    """Slice [lo, hi)'s (s, q) of column `col` of the row-major m x n a: s
    its largest |ftz(a_i)| (seeded 0, `v > s`, so a NaN never enters the
    scale), q the chain of (ftz(a_i / s))^2 ascending from 0."""
    var mx = unum[W, 0.0]()
    for i in range(lo, hi):
        var v = uabs(uflush(a.unsafe_load(i * n + col)))
        if ugt(v, mx):
            mx = v
    if ueq(mx, unum[W, 0.0]()):
        return SIMD[W, 2](mx, mx)
    var acc = unum[W, 0.0]()
    for i in range(lo, hi):
        var v = uover(uflush(a.unsafe_load(i * n + col)), mx)
        acc = ufma(v, v, acc)
    return SIMD[W, 2](mx, acc)


def qs_head[W: DType](a: QrWords[W], tau: QrWords[W], scal: QrWords[W], ps: QrWords[W], pq: QrWords[W], k: Int, n: Int, ns: Int):
    """Step k's reflector (dlarfg) from the ns slice pairs (ps, pq), folded
    in place: tau[k], beta on the diagonal, and in `scal` [the divisor
    alpha - beta, 1 when the step acts else 0] (`geqrf_head`'s outputs)."""
    qs_head_finish(a, tau, scal, qs_pair_tree(ps, pq, ns), k, n)


def qs_head_finish[W: DType](a: QrWords[W], tau: QrWords[W], scal: QrWords[W], t: SIMD[W, 2], k: Int, n: Int):
    """`qs_head` after its pair tree: t is the tree's (s, q)."""
    var zero = unum[W, 0.0]()
    var one = unum[W, 1.0]()
    var alpha = uflush(a.unsafe_load(k * n + k))
    if ueq(t[0], zero):
        tau.unsafe_store(k, zero)
        scal.unsafe_store(0, one)
        scal.unsafe_store(1, zero)
        return
    var aa = uabs(alpha)
    var f = qs_pair(t[0], t[1], aa, zero if ueq(aa, zero) else one)
    var nrm = utimes(sqrt0(f[1]), f[0])
    var beta = uneg(nrm) if uge(alpha, zero) else nrm
    tau.unsafe_store(k, div0(uminus(uflush(beta), uflush(alpha)), beta))
    scal.unsafe_store(0, uminus(uflush(alpha), uflush(beta)))
    scal.unsafe_store(1, one)
    a.unsafe_store(k * n + k, beta)


@always_inline
def qs_dot_finish[W: DType](seed: Scalar[W], p: QrWords[W], ns: Int) -> Scalar[W]:
    """w = ftz(ftz(seed) + the tree of the ns slice partials at p)."""
    return uplus(uflush(seed), qs_tree(p, ns))
