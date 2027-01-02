# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KIT'S OPERATIONS ON BINARY64 MATRICES, THE HOST COLUMN (lane S10e, 2027-01-02): x_decomp/descriptor_schema.mojo's XD_WIDE beside an
operation. A binary64 number is 64 bits of its own; every value is a cell of x_decomp/cells.mojo, moves.mojo, select_ops.mojo, qr_sliced.mojo or
rr_svd.mojo over that word, the one body whose float32 instance the kit has always run. x_decomp/wide_device.mojo launches the same cells.

WHAT HAS NO BINARY64 FORM, and is refused by its name here: an operation whose float32 kernels won a recorded measurement and are left as
they are (the symmetric eigenproblem, x_decomp/eigh_tridiag.mojo; the TSQR, x_decomp/tsqr_core.mojo) or whose cells were not asked of this
width (the norms, the draws).

CARE: once a kit operation; the loops over outputs are split over the host's cores by their cost (`xd_parallel`). No state, no allocation but the
operation's own. Unsafe memory operations: the matrices' addresses, which the kit keeps alive through the call."""
from core.d64_words import dcanon, dfrom_f32, dw
from core.width_words import uflush, unum, uplus
from x_decomp.cells import FOLD_BLOCK, F32Ptr, I32Ptr, QrWords, absmax_sign_cell, bidx, colsum_part_cell, ew_wide_serves, ew_word, gemm_part_cell, rowsum_part_cell
from x_decomp.descriptor_schema import (
    XD_ABSMAX_SIGN, XD_COLSUM, XD_EW, XD_GEMM, XD_GEQRF, XD_LU_GESV, XD_MOVE, XD_ORGQR, XD_PIVOT_ORDER, XD_REDUCE, XD_ROWSUM, XD_SVD, XD_WIDEN,
    xd_dim, xd_wide_refused,
)
from x_decomp.host import EW_CHUNK, lu_gesv_host, svd_host, xd_parallel
from x_decomp.moves import move_host, order_word
from x_decomp.pivot_order import pivot_order_host
from x_decomp.qr_sliced_host import qs_geqrf_host, qs_orgqr_host
from x_decomp.select_ops import SEL_LAST, sel_fold

comptime W64 = DType.uint64
comptime WideP = QrWords[W64]


def _at(address: Int) raises -> WideP:
    if address == 0:
        raise Error("x_decomp: null float64 buffer address")
    return WideP(unsafe_from_address=address)


def _chunks(count: Int) -> Int:
    return (count + EW_CHUNK - 1) // EW_CHUNK


def _blocks_of(length: Int) -> Int:
    return max((length + FOLD_BLOCK - 1) // FOLD_BLOCK, 1)


def _ew(op: Int, a: WideP, b: WideP, bm: Int, c: WideP, cm: Int, dst: WideP, count: Int, d: Int, s: UInt64) raises:
    if not ew_wide_serves(op):
        raise Error("NotImplementedError: x_decomp: elementwise operation " + String(op) + " has no float64 form")

    def chunk(t: Int) {imm op, imm a, imm b, imm bm, imm c, imm cm, imm dst, imm count, imm d, imm s}:
        for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # parallel: this task's elements
            dst.unsafe_store(i, ew_word[W64](op, a.unsafe_load(i), b.unsafe_load(bidx(bm, i, d)), c.unsafe_load(bidx(cm, i, d)), s))

    xd_parallel(chunk, _chunks(count), 16 * count)


def _gemm(a: WideP, b: WideP, c: WideP, m: Int, k: Int, n: Int, ta: Bool, tb: Bool):
    """One task an output row; the partials of more than FOLD_BLOCK terms added ascending (x_decomp/cells.mojo `fold_cell`'s sum)."""
    var nb = _blocks_of(k)

    def row(i: Int) {imm a, imm b, imm c, imm m, imm k, imm n, imm ta, imm tb, imm nb}:
        for j in range(n):  # parallel: this task's row
            var acc = gemm_part_cell(a, b, i, j, m, k, n, ta, tb, 0, min(k, FOLD_BLOCK))
            if nb > 1:
                acc = uplus(unum[W64, 0.0](), acc)
                for bl in range(1, nb):  # small-loop(the fold's blocks)
                    acc = uplus(acc, uflush(gemm_part_cell(a, b, i, j, m, k, n, ta, tb, bl * FOLD_BLOCK, min(k, (bl + 1) * FOLD_BLOCK))))
            c.unsafe_store(i * n + j, acc)

    xd_parallel(row, m, 2 * m * k * n)


def _sums[COLUMNS: Bool](a: WideP, dst: WideP, n: Int, d: Int):
    """The column or the row sums of a (n, d), a task an output."""
    var length = n if COLUMNS else d
    var nb = _blocks_of(length)

    def one(t: Int) {imm a, imm dst, imm n, imm d, imm nb, imm length}:
        var acc = unum[W64, 0.0]()
        for bl in range(nb):  # small-loop(the fold's blocks)
            var lo = bl * FOLD_BLOCK
            var hi = min(length, lo + FOLD_BLOCK)
            var part = acc
            comptime if COLUMNS:
                part = colsum_part_cell(a, t, n, d, lo, hi)
            else:
                part = rowsum_part_cell(a, t, d, lo, hi)
            acc = part if nb == 1 else uplus(acc, uflush(part))
        dst.unsafe_store(t, acc)

    xd_parallel(one, d if COLUMNS else n, n * d)


def _svd(a: WideP, s: WideP, vt: WideP, m: Int, n: Int) raises:
    """s (n) descending, ties to the lower index, and V^T (n, n) by rows: x_decomp/host.mojo `svd_host`, in the order the device's ends in
    (x_decomp/svd_ops.mojo)."""
    var zero = unum[W64, 0.0]()
    var values = List[UInt64](length=n, fill=zero)
    var vectors = List[UInt64](length=n * n, fill=zero)
    var vp = WideP(unsafe_from_address=Int(vectors.unsafe_ptr()))
    svd_host(a, m, n, WideP(unsafe_from_address=Int(values.unsafe_ptr())), vp)
    for i in range(n):  # small-loop(a rank a value, as the device's)
        var own = order_word(values[i], True)
        var rank = 0
        for j in range(n):
            var other = order_word(values[j], True)
            if other < own or (other == own and j < i):
                rank += 1
        s.unsafe_store(rank, values[i])
        for j in range(n):
            vt.unsafe_store(rank * n + j, vp.unsafe_load(j * n + i))
    _ = vectors^  # read through vp above


def xd_wide_host_op(op: Int, a: List[Int], p: List[Int], floats: Int) raises -> Int:
    """Operation `op` (without XD_WIDE) on binary64 matrices at host addresses."""
    if op == XD_EW:
        var count = xd_dim(p[1])
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=floats)[unsafe_offset=0]
        _ew(p[0], _at(a[0]), _at(a[1]), p[4], _at(a[2]), p[6], _at(a[3]), count, xd_dim(p[2]), dw(s))
        return count
    if op == XD_GEMM:
        var m = xd_dim(p[0])
        var k = xd_dim(p[1])
        var n = xd_dim(p[2])
        _gemm(_at(a[0]), _at(a[1]), _at(a[2]), m, k, n, p[3] != 0, p[4] != 0)
        return m * n
    if op == XD_COLSUM:
        _sums[True](_at(a[0]), _at(a[1]), xd_dim(p[0]), xd_dim(p[1]))
        return p[1]
    if op == XD_ROWSUM:
        _sums[False](_at(a[0]), _at(a[1]), xd_dim(p[0]), xd_dim(p[1]))
        return p[0]
    if op == XD_MOVE:
        var count = xd_dim(p[1])
        if p[0] == 0 and count > 0 and (count - 1) // max(p[2], 1) * p[5] + p[6] >= p[9]:
            raise Error("x_decomp: take_rows reads past its index list")
        move_host(p[0], _at(a[0]), F32Ptr(unsafe_from_address=a[1]), _at(a[2]), count, xd_dim(p[2]), xd_dim(p[3]), xd_dim(p[4]), xd_dim(p[5]),
                  xd_dim(p[6]), xd_dim(p[7]), xd_dim(p[8]))
        return count
    if op == XD_REDUCE:
        if p[0] < 1 or p[1] < 0 or p[1] > SEL_LAST:
            raise Error("x_decomp: reduce needs a value or more and a known op")
        _at(a[1]).unsafe_store(0, sel_fold(p[1], _at(a[0]), 0, p[0]))
        return 1
    if op == XD_ABSMAX_SIGN:
        var x = _at(a[0])
        var dst = _at(a[1])
        var n = xd_dim(p[0])
        var d = xd_dim(p[1])
        var by_col = p[2] != 0

        def one(t: Int) {imm x, imm dst, imm n, imm d, imm by_col}:
            dst.unsafe_store(t, absmax_sign_cell(x, t, n, d, by_col))

        xd_parallel(one, d if by_col else n, 2 * n * d)
        return d if by_col else n
    if op == XD_SVD:
        var m = xd_dim(p[0])
        var n = xd_dim(p[1])
        if n < 1 or m < n:
            raise Error("x_decomp: svd needs m >= n >= 1 (a tall matrix)")
        _svd(_at(a[0]), _at(a[1]), _at(a[2]), m, n)
        return n
    if op == XD_GEQRF:
        qs_geqrf_host(_at(a[0]), _at(a[1]), xd_dim(p[0]), xd_dim(p[1]))
        return min(p[0], p[1])
    if op == XD_ORGQR:
        qs_orgqr_host(_at(a[0]), _at(a[1]), _at(a[2]), xd_dim(p[0]), xd_dim(p[1]), xd_dim(p[2]), xd_dim(p[3]))
        return p[3]
    if op == XD_LU_GESV:
        if p[0] >= 1 << 24:
            raise Error("x_decomp: lu_gesv row numbers exceed float32's exact integers")
        lu_gesv_host(_at(a[0]), _at(a[1]), F32Ptr(unsafe_from_address=a[2]), xd_dim(p[0]), xd_dim(p[1]))
        return p[0]
    if op == XD_PIVOT_ORDER:
        var tolerance = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=floats)[unsafe_offset=0]
        var order = I32Ptr(unsafe_from_address=a[1])
        if tolerance < 0.0:
            pivot_order_host[False](_at(a[0]), order, xd_dim(p[0]), xd_dim(p[1]), p[2], xd_dim(p[3]), dw(tolerance))
        else:
            pivot_order_host[True](_at(a[0]), order, xd_dim(p[0]), xd_dim(p[1]), p[2], xd_dim(p[3]), dw(tolerance))
        return p[1]
    if op == XD_WIDEN:
        var src = F32Ptr(unsafe_from_address=a[0])
        var dst = _at(a[1])
        var count = xd_dim(p[0])

        def chunk(t: Int) {imm src, imm dst, imm count}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # parallel: this task's words
                dst.unsafe_store(i, dcanon(dfrom_f32(src.unsafe_load(i))))

        xd_parallel(chunk, _chunks(count), 2 * count)
        return count
    raise xd_wide_refused(op)
