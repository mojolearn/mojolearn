# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A TENSOR DECOMPOSITION on the kit of the call's column (lane w1362, 2026-12-31). A tensor is a kit matrix and its
extents, row-major, so that the last axis moves fastest: TensorLy's layout. Mode n's unfolding has the other axes in their order.

  tn_mttkrp     X_(n) (A_1 kr .. kr A_N without A_n), (I_n, R), without the Khatri-Rao product: X times the last factor (for the last
                mode: the first one) is one matrix product that takes the largest part of the work, and every other factor is then summed
                against its own axis, component by component: T[p, i, q, r] as [p q, r, i] times A[i, r], and the sums of its rows
  tn_chain      the Khatri-Rao product of some factors, one after the other: W[p, r] A[i, r] at [p, i, r]
  tn_mode       X times a matrix along one axis
  tn_leading    the leading left singular vectors of an unfolding, each with its largest entry positive, by one of three ways (`tn_right`;
                W the unfolding's transpose): TN_TRUNCATED the thin singular value decomposition of W (linalg.svd's own route: a tall
                matrix is a QR first), TN_SYMEIG the eigenvectors of W'W, TN_RANDOMIZED those of W in a range that TN_OVER more drawn
                columns than the rank find after TN_POWERS rounds of W'W (Halko, Martinsson and Tropp 2011)

Every step is the kit's: a product, an elementwise operation, an axis order, a sum; so the host and every GPU make the same words,
and nothing comes home but what a factorization decides by. CARE: the loops are over a tensor's axes, at most 8, or a caller's list;
rows named inside a loop are read through one index that went up before it (`tn_rows`), and a solve inside one does not wait
(`tn_solved`). No state: a second binary compiling this file holds nothing."""
from std.memory import unsafe_memcpy
from core.host_finite_scan import host_all_finite_f32
from core.lent_call import lent_finite
from decomposition.factor_fn_run import fx_qr
from decomposition.planar_kit import KitPair, mx_cols, mx_on
from gemm.linalg_fn_entry import _permute_axes, _svd_own
from interpolative.decompose import IP_NORMAL, ip_columns, ip_draws
from x_decomp.cells import OP_GTS, OP_SQDIFF, OP_SQRT, OP_SQ
from x_decomp.descriptor_schema import XD_DEV_LU_GESV
from x_decomp.linalg_ops_kit_run import I32_MAX, LinKit, MV_TAKE_ROWS, OP_ABS, OP_DIV, OP_MUL, OP_SCALE, OP_SUB

#: the most axes of a tensor (core/function_call.mojo FUNCTION_RANK_MAX)
comptime TN_AXES = 8
#: how the singular vectors are found (the word svd)
comptime TN_TRUNCATED = 0
comptime TN_SYMEIG = 1
comptime TN_RANDOMIZED = 2
comptime TN_OVER = 5
comptime TN_POWERS = 2
#: the first of the streams of a range's drawn columns, a mode each
comptime TN_RANGE_STREAM = 1 << 20


def tn_refused(who: String, text: String) -> Error:
    return Error("ValueError: mojolearn.tensor." + who + ": " + text)


struct TnArray(Copyable, Movable):
    """An array of the request: float32 words at `address` (there: device memory), row-major."""
    var address: Int
    var dims: List[Int]
    var there: Bool

    def __init__(out self, address: Int, var dims: List[Int], there: Bool):
        self.address = address
        self.dims = dims^
        self.there = there

    def count(self) -> Int:
        return tn_count(self.dims)

    def on(self, mut kit: LinKit, rows: Int, cols: Int) raises -> Int:
        """It as a rows x cols matrix of the kit."""
        return mx_on(kit, self.address, rows, cols, self.there)

    def finite(self) raises -> Bool:
        """Whether its words are finite: one scan where they lie."""
        if self.there:
            return lent_finite(self.address, self.count())
        return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.address), self.count())


def tn_count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the tensor's axes)
        n *= dims[k]
    return n


def tn_same(one: List[Int], two: List[Int]) -> Bool:
    """The two shapes are one."""
    if len(one) != len(two):
        return False
    for k in range(len(one)):  # small-loop(the tensor's axes)
        if one[k] != two[k]:
            return False
    return True


def tn_fits(dims: List[Int], who: String) raises:
    """Refuses a product that a 32-bit index does not reach."""
    var n = 1
    for k in range(len(dims)):  # small-loop(the tensor's axes)
        if dims[k] > 0 and n > I32_MAX // dims[k]:
            raise tn_refused(who, "the answer passes 2^31 - 1 elements")
        n *= dims[k]


# ---------------------------------------------------------------- the axes


def tn_permuted(mut kit: LinKit, m: Int, dims: List[Int], order: List[Int], rows: Int, cols: Int) raises -> Int:
    """The tensor m with axis order[k] in place k, as a rows x cols matrix; m itself where the axes stand as they are, or only axes of
    extent 1 move."""
    var moved = False
    var last = -1
    for k in range(len(order)):  # small-loop(the tensor's axes)
        if dims[order[k]] != 1:
            moved = moved or order[k] < last
            last = order[k]
    if not moved or kit.n(m) == 0:
        return kit.reshape(m, rows, cols)
    if kit.resident:
        var strides = List[Int](length=len(dims), fill=1)
        for k in range(len(dims) - 2, -1, -1):  # small-loop(the tensor's axes)
            strides[k] = strides[k + 1] * dims[k + 1]
        var extents = List[Int](capacity=len(order))
        var steps = List[Int](capacity=len(order))
        for k in range(len(order)):  # small-loop(the tensor's axes)
            extents.append(dims[order[k]])
            steps.append(strides[order[k]])
        var made = kit.permute(m, extents, steps)
        return kit.reshape(made, rows, cols)
    var made = kit.zeros(rows, cols)
    var src = kit.ptr(m)
    var dst = kit.ptr(made)
    _permute_axes(src, dst, dims, order)
    return made


def tn_unfolded(mut kit: LinKit, m: Int, dims: List[Int], mode: Int) raises -> Int:
    """Mode `mode`'s unfolding, (I, the others)."""
    var order: List[Int] = [mode]
    for k in range(len(dims)):  # small-loop(the tensor's axes)
        if k != mode:
            order.append(k)
    var rows = dims[mode]
    return tn_permuted(kit, m, dims, order, rows, kit.n(m) // max(rows, 1))


def tn_folded(mut kit: LinKit, m: Int, dims: List[Int], mode: Int) raises -> Int:
    """The tensor of extents `dims` whose mode `mode` unfolding is m, as (1, all)."""
    var turned: List[Int] = [dims[mode]]
    var order = List[Int]()
    var next = 1
    for k in range(len(dims)):  # small-loop(the tensor's axes)
        if k == mode:
            order.append(0)
        else:
            turned.append(dims[k])
            order.append(next)
            next += 1
    return tn_permuted(kit, m, turned, order, 1, kit.n(m))


# ---------------------------------------------------------------- products


def tn_mode(mut kit: LinKit, x: Int, mut dims: List[Int], mode: Int, m: Int, turned: Bool) raises -> Int:
    """x times the matrix m (J, I) along axis `mode`, or (turned) times m' of an m (I, J); `dims` becomes the answer's."""
    var p = 1
    for k in range(mode):  # small-loop(the tensor's axes)
        p *= dims[k]
    var wide = dims[mode]
    var q = 1
    for k in range(mode + 1, len(dims)):  # small-loop(the tensor's axes)
        q *= dims[k]
    var j = kit.c(m) if turned else kit.r(m)
    dims[mode] = j
    if q == 1:
        var flat = kit.reshape(x, p, wide)
        return kit.mm(flat, m, tb=not turned)
    if p == 1:
        var flat = kit.reshape(x, wide, q)
        return kit.mm(m, flat, ta=turned)
    var blocks: List[Int] = [p, wide, q]
    var swap_last: List[Int] = [0, 2, 1]
    var lines = tn_permuted(kit, x, blocks, swap_last, p * q, wide)
    var made = kit.mm(lines, m, tb=not turned)
    var back: List[Int] = [p, q, j]
    return tn_permuted(kit, made, back, swap_last, p * j, q)


def _summed(mut kit: LinKit, t: Int, p: Int, wide: Int, q: Int, line: Int, rank: Int) raises -> Int:
    """sum_i T[p, i, q, r] A[i, r] at [p q, r]; `line`: A' as one row."""
    var blocks: List[Int] = [p, wide, q, rank]
    var order: List[Int] = [0, 2, 3, 1]
    var turned = tn_permuted(kit, t, blocks, order, p * q, rank * wide)
    var each = kit.ew(OP_MUL, turned, line)
    var rows = kit.reshape(each, p * q * rank, wide)
    var sums = kit._sum(rows, False)
    return kit.reshape(sums, p * q, rank)


def tn_line(mut kit: LinKit, factor: Int) raises -> Int:
    """A' of a factor (I, R) as one row, what `_summed` and `tn_chain` read."""
    var turned = kit.transpose(factor)
    return kit.reshape(turned, 1, kit.n(factor))


def tn_mttkrp(mut kit: LinKit, x: Int, dims: List[Int], factors: List[Int], lines: List[Int], mode: Int) raises -> Int:
    """The product of the module note; `lines`: every factor's `tn_line`."""
    var n = len(dims)
    var rank = kit.c(factors[0])
    var all = kit.n(x)
    if mode != n - 1:
        var wide = dims[n - 1]
        var flat = kit.reshape(x, all // wide, wide)
        var t = kit.mm(flat, factors[n - 1])
        var p = all // wide
        for k in range(n - 2, mode, -1):  # driver-loop: over the axes behind the mode
            p //= dims[k]
            t = _summed(kit, t, p, dims[k], 1, lines[k], rank)
        for k in range(mode - 1, -1, -1):  # driver-loop: over the axes before the mode
            p = kit.r(t) // (dims[k] * dims[mode])
            t = _summed(kit, t, p, dims[k], dims[mode], lines[k], rank)
        return t
    var flat = kit.reshape(x, dims[0], all // dims[0])
    var t = kit.mm(flat, factors[0], ta=True)
    for k in range(n - 2, 0, -1):  # driver-loop: over the axes between the first and the last
        var p = kit.r(t) // (dims[k] * dims[mode])
        t = _summed(kit, t, p, dims[k], dims[mode], lines[k], rank)
    return t


def tn_repeated(mut kit: LinKit, m: Int, wide: Int) raises -> Int:
    """Each word of m `wide` times, a row a word: a product with a row of ones."""
    var ones = kit.constant(Float32(1.0), 1, wide)
    var column = kit.reshape(m, kit.n(m), 1)
    return kit.mm(column, ones)


def tn_chain(mut kit: LinKit, parts: List[Int], rank: Int, who: String) raises -> Int:
    """The Khatri-Rao product of the matrices `parts` (one or more, of `rank` columns), the first one's rows slowest."""
    var t = parts[0]
    for k in range(1, len(parts)):  # driver-loop: over the factors
        var p = kit.r(t)
        var wide = kit.r(parts[k])
        var size: List[Int] = [p, wide, rank]
        tn_fits(size, who)
        var again = tn_repeated(kit, t, wide)
        var flat = kit.reshape(again, p, rank * wide)
        var line = tn_line(kit, parts[k])
        var each = kit.ew(OP_MUL, flat, line)
        var blocks: List[Int] = [p, rank, wide]
        var order: List[Int] = [0, 2, 1]
        t = tn_permuted(kit, each, blocks, order, p * wide, rank)
    return t


def tn_cp_whole(mut kit: LinKit, factors: List[Int], weights: Int, who: String) raises -> Int:
    """sum_r w_r a_r o b_r o .., as (I_1, the others); `weights` a row (1, R), or -1: ones."""
    var first = factors[0]
    if weights >= 0:
        first = kit.ew(OP_MUL, first, weights)
    if len(factors) == 1:
        return kit._sum(first, False)
    var rest = List[Int]()
    for k in range(1, len(factors)):  # small-loop(the factors)
        rest.append(factors[k])
    var chain = tn_chain(kit, rest, kit.c(first), who)
    return kit.mm(first, chain, tb=True)


# ---------------------------------------------------------------- lengths


def tn_length(mut kit: LinKit, m: Int) raises -> Int:
    """The Frobenius norm of m, 1 x 1."""
    var squares = kit.ew(OP_SQ, m)
    var rows = kit._sum(squares, False)
    var all = kit._sum(rows, True)
    return kit.ew(OP_SQRT, all)


def tn_apart_squared(mut kit: LinKit, x: Int, made: Int) raises -> Int:
    """|x - made|^2, 1 x 1; `made` of x's words in another shape."""
    var flat = kit.reshape(x, kit.r(made), kit.c(made))
    var squares = kit.ew(OP_SQDIFF, flat, made)
    var rows = kit._sum(squares, False)
    return kit._sum(rows, True)


def tn_apart(mut kit: LinKit, x: Int, made: Int) raises -> Int:
    """|x - made|, 1 x 1; `made` of x's words in another shape."""
    var all = tn_apart_squared(kit, x, made)
    return kit.ew(OP_SQRT, all)


def tn_column_lengths(mut kit: LinKit, m: Int) raises -> Int:
    var squares = kit.ew(OP_SQ, m)
    var sums = kit._sum(squares, True)
    return kit.ew(OP_SQRT, sums)


def tn_over(mut kit: LinKit, m: Int, by: Int) raises -> Int:
    """m's columns over the row `by`; over a 0, 0."""
    return kit.ew(OP_DIV, m, by)


# ---------------------------------------------------------------- inside a loop


def tn_rows(mut kit: LinKit, m: Int, index: Int, first: Int, count: Int) raises -> Int:
    """The `count` rows of m that the words first, first + 1, .. of the row `index` name. One index serves every read of a loop: it
    goes up once."""
    var cols = kit.c(m)
    return kit.move(m, index, count, cols,
                    [MV_TAKE_ROWS, count * cols, cols, 0, 0, 1, first, kit.n(m), count * cols, kit.n(index)], kit.resident)


def tn_laid(mut kit: LinKit, whole: Int, part: Int, at: Int) raises:
    """part's words from word `at` of the kit's own row `whole` (1, all) on, where they lie."""
    if kit.resident:
        var line = kit.reshape(part, 1, kit.n(part))
        kit.place(whole, line, at)
        return
    var dst = kit.ptr(whole)
    unsafe_memcpy(dest=dst.unsafe_offset(at), src=kit.ptr(part), count=kit.n(part))


def tn_room(mut kit: LinKit, count: Int) raises -> Int:
    """A row of `count` words that `tn_laid` fills."""
    return kit.device_output(1, count) if kit.resident else kit.zeros(1, count)


def tn_solved(mut kit: LinKit, a: Int, b: Int) raises -> Int:
    """A^-1 B by the kit's solve (LinKit.gesv) without the status it waits for: of a singular A no numbers, which the caller sees in
    what it reads next."""
    if kit.resident:
        var n = kit.r(a)
        var columns = kit.c(b)
        var x = kit.device_output(n, columns)
        var da = kit.device(a)
        var db = kit.device(b)
        _ = kit.call(XD_DEV_LU_GESV, [0], [da, db, kit.matrices[x].device, n, columns], List[Float64]())
        return x
    var singular = False
    return kit.gesv(a, b, singular)


def tn_largest(mut kit: LinKit, r: Int, count: Int) raises -> Int:
    """r where its size is among the `count` largest, a tie with the last of them kept, and 0 elsewhere (fewer than 2^24 words)."""
    var all = kit.n(r)
    if count >= all:
        return r
    if count < 1:
        return kit.ew(OP_SCALE, r, scalar=0.0)
    var sizes = kit.ew(OP_ABS, r)
    var turned = kit.ew(OP_SCALE, sizes, scalar=-1.0)
    var order = kit.order_small(turned)
    var places = kit.reshape(order, 1, all)
    var column = kit.reshape(sizes, all, 1)
    var bound = tn_rows(kit, column, places, count - 1, 1)
    var above = kit.ew(OP_SUB, sizes, bound)
    var below = kit.ew(OP_SCALE, above, scalar=-1.0)
    var gone = kit.ew(OP_GTS, below, scalar=0.0)
    var small = kit.ew(OP_MUL, r, gone)
    return kit.ew(OP_SUB, r, small)


# ---------------------------------------------------------------- singular vectors


def tn_signed(mut kit: LinKit, u: Int) raises -> Int:
    """u's columns, each with its largest entry positive."""
    var signs = kit.absmax_signs(u, True)
    return kit.ew(OP_MUL, u, signs)


def tn_first(mut kit: LinKit, m: Int, k: Int) raises -> Int:
    """The first k columns of m."""
    if k == kit.c(m):
        return m
    return mx_cols(kit, KitPair(m, -1), 0, k).re


def tn_eigen_last(mut kit: LinKit, gram: Int, k: Int) raises -> Int:
    """The eigenvectors of the k largest eigenvalues of a symmetric matrix, the largest one's first."""
    var wide = kit.r(gram)
    var vectors = 0
    _ = kit.eigh(gram, 1, vectors)
    var places = List[Int32](capacity=k)
    for c in range(k):  # small-loop(the rank)
        places.append(Int32(wide - 1 - c))  # (the values ascend)
    var last = ip_columns(kit, KitPair(vectors, -1), places, 0, k).re
    return tn_signed(kit, last)


def tn_range(mut kit: LinKit, w: Int, columns: Int, seed: UInt64, stream: Int, mut way: List[Int]) raises -> Int:
    """An orthonormal basis (wide, columns) of the range that the drawn columns find. `way`: what its adjoint reads (leading_back.mojo): the drawn
    numbers, of every round the two bases and their triangles, and the last triangle."""
    var y_drawn = ip_draws(kit, kit.r(w), columns, seed, TN_RANGE_STREAM + stream, IP_NORMAL)
    way.append(y_drawn)
    var y = kit.mm(w, y_drawn, ta=True)
    var r = 0
    for _ in range(TN_POWERS):  # driver-loop: over the rounds
        var q = fx_qr(kit, y, columns, columns, r)
        way.append(q)
        way.append(r)
        var z = kit.mm(w, q)
        var across = fx_qr(kit, z, columns, columns, r)
        way.append(across)
        way.append(r)
        y = kit.mm(w, across, ta=True)
    var base = fx_qr(kit, y, columns, columns, r)
    way.append(r)
    return base


def tn_right(mut kit: LinKit, w: Int, k: Int, svd: Int, seed: UInt64, stream: Int) raises -> Int:
    """The k leading right singular vectors of w (k at most its smaller extent) as `svd` names the way to them (module note); `stream`: of the
    numbers a range is drawn by."""
    var rest = kit.r(w)
    var wide = kit.c(w)
    var u = 0
    var s = 0
    var vt = 0
    if svd == TN_SYMEIG:
        var gram = kit.mm(w, w, ta=True)
        return tn_eigen_last(kit, gram, k)
    if svd == TN_RANDOMIZED:
        var columns = min(k + TN_OVER, min(rest, wide))
        var way = List[Int]()  # (names of the kit's own words, which nobody reads here)
        var base = tn_range(kit, w, columns, seed, stream, way)
        var small = kit.mm(w, base)
        _svd_own(kit, small, rest, columns, u, s, vt)
        var v = kit.mm(base, vt, tb=True)
        var first = tn_first(kit, v, k)
        return tn_signed(kit, first)
    _svd_own(kit, w, rest, wide, u, s, vt)
    var v = kit.transpose(vt)
    var some = tn_first(kit, v, k)
    return tn_signed(kit, some)


def tn_leading(mut kit: LinKit, x: Int, dims: List[Int], mode: Int, k: Int, svd: Int, seed: UInt64) raises -> Int:
    """The min(k, I, the others) leading left singular vectors of mode `mode`'s unfolding, (I, ..)."""
    var order = List[Int]()
    for j in range(len(dims)):  # small-loop(the tensor's axes)
        if j != mode:
            order.append(j)
    order.append(mode)
    var wide = dims[mode]
    var rest = kit.n(x) // wide
    var turned = tn_permuted(kit, x, dims, order, rest, wide)
    return tn_right(kit, turned, min(k, min(rest, wide)), svd, seed, mode)
