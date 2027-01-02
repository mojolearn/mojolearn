# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN INTERPOLATIVE DECOMPOSITION (lane w1236, 2026-12-31): A[:, idx[k:]] ~ A[:, idx[:k]] proj, k columns of an m x n matrix and the
others written in them; float32, or complex64, on the kit of the call's column, so the host and every GPU make the same words.

  which columns  the pivots of the column-pivoted QR (x_decomp/pivot_order.mojo), in their order: k of them, or as many as leave a
                 part longer than eps times the longest column. Of the matrix itself, or (rand, and every linear operator) of a
                 SKETCH, Y = W A with W of l rows of normal numbers, l a few more than k: A takes part in l products and the
                 pivoted QR in l rows. By eps, l doubles from IP_FIRST until the rank found is IP_OVER below it, each time by
                 rows added to Y. A sketch as large as A is not made: the matrix itself (an operator laid out) is read
  proj           the coefficients of LEAST SQUARES on A itself, whichever way the columns were found: A1 = Q R, proj =
                 R^-1 Q^H A2. (The usual randomized method reads them off the sketch. What that leaves is A2 - A1 X = E + A1 Z
                 with E = A2 - A1 proj and E^H A1 = 0, so |E| is never longer, a column's or the matrix' norm: a precision or a
                 bound that holds for X holds for proj.) Of an
                 operator Q^H A2 is k products with its transpose. Where the first t columns already hold the others to
                 float32's rounding (R[t, t] at most _FLOOR of R[0, 0]) the columns after them get 0
  svd            A1 P = (Q R) P with P = [I, proj] in A's column order, P^H = Q' R': the k x k matrix R R'^H = U S V^H has the
                 singular values, and Q U and Q' V are the vectors

THE DRAWS are the kit's counter-based normal numbers (x_decomp/cells.mojo `rand_cell`, Philox): number i of stream s of the seed,
on every column the same. Streams _SKETCH_STREAM + b for the rows that block b adds.

BOTH KINDS OF NUMBER are one body: a matrix is a `KitPair`, two kit matrices, the second absent when it is real.

CARE: once a call; the loops are over blocks of the sketch and a matrix's columns, one index each. State: none."""
from std.memory import unsafe_memcpy
from core.host_finite_scan import host_all_finite_f32
from core.neural_context import process_ctx
from decomposition.factor_fn_run import fx_qr
from decomposition.planar_kit import (
    KitPair, MxIntPtr, mx_above, mx_adjoint, mx_at, mx_cols, mx_keep, mx_lend, mx_mul, mx_qr, mx_rows, mx_solve, mx_svd,
)
from decomposition.tri_wave_run import Planar
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.linalg_fn_entry import _svd_own
from operators.device import OperatorDevice, OperatorDeviceOf
from operators.host_run import OperatorHost, OperatorHostOf
from operators.measure import operator_dense_device, operator_dense_host
from operators.steps import OperatorPlan, op_at
from operators.words import OperatorView
from usermodel.arith import ufp
from x_decomp.descriptor_schema import XD_DEV_RAND, XD_RAND
from x_decomp.linalg_ops_kit_run import I32_MAX, LinKit, OP_MUL

#: the rows a sketch has beyond the rank it is asked for or found to have
comptime IP_OVER = 8
#: the rows of the first sketch by a precision
comptime IP_FIRST = 16
comptime _SKETCH_STREAM = 120
#: `ip_draws`' kinds (x_decomp/cells.mojo `rand_cell`'s)
comptime IP_UNIFORM = 0
comptime IP_NORMAL = 1
#: four of float32's spacings at 1: what is left of a column that the ones before it hold
comptime _FLOOR = Float32(4.76837158203125e-07)
#: the largest float32 below 1: a precision below 1 that would round to 1 would leave even the longest column out
comptime _BELOW_ONE = Float64(0.999999940395355224609375)
#: `ip_order`'s eps of a caller that asks for a number of columns: no part is tested and none counted
comptime _BY_RANK = Float64(-1.0)
#: the most vectors of one product with an operator: a program's words are held once a vector
comptime _BLOCK = 256


def ip_refused(who: String, text: String) -> Error:
    return Error("ValueError: mojolearn.linalg.interpolative." + who + ": " + text)


# ---------------------------------------------------------------- what is decomposed


struct IpTimes[DEVICE: Bool](Movable):
    """The products of one operator (`turned`: of its transpose) with vectors that are the rows of a kit matrix, its matrices and
    programs laid out once. An operator of float64 numbers (lane S10e) is a kit's of binary64 ones."""
    var most: Int
    var takes: Int
    var answers: Int
    var on: List[OperatorDevice]  # one on a GPU's column, none on the host's
    var at: List[OperatorHost]
    var on_wide: List[OperatorDeviceOf[DType.uint64]]  # the same of float64 numbers, in the place of those
    var at_wide: List[OperatorHostOf[DType.uint64]]

    def __init__(out self, view: OperatorView, turned: Bool, vectors: Int, who: String) raises:
        self.most = min(max(vectors, 1), _BLOCK)
        self.on = List[OperatorDevice]()
        self.at = List[OperatorHost]()
        self.on_wide = List[OperatorDeviceOf[DType.uint64]]()
        self.at_wide = List[OperatorHostOf[DType.uint64]]()
        var plan = OperatorPlan(view, turned, self.most, who)
        self.takes = plan.cols
        self.answers = plan.rows
        comptime if Self.DEVICE:
            if plan.wide:
                self.on_wide.append(OperatorDeviceOf[DType.uint64](process_ctx[TD_CTX_SLOT](), plan^))
            else:
                self.on.append(OperatorDevice(process_ctx[TD_CTX_SLOT](), plan^))
        else:
            if plan.wide:
                self.at_wide.append(OperatorHostOf[DType.uint64](plan^))
            else:
                self.at.append(OperatorHost(plan^))

    def rows(mut self, mut kit: LinKit, x: Int) raises -> Int:
        """The k x answers products of the k x takes rows of x. Waits on a GPU."""
        var k = kit.r(x)
        var first = 0
        var item = 8 if kit.wide else 4
        comptime if Self.DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            var source = ctx.enqueue_create_buffer[DType.float32](k * self.takes * (item // 4))
            var answer = ctx.enqueue_create_buffer[DType.float32](k * self.answers * (item // 4))
            var from_ = Int(source.unsafe_ptr())
            var to = Int(answer.unsafe_ptr())
            kit.land(x, from_)
            while first < k:  # driver-loop: over the blocks of vectors
                var count = min(self.most, k - first)
                if kit.wide:
                    self.on_wide[0].apply(count, op_at[DType.uint64](from_ + 8 * first * self.takes),
                                          op_at[DType.uint64](to + 8 * first * self.answers))
                else:
                    self.on[0].apply(count, ufp(from_ + 4 * first * self.takes), ufp(to + 4 * first * self.answers))
                first += count
            var made = kit.lend(to, k, self.answers)
            _ = source^  # read by launches the lend's wait ended
            _ = answer^
            return made
        else:
            var made = kit.zeros(k, self.answers)
            var x_at = kit.addr(x)  # (both are the kit's words, which outlive this call)
            var made_at = kit.addr(made)
            while first < k:  # driver-loop: over the blocks of vectors
                var count = min(self.most, k - first)
                if kit.wide:
                    self.at_wide[0].apply(count, op_at[DType.uint64](x_at + 8 * first * self.takes),
                                          op_at[DType.uint64](made_at + 8 * first * self.answers))
                else:
                    self.at[0].apply(count, ufp(x_at + 4 * first * self.takes), ufp(made_at + 4 * first * self.answers))
                first += count
            return made


struct IpSource[DEVICE: Bool](Movable):
    """The m x n matrix of a call: `x` on the kit, or, until it is laid out (`x.re` -1), the operator `view[0]`."""
    var rows: Int
    var cols: Int
    var x: KitPair
    var view: List[OperatorView]
    var who: String

    def __init__(out self, rows: Int, cols: Int, var x: KitPair, who: String):
        self.rows = rows
        self.cols = cols
        self.x = x^
        self.view = List[OperatorView]()
        self.who = who.copy()

    def __init__(out self, view: OperatorView, who: String):
        self.rows = view.rows
        self.cols = view.cols
        self.x = KitPair(-1, -1)
        self.view = List[OperatorView]()
        self.view.append(view)
        self.who = who.copy()

    def laid(self) -> Bool:
        return self.x.re >= 0

    def lay(mut self, mut kit: LinKit) raises:
        """The operator's own matrix, from its products with the unit vectors."""
        comptime if Self.DEVICE:
            var made = operator_dense_device(process_ctx[TD_CTX_SLOT](), self.view[0], self.who)
            self.x.re = kit.lend(Int(made.unsafe_ptr()), self.rows, self.cols)
            _ = made^  # read by the copy the lend waited for
        else:
            var made = operator_dense_host(self.view[0], self.who)
            self.x.re = kit.zeros(self.rows, self.cols)
            swap(kit.stores[kit.matrices[self.x.re].store].words, made)
        _finite(kit, self.x.re, self.who)

    def sketched(mut self, mut kit: LinKit, rows: Int, seed: UInt64, block: Int) raises -> KitPair:
        """`rows` rows of W A, W's the normal numbers of the block's stream."""
        if rows > I32_MAX // max(self.rows, self.cols):
            raise ip_refused(self.who, "a sketch of " + String(rows) + " rows of a matrix of shape (" + String(self.rows) + ", "
                + String(self.cols) + ") passes 2^31 - 1 elements; ask for a smaller rank or a larger eps")
        var w = ip_normals(kit, rows, self.rows, seed, _SKETCH_STREAM + block)
        if self.laid():
            var made = mx_mul(kit, KitPair(w, -1), self.x)
            _finite(kit, made.re, self.who)
            if made.im >= 0:
                _finite(kit, made.im, self.who)
            return made^
        var turn = IpTimes[Self.DEVICE](self.view[0], True, rows, self.who)
        var made = turn.rows(kit, w)
        _finite(kit, made, self.who)
        return KitPair(made, -1)

    def columns(mut self, mut kit: LinKit, order: List[Int32], k: Int) raises -> KitPair:
        """A[:, order[:k]], k >= 1."""
        if self.laid():
            return ip_columns(kit, self.x, order, 0, k)
        var units = kit.zeros(k, self.cols)
        var p = kit.ptr(units)
        for i in range(k):  # small-loop(the columns chosen: one word each)
            p[unsafe_offset=i * self.cols + Int(order[i])] = Float32(1.0)
        var forward = IpTimes[Self.DEVICE](self.view[0], False, k, self.who)
        var made = forward.rows(kit, units)
        _finite(kit, made, self.who)
        return KitPair(kit.transpose(made), -1)

    def against(mut self, mut kit: LinKit, q: KitPair, order: List[Int32], k: Int) raises -> KitPair:
        """Q^H A[:, order[k:]], k < n."""
        if self.laid():
            var rest = ip_columns(kit, self.x, order, k, self.cols)
            return mx_mul(kit, q, rest, hx=True)
        var turn = IpTimes[Self.DEVICE](self.view[0], True, k, self.who)
        var whole = turn.rows(kit, kit.transpose(q.re))
        _finite(kit, whole, self.who)
        return ip_columns(kit, KitPair(whole, -1), order, k, self.cols)


# ---------------------------------------------------------------- steps on the kit


def _finite(mut kit: LinKit, x: Int, who: String) raises:
    """Refuses products that are no numbers: one scan where they lie."""
    var fine: Bool
    if kit.resident:
        fine = kit.finite(x)
    else:
        fine = host_all_finite_f32(kit.ptr(x), kit.n(x))
    if not fine:
        raise ip_refused(who, "the products with the matrix are not finite float32 numbers")


def ip_draws(mut kit: LinKit, rows: Int, cols: Int, seed: UInt64, stream: Int, kind: Int) raises -> Int:
    """rows x cols random numbers of `kind` (IP_UNIFORM in [0, 1), IP_NORMAL): numbers 0, 1, .. of the seed's stream, by rows."""
    var word = Int((seed ^ (seed >> 32)) & UInt64(0xFFFFFFFF))
    # (float32 numbers in both widths: a kit of binary64 ones holds the same ones, exactly)
    if kit.resident:
        var made = kit.device_output(rows, cols, narrow=True)
        _ = kit.dcall(XD_DEV_RAND, [kit.matrices[made].device, rows * cols, word, stream, kind])
        return kit.widened(made)
    var made = kit.index_zeros(rows, cols)
    var to = kit.addr(made)
    _ = kit.hcall(XD_RAND, [to], [rows * cols, word, stream, kind])
    return kit.widened(made)


def ip_normals(mut kit: LinKit, rows: Int, cols: Int, seed: UInt64, stream: Int) raises -> Int:
    """rows x cols normal numbers (`ip_draws`)."""
    return ip_draws(kit, rows, cols, seed, stream, IP_NORMAL)


def ip_index(mut kit: LinKit, places: List[Int32], first: Int, stop: Int) raises -> Int:
    """places[first .. stop - 1] as the kit's index row; the entry has refused 2^24 of them."""
    var row = kit.index_zeros(1, stop - first)
    var p = kit.ptr(row)
    for i in range(stop - first):  # small-loop(one index a column)
        p[unsafe_offset=i] = Float32(places[first + i])
    return row


def ip_columns(mut kit: LinKit, x: KitPair, places: List[Int32], first: Int, stop: Int) raises -> KitPair:
    """The columns places[first .. stop - 1] of x, at least one."""
    var row = ip_index(kit, places, first, stop)
    var re = kit.take_cols_m(x.re, row, stop - first)
    return KitPair(re, kit.take_cols_m(x.im, row, stop - first) if x.im >= 0 else -1)


def ip_rows(mut kit: LinKit, x: KitPair, first: Int, stop: Int) raises -> KitPair:
    """Rows first .. stop - 1 of x."""
    return KitPair(mx_rows(kit, x.re, first, stop), mx_rows(kit, x.im, first, stop) if x.im >= 0 else -1)


def ip_order(mut kit: LinKit, x: KitPair, steps: Int, eps: Float64, mut taken: Int) raises -> List[Int32]:
    """x's columns as the pivoted QR takes them, at most `steps`, and how many it took before a part of eps the longest column was
    left (_BY_RANK: untested, `taken` 0; x_decomp/pivot_order.mojo, which reads a complex matrix as pairs)."""
    var part = min(eps, _BELOW_ONE)
    if x.im < 0:
        return kit.pivot_order_upto(x.re, 1, steps, part, taken)
    return kit.pivot_order_upto(ip_pairs(kit, x), 2, steps, part, taken)


def ip_pairs(mut kit: LinKit, x: KitPair) raises -> Int:
    """x as the rows x (2 cols) matrix of its (re, im) pairs."""
    var rows = kit.r(x.re)
    var cols = kit.c(x.re)
    var im = x.im if x.im >= 0 else kit.zeros(rows, cols)
    var first = kit.reshape(x.re, rows * cols, 1)
    var second = kit.reshape(im, rows * cols, 1)
    var both = kit.hstack2(first, second)
    return kit.reshape(both, rows, 2 * cols)


def ip_qr[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, mut r: KitPair, mut held: List[Planar]) raises -> KitPair:
    """x = Q R of an x with no fewer rows than columns, both economic, R's diagonal real and not negative: linalg.qr's factors.
    `held` keeps the words the kit reads in place."""
    var k = kit.c(x.re)
    if x.im < 0:
        var upper = 0
        var q = fx_qr(kit, x.re, k, k, upper)
        r = KitPair(upper, -1)
        return KitPair(q, -1)
    if kit.wide:
        raise Error("NotImplementedError: mojolearn: the QR factorization of a complex matrix works in float32")
    var whole = mx_keep(kit, x, whole=True)
    var qp = Planar(0, 0, False)
    var rp = Planar(0, 0, False)
    mx_qr[DEVICE](a, whole, k, qp, rp)
    held.append(qp^)
    held.append(rp^)
    r = mx_lend(kit, held[len(held) - 1])
    return mx_lend(kit, held[len(held) - 2])


def ip_svd[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, x: KitPair, mut s: Int, mut vh: KitPair, mut held: List[Planar]) raises -> KitPair:
    """x = U diag(s) Vh, thin, U answered: linalg.svd's own route for a real x, before its sign rule, the complex one for another. s is a
    row (1, k), descending, whose words the host holds where x is complex. `held` keeps the words the kit reads in place."""
    if x.im < 0:
        var left = 0
        var right = 0
        _svd_own(kit, x.re, kit.r(x.re), kit.c(x.re), left, s, right)
        vh = KitPair(right, -1)
        return KitPair(left, -1)
    if kit.wide:
        raise Error("NotImplementedError: mojolearn: the singular value decomposition of a complex matrix works in float32")
    var whole = mx_keep(kit, x, whole=True)
    var left = Planar(0, 0, False)
    var right = Planar(0, 0, False)
    var values = List[Float32]()
    mx_svd[DEVICE](a, whole, left, values, right)
    var k = min(kit.r(x.re), kit.c(x.re))
    s = kit.zeros(1, k)
    unsafe_memcpy(dest=kit.ptr(s), src=mx_at(values), count=k)
    _ = len(values)  # read through its address by the copy above
    held.append(left^)
    held.append(right^)
    vh = mx_lend(kit, held[len(held) - 1])
    return mx_lend(kit, held[len(held) - 2])


def _coefficients(mut kit: LinKit, r: KitPair, c: KitPair, k: Int, who: String) raises -> KitPair:
    """R^-1 C, k rows; of the leading t x t triangle alone, zeros below, where R[t, t] is at most _FLOOR of R[0, 0] (module
    note). R's diagonal, k words, comes to the host."""
    var width = kit.c(c.re)
    var diagonal = kit.strided(r.re, k, k + 1, 0)
    var d = kit.ptr(diagonal)
    var t = 0
    while t < k and d[unsafe_offset=t] > _FLOOR * d[unsafe_offset=0]:  # small-loop(R's diagonal)
        t += 1
    if t == 0:
        return KitPair(kit.zeros(k, width), -1)
    var singular = False
    if t == k:
        var y = mx_solve(kit, r, c, singular)
        if singular:
            raise ip_refused(who, "the columns chosen are dependent")
        return y^
    var top = ip_rows(kit, r, 0, t)
    var corner = mx_cols(kit, top, 0, t)
    var right = ip_rows(kit, c, 0, t)
    var y = mx_solve(kit, corner, right, singular)
    if singular:
        raise ip_refused(who, "the columns chosen are dependent")
    var none = KitPair(kit.zeros(k - t, width), -1)
    return mx_above(kit, y, none)


# ---------------------------------------------------------------- the columns


def ip_chosen[DEVICE: Bool](mut kit: LinKit, mut src: IpSource[DEVICE], eps: Float64, rank: Int, rand: Bool, seed: UInt64,
                            mut k: Int) raises -> List[Int32]:
    """The n columns, the k chosen first: `rank` of them, or (rank below 0) as many as eps asks for (module note)."""
    var small = min(src.rows, src.cols)
    var taken = 0
    if rand or not src.laid():
        if rank >= 0:
            if rank + IP_OVER < small:
                var y = src.sketched(kit, rank + IP_OVER, seed, 0)
                k = rank
                return ip_order(kit, y, rank, _BY_RANK, taken)
        else:
            var y = KitPair(-1, -1)
            var have = 0
            var rows = IP_FIRST
            var block = 0
            while rows < small:  # driver-loop: over the sketch's sizes, each twice the one before
                var more = src.sketched(kit, rows - have, seed, block)
                if have == 0:
                    y = more^
                else:
                    y = mx_above(kit, y, more)
                have = rows
                var order = ip_order(kit, y, rows, eps, taken)
                if taken <= rows - IP_OVER:
                    k = taken
                    return order^
                rows *= 2
                block += 1
    if not src.laid():
        src.lay(kit)
    var order = ip_order(kit, src.x, rank if rank >= 0 else small, eps if rank < 0 else _BY_RANK, taken)
    k = rank if rank >= 0 else taken
    return order^


struct IpFound(Movable):
    """A decomposition: the columns in their order, the first k of them factored as Q R, and the others' coefficients (`proj`,
    k x (n - k); absent, -1, where k is 0 or n)."""
    var k: Int
    var order: List[Int32]
    var q: KitPair
    var r: KitPair
    var proj: KitPair

    def __init__(out self, k: Int, var order: List[Int32]):
        self.k = k
        self.order = order^
        self.q = KitPair(-1, -1)
        self.r = KitPair(-1, -1)
        self.proj = KitPair(-1, -1)


def ip_decomposed[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, mut src: IpSource[DEVICE], eps: Float64, rank: Int, rand: Bool,
                                seed: UInt64, mut held: List[Planar]) raises -> IpFound:
    """The decomposition of `src` (module note)."""
    var k = 0
    var order = ip_chosen[DEVICE](kit, src, eps, rank, rand, seed, k)
    var found = IpFound(k, order^)
    if k == 0:
        return found^
    var skeleton = src.columns(kit, found.order, k)
    var r = KitPair(-1, -1)
    found.q = ip_qr[DEVICE](a, kit, skeleton, r, held)
    found.r = r^
    if k < src.cols:
        var c = src.against(kit, found.q, found.order, k)
        found.proj = _coefficients(kit, found.r, c, k, src.who)
    return found^


# ---------------------------------------------------------------- the singular values


struct IpFactors(Movable):
    """U (m x k), S (1 x k, descending) and V (n x k) on the kit."""
    var u: KitPair
    var s: Int
    var v: KitPair

    def __init__(out self, var u: KitPair, s: Int, var v: KitPair):
        self.u = u^
        self.s = s
        self.v = v^


def ip_factors[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, found: IpFound, n: Int, mut held: List[Planar]) raises -> IpFactors:
    """The singular value decomposition of A1 [I, proj], its columns where `found.order` puts them; k >= 1 (module note). A real
    U's columns have their largest entry positive, linalg.svd's rule, and V's go with them."""
    var k = found.k
    var line = KitPair(kit.eye(k, k), -1)
    if found.proj.re >= 0:
        var below = mx_adjoint(kit, found.proj)
        line = mx_above(kit, line, below)
    var rp = KitPair(-1, -1)
    var qp = ip_qr[DEVICE](a, kit, line, rp, held)
    var core = mx_mul(kit, found.r, rp, hy=True)
    var s = 0
    var vh = KitPair(-1, -1)
    var u = ip_svd[DEVICE](a, kit, core, s, vh, held)
    var big = mx_mul(kit, found.q, u)
    var turned = mx_mul(kit, qp, vh, hy=True)
    if big.im < 0 and turned.im < 0:
        var signs = kit.absmax_signs(big.re, True)
        big.re = kit.ew(OP_MUL, big.re, signs)
        turned.re = kit.ew(OP_MUL, turned.re, signs)
    # row t of `turned` is column order[t] of the matrix
    var back = ip_inverse(found.order)
    var row = ip_index(kit, back, 0, n)
    var re = kit.take_rows(turned.re, row)
    var im = kit.take_rows(turned.im, row) if turned.im >= 0 else -1
    return IpFactors(big^, s, KitPair(re, im))


def ip_inverse(order: List[Int32]) -> List[Int32]:
    """Where each column stands in `order`, a permutation."""
    var back = List[Int32](length=len(order), fill=Int32(0))
    for t in range(len(order)):  # small-loop(one index a column)
        back[Int(order[t])] = Int32(t)
    return back^
