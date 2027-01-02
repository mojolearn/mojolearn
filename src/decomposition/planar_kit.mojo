# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COMPLEX MATRICES ON THE KIT (lane w746, 2026-12-23): what the matrix functions (decomposition/matfun_run.mojo) and the
matrix equations (decomposition/mateq_run.mojo) share around their triangular recurrences: the complex Schur form of one
real matrix as real and imaginary parts, a complex product as the kit's real products (x_decomp/linalg_ops_kit_run.mojo:
the same words on every column), and the fields of the answers.

BETWEEN TWO STEPS OF A GPU RUN A MATRIX STAYS ON THE DEVICE (lane w924a; `Planar.there`): `mx_keep` leaves a matrix of the kit
there for the next step, `mx_lend` reads it, and `mx_end` ends a call with it: on the device when the call was lent an array,
else on the host. What a run brings home is what the host decides by, and its body says which words those are.

CARE: once per matrix or per product; a complex matrix's parts and pairs are laid out on the call's column (lane w778), and
the host's loops over elements are the CPU library's. An imaginary part that is absent (`im` below 0, or no words) costs no product. No state."""
from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer
from core.device_lent import LentAnswers, device_view, lent_marks
from core.fn_entry_kit import FnResult, FN_C128, FN_C64, FN_F32, FN_F64
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.result_array import result_shaped
from core.result_store import ResultArray
from decomposition.cplx_run import cx_form, cx_qr, cx_qr_there, cx_svd, cx_svd_there
from decomposition.eig_general_run import GeRun, ge_run_device, ge_run_host
from decomposition.schur_order_cells import SO_NONE
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.linalg_fn_entry import LINALG_FN_CALL, LINALG_FN_RESULTS, _kit, _lent_call
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, LinKit, OP_ABS, OP_ADD, OP_SCALE, OP_SUB

comptime MxIntPtr = MutPointer[Int, MutUntrackedOrigin]
comptime MxF32Ptr = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def mx_at(words: List[Float32]) -> MxF32Ptr:
    """The words of a list the caller names again after the last use of the pointer."""
    return MxF32Ptr(unsafe_from_address=Int(words.unsafe_ptr()))


@fieldwise_init
struct KitPair(Copyable, Movable):
    """A complex matrix as two kit matrices; `im` -1: real."""
    var re: Int
    var im: Int


def mx_parts(a: MxIntPtr, address: Int, rows: Int, cols: Int, there: Bool = False) raises -> Planar:
    """The rows x cols complex64 matrix at `address` (there: device memory), its parts apart: on a GPU library the pairs'
    cells x 2 matrix turned by the kit, whose two rows are the two parts, one behind the other, left on the device."""
    var cells = rows * cols
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var kit = _kit(a)
        if kit.resident and cells > 0:
            var made = planar_on(process_ctx[TD_CTX_SLOT](), rows, cols, True, False)
            try:
                var turned = kit.transpose(mx_on(kit, address, cells, 2, there))
                kit.land(turned, made.at(0))
            finally:
                kit.close()
            return made^
    var p = Planar(rows, cols, True)
    var src = MxF32Ptr(unsafe_from_address=address)
    var re = mx_at(p.re)
    var im = mx_at(p.im)

    def row(r: Int) {imm src, imm re, imm im, imm cols}:
        for t in range(r * cols, (r + 1) * cols):  # parallel: this task's row
            re.unsafe_store(t, src.unsafe_load(2 * t))
            im.unsafe_store(t, src.unsafe_load(2 * t + 1))

    host_parallelize(row, rows, 2 * rows * cols)
    return p^


def mx_pairs_on(mut kit: LinKit, p: Planar) raises -> Int:
    """p's words as the cells x 2 matrix of its (re, im) pairs on a GPU library's kit."""
    var cells = p.rows * p.cols
    var first = mx_on(kit, p.at(0), cells, 1, p.on_device())
    var second = mx_on(kit, p.at(1), cells, 1, p.on_device()) if p.is_complex() else kit.zeros(cells, 1)
    return kit.hstack2(first, second)


def mx_pairs(a: MxIntPtr, p: Planar, dst: MxF32Ptr) raises:
    """p as complex64 words at dst (an absent imaginary part: zeros): on a GPU library its two parts set side by side as
    columns by the kit."""
    var cells = p.rows * p.cols
    var kit = _kit(a)
    if kit.resident and cells > 0:
        try:
            var both = mx_pairs_on(kit, p)
            unsafe_memcpy(dest=dst, src=kit.ptr(both), count=2 * cells)
            _ = len(p.re)  # lent to the kit above
        finally:
            kit.close()
        return
    var re = mx_at(p.re)
    var im = mx_at(p.im)
    var has = p.is_complex()
    var cols = p.cols

    def row(r: Int) {imm dst, imm re, imm im, imm has, imm cols}:
        for t in range(r * cols, (r + 1) * cols):  # parallel: this task's row
            dst.unsafe_store(2 * t, re.unsafe_load(t))
            dst.unsafe_store(2 * t + 1, im.unsafe_load(t) if has else Float32(0.0))

    host_parallelize(row, p.rows, 2 * p.rows * cols)


def mx_schur[DEVICE: Bool](src: Int, there: Bool, n: Int, mut t: Planar, mut z: Planar) raises:
    """A = Z T Z^H, T upper triangular, of the finite real n x n matrix at `src` (linalg.schur's own run,
    decomposition/eig_general_run.mojo, with output='complex'). there: the matrix lies on the device. On a GPU T and Z are
    left there."""
    var run = GeRun()
    run.nb = 1
    run.n = n
    run.a = src
    run.schur = True
    run.wantt = True
    run.wantz = True
    run.complex = True
    var fields = FnResult(List[String](), List[Int]())  # the parts are written where they belong
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        t = planar_on(ctx, n, n, True, False)
        z = planar_on(ctx, n, n, True, False)
        run.wholes.append(t.there[2].copy())
        run.wholes.append(z.there[2].copy())
        run.there = 1 if there else 0
        ge_run_device(run, fields)
    else:
        t = Planar(n, n, True)
        z = Planar(n, n, True)
        run.parts.append(mx_at(t.re))
        run.parts.append(mx_at(t.im))
        run.parts.append(mx_at(z.re))
        run.parts.append(mx_at(z.im))
        ge_run_host(run, fields)
        _ = len(t.re)  # written through their addresses above
        _ = len(z.re)


@always_inline
def mx_schur_of[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, there: Bool, n: Int, mut t: Planar,
                                           mut z: Planar) raises:
    """`mx_schur` of the finite n x n matrix at `src`: float32 words, or (PAIRS) complex64 ones, whose Schur form is the
    complex iteration's own (decomposition/cplx_run.mojo)."""
    comptime if PAIRS:
        var form = cx_form[False, DEVICE](src, 0, n, SO_NONE, True, there)
        comptime if DEVICE:
            t = mx_split_there(a, form.there[0], n, n)
            z = mx_split_there(a, form.there[1], n, n)
        else:
            t = mx_split(a, form.s, n, n)
            z = mx_split(a, form.z, n, n)
    else:
        mx_schur[DEVICE](src, there, n, t, z)


@always_inline
def mx_operand[PAIRS: Bool](mut kit: LinKit, address: Int, rows: Int, cols: Int, there: Bool = False) raises -> KitPair:
    """The rows x cols matrix at `address` (`there`: on the device) on the kit: float32 words read in place, or (PAIRS) the
    two parts of complex64 ones, taken apart by the kit."""
    comptime if PAIRS:
        var apart = kit.transpose(mx_on(kit, address, rows * cols, 2, there))
        var first = kit.index_zeros(1, 1)
        var second = kit.index_zeros(1, 1)
        kit.put(second, 0, 1.0)
        var re = kit.take_rows(apart, first)
        var im = kit.take_rows(apart, second)
        return KitPair(kit.reshape(re, rows, cols), kit.reshape(im, rows, cols))
    else:
        return KitPair(mx_on(kit, address, rows, cols, there), -1)


# ---------------------------------------------------------------- complex operands (lane w797)


def mx_split_there(a: MxIntPtr, pairs: DeviceBuffer[DType.float32], rows: Int, cols: Int) raises -> Planar:
    """`mx_split` of pairs on the device, the parts left there: the pairs' cells x 2 matrix turned by the kit, whose two rows
    are the two parts, one behind the other."""
    var p = planar_on(process_ctx[TD_CTX_SLOT](), rows, cols, True, False)
    var kit = _kit(a)
    try:
        var turned = kit.transpose(kit.lend(Int(pairs.unsafe_ptr()), rows * cols, 2))
        kit.land(turned, p.at(0))
    finally:
        kit.close()
    return p^


def mx_split(a: MxIntPtr, words: List[Float32], rows: Int, cols: Int) raises -> Planar:
    """The matrix of (re, im) pairs in `words`, its parts apart."""
    var p = mx_parts(a, Int(words.unsafe_ptr()), rows, cols)
    _ = len(words)  # read through its address above
    return p^


def mx_joined(a: MxIntPtr, p: Planar) raises -> List[Float32]:
    """p as (re, im) pairs: a request of decomposition/cplx_run.mojo."""
    var words = List[Float32](unsafe_uninit_length=max(2 * p.rows * p.cols, 1))
    mx_pairs(a, p, mx_at(words))
    return words^


def mx_joined_there(a: MxIntPtr, p: Planar) raises -> DeviceBuffer[DType.float32]:
    """`mx_joined` on the device, for a run that reads its pairs there; p of an element or more, wherever it lies."""
    var made = process_ctx[TD_CTX_SLOT]().enqueue_create_buffer[DType.float32](2 * p.rows * p.cols)
    var kit = _kit(a)
    try:
        var both = mx_pairs_on(kit, p)
        kit.land(both, Int(made.unsafe_ptr()))
        _ = len(p.re)  # lent to the kit above
    finally:
        kit.close()
    return made^


def mx_load(a: MxIntPtr, address: Int, rows: Int, cols: Int, pairs: Bool) raises -> Planar:
    """The rows x cols matrix at `address`, float32 words or (pairs) complex64 ones."""
    if pairs:
        return mx_parts(a, address, rows, cols)
    var p = Planar(rows, cols, False)
    if rows * cols > 0:
        unsafe_memcpy(dest=mx_at(p.re), src=MxF32Ptr(unsafe_from_address=address), count=rows * cols)
    return p^


def mx_filled(var p: Planar) -> Planar:
    """p with an imaginary part, zeros when it had none."""
    if not p.is_complex():
        p.im = List[Float32](length=p.rows * p.cols * (2 if p.wide else 1), fill=Float32(0.0))
    return p^


def mx_ew(mut kit: LinKit, op: Int, x: KitPair, y: KitPair) raises -> KitPair:
    """x + y (OP_ADD) or x - y (OP_SUB)."""
    var im = x.im
    if x.im >= 0 and y.im >= 0:
        im = kit.ew(op, x.im, y.im)
    elif y.im >= 0:
        im = kit.ew(OP_SCALE, y.im, scalar=-1.0) if op == OP_SUB else y.im
    return KitPair(kit.ew(op, x.re, y.re), im)


def mx_scaled(mut kit: LinKit, x: KitPair, by: Float64) raises -> KitPair:
    """by x, `by` real."""
    return KitPair(kit.ew(OP_SCALE, x.re, scalar=by), kit.ew(OP_SCALE, x.im, scalar=by) if x.im >= 0 else -1)


def mx_adjoint(mut kit: LinKit, x: KitPair) raises -> KitPair:
    """x^H."""
    var im = -1
    if x.im >= 0:
        im = kit.ew(OP_SCALE, kit.transpose(x.im), scalar=-1.0)
    return KitPair(kit.transpose(x.re), im)


def mx_beside(mut kit: LinKit, x: KitPair, y: KitPair) raises -> KitPair:
    """[x, y]."""
    var re = kit.hstack2(x.re, y.re)
    if x.im < 0 and y.im < 0:
        return KitPair(re, -1)
    var one = x.im if x.im >= 0 else kit.zeros(kit.r(x.re), kit.c(x.re))
    var two = y.im if y.im >= 0 else kit.zeros(kit.r(y.re), kit.c(y.re))
    return KitPair(re, kit.hstack2(one, two))


def mx_cols(mut kit: LinKit, x: KitPair, start: Int, stop: Int) raises -> KitPair:
    """Columns start .. stop - 1 of x, gathered on the device of a GPU library (a lent matrix goes up first)."""
    if kit.resident:
        _ = kit.device(x.re)
        if x.im >= 0:
            _ = kit.device(x.im)
    return KitPair(kit.take_cols(x.re, start, stop), kit.take_cols(x.im, start, stop) if x.im >= 0 else -1)


def mx_over(mut kit: LinKit, top: Int, low: Int) raises -> Int:
    """The real matrix top above the real matrix low: their words, row major, one run after the other."""
    var rows = kit.r(top) + kit.r(low)
    var cols = kit.c(top)
    var one = kit.reshape(top, 1, kit.n(top))
    var two = kit.reshape(low, 1, kit.n(low))
    var both = kit.hstack2(one, two)
    return kit.reshape(both, rows, cols)


def mx_above(mut kit: LinKit, x: KitPair, y: KitPair) raises -> KitPair:
    """x above y."""
    var re = mx_over(kit, x.re, y.re)
    if x.im < 0 and y.im < 0:
        return KitPair(re, -1)
    var one = x.im if x.im >= 0 else kit.zeros(kit.r(x.re), kit.c(x.re))
    var two = y.im if y.im >= 0 else kit.zeros(kit.r(y.re), kit.c(y.re))
    return KitPair(re, mx_over(kit, one, two))


def mx_blocks(mut kit: LinKit, b0: Int, b1: Int, b2: Int, b3: Int, items: Int, n: Int) raises -> Int:
    """The stack of matrices [[b0, b1], [b2, b3]] of order 2 n, one above the other: each argument is a stack of `items` n x n
    matrices (items at most `mx_stack_most(2 n)`)."""
    var above = kit.hstack2(b0, b1)
    var below = kit.hstack2(b2, b3)
    var parts = mx_over(kit, above, below)
    if items == 1:
        return parts
    var side = 2 * n
    var place = kit.index_zeros(1, items * side)
    var p = kit.ptr(place)
    for t in range(items * side):  # small-loop(a row's index)
        var item = t // side
        var r = t - item * side
        p[unsafe_offset=t] = Float32(item * n + r if r < n else (items + item) * n + r - n)
    return kit.take_rows(parts, place)


def mx_rows(mut kit: LinKit, x: Int, start: Int, stop: Int) raises -> Int:
    """Rows start .. stop - 1 of x: gathered on the device from a matrix that lies there, else x's own words, which are one
    run."""
    if start == 0 and stop == kit.r(x):
        return x
    if not kit.on_device(x):
        var wide = kit.matrices[x].wide
        var run = kit.borrow(kit.addr(x) + start * kit.c(x) * (8 if wide else 4), stop - start, kit.c(x))
        kit.matrices[run].wide = wide  # (a list of indices is float32 in a kit of binary64 numbers)
        return run
    var index = kit.index_zeros(1, stop - start)
    var p = kit.ptr(index)
    for k in range(stop - start):  # small-loop(a row's index)
        p[unsafe_offset=k] = Float32(start + k)
    return kit.take_rows(x, index)


def mx_stack_block(mut kit: LinKit, whole: Int, items: Int, side: Int, row: Int, col: Int, n: Int) raises -> Int:
    """The n x n block at (row, col) of each of the `items` side x side matrices that lie one above the other in the kit matrix
    `whole`. More than one matrix: side^2 and items n below 2^24 (`mx_stack_most`)."""
    if items == 1:
        return mx_cols(kit, KitPair(mx_rows(kit, whole, row, row + n), -1), col, col + n).re
    var flat = kit.reshape(whole, items, side * side)
    var rows = mx_cols(kit, KitPair(flat, -1), row * side, (row + n) * side)
    var lines = kit.reshape(rows.re, items * n, side)
    return kit.take_cols(lines, col, col + n)


def mx_stack_most(side: Int) -> Int:
    """How many matrices of order `side` one call of the block functions takes: the kit's moves name rows and columns by exact
    float32 numbers."""
    if side * side >= F32_INDEX_MAX:
        return 1
    return max((F32_INDEX_MAX - 1) // (2 * side), 1)


def mx_put(mut kit: LinKit, m: Int, at: Int, there: Bool) raises:
    """The kit matrix m as the words at address `at` (there: device memory): one copy."""
    if there:
        kit.land(m, at)
    else:
        unsafe_memcpy(dest=MxF32Ptr(unsafe_from_address=at), src=MxF32Ptr(unsafe_from_address=kit.addr(m)), count=kit.words(m))


struct StackOut(Movable):
    """The float32 words of a stack's answers, which a run writes (`put`). A field of the call (`name`; `pairs`: a complex64
    one): device memory when the call was lent an array, else the field's own host bytes, which `end` hands over. Or words for
    the run's next step: device memory in a GPU library, else host words, alive as long as this value.
    wide (lane S10e): a field of float64 or complex128 numbers, for a kit of them."""
    var at: Int
    var there: Bool
    var pairs: Bool  # a complex64 field: its words are (re, im) pairs, two a number
    var wide: Bool
    var name: String
    var shape: List[Int]
    var data: List[UInt8]
    var rooms: LentAnswers

    def __init__(out self, count: Int) raises:
        """`count` words for the run's next step."""
        self.at = 0
        self.pairs = False
        self.wide = False
        self.name = String("")
        self.shape = List[Int]()
        self.data = List[UInt8]()
        self.rooms = LentAnswers(True)
        self.there = not MEMBER_ROUTE_COLUMN_HOST
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.data = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
            self.at = Int(self.data.unsafe_ptr())
        else:
            self.at = self.rooms.room(count)

    def __init__(out self, a: MxIntPtr, var name: String, shape: List[Int], pairs: Bool = False, wide: Bool = False) raises:
        self.pairs = pairs
        self.wide = wide
        var item = 8 if wide else 4
        var count = 2 if pairs else 1
        for k in range(len(shape)):  # small-loop(the field's axes)
            count *= shape[k]
        self.at = 0
        self.rooms = LentAnswers(False)
        self.there = a[unsafe_offset=LINALG_FN_CALL] != 0 and count > 0
        self.shape = shape.copy()
        self.data = List[UInt8]()
        if self.there:
            self.name = String("")
            if pairs or wide:
                comptime if not MEMBER_ROUTE_COLUMN_HOST:
                    self.at = _lent_call(a)[].made.make(name^, self.dtype(), shape, item * count, len(_mx_results(a)[]))
            else:
                self.at = _lent_call(a)[].make(_mx_results(a)[], name^, shape)
        else:
            self.name = name^
            self.data = List[UInt8](unsafe_uninit_length=max(count * item, 8))
            self.at = Int(self.data.unsafe_ptr())

    def dtype(self) -> Int:
        if self.wide:
            return FN_C128 if self.pairs else FN_F64
        return FN_C64 if self.pairs else FN_F32

    def put(self, mut kit: LinKit, m: Int, offset: Int) raises:
        """The kit matrix m as the field's words from `offset` on: one copy."""
        mx_put(kit, m, self.at + (8 if self.wide else 4) * offset, self.there)

    def end(mut self, a: MxIntPtr) raises:
        """The field, once every word is written. (One on the device is the call's from the start.)"""
        if self.there:
            return
        var data = List[UInt8]()
        swap(data, self.data)
        _mx_results(a)[].append(result_shaped(self.name.copy(), self.dtype(), self.shape, data^))

    def keep(self):
        """Named after the last read of the words."""
        pass


def mx_gathered(mut kit: LinKit, addresses: List[Int], first: Int, count: Int, n: Int) raises -> Int:
    """The n x n float32 matrices at device addresses[first .. first + count - 1], which lie in one stack in any order and
    any number of times (a broadcast), one above the other: the stack lent to the kit once and one gather of its rows."""
    var bytes = n * n * 4
    var low = addresses[first]
    var high = low
    for k in range(count):  # small-loop(one address a matrix)
        low = min(low, addresses[first + k])
        high = max(high, addresses[first + k])
    var whole = kit.lend(low, ((high - low) // bytes + 1) * n, n)
    var index = kit.zeros(1, count * n)
    var p = kit.ptr(index)
    for k in range(count):  # small-loop(a row's index)
        var start = (addresses[first + k] - low) // bytes * n
        for r in range(n):
            p[unsafe_offset=k * n + r] = Float32(start + r)
    return kit.take_rows(whole, index)


@always_inline
def _mx_results(a: MxIntPtr) -> MutPointer[List[ResultArray], MutUntrackedOrigin]:
    return MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=LINALG_FN_RESULTS])


def mx_real_form(mut kit: LinKit, x: KitPair) raises -> Int:
    """[[X, -Y], [Y, X]] of X + i Y: the same linear map on (re, im). Sums, products, inverses and functions of a matrix are
    the ones of the complex matrix, in this form."""
    var y = x.im if x.im >= 0 else kit.zeros(kit.r(x.re), kit.c(x.re))
    var turned = kit.ew(OP_SCALE, y, scalar=-1.0)
    var top = kit.hstack2(x.re, turned)
    var low = kit.hstack2(y, x.re)
    return mx_over(kit, top, low)


def mx_solve(mut kit: LinKit, lhs: KitPair, rhs: KitPair, mut singular: Bool) raises -> KitPair:
    """X with lhs X = rhs by the kit's LU: of a complex lhs, the real system of order 2 n of its real form."""
    if lhs.im < 0:
        var re = kit.gesv(lhs.re, rhs.re, singular)
        if rhs.im < 0 or singular:
            return KitPair(re, -1)
        return KitPair(re, kit.gesv(lhs.re, rhs.im, singular))
    var n = kit.r(lhs.re)
    var form = mx_real_form(kit, lhs)
    var low = rhs.im if rhs.im >= 0 else kit.zeros(n, kit.c(rhs.re))
    var right = mx_over(kit, rhs.re, low)
    var made = kit.gesv(form, right, singular)
    var turned = kit.transpose(made)
    var re = kit.take_cols(turned, 0, n)
    var im = kit.take_cols(turned, n, 2 * n)
    return KitPair(kit.transpose(re), kit.transpose(im))


def mx_real_put(a: MxIntPtr, address: Int, there: Bool, n: Int, out_forms: StackOut, item: Int) raises:
    """`mx_real_form` of the complex64 n x n matrix at `address` (there: on the device) as matrix `item` of the stack
    `out_forms`, words of the run's own."""
    var kit = _kit(a)
    try:
        var form = mx_real_form(kit, mx_operand[True](kit, address, n, n, there))
        out_forms.put(kit, form, item * 4 * n * n)
    finally:
        kit.close()


def mx_from_real(a: MxIntPtr, words: Int, there: Bool, rows: Int, cols: Int) raises -> Planar:
    """X + i Y of its real form (2 rows x 2 cols words at address `words`; there: on the device, where the answer then
    stays): the first block column."""
    var kit = _kit(a)
    try:
        var whole = mx_on(kit, words, 2 * rows, 2 * cols, there)
        var half = mx_cols(kit, KitPair(whole, -1), 0, cols)
        # (the real part's rows lie before the imaginary part's: two runs of words)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if there:
                var made = planar_on(process_ctx[TD_CTX_SLOT](), rows, cols, True, False)
                kit.land(half.re, made.at(0))
                return made^
        var p = Planar(rows, cols, True)
        var src = kit.ptr(half.re)
        unsafe_memcpy(dest=mx_at(p.re), src=src, count=rows * cols)
        unsafe_memcpy(dest=mx_at(p.im), src=src.unsafe_offset(rows * cols), count=rows * cols)
        return p^
    finally:
        kit.close()


def mx_qr[DEVICE: Bool](a: MxIntPtr, x: Planar, q_cols: Int, mut q: Planar, mut r: Planar) raises:
    """x = q r with q unitary (q_cols columns, at least min(rows, cols)) and r (min(rows, cols) rows) with a real diagonal
    that is not negative: linalg.qr's rule for a complex matrix. On a GPU the two are left on the device."""
    comptime if DEVICE:
        var pairs = mx_joined_there(a, x)
        var made = cx_qr_there(Int(pairs.unsafe_ptr()), x.rows, x.cols, q_cols)
        _ = pairs^  # read by the run, which has waited
        q = mx_split_there(a, made[0], x.rows, q_cols)
        r = mx_split_there(a, made[1], min(x.rows, x.cols), x.cols)
    else:
        var qw = List[Float32]()
        var rw = List[Float32]()
        cx_qr(mx_joined(a, x), x.rows, x.cols, q_cols, qw, rw)
        q = mx_split(a, qw, x.rows, q_cols)
        r = mx_split(a, rw, min(x.rows, x.cols), x.cols)


def _svd_tall[DEVICE: Bool](a: MxIntPtr, x: Planar, mut u: Planar, mut s: List[Float32], mut vh: Planar) raises:
    """`mx_svd` of an x with no fewer rows than columns."""
    comptime if DEVICE:
        var pairs = mx_joined_there(a, x)
        var made = cx_svd_there(Int(pairs.unsafe_ptr()), x.rows, x.cols, s)
        _ = pairs^  # read by the run, which has waited
        u = mx_split_there(a, made[0], x.rows, x.cols)
        vh = mx_split_there(a, made[1], x.cols, x.cols)
    else:
        var uw = List[Float32]()
        var hw = List[Float32]()
        cx_svd(mx_joined(a, x), x.rows, x.cols, uw, s, hw)
        u = mx_split(a, uw, x.rows, x.cols)
        vh = mx_split(a, hw, x.cols, x.cols)


def mx_svd[DEVICE: Bool](a: MxIntPtr, x: Planar, mut u: Planar, mut s: List[Float32], mut vh: Planar) raises:
    """x = u diag(s) vh, k = min(rows, cols) values, descending; a column of u (of vh^H for a wide x) beside a value of 0 is
    zeros. On a GPU u and vh are left on the device."""
    if x.rows >= x.cols:
        _svd_tall[DEVICE](a, x, u, s, vh)
        return
    # x^H = U' S V'^H, so x = V' S U'^H
    var left = Planar(0, 0, False)
    var right = Planar(0, 0, False)
    _svd_tall[DEVICE](a, mx_turned(a, x), left, s, right)
    u = mx_turned(a, right)
    vh = mx_turned(a, left)


def mx_turned(a: MxIntPtr, x: Planar) raises -> Planar:
    """x^H, always with an imaginary part, for the next step of the run."""
    var kit = _kit(a)
    try:
        var turned = mx_adjoint(kit, mx_lend(kit, x))
        var p = mx_keep(kit, turned, whole=True)
        _ = len(x.re)  # lent to the kit above
        return p^
    finally:
        kit.close()


#: The words a scan for a nonzero one reads on the host first: a part that is not zero shows one within a few words
comptime MX_LOOK = 256


def mx_any(mut kit: LinKit, im: Int, words: List[Float32]) raises -> Bool:
    """Whether a word of the kit matrix `im`, lent from `words`, is not zero (finite words): the first one ends the scan;
    past MX_LOOK zeros a GPU library asks the kit for the largest magnitude."""
    var look = min(len(words), MX_LOOK) if kit.resident else len(words)
    for i in range(look):  # small-loop(ends at the first word that is not zero)
        if words[i] != Float32(0.0):
            return True
    if look == len(words):
        return False
    if kit.wide:  # (the words above are the halves of binary64 numbers)
        return kit.max_number(kit.ew(OP_ABS, im)) != 0.0
    return kit.max_word(kit.ew(OP_ABS, im)) != Float32(0.0)


def mx_lend(mut kit: LinKit, p: Planar, keep_im: Bool = True) raises -> KitPair:
    """p on the kit, read in place (the caller names p after the kit's last read); an imaginary part of zeros is left out. A
    matrix on the device is one device copy a part, and one flag word home says whether its imaginary part is zeros."""
    var im = -1
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if p.on_device():
            if keep_im and p.is_complex():
                var ctx = process_ctx[TD_CTX_SLOT]()
                var cells = p.rows * p.cols
                if (lent_marks[DType.uint64](ctx, p.at(1), cells) if p.wide else lent_marks(ctx, p.at(1), cells)) != 0:
                    im = kit.lend(p.at(1), p.rows, p.cols)
            return KitPair(kit.lend(p.at(0), p.rows, p.cols), im)
    if keep_im and p.is_complex():
        im = kit.borrow(Int(p.im.unsafe_ptr()), p.rows, p.cols)
        if not mx_any(kit, im, p.im):
            im = -1
    return KitPair(kit.borrow(Int(p.re.unsafe_ptr()), p.rows, p.cols), im)


def mx_mul(mut kit: LinKit, x: KitPair, y: KitPair, hx: Bool = False, hy: Bool = False,
           want_im: Bool = True) raises -> KitPair:
    """x @ y, each conjugate-transposed first when its flag says so; want_im False: only the real part is made."""
    var re = kit.mm(x.re, y.re, ta=hx, tb=hy)
    if x.im >= 0 and y.im >= 0:
        # (a + i s b)(c + i u d) = a c - s u b d + i (u a d + s b c), s = -1 (u = -1) for a conjugate
        var cross = kit.mm(x.im, y.im, ta=hx, tb=hy)
        re = kit.ew(OP_SUB if hx == hy else OP_ADD, re, cross)
    if not want_im or (x.im < 0 and y.im < 0):
        return KitPair(re, -1)
    var im = -1
    if y.im >= 0:
        im = kit.mm(x.re, y.im, ta=hx, tb=hy)
        if hy:
            im = kit.ew(OP_SCALE, im, scalar=-1.0)
    if x.im >= 0:
        var other = kit.mm(x.im, y.re, ta=hx, tb=hy)
        if im < 0:
            im = kit.ew(OP_SCALE, other, scalar=-1.0) if hx else other
        else:
            im = kit.ew(OP_SUB if hx else OP_ADD, im, other)
    return KitPair(re, im)


def mx_take(mut kit: LinKit, x: KitPair) raises -> Planar:
    """x's words on the host (one copy of each part)."""
    var rows = kit.r(x.re)
    var cols = kit.c(x.re)
    var p = Planar(rows, cols, x.im >= 0, kit.wide)
    if rows * cols > 0:
        unsafe_memcpy(dest=mx_at(p.re), src=MxF32Ptr(unsafe_from_address=kit.addr(x.re)), count=kit.words(x.re))
        if x.im >= 0:
            unsafe_memcpy(dest=mx_at(p.im), src=MxF32Ptr(unsafe_from_address=kit.addr(x.im)), count=kit.words(x.im))
    return p^


def mx_keep(mut kit: LinKit, x: KitPair, whole: Bool = False) raises -> Planar:
    """x for the next step of the run: left on the device of a GPU kit (one device copy a part), on the host `mx_take`.
    whole: with an imaginary part, zeros when x has none."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kit.resident:
            var rows = kit.r(x.re)
            var cols = kit.c(x.re)
            var p = planar_on(process_ctx[TD_CTX_SLOT](), rows, cols, whole or x.im >= 0, whole and x.im < 0, kit.wide)
            kit.land(x.re, p.at(0))
            if x.im >= 0:
                kit.land(x.im, p.at(1))
            return p^
    if whole:
        return mx_filled(mx_take(kit, x))
    return mx_take(kit, x)


def mx_end(a: MxIntPtr, mut kit: LinKit, x: KitPair) raises -> Planar:
    """x, a matrix the call answers: on the device when the call was lent an array, else on the host."""
    if a[unsafe_offset=LINALG_FN_CALL] != 0:
        return mx_keep(kit, x)
    return mx_take(kit, x)


def mx_address(mut kit: LinKit, m: Int, mut rooms: LentAnswers) raises -> Int:
    """The address of the kit matrix m for a run that reads one: device words of `rooms`, which the caller names after that
    run's wait, on a GPU kit; else the kit's own host words."""
    if not kit.resident:
        return kit.addr(m)
    var at = rooms.room(kit.words(m))
    kit.land(m, at)
    return at


def mx_on(mut kit: LinKit, address: Int, rows: Int, cols: Int, there: Bool) raises -> Int:
    """The rows x cols float32 matrix at `address` on the kit: host words read in place, or (`there`: the array was lent on
    the device; lane w924) one device copy of them."""
    return kit.lend(address, rows, cols) if there else kit.borrow(address, rows, cols)


struct MxOut(Movable):
    """Where one real answer of a stack goes (lane w924): its device words at `at`, when the call's answers stay there, else
    a matrix on the host, `part`."""
    var at: Int
    var part: Planar

    def __init__(out self, rows: Int, cols: Int, at: Int = 0):
        self.at = at
        self.part = Planar(0, 0, False)
        if at == 0:
            self.part = Planar(rows, cols, False)

    def take(mut self, mut kit: LinKit, m: Int) raises:
        """The kit matrix m is the answer: one copy."""
        if self.at != 0:
            kit.land(m, self.at)
        else:
            self.part = mx_take(kit, KitPair(m, -1))


def mx_back(a: MxIntPtr, mut kit: LinKit, z: Planar, u: Planar, want_im: Bool) raises -> Planar:
    """Z U Z^H, a matrix the call answers; want_im False: its real part alone."""
    var zk = mx_lend(kit, z)
    var uk = mx_lend(kit, u)
    var half = mx_mul(kit, zk, uk)
    var whole = mx_mul(kit, half, zk, hy=True, want_im=want_im)
    return mx_end(a, kit, whole)


def _field_there(a: MxIntPtr, var name: String, batch: List[Int], rows: Int, cols: Int, parts: List[Planar],
                 complex: Bool) raises:
    """`mx_field` of answers on the device, of which there is one or more, each of a word or more (`mx_end`): the field is
    device memory. One device copy a real answer; a complex one's parts set side by side as pairs by the kit."""
    var cells = rows * cols
    var shape = batch.copy()
    shape.append(rows)
    shape.append(cols)
    var item = 8 if complex else 4
    var at = _lent_call(a)[].made.make(name^, FN_C64 if complex else FN_F32, shape, len(parts) * cells * item,
                                       len(_mx_results(a)[]))
    if not complex:
        # (each answer was published when the kit left it: `mx_keep`)
        var ctx = process_ctx[TD_CTX_SLOT]()
        var field = device_view[DType.float32](ctx, at, len(parts) * cells)
        for k in range(len(parts)):  # driver-loop: over the stack's answers, one copy each, enqueued
            ctx.enqueue_copy(dst_buf=field.create_sub_buffer[DType.float32](k * cells, cells), src_buf=parts[k].there[0])
        ctx.synchronize()
        _ = field^  # a view, written by the copies the wait ended
        return
    for k in range(len(parts)):  # driver-loop: over the stack's answers
        var kit = _kit(a)
        try:
            var pairs = mx_pairs_on(kit, parts[k])
            kit.land(pairs, at + k * cells * item)
        finally:
            kit.close()


def mx_field(a: MxIntPtr, var name: String, batch: List[Int], rows: Int, cols: Int, parts: List[Planar],
             as_complex: Bool = False) raises:
    """The RESULT field `name`, (batch ..., rows, cols), of the stack's answers: complex64 when one of them is complex (or
    as_complex: the call's operands were), else float32. One copy of each word, a matrix's rows over the host's cores."""
    var complex = as_complex
    for k in range(len(parts)):  # small-loop(the stack's answers: one flag each)
        if parts[k].is_complex():
            complex = True
    var cells = rows * cols
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if a[unsafe_offset=LINALG_FN_CALL] != 0 and cells * len(parts) > 0:
            _field_there(a, name^, batch, rows, cols, parts, complex)
            return
    var width = 2 if complex else 1
    var data = List[UInt8](unsafe_uninit_length=max(len(parts) * cells * width * 4, 8))
    var dst = MxF32Ptr(unsafe_from_address=Int(data.unsafe_ptr()))
    if cells > 0:
        for k in range(len(parts)):  # driver-loop: over the stack's answers
            var at = dst.unsafe_offset(k * cells * width)
            if complex:
                mx_pairs(a, parts[k], at)
            else:
                unsafe_memcpy(dest=at, src=mx_at(parts[k].re), count=cells)
    var shape = batch.copy()
    shape.append(rows)
    shape.append(cols)
    _mx_results(a)[].append(result_shaped(name^, FN_C64 if complex else FN_F32, shape, data^))
