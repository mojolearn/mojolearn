# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT `cluster.hierarchy` ASKS OF EACH ROW OF A MATRIX AND OF EACH PAIR OF NEIGHBOURING LABELS (lane w809,
2026-12-23): the conditions of `is_valid_linkage`, `is_valid_im` and `is_monotonic`, the cluster numbers of MATLAB's form,
and whether two labellings are one partition. Every row is judged from its own words (a cluster used twice from its own
count), so the rows are independent.

ONE BODY. `row_item[STEP]` is one row of one step. The CPU column runs the items over its cores, a GPU column one thread
each, and one driver issues the steps, so both columns set the same marks. The numbers are float64 words
(core/d64_words.mojo: Apple's GPU has no float64). A mark is a 1 that every item writes alike; the only sum is an integer
count.

AN ARRAY LENT ON THE DEVICE (lane w924): `RowNumbers` is an array of the call where its caller has it, in the dtype it was
given; its words are widened where they lie, so no element of it crosses. Every launch is on the cluster functions'
context, the session's queue (x_cluster/device_ops.mojo `x_cluster_fn_ctx`).

CARE: once per call; no call, copy or allocation inside a row. No state."""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64_ONE, D64_ZERO, dadd, deq, dfrom_int, dge, dgt, disnan, dlt, dmax, dsub, dto_int, dv, dw
from core.device_lent import LENT_INFINITE, LENT_NAN, device_view, lent_marks
from core.device_sort64 import device_sort_ids64
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import fn_lent, fn_numbers
from core.host_column import host_items
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.host_sort64 import host_sort_ids64
from core.hostptr import f32_ptr, f64_ptr
from core.lent_operand import _launch_recast
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.transfer import transfer_download_list, transfer_upload_list
from x_cluster.device_ops import x_cluster_fn_ctx

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _TPB = 256

comptime ROW_LINKAGE = 0  # a merge: all of SciPy's conditions on its four words, and its two clusters counted
comptime ROW_IDS = 1  # a merge: the conditions on its two cluster numbers alone, and the two counted
comptime ROW_ONCE = 2  # a cluster number: whether two merges took it
comptime ROW_INCONSISTENCY = 3  # a row of R: its mean, deviation and count
comptime ROW_RISES = 4  # a merge and the next one: their heights
comptime ROW_MORE = 5  # a merge: its two cluster numbers one more
comptime ROW_LESS = 6  # and one less

# the marks, in the order SciPy names the conditions
comptime MARK_NAN = 0
comptime MARK_NEGATIVE = 1  # a cluster number (R: a mean) below 0
comptime MARK_DISTANCE = 2  # a distance (R: a deviation) below 0
comptime MARK_COUNT = 3  # a count below 0
comptime MARK_CROWDED = 4  # a count above the number of observations
comptime MARK_EARLY = 5  # a cluster used before it is formed
comptime MARK_AGAIN = 6  # a cluster used twice
comptime MARK_FALLS = 7  # a merge lower than the one before it
comptime MARKS = 8


# ---------------------------------------------------------------- the items


@always_inline
def row_item[ow: MutOrigin, om: MutOrigin, //, STEP: Int](
    t: Int, m: Int, cols: Int, words: MutPointer[UInt64, ow], marks: MutPointer[Int32, om]
):
    """Item t of a step (the ROW_* words above) over a matrix of m rows of `cols` words; `marks` holds the MARKS words
    and then one count per cluster number."""
    comptime if STEP == ROW_ONCE:
        if marks.unsafe_load(MARKS + t) > 1:
            marks.unsafe_store(MARK_AGAIN, Int32(1))
    elif STEP == ROW_RISES:
        # NaN is refused before (the matrix is an admitted linkage)
        if dlt(words.unsafe_load(cols * (t + 1) + 2), words.unsafe_load(cols * t + 2)):
            marks.unsafe_store(MARK_FALLS, Int32(1))
    elif STEP == ROW_INCONSISTENCY:
        if dlt(words.unsafe_load(cols * t), D64_ZERO):
            marks.unsafe_store(MARK_NEGATIVE, Int32(1))
        if dlt(words.unsafe_load(cols * t + 1), D64_ZERO):
            marks.unsafe_store(MARK_DISTANCE, Int32(1))
        if dlt(words.unsafe_load(cols * t + 2), D64_ZERO):
            marks.unsafe_store(MARK_COUNT, Int32(1))
    elif STEP == ROW_MORE:
        words.unsafe_store(cols * t, dadd(words.unsafe_load(cols * t), D64_ONE))
        words.unsafe_store(cols * t + 1, dadd(words.unsafe_load(cols * t + 1), D64_ONE))
    elif STEP == ROW_LESS:
        words.unsafe_store(cols * t, dsub(words.unsafe_load(cols * t), D64_ONE))
        words.unsafe_store(cols * t + 1, dsub(words.unsafe_load(cols * t + 1), D64_ONE))
    else:
        comptime assert STEP == ROW_LINKAGE or STEP == ROW_IDS
        var a = words.unsafe_load(cols * t)
        var b = words.unsafe_load(cols * t + 1)
        if disnan(a) or disnan(b):
            marks.unsafe_store(MARK_NAN, Int32(1))
            return
        comptime if STEP == ROW_LINKAGE:
            var h = words.unsafe_load(cols * t + 2)
            var c = words.unsafe_load(cols * t + 3)
            if disnan(h) or disnan(c):
                marks.unsafe_store(MARK_NAN, Int32(1))
                return
            if dlt(h, D64_ZERO):
                marks.unsafe_store(MARK_DISTANCE, Int32(1))
            if dlt(c, D64_ZERO):
                marks.unsafe_store(MARK_COUNT, Int32(1))
            if dgt(c, dfrom_int(m + 1)):
                marks.unsafe_store(MARK_CROWDED, Int32(1))
        if dlt(a, D64_ZERO) or dlt(b, D64_ZERO):
            marks.unsafe_store(MARK_NEGATIVE, Int32(1))
        if dge(dmax(a, b), dfrom_int(m + 1 + t)):
            marks.unsafe_store(MARK_EARLY, Int32(1))
        var most = dfrom_int(2 * m + 1)
        if dge(a, D64_ZERO) and dlt(a, most):
            _ = Atomic.fetch_add(marks.unsafe_offset(MARKS + dto_int(a)), Int32(1))
        if dge(b, D64_ZERO) and dlt(b, most):
            _ = Atomic.fetch_add(marks.unsafe_offset(MARKS + dto_int(b)), Int32(1))


@always_inline
def split_pair[oa: Origin, ob: Origin, //](i: Int, j: Int, a: Pointer[UInt64, oa], b: Pointer[UInt64, ob]) -> Bool:
    """Whether observations i and j share their label in `a` and not in `b`."""
    return deq(a.unsafe_load(i), a.unsafe_load(j)) and not deq(b.unsafe_load(i), b.unsafe_load(j))


# ---------------------------------------------------------------- the kernels


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _blocks(n: Int) -> Int:
    return max(1, (n + _TPB - 1) // _TPB)


def row_kernel[STEP: Int](count: Int32, m: Int32, cols: Int32, words: _U64P, marks: _I32P):
    var t = _gid()
    if t < Int(count):
        row_item[STEP](t, Int(m), Int(cols), words, marks)


def split_kernel(pairs: Int32, ids: _U32P, a: _U64P, b: _U64P, mark: _I32P):
    """Neighbours k and k + 1 in the order of the labels `a`."""
    var k = _gid()
    if k < Int(pairs) and split_pair(Int(ids.unsafe_load(k)), Int(ids.unsafe_load(k + 1)), a, b):
        mark.unsafe_store(0, Int32(1))


def twice_kernel(pairs: Int32, ids: _U32P, a: _U64P, mark: _I32P):
    """Neighbours k and k + 1 in the order of `a`: whether they are one number."""
    var k = _gid()
    if k < Int(pairs) and deq(a.unsafe_load(Int(ids.unsafe_load(k))), a.unsafe_load(Int(ids.unsafe_load(k + 1)))):
        mark.unsafe_store(0, Int32(1))


def label_kernel(count: Int32, src: _I32P, dst: _U64P):
    """An int32 label as a float64 word, one thread each."""
    var t = _gid()
    if t < Int(count):
        dst.unsafe_store(t, dfrom_int(Int(src.unsafe_load(t))))


# ---------------------------------------------------------------- an array of the call


struct RowNumbers(Copyable, Movable):
    """`count` numbers of the call at `address`, float64, float32 or int32 as `dtype` says, on the device when `there`."""
    var address: Int
    var dtype: Int
    var count: Int
    var there: Bool

    def __init__(out self, address: Int, dtype_word: Int, count: Int):
        self.address = address
        self.there = on_device(dtype_word)
        self.dtype = dtype_word & ~DEVICE_ARRAY_BIT
        self.count = count

    def host(self) raises -> List[Float64]:
        """The numbers of a host array, as float64."""
        if self.there:
            raise Error("RuntimeError: cluster.hierarchy: an array on the device was read as host words")
        if self.dtype == MEMBER_F64:
            return fn_numbers(self.address, self.count)
        var made = List[Float64](capacity=self.count)
        if self.dtype == MEMBER_F32:
            var src = fn_lent[DType.float32](self.address, self.count)
            for k in range(len(src)):  # small-loop(one widening a number, once per call)
                made.append(Float64(src[k]))
        elif self.dtype == MEMBER_I32:
            var src = fn_lent[DType.int32](self.address, self.count)
            for k in range(len(src)):  # small-loop(one widening a number, once per call)
                made.append(Float64(src[k]))
        else:
            raise Error("RuntimeError: cluster.hierarchy: an array of dtype code " + String(self.dtype))
        return made^

    def up(self, ctx: DeviceContext, written: Bool) raises -> DeviceBuffer[DType.uint64]:
        """The numbers as float64 words on the device; `written`: the run changes them, so they are its own."""
        if not self.there:
            return transfer_upload_list[DType.uint64](ctx, _as_words(self.host()), self.count, self.count)
        if self.dtype == MEMBER_F64 and not written:
            return device_view[DType.uint64](ctx, self.address, self.count)
        var own = ctx.enqueue_create_buffer[DType.uint64](max(self.count, 1))
        if self.dtype == MEMBER_F64:
            var theirs = device_view[DType.uint64](ctx, self.address, self.count)
            ctx.enqueue_copy(dst_buf=own, src_buf=theirs)
            _ = theirs^  # a view: the caller owns the words past the call
        elif self.dtype == MEMBER_F32:
            _launch_recast[True](ctx, self.address, own.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](),
                                 self.count)
        else:
            ctx.enqueue_function[label_kernel](Int32(self.count), _I32P(unsafe_from_address=self.address), own.unsafe_ptr(),
                                               grid_dim=_blocks(self.count), block_dim=_TPB)
        return own^

    def finite(self) raises -> Bool:
        """No NaN and no infinity among them, asked where they lie."""
        if self.dtype == MEMBER_I32 or self.count == 0:
            return True
        if self.there:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
            else:
                var ctx = x_cluster_fn_ctx()
                var found = (lent_marks[DType.uint64](ctx, self.address, self.count) if self.dtype == MEMBER_F64
                             else lent_marks(ctx, self.address, self.count))
                return (found & (LENT_NAN | LENT_INFINITE)) == 0
        if self.dtype == MEMBER_F64:
            return host_all_finite_f64(f64_ptr(self.address), self.count)
        return host_all_finite_f32(f32_ptr(self.address), self.count)


# ---------------------------------------------------------------- where the steps run


trait RowExec:
    def run[STEP: Int](mut self, count: Int) raises:
        """The step's items 0 .. count - 1."""
        ...

    def marks(mut self) raises -> List[Int32]:
        """The MARKS words."""
        ...

    def words(mut self) raises -> List[UInt64]:
        """The matrix as the steps left it."""
        ...


def _as_words(z: List[Float64]) -> List[UInt64]:
    var made = List[UInt64](capacity=len(z))
    for k in range(len(z)):  # small-loop(one word each, once per call)
        made.append(dw(z[k]))
    return made^


struct _RowsHost(Movable, RowExec):
    var m: Int
    var cols: Int
    var z: List[UInt64]
    var found: List[Int32]

    def __init__(out self, z: List[Float64], m: Int, cols: Int):
        self.m = m
        self.cols = cols
        self.z = _as_words(z)
        self.found = List[Int32](length=MARKS + 2 * m + 1, fill=Int32(0))

    def run[STEP: Int](mut self, count: Int) raises:
        var pz = self.z.unsafe_ptr()
        var pf = self.found.unsafe_ptr()
        var m = self.m
        var cols = self.cols

        def one(t: Int) {imm pz, imm pf, imm m, imm cols}:
            row_item[STEP](t, m, cols, pz, pf)

        host_items(one, count, 4 * count)

    def marks(mut self) raises -> List[Int32]:
        var got = List[Int32](capacity=MARKS)
        for k in range(MARKS):  # small-loop(eight words)
            got.append(self.found[k])
        return got^

    def words(mut self) raises -> List[UInt64]:
        return self.z.copy()


struct _RowsDevice(Movable, RowExec):
    var ctx: DeviceContext
    var m: Int
    var cols: Int
    var z: DeviceBuffer[DType.uint64]
    var found: DeviceBuffer[DType.int32]

    def __init__(out self, z: List[Float64], m: Int, cols: Int) raises:
        var ctx = x_cluster_fn_ctx()
        self = Self(ctx, transfer_upload_list[DType.uint64](ctx, _as_words(z), len(z), len(z)), m, cols)

    def __init__(out self, z: RowNumbers, m: Int, cols: Int) raises:
        """Over an array of the call, which the steps run on it only read (the marks of ROW_LINKAGE, ROW_INCONSISTENCY)."""
        var ctx = x_cluster_fn_ctx()
        self = Self(ctx, z.up(ctx, False), m, cols)

    def __init__(out self, ctx: DeviceContext, var z: DeviceBuffer[DType.uint64], m: Int, cols: Int) raises:
        self.z = z^
        self.found = ctx.enqueue_create_buffer[DType.int32](MARKS + 2 * m + 1)
        ctx.enqueue_memset(self.found, Int32(0))
        self.m = m
        self.cols = cols
        self.ctx = ctx.copy()

    def run[STEP: Int](mut self, count: Int) raises:
        self.ctx.enqueue_function[row_kernel[STEP]](
            Int32(count), Int32(self.m), Int32(self.cols), self.z.unsafe_ptr(), self.found.unsafe_ptr(),
            grid_dim=_blocks(count), block_dim=_TPB)

    def marks(mut self) raises -> List[Int32]:
        return transfer_download_list[DType.int32](self.ctx, self.found, MARKS)

    def words(mut self) raises -> List[UInt64]:
        return transfer_download_list[DType.uint64](self.ctx, self.z, len(self.z))


# ---------------------------------------------------------------- the drivers


def _linkage_steps[E: RowExec](mut e: E, m: Int) raises -> List[Int32]:
    e.run[ROW_LINKAGE](m)
    e.run[ROW_ONCE](2 * m + 1)
    return e.marks()


def _one_step[E: RowExec, //, STEP: Int](mut e: E, count: Int) raises -> List[Int32]:
    e.run[STEP](count)
    return e.marks()


def _numbers(words: List[UInt64]) -> List[Float64]:
    var made = List[Float64](capacity=len(words))
    for k in range(len(words)):  # small-loop(one word each, once per call)
        made.append(dv(words[k]))
    return made^


def _less_steps[E: RowExec](mut e: E, m: Int, mut marks: List[Int32]) raises -> List[Float64]:
    e.run[ROW_LESS](m)
    e.run[ROW_IDS](m)
    e.run[ROW_ONCE](2 * m + 1)
    marks = e.marks()
    return _numbers(e.words())


def _more_steps[E: RowExec](mut e: E, m: Int) raises -> List[Float64]:
    e.run[ROW_MORE](m)
    return _numbers(e.words())


def linkage_marks(z: RowNumbers, m: Int) raises -> List[Int32]:
    """The marks of a linkage matrix of m >= 1 rows."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z.host(), m, 4)
        return _linkage_steps(e, m)
    else:
        var e = _RowsDevice(z, m, 4)
        return _linkage_steps(e, m)


def inconsistency_marks(r: RowNumbers, m: Int) raises -> List[Int32]:
    """The marks of an inconsistency matrix of m >= 1 rows."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(r.host(), m, 4)
        return _one_step[ROW_INCONSISTENCY](e, m)
    else:
        var e = _RowsDevice(r, m, 4)
        return _one_step[ROW_INCONSISTENCY](e, m)


def monotonic(z: List[Float64], m: Int) raises -> Bool:
    """SciPy's `is_monotonic`: no merge lower than the one before it."""
    if m < 2:
        return True
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z, m, 4)
        return _one_step[ROW_RISES](e, m - 1)[MARK_FALLS] == 0
    else:
        var e = _RowsDevice(z, m, 4)
        return _one_step[ROW_RISES](e, m - 1)[MARK_FALLS] == 0


def ids_from_zero(z: List[Float64], m: Int, cols: Int, mut marks: List[Int32]) raises -> List[Float64]:
    """The m x cols words with the two cluster numbers of each row one less, and the marks of those numbers."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z, m, cols)
        return _less_steps(e, m, marks)
    else:
        var e = _RowsDevice(z, m, cols)
        return _less_steps(e, m, marks)


def ids_from_one(z: List[Float64], m: Int) raises -> List[Float64]:
    """The m x 4 words with the two cluster numbers of each row one more."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z, m, 4)
        return _more_steps(e, m)
    else:
        var e = _RowsDevice(z, m, 4)
        return _more_steps(e, m)


def _split_host(mut a: List[Float64], a_words: List[UInt64], b_words: List[UInt64]) -> Bool:
    var n = len(a)
    var ids = host_sort_ids64(a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n)
    var found = List[Int32](length=1, fill=Int32(0))
    var pf = found.unsafe_ptr()

    def one(k: Int) {imm ids, imm a_words, imm b_words, imm pf}:
        if split_pair(ids[k], ids[k + 1], a_words.unsafe_ptr(), b_words.unsafe_ptr()):
            pf.unsafe_store(0, Int32(1))

    host_items(one, n - 1, 2 * n)
    return found[0] != 0


def isomorphic(labels: RowNumbers, others: RowNumbers) raises -> Bool:
    """SciPy's `is_isomorphic`: T1[i] == T1[j] exactly where T2[i] == T2[j], for every pair of the n labels. In the order
    of one labelling equal labels are neighbours, so its n - 1 neighbouring pairs answer for all of them. (SciPy compares
    the changes of both along one order only, which calls [1, 2, 3, 4] and [1, 2, 1, 2] the same.)"""
    var n = labels.count
    if n < 2:
        return True
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var t1 = labels.host()
        var t2 = others.host()
        var w1 = _as_words(t1)
        var w2 = _as_words(t2)
        return not _split_host(t1, w1, w2) and not _split_host(t2, w2, w1)
    else:
        var ctx = x_cluster_fn_ctx()
        var a = labels.up(ctx, False)
        var b = others.up(ctx, False)
        var ids = ctx.enqueue_create_buffer[DType.uint32](n)
        var mark = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(mark, Int32(0))
        device_sort_ids64(ctx, a, n, ids)
        ctx.enqueue_function[split_kernel](Int32(n - 1), ids.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(),
                                           mark.unsafe_ptr(), grid_dim=_blocks(n - 1), block_dim=_TPB)
        device_sort_ids64(ctx, b, n, ids)
        ctx.enqueue_function[split_kernel](Int32(n - 1), ids.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(),
                                           mark.unsafe_ptr(), grid_dim=_blocks(n - 1), block_dim=_TPB)
        var got = transfer_download_list[DType.int32](ctx, mark, 1)
        _ = a^
        _ = b^
        _ = ids^
        return got[0] == 0


def any_twice(numbers: List[Int32]) raises -> Bool:
    """Whether a number stands in the list twice."""
    var n = len(numbers)
    if n < 2:
        return False
    var values = List[Float64](capacity=n)
    for k in range(n):  # small-loop(one word each, once per call)
        values.append(Float64(numbers[k]))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var ids = host_sort_ids64(values.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n)
        _ = len(values)  # the sort above read it through its address
        for k in range(n - 1):  # small-loop(one compare per number: it ends at the first)
            if numbers[ids[k]] == numbers[ids[k + 1]]:
                return True
        return False
    else:
        var ctx = x_cluster_fn_ctx()
        var a = transfer_upload_list[DType.uint64](ctx, _as_words(values), n, n)
        var ids = ctx.enqueue_create_buffer[DType.uint32](n)
        var mark = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(mark, Int32(0))
        device_sort_ids64(ctx, a, n, ids)
        ctx.enqueue_function[twice_kernel](Int32(n - 1), ids.unsafe_ptr(), a.unsafe_ptr(), mark.unsafe_ptr(),
                                           grid_dim=_blocks(n - 1), block_dim=_TPB)
        var got = transfer_download_list[DType.int32](ctx, mark, 1)
        _ = a^
        _ = ids^
        return got[0] != 0
