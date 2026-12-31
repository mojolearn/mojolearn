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

A MATRIX ON THE DEVICE (lane w913b). `GivenNumbers` is an array of the call where the caller has it. The steps read a lent
one in place, or write a copy of it; a lent linkage matrix becomes the slots of its tree by one launch (`tree_row_item`),
and MATLAB's forms are packed into the answer there (`packed_kernel`, `sizes_kernel`).

CARE: once per call; no call, copy or allocation inside a row. No state."""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import (
    D64_ONE, D64_ZERO, dadd, deq, dfrom_int, dge, dgt, disnan, dlt, dmax, dsub, dto_f32, dto_int, dv, dw,
)
from core.device_lent import LENT_INFINITE, LENT_NAN, device_view, lent_marks
from core.device_sort64 import device_sort_ids64
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.host_column import host_items
from core.host_finite_scan import host_all_finite_f64
from core.host_sort64 import host_sort_ids64
from core.lent_operand import _launch_recast
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.transfer import transfer_download_list, transfer_upload_list
from x_cluster.device_ops import x_cluster_fn_ctx
from x_cluster.lent_slots import LENT_IN_CPU
from x_cluster.ops import ClusterOps

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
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


@always_inline
def turned_item[ow: MutOrigin, oi: Origin, //](t: Int, turned: Pointer[Int32, oi], words: MutPointer[UInt64, ow]):
    """Merge t of an m x 4 linkage matrix: its two clusters change places where its flag is set (optimal_leaf_ordering)."""
    if turned.unsafe_load(t) != 0:
        var first = words.unsafe_load(4 * t)
        words.unsafe_store(4 * t, words.unsafe_load(4 * t + 1))
        words.unsafe_store(4 * t + 1, first)


# ---------------------------------------------------------------- the kernels


from core.launch_words import launch_tid as _gid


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


def turned_kernel(count: Int32, turned: _I32P, words: _U64P):
    var t = _gid()
    if t < Int(count):
        turned_item(t, turned, words)


def tree_row_kernel(count: Int32, cols: Int32, words: _U64P, children: _I32P, hgt: _F32P):
    """An admitted merge as the tree kernels read it: its two clusters int32, its height rounded to float32."""
    var t = _gid()
    if t < Int(count):
        var at = t * Int(cols)
        children.unsafe_store(2 * t, Int32(dto_int(words.unsafe_load(at))))
        children.unsafe_store(2 * t + 1, Int32(dto_int(words.unsafe_load(at + 1))))
        hgt.unsafe_store(t, dto_f32(words.unsafe_load(at + 2)))


def packed_kernel(count: Int32, cols: Int32, words: _U64P, dst: _U64P, to: Int32):
    """Row t of `cols` words as a row of `to`: the words both have."""
    var t = _gid()
    if t < Int(count):
        for q in range(min(Int(cols), Int(to))):  # small-loop(a row's words: a handful)
            dst.unsafe_store(t * Int(to) + q, words.unsafe_load(t * Int(cols) + q))


def sizes_kernel(count: Int32, sizes: _I32P, dst: _U64P, to: Int32):
    """The last word of row t: the size of its cluster."""
    var t = _gid()
    if t < Int(count):
        dst.unsafe_store((t + 1) * Int(to) - 1, dfrom_int(Int(sizes.unsafe_load(t))))


def labels_kernel(count: Int32, labels: _I32P, dst: _U64P):
    """Int32 labels as float64 words."""
    var t = _gid()
    if t < Int(count):
        dst.unsafe_store(t, dfrom_int(Int(labels.unsafe_load(t))))


# ---------------------------------------------------------------- an array of the call


struct GivenNumbers(Copyable, Movable):
    """An array of the call at `address`, float64 (or, of labels, int32: `dtype`), on the device when `there`."""
    var address: Int
    var dtype: Int
    var there: Bool

    def __init__(out self, address: Int, there: Bool, dtype: Int = MEMBER_F64):
        self.address = address
        self.dtype = dtype
        self.there = there

    def finite(self, count: Int) raises -> Bool:
        """No NaN and no infinity among the first `count` float64 numbers."""
        if count <= 0 or self.dtype != MEMBER_F64:
            return True
        if self.there:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                raise Error(LENT_IN_CPU)
            else:
                return (lent_marks[DType.uint64](x_cluster_fn_ctx(), self.address, count)
                        & (LENT_NAN | LENT_INFINITE)) == 0
        return host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=self.address), count)

    def host_words(self, count: Int) -> List[UInt64]:
        """The numbers of a host array as float64 words, one copy."""
        var made = List[UInt64](capacity=count)
        if self.dtype == MEMBER_F64:
            var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=self.address)
            for k in range(count):  # small-loop(one word each, once per call)
                made.append(dw(src[unsafe_offset=k]))
        else:
            var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=self.address)
            for k in range(count):  # small-loop(one word each, once per call)
                made.append(dfrom_int(Int(src[unsafe_offset=k])))
        return made^

    def device_words(self, ctx: DeviceContext, count: Int, own: Bool) raises -> DeviceBuffer[DType.uint64]:
        """The numbers as float64 words on `ctx`'s device: the lent words themselves, or, when the run writes them (`own`)
        or they are int32, words of its own."""
        if not self.there:
            return transfer_upload_list[DType.uint64](ctx, self.host_words(count), count, count)
        if self.dtype != MEMBER_F64:
            var wide = ctx.enqueue_create_buffer[DType.uint64](count)
            ctx.enqueue_function[labels_kernel](
                Int32(count), _I32P(unsafe_from_address=self.address), wide.unsafe_ptr(), grid_dim=_blocks(count),
                block_dim=_TPB)
            return wide^
        var theirs = device_view[DType.uint64](ctx, self.address, count)
        if not own:
            return theirs^
        var words = ctx.enqueue_create_buffer[DType.uint64](count)
        ctx.enqueue_copy(dst_buf=words, src_buf=theirs)
        _ = theirs^  # a view: the caller's words outlive the call
        return words^


def given_numbers[O: ClusterOps](mut ops: O, address: Int, word: Int, count: Int) raises -> GivenNumbers:
    """The float64 array of the call at `address`, `word` its dtype word (core/device_write.mojo): where it lies, or, where a
    float32 one was lent on the device, its `count` numbers widened there, exactly, into words that `ops` holds to the call's
    end. One test for a host array."""
    if address == 0 or not on_device(word):
        return GivenNumbers(address, False)
    if (word & ~DEVICE_ARRAY_BIT) != MEMBER_F32 or count <= 0:
        return GivenNumbers(address, True)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        var slot = ops.alloc(2 * count)
        var wide = ops.at(slot)
        _launch_recast[True](x_cluster_fn_ctx(), address, _U64P(unsafe_from_address=wide), count)
        return GivenNumbers(wide, True)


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


struct _RowsHost(Movable, RowExec):
    var m: Int
    var cols: Int
    var z: List[UInt64]
    var found: List[Int32]

    def __init__(out self, z: GivenNumbers, m: Int, cols: Int):
        self.m = m
        self.cols = cols
        self.z = z.host_words(m * cols)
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

    def __init__(out self, z: GivenNumbers, m: Int, cols: Int, own: Bool = False) raises:
        """`own`: a step writes the matrix, so a lent one is copied first."""
        var ctx = x_cluster_fn_ctx()
        self.z = z.device_words(ctx, m * cols, own)
        self.found = ctx.enqueue_create_buffer[DType.int32](MARKS + 2 * m + 1)
        ctx.enqueue_memset(self.found, Int32(0))
        self.m = m
        self.cols = cols
        self.ctx = ctx^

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


def _less_steps[E: RowExec](mut e: E, m: Int) raises -> List[Int32]:
    e.run[ROW_LESS](m)
    e.run[ROW_IDS](m)
    e.run[ROW_ONCE](2 * m + 1)
    return e.marks()


def _more_steps[E: RowExec](mut e: E, m: Int) raises -> List[Float64]:
    e.run[ROW_MORE](m)
    return _numbers(e.words())


def linkage_marks(z: GivenNumbers, m: Int) raises -> List[Int32]:
    """The marks of a linkage matrix of m >= 1 rows."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z, m, 4)
        return _linkage_steps(e, m)
    else:
        var e = _RowsDevice(z, m, 4)
        return _linkage_steps(e, m)


def linkage_fault_texts(marks: List[Int32], name: String) -> List[String]:
    """The conditions the marks of a linkage matrix name, in SciPy's words and order (`name` its "'Z' " or "")."""
    var found = List[String]()
    if marks[MARK_NAN] != 0:
        found.append("Linkage " + name + "contains non-finite values.")
    if marks[MARK_NEGATIVE] != 0:
        found.append("Linkage " + name + "contains negative indices.")
    if marks[MARK_DISTANCE] != 0:
        found.append("Linkage " + name + "contains negative distances.")
    if marks[MARK_COUNT] != 0:
        found.append("Linkage " + name + "contains negative counts.")
    if marks[MARK_CROWDED] != 0:
        found.append("Linkage " + name + "contains excessive observations in a cluster")
    if marks[MARK_EARLY] != 0:
        found.append("Linkage " + name + "uses non-singleton cluster before it is formed.")
    if marks[MARK_AGAIN] != 0:
        found.append("Linkage " + name + "uses the same cluster more than once.")
    return found^


def linkage_refuse(z: GivenNumbers, m: Int) raises:
    """SciPy's `is_valid_linkage(Z, throw=True, name='Z')` where Z lies: the first condition a finite m x 4 matrix breaks is
    raised. A host matrix is checked by the host's pass in every library (lane w928: a GPU library sent it up, launched
    twice and waited, for a call whose answer is its row count)."""
    if m < 1:
        raise Error("ValueError: Linkage must be computed on at least two observations.")
    var marks: List[Int32]
    if z.there:
        marks = linkage_marks(z, m)
    else:
        var e = _RowsHost(z, m, 4)
        marks = _linkage_steps(e, m)
    var faults = linkage_fault_texts(marks, String("'Z' "))
    if len(faults) > 0:
        raise Error("ValueError: " + faults[0])


def inconsistency_marks(r: GivenNumbers, m: Int) raises -> List[Int32]:
    """The marks of an inconsistency matrix of m >= 1 rows."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(r, m, 4)
        return _one_step[ROW_INCONSISTENCY](e, m)
    else:
        var e = _RowsDevice(r, m, 4)
        return _one_step[ROW_INCONSISTENCY](e, m)


def monotonic(z: GivenNumbers, m: Int) raises -> Bool:
    """SciPy's `is_monotonic`: no merge lower than the one before it."""
    if m < 2:
        return True
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z, m, 4)
        return _one_step[ROW_RISES](e, m - 1)[MARK_FALLS] == 0
    else:
        var e = _RowsDevice(z, m, 4)
        return _one_step[ROW_RISES](e, m - 1)[MARK_FALLS] == 0


def ids_from_zero(z: GivenNumbers, m: Int, cols: Int, mut marks: List[Int32]) raises -> List[Float64]:
    """The m x cols words with the two cluster numbers of each row one less, and the marks of those numbers."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z, m, cols)
        marks = _less_steps(e, m)
        return _numbers(e.words())
    else:
        var e = _RowsDevice(z, m, cols, True)
        marks = _less_steps(e, m)
        return _numbers(e.words())


def ids_from_one(z: GivenNumbers, m: Int) raises -> List[Float64]:
    """The m x 4 words with the two cluster numbers of each row one more."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _RowsHost(z, m, 4)
        return _more_steps(e, m)
    else:
        var e = _RowsDevice(z, m, 4, True)
        return _more_steps(e, m)


# ---------------------------------------------------------------- a lent matrix, to the end on the device


def lent_tree_rows(z: GivenNumbers, m: Int, children: Int, hgt: Int) raises:
    """The m merges of an admitted linkage matrix on the device as the tree kernels read them, into the 2 m int32 words at
    device `children` and the m float32 words at device `hgt`. Enqueued."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        x_cluster_fn_ctx().enqueue_function[tree_row_kernel](
            Int32(m), Int32(4), _U64P(unsafe_from_address=z.address), _I32P(unsafe_from_address=children),
            _F32P(unsafe_from_address=hgt), grid_dim=_blocks(m), block_dim=_TPB)


def lent_narrowed(r: GivenNumbers, count: Int, dst: Int) raises:
    """`count` float64 numbers on the device rounded to float32 at device `dst`. Enqueued."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        if count > 0:
            _launch_recast[False](x_cluster_fn_ctx(), r.address, _U64P(unsafe_from_address=dst), count)


def lent_turned(z: GivenNumbers, m: Int, turned: Int, dst: Int) raises:
    """optimal_leaf_ordering's answer at device `dst`: the m x 4 matrix with the merges flagged at device `turned` turned.
    Enqueued."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        var ctx = x_cluster_fn_ctx()
        var to = device_view[DType.uint64](ctx, dst, 4 * m)
        var source = device_view[DType.uint64](ctx, z.address, 4 * m)
        ctx.enqueue_copy(dst_buf=to, src_buf=source)
        ctx.enqueue_function[turned_kernel](Int32(m), _I32P(unsafe_from_address=turned), to.unsafe_ptr(),
                                            grid_dim=_blocks(m), block_dim=_TPB)
        _ = to^  # views: the answer's owner and the caller hold the words
        _ = source^


def lent_to_mlab(z: GivenNumbers, m: Int, dst: Int) raises:
    """to_mlab_linkage's answer at device `dst`, m x 3. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(LENT_IN_CPU)
    else:
        var e = _RowsDevice(z, m, 4, True)
        e.run[ROW_MORE](m)
        e.ctx.enqueue_function[packed_kernel](Int32(m), Int32(4), e.z.unsafe_ptr(), _U64P(unsafe_from_address=dst),
                                              Int32(3), grid_dim=_blocks(m), block_dim=_TPB)
        e.ctx.synchronize()
        _ = e^  # its words are read by the launch the wait ended


struct LentMlab(Movable):
    """from_mlab_linkage of a matrix on the device: its cluster numbers from 0 (made with `marks`), its tree for the sizes,
    then its answer."""
    var rows: _RowsDevice
    var marks: List[Int32]

    def __init__(out self, z: GivenNumbers, m: Int, cols: Int) raises:
        self.rows = _RowsDevice(z, m, cols, True)
        self.marks = _less_steps(self.rows, m)

    def tree(mut self, children: Int, hgt: Int) raises:
        """`lent_tree_rows` of the numbers from 0. Enqueued."""
        self.rows.ctx.enqueue_function[tree_row_kernel](
            Int32(self.rows.m), Int32(self.rows.cols), self.rows.z.unsafe_ptr(), _I32P(unsafe_from_address=children),
            _F32P(unsafe_from_address=hgt), grid_dim=_blocks(self.rows.m), block_dim=_TPB)

    def answer(mut self, sizes: Int, dst: Int) raises:
        """The rows, each with its cluster's size (int32 at device `sizes`) after it, at device `dst`. Waits."""
        var m = self.rows.m
        var cols = self.rows.cols
        self.rows.ctx.enqueue_function[packed_kernel](
            Int32(m), Int32(cols), self.rows.z.unsafe_ptr(), _U64P(unsafe_from_address=dst), Int32(cols + 1),
            grid_dim=_blocks(m), block_dim=_TPB)
        self.rows.ctx.enqueue_function[sizes_kernel](
            Int32(m), _I32P(unsafe_from_address=sizes), _U64P(unsafe_from_address=dst), Int32(cols + 1),
            grid_dim=_blocks(m), block_dim=_TPB)
        self.rows.ctx.synchronize()


# ---------------------------------------------------------------- labels


def _split_host(a_words: List[UInt64], b_words: List[UInt64]) -> Bool:
    var n = len(a_words)
    var a = _numbers(a_words)
    var ids = host_sort_ids64(a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n)
    _ = len(a)  # the sort above read it through its address
    var found = List[Int32](length=1, fill=Int32(0))
    var pf = found.unsafe_ptr()

    def one(k: Int) {imm ids, imm a_words, imm b_words, imm pf}:
        if split_pair(ids[k], ids[k + 1], a_words.unsafe_ptr(), b_words.unsafe_ptr()):
            pf.unsafe_store(0, Int32(1))

    host_items(one, n - 1, 2 * n)
    return found[0] != 0


def isomorphic(t1: GivenNumbers, t2: GivenNumbers, n: Int) raises -> Bool:
    """SciPy's `is_isomorphic`: T1[i] == T1[j] exactly where T2[i] == T2[j], for every pair of the n labels. In the order
    of one labelling equal labels are neighbours, so its n - 1 neighbouring pairs answer for all of them. (SciPy compares
    the changes of both along one order only, which calls [1, 2, 3, 4] and [1, 2, 1, 2] the same.)"""
    if n < 2:
        return True
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var w1 = t1.host_words(n)
        var w2 = t2.host_words(n)
        return not _split_host(w1, w2) and not _split_host(w2, w1)
    else:
        var ctx = x_cluster_fn_ctx()
        var a = t1.device_words(ctx, n, False)
        var b = t2.device_words(ctx, n, False)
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


def any_twice(at: Int, n: Int) raises -> Bool:
    """Whether a number stands twice among the n int32 numbers at `at`, words of this library's own column."""
    if n < 2:
        return False
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var numbers = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)
        var values = List[Float64](capacity=n)
        for k in range(n):  # small-loop(one word each, once per call)
            values.append(Float64(numbers[unsafe_offset=k]))
        var ids = host_sort_ids64(values.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n)
        _ = len(values)  # the sort above read it through its address
        for k in range(n - 1):  # small-loop(one compare per number: it ends at the first)
            if numbers[unsafe_offset=ids[k]] == numbers[unsafe_offset=ids[k + 1]]:
                return True
        return False
    else:
        var ctx = x_cluster_fn_ctx()
        var a = GivenNumbers(at, True, MEMBER_I32).device_words(ctx, n, False)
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
