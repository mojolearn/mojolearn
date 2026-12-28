# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MATRIX OF A sparse.linalg CALL (lane w740): a CSR, CSC or COO descriptor (the core's one sparse admission,
core/sparse_admit.mojo: structure checked once, a CSC transposed, a COO grouped with repeated entries summed) or a dense
array (its nonzeros, core/sparse_coo_csr_impl.mojo, as sparse.csgraph takes a dense graph), as the one CSR the
matrix-vector product reads. Also what the eigenvalue solvers make of it: the transpose, the matrix times a power of two,
and the symmetric matrix [[0, A], [A^T, 0]], whose eigenvalues are the singular values of A and their negatives.

Host code, once a call, at admission, before any solve: every pass over the entries is split over the host's cores and
nothing here runs inside an iteration. State: none."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.sparse_admit import (
    SparseCsr32, SparseDesc, SPARSE_COO, SPARSE_CSC, SPARSE_LAYOUT_BIT, _values_f32, sparse_admit_csr32, sparse_desc_read,
    sparse_densify,
)
from core.sparse_coo_csr_impl import sparse_dense_fill, sparse_dense_row_counts
from core.sparse_places import SparsePlaces
from spectral.krylov import KrylovCsr
from spectral.krylov_cells import KRY_HUGE
from spectral.krylov_small import f32_words
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_ldexp, td_pow2_exponent

comptime _I32_MAX = 2147483647


struct SparseOperand(Movable):
    """A CSR matrix and what it owns of itself (`csr`'s addresses are the caller's own arrays or these lists)."""
    var csr: KrylovCsr
    var held: SparseCsr32
    var offsets: List[Int32]
    var columns: List[Int32]
    var values: List[Float32]

    def __init__(out self):
        self.csr = KrylovCsr.none()
        self.held = SparseCsr32()
        self.offsets = List[Int32]()
        self.columns = List[Int32]()
        self.values = List[Float32]()

    def own(mut self, rows: Int, cols: Int):
        """`csr` over this object's own lists."""
        self.csr = KrylovCsr(rows, cols, Int(self.offsets[rows]), Int(self.offsets.unsafe_ptr()),
                             Int(self.columns.unsafe_ptr()), Int(self.values.unsafe_ptr()))

    def admitted(mut self):
        """`csr` over the admission's arrays."""
        self.csr = KrylovCsr(self.held.rows, self.held.cols, self.held.nnz, self.held.block[0], self.held.block[1],
                             self.held.block[2])


@always_inline
def sparse_summed_entry(values: F32Ptr, places: I32Ptr, starts: I32Ptr, dst: F32Ptr, e: Int):
    """Entry e of an ordered matrix from the caller's values (core/sparse_places.mojo): a value stored once is copied, the
    values of a repeated place are added in the order they are stored in."""
    var at = Int(starts.unsafe_load(e))
    var sum = values.unsafe_load(Int(places.unsafe_load(at)))
    for p in range(at + 1, Int(starts.unsafe_load(e + 1))):  # the place's other values
        sum = tf_add(sum, values.unsafe_load(Int(places.unsafe_load(p))))
    dst.unsafe_store(e, sum)


@always_inline
def sparse_dense_row(offsets: I32Ptr, columns: I32Ptr, values: F32Ptr, dst: F32Ptr, cols: Int, r: Int):
    """Row r of a CSR added into its zeroed dense row: the first value of a place is copied, any other added to it in stored
    order."""
    for e in range(Int(offsets.unsafe_load(r)), Int(offsets.unsafe_load(r + 1))):  # the row's entries
        var at = r * cols + Int(columns.unsafe_load(e))
        var held = dst.unsafe_load(at)
        var v = values.unsafe_load(e)
        dst.unsafe_store(at, v if bitcast[DType.uint32](held) == UInt32(0) else tf_add(held, v))


def _summed_operand(mut op: SparseOperand, d: SparseDesc, who: String) raises:
    """`op` as the CSR of a COO matrix, by the cell a device makes it with (spectral/sparse_lent.mojo)."""
    var ordered = SparsePlaces(d, who)
    var held = List[Float32]()
    var values = F32Ptr(unsafe_from_address=_values_f32(d, held))
    var entries = ordered.entries
    op.values = List[Float32](unsafe_uninit_length=max(entries, 1))
    if entries > 0:
        var places = I32Ptr(unsafe_from_address=Int(ordered.places.unsafe_ptr()))
        var starts = I32Ptr(unsafe_from_address=Int(ordered.starts.unsafe_ptr()))
        var dst = F32Ptr(unsafe_from_address=Int(op.values.unsafe_ptr()))
        var tasks = max(host_predict_task_count_work(entries, d.nnz), 1)
        var chunk = host_predict_chunk(entries, tasks)

        def part(t: Int) {imm values, imm places, imm starts, imm dst, imm entries, imm chunk}:
            for e in range(t * chunk, min(t * chunk + chunk, entries)):  # this task's entries
                sparse_summed_entry(values, places, starts, dst, e)

        host_parallelize(part, tasks)
    _ = len(held)  # read through its address above
    swap(op.offsets, ordered.offsets)
    swap(op.columns, ordered.columns)
    _ = ordered^
    op.own(d.rows, d.cols)


def sparse_operand(address: Int, dtype: Int, rows: Int, cols: Int, who: String) raises -> SparseOperand:
    """The matrix at `address` (a descriptor when the dtype word says so, else rows x cols float32 words)."""
    var op = SparseOperand()
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        var d = sparse_desc_read(address, rows, cols, who)
        if d.nnz > 0 and d.data == 0:
            raise Error("ValueError: mojolearn.sparse.linalg." + who
                + ": A needs its stored values (data is NULL, a pattern matrix)")
        if d.layout == SPARSE_COO:
            _summed_operand(op, d, who)
            return op^
        op.held = sparse_admit_csr32(d, who, True, False, False)
        op.admitted()
        return op^
    op.offsets = List[Int32](length=rows + 1, fill=Int32(0))
    if rows > 0 and cols > _I32_MAX // rows:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": a dense A holds at most 2^31 - 1 elements; give "
            + "it as a sparse matrix")
    var entries = sparse_dense_row_counts(rows, cols, address, Int(op.offsets.unsafe_ptr()))
    op.columns = List[Int32](unsafe_uninit_length=max(entries, 1))
    op.values = List[Float32](unsafe_uninit_length=max(entries, 1))
    if entries > 0:
        sparse_dense_fill(rows, cols, address, Int(op.offsets.unsafe_ptr()), Int(op.columns.unsafe_ptr()),
                          Int(op.values.unsafe_ptr()))
    op.own(rows, cols)
    return op^


def sparse_transposed(a: KrylovCsr, who: String) raises -> SparseOperand:
    """A^T: A's CSR arrays are the CSC arrays of its transpose, which the admission turns into a CSR."""
    var d = SparseDesc()
    d.layout = SPARSE_CSC
    d.rows = a.cols
    d.cols = a.rows
    d.nnz = a.entries
    d.data = a.values
    d.data_dtype = MEMBER_F32
    d.indices = a.columns
    d.index_dtype = MEMBER_I32
    d.pointers = a.offsets
    d.pointer_dtype = MEMBER_I32
    var op = SparseOperand()
    op.held = sparse_admit_csr32(d, who, True, False, False)
    op.admitted()
    return op^


def sparse_dense_words(address: Int, dtype: Int, rows: Int, cols: Int, who: String,
                       mut held: List[Float32]) raises -> Int:
    """The address of A as rows x cols float32 words: the caller's dense array, or a sparse one laid out in `held`."""
    if (dtype & SPARSE_LAYOUT_BIT) == 0:
        return address
    var d = sparse_desc_read(address, rows, cols, who)
    if d.data == 0 or d.data_dtype != MEMBER_F32 or rows < 1 or cols < 1 or rows > _I32_MAX // cols:
        # a pattern matrix, or values that are summed in their own dtype before the cast; and the refusals of a shape
        _ = sparse_densify(d, who, held)
        return Int(held.unsafe_ptr())
    # float32 values: by the cell a device lays its own out with (spectral/sparse_lent.mojo `lent_dense`)
    var op = sparse_operand(address, dtype, rows, cols, who)
    held = List[Float32](length=rows * cols, fill=Float32(0.0))
    var offsets = I32Ptr(unsafe_from_address=op.csr.offsets)
    var columns = I32Ptr(unsafe_from_address=op.csr.columns)
    var values = F32Ptr(unsafe_from_address=op.csr.values)
    var dst = F32Ptr(unsafe_from_address=Int(held.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(rows, rows + op.csr.entries), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def part(t: Int) {imm offsets, imm columns, imm values, imm dst, imm rows, imm cols, imm chunk}:
        for r in range(t * chunk, min(t * chunk + chunk, rows)):  # this task's rows
            sparse_dense_row(offsets, columns, values, dst, cols, r)

    host_parallelize(part, tasks)
    _ = op^  # read through its addresses above
    return Int(held.unsafe_ptr())


@always_inline
def sparse_row_sum(offsets: I32Ptr, values: F32Ptr, r: Int) -> Float32:
    """The sum of the magnitudes of row r, in stored order; -1 when it is not a finite float32."""
    var sum = Float32(0.0)
    for e in range(Int(offsets.unsafe_load(r)), Int(offsets.unsafe_load(r + 1))):  # the row's entries
        sum = tf_add(sum, abs(values.unsafe_load(e)))
    return sum if sum <= KRY_HUGE else Float32(-1.0)


def sparse_norm_text(who: String) -> String:
    return ("ValueError: mojolearn.sparse.linalg." + who + ": A must not contain infs or NaNs (or a row "
        + "whose sum of magnitudes passes float32's range)")


def sparse_row_norm(a: KrylovCsr, who: String) raises -> Float32:
    """The largest sum of magnitudes of a row (a bound of the matrix' norm); an infinity or a NaN in A is refused."""
    var offsets = a.offset_words()
    var values = a.value_words()
    var rows = a.rows
    var tasks = max(host_predict_task_count_work(rows, a.entries + rows), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var tops = List[Float32](length=tasks, fill=Float32(0.0))
    var top_at = f32_words(tops)

    def part(t: Int) {imm offsets, imm values, imm top_at, imm rows, imm chunk}:
        var top = Float32(0.0)
        for r in range(t * chunk, min(t * chunk + chunk, rows)):  # this task's rows
            var sum = sparse_row_sum(offsets, values, r)
            if sum < Float32(0.0):
                top = sum
                break
            top = max(top, sum)
        top_at.unsafe_store(t, top)

    host_parallelize(part, tasks)
    var top = Float32(0.0)
    for t in range(tasks):  # small-loop(the tasks' answers)
        if tops[t] < Float32(0.0):
            raise Error(sparse_norm_text(who))
        top = max(top, tops[t])
    return top


def sparse_unit_exponent(norm: Float32) -> Int:
    """The k with norm 2^k in [1/2, 1) (0 for a zero matrix): the eigenvalue solvers work on A 2^k, whose norm is at
    most 1, so that their fixed bounds are relative ones; the eigenvalues are given back times 2^-k, exactly."""
    return td_pow2_exponent(norm) - 1 if norm > Float32(0.0) else 0


def sparse_scaled(a: KrylovCsr, k: Int) raises -> List[Float32]:
    """The entries of A times 2^k."""
    return sparse_scaled_words(a.values, a.entries, k)


def sparse_mild_exponent(norm: Float32) -> Int:
    """`sparse_unit_exponent` for the linear solvers, whose tests are relative and need no norm of 1: 0 while the norm is
    within 2^-10 .. 2^10, where every square of a solve stays inside float32, so ordinary data is not copied. A power of
    two is exact: which side of the bound a norm falls on changes no bit of an answer that both sides can hold."""
    var k = sparse_unit_exponent(norm)
    return k if abs(k) > 10 else 0


def sparse_largest_word(address: Int, count: Int) raises -> Float32:
    """The largest magnitude of `count` finite float32 words."""
    var src = F32Ptr(unsafe_from_address=address)
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var tops = List[Float32](length=tasks, fill=Float32(0.0))
    var top_at = f32_words(tops)

    def part(t: Int) {imm src, imm top_at, imm count, imm chunk}:
        var top = Float32(0.0)
        for i in range(t * chunk, min(t * chunk + chunk, count)):  # this task's words
            top = max(top, abs(src.unsafe_load(i)))
        top_at.unsafe_store(t, top)

    host_parallelize(part, tasks)
    var top = Float32(0.0)
    for t in range(tasks):  # small-loop(the tasks' answers)
        top = max(top, tops[t])
    return top


def sparse_scaled_words(address: Int, count: Int, k: Int) raises -> List[Float32]:
    """`count` float32 words times 2^k."""
    var held = List[Float32](unsafe_uninit_length=max(count, 1))
    var src = F32Ptr(unsafe_from_address=address)
    var dst = f32_words(held)
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def part(t: Int) {imm src, imm dst, imm count, imm chunk, imm k}:
        for e in range(t * chunk, min(t * chunk + chunk, count)):  # this task's entries
            dst.unsafe_store(e, tf_ldexp(src.unsafe_load(e), k))

    host_parallelize(part, tasks)
    return held^


@always_inline
def sparse_augmented_offset(o1: I32Ptr, o2: I32Ptr, od: I32Ptr, upper: Int, entries: Int, r: Int):
    """Offset r of [[0, A], [A^T, 0]]: A's, of `upper` rows and `entries` entries, then its transpose's after them."""
    od.unsafe_store(r, o1.unsafe_load(r) if r < upper else Int32(entries) + o2.unsafe_load(r - upper))


@always_inline
def sparse_augmented_entry(c1: I32Ptr, c2: I32Ptr, cd: I32Ptr, v1: F32Ptr, v2: F32Ptr, vd: F32Ptr, upper: Int, entries: Int,
                           k: Int, e: Int):
    """Its entry e, times 2^k."""
    if e < entries:
        cd.unsafe_store(e, c1.unsafe_load(e) + Int32(upper))
        vd.unsafe_store(e, tf_ldexp(v1.unsafe_load(e), k))
    else:
        cd.unsafe_store(e, c2.unsafe_load(e - entries))
        vd.unsafe_store(e, tf_ldexp(v2.unsafe_load(e - entries), k))


def sparse_augmented_room(a: KrylovCsr, who: String) raises:
    """Whether the doubled matrix' places are int32 words."""
    if a.rows + a.cols > _I32_MAX - 1 or 2 * a.entries > _I32_MAX:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the sparse route holds at most 2^30 stored "
            + "entries")


def sparse_augmented(a: KrylovCsr, turned: KrylovCsr, k: Int, who: String) raises -> SparseOperand:
    """[[0, A], [A^T, 0]] times 2^k (rows + cols square) from A and its transpose, each row's columns in the order they
    are stored. (On a device: spectral/sparse_lent.mojo `lent_augmented`, the same cells.)"""
    sparse_augmented_room(a, who)
    var entries = a.entries
    var n = a.rows + a.cols
    var op = SparseOperand()
    op.offsets = List[Int32](unsafe_uninit_length=n + 1)
    op.columns = List[Int32](unsafe_uninit_length=max(2 * entries, 1))
    op.values = List[Float32](unsafe_uninit_length=max(2 * entries, 1))
    var upper = a.rows
    var o1 = a.offset_words()
    var o2 = turned.offset_words()
    var od = I32Ptr(unsafe_from_address=Int(op.offsets.unsafe_ptr()))
    var c1 = a.column_words()
    var c2 = turned.column_words()
    var cd = I32Ptr(unsafe_from_address=Int(op.columns.unsafe_ptr()))
    var v1 = a.value_words()
    var v2 = turned.value_words()
    var vd = f32_words(op.values)
    var lines = n + 1
    var line_tasks = max(host_predict_task_count_work(lines, lines), 1)
    var line_chunk = host_predict_chunk(lines, line_tasks)

    def line(t: Int) {imm o1, imm o2, imm od, imm upper, imm entries, imm lines, imm line_chunk}:
        for r in range(t * line_chunk, min(t * line_chunk + line_chunk, lines)):  # this task's offsets
            sparse_augmented_offset(o1, o2, od, upper, entries, r)

    host_parallelize(line, line_tasks)
    var total = 2 * entries
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def part(t: Int) {imm c1, imm c2, imm cd, imm v1, imm v2, imm vd, imm upper, imm entries, imm total, imm chunk,
                      imm k}:
        for e in range(t * chunk, min(t * chunk + chunk, total)):  # this task's entries
            sparse_augmented_entry(c1, c2, cd, v1, v2, vd, upper, entries, k, e)

    host_parallelize(part, tasks)
    op.own(n, n)
    return op^
