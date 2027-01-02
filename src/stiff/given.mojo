# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MATRIX ARGUMENTS OF A SPREAD INTEGRATION (lane S11; cut out of stiff/structure.mojo by lane w1461): `linear`, `mass` and the structure of the
Jacobian as the one form of stiff/structure.mojo (`StiffCsr`), read on the host once an integration, from a sparse descriptor or dense numbers, on the
host or the device. Apart from that file, whose host code over a matrix' places a coupled integration (coupling/) compiles too and which imports
the floor alone; what reads an argument here is sparse.linalg's (spectral/).

PARALLEL: the passes over rows and entries are split over the cores; the prefix sums are serial by their definition. State: none."""
from core.d64_words import dto_f32, dw
from core.device_lent import lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.host_column import host_items
from core.lent_sparse import HomeSparse
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_desc_read
from operators.words import ON_HEAD, OW_HEAD, OperatorView, op_double, op_int, op_words
from spectral.sparse_lent import lent_home_operand, operand_there
from spectral.sparse_operand import sparse_operand
from stiff.structure import StiffCsr, StiffStored, stiff_in_order


def stiff_matrix(address: Int, dtype: Int, n: Int, who: String) raises -> StiffCsr:
    """The n x n matrix argument at `address`, a sparse descriptor or dense float32 numbers; one on the device comes home for it, once, counted
    (spectral/sparse_lent.mojo `lent_home_operand`): the ordering and the places are made of its structure on the host. A dense float64 one is
    rounded to float32, a number a place."""
    if (dtype & SPARSE_LAYOUT_BIT) == 0 and (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F64:
        var made = stiff_matrix_wide(address, dtype, n, who)
        made.val = _rounded(made.wide)
        made.wide.clear()
        return made^
    var at = address
    var kind = dtype
    if operand_there(address, dtype):
        var home = lent_home_operand(address, dtype, n, n)
        at = home.address()
        kind = home.dtype
        var made = _of_operand(at, kind, n, who)
        _ = home^  # read through its address above
        return made^
    return _of_operand(at, kind, n, who)


def _of_operand(address: Int, dtype: Int, n: Int, who: String) raises -> StiffCsr:
    var op = sparse_operand(address, dtype, n, n, who)
    var made = StiffCsr(n)
    var entries = op.csr.entries
    var offsets = op.csr.offset_words()
    var columns = op.csr.column_words()
    var values = op.csr.value_words()
    made.idx = List[Int32](unsafe_uninit_length=max(entries, 1))
    made.val = List[Float32](unsafe_uninit_length=max(entries, 1))

    def row(r: Int) {mut made, imm offsets, imm columns, imm values}:
        made.ptr[r + 1] = offsets.unsafe_load(r + 1)
        for e in range(Int(offsets.unsafe_load(r)), Int(offsets.unsafe_load(r + 1))):
            made.idx[e] = columns.unsafe_load(e)
            made.val[e] = values.unsafe_load(e)

    host_items(row, n, entries + n)
    _ = op^  # read through its addresses above
    return stiff_in_order(made^)


def stiff_matrix_wide(address: Int, dtype: Int, n: Int, who: String) raises -> StiffCsr:
    """`stiff_matrix` of a float64 run (`StiffCsr.wide`): the numbers as they were given, float64 or ones that float64 holds exactly."""
    if (dtype & SPARSE_LAYOUT_BIT) == 0:
        var double = (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F64
        if not on_device(dtype):
            if double:
                return _dense_wide[DType.float64](address, n)
            return _dense_wide[DType.float32](address, n)
        if double:
            var words = lent_home[DType.float64](address, n * n)
            var made = _dense_wide[DType.float64](Int(words.unsafe_ptr()), n)
            _ = len(words)  # read through its address above
            return made^
        var words = lent_home(address, n * n)
        var made = _dense_wide[DType.float32](Int(words.unsafe_ptr()), n)
        _ = len(words)  # likewise
        return made^
    var home = HomeSparse()
    var at = home.address_of(address)  # (the caller's own, where nothing of it is on the device)
    var d = sparse_desc_read(at, n, n, who)
    if d.nnz > 0 and d.data == 0:
        raise Error("ValueError: mojolearn." + who + " needs its stored values (data is NULL, a pattern matrix)")
    var places = StiffStored(at, dtype, n, who)
    var made = StiffCsr(n)
    for u in range(places.count):  # serial by its definition: a count by rows
        made.ptr[Int(places.rows[u]) + 1] += Int32(1)
    for r in range(n):  # serial by its definition: each offset needs the previous
        made.ptr[r + 1] += made.ptr[r]
    var free = made.ptr.copy()
    made.idx = List[Int32](length=max(places.count, 1), fill=Int32(0))
    var order = List[Int32](length=max(places.count, 1), fill=Int32(0))
    for u in range(places.count):  # serial by its definition: a stable order by rows
        var r = Int(places.rows[u])
        made.idx[Int(free[r])] = places.cols[u]
        order[Int(free[r])] = Int32(u)
        free[r] += Int32(1)
    if d.data_dtype == MEMBER_F64:
        made.wide = _wide_at[DType.float64](d.data, order, places.count)
    elif d.data_dtype == MEMBER_F32:
        made.wide = _wide_at[DType.float32](d.data, order, places.count)
    elif d.data_dtype == MEMBER_I32:
        made.wide = _wide_at[DType.int32](d.data, order, places.count)
    elif d.data_dtype == MEMBER_I64:
        made.wide = _wide_at[DType.int64](d.data, order, places.count)
    else:
        raise Error("TypeError: mojolearn." + who + " holds real numbers (float32, float64, int32 or int64)")
    _ = len(home.words)  # the parts it brought home are read through the descriptor's addresses above
    return stiff_in_order(made^)


def stiff_matrix_of(a: OperatorView) raises -> StiffCsr:
    """The square matrix that a linear operator of float64 numbers is (its root's kind ON_MATRIX: operators/words.mojo)."""
    var p = op_words(a.address)
    var body = OW_HEAD + ON_HEAD
    var made = StiffCsr(a.rows)
    var entries = op_int(p, body)
    var offsets = body + 1
    var columns = offsets + a.rows + 1
    var numbers = columns + entries
    made.idx = List[Int32](length=max(entries, 1), fill=Int32(0))
    made.wide = List[UInt64](length=max(entries, 1), fill=UInt64(0))

    def row(r: Int) {mut made, imm p, imm offsets, imm columns, imm numbers}:
        made.ptr[r + 1] = Int32(op_int(p, offsets + r + 1))
        for e in range(op_int(p, offsets + r), op_int(p, offsets + r + 1)):
            made.idx[e] = Int32(op_int(p, columns + e))
            made.wide[e] = op_double(p, numbers + 2 * e)

    host_items(row, a.rows, entries + a.rows)
    return stiff_in_order(made^)


def _rounded(numbers: List[UInt64]) -> List[Float32]:
    """The float32 nearest to each."""
    var count = len(numbers)
    var made = List[Float32](length=count, fill=Float32(0))

    def one(e: Int) {mut made, imm numbers}:
        made[e] = dto_f32(numbers[e])

    host_items(one, count, count)
    return made^


def _wide_at[D: DType](address: Int, order: List[Int32], count: Int) -> List[UInt64]:
    """Number order[e] of the array at `address`, as float64 words."""
    var given = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=address)
    var made = List[UInt64](length=max(count, 1), fill=UInt64(0))

    def one(e: Int) {mut made, imm order, imm given}:
        made[e] = dw(Float64(given[unsafe_offset=Int(order[e])]))

    host_items(one, count, count)
    return made^


def _dense_wide[D: DType](address: Int, n: Int) -> StiffCsr:
    """The numbers of the n x n array at `address` that are not 0 (a NaN among them), row by row."""
    var given = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=address)
    var made = StiffCsr(n)

    def count(r: Int) {mut made, imm given, imm n}:
        var kept = 0
        for c in range(n):
            kept += 1 if given[unsafe_offset=r * n + c] != 0 else 0
        made.ptr[r + 1] = Int32(kept)

    host_items(count, n, n * n)
    for r in range(n):  # serial by its definition: each offset needs the previous
        made.ptr[r + 1] += made.ptr[r]
    made.idx = List[Int32](length=max(made.nnz(), 1), fill=Int32(0))
    made.wide = List[UInt64](length=max(made.nnz(), 1), fill=UInt64(0))

    def fill(r: Int) {mut made, imm given, imm n}:
        var at = Int(made.ptr[r])
        for c in range(n):
            var v = given[unsafe_offset=r * n + c]
            if v != 0:
                made.idx[at] = Int32(c)
                made.wide[at] = dw(Float64(v))
                at += 1

    host_items(fill, n, n * n)
    return made^
