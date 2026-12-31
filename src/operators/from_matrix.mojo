# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MATRIX ARGUMENT AS A LINEAR OPERATOR (lane w1188; a leaf since lane w1204, 2026-12-31): the nonzeros of a dense array, the
entries of a sparse matrix, or an operator as it is. sparse.linalg.aslinearoperator's body (operators/operator_fn_entry.mojo),
which the multigrid setup reads its matrix by too (multigrid/multigrid_fn_entry.mojo). Host code, once a call. State: none."""
from core.fn_entry_kit import FN_U32, fn_lent
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_admit_csr32, sparse_desc_read
from core.sparse_coo_csr_impl import sparse_dense_fill, sparse_dense_row_counts
from operators.words import operator_admit, operator_banded, operator_blocked, operator_matrix

comptime _MOST = 2147483647


def operator_of_parts(data: Int, dims: List[Int], shape: Int, shape_count: Int, offsets: Int, offset_count: Int, indices: Int,
                      index_count: Int, pointers: Int, pointer_count: Int, who: String) raises -> List[UInt32]:
    """The operator of a dia matrix (data (diagonals, width) and offsets) or of a bsr one (data (blocks, rows, columns), indices and
    indptr) of `shape`, at host addresses (float32; int32; the shape int64): a node of its own, whose product is the format's
    own kernel. The counts are held against one another here and what the arrays say is checked as every operator's words are."""
    var where = String("mojolearn.sparse.linalg.") + who
    var blocks = pointers != 0
    if shape == 0 or shape_count != 2 or data == 0 or blocks == (offsets != 0):
        raise Error("TypeError: " + where + ": A is a matrix, sparse or dense, or a LinearOperator; a dia matrix is given by its "
            + "arrays data, shape and offsets, a bsr one by data, shape, indices and indptr")
    var extents = fn_lent[DType.int64](shape, 2)
    var rows = Int(extents[0])
    var cols = Int(extents[1])
    if rows < 1 or cols < 1 or rows > _MOST - 1 or cols > _MOST - 1:
        raise Error("ValueError: " + where + ": A must have at least one row and one column, and fewer than 2^31 - 1")
    var words: List[UInt32]
    if blocks:
        if len(dims) != 3 or dims[1] < 1 or dims[2] < 1 or index_count != dims[0] or rows % max(dims[1], 1) != 0 or (
                cols % max(dims[2], 1) != 0) or pointer_count != rows // dims[1] + 1:
            raise Error("ValueError: " + where + ": the data, indices and indptr of a bsr matrix do not go together")
        words = operator_blocked(rows, cols, dims[1], dims[2], dims[0], pointers, indices, data)
    else:
        if len(dims) != 2 or offset_count != dims[0] or dims[0] < 1 or dims[1] < 1:
            raise Error("ValueError: " + where + ": the data and offsets of a dia matrix do not go together")
        words = operator_banded(rows, cols, dims[0], dims[1], offsets, data)
    _ = operator_admit(Int(words.unsafe_ptr()), len(words), who, String("A"))
    return words^


def matrix_refusals(rank: Int, rows: Int, cols: Int, dense: Bool, who: String) raises:
    """What no matrix argument A of sparse.linalg's function `who` may be, wherever its numbers lie."""
    var where = String("mojolearn.sparse.linalg.") + who
    if rank == 1:
        raise Error("ValueError: " + where + ": A has one axis; it is a matrix, sparse or dense, or a LinearOperator")
    if rows < 1 or cols < 1:
        raise Error("ValueError: " + where + ": A must have at least one row and one column")
    if dense and cols > _MOST // rows:
        raise Error("ValueError: " + where + ": a dense A holds at most 2^31 - 1 elements; give it as a sparse matrix")


def operator_of_matrix(address: Int, dtype: Int, rank: Int, rows: Int, cols: Int, who: String) raises -> List[UInt32]:
    """The operator of argument A of sparse.linalg's function `who`, at a host address: a sparse descriptor where its dtype word
    says so (a CSC's or COO's entries grouped by row), rows x cols float32 words, or `rows` uint32 ones."""
    var where = String("mojolearn.sparse.linalg.") + who
    if dtype == FN_U32:  # an operator already: scipy's aslinearoperator answers it as it is
        _ = operator_admit(address, rows, who, String("A"))
        var words = List[UInt32](capacity=rows)
        words.extend(fn_lent[DType.uint32](address, rows))
        return words^
    matrix_refusals(rank, rows, cols, (dtype & SPARSE_LAYOUT_BIT) == 0, who)
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        var d = sparse_desc_read(address, rows, cols, who)
        if d.nnz > 0 and d.data == 0:
            raise Error("ValueError: " + where + ": A needs its stored values (data is NULL, a pattern matrix)")
        var held = sparse_admit_csr32(d, who, True, False, False)
        var words = operator_matrix(rows, cols, held.nnz, held.block[0], held.block[1], held.block[2])
        _ = held^  # read through its addresses above
        return words^
    var offsets = List[Int32](length=rows + 1, fill=Int32(0))
    var entries = sparse_dense_row_counts(rows, cols, address, Int(offsets.unsafe_ptr()))
    var columns = List[Int32](unsafe_uninit_length=max(entries, 1))
    var values = List[Float32](unsafe_uninit_length=max(entries, 1))
    if entries > 0:
        sparse_dense_fill(rows, cols, address, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()))
    var words = operator_matrix(rows, cols, entries, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()),
                                Int(values.unsafe_ptr()))
    _ = len(offsets)  # read through their addresses above
    _ = len(columns)
    _ = len(values)
    return words^
