# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse X of LogisticRegression, LinearSVC and LinearSVR as their solver reads it: the core's CSR block
(core/member_abi.mojo MEMBER_X_CSR) with each row's columns ascending and no place stored twice, so one matrix has one
answer however it was stored (a CSR, a CSC or a COO, its entries in any order, a value in parts). Python-free, host only."""
from core.decomp_csr_impl import csr_rows_ascending
from core.request_words import request_int
from core.sparse_coo_csr_impl import sparse_coo_to_csr_summed, sparse_expand_major
from core.member_abi import MemberCall, MEMBER_X_CSR


def qn_sparse(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """X is the core's CSR block: `call.x.data` its address, which the QN requests carry as they carry a dense X's
    (glm/logistic_native_api.mojo QnFitRequest.csr). One bit test."""
    return (call[].flags & MEMBER_X_CSR) != 0


struct SummedRows(Movable):
    """The words of a block made here; none for a matrix that has the form already."""

    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var block: List[Int]

    def __init__(out self):
        self.ptr = List[Int32]()
        self.idx = List[Int32]()
        self.val = List[Float32]()
        self.block = List[Int]()

    def of(mut self, block: Int, rows: Int, cols: Int) raises -> Int:
        """The address of the block the solver reads for the one at `block`: itself where every row's columns ascend (one
        parallel pass over the columns), else a copy whose repeated entries are added in stored order. Once a call given
        a sparse X; read while this value is alive."""
        var ptr = request_int(block, 0)
        var idx = request_int(block, 1)
        var nnz = request_int(block, 3)
        if rows < 1 or cols < 1 or nnz < 1 or csr_rows_ascending(ptr, idx, rows):
            return block
        var row_of = List[Int32](length=nnz, fill=0)
        sparse_expand_major(rows, nnz, ptr, Int(row_of.unsafe_ptr()))
        self.ptr = List[Int32](length=rows + 1, fill=0)
        self.idx = List[Int32](length=nnz, fill=0)
        self.val = List[Float32](length=nnz, fill=0)
        var kept = sparse_coo_to_csr_summed(rows, cols, nnz, Int(row_of.unsafe_ptr()), idx, request_int(block, 2),
                                            Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()),
                                            Int(self.val.unsafe_ptr()))
        _ = len(row_of)  # read through its address above
        if kept < 0:
            raise Error("mojolearn: internal error (please report it): an admitted sparse X has an entry outside its shape")
        self.block = [Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()), Int(self.val.unsafe_ptr()), kept]
        return Int(self.block.unsafe_ptr())
