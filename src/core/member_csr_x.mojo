# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SPARSE X BETWEEN MEMBERS (lane w1095): how a composition hands a CSR on to a member that reads one (core/member_abi.mojo
MEMBER_CAN_X_CSR), never as rows x columns words. Python-free, host only: the core's CSR block is host words.

  member_csr_view    the view of a block at an address, as the host door makes it (core/member_host_sparse.mojo)
  member_csr_mark    the call flag that says X is one
  CsrRows            THE ROW GATHER of a sparse operand: the rows a fold (or any draw) takes, as a block of their own
  CsrStep            a step's sparse answer (core/sparse_result.mojo's four fields) as the next step's block

COST: a call of a dense X pays one bit test where a mark is asked. The gather is two passes over the drawn rows, the copy
split across the host's cores; its words are the drawn rows' entries."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.hostptr import f32_ptr, i32_ptr
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_X_CSR
from core.request_words import request_int
from core.result_array import ResultArray
from core.sparse_admit import SparseCsr32, SparseDesc, SPARSE_CSR, SPARSE_LAYOUT_BIT, sparse_admit_csr32, sparse_given


@always_inline
def member_csr_view(block: Int, rows: Int, cols: Int) -> MemberMatrix:
    """The rows x cols matrix whose CSR block ([indptr, indices, data, nnz]) is at `block`."""
    return MemberMatrix(block, rows, cols, SPARSE_LAYOUT_BIT | MEMBER_F32)


@always_inline
def member_csr_mark(mut call: MemberCall):
    """MEMBER_X_CSR on a call whose X is such a view; nothing for any other. One bit test."""
    if sparse_given(call.x):
        call.flags |= MEMBER_X_CSR


struct CsrRows(Movable):
    """The drawn rows of a CSR, as a CSR block of their own (none until `take`: no heap)."""

    var ptr: List[Int32]
    var idx: List[Int32]
    var val: List[Float32]
    var block: List[Int]

    def __init__(out self):
        self.ptr = List[Int32]()
        self.idx = List[Int32]()
        self.val = List[Float32]()
        self.block = List[Int]()

    def take(mut self, source: Int, index: Int, count: Int) raises -> Int:
        """The address of the block of the `count` rows of the block at `source` that the int32 row numbers at `index`
        name, in their order, repeats allowed; each row's entries stay in stored order. Read while this value is alive."""
        self.ptr = List[Int32](length=count + 1, fill=0)
        var total = 0
        var sp = i32_ptr(request_int(source, 0))
        if count > 0:
            var rows = i32_ptr(index)
            for i in range(count):  # small-loop(the row starts: a running sum, serial by nature, one add a drawn row)
                var r = Int(rows.unsafe_load(i))
                total += Int(sp.unsafe_load(r + 1)) - Int(sp.unsafe_load(r))
                if total > 2147483647:
                    raise Error("ValueError: the drawn rows of a sparse X store more than 2^31 - 1 entries (int32 offsets)")
                self.ptr[i + 1] = Int32(total)
        self.idx = List[Int32](unsafe_uninit_length=max(total, 1))  # every word a row stores is copied below
        self.val = List[Float32](unsafe_uninit_length=max(total, 1))
        if total > 0:
            var rows = i32_ptr(index)
            var si = i32_ptr(request_int(source, 1))
            var sv = f32_ptr(request_int(source, 2))
            var dp = i32_ptr(Int(self.ptr.unsafe_ptr()))
            var di = i32_ptr(Int(self.idx.unsafe_ptr()))
            var dv = f32_ptr(Int(self.val.unsafe_ptr()))
            var tasks = host_predict_task_count_work(count, 4 * (count + total))
            var chunk = (count + tasks - 1) // tasks

            def copy(t: Int) {imm rows, imm sp, imm si, imm sv, imm dp, imm di, imm dv, imm chunk, imm count}:
                for i in range(t * chunk, min(count, t * chunk + chunk)):  # this task's drawn rows
                    var begin = Int(sp.unsafe_load(Int(rows.unsafe_load(i))))
                    var at = Int(dp.unsafe_load(i))
                    for e in range(Int(dp.unsafe_load(i + 1)) - at):
                        di.unsafe_store(at + e, si.unsafe_load(begin + e))
                        dv.unsafe_store(at + e, sv.unsafe_load(begin + e))

            host_parallelize(copy, tasks)
        self.block = [Int(self.ptr.unsafe_ptr()), Int(self.idx.unsafe_ptr()), Int(self.val.unsafe_ptr()), total]
        return Int(self.block.unsafe_ptr())


struct CsrStep(Movable):
    """A step's sparse answer, held for the step that reads it: the four fields, whose values the block borrows, and the
    block's int32 offsets and columns."""

    var fields: List[ResultArray]
    var csr: SparseCsr32

    def __init__(out self, var fields: List[ResultArray], rows: Int, cols: Int) raises:
        """`fields`: data, indices, indptr and shape, as core/sparse_result.mojo `sparse_csr_fields` appends them."""
        if len(fields) != 4 or fields[2].rows != rows + 1:
            raise Error("mojolearn: internal error (please report it): a step's sparse answer is not a CSR of its rows")
        var d = SparseDesc()
        d.layout = SPARSE_CSR
        d.rows = rows
        d.cols = cols
        d.nnz = fields[0].rows
        d.data = Int(fields[0].data.unsafe_ptr()) if d.nnz > 0 else 0
        d.data_dtype = fields[0].dtype
        d.indices = Int(fields[1].data.unsafe_ptr())
        d.index_dtype = fields[1].dtype
        d.pointers = Int(fields[2].data.unsafe_ptr())
        d.pointer_dtype = fields[2].dtype
        self.csr = sparse_admit_csr32(d, "a Pipeline's step", True, False, False)
        self.fields = fields^  # (their words do not move with the list)

    def view(self) -> MemberMatrix:
        """The next step's X."""
        return member_csr_view(Int(self.csr.block.unsafe_ptr()), self.csr.rows, self.csr.cols)
