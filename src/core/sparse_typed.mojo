# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE'S SPARSE CONVERSIONS OVER LISTS (lane w781, 2026-12-23): core/sparse_admit.mojo's admission and
core/sparse_coo_csr_impl.mojo's stable grouping take and give host addresses, because a member's request carries words.
A function that holds lists calls the forms here and takes no address of its own; the addresses are taken in this file
alone. The bodies are those files', called once per form. The values are float64, for a function whose answer must be
exact for the numbers given (the admission's own form casts them to float32). A leaf of its own, so the two shared files,
which every library compiles, do not change. No state."""
from core.host_column import host_items
from core.hostptr import read_i32
from core.member_convert import member_convert
from core.member_dtypes import MEMBER_F64
from core.sparse_admit import sparse_desc_read, sparse_coo_triples
from core.sparse_coo_csr_impl import sparse_coo_to_csr_of


struct SparseTriples64(Movable):
    """A matrix's entries in stored order: row, column, value."""
    var rows: List[Int32]
    var cols: List[Int32]
    var vals: List[Float64]

    def __init__(out self):
        self.rows = List[Int32]()
        self.cols = List[Int32]()
        self.vals = List[Float64]()


def sparse_triples64(address: Int, rows: Int, cols: Int, est: String) raises -> SparseTriples64:
    """The entries of the mojolearn_sparse descriptor at `address` (CSR, CSC or COO; the structure checked), values of any
    dtype as float64 (a pattern's: 1). Once per call."""
    var desc = sparse_desc_read(address, rows, cols, est)
    var data = desc.data
    desc.data = 0  # (the structure alone: the values are read below, not cast to float32)
    var held = sparse_coo_triples(desc, est)
    var got = SparseTriples64()
    if desc.nnz == 0:
        return got^
    got.rows = read_i32(held.block[0], desc.nnz)
    got.cols = read_i32(held.block[1], desc.nnz)
    _ = held^  # read through its addresses above
    got.vals = List[Float64](length=desc.nnz, fill=1.0)
    if data != 0:
        member_convert(data, desc.data_dtype, 1, Int(got.vals.unsafe_ptr()), MEMBER_F64, desc.nnz, 1, False)
    return got^


def dense_triples64[o: Origin, //](src: Pointer[Float64, o], rows: Int, cols: Int) -> SparseTriples64:
    """The entries of a row-major dense matrix that are not 0 (a NaN is an entry), row by row. Rows over the host's
    cores."""
    var got = SparseTriples64()
    var ends = List[Int](length=rows + 1, fill=0)
    var pe = ends.unsafe_ptr()

    def count(i: Int) {imm src, imm cols, imm pe}:
        var c = 0
        for j in range(cols):  # row i
            if src[unsafe_offset=i * cols + j] != 0.0:
                c += 1
        pe[unsafe_offset=i + 1] = c

    host_items(count, rows, rows * cols)
    for i in range(rows):  # the running sum (serial by nature)
        ends[i + 1] += ends[i]
    var nnz = ends[rows]
    got.rows = List[Int32](length=nnz, fill=Int32(0))
    got.cols = List[Int32](length=nnz, fill=Int32(0))
    got.vals = List[Float64](length=nnz, fill=0.0)
    var pr = got.rows.unsafe_ptr()
    var pc = got.cols.unsafe_ptr()
    var pv = got.vals.unsafe_ptr()

    def fill(i: Int) {imm src, imm cols, imm pe, imm pr, imm pc, imm pv}:
        var at = pe[unsafe_offset=i]
        for j in range(cols):  # row i
            var v = src[unsafe_offset=i * cols + j]
            if v != 0.0:
                pr[unsafe_offset=at] = Int32(i)
                pc[unsafe_offset=at] = Int32(j)
                pv[unsafe_offset=at] = v
                at += 1

    host_items(fill, rows, rows * cols)
    return got^


def group_stable(
    groups: Int, minors: Int, group: List[Int32], minor: List[Int32], mut starts: List[Int32], mut order: List[Int32]
) raises:
    """The entries (group[e], minor[e]) brought together by group, each group's in the order given: `starts` the groups'
    offsets (groups + 1), `order` the entries' numbers. The stable parallel counting sort of the sparse conversions."""
    var count = len(group)
    starts = List[Int32](length=groups + 1, fill=Int32(0))
    order = List[Int32](length=max(count, 1), fill=Int32(0))
    if count == 0:
        return
    var moved = List[Int32](length=count, fill=Int32(0))
    if sparse_coo_to_csr_of[True](groups, minors, count, Int(group.unsafe_ptr()), Int(minor.unsafe_ptr()), 0,
                                  Int(starts.unsafe_ptr()), Int(moved.unsafe_ptr()), 0, Int(order.unsafe_ptr())) != 0:
        raise Error("ValueError: mojolearn: the graph holds an index outside its shape")
    _ = len(group)  # read through their addresses above
    _ = len(minor)
    _ = len(moved)
