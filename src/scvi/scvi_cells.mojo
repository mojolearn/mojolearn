# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`indices` of SCVI's queries (lane w1415; refused before): the cells of X, batch and labels a query reads, in the order given, a
cell named twice read twice. The query answers as X[indices], batch[indices] and labels[indices] would: the rows are gathered
once, before the upload, out of the caller's arrays as they lie (any dtype, C or Fortran order, or a CSR's rows), and nothing of
another cell is sent to the executor. A query without `indices` runs none of this.

parallel: the rows go in contiguous tasks over the host's cores (core/host_predict_threads.mojo); only the offsets of a CSR's
kept rows are a running sum, one addition a cell."""
from std.memory import unsafe_memcpy
from core.cast_in import CastIn, CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.scvi_types import ScviCounts

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _INTP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _rows_of(src: CastIn, at: List[Int]) -> List[UInt8]:
    """Rows `at` (each below src.rows) of `src`, as C-order bytes of its own dtype."""
    var kept = len(at)
    var item = src.itemsize
    var cols = src.cols
    var width = cols * item
    var out = List[UInt8](unsafe_uninit_length=kept * width)
    var dst = Int(out.unsafe_ptr())
    var place = _INTP(unsafe_from_address=Int(at.unsafe_ptr()))
    var base = src.addr
    var s0 = src.s0
    var s1 = src.s1
    var tasks = host_predict_task_count_work(kept, kept * cols)
    var chunk = host_predict_chunk(kept, tasks)

    def task(t: Int) {imm place, imm base, imm s0, imm s1, imm item, imm cols, imm width, imm dst, imm chunk, imm kept}:
        for r in range(t * chunk, min((t + 1) * chunk, kept)):  # native input marshaling: this task's cells
            var row = base + place[unsafe_offset=r] * s0
            if s1 == item:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + r * width), src=_U8P(unsafe_from_address=row), count=width)
                continue
            for c in range(cols):  # native input marshaling: a Fortran-order row's elements
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + r * width + c * item),
                              src=_U8P(unsafe_from_address=row + c * s1), count=item)

    host_parallelize(task, tasks)
    _ = len(at)
    return out^


struct ScviCells(Movable):
    """The kept cells' X, batch and labels, owned: the query holds this until its run has ended."""
    var x: List[UInt8]
    var indptr: List[Int64]
    var indices: List[UInt8]
    var batch: List[UInt8]
    var labels: List[UInt8]

    def __init__(out self):
        self.x = List[UInt8]()
        self.indptr = List[Int64]()
        self.indices = List[UInt8]()
        self.batch = List[UInt8]()
        self.labels = List[UInt8]()

    def counts(mut self, x: ScviCounts, at: List[Int]) raises -> ScviCounts:
        """X's rows `at`, held here."""
        var kept = len(at)
        if not x.csr:
            self.x = _rows_of(x.x, at)
            var width = x.cols * x.x.itemsize
            return ScviCounts(CastIn(Int(self.x.unsafe_ptr()), x.x.kind, x.x.itemsize, kept, x.cols, width, x.x.itemsize))
        # a CSR as scvi_member.mojo `_sparse_counts` admits it: int64 offsets, int32 columns, float32 values
        var offsets = _I64P(unsafe_from_address=x.indptr.addr)
        self.indptr = List[Int64](length=kept + 1, fill=Int64(0))
        for r in range(kept):  # native input marshaling: a running sum over the kept cells
            self.indptr[r + 1] = self.indptr[r] + offsets[unsafe_offset=at[r] + 1] - offsets[unsafe_offset=at[r]]
        var nnz = Int(self.indptr[kept])
        if nnz == 0:
            raise Error("ValueError: SCVI: the cells of indices store no counts in the sparse X")
        if nnz >= 2147483647:
            raise Error("ValueError: SCVI: a sparse X takes fewer than 2^31 stored values")
        self.indices = List[UInt8](unsafe_uninit_length=nnz * 4)
        self.x = List[UInt8](unsafe_uninit_length=nnz * 4)
        var place = _INTP(unsafe_from_address=Int(at.unsafe_ptr()))
        var starts = _I64P(unsafe_from_address=Int(self.indptr.unsafe_ptr()))
        var columns_to = Int(self.indices.unsafe_ptr())
        var values_to = Int(self.x.unsafe_ptr())
        var columns_from = x.indices.addr
        var values_from = x.data.addr
        var tasks = host_predict_task_count_work(kept, 2 * nnz)
        var chunk = host_predict_chunk(kept, tasks)

        def task(t: Int) {imm place, imm starts, imm offsets, imm columns_to, imm values_to, imm columns_from,
                          imm values_from, imm chunk, imm kept}:
            for r in range(t * chunk, min((t + 1) * chunk, kept)):  # native input marshaling: this task's cells
                var source = 4 * Int(offsets[unsafe_offset=place[unsafe_offset=r]])
                var start = 4 * Int(starts[unsafe_offset=r])
                var size = 4 * Int(starts[unsafe_offset=r + 1]) - start
                unsafe_memcpy(dest=_U8P(unsafe_from_address=columns_to + start),
                              src=_U8P(unsafe_from_address=columns_from + source), count=size)
                unsafe_memcpy(dest=_U8P(unsafe_from_address=values_to + start),
                              src=_U8P(unsafe_from_address=values_from + source), count=size)

        host_parallelize(task, tasks)
        _ = len(at)
        return ScviCounts(CastIn(Int(self.indptr.unsafe_ptr()), CAST_KIND_SIGNED, 8, kept + 1, 1, 8, 8),
                          CastIn(columns_to, CAST_KIND_SIGNED, 4, nnz, 1, 4, 4),
                          CastIn(values_to, CAST_KIND_FLOAT, 4, nnz, 1, 4, 4), kept, x.cols, nnz)

    def codes(mut self, codes: CastIn, cells: Int, at: List[Int], of_labels: Bool) raises -> CastIn:
        """The kept cells' codes of `batch` or `labels`, held here; none given stays none."""
        if codes.addr == 0:
            return codes
        if codes.rows != cells:
            raise Error("ValueError: SCVI: " + ("labels" if of_labels else "batch") + " must hold one code per cell")
        var bytes = _rows_of(codes, at)
        var address = Int(bytes.unsafe_ptr())
        if of_labels:
            self.labels = bytes^
        else:
            self.batch = bytes^
        return CastIn(address, codes.kind, codes.itemsize, len(at), 1, codes.itemsize, codes.itemsize)
