# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE VALUES OF AN UNORDERED SPARSE MATRIX GO (lane w990a): the structure of a CSR, CSC or COO matrix put in order (the
rows of a CSR, each row's columns ascending strictly) without reading a value, and for every entry of it the places of the
caller's values that it is the sum of, in the order they are stored in. A caller whose values lie on the device then makes
the entries there, one thread an entry, and no value crosses; one whose values are host words makes them with the same cell.

WHERE IT RUNS. A matrix' index arrays are host arrays on every column (a session brings one that is not home when the call's
arguments are unpacked), and the core's one admission checks them there; this is that admission's grouping
(core/sparse_coo_csr_impl.mojo `sparse_coo_to_csr_summed`: two stable counting sorts, by column and then by row, split over
the host's cores) with the places in the values' stead. Once a call, before any step of a solve. No state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.sparse_admit import (
    SPARSE_COO, SPARSE_CSC, SPARSE_CSR, SparseCsr32, SparseDesc, _bound_text, _coo_bounds_text, _index_words,
    sparse_admit_csr32,
)
from core.pinned_scalar import pk_a
from core.sparse_coo_csr_impl import sparse_coo_to_csr_of, sparse_expand_major

comptime _I32_MAX = 2147483647
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


@always_inline
def sparse_place_sum(values: _F32P, places: _I32P, starts: _I32P, e: Int) -> Float32:
    """The number of entry e of an ordered matrix (`SparsePlaces`) from the caller's values: one stored once is copied, those of a
    repeated place are added in the order they are stored in. One body for the host's loops and a device's threads."""
    var at = Int(starts[unsafe_offset=e])
    var sum = values[unsafe_offset=Int(places[unsafe_offset=at])]
    for t in range(at + 1, Int(starts[unsafe_offset=e + 1])):  # the place's other values
        sum = pk_a(sum, values[unsafe_offset=Int(places[unsafe_offset=t])])
    return sum


struct SparsePlaces(Movable):
    """The ordered structure: `offsets` (rows + 1) and `columns` of its `entries` entries. Entry e is the sum of the caller's
    values at places[starts[e]], .., places[starts[e + 1] - 1], added in that order."""
    var rows: Int
    var cols: Int
    var entries: Int
    var offsets: List[Int32]
    var columns: List[Int32]
    var starts: List[Int32]
    var places: List[Int32]

    def __init__(out self, d: SparseDesc, who: String) raises:
        """Of the matrix `d`; the admission's refusals, `who` naming the function."""
        self.rows = d.rows
        self.cols = d.cols
        self.entries = 0
        if d.nnz > _I32_MAX or d.rows > _I32_MAX - 1 or d.cols > _I32_MAX - 1:
            raise Error(_bound_text(who))
        self.offsets = List[Int32](length=d.rows + 1, fill=Int32(0))
        self.columns = List[Int32](length=1, fill=Int32(0))
        self.starts = List[Int32](length=1, fill=Int32(0))
        self.places = List[Int32](length=1, fill=Int32(0))
        # the row and the column of every stored value
        var row_words = List[Int32]()
        var col_words = List[Int32]()
        var rows_at = 0
        var cols_at = 0
        var admitted = SparseCsr32()
        if d.layout == SPARSE_COO:
            rows_at = _index_words(d.pointers, d.pointer_dtype, d.nnz, d.shift(), row_words, who)
            cols_at = _index_words(d.indices, d.index_dtype, d.nnz, d.shift(), col_words, who)
        else:
            # a CSC's arrays are the CSR arrays of the transpose
            var lines = d.copy()
            lines.layout = SPARSE_CSR
            if d.layout == SPARSE_CSC:
                lines.rows = d.cols
                lines.cols = d.rows
            admitted = sparse_admit_csr32(lines, who, False, False, False)
            row_words = List[Int32](unsafe_uninit_length=max(d.nnz, 1))
            if d.nnz > 0:
                sparse_expand_major(lines.rows, d.nnz, admitted.block[0], Int(row_words.unsafe_ptr()))
            rows_at = Int(row_words.unsafe_ptr())
            cols_at = admitted.block[1]
            if d.layout == SPARSE_CSC:
                swap(rows_at, cols_at)
        if d.nnz == 0 or d.rows < 1 or d.cols < 1:
            if d.nnz > 0:
                raise Error(_coo_bounds_text(who, d.rows, d.cols))
            return
        # by column, equal columns in stored order; then by row, which leaves each row's columns ascending and equal
        # places in stored order
        var heads = List[Int32](length=d.cols + 1, fill=Int32(0))
        var minor = List[Int32](unsafe_uninit_length=d.nnz)
        var first = List[Int32](unsafe_uninit_length=d.nnz)
        if sparse_coo_to_csr_of[True](d.cols, d.rows, d.nnz, cols_at, rows_at, 0, Int(heads.unsafe_ptr()),
                                      Int(minor.unsafe_ptr()), 0, Int(first.unsafe_ptr())) != 0:
            raise Error(_coo_bounds_text(who, d.rows, d.cols))
        _ = len(row_words)  # read through rows_at and cols_at above, as the admission's arrays are
        _ = len(col_words)
        _ = admitted^
        var major = List[Int32](unsafe_uninit_length=d.nnz)
        sparse_expand_major(d.cols, d.nnz, Int(heads.unsafe_ptr()), Int(major.unsafe_ptr()))
        _ = len(heads)
        var lines = List[Int32](length=d.rows + 1, fill=Int32(0))
        var each = List[Int32](unsafe_uninit_length=d.nnz)
        var second = List[Int32](unsafe_uninit_length=d.nnz)
        if sparse_coo_to_csr_of[True](d.rows, d.cols, d.nnz, Int(minor.unsafe_ptr()), Int(major.unsafe_ptr()), 0,
                                      Int(lines.unsafe_ptr()), Int(each.unsafe_ptr()), 0, Int(second.unsafe_ptr())) != 0:
            raise Error(_coo_bounds_text(who, d.rows, d.cols))
        _ = len(minor)
        _ = len(major)
        self._merge(lines, each, first, second)

    def _merge(mut self, lines: List[Int32], each: List[Int32], first: List[Int32], second: List[Int32]) raises:
        """Equal neighbours of a row made one entry. `lines` and `each`: the ordered offsets and columns, repeated entries
        among them; stored value first[second[p]] is the one at place p of them."""
        var rows = self.rows
        var count = len(each)
        var tasks = max(host_predict_task_count_work(rows, count + rows), 1)
        var chunk = host_predict_chunk(rows, tasks)
        var offsets = List[Int32](length=rows + 1, fill=Int32(0))

        def distinct(t: Int) {mut offsets, imm lines, imm each, imm rows, imm chunk}:
            for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
                var kept = 0
                var begin = Int(lines[r])
                for p in range(begin, Int(lines[r + 1])):
                    if p == begin or each[p] != each[p - 1]:
                        kept += 1
                offsets[r + 1] = Int32(kept)

        host_parallelize(distinct, tasks)
        for r in range(rows):  # driver-loop: prefix sum over rows (serial by nature: each offset needs the previous)
            offsets[r + 1] += offsets[r]
        var entries = Int(offsets[rows])
        var columns = List[Int32](unsafe_uninit_length=max(entries, 1))
        var starts = List[Int32](unsafe_uninit_length=entries + 1)
        var places = List[Int32](unsafe_uninit_length=max(count, 1))
        starts[entries] = Int32(count)

        def fill(t: Int) {mut columns, mut starts, mut places, imm offsets, imm lines, imm each, imm first, imm second,
                          imm rows, imm chunk}:
            for r in range(t * chunk, min((t + 1) * chunk, rows)):  # parallel: this task's rows
                var at = Int(offsets[r])
                var begin = Int(lines[r])
                for p in range(begin, Int(lines[r + 1])):
                    if p == begin or each[p] != each[p - 1]:
                        columns[at] = each[p]
                        starts[at] = Int32(p)
                        at += 1
                    places[p] = first[Int(second[p])]

        host_parallelize(fill, tasks)
        self.entries = entries
        self.offsets = offsets^
        self.columns = columns^
        self.starts = starts^
        self.places = places^
