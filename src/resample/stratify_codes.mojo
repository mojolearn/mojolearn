# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`stratify` of a resample as one class code a row (scikit-learn: np.unique of the labels, a 2-D array's distinct rows its
classes), by the library's one label encoder (core/member_labels.mojo). The caller's labels are host values: they are coded
where they are admitted, across the host's cores, and the draw reads the codes. A class's place decides one thing, which of
two equal remainders gets the row. Once per call. No state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_abi import MEMBER_I64, MemberMatrix
from core.member_labels import (
    MEMBER_LABELS_ANY_FINITE, MEMBER_LABELS_TEXT, member_labels_encode, member_labels_encode_columns, member_labels_encode_text_rows,
)
from core.member_labels_types import MemberLabels

#: core/dlpack_in.mojo LOWERED_TEXT_MATRIX, restated: a matrix of texts, rows x columns (a plain text array's second extent is
#: its bytes)
comptime _TEXT_MATRIX = 4096


def _joined(codes: List[Int32], columns: List[Int32], rows: Int, cols: Int, j: Int, of: Int) -> List[Int64]:
    """Each row's code so far and its code in column j as one number."""
    var both = List[Int64](length=rows, fill=Int64(0))
    var to = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(both.unsafe_ptr()))
    var a = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(codes.unsafe_ptr()))
    var b = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(columns.unsafe_ptr()))
    var tasks = host_predict_task_count_work(rows, 4 * rows)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {imm to, imm a, imm b, imm rows, imm cols, imm j, imm of, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, rows)):  # native data loop (one task's rows)
            to[unsafe_offset=i] = Int64(Int(a[unsafe_offset=i]) * of + Int(b[unsafe_offset=i * cols + j]))

    host_parallelize(_rows, tasks)
    return both^


def stratify_codes(address: Int, rows: Int, cols: Int, dtype: Int, mut codes: List[Int32]) raises -> Int:
    """The int32 class code of each row into `codes` (sized here); the number of classes."""
    if (dtype & 255) == MEMBER_LABELS_TEXT and (dtype & _TEXT_MATRIX) != 0:
        return member_labels_encode_text_rows(MemberMatrix(address, rows, cols, dtype), codes)
    if cols <= 1 or (dtype & 255) == MEMBER_LABELS_TEXT:
        return member_labels_encode(MemberMatrix(address, rows, 1, dtype), "resample", codes, MEMBER_LABELS_ANY_FINITE).count()
    var columns = List[Int32]()
    var classes = List[MemberLabels]()
    var counts = List[Int]()
    member_labels_encode_columns(MemberMatrix(address, rows, cols, dtype), "resample", columns, classes, counts,
                                 MEMBER_LABELS_ANY_FINITE)
    codes = List[Int32](length=rows, fill=Int32(0))
    var k = 1
    for j in range(cols):  # driver-loop: over the label columns (each step codes the rows in parallel)
        var both = _joined(codes, columns, rows, cols, j, counts[j])
        k = member_labels_encode(MemberMatrix(Int(both.unsafe_ptr()), rows, 1, MEMBER_I64), "resample", codes,
                                 MEMBER_LABELS_ANY_FINITE).count()
        _ = len(both)  # read by the encoder through its address
    _ = len(columns)
    return k
