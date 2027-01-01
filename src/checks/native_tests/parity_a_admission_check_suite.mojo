# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Matrix admission through the core's current descriptor reader and host shape check.

Exercise valid dense input, the rank refusals, empty axes, and non-real dtypes.
Each case owns its descriptor and storage and runs independently.
"""
from checks.native_tests.testsuite_cases import check_cases, require
from core.admission_array import ADMIT_RANK_2, ADMIT_STRIDED_WORDS, admission_array
from core.admitted_rows_plan import admitted_rows_shape
from core.member_dtypes import MEMBER_F32, MEMBER_C64


def _matrix(rank: Int, rows: Int, cols: Int, dtype: Int) raises:
    var data = List[Float32](length=6, fill=Float32(1))
    var desc = List[Int64](length=ADMIT_STRIDED_WORDS, fill=Int64(0))
    desc[0] = Int64(Int(data.unsafe_ptr()))
    desc[1] = Int64(dtype)
    desc[2] = Int64(rank)
    desc[6] = Int64(rows)
    desc[7] = Int64(cols)
    desc[14] = Int64(cols * 4)
    desc[15] = Int64(4)
    var held = List[UInt64]()
    var got = admission_array(Int(desc.unsafe_ptr()), 1 << MEMBER_F32, ADMIT_RANK_2, String("X"), False, True, held)
    _ = desc^
    admitted_rows_shape(got.rows, got.cols, String("TSNE"))
    require(got.rows == rows and got.cols == cols and got.dtype == MEMBER_F32,
            "admission changed the matrix shape or dtype")
    _ = data
    _ = held


def check_x_shape_status() raises:
    _matrix(2, 2, 3, MEMBER_F32)


def _refusal(unit: Int) raises:
    var ranks: List[Int] = [0, 1, 3, 2, 2, 2, 2]
    var rows: List[Int] = [1, 2, 2, 0, 2, 2, 2]
    var cols: List[Int] = [1, 1, 3, 3, 0, 3, 3]
    var dtypes: List[Int] = [MEMBER_F32, MEMBER_F32, MEMBER_F32, MEMBER_F32, MEMBER_F32, MEMBER_C64, -1]
    var wants: List[String] = [
        "ValueError: X must have 2 dimensions, got 0",
        "ValueError: Expected a 2D array for X, got a 1D array instead",
        "ValueError: X must have 2 dimensions, got 3",
        "ValueError: Found array with 0 sample(s) (shape=(0, 3))",
        "ValueError: Found array with 0 feature(s) (shape=(2, 0))",
        "ValueError: Complex data not supported",
        "the core takes real numbers",
    ]
    var said = String("")
    try:
        _matrix(ranks[unit], rows[unit], cols[unit], dtypes[unit])
    except problem:
        said = String(problem)
    require(wants[unit] in said, "expected '" + wants[unit] + "', got '" + said + "'")


def check_x_shape_words() raises:
    check_cases("parity_a_admission refusals", 7, _refusal)
