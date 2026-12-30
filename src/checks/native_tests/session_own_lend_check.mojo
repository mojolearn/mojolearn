# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SESSION'S OWN LENT X AT THE C BOUNDARY (lane w927a, 2026-12-25): core/dlpack_in.mojo `dlpack_lower_one` passes on the
record a session writes of its own tensor (core/device_array_rule.mojo `device_lend_record` under `device_lend_word`) and nothing
else, and `own_lend_matrix` admits it for the hand-off as a float32 matrix of the call's extents;
`own_lend_targets` admits a fit's y beside it and `own_lend_weights` its sample weights (lane w1090c).

THE EXPECTED VALUES are the arguments themselves: a record passed on keeps its address and its word, and the matrix's
address is the one written in it. WHAT DECIDES is the mark in the dtype word: the same record, at the same address, is
refused without it and refused beside the DLPack layout, so a foreign tensor that stands where one of the session's once
stood cannot pass for it.

Nothing is allocated on a device and no address given here is read as data. Serial: one record per test, a few words each."""
from std.testing import TestSuite
from core.device_array_rule import device_lend_record, device_lend_word
from checks.native_tests.testsuite_cases import require
from core.device_array_rule import DEVICE_ARRAY_OWN
from core.dlpack_in import DLPACK_LAYOUT_DEVICE, DLPACK_LAYOUT_DLPACK, dlpack_lower_one, own_lend_matrix, own_lend_targets
from core.dlpack_in import own_lend_keyword, own_lend_rank, own_lend_steps, own_lend_weights
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32

#: a device address that is never read
comptime _THERE = 4096


def _lowered(at: Int, word: Int) -> String:
    """The refusal of the argument (at, word), "" when it is taken."""
    try:
        _ = dlpack_lower_one(at, word, "X")
    except error:
        return String(error)
    return String("")


def _admitted(at: Int, rows: Int, cols: Int) -> String:
    """The refusal of the record at `at` as the call's X, "" when it is admitted."""
    try:
        _ = own_lend_matrix(at, rows, cols)
    except error:
        return String(error)
    return String("")


def _weights(at: Int, rows: Int) -> String:
    """The refusal of the record at `at` as a fit's sample weights, "" when it is admitted."""
    try:
        _ = own_lend_weights(at, rows)
    except error:
        return String(error)
    return String("")


def test_weights_beside_it() raises:
    """Lane w1090c: the session's sample weights, three float32 numbers, keep their address; a matrix, float64 numbers
    and another count are refused. (Weights on a device beside a lent X were refused whole before.)"""
    var line: List[Int] = [3]
    var matrix: List[Int] = [3, 1]
    var weights = device_lend_record(_THERE, MEMBER_F32, line)
    require(own_lend_weights(Int(weights.unsafe_ptr()), 3) == _THERE, "the weights do not lie where the record says")
    _says(_weights(Int(weights.unsafe_ptr()), 4), String("holds 3 weights, and the call says 4"), String("another count"))
    _ = len(weights)
    var column = device_lend_record(_THERE, MEMBER_F32, matrix)
    _says(_weights(Int(column.unsafe_ptr()), 3), String("must be a float32 vector; it is dtype code 0 of rank 2"),
          String("a matrix of weights"))
    _ = len(column)
    var wide = device_lend_record(_THERE, MEMBER_F64, line)
    _says(_weights(Int(wide.unsafe_ptr()), 3), String("must be a float32 vector; it is dtype code 1 of rank 1"),
          String("float64 weights"))
    _ = len(wide)


def _says(got: String, words: String, what: String) raises:
    require(got.find(words) >= 0, what + ": want a refusal with '" + words + "', got '" + got + "'")


def test_own_record_passes_as_it_is() raises:
    var dims: List[Int] = [3, 2]
    var record = device_lend_record(_THERE, MEMBER_F32, dims)
    var at = Int(record.unsafe_ptr())
    var word = device_lend_word(MEMBER_F32)
    var one = dlpack_lower_one(at, word, "X")
    require(one.data == at and one.word == word and len(one.words) == 0, "the record was not passed on as it is")
    require(own_lend_matrix(at, 3, 2) == _THERE, "the matrix does not lie where the record says")
    _ = len(record)  # read through its address above (AGENTS.md part 6)


def test_sequences_are_rows_of_steps_by_features() raises:
    """Audit w1108a: a record of 3 sequences of 2 steps of 4 features is admitted as 3 rows of 8 words, with its 2 steps; a
    matrix has none, and other extents than the call's are refused."""
    var dims: List[Int] = [3, 2, 4]
    var record = device_lend_record(_THERE, MEMBER_F32, dims)
    var at = Int(record.unsafe_ptr())
    require(own_lend_matrix(at, 3, 8) == _THERE, "the sequences do not lie where the record says")
    require(own_lend_steps(at) == 2, "the record's steps are not its second extent")
    _says(_admitted(at, 3, 4), String("is 3 x 8, and the call says 3 x 4"), String("the features alone as the width"))
    _ = len(record)
    var flat: List[Int] = [3, 8]
    var matrix = device_lend_record(_THERE, MEMBER_F32, flat)
    require(own_lend_steps(Int(matrix.unsafe_ptr())) == 0, "a matrix has steps")
    require(own_lend_rank(Int(matrix.unsafe_ptr())) == 2, "a matrix is not said to be of rank 2")
    _ = len(matrix)
    var images: List[Int] = [2, 3, 1, 2, 2]
    var deep = device_lend_record(_THERE, MEMBER_F32, images)
    # (lane w1183: 2 rows of 3 x 1 x 2 x 2 = 12 words; the call holds the rank to the ranks its method takes)
    require(own_lend_matrix(Int(deep.unsafe_ptr()), 2, 12) == _THERE, "five axes do not lie where the record says")
    require(own_lend_rank(Int(deep.unsafe_ptr())) == 5, "five axes are not said to be of rank 5")
    _ = len(deep)


def _keyword(at: Int, mut dtype: Int, mut count: Int, mut cols: Int) -> String:
    """The refusal of the record at `at` as the keyword h_0, "" when it is admitted."""
    try:
        require(own_lend_keyword(at, "h_0", dtype, count, cols) == _THERE, "h_0 does not lie where the record says")
    except error:
        return String(error)
    return String("")


def test_a_keyword_beside_it() raises:
    """Lane w1183: h_0 of 1 x 2 x 3 numbers is 6 of them, 6 behind each of its first axis; a vector of lengths has no columns;
    a dtype that is no number of these is refused by the keyword's name."""
    var dtype = -1
    var count = -1
    var cols = -1
    var states: List[Int] = [1, 2, 3]
    var h = device_lend_record(_THERE, MEMBER_F64, states)
    require(_keyword(Int(h.unsafe_ptr()), dtype, count, cols) == "", "h_0 is refused")
    require(dtype == MEMBER_F64 and count == 6 and cols == 6, "h_0 is not 6 float64 numbers, 6 a layer")
    _ = len(h)
    var line: List[Int] = [4]
    var lengths = device_lend_record(_THERE, MEMBER_I32, line)
    require(_keyword(Int(lengths.unsafe_ptr()), dtype, count, cols) == "", "a vector is refused")
    require(dtype == MEMBER_I32 and count == 4 and cols == 0, "the lengths are not a vector of 4 int32 numbers")
    _ = len(lengths)
    var none: List[Int] = [0, 2]
    var empty = device_lend_record(_THERE, MEMBER_F32, none)
    _says(_keyword(Int(empty.unsafe_ptr()), dtype, count, cols), String("h_0 lent on the device"), String("no element"))
    _ = len(empty)


def test_the_mark_decides_not_the_address() raises:
    var dims: List[Int] = [3, 2]
    var record = device_lend_record(_THERE, MEMBER_F32, dims)
    var at = Int(record.unsafe_ptr())
    _says(_lowered(at, MEMBER_F32 | DLPACK_LAYOUT_DEVICE), String("the device record is the core's own"),
          String("the same record without the mark"))
    _says(_lowered(at, DLPACK_LAYOUT_DLPACK | DEVICE_ARRAY_OWN), String("a DLPack tensor's dtype word is"),
          String("a DLPack tensor under the mark"))
    _says(_lowered(0, DLPACK_LAYOUT_DLPACK), String("a DLPack tensor given as NULL"), String("a freed DLPack tensor"))
    _ = len(record)


def test_what_the_hand_off_refuses() raises:
    var matrix: List[Int] = [3, 2]
    var line: List[Int] = [6]
    var wide = device_lend_record(_THERE, MEMBER_F64, matrix)
    _says(_admitted(Int(wide.unsafe_ptr()), 3, 2), String("must be a float32 matrix; it is dtype code 1 of rank 2"),
          String("a float64 matrix"))
    _ = len(wide)
    var flat = device_lend_record(_THERE, MEMBER_F32, line)
    # (a vector is laid out in the method's form, or refused by its rank, by the call: capi `_strided_in`)
    require(own_lend_matrix(Int(flat.unsafe_ptr()), 6, 1) == _THERE, "the vector does not lie where the record says")
    _says(_admitted(Int(flat.unsafe_ptr()), 3, 2), String("is a vector of 6, and the call says 3 x 2"),
          String("a line of numbers as a matrix"))
    require(own_lend_rank(Int(flat.unsafe_ptr())) == 1, "a vector is not said to be one")
    _ = len(flat)
    var record = device_lend_record(_THERE, MEMBER_F32, matrix)
    var at = Int(record.unsafe_ptr())
    _says(_admitted(at, 2, 3), String("is 3 x 2, and the call says 2 x 3"), String("other extents than the call's"))
    _ = len(record)


def _targets(at: Int, rows: Int, cols: Int) -> String:
    """The refusal of the record at `at` as a fit's y, "" when it is admitted."""
    var dtype = 0
    var rank = 0
    try:
        _ = own_lend_targets(at, rows, cols, dtype, rank)
    except error:
        return String(error)
    return String("")


def test_a_y_beside_it() raises:
    """Lane w1090: the session's y, three int32 labels or a 3 x 2 float32 matrix, keeps its address, its dtype and its rank;
    float64 numbers and another count of rows are refused."""
    var line: List[Int] = [3]
    var matrix: List[Int] = [3, 2]
    var labels = device_lend_record(_THERE, MEMBER_I32, line)
    var dtype = -1
    var rank = -1
    require(own_lend_targets(Int(labels.unsafe_ptr()), 3, 1, dtype, rank) == _THERE, "y does not lie where the record says")
    require(dtype == MEMBER_I32 and rank == 1, "three int32 labels were read as another dtype or rank")
    _says(_targets(Int(labels.unsafe_ptr()), 4, 1), String("is 3 x 1, and the call says 4 x 1"), String("another count"))
    _ = len(labels)
    var several = device_lend_record(_THERE, MEMBER_F32, matrix)
    require(own_lend_targets(Int(several.unsafe_ptr()), 3, 2, dtype, rank) == _THERE, "a matrix y was not admitted")
    require(dtype == MEMBER_F32 and rank == 2, "a 3 x 2 float32 y was read as another dtype or rank")
    _ = len(several)
    var wide = device_lend_record(_THERE, MEMBER_F64, line)
    _says(_targets(Int(wide.unsafe_ptr()), 3, 1), String("must be float32 or int32 numbers"), String("a float64 y"))
    _ = len(wide)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
