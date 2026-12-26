# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SESSION'S OWN LENT X AT THE C BOUNDARY (lane w927a, 2026-12-25): core/dlpack_in.mojo `dlpack_lower_one` passes on the
record a session writes of its own tensor (core/device_array_rule.mojo `device_lend_record` under `device_lend_word`) and nothing
else, and `own_lend_matrix` admits it for the hand-off as a float32 matrix of the call's extents, whose y and weights are
host arrays.

THE EXPECTED VALUES are the arguments themselves: a record passed on keeps its address and its word, and the matrix's
address is the one written in it. WHAT DECIDES is the mark in the dtype word: the same record, at the same address, is
refused without it and refused beside the DLPack layout, so a foreign tensor that stands where one of the session's once
stood cannot pass for it.

Nothing is allocated on a device and no address given here is read as data. Serial: one record per test, a few words each."""
from std.testing import TestSuite
from core.device_array_rule import device_lend_record, device_lend_word
from checks.native_tests.testsuite_cases import require
from core.device_array_rule import DEVICE_ARRAY_OWN
from core.dlpack_in import DLPACK_LAYOUT_DEVICE, DLPACK_LAYOUT_DLPACK, dlpack_lower_one, own_lend_matrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64

#: a device address that is never read
comptime _THERE = 4096


def _lowered(at: Int, word: Int) -> String:
    """The refusal of the argument (at, word), "" when it is taken."""
    try:
        _ = dlpack_lower_one(at, word, "X")
    except error:
        return String(error)
    return String("")


def _admitted(at: Int, rows: Int, cols: Int, beside: Bool) -> String:
    """The refusal of the record at `at` as the call's X, "" when it is admitted."""
    try:
        _ = own_lend_matrix(at, rows, cols, beside)
    except error:
        return String(error)
    return String("")


def _says(got: String, words: String, what: String) raises:
    require(got.find(words) >= 0, what + ": want a refusal with '" + words + "', got '" + got + "'")


def test_own_record_passes_as_it_is() raises:
    var dims: List[Int] = [3, 2]
    var record = device_lend_record(_THERE, MEMBER_F32, dims)
    var at = Int(record.unsafe_ptr())
    var word = device_lend_word(MEMBER_F32)
    var one = dlpack_lower_one(at, word, "X")
    require(one.data == at and one.word == word and len(one.words) == 0, "the record was not passed on as it is")
    require(own_lend_matrix(at, 3, 2, False) == _THERE, "the matrix does not lie where the record says")
    _ = len(record)  # read through its address above (AGENTS.md part 6)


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
    _says(_admitted(Int(wide.unsafe_ptr()), 3, 2, False), String("must be a float32 matrix; it is dtype code 1 of rank 2"),
          String("a float64 matrix"))
    _ = len(wide)
    var flat = device_lend_record(_THERE, MEMBER_F32, line)
    _says(_admitted(Int(flat.unsafe_ptr()), 6, 1, False), String("must be a float32 matrix; it is dtype code 0 of rank 1"),
          String("a line of numbers"))
    _ = len(flat)
    var record = device_lend_record(_THERE, MEMBER_F32, matrix)
    var at = Int(record.unsafe_ptr())
    _says(_admitted(at, 2, 3, False), String("is 3 x 2, and the call says 2 x 3"), String("other extents than the call's"))
    _says(_admitted(at, 3, 2, True), String("takes y and sample_weight as host arrays"),
          String("a matrix beside y or weights on a device"))
    _ = len(record)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
