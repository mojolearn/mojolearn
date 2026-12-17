# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LabelEncoder.inverse_transform with codes that name no class (x_prep/prep_member.mojo `_label_c_inverse_codes`,
`_label_c_bad_codes_text`, called by `_inverse_label_c`).

  BOUNDS   int32, int64 and float32 codes against K = 3 classes: every code outside 0 .. 2, negative or not whole
           (and NaN) is counted and written as 0, so the decode that follows never reads outside the class table.
  WORDS    the refusal is scikit-learn's ValueError naming str(np.setdiff1d(y, np.arange(K))): the bad codes sorted,
           each once, as NumPy prints the array (padded, wrapped at 75 columns, more than 1000 shortened to the first
           and last three around "...").

Fault arm (tools/identity_lanes/native_faults.checks, "prep-label-inverse-range"): x_prep/sabotage/
label_inverse_last_code.patch lets an int32 code equal to K through; BOUNDS fails.
Cost: no fit; a few codes.
"""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import MemberMatrix, MEMBER_I32, MEMBER_I64, MEMBER_F32
from x_prep.prep_member import _label_c_inverse_codes, _label_c_bad_codes_text


def test_bounds_by_dtype() raises:
    var small: List[Int32] = [0, 2, 3, -1]
    var dst = List[Int32](length=4, fill=Int32(9))
    var bad = _label_c_inverse_codes(Int(small.unsafe_ptr()), MEMBER_I32, 4, 3, Int(dst.unsafe_ptr()))
    # Mojo frees a list at its last named use: each list read through its address is named after the call
    _ = len(small)
    require(bad == 2, "int32: 2 bad codes, counted " + String(bad))
    require(dst[0] == 0 and dst[1] == 2 and dst[2] == 0 and dst[3] == 0, "int32: bad codes written as 0")
    var wide: List[Int64] = [1, 5, -7]
    var dst_wide = List[Int32](length=3, fill=Int32(9))
    bad = _label_c_inverse_codes(Int(wide.unsafe_ptr()), MEMBER_I64, 3, 3, Int(dst_wide.unsafe_ptr()))
    _ = len(wide)
    require(bad == 2 and dst_wide[0] == 1 and dst_wide[1] == 0 and dst_wide[2] == 0, "int64: 2 bad codes as 0")
    var real: List[Float32] = [1.0, 1.5, nan[DType.float32](), 3.0, 2.0]
    var dst_real = List[Int32](length=5, fill=Int32(9))
    bad = _label_c_inverse_codes(Int(real.unsafe_ptr()), MEMBER_F32, 5, 3, Int(dst_real.unsafe_ptr()))
    _ = len(real)
    require(bad == 3 and dst_real[0] == 1 and dst_real[4] == 2, "float32: 1.5, NaN and 3.0 are bad")
    # read through their addresses above: alive to here
    _ = len(small)
    _ = len(dst)
    _ = len(wide)
    _ = len(dst_wide)
    _ = len(real)
    _ = len(dst_real)


def test_refusal_names_codes() raises:
    # scikit-learn's str(np.setdiff1d(y, np.arange(K))): sorted, each once, NumPy's str (worked out by hand from
    # numpy/_core/arrayprint.py: IntegerFormat pads to the widest of str(min) and str(max); FloatingFormat trims a
    # whole float to "3." and pads the fractions; a NaN sorts last and widens pad_left to fit "nan")
    var WORDS = String("ValueError: mojolearn: y contains previously unseen labels: ")
    var codes: List[Int32] = [0, 3, 1, -2, 4, 5, 6, 7, 8, 3, -2]
    var text = _label_c_bad_codes_text(MemberMatrix(Int(codes.unsafe_ptr()), 11, 1, MEMBER_I32), 11, 3)
    _ = len(codes)  # read through its address: named after the call (Mojo frees a list at its last named use)
    require(text == WORDS + "[-2  3  4  5  6  7  8]", text)
    var wide: List[Int64] = [0, 7, 2, -1]
    text = _label_c_bad_codes_text(MemberMatrix(Int(wide.unsafe_ptr()), 4, 1, MEMBER_I64), 4, 3)
    _ = len(wide)
    require(text == WORDS + "[-1  7]", text)
    var real: List[Float32] = [2.0, 1.5]
    text = _label_c_bad_codes_text(MemberMatrix(Int(real.unsafe_ptr()), 2, 1, MEMBER_F32), 2, 3)
    _ = len(real)
    require(text == WORDS + "[1.5]", text)
    var mixed: List[Float32] = [3.0, 1.5, 0.0]
    text = _label_c_bad_codes_text(MemberMatrix(Int(mixed.unsafe_ptr()), 3, 1, MEMBER_F32), 3, 3)
    _ = len(mixed)
    require(text == WORDS + "[1.5 3. ]", text)
    var with_nan: List[Float32] = [nan[DType.float32](), 3.0, nan[DType.float32]()]
    text = _label_c_bad_codes_text(MemberMatrix(Int(with_nan.unsafe_ptr()), 3, 1, MEMBER_F32), 3, 3)
    _ = len(with_nan)
    require(text == WORDS + "[ 3. nan]", text)
    # read through their addresses above: alive to here
    _ = len(codes)
    _ = len(wide)
    _ = len(real)
    _ = len(mixed)
    _ = len(with_nan)


def test_refusal_long_lists_as_numpy() raises:
    var WORDS = String("ValueError: mojolearn: y contains previously unseen labels: ")
    # 30 codes of two digits: 24 to a line of 74 columns, the rest under a one-space indent
    var thirty = List[Int32](capacity=30)
    for c in range(39, 9, -1):  # small-loop(thirty codes, given descending)
        thirty.append(Int32(c))
    var text = _label_c_bad_codes_text(MemberMatrix(Int(thirty.unsafe_ptr()), 30, 1, MEMBER_I32), 30, 3)
    _ = len(thirty)  # read through its address: named after the call
    require(text == WORDS + "[10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33\n"
        + " 34 35 36 37 38 39]", text)
    # more than 1000 bad codes: the first and last three around "...", padded to the widest shown
    var many = List[Int64](capacity=1200)
    for c in range(3, 1203):  # small-loop(1200 codes)
        many.append(Int64(c))
    text = _label_c_bad_codes_text(MemberMatrix(Int(many.unsafe_ptr()), 1200, 1, MEMBER_I64), 1200, 3)
    _ = len(many)
    require(text == WORDS + "[   3    4    5 ... 1200 1201 1202]", text)
    # read through their addresses above: alive to here
    _ = len(thirty)
    _ = len(many)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
