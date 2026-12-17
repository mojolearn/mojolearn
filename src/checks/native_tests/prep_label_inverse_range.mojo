# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LabelEncoder.inverse_transform with codes that name no class (x_prep/prep_member.mojo `_label_c_inverse_codes`,
`_label_c_bad_codes_text`, called by `_inverse_label_c`).

  BOUNDS   int32, int64 and float32 codes against K = 3 classes: every code outside 0 .. 2, negative or not whole
           (and NaN) is counted and written as 0, so the decode that follows never reads outside the class table.
  WORDS    the refusal is scikit-learn's ValueError and names the first five bad codes in input order.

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
    require(bad == 2, "int32: 2 bad codes, counted " + String(bad))
    require(dst[0] == 0 and dst[1] == 2 and dst[2] == 0 and dst[3] == 0, "int32: bad codes written as 0")
    var wide: List[Int64] = [1, 5, -7]
    var dst_wide = List[Int32](length=3, fill=Int32(9))
    bad = _label_c_inverse_codes(Int(wide.unsafe_ptr()), MEMBER_I64, 3, 3, Int(dst_wide.unsafe_ptr()))
    require(bad == 2 and dst_wide[0] == 1 and dst_wide[1] == 0 and dst_wide[2] == 0, "int64: 2 bad codes as 0")
    var real: List[Float32] = [1.0, 1.5, nan[DType.float32](), 3.0, 2.0]
    var dst_real = List[Int32](length=5, fill=Int32(9))
    bad = _label_c_inverse_codes(Int(real.unsafe_ptr()), MEMBER_F32, 5, 3, Int(dst_real.unsafe_ptr()))
    require(bad == 3 and dst_real[0] == 1 and dst_real[4] == 2, "float32: 1.5, NaN and 3.0 are bad")


def test_refusal_names_codes() raises:
    var codes: List[Int32] = [0, 3, 1, -2, 4, 5, 6, 7, 8]
    var text = _label_c_bad_codes_text(MemberMatrix(Int(codes.unsafe_ptr()), 9, 1, MEMBER_I32), 9, 3)
    require(text == "ValueError: mojolearn: y contains previously unseen labels: [3, -2, 4, 5, 6]", text)
    var wide: List[Int64] = [0, -1, 2, 7]
    text = _label_c_bad_codes_text(MemberMatrix(Int(wide.unsafe_ptr()), 4, 1, MEMBER_I64), 4, 3)
    require(text == "ValueError: mojolearn: y contains previously unseen labels: [-1, 7]", text)
    var real: List[Float32] = [2.0, 1.5]
    text = _label_c_bad_codes_text(MemberMatrix(Int(real.unsafe_ptr()), 2, 1, MEMBER_F32), 2, 3)
    require(text == "ValueError: mojolearn: y contains previously unseen labels: [1.5]", text)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
