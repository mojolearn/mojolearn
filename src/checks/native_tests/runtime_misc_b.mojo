# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane misc-b's runtime bodies (core/runtime_fn_entry.mojo): `digest` of an array hashes its rank
((n,) and (n, 1) differ, as Python's), `set_numeric_mode` answers the previous default and refuses in the door's
words, and the check verdict (`runtime_check_verdict_of`, the one body of check and check_verdict) tells two sides
with the same bytes and different shapes apart.

Light fixtures (a few values); the tests run in order, each a single call: nothing to split.
The fault arms: core/sabotage/misc_b_digest_rank.patch (rank 1 hashed as (n, 1)) and
core/sabotage/misc_b_verdict_shape.patch (the shape left out of a side's digest) each fail one test here.
"""
from std.testing import TestSuite
from core.member_dtypes import MEMBER_F32
from core.runtime_fn_entry import (
    runtime_digest_array, runtime_set_numeric_mode, runtime_check_verdict_of, RuntimeSide,
)
from checks.native_tests.testsuite_cases import require as _require


def test_digest_rank() raises:
    var values: List[Float32] = [1.0, 2.0, 3.0]
    var address = Int(values.unsafe_ptr())
    var vector = runtime_digest_array(address, 3, 1, MEMBER_F32, 1)
    var column = runtime_digest_array(address, 3, 1, MEMBER_F32, 2)
    var again = runtime_digest_array(address, 3, 1, MEMBER_F32, 1)
    _ = values
    _require(vector.byte_length() == 64 and column.byte_length() == 64, "digest is 64 hex digits")
    _require(vector == again, "digest of one array twice is one digest")
    _require(vector != column, "(3,) and (3, 1) have different digests")


def test_set_numeric_mode() raises:
    # this check runs on the CPU column's identical build (# native-check: cpu)
    _require(runtime_set_numeric_mode(True, String(" Identical ")) == "\"identical\"", "identical accepted")
    _require(runtime_set_numeric_mode(False, String("")) == "\"identical\"", "None keeps the default")
    _require(runtime_set_numeric_mode(True, String("fast")) == "\"identical\"", "fast answered by identical kernels")
    var refused = String("")
    try:
        _ = runtime_set_numeric_mode(True, String("Exact"))
    except problem:
        refused = String(problem)
    _require(refused == "ValueError: mojolearn: numeric_mode='exact'; it must be 'fast', or 'identical' (the default)",
             "an unknown mode refused in the door's words: " + refused)


def _side(address: Int, var dims: List[Int]) -> RuntimeSide:
    var side = RuntimeSide()
    side.address.append(address)
    side.dtype.append(MEMBER_F32)
    side.shape.append(dims^)
    return side^


def test_verdict_shape() raises:
    var values: List[Float32] = [1.0, -2.0, 0.5, 4.0]
    var address = Int(values.unsafe_ptr())
    var flat: List[Int] = [4]
    var square: List[Int] = [2, 2]
    var flat_again: List[Int] = [4]
    var same = runtime_check_verdict_of(_side(address, flat^), _side(address, flat_again^))
    var flat2: List[Int] = [4]
    var differ = runtime_check_verdict_of(_side(address, flat2^), _side(address, square^))
    _ = values
    _require(same.find("\"verdict\": \"MATCH\"") >= 0, "one side against itself: " + same)
    _require(differ.find("\"verdict\": \"MISMATCH\"") >= 0, "(4,) against (2, 2): " + differ)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
