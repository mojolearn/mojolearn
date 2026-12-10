# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CAPI-ROOT2 NATIVE CHECK (lane capi-root2, 2026-12-09): a method's ARRAY BLOCK, built by the core
(core/member_array_block.mojo `member_array_block`, moved out of the C root's `_array_block` so the C root and this
check run ONE body), on a declared method of the schema table (CausalLM.check: one array `ids`, int32 or int64):

  THE COMMON BLOCK: positional, in the declared order, no cast: the caller's own words (`through`, no list built).
  BY NAME: the declared name matched; an unknown name refused in the method's words ("got an unexpected array").
  A DTYPE the method does not take refused in words; a missing required array refused in Python's words.
  THE DEVICE METHOD: only the session's Program run reads a caller's device array.

Cost: no fit, no device: the schema table and a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_families import MEMBER_FAMILY_NN_SESSION, MEMBER_FAMILY_LM_CAUSAL
from core.member_array_block import member_array_block, member_array_device_method

#: capi/mojolearn_core.h MOJOLEARN_DTYPE_I64 / _F32
comptime _I64 = 3
comptime _F32 = 0


def _check_method() raises -> Int:
    var index = schema_find("CausalLM")
    ref e = schema_estimator_ref(index)[]
    var m = schema_method_find(e, "check")
    require(m >= 0 and len(e.methods[m].arrays) == 1, "CausalLM.check declares one array (ids)")
    return index


def _refusal(n: Int, keys: Int, arrays: Int, ranks: Int, shapes: Int, dtypes: Int) raises -> String:
    var index = _check_method()
    ref e = schema_estimator_ref(index)[]
    ref m = e.methods[schema_method_find(e, "check")]
    try:
        _ = member_array_block(m, e.name, n, keys, arrays, ranks, shapes, dtypes, False)
    except error:
        return String(error)
    return String("")


def test_common_block_is_the_callers_words() raises:
    var index = _check_method()
    ref e = schema_estimator_ref(index)[]
    ref m = e.methods[schema_method_find(e, "check")]
    var ids = List[Int64](length=6, fill=Int64(1))
    var shape: List[Int64] = [2, 3]
    var data: List[Int] = [Int(ids.unsafe_ptr())]
    var ranks: List[Int64] = [2]
    var shapes: List[Int] = [Int(shape.unsafe_ptr())]
    var dtypes: List[Int64] = [_I64]
    var block = member_array_block(m, e.name, 1, 0, Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                                   Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), False)
    require(block.through, "a positional block in the declared order with no cast is the caller's own words")
    require(len(block.ptrs) == 0, "no list is built for the common block")
    _ = len(ids)
    _ = len(shape)
    _ = len(data)  # (lane core-audit2: the word lists read through their addresses, named after: AGENTS.md part 6)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def test_by_name_and_unknown_name() raises:
    var index = _check_method()
    ref e = schema_estimator_ref(index)[]
    ref m = e.methods[schema_method_find(e, "check")]
    var ids = List[Int64](length=6, fill=Int64(1))
    var shape: List[Int64] = [2, 3]
    var name_bytes: List[UInt8] = [105, 100, 115, 0]  # "ids"
    var keys: List[Int] = [Int(name_bytes.unsafe_ptr())]
    var data: List[Int] = [Int(ids.unsafe_ptr())]
    var ranks: List[Int64] = [2]
    var shapes: List[Int] = [Int(shape.unsafe_ptr())]
    var dtypes: List[Int64] = [_I64]
    var block = member_array_block(m, e.name, 1, Int(keys.unsafe_ptr()), Int(data.unsafe_ptr()),
                                   Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), False)
    require(len(block.ptrs) == 1 and block.ptrs[0] == Int(ids.unsafe_ptr()), "the named array is the declared one")
    var bogus: List[UInt8] = [98, 111, 103, 117, 115, 0]  # "bogus"
    var bad_keys: List[Int] = [Int(bogus.unsafe_ptr())]
    var text = _refusal(1, Int(bad_keys.unsafe_ptr()), Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                        Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()))
    # (the method's own words when the schema states them, else "got an unexpected array 'bogus'")
    require(text.byte_length() > 0, "an unknown array name is refused")
    _ = len(ids)
    _ = len(shape)
    _ = len(name_bytes)
    _ = len(bogus)
    _ = len(keys)  # (lane core-audit2: read through their addresses, named after)
    _ = len(bad_keys)
    _ = len(data)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def test_dtype_and_missing_refused() raises:
    var ids = List[Float32](length=6, fill=Float32(1.0))
    var shape: List[Int64] = [2, 3]
    var data: List[Int] = [Int(ids.unsafe_ptr())]
    var ranks: List[Int64] = [2]
    var shapes: List[Int] = [Int(shape.unsafe_ptr())]
    var dtypes: List[Int64] = [_F32]
    var text = _refusal(1, 0, Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()),
                        Int(dtypes.unsafe_ptr()))
    require("not one this method takes" in text, "float32 ids are refused in words: " + text)
    var none: List[Int] = [0]
    text = _refusal(1, 0, Int(none.unsafe_ptr()), Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()),
                    Int(dtypes.unsafe_ptr()))
    require("missing 1 required positional argument: 'ids'" in text, "a missing ids is refused: " + text)
    _ = len(ids)
    _ = len(shape)
    _ = len(data)  # (lane core-audit2: read through their addresses, named after)
    _ = len(none)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def test_device_method() raises:
    require(member_array_device_method(MEMBER_FAMILY_NN_SESSION, 2000), "a Program's run reads a device array")
    require(not member_array_device_method(MEMBER_FAMILY_NN_SESSION, 3), "another session method does not")
    require(not member_array_device_method(MEMBER_FAMILY_LM_CAUSAL, 2000), "another family's method does not")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
