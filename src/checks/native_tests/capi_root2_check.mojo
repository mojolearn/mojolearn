# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAPI-ROOT2 NATIVE CHECK (lane capi-root2, 2026-12-09): a method's ARRAY BLOCK, built by the core
(core/member_array_block.mojo `member_array_block`, moved out of the C root's `_array_block` so the C root and this
check run ONE body), on a declared method of the schema table (CausalLM.check: one array `ids`, int32 or int64):

  THE COMMON BLOCK: positional, in the declared order, no cast: the caller's own words (`through`, no list built).
  BY NAME: the declared name matched; an unknown name refused in the method's words ("got an unexpected array").
  A DTYPE the method does not take refused in words; a missing required array refused in Python's words.
  A FLOAT32-ONLY weight given as float64 refused by its name, never rounded; by name passed to the member unrounded;
  a column-major float32 one copied once into C order (Mamba1Block.load_state_dict; lane w65-f32-weights).
  THE DEVICE METHOD: the session's Program run reads a caller's device array (the optimizers' methods that do:
  optim_member_check.mojo, against the member's own query words).

Cost: no fit, no device: the schema table and a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_method_find
from core.member_families import MEMBER_FAMILY_NN_SESSION, MEMBER_FAMILY_LM_CAUSAL
from core.member_array_block import member_array_block, member_array_device_method

#: capi/mojolearn_core.h MOJOLEARN_DTYPE_I64 / _F32 / _F64
comptime _I64 = 3
comptime _F32 = 0
comptime _F64 = 1
#: capi/mojolearn_core.h MOJOLEARN_LAYOUT_COLUMN_MAJOR (core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR)
comptime _COLUMN_MAJOR = 256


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
    _ = len(data)  # (lane core-audit2: the word lists read through their addresses, named after: AGENTS.md part 6)
    _ = len(shapes)
    _ = len(ids)
    _ = len(shape)
    _ = len(ranks)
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
    _ = len(keys)  # (lane core-audit2: read through their addresses, named after)
    _ = len(bad_keys)
    _ = len(data)
    _ = len(shapes)
    _ = len(ids)
    _ = len(shape)
    _ = len(name_bytes)
    _ = len(bogus)
    _ = len(ranks)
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
    _ = len(data)  # (lane core-audit2: read through their addresses, named after)
    _ = len(shapes)
    _ = len(ids)
    _ = len(shape)
    _ = len(none)
    _ = len(ranks)
    _ = len(dtypes)


def test_float32_only_weight_given_float64_is_refused_by_name() raises:
    """Lane w65-f32-weights (reverting the cast of lane w64-r-misc-core, write-up C7): every READ-ONLY array of
    Mamba1Block.load_state_dict is a weight declared float32 only. Given as float64, the declared block refuses the
    weight by its name, saying float32 only (a weight's float32 bits are the model the caller gives; the core never
    rounds one: the old door's "a float64 weight is refused by its own name"); given BY NAME it is not cast either, but
    passed through for the member, which refuses it by name (mamba/nn_block_member.mojo `_load_from`). A column-major
    float32 weight is copied once into C order, its values kept."""
    var index = schema_find("Mamba1Block")
    ref e = schema_estimator_ref(index)[]
    var at = schema_method_find(e, "load_state_dict")
    require(at >= 0, "Mamba1Block declares load_state_dict")
    ref m = e.methods[at]
    var n = len(m.arrays)
    require(n > 0, "load_state_dict declares its weights")
    var words = List[Float64](length=8 * n, fill=Float64(0.5))  # up to 2 x 2 x 2 values each
    var extents = List[Int64](length=3 * n, fill=Int64(2))
    var data = List[Int](capacity=n)
    var ranks = List[Int64](capacity=n)
    var shapes = List[Int](capacity=n)
    var dtypes = List[Int64](capacity=n)
    for i in range(n):  # small-loop(the block's declared weights)
        require(m.arrays[i].f32_only() and not m.arrays[i].variadic and m.arrays[i].rank_lo <= 3,
                "each weight is one array declared float32 only: " + m.arrays[i].name)
        data.append(Int(words.unsafe_ptr()) + i * 8 * 8)
        ranks.append(Int64(m.arrays[i].rank_lo))
        shapes.append(Int(extents.unsafe_ptr()) + i * 3 * 8)
        dtypes.append(_F64)
    var said = String("")
    try:
        _ = member_array_block(m, e.name, n, 0, Int(data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                               Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), False)
    except error:
        said = String(error)
    require(m.arrays[0].name in said and "float32 only" in said,
            "a float64 weight is refused by its own name, float32 only: " + said)
    # BY NAME (load_state_dict is a named block: a caller's state_dict names its weights): no cast, the names kept
    var names = List[List[UInt8]](capacity=n)
    var keys = List[Int](capacity=n)
    for i in range(n):  # small-loop(the block's declared weights)
        var bytes = List[UInt8](capacity=m.arrays[i].name.byte_length() + 1)
        var src = m.arrays[i].name.as_bytes()
        for b in range(len(src)):  # small-loop(the bytes of one name)
            bytes.append(src[b])
        bytes.append(UInt8(0))
        names.append(bytes^)
    for i in range(n):  # small-loop(the block's declared weights; the names no longer move)
        keys.append(Int(names[i].unsafe_ptr()))
    var named = member_array_block(m, e.name, n, Int(keys.unsafe_ptr()), Int(data.unsafe_ptr()),
                                   Int(ranks.unsafe_ptr()), Int(shapes.unsafe_ptr()), Int(dtypes.unsafe_ptr()), False)
    require(named.through and len(named.held) == 0 and named.keys == Int(keys.unsafe_ptr()),
            "a float64 weight given by name is not rounded: the caller's words and names pass to the member")
    _ = len(names)
    _ = len(keys)
    _ = len(words)
    _ = len(extents)
    # A COLUMN-MAJOR float32 weight (a rank-2 one, as R's matrices are): its C-order copy once, the values kept
    var two = -1
    for i in range(n):  # small-loop(the block's declared weights)
        if two < 0 and m.arrays[i].rank_lo <= 2 and m.arrays[i].rank_hi >= 2:
            two = i
    require(two >= 0, "load_state_dict declares a rank-2 weight")
    var f32s = List[Float32](length=8 * n, fill=Float32(0.5))
    var cm = two * 8  # its 2 x 2 values given column-major: [[1, 2], [3, 4]] is 1, 3, 2, 4
    f32s[cm] = Float32(1.0)
    f32s[cm + 1] = Float32(3.0)
    f32s[cm + 2] = Float32(2.0)
    f32s[cm + 3] = Float32(4.0)
    var f32_data = List[Int](capacity=n)
    var f32_dtypes = List[Int64](capacity=n)
    for i in range(n):  # small-loop(the block's declared weights)
        f32_data.append(Int(f32s.unsafe_ptr()) + i * 8 * 4)
        f32_dtypes.append(Int64(_F32 | (_COLUMN_MAJOR if i == two else 0)))
    ranks[two] = Int64(2)
    var laid = member_array_block(m, e.name, n, 0, Int(f32_data.unsafe_ptr()), Int(ranks.unsafe_ptr()),
                                  Int(shapes.unsafe_ptr()), Int(f32_dtypes.unsafe_ptr()), False)
    require(not laid.through and len(laid.ptrs) == n and len(laid.held) == 1,
            "only the column-major weight is the core's copy, made once")
    require(laid.dtypes[two] == Int64(_F32), "the copied weight is float32 in C order: " + m.arrays[two].name)
    var got = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=laid.ptrs[two])
    require(got[0] == Float32(1.0) and got[1] == Float32(2.0) and got[2] == Float32(3.0) and got[3] == Float32(4.0),
            "the column-major weight's values kept, in C order: " + m.arrays[two].name)
    require(laid.ptrs[0 if two != 0 else 1] == f32_data[0 if two != 0 else 1],
            "a float32 C-order weight is the caller's own words")
    _ = len(laid.held)  # (the copy reads through its address, named after: AGENTS.md part 6)
    _ = len(extents)  # lane w697: the second block call read the shapes through `shapes` (extents' addresses)
    _ = len(f32s)
    _ = len(f32_data)
    _ = len(f32_dtypes)
    _ = len(data)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)


def test_device_method() raises:
    require(member_array_device_method(MEMBER_FAMILY_NN_SESSION, 2000), "a Program's run reads a device array")
    require(not member_array_device_method(MEMBER_FAMILY_NN_SESSION, 3), "another session method does not")
    require(not member_array_device_method(MEMBER_FAMILY_LM_CAUSAL, 2000), "another family's method does not")

def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
