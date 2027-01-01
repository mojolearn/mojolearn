# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane doors-device (2026-12-09): the core bodies behind P1 (the caller-held resident scope) and P11 (Array's
reductions), in a process with no adapter. Each test names its fail-proof edit.

    test_reduce_extremes    array_reduce's min / max / argmax answer Python's builtins: the first of equal values
                            (-0.0 before 0.0 stays -0.0), a NaN skipped unless it is element 0 (then NaN, argmax 0),
                            across more than one chunk (the chunks' bests combined in order).
                            Fail-proof: make `_beats` non-strict (>= / <=), or drop the element-0 NaN test.
    test_reduce_sums        the exact integer sum past 2**63 and below -2**63, a float sum in fixed chunks (the
                            chunks' left-to-right float64 sums, added left to right), the empty sums 0 / 0.0, and the
                            empty min refused in the adapter's words.
                            Fail-proof: accumulate the integer sum in Int64, or sum the chunks in another order.
    test_stamp              equal words stamp equal (also past one chunk); one changed word, or another length,
                            stamps differently.
                            Fail-proof: drop the position mix (h ^ w only) or the length seed of `resident_stamp`.
    test_sample_stamp       the caller's buffers' constant-time guard: equal words equal; a changed first or last word,
                            or another length, differs (doors-device-audit).
                            Fail-proof: drop the edge reads of `resident_sample_stamp`.
    test_scope_thread       resident_open nests on its thread (the same handle), resident_close of another handle is
                            refused in words, the outermost close ends it (resident_active: none again).
                            Fail-proof: drop the depth count of `resident_close`.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_BF16
from core.abi.abi_core import MEMBER_SCOPE_NONE
from core.array_reduce import (
    array_reduce_json, ARRAY_REDUCE_MIN, ARRAY_REDUCE_MAX, ARRAY_REDUCE_SUM, ARRAY_REDUCE_ARGMAX, ARRAY_REDUCE_CHUNK,
)
from core.member_schema_text import schema_float_repr
from core.resident_scope import resident_open, resident_close, resident_active, resident_stamp, resident_sample_stamp


def _reduce(address: Int, dtype: Int, n: Int, what: Int) raises -> String:
    var extents: List[Int] = [n]
    var text = array_reduce_json(address, dtype, 1, MutPointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(extents.unsafe_ptr())), what)
    _ = len(extents)
    return text^


def test_reduce_extremes() raises:
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var v: List[Float32] = [-0.0, 0.0, 3.0, nan, 3.0, -5.0]
    var at = Int(v.unsafe_ptr())
    require(_reduce(at, MEMBER_F32, 6, ARRAY_REDUCE_MAX) == "3.0", "max skips a later NaN")
    require(_reduce(at, MEMBER_F32, 6, ARRAY_REDUCE_ARGMAX) == "2", "argmax is the first maximum")
    require(_reduce(at, MEMBER_F32, 6, ARRAY_REDUCE_MIN) == "-5.0", "min")
    require(_reduce(at, MEMBER_F32, 2, ARRAY_REDUCE_MAX) == "-0.0", "max keeps the first of -0.0 and 0.0")
    v[0] = nan
    require(_reduce(at, MEMBER_F32, 6, ARRAY_REDUCE_MAX) == "NaN", "a NaN at element 0 is the answer")
    require(_reduce(at, MEMBER_F32, 6, ARRAY_REDUCE_ARGMAX) == "0", "argmax 0 when element 0 is NaN")
    # past one chunk: the maximum twice, in the second and third chunks; the first one wins
    var n = 2 * ARRAY_REDUCE_CHUNK + 7
    var w = List[Float64](length=n, fill=1.0)
    w[ARRAY_REDUCE_CHUNK + 3] = 9.5
    w[2 * ARRAY_REDUCE_CHUNK + 1] = 9.5
    require(_reduce(Int(w.unsafe_ptr()), MEMBER_F64, n, ARRAY_REDUCE_ARGMAX) == String(ARRAY_REDUCE_CHUNK + 3),
        "argmax across chunks is the first maximum")
    _ = len(v)
    _ = len(w)


def test_reduce_sums() raises:
    var big: List[Int64] = [Int64(9000000000000000000), Int64(9000000000000000000), Int64(-5), Int64(12)]
    require(_reduce(Int(big.unsafe_ptr()), MEMBER_I64, 4, ARRAY_REDUCE_SUM) == "18000000000000000007",
        "the exact integer sum past 2**63")
    var low: List[Int64] = [Int64(-9000000000000000000), Int64(-9000000000000000000), Int64(1)]
    require(_reduce(Int(low.unsafe_ptr()), MEMBER_I64, 3, ARRAY_REDUCE_SUM) == "-17999999999999999999",
        "the exact negative sum below -2**63")
    var n = ARRAY_REDUCE_CHUNK + 11
    var f = List[Float32](length=n, fill=Float32(0.1))
    var chunk_a = Float64(0.0)
    for i in range(ARRAY_REDUCE_CHUNK):  # the first chunk, left to right (the check's own order)
        chunk_a = chunk_a + Float64(f[i])
    var chunk_b = Float64(0.0)
    for i in range(ARRAY_REDUCE_CHUNK, n):  # the second chunk
        chunk_b = chunk_b + Float64(f[i])
    var want = schema_float_repr(Float64(0.0) + chunk_a + chunk_b)
    require(_reduce(Int(f.unsafe_ptr()), MEMBER_F32, n, ARRAY_REDUCE_SUM) == want, "the float sum in fixed chunks")
    require(_reduce(Int(f.unsafe_ptr()), MEMBER_F32, 0, ARRAY_REDUCE_SUM) == "0.0", "an empty float sum is 0.0")
    require(_reduce(Int(big.unsafe_ptr()), MEMBER_I64, 0, ARRAY_REDUCE_SUM) == "0", "an empty integer sum is 0")
    var words = String("")
    try:
        _ = _reduce(Int(f.unsafe_ptr()), MEMBER_F32, 0, ARRAY_REDUCE_MIN)
    except e:
        words = String(e)
    require(words == "ValueError: min of an empty Array", "the empty min refused: got '" + words + "'")
    # doors-device-audit: bfloat16 bits ("<u2") reduce as their uint16 words, as the old door did
    var bits: List[UInt16] = [UInt16(0x3F80), UInt16(0xBF80), UInt16(0x4000), UInt16(0xBF80)]
    require(_reduce(Int(bits.unsafe_ptr()), MEMBER_BF16, 4, ARRAY_REDUCE_MAX) == "49024", "bf16 max of the words")
    require(_reduce(Int(bits.unsafe_ptr()), MEMBER_BF16, 4, ARRAY_REDUCE_ARGMAX) == "1", "bf16 argmax: the first")
    require(_reduce(Int(bits.unsafe_ptr()), MEMBER_BF16, 4, ARRAY_REDUCE_SUM) == "130688", "bf16 exact word sum")
    _ = len(bits)
    _ = len(big)
    _ = len(low)
    _ = len(f)


def test_stamp() raises:
    var n = 3 * (1 << 18) + 5  # past the stamp's chunk (core/resident_scope.mojo RESIDENT_STAMP_CHUNK)
    var a = List[Float32](length=n, fill=Float32(1.5))
    var b = List[Float32](length=n, fill=Float32(1.5))
    var sa = resident_stamp(Int(a.unsafe_ptr()), n)
    require(sa == resident_stamp(Int(b.unsafe_ptr()), n), "equal words stamp equal")
    b[n - 2] = Float32(1.25)
    require(sa != resident_stamp(Int(b.unsafe_ptr()), n), "one changed word changes the stamp")
    require(sa != resident_stamp(Int(a.unsafe_ptr()), n - 1), "another length changes the stamp")
    # two words swapped: the stamp mixes positions
    var c: List[Float32] = [1.0, 2.0, 3.0]
    var d: List[Float32] = [2.0, 1.0, 3.0]
    require(resident_stamp(Int(c.unsafe_ptr()), 3) != resident_stamp(Int(d.unsafe_ptr()), 3), "positions count")
    _ = len(a)
    _ = len(b)
    _ = len(c)
    _ = len(d)


def test_sample_stamp() raises:
    """doors-device-audit: the constant-time guard of a caller's buffer (core/resident_scope.mojo THE IDENTITY RULE):
    equal words stamp equal; a changed first or last word, or another length, stamps differently; a buffer shorter
    than the edges is read whole. Fail-proof: drop the edge reads or the length seed of `resident_sample_stamp`."""
    var n = 5 * (1 << 16) + 3
    var a = List[Float32](length=n, fill=Float32(0.5))
    var b = List[Float32](length=n, fill=Float32(0.5))
    var sa = resident_sample_stamp(Int(a.unsafe_ptr()), n)
    require(sa == resident_sample_stamp(Int(b.unsafe_ptr()), n), "equal words sample equal")
    b[0] = Float32(0.25)
    require(sa != resident_sample_stamp(Int(b.unsafe_ptr()), n), "a changed first word changes the sample")
    b[0] = Float32(0.5)
    b[n - 1] = Float32(0.25)
    require(sa != resident_sample_stamp(Int(b.unsafe_ptr()), n), "a changed last word changes the sample")
    require(sa != resident_sample_stamp(Int(a.unsafe_ptr()), n - 1), "another length changes the sample")
    var c: List[Float32] = [1.0, 2.0, 3.0]
    var d: List[Float32] = [1.0, 2.5, 3.0]
    require(resident_sample_stamp(Int(c.unsafe_ptr()), 3) != resident_sample_stamp(Int(d.unsafe_ptr()), 3),
        "a short buffer is read whole")
    _ = len(a)
    _ = len(b)
    _ = len(c)
    _ = len(d)


def test_scope_thread() raises:
    require(resident_active() == MEMBER_SCOPE_NONE, "no scope before the open")
    var scope = resident_open(0)
    require(resident_active() == scope, "the open scope is this thread's")
    var nested = resident_open(1 << 16)
    require(nested == scope, "a second open nests in the first")
    var words = String("")
    try:
        resident_close(scope + 1)
    except e:
        words = String(e)
    require(words.find("is not the resident scope this thread opened") >= 0, "another handle refused: '" + words + "'")
    resident_close(nested)
    require(resident_active() == scope, "the inner close keeps the outer scope")
    resident_close(scope)
    require(resident_active() == MEMBER_SCOPE_NONE, "the outermost close ends the scope")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
