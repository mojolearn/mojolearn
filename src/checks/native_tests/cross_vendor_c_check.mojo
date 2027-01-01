# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.cross_vendor.ordered_fold
# oracle-invariant: mojolearn.cross_vendor.state_hash
# oracle-invariant: mojolearn.cross_vendor.LearningRateTable
# oracle-invariant: mojolearn.cross_vendor.BatchFeed
# oracle-invariant: mojolearn.cross_vendor.Coordinator
"""THE CROSS-VENDOR NAMES OF THE C LIBRARY (lane P1c, 2026-12-07): the typed function entry
core/cross_vendor_fn_entry.mojo (`cross_vendor_fn_entry_v1`, the request words core/function_call.mojo lends) and the
member core/cross_vendor_member.mojo (`_cross_vendor_member` over a MemberCall, as core/member_abi.mojo `member_call`
hands it), on the host column, with expectations independent of the code under test:

  0  ordered_fold of three gradients: 1 + 0.5 + 0.25 = 1.75, 2 + 0.25 + 0.25 = 2.5, -0.25 + 0.25 + 0 = +0 (exact)
  1  ordered_fold with a prefix: [10, 20] + [1, 2] + [3, 4] = [14, 26]
  2  ordered_fold of [total, shard] (the deleted fold_pair): [1, -2] + [0.5, 2] = [1.5, +0]
  3  state_hash: FIPS 180-2 B.2, SHA-256 of the 448-bit message split over parameters, m, v, flags
  4  state_hash without m: Python's KeyError of `state['m']`
  5  LearningRateTable([0.5, 0.25, 0.1], start_step=10): step 11 is 0.25, step 12 float32(0.1), step 13 refused
  6  BatchFeed(int32[2, 2, 1, 3] = 0 .. 11, start_step=5): (6, 0) is [6, 7, 8], (6, 1) is [9, 10, 11]
  7  a Coordinator row's log line: the door's JSON (keys sorted, no spaces, Python's float repr)

FAIL-PROOF EDITS (each a registered fault arm, tools/identity_lanes/native_faults.checks; each must fail a named
case): the fold skips its last gradient (cases 0, 1: core/sabotage/p1c_fold_skip_last.patch); state_hash hashes m
before parameters (case 3: core/sabotage/p1c_state_hash_order.patch); a rate one step late (case 5:
core/sabotage/p1c_rate_step.patch); a batch one shard over (case 6: core/sabotage/p1c_feed_shard.patch).
Host column; independent cases across the host's cores.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require, CPU_COLUMN_BUILD
from core.device_route import DeviceRoute
from core.abi.abi_core import (
    MemberCall, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT,
    MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, MEMBER_BLOCK_FAMILY,
)
from core.member_dtypes import MEMBER_I32
from core.result_store import result_at, result_field, result_release
from core.native_descriptor_call import native_descriptor_error
from training.cross_vendor_fn_entry import CV_FN_ORDERED_FOLD, CV_FN_STATE_HASH, CV_FN_ADDRESSES, \
    CV_FN_INTS, cross_vendor_fn_entry_v1
from training.cross_vendor_member import _cross_vendor_member, cross_row_json, CV_BLOCK_BATCH, CV_BLOCK_RATE
from training.cross_vendor_native_run import CrossCoordinatorState

comptime C_CHECK_CASES = 8
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _word(v: Float32) -> UInt32:
    return bitcast[DType.uint32](v)


def _entry(operation: Int, a: List[Int], q: List[Int]) raises -> Int:
    """One call of the function entry; its minted RESULT (a refusal raises its text, read through the core's own sink
    core/native_descriptor_call.mojo `native_descriptor_error`)."""
    var result = List[Int](length=1, fill=0)
    var floats = List[Float64](length=1, fill=0.0)
    var said = List[UInt8]()
    var status = cross_vendor_fn_entry_v1(operation, Int(a.unsafe_ptr()), CV_FN_ADDRESSES, Int(q.unsafe_ptr()),
                                          CV_FN_INTS, Int(floats.unsafe_ptr()), 0, Int(result.unsafe_ptr()),
                                          Int(MutPointer(to=said)), native_descriptor_error)
    _ = len(a)
    _ = len(q)
    _ = len(floats)
    if status != 0:
        var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(said.unsafe_ptr())),
                         length=len(said))
        var text = String(from_utf8=bytes)
        # lane native-fix (2026-12-08): `said` named after the String is built from its bytes (freed at its last
        # named use: 'Cannot construct a String from invalid UTF-8 data' at de88929710)
        _ = len(said)
        raise Error(text)
    return result[0]


def _shape(n: Int) -> List[Int64]:
    var block = List[Int64](length=9, fill=Int64(0))
    block[0] = 1
    block[1] = Int64(n)
    return block^


def _total(handle: Int) raises -> List[Float32]:
    var r = result_at(handle)
    ref field = r[].arrays[result_field(r, "total")]
    var out = List[Float32](length=field.rows, fill=Float32(0))
    for i in range(field.rows):  # small-loop(a fixture's few values)
        out[i] = _F32P(unsafe_from_address=Int(field.data.unsafe_ptr()))[i]
    result_release(handle)
    return out^


def _same(got: List[Float32], want: List[Float32], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " values, want " + String(len(want)))
    for i in range(len(want)):  # small-loop(a fixture's few values)
        require(_word(got[i]) == _word(want[i]), what + ": element " + String(i) + " is " + String(got[i]) + ", want "
            + String(want[i]))


def _fold_case(which: Int) raises:
    var g0: List[Float32] = [1.0, 2.0, -0.25]
    var g1: List[Float32] = [0.5, 0.25, 0.25]
    var g2: List[Float32] = [0.25, 0.25, 0.0]
    var prefix: List[Float32] = [10.0, 20.0]
    var p0: List[Float32] = [1.0, 2.0]
    var p1: List[Float32] = [3.0, 4.0]
    var a = List[Int](length=CV_FN_ADDRESSES, fill=0)
    var q = List[Int](length=CV_FN_INTS, fill=0)
    var s3 = _shape(3)
    var s2 = _shape(2)
    var table = List[Int64]()
    if which == 0:
        table = [Int64(3), Int64(Int(g0.unsafe_ptr())), 0, 0, Int64(Int(s3.unsafe_ptr())),
                 Int64(Int(g1.unsafe_ptr())), 0, 0, Int64(Int(s3.unsafe_ptr())),
                 Int64(Int(g2.unsafe_ptr())), 0, 0, Int64(Int(s3.unsafe_ptr()))]
        a[0] = Int(table.unsafe_ptr())
        var want: List[Float32] = [1.75, 2.5, 0.0]
        _same(_total(_entry(CV_FN_ORDERED_FOLD, a, q)), want, "ordered_fold of three gradients")
    elif which == 1:
        table = [Int64(2), Int64(Int(p0.unsafe_ptr())), 0, 0, Int64(Int(s2.unsafe_ptr())),
                 Int64(Int(p1.unsafe_ptr())), 0, 0, Int64(Int(s2.unsafe_ptr()))]
        a[0] = Int(table.unsafe_ptr())
        a[1] = Int(prefix.unsafe_ptr())
        q[0] = 1
        q[1] = 2
        var want: List[Float32] = [14.0, 26.0]
        _same(_total(_entry(CV_FN_ORDERED_FOLD, a, q)), want, "ordered_fold after a prefix")
    else:
        # (was fold_pair(total, shard), deleted by lane w520-d1, plan NO_DUPLICATES T8: ordered_fold([total, shard]))
        var total: List[Float32] = [1.0, -2.0]
        var shard: List[Float32] = [0.5, 2.0]
        table = [Int64(2), Int64(Int(total.unsafe_ptr())), 0, 0, Int64(Int(s2.unsafe_ptr())),
                 Int64(Int(shard.unsafe_ptr())), 0, 0, Int64(Int(s2.unsafe_ptr()))]
        a[0] = Int(table.unsafe_ptr())
        var want: List[Float32] = [1.5, 0.0]
        _same(_total(_entry(CV_FN_ORDERED_FOLD, a, q)), want, "ordered_fold of [total, shard]")
        _ = len(total)
        _ = len(shard)
    _ = len(table)
    _ = len(g0)
    _ = len(g1)
    _ = len(g2)
    _ = len(prefix)
    _ = len(p0)
    _ = len(p1)
    _ = len(s3)
    _ = len(s2)


def _text_bytes(text: String) -> List[UInt8]:
    var out = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(a fixture text's bytes)
        out.append(view[i])
    return out^


def _state_case(missing_m: Bool) raises:
    var message = String("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
    var parts: List[String] = [String("abcdbcde"), String("cdefdefg"), String("efghfghi"),
                               String("ghijhijkijkljklmklmnlmnomnopnopq")]
    var names: List[String] = [String("parameters"), String("m"), String("v"), String("flags")]
    var data = List[List[UInt8]]()
    var keys = List[List[UInt8]]()
    var shapes = List[List[Int64]]()
    for k in range(4):  # small-loop(four state buffers)
        data.append(_text_bytes(parts[k]))
        keys.append(_text_bytes(names[k]))
        shapes.append(_shape(parts[k].byte_length()))
    var table = List[Int64]()
    table.append(Int64(3 if missing_m else 4))
    for k in range(4):  # small-loop(four state buffers)
        if missing_m and k == 1:
            continue
        table.append(Int64(Int(data[k].unsafe_ptr())))
        table.append(0)
        table.append(4)  # MEMBER_U8
        table.append(Int64(Int(keys[k].unsafe_ptr())))
        table.append(Int64(len(keys[k])))
        table.append(Int64(Int(shapes[k].unsafe_ptr())))
    var a = List[Int](length=CV_FN_ADDRESSES, fill=0)
    var q = List[Int](length=CV_FN_INTS, fill=0)
    a[3] = Int(table.unsafe_ptr())
    if missing_m:
        var refused = String("")
        try:
            _ = _entry(CV_FN_STATE_HASH, a, q)
        except error:
            refused = String(error)
        require(refused.find("KeyError: 'm'") >= 0, "state_hash without m: refused with '" + refused + "'")
    else:
        var handle = _entry(CV_FN_STATE_HASH, a, q)
        var r = result_at(handle)
        ref field = r[].arrays[result_field(r, "sha256")]
        var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr())),
                         length=64)
        var got = String(from_utf8=bytes)
        result_release(handle)
        require(got == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
                "state_hash of FIPS 180-2 B.2 is " + got + " (" + message + ")")
    _ = len(table)
    _ = len(data)
    _ = len(keys)
    _ = len(shapes)


def _member(operation: Int, mut call: MemberCall) raises:
    _ = _cross_vendor_member(operation, Int(MutPointer(to=call)))


def _rates_case() raises:
    var words: List[Float64] = [1.0, 10.0, 3.0, 0.5, 0.25, 0.1]
    var call = MemberCall(DeviceRoute(0))
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _member(MEMBER_OP_NEW, call)
    var state = call.state
    for step in range(11, 14):  # small-loop(three calls)
        var options: List[Float64] = [Float64(step)]
        var q = MemberCall(DeviceRoute(0), state)
        q.params = Int(options.unsafe_ptr())
        q.param_count = 1
        q.flags = MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY
        q.block = 0
        var refused = String("")
        try:
            _member(MEMBER_OP_TRANSFORM, q)
        except error:
            refused = String(error)
        _ = len(options)
        if step == 13:
            require(refused == "ValueError: LearningRateTable step falls outside its retained schedule",
                    "the rate of step 13 is refused, got '" + refused + "'")
            continue
        require(refused.byte_length() == 0, "the rate of step " + String(step) + " was refused: " + refused)
        var e = MemberCall(DeviceRoute(0), state)
        e.block = CV_BLOCK_RATE
        _member(MEMBER_OP_EXPORT, e)
        var got = _F64P(unsafe_from_address=e.dst.data)[0]
        var want = 0.25 if step == 11 else Float64(Float32(0.1))
        require(got == want, "the rate of step " + String(step) + " is " + String(got) + ", want " + String(want))
    var f = MemberCall(DeviceRoute(0), state)
    _member(MEMBER_OP_FREE, f)
    _ = len(words)


def _feed_case() raises:
    var words: List[Float64] = [0.0, 5.0]
    var call = MemberCall(DeviceRoute(0))
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _member(MEMBER_OP_NEW, call)
    _ = len(words)  # lane w697: read by NEW through call.params (it was last named before the call)
    var state = call.state
    var batches = List[Int32](length=12, fill=Int32(0))
    for i in range(12):  # small-loop(the fixture's words)
        batches[i] = Int32(i)
    # the method's ARRAY BLOCK (core/member_abi.mojo `arrays .. array_dtypes`): lane wire-core 0488ecc8d0
    # (docs/plans/WIRE_WAVE1_CONTRACT.md A2) moved the members onto lane NN1's one form on purpose; the old
    # [count, address, 0, dtype, shape] table this case gave is read by no member (lane native-fix, 2026-12-08)
    var shape: List[Int64] = [Int64(2), 2, 1, 3]
    var addresses: List[Int] = [Int(batches.unsafe_ptr())]
    var ranks: List[Int64] = [Int64(4)]
    var shapes: List[Int] = [Int(shape.unsafe_ptr())]
    var dtypes: List[Int64] = [Int64(MEMBER_I32)]
    var fit = MemberCall(DeviceRoute(0), state)
    fit.arrays = Int(addresses.unsafe_ptr())
    fit.array_count = 1
    fit.array_ranks = Int(ranks.unsafe_ptr())
    fit.array_shapes = Int(shapes.unsafe_ptr())
    fit.array_dtypes = Int(dtypes.unsafe_ptr())
    _member(MEMBER_OP_FIT, fit)
    _ = len(addresses)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)
    _ = len(shape)
    _ = len(batches)
    for shard in range(2):  # small-loop(two shards)
        var options: List[Float64] = [6.0, Float64(shard)]
        var q = MemberCall(DeviceRoute(0), state)
        q.params = Int(options.unsafe_ptr())
        q.param_count = 2
        q.flags = MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY
        q.block = 0
        _member(MEMBER_OP_TRANSFORM, q)
        _ = len(options)
        var e = MemberCall(DeviceRoute(0), state)
        e.block = CV_BLOCK_BATCH
        _member(MEMBER_OP_EXPORT, e)
        require(e.dst.rows == 1 and e.dst.cols == 3, "BatchFeed(6, " + String(shard) + ") has shape 1 x 3")
        var got = _I32P(unsafe_from_address=e.dst.data)
        var first = 6 + 3 * shard
        for k in range(3):  # small-loop(one batch row)
            require(Int(got[k]) == first + k, "BatchFeed(6, " + String(shard) + ")[" + String(k) + "] is "
                + String(Int(got[k])) + ", want " + String(first + k))
    var f = MemberCall(DeviceRoute(0), state)
    _member(MEMBER_OP_FREE, f)


def _log_case() raises:
    var c = CrossCoordinatorState()
    c.row_losses = [0.5, 1.25]
    c.row_agreed = String("aa")
    c.row_total_hash = String("bb")
    c.row_states = [String("aa"), String("aa")]
    c.timing_keys = [String("step_seconds"), String("apply_sent")]
    c.timing_values = [0.25, 0.125]
    var names: List[String] = [String("w2"), String("w1")]
    var vendors: List[String] = [String("cuda"), String("hip")]
    var line = cross_row_json(c, names, vendors, 6)
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(line.unsafe_ptr())),
                     length=len(line))
    var got = String(from_utf8=bytes)
    _ = len(line)  # lane native-fix: the line outlives the String read from its bytes (garbled at de88929710)
    var want = String("{\"losses\":[0.5,1.25],\"protocol\":\"gathered\",\"state\":\"aa\",\"step\":7,\"timing\":")
    want += "{\"apply_sent\":0.125,\"step_seconds\":0.25},\"total_sha256\":\"bb\",\"vendors\":{\"w1\":\"hip\","
    want += "\"w2\":\"cuda\"},\"workers\":{\"w1\":\"aa\",\"w2\":\"aa\"}}\n"
    require(got == want, "the row's log line\n  got:  " + got + "  want: " + want)


def run_case(which: Int) raises:
    if which <= 2:
        _fold_case(which)
    elif which <= 4:
        _state_case(which == 4)
    elif which == 5:
        _rates_case()
    elif which == 6:
        _feed_case()
    else:
        _log_case()


def test_cross_vendor_c() raises:
    comptime if CPU_COLUMN_BUILD:
        def task(unit: Int) raises:
            run_case(unit)

        check_cases("cross_vendor_c_check", C_CHECK_CASES, task)


def main() raises:
    var suite = TestSuite()
    suite.test[test_cross_vendor_c]()
    suite^.run()
