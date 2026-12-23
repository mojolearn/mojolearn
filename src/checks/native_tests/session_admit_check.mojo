# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The session's per-operation admission in core (lane NN1, 2026-12-07; autograd/session_op_admit.mojo
`session_eager`), driven over TYPED FINALS as the C library hands them (a `List[SchemaValue]` in the Python
signature's order), on the CPU column.

test_session_admit_linear: the network of checks/oracle_fixtures/blocks/Sequential.oracle case predict_relu
  (7 x 5 -> linear(8) relu linear(3), the planted parameters: per Linear its weight (in, out) row-major, then its
  bias) built with two `Session.linear` admissions (activation 'relu', then None) against the fixture's float64
  predictions at its rtol / atol (torch.nn.Sequential in float64, tools/oracle/gen_blocks.py).
test_session_admit_refusals: the door's words for linear's activation 'gelu' (bindings/autograd_ops_frontend_pyapi_
  door.mojo:1502), mse's reduction 'max' (torch's three words are served), dropout's p 1.0 (:1643), a tensor id
  given as a float (bindings/autograd_program_pyapi_door.mojo:481 `_integer`).
test_session_admit_mse_values: mse's reduction='none' and one tensor as prediction and target, values by hand.
test_unseeded_draws_advance: random operations with no seed and no counter take the session's draws in turn.
test_session_sink_no_dst_output_beside_a_dst_block: an output written with no dst (`put_int(-1, ...)`) while the
  caller gave a dst block lands in the RESULT and writes nothing outside the block (the word before it is planted).

Fault injection (tools/identity_lanes/native_faults.checks, lane NN1's arm): autograd/sabotage/nn1_linear_relu_code.
patch maps activation 'relu' to the sigmoid code, so the first linear's output changes and the predictions FAIL the
fixture.
Serial by nature: one small session (a few hundred words).
"""
from std.memory import UnsafePointer
from std.testing import TestSuite, assert_true
from core.cast_in import CastIn
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_FLOAT,
)
from core.member_abi import MEMBER_I64
from core.result_store import ResultArray
from sequence.exec import HostExec
from sequence.ops import FP
from autograd.rankn import ShapeN
from autograd.ops_api import OpsSession, ops_session, ops_session_open, ops_session_close, OPS_HOST
from autograd.autograd_ops_frontend_run import _SOP_LINEAR, _SOP_MSE, _SOP_DROPOUT
from autograd.session_op_admit import SessionArgs, SessionSink, session_eager


def _x_bits() -> List[UInt32]:
    var x: List[UInt32] = [
        3207388706, 1050658046, 1056121001, 1050617394, 1069075818, 3211172222, 3189623306, 1022671362,
        3215307013, 3217082215, 3219721260, 3218086744, 1045338683, 3208896211, 3219708799, 1062052232,
        3196961244, 3200390521, 3204496562, 3204842778, 3215467007, 3208682535, 3202481964, 3216947032,
        3205418097, 1071211467, 3211272806, 3199321603, 3210640394, 3200669685, 3216648622, 3205801971,
        3205531456, 1065452174, 1063706088,
    ]
    return x^


def _bits_f32(bits: UInt32) -> Float32:
    return UnsafePointer(to=bits).bitcast[Float32]()[]


def _bits_f64(bits: Int64) -> Float64:
    return UnsafePointer(to=bits).bitcast[Float64]()[]


def _w_bits() -> List[UInt32]:
    var w: List[UInt32] = [
        1059799748, 1032886119, 3185524694, 1028555893, 1054529244, 1045525536, 3198561406, 1042430840,
        3209664055, 3191531289, 1042172222, 3196461562, 3189759185, 3135544351, 3204359937, 3208760946,
        3182761893, 3205915903, 3201967620, 1043427319, 1062080287, 1039095344, 1029220066, 1058502234,
        1057708314, 1047747597, 3195225182, 1056914926, 3206389344, 1045146361, 1047857426, 1056560514,
        3203080556, 1035360514, 1058273117, 3180972330, 1057683422, 1026452298, 1050884305, 1054521953,
        3163866671, 3170370365, 1040537465, 1007854135, 3181343166, 3171839851, 3184474527, 1039190699,
        3187974720, 1060230471, 1059630631, 3193085328, 1030836948, 3196647429, 3204102054, 1051483894,
        3191806627, 3146051419, 1042482664, 1041851465, 3187960197, 1050450068, 3203734816, 1045755535,
        1025969724, 3156163076, 1042404549, 1047118843, 3206463593, 3193011157, 3204425230, 1028018005,
        3179442662, 3187999767, 1041014545,
    ]
    return w^


def _want() -> List[Int64]:
    var w: List[Int64] = [
        -4619632421346136711, 4583066985834452240, -4620129123933406962, -4634117993738010624,
        -4629523932972580864, 4594115694303379456, -4636517891441742823, 4599748000940304414,
        4594159782425298011, -4627312884468810112, 4600942430059642358, 4603380354441871590,
        -4626069192568435137, 4584092249576237520, -4641715945888209080, -4621383478765783739,
        4607662481104272930, 4604829913242281220, -4620315416752261569, 4586908914762351528,
        -4618195375939236477,
    ]
    return w^


def _upload(mut s: OpsSession[HostExec], values: List[Float32], at: Int, rows: Int, cols: Int) raises -> Int:
    return s.upload_nd(CastIn.f32_c(Int(values.unsafe_ptr()) + 4 * at, rows, cols), ShapeN.matrix(rows, cols), False)


def _upload_t(mut s: OpsSession[HostExec], values: List[Float32], at: Int, rows: Int, cols: Int) raises -> Int:
    """The (cols, rows) transpose of the (rows, cols) block at `at`: the fixture's (inputs, outputs) weight in
    torch's (outputs, inputs) layout, which Session.linear takes (lane w601)."""
    var t = List[Float32](capacity=rows * cols)
    for c in range(cols):  # small-loop(a fixture weight's columns)
        for r in range(rows):  # small-loop(its rows)
            t.append(values[at + r * cols + c])
    var h = _upload(s, t, 0, cols, rows)
    _ = len(t)
    return h


def _linear(mut s: OpsSession[HostExec], sid: Int, x: Int, w: Int, b: Int, activation: String) raises -> Int:
    """`Session.linear(x, w, b, activation)` through the core admission (finals in the Python order)."""
    var finals = List[SchemaValue]()
    finals.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(x), String("")))
    finals.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(w), String("")))
    finals.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(b), String("")))
    if activation.byte_length() == 0:
        finals.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    else:
        finals.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, activation.copy()))
    var made = Int64(0)
    var dsts: List[Int] = [Int(UnsafePointer(to=made))]
    var dtypes: List[Int64] = [Int64(MEMBER_I64)]
    var sink = SessionSink(Int(dsts.unsafe_ptr()), 1, 0, 0, Int(dtypes.unsafe_ptr()), 0)
    var hs = List[Int]()
    var ints = List[Int]()
    var fs = List[Float32]()
    var a = SessionArgs(Int(finals.unsafe_ptr()), len(finals))
    assert_true(session_eager[HostExec, OPS_HOST](s, sid, _SOP_LINEAR, a, hs, ints, fs, sink), "linear is eager")
    _ = len(finals)
    _ = len(dsts)
    _ = len(dtypes)
    return Int(made)


def _refused(mut s: OpsSession[HostExec], sid: Int, op: Int, var finals: List[SchemaValue], words: String) raises:
    var hs = List[Int]()
    var ints = List[Int]()
    var fs = List[Float32]()
    var results = List[ResultArray]()
    var sink = SessionSink(0, 0, 0, 0, 0, Int(UnsafePointer(to=results)))
    var a = SessionArgs(Int(finals.unsafe_ptr()), len(finals))
    var refused = False
    try:
        _ = session_eager[HostExec, OPS_HOST](s, sid, op, a, hs, ints, fs, sink)
    except error:
        refused = String(error).find(words) >= 0
        assert_true(refused, "refused in other words: " + String(error) + " (wanted: " + words + ")")
    assert_true(refused, "not refused: " + words)
    _ = len(finals)
    _ = len(results)


def test_session_admit_linear() raises:
    var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    var s = ops_session[HostExec, OPS_HOST](sid)
    try:
        var xs = List[Float32](capacity=35)
        var xb = _x_bits()
        for i in range(35):  # small-loop(the fixture's 35 inputs)
            xs.append(_bits_f32(xb[i]))
        var wb = _w_bits()
        var ws = List[Float32](capacity=75)
        for i in range(75):  # small-loop(the fixture's 75 parameters)
            ws.append(_bits_f32(wb[i]))
        var x = _upload(s[], xs, 0, 7, 5)
        # the fixture's weights are (inputs, outputs); Session.linear takes torch's (outputs, inputs)
        var w1 = _upload_t(s[], ws, 0, 5, 8)
        var b1 = _upload(s[], ws, 40, 1, 8)
        var w2 = _upload_t(s[], ws, 48, 8, 3)
        var b2 = _upload(s[], ws, 72, 1, 3)
        var h = _linear(s[], sid, x, w1, b1, "relu")
        var o = _linear(s[], sid, h, w2, b2, "")
        var got = List[Float32](length=21, fill=Float32(0))
        s[].download(o, FP(unsafe_from_address=Int(got.unsafe_ptr())))
        var want = _want()
        var rtol = _bits_f64(4532020583610935537)
        var atol = _bits_f64(4522084483640850652)
        for i in range(21):  # small-loop(the 21 predictions)
            var e = _bits_f64(want[i])
            var d = Float64(got[i]) - e
            assert_true(abs(d) <= atol + rtol * abs(e), "predict_relu[" + String(i) + "]: " + String(got[i])
                        + " against " + String(e))
        _ = len(xs)
        _ = len(ws)
    except error:
        ops_session_close[HostExec, OPS_HOST](sid)
        raise error^
    ops_session_close[HostExec, OPS_HOST](sid)


def test_session_admit_refusals() raises:
    var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    var s = ops_session[HostExec, OPS_HOST](sid)
    try:
        var one: List[Float32] = [1.0, 2.0, 3.0, 4.0]
        var x = _upload(s[], one, 0, 2, 2)
        var lin = List[SchemaValue]()
        lin.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(x), String("")))
        lin.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(x), String("")))
        lin.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
        lin.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("gelu")))
        _refused(s[], sid, _SOP_LINEAR, lin^, "ValueError: activation must be None, 'relu', 'sigmoid', 'tanh' or 'softmax'")
        # a reduction word outside torch's three is refused at admission, before any tensor is read (one tensor as
        # both operands is valid, so the word is the only fault the caller can be told about)
        var mse = List[SchemaValue]()
        mse.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(x), String("")))
        mse.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(x), String("")))
        mse.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("max")))
        _refused(s[], sid, _SOP_MSE, mse^, "ValueError: reduction must be 'mean', 'sum' or 'none'")
        var drop = List[SchemaValue]()
        drop.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(x), String("")))
        drop.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
        _refused(s[], sid, _SOP_DROPOUT, drop^, "ValueError: p must be in [0, 1)")
        var bad = List[SchemaValue]()
        bad.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
        bad.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(x), String("")))
        bad.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
        bad.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
        _refused(s[], sid, _SOP_LINEAR, bad^, "TypeError: input must be an integer")
        _ = len(one)
    except error:
        ops_session_close[HostExec, OPS_HOST](sid)
        raise error^
    ops_session_close[HostExec, OPS_HOST](sid)


def _mse(mut s: OpsSession[HostExec], sid: Int, p: Int, t: Int, reduction: String) raises -> Int:
    """`Session.mse(prediction, target, reduction)` through the core admission (finals in the Python order)."""
    var finals = List[SchemaValue]()
    finals.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(p), String("")))
    finals.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(t), String("")))
    finals.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, reduction.copy()))
    var made = Int64(0)
    var dsts: List[Int] = [Int(UnsafePointer(to=made))]
    var dtypes: List[Int64] = [Int64(MEMBER_I64)]
    var sink = SessionSink(Int(dsts.unsafe_ptr()), 1, 0, 0, Int(dtypes.unsafe_ptr()), 0)
    var hs = List[Int]()
    var ints = List[Int]()
    var fs = List[Float32]()
    var a = SessionArgs(Int(finals.unsafe_ptr()), len(finals))
    assert_true(session_eager[HostExec, OPS_HOST](s, sid, _SOP_MSE, a, hs, ints, fs, sink), "mse is eager")
    _ = len(finals)
    _ = len(dsts)
    _ = len(dtypes)
    return Int(made)


def test_session_admit_mse_values() raises:
    """mse's reduction='none' (the per-element squares, torch's) and one tensor as prediction and target (torch's
    zeros: the loss node reads the target from a copy), worked out by hand: x = [[1, 2], [3, 4]],
    y = [[0.5, 2], [1, 6]] -> (x - y)^2 = [[0.25, 0], [4, 4]]; mse(x, x) = 0 for 'none' and 'mean'."""
    var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
    var s = ops_session[HostExec, OPS_HOST](sid)
    try:
        var xv: List[Float32] = [1.0, 2.0, 3.0, 4.0]
        var yv: List[Float32] = [0.5, 2.0, 1.0, 6.0]
        var x = _upload(s[], xv, 0, 2, 2)
        var y = _upload(s[], yv, 0, 2, 2)
        var got = List[Float32](length=4, fill=Float32(-1))
        s[].download(_mse(s[], sid, x, y, "none"), FP(unsafe_from_address=Int(got.unsafe_ptr())))
        var want: List[Float32] = [0.25, 0.0, 4.0, 4.0]
        for i in range(4):  # small-loop(four elements)
            assert_true(got[i] == want[i], "mse 'none'[" + String(i) + "]: " + String(got[i]) + ", want "
                        + String(want[i]))
        var same = List[Float32](length=4, fill=Float32(-1))
        s[].download(_mse(s[], sid, x, x, "none"), FP(unsafe_from_address=Int(same.unsafe_ptr())))
        for i in range(4):  # small-loop(four elements)
            assert_true(same[i] == Float32(0), "mse(x, x, 'none')[" + String(i) + "]: " + String(same[i]))
        var one = List[Float32](length=1, fill=Float32(-1))
        s[].download(_mse(s[], sid, x, x, "mean"), FP(unsafe_from_address=Int(one.unsafe_ptr())))
        assert_true(one[0] == Float32(0), "mse(x, x): " + String(one[0]))
        _ = len(xv)
        _ = len(yv)
    except error:
        ops_session_close[HostExec, OPS_HOST](sid)
        raise error^
    ops_session_close[HostExec, OPS_HOST](sid)


def test_session_sink_no_dst_output_beside_a_dst_block() raises:
    """`put_int(-1, name, v)` (an output with no dst: owned_program_member's Program.save "bytes", its state counters)
    while the caller passed a dst block (the Mojo adapter's admit call gives one for every int output) goes to the
    RESULT and touches no memory outside the block. The word just BEFORE the block is planted with the address of a
    sentinel and the dtype word before the dtypes with MEMBER_I64: a read of `dsts[-1]` writes v into the sentinel, so
    this fails on every execution without the k < 0 refusal in SessionSink.dst (the parity_a_program_check_suite
    segfault, where that word was whatever an earlier test's allocation left)."""
    var sentinel = Int64(0)
    var mine = Int64(-5)
    var block: List[Int] = [Int(UnsafePointer(to=sentinel)), Int(UnsafePointer(to=mine))]
    var dtypes: List[Int64] = [Int64(MEMBER_I64), Int64(MEMBER_I64)]
    var results = List[ResultArray]()
    var sink = SessionSink(Int(block.unsafe_ptr()) + 8, 1, 0, 0, Int(dtypes.unsafe_ptr()) + 8,
                           Int(UnsafePointer(to=results)))
    sink.put_int(-1, String("bytes"), 7)
    assert_true(sentinel == 0, "put_int(-1) wrote through the word before the dst block: " + String(sentinel))
    assert_true(mine == -5, "put_int(-1) wrote into dst 0")
    assert_true(len(results) == 1 and results[0].name == "bytes", "put_int(-1) kept no RESULT field 'bytes'")
    var kept = UnsafePointer(to=results[0].data[0]).bitcast[Int64]()[]
    assert_true(kept == 7, "the RESULT field 'bytes' holds " + String(kept) + ", not 7")
    sink.put_int(0, String("id"), 11)
    assert_true(mine == 11 and sentinel == 0 and len(results) == 1, "put_int(0) did not write dst 0 alone")
    _ = len(block)
    _ = len(dtypes)
    _ = len(results)


def _draw(mut s: OpsSession[HostExec], k: Int, seed: SchemaValue, counter: SchemaValue) raises -> List[Int]:
    """`SessionArgs.draw_words` of a (seed, counter) pair at slots k and k + 1, on the session's own count."""
    var finals = List[SchemaValue]()
    for _ in range(k):  # small-loop(the arguments before the pair)
        finals.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    finals.append(seed.copy())
    finals.append(counter.copy())
    var words = List[Int]()
    SessionArgs(Int(finals.unsafe_ptr()), len(finals)).draw_words(k, "counter", s.draws, words)
    _ = len(finals)
    return words^


def test_unseeded_draws_advance() raises:
    """Lane w714 (autograd/session_op_admit.mojo `draw_words`, `draw_key`; arm autograd/sabotage/
    w714_session_draws_stand_still.patch): with no seed and no counter, successive draws take seeds 2**62 and 2**62 + 1
    (halves 0 and 1 over 0x40000000) at counter 0, a scan's key for the third draw is 3 * 2**32; draw 2**32 + 5 carries
    into the high half; a seed alone has counter 0, a counter alone seed 0, and neither moves the count; a second
    session starts the same sequence again."""
    var none = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var seven = SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(7), String(""))
    for _ in range(2):  # small-loop(two sessions: the same draws)
        var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
        var s = ops_session[HostExec, OPS_HOST](sid)
        try:
            var first = _draw(s[], 2, none, none)
            var seeded = _draw(s[], 2, seven, none)
            var counted = _draw(s[], 1, none, seven)
            var second = _draw(s[], 1, none, none)
            var finals = List[SchemaValue]()
            finals.append(none.copy())
            var a = SessionArgs(Int(finals.unsafe_ptr()), 1)
            var key = a.draw_key(0, s[].draws)
            _ = len(finals)
            var one: List[Int] = [0, 1073741824, 0]  # 2**62, its halves low first
            var two: List[Int] = [1, 1073741824, 0]  # 2**62 + 1
            for k in range(3):  # small-loop(the seed's two halves and the counter)
                assert_true(first[k] == one[k], "the first unseeded draw's word " + String(k) + " is " + String(first[k]))
                assert_true(second[k] == two[k], "the second's word " + String(k) + " is " + String(second[k]))
            assert_true(seeded[0] == 7 and seeded[1] == 0 and seeded[2] == 0, "a seed alone is not at counter 0")
            assert_true(counted[0] == 0 and counted[1] == 0 and counted[2] == 7, "a counter alone is not seed 0's")
            assert_true(key == 12884901888, "the third draw's scan key is " + String(key))
            assert_true(s[].draws == 3, "three unseeded draws counted " + String(s[].draws))
            s[].draws = 4294967301  # 2**32 + 5
            var far = _draw(s[], 1, none, none)
            assert_true(far[0] == 5 and far[1] == 1073741825 and far[2] == 0, "draw 2**32 + 5 is not seed 2**62 + 2**32 + 5")
            s[].reset()
            assert_true(s[].draws == 4294967302, "reset moved the session's count of draws")
        except error:
            ops_session_close[HostExec, OPS_HOST](sid)
            raise error^
        ops_session_close[HostExec, OPS_HOST](sid)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
