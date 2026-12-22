# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Parity of the old Python recurrent / scan / scatter tests (audit parity-tests E, chunk 5, 2026-12-09), host
column. What the old package's bindings/mojolearn/tests (last at e8b04101e1^) checked in the core's behaviour and no
current native check did; the Python-side parts (signatures, exception classes, returned objects, files) are the
Python adapter's and are not carried (no new Python tests, 2026-12-09).

Old tests carried here:
  test_nn_recurrent_boundary.py
    ::test_defaults_write_the_one_layer_they_always_wrote      test_recurrent_description case 0 (lstm, gru, rnn)
    ::test_bidirectional_two_layers_are_flattened_in_pytorch_order   case 1: gru(4, num_layers=2, bidirectional,
        dropout=0.25) is nine records in PyTorch's order, the dropout between the layers, the second reverse
        direction reading the dropout's output, the joins (0, 2) and (5, 7)
    ::test_stacked_unidirectional_equals_layers_added_one_by_one   case 2: lstm(4, num_layers=3) == lstm(4) x 3
    ::test_refusals                                             cases 3-9 (the door's words)
    ::test_projected_lstm_rejects_invalid_width                 cases 10-13 (proj_size -1, 4, 5, 1.25)
    ::test_projected_lstm_rejects_invalid_length                test_projected_lengths_refused (7 lengths)
    ::test_projected_lstm_masks_padding_and_carries_state       test_projected_padding (forward, reverse)
  test_nn_scan_boundary.py
    ::test_returns_steps_first_and_the_final_state_in_the_init_state_form  (the words: ys[-1] == h_n)
    ::test_reverse_keeps_time_order_and_ends_at_step_zero       test_scan_final_state_words (ys[0] == h_n)
  test_nn_scatter_boundary.py::test_refusals_in_words           test_segment_negative_id (a NEGATIVE id; the
        other refusals are checks/native_tests/nn_scatter.mojo run_refusals)

Entries called (all exist today): autograd/sequential_admit.mojo `seq_layer_words`, autograd/sequential_describe.mojo
`SeqDesc` / `seq_add_form` (as checks/native_tests/sequential_describe_check_suite.mojo calls them);
autograd/projected_lstm.mojo `projected_lstm`, `projected_lstm_check_lengths` (as nn_recurrent.mojo unit 10);
autograd/nn_scan_frontend.mojo `scan_session` (as nn_scan.mojo); autograd/nn_scatter.mojo `nn_segment`.
Expected values are the old tests' literals and invariants; nothing is computed by a reference library.

PARALLEL PLAN: every case is independent (its own description, Tape, HostExec or OpsSession), so each test's table
runs across the host cores with `check_cases`.
"""
from std.math import isfinite, nan, inf
from std.memory import bitcast
from std.testing import TestSuite
from sequence.exec import HostExec
from sequence.ops import FP
from autograd.tape import Tape, Tensor
from autograd.rankn_api import rn_shape
from autograd.model_blocks import ModelRules
from autograd.projected_lstm import projected_lstm, projected_lstm_check_lengths
from autograd.sequential_admit import seq_layer_words
from autograd.sequential_describe import SeqDesc, seq_add_form
from autograd.ops_api import OpsSession
from autograd.nn_scan_frontend import scan_session
from autograd.nn_scatter import nn_segment, SEGMENT_MAX
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from checks.native_tests.ops_higher_common import tensor, values
from checks.native_tests.testsuite_cases import check_cases, require

comptime _RECURRENT = 41   # SEQ_RECURRENT
comptime _BRANCH = 19      # SEQ_BRANCH
comptime _CONCAT = 20      # SEQ_CONCAT
comptime _DROPOUT = 7      # SEQ_DROPOUT
comptime _ADD = 2          # session operation codes (as nn_scan.mojo)
comptime _MUL = 4

comptime RECURRENT_CASES = 14
comptime LENGTH_CASES = 7
comptime PADDING_CASES = 2
comptime SCAN_CASES = 2


# ---------------------------------------------------------------- option values (the adapter's packed kinds)
def _int(x: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))


def _bool(x: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if x else 0.0, String(""))


def _float(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _text(x: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, x)


def _none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _options(hidden: SchemaValue, layers: SchemaValue, both: SchemaValue, p: SchemaValue, form: SchemaValue,
             projection: SchemaValue) -> List[SchemaValue]:
    """lstm(hidden_size, num_layers, bidirectional, dropout, output, proj_size), in the schema's order
    (core/schema/nn_sequential.json `lstm`; gru and rnn read the first five)."""
    var o = List[SchemaValue]()
    o.append(hidden.copy())
    o.append(layers.copy())
    o.append(both.copy())
    o.append(p.copy())
    o.append(form.copy())
    o.append(projection.copy())
    return o^


def _defaults(hidden: Int) -> List[SchemaValue]:
    """The schema defaults: num_layers=1, bidirectional=False, dropout=0.0, output='sequence', proj_size=0."""
    return _options(_int(hidden), _int(1), _bool(False), _float(0.0), _text("sequence"), _int(0))


def _torch_order(name: String, o: List[SchemaValue]) -> List[SchemaValue]:
    """lane w640b: the options above (hidden_size, num_layers, bidirectional, dropout, output, proj_size) in the
    methods' PyTorch order (autograd/sequential_admit.mojo `_row_recurrent`): hidden_size, num_layers, [rnn:
    nonlinearity 'tanh',] bias True, batch_first True, dropout, bidirectional, [lstm: proj_size,] output."""
    var t = List[SchemaValue]()
    t.append(o[0].copy())
    t.append(o[1].copy())
    if name == "rnn":
        t.append(_text("tanh"))
    t.append(_bool(True))
    t.append(_bool(True))
    t.append(o[3].copy())
    t.append(o[2].copy())
    if name == "lstm" or name == "projected_lstm":
        t.append(o[5].copy())
    t.append(o[4].copy())
    return t^


def _describe(name: String, o: List[SchemaValue]) raises -> SeqDesc:
    var d = SeqDesc()
    seq_add_form(d, seq_layer_words(name, _torch_order(name, o)))
    return d^


def _refused(name: String, o: List[SchemaValue], words: String) raises:
    var said = String("")
    try:
        _ = seq_layer_words(name, _torch_order(name, o))
    except error:
        said = String(error)
    require(said.byte_length() > 0, name + ": accepted options the old door refused ('" + words + "')")
    require(said.startswith("ValueError: "), name + ": refused as '" + said + "', not a ValueError")
    require(words in said, name + ": refused as '" + said + "', expected the words '" + words + "'")


def _same_layers(a: SeqDesc, b: SeqDesc, what: String) raises:
    require(len(a.layers) == len(b.layers), what + ": " + String(len(a.layers)) + " vs " + String(len(b.layers))
            + " records")
    for k in range(len(a.layers)):  # small-loop(the records of one description)
        var x = a.layers[k].copy()
        var y = b.layers[k].copy()
        require(x.code == y.code and x.a0 == y.a0 and x.a1 == y.a1 and x.f == y.f, what + ": record " + String(k))
        require(len(x.args) == len(y.args), what + ": record " + String(k) + " argument count")
        for j in range(len(x.args)):  # small-loop(six argument words)
            require(x.args[j] == y.args[j], what + ": record " + String(k) + " argument " + String(j))


def _recurrent_case(which: Int) raises:
    if which == 0:
        # the defaults write the one layer they always wrote, for the three cells
        var names: List[String] = ["lstm", "gru", "rnn"]
        var cells: List[Int] = [1, 2, 0]
        for k in range(3):  # small-loop(the three public names)
            var d = _describe(names[k], _defaults(4))
            require(len(d.layers) == 1, names[k] + "(4): " + String(len(d.layers)) + " records, want 1")
            var r = d.layers[0].copy()
            require(r.code == _RECURRENT and r.a0 == 4 and r.a1 == cells[k], names[k] + "(4): the record head")
            var want: List[Int] = [4, cells[k], 0, 0, 0, 0]
            for j in range(6):  # small-loop(six argument words)
                require(r.args[j] == want[j], names[k] + "(4): argument " + String(j) + " = " + String(r.args[j]))
    elif which == 1:
        var d = _describe("gru", _options(_int(4), _int(2), _bool(True), _float(0.25), _text("sequence"), _int(0)))
        var want: List[Int] = [_RECURRENT, _BRANCH, _RECURRENT, _CONCAT, _DROPOUT, _RECURRENT, _BRANCH, _RECURRENT,
                               _CONCAT]
        require(len(d.layers) == 9, "gru(2 layers, bidirectional, dropout): " + String(len(d.layers))
                + " records, want 9")
        for k in range(9):  # small-loop(nine records)
            require(d.layers[k].code == want[k], "record " + String(k) + " is kind " + String(d.layers[k].code)
                    + ", want " + String(want[k]))
        require(d.layers[4].f == 0.25, "the dropout between the layers keeps p = 0.25")
        require(d.layers[2].args[2] == 1 and d.layers[7].args[2] == 1, "the reverse directions (a2 = 1)")
        require(d.layers[1].a0 == -1, "the first reverse direction reads the model input (-1)")
        require(d.layers[6].a0 == 4, "the second reverse direction reads the dropout's output (4), read "
                + String(d.layers[6].a0))
        require(d.layers[3].args[0] == 0 and d.layers[3].args[1] == 2, "the first join is (0, 2)")
        require(d.layers[8].args[0] == 5 and d.layers[8].args[1] == 7, "the second join is (5, 7)")
    elif which == 2:
        var stacked = _describe("lstm", _options(_int(4), _int(3), _bool(False), _float(0.0), _text("sequence"),
                                                 _int(0)))
        var one = SeqDesc()
        for _ in range(3):  # small-loop(three layers added one by one)
            seq_add_form(one, seq_layer_words("lstm", _torch_order("lstm", _defaults(4))))
        _same_layers(stacked, one, "lstm(4, num_layers=3) against lstm(4) three times")
    elif which == 3:
        _refused("lstm", _options(_int(4), _int(0), _bool(False), _float(0.0), _text("sequence"), _int(0)),
                 "num_layers")
    elif which == 4:
        _refused("lstm", _options(_int(4), _float(1.5), _bool(False), _float(0.0), _text("sequence"), _int(0)),
                 "num_layers")
    elif which == 5:
        _refused("lstm", _options(_int(4), _int(1), _int(1), _float(0.0), _text("sequence"), _int(0)),
                 "bidirectional must be True or False")
    elif which == 6:
        _refused("lstm", _options(_int(4), _int(1), _bool(False), _float(1.0), _text("sequence"), _int(0)),
                 "dropout must be in [0, 1)")
    elif which == 7:
        _refused("lstm", _options(_int(4), _int(1), _bool(False), _float(-0.1), _text("sequence"), _int(0)),
                 "dropout must be in [0, 1)")
    elif which == 8:
        _refused("lstm", _options(_int(4), _int(1), _bool(False), _float(0.0), _text("last"), _int(0)),
                 "output must be 'sequence' or 'final'")
    elif which == 9:
        _refused("lstm", _options(_int(4), _int(1), _bool(False), _float(0.0), _none(), _int(0)),
                 "output must be 'sequence' or 'final'")
    else:
        # proj_size -1, 4, 5 and 1.25 of lstm(4): the projection must be an integer in (0, hidden_size)
        var widths: List[SchemaValue] = [_int(-1), _int(4), _int(5), _float(1.25)]
        _refused("lstm", _options(_int(4), _int(1), _bool(False), _float(0.0), _text("sequence"),
                                  widths[which - 10]), "proj_size")


def test_recurrent_description() raises:
    check_cases("recurrent description", RECURRENT_CASES, _recurrent_case)


# ---------------------------------------------------------------- the projected LSTM's lengths
def _length_case(which: Int) raises:
    """lengths (3, bad) for T = 3, B = 2: NaN, +inf, -inf, -1, 0, 1.5 and 4 are refused naming the lengths."""
    var bad: List[Float32] = [nan[DType.float32](), inf[DType.float32](), -inf[DType.float32](), -1.0, 0.0, 1.5,
                              4.0]
    var ex = HostExec()
    var tape = Tape()
    var lens: List[Float32] = [3.0, bad[which]]
    var t = tape.tensor(ex, lens, 1, 2)
    var said = String("")
    try:
        projected_lstm_check_lengths(tape, ex, t, 2, 3)
    except error:
        said = String(error)
    require(said.byte_length() > 0, "projected LSTM accepted the length " + String(bad[which]))
    require("lengths" in said and said.startswith("ValueError: "), "length " + String(bad[which]) + ": '" + said
            + "'")


def test_projected_lengths_refused() raises:
    check_cases("projected LSTM lengths", LENGTH_CASES, _length_case)


# ---------------------------------------------------------------- the projected LSTM over padding
comptime _PT = 3
comptime _PB = 2
comptime _PF = 2
comptime _PH = 3
comptime _PP = 2


def _projected_run(padding: Float32, reverse: Bool) raises -> List[List[Float32]]:
    """The old test's problem: x = arange(12) / 16 as (3, 2, 2) with the padded steps of row 1 (t >= 1) set to
    `padding`; the weights filled with 1/16 .. 5/16; h_0, c_0 given; lengths (3, 1). Returns y, h, c and the
    gradient of sum(y) with respect to x."""
    var ex = HostExec()
    var tape = Tape()
    var xv = List[Float32](length=_PT * _PB * _PF, fill=0)
    for i in range(len(xv)):  # small-loop(12 fixture values)
        xv[i] = Float32(i) / 16
    for t in range(1, _PT):  # small-loop(the padded steps of row 1)
        for f in range(_PF):  # small-loop(two features)
            xv[(t * _PB + 1) * _PF + f] = padding
    var x = tape.tensor_nd(ex, xv, rn_shape([_PT, _PB, _PF], "x"), True)
    var wi = tape.tensor(ex, List[Float32](length=4 * _PH * _PF, fill=Float32(1) / 16), 4 * _PH, _PF)
    var wh = tape.tensor(ex, List[Float32](length=4 * _PH * _PP, fill=Float32(2) / 16), 4 * _PH, _PP)
    var bi = tape.tensor(ex, List[Float32](length=4 * _PH, fill=Float32(3) / 16), 1, 4 * _PH)
    var bh = tape.tensor(ex, List[Float32](length=4 * _PH, fill=Float32(4) / 16), 1, 4 * _PH)
    var hr = tape.tensor(ex, List[Float32](length=_PP * _PH, fill=Float32(5) / 16), _PP, _PH)
    var h0v: List[Float32] = [0.125, -0.25, 0.5, 0.25]
    var h0 = tape.tensor(ex, h0v, _PB, _PP)
    var c0 = tape.tensor(ex, List[Float32](length=_PB * _PH, fill=0.125), _PB, _PH)
    var lens: List[Float32] = [3.0, 1.0]
    var lt = tape.tensor(ex, lens, 1, _PB)
    var out = projected_lstm(tape, ex, x, wi, wh, bi, bh, hr, reverse, h0, c0, lt)
    var seed = tape.tensor(ex, List[Float32](length=_PT * _PB * _PP, fill=1), _PT * _PB, _PP)
    tape.backward_with_rules(ex, out[0], seed, ModelRules())
    var result = List[List[Float32]]()
    result.append(tape.values(ex, out[0]))
    result.append(tape.values(ex, out[1]))
    result.append(tape.values(ex, out[2]))
    result.append(tape.gradients(ex, x))
    return result^


def _padding_case(which: Int) raises:
    var reverse = which == 1
    var tag = String("reverse") if reverse else String("forward")
    var clean = _projected_run(0.0, reverse)
    var polluted = _projected_run(nan[DType.float32](), reverse)
    var names: List[String] = ["y", "h", "c", "grad x"]
    for k in range(4):  # small-loop(y, h, c and the input gradient)
        require(len(clean[k]) == len(polluted[k]), tag + " " + names[k] + ": extents differ")
        for i in range(len(clean[k])):  # small-loop(fixture-sized words)
            require(isfinite(clean[k][i]), tag + " " + names[k] + " " + String(i) + " is not finite")
            require(bitcast[DType.uint32](clean[k][i]) == bitcast[DType.uint32](polluted[k][i]),
                    tag + " " + names[k] + " " + String(i) + ": NaN in the padding changed the word")
    var y = clean[0].copy()
    var h = clean[1].copy()
    require(len(y) == _PT * _PB * _PP and len(clean[2]) == _PB * _PH, tag + ": y (3, 2, 2) and c (2, 3)")
    var last = 0 if reverse else _PT - 1
    for i in range(_PB * _PP):  # small-loop(the final state's words)
        require(bitcast[DType.uint32](h[i]) == bitcast[DType.uint32](y[last * _PB * _PP + i]),
                tag + ": h_n is not y[" + String(last) + "] at " + String(i))
    for t in range(1, _PT):  # small-loop(the padded steps of row 1)
        for p in range(_PP):  # small-loop(the projected width)
            var carried = Float32(0.25 if p == 1 else 0.5) if reverse else y[(0 * _PB + 1) * _PP + p]
            require(bitcast[DType.uint32](y[(t * _PB + 1) * _PP + p]) == bitcast[DType.uint32](carried),
                    tag + ": the padded step " + String(t) + " of row 1 does not carry its state")
            for f in range(_PF):  # small-loop(two features)
                require(clean[3][(t * _PB + 1) * _PF + f] == 0, tag + ": a padded input has a gradient")


def test_projected_padding() raises:
    check_cases("projected LSTM padding", PADDING_CASES, _padding_case)


# ---------------------------------------------------------------- Session.scan: the final state's words
comptime _SB = 2
comptime _SD = 3
comptime _ST = 5


def _scan_case(which: Int) raises:
    """A linear cell h' = h * a + x (output h') scanned over 5 steps: the final state is the words of the last
    step's output (forward) or of step 0's (reverse)."""
    var reverse = which == 1
    var c = OpsSession[HostExec](HostExec(), False)
    try:
        var a = tensor(c, List[Float32](length=_SD, fill=0.5), [1, _SD])
        var h = tensor(c, List[Float32](length=_SB * _SD, fill=0), [_SB, _SD])
        var x = tensor(c, List[Float32](length=_SB * _SD, fill=0), [_SB, _SD])
        var hs1: List[Int] = [h, a]
        var ha = c.op(_MUL, hs1, List[Int](), List[Float32]())
        var hs2: List[Int] = [ha, x]
        var h2 = c.op(_ADD, hs2, List[Int](), List[Float32]())
        var ins: List[Int] = [h, x]
        var outs: List[Int] = [h2, h2]
        var cell = c.program(c.capture(ins, outs))
        var xv = List[Float32](length=_ST * _SB * _SD, fill=0)
        for i in range(len(xv)):  # small-loop(30 fixture values)
            xv[i] = Float32(i) / 50
        var xs = tensor(c, xv, [_ST, _SB, _SD])
        var h0 = tensor(c, List[Float32](length=_SB * _SD, fill=0), [_SB, _SD])
        var states: List[Int] = [h0]
        var got = scan_session(c, cell, xs, states, 0, cell.params, reverse)
        var ys = values(c, got[0], [_ST, _SB, _SD])
        var hn = values(c, got[1], [_SB, _SD])
        var at = 0 if reverse else _ST - 1
        for i in range(_SB * _SD):  # small-loop(the final state's words)
            require(bitcast[DType.uint32](hn[i]) == bitcast[DType.uint32](ys[at * _SB * _SD + i]),
                    String("reverse" if reverse else "forward") + " scan: h_n is not ys[" + String(at) + "] at "
                    + String(i))
    except error:
        c.close()
        raise error
    c.close()


def test_scan_final_state_words() raises:
    check_cases("scan final state", SCAN_CASES, _scan_case)


# ---------------------------------------------------------------- segment_max: a negative segment id
def test_segment_negative_id() raises:
    var ex = HostExec()
    var tape = Tape()
    var data = tape.tensor(ex, List[Float32](length=8, fill=1), 4, 2)
    var ids: List[Int] = [-1, 1, 0, 2]
    var words = List[Float32]()
    for i in range(len(ids)):  # small-loop(four ids as int32 words)
        words.append(bitcast[DType.float32](Int32(ids[i])))
    var it = tape.tensor(ex, words, 4, 1)
    var said = String("")
    try:
        _ = nn_segment(tape, ex, data, tape.value_of(ex, it), 4, 3, SEGMENT_MAX)
    except error:
        said = String(error)
    tape.release(ex)
    require(said == "ValueError: segment_max: segment id -1 at position 0 is outside [0, 3)",
            "segment_max with the id -1: '" + said + "'")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
