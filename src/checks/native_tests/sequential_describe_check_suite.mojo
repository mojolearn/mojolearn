# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's description built in core (lane NN2a, 2026-12-07): autograd/sequential_admit.mojo (the layer
methods' admission) and autograd/sequential_describe.mojo (the records and the program words) against the words the
Python door writes for the same calls, read from the door's source (bindings/sequential_description_pack.mojo and
bindings/sequential_description_unpack.mojo; file:line beside each check). No data, no kernel: the description only.

  * linear(8, True) is the record (1, 8, 1, 0.0, (8, 1, 0, 0, 0, 0)) (`_sequential_add_named` :388-393 then
    `sequential_append` :30: args (a0, a1, 0, 0, 0, 0)).
  * linear(8).relu().linear(1) over 3 features is the SPEC1 program [1, 3, 3, 1, 8, 1, 0, 2, 0, 0, 0, 1, 1, 1, 0]
    and three zero scalars (SequentialDescription.__init__ :91-124).
  * conv3d(4, 3, padding='same') packs its padding (1, 1, 1) as 1 | 1 << 10 | 1 << 20 and its words
    (4, kernel, stride, padding, bias + 2 groups, dilation) (:670-707; _triple :57-80).
  * lstm(5, num_layers=2, bidirectional=True) writes per layer a forward layer, a branch, a reverse layer and a
    concat: eight records, the reverse layers' a2 = 1 (`_recurrent_stack` :1382-1404).
  * linear(0) and dropout(1.5) are refused in the door's words, ValueError (:391, :402).
"""
from checks.native_tests.testsuite_cases import require
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT
from core.member_schema_types import SCHEMA_VALUE_TEXT
from autograd.sequential_admit import seq_layer_words, SEQ_FORM_RECORD
from autograd.sequential_describe import SeqDesc, seq_add_form, seq_append, seq_program
from sequence.nn_layer_member import nn_layer_norm_new


def _int(x: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))


def _bool(x: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if x else 0.0, String(""))


def _float(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _text(x: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, x)


def check_linear_record() raises:
    var o: List[SchemaValue] = [_int(8), _bool(True)]
    var w = seq_layer_words("linear", o)
    var want: List[Float64] = [Float64(SEQ_FORM_RECORD), 1.0, 8.0, 1.0, 0.0, 8.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    require(len(w) == len(want), "linear: " + String(len(w)) + " words")
    for k in range(len(want)):  # small-loop(one record's words)
        require(w[k] == want[k], "linear word " + String(k) + ": " + String(w[k]) + ", want " + String(want[k]))


def check_mlp_program() raises:
    var d = SeqDesc()
    var a: List[SchemaValue] = [_int(8), _bool(True)]
    seq_add_form(d, seq_layer_words("linear", a))
    _ = seq_append(d, 2, 0, 0, 0.0, List[Int](length=6, fill=0))
    var b: List[SchemaValue] = [_int(1), _bool(True)]
    seq_add_form(d, seq_layer_words("linear", b))
    var program = List[Int]()
    var scalars = List[Float64]()
    seq_program(d, 3, List[Int](), False, False, program, scalars)
    var want: List[Int] = [1, 3, 3, 1, 8, 1, 0, 2, 0, 0, 0, 1, 1, 1, 0]
    require(len(program) == len(want), "mlp program: " + String(len(program)) + " words")
    for k in range(len(want)):  # small-loop(the program's words)
        require(program[k] == want[k], "mlp program word " + String(k) + ": " + String(program[k]))
    require(len(scalars) == 3 and scalars[0] == 0.0 and scalars[2] == 0.0, "mlp scalars")


def check_conv3d_same() raises:
    # conv3d(out_channels=4, kernel_size=3, stride=1, padding='same', dilation=1, groups=1, bias=True)
    var o: List[SchemaValue] = [_int(4), _int(3), _int(1), _text("same"), _int(1), _int(1), _bool(True),
                                _text("zeros")]
    var w = seq_layer_words("conv3d", o)
    var triple3 = 3 | (3 << 10) | (3 << 20)
    var triple1 = 1 | (1 << 10) | (1 << 20)
    require(Int(w[1]) == 73 and Int(w[2]) == 4 and Int(w[3]) == triple3, "conv3d record head")
    require(Int(w[5]) == 4 and Int(w[6]) == triple3 and Int(w[7]) == triple1, "conv3d words 0 .. 2")
    require(Int(w[8]) == triple1, "conv3d 'same' padding: " + String(Int(w[8])) + ", want " + String(triple1))
    require(Int(w[9]) == 1 + 2 * 1 and Int(w[10]) == triple1, "conv3d bias + 2 groups, dilation")


def check_lstm_stack() raises:
    var d = SeqDesc()
    # lstm(5, num_layers=2, bias=True, batch_first=True, dropout=0.0, bidirectional=True, proj_size=0,
    # output='sequence') (lane w640b: PyTorch's order)
    var o: List[SchemaValue] = [_int(5), _int(2), _bool(True), _bool(True), _float(0.0), _bool(True), _int(0),
                                _text("sequence")]
    seq_add_form(d, seq_layer_words("lstm", o))
    require(len(d.layers) == 8, "lstm(2 layers, bidirectional): " + String(len(d.layers)) + " records, want 8")
    require(d.layers[0].code == 41 and d.layers[0].args[2] == 0, "the first layer's forward record")
    require(d.layers[1].code == 19 and d.layers[1].a0 == -1, "the branch back to the model input")
    require(d.layers[2].code == 41 and d.layers[2].args[2] == 1, "the first layer's reverse record (a2 = 1)")
    require(d.layers[3].code == 20 and d.layers[3].args[0] == 0 and d.layers[3].args[1] == 2,
            "the concat of the forward (0) and reverse (2) outputs")
    require(d.layers[5].a0 == 3, "the second layer's branch reads the first layer's concat (3)")


def check_refusals() raises:
    var zero: List[SchemaValue] = [_int(0), _bool(True)]
    var said = String("")
    try:
        _ = seq_layer_words("linear", zero)
    except error:
        said = String(error)
    require(said == "ValueError: out_features must be a positive integer", "linear(0): " + said)
    var high: List[SchemaValue] = [_float(1.5)]
    said = String("")
    try:
        _ = seq_layer_words("dropout", high)
    except error:
        said = String(error)
    require(said == "ValueError: p must be in [0, 1)", "dropout(1.5): " + said)


def run_checks() raises:
    check_linear_record()
    check_mlp_program()
    check_conv3d_same()
    check_lstm_stack()
    check_refusals()
    check_layer_norm_new()


def check_layer_norm_new() raises:
    """LayerNorm(4) is built with weight ones and bias zeros over 4 values (the door's seqln_initialize,
    bindings/sequence_layers_native_door.mojo:449-461)."""
    var w: List[Float64] = [14.0, 1e-5, 1.0, 1.0, 1.0, 4.0]
    var slot = nn_layer_norm_new(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(w.unsafe_ptr())), 6)
    require(slot.d == 4 and len(slot.weight) == 4 and len(slot.bias) == 4, "LayerNorm(4): d, weight, bias")
    for k in range(4):  # small-loop(the four values)
        require(slot.weight[k] == Float32(1) and slot.bias[k] == Float32(0), "LayerNorm weight ones, bias zeros")
    _ = w.unsafe_ptr()
