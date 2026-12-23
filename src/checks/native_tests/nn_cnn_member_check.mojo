# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The C library's CNN layer member against the torch oracle fixtures and PyTorch's properties (lane nn-cnn,
2026-12-07). The driver of the lane's fault arms (tools/identity_lanes/native_faults.checks rows faults-nncnn-*).

Each layer is built from its NEW words (x_cnn/nn_cnn_admit.mojo `nn_cnn_construct_words` over the case's values as the
C reader hands them) by x_cnn/nn_cnn_layer_member.mojo `nn_cnn_slot_new`, and run by `nn_cnn_forward_into` /
`nn_cnn_backward_into` (the member's one body) on the host image's x_cnn entry. Units:
  0-9   every case of checks/oracle_fixtures/cnn/*.oracle (the slot order of checks/native_tests/oracle_cnn.mojo): the
        forward, the input gradient, Conv's weight and bias gradients, BatchNorm's parameter gradients and running
        statistics, each at the case's tolerance
  10    Dropout2d: whole channels zeroed or scaled by 1 / (1 - p); two training forwards draw two masks; the backward
        is grad_out * mask
  11    BasicBlock with zero convolution weights: forward relu(x), backward grad_out where x > 0
and test_unseeded_layers_draw_in_turn: layers made with no seed take the process's default sequence in turn.

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . \
        checks/native_tests/nn_cnn_member_check.mojo

The host column's define is required (tools/ops/native_fault_runner.py `native_flags`, "native-check: cpu"): without it the
layers take the GPU column's resident forms (x_cnn/nn_cnn_layers.mojo NN_CNN_DEVICE), which the host entry refuses.
Kept inputs are borrowed (lane nn-cnn2): each case names its x again after the backward.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import OracleCase, oracle_read, oracle_index, oracle_check_out, widen
from checks.native_tests.cnn_cases import cnn_entry, addr
from core.default_stream import DefaultStream, default_stream_get, default_stream_put
from x_cnn.host.entry_runs_host import publish_x_cnn_host_entries
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS,
)
from x_cnn.nn_cnn_admit import nn_cnn_construct_words
from x_cnn.nn_cnn_layer_member import NnCnnSlot, nn_cnn_slot_new, nn_cnn_forward_into, nn_cnn_backward_into

comptime _UNITS = 12
comptime _SlotP = MutPointer[NnCnnSlot, MutUntrackedOrigin]


def _int(v: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(v), String(""))


def _float(v: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, v, String(""))


def _bool(v: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if v else 0.0, String(""))


def _none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _text(v: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, v.copy())


def _pair(a: Int, b: Int) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    v.numbers.append(Float64(a))
    v.numbers.append(Float64(b))
    return v^


def _prod(shape: List[Int]) -> Int:
    var n = 1
    for i in range(len(shape)):  # small-loop(rank)
        n *= shape[i]
    return n


def _slot(kind: Int, finals: List[SchemaValue]) raises -> NnCnnSlot:
    return nn_cnn_slot_new(nn_cnn_construct_words(kind, finals, 0))


def _modes(code: Int) -> String:
    if code == 1:
        return String("reflect")
    if code == 2:
        return String("replicate")
    if code == 3:
        return String("circular")
    return String("zeros")


def _conv(c: OracleCase, one: Bool) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var ch = c.word("C", 1)
    var h = c.word("H", 1)
    var w = c.word("W", 1)
    var oc = c.word("OC", 1)
    var groups = c.word("GROUPS", 1)
    var bias = c.word("BIAS", 1) != 0
    var finals = List[SchemaValue]()
    finals.append(_int(ch))
    finals.append(_int(oc))
    if one:
        finals.append(_int(c.word("KW", 1)))
        finals.append(_int(c.word("SW", 1)))
        finals.append(_text("same") if c.word("SAME", 0) != 0 else _int(c.word("PL", 0)))
        finals.append(_int(c.word("DW", 1)))
    else:
        finals.append(_pair(c.word("KH", 1), c.word("KW", 1)))
        finals.append(_pair(c.word("SH", 1), c.word("SW", 1)))
        finals.append(_text("same") if c.word("SAME", 0) != 0 else _pair(c.word("PT", 0), c.word("PL", 0)))
        finals.append(_pair(c.word("DH", 1), c.word("DW", 1)))
    finals.append(_int(groups))
    finals.append(_bool(bias))
    finals.append(_text(_modes(c.word("MODE", 0))))
    finals.append(_int(0))
    finals.append(_none())
    var slot = _slot(1 if one else 0, finals)
    var w_in = c.ins[1].words.copy()
    var b_in = c.ins[2].words.copy()
    var ws: List[Int] = [oc, ch // groups, c.word("KH", 1), c.word("KW", 1)]
    slot.conv.set_weights(addr(w_in), ws, addr(b_in), len(b_in), bias)
    var p = _SlotP(unsafe_from_address=Int(UnsafePointer(to=slot)))
    var x = c.ins[0].words.copy()
    var g = c.ins[3].words.copy()
    var xs: List[Int] = [n, ch, h, w]
    if one:
        xs = [n, ch, w]
    var y = List[Float32](length=len(c.outs[0].want), fill=Float32(0))
    nn_cnn_forward_into(p, cnn_entry(), addr(x), xs, addr(y))
    var oshape = slot.conv.out_shape(slot.conv.x_shape)
    var gs = oshape.copy()
    if one:
        gs = [oshape[0], oshape[1], oshape[3]]
    var dx = List[Float32](length=len(x), fill=Float32(0))
    nn_cnn_backward_into(p, cnn_entry(), addr(g), gs, addr(dx))
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(dx))
    out.append(widen(slot.conv.grad_weight))
    if bias:
        out.append(widen(slot.conv.grad_bias))
    _ = x^
    _ = g^
    _ = w_in^
    _ = b_in^
    return out^


def _pool(c: OracleCase, kind: Int) raises -> List[List[Float64]]:
    var one = kind == 4 or kind == 5
    var maxed = kind == 2 or kind == 4
    var finals = List[SchemaValue]()
    if one:
        finals.append(_int(c.word("KW", 1)))
        finals.append(_int(c.word("SW", 1)))
        finals.append(_int(c.word("PW", 0)))
        if maxed:
            finals.append(_int(c.word("DW", 1)))
    else:
        finals.append(_pair(c.word("KH", 1), c.word("KW", 1)))
        finals.append(_pair(c.word("SH", 1), c.word("SW", 1)))
        finals.append(_pair(c.word("PH", 0), c.word("PW", 0)))
        if maxed:
            finals.append(_pair(c.word("DH", 1), c.word("DW", 1)))
    finals.append(_bool(c.word("CEIL", 0) != 0))
    if kind == 2:
        # MaxPool2d's finals carry count_include_pad after ceil_mode (genfix 2026-12-07, on purpose: _Pool2d's
        # __init__, core/schema/nn_cnn_layers.json; x_cnn/nn_cnn_admit.mojo reads it): without it the core read the
        # finals past their end (rc 132 at de88929710). Lane native-fix 2026-12-08; its default True.
        finals.append(_bool(True))
    if not maxed:
        finals.append(_bool(c.word("INCLUDE_PAD", 1) != 0))
        if not one:
            finals.append(_int(c.word("DIVISOR", 0)) if c.word("DIVISOR", 0) != 0 else _none())
    finals.append(_none())
    var slot = _slot(kind, finals)
    var p = _SlotP(unsafe_from_address=Int(UnsafePointer(to=slot)))
    var n = c.word("N", 1)
    var ch = c.word("C", 1)
    var xs: List[Int] = [n, ch, c.word("H", 1), c.word("W", 1)]
    if one:
        xs = [n, ch, c.word("W", 1)]
    var x = c.ins[0].words.copy()
    var g = c.ins[1].words.copy()
    var y = List[Float32](length=len(g), fill=Float32(0))
    nn_cnn_forward_into(p, cnn_entry(), addr(x), xs, addr(y))
    var o = slot.pool.out_shape(slot.pool.x_shape)
    var gs = o.copy()
    if one:
        gs = [o[0], o[1], o[3]]
    var dx = List[Float32](length=len(x), fill=Float32(0))
    nn_cnn_backward_into(p, cnn_entry(), addr(g), gs, addr(dx))
    _ = slot.kind  # audit fix-neural: `p` points at `slot`, whose last named use was out_shape before the backward
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(dx))
    _ = x^
    _ = g^
    return out^


def _adaptive(c: OracleCase, maxed: Bool) raises -> List[List[Float64]]:
    var finals = List[SchemaValue]()
    finals.append(_pair(c.word("OH", 1), c.word("OW", 1)))
    finals.append(_none())
    var slot = _slot(10 if maxed else 9, finals)
    var p = _SlotP(unsafe_from_address=Int(UnsafePointer(to=slot)))
    var xs: List[Int] = [c.word("N", 1), c.word("C", 1), c.word("H", 1), c.word("W", 1)]
    var gs: List[Int] = [c.word("N", 1), c.word("C", 1), c.word("OH", 1), c.word("OW", 1)]
    var x = c.ins[0].words.copy()
    var g = c.ins[1].words.copy()
    var y = List[Float32](length=_prod(gs), fill=Float32(0))
    var dx = List[Float32](length=len(x), fill=Float32(0))
    nn_cnn_forward_into(p, cnn_entry(), addr(x), xs, addr(y))
    nn_cnn_backward_into(p, cnn_entry(), addr(g), gs, addr(dx))
    _ = slot.kind  # lane fix-neural (native checks 193a89cbe1: "input has 4 channels, the layer 0"): `p` points at
    # `slot`, freed at its last named use (the pointer's construction), so the calls read a destroyed slot; kept here
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(dx))
    _ = x^
    _ = g^
    return out^


def _bn(c: OracleCase, one: Bool) raises -> List[List[Float64]]:
    var ch = c.word("C", 1)
    var n = c.word("N", 1)
    var hw = c.word("HW", 1)
    var finals = List[SchemaValue]()
    finals.append(_int(ch))
    finals.append(_float(1e-5))
    finals.append(_float(c.real("MOMENTUM", 0.1)) if c.word("HAS_MOMENTUM", 1) != 0 else _none())
    finals.append(_bool(True))
    finals.append(_bool(True))
    finals.append(_none())
    var slot = _slot(7 if one else 6, finals)
    slot.bn.weight = c.ins[1].words.copy()
    slot.bn.bias_ = c.ins[2].words.copy()
    slot.bn.running_mean = c.ins[3].words.copy()
    slot.bn.running_var = c.ins[4].words.copy()
    slot.bn.training = c.word("TRAINING", 1) != 0
    var p = _SlotP(unsafe_from_address=Int(UnsafePointer(to=slot)))
    var xs: List[Int] = [n, ch, hw]
    if hw == 1:
        xs = [n, ch]
    var x = c.ins[0].words.copy()
    var g = c.ins[5].words.copy()
    var y = List[Float32](length=len(x), fill=Float32(0))
    var dx = List[Float32](length=len(x), fill=Float32(0))
    nn_cnn_forward_into(p, cnn_entry(), addr(x), xs, addr(y))
    nn_cnn_backward_into(p, cnn_entry(), addr(g), xs, addr(dx))
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(dx))
    out.append(widen(slot.bn.grad_weight))
    out.append(widen(slot.bn.grad_bias))
    out.append(widen(slot.bn.running_mean))
    out.append(widen(slot.bn.running_var))
    _ = x^
    _ = g^
    return out^


def _kind_of(stem: String) -> Int:
    if stem == "Conv2d":
        return 0
    if stem == "Conv1d":
        return 1
    if stem == "MaxPool2d":
        return 2
    if stem == "AvgPool2d":
        return 3
    if stem == "MaxPool1d":
        return 4
    if stem == "AvgPool1d":
        return 5
    if stem == "BatchNorm2d":
        return 6
    if stem == "BatchNorm1d":
        return 7
    if stem == "AdaptiveAvgPool2d":
        return 9
    return 10


def _file(unit: Int) raises:
    var paths = oracle_index("cnn")
    var fx = oracle_read(paths[unit], "cnn")
    var kind = _kind_of(String(fx.endpoint.removeprefix("mojolearn.")))
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one layer's cases (each a forward and backward)
        try:
            var c = fx.cases[k].copy()
            var results = List[List[Float64]]()
            if kind <= 1:
                results = _conv(c, kind == 1)
            elif kind <= 5:
                results = _pool(c, kind)
            elif kind <= 7:
                results = _bn(c, kind == 7)
            else:
                results = _adaptive(c, kind == 10)
            for o in range(len(c.outs)):  # small-loop(the case's output slots)
                oracle_check_out(c, o, results[o])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def _dropout() raises:
    var finals = List[SchemaValue]()
    finals.append(_float(0.5))
    finals.append(_int(3))
    finals.append(_none())
    var slot = _slot(8, finals)
    var p = _SlotP(unsafe_from_address=Int(UnsafePointer(to=slot)))
    var xs: List[Int] = [2, 16, 3, 3]
    var count = _prod(xs)
    var x = List[Float32](length=count, fill=Float32(0))
    var g = List[Float32](length=count, fill=Float32(0))
    for i in range(count):  # small-loop(fixture values)
        x[i] = Float32(1 + i % 7)
        g[i] = Float32(0.5) + Float32(i % 5)
    var y = List[Float32](length=count, fill=Float32(0))
    var y2 = List[Float32](length=count, fill=Float32(0))
    var dx = List[Float32](length=count, fill=Float32(0))
    nn_cnn_forward_into(p, cnn_entry(), addr(x), xs, addr(y))
    var zeroed = 0
    for c in range(32):  # small-loop(fixture channels)
        var zeros = 0
        var scaled = 0
        for k in range(9):  # small-loop(channel words)
            var at = c * 9 + k
            if y[at] == 0.0:
                zeros += 1
            elif abs(y[at] - 2.0 * x[at]) <= 1e-6 * abs(x[at]):
                scaled += 1
        require(zeros == 9 or scaled == 9, "Dropout2d channel " + String(c) + " is neither zeroed nor scaled")
        if zeros == 9:
            zeroed += 1
    require(zeroed > 0 and zeroed < 32, "Dropout2d(p=0.5) zeroed " + String(zeroed) + " of 32 channels")
    nn_cnn_backward_into(p, cnn_entry(), addr(g), xs, addr(dx))
    for i in range(count):  # small-loop(fixture values)
        require(dx[i] == g[i] * slot.drop.mask[i], "Dropout2d backward word " + String(i))
    nn_cnn_forward_into(p, cnn_entry(), addr(x), xs, addr(y2))
    var same = True
    for i in range(count):  # small-loop(fixture values)
        same = same and y[i] == y2[i]
    require(not same, "Dropout2d: two training forwards drew the same mask (the call counter)")
    _ = x^
    _ = g^
    _ = slot.kind  # audit fix-neural: `p` points at `slot`, last named in the mask loop before the second forward


def _block() raises:
    var finals = List[SchemaValue]()
    finals.append(_int(3))
    finals.append(_int(3))
    finals.append(_int(1))
    finals.append(_none())
    finals.append(_int(0))
    finals.append(_none())
    var slot = _slot(11, finals)
    slot.block.conv1.weight = List[Float32](length=len(slot.block.conv1.weight), fill=Float32(0))
    slot.block.conv2.weight = List[Float32](length=len(slot.block.conv2.weight), fill=Float32(0))
    var p = _SlotP(unsafe_from_address=Int(UnsafePointer(to=slot)))
    var xs: List[Int] = [2, 3, 4, 4]
    var count = _prod(xs)
    var x = List[Float32](length=count, fill=Float32(0))
    var g = List[Float32](length=count, fill=Float32(0))
    for i in range(count):  # small-loop(fixture values)
        x[i] = Float32((i * 37 % 17) - 8) / 4.0
        g[i] = Float32(1 + i % 3)
    var y = List[Float32](length=count, fill=Float32(0))
    var dx = List[Float32](length=count, fill=Float32(0))
    nn_cnn_forward_into(p, cnn_entry(), addr(x), xs, addr(y))
    nn_cnn_backward_into(p, cnn_entry(), addr(g), xs, addr(dx))
    for i in range(count):  # small-loop(fixture values)
        var relu = x[i] if x[i] > 0.0 else Float32(0)
        require(y[i] == relu, "BasicBlock of zero convolutions: word " + String(i) + " is not relu(x)")
        var want = g[i] if x[i] > 0.0 else Float32(0)
        require(dx[i] == want, "BasicBlock of zero convolutions: dx word " + String(i) + " is not g where x > 0")
    _ = x^
    _ = g^
    _ = slot.kind  # lane fix-neural: `p` points at `slot`; kept past the calls that read it (AGENTS.md part 6)


def _unit(unit: Int) raises:
    if unit < 10:
        _file(unit)
    elif unit == 10:
        _dropout()
    else:
        _block()


def test_nn_cnn_member() raises:
    publish_x_cnn_host_entries()
    require(len(oracle_index("cnn")) == 10, "src/checks/oracle_fixtures/cnn/INDEX lists 10 files")
    check_cases("nn-cnn member", _UNITS, _unit)


def _conv_words(state: SchemaValue) raises -> List[Float64]:
    """The NEW words of Conv2d(1, 2, 3, random_state=state)."""
    var finals = List[SchemaValue]()
    finals.append(_int(1))
    finals.append(_int(2))
    finals.append(_int(3))
    finals.append(_int(1))
    finals.append(_int(0))
    finals.append(_int(1))
    finals.append(_int(1))
    finals.append(_bool(True))
    finals.append(_text("zeros"))
    finals.append(state.copy())
    finals.append(_none())
    return nn_cnn_construct_words(0, finals, 0)


def _seed_value(seed: Int64) -> SchemaValue:
    """An int value with its exact 64-bit integer (`_int`'s float64 keeps 53 bits)."""
    return SchemaValue(SCHEMA_VALUE_INT, 0.0, seed, String(""))


def test_unseeded_layers_draw_in_turn() raises:
    """Lane w714 (core/default_stream.mojo; arm core/sabotage/w710a_default_stream_stands_still.patch): Conv2d made
    twice with random_state None takes the first two seeds of the default sequence, SplitMix64's published first outputs
    from seed 0 (e220a8397b1dcdaf, 6e789e6aa1b965f4) shifted right by one bit, so the two weights differ and a new
    sequence makes the same two; a layer with a seed and a layer a model file fills take none; Dropout2d takes the
    third; a layer without a seed made on another thread than the sequence's is refused and takes none."""
    var callers = default_stream_get()
    var want_a = nn_cnn_slot_new(_conv_words(_seed_value(8147104208329303767)))
    var want_b = nn_cnn_slot_new(_conv_words(_seed_value(3980143261097177850)))
    for _ in range(2):  # small-loop(two programs: the same layers)
        default_stream_put(DefaultStream())
        var a = nn_cnn_slot_new(_conv_words(_none()))
        _ = nn_cnn_slot_new(_conv_words(_int(5)))
        _ = nn_cnn_slot_new(_conv_words(_none()), loaded=True)
        var b = nn_cnn_slot_new(_conv_words(_none()))
        var differ = False
        for k in range(18):  # small-loop(the weight's 2 x 1 x 3 x 3 words)
            require(a.conv.weight[k] == want_a.conv.weight[k], "the first unseeded Conv2d is not the first seed's")
            require(b.conv.weight[k] == want_b.conv.weight[k], "the second unseeded Conv2d is not the second seed's")
            differ = differ or a.conv.weight[k] != b.conv.weight[k]
        require(differ, "two unseeded Conv2d of one shape start with equal weights")
        require(default_stream_get().next == 2, "a layer with a seed, or a loaded one, took a draw")
    var finals = List[SchemaValue]()
    finals.append(_float(0.5))
    finals.append(_none())
    finals.append(_none())
    var drop = nn_cnn_slot_new(nn_cnn_construct_words(8, finals, 0))
    require(drop.drop.seed == UInt64(243808509735772839), "the unseeded Dropout2d is not the sequence's third seed's")
    var others = default_stream_get()
    others.owner = 1  # (no thread's word)
    default_stream_put(others)
    var refused = False
    try:
        _ = nn_cnn_slot_new(_conv_words(_none()))
    except e:
        refused = "mojolearn.nn.Conv2d: random_state=None" in String(e) and "another thread already uses" in String(e)
    var after = default_stream_get().next
    default_stream_put(callers)
    require(refused, "a second thread's layer without a seed is not refused")
    require(after == others.next, "a refused layer took a draw")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
