# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The convolution and pooling layers against their pinned torch fixtures (lane oracle-G6, 2026-12-04).

`Conv2d`, `Conv1d`, `MaxPool2d`, `AvgPool2d`, `MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`,
`BatchNorm2d` and `BatchNorm1d` each have one file under
checks/oracle_fixtures/cnn/ (written once, offline, by tools/oracle/gen_cnn.py from torch; the file names the
reference and its version). A case holds the layer's admitted settings as words (gen_cnn.py's docstring) and the
input, weight, bias and output-gradient words. A convolution runs as the door composes it on the host column
(checks/native_tests/cnn_cases.mojo `run_conv`: the explicit pad entry, one conv entry per group, the pad's
backward; padding='same' through the door's x_cnn/conv_run.mojo `conv_run_same_pads`); a pool runs the door's
launch words (x_cnn/pool_run.mojo) on the host entries; an adaptive pool takes the door's route
(bindings/xcnn_pool_native_door.mojo: a dividing output size runs the plain pool of kernel = stride =
`pool_run_adaptive_kernel`, any other the adaptive entry); a batch norm runs the door's layer state
(checks/native_tests/cnn_cases.mojo `BnLayer`: `bn_run_prep`, the forward entry, the backward entry).
Every forward and gradient is compared with the case's
tolerance and reason. The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_cnn.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from checks.native_tests.cnn_cases import ConvCase, run_conv, cnn_entry, addr, addr_i32, zeros32, prod, BnLayer
from x_cnn.host.entry_runs_host import publish_x_cnn_host_entries
from x_cnn.conv_run import conv_run_same_pads
from x_cnn.pool_run import (
    PoolSettings, pool_run_words, pool_run_out_words, pool_run_max_forward, pool_run_max_backward,
    pool_run_avg_forward, pool_run_avg_backward, pool_run_adaptive, pool_run_adaptive_words,
    pool_run_adaptive_divides, pool_run_adaptive_kernel,
)

#: One file per public layer of the family.
comptime CNN_ORACLE_FILES = 10


def _conv(c: OracleCase) raises -> List[List[Float64]]:
    var k: List[Int] = [c.word("KH", 1), c.word("KW", 1)]
    var s: List[Int] = [c.word("SH", 1), c.word("SW", 1)]
    var d: List[Int] = [c.word("DH", 1), c.word("DW", 1)]
    var pads: List[Int] = [c.word("PT", 0), c.word("PB", 0), c.word("PL", 0), c.word("PR", 0)]
    if c.word("SAME", 0) != 0:
        pads = conv_run_same_pads(k, s, d)
    var bias = c.word("BIAS", 1) != 0
    var cs = ConvCase(c.word("N", 1), c.word("C", 1), c.word("H", 1), c.word("W", 1), c.word("OC", 1), k[0], k[1],
                      s[0], s[1], pads^, d[0], d[1], c.word("GROUPS", 1), c.word("MODE", 0), bias)
    var x = c.ins[0].words.copy()
    var w = c.ins[1].words.copy()
    var b = c.ins[2].words.copy()
    var g = c.ins[3].words.copy()
    var r = run_conv(cs, x, w, b, g)
    var out = List[List[Float64]]()
    out.append(widen(r.y))
    out.append(widen(r.dx))
    out.append(widen(r.dw))
    if bias:
        out.append(widen(r.db))
    _ = x^
    _ = w^
    _ = b^
    _ = g^
    return out^


def _pool(c: OracleCase) raises -> List[List[Float64]]:
    var entry = cnn_entry()
    var settings = PoolSettings(c.word("KH", 1), c.word("KW", 1), c.word("SH", 1), c.word("SW", 1), c.word("PH", 0),
                                c.word("PW", 0), c.word("DH", 1), c.word("DW", 1), c.word("INCLUDE_PAD", 1) != 0,
                                c.word("CEIL", 0) != 0, c.word("DIVISOR", 0))
    var shape: List[Int] = [c.word("N", 1), c.word("C", 1), c.word("H", 1), c.word("W", 1)]
    var words = pool_run_words(settings, shape)
    var oshape = pool_run_out_words(words, shape)
    var x = c.ins[0].words.copy()
    var g = c.ins[1].words.copy()
    if len(g) != prod(oshape):
        raise Error(c.label() + ": the pool writes " + String(prod(oshape)) + " outputs, the fixture's gradient has "
                    + String(len(g)))
    var y = zeros32(prod(oshape))
    var dx = zeros32(len(x))
    if c.op == "MAX":
        var idx = List[Int32](length=prod(oshape), fill=0)
        pool_run_max_forward(entry, addr(x), addr(y), addr_i32(idx), words)
        pool_run_max_backward(entry, addr(g), addr_i32(idx), addr(dx), words)
        _ = idx^
    elif c.op == "AVG":
        pool_run_avg_forward(entry, addr(x), addr(y), words)
        pool_run_avg_backward(entry, addr(g), addr(dx), words)
    else:
        raise Error("unknown pool operation " + c.op)
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(dx))
    _ = x^
    _ = g^
    return out^


def _adaptive(c: OracleCase) raises -> List[List[Float64]]:
    var entry = cnn_entry()
    var maxed = c.op == "ADAPTIVE_MAX"
    var shape: List[Int] = [c.word("N", 1), c.word("C", 1), c.word("H", 1), c.word("W", 1)]
    var o: List[Int] = [c.word("OH", 1), c.word("OW", 1)]
    var x = c.ins[0].words.copy()
    var g = c.ins[1].words.copy()
    var nout = shape[0] * shape[1] * o[0] * o[1]
    var y = zeros32(nout)
    var dx = zeros32(len(x))
    var idx = List[Int32](length=nout, fill=0)
    if pool_run_adaptive_divides(shape, o):
        var k = pool_run_adaptive_kernel(shape, o)
        var words = pool_run_words(PoolSettings(k[0], k[1], k[0], k[1], 0, 0, 1, 1, True, False, 0), shape)
        if maxed:
            pool_run_max_forward(entry, addr(x), addr(y), addr_i32(idx), words)
            pool_run_max_backward(entry, addr(g), addr_i32(idx), addr(dx), words)
        else:
            pool_run_avg_forward(entry, addr(x), addr(y), words)
            pool_run_avg_backward(entry, addr(g), addr(dx), words)
    else:
        pool_run_adaptive(entry, addr(x), addr(y), addr_i32(idx), pool_run_adaptive_words(shape, o, maxed, False))
        pool_run_adaptive(entry, addr(g), addr(dx), addr_i32(idx), pool_run_adaptive_words(shape, o, maxed, True))
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(dx))
    _ = x^
    _ = g^
    _ = idx^
    return out^


def _bn(c: OracleCase) raises -> List[List[Float64]]:
    var ch = c.word("C", 1)
    var n = c.word("N", 1)
    var hw = c.word("HW", 1)
    var layer = BnLayer(ch)
    layer.gamma = c.ins[1].words.copy()
    layer.beta = c.ins[2].words.copy()
    for k in range(ch):  # small-loop(the running block's channels)
        layer.running[k] = c.ins[3].words[k]
        layer.running[ch + k] = c.ins[4].words[k]
    var x = c.ins[0].words.copy()
    var g = c.ins[5].words.copy()
    var y = layer.forward(x, n, hw, c.word("TRAINING", 1) != 0, True, c.word("HAS_MOMENTUM", 1) != 0,
                          c.real("MOMENTUM", 0.1))
    var dx = layer.backward(x, g, n, hw)
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(dx))
    out.append(widen(layer.grad_weight()))
    out.append(widen(layer.grad_bias()))
    out.append(widen(layer.running_mean()))
    out.append(widen(layer.running_var()))
    _ = x^
    _ = g^
    return out^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        if c.op == "CONV":
            results = _conv(c)
        elif c.op.startswith("ADAPTIVE"):
            results = _adaptive(c)
        elif c.op == "BN":
            results = _bn(c)
        else:
            results = _pool(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _cnn_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("cnn")
    var fx = oracle_read(paths[unit], "cnn")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one layer's cases (each a forward and backward)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_cnn_oracle() raises:
    # The publication _mojolearn_x_cnn_host makes at module init (idempotent).
    publish_x_cnn_host_entries()
    var n = len(oracle_index("cnn"))
    require(n == CNN_ORACLE_FILES, "src/checks/oracle_fixtures/cnn/INDEX lists " + String(n) + " files, expected "
            + String(CNN_ORACLE_FILES) + " (one per public layer)")
    check_cases("cnn oracle", n, _cnn_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
