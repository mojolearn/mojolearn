# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The graph layers and neural operators of `mojolearn.neuralops` against their pinned float64 fixtures (lane
oracle-G6, 2026-12-04).

gcn_conv, sage_conv, gat_conv, gin_conv, spectral_conv1d, spectral_conv2d, deeponet and their *_backward each have
one file under checks/oracle_fixtures/neuralops/ (tools/oracle/gen_neuralops.py: the documented formula of the PyG /
neuraloperator / DeepXDE module in torch float64, the backward by torch autograd). A case holds the door's arguments
as words (gen_neuralops.py's docstring); this check builds the program the door builds (bindings/neuralops_door.mojo:
the graph views by `no_graph_steps` under the door's rules `no_gcn_loops`, `no_gcn_fill`, `no_gat_loops`,
`no_gin_one_eps`, then `no_build_*`), runs it on the host column (neuralops/host/no_host.mojo `no_run_host`) and
compares every output, in the door's output order:

    GCN y | GCN_BACKWARD dx, dW, (db)          inputs: edges, x, W, b, edge_weight (, grad_out)
    SAGE y | SAGE_BACKWARD dx, dW_l, (db_l), dW_r   inputs: edges, x, W_l, b_l, W_r (, grad_out)
    GAT y | GAT_BACKWARD dx, dW, datt_src, datt_dst, (db)   inputs: edges, x, W, att_src, att_dst, b (, grad_out)
    GIN y | GIN_BACKWARD dx, dW1, db1, dW2, db2    inputs: edges, x, W1, b1, W2, b2 (, grad_out)
    SPECTRAL / SPECTRAL2D y | *_BACKWARD dx, dW    inputs: x, W (, grad_out)
    DEEPONET y | DEEPONET_BACKWARD the branch weight, branch bias, trunk weight, trunk bias gradients, the bias
        gradient          inputs: u, y, branch weights, branch biases, trunk weights, trunk biases (, grad_out)

The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_neuralops.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from neuralops.no_body import NO_ACT_RELU, NO_ACT_TANH
from neuralops.no_plan import (
    NoProgram, NoGraphIds, NO_NONE, no_graph_steps, no_build_gcn, no_build_gcn_backward, no_build_sage,
    no_build_sage_backward, no_build_gat, no_build_gat_backward, no_build_gin, no_build_gin_backward,
    no_build_spectral, no_build_spectral_backward, no_build_spectral2d, no_build_spectral2d_backward,
    no_build_deeponet, no_build_deeponet_backward, no_gcn_loops, no_gcn_fill, no_gat_loops, no_gin_one_eps,
)
from neuralops.host.no_host import no_run_host

#: One file per public function of the module (8 forwards, 8 backwards) less mpnn / mpnn_backward, whose oracle
#: is the native suite's float64 evaluation (neuralops/checks/no_suite.mojo).
comptime NEURALOPS_ORACLE_FILES = 14


struct _Call(Movable):
    """A program, the buffers it reads (kept alive through the run) and the outputs it writes."""
    var p: NoProgram
    var keep: List[List[Float32]]
    var edges: List[Int32]
    var outs: List[List[Float32]]

    def __init__(out self):
        self.p = NoProgram()
        self.keep = List[List[Float32]]()
        self.edges = List[Int32]()
        self.outs = List[List[Float32]]()

    def input(mut self, c: OracleCase, slot: Int) -> Int:
        self.keep.append(c.ins[slot].words.copy())
        var k = len(self.keep) - 1
        return self.p.input(len(self.keep[k]), Int(self.keep[k].unsafe_ptr()))

    def output(mut self, count: Int) -> Int:
        self.outs.append(List[Float32](length=count, fill=Float32(0)))
        var k = len(self.outs) - 1
        return self.p.output(count, Int(self.outs[k].unsafe_ptr()))

    def graph(mut self, c: OracleCase, n: Int, loops: Int, w_in: Int, fill: Float32) -> NoGraphIds:
        """The edge list (input slot 0, sources then targets as exact float32 words) as the door's int32 words."""
        var words = c.ins[0].words.copy()
        self.edges = List[Int32](length=len(words), fill=Int32(0))
        for i in range(len(words)):  # small-loop(the edge list's words)
            self.edges[i] = Int32(Int(words[i]))
        var e = len(words) // 2
        return no_graph_steps(self.p, n, e, self.p.ints(len(self.edges), Int(self.edges.unsafe_ptr())), loops, w_in,
                              fill)

    def run(mut self) raises -> List[List[Float64]]:
        no_run_host(self.p)
        var got = List[List[Float64]]()
        for k in range(len(self.outs)):  # small-loop(the call's outputs)
            got.append(widen(self.outs[k]))
        _ = len(self.keep)
        _ = len(self.edges)
        return got^


def _flag(c: OracleCase, name: String) -> Bool:
    return c.word(name, 0) != 0


def _gcn(c: OracleCase, back: Bool) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var fin = c.word("FIN", 1)
    var fout = c.word("FOUT", 1)
    var normalize = _flag(c, "NORMALIZE")
    var call = _Call()
    var w_in = NO_NONE
    if _flag(c, "HAS_EW"):
        w_in = call.input(c, 4)
    var g = call.graph(c, n, no_gcn_loops(_flag(c, "ADD_SELF_LOOPS"), normalize), w_in,
                       no_gcn_fill(_flag(c, "IMPROVED")))
    var xi = call.input(c, 1)
    var wi = call.input(c, 2)
    if not back:
        var bi = NO_NONE
        if _flag(c, "HAS_BIAS"):
            bi = call.input(c, 3)
        var y = call.output(n * fout)
        no_build_gcn(call.p, g, n, xi, wi, bi, y, fin, fout, normalize)
    else:
        var gi = call.input(c, 5)
        var dx = call.output(n * fin)
        var dw = call.output(fout * fin)
        var db = NO_NONE
        if _flag(c, "HAS_BIAS"):
            db = call.output(fout)
        no_build_gcn_backward(call.p, g, n, gi, xi, wi, dx, dw, db, fin, fout, normalize)
    return call.run()


def _sage(c: OracleCase, back: Bool) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var fin = c.word("FIN", 1)
    var fout = c.word("FOUT", 1)
    var call = _Call()
    var g = call.graph(c, n, no_gcn_loops(False, False), NO_NONE, Float32(1))
    var xi = call.input(c, 1)
    var wli = call.input(c, 2)
    var wri = call.input(c, 4)
    if not back:
        var bi = NO_NONE
        if _flag(c, "HAS_BIAS"):
            bi = call.input(c, 3)
        var y = call.output(n * fout)
        no_build_sage(call.p, g, n, xi, wli, bi, wri, y, fin, fout)
    else:
        var gi = call.input(c, 5)
        var dx = call.output(n * fin)
        var dwl = call.output(fout * fin)
        var dbl = NO_NONE
        if _flag(c, "HAS_BIAS"):
            dbl = call.output(fout)
        var dwr = call.output(fout * fin)
        no_build_sage_backward(call.p, g, n, gi, xi, wli, wri, dx, dwl, dbl, dwr, fin, fout)
    return call.run()


def _gat(c: OracleCase, back: Bool) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var fin = c.word("FIN", 1)
    var heads = c.word("HEADS", 1)
    var width = c.word("WIDTH", 1)
    var concat = _flag(c, "CONCAT")
    var slope = Float32(c.real("SLOPE", 0.2))
    var hw = heads * width
    var out_w = hw if concat else width
    var call = _Call()
    var g = call.graph(c, n, no_gat_loops(_flag(c, "ADD_SELF_LOOPS")), NO_NONE, Float32(1))
    var xi = call.input(c, 1)
    var wi = call.input(c, 2)
    var asi = call.input(c, 3)
    var adi = call.input(c, 4)
    if not back:
        var bi = NO_NONE
        if _flag(c, "HAS_BIAS"):
            bi = call.input(c, 5)
        var y = call.output(n * out_w)
        no_build_gat(call.p, g, n, xi, wi, asi, adi, bi, y, fin, heads, width, concat, slope)
    else:
        var gi = call.input(c, 6)
        var dx = call.output(n * fin)
        var dw = call.output(hw * fin)
        var das = call.output(hw)
        var dad = call.output(hw)
        var db = NO_NONE
        if _flag(c, "HAS_BIAS"):
            db = call.output(out_w)
        no_build_gat_backward(call.p, g, n, gi, xi, wi, asi, adi, dx, dw, das, dad, db, fin, heads, width, concat,
                              slope)
    return call.run()


def _gin(c: OracleCase, back: Bool) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var fin = c.word("FIN", 1)
    var hidden = c.word("HIDDEN", 1)
    var fout = c.word("FOUT", 1)
    var one_eps = no_gin_one_eps(c.real("EPS", 0.0))
    var call = _Call()
    var g = call.graph(c, n, no_gcn_loops(False, False), NO_NONE, Float32(1))
    var xi = call.input(c, 1)
    var w1i = call.input(c, 2)
    var b1i = call.input(c, 3)
    var w2i = call.input(c, 4)
    if not back:
        var b2i = call.input(c, 5)
        var y = call.output(n * fout)
        no_build_gin(call.p, g, n, xi, w1i, b1i, w2i, b2i, y, fin, hidden, fout, one_eps)
    else:
        var gi = call.input(c, 6)
        var dx = call.output(n * fin)
        var dw1 = call.output(hidden * fin)
        var db1 = call.output(hidden)
        var dw2 = call.output(fout * hidden)
        var db2 = call.output(fout)
        no_build_gin_backward(call.p, g, n, gi, xi, w1i, b1i, w2i, dx, dw1, db1, dw2, db2, fin, hidden, fout,
                              one_eps)
    return call.run()


def _spectral(c: OracleCase, back: Bool) raises -> List[List[Float64]]:
    var b = c.word("B", 1)
    var cin = c.word("CIN", 1)
    var cout = c.word("COUT", 1)
    var n = c.word("NPTS", 1)
    var modes = c.word("MODES", 1)
    var call = _Call()
    var xi = call.input(c, 0)
    var wi = call.input(c, 1)
    if not back:
        var y = call.output(b * cout * n)
        no_build_spectral(call.p, xi, wi, y, b, cin, cout, n, modes)
    else:
        var gi = call.input(c, 2)
        var dx = call.output(b * cin * n)
        var dw = call.output(cin * cout * modes * 2)
        no_build_spectral_backward(call.p, gi, xi, wi, dx, dw, b, cin, cout, n, modes)
    return call.run()


def _spectral2d(c: OracleCase, back: Bool) raises -> List[List[Float64]]:
    var b = c.word("B", 1)
    var cin = c.word("CIN", 1)
    var cout = c.word("COUT", 1)
    var hh = c.word("H", 1)
    var ww = c.word("W", 1)
    var m1 = c.word("M1", 1)
    var m2 = c.word("M2", 1)
    var call = _Call()
    var xi = call.input(c, 0)
    var wi = call.input(c, 1)
    if not back:
        var y = call.output(b * cout * hh * ww)
        no_build_spectral2d(call.p, xi, wi, y, b, cin, cout, hh, ww, m1, m2)
    else:
        var gi = call.input(c, 2)
        var dx = call.output(b * cin * hh * ww)
        var dw = call.output(cin * cout * 2 * m1 * m2 * 2)
        no_build_spectral2d_backward(call.p, gi, xi, wi, dx, dw, b, cin, cout, hh, ww, m1, m2)
    return call.run()


def _deeponet(c: OracleCase, back: Bool) raises -> List[List[Float64]]:
    var batch = c.word("B", 1)
    var points = c.word("P", 1)
    var act = NO_ACT_RELU if c.word("ACT", 0) == 0 else NO_ACT_TANH
    var nb = c.word("NB", 1)
    var nt = c.word("NT", 1)
    var bdims = List[Int]()
    for l in range(nb + 1):  # small-loop(the branch widths)
        bdims.append(c.word("BD" + String(l), 1))
    var tdims = List[Int]()
    for l in range(nt + 1):  # small-loop(the trunk widths)
        tdims.append(c.word("TD" + String(l), 1))
    var call = _Call()
    var ui = call.input(c, 0)
    var yi = call.input(c, 1)
    var bw = List[Int]()
    var bb = List[Int]()
    var tw = List[Int]()
    var tb = List[Int]()
    var slot = 2
    for _ in range(nb):  # small-loop(the branch weights)
        bw.append(call.input(c, slot))
        slot += 1
    for _ in range(nb):  # small-loop(the branch biases)
        bb.append(call.input(c, slot))
        slot += 1
    for _ in range(nt):  # small-loop(the trunk weights)
        tw.append(call.input(c, slot))
        slot += 1
    for _ in range(nt):  # small-loop(the trunk biases)
        tb.append(call.input(c, slot))
        slot += 1
    # the scalar bias: one float32 word, the door's one rounding of the float
    var bias_word: List[Float32] = [Float32(c.real("BIAS", 0.0))]
    call.keep.append(bias_word^)
    var bi = call.p.input(1, Int(call.keep[len(call.keep) - 1].unsafe_ptr()))
    if not back:
        var y = call.output(batch * points)
        _ = no_build_deeponet(call.p, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, y, batch, points, act)
    else:
        var gi = call.input(c, slot)
        var dbw = List[Int]()
        var dbb = List[Int]()
        var dtw = List[Int]()
        var dtb = List[Int]()
        for l in range(nb):  # small-loop(the branch weight gradients)
            dbw.append(call.output(bdims[l + 1] * bdims[l]))
        for l in range(nb):  # small-loop(the branch bias gradients)
            dbb.append(call.output(bdims[l + 1]))
        for l in range(nt):  # small-loop(the trunk weight gradients)
            dtw.append(call.output(tdims[l + 1] * tdims[l]))
        for l in range(nt):  # small-loop(the trunk bias gradients)
            dtb.append(call.output(tdims[l + 1]))
        var dbias = call.output(1)
        no_build_deeponet_backward(call.p, gi, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, dbw, dbb, dtw, dtb, dbias,
                                   batch, points, act)
    return call.run()


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var back = c.op.endswith("_BACKWARD")
    if c.op.startswith("GCN"):
        return _gcn(c, back)
    if c.op.startswith("SAGE"):
        return _sage(c, back)
    if c.op.startswith("GAT"):
        return _gat(c, back)
    if c.op.startswith("GIN"):
        return _gin(c, back)
    if c.op.startswith("SPECTRAL2D"):
        return _spectral2d(c, back)
    if c.op.startswith("SPECTRAL"):
        return _spectral(c, back)
    if c.op.startswith("DEEPONET"):
        return _deeponet(c, back)
    raise Error("unknown neuralops operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _neuralops_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("neuralops")
    var fx = oracle_read(paths[unit], "neuralops")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one function's cases (each one program)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_neuralops_oracle() raises:
    var n = len(oracle_index("neuralops"))
    require(n == NEURALOPS_ORACLE_FILES, "src/checks/oracle_fixtures/neuralops/INDEX lists " + String(n)
            + " files, expected " + String(NEURALOPS_ORACLE_FILES))
    check_cases("neuralops oracle", n, _neuralops_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
