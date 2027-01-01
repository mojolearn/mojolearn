# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The neural-operator family (lane nf-neural-ops, 2026-12-01; neuralops/) through RUN on this binary's column: the
host column on the CPU build; on the GPU build the device column, whose words must equal the host column's bit for
bit. The oracles are closed forms and identities derived here, never another library:

    the fold rule: `NoFold` over 37 terms is ((leaf 0 + leaf 1) + leaf 2), each leaf summed left to right
    gcn_conv: on the path 0 -> 1 with self loops, y_0 = z_0 and y_1 = z_0 / sqrt 2 + z_1 / 2 (z = x W^T), plus b
    every backward against its forward: a layer linear (GCN, SAGE without bias, the spectral convolution) or
        positively homogeneous of degree one (GIN without biases, the readout layers) in an input satisfies
        <g, y> = <grad, input> (Euler's identity), checked for every input and parameter it holds for
    sage_conv: a node with no incoming edge gets x_i W_r^T + b_l
    gat_conv: with zero attention vectors every score is 0, the softmax is uniform, y = the mean of z over the
        incoming edges (self loop included); the backward against a central difference along a weight direction
    spectral_conv1d: one cosine mode times 1 is itself, times i is minus the sine
    deeponet: a one-layer net each against a float64 evaluation; the bias gradient is the sum of g
    mpnn: zero rounds, one Set2Set step, against a float64 evaluation; the last layer's identity
    spectral_conv2d: one 2-D cosine mode times 1 is itself; the bilinear identity
    the fold: up to 128 terms the ordered chain, 300 terms the contract's ((leaf 0 + leaf 1) + leaf 2)
"""
from std.math import sin, cos, sqrt, exp
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from neuralops.no_fold import NoFold
from neuralops.no_body import NO_ACT_RELU, NO_ACT_TANH
from neuralops.no_plan import (
    NoProgram, NoGraphIds, NoMolIds, NoMpnnShape, NO_MPNN_PARAMS, NO_NONE, NO_LOOPS_KEEP, NO_LOOPS_REMAINING,
    NO_LOOPS_REPLACE, no_graph_steps, no_build_gcn, no_build_gcn_backward, no_build_sage, no_build_sage_backward,
    no_build_gat, no_build_gat_backward, no_build_gin, no_build_gin_backward, no_build_mpnn, no_build_mpnn_backward,
    no_build_spectral, no_build_spectral_backward, no_build_spectral2d, no_build_spectral2d_backward,
    no_build_spectral3d, no_build_spectral3d_backward,
    no_build_deeponet, no_build_deeponet_backward,
)
from neuralops.host.no_host import no_run_host
from neuralops.device.no_device import no_run_device

comptime _PI = 3.14159265358979323846


def _addr(mut values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr())


def _run(p: NoProgram, mut outs: List[List[Float32]]) raises:
    """`p` on this binary's column; on the GPU build the outputs are kept, the host column runs the same program
    into the same outputs, and the two must agree word for word."""
    comptime if CPU_COLUMN_BUILD:
        no_run_host(p)
    else:
        no_run_device(p)
        var dev = List[List[Float32]]()
        for k in range(len(outs)):  # small-loop: the outputs
            dev.append(outs[k].copy())
        no_run_host(p)
        for k in range(len(outs)):  # small-loop: the outputs
            assert_same_words[DType.float32](dev[k], outs[k], "device vs host column, output " + String(k))


def _vals(n: Int, seed: Float64, scale: Float64) -> List[Float32]:
    var v = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the words
        v[i] = Float32(scale * sin(seed + 0.731 * Float64(i)) + 0.05 * cos(seed * 1.3 + 0.17 * Float64(i * i % 7)))
    return v^


def _dot(a: List[Float32], b: List[Float32]) -> Float64:
    var s = 0.0
    for i in range(len(a)):  # small-loop: the words
        s += Float64(a[i]) * Float64(b[i])
    return s


def _close(a: Float64, b: Float64, rel: Float64, what: String) raises:
    var scale = max(max(abs(a), abs(b)), 1e-3)
    require(abs(a - b) <= rel * scale, what + ": " + String(a) + " vs " + String(b))


def _ei(src: List[Int64], dst: List[Int64]) -> List[Int32]:
    """The int32 edge list [src | dst] (the door's edge_index words)."""
    var ei = List[Int32]()
    for k in range(len(src)):  # small-loop: the sources
        ei.append(Int32(src[k]))
    for k in range(len(dst)):  # small-loop: the targets
        ei.append(Int32(dst[k]))
    return ei^


def _graph(mut p: NoProgram, mut ei: List[Int32], n: Int, loops: Int) -> NoGraphIds:
    """The steps that build the views of the edge list `ei` on the running column (the caller keeps `ei` alive
    through the run)."""
    var e = len(ei) // 2
    return no_graph_steps(p, n, e, p.ints(len(ei), Int(ei.unsafe_ptr())), loops, NO_NONE, Float32(1))


def _test_graph() -> Tuple[List[Int64], List[Int64]]:
    """Nine nodes: a ring over 0..7, chords i -> i + 3, a repeated edge, node 8 with no edge."""
    var s = List[Int64]()
    var d = List[Int64]()
    for i in range(8):  # small-loop: the ring and the chords
        s.append(Int64(i))
        d.append(Int64((i + 1) % 8))
        s.append(Int64(i))
        d.append(Int64((i + 3) % 8))
    s.append(Int64(2))
    d.append(Int64(3))
    return (s^, d^)


# ---------------------------------------------------------------- the fold


def test_fold_rule() raises:
    # up to 128 terms: one leaf, the ordered chain
    var t = _vals(37, 0.4, 1.0)
    var f = NoFold(37)
    var chain = Float32(0)
    for i in range(37):  # small-loop: the terms
        f.push(t[i])
        chain = chain + t[i]
    var got = f.result()
    require(got == chain, "37 terms are not the ordered chain: " + String(got) + " vs " + String(chain))
    # 300 terms: leaves of 128, 128 and 44, then ((leaf 0 + leaf 1) + leaf 2), the contract's tree
    var u = _vals(300, 1.7, 1.0)
    var g = NoFold(300)
    var leaf = List[Float32](length=3, fill=Float32(0))
    for i in range(300):  # small-loop: the terms, left to right within each leaf
        g.push(u[i])
        leaf[i // 128] = leaf[i // 128] + u[i]
    var want = (leaf[0] + leaf[1]) + leaf[2]
    var got2 = g.result()
    require(got2 == want, "300 terms are not ((leaf 0 + leaf 1) + leaf 2): " + String(got2) + " vs " + String(want))


# ---------------------------------------------------------------- GCN


def test_gcn_path_closed_form() raises:
    var src: List[Int64] = [0]
    var dst: List[Int64] = [1]
    var p = NoProgram()
    var ei = _ei(src, dst)
    var g = _graph(p, ei, 2, NO_LOOPS_REMAINING)
    var fin = 3
    var fout = 2
    var x = _vals(2 * fin, 0.2, 1.0)
    var w = _vals(fout * fin, 1.1, 0.7)
    var b = _vals(fout, 2.3, 0.3)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=2 * fout, fill=Float32(0)))
    var xi = p.input(len(x), _addr(x))
    var wi = p.input(len(w), _addr(w))
    var bi = p.input(len(b), _addr(b))
    var y = p.output(2 * fout, _addr(outs[0]))
    no_build_gcn(p, g, 2, xi, wi, bi, y, fin, fout, True)
    _run(p, outs)
    for o in range(fout):  # small-loop: the outputs
        var z0 = 0.0
        var z1 = 0.0
        for k in range(fin):  # small-loop: the channels
            z0 += Float64(x[k]) * Float64(w[o * fin + k])
            z1 += Float64(x[fin + k]) * Float64(w[o * fin + k])
        _close(Float64(outs[0][o]), z0 + Float64(b[o]), 1e-5, "gcn y_0")
        _close(Float64(outs[0][fout + o]), z0 / sqrt(2.0) + z1 / 2.0 + Float64(b[o]), 1e-5, "gcn y_1")
    _ = len(ei)
    _ = len(x)
    _ = len(w)
    _ = len(b)


def test_gcn_backward_identity() raises:
    var e = _test_graph()
    var p = NoProgram()
    var ei_g = _ei(e[0], e[1])
    var g = _graph(p, ei_g, 9, NO_LOOPS_REMAINING)
    var n = 9
    var fin = 20
    var fout = 3
    var x = _vals(n * fin, 0.3, 1.0)
    var w = _vals(fout * fin, 0.9, 0.5)
    var go = _vals(n * fout, 1.7, 1.0)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=n * fout, fill=Float32(0)))
    outs.append(List[Float32](length=n * fin, fill=Float32(0)))
    outs.append(List[Float32](length=fout * fin, fill=Float32(0)))
    var xi = p.input(len(x), _addr(x))
    var wi = p.input(len(w), _addr(w))
    var y = p.output(n * fout, _addr(outs[0]))
    no_build_gcn(p, g, 9, xi, wi, NO_NONE, y, fin, fout, True)
    _run(p, outs)
    var q = NoProgram()
    var ei_g2 = _ei(e[0], e[1])
    var g2 = _graph(q, ei_g2, 9, NO_LOOPS_REMAINING)
    var xq = q.input(len(x), _addr(x))
    var wq = q.input(len(w), _addr(w))
    var gq = q.input(len(go), _addr(go))
    var dx = q.output(n * fin, _addr(outs[1]))
    var dw = q.output(fout * fin, _addr(outs[2]))
    no_build_gcn_backward(q, g2, 9, gq, xq, wq, dx, dw, NO_NONE, fin, fout, True)
    _run(q, outs)
    var gy = _dot(go, outs[0])
    _close(gy, _dot(outs[1], x), 1e-4, "gcn <g, y> vs <dx, x>")
    _close(gy, _dot(outs[2], w), 1e-4, "gcn <g, y> vs <dW, W>")
    _ = len(x)
    _ = len(w)
    _ = len(go)
    _ = len(ei_g)
    _ = len(ei_g2)


# ---------------------------------------------------------------- SAGE and GIN


def test_sage_isolated_and_backward_identity() raises:
    var e = _test_graph()
    var n = 9
    var fin = 20
    var fout = 3
    var x = _vals(n * fin, 0.6, 1.0)
    var wl = _vals(fout * fin, 0.1, 0.5)
    var wr = _vals(fout * fin, 2.1, 0.5)
    var b = _vals(fout, 3.1, 0.3)
    var go = _vals(n * fout, 0.8, 1.0)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=n * fout, fill=Float32(0)))
    outs.append(List[Float32](length=n * fout, fill=Float32(0)))
    outs.append(List[Float32](length=n * fin, fill=Float32(0)))
    outs.append(List[Float32](length=fout * fin, fill=Float32(0)))
    outs.append(List[Float32](length=fout * fin, fill=Float32(0)))
    var p = NoProgram()
    var ei_g = _ei(e[0], e[1])
    var g = _graph(p, ei_g, n, NO_LOOPS_KEEP)
    var xi = p.input(len(x), _addr(x))
    var wli = p.input(len(wl), _addr(wl))
    var wri = p.input(len(wr), _addr(wr))
    var bi = p.input(len(b), _addr(b))
    var yb = p.output(n * fout, _addr(outs[0]))
    no_build_sage(p, g, n, xi, wli, bi, wri, yb, fin, fout)
    var ei_g2 = _ei(e[0], e[1])
    var g2 = _graph(p, ei_g2, n, NO_LOOPS_KEEP)
    var y0 = p.output(n * fout, _addr(outs[1]))
    no_build_sage(p, g2, n, xi, wli, NO_NONE, wri, y0, fin, fout)
    _run(p, outs)
    # node 8 has no incoming edge: x_8 W_r^T + b
    for o in range(fout):  # small-loop: the outputs
        var r = 0.0
        for k in range(fin):  # small-loop: the channels
            r += Float64(x[8 * fin + k]) * Float64(wr[o * fin + k])
        _close(Float64(outs[0][8 * fout + o]), r + Float64(b[o]), 1e-5, "sage isolated node")
    var q = NoProgram()
    var ei_g3 = _ei(e[0], e[1])
    var g3 = _graph(q, ei_g3, n, NO_LOOPS_KEEP)
    var xq = q.input(len(x), _addr(x))
    var wlq = q.input(len(wl), _addr(wl))
    var wrq = q.input(len(wr), _addr(wr))
    var gq = q.input(len(go), _addr(go))
    var dx = q.output(n * fin, _addr(outs[2]))
    var dwl = q.output(fout * fin, _addr(outs[3]))
    var dwr = q.output(fout * fin, _addr(outs[4]))
    no_build_sage_backward(q, g3, n, gq, xq, wlq, wrq, dx, dwl, NO_NONE, dwr, fin, fout)
    _run(q, outs)
    var gy = _dot(go, outs[1])
    _close(gy, _dot(outs[2], x), 1e-4, "sage <g, y> vs <dx, x>")
    _close(gy, _dot(outs[3], wl) + _dot(outs[4], wr), 1e-4, "sage <g, y> vs <dW_l, W_l> + <dW_r, W_r>")
    _ = len(x)
    _ = len(wl)
    _ = len(wr)
    _ = len(b)
    _ = len(go)
    _ = len(ei_g)
    _ = len(ei_g2)
    _ = len(ei_g3)


def test_gin_homogeneous() raises:
    var e = _test_graph()
    var n = 9
    var fin = 5
    var hid = 6
    var fout = 2
    var x = _vals(n * fin, 1.3, 1.0)
    var w1 = _vals(hid * fin, 0.5, 0.6)
    var b1 = List[Float32](length=hid, fill=Float32(0))
    var w2 = _vals(fout * hid, 2.5, 0.6)
    var b2 = List[Float32](length=fout, fill=Float32(0))
    var go = _vals(n * fout, 0.2, 1.0)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=n * fout, fill=Float32(0)))
    outs.append(List[Float32](length=n * fin, fill=Float32(0)))
    outs.append(List[Float32](length=hid * fin, fill=Float32(0)))
    outs.append(List[Float32](length=hid, fill=Float32(0)))
    outs.append(List[Float32](length=fout * hid, fill=Float32(0)))
    outs.append(List[Float32](length=fout, fill=Float32(0)))
    var one_eps = Float32(1.25)
    var p = NoProgram()
    var ei_g = _ei(e[0], e[1])
    var g = _graph(p, ei_g, n, NO_LOOPS_KEEP)
    var xi = p.input(len(x), _addr(x))
    var w1i = p.input(len(w1), _addr(w1))
    var b1i = p.input(len(b1), _addr(b1))
    var w2i = p.input(len(w2), _addr(w2))
    var b2i = p.input(len(b2), _addr(b2))
    var y = p.output(n * fout, _addr(outs[0]))
    no_build_gin(p, g, n, xi, w1i, b1i, w2i, b2i, y, fin, hid, fout, one_eps)
    var ei_g2 = _ei(e[0], e[1])
    var g2 = _graph(p, ei_g2, n, NO_LOOPS_KEEP)
    var gi = p.input(len(go), _addr(go))
    var dx = p.output(n * fin, _addr(outs[1]))
    var dw1 = p.output(hid * fin, _addr(outs[2]))
    var db1 = p.output(hid, _addr(outs[3]))
    var dw2 = p.output(fout * hid, _addr(outs[4]))
    var db2 = p.output(fout, _addr(outs[5]))
    no_build_gin_backward(p, g2, n, gi, xi, w1i, b1i, w2i, dx, dw1, db1, dw2, db2, fin, hid, fout, one_eps)
    _run(p, outs)
    var gy = _dot(go, outs[0])
    _close(gy, _dot(outs[1], x), 1e-4, "gin <g, y> vs <dx, x>")
    _close(gy, _dot(outs[2], w1), 1e-4, "gin <g, y> vs <dW1, W1>")
    _close(gy, _dot(outs[4], w2), 1e-4, "gin <g, y> vs <dW2, W2>")
    var s0 = 0.0
    for r in range(n):  # small-loop: the rows
        s0 += Float64(go[r * fout])
    _close(Float64(outs[5][0]), s0, 1e-5, "gin db2 is the column sum of g")
    _ = len(x)
    _ = len(w1)
    _ = len(b1)
    _ = len(w2)
    _ = len(b2)
    _ = len(go)
    _ = len(ei_g)
    _ = len(ei_g2)


# ---------------------------------------------------------------- GAT


def _gat_forward(e: Tuple[List[Int64], List[Int64]], mut x: List[Float32], mut w: List[Float32],
                 mut a_s: List[Float32], mut a_d: List[Float32], mut y: List[Float32], n: Int, fin: Int, heads: Int,
                 width: Int) raises:
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=len(y), fill=Float32(0)))
    var p = NoProgram()
    var ei_g = _ei(e[0], e[1])
    var g = _graph(p, ei_g, n, NO_LOOPS_REPLACE)
    var xi = p.input(len(x), _addr(x))
    var wi = p.input(len(w), _addr(w))
    var si = p.input(len(a_s), _addr(a_s))
    var di = p.input(len(a_d), _addr(a_d))
    var yi = p.output(len(y), _addr(outs[0]))
    no_build_gat(p, g, n, xi, wi, si, di, NO_NONE, yi, fin, heads, width, True, Float32(0.2))
    _run(p, outs)
    for i in range(len(y)):  # small-loop: the words
        y[i] = outs[0][i]
    _ = len(ei_g)


def test_gat_uniform_and_difference() raises:
    var e = _test_graph()
    var n = 9
    var fin = 4
    var heads = 2
    var width = 3
    var hw = heads * width
    var x = _vals(n * fin, 0.9, 1.0)
    var w = _vals(hw * fin, 1.9, 0.7)
    var zero = List[Float32](length=hw, fill=Float32(0))
    var zero2 = zero.copy()
    var y = List[Float32](length=n * hw, fill=Float32(0))
    _gat_forward(e, x, w, zero, zero2, y, n, fin, heads, width)
    # zero attention: y_i = the mean over i's sources (its self loop included) of z = x W^T
    for i in range(n):  # small-loop: the nodes
        for c in range(hw):  # small-loop: the head columns
            var acc = 0.0
            var cnt = 0
            for k in range(len(e[0]) + n):  # small-loop: the edges with the loops
                var s: Int
                var t: Int
                if k < len(e[0]):
                    s = Int(e[0][k])
                    t = Int(e[1][k])
                else:
                    s = k - len(e[0])
                    t = s
                if t == i:
                    var z = 0.0
                    for f in range(fin):  # small-loop: the channels
                        z += Float64(x[s * fin + f]) * Float64(w[c * fin + f])
                    acc += z
                    cnt += 1
            _close(Float64(y[i * hw + c]), acc / Float64(cnt), 1e-5, "gat uniform attention")
    # the backward against a central difference along d = sin pattern, with nonzero attention
    var a_s = _vals(hw, 0.3, 0.8)
    var a_d = _vals(hw, 1.4, 0.8)
    var go = _vals(n * hw, 2.2, 1.0)
    var d = _vals(hw * fin, 0.77, 1.0)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=n * fin, fill=Float32(0)))
    outs.append(List[Float32](length=hw * fin, fill=Float32(0)))
    outs.append(List[Float32](length=hw, fill=Float32(0)))
    outs.append(List[Float32](length=hw, fill=Float32(0)))
    var q = NoProgram()
    var ei_g = _ei(e[0], e[1])
    var g = _graph(q, ei_g, n, NO_LOOPS_REPLACE)
    var xq = q.input(len(x), _addr(x))
    var wq = q.input(len(w), _addr(w))
    var sq = q.input(len(a_s), _addr(a_s))
    var dq = q.input(len(a_d), _addr(a_d))
    var gq = q.input(len(go), _addr(go))
    var dx = q.output(n * fin, _addr(outs[0]))
    var dw = q.output(hw * fin, _addr(outs[1]))
    var das = q.output(hw, _addr(outs[2]))
    var dad = q.output(hw, _addr(outs[3]))
    no_build_gat_backward(q, g, n, gq, xq, wq, sq, dq, dx, dw, das, dad, NO_NONE, fin, heads, width, True,
                          Float32(0.2))
    _run(q, outs)
    var h = 1e-2
    var wp = w.copy()
    var wm = w.copy()
    for i in range(len(w)):  # small-loop: the weights
        wp[i] = Float32(Float64(w[i]) + h * Float64(d[i]))
        wm[i] = Float32(Float64(w[i]) - h * Float64(d[i]))
    var yp = List[Float32](length=n * hw, fill=Float32(0))
    var ym = List[Float32](length=n * hw, fill=Float32(0))
    _gat_forward(e, x, wp, a_s, a_d, yp, n, fin, heads, width)
    _gat_forward(e, x, wm, a_s, a_d, ym, n, fin, heads, width)
    var fd = (_dot(go, yp) - _dot(go, ym)) / (2.0 * h)
    _close(fd, _dot(outs[1], d), 2e-2, "gat dW against the central difference")
    _ = len(x)
    _ = len(w)
    _ = len(go)
    _ = len(ei_g)


# ---------------------------------------------------------------- the spectral convolution


def test_spectral_modes_and_identity() raises:
    var batch = 1
    var cin = 1
    var cout = 2
    var n = 16
    var modes = 4
    var k0 = 3
    var x = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the points
        x[i] = Float32(cos(2.0 * _PI * Float64(k0 * i) / Float64(n)))
    var w = List[Float32](length=cin * cout * modes * 2, fill=Float32(0))
    w[2 * (0 * modes + k0)] = Float32(1)  # out 0: times 1
    w[2 * (1 * modes + k0) + 1] = Float32(1)  # out 1: times i
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=batch * cout * n, fill=Float32(0)))
    var p = NoProgram()
    var xi = p.input(n, _addr(x))
    var wi = p.input(len(w), _addr(w))
    var y = p.output(batch * cout * n, _addr(outs[0]))
    no_build_spectral(p, xi, wi, y, batch, cin, cout, n, modes)
    _run(p, outs)
    for i in range(n):  # small-loop: the points
        var th = 2.0 * _PI * Float64(k0 * i) / Float64(n)
        _close(Float64(outs[0][i]), cos(th), 1e-5, "spectral mode times 1")
        _close(Float64(outs[0][n + i]), -sin(th), 1e-5, "spectral mode times i")
    # the backward: the layer is bilinear in (x, W)
    var b2 = 2
    var c2 = 3
    var o2 = 2
    var n2 = 7
    var m2 = 3
    var x2 = _vals(b2 * c2 * n2, 0.15, 1.0)
    var w2 = _vals(c2 * o2 * m2 * 2, 1.25, 0.6)
    var go = _vals(b2 * o2 * n2, 2.75, 1.0)
    var outs2 = List[List[Float32]]()
    outs2.append(List[Float32](length=b2 * o2 * n2, fill=Float32(0)))
    outs2.append(List[Float32](length=b2 * c2 * n2, fill=Float32(0)))
    outs2.append(List[Float32](length=c2 * o2 * m2 * 2, fill=Float32(0)))
    var q = NoProgram()
    var xq = q.input(len(x2), _addr(x2))
    var wq = q.input(len(w2), _addr(w2))
    var gq = q.input(len(go), _addr(go))
    var yq = q.output(b2 * o2 * n2, _addr(outs2[0]))
    no_build_spectral(q, xq, wq, yq, b2, c2, o2, n2, m2)
    var dx = q.output(b2 * c2 * n2, _addr(outs2[1]))
    var dw = q.output(c2 * o2 * m2 * 2, _addr(outs2[2]))
    no_build_spectral_backward(q, gq, xq, wq, dx, dw, b2, c2, o2, n2, m2)
    _run(q, outs2)
    var gy = _dot(go, outs2[0])
    _close(gy, _dot(outs2[1], x2), 1e-4, "spectral <g, y> vs <dx, x>")
    _close(gy, _dot(outs2[2], w2), 1e-4, "spectral <g, y> vs <dW, W>")
    _ = len(x)
    _ = len(w)
    _ = len(x2)
    _ = len(w2)
    _ = len(go)


# ---------------------------------------------------------------- DeepONet


def test_deeponet_reference_and_head() raises:
    var batch = 3
    var sensors = 4
    var points = 5
    var dims = 2
    var width = 3
    var u = _vals(batch * sensors, 0.5, 1.0)
    var yq = _vals(points * dims, 1.5, 1.0)
    var bw0 = _vals(width * sensors, 0.25, 0.7)
    var bb0 = _vals(width, 0.35, 0.2)
    var tw0 = _vals(width * dims, 0.45, 0.7)
    var tb0 = _vals(width, 0.55, 0.2)
    var bias = List[Float32](length=1, fill=Float32(0.3))
    var go = _vals(batch * points, 0.65, 1.0)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=batch * points, fill=Float32(0)))
    outs.append(List[Float32](length=width * sensors, fill=Float32(0)))
    outs.append(List[Float32](length=width, fill=Float32(0)))
    outs.append(List[Float32](length=width * dims, fill=Float32(0)))
    outs.append(List[Float32](length=width, fill=Float32(0)))
    outs.append(List[Float32](length=1, fill=Float32(0)))
    var p = NoProgram()
    var ui = p.input(len(u), _addr(u))
    var yi = p.input(len(yq), _addr(yq))
    var bw: List[Int] = [p.input(len(bw0), _addr(bw0))]
    var bb: List[Int] = [p.input(len(bb0), _addr(bb0))]
    var tw: List[Int] = [p.input(len(tw0), _addr(tw0))]
    var tb: List[Int] = [p.input(len(tb0), _addr(tb0))]
    var bdims: List[Int] = [sensors, width]
    var tdims: List[Int] = [dims, width]
    var bi = p.input(1, _addr(bias))
    var out = p.output(batch * points, _addr(outs[0]))
    _ = no_build_deeponet(p, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, out, batch, points, NO_ACT_TANH)
    var gi = p.input(len(go), _addr(go))
    var dbw: List[Int] = [p.output(width * sensors, _addr(outs[1]))]
    var dbb: List[Int] = [p.output(width, _addr(outs[2]))]
    var dtw: List[Int] = [p.output(width * dims, _addr(outs[3]))]
    var dtb: List[Int] = [p.output(width, _addr(outs[4]))]
    var dbias = p.output(1, _addr(outs[5]))
    no_build_deeponet_backward(p, gi, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, dbw, dbb, dtw, dtb, dbias, batch,
                               points, NO_ACT_TANH)
    _run(p, outs)
    var gsum = 0.0
    var gy = 0.0
    for b in range(batch):  # small-loop: the input functions
        for q in range(points):  # small-loop: the query points
            var acc = 0.0
            for k in range(width):  # small-loop: the features
                var br = Float64(bb0[k])
                for s in range(sensors):  # small-loop: the sensors
                    br += Float64(u[b * sensors + s]) * Float64(bw0[k * sensors + s])
                var tr = Float64(tb0[k])
                for d in range(dims):  # small-loop: the coordinates
                    tr += Float64(yq[q * dims + d]) * Float64(tw0[k * dims + d])
                var e2 = exp(2.0 * tr)
                acc += br * ((e2 - 1.0) / (e2 + 1.0))
            _close(Float64(outs[0][b * points + q]), acc + 0.3, 1e-5, "deeponet G(u)(y)")
            gsum += Float64(go[b * points + q])
            gy += Float64(go[b * points + q]) * acc
    _close(Float64(outs[5][0]), gsum, 1e-5, "deeponet the bias gradient is the sum of g")
    # the head is linear in the (linear) last branch layer: <g, G - b> = <dW_b, W_b> + <db_b, b_b>
    _close(gy, _dot(outs[1], bw0) + _dot(outs[2], bb0), 1e-4, "deeponet branch identity")
    _ = len(u)
    _ = len(yq)
    _ = len(bw0)
    _ = len(bb0)
    _ = len(tw0)
    _ = len(tb0)
    _ = len(bias)
    _ = len(go)


# ---------------------------------------------------------------- the message-passing network


def _sig(v: Float64) -> Float64:
    return 1.0 / (1.0 + exp(-v))


def _tanh(v: Float64) -> Float64:
    var e2 = exp(2.0 * v)
    return (e2 - 1.0) / (e2 + 1.0)


def test_mpnn_set2set_readout() raises:
    """Zero rounds, one Set2Set step: with q* = h = c = 0 the LSTM's gates are its biases' sums, every molecule's
    query is the same q = o tanh(i g), the attention is the softmax of <x_a, q> over the molecule's atoms, and
    y = lin2(relu(lin1([q, r]))) with r the attention-weighted atom sum (float64 here)."""
    var atom_ptr: List[Int32] = [0, 2, 4]
    var z: List[Int32] = [6, 8, 6, 6]
    var chg: List[Int32] = [0, 0, 0, 0]
    var arom: List[Int32] = [0, 0, 0, 0]
    var hs: List[Int32] = [3, 1, 2, 2]
    var bt: List[Int32] = [1, 2]
    var begin: List[Int32] = [0, 2]
    var ends: List[Int32] = [1, 3]
    var h = 3
    var o = 1
    var shapes: List[Int] = [h * 16, h, h * h * 4, h * h, h * h, h, 3 * h * h, 3 * h * h, 3 * h, 3 * h, 8 * h * h,
                             4 * h * h, 4 * h, 4 * h, 2 * h * h, h, o * h, o]
    var params = List[List[Float32]]()
    for k in range(NO_MPNN_PARAMS):  # small-loop: the parameters
        params.append(_vals(shapes[k], 0.3 + 0.4 * Float64(k), 0.5))
    var p = NoProgram()
    var ids = List[Int]()
    for k in range(NO_MPNN_PARAMS):  # small-loop: the parameters
        ids.append(p.input(shapes[k], _addr(params[k])))
    var mol = NoMolIds(p.ints(3, Int(atom_ptr.unsafe_ptr())), p.ints(4, Int(z.unsafe_ptr())),
                       p.ints(4, Int(chg.unsafe_ptr())), p.ints(4, Int(arom.unsafe_ptr())),
                       p.ints(4, Int(hs.unsafe_ptr())), p.ints(2, Int(begin.unsafe_ptr())),
                       p.ints(2, Int(ends.unsafe_ptr())), p.ints(2, Int(bt.unsafe_ptr())), 2, 4, 2)
    var sh = NoMpnnShape(h, o, 0, 1, True)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=2, fill=Float32(0)))
    for k in range(NO_MPNN_PARAMS):  # small-loop: the gradients
        outs.append(List[Float32](length=shapes[k], fill=Float32(0)))
    var y = p.output(2, _addr(outs[0]))
    no_build_mpnn(p, mol, ids, sh, y)
    var go: List[Float32] = [Float32(0.7), Float32(-1.3)]
    var gi = p.input(2, _addr(go))
    var gids = List[Int]()
    for k in range(NO_MPNN_PARAMS):  # small-loop: the gradients
        gids.append(p.output(shapes[k], _addr(outs[1 + k])))
    no_build_mpnn_backward(p, mol, ids, gids, sh, gi)
    _run(p, outs)
    # the float64 evaluation
    var xs = List[Float64](length=4 * h, fill=0.0)
    for a in range(4):  # small-loop: the atoms
        var feat = List[Float64](length=16, fill=0.0)
        feat[2 if Int(z[a]) == 6 else 4] = 1.0
        feat[15] = Float64(hs[a])
        for j in range(h):  # small-loop: the hidden units
            var v = Float64(params[1][j])
            for f in range(16):  # small-loop: the features
                v += feat[f] * Float64(params[0][j * 16 + f])
            xs[a * h + j] = v if v > 0.0 else 0.0
    var q = List[Float64](length=h, fill=0.0)
    for u in range(h):  # small-loop: the LSTM units (q* = h = c = 0: the gates are the biases)
        var gi_ = Float64(params[12][u]) + Float64(params[13][u])
        var gg = Float64(params[12][2 * h + u]) + Float64(params[13][2 * h + u])
        var go_ = Float64(params[12][3 * h + u]) + Float64(params[13][3 * h + u])
        q[u] = _sig(go_) * _tanh(_sig(gi_) * _tanh(gg))
    var gy = 0.0
    for m in range(2):  # small-loop: the molecules
        var e0 = 0.0
        var e1 = 0.0
        for u in range(h):  # small-loop: the units
            e0 += xs[(2 * m) * h + u] * q[u]
            e1 += xs[(2 * m + 1) * h + u] * q[u]
        var mx = max(e0, e1)
        var a0 = exp(e0 - mx) / (exp(e0 - mx) + exp(e1 - mx))
        var a1 = 1.0 - a0
        var qs = List[Float64](length=2 * h, fill=0.0)
        for u in range(h):  # small-loop: the units
            qs[u] = q[u]
            qs[h + u] = a0 * xs[(2 * m) * h + u] + a1 * xs[(2 * m + 1) * h + u]
        var yv = Float64(params[17][0])
        for j in range(h):  # small-loop: lin1's units
            var v = Float64(params[15][j])
            for c in range(2 * h):  # small-loop: q*
                v += qs[c] * Float64(params[14][j * 2 * h + c])
            yv += (v if v > 0.0 else 0.0) * Float64(params[16][j])
        _close(Float64(outs[0][m]), yv, 1e-4, "mpnn Set2Set readout")
        gy += Float64(go[m]) * (yv - Float64(params[17][0]))
    _close(gy, _dot(outs[17], params[16]), 1e-4, "mpnn <g, y - b> vs <dlin2.weight, lin2.weight>")
    _close(Float64(outs[18][0]), Float64(go[0]) + Float64(go[1]), 1e-6, "mpnn dlin2.bias")
    _ = len(atom_ptr)
    _ = len(z)
    _ = len(chg)
    _ = len(arom)
    _ = len(hs)
    _ = len(bt)
    _ = len(begin)
    _ = len(ends)
    _ = len(go)


def test_spectral3d_identity() raises:
    """The 3-D backward's bilinear identity <g, y> = <dx, x> = <dW, W> on a 5 x 6 x 5 grid, three unequal counts of modes."""
    var b = 2
    var c = 2
    var o = 3
    var cells = 5 * 6 * 5
    var x = _vals(b * c * cells, 0.35, 1.0)
    var w = _vals(c * o * 4 * 6 * 2 * 2, 1.15, 0.6)
    var go = _vals(b * o * cells, 2.45, 1.0)
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=b * o * cells, fill=Float32(0)))
    outs.append(List[Float32](length=b * c * cells, fill=Float32(0)))
    outs.append(List[Float32](length=len(w), fill=Float32(0)))
    var q = NoProgram()
    var xi = q.input(len(x), _addr(x))
    var wi = q.input(len(w), _addr(w))
    var gi = q.input(len(go), _addr(go))
    var yi = q.output(len(outs[0]), _addr(outs[0]))
    no_build_spectral3d(q, xi, wi, yi, b, c, o, 5, 6, 5, 2, 3, 2)
    var dx = q.output(len(outs[1]), _addr(outs[1]))
    var dw = q.output(len(outs[2]), _addr(outs[2]))
    no_build_spectral3d_backward(q, gi, xi, wi, dx, dw, b, c, o, 5, 6, 5, 2, 3, 2)
    _run(q, outs)
    var gy = _dot(go, outs[0])
    _close(gy, _dot(outs[1], x), 1e-4, "spectral 3-D <g, y> vs <dx, x>")
    _close(gy, _dot(outs[2], w), 1e-4, "spectral 3-D <g, y> vs <dW, W>")
    _ = len(x)
    _ = len(w)
    _ = len(go)


def test_spectral2d_mode_and_identity() raises:
    """One 2-D cosine mode (k1, k2) = (1, 2) times weight 1 is itself (its conjugate (7, 6) is the mirror); the
    backward's bilinear identity on a 7 x 5
    plane (Bluestein lengths)."""
    var hh = 8
    var ww = 8
    var m1 = 2
    var m2 = 3
    var x = List[Float32](length=hh * ww, fill=Float32(0))
    for i in range(hh):  # small-loop: the rows
        for j in range(ww):  # small-loop: the columns
            x[i * ww + j] = Float32(cos(2.0 * _PI * (Float64(i) / Float64(hh) + 2.0 * Float64(j) / Float64(ww))))
    var w = List[Float32](length=2 * m1 * m2 * 2, fill=Float32(0))
    w[2 * (1 * m2 + 2)] = Float32(1)  # row 1 (k1 = 1), k2 = 2
    var outs = List[List[Float32]]()
    outs.append(List[Float32](length=hh * ww, fill=Float32(0)))
    var p = NoProgram()
    var xi = p.input(len(x), _addr(x))
    var wi = p.input(len(w), _addr(w))
    var y = p.output(hh * ww, _addr(outs[0]))
    no_build_spectral2d(p, xi, wi, y, 1, 1, 1, hh, ww, m1, m2)
    _run(p, outs)
    for i in range(hh * ww):  # small-loop: the points
        _close(Float64(outs[0][i]), Float64(x[i]), 1e-5, "spectral 2-D mode (1, 2) and its mirror (7, 6)")
    var b2 = 2
    var c2 = 2
    var o2 = 3
    var h2 = 7
    var w2_ = 5
    var x2 = _vals(b2 * c2 * h2 * w2_, 0.35, 1.0)
    var wt = _vals(c2 * o2 * 6 * 2 * 2, 1.15, 0.6)
    var go = _vals(b2 * o2 * h2 * w2_, 2.45, 1.0)
    var outs2 = List[List[Float32]]()
    outs2.append(List[Float32](length=b2 * o2 * h2 * w2_, fill=Float32(0)))
    outs2.append(List[Float32](length=b2 * c2 * h2 * w2_, fill=Float32(0)))
    outs2.append(List[Float32](length=len(wt), fill=Float32(0)))
    var q = NoProgram()
    var xq = q.input(len(x2), _addr(x2))
    var wq = q.input(len(wt), _addr(wt))
    var gq = q.input(len(go), _addr(go))
    var yq = q.output(len(outs2[0]), _addr(outs2[0]))
    no_build_spectral2d(q, xq, wq, yq, b2, c2, o2, h2, w2_, 3, 2)
    var dx = q.output(len(outs2[1]), _addr(outs2[1]))
    var dw = q.output(len(outs2[2]), _addr(outs2[2]))
    no_build_spectral2d_backward(q, gq, xq, wq, dx, dw, b2, c2, o2, h2, w2_, 3, 2)
    _run(q, outs2)
    var gy = _dot(go, outs2[0])
    _close(gy, _dot(outs2[1], x2), 1e-4, "spectral 2-D <g, y> vs <dx, x>")
    _close(gy, _dot(outs2[2], wt), 1e-4, "spectral 2-D <g, y> vs <dW, W>")
    _ = len(x)
    _ = len(w)
    _ = len(x2)
    _ = len(wt)
    _ = len(go)


def run_checks() raises:
    test_fold_rule()
    test_gcn_path_closed_form()
    test_gcn_backward_identity()
    test_sage_isolated_and_backward_identity()
    test_gin_homogeneous()
    test_gat_uniform_and_difference()
    test_spectral_modes_and_identity()
    test_deeponet_reference_and_head()
    test_mpnn_set2set_readout()
    test_spectral2d_mode_and_identity()
    test_spectral3d_identity()
