# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Message passing with edge features of lane gnn-edge-1 (2026-11-29): autograd/gnn_edge.mojo (nn_conv, dmpnn,
mesh_block) over the edge nodes of autograd/gnn_rules.mojo, their VJPs through ImportRules (which reaches GnnRules
through NeuralRules: the rules every session, program and Program.fit backward uses).

One test, test_gnn_edge, runs eight independent units across host cores (each on its own HostExec):
  - units 0-2, nn_conv (PyG NNConv) with aggr sum / mean / max, a root weight and a bias, on six nodes and nine
    edges (node 2 receives four edges, node 5 none: an empty aggregation, its row the root term alone): the values
    against a float64 oracle; the gradients of x, the edge weights, the root weight and the bias of sum(c * y)
    against central differences of the float64 objective at chosen entries.
  - unit 3, dmpnn with bond messages (depth 3, tanh, biases, mean readout, one head layer) on two molecules of
    seven atoms and eight directed bonds (atom 6 has no bond): values and the gradients of W_i, W_h, W_o and the
    head against the float64 oracle.
  - unit 4, dmpnn with atom messages, undirected, the 'norm' readout, atom descriptors (V_d, W_d, b_d), molecule
    descriptors (X_d) and a two-layer head (elu): values and the gradient of W_h.
  - unit 5, mesh_block (GraphCast) with two processor steps and swish: values and the gradients of one processor
    weight and of the output layer against the float64 oracle.
  - unit 6, dmpnn's dropout in training: the same seed and counter give the same words twice, another counter
    other words, training=False the words of dropout=0.
  - unit 7, the refusals in words: an edge id out of range (by position and value), dmpnn without rev for bond
    messages, a mesh_block weight count that is not 64 + 12 * steps, gnn_msg_steps against the weights.
  - unit 9, dmpnn with batch_norm=True (chemprop's MPNN.bn, unit 3's bond messages without a head): in training the
    fingerprints are (fp - mean) / sqrt(var + eps) * w + b over the two molecules (var the biased batch variance)
    and the running statistics become 0.9 running + 0.1 (mean, unbiased variance); then with training=False the
    running statistics normalize, and the gradient of W_o against central differences. The planted fault
    MOJOLEARN_SESSION_OPS_LAYER_SABOTAGE_NORM_EPS[_HOST] (the batch norm's epsilon off by one) moves both.
  - one `GNN_EDGE <case> digest` line over the value and gradient words of each unit.

Columns: the CPU column runs on HostExec. The device column runs each unit on DeviceExec AND HostExec and requires
the same words.
"""
from std.math import tanh, exp, sqrt
from std.memory import bitcast
from std.testing import TestSuite
from std.time import perf_counter_ns
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.ops import AXIS_ALL
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_as_shape
from autograd.import_api import ImportRules
from autograd.gnn_rules import GNN_AGG_SUM, GNN_AGG_MEAN, GNN_AGG_MAX, GnnIndexCache
from sequence.ops import FP
from autograd.gnn_edge import (
    OPS_GNN_NN_CONV, OPS_GNN_DMPNN, OPS_GNN_MESH_BLOCK, GNN_ACT_TANH, GNN_ACT_ELU, GNN_ACT_SILU, GNN_READ_MEAN,
    GNN_READ_NORM, gnn_session_op,
)
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from checks.native_tests.kit import same_words


def _fail(message: String) raises:
    print("FAIL GNN_EDGE", message)
    raise Error(message)


def _require(ok: Bool, message: String) raises:
    if not ok:
        _fail(message)


def _digest(words: List[Float32]) -> UInt64:
    var d = UInt64(1469598103934665603)
    for i in range(len(words)):  # small-loop(check digest): fixture-sized, no product work
        d = (d ^ UInt64(bitcast[DType.uint32](words[i]))) * UInt64(1099511628211)
    return d


def _close(name: String, got: List[Float32], want: List[Float64], tol: Float64) raises:
    if len(got) != len(want):
        _fail(name + ": " + String(len(got)) + " values, the oracle has " + String(len(want)))
    for i in range(len(got)):  # small-loop(check comparison): fixture-sized
        var e = want[i]
        if not (abs(Float64(got[i]) - e) <= tol * (1.0 + abs(e))):
            _fail(name + ": index " + String(i) + " is " + String(got[i]) + ", the float64 oracle " + String(e))


def _refused(what: String, err: String, want: String) raises:
    if want not in err:
        _fail(what + ": refused with '" + err + "', expected '" + want + "'")


def _lcg(mut state: UInt64) -> Float64:
    """A uniform value in [-1, 1) of the fixture generator."""
    state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return Float64(Int((state >> 33) % UInt64(2000)) - 1000) * 0.001


def _vals(n: Int, seed: UInt64, scale: Float64) -> List[Float32]:
    var state = seed
    var out = List[Float32]()
    for _ in range(n):  # small-loop(fixture)
        out.append(Float32(_lcg(state) * scale))
    return out^


def _f64(x: List[Float32]) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(x)):  # small-loop(fixture)
        out.append(Float64(x[i]))
    return out^


def _ids_words(ids: List[Int]) -> List[Float32]:
    var w = List[Float32]()
    for i in range(len(ids)):  # small-loop(fixture)
        w.append(bitcast[DType.float32](Int32(ids[i])))
    return w^


# ---------------------------------------------------------------- float64 oracle pieces
def _mm(a: List[Float64], r: Int, k: Int, b: List[Float64], c: Int) -> List[Float64]:
    var out = List[Float64](length=r * c, fill=0.0)
    for i in range(r):  # small-loop(oracle)
        for j in range(c):  # small-loop(oracle)
            var acc = 0.0
            for q in range(k):  # small-loop(oracle)
                acc += a[i * k + q] * b[q * c + j]
            out[i * c + j] = acc
    return out^


def _addrow(mut a: List[Float64], r: Int, c: Int, b: List[Float64]):
    for i in range(r):  # small-loop(oracle)
        for j in range(c):  # small-loop(oracle)
            a[i * c + j] += b[j]


def _act64(v: Float64, code: Int) -> Float64:
    if code == GNN_ACT_TANH:
        return tanh(v)
    if code == GNN_ACT_ELU:
        return v if v > 0.0 else exp(v) - 1.0
    if code == GNN_ACT_SILU:
        return v / (1.0 + exp(-v))
    return v if v > 0.0 else 0.0


def _act_all(a: List[Float64], code: Int) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(a)):  # small-loop(oracle)
        out.append(_act64(a[i], code))
    return out^


def _dense(x: List[Float64], r: Int, k: Int, w: List[Float64], c: Int, b: List[Float64], has_b: Bool) -> List[Float64]:
    var out = _mm(x, r, k, w, c)
    if has_b:
        _addrow(out, r, c, b)
    return out^


def _cat(a: List[Float64], ca: Int, b: List[Float64], cb: Int, r: Int) -> List[Float64]:
    var out = List[Float64]()
    for i in range(r):  # small-loop(oracle)
        for j in range(ca):  # small-loop(oracle)
            out.append(a[i * ca + j])
        for j in range(cb):  # small-loop(oracle)
            out.append(b[i * cb + j])
    return out^


def _gather(h: List[Float64], w: Int, ids: List[Int]) -> List[Float64]:
    var out = List[Float64]()
    for e in range(len(ids)):  # small-loop(oracle)
        for j in range(w):  # small-loop(oracle)
            out.append(h[ids[e] * w + j])
    return out^


def _seg(m: List[Float64], w: Int, ids: List[Int], S: Int, kind: Int) -> List[Float64]:
    var out = List[Float64](length=S * w, fill=0.0)
    var cnt = List[Int](length=S, fill=0)
    for e in range(len(ids)):  # small-loop(oracle)
        var s = ids[e]
        for j in range(w):  # small-loop(oracle)
            var v = m[e * w + j]
            if kind == GNN_AGG_MAX:
                if cnt[s] == 0 or v > out[s * w + j]:
                    out[s * w + j] = v
            else:
                out[s * w + j] += v
        cnt[s] += 1
    if kind == GNN_AGG_MEAN:
        for s in range(S):  # small-loop(oracle)
            if cnt[s] > 0:
                for j in range(w):  # small-loop(oracle)
                    out[s * w + j] /= Float64(cnt[s])
    return out^


def _add(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(a)):  # small-loop(oracle)
        out.append(a[i] + b[i])
    return out^


def _ln(z: List[Float64], r: Int, c: Int, g: List[Float64], b: List[Float64], eps: Float64) -> List[Float64]:
    var out = List[Float64](length=r * c, fill=0.0)
    for i in range(r):  # small-loop(oracle)
        var mu = 0.0
        for j in range(c):  # small-loop(oracle)
            mu += z[i * c + j]
        mu /= Float64(c)
        var var_ = 0.0
        for j in range(c):  # small-loop(oracle)
            var d = z[i * c + j] - mu
            var_ += d * d
        var_ /= Float64(c)
        var inv = 1.0 / sqrt(var_ + eps)
        for j in range(c):  # small-loop(oracle)
            out[i * c + j] = (z[i * c + j] - mu) * inv * g[j] + b[j]
    return out^


def _objective(y: List[Float64], c: List[Float32]) -> Float64:
    var t = 0.0
    for i in range(len(y)):  # small-loop(oracle)
        t += y[i] * Float64(c[i])
    return t


# ---------------------------------------------------------------- the tape side
struct _Run(Movable):
    """One tape call's operands: tensors (with their ids flags) built from host lists."""
    var x: List[Tensor]
    var iw: List[Bool]

    def __init__(out self):
        self.x = List[Tensor]()
        self.iw = List[Bool]()


def _put[E: Exec](mut tape: Tape, mut ex: E, mut run: _Run, v: List[Float32], r: Int, c: Int, grad: Bool) raises -> Tensor:
    var t = tape.tensor(ex, v, r, c, grad)
    run.x.append(t)
    run.iw.append(False)
    return t


def _put_ids[E: Exec](mut tape: Tape, mut ex: E, mut run: _Run, ids: List[Int]) raises:
    var t = tape.tensor(ex, _ids_words(ids), len(ids), 1, False)
    run.x.append(t)
    run.iw.append(True)


def _backward[E: Exec](mut tape: Tape, mut ex: E, y: Tensor, c: List[Float32]) raises:
    """sum(c * y) over y's matrix view, then the backward through ImportRules."""
    var r = tape.rows(y)
    var k = tape.cols(y)
    var ym = rn_as_shape(tape, ex, y, ShapeN.matrix(r, k))
    var ct = tape.tensor(ex, c, r, k, False)
    var loss = tape.sum(ex, tape.multiply(ex, ym, ct), AXIS_ALL)
    tape.backward_scalar_with_rules(ex, loss, ImportRules())


# central differences of a float64 objective `obj(p)` at the listed entries, against the tape's gradient words
def _fd_check(name: String, got: List[Float32], fd: List[Float64], tol: Float64) raises:
    for i in range(len(fd)):  # small-loop(check comparison)
        if not (abs(Float64(got[i]) - fd[i]) <= tol * (1.0 + abs(fd[i]))):
            _fail(name + ": entry " + String(i) + " gradient " + String(got[i]) + ", central differences "
                  + String(fd[i]))


# ---------------------------------------------------------------- nn_conv
comptime _EN = 6
comptime _EIN = 3
comptime _EOUT = 2


def _ec_src() -> List[Int]:
    var v: List[Int] = [0, 1, 2, 3, 4, 0, 2, 4, 1]
    return v^


def _ec_dst() -> List[Int]:
    var v: List[Int] = [1, 2, 3, 4, 0, 2, 0, 2, 2]
    return v^


def _ec_forward(p: List[List[Float64]], aggr: Int) -> List[Float64]:
    """p: x (N, in), W (E, in * out), root (in, out), bias (1, out)."""
    var src = _ec_src()
    var dst = _ec_dst()
    var E = len(src)
    var msg = List[Float64](length=E * _EOUT, fill=0.0)
    for e in range(E):  # small-loop(oracle)
        for j in range(_EOUT):  # small-loop(oracle)
            var acc = 0.0
            for k in range(_EIN):  # small-loop(oracle)
                acc += p[0][src[e] * _EIN + k] * p[1][e * _EIN * _EOUT + k * _EOUT + j]
            msg[e * _EOUT + j] = acc
    var y = _seg(msg, _EOUT, dst, _EN, aggr)
    var r = _dense(p[0], _EN, _EIN, p[2], _EOUT, p[3], True)
    return _add(y, r)


def run_nn_conv_case[E: Exec](mut ex: E, aggr: Int) raises -> List[Float32]:
    var name = "nn_conv aggr " + String(aggr)
    var nE = len(_ec_src())
    var x = _vals(_EN * _EIN, UInt64(11 + aggr), 1.0)
    var w = _vals(nE * _EIN * _EOUT, UInt64(23), 0.5)
    var root = _vals(_EIN * _EOUT, UInt64(29), 0.5)
    var bias = _vals(_EOUT, UInt64(31), 0.25)
    var c = _vals(_EN * _EOUT, UInt64(37), 1.0)
    var tape = Tape()
    var run = _Run()
    var xt = _put(tape, ex, run, x, _EN, _EIN, True)
    _put_ids(tape, ex, run, _ec_src())
    _put_ids(tape, ex, run, _ec_dst())
    var wt = _put(tape, ex, run, w, nE, _EIN * _EOUT, True)
    var rt = _put(tape, ex, run, root, _EIN, _EOUT, True)
    var bt = _put(tape, ex, run, bias, 1, _EOUT, True)
    var ints: List[Int] = [aggr, 1, 1, 0]
    var fs = List[Float32]()
    var y = gnn_session_op(tape, ex, OPS_GNN_NN_CONV, run.x, run.iw, ints, fs)
    _require(tape.rows(y) == _EN and tape.cols(y) == _EOUT, name + ": the result is not (6, 2)")
    var got = tape.values(ex, y)
    _backward(tape, ex, y, c)
    var gx = tape.gradients(ex, xt)
    var gw = tape.gradients(ex, wt)
    var gr = tape.gradients(ex, rt)
    var gb = tape.gradients(ex, bt)
    tape.release(ex)
    var p = List[List[Float64]]()
    p.append(_f64(x))
    p.append(_f64(w))
    p.append(_f64(root))
    p.append(_f64(bias))
    _close(name + " values", got, _ec_forward(p, aggr), 1.0e-5)
    # central differences of sum(c * y) at every entry of every operand (fixture-sized)
    var grads = List[List[Float32]]()
    grads.append(gx.copy())
    grads.append(gw.copy())
    grads.append(gr.copy())
    grads.append(gb.copy())
    for t in range(4):  # small-loop(four operands)
        var fd = List[Float64]()
        for i in range(len(p[t])):  # small-loop(fixture)
            var h = 1.0e-4
            var q = p.copy()
            q[t][i] += h
            var up = _objective(_ec_forward(q, aggr), c)
            q[t][i] -= 2.0 * h
            fd.append((up - _objective(_ec_forward(q, aggr), c)) / (2.0 * h))
        _fd_check(name + " gradient " + String(t), grads[t], fd, 2.0e-3)
    var words = got.copy()
    for t in range(4):  # small-loop(four operands)
        for i in range(len(grads[t])):  # small-loop(fixture)
            words.append(grads[t][i])
    print("GNN_EDGE nn_conv", aggr, "digest", _digest(words))
    return words^


# ---------------------------------------------------------------- dmpnn
comptime _NA = 7
comptime _FA = 3
comptime _FB = 2
comptime _H = 4
comptime _B = 2


def _dm_src() -> List[Int]:
    var v: List[Int] = [0, 1, 1, 2, 1, 3, 4, 5]
    return v^


def _dm_dst() -> List[Int]:
    var v: List[Int] = [1, 0, 2, 1, 3, 1, 5, 4]
    return v^


def _dm_rev() -> List[Int]:
    var v: List[Int] = [1, 0, 3, 2, 5, 4, 7, 6]
    return v^


def _dm_batch() -> List[Int]:
    var v: List[Int] = [0, 0, 0, 0, 1, 1, 1]
    return v^


def _dm_forward(
    p: List[List[Float64]], atom_messages: Bool, undirected: Bool, act: Int, readout: Int, norm: Float64,
    depth: Int, n_ffn: Int, d_vd: Int, d_xd: Int, head: List[Int],
) -> List[Float64]:
    """p: V, E, W_i, b_i, W_h, b_h, W_o, b_o, [V_d, W_d, b_d], [X_d], head (W, b) pairs; head[j] the width after
    layer j."""
    var src = _dm_src()
    var dst = _dm_dst()
    var rev = _dm_rev()
    var Nb = len(src)
    var V = p[0].copy()
    var Eb = p[1].copy()
    var vs = _gather(V, _FA, src)
    var H0: List[Float64]
    if atom_messages:
        H0 = _dense(vs, Nb, _FA, p[2], _H, p[3], True)
    else:
        H0 = _dense(_cat(vs, _FA, Eb, _FB, Nb), Nb, _FA + _FB, p[2], _H, p[3], True)
    var H = _act_all(H0, act)
    for _ in range(1, depth):  # small-loop(oracle steps)
        if undirected:
            var Hr = _gather(H, _H, rev)
            for i in range(len(H)):  # small-loop(oracle)
                H[i] = (H[i] + Hr[i]) * 0.5
        var M: List[Float64]
        if atom_messages:
            M = _gather(_seg(_cat(H, _H, Eb, _FB, Nb), _H + _FB, dst, _NA, GNN_AGG_SUM), _H + _FB, src)
            H = _act_all(_add(H0, _dense(M, Nb, _H + _FB, p[4], _H, p[5], True)), act)
        else:
            var S = _gather(_seg(H, _H, dst, _NA, GNN_AGG_SUM), _H, src)
            var Hr = _gather(H, _H, rev)
            M = List[Float64]()
            for i in range(len(S)):  # small-loop(oracle)
                M.append(S[i] - Hr[i])
            H = _act_all(_add(H0, _dense(M, Nb, _H, p[4], _H, p[5], True)), act)
    var Mv = _seg(H, _H, dst, _NA, GNN_AGG_SUM)
    var Hv = _act_all(_dense(_cat(V, _FA, Mv, _H, _NA), _NA, _FA + _H, p[6], _H, p[7], True), act)
    var width = _H
    var k = 8
    if d_vd > 0:
        Hv = _dense(_cat(Hv, _H, p[k], d_vd, _NA), _NA, _H + d_vd, p[k + 1], _H + d_vd, p[k + 2], True)
        width = _H + d_vd
        k += 3
    var fp = _seg(Hv, width, _dm_batch(), _B, GNN_AGG_MEAN if readout == GNN_READ_MEAN else GNN_AGG_SUM)
    if readout == GNN_READ_NORM:
        for i in range(len(fp)):  # small-loop(oracle)
            fp[i] = fp[i] / norm
    if d_xd > 0:
        fp = _cat(fp, width, p[k], d_xd, _B)
        width += d_xd
        k += 1
    for j in range(n_ffn):  # small-loop(oracle head)
        if j > 0:
            fp = _act_all(fp, act)
        fp = _dense(fp, _B, width, p[k], head[j], p[k + 1], True)
        width = head[j]
        k += 2
    return fp^


def run_dmpnn_case[E: Exec](mut ex: E, atom: Bool) raises -> List[Float32]:
    var name = String("dmpnn bond messages")
    var head = List[Int]()
    var checked = List[Int]()
    checked.append(2)
    checked.append(4)
    checked.append(6)
    if atom:
        name = String("dmpnn atom messages")
        head.append(3)
        head.append(1)
    else:
        head.append(1)
        checked.append(8)
    var act = GNN_ACT_ELU if atom else GNN_ACT_TANH
    var readout = GNN_READ_NORM if atom else GNN_READ_MEAN
    var norm = Float32(3.0)
    var d_vd = 2 if atom else 0
    var d_xd = 1 if atom else 0
    var n_ffn = len(head)
    var Nb = len(_dm_src())
    var host = List[List[Float32]]()
    host.append(_vals(_NA * _FA, UInt64(41), 1.0))
    host.append(_vals(Nb * _FB, UInt64(43), 1.0))
    var wi_rows = _FA if atom else _FA + _FB
    var wh_rows = _H + _FB if atom else _H
    host.append(_vals(wi_rows * _H, UInt64(47), 0.6))
    host.append(_vals(_H, UInt64(53), 0.2))
    host.append(_vals(wh_rows * _H, UInt64(59), 0.6))
    host.append(_vals(_H, UInt64(61), 0.2))
    host.append(_vals((_FA + _H) * _H, UInt64(67), 0.6))
    host.append(_vals(_H, UInt64(71), 0.2))
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((_NA, _FA))
    shapes.append((Nb, _FB))
    shapes.append((wi_rows, _H))
    shapes.append((1, _H))
    shapes.append((wh_rows, _H))
    shapes.append((1, _H))
    shapes.append((_FA + _H, _H))
    shapes.append((1, _H))
    var width = _H
    if d_vd > 0:
        host.append(_vals(_NA * d_vd, UInt64(73), 1.0))
        host.append(_vals((_H + d_vd) * (_H + d_vd), UInt64(79), 0.5))
        host.append(_vals(_H + d_vd, UInt64(83), 0.2))
        shapes.append((_NA, d_vd))
        shapes.append((_H + d_vd, _H + d_vd))
        shapes.append((1, _H + d_vd))
        width = _H + d_vd
    if d_xd > 0:
        host.append(_vals(_B * d_xd, UInt64(89), 1.0))
        shapes.append((_B, d_xd))
        width += d_xd
    for j in range(n_ffn):  # small-loop(head layers)
        host.append(_vals(width * head[j], UInt64(97 + j), 0.5))
        host.append(_vals(head[j], UInt64(101 + j), 0.2))
        shapes.append((width, head[j]))
        shapes.append((1, head[j]))
        width = head[j]
    var c = _vals(_B * width, UInt64(103), 1.0)
    # the tape call, in the operation's operand order: V, E, src, dst, rev, batch, W_i, b_i, W_h, b_h, W_o, b_o, ...
    var tape = Tape()
    var run = _Run()
    var ts = List[Tensor]()
    ts.append(_put(tape, ex, run, host[0], shapes[0][0], shapes[0][1], False))
    ts.append(_put(tape, ex, run, host[1], shapes[1][0], shapes[1][1], False))
    _put_ids(tape, ex, run, _dm_src())
    _put_ids(tape, ex, run, _dm_dst())
    _put_ids(tape, ex, run, _dm_rev())
    _put_ids(tape, ex, run, _dm_batch())
    for t in range(2, len(host)):  # small-loop(operands): the descriptors V_d (8) and X_d (11) take no gradient
        var descriptor = (d_vd > 0 and t == 8) or (d_xd > 0 and t == 11)
        ts.append(_put(tape, ex, run, host[t], shapes[t][0], shapes[t][1], not descriptor))
    var ints: List[Int] = [3, act, readout, 1 if atom else 0, 1 if atom else 0, 1, 1, 1, _B, n_ffn, act, 0,
                           1 if d_vd > 0 else 0, 1 if d_xd > 0 else 0, 0, 0, 0]
    var fs: List[Float32] = [Float32(0.0), norm, Float32(0.0)]
    var y = gnn_session_op(tape, ex, OPS_GNN_DMPNN, run.x, run.iw, ints, fs)
    _require(tape.rows(y) == _B and tape.cols(y) == width, name + ": the result shape")
    var got = tape.values(ex, y)
    _backward(tape, ex, y, c)
    var grads = List[List[Float32]]()
    for q in range(len(checked)):  # small-loop(checked operands)
        grads.append(tape.gradients(ex, ts[checked[q]]))
    tape.release(ex)
    var p = List[List[Float64]]()
    for t in range(len(host)):  # small-loop(operands)
        p.append(_f64(host[t]))
    _close(name + " values", got, _dm_forward(p, atom, atom, act, readout, Float64(norm), 3, n_ffn, d_vd, d_xd,
                                               head), 2.0e-5)
    var words = got.copy()
    for q in range(len(checked)):  # small-loop(checked operands)
        var t = checked[q]
        var fd = List[Float64]()
        for i in range(len(p[t])):  # small-loop(fixture)
            var h = 1.0e-4
            var pp = p.copy()
            pp[t][i] += h
            var up = _objective(_dm_forward(pp, atom, atom, act, readout, Float64(norm), 3, n_ffn, d_vd, d_xd,
                                            head), c)
            pp[t][i] -= 2.0 * h
            fd.append((up - _objective(_dm_forward(pp, atom, atom, act, readout, Float64(norm), 3, n_ffn, d_vd,
                                                   d_xd, head), c)) / (2.0 * h))
        _fd_check(name + " gradient of operand " + String(t), grads[q], fd, 2.0e-3)
        for i in range(len(grads[q])):  # small-loop(fixture)
            words.append(grads[q][i])
    print("GNN_EDGE", name, "digest", _digest(words))
    return words^


def _bn64(fp: List[Float64], mean: List[Float64], var_: List[Float64], w: List[Float64], b: List[Float64],
          eps: Float64) -> List[Float64]:
    """torch's batch norm of the (_B, _H) fingerprints with the given per-channel statistics."""
    var y = List[Float64](length=len(fp), fill=0.0)
    for r in range(_B):  # small-loop(oracle)
        for c in range(_H):  # small-loop(oracle)
            y[r * _H + c] = (fp[r * _H + c] - mean[c]) / sqrt(var_[c] + eps) * w[c] + b[c]
    return y^


def run_dmpnn_bn_case[E: Exec](mut ex: E) raises -> List[Float32]:
    var name = String("dmpnn batch_norm")
    var act = GNN_ACT_TANH
    var readout = GNN_READ_MEAN
    var Nb = len(_dm_src())
    var host = List[List[Float32]]()
    host.append(_vals(_NA * _FA, UInt64(41), 1.0))
    host.append(_vals(Nb * _FB, UInt64(43), 1.0))
    host.append(_vals((_FA + _FB) * _H, UInt64(47), 0.6))
    host.append(_vals(_H, UInt64(53), 0.2))
    host.append(_vals(_H * _H, UInt64(59), 0.6))
    host.append(_vals(_H, UInt64(61), 0.2))
    host.append(_vals((_FA + _H) * _H, UInt64(67), 0.6))
    host.append(_vals(_H, UInt64(71), 0.2))
    var rows: List[Int] = [_NA, Nb, _FA + _FB, 1, _H, 1, _FA + _H, 1]
    var bw: List[Float32] = [1.0, 0.5, 2.0, -1.0]
    var bb: List[Float32] = [0.1, -0.2, 0.0, 0.3]
    var rm0: List[Float32] = [0.0, 0.25, -0.5, 0.0]
    var rv0: List[Float32] = [1.0, 2.0, 0.5, 1.0]
    var momentum = Float32(0.1)
    var eps = Float32(1.0e-5)
    var p = List[List[Float64]]()
    for t in range(len(host)):  # small-loop(operands)
        p.append(_f64(host[t]))
    var no_head = List[Int]()
    var fp = _dm_forward(p, False, False, act, readout, 1.0, 3, 0, 0, 0, no_head)
    var mean = List[Float64](length=_H, fill=0.0)
    var vb = List[Float64](length=_H, fill=0.0)
    for c in range(_H):  # small-loop(oracle)
        for r in range(_B):  # small-loop(oracle)
            mean[c] += fp[r * _H + c] / Float64(_B)
        for r in range(_B):  # small-loop(oracle)
            vb[c] += (fp[r * _H + c] - mean[c]) ** 2 / Float64(_B)
    var w64 = _f64(bw)
    var b64 = _f64(bb)
    var want_train = _bn64(fp, mean, vb, w64, b64, Float64(eps))
    var want_rm = List[Float64]()
    var want_rv = List[Float64]()
    for c in range(_H):  # small-loop(oracle)
        want_rm.append(0.9 * Float64(rm0[c]) + 0.1 * mean[c])
        want_rv.append(0.9 * Float64(rv0[c]) + 0.1 * vb[c] * Float64(_B) / Float64(_B - 1))
    var words = List[Float32]()
    var grads = List[Float32]()
    var running = List[Float32]()
    for phase in range(2):  # small-loop(training, then evaluation with the updated running statistics)
        var tape = Tape()
        var run = _Run()
        var ts = List[Tensor]()
        ts.append(_put(tape, ex, run, host[0], _NA, _FA, False))
        ts.append(_put(tape, ex, run, host[1], Nb, _FB, False))
        _put_ids(tape, ex, run, _dm_src())
        _put_ids(tape, ex, run, _dm_dst())
        _put_ids(tape, ex, run, _dm_rev())
        _put_ids(tape, ex, run, _dm_batch())
        for t in range(2, len(host)):  # small-loop(operands)
            ts.append(_put(tape, ex, run, host[t], rows[t], len(host[t]) // rows[t], phase == 1))
        _ = _put(tape, ex, run, bw, 1, _H, False)
        _ = _put(tape, ex, run, bb, 1, _H, False)
        # the running statistics: the starting ones, then (evaluation) the ones training wrote
        var cur_rm = rm0.copy()
        var cur_rv = rv0.copy()
        if phase == 1:
            for c in range(_H):  # small-loop(oracle)
                cur_rm[c] = running[c]
                cur_rv[c] = running[_H + c]
        var trm = _put(tape, ex, run, cur_rm, 1, _H, False)
        var trv = _put(tape, ex, run, cur_rv, 1, _H, False)
        var ints: List[Int] = [3, act, readout, 0, 0, 1, 1, 1, _B, 0, act, 1 if phase == 0 else 0, 0, 0, 0, 0, 0, 1]
        var fs: List[Float32] = [Float32(0.0), Float32(1.0), Float32(0.0), momentum, eps]
        var y = gnn_session_op(tape, ex, OPS_GNN_DMPNN, run.x, run.iw, ints, fs)
        _require(tape.rows(y) == _B and tape.cols(y) == _H, name + ": the result shape")
        var got = tape.values(ex, y)
        if phase == 0:
            _close(name + " training values", got, want_train, 1.0e-4)
            running = tape.values(ex, trm)
            running.extend(tape.values(ex, trv))
            var want_run = want_rm.copy()
            want_run.extend(want_rv.copy())
            _close(name + " running statistics", running, want_run, 1.0e-5)
            words.extend(got.copy())
            words.extend(running.copy())
            tape.release(ex)
        else:
            var rm1 = _f64(cur_rm)
            var rv1 = _f64(cur_rv)
            _close(name + " evaluation values", got, _bn64(fp, rm1, rv1, w64, b64, Float64(eps)), 2.0e-5)
            var cw = _vals(_B * _H, UInt64(103), 1.0)
            _backward(tape, ex, y, cw)
            grads = tape.gradients(ex, ts[6])
            tape.release(ex)
            var fd = List[Float64]()
            for i in range(len(p[6])):  # small-loop(fixture)
                var h = 1.0e-4
                var pp = p.copy()
                pp[6][i] += h
                var up = _objective(_bn64(_dm_forward(pp, False, False, act, readout, 1.0, 3, 0, 0, 0, no_head), rm1,
                                          rv1, w64, b64, Float64(eps)), cw)
                pp[6][i] -= 2.0 * h
                var down = _objective(_bn64(_dm_forward(pp, False, False, act, readout, 1.0, 3, 0, 0, 0, no_head),
                                            rm1, rv1, w64, b64, Float64(eps)), cw)
                fd.append((up - down) / (2.0 * h))
            _fd_check(name + " gradient of W_o", grads, fd, 2.0e-3)
            words.extend(got.copy())
            words.extend(grads.copy())
    print("GNN_EDGE", name, "digest", _digest(words))
    return words^


# ---------------------------------------------------------------- mesh_block
comptime _NG = 5
comptime _NM = 3
comptime _MD = 2
comptime _MH = 4
comptime _MSTEPS = 2


def _g2m_src() -> List[Int]:
    var v: List[Int] = [0, 1, 2, 3, 4, 2]
    return v^


def _g2m_dst() -> List[Int]:
    var v: List[Int] = [0, 0, 1, 2, 2, 2]
    return v^


def _mm_src() -> List[Int]:
    var v: List[Int] = [0, 1, 1, 2, 2, 0]
    return v^


def _mm_dst() -> List[Int]:
    var v: List[Int] = [1, 0, 2, 1, 0, 2]
    return v^


def _m2g_src() -> List[Int]:
    var v: List[Int] = [0, 0, 1, 2, 2, 1]
    return v^


def _m2g_dst() -> List[Int]:
    var v: List[Int] = [0, 1, 2, 3, 4, 1]
    return v^


def _mlp64(h: List[Float64], r: Int, k: Int, p: List[List[Float64]], at: Int, width: Int, norm: Bool) -> List[Float64]:
    var z = _act_all(_dense(h, r, k, p[at], _MH, p[at + 1], True), GNN_ACT_SILU)
    z = _dense(z, r, _MH, p[at + 2], width, p[at + 3], True)
    if norm:
        z = _ln(z, r, width, p[at + 4], p[at + 5], 1.0e-5)
    return z^


def _inter64(
    e: List[Float64], ne: Int, vs: List[Float64], vd: List[Float64], nd: Int, src: List[Int], dst: List[Int],
    p: List[List[Float64]], at: Int,
) -> Tuple[List[Float64], List[Float64]]:
    var cat = _cat(_cat(e, _MH, _gather(vs, _MH, src), _MH, ne), 2 * _MH, _gather(vd, _MH, dst), _MH, ne)
    var en = _mlp64(cat, ne, 3 * _MH, p, at, _MH, True)
    var agg = _seg(en, _MH, dst, nd, GNN_AGG_SUM)
    var vn = _mlp64(_cat(vd, _MH, agg, _MH, nd), nd, 2 * _MH, p, at + 6, _MH, True)
    return (_add(e, en), _add(vd, vn))


def _mesh_forward(p: List[List[Float64]]) -> List[Float64]:
    """p: grid (Ng, D), mesh (Nm, D), the three edge feature sets, then the weights in mesh_block's order."""
    var ne1 = len(_g2m_src())
    var ne2 = len(_mm_src())
    var ne3 = len(_m2g_src())
    var w = 5
    var vg = _mlp64(p[0], _NG, _MD, p, w, _MH, True)
    var vm = _mlp64(p[1], _NM, _MD, p, w + 6, _MH, True)
    var e1 = _mlp64(p[2], ne1, _MD, p, w + 12, _MH, True)
    var e2 = _mlp64(p[3], ne2, _MD, p, w + 18, _MH, True)
    var e3 = _mlp64(p[4], ne3, _MD, p, w + 24, _MH, True)
    var enc = _inter64(e1, ne1, vg, vm, _NM, _g2m_src(), _g2m_dst(), p, w + 30)
    vm = enc[1].copy()
    vg = _add(vg, _mlp64(vg, _NG, _MH, p, w + 42, _MH, True))
    var at = w + 48
    for _ in range(_MSTEPS):  # small-loop(oracle steps)
        var st = _inter64(e2, ne2, vm, vm, _NM, _mm_src(), _mm_dst(), p, at)
        e2 = st[0].copy()
        vm = st[1].copy()
        at += 12
    var dec = _inter64(e3, ne3, vm, vg, _NG, _m2g_src(), _m2g_dst(), p, at)
    at += 12
    return _mlp64(dec[1], _NG, _MH, p, at, 1, False)


def run_mesh_case[E: Exec](mut ex: E) raises -> List[Float32]:
    var name = String("mesh_block")
    var host = List[List[Float32]]()
    var shapes = List[Tuple[Int, Int]]()
    host.append(_vals(_NG * _MD, UInt64(201), 1.0))
    shapes.append((_NG, _MD))
    host.append(_vals(_NM * _MD, UInt64(203), 1.0))
    shapes.append((_NM, _MD))
    host.append(_vals(len(_g2m_src()) * _MD, UInt64(207), 1.0))
    shapes.append((len(_g2m_src()), _MD))
    host.append(_vals(len(_mm_src()) * _MD, UInt64(209), 1.0))
    shapes.append((len(_mm_src()), _MD))
    host.append(_vals(len(_m2g_src()) * _MD, UInt64(211), 1.0))
    shapes.append((len(_m2g_src()), _MD))
    # the MLPs' input widths in mesh_block's order: 5 embedders, encoder edge / mesh node / grid node, two per
    # processor step, the decoder's two; then the output MLP
    var ins: List[Int] = [_MD, _MD, _MD, _MD, _MD, 3 * _MH, 2 * _MH, _MH]
    for _ in range(_MSTEPS + 1):  # small-loop(steps and the decoder)
        ins.append(3 * _MH)
        ins.append(2 * _MH)
    var seed = UInt64(300)
    for m in range(len(ins)):  # small-loop(MLPs)
        host.append(_vals(ins[m] * _MH, seed, 0.5))
        shapes.append((ins[m], _MH))
        host.append(_vals(_MH, seed + 1, 0.1))
        shapes.append((1, _MH))
        host.append(_vals(_MH * _MH, seed + 2, 0.5))
        shapes.append((_MH, _MH))
        host.append(_vals(_MH, seed + 3, 0.1))
        shapes.append((1, _MH))
        var g = _vals(_MH, seed + 4, 0.2)
        for i in range(_MH):  # small-loop(fixture): LayerNorm scale near 1
            g[i] = g[i] + Float32(1.0)
        host.append(g^)
        shapes.append((1, _MH))
        host.append(_vals(_MH, seed + 5, 0.1))
        shapes.append((1, _MH))
        seed += 6
    host.append(_vals(_MH * _MH, seed, 0.5))
    shapes.append((_MH, _MH))
    host.append(_vals(_MH, seed + 1, 0.1))
    shapes.append((1, _MH))
    host.append(_vals(_MH, seed + 2, 0.5))
    shapes.append((_MH, 1))
    host.append(_vals(1, seed + 3, 0.1))
    shapes.append((1, 1))
    var c = _vals(_NG, UInt64(401), 1.0)
    var tape = Tape()
    var run = _Run()
    var ts = List[Tensor]()
    # operand order: grid, mesh, (g2m feats, src, dst), (mesh feats, src, dst), (m2g feats, src, dst), weights
    ts.append(_put(tape, ex, run, host[0], shapes[0][0], shapes[0][1], False))
    ts.append(_put(tape, ex, run, host[1], shapes[1][0], shapes[1][1], False))
    ts.append(_put(tape, ex, run, host[2], shapes[2][0], shapes[2][1], False))
    _put_ids(tape, ex, run, _g2m_src())
    _put_ids(tape, ex, run, _g2m_dst())
    ts.append(_put(tape, ex, run, host[3], shapes[3][0], shapes[3][1], False))
    _put_ids(tape, ex, run, _mm_src())
    _put_ids(tape, ex, run, _mm_dst())
    ts.append(_put(tape, ex, run, host[4], shapes[4][0], shapes[4][1], False))
    _put_ids(tape, ex, run, _m2g_src())
    _put_ids(tape, ex, run, _m2g_dst())
    for t in range(5, len(host)):  # small-loop(weights)
        ts.append(_put(tape, ex, run, host[t], shapes[t][0], shapes[t][1], True))
    var ints: List[Int] = [GNN_ACT_SILU, _MSTEPS]
    var fs: List[Float32] = [Float32(1.0e-5)]
    var y = gnn_session_op(tape, ex, OPS_GNN_MESH_BLOCK, run.x, run.iw, ints, fs)
    _require(tape.rows(y) == _NG and tape.cols(y) == 1, name + ": the result is not (5, 1)")
    var got = tape.values(ex, y)
    _backward(tape, ex, y, c)
    # the first processor step's edge MLP first weight (host index 5 + 48), the decoder node MLP's LayerNorm
    # scale (5 + 48 + 12 * steps + 6 + 4) and the output layer's last weight (the last but one)
    var checked: List[Int] = [5 + 48, 5 + 48 + 12 * _MSTEPS + 10, len(host) - 2]
    var grads = List[List[Float32]]()
    for q in range(len(checked)):  # small-loop(checked operands)
        grads.append(tape.gradients(ex, ts[checked[q]]))
    tape.release(ex)
    var p = List[List[Float64]]()
    for t in range(len(host)):  # small-loop(operands)
        p.append(_f64(host[t]))
    _close(name + " values", got, _mesh_forward(p), 5.0e-5)
    var words = got.copy()
    for q in range(len(checked)):  # small-loop(checked operands)
        var t = checked[q]
        var fd = List[Float64]()
        for i in range(len(p[t])):  # small-loop(fixture)
            var h = 1.0e-4
            var pp = p.copy()
            pp[t][i] += h
            var up = _objective(_mesh_forward(pp), c)
            pp[t][i] -= 2.0 * h
            fd.append((up - _objective(_mesh_forward(pp), c)) / (2.0 * h))
        _fd_check(name + " gradient of operand " + String(t), grads[q], fd, 3.0e-3)
        for i in range(len(grads[q])):  # small-loop(fixture)
            words.append(grads[q][i])
    print("GNN_EDGE mesh_block digest", _digest(words))
    return words^


# ---------------------------------------------------------------- dropout determinism
def _dm_dropout_call[E: Exec](mut ex: E, p: Float32, training: Int, counter: Int) raises -> List[Float32]:
    var Nb = len(_dm_src())
    var tape = Tape()
    var run = _Run()
    _ = _put(tape, ex, run, _vals(_NA * _FA, UInt64(41), 1.0), _NA, _FA, False)
    _ = _put(tape, ex, run, _vals(Nb * _FB, UInt64(43), 1.0), Nb, _FB, False)
    _put_ids(tape, ex, run, _dm_src())
    _put_ids(tape, ex, run, _dm_dst())
    _put_ids(tape, ex, run, _dm_rev())
    _put_ids(tape, ex, run, _dm_batch())
    _ = _put(tape, ex, run, _vals((_FA + _FB) * _H, UInt64(47), 0.6), _FA + _FB, _H, False)
    _ = _put(tape, ex, run, _vals(_H * _H, UInt64(59), 0.6), _H, _H, False)
    _ = _put(tape, ex, run, _vals((_FA + _H) * _H, UInt64(67), 0.6), _FA + _H, _H, False)
    _ = _put(tape, ex, run, _vals(_H, UInt64(71), 0.2), 1, _H, False)
    var ints: List[Int] = [3, 0, GNN_READ_MEAN, 0, 0, 1, 0, 0, _B, 0, 0, training, 0, 0, 7, 0, counter]
    var fs: List[Float32] = [p, Float32(100.0), p]
    var y = gnn_session_op(tape, ex, OPS_GNN_DMPNN, run.x, run.iw, ints, fs)
    var got = tape.values(ex, y)
    tape.release(ex)
    return got^


def run_dropout_case[E: Exec](mut ex: E) raises -> List[Float32]:
    var a = _dm_dropout_call(ex, Float32(0.4), 1, 5)
    var b = _dm_dropout_call(ex, Float32(0.4), 1, 5)
    same_words[DType.float32](a, b, "dropout: the same seed and counter")
    var other = _dm_dropout_call(ex, Float32(0.4), 1, 6)
    var differ = False
    for i in range(len(a)):  # small-loop(fixture)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](other[i]):
            differ = True
    _require(differ, "dropout: counter 6 gave counter 5's words")
    var off = _dm_dropout_call(ex, Float32(0.4), 0, 5)
    var zero = _dm_dropout_call(ex, Float32(0.0), 1, 5)
    same_words[DType.float32](off, zero, "dropout: training=False against dropout=0")
    var words = a.copy()
    for i in range(len(other)):  # small-loop(fixture)
        words.append(other[i])
    print("GNN_EDGE dropout digest", _digest(words))
    return words^


# ---------------------------------------------------------------- refusals
def run_refusals[E: Exec](mut ex: E) raises -> List[Float32]:
    var cases = 0
    var nE = len(_ec_src())
    # an edge id out of range, by position and value
    var t1 = Tape()
    var r1 = _Run()
    _ = _put(t1, ex, r1, _vals(_EN * _EIN, UInt64(1), 1.0), _EN, _EIN, False)
    _put_ids(t1, ex, r1, _ec_src())
    var bad = _ec_dst()
    bad[4] = 9
    _put_ids(t1, ex, r1, bad)
    _ = _put(t1, ex, r1, _vals(nE * _EIN * _EOUT, UInt64(2), 1.0), nE, _EIN * _EOUT, False)
    var i1: List[Int] = [GNN_AGG_SUM, 0, 0, 0]
    var f1 = List[Float32]()
    try:
        _ = gnn_session_op(t1, ex, OPS_GNN_NN_CONV, r1.x, r1.iw, i1, f1)
        _fail("nn_conv accepted dst id 9 for six nodes")
    except e:
        _refused("dst id", String(e), "nn_conv: dst id 9 at position 4 is outside [0, 6)")
        cases += 1
    t1.release(ex)
    # a float tensor where an ids tensor belongs
    var t2 = Tape()
    var r2 = _Run()
    _ = _put(t2, ex, r2, _vals(_EN * _EIN, UInt64(1), 1.0), _EN, _EIN, False)
    _ = _put(t2, ex, r2, _vals(nE, UInt64(3), 1.0), nE, 1, False)
    _put_ids(t2, ex, r2, _ec_dst())
    _ = _put(t2, ex, r2, _vals(nE * _EIN * _EOUT, UInt64(2), 1.0), nE, _EIN * _EOUT, False)
    try:
        _ = gnn_session_op(t2, ex, OPS_GNN_NN_CONV, r2.x, r2.iw, i1, f1)
        _fail("nn_conv accepted float src")
    except e:
        _refused("float src", String(e), "nn_conv: src must be an integer tensor made with Session.ids")
        cases += 1
    t2.release(ex)
    # dmpnn with bond messages and no rev
    var Nb = len(_dm_src())
    var t3 = Tape()
    var r3 = _Run()
    _ = _put(t3, ex, r3, _vals(_NA * _FA, UInt64(41), 1.0), _NA, _FA, False)
    _ = _put(t3, ex, r3, _vals(Nb * _FB, UInt64(43), 1.0), Nb, _FB, False)
    _put_ids(t3, ex, r3, _dm_src())
    _put_ids(t3, ex, r3, _dm_dst())
    _put_ids(t3, ex, r3, _dm_batch())
    _ = _put(t3, ex, r3, _vals((_FA + _FB) * _H, UInt64(47), 0.6), _FA + _FB, _H, False)
    _ = _put(t3, ex, r3, _vals(_H * _H, UInt64(59), 0.6), _H, _H, False)
    _ = _put(t3, ex, r3, _vals((_FA + _H) * _H, UInt64(67), 0.6), _FA + _H, _H, False)
    _ = _put(t3, ex, r3, _vals(_H, UInt64(71), 0.2), 1, _H, False)
    var i3: List[Int] = [3, 0, GNN_READ_MEAN, 0, 0, 0, 0, 0, _B, 0, 0, 0, 0, 0, 0, 0, 0]
    var f3: List[Float32] = [Float32(0.0), Float32(100.0), Float32(0.0)]
    try:
        _ = gnn_session_op(t3, ex, OPS_GNN_DMPNN, r3.x, r3.iw, i3, f3)
        _fail("dmpnn accepted bond messages without rev")
    except e:
        _refused("no rev", String(e), "dmpnn: rev (each bond's reverse bond) is required")
        cases += 1
    t3.release(ex)
    # mesh_block: a weight count that is not 64 + 12 * steps, and gnn_msg_steps against the weights
    var t4 = Tape()
    var r4 = _Run()
    for _ in range(11 + 64 + 5):  # small-loop(fixture): eleven graph operands' slots, then too few weights
        _ = _put(t4, ex, r4, _vals(4, UInt64(5), 1.0), 2, 2, False)
    var i4: List[Int] = [GNN_ACT_SILU, -1]
    var f4: List[Float32] = [Float32(1.0e-5)]
    try:
        _ = gnn_session_op(t4, ex, OPS_GNN_MESH_BLOCK, r4.x, r4.iw, i4, f4)
        _fail("mesh_block accepted 69 weights")
    except e:
        _refused("weight count", String(e), "mesh_block: weights must hold 64 + 12 * processor_steps tensors")
        cases += 1
    t4.release(ex)
    var t5 = Tape()
    var r5 = _Run()
    for _ in range(11 + 64 + 12):  # small-loop(fixture): one processor step's weights
        _ = _put(t5, ex, r5, _vals(4, UInt64(5), 1.0), 2, 2, False)
    var i5: List[Int] = [GNN_ACT_SILU, 3]
    try:
        _ = gnn_session_op(t5, ex, OPS_GNN_MESH_BLOCK, r5.x, r5.iw, i5, f4)
        _fail("mesh_block accepted gnn_msg_steps 3 for one step's weights")
    except e:
        _refused("gnn_msg_steps", String(e), "mesh_block: gnn_msg_steps is 3 but the weights hold 1 processor steps")
        cases += 1
    t5.release(ex)
    _require(cases == 5, "refusals: " + String(cases) + " of 5 refused")
    var words: List[Float32] = [Float32(cases)]
    return words^


# ---------------------------------------------------------------- tests
# ---------------------------------------------------------------- kept edge indices (lane devices-gaps-b)
def _ec_step_words[E: Exec](
    mut ex: E, mut cache: GnnIndexCache, keys: List[Int], c: List[Float32],
) raises -> List[Float32]:
    """One nn_conv (sum, root and bias) training step on a fresh tape: the values, then every operand's gradient
    words. `keys` are the operands' GnnIndexCache keys (0: checked and laid out for this call)."""
    var nE = len(_ec_src())
    var tape = Tape()
    var run = _Run()
    var xt = _put(tape, ex, run, _vals(_EN * _EIN, UInt64(11), 1.0), _EN, _EIN, True)
    _put_ids(tape, ex, run, _ec_src())
    _put_ids(tape, ex, run, _ec_dst())
    var wt = _put(tape, ex, run, _vals(nE * _EIN * _EOUT, UInt64(23), 0.5), nE, _EIN * _EOUT, True)
    var rt = _put(tape, ex, run, _vals(_EIN * _EOUT, UInt64(29), 0.5), _EIN, _EOUT, True)
    var bt = _put(tape, ex, run, _vals(_EOUT, UInt64(31), 0.25), 1, _EOUT, True)
    var ints: List[Int] = [GNN_AGG_SUM, 1, 1, 0]
    var fs = List[Float32]()
    var y = gnn_session_op(tape, ex, OPS_GNN_NN_CONV, run.x, run.iw, ints, fs, cache, keys)
    var words = tape.values(ex, y)
    _backward(tape, ex, y, c)
    var grads = List[List[Float32]]()
    grads.append(tape.gradients(ex, xt))
    grads.append(tape.gradients(ex, wt))
    grads.append(tape.gradients(ex, rt))
    grads.append(tape.gradients(ex, bt))
    tape.release(ex)
    for t in range(4):  # small-loop(four operands)
        for i in range(len(grads[t])):  # small-loop(fixture)
            words.append(grads[t][i])
    return words^


def run_kept_index_case[E: Exec](mut ex: E) raises -> List[Float32]:
    """Two training steps over the same edge indices with a GnnIndexCache: the second step takes both indices from
    the cache (no check, no run build: the entries stay two, both laid out), and both steps' words equal the words
    of a step that checks and lays out its indices itself."""
    var c = _vals(_EN * _EOUT, UInt64(37), 1.0)
    var none = GnnIndexCache()
    var zero = List[Int](length=6, fill=0)
    var want = _ec_step_words(ex, none, zero, c)
    _require(len(none.addrs) == 0, "kept indices: a call without keys kept an index")
    var cache = GnnIndexCache()
    var keys: List[Int] = [0, 101, 102, 0, 0, 0]
    var first = _ec_step_words(ex, cache, keys, c)
    _require(len(cache.addrs) == 2 and cache.built[0] and cache.built[1],
             "kept indices: the first step did not keep both indices laid out")
    var b0 = cache.run_begins[0]
    var b1 = cache.run_begins[1]
    var second = _ec_step_words(ex, cache, keys, c)
    _require(len(cache.addrs) == 2 and cache.run_begins[0] == b0 and cache.run_begins[1] == b1,
             "kept indices: the second step rebuilt an index")
    same_words[DType.float32](want, first, "kept indices step 1 vs unkept")
    same_words[DType.float32](want, second, "kept indices step 2 vs unkept")
    var gone = List[Int]()
    cache.forget(101, gone)
    _require(len(cache.addrs) == 1 and len(gone) == 2, "kept indices: forget did not drop the src entry")
    cache.drain(gone)
    _require(len(cache.addrs) == 0 and len(gone) == 4, "kept indices: drain did not hand over every buffer")
    for i in range(len(gone)):  # small-loop(four kept buffers)
        ex.free(FP(unsafe_from_address=gone[i]))
    print("GNN_EDGE kept indices digest", _digest(second))
    return second^


comptime _UNITS = 10


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    """Units: 0-2 nn_conv (sum, mean, max), 3-4 dmpnn (bond, atom messages), 5 mesh_block, 6 dropout, 7 the
    refusals, 8 the kept edge indices, 9 dmpnn's batch_norm."""
    var t0 = perf_counter_ns()
    var words: List[Float32]
    if unit < 3:
        words = run_nn_conv_case(ex, unit)
    elif unit < 5:
        words = run_dmpnn_case(ex, unit == 4)
    elif unit == 5:
        words = run_mesh_case(ex)
    elif unit == 6:
        words = run_dropout_case(ex)
    elif unit == 7:
        words = run_refusals(ex)
    elif unit == 9:
        words = run_dmpnn_bn_case(ex)
    else:
        words = run_kept_index_case(ex)
    print("GNN_EDGE unit", unit, "seconds", Float64(perf_counter_ns() - t0) * 1.0e-9)
    return words^


def test_gnn_edge() raises:
    # Independent units: on the host column each runs on its own HostExec across host cores; the device column
    # then runs them in order on the one device and requires the host words.
    var failed = List[Int](length=_UNITS, fill=0)
    var host_words = List[List[Float32]](length=_UNITS, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp}:
        try:
            var host = HostExec()
            wp[unit] = _run_unit(host, unit)
        except error:
            print("FAIL GNN_EDGE unit", unit, error)
            fp[unit] = 1
    host_parallelize(task, _UNITS)
    for u in range(_UNITS):  # small-loop(_UNITS: failure flags)
        if failed[u] != 0:
            _fail("unit " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for unit in range(_UNITS):  # driver-loop: over the units on the one device
            var dev = DeviceExec()
            var dw = _run_unit(dev, unit)
            same_words[DType.float32](host_words[unit], dw, "unit " + String(unit) + " host vs device")
    _ = failed^
    _ = host_words^
    print("PASS GNN_EDGE units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
