# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The message-passing network's cells (lane nf-neural-ops, 2026-12-01, round 2): the edge network's per-edge
matrix products (PyG NNConv), the GRU update (torch.nn.GRU, gates r, z, n) and the Set2Set readout's LSTM
(torch.nn.LSTM, gates i, f, g, o) and attention. Element bodies called through neuralops/no_body.mojo
`no_step_point` by both columns; the matrix products around them are the family's linear steps. Every product is
the pinned multiply, every sum and product flushed, written in the order PyTorch's formulas write them;
sigmoid and tanh are the portable forms. No GPU import.
"""
from checks.numerics import ftz, identical_mul, identical_tanh, identical_sigmoid
from core.lse_line import lse_line_max, lse_softmax_from_max
from neuralops.no_fold import NoFold

comptime CPtr = MutPointer[Float32, MutAnyOrigin]
comptime CIPtr = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _m(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def _one_minus(a: Float32) -> Float32:
    return ftz(Float32(1) - a)


# ---------------------------------------------------------------- NNConv (the edge network)


@always_inline
def edge_matvec_point(i: Int, h: CPtr, a: CPtr, m: CPtr, edges: CIPtr, width: Int):
    """m[e, o] = sum_k h[src_e, k] A_e[k, o] (A_e = row e of the edge network's output, (width, width) row-major,
    PyG NNConv's `x_j @ weight`), k in order, the contract fold."""
    var e = i // width
    var o = i - e * width
    var j = Int(edges[unsafe_offset=e])
    var fold = NoFold(width)
    for k in range(width):  # the input channels, in order
        fold.push_mul_add(h[unsafe_offset=j * width + k], a[unsafe_offset=e * width * width + k * width + o])
    m[unsafe_offset=i] = fold.result()


@always_inline
def edge_matvec_t_point(i: Int, a: CPtr, g: CPtr, v: CPtr, width: Int):
    """v[e, k] = sum_o A_e[k, o] g[e, o], o in order: the message's gradient carried back to its source row."""
    var e = i // width
    var k = i - e * width
    var fold = NoFold(width)
    for o in range(width):  # the output channels, in order
        fold.push_mul_add(a[unsafe_offset=e * width * width + k * width + o], g[unsafe_offset=e * width + o])
    v[unsafe_offset=i] = fold.result()


@always_inline
def edge_outer_point(i: Int, h: CPtr, g: CPtr, da: CPtr, edges: CIPtr, width: Int, acc: Int):
    """dA_e[k, o] (+)= h[src_e, k] g[e, o] (one product, flushed; with `acc` added to the word already there)."""
    var ww = width * width
    var e = i // ww
    var r = i - e * ww
    var k = r // width
    var o = r - k * width
    var v = _m(ftz(h[unsafe_offset=Int(edges[unsafe_offset=e]) * width + k]), ftz(g[unsafe_offset=e * width + o]))
    if acc != 0:
        v = ftz(da[unsafe_offset=i] + v)
    da[unsafe_offset=i] = v


# ---------------------------------------------------------------- the GRU update (torch.nn.GRU, one step)


@always_inline
def gru_gate_point(i: Int, gi: CPtr, gh: CPtr, hnew: CPtr, save: CPtr, hprev: CPtr, width: Int):
    """r = sigmoid(gi_r + gh_r), z = sigmoid(gi_z + gh_z), n = tanh(gi_n + r gh_n), h' = (1 - z) n + z h (gi and
    gh carry their biases); `save` keeps (r, z, n, gh_n) per unit for the backward."""
    var a = i // width
    var u = i - a * width
    var b3 = a * 3 * width
    var r = identical_sigmoid(ftz(gi[unsafe_offset=b3 + u] + gh[unsafe_offset=b3 + u]))
    var z = identical_sigmoid(ftz(gi[unsafe_offset=b3 + width + u] + gh[unsafe_offset=b3 + width + u]))
    var ghn = gh[unsafe_offset=b3 + 2 * width + u]
    var n = identical_tanh(ftz(gi[unsafe_offset=b3 + 2 * width + u] + _m(r, ghn)))
    hnew[unsafe_offset=i] = ftz(_m(_one_minus(z), n) + _m(z, hprev[unsafe_offset=i]))
    var b4 = a * 4 * width
    save[unsafe_offset=b4 + u] = r
    save[unsafe_offset=b4 + width + u] = z
    save[unsafe_offset=b4 + 2 * width + u] = n
    save[unsafe_offset=b4 + 3 * width + u] = ghn


@always_inline
def gru_gate_back_point(i: Int, dh: CPtr, save: CPtr, hprev: CPtr, dgi: CPtr, dhd: CPtr, width: Int):
    """The step's backward: dgi = the pre-activation gradients (r, z, n), dhd = dh' z (the direct path)."""
    var a = i // width
    var u = i - a * width
    var b4 = a * 4 * width
    var r = save[unsafe_offset=b4 + u]
    var z = save[unsafe_offset=b4 + width + u]
    var n = save[unsafe_offset=b4 + 2 * width + u]
    var ghn = save[unsafe_offset=b4 + 3 * width + u]
    var g = dh[unsafe_offset=i]
    var dz = _m(g, ftz(hprev[unsafe_offset=i] - n))
    var dn = _m(g, _one_minus(z))
    var dpre_n = _m(dn, _one_minus(_m(n, n)))
    var dr = _m(dpre_n, ghn)
    var b3 = a * 3 * width
    dgi[unsafe_offset=b3 + u] = _m(_m(dr, r), _one_minus(r))
    dgi[unsafe_offset=b3 + width + u] = _m(_m(dz, z), _one_minus(z))
    dgi[unsafe_offset=b3 + 2 * width + u] = dpre_n
    dhd[unsafe_offset=i] = _m(g, z)


@always_inline
def gru_dgh_point(i: Int, dgi: CPtr, save: CPtr, dgh: CPtr, width: Int):
    """dgh = dgi for the r and z gates, dgi_n r for the n gate (gh_n enters through r gh_n)."""
    var w3 = 3 * width
    var a = i // w3
    var c = i - a * w3
    if c < 2 * width:
        dgh[unsafe_offset=i] = dgi[unsafe_offset=i]
    else:
        dgh[unsafe_offset=i] = _m(dgi[unsafe_offset=i], save[unsafe_offset=a * 4 * width + (c - 2 * width)])


# ---------------------------------------------------------------- the LSTM step (torch.nn.LSTM, Set2Set's cell)


@always_inline
def lstm_gate_point(i: Int, gates: CPtr, cprev: CPtr, cnew: CPtr, hnew: CPtr, save: CPtr, width: Int):
    """i, f, g, o = sigmoid, sigmoid, tanh, sigmoid of the gate rows; c' = f c + i g; h' = o tanh(c'); `save` keeps
    (i, f, g, o, tanh c') per unit."""
    var a = i // width
    var u = i - a * width
    var b4 = a * 4 * width
    var ig = identical_sigmoid(gates[unsafe_offset=b4 + u])
    var fg = identical_sigmoid(gates[unsafe_offset=b4 + width + u])
    var gg = identical_tanh(gates[unsafe_offset=b4 + 2 * width + u])
    var og = identical_sigmoid(gates[unsafe_offset=b4 + 3 * width + u])
    var c = ftz(_m(fg, cprev[unsafe_offset=i]) + _m(ig, gg))
    var tc = identical_tanh(c)
    cnew[unsafe_offset=i] = c
    hnew[unsafe_offset=i] = _m(og, tc)
    var b5 = a * 5 * width
    save[unsafe_offset=b5 + u] = ig
    save[unsafe_offset=b5 + width + u] = fg
    save[unsafe_offset=b5 + 2 * width + u] = gg
    save[unsafe_offset=b5 + 3 * width + u] = og
    save[unsafe_offset=b5 + 4 * width + u] = tc


@always_inline
def lstm_dc_point(i: Int, dh: CPtr, dc_next: CPtr, dct: CPtr, save: CPtr, width: Int):
    """The cell state's whole gradient: dc_next + dh o (1 - tanh(c')^2)."""
    var a = i // width
    var u = i - a * width
    var b5 = a * 5 * width
    var og = save[unsafe_offset=b5 + 3 * width + u]
    var tc = save[unsafe_offset=b5 + 4 * width + u]
    dct[unsafe_offset=i] = ftz(dc_next[unsafe_offset=i] + _m(_m(dh[unsafe_offset=i], og), _one_minus(_m(tc, tc))))


@always_inline
def lstm_gate_back_point(i: Int, dh: CPtr, dct: CPtr, dgates: CPtr, save: CPtr, cprev: CPtr, width: Int):
    """The gate rows' pre-activation gradients (i, f, g, o)."""
    var a = i // width
    var u = i - a * width
    var b5 = a * 5 * width
    var ig = save[unsafe_offset=b5 + u]
    var fg = save[unsafe_offset=b5 + width + u]
    var gg = save[unsafe_offset=b5 + 2 * width + u]
    var og = save[unsafe_offset=b5 + 3 * width + u]
    var tc = save[unsafe_offset=b5 + 4 * width + u]
    var dc = dct[unsafe_offset=i]
    var b4 = a * 4 * width
    dgates[unsafe_offset=b4 + u] = _m(_m(_m(dc, gg), ig), _one_minus(ig))
    dgates[unsafe_offset=b4 + width + u] = _m(_m(_m(dc, cprev[unsafe_offset=i]), fg), _one_minus(fg))
    dgates[unsafe_offset=b4 + 2 * width + u] = _m(_m(dc, ig), _one_minus(_m(gg, gg)))
    dgates[unsafe_offset=b4 + 3 * width + u] = _m(_m(_m(dh[unsafe_offset=i], tc), og), _one_minus(og))


@always_inline
def gate_mul_point(i: Int, x: CPtr, save: CPtr, y: CPtr, width: Int, slot: Int, slots: Int):
    """y = x times gate `slot` of a saved block of `slots` gates per row (the LSTM's dc_prev = dc f)."""
    var a = i // width
    var u = i - a * width
    y[unsafe_offset=i] = _m(x[unsafe_offset=i], save[unsafe_offset=a * slots * width + slot * width + u])


# ---------------------------------------------------------------- Set2Set's attention (PyG Set2Set)


@always_inline
def node_dot_point(a: Int, x: CPtr, q: CPtr, d: CPtr, mol_of: CIPtr, width: Int):
    """d[a] = sum_f x[a, f] q[mol(a), f], f in order."""
    var m = Int(mol_of[unsafe_offset=a])
    var fold = NoFold(width)
    for f in range(width):  # the channels, in order
        fold.push_mul_add(x[unsafe_offset=a * width + f], q[unsafe_offset=m * width + f])
    d[unsafe_offset=a] = fold.result()


@always_inline
def mol_softmax_point(m: Int, e: CPtr, alpha: CPtr, mol_csr: CIPtr):
    """The softmax of molecule m's atom scores (PyG's softmax(e, batch)): the one body (core/lse_line.mojo) over its
    atoms, a contiguous line of e and alpha."""
    var lo = Int(mol_csr[unsafe_offset=m])
    var n = Int(mol_csr[unsafe_offset=m + 1]) - lo
    if n <= 0:
        return
    lse_softmax_from_max(e, alpha, lo, 1, n, lse_line_max(e, lo, 1, n))


@always_inline
def mol_softmax_back_point(m: Int, alpha: CPtr, da: CPtr, de: CPtr, mol_csr: CIPtr):
    """de = alpha (da - sum alpha da) over molecule m's atoms (the sum in atom order)."""
    var lo = Int(mol_csr[unsafe_offset=m])
    var hi = Int(mol_csr[unsafe_offset=m + 1])
    var fold = NoFold(hi - lo)
    for a in range(lo, hi):  # the molecule's atoms, in order
        fold.push(_m(alpha[unsafe_offset=a], da[unsafe_offset=a]))
    var t = fold.result()
    for a in range(lo, hi):  # each atom writes its own word
        de[unsafe_offset=a] = _m(alpha[unsafe_offset=a], ftz(da[unsafe_offset=a] - t))


@always_inline
def node_scale_gather_point(i: Int, c: CPtr, v: CPtr, y: CPtr, mol_of: CIPtr, width: Int, acc: Int):
    """y[a, f] (+)= c[a] v[mol(a), f]."""
    var a = i // width
    var f = i - a * width
    var t = _m(c[unsafe_offset=a], v[unsafe_offset=Int(mol_of[unsafe_offset=a]) * width + f])
    if acc != 0:
        t = ftz(y[unsafe_offset=i] + t)
    y[unsafe_offset=i] = t
