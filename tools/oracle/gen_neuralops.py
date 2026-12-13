#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the graph layers and neural operators of `mojolearn.neuralops` (gcn_conv, sage_conv, gat_conv,
gin_conv, spectral_conv1d, spectral_conv2d, deeponet and their *_backward; lane oracle-G6, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_neuralops.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/neuralops/ differ from what it would write (exit
1 when any does); with --write it rewrites them.

References. PyTorch Geometric, neuraloperator and DeepXDE are not in the oracle environment, so each layer is the
documented formula of the module it follows (PyG GCNConv with gcn_norm / add_remaining_self_loops, SAGEConv mean
aggregation with root weight, GATConv without dropout with remove + add self loops, GINConv with Sequential(Linear,
ReLU, Linear); neuraloperator SpectralConv's rfft / truncated mode product / irfft; DeepXDE's unstacked DeepONet),
written in torch float64 here, and every backward is torch autograd of that forward against the given output
gradient. Inputs are the float32 words the door admits.

Words (the door's arguments, bindings/neuralops_door.mojo): `op` the door operation (GCN, GCN_BACKWARD, SAGE, ...);
graphs: N nodes, E edges, FIN, FOUT, HIDDEN, HEADS, WIDTH, CONCAT, HAS_BIAS, HAS_EW, IMPROVED, ADD_SELF_LOOPS,
NORMALIZE, float EPS, float SLOPE; the edge list is input slot 0 as float32 words (sources then targets, exact small
integers). Spectral: B CIN COUT NPTS MODES (2-D: H W M1 M2). DeepONet: B P, ACT (0 relu, 1 tanh), NB / NT the layer
counts, BD<l> / TD<l> the widths, float BIAS. Input and output slot orders per operation are in
checks/native_tests/oracle_neuralops.mojo, the check that reads them.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "neuralops"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_neuralops.py --write"
TORCH = f"torch {torch.__version__.split('+')[0]} float64"


def fx(name, module, call):
    return Fixture(FAMILY, "mojolearn.neuralops." + name,
                   f"{module}'s documented formula in {TORCH} (the library is not in the oracle environment); the "
                   f"backward is torch autograd of that forward", call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def T(a, grad=True):
    return torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.float64, requires_grad=grad)


def words(c, **kw):
    for k, v in kw.items():
        c.word(k, int(v))


def out(c, t, rtol, atol):
    c.output(t.detach().numpy() if torch.is_tensor(t) else np.asarray(t), 0, rtol, atol)


# ------------------------------------------------------------------------------------------------- graphs


def graph(r, n, e, self_loop=False, dup=False, isolated=True):
    """A random edge list; node n-1 isolated when `isolated`; optionally one existing self loop and one repeat."""
    span = n - 1 if isolated else n
    src = list(r.integers(0, span, size=e))
    dst = list(r.integers(0, span, size=e))
    for i in range(e):
        if src[i] == dst[i]:
            dst[i] = (dst[i] + 1) % span
    if self_loop:
        src.append(1)
        dst.append(1)
    if dup:
        src.append(src[0])
        dst.append(dst[0])
    return np.array(src), np.array(dst)


def scatter(vals, idx, n):
    out_ = torch.zeros((n,) + tuple(vals.shape[1:]), dtype=torch.float64)
    return out_.index_add(0, torch.as_tensor(idx), vals)


def gcn_ref(x, src, dst, w, b, ew, improved, add_loops, normalize):
    n = x.shape[0]
    ewt = torch.ones(len(src), dtype=torch.float64) if ew is None else torch.as_tensor(f32(ew))
    s, d = list(src), list(dst)
    wts = ewt
    if normalize and add_loops:
        # add_remaining_self_loops: a node with no self loop gets one of weight fill; an existing loop keeps its own
        has = set(i for i, j in zip(s, d) if i == j)
        extra = [i for i in range(n) if i not in has]
        s = s + extra
        d = d + extra
        wts = torch.cat([wts, torch.full((len(extra),), 2.0 if improved else 1.0, dtype=torch.float64)])
    s_t, d_t = torch.as_tensor(s), torch.as_tensor(d)
    if normalize:
        deg = torch.zeros(n, dtype=torch.float64).index_add(0, d_t, wts)
        dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
        coef = dinv[s_t] * wts * dinv[d_t]
    else:
        coef = wts
    z = x @ w.T
    y = scatter(coef[:, None] * z[s_t], d_t, n)
    return y + b if b is not None else y


def gen_gcn(backward):
    name = "gcn_conv_backward" if backward else "gcn_conv"
    f = fx(name, "PyTorch Geometric GCNConv (gcn_norm, add_remaining_self_loops)", f"mojolearn.neuralops.{name}(...)")
    r = rng(name)

    def case(cname, n, e, fin, fout, bias=True, ew=False, improved=False, add_loops=True, normalize=True,
             self_loop=False, dup=False):
        src, dst = graph(r, n, e, self_loop, dup)
        x = f32(r.normal(size=(n, fin)))
        w = f32(r.normal(size=(fout, fin)) / np.sqrt(fin))
        b = f32(r.normal(size=fout))
        ewv = f32(r.uniform(0.5, 2.0, size=len(src))) if ew else np.ones(len(src))
        c = f.case(cname)
        c.items(n).op("GCN_BACKWARD" if backward else "GCN")
        words(c, N=n, E=len(src), FIN=fin, FOUT=fout, HAS_BIAS=bias, HAS_EW=ew, IMPROVED=improved,
              ADD_SELF_LOOPS=add_loops, NORMALIZE=normalize)
        c.input(np.concatenate([src, dst]), 0).input(x, 0).input(w, 0).input(b, 0).input(ewv, 0)
        xt, wt, bt = T(x), T(w), T(b)
        y = gcn_ref(xt, src, dst, wt, bt if bias else None, ewv if ew else None, improved, add_loops, normalize)
        if not backward:
            out(c, y, 2e-5, 2e-5)
        else:
            g = f32(r.normal(size=(n, fout)))
            c.input(g, 0)
            y.backward(torch.as_tensor(g))
            out(c, xt.grad, 2e-5, 5e-5)
            out(c, wt.grad, 2e-5, 5e-5)
            if bias:
                out(c, bt.grad, 2e-5, 5e-5)
        c.why("float32 neighbourhood sums of a few unit-scale terms against float64: 2e-5 relative, a few 1e-5 "
              "absolute (the gradients sum over every node)")

    case("random", 7, 14, 5, 3)
    case("edge_weight", 7, 14, 5, 3, ew=True)
    case("improved", 6, 10, 4, 2, improved=True)
    case("existing_self_loop_dup", 6, 9, 4, 3, self_loop=True, dup=True, ew=True)
    case("no_normalize", 6, 10, 3, 2, normalize=False, ew=True)
    case("no_self_loops", 6, 10, 3, 2, add_loops=False)
    case("no_bias", 5, 8, 3, 4, bias=False)
    return f


def sage_ref(x, src, dst, wl, bl, wr):
    n = x.shape[0]
    s, d = torch.as_tensor(src), torch.as_tensor(dst)
    cnt = torch.zeros(n, dtype=torch.float64).index_add(0, d, torch.ones(len(src), dtype=torch.float64))
    mean = scatter(x[s], d, n) / torch.clamp(cnt, min=1.0)[:, None]
    y = mean @ wl.T + x @ wr.T
    return y + bl if bl is not None else y


def gen_sage(backward):
    name = "sage_conv_backward" if backward else "sage_conv"
    f = fx(name, "PyTorch Geometric SAGEConv (aggr='mean', root_weight=True)", f"mojolearn.neuralops.{name}(...)")
    r = rng(name)

    def case(cname, n, e, fin, fout, bias=True, dup=False):
        src, dst = graph(r, n, e, dup=dup)
        x, wl, wr, bl = (f32(r.normal(size=s)) for s in ((n, fin), (fout, fin), (fout, fin), (fout,)))
        c = f.case(cname)
        c.items(n).op("SAGE_BACKWARD" if backward else "SAGE")
        words(c, N=n, E=len(src), FIN=fin, FOUT=fout, HAS_BIAS=bias)
        c.input(np.concatenate([src, dst]), 0).input(x, 0).input(wl, 0).input(bl, 0).input(wr, 0)
        xt, wlt, wrt, blt = T(x), T(wl), T(wr), T(bl)
        y = sage_ref(xt, src, dst, wlt, blt if bias else None, wrt)
        if not backward:
            out(c, y, 2e-5, 2e-5)
        else:
            g = f32(r.normal(size=(n, fout)))
            c.input(g, 0)
            y.backward(torch.as_tensor(g))
            out(c, xt.grad, 2e-5, 5e-5)
            out(c, wlt.grad, 2e-5, 5e-5)
            if bias:
                out(c, blt.grad, 2e-5, 5e-5)
            out(c, wrt.grad, 2e-5, 5e-5)
        c.why("float32 means and products against float64; an isolated node aggregates zeros (PyG's mean of no "
              "message)")

    case("random_isolated", 7, 12, 4, 3)
    case("duplicate_edge", 6, 9, 3, 2, dup=True)
    case("no_bias", 6, 9, 3, 2, bias=False)
    return f


def gin_ref(x, src, dst, w1, b1, w2, b2, eps):
    n = x.shape[0]
    h = (1.0 + eps) * x + scatter(x[torch.as_tensor(src)], torch.as_tensor(dst), n)
    return torch.relu(h @ w1.T + b1) @ w2.T + b2


def gen_gin(backward):
    name = "gin_conv_backward" if backward else "gin_conv"
    f = fx(name, "PyTorch Geometric GINConv with nn = Sequential(Linear, ReLU, Linear)",
           f"mojolearn.neuralops.{name}(...)")
    r = rng(name)

    def case(cname, n, e, fin, hidden, fout, eps):
        src, dst = graph(r, n, e, dup=True)
        x = f32(r.normal(size=(n, fin)))
        w1 = f32(r.normal(size=(hidden, fin)) / np.sqrt(fin))
        b1 = f32(r.normal(size=hidden) * 0.3)
        w2 = f32(r.normal(size=(fout, hidden)) / np.sqrt(hidden))
        b2 = f32(r.normal(size=fout))
        c = f.case(cname)
        c.items(n).op("GIN_BACKWARD" if backward else "GIN")
        words(c, N=n, E=len(src), FIN=fin, HIDDEN=hidden, FOUT=fout)
        c.float("EPS", eps)
        c.input(np.concatenate([src, dst]), 0).input(x, 0).input(w1, 0).input(b1, 0).input(w2, 0).input(b2, 0)
        xt, w1t, b1t, w2t, b2t = T(x), T(w1), T(b1), T(w2), T(b2)
        y = gin_ref(xt, src, dst, w1t, b1t, w2t, b2t, eps)
        if not backward:
            out(c, y, 2e-5, 3e-5)
        else:
            g = f32(r.normal(size=(n, fout)))
            c.input(g, 0)
            y.backward(torch.as_tensor(g))
            for t in (xt, w1t, b1t, w2t, b2t):
                out(c, t.grad, 2e-5, 1e-4)
        c.why("float32 sums and two float32 linear layers against float64; (1 + eps) is one float32 rounding "
              "(6e-8 relative), inside the band; a hidden unit at exactly 0 is not drawn")

    case("eps0", 7, 12, 4, 6, 3, 0.0)
    case("eps_0_3", 7, 12, 4, 5, 2, 0.3)
    case("eps_negative", 6, 9, 3, 4, 3, -0.4)
    return f


def gat_ref(x, src, dst, w, a_s, a_d, b, heads, width, concat, slope, add_loops):
    n = x.shape[0]
    s, d = list(src), list(dst)
    if add_loops:
        keep = [k for k in range(len(s)) if s[k] != d[k]]
        s = [s[k] for k in keep] + list(range(n))
        d = [d[k] for k in keep] + list(range(n))
    s_t, d_t = torch.as_tensor(s), torch.as_tensor(d)
    z = (x @ w.T).view(n, heads, width)
    es = (z * a_s.view(1, heads, width)).sum(-1)
    ed = (z * a_d.view(1, heads, width)).sum(-1)
    e = torch.nn.functional.leaky_relu(es[s_t] + ed[d_t], slope)
    # softmax over each target's incoming edges (PyG's softmax subtracts the per-target max)
    mx = torch.full((n, heads), -1e300, dtype=torch.float64).index_reduce(0, d_t, e, "amax", include_self=True)
    ex = torch.exp(e - mx.detach()[d_t])
    den = torch.zeros((n, heads), dtype=torch.float64).index_add(0, d_t, ex)
    alpha = ex / den[d_t]
    y = scatter(alpha[:, :, None] * z[s_t], d_t, n)
    y = y.reshape(n, heads * width) if concat else y.mean(1)
    return y + b if b is not None else y


def gen_gat(backward):
    name = "gat_conv_backward" if backward else "gat_conv"
    f = fx(name, "PyTorch Geometric GATConv (dropout 0; remove_self_loops then add_self_loops)",
           f"mojolearn.neuralops.{name}(...)")
    r = rng(name)

    def case(cname, n, e, fin, heads, width, concat=True, slope=0.2, add_loops=True, bias=True, self_loop=False):
        src, dst = graph(r, n, e, self_loop=self_loop, dup=True, isolated=not add_loops)
        x = f32(r.normal(size=(n, fin)))
        w = f32(r.normal(size=(heads * width, fin)) / np.sqrt(fin))
        a_s = f32(r.normal(size=heads * width))
        a_d = f32(r.normal(size=heads * width))
        ow = heads * width if concat else width
        b = f32(r.normal(size=ow))
        c = f.case(cname)
        c.items(n).op("GAT_BACKWARD" if backward else "GAT")
        words(c, N=n, E=len(src), FIN=fin, HEADS=heads, WIDTH=width, CONCAT=concat, HAS_BIAS=bias,
              ADD_SELF_LOOPS=add_loops)
        c.float("SLOPE", slope)
        c.input(np.concatenate([src, dst]), 0).input(x, 0).input(w, 0).input(a_s, 0).input(a_d, 0).input(b, 0)
        xt, wt, ast, adt, bt = T(x), T(w), T(a_s), T(a_d), T(b)
        y = gat_ref(xt, src, dst, wt, ast, adt, bt if bias else None, heads, width, concat, slope, add_loops)
        if not backward:
            out(c, y, 5e-5, 5e-5)
        else:
            g = f32(r.normal(size=(n, ow)))
            c.input(g, 0)
            y.backward(torch.as_tensor(g))
            for t in (xt, wt, ast, adt):
                out(c, t.grad, 5e-5, 2e-4)
            if bias:
                out(c, bt.grad, 5e-5, 2e-4)
        c.why("float32 scores, exponentials and softmax weights against float64: 5e-5 relative; the gradients pass "
              "through the softmax's Jacobian, a 2e-4 absolute band")

    case("one_head", 7, 14, 4, 1, 3)
    case("heads_concat", 7, 14, 4, 2, 3)
    case("heads_mean", 7, 14, 4, 3, 2, concat=False)
    case("existing_self_loop", 6, 10, 3, 2, 2, self_loop=True, slope=0.1)
    case("no_self_loops_isolated", 6, 10, 3, 2, 2, add_loops=False)
    case("no_bias", 5, 8, 3, 1, 4, bias=False)
    return f


# ------------------------------------------------------------------------------------------------- operators


def spec1_ref(x, w, n):
    modes = w.shape[2]
    X = torch.fft.rfft(x, dim=-1)
    wc = torch.complex(w[..., 0], w[..., 1])
    o = torch.zeros(x.shape[0], w.shape[1], n // 2 + 1, dtype=torch.complex128)
    o[:, :, :modes] = torch.einsum("bik,iok->bok", X[:, :, :modes], wc)
    return torch.fft.irfft(o, n=n, dim=-1)


def gen_spectral1d(backward):
    name = "spectral_conv1d_backward" if backward else "spectral_conv1d"
    f = fx(name, "neuraloperator SpectralConv (1-D: rfft, the lowest modes mixed by a complex weight, irfft)",
           f"mojolearn.neuralops.{name}(...)")
    r = rng(name)

    def case(cname, b, cin, cout, n, modes):
        x = f32(r.normal(size=(b, cin, n)))
        w = f32(r.normal(size=(cin, cout, modes, 2)) / cin)
        c = f.case(cname)
        c.items(b).op("SPECTRAL_BACKWARD" if backward else "SPECTRAL")
        words(c, B=b, CIN=cin, COUT=cout, NPTS=n, MODES=modes)
        c.input(x, 0).input(w, 0)
        xt, wt = T(x), T(w)
        y = spec1_ref(xt, wt, n)
        if not backward:
            out(c, y, 1e-4, 1e-5 * n)
        else:
            g = f32(r.normal(size=(b, cout, n)))
            c.input(g, 0)
            y.backward(torch.as_tensor(g))
            out(c, xt.grad, 1e-4, 1e-5 * n)
            out(c, wt.grad, 1e-4, 1e-5 * n * b)
        c.why("float32 DFTs of n points against float64 FFTs: the rounding grows with the n-term sums, so the "
              "absolute band is 1e-5 n (times the batch for the weight gradient)")

    case("random", 2, 3, 2, 16, 5)
    case("all_modes", 2, 2, 3, 12, 6)
    case("odd_points", 1, 2, 2, 15, 4)
    case("one_mode_dc", 2, 1, 1, 8, 1)
    return f


def spec2_ref(x, w, h, wd):
    m1, m2 = w.shape[2] // 2, w.shape[3]
    X = torch.fft.rfft2(x)
    wc = torch.complex(w[..., 0], w[..., 1])
    o = torch.zeros(x.shape[0], w.shape[1], h, wd // 2 + 1, dtype=torch.complex128)
    o[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", X[:, :, :m1, :m2], wc[:, :, :m1])
    o[:, :, h - m1:, :m2] = torch.einsum("bixy,ioxy->boxy", X[:, :, h - m1:, :m2], wc[:, :, m1:])
    return torch.fft.irfft2(o, s=(h, wd))


def gen_spectral2d(backward):
    name = "spectral_conv2d_backward" if backward else "spectral_conv2d"
    f = fx(name, "neuraloperator SpectralConv (2-D, n_modes=(modes1, modes2); FNO2d's weights1 / weights2)",
           f"mojolearn.neuralops.{name}(...)")
    r = rng(name)

    def case(cname, b, cin, cout, h, wd, m1, m2):
        x = f32(r.normal(size=(b, cin, h, wd)))
        w = f32(r.normal(size=(cin, cout, 2 * m1, m2, 2)) / cin)
        c = f.case(cname)
        c.items(b).op("SPECTRAL2D_BACKWARD" if backward else "SPECTRAL2D")
        words(c, B=b, CIN=cin, COUT=cout, H=h, W=wd, M1=m1, M2=m2)
        c.input(x, 0).input(w, 0)
        xt, wt = T(x), T(w)
        y = spec2_ref(xt, wt, h, wd)
        size = h * wd
        if not backward:
            out(c, y, 1e-4, 2e-6 * size)
        else:
            g = f32(r.normal(size=(b, cout, h, wd)))
            c.input(g, 0)
            y.backward(torch.as_tensor(g))
            out(c, xt.grad, 1e-4, 2e-6 * size)
            out(c, wt.grad, 1e-4, 2e-6 * size * b)
        c.why("float32 2-D DFTs of H W points against float64 FFTs: an absolute band of 2e-6 H W")

    case("random", 2, 2, 3, 8, 10, 2, 3)
    case("square", 1, 3, 2, 8, 8, 4, 4)
    case("odd_width", 2, 1, 2, 6, 9, 3, 2)
    return f


def deeponet_ref(u, yq, bws, bbs, tws, tbs, bias, act):
    a = torch.relu if act == 0 else torch.tanh
    h = u
    for k, (w, b) in enumerate(zip(bws, bbs)):
        h = h @ w.T + b
        if k < len(bws) - 1:
            h = a(h)
    t = yq
    for w, b in zip(tws, tbs):
        t = a(t @ w.T + b)
    return h @ t.T + bias


def gen_deeponet(backward):
    name = "deeponet_backward" if backward else "deeponet"
    f = fx(name, "DeepXDE DeepONet (unstacked; the branch's last layer linear, every trunk layer activated)",
           f"mojolearn.neuralops.{name}(...)")
    r = rng(name)

    def case(cname, batch, points, bdims, tdims, act, bias):
        u = f32(r.normal(size=(batch, bdims[0])))
        yq = f32(r.uniform(-1, 1, size=(points, tdims[0])))
        bws = [f32(r.normal(size=(bdims[k + 1], bdims[k])) / np.sqrt(bdims[k])) for k in range(len(bdims) - 1)]
        bbs = [f32(r.normal(size=bdims[k + 1]) * 0.2) for k in range(len(bdims) - 1)]
        tws = [f32(r.normal(size=(tdims[k + 1], tdims[k])) / np.sqrt(tdims[k])) for k in range(len(tdims) - 1)]
        tbs = [f32(r.normal(size=tdims[k + 1]) * 0.2) for k in range(len(tdims) - 1)]
        c = f.case(cname)
        c.items(batch).op("DEEPONET_BACKWARD" if backward else "DEEPONET")
        words(c, B=batch, P=points, ACT=act, NB=len(bws), NT=len(tws))
        for k, v in enumerate(bdims):
            c.word(f"BD{k}", v)
        for k, v in enumerate(tdims):
            c.word(f"TD{k}", v)
        c.float("BIAS", bias)
        c.input(u, 0).input(yq, 0)
        for a in bws + bbs + tws + tbs:
            c.input(a, 0)
        ut, yt = T(u), T(yq)
        bwt, bbt, twt, tbt = ([T(a) for a in group] for group in (bws, bbs, tws, tbs))
        bt = T(np.float32(bias))
        y = deeponet_ref(ut, yt, bwt, bbt, twt, tbt, bt, act)
        if not backward:
            out(c, y, 5e-5, 5e-5)
        else:
            g = f32(r.normal(size=(batch, points)))
            c.input(g, 0)
            y.backward(torch.as_tensor(g))
            for t in bwt + bbt + twt + tbt:
                out(c, t.grad, 5e-5, 2e-4)
            out(c, bt.grad.reshape(1), 5e-5, 2e-4)
        c.why("float32 layers and the branch-trunk dot product against float64; the gradients sum over batch and "
              "points, a 2e-4 absolute band")

    case("relu_two_layers", 3, 5, [6, 8, 4], [2, 8, 4], 0, 0.3)
    case("tanh_deeper", 2, 4, [5, 6, 6, 3], [1, 5, 3], 1, -0.2)
    case("one_layer_each", 4, 3, [3, 2], [2, 2], 1, 0.0)
    return f


BUILDERS = [(gen_gcn, False), (gen_gcn, True), (gen_sage, False), (gen_sage, True), (gen_gat, False),
            (gen_gat, True), (gen_gin, False), (gen_gin, True), (gen_spectral1d, False), (gen_spectral1d, True),
            (gen_spectral2d, False), (gen_spectral2d, True), (gen_deeponet, False), (gen_deeponet, True)]


def build(unit):
    torch.set_num_threads(1)
    fn, back = unit
    return fn(back)


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
