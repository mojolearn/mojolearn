# SPDX-License-Identifier: Apache-2.0
"""mojolearn.neuralops at the Python API boundary (lane nf-neural-ops, 2026-12-01): what each layer admits, refuses
and returns, with oracles derived here (a dense float64 evaluation of each layer's definition on a small graph, the
bilinear identities of the backward functions). The kernels' own numerical checks are native
(neuralops/checks/no_suite.mojo)."""
import types

import numpy as np
import pytest

from mojolearn import neuralops

EI = np.array([[0, 1, 2, 3, 3, 0], [1, 2, 3, 0, 1, 0]])  # a ring, a chord and a self loop on node 0; node 4 alone


def _a(r):
    a = np.asarray(r)
    assert a.dtype == np.float32, a.dtype
    return a


def _rng(seed=0):
    return np.random.default_rng(seed)


def _x(n=5, f=6, seed=0):
    return _rng(seed).standard_normal((n, f)).astype(np.float32)


def _w(o, i, seed=1):
    return (0.5 * _rng(seed).standard_normal((o, i))).astype(np.float32)


def _gcn_dense(x, w, b, n, improved=False):
    """PyG GCNConv by its definition: add_remaining_self_loops, symmetric normalisation."""
    a = np.zeros((n, n))
    for s, t in EI.T:  # glue (test oracle): the edges
        if s != t:
            a[t, s] += 1.0
    for i in range(n):  # glue (test oracle): one loop per node, the existing one's weight 1
        a[i, i] = 2.0 if improved and not (i == 0) else 1.0
    d = a.sum(axis=1)
    dis = np.where(d > 0, d ** -0.5, 0.0)
    return (dis[:, None] * a * dis[None, :]) @ (x.astype(np.float64) @ w.T.astype(np.float64)) + b


def test_gcn_without_normalize_adds_no_loops():
    """PyG: the self loops belong to gcn_norm; normalize=False propagates the raw edges."""
    x, w = _x(), _w(3, 6)
    got = _a(neuralops.gcn_conv(x, EI, w, normalize=False))
    z = x.astype(np.float64) @ w.T
    want = np.zeros_like(z)
    for s, t in EI.T:  # glue (test oracle): the edges as given
        want[t] += z[s]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_gcn_conv_is_the_normalised_propagation():
    x, w, b = _x(), _w(3, 6), np.float32([0.1, -0.2, 0.3])
    got = _a(neuralops.gcn_conv(x, EI, w, b))
    assert got.shape == (5, 3)
    np.testing.assert_allclose(got, _gcn_dense(x, w, b, 5), rtol=1e-5, atol=1e-5)


def test_gcn_conv_backward_shapes_and_identity():
    x, w = _x(), _w(3, 6)
    g = _rng(3).standard_normal((5, 3)).astype(np.float32)
    y = _a(neuralops.gcn_conv(x, EI, w))
    gx, gw, gb = neuralops.gcn_conv_backward(g, x, EI, w)
    assert _a(gx).shape == (5, 6) and _a(gw).shape == (3, 6) and _a(gb).shape == (3,)
    gy = float(np.sum(g.astype(np.float64) * y))
    assert abs(gy - float(np.sum(np.asarray(gx, np.float64) * x))) < 1e-4 * max(1.0, abs(gy))
    assert abs(gy - float(np.sum(np.asarray(gw, np.float64) * w))) < 1e-4 * max(1.0, abs(gy))
    np.testing.assert_allclose(_a(gb), g.sum(axis=0), rtol=1e-5, atol=1e-6)
    no_bias = neuralops.gcn_conv_backward(g, x, EI, w, bias=False)
    assert len(no_bias) == 3 and no_bias[2] is None


def test_sage_conv_mean_and_isolated_node():
    x, wl, wr = _x(), _w(2, 6, 4), _w(2, 6, 5)
    b = np.float32([0.5, -0.5])
    got = _a(neuralops.sage_conv(x, EI, wl, b, wr))
    np.testing.assert_allclose(got[4], x[4] @ wr.T + b, rtol=1e-5, atol=1e-5)
    # node 1 receives from 0 and 3
    want1 = ((x[0] + x[3]) / 2) @ wl.T + b + x[1] @ wr.T
    np.testing.assert_allclose(got[1], want1, rtol=1e-5, atol=1e-5)
    grads = neuralops.sage_conv_backward(np.ones((5, 2), np.float32), x, EI, wl, wr)
    assert [np.asarray(v).shape for v in grads] == [(5, 6), (2, 6), (2,), (2, 6)]


def test_gat_conv_shapes_and_uniform_attention():
    x, w = _x(), _w(4, 6, 7)
    zero = np.zeros(4, np.float32)
    got = _a(neuralops.gat_conv(x, EI, w, zero, zero, heads=2))
    assert got.shape == (5, 4)
    z = x.astype(np.float64) @ w.T
    # node 4: only its added self loop
    np.testing.assert_allclose(got[4], z[4], rtol=1e-5, atol=1e-5)
    mean = _a(neuralops.gat_conv(x, EI, w, zero, zero, heads=2, concat=False))
    assert mean.shape == (5, 2)
    grads = neuralops.gat_conv_backward(np.ones((5, 4), np.float32), x, EI, w, zero, zero, heads=2)
    assert [np.asarray(v).shape for v in grads] == [(5, 6), (4, 6), (1, 2, 2), (1, 2, 2), (4,)]


def test_gin_conv_is_the_mlp_of_the_sum():
    x, w1, w2 = _x(), _w(4, 6, 8), _w(3, 4, 9)
    b1, b2 = np.zeros(4, np.float32), np.float32([0.1, 0.2, 0.3])
    got = _a(neuralops.gin_conv(x, EI, w1, b1, w2, b2, eps=0.5))
    h = 1.5 * x.astype(np.float64)
    for s, t in EI.T:  # glue (test oracle): the messages
        h[t] += x[s]
    want = np.maximum(h @ w1.T + b1, 0) @ w2.T + b2
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    assert len(neuralops.gin_conv_backward(np.ones((5, 3), np.float32), x, EI, w1, b1, w2, eps=0.5)) == 5


def test_spectral_conv1d_shapes_and_bilinear_identity():
    rng = _rng(11)
    x = rng.standard_normal((2, 3, 12)).astype(np.float32)
    w = (0.3 * rng.standard_normal((3, 4, 5, 2))).astype(np.float32)
    y = _a(neuralops.spectral_conv1d(x, w))
    assert y.shape == (2, 4, 12)
    wc = w[..., 0].astype(np.float64) + 1j * w[..., 1]
    xf = np.fft.rfft(x.astype(np.float64), axis=-1)
    out = np.zeros((2, 4, 7), complex)
    out[:, :, :5] = np.einsum("bik,iok->bok", xf[:, :, :5], wc)
    np.testing.assert_allclose(y, np.fft.irfft(out, n=12, axis=-1), rtol=1e-4, atol=1e-5)
    g = rng.standard_normal((2, 4, 12)).astype(np.float32)
    gx, gw = neuralops.spectral_conv1d_backward(g, x, w)
    gy = float(np.sum(g.astype(np.float64) * y))
    assert abs(gy - float(np.sum(np.asarray(gx, np.float64) * x))) < 1e-4 * max(1.0, abs(gy))
    assert abs(gy - float(np.sum(np.asarray(gw, np.float64) * w))) < 1e-4 * max(1.0, abs(gy))


def test_deeponet_dot_product_head():
    u = _x(3, 4, 12)
    y = _x(6, 2, 13)
    bw, bb = [_w(5, 4, 14)], [np.zeros(5, np.float32)]
    tw, tb = [_w(5, 2, 15)], [np.zeros(5, np.float32)]
    got = _a(neuralops.deeponet(u, y, bw, bb, tw, tb, 0.25))
    want = (u.astype(np.float64) @ bw[0].T) @ np.maximum(y.astype(np.float64) @ tw[0].T, 0).T + 0.25
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    grads = neuralops.deeponet_backward(np.ones((3, 6), np.float32), u, y, bw, bb, tw, tb, 0.25)
    assert len(grads) == 5 and isinstance(grads[4], float) and abs(grads[4] - 18.0) < 1e-5
    assert [np.asarray(v).shape for v in grads[0]] == [(5, 4)]


def _molecules():
    i32 = lambda v: np.asarray(v, dtype=np.int32)  # noqa: E731 -- test glue
    return types.SimpleNamespace(n_molecules=2, atom_ptr=i32([0, 2, 4]), atomic_num=i32([6, 8, 6, 6]),
                                 formal_charge=i32([0, 0, 0, 0]), is_aromatic=i32([0, 0, 0, 0]),
                                 num_hs=i32([3, 1, 2, 2]), isotope=i32([0, 0, 0, 0]), bond_ptr=i32([0, 1, 2]),
                                 bond_begin=i32([0, 2]), bond_end=i32([1, 3]), bond_type=i32([1, 2]))


def _mpnn_params(h=3, o=2):
    shapes = {"lin0.weight": (h, 16), "lin0.bias": (h,), "conv.nn.weight": (h * h, 4), "conv.nn.bias": (h * h,),
              "conv.lin.weight": (h, h), "conv.bias": (h,), "gru.weight_ih_l0": (3 * h, h),
              "gru.weight_hh_l0": (3 * h, h), "gru.bias_ih_l0": (3 * h,), "gru.bias_hh_l0": (3 * h,),
              "set2set.lstm.weight_ih_l0": (4 * h, 2 * h), "set2set.lstm.weight_hh_l0": (4 * h, h),
              "set2set.lstm.bias_ih_l0": (4 * h,), "set2set.lstm.bias_hh_l0": (4 * h,), "lin1.weight": (h, 2 * h),
              "lin1.bias": (h,), "lin2.weight": (o, h), "lin2.bias": (o,)}
    rng = _rng(21)
    return {k: (0.3 * rng.standard_normal(s)).astype(np.float32) for k, s in shapes.items()}


def test_mpnn_returns_one_row_per_molecule_and_named_gradients():
    params = _mpnn_params()
    y = _a(neuralops.mpnn(_molecules(), params, steps=2, processing_steps=2))
    assert y.shape == (2, 2)
    grads = neuralops.mpnn_backward(np.ones((2, 2), np.float32), _molecules(), params, steps=2, processing_steps=2)
    assert sorted(grads) == sorted(params)
    for k, v in grads.items():  # glue (test): every gradient has its parameter's shape
        assert np.asarray(v).shape == params[k].shape


def test_mpnn_last_layer_identity():
    """y - lin2.bias is linear in lin2.weight: <g, y - b> = <dW2, W2>, and dlin2.bias = the column sums of g."""
    params = _mpnn_params()
    g = _rng(5).standard_normal((2, 2)).astype(np.float32)
    y = _a(neuralops.mpnn(_molecules(), params, steps=1, processing_steps=2, aggr="add"))
    grads = neuralops.mpnn_backward(g, _molecules(), params, steps=1, processing_steps=2, aggr="add")
    lhs = float(np.sum(g.astype(np.float64) * (y - params["lin2.bias"])))
    rhs = float(np.sum(np.asarray(grads["lin2.weight"], np.float64) * params["lin2.weight"]))
    assert abs(lhs - rhs) < 1e-4 * max(1.0, abs(lhs))
    np.testing.assert_allclose(_a(grads["lin2.bias"]), g.sum(axis=0), rtol=1e-5, atol=1e-6)


def test_spectral_conv2d_is_the_truncated_rfft2_product():
    rng = _rng(31)
    x = rng.standard_normal((2, 3, 8, 6)).astype(np.float32)
    w = (0.3 * rng.standard_normal((3, 2, 4, 3, 2))).astype(np.float32)
    y = _a(neuralops.spectral_conv2d(x, w))
    wc = w[..., 0].astype(np.float64) + 1j * w[..., 1]
    xf = np.fft.rfft2(x.astype(np.float64))
    out = np.zeros((2, 2, 8, 4), complex)
    out[:, :, :2, :3] = np.einsum("bixy,ioxy->boxy", xf[:, :, :2, :3], wc[:, :, :2])
    out[:, :, -2:, :3] = np.einsum("bixy,ioxy->boxy", xf[:, :, -2:, :3], wc[:, :, 2:])
    np.testing.assert_allclose(y, np.fft.irfft2(out, s=(8, 6)), rtol=1e-4, atol=1e-5)
    g = rng.standard_normal((2, 2, 8, 6)).astype(np.float32)
    gx, gw = neuralops.spectral_conv2d_backward(g, x, w)
    gy = float(np.sum(g.astype(np.float64) * y))
    assert abs(gy - float(np.sum(np.asarray(gx, np.float64) * x))) < 1e-4 * max(1.0, abs(gy))
    assert abs(gy - float(np.sum(np.asarray(gw, np.float64) * w))) < 1e-4 * max(1.0, abs(gy))


@pytest.mark.parametrize("call,match", [
    (lambda: neuralops.gcn_conv(_x(), np.array([[0, 9], [1, 2]]), _w(3, 6)), "nodes"),
    (lambda: neuralops.gcn_conv(_x(), EI, _w(3, 5)), "weight"),
    (lambda: neuralops.gcn_conv(_x(), EI[:1], _w(3, 6)), "edge_index"),
    (lambda: neuralops.gat_conv(_x(), EI, _w(3, 6), np.zeros(3, np.float32), np.zeros(3, np.float32), heads=2),
     "weight"),
    (lambda: neuralops.gat_conv(_x(), EI, _w(4, 6), np.zeros(4, np.float32), np.zeros(4, np.float32), heads=2,
                                negative_slope=-1.0), "negative_slope"),
    (lambda: neuralops.spectral_conv1d(np.ones((1, 2, 8), np.float32), np.zeros((2, 3, 5, 2), np.float32)), "modes"),
    (lambda: neuralops.deeponet(np.ones((2, 3), np.float32), np.ones((4, 1), np.float32), [_w(5, 3)],
                                [np.zeros(5, np.float32)], [_w(4, 1)], [np.zeros(4, np.float32)]), "agree"),
    (lambda: neuralops.deeponet(np.ones((2, 3), np.float32), np.ones((4, 1), np.float32), [_w(5, 3)],
                                [np.zeros(5, np.float32)], [_w(5, 1)], [np.zeros(5, np.float32)],
                                activation="gelu"), "activation"),
    (lambda: neuralops.mpnn(_molecules(), {}, steps=1), "lin0.weight"),
    (lambda: neuralops.mpnn(_molecules(), _mpnn_params(), aggr="max"), "aggr"),
    (lambda: neuralops.spectral_conv2d(np.ones((1, 2, 8, 6), np.float32), np.zeros((2, 3, 4, 4, 2), np.float32)),
     "modes2"),
])
def test_refusals_name_the_problem(call, match):
    with pytest.raises((ValueError, TypeError), match=match):
        call()


def test_complex_input_is_refused():
    with pytest.raises(TypeError, match="complex"):
        neuralops.gcn_conv(_x().astype(np.complex64), EI, _w(3, 6))


def test_device_cpu_matches_default_bits():
    x, w = _x(), _w(3, 6)
    a = _a(neuralops.gcn_conv(x, EI, w))
    b = _a(neuralops.gcn_conv(x, EI, w, device="cpu"))
    assert a.tobytes() == b.tobytes()


def test_one_body_with_the_layer_classes():
    """mojolearn.GCNConv / SAGEConv (x_cnn) and these functions run one body (the shared graph fold, the pinned
    GEMM contract's cell, the same bias and root order): on the same weights they return the same words."""
    import mojolearn
    x, w, b = _x(), _w(3, 6), np.float32([0.1, -0.2, 0.3])
    conv = mojolearn.GCNConv(6, 3, random_state=0)
    conv.load_state_dict({"lin.weight": w, "bias": b})
    assert np.asarray(conv.forward(x, EI)).tobytes() == _a(neuralops.gcn_conv(x, EI, w, b)).tobytes()
    wl, wr = _w(2, 6, 4), _w(2, 6, 5)
    bl = np.float32([0.5, -0.5])
    sage = mojolearn.SAGEConv(6, 2, random_state=0)
    sage.load_state_dict({"lin_l.weight": wl, "lin_l.bias": bl, "lin_r.weight": wr})
    assert np.asarray(sage.forward(x, EI)).tobytes() == _a(neuralops.sage_conv(x, EI, wl, bl, wr)).tobytes()
