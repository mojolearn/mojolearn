# SPDX-License-Identifier: Apache-2.0
"""Parity of the old `mojolearn.neuralops` boundary test (bindings/mojolearn/tests/test_neuralops_boundary.py at
e8b04101e1^; audit parity-tests E, chunk 5, 2026-12-09): what the public functions return and refuse.

The numerics of every function are the native checks' (checks/native_tests/oracle_neuralops.mojo against the pinned
float64 fixtures of tools/oracle/gen_neuralops.py, and neuralops/checks/no_suite.mojo's closed forms and backward
identities). Carried here: the refusals by name, complex input, the device keyword on this library's column, the
returned objects (gcn_conv_backward(bias=False)'s None, deeponet_backward's lists and float, mpnn_backward's dict
keyed by the parameters), and the one body shared with the GCNConv / SAGEConv layer classes (equal words).
No expected value is computed here; every test makes its own inputs (`pytest -n <cores>` splits them).
"""
import numpy as np
import pytest

import mojolearn_capi as ml

neuralops = ml.neuralops

# a ring, a chord and a self loop on node 0; node 4 alone
EI = np.array([[0, 1, 2, 3, 3, 0], [1, 2, 3, 0, 1, 0]], dtype=np.int32)
_COLUMN = ml.column()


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


def _molecules():
    i32 = lambda v: np.asarray(v, dtype=np.int32)  # noqa: E731 -- test glue
    return {"atom_ptr": i32([0, 2, 4]), "atomic_num": i32([6, 8, 6, 6]), "formal_charge": i32([0, 0, 0, 0]),
            "is_aromatic": i32([0, 0, 0, 0]), "num_hs": i32([3, 1, 2, 2]), "isotope": i32([0, 0, 0, 0]),
            "bond_ptr": i32([0, 1, 2]), "bond_begin": i32([0, 2]), "bond_end": i32([1, 3]), "bond_type": i32([1, 2])}


def _mpnn_params(h=3, o=2):
    shapes = {"lin0.weight": (h, 16), "lin0.bias": (h,), "conv.nn.weight": (h * h, 4), "conv.nn.bias": (h * h,),
              "conv.lin.weight": (h, h), "conv.bias": (h,), "gru.weight_ih_l0": (3 * h, h),
              "gru.weight_hh_l0": (3 * h, h), "gru.bias_ih_l0": (3 * h,), "gru.bias_hh_l0": (3 * h,),
              "set2set.lstm.weight_ih_l0": (4 * h, 2 * h), "set2set.lstm.weight_hh_l0": (4 * h, h),
              "set2set.lstm.bias_ih_l0": (4 * h,), "set2set.lstm.bias_hh_l0": (4 * h,), "lin1.weight": (h, 2 * h),
              "lin1.bias": (h,), "lin2.weight": (o, h), "lin2.bias": (o,)}
    rng = _rng(21)
    return {k: (0.3 * rng.standard_normal(s)).astype(np.float32) for k, s in shapes.items()}


def test_gcn_conv_backward_without_bias_returns_none_for_its_gradient():
    x, w = _x(), _w(3, 6)
    g = _rng(3).standard_normal((5, 3)).astype(np.float32)
    gx, gw, gb = neuralops.gcn_conv_backward(g, x, EI, w)
    assert _a(gx).shape == (5, 6) and _a(gw).shape == (3, 6) and _a(gb).shape == (3,)
    no_bias = neuralops.gcn_conv_backward(g, x, EI, w, bias=False)
    assert len(no_bias) == 3 and no_bias[2] is None
    assert np.asarray(no_bias[0]).tobytes() == np.asarray(gx).tobytes()


def test_sage_and_gat_backward_shapes():
    x = _x()
    grads = neuralops.sage_conv_backward(np.ones((5, 2), np.float32), x, EI, _w(2, 6, 4), _w(2, 6, 5))
    assert [np.asarray(v).shape for v in grads] == [(5, 6), (2, 6), (2,), (2, 6)]
    zero = np.zeros(4, np.float32)
    assert _a(neuralops.gat_conv(x, EI, _w(4, 6, 7), zero, zero, heads=2)).shape == (5, 4)
    assert _a(neuralops.gat_conv(x, EI, _w(4, 6, 7), zero, zero, heads=2, concat=False)).shape == (5, 2)
    grads = neuralops.gat_conv_backward(np.ones((5, 4), np.float32), x, EI, _w(4, 6, 7), zero, zero, heads=2)
    assert len(grads) == 5
    assert np.asarray(grads[0]).shape == (5, 6) and np.asarray(grads[1]).shape == (4, 6)
    assert np.asarray(grads[2]).size == 4 and np.asarray(grads[3]).size == 4 and np.asarray(grads[4]).shape == (4,)
    w1, w2 = _w(4, 6, 8), _w(3, 4, 9)
    assert len(neuralops.gin_conv_backward(np.ones((5, 3), np.float32), x, EI, w1, np.zeros(4, np.float32), w2,
                                           eps=0.5)) == 5


def test_deeponet_backward_returns_lists_and_the_bias_float():
    u, y = _x(3, 4, 12), _x(6, 2, 13)
    bw, bb = [_w(5, 4, 14)], [np.zeros(5, np.float32)]
    tw, tb = [_w(5, 2, 15)], [np.zeros(5, np.float32)]
    assert _a(neuralops.deeponet(u, y, bw, bb, tw, tb, 0.25)).shape == (3, 6)
    grads = neuralops.deeponet_backward(np.ones((3, 6), np.float32), u, y, bw, bb, tw, tb, 0.25)
    assert len(grads) == 5
    assert isinstance(grads[4], float) and grads[4] == 18.0  # the sum of a (3, 6) grad of ones
    assert [np.asarray(v).shape for v in grads[0]] == [(5, 4)]
    assert [np.asarray(v).shape for v in grads[2]] == [(5, 2)]


def test_mpnn_returns_one_row_per_molecule_and_named_gradients():
    params = _mpnn_params()
    y = _a(neuralops.mpnn(_molecules(), params, steps=2, processing_steps=2))
    assert y.shape == (2, 2)
    grads = neuralops.mpnn_backward(np.ones((2, 2), np.float32), _molecules(), params, steps=2, processing_steps=2)
    assert sorted(grads) == sorted(params)
    for k, v in grads.items():  # glue (test): every gradient has its parameter's shape
        assert np.asarray(v).shape == params[k].shape, k


@pytest.mark.parametrize("call,match", [
    (lambda: neuralops.gcn_conv(_x(), np.array([[0, 9], [1, 2]], np.int32), _w(3, 6)), "nodes"),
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
    with pytest.raises(TypeError, match="complex|dtype|float32"):
        neuralops.gcn_conv(_x().astype(np.complex64), EI, _w(3, 6))


def test_device_of_this_column_matches_default_bits():
    x, w = _x(), _w(3, 6)
    a = _a(neuralops.gcn_conv(x, EI, w))
    b = _a(neuralops.gcn_conv(x, EI, w, device=_COLUMN["device"]))
    assert a.tobytes() == b.tobytes()


def test_one_body_with_the_layer_classes():
    """GCNConv / SAGEConv and these functions run one body: on the same weights they return the same words."""
    x, w, b = _x(), _w(3, 6), np.float32([0.1, -0.2, 0.3])
    conv = ml.GCNConv(6, 3, random_state=0)
    conv.load_state_dict({"lin.weight": w, "bias": b})
    assert np.asarray(conv.forward(x, EI)).tobytes() == _a(neuralops.gcn_conv(x, EI, w, b)).tobytes()
    wl, wr = _w(2, 6, 4), _w(2, 6, 5)
    bl = np.float32([0.5, -0.5])
    sage = ml.SAGEConv(6, 2, random_state=0)
    sage.load_state_dict({"lin_l.weight": wl, "lin_l.bias": bl, "lin_r.weight": wr})
    assert np.asarray(sage.forward(x, EI)).tobytes() == _a(neuralops.sage_conv(x, EI, wl, bl, wr)).tobytes()
