# SPDX-License-Identifier: Apache-2.0
"""The Python boundary of ops.Session.nn_conv, dmpnn and mesh_block (lane gnn-edge-1, 2026-11-29): the
parameter names and defaults (PyG NNConv's aggr, chemprop's D-MPNN options, GraphCast's options), admission, the
refusals in words, the returned shapes and gradients, a captured Program run and saved and loaded again, and a
Program.fit through each operation. Values, the aggregation order and the gradients are checked natively
(checks/native_tests/gnn_edge.mojo) and by the lanes ops-gnn-nn-conv, ops-gnn-dmpnn and ops-gnn-mesh-block
(tools/identity_lanes/gnn_edge.py)."""
import inspect

import numpy as np
import pytest

from mojolearn import _backend


def _has_entries():
    try:
        return hasattr(_backend.binding("_mojolearn_x_sequence"), "ops_session_call")
    except Exception:
        return False


needs_binding = pytest.mark.skipif(not _has_entries(),
                                   reason="the sequence binding has no ops_session_call entry (rebuild it)")

_SRC = np.array([0, 1, 2, 3, 4, 0, 2, 4, 1])
_DST = np.array([1, 2, 3, 4, 0, 2, 0, 2, 2])


def test_parameter_names():
    from mojolearn import ops
    assert list(inspect.signature(ops.Session.nn_conv).parameters) == [
        "self", "x", "src", "dst", "weight", "aggr", "root_weight", "bias"]
    assert list(inspect.signature(ops.Session.dmpnn).parameters) == [
        "self", "atom_features", "bond_features", "src", "dst", "rev", "batch", "num_molecules", "W_i", "W_h",
        "W_o", "b_o", "b_i", "b_h", "depth", "activation", "aggregation", "aggregation_norm", "atom_messages",
        "undirected", "dropout", "training", "seed", "counter", "ffn", "ffn_activation", "V_d", "W_d", "b_d", "X_d",
        "batch_norm", "ffn_dropout"]
    assert list(inspect.signature(ops.Session.mesh_block).parameters) == [
        "self", "grid_nodes", "mesh_nodes", "grid2mesh", "mesh", "mesh2grid", "weights", "activation", "eps",
        "gnn_msg_steps"]


def test_defaults():
    from mojolearn import ops
    p = inspect.signature(ops.Session.nn_conv).parameters
    assert p["aggr"].default == "add"  # PyG NNConv
    p = inspect.signature(ops.Session.dmpnn).parameters
    # chemprop's defaults
    assert (p["depth"].default, p["activation"].default, p["aggregation"].default) == (3, "relu", "mean")
    assert (p["aggregation_norm"].default, p["dropout"].default) == (100.0, 0.0)
    assert (p["atom_messages"].default, p["undirected"].default, p["batch_norm"].default) == (False, False, False)
    assert p["ffn_dropout"].default is None  # chemprop's predictor dropout; the message dropout when None
    p = inspect.signature(ops.Session.mesh_block).parameters
    assert (p["activation"].default, p["eps"].default) == ("swish", 1e-5)  # GraphCast


def _rng():
    return np.random.default_rng(20261129)


@needs_binding
def test_nn_conv_shapes_gradients_and_aggr():
    from mojolearn import ops
    rng = _rng()
    x0 = rng.standard_normal((6, 3)).astype(np.float32)
    w0 = (0.5 * rng.standard_normal((9, 3, 2))).astype(np.float32)
    with ops.Session(record=True) as s:
        x = s.tensor(x0, requires_grad=True)
        w = s.tensor(w0, requires_grad=True)
        root = s.tensor(np.ones((3, 2), np.float32), requires_grad=True)
        bias = s.tensor(np.zeros((1, 2), np.float32), requires_grad=True)
        src, dst = s.ids(_SRC), s.ids(_DST)
        outs = [s.nn_conv(x, src, dst, w, aggr=a, root_weight=root, bias=bias) for a in ("add", "mean", "max")]
        for y in outs:
            assert s.shape(y) == (6, 2)
        # 'sum' is 'add'; the flat (E, in * out) weight is the same matrix
        same = s.nn_conv(x, src, dst, s.reshape(w, (9, 6)), aggr="sum", root_weight=root, bias=bias)
        assert np.asarray(s.numpy(same)).tobytes() == np.asarray(s.numpy(outs[0])).tobytes()
        # node 5 receives no edge: its row is the root term plus the bias
        assert np.allclose(s.numpy(outs[1])[5], x0[5] @ np.ones((3, 2), np.float32), atol=1e-5)
        # PyG's bipartite pair: gather x by src, aggregate into the four x_dst rows, the root term on x_dst
        xd = s.tensor(rng.standard_normal((4, 2)).astype(np.float32), requires_grad=True)
        yb = s.nn_conv((x, xd), src, s.ids(_DST % 4), w, aggr="mean", root_weight=s.tensor(np.ones((2, 2), np.float32)))
        assert s.shape(yb) == (4, 2)
        loss = s.add(s.add(s.add(s.sum(outs[0]), s.sum(outs[1])), s.sum(outs[2])), s.sum(yb))
        s.backward(loss)
        assert np.asarray(s.grad(xd)).shape == (4, 2)
        for t, shape in ((x, (6, 3)), (w, (9, 3, 2)), (root, (3, 2)), (bias, (1, 2))):
            g = np.asarray(s.grad(t))
            assert g.shape == shape and np.all(np.isfinite(g))


def _molecules():
    rng = _rng()
    V = (0.3 * rng.standard_normal((7, 3))).astype(np.float32)
    E = (0.3 * rng.standard_normal((8, 2))).astype(np.float32)
    src = np.array([0, 1, 1, 2, 1, 3, 4, 5])
    dst = np.array([1, 0, 2, 1, 3, 1, 5, 4])
    rev = np.array([1, 0, 3, 2, 5, 4, 7, 6])
    batch = np.array([0, 0, 0, 0, 1, 1, 1])
    return rng, V, E, src, dst, rev, batch


def _init(rng, *shape):
    return (0.3 * rng.standard_normal(shape)).astype(np.float32)


@needs_binding
def test_dmpnn_variants():
    from mojolearn import ops
    rng, V0, E0, src0, dst0, rev0, batch0 = _molecules()
    with ops.Session(record=True) as s:
        V, E = s.tensor(V0), s.tensor(E0)
        src, dst, rev, batch = s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0)
        W_i = s.tensor(_init(rng, 5, 4), requires_grad=True)
        W_h = s.tensor(_init(rng, 4, 4), requires_grad=True)
        W_o = s.tensor(_init(rng, 7, 4), requires_grad=True)
        b_o = s.tensor(_init(rng, 1, 4), requires_grad=True)
        fp = s.dmpnn(V, E, src, dst, rev, batch, 2, W_i, W_h, W_o, b_o)
        assert s.shape(fp) == (2, 4)
        head = [(s.tensor(_init(rng, 4, 3), requires_grad=True), s.tensor(_init(rng, 1, 3))),
                (s.tensor(_init(rng, 3, 1), requires_grad=True), s.tensor(_init(rng, 1, 1)))]
        y = s.dmpnn(V, E, src, dst, rev, batch, 2, W_i, W_h, W_o, b_o, depth=4, activation="LeakyReLU",
                    aggregation="norm", aggregation_norm=50.0, undirected=True, ffn=head, ffn_activation="tanh")
        assert s.shape(y) == (2, 1)
        # atom messages: W_i (atom_fdim, h), W_h (h + bond_fdim, h); no rev needed
        W_ia = s.tensor(_init(rng, 3, 4), requires_grad=True)
        W_ha = s.tensor(_init(rng, 6, 4), requires_grad=True)
        ya = s.dmpnn(V, E, src, dst, None, batch, 2, W_ia, W_ha, W_o, b_o, atom_messages=True, aggregation="sum")
        assert s.shape(ya) == (2, 4)
        # chemprop's descriptors: V_d per atom through W_d, X_d per molecule before the head
        V_d = s.tensor(_init(rng, 7, 2))
        W_d = s.tensor(_init(rng, 6, 6), requires_grad=True)
        b_d = s.tensor(_init(rng, 1, 6))
        X_d = s.tensor(_init(rng, 2, 1))
        yd = s.dmpnn(V, E, src, dst, rev, batch, 2, W_i, W_h, W_o, b_o, V_d=V_d, W_d=W_d, b_d=b_d, X_d=X_d)
        assert s.shape(yd) == (2, 7)
        loss = s.add(s.add(s.sum(fp), s.sum(y)), s.add(s.sum(ya), s.sum(yd)))
        s.backward(loss)
        for t in (W_i, W_h, W_o, b_o, W_ia, W_ha, W_d, head[0][0], head[1][0]):
            assert np.all(np.isfinite(np.asarray(s.grad(t))))


@needs_binding
def test_dmpnn_dropout_is_seeded():
    from mojolearn import ops
    rng, V0, E0, src0, dst0, rev0, batch0 = _molecules()
    weights = [_init(rng, 5, 4), _init(rng, 4, 4), _init(rng, 7, 4), _init(rng, 1, 4)]
    with ops.Session() as s:
        args = [s.tensor(V0), s.tensor(E0), s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0), 2]
        args += [s.tensor(w) for w in weights]
        a = s.numpy(s.dmpnn(*args, dropout=0.5, training=True, seed=3, counter=1))
        b = s.numpy(s.dmpnn(*args, dropout=0.5, training=True, seed=3, counter=1))
        c = s.numpy(s.dmpnn(*args, dropout=0.5, training=True, seed=3, counter=2))
        off = s.numpy(s.dmpnn(*args, dropout=0.5, training=False, seed=3, counter=1))
        plain = s.numpy(s.dmpnn(*args))
        assert a.tobytes() == b.tobytes()
        assert a.tobytes() != c.tobytes()
        assert off.tobytes() == plain.tobytes()


def _mesh(s, rng, H=4, steps=1):
    def mlp(i, o, norm=True):
        w = [s.tensor(_init(rng, i, H), requires_grad=True), s.tensor(np.zeros((1, H), np.float32)),
             s.tensor(_init(rng, H, o), requires_grad=True), s.tensor(np.zeros((1, o), np.float32))]
        if norm:
            w += [s.tensor(np.ones((1, o), np.float32)), s.tensor(np.zeros((1, o), np.float32))]
        return w
    grid = s.tensor(rng.standard_normal((5, 2)).astype(np.float32))
    mesh = s.tensor(rng.standard_normal((3, 2)).astype(np.float32))
    g2m = (s.tensor(rng.standard_normal((6, 2)).astype(np.float32)),
           s.ids(np.array([0, 1, 2, 3, 4, 2])), s.ids(np.array([0, 0, 1, 2, 2, 2])))
    m2m = (s.tensor(rng.standard_normal((6, 2)).astype(np.float32)),
           s.ids(np.array([0, 1, 1, 2, 2, 0])), s.ids(np.array([1, 0, 2, 1, 0, 2])))
    m2g = (s.tensor(rng.standard_normal((6, 2)).astype(np.float32)),
           s.ids(np.array([0, 0, 1, 2, 2, 1])), s.ids(np.array([0, 1, 2, 3, 4, 1])))
    weights = mlp(2, H) + mlp(2, H) + mlp(2, H) + mlp(2, H) + mlp(2, H) + mlp(3 * H, H) + mlp(2 * H, H) + mlp(H, H)
    for _ in range(steps):
        weights += mlp(3 * H, H) + mlp(2 * H, H)
    weights += mlp(3 * H, H) + mlp(2 * H, H) + mlp(H, 1, norm=False)
    return grid, mesh, g2m, m2m, m2g, weights


@needs_binding
def test_mesh_block_shapes_and_gradients():
    from mojolearn import ops
    rng = _rng()
    with ops.Session(record=True) as s:
        grid, mesh, g2m, m2m, m2g, weights = _mesh(s, rng, steps=2)
        assert len(weights) == 64 + 12 * 2
        y = s.mesh_block(grid, mesh, g2m, m2m, m2g, weights, gnn_msg_steps=2)
        assert s.shape(y) == (5, 1)
        s.backward(s.sum(y))
        assert np.all(np.isfinite(np.asarray(s.grad(weights[48]))))
        for act in ("relu", "silu", "gelu"):
            assert s.shape(s.mesh_block(grid, mesh, g2m, m2m, m2g, weights, activation=act)) == (5, 1)


@needs_binding
def test_refusals_in_words():
    from mojolearn import ops
    rng, V0, E0, src0, dst0, rev0, batch0 = _molecules()
    with ops.Session(record=True) as s:  # _mesh makes requires_grad leaves (ops_api.mojo:679)
        x = s.tensor(np.ones((6, 3), np.float32))
        w = s.tensor(np.ones((9, 6), np.float32))
        src, dst = s.ids(_SRC), s.ids(_DST)
        with pytest.raises(ValueError, match="aggr must be 'add', 'sum', 'mean' or 'max'"):
            s.nn_conv(x, src, dst, w, aggr="min")
        with pytest.raises(ValueError, match=r"nn_conv: dst id 9 at position 4 is outside \[0, 6\)"):
            s.nn_conv(x, src, s.ids(np.array([1, 2, 3, 4, 9, 2, 0, 2, 2])), w)
        with pytest.raises(ValueError, match="nn_conv: src must be an integer tensor made with Session.ids"):
            s.nn_conv(x, s.tensor(_SRC.astype(np.float32)), dst, w)
        with pytest.raises(ValueError, match="nn_conv: weight must be"):
            s.nn_conv(x, src, dst, s.tensor(np.ones((9, 5), np.float32)))
        args = [s.tensor(V0), s.tensor(E0), s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0), 2,
                s.tensor(_init(rng, 5, 4)), s.tensor(_init(rng, 4, 4)), s.tensor(_init(rng, 7, 4)),
                s.tensor(_init(rng, 1, 4))]
        with pytest.raises(ValueError, match="rev .* is required for bond messages"):
            s.dmpnn(*args[:4], None, *args[5:])
        with pytest.raises(ValueError, match="'prelu' has a learned slope"):
            s.dmpnn(*args, activation="PReLU")
        with pytest.raises(ValueError, match="aggregation must be 'mean', 'sum' or 'norm'"):
            s.dmpnn(*args, aggregation="max")
        with pytest.raises(ValueError, match="batch_norm=True is not part of this operation"):
            s.dmpnn(*args, batch_norm=True)
        with pytest.raises(ValueError, match="V_d needs W_d and b_d"):
            s.dmpnn(*args, V_d=s.tensor(np.ones((7, 2), np.float32)))
        with pytest.raises(ValueError, match=r"dropout must be in \[0, 1\)"):
            s.dmpnn(*args, dropout=1.0, training=True)
        with pytest.raises(ValueError, match="W_h must be"):
            s.dmpnn(*args[:8], s.tensor(_init(rng, 5, 4)), *args[9:])
        with pytest.raises(TypeError, match="atom_messages must be True or False"):
            s.dmpnn(*args, atom_messages="yes")
        grid, mesh, g2m, m2m, m2g, weights = _mesh(s, rng, steps=1)
        with pytest.raises(ValueError, match="weights must hold 64 \\+ 12 \\* processor_steps"):
            s.mesh_block(grid, mesh, g2m, m2m, m2g, weights[:-1])
        with pytest.raises(ValueError, match="gnn_msg_steps is 3 but the weights hold 1 processor steps"):
            s.mesh_block(grid, mesh, g2m, m2m, m2g, weights, gnn_msg_steps=3)
        with pytest.raises(ValueError, match="mesh_block: grid2mesh must be a \\(features, src, dst\\) triple"):
            s.mesh_block(grid, mesh, g2m[:2], m2m, m2g, weights)


@needs_binding
def test_program_save_load_round_trip(tmp_path):
    from mojolearn import ops
    rng, V0, E0, src0, dst0, rev0, batch0 = _molecules()
    weights = [_init(rng, 5, 4), _init(rng, 4, 4), _init(rng, 7, 4), _init(rng, 1, 4)]
    with ops.Session() as s:
        # the edge indices are program inputs (an ids tensor captured as a constant becomes a float parameter)
        V, src, dst, rev, batch = s.tensor(V0), s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0)
        args = [V, s.tensor(E0), src, dst, rev, batch, 2]
        args += [s.tensor(w) for w in weights]
        out = s.dmpnn(*args, depth=3)
        expected = s.numpy(out)
        program = s.capture(inputs=[V, src, dst, rev, batch], outputs=[out])
        path = str(tmp_path / "dmpnn.program")
        program.save(path, verify=False)
        loaded = s.load_program(path)
        again = loaded.run(V0, src0, dst0, rev0, batch0)
        again = again[0] if isinstance(again, (list, tuple)) else again
        assert np.asarray(again).tobytes() == np.asarray(expected).tobytes()


@needs_binding
def test_program_fit_through_nn_conv_and_dmpnn():
    from mojolearn import ops
    rng = _rng()
    x0 = rng.standard_normal((6, 3)).astype(np.float32)
    e0 = rng.standard_normal((9, 2)).astype(np.float32)
    target = rng.standard_normal((6, 2)).astype(np.float32)
    with ops.Session() as s:
        x = s.tensor(x0)
        theta = s.tensor((0.1 * rng.standard_normal((2, 6))).astype(np.float32))
        y = s.nn_conv(x, s.ids(_SRC), s.ids(_DST), s.linear(s.tensor(e0), theta), aggr="mean")
        loss = s.mse(y, s.tensor(target))
        prog = s.capture(inputs=[x], outputs=[loss])
        opt = s.optimizer("adam", lr=0.05)
        fitted = prog.fit(x0, optimizer=opt, parameters=[theta], loss="output", epochs=5, batch_size=6,
                          shuffle=False)
        curve = np.asarray(fitted.loss_curve_)
        assert curve.shape == (5,) and np.all(np.isfinite(curve)) and curve[-1] < curve[0]
    rng, V0, E0, src0, dst0, rev0, batch0 = _molecules()
    with ops.Session() as s:
        V = s.tensor(V0)
        W = [s.tensor(_init(rng, 5, 4)), s.tensor(_init(rng, 4, 4)), s.tensor(_init(rng, 7, 4)),
             s.tensor(_init(rng, 1, 4))]
        head = [(s.tensor(_init(rng, 4, 1)), s.tensor(_init(rng, 1, 1)))]
        y = s.dmpnn(V, s.tensor(E0), s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0), 2, *W, ffn=head,
                    dropout=0.2, training=True, seed=5, counter=0)
        loss = s.mse(y, s.tensor(np.array([[1.0], [-1.0]], np.float32)))
        prog = s.capture(inputs=[V], outputs=[loss])
        opt = s.optimizer("adam", lr=0.05)
        fitted = prog.fit(V0, optimizer=opt, parameters=W + [head[0][0], head[0][1]], loss="output", epochs=4,
                          batch_size=7, shuffle=False)
        curve = np.asarray(fitted.loss_curve_)
        assert curve.shape == (4,) and np.all(np.isfinite(curve))
