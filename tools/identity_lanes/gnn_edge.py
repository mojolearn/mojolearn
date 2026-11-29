# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE gnn-edge-1's IDENTITY LANES (2026-11-29): message passing with edge features of ops.Session
# (autograd/gnn_edge.mojo over the edge nodes of autograd/gnn_rules.mojo): edge_conv (PyG NNConv), dmpnn (chemprop's
# D-MPNN) and mesh_block (GraphCast's encoder-processor-decoder), forward and backward, a captured Program and a
# Program.fit.
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lanes open their sessions with no `device=`,
# so the same lane runs the host column and the device column and their digests are compared with the reference.
#
# One lane per operation, so a fault names it. Each fixture is the smallest graph that reaches the op's paths: a hub
# node that receives five edges (a long fold whose order shows in the last bits: its inputs mix magnitudes 1e3 and
# 1e-2), a node no edge reaches (an empty aggregation), the three aggregations, both D-MPNN message kinds and
# readouts, dropout at two counters, two mesh processor steps. Each lane is well under a second.
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace: np, _h, _fit, _hw, _batch_decl
# and `lane` are the harness's; helpers here are prefixed `_gnn_`. References OWED (recorded once, at the release's
# one verification). Sabotage arms (tools/identity_lanes/coverage_sabotage.tsv, the gnn-edge-1 group): the
# aggregation's fold order reversed on the device (coverage-autograd-gnn_fold_order_gpu) or on the host
# (coverage-autograd-gnn_fold_order_cpu) moves ops-gnn-edge-conv and ops-gnn-dmpnn on that side for certain through
# their `probe` parts (lane audit-verify, 2026-11-29); the D-MPNN message without its reverse-bond term
# (coverage-autograd-gnn_dmpnn_reverse, both sides) moves ops-gnn-dmpnn; the interaction step without its node
# residual (coverage-autograd-gnn_mesh_residual, both sides) moves ops-gnn-mesh-block, whose layer-normed messages
# make a fold-order move value-dependent.

# 7 nodes, 14 directed edges: node 0 receives five edges (the hub), node 6 none (an empty aggregation)
_GNN_SRC = (1, 2, 3, 4, 5, 0, 2, 4, 1, 3, 5, 0, 1, 2)
_GNN_DST = (0, 0, 0, 0, 0, 1, 1, 2, 3, 2, 4, 5, 2, 3)
_GNN_NODES = 7


def _gnn_first(r):
    """A Program's one output (run returns the outputs; a single output may come back bare)."""
    if isinstance(r, (list, tuple)):
        return np.asarray(r[0])
    return np.asarray(r)


def _gnn_mixed(shape, key):
    """Hashed values whose rows alternate magnitudes 1e3 and 1e-2, so the order of every addition shows."""
    v = _hw(shape, key, -1.0, 1.0)
    scale = np.where(np.arange(shape[0])[:, None] % 2 == 0, np.float32(1.0e3), np.float32(1.0e-2))
    return np.ascontiguousarray((v * scale).astype(np.float32))


@lane("ops-gnn-edge-conv")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session.edge_conv (PyG NNConv) on 7 nodes and 14 edges: node features (7, 3) of mixed magnitudes, an edge
    network (a Session.linear of the (14, 2) edge features to the (14, 3 * 2) edge matrices), aggr add, mean and max,
    a root weight and a bias. Parts: the three results, the gradients of x, the edge network, the root weight and the
    bias of a weighted sum, and the add aggregation captured as a Program, run on the captured and on new features."""
    src = np.asarray(_GNN_SRC, dtype=np.int64)
    dst = np.asarray(_GNN_DST, dtype=np.int64)
    E, N = len(_GNN_SRC), _GNN_NODES
    x0 = _gnn_mixed((N, 3), "gnn-ec:x")
    e0 = _hw((E, 2), "gnn-ec:e", -1.0, 1.0)
    th0 = _hw((2, 6), "gnn-ec:theta", -0.5, 0.5)
    r0 = _hw((3, 2), "gnn-ec:root", -0.5, 0.5)
    b0 = _hw((1, 2), "gnn-ec:bias", -0.5, 0.5)
    c = [_hw((N, 2), f"gnn-ec:c{k}", -1.0, 1.0) for k in range(3)]  # glue: three fixed loss weights
    parts = {}
    with ml.ops.Session(record=True, numeric_mode="identical") as s:
        x = s.tensor(x0, requires_grad=True)
        th = s.tensor(th0, requires_grad=True)
        root = s.tensor(r0, requires_grad=True)
        bias = s.tensor(b0, requires_grad=True)
        w = s.linear(s.tensor(e0), th)
        ids_s, ids_d = s.ids(src), s.ids(dst)
        outs = [s.edge_conv(x, ids_s, ids_d, w, aggr=a, root_weight=root, bias=bias) for a in ("add", "mean", "max")]
        parts["forward"] = _h(*[np.asarray(s.numpy(o)) for o in outs])  # glue: one array per aggregation
        loss = None
        for o, ck in zip(outs, c):  # driver-loop: over the three aggregations
            t = s.sum(s.mul(o, s.tensor(ck)))
            loss = t if loss is None else s.add(loss, t)
        s.backward(loss)
        parts["grad"] = _h(*[np.asarray(s.grad(t)) for t in (x, th, root, bias)])  # glue: one array per input
    with ml.ops.Session(numeric_mode="identical") as s:
        # the features and the edge indices are the program's inputs; the edge network and the root are parameters
        x, ids_s, ids_d = s.tensor(x0), s.ids(src), s.ids(dst)
        y = s.edge_conv(x, ids_s, ids_d, s.linear(s.tensor(e0), s.tensor(th0)), root_weight=s.tensor(r0))
        eager = np.asarray(s.numpy(y))
        prog = s.capture(inputs=[x, ids_s, ids_d], outputs=[y])
        again = _gnn_first(prog.run(x0, src, dst))
        if again.tobytes() != eager.tobytes():
            raise AssertionError("ops-gnn-edge-conv: the Program's run differs from the session's own result")
        # new features on the reversed edges (every edge's direction swapped)
        other = _gnn_first(prog.run(np.ascontiguousarray((x0[::-1] * np.float32(-0.5)).astype(np.float32)), dst, src))
        parts["program"] = _h(eager, other)
    # lane audit-verify (2026-11-29): the fold-order probe. One channel and unit edge matrices make each message its
    # source's value exactly; the hub's five edges (positions 0..4, sources 1..5) carry [1, 2^24, 1, -2^24, 1], which
    # sums to 1 ascending and to 3 descending, so the fold-order arms move this part for certain
    xp = np.zeros((N, 1), np.float32)
    xp[1:6, 0] = (1.0, 16777216.0, 1.0, -16777216.0, 1.0)
    with ml.ops.Session(numeric_mode="identical") as s:
        yp = s.edge_conv(s.tensor(xp), s.ids(src), s.ids(dst), s.tensor(np.ones((E, 1, 1), np.float32)))
        parts["probe"] = _h(np.asarray(s.numpy(yp)))
    return _fit(parts)


# two molecules as one graph: molecule 0 has atoms 0..4 with atom 1 bonded to 0, 2, 3 and 4 (the hub: four bonds
# in, so each of its outgoing messages folds three others); molecule 1 has atoms 5, 6 bonded and atom 7 alone
_GNN_BONDS = ((0, 1), (1, 2), (1, 3), (1, 4), (2, 3), (5, 6))
_GNN_ATOMS = 8
_GNN_BATCH = (0, 0, 0, 0, 0, 1, 1, 1)


def _gnn_molecules():
    src, dst, rev = [], [], []
    for b, (u, v) in enumerate(_GNN_BONDS):  # glue: the fixture's fixed bond table, six bonds
        src += [u, v]
        dst += [v, u]
        rev += [2 * b + 1, 2 * b]
    return (np.asarray(src, np.int64), np.asarray(dst, np.int64), np.asarray(rev, np.int64),
            np.asarray(_GNN_BATCH, np.int64))


@lane("ops-gnn-dmpnn")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session.dmpnn (chemprop's D-MPNN) on two molecules (8 atoms, 12 directed bonds, a four-bond hub atom and
    an atom without bonds): bond messages (depth 3, relu, biases, mean readout, a two-layer head), atom messages
    (undirected, the 'norm' readout, atom and molecule descriptors) and dropout in training at two counters. Parts:
    each forward, the gradients of every weight of the bond-message model and of W_h of the atom-message model, and
    the loss curve and trained head of a three-step Program.fit with dropout."""
    src0, dst0, rev0, batch0 = _gnn_molecules()
    Na, Nb, Fa, Fb, H = _GNN_ATOMS, len(src0), 3, 2, 4
    V0 = _gnn_mixed((Na, Fa), "gnn-dm:V")
    E0 = _hw((Nb, Fb), "gnn-dm:E", -1.0, 1.0)

    def w(key, *shape):  # glue: one hashed weight
        return _hw(shape, "gnn-dm:" + key, -0.4, 0.4)
    parts = {}
    with ml.ops.Session(record=True, numeric_mode="identical") as s:
        V, E = s.tensor(V0), s.tensor(E0)
        src, dst, rev, batch = s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0)
        bond = [s.tensor(w(k, *sh), requires_grad=True) for k, sh in  # glue: the bond model's weights
                (("Wi", (Fa + Fb, H)), ("bi", (1, H)), ("Wh", (H, H)), ("bh", (1, H)), ("Wo", (Fa + H, H)),
                 ("bo", (1, H)), ("f1", (H, 3)), ("g1", (1, 3)), ("f2", (3, 1)), ("g2", (1, 1)))]
        y1 = s.dmpnn(V, E, src, dst, rev, batch, 2, bond[0], bond[2], bond[4], bond[5], b_i=bond[1], b_h=bond[3],
                     depth=3, activation="relu", ffn=[(bond[6], bond[7]), (bond[8], bond[9])])
        Wia = s.tensor(w("Wia", Fa, H))
        Wha = s.tensor(w("Wha", H + Fb, H), requires_grad=True)
        y2 = s.dmpnn(V, E, src, dst, rev, batch, 2, Wia, Wha, bond[4], bond[5], atom_messages=True, undirected=True,
                     aggregation="norm", aggregation_norm=4.0, activation="elu",
                     V_d=s.tensor(w("Vd", Na, 2)), W_d=s.tensor(w("Wd", H + 2, H + 2)), b_d=s.tensor(w("bd", 1, H + 2)),
                     X_d=s.tensor(w("Xd", 2, 1)))
        drop = [s.dmpnn(V, E, src, dst, rev, batch, 2, bond[0], bond[2], bond[4], bond[5], dropout=0.3,
                        training=True, seed=9, counter=k) for k in (0, 1)]  # glue: two counters
        parts["forward"] = _h(*[np.asarray(s.numpy(o)) for o in (y1, y2, *drop)])  # glue: one array per call
        loss = s.add(s.sum(s.mul(y1, s.tensor(w("c1", 2, 1)))), s.sum(s.mul(y2, s.tensor(w("c2", 2, H + 3)))))
        s.backward(loss)
        parts["grad"] = _h(*[np.asarray(s.grad(t)) for t in (*bond, Wha)])  # glue: one array per weight
    with ml.ops.Session(numeric_mode="identical") as s:
        V = s.tensor(V0)
        Wt = [s.tensor(w(k, *sh)) for k, sh in  # glue: the trained model's weights
              (("Wi", (Fa + Fb, H)), ("Wh", (H, H)), ("Wo", (Fa + H, H)), ("bo", (1, H)), ("f1", (H, 1)),
               ("g1", (1, 1)))]
        y = s.dmpnn(V, s.tensor(E0), s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0), 2, *Wt[:4],
                    ffn=[(Wt[4], Wt[5])], dropout=0.25, training=True, seed=21, counter=0)
        loss = s.mse(y, s.tensor(np.array([[1.0], [-1.0]], np.float32)))
        prog = s.capture(inputs=[V], outputs=[loss])
        opt = s.optimizer("adam", lr=0.05)
        fitted = prog.fit(V0, optimizer=opt, parameters=Wt, loss="output", epochs=3, batch_size=Na, shuffle=False)
        parts["fit"] = _h(np.asarray(fitted.loss_curve_, np.float32), np.asarray(s.numpy(Wt[4])))
    # lane audit-verify (2026-11-29): the fold-order probe. Zero input and update weights keep every bond state 0, and
    # W_o = [[1], [0]] with b_o = 0 makes each atom's output its own feature exactly (relu of a non-negative value),
    # so molecule 0's sum readout folds [2^24, 1, 1, 1, 1] in atom order: 2^24 ascending, 2^24 + 4 descending; the
    # fold-order arms move this part for certain
    Vp = np.zeros((Na, 1), np.float32)
    Vp[0:5, 0] = (16777216.0, 1.0, 1.0, 1.0, 1.0)
    z = lambda *shape: np.zeros(shape, np.float32)  # glue: the probe's zero weights
    with ml.ops.Session(numeric_mode="identical") as s:
        yp = s.dmpnn(s.tensor(Vp), s.tensor(z(len(src0), 1)), s.ids(src0), s.ids(dst0), s.ids(rev0), s.ids(batch0), 2,
                     s.tensor(z(2, 1)), s.tensor(z(1, 1)), s.tensor(np.array([[1.0], [0.0]], np.float32)),
                     s.tensor(z(1, 1)), aggregation="sum")
        parts["probe"] = _h(np.asarray(s.numpy(yp)))
    return _fit(parts)


@lane("ops-gnn-mesh-block")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session.mesh_block (GraphCast) on 8 grid points and 3 mesh nodes, two processor steps, swish, latent 4:
    mesh node 0 receives five grid2mesh edges, grid point 7 four mesh2grid edges. Parts: the grid predictions and the
    gradients of the first embedder, the first processor step's edge MLP and the output MLP of a weighted sum."""
    H = 4
    g2m = ((0, 1, 2, 3, 4, 5, 6, 7, 2), (0, 0, 0, 0, 0, 1, 1, 2, 2))
    m2m = ((0, 1, 1, 2, 2, 0, 0), (1, 0, 2, 1, 0, 2, 1))
    m2g = ((0, 0, 1, 2, 2, 1, 0, 1, 2), (0, 1, 2, 3, 4, 5, 7, 7, 7))
    parts = {}
    with ml.ops.Session(record=True, numeric_mode="identical") as s:
        counter = [0]  # glue: the weight key counter

        def mlp(i, o, norm=True):  # glue: one MLP's six (or four) hashed weights
            counter[0] += 1
            k = f"gnn-mb:{counter[0]}"
            ws = [s.tensor(_hw((i, H), k + "W1", -0.5, 0.5), requires_grad=True),
                  s.tensor(_hw((1, H), k + "b1", -0.1, 0.1), requires_grad=True),
                  s.tensor(_hw((H, o), k + "W2", -0.5, 0.5), requires_grad=True),
                  s.tensor(_hw((1, o), k + "b2", -0.1, 0.1), requires_grad=True)]
            if norm:
                ws += [s.tensor(_hw((1, o), k + "g", 0.8, 1.2), requires_grad=True),
                       s.tensor(_hw((1, o), k + "b", -0.1, 0.1), requires_grad=True)]
            return ws

        def edges(pair, key):  # glue: one edge set's (features, src, dst)
            return (s.tensor(_hw((len(pair[0]), 2), key, -1.0, 1.0)), s.ids(np.asarray(pair[0], np.int64)),
                    s.ids(np.asarray(pair[1], np.int64)))
        grid = s.tensor(_gnn_mixed((8, 2), "gnn-mb:grid"))
        mesh = s.tensor(_hw((3, 2), "gnn-mb:mesh", -1.0, 1.0))
        weights = mlp(2, H) + mlp(2, H) + mlp(2, H) + mlp(2, H) + mlp(2, H) + mlp(3 * H, H) + mlp(2 * H, H) + mlp(H, H)
        for _step in range(2):  # driver-loop: over the two processor steps' weights
            weights += mlp(3 * H, H) + mlp(2 * H, H)
        weights += mlp(3 * H, H) + mlp(2 * H, H) + mlp(H, 1, norm=False)
        y = s.mesh_block(grid, mesh, edges(g2m, "gnn-mb:e1"), edges(m2m, "gnn-mb:e2"), edges(m2g, "gnn-mb:e3"),
                         weights, gnn_msg_steps=2)
        parts["forward"] = _h(np.asarray(s.numpy(y)))
        s.backward(s.sum(s.mul(y, s.tensor(_hw((8, 1), "gnn-mb:c", -1.0, 1.0)))))
        parts["grad"] = _h(*[np.asarray(s.grad(weights[k])) for k in (0, 2, 48, 50, len(weights) - 2)])  # glue
    return _fit(parts)


_batch_decl("n/a:training-step (one seeded forward and backward through the ops session, a captured program and "
            "a Program.fit; the forward outputs are parts, digested whole)", "ops-gnn-edge-conv", "ops-gnn-dmpnn",
            "ops-gnn-mesh-block")
