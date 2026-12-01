# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEURALOPS LANES (mojolearn.neuralops, lane nf-neural-ops, 2026-12-01). Loaded after functions.py (id order),
# whose `_functions_*` helpers they call at run time. Each lane calls the public functions through `ml` with no
# device= (the harness's device-bound view passes it) and hands its digests to `_functions_resident` with the
# "scalar" form: the layers take host buffers only, so the host-input call is the whole answer on both sides.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): a 37-node graph with a fixed edge
# pattern (a ring, chords, a repeated edge, a self loop, and node 36 with no edge at all), 20 input channels (two
# leaves of the reduction fold and an open third) and up to 5 outputs; every forward with its backward. Values are
# bounded fixture columns (tanh) plus a hashed stream, so no fixture makes them constant.


def _no_graph(n=37):
    """The fixed edge pattern (glue: integer indices, the same on every fixture): i -> i + 1 and i -> i + 5 around
    the first n - 1 nodes, i -> i + 2 for the first eight, edge 3 -> 4 twice, a self loop on node 0; node n - 1
    has no edge."""
    m = n - 1
    src = [i for i in range(m)] + [i for i in range(m)] + list(range(8)) + [3, 0]  # glue: the edge pattern
    dst = [(i + 1) % m for i in range(m)] + [(i + 5) % m for i in range(m)] + [(i + 2) % m for i in range(8)] + [4, 0]
    return np.ascontiguousarray(np.asarray([src, dst], dtype=np.int64))


def _no_w(X, rows, cols, seed, scale=0.5):
    """A float32 parameter of shape (rows, cols) from the fixture."""
    return np.ascontiguousarray((scale * _functions_mat(X, rows, cols, seed)).astype(np.float32))


def _no_v(X, n, seed, scale=0.5):
    return np.ascontiguousarray(_no_w(X, 1, n, seed, scale).reshape(n))


@lane("fn-neuralops-graph")
def _(ml, X, yc, yr, Xh=None):
    """gcn_conv (bias; edge weights with improved loops; no loops, not normalised), sage_conv (with and without
    lin_l.bias) and gin_conv (eps 0.25), each forward then backward on the 37-node graph."""
    ei = _no_graph()
    n, fin, fout, hid = 37, 20, 5, 7
    x = _functions_mat(X, n, fin, "fn-neuralops:x")
    go = _functions_mat(X, n, fout, "fn-neuralops:go")
    ew = np.ascontiguousarray((0.75 + 0.5 * np.abs(_functions_mat(X, 1, ei.shape[1], "fn-neuralops:ew"))).reshape(-1))
    w = _no_w(X, fout, fin, "fn-neuralops:w")
    b = _no_v(X, fout, "fn-neuralops:b")
    wl = _no_w(X, fout, fin, "fn-neuralops:wl")
    wr = _no_w(X, fout, fin, "fn-neuralops:wr")
    w1 = _no_w(X, hid, fin, "fn-neuralops:w1")
    b1 = _no_v(X, hid, "fn-neuralops:b1")
    w2 = _no_w(X, fout, hid, "fn-neuralops:w2")
    b2 = _no_v(X, fout, "fn-neuralops:b2")
    no = ml.neuralops
    return _functions_resident(ml, "neuralops.gcn_conv", lambda p: dict(
        gcn=_functions_d(no.gcn_conv(p(x), ei, w, b), no.gcn_conv_backward(p(go), p(x), ei, w)),
        gcn_weighted=_functions_d(no.gcn_conv(p(x), ei, w, edge_weight=ew, improved=True),
                                  no.gcn_conv_backward(p(go), p(x), ei, w, bias=False, edge_weight=ew,
                                                       improved=True)),
        gcn_raw=_functions_d(no.gcn_conv(p(x), ei, w, b, add_self_loops=False, normalize=False),
                             no.gcn_conv_backward(p(go), p(x), ei, w, add_self_loops=False, normalize=False)),
        sage=_functions_d(no.sage_conv(p(x), ei, wl, b, wr), no.sage_conv_backward(p(go), p(x), ei, wl, wr)),
        sage_nobias=_functions_d(no.sage_conv(p(x), ei, wl, None, wr),
                                 no.sage_conv_backward(p(go), p(x), ei, wl, wr, bias=False)),
        gin=_functions_d(no.gin_conv(p(x), ei, w1, b1, w2, b2, eps=0.25),
                         no.gin_conv_backward(p(go), p(x), ei, w1, b1, w2, eps=0.25))), form="scalar")


@lane("fn-neuralops-gat")
def _(ml, X, yc, yr, Xh=None):
    """gat_conv forward then backward: one head (concatenated, bias), three heads concatenated (slope 0.1), three
    heads averaged without self loops (node 36 then has no incoming edge: its softmax row is empty)."""
    ei = _no_graph()
    n, fin, c = 37, 20, 4
    x = _functions_mat(X, n, fin, "fn-neuralops:gx")
    no = ml.neuralops
    w1 = _no_w(X, c, fin, "fn-neuralops:gw1")
    a1s = _no_v(X, c, "fn-neuralops:ga1s")
    a1d = _no_v(X, c, "fn-neuralops:ga1d")
    b1 = _no_v(X, c, "fn-neuralops:gb1")
    w3 = _no_w(X, 3 * c, fin, "fn-neuralops:gw3")
    a3s = _no_v(X, 3 * c, "fn-neuralops:ga3s")
    a3d = _no_v(X, 3 * c, "fn-neuralops:ga3d")
    b3 = _no_v(X, 3 * c, "fn-neuralops:gb3")
    bm = _no_v(X, c, "fn-neuralops:gbm")
    g1 = _functions_mat(X, n, c, "fn-neuralops:gg1")
    g3 = _functions_mat(X, n, 3 * c, "fn-neuralops:gg3")
    return _functions_resident(ml, "neuralops.gat_conv", lambda p: dict(
        one_head=_functions_d(no.gat_conv(p(x), ei, w1, a1s, a1d, b1),
                              no.gat_conv_backward(p(g1), p(x), ei, w1, a1s, a1d)),
        three_heads=_functions_d(no.gat_conv(p(x), ei, w3, a3s, a3d, b3, heads=3, negative_slope=0.1),
                                 no.gat_conv_backward(p(g3), p(x), ei, w3, a3s, a3d, heads=3, negative_slope=0.1)),
        mean_heads=_functions_d(no.gat_conv(p(x), ei, w3, a3s, a3d, bm, heads=3, concat=False, add_self_loops=False),
                                no.gat_conv_backward(p(g1), p(x), ei, w3, a3s, a3d, heads=3, concat=False,
                                                     add_self_loops=False))), form="scalar")


def _no_molecules():
    """A hand-made molecular graph record in mojolearn.chem.read_smiles's layout (glue: literal integers; the lane
    loads no chem binding): molecule 0 (atoms 0..4) an alcohol with a nitrile tail (C C O, C C#N), molecule 1 (atoms
    5..12) a six-membered aromatic ring with a nitrogen, a chlorine and an exocyclic double-bonded oxygen; 13 atoms,
    12 bonds (single, double, triple and aromatic). The features read the record as given: no chemistry check."""
    import types
    atomic = [6, 6, 8, 6, 7, 6, 6, 6, 7, 6, 6, 17, 8]
    charge = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    arom = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    hs = [3, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0]
    begin = [0, 1, 1, 3, 5, 6, 7, 8, 9, 10, 5, 6]
    end = [1, 2, 3, 4, 6, 7, 8, 9, 10, 5, 11, 12]
    btype = [1, 1, 1, 3, 12, 12, 12, 12, 12, 12, 1, 2]
    i32 = lambda v: np.ascontiguousarray(np.asarray(v, dtype=np.int32))  # noqa: E731 -- glue
    return types.SimpleNamespace(
        n_molecules=2, atom_ptr=i32([0, 5, 13]), atomic_num=i32(atomic), formal_charge=i32(charge),
        is_aromatic=i32(arom), num_hs=i32(hs), isotope=i32([0] * 13), bond_ptr=i32([0, 4, 12]), bond_begin=i32(begin),
        bond_end=i32(end), bond_type=i32(btype))


@lane("fn-neuralops-mpnn")
def _(ml, X, yc, yr, Xh=None):
    """mpnn forward and mpnn_backward on two molecules (single, double, triple and aromatic bonds; H, C, N, O, Cl
    atoms), hidden width 4, two outputs: two rounds and two Set2Set steps with mean aggregation; one round, one
    Set2Set step with add aggregation; zero rounds (Set2Set over the embedding alone)."""
    g = _no_molecules()
    h, o = 4, 2
    shapes = {"lin0.weight": (h, 16), "lin0.bias": (1, h), "conv.nn.weight": (h * h, 4), "conv.nn.bias": (1, h * h),
              "conv.lin.weight": (h, h), "conv.bias": (1, h), "gru.weight_ih_l0": (3 * h, h),
              "gru.weight_hh_l0": (3 * h, h), "gru.bias_ih_l0": (1, 3 * h), "gru.bias_hh_l0": (1, 3 * h),
              "set2set.lstm.weight_ih_l0": (4 * h, 2 * h), "set2set.lstm.weight_hh_l0": (4 * h, h),
              "set2set.lstm.bias_ih_l0": (1, 4 * h), "set2set.lstm.bias_hh_l0": (1, 4 * h),
              "lin1.weight": (h, 2 * h), "lin1.bias": (1, h), "lin2.weight": (o, h), "lin2.bias": (1, o)}
    params = {}
    for k, s in shapes.items():  # glue: the fixture's parameters, by name
        a = _no_w(X, s[0], s[1], "fn-neuralops:mp:" + k, 0.4)
        params[k] = a.reshape(-1) if s[0] == 1 else a
    go = _functions_mat(X, 2, o, "fn-neuralops:mpgo")
    no = ml.neuralops
    return _functions_resident(ml, "neuralops.mpnn", lambda p: dict(
        two_rounds=_functions_d(no.mpnn(g, params, steps=2, processing_steps=2),
                                no.mpnn_backward(p(go), g, params, steps=2, processing_steps=2)),
        add_aggr=_functions_d(no.mpnn(g, params, steps=1, processing_steps=1, aggr="add"),
                              no.mpnn_backward(p(go), g, params, steps=1, processing_steps=1, aggr="add")),
        no_rounds=_functions_d(no.mpnn(g, params, steps=0, processing_steps=1),
                               no.mpnn_backward(p(go), g, params, steps=0, processing_steps=1))), form="scalar")


@lane("fn-neuralops-operators")
def _(ml, X, yc, yr, Xh=None):
    """spectral_conv1d forward and backward on a 16-point radix line (2 x 3 channels in, 4 out, 5 modes) and a
    7-point Bluestein line (3 modes); spectral_conv2d forward and backward on an 8 x 6 plane (modes (2, 3)) and a
    7 x 5 Bluestein plane (modes (3, 2)); deeponet forward and backward with relu (two branch and two trunk layers)
    and with tanh (one layer each)."""
    no = ml.neuralops
    xa = np.ascontiguousarray(_functions_mat(X, 6, 16, "fn-neuralops:sx").reshape(2, 3, 16))
    wa = np.ascontiguousarray(_no_w(X, 3 * 4 * 5, 2, "fn-neuralops:sw").reshape(3, 4, 5, 2))
    ga = np.ascontiguousarray(_functions_mat(X, 8, 16, "fn-neuralops:sg").reshape(2, 4, 16))
    xb = np.ascontiguousarray(_functions_mat(X, 2, 7, "fn-neuralops:sxb").reshape(1, 2, 7))
    wb = np.ascontiguousarray(_no_w(X, 2 * 2 * 3, 2, "fn-neuralops:swb").reshape(2, 2, 3, 2))
    gb = np.ascontiguousarray(_functions_mat(X, 2, 7, "fn-neuralops:sgb").reshape(1, 2, 7))
    u = _functions_mat(X, 3, 9, "fn-neuralops:u")
    yq = _functions_mat(X, 11, 2, "fn-neuralops:y")
    bw = [_no_w(X, 6, 9, "fn-neuralops:bw0"), _no_w(X, 5, 6, "fn-neuralops:bw1")]
    bb = [_no_v(X, 6, "fn-neuralops:bb0"), _no_v(X, 5, "fn-neuralops:bb1")]
    tw = [_no_w(X, 4, 2, "fn-neuralops:tw0"), _no_w(X, 5, 4, "fn-neuralops:tw1")]
    tb = [_no_v(X, 4, "fn-neuralops:tb0"), _no_v(X, 5, "fn-neuralops:tb1")]
    dg = _functions_mat(X, 3, 11, "fn-neuralops:dg")
    x2 = np.ascontiguousarray(_functions_mat(X, 2 * 2 * 8, 6, "fn-neuralops:x2").reshape(2, 2, 8, 6))
    w2 = np.ascontiguousarray(_no_w(X, 2 * 3 * 4 * 3, 2, "fn-neuralops:w2").reshape(2, 3, 4, 3, 2))
    g2 = np.ascontiguousarray(_functions_mat(X, 2 * 3 * 8, 6, "fn-neuralops:g2").reshape(2, 3, 8, 6))
    x3 = np.ascontiguousarray(_functions_mat(X, 7, 5, "fn-neuralops:x3").reshape(1, 1, 7, 5))
    w3 = np.ascontiguousarray(_no_w(X, 1 * 2 * 6 * 2, 2, "fn-neuralops:w3").reshape(1, 2, 6, 2, 2))
    g3 = np.ascontiguousarray(_functions_mat(X, 2 * 7, 5, "fn-neuralops:g3").reshape(1, 2, 7, 5))
    # the one-layer nets of the tanh part: a 4-wide branch layer (the first four rows of bw[0]) and the trunk's
    # first layer
    tb1w = [np.ascontiguousarray(bw[0][:4])]
    tb1b = [np.ascontiguousarray(bb[0][:4])]
    tw1w = [tw[0]]
    tw1b = [tb[0]]
    return _functions_resident(ml, "neuralops.spectral_conv1d", lambda p: dict(
        spectral=_functions_d(no.spectral_conv1d(p(xa), wa), no.spectral_conv1d_backward(p(ga), p(xa), wa)),
        spectral_bluestein=_functions_d(no.spectral_conv1d(p(xb), wb),
                                        no.spectral_conv1d_backward(p(gb), p(xb), wb)),
        spectral2d=_functions_d(no.spectral_conv2d(p(x2), w2), no.spectral_conv2d_backward(p(g2), p(x2), w2)),
        spectral2d_bluestein=_functions_d(no.spectral_conv2d(p(x3), w3),
                                          no.spectral_conv2d_backward(p(g3), p(x3), w3)),
        deeponet_relu=_functions_d(no.deeponet(p(u), p(yq), bw, bb, tw, tb, 0.3),
                                   no.deeponet_backward(p(dg), p(u), p(yq), bw, bb, tw, tb, 0.3)),
        deeponet_tanh=_functions_d(no.deeponet(p(u), p(yq), tb1w, tb1b, tw1w, tw1b, -0.2, activation="tanh"),
                                   no.deeponet_backward(p(dg), p(u), p(yq), tb1w, tb1b, tw1w, tw1b, -0.2,
                                                        activation="tanh"))), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-neuralops-graph", "fn-neuralops-gat", "fn-neuralops-mpnn",
            "fn-neuralops-operators")
