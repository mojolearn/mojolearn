# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nf-leftovers-2's IDENTITY LANES (2026-12-02): mojolearn.neuralops' graph convolutions and 1-D spectral
# convolution as Sequential layer kinds (codes 100..104, autograd/nn_graph_kinds.mojo), each model trained ONE seeded
# step (one full unshuffled batch), digesting the loss, the updated parameters and the predictions on the training
# and held-out samples. The layers run the neuralops programs through the model's executor (OP_NGK_STEP, the FFT
# family's passes) and their backward programs (NgkRules), so these lanes are what prove those programs trained
# inside a model. Executed by tools/identity_break.py in its own namespace like every fragment (see sequence.py's
# header); `_composed`, `_sequence_tape_*`, `_fit` and `_batch_decl` resolve when the lane runs.

#: a 6-node ring with two chords, PyG's (2, E) edge index (source row first)
_NGK_GRAPH = ((0, 1, 2, 3, 4, 5, 0, 2), (1, 2, 3, 4, 5, 0, 3, 5))


def _composed_graph(ml, shape, build, stream):
    """_composed (sequence.py) for graph layers: one sample (one graph is one batch) and graph= on fit and
    predict."""
    B = _sequence_tape_binding(ml)
    width = int(np.prod(shape))
    x = _sequence_tape_seeded(B, (1, width), 43, stream)
    xh = _sequence_tape_seeded(B, (1, width), 47, stream)
    y = _sequence_tape_seeded(B, (1, 1), 53, stream)
    ei = np.array(_NGK_GRAPH, dtype=np.int64)
    m = build(ml.Sequential(numeric_mode="identical", input_shape=shape))
    m = m.compile(loss="mse", optimizer="sgd", lr=0.01)
    m = m.fit(x, y, epochs=1, batch_size=1, shuffle=False, seed=0, graph=ei)
    d = lambda a: _sequence_tape_digest(B, a)
    return _fit(dict(loss=d(np.asarray(m.loss_curve_, dtype=np.float32)), params=d(m.params_),
                     pred=d(m.predict(x, graph=ei)), held_pred=d(m.predict(xh, graph=ei))))


@lane("sequence-composed-graph")
def _(ml, X, yc, yr, Xh=None):
    """The four graph layers in one model over (6, 3) node samples and the ring graph: gcn_conv(4), relu,
    sage_conv(4), gat_conv(2, heads=2), gin_conv(6, 3, eps=0.25), flatten, linear(1), one seeded step."""
    return _composed_graph(ml, (6, 3), lambda m: m.gcn_conv(4).relu().sage_conv(4).gat_conv(2, heads=2)
                           .gin_conv(6, 3, eps=0.25).flatten().linear(1), 6)


@lane("sequence-composed-spectral")
def _(ml, X, yc, yr, Xh=None):
    """Two 1-D spectral convolutions over (2, 16) samples: spectral_conv1d(4, 4), gelu, spectral_conv1d(2, 4),
    flatten, linear(1), one seeded step."""
    return _composed(ml, (2, 16), lambda m: m.spectral_conv1d(4, 4).gelu().spectral_conv1d(2, 4).flatten().linear(1),
                     7)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-graph", "sequence-composed-spectral")
