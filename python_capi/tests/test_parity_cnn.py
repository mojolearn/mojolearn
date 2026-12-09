# SPDX-License-Identifier: Apache-2.0
"""The CNN layers and CNNClassifier called again and again in ONE process: what the old package's
bindings/mojolearn/tests/test_x_cnn_repeat.py (last at e8b04101e1^) checked and no current file did (audit
parity-tests E, chunk 2). Each operation runs at a LARGE shape, a SMALL one and the large one again (a workspace that
grows, is reused smaller and reused again) and must return the same bits for the same input every time. The layers'
values against float64 references are the native checks (src/checks/native_tests/cnn_conv.mojo, cnn_pool.mojo,
cnn_blocks.mojo, cnn_batchnorm.mojo, xcnn_graph_numeric.mojo, cnn_trainer.mojo); the old test's resident `_r`
entries and their buffer handles (`x_cnn_res_*`) were bindings of the old package (gone with it).

Expected values are the first large call's own outputs, never recomputed. Runs on the column the package loaded.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`); inside one test the three calls are in order, which is
the subject."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _x(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _thrice(run, big, small):
    """run(size) -> tuple of arrays; big, small, big again: the two big calls agree word for word."""
    first = run(big)
    run(small)
    again = run(big)
    assert len(first) == len(again)
    for a, b in zip(first, again):
        _same(a, b)
    return first


def test_conv_repeat():
    def conv(n):
        c = ml.Conv2d(5, 7, 3, padding=1, random_state=1)
        y = np.asarray(c.forward(_x((n, 5, 12, 12), n)))
        dx = c.backward(_x(y.shape, n + 1))
        return y, dx, c.grad_weight_, c.grad_bias_
    _thrice(conv, 24, 2)


def test_pools_repeat():
    def pools(n):
        x = _x((n, 3, 8, 8), n)
        out = []
        for layer in (ml.MaxPool2d(2), ml.AvgPool2d(3, stride=2, padding=1)):
            y = np.asarray(layer.forward(x))
            out += [y, layer.backward(_x(y.shape, 3))]
        return tuple(out)
    _thrice(pools, 40, 1)


def test_batchnorm_and_basic_block_repeat():
    def bn_blk(n):
        x = _x((n, 4, 6, 6), n)
        bn = ml.BatchNorm2d(4)
        y = np.asarray(bn.forward(x))
        blk = ml.BasicBlock(4, 6, stride=2, random_state=2)
        z = np.asarray(blk.forward(x))
        return y, bn.backward(_x(y.shape, 5)), z, blk.backward(_x(z.shape, 6))
    _thrice(bn_blk, 32, 2)


def test_graph_layers_repeat():
    def graph(n):
        rng = np.random.default_rng(n)
        e = rng.integers(0, n, (2, 4 * n))
        h = _x((n, 5), n)
        out = []
        for layer in (ml.GCNConv(5, 3, random_state=0), ml.SAGEConv(5, 3, random_state=0)):
            y = np.asarray(layer.forward(h, e))
            out += [y, layer.backward(_x(y.shape, 9))]
        return tuple(out)
    _thrice(graph, 50, 3)


def _fit(n, **kw):
    X = _x((n, 2 * 6 * 6), n)
    y = (X[:, :36].sum(1) > 0).astype(int) + (X[:, 36:].sum(1) > 0).astype(int)
    m = ml.CNNClassifier((2, 6, 6), conv_channels=(3, 4), batch_size=32, max_iter=2, random_state=0, **kw).fit(X, y)
    weights = m.weights() if callable(m.weights) else m.weights
    return (np.asarray(m.losses_), *[np.asarray(w) for w in weights], m.predict_proba(X))


@pytest.mark.parametrize("kw", [dict(), dict(optimizer="adam", learning_rate=0.01)], ids=["sgd", "adam"])
def test_trainer_repeat(kw):
    _thrice(lambda n: _fit(n, **kw), 100, 7)
