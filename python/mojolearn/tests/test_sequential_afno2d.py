# SPDX-License-Identifier: Apache-2.0
"""Public boundary of lane fft-3 (2026-11-29): FourCastNet's AFNO2D as a Sequential layer, `Sequential.afno2d` and
the `AFNO2D` layer object. Its arguments and defaults are FourCastNet's; the layer object appends exactly the layer
the method appends; refusals are in clear words; the parameters have FourCastNet's names and shapes; and a model's
prediction equals a float64 numpy oracle of FourCastNet's `AFNO2D.forward` (numpy's FFT the independent oracle)
followed by the model's own linear layer, read back from its state_dict. The tape numerics of the block (central
differences, host against device words) are checked natively (checks/native_tests/spectral_tape.mojo)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import Sequential


def _samples(n, shape, seed=0):
    return (np.random.default_rng(seed).standard_normal((n,) + shape) * 0.5).astype(np.float32)


def _fit_once(model, x):
    y = np.linspace(-1, 1, len(x), dtype=np.float32)
    model.compile(loss="mse", optimizer="sgd", lr=0.01)
    model.fit(x, y, epochs=1, batch_size=len(x), shuffle=False, seed=0)
    return model.predict(x)


def _softshrink(v, lam):
    return np.sign(v) * np.maximum(np.abs(v) - lam, 0.0)


def _afno_reference(x, w1, b1, w2, b2, num_blocks, lam, fraction):
    """FourCastNet's AFNO2D.forward in float64 (x (B, H, W, C), parameters with a leading real/imaginary axis)."""
    x = x.astype(np.float64)
    w1, b1, w2, b2 = (np.asarray(p, np.float64) for p in (w1, b1, w2, b2))
    B, H, W, C = x.shape
    bs = C // num_blocks
    wf = W // 2 + 1
    modes = np.fft.rfft2(x, axes=(1, 2), norm="ortho").reshape(B, H, wf, num_blocks, bs)
    total = H // 2 + 1
    kept = int(total * fraction)
    rows, cols = slice(total - kept, total + kept), slice(None, kept)
    hd = w1.shape[-1]
    o1r = np.zeros((B, H, wf, num_blocks, hd))
    o1i = np.zeros_like(o1r)
    o2r = np.zeros((B, H, wf, num_blocks, bs))
    o2i = np.zeros_like(o2r)
    xr, xi = modes.real[:, rows, cols], modes.imag[:, rows, cols]
    mul = lambda a, w: np.einsum("...bi,bio->...bo", a, w)  # noqa: E731
    o1r[:, rows, cols] = np.maximum(mul(xr, w1[0]) - mul(xi, w1[1]) + b1[0], 0.0)
    o1i[:, rows, cols] = np.maximum(mul(xi, w1[0]) + mul(xr, w1[1]) + b1[1], 0.0)
    o2r[:, rows, cols] = mul(o1r[:, rows, cols], w2[0]) - mul(o1i[:, rows, cols], w2[1]) + b2[0]
    o2i[:, rows, cols] = mul(o1i[:, rows, cols], w2[0]) + mul(o1r[:, rows, cols], w2[1]) + b2[1]
    y = (_softshrink(o2r, lam) + 1j * _softshrink(o2i, lam)).reshape(B, H, wf, C)
    return np.fft.irfft2(y, s=(H, W), axes=(1, 2), norm="ortho") + x


def test_public_name_and_defaults():
    assert mojolearn.AFNO2D is not None
    a = Sequential(input_shape=(4, 6, 8)).afno2d(8)
    b = Sequential(input_shape=(4, 6, 8)).afno2d(8, num_blocks=8, sparsity_threshold=0.01,
                                                 hard_thresholding_fraction=1, hidden_size_factor=1)
    assert a.layers == b.layers
    assert [layer[0] for layer in a.layers] == ["afno2d"]


def test_layer_object_appends_the_method_layer():
    a = Sequential(input_shape=(4, 6, 4)).add(mojolearn.AFNO2D(4, num_blocks=2, sparsity_threshold=0.02,
                                                                hard_thresholding_fraction=0.5,
                                                                hidden_size_factor=2))
    b = Sequential(input_shape=(4, 6, 4)).afno2d(4, num_blocks=2, sparsity_threshold=0.02,
                                                 hard_thresholding_fraction=0.5, hidden_size_factor=2)
    assert a.layers == b.layers


@pytest.mark.parametrize("make, message", [
    (lambda: mojolearn.AFNO2D(6, num_blocks=4), "should be divisible by num_blocks"),
    (lambda: mojolearn.AFNO2D(4, num_blocks=2, hard_thresholding_fraction=1.5), "hard_thresholding_fraction"),
    (lambda: mojolearn.AFNO2D(4, num_blocks=2, sparsity_threshold=-0.1), "sparsity_threshold"),
    (lambda: mojolearn.AFNO2D(0), "hidden_size"),
    (lambda: mojolearn.AFNO2D(4, num_blocks=2, hidden_size_factor=0), "hidden_size_factor"),
])
def test_construction_refusals(make, message):
    with pytest.raises(Exception, match=message):
        make()


def test_input_refusals():
    with pytest.raises(Exception, match="hidden_size=8 but its input has 4 channels"):
        _fit_once(Sequential(input_shape=(4, 6, 4)).afno2d(8).flatten().linear(1), _samples(2, (4, 6, 4)))
    with pytest.raises(Exception, match="height, width, hidden_size"):
        _fit_once(Sequential(input_shape=(6, 4)).afno2d(4, num_blocks=2).flatten().linear(1), _samples(2, (6, 4)))


def test_parameters_have_fourcastnets_shapes():
    m = Sequential(input_shape=(4, 6, 4)).afno2d(4, num_blocks=2, hidden_size_factor=2).flatten().linear(1)
    _fit_once(m, _samples(2, (4, 6, 4)))
    sd = m.state_dict()
    assert tuple(np.asarray(sd["0.w1"]).shape) == (2, 2, 2, 4)
    assert tuple(np.asarray(sd["0.b1"]).shape) == (2, 2, 4)
    assert tuple(np.asarray(sd["0.w2"]).shape) == (2, 2, 4, 2)
    assert tuple(np.asarray(sd["0.b2"]).shape) == (2, 2, 2)
    assert np.isfinite(m.params_).all()


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_prediction_matches_fourcastnet(fraction):
    shape = (4, 6, 4)
    x = _samples(3, shape, seed=3)
    m = (Sequential(input_shape=shape, numeric_mode="identical")
         .afno2d(4, num_blocks=2, sparsity_threshold=0.01, hard_thresholding_fraction=fraction).flatten().linear(1))
    got = np.asarray(_fit_once(m, x), np.float64).reshape(-1)
    sd = {k: np.asarray(v, np.float64) for k, v in m.state_dict().items()}
    mixed = _afno_reference(x, sd["0.w1"], sd["0.b1"], sd["0.w2"], sd["0.b2"], 2, 0.01, fraction)
    want = mixed.reshape(len(x), -1) @ sd["2.weight"].reshape(1, -1).T + sd["2.bias"].reshape(1)
    np.testing.assert_allclose(got, want.reshape(-1), rtol=0, atol=1e-4 * max(1.0, float(np.abs(want).max())))
