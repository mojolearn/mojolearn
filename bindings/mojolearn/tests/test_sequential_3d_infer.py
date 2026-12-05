# SPDX-License-Identifier: Apache-2.0
"""Public boundary of lane nn-3d-infer (2026-11-29): Sequential.batch_norm3d, instance_norm3d and flip,
ops.Session.flip, and Sequential.sliding_window_inference. The descriptions the calls write, the refusals in words,
the returned objects, and NumPy oracles of what the native calls compute: np.flip for flip, and for the sliding
window MONAI's procedure written out with the model's own predict on each window (pad, windows, importance map,
blend, crop; nnU-Net's mirror combinations). The kernels' words, host against device, are the native check
checks/native_tests/nn_3d_infer.mojo."""
import itertools

import numpy as np
import pytest

import mojolearn
from mojolearn import ops
from mojolearn._x_sequence_unet import UNet


def _kinds(model):
    return [layer[0] for layer in model.layers]


# ---------------------------------------------------------------- the layers
def test_3d_layers_describe_their_arguments():
    m = (mojolearn.Sequential(input_shape=(2, 3, 4, 4)).batch_norm3d(2, momentum=0.25)
         .instance_norm3d(2, affine=True, track_running_stats=True).flip((1, -1)).flatten().linear(1))
    assert _kinds(m) == ["batch_norm", "instance_norm", "flip", "flatten", "linear"]
    assert m.layers[0][1][0] == 2 and m.layers[0][1][2] == 3
    assert np.int32(m.layers[0][1][1]).view(np.float32) == np.float32(0.25)
    assert m.layers[1][1][2:5] == (3, 1, 1)
    assert m.layers[2][1][0] == (1 << 0) | (1 << 8)   # dim 1 -> sample axis 0; dim -1 -> the last axis


@pytest.mark.parametrize("call,message", [
    (lambda m: m.flip(0), "batch axis"),
    (lambda m: m.flip((1, 1)), "twice"),
    (lambda m: m.flip(9), r"\[-8, 8\]"),
    (lambda m: m.flip(()), "at least one"),
    (lambda m: m.batch_norm3d(2, momentum=2.0), "momentum"),
    (lambda m: m.batch_norm3d(2, momentum=None), "momentum=None"),  # torch's cumulative average, not built
    (lambda m: m.batch_norm3d(2, affine=False), "affine=False"),
    (lambda m: m.batch_norm3d(2, track_running_stats=False), "track_running_stats=False"),
    (lambda m: m.instance_norm3d(2, momentum=None), "momentum=None"),
])
def test_3d_layer_refusals_at_add(call, message):
    with pytest.raises(Exception, match=message):
        call(mojolearn.Sequential(input_shape=(2, 3, 4, 4)))


@pytest.mark.parametrize("build,shape,message", [
    (lambda m: m.batch_norm3d(2), (2, 4, 4), r"\(channels, depth, height, width\)"),
    (lambda m: m.instance_norm3d(2), (2, 4, 4), r"\(channels, depth, height, width\)"),
    (lambda m: m.flip(4), (2, 4, 4), "sample axes"),
    (lambda m: m.flip((-1, 3)), (2, 4, 4), "twice"),
])
def test_3d_layer_refusals_at_fit(build, shape, message):
    m = build(mojolearn.Sequential(input_shape=shape)).flatten().linear(1).compile()
    with pytest.raises(Exception, match=message):
        m.fit(np.zeros((4,) + shape, np.float32), np.zeros((4, 1), np.float32), epochs=1)


def test_flip_layer_predictions_are_the_flipped_linear_model():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 2, 3, 4)).astype(np.float32)
    y = rng.standard_normal((8, 1)).astype(np.float32)
    flipped = mojolearn.Sequential(input_shape=(2, 3, 4), numeric_mode="identical").flip((1, 3)).flatten().linear(1)
    flipped = flipped.compile(loss="mse", optimizer="sgd", lr=0.01).fit(x, y, epochs=2, batch_size=4, shuffle=False)
    plain = mojolearn.Sequential(input_shape=(2, 3, 4), numeric_mode="identical").flatten().linear(1)
    plain = plain.compile(loss="mse", optimizer="sgd", lr=0.01)
    plain = plain.fit(np.ascontiguousarray(np.flip(x, (1, 3))), y, epochs=2, batch_size=4, shuffle=False)
    # the same arithmetic on the flipped input: the same parameters and predictions, word for word
    assert np.array_equal(np.asarray(flipped.params_), np.asarray(plain.params_))
    assert np.array_equal(np.asarray(flipped.predict(x)), np.asarray(plain.predict(np.flip(x, (1, 3)).copy())))


def test_3d_norm_model_fits_finite_and_saves_its_statistics(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 1, 4, 4, 4)).astype(np.float32)
    y = rng.standard_normal((8, 1)).astype(np.float32)
    m = (mojolearn.Sequential(input_shape=(1, 4, 4, 4)).conv3d(2, 3, padding=1).batch_norm3d(2).relu()
         .instance_norm3d(2, affine=True, track_running_stats=True).adaptive_avg_pool3d(1).flatten().linear(1)
         .compile(loss="mse", optimizer="adam", lr=0.01))
    m.fit(x, y, epochs=2, batch_size=4, shuffle=False)
    out = np.asarray(m.predict(x))
    assert out.shape == (8, 1) and np.all(np.isfinite(out))  # predict keeps the target's shape (y is (8, 1); Sequential._y_1d)
    state = m.state_dict()
    for name in ("1.running_mean", "1.running_var", "3.running_mean", "3.running_var", "3.weight", "3.bias"):
        assert name in state
    path = tmp_path / "m.ckpt"
    m.save_checkpoint(str(path))
    back = mojolearn.Sequential.from_checkpoint(str(path))
    assert np.array_equal(np.asarray(back.predict(x)), out)


# ---------------------------------------------------------------- Session.flip
def test_session_flip_matches_numpy_and_its_gradient_is_flipped():
    x0 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    c0 = (np.arange(24, dtype=np.float32) * 0.5 - 3.0).reshape(2, 3, 4)
    with ops.Session(record=True, numeric_mode="identical") as s:
        x = s.tensor(x0, requires_grad=True)
        y = s.flip(x, (0, -1))
        assert np.array_equal(np.asarray(s.numpy(y)), np.flip(x0, (0, 2)))
        p = s.flip(s.permute(x, (2, 0, 1)), 1)
        assert np.array_equal(np.asarray(s.numpy(p)), np.flip(np.transpose(x0, (2, 0, 1)), 1))
        s.backward(s.sum(s.mul(y, s.tensor(c0))))
        assert np.array_equal(np.asarray(s.grad(x)), np.flip(c0, (0, 2)))


@pytest.mark.parametrize("dims,message", [((0, 0), "twice"), ((3,), r"\[-3, 3\)")])
def test_session_flip_refusals(dims, message):
    with ops.Session(numeric_mode="identical") as s:
        x = s.tensor(np.zeros((2, 3, 4), np.float32))
        with pytest.raises(Exception, match=message):
            s.flip(x, dims)


# ---------------------------------------------------------------- sliding-window inference
def _fitted_unet(size=4):
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 1, size, size)).astype(np.float32)
    labels = rng.integers(0, 2, (4, size, size))
    y = np.ascontiguousarray(np.moveaxis(np.eye(2, dtype=np.float32)[labels], -1, 1))
    m = UNet(1, 2, size, depth=1, base_channels=2, numeric_mode="identical")
    return m.compile(loss="dice_ce", optimizer="sgd", lr=0.05).fit(x, y, epochs=1, batch_size=4, shuffle=False)


def _starts(size, window, step):
    if size <= window:
        return [0]
    n = -(-(size - window) // step) + 1
    return [min(i * step, size - window) for i in range(n)]


def _gaussian(window, sigma_scale):
    w = None
    for k, r in enumerate(window):
        x = np.arange(r, dtype=np.float32) - np.float32((r - 1) / 2.0)
        g = np.exp(x ** 2 / np.float32(-2.0 * (r * sigma_scale) ** 2)).astype(np.float32)
        w = g if w is None else w[..., None] * g
    return np.maximum(w, max(float(w.min()), 1e-3)).astype(np.float32)


def _oracle(model, X, window, overlap=0.25, mode="constant", sigma_scale=0.125, padding_mode="constant", cval=0.0,
            mirror_axes=None):
    """MONAI's sliding_window_inference with nnU-Net's mirroring, in float64, each window predicted by `model`."""
    r = len(window)
    spatial = X.shape[2:]
    pads = [max(w - s, 0) for w, s in zip(window, spatial)]
    widths = [(0, 0), (0, 0)] + [(p // 2, p - p // 2) for p in pads]
    np_mode = {"constant": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}[padding_mode]
    kw = {"constant_values": cval} if np_mode == "constant" else {}
    P = np.pad(X, widths, mode=np_mode, **kw)
    psize = P.shape[2:]
    steps = [max(int(w * (1 - overlap)), 1) for w in window]
    weight = np.ones(window, np.float64) if mode == "constant" else _gaussian(window, sigma_scale).astype(np.float64)
    axes = [] if mirror_axes is None else list(np.atleast_1d(mirror_axes))
    combos = [()] + [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]
    oc = model.n_outputs_ // int(np.prod(window))
    num = np.zeros((X.shape[0], oc) + psize)
    den = np.zeros(psize)
    for corner in itertools.product(*[_starts(s, w, st) for s, w, st in zip(psize, window, steps)]):
        sl = tuple(slice(c, c + w) for c, w in zip(corner, window))
        patch = P[(slice(None), slice(None)) + sl]
        acc = 0.0
        for combo in combos:
            flip_axes = tuple(a + 2 for a in combo)
            inp = np.ascontiguousarray(np.flip(patch, flip_axes) if combo else patch)
            pred = np.asarray(model.predict(inp), np.float64).reshape((X.shape[0], oc) + tuple(window))
            acc = acc + (np.flip(pred, flip_axes) if combo else pred)
        num[(slice(None), slice(None)) + sl] += weight * (acc / len(combos))
        den[sl] += weight
    out = num / den
    crop = tuple(slice(p // 2, p // 2 + s) for p, s in zip(pads, spatial))
    return out[(slice(None), slice(None)) + crop]


@pytest.mark.parametrize("kw", [
    dict(),
    dict(overlap=0.5, mode="gaussian"),
    dict(overlap=0.5, mirror_axes=(0, 1), sw_batch_size=3),
    dict(padding_mode="reflect"),
    dict(padding_mode="replicate", mode="gaussian", sigma_scale=0.25),
    dict(padding_mode="circular"),
    dict(cval=0.5),
])
def test_sliding_window_matches_the_monai_procedure(kw):
    m = _fitted_unet()
    shape = (2, 1, 3, 6) if "padding_mode" in kw or "cval" in kw else (2, 1, 7, 5)
    X = np.random.default_rng(3).standard_normal(shape).astype(np.float32)
    out = m.sliding_window_inference(X, **kw)
    assert isinstance(out, np.ndarray) and out.dtype == np.float32 and out.shape == (2, 2) + shape[2:]
    ref = _oracle(m, X, (4, 4), **{k: v for k, v in kw.items() if k != "sw_batch_size"})
    assert np.allclose(out, ref, rtol=1e-4, atol=1e-5)


def test_sliding_window_takes_a_weight_map_and_a_3d_model():
    m = _fitted_unet()
    X = np.random.default_rng(4).standard_normal((1, 1, 6, 5)).astype(np.float32)
    wmap = np.random.default_rng(5).uniform(0.25, 1.0, (4, 4)).astype(np.float32)
    out = m.sliding_window_inference(X, roi_weight_map=wmap)
    rng = np.random.default_rng(6)
    x3 = rng.standard_normal((4, 1, 4, 4, 4)).astype(np.float32)
    y3 = np.ascontiguousarray(np.moveaxis(np.eye(2, dtype=np.float32)[rng.integers(0, 2, (4, 4, 4, 4))], -1, 1))
    m3 = (mojolearn.Sequential(input_shape=(1, 4, 4, 4), numeric_mode="identical").conv3d(2, 3, padding=1).relu()
          .conv3d(2, 1).compile(loss="dice_ce", optimizer="sgd", lr=0.05).fit(x3, y3, epochs=1, batch_size=4))
    V = rng.standard_normal((1, 1, 6, 3, 5)).astype(np.float32)
    out3 = m3.sliding_window_inference(V, overlap=0.5, mode="gaussian", padding_mode="replicate", mirror_axes=2)
    assert out3.shape == (1, 2, 6, 3, 5)
    ref3 = _oracle(m3, V, (4, 4, 4), overlap=0.5, mode="gaussian", padding_mode="replicate", mirror_axes=2)
    assert np.allclose(out3, ref3, rtol=1e-4, atol=1e-5)
    assert out.shape == (1, 2, 6, 5) and np.all(np.isfinite(out))


@pytest.mark.parametrize("kw,message", [
    (dict(progress=True), "progress"),
    (dict(process_fn=lambda x: x), "process_fn|native input types"),  # admission refuses the callable first
    (dict(buffer_steps=2), "buffer_steps"),
    (dict(with_coord=True), "with_coord"),
    (dict(device="cpu"), "sw_device and device"),
    (dict(roi_size=8), "roi_size must equal"),
    (dict(roi_size=(None, 0)), "roi_size must equal"),  # MONAI: None / <= 0 is the volume's size (6, not the window)
    (dict(buffer_dim="x"), "buffer_dim must be an integer"),
    (dict(overlap=1.0), r"overlap must be in \[0, 1\)"),
    (dict(sigma_scale=0.0), "sigma_scale"),
    (dict(mode="median"), "mode must be one of"),
    (dict(padding_mode="zeros"), "padding_mode must be one of"),
    (dict(dtype="bfloat16"), "dtype must be"),  # fp16-infer-2: dtype= (was precision=, float32 only)
    (dict(mirror_axes=(2,)), "mirror_axes must be spatial axes"),
    (dict(mirror_axes=(0, 0)), "twice"),
    (dict(sw_batch_size=0), "sw_batch_size"),
    (dict(roi_weight_map=np.ones((3, 3), np.float32)), "roi_weight_map"),
])
def test_sliding_window_refusals(kw, message):
    m = _fitted_unet()
    X = np.zeros((1, 1, 6, 6), np.float32)
    with pytest.raises(Exception, match=message):
        m.sliding_window_inference(X, **kw)


def test_sliding_window_refuses_other_models_and_inputs():
    m = _fitted_unet()
    with pytest.raises(Exception, match=r"n_volumes, 1,"):
        m.sliding_window_inference(np.zeros((1, 2, 6, 6), np.float32))
    with pytest.raises(Exception, match="fit"):
        UNet(1, 2, 4, depth=1, base_channels=2).sliding_window_inference(np.zeros((1, 1, 6, 6), np.float32))
    v = mojolearn.Sequential(input_shape=(1, 4, 4)).flatten().linear(2).compile(loss="mse")
    v.fit(np.zeros((4, 1, 4, 4), np.float32), np.zeros((4, 2), np.float32), epochs=1)
    with pytest.raises(Exception, match="window"):
        v.sliding_window_inference(np.zeros((1, 1, 6, 6), np.float32))
