# SPDX-License-Identifier: Apache-2.0
"""Public boundary of lane nn-unet-2 (2026-11-28): `UNet(...)` and `Sequential.compile(loss="dice" | "dice_ce")`.
The layers UNet builds, its refusals in clear words, the dice losses against a float64 NumPy oracle on a model
without normalization (so the loss of the first full batch is the loss of the logits `predict` returns after a
step of a learning rate too small to move a float32 parameter), finite small fits, masks given per sample as
(classes, height, width), the dice refusals, and the save / load round trip. The tape-level numerics (the
hand-checked Dice terms, host against device words) are checked natively (checks/native_tests/nn_seg_losses.mojo)."""
# Oracle row (lane oracle-G6): UNet by its layer sequence against Ronneberger et al.'s architecture
# (test_unet_layers_transposed_batch, test_unet_norm_and_bilinear).
# oracle-invariant: mojolearn.UNet

import numpy as np
import pytest

from mojolearn import Sequential
from mojolearn._x_sequence_unet import UNet


def masks(n, classes, size, seed=0):
    """(n, classes, size, size) one-hot masks (one class: 0/1)."""
    rng = np.random.default_rng(seed)
    if classes == 1:
        return (rng.random((n, 1, size, size)) > 0.5).astype(np.float32)
    labels = rng.integers(0, classes, (n, size, size))
    return np.ascontiguousarray(np.moveaxis(np.eye(classes, dtype=np.float32)[labels], -1, 1))


def images(n, size, seed=0):
    return np.random.default_rng(seed).standard_normal((n, 1, size, size)).astype(np.float32)


def names(model):
    return [layer[0] for layer in model.layers]


def test_unet_layers_transposed_batch():
    m = UNet(1, 3, 8, depth=2, base_channels=4, numeric_mode="identical")
    # `layers` records the layer kind, not the builder's name: batch_norm2d and instance_norm2d are recorded as
    # "batch_norm" / "instance_norm" with the spatial rank in their arguments (bindings/sequential_description_pack.mojo,
    # as test_sequential_blocks_boundary asserts for every Sequential)
    double = ["conv2d", "batch_norm", "relu"] * 2
    up = ["conv_transpose2d", "concat"]
    want = double + ["max_pool2d"] + double + ["max_pool2d"] + double + up + double + up + double + ["conv2d"]
    assert names(m) == want
    assert m.input_shape == (1, 8, 8)


@pytest.mark.parametrize("norm, layer", [("group", "group_norm"), ("instance", "instance_norm"), (None, None)])
def test_unet_norm_and_bilinear(norm, layer):
    m = UNet(2, 1, (4, 8), depth=1, base_channels=4, upsampling="bilinear", norm=norm, num_groups=2)
    got = names(m)
    assert got.count("upsample") == 1 and "conv_transpose2d" not in got
    if layer is None:
        assert got[:2] == ["conv2d", "relu"]
    else:
        assert got.count(layer) == 6
    assert m.input_shape == (2, 4, 8)


@pytest.mark.parametrize("kw, words", [
    (dict(size=6), "multiples of 2"),
    (dict(upsampling="nearest"), "upsampling"),
    (dict(norm="layer"), "norm"),
    (dict(norm="group", num_groups=3), "divisible by num_groups"),
    (dict(depth=0), "depth"),
    (dict(base_channels=0), "base_channels"),
])
def test_unet_refusals_in_words(kw, words):
    args = dict(size=8, depth=2, base_channels=4)
    args.update(kw)
    size = args.pop("size")
    with pytest.raises(Exception, match=words):
        UNet(1, 2, size, **args)


def _oracle_dice(logits, y, classes, ce):
    """float64 MONAI DiceLoss(softmax) / DiceCELoss of (n, classes, pixels) logits, reduction 'mean'."""
    z = logits.astype(np.float64)
    y = y.astype(np.float64)
    if classes == 1:
        p = 1 / (1 + np.exp(-z))
    else:
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
    inter = (p * y).sum(axis=2)
    loss = (1 - (2 * inter + 1e-5) / (p.sum(axis=2) + y.sum(axis=2) + 1e-5)).mean()
    if ce:
        if classes == 1:
            loss += np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))
        else:
            lp = z - z.max(axis=1, keepdims=True)
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            loss += -(y * lp).sum(axis=1).mean()
    return loss


@pytest.mark.parametrize("classes, loss", [(3, "dice"), (3, "dice_ce"), (1, "dice"), (1, "dice_ce")])
def test_dice_matches_a_float64_oracle(classes, loss):
    x = images(6, 4, seed=1)
    y = masks(6, classes, 4, seed=2)
    m = Sequential(numeric_mode="identical", input_shape=(1, 4, 4)).conv2d(4, 3, padding=1).tanh().conv2d(classes, 1)
    m = m.compile(loss=loss, optimizer="sgd", lr=1e-30).fit(x, y, epochs=1, batch_size=6, shuffle=False, seed=3)
    logits = np.asarray(m.predict(x)).reshape(6, classes, 16)
    want = _oracle_dice(logits, y.reshape(6, classes, 16), classes, loss == "dice_ce")
    assert m.loss_curve_[0] == pytest.approx(want, rel=1e-5, abs=1e-6)


def test_unet_trains_under_dice_ce_and_predicts_logits():
    x = images(8, 8, seed=4)
    y = masks(8, 2, 8, seed=5)
    m = UNet(1, 2, 8, depth=2, base_channels=4, numeric_mode="identical")
    m = m.compile(loss="dice_ce", optimizer="adam", lr=1e-2).fit(x, y, epochs=4, batch_size=4, seed=6)
    curve = np.asarray(m.loss_curve_)
    assert len(curve) == 4 and np.all(np.isfinite(curve)) and curve[-1] < curve[0]
    out = np.asarray(m.predict(x))
    assert out.shape == (8, 2 * 8 * 8) and np.all(np.isfinite(out))


def test_masks_flat_or_per_sample_give_the_same_words():
    x = images(4, 4, seed=7)
    y = masks(4, 2, 4, seed=8)
    a = UNet(1, 2, 4, depth=1, base_channels=2).compile(loss="dice", optimizer="sgd", lr=0.1)
    b = UNet(1, 2, 4, depth=1, base_channels=2).compile(loss="dice", optimizer="sgd", lr=0.1)
    a = a.fit(x, y, epochs=1, batch_size=4, shuffle=False, seed=9)
    b = b.fit(x, y.reshape(4, -1), epochs=1, batch_size=4, shuffle=False, seed=9)
    np.testing.assert_array_equal(a.params_, b.params_)
    v = UNet(1, 2, 4, depth=1, base_channels=2).compile(loss="dice", optimizer="sgd", lr=0.1)
    v = v.fit(x, y, epochs=1, batch_size=4, shuffle=False, seed=9, validation_data=(x, y))
    assert np.isfinite(v.validation_loss_curve_[0])


@pytest.mark.parametrize("change, words", [
    ("labels", "1 outputs but the model has 32"),
    ("linear_head", "end the model on a convolution"),
    ("softmax_head", "end the model on a convolution"),
    ("batchmean", "'mean' or 'sum'"),
    ("wrong_width", "outputs"),
])
def test_dice_refusals_in_words(change, words):
    x = images(4, 4, seed=10)
    y = masks(4, 2, 4, seed=11)
    m = Sequential(numeric_mode="identical", input_shape=(1, 4, 4)).conv2d(2, 1)
    kw = {}
    if change == "labels":
        y = np.arange(4) % 2
    elif change == "linear_head":
        m = Sequential(numeric_mode="identical", input_shape=(1, 4, 4)).flatten().linear(32)
        y = y.reshape(4, -1)
    elif change == "softmax_head":
        m = Sequential(numeric_mode="identical", input_shape=(1, 4, 4)).flatten().linear(32).softmax()
        y = y.reshape(4, -1)
    elif change == "batchmean":
        kw["reduction"] = "batchmean"
    elif change == "wrong_width":
        y = masks(4, 3, 4, seed=11)
    with pytest.raises(Exception, match=words):
        m.compile(loss="dice", **kw).fit(x, y, epochs=1)


def test_a_linear_layer_output_is_still_one_vector_per_sample():
    m = Sequential(numeric_mode="identical", input_shape=(3, 5)).linear(4).compile(loss="mse")
    with pytest.raises(Exception, match="one vector per sample"):
        m.fit(np.zeros((2, 3, 5), np.float32), np.zeros((2, 12), np.float32), epochs=1)


@pytest.mark.parametrize("bilinear, words", [(False, "one vector per sample"), (True, "add at least one Linear")])
def test_a_convolution_output_under_another_loss_is_refused_as_before(bilinear, words):
    # the parse refusals of before UNet, word for word, for every loss but dice and dice_ce
    m = UNet(1, 2, 4, depth=1, base_channels=2, upsampling="bilinear" if bilinear else "transposed")
    with pytest.raises(Exception, match=words):
        m.compile(loss="mse").fit(images(4, 4), masks(4, 2, 4).reshape(4, -1), epochs=1)


def test_a_convolution_output_is_refused_at_fit_and_predict_unless_segmentation():
    # decisions-fix-1: a model ending in a convolution is refused at every call that parses it, with the words
    # of before UNet, unless it is compiled with dice or dice_ce (or is UNet's, not compiled yet)
    x = images(4, 4, seed=15)
    y = masks(4, 2, 4, seed=16)
    plain = Sequential(numeric_mode="identical", input_shape=(1, 4, 4)).conv2d(2, 1)
    with pytest.raises(Exception, match="add at least one Linear layer"):
        plain.compile(loss="mse").fit(x, y.reshape(4, -1), epochs=1)
    fitted = plain.compile(loss="dice").fit(x, y, epochs=1, seed=17)
    assert np.asarray(fitted.predict(x)).shape == (4, 2 * 4 * 4)
    with pytest.raises(Exception, match="add at least one Linear layer"):
        fitted.compile(loss="mse").predict(x)
    # the UNet mark rides on the final convolution's scalar
    assert UNet(1, 2, 4, depth=1, base_channels=2).layers[-1][2] == 1.0


def test_unet_checkpoint_and_export_round_trip(tmp_path):
    x = images(4, 4, seed=12)
    y = masks(4, 3, 4, seed=13)
    m = UNet(1, 3, 4, depth=1, base_channels=2, norm="group", num_groups=2, numeric_mode="identical")
    m = m.compile(loss="dice_ce", optimizer="adam", lr=1e-2).fit(x, y, epochs=2, seed=14)
    want = np.asarray(m.predict(x))
    m.save_checkpoint(str(tmp_path / "u.ckpt"))
    back = Sequential.from_checkpoint(str(tmp_path / "u.ckpt"))
    assert names(back) == names(m)
    assert np.asarray(back.predict(x)).tobytes() == want.tobytes()
    a = m.fit(x, y, epochs=1, resume=True)
    b = back.fit(x, y, epochs=1, resume=True)
    np.testing.assert_array_equal(a.params_, b.params_)
    a.export(str(tmp_path / "u.mlx"))
    loaded = Sequential.load(str(tmp_path / "u.mlx"))
    assert np.asarray(loaded.predict(x)).tobytes() == np.asarray(a.predict(x)).tobytes()
