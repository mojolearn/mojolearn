# SPDX-License-Identifier: Apache-2.0
"""Public boundary of lane nn-layers-3d (2026-11-29): the layer objects `Conv3d`, `ConvTranspose2d`,
`ConvTranspose3d` and `Upsample` added with `Sequential.add(layer)`, the Sequential methods `conv_transpose3d`,
`upsample3d`, `batch_norm3d` and `instance_norm3d`, and `UNet` with a (depth, height, width) size. The layers each
form records, their refusals in clear words, output shapes, a small finite fit, and that a layer object appends
exactly the layer its method form appends. The tape numerics (float64 oracles, finite-difference gradients, host
against device words) are checked natively (checks/native_tests/nn_layers3d.mojo)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import Sequential


def names(model):
    return [layer[0] for layer in model.layers]


def volumes(n, shape, seed=0):
    return np.random.default_rng(seed).standard_normal((n,) + shape).astype(np.float32)


def fit_once(model, x):
    y = np.linspace(-1, 1, len(x), dtype=np.float32)
    model.compile(loss="mse", optimizer="sgd", lr=0.01)
    model.fit(x, y, epochs=1, batch_size=len(x), shuffle=False, seed=0)
    return model.predict(x)


def test_public_names_import():
    for name in ("Conv3d", "ConvTranspose2d", "ConvTranspose3d", "Upsample"):
        assert getattr(mojolearn, name) is not None


def test_layer_object_appends_the_method_layer():
    a = Sequential(input_shape=(2, 4, 4, 4)).add(mojolearn.Conv3d(2, 3, 3, padding=1))
    b = Sequential(input_shape=(2, 4, 4, 4)).conv3d(3, 3, padding=1)
    assert a.layers == b.layers
    a = Sequential(input_shape=(2, 3, 3)).add(mojolearn.ConvTranspose2d(2, 4, 2, stride=2))
    b = Sequential(input_shape=(2, 3, 3)).conv_transpose2d(4, 2, stride=2)
    assert a.layers == b.layers
    a = Sequential(input_shape=(2, 2, 2, 2)).add(mojolearn.ConvTranspose3d(2, 4, (1, 2, 2), stride=2))
    b = Sequential(input_shape=(2, 2, 2, 2)).conv_transpose3d(4, (1, 2, 2), stride=2)
    assert a.layers == b.layers


def test_upsample_object_chooses_by_rank():
    m = Sequential(input_shape=(1, 2, 2, 2)).add(mojolearn.Upsample(scale_factor=2))
    assert names(m) == ["upsample3d"]
    m = Sequential(input_shape=(1, 2, 2)).add(mojolearn.Upsample(scale_factor=2, mode="bilinear"))
    assert names(m) == ["upsample"]
    m = Sequential(input_shape=(1, 2, 2, 2)).add(mojolearn.Upsample(size=(3, 4, 5), mode="trilinear"))
    assert names(m) == ["upsample3d"]


def test_upsample_trilinear_method_is_upsample3d():
    a = Sequential(input_shape=(1, 2, 2, 2)).upsample(scale_factor=2, mode="trilinear")
    b = Sequential(input_shape=(1, 2, 2, 2)).upsample3d(scale_factor=2, mode="trilinear")
    assert a.layers == b.layers


def test_in_channels_is_checked():
    with pytest.raises(Exception, match="in_channels=3 but its input has 2 channels"):
        Sequential(input_shape=(2, 4, 4, 4)).add(mojolearn.Conv3d(3, 4, 3))
    with pytest.raises(Exception, match="input_shape"):
        Sequential().add(mojolearn.ConvTranspose3d(2, 4, 2))
    # after other layers: the channels the earlier layers give
    m = Sequential(input_shape=(1, 4, 4, 4)).conv3d(5, 3, padding=1).relu()
    m.add(mojolearn.ConvTranspose3d(5, 2, 2, stride=2))
    with pytest.raises(Exception, match="in_channels=4 but its input has 2 channels"):
        m.add(mojolearn.Conv3d(4, 1, 1))


@pytest.mark.parametrize("make, message", [
    (lambda: mojolearn.Conv3d(1, 2, 3, padding_mode="reflect"), "padding_mode must be 'zeros'"),
    (lambda: mojolearn.ConvTranspose3d(1, 2, 2, stride=2, output_padding=2), "output_padding must be smaller"),
    (lambda: mojolearn.ConvTranspose3d(1, 3, 2, groups=2), "groups must divide out_channels"),
    (lambda: mojolearn.ConvTranspose3d(1, 2, 2, dilation=200), "dilation must be at most 127"),
    (lambda: mojolearn.ConvTranspose2d(1, 2, (2, 3)), "kernel_size"),
    (lambda: mojolearn.Upsample(), "either size or scale_factor"),
    (lambda: mojolearn.Upsample(scale_factor=2, mode="bicubic"), "mode must be"),
    (lambda: mojolearn.Upsample(scale_factor=2, recompute_scale_factor=True), "recompute_scale_factor"),
    (lambda: mojolearn.Upsample(scale_factor=(2, 2, 3), mode="trilinear"), "scale_factor must be one positive"),
])
def test_construction_refusals(make, message):
    with pytest.raises(Exception, match=message):
        make()


def test_method_refusals():
    with pytest.raises(Exception, match="mode must be 'nearest' or 'trilinear'"):
        Sequential().upsample3d(scale_factor=2, mode="bilinear")
    with pytest.raises(Exception, match="align_corners"):
        Sequential().upsample3d(scale_factor=2, align_corners=True)
    with pytest.raises(Exception, match="ConvTranspose3d"):
        fit_once(Sequential(input_shape=(2, 4, 4)).conv_transpose3d(2, 2).flatten().linear(1), volumes(2, (2, 4, 4)))


def test_shapes_and_finite_fit():
    x = volumes(4, (2, 2, 3, 2))
    m = (Sequential(input_shape=(2, 2, 3, 2), numeric_mode="identical")
         .add(mojolearn.ConvTranspose3d(2, 4, 2, stride=2, output_padding=(1, 0, 1), groups=2)).relu()
         .add(mojolearn.Upsample(size=(6, 7, 6), mode="trilinear", align_corners=True))
         .batch_norm3d(4).instance_norm3d(4, affine=True).add(mojolearn.Conv3d(4, 1, 1)).flatten().linear(1))
    out = fit_once(m, x)
    assert out.shape == (4,) and np.isfinite(out).all()  # predict keeps the target's shape (fit_once's y is 1-D; Sequential._y_1d)
    assert np.isfinite(m.params_).all()


def test_conv_transpose3d_state_dict_layout():
    m = Sequential(input_shape=(4, 2, 2, 2)).conv_transpose3d(6, (1, 2, 3), groups=2).flatten().linear(1)
    fit_once(m, volumes(2, (4, 2, 2, 2)))
    sd = m.state_dict()
    assert sd["0.weight"].shape == (4, 3, 1, 2, 3)
    assert sd["0.bias"].shape == (6,)


def test_unet3d_layers_and_fit():
    m = mojolearn.UNet(1, 2, (2, 4, 4), depth=1, base_channels=2, numeric_mode="identical")
    double = ["conv3d", "batch_norm", "relu"] * 2
    assert names(m) == double + ["max_pool3d"] + double + ["conv_transpose3d", "concat"] + double + ["conv3d"]
    t = mojolearn.UNet(1, 2, (2, 4, 4), depth=1, base_channels=2, upsampling="trilinear", norm="instance")
    assert "upsample3d" in names(t) and "instance_norm" in names(t)
    x = volumes(2, (1, 2, 4, 4))
    labels = np.random.default_rng(1).integers(0, 2, (2, 2, 4, 4))
    y = np.ascontiguousarray(np.moveaxis(np.eye(2, dtype=np.float32)[labels], -1, 1))
    m.compile(loss="dice_ce", optimizer="sgd", lr=0.05).fit(x, y, epochs=1, batch_size=2, shuffle=False, seed=0)
    logits = m.predict(x)
    assert logits.shape == (2, 2 * 2 * 4 * 4) and np.isfinite(logits).all()


def test_unet_2d_unchanged_and_3d_refusals():
    two = mojolearn.UNet(1, 2, 4, depth=1, base_channels=2)
    assert "conv2d" in names(two) and "conv3d" not in names(two)
    with pytest.raises(Exception, match="multiples of 2\\*\\*depth"):
        mojolearn.UNet(1, 2, (3, 4, 4), depth=1)
    with pytest.raises(Exception, match="'trilinear' is for a 3-D U-Net"):
        mojolearn.UNet(1, 2, 4, depth=1, upsampling="trilinear")
    with pytest.raises(Exception, match="'transposed' or 'trilinear' for a 3-D U-Net"):
        mojolearn.UNet(1, 2, (2, 4, 4), depth=1, upsampling="bilinear")
