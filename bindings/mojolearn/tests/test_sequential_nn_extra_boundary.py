# SPDX-License-Identifier: Apache-2.0
"""Public boundary of Sequential's relu6, hardtanh, selu, celu, softsign, tanhshrink, logsigmoid, hardshrink,
softshrink, threshold, softmin and glu layers: what each call accepts, writes into the layer description and
refuses, and that a fitted model survives a checkpoint. The numerics (forward against a float64 oracle, every
gradient against finite differences, host versus device words) are the native check
checks/native_tests/nn_activations.mojo."""
import numpy as np
import pytest

import mojolearn


def _kinds(model):
    return [layer[0] for layer in model.layers]


def _data(n=32, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3, 4)).astype(np.float32)
    y = rng.standard_normal((n, 1)).astype(np.float32)
    return x, y


def _model():
    return (mojolearn.Sequential(input_shape=(3, 4)).linear(8).relu6().hardtanh(-0.5, 0.5).linear(8).selu()
            .celu(0.5).softsign().linear(8).tanhshrink().logsigmoid().linear(8).hardshrink(0.1).linear(8)
            .softshrink(0.1).threshold(0.05, -0.25).linear(8).softmin(1).glu().flatten().linear(1)
            .compile(loss="mse", optimizer="adam", lr=0.01))


def test_layers_are_named_in_order():
    assert _kinds(_model()) == [
        "linear", "relu6", "hardtanh", "linear", "selu", "celu", "softsign", "linear", "tanhshrink",
        "logsigmoid", "linear", "hardshrink", "linear", "softshrink", "threshold", "linear", "softmin", "glu",
        "flatten", "linear"]


def test_layers_describe_their_arguments():
    m = _model()
    hardtanh, celu, threshold = m.layers[2], m.layers[5], m.layers[14]
    assert hardtanh[2] == pytest.approx(-0.5)
    assert np.int32(hardtanh[1][1]).view(np.float32) == np.float32(0.5)       # max_val's float32 bits
    assert celu[2] == pytest.approx(0.5)
    assert threshold[2] == pytest.approx(0.05)
    assert np.int32(threshold[1][1]).view(np.float32) == np.float32(-0.25)    # value's float32 bits
    assert m.layers[16][1][0] == 1                                            # softmin's dim


@pytest.mark.parametrize("build", [
    lambda m: m.hardtanh(), lambda m: m.add("hardtanh"),
    lambda m: m.celu(), lambda m: m.add("celu"),
    lambda m: m.hardshrink(), lambda m: m.add("hardshrink"),
    lambda m: m.softshrink(), lambda m: m.add("softshrink"),
    lambda m: m.softmin(), lambda m: m.add("softmin"),
    lambda m: m.glu(), lambda m: m.add("glu"),
])
def test_defaults_fit(build):
    """A layer added without arguments, by its method or by name, trains with PyTorch's defaults."""
    x, y = _data()
    m = build(mojolearn.Sequential(input_shape=(3, 4)).linear(4)).flatten().linear(1).compile(loss="mse")
    m.fit(x, y, epochs=1, batch_size=8, seed=0)
    assert np.all(np.isfinite(np.asarray(m.params_)))


def test_method_and_name_defaults_agree():
    """`hardshrink()` and `add("hardshrink")` are the same layer: lambd 0.5."""
    x, y = _data()
    fits = []
    for build in (lambda m: m.hardshrink(), lambda m: m.add("hardshrink"), lambda m: m.hardshrink(0.5)):
        m = build(mojolearn.Sequential(input_shape=(3, 4)).linear(4)).flatten().linear(1).compile(loss="mse")
        fits.append(np.asarray(m.fit(x, y, epochs=1, batch_size=8, shuffle=False, seed=0).predict(x)))
    np.testing.assert_array_equal(fits[0], fits[1])
    np.testing.assert_array_equal(fits[0], fits[2])


@pytest.mark.parametrize("call,message", [
    (lambda m: m.hardtanh(1.0, 1.0), "max_val must be greater than min_val"),
    (lambda m: m.hardtanh(float("nan"), 1.0), "must be finite numbers"),
    (lambda m: m.celu(0.0), "alpha must not be 0"),
    (lambda m: m.celu(float("inf")), "alpha must be a finite number"),
    (lambda m: m.hardshrink(float("nan")), "lambd must be a finite number"),
    (lambda m: m.softshrink(-0.1), "lambd must be 0 or greater"),
    (lambda m: m.threshold(float("inf"), 0.0), "must be finite numbers"),
    (lambda m: m.softmin(1.5), "dim must be an integer axis"),
    (lambda m: m.add("relu6", 1), "takes no arguments"),
    (lambda m: m.add("selu", alpha=1), "takes no arguments"),
    (lambda m: m.add("threshold", 0.1), "is missing value"),
])
def test_refusals_at_add(call, message):
    with pytest.raises(Exception, match=message):
        call(mojolearn.Sequential(input_shape=(3, 4)).linear(4))


@pytest.mark.parametrize("build,message", [
    (lambda m: m.add("threshold"), "threshold and value are required"),
    (lambda m: m.softmin(0), "dim 0 is the batch axis"),
    (lambda m: m.glu(3), "is not an axis"),
    (lambda m: m.linear(3).glu(), "must have an even length"),
])
def test_refusals_when_the_model_is_built(build, message):
    """A fault that depends on the sample's shape is refused when the description is read, at the latest by fit."""
    x, y = _data()
    with pytest.raises(Exception, match=message):
        m = build(mojolearn.Sequential(input_shape=(3, 4)).linear(4)).flatten().linear(1).compile(loss="mse")
        m.fit(x, y, epochs=1)


def test_glu_halves_its_axis():
    x, y = _data()
    m = (mojolearn.Sequential(input_shape=(3, 4)).linear(6).glu().flatten().linear(1).compile(loss="mse")
         .fit(x, y, epochs=1, batch_size=8, seed=0))
    assert np.asarray(m.state_dict()["3.weight"]).size == 3 * 3      # the head reads (3, 6 / 2) values a sample


def test_checkpoint_round_trip(tmp_path):
    x, y = _data()
    m = _model().fit(x, y, epochs=2, batch_size=8, seed=0)
    path = str(tmp_path / "extra.ckpt")
    m.save_checkpoint(path)
    again = mojolearn.Sequential.from_checkpoint(path)
    assert again.layers == m.layers
    np.testing.assert_array_equal(np.asarray(again.params_), np.asarray(m.params_))
    np.testing.assert_array_equal(again.predict(x), m.predict(x))
    assert again.digest_ == m.digest_
