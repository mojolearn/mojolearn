# SPDX-License-Identifier: Apache-2.0
"""Release-gate coverage of neural and sequence endpoints changed since
0.8.55 (plan TEST_COVERAGE_20261021 (git history)): TSNE through the one-call PCA,
Sequential layers, and the integer counts of CausalLM and its blocks. Real calls first,
then poisoned inputs that the native boundary refuses by name. Tiny models,
no measurements."""
import numpy as np
import pytest

import mojolearn as ml


def test_tsne_fit_transform_through_pca_and_refusals():
    X = np.random.default_rng(0).standard_normal((30, 4)).astype(np.float32)
    embedding = ml.TSNE(n_components=2, perplexity=5, init="pca", max_iter=250,
                        random_state=0).fit_transform(X)
    assert embedding.shape == (30, 2) and np.isfinite(embedding).all()
    fitted = ml.TSNE(n_components=2, perplexity=5, init="pca", max_iter=250, random_state=0).fit(X)
    np.testing.assert_array_equal(fitted.embedding_, embedding)


def test_tsne_refuses_poisoned_input_by_name():
    X = np.random.default_rng(0).standard_normal((30, 4)).astype(np.float32)
    X[0, 0] = np.nan
    for method in ("fit", "fit_transform"):
        with pytest.raises(ValueError, match="Input X contains NaN or infinity"):
            getattr(ml.TSNE(n_components=2, perplexity=5, max_iter=250), method)(X)
    with pytest.raises(ValueError, match=r"perplexity \(50\) must be less than n_samples \(30\)"):
        ml.TSNE(n_components=2, perplexity=50, max_iter=250).fit(np.zeros((30, 4), np.float32))


def test_sequential_layers_sigmoid_and_avg_pool2d():
    model = ml.Sequential().linear(2).sigmoid().avg_pool2d(2)
    assert model.layers == [("linear", 2, 1, 0.0), ("sigmoid", 0, 0, 0.0),
                            ("avg_pool2d", (2, 2, 0, 0, 0, 0), 0.0)]
    X = np.random.default_rng(0).standard_normal((8, 3)).astype(np.float32)
    proba = ml.Sequential().linear(1).sigmoid().compile(loss="mse").fit(X, np.zeros((8, 1), np.float32),
                                                                         epochs=1).predict(X)
    assert proba.shape == (8, 1) and ((proba > 0) & (proba < 1)).all()
    images = np.arange(64, dtype=np.float32).reshape(4, 1, 4, 4)
    net = ml.Sequential(input_shape=(1, 4, 4)).avg_pool2d(2).flatten().linear(1)
    assert net.compile().fit(images, np.zeros((4, 1), np.float32), epochs=1).predict(images).shape == (4, 1)


@pytest.mark.parametrize("build,error,match", [
    (lambda: ml.Sequential().avg_pool2d(0), ValueError, "kernel_size must be an integer >= 1"),
    (lambda: ml.Sequential().avg_pool2d("2"), ValueError, "kernel_size must be an integer >= 1"),
    (lambda: ml.Sequential().avg_pool2d(2, stride=0), ValueError, "stride must be an integer >= 1"),
    (lambda: ml.Sequential().add("nope"), ValueError, "kind must name a supported Sequential layer"),
    (lambda: ml.Sequential().add("linear", 3, bogus=1), TypeError, "linear received an unknown keyword"),
    (lambda: ml.Sequential().dropout(1.5), ValueError, r"p must be in \[0, 1\)"),
])
def test_sequential_layer_arguments_refused_by_name(build, error, match):
    with pytest.raises(error, match=match):
        build()


def test_sequential_refuses_bad_layer_stacks_at_fit():
    X = np.zeros((8, 3), np.float32)
    y = np.zeros((8, 1), np.float32)
    with pytest.raises(ValueError, match="add at least one Linear layer"):
        ml.Sequential().sigmoid().compile(loss="mse").fit(X, y, epochs=1)
    images = np.zeros((4, 1, 4, 4), np.float32)
    with pytest.raises(ValueError, match="kernel is larger than the"):
        ml.Sequential(input_shape=(1, 4, 4)).avg_pool2d(8).flatten().linear(1).compile().fit(
            images, y[:4], epochs=1)
    with pytest.raises(ValueError, match="must list each of the 3 sample axes once"):
        ml.Sequential(input_shape=(2, 2, 3)).permute((0, 0, 1)).flatten().linear(1).compile().fit(
            np.zeros((8, 2, 2, 3), np.float32), y, epochs=1)


def test_causal_lm_counts_refuse_str_and_bool(tmp_path):
    from mojolearn.tests.test_generation_native import load_fixture
    model = load_fixture(tmp_path, uniform=True)
    prompt = np.array([[33]], dtype="i4")
    assert np.asarray(model.generate(prompt, 2)).shape == (1, 3)
    assert np.asarray(model.generate(prompt, np.int64(2))).shape == (1, 3)
    with pytest.raises(ValueError, match="max_new_tokens must be nonnegative"):
        model.generate(prompt, -1)
    for bad in ("2", True):
        with pytest.raises(TypeError, match="max_new_tokens must be an integer"):
            model.generate(prompt, bad)
        with pytest.raises(TypeError, match="max_new_tokens must be an integer"):
            model.stream(prompt, bad)
    assert model.allocate_state(1, 8).max_tokens == 8
    with pytest.raises(ValueError, match="batch_size and max_tokens must be positive"):
        model.allocate_state(0, 8)
    with pytest.raises(TypeError, match="batch_size and max_tokens must be integers"):
        model.allocate_state("1", 8)
    block = model.blocks[0]
    assert block.allocate_state(1, 8) is not None
    # The block owner's own wording (the model's is above).
    with pytest.raises(TypeError, match="batch_size and max_tokens require native integers"):
        block.allocate_state("1", 8)


def test_mamba2_step_refuses_poisoned_arguments_by_name():
    # The fixtures left test_mamba23_decode_sessions.py in 3fe4f407d6.
    from mojolearn.tests.test_decode_n_tokens import _mamba2_block, _tokens
    block, dm = _mamba2_block()
    state = block.allocate_state(2)
    token = _tokens(2, 1, dm)
    assert np.asarray(block.step(token, state)).shape == (2, 1, dm)
    with pytest.raises(TypeError, match="x has dtype float64; float32 only"):
        block.step(token.astype(np.float64), state)
    with pytest.raises(ValueError, match="a decode step takes exactly one token per row, got L = 2"):
        block.step(_tokens(2, 2, dm), state)
    with pytest.raises(ValueError, match="state is required for step"):
        block.step(token, None)
    with pytest.raises(ValueError, match=r"weights' d_model 32, got shape \(2, 1, 33\)"):
        block.step(_tokens(2, 1, dm + 1), state)
    with pytest.raises(ValueError, match="state buffer conv_window has shape"):
        block.step(_tokens(3, 1, dm), state)
    with pytest.raises(ValueError, match="NaN in x at flat index 0"):
        block.step(np.full((2, 1, dm), np.nan, np.float32), state)


def test_generator_dropout_backward_refuses_poisoned_arguments_by_name():
    from mojolearn._training_impl import Generator
    gen = Generator(7)
    x = np.ones((2, 3), np.float32)
    _, key = gen.dropout(x, .3)
    assert np.asarray(gen.dropout_backward(x, key)).shape == (2, 3)
    with pytest.raises(TypeError, match="Generator input has dtype float64; float32 only"):
        gen.dropout_backward(x.astype(np.float64), key)
    with pytest.raises(Exception, match="non-finite dropout input at 0"):
        gen.dropout_backward(np.full((2, 3), np.nan, np.float32), key)
    with pytest.raises(TypeError, match="key must be the dict dropout returned"):
        gen.dropout_backward(x, "key")
    for name in ("seed", "stream", "p", "scale", "offset"):
        missing = {k: v for k, v in key.items() if k != name}
        with pytest.raises(ValueError, match=f"key is missing '{name}'"):
            gen.dropout_backward(x, missing)
        poisoned = dict(key, **{name: "poison"})
        with pytest.raises(TypeError, match=rf"key\['{name}'\] must be an? (int|float)"):
            gen.dropout_backward(x, poisoned)
