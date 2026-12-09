# SPDX-License-Identifier: Apache-2.0
"""Parity of the old Python neural tests at the Python boundary (audit parity-tests E, chunk 5, 2026-12-09).

The old files (bindings/mojolearn/tests at e8b04101e1^) and what of each is carried here, through the package under
test (`mojolearn_capi`, conftest.py):

  test_neural_block_device_boundary.py  device= on TransformerBlock / Mamba1-3Block: default None, unknown values and
      the other column's device refused in words at construction and by set_params (the block left whole), pickle
      and clone carry it, the default runs on this library's column, two blocks of the same weights return the same
      bytes (with and without ragged lengths); the ragged rows-alone and causal-prefix properties of the public
      forward, step(x, None) and a bad n_heads refused.
  test_neural_block_admission.py  a Python hook on an argument is never run (allocate_state's __index__, an ndarray
      subclass's shape property).
  test_neural_dtype_diagnostics.py  float64 / bfloat16-bit inputs: refused naming float32, or (the core's admission
      converts a float32-only array once) the float32 answer; the caller's input never written; float32 in, float32 out.
  test_neural_repeat_calls.py  every call returns its own array; the decode session's (B, d_model) token is the
      (B, 1, d_model) one, bit for bit, and leaves the same caches.
  test_neural_coverage.py  TSNE fit_transform through PCA is fit then embedding_, and its input refusal at fit
      and fit_transform; Sequential's sigmoid and avg_pool2d layers and their refusals, the counts of CausalLM and
      of a block's allocate_state, Mamba2Block.step's refusals, Generator.dropout_backward's key refusals.

No expected value is computed here: every check is an equality of two routes of the product, a shape, a dtype or a
refusal text. Every test makes its own objects; `pytest -n <cores>` splits them over the host cores.
"""
import json
import pickle

import numpy as np
import pytest

import mojolearn_capi as ml

_COLUMN = ml.column()
_OTHER = "gpu" if _COLUMN["device"] == "cpu" else "cpu"


# ---- the blocks (the old tests' tiny shapes; weights small, norms one) -------------------------------------------

_T_NAMES = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_proj.weight", "k_proj.weight",
            "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")


def _transformer_weights(dm=32, nh=2, nkv=1, it=64, seed=1):
    hd = dm // nh
    shapes = ((dm,), (dm,), (nh * hd, dm), (nkv * hd, dm), (nkv * hd, dm), (dm, nh * hd), (it, dm), (it, dm),
              (dm, it))
    rng = np.random.default_rng(seed)
    return {n: (np.ones(s, np.float32) if len(s) == 1 else (rng.standard_normal(s) * 0.1).astype(np.float32))
            for n, s in zip(_T_NAMES, shapes)}


def _mamba_weights(kind, dm=32, seed=21):
    di = 2 * dm
    rng = np.random.default_rng(seed)
    if kind == "mamba1":
        r = -(-dm // 16)
        shapes = {"norm.weight": (dm,), "in_proj.weight": (2 * di, dm), "conv1d.weight": (di, 1, 4),
                  "conv1d.bias": (di,), "x_proj.weight": (r + 32, di), "dt_proj.weight": (di, r),
                  "dt_proj.bias": (di,), "A_log": (di, 16), "D": (di,), "out_proj.weight": (dm, di)}
        ones = ("norm.weight",)
    elif kind == "mamba2":
        nh = di // 64
        cd, dip = di + 256, 2 * di + 256 + nh
        shapes = {"block_norm.weight": (dm,), "in_proj.weight": (dip, dm), "conv1d.weight": (cd, 1, 4),
                  "conv1d.bias": (cd,), "dt_bias": (nh,), "A_log": (nh,), "D": (nh,), "norm.weight": (di,),
                  "out_proj.weight": (dm, di)}
        ones = ("block_norm.weight", "norm.weight")
    else:
        nh = di // 64
        shapes = {"block_norm.weight": (dm,), "in_proj.weight": (2 * di + 256 + 3 * nh + 32, dm),
                  "dt_bias": (nh,), "B_norm.weight": (128,), "C_norm.weight": (128,), "B_bias": (nh, 128),
                  "C_bias": (nh, 128), "D": (nh,), "out_proj.weight": (dm, di)}
        ones = ("block_norm.weight", "B_norm.weight", "C_norm.weight")
    return {n: (np.ones(s, np.float32) if n in ones else (rng.standard_normal(s) * 0.1).astype(np.float32))
            for n, s in shapes.items()}


# (class name, weights maker, keyword arguments, d_model)
_BLOCKS = {
    "transformer": ("TransformerBlock", lambda: _transformer_weights(), {"n_heads": 2, "n_kv_heads": 1}, 32),
    "mamba1": ("Mamba1Block", lambda: _mamba_weights("mamba1"), {}, 32),
    "mamba2": ("Mamba2Block", lambda: _mamba_weights("mamba2"), {}, 32),
    "mamba3": ("Mamba3Block", lambda: _mamba_weights("mamba3"), {}, 32),
}
FAMILIES = sorted(_BLOCKS)


def _make(family, **extra):
    name, weights, kwargs, dm = _BLOCKS[family]
    return getattr(ml, name)(weights(), **dict(kwargs, **extra)), dm


def _x(b, l, dm, seed=3):
    return (np.random.default_rng(seed).standard_normal((b, l, dm)) * 0.5).astype(np.float32)


def _bytes(a):
    return np.ascontiguousarray(np.asarray(a)).tobytes()


# ---- test_neural_block_device_boundary.py -----------------------------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_device_is_a_constructor_parameter_with_default_none(family):
    block, _ = _make(family)
    assert "device" in type(block)._get_param_names()
    assert block.get_params()["device"] is None
    assert _make(family, device=None)[0].get_params()["device"] is None
    assert _make(family, device=_COLUMN["device"])[0].get_params()["device"] == _COLUMN["device"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", "auto"])
def test_unknown_device_is_refused_in_words_at_construction(family, bad):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None"):
        _make(family, device=bad)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_other_columns_device_is_refused_in_words_and_set_params_leaves_the_block_whole(family):
    words = "Use device='cpu'" if _COLUMN["device"] == "cpu" else "device='cpu' runs on the CPU column"
    with pytest.raises(ValueError, match=words):
        _make(family, device=_OTHER)
    block, dm = _make(family)
    x = _x(2, 4, dm)
    before = _bytes(block.forward(x))
    with pytest.raises(ValueError, match=words):
        block.set_params(device=_OTHER)
    assert block.get_params()["device"] is None
    assert _bytes(block.forward(x)) == before


@pytest.mark.parametrize("family", FAMILIES)
def test_set_params_refusal_leaves_the_block_unchanged(family):
    block, dm = _make(family, device=_COLUMN["device"])
    x = _x(2, 4, dm)
    before = _bytes(block.forward(x))
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None"):
        block.set_params(device="tpu")
    assert block.get_params()["device"] == _COLUMN["device"]
    assert block.vendor_used() == _COLUMN["vendor"]
    assert _bytes(block.forward(x)) == before


@pytest.mark.parametrize("family", FAMILIES)
def test_default_device_is_this_librarys_column(family):
    block, dm = _make(family)
    x = _x(2, 4, dm)
    assert block.vendor_used() == _COLUMN["vendor"]
    assert block.numeric_mode_used() in ("identical", "fast")
    assert np.asarray(block.forward(x)).shape == x.shape


@pytest.mark.parametrize("family", FAMILIES)
def test_two_blocks_of_the_same_weights_return_the_same_bytes(family):
    block, dm = _make(family, device=_COLUMN["device"])
    again, _ = _make(family, device=_COLUMN["device"])
    x = _x(2, 4, dm)
    assert _bytes(block.forward(x)) == _bytes(again.forward(x))
    assert _bytes(block.forward(x, lengths=[2, 4])) == _bytes(again.forward(x, lengths=[2, 4]))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", [None, "column"])
def test_pickle_carries_the_device(family, device):
    device = _COLUMN["device"] if device == "column" else None
    block, dm = _make(family, device=device)
    x = _x(2, 4, dm)
    wanted = _bytes(block.forward(x))
    restored = pickle.loads(pickle.dumps(block))
    assert restored.get_params()["device"] == device
    assert restored.vendor_used() == block.vendor_used()
    assert _bytes(restored.forward(x)) == wanted


@pytest.mark.parametrize("family", FAMILIES)
def test_clone_through_get_params_carries_the_device(family):
    block, dm = _make(family, device=_COLUMN["device"])
    twin = type(block)(**block.get_params(deep=False))
    x = _x(2, 4, dm)
    assert twin.get_params()["device"] == _COLUMN["device"]
    assert twin.vendor_used() == block.vendor_used()
    assert _bytes(twin.forward(x)) == _bytes(block.forward(x))


@pytest.mark.parametrize("window", [0, 8])
def test_transformer_forward_rows_ragged_and_refusals(window):
    block = ml.TransformerBlock(_transformer_weights(), n_heads=2, n_kv_heads=1, window=window)
    x = _x(4, 16, 32, seed=5)
    y = np.asarray(block.forward(x))
    assert y.shape == (4, 16, 32) and y.dtype == np.float32
    lengths = [16, 7, 1, 12]
    yr = np.asarray(block.forward(x, lengths=lengths))
    for i, n in enumerate(lengths):
        alone = np.asarray(block.forward(np.ascontiguousarray(x[i:i + 1, :n])))
        if _COLUMN["numeric_mode"] == "identical":
            assert _bytes(yr[i:i + 1, :n]) == _bytes(alone), (window, i)
        assert not yr[i, n:].any(), (window, i)
    with pytest.raises(ValueError, match="state is required"):
        block.step(np.zeros((1, 1, 32), np.float32), None)
    with pytest.raises(ValueError, match="d_model must equal n_heads"):
        ml.TransformerBlock(_transformer_weights(), n_heads=3).forward(np.zeros((1, 1, 32), np.float32))


@pytest.mark.parametrize("family,extra", [("mamba1", {}), ("mamba2", {}), ("mamba2", {"dt_limit": (0.01, 0.1)}),
                                          ("mamba3", {})])
def test_mamba_forward_rows_prefix_ragged_and_refusals(family, extra):
    block, dm = _make(family, **extra)
    x = _x(4, 16, dm)
    y = np.asarray(block.forward(x))
    assert y.shape == (4, 16, dm) and y.dtype == np.float32
    identical = _COLUMN["numeric_mode"] == "identical"
    for i in range(4):
        if identical:
            assert _bytes(block.forward(np.ascontiguousarray(x[i:i + 1]))) == _bytes(y[i:i + 1]), i
    if identical:
        assert _bytes(block(np.ascontiguousarray(x[:, :7]))) == _bytes(y[:, :7])
    lengths = [16, 7, 1, 12]
    yr = np.asarray(block.forward(x, lengths=lengths))
    for i, n in enumerate(lengths):
        if identical:
            assert _bytes(yr[i:i + 1, :n]) == _bytes(block.forward(np.ascontiguousarray(x[i:i + 1, :n]))), i
        assert not yr[i, n:].any(), i
    with pytest.raises(ValueError, match="state is required"):
        block.step(np.ascontiguousarray(x[:, :1]), None)


# ---- test_neural_block_admission.py: no Python hook on an argument runs ------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_allocate_state_runs_no_index_hook(family):
    block, _ = _make(family)
    calls = []

    class Count:
        def __index__(self):
            calls.append("index")
            return 1

        def __int__(self):
            calls.append("int")
            return 1

    with pytest.raises((TypeError, ValueError)):
        if family == "transformer":
            block.allocate_state(Count(), 8)
        else:
            block.allocate_state(Count())
    assert calls == []


@pytest.mark.parametrize("family", FAMILIES)
def test_an_input_subclass_shape_hook_never_runs(family):
    block, dm = _make(family)
    x = _x(1, 2, dm)
    calls = []

    class HookArray(np.ndarray):
        @property
        def shape(self):
            calls.append("shape")
            return (1, 2, dm)

    try:
        got = block.forward(x.view(HookArray))
    except TypeError:
        got = None
    assert calls == []
    if got is not None:  # admitted by its array interface: the plain array's answer
        assert _bytes(got) == _bytes(block.forward(x))


# ---- test_neural_dtype_diagnostics.py ---------------------------------------------------------------------------

def _small_block(version):
    """The old file's zero-weight Mamba1Block (d_model 8) and Mamba3Block (d_model 32)."""
    if version == 1:
        dm, di = 8, 16
        shapes = {"norm.weight": (dm,), "in_proj.weight": (2 * di, dm), "conv1d.weight": (di, 1, 4),
                  "conv1d.bias": (di,), "x_proj.weight": (33, di), "dt_proj.weight": (di, 1), "dt_proj.bias": (di,),
                  "A_log": (di, 16), "D": (di,), "out_proj.weight": (dm, di)}
        cls = ml.Mamba1Block
    else:
        dm, di, heads = 32, 64, 1
        shapes = {"block_norm.weight": (dm,), "in_proj.weight": (2 * di + 256 + 3 * heads + 32, dm),
                  "dt_bias": (heads,), "B_norm.weight": (128,), "C_norm.weight": (128,), "B_bias": (heads, 128),
                  "C_bias": (heads, 128), "D": (heads,), "out_proj.weight": (dm, di)}
        cls = ml.Mamba3Block
    return cls({key: np.zeros(shape, np.float32) for key, shape in shapes.items()}), dm


def _refused_or_the_float32_answer(call, data, float32_answer, name):
    """A float32-only argument given in another dtype is refused naming float32 (TypeError), or converted once by
    the core and answered as the float32 argument is; the caller's buffer is never written."""
    before = data.tobytes()
    try:
        got = call(data)
    except TypeError as refusal:
        assert "float32" in str(refusal), str(refusal)
        assert name in str(refusal) or "x" in str(refusal), str(refusal)
    else:
        assert _bytes(got) == float32_answer
    assert data.tobytes() == before


@pytest.mark.parametrize("version", [1, 3])
def test_float64_input_is_refused_naming_float32_or_answered_as_float32(version):
    block, dm = _small_block(version)
    want = _bytes(block.forward(np.zeros((1, 2, dm), np.float32)))
    _refused_or_the_float32_answer(block.forward, np.zeros((1, 2, dm), np.float64), want, "x")


def test_bfloat16_bits_are_refused_without_conversion():
    block, dm = _small_block(1)
    data = np.zeros((1, 2, dm), np.uint16)
    before = data.tobytes()
    with pytest.raises(TypeError, match="float32"):
        block.forward(data)
    assert data.tobytes() == before


@pytest.mark.parametrize("version", [1, 3])
def test_float32_public_forward_still_returns_float32(version):
    block, dm = _small_block(version)
    view = np.asarray(block.forward(np.zeros((1, 2, dm), np.float32)))
    assert view.shape == (1, 2, dm) and view.dtype == np.float32 and np.isfinite(view).all()


def _zero_transformer():
    dm, width, kv, hidden = 32, 32, 16, 64
    shapes = {"input_layernorm.weight": (dm,), "post_attention_layernorm.weight": (dm,),
              "q_proj.weight": (width, dm), "k_proj.weight": (kv, dm), "v_proj.weight": (kv, dm),
              "o_proj.weight": (dm, width), "gate_proj.weight": (hidden, dm), "up_proj.weight": (hidden, dm),
              "down_proj.weight": (dm, hidden)}
    return ml.TransformerBlock({k: np.zeros(s, np.float32) for k, s in shapes.items()}, n_heads=2, n_kv_heads=1)


def test_transformer_float64_forward_is_refused_naming_float32_or_answered_as_float32():
    block = _zero_transformer()
    want = _bytes(block.forward(np.zeros((1, 2, 32), np.float32)))
    _refused_or_the_float32_answer(block.forward, np.zeros((1, 2, 32), np.float64), want, "x")


def test_transformer_float64_gradient_is_named_or_answered_as_float32():
    block = _zero_transformer()
    x = np.zeros((1, 2, 32), np.float32)
    try:
        want = block.backward(x, np.zeros((1, 2, 32), np.float32))
    except (ValueError, NotImplementedError) as refusal:  # a column whose block has no backward: nothing to compare
        pytest.skip("backward is not served here: %s" % refusal)
    grad = np.zeros((1, 2, 32), np.float64)
    before = grad.tobytes()
    try:
        got = block.backward(x, grad)
    except TypeError as refusal:
        assert "grad_output" in str(refusal) and "float32" in str(refusal), str(refusal)
    else:
        assert _bytes(got[0]) == _bytes(want[0])
    assert grad.tobytes() == before


# ---- test_neural_repeat_calls.py --------------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["mamba1", "mamba2"])
def test_repeated_forward_keeps_each_output_and_the_input(family):
    block, dm = _make(family)
    x = _x(2, 6, dm)
    x_bytes = x.tobytes()
    first = block.forward(x)
    first_bytes = _bytes(first)
    second = block.forward(x)
    third = block.forward(np.ascontiguousarray(x * np.float32(0.5)))
    assert first is not second and second is not third
    assert _bytes(first) == first_bytes, "a later call overwrote an earlier output"
    assert _bytes(second) == first_bytes, "the same call gives the same bytes"
    assert _bytes(third) != first_bytes
    assert x.tobytes() == x_bytes, "the input is read, never written"


def test_transformer_step_forms_agree_and_keep_their_arrays():
    block = ml.TransformerBlock(_transformer_weights(), n_heads=2, n_kv_heads=1)
    dm = 32
    x = _x(2, 4, dm)
    x_bytes = x.tobytes()
    state = block.allocate_state(2, 8)
    outs = []
    with block.decode_session(state) as session:
        for t in range(4):
            outs.append(session.step(np.ascontiguousarray(x[:, t:t + 1])))
        kept = [_bytes(o) for o in outs]
        session.sync_state()
    assert len({id(o) for o in outs}) == 4, "every step returns its own array"
    assert [_bytes(o) for o in outs] == kept, "a later step overwrote an earlier output"
    assert all(np.asarray(o).shape == (2, 1, dm) for o in outs)
    assert x.tobytes() == x_bytes, "the token is read, never written"
    again = block.allocate_state(2, 8)
    with block.decode_session(again) as session:
        flat = [_bytes(session.step(np.ascontiguousarray(x[:, t]))) for t in range(4)]
        session.sync_state()
    assert flat == kept, "the (B, d_model) token is the (B, 1, d_model) one"
    assert _bytes(again.k_cache) == _bytes(state.k_cache)
    assert _bytes(again.v_cache) == _bytes(state.v_cache)


# ---- test_neural_coverage.py ------------------------------------------------------------------------------------

def test_tsne_fit_transform_through_pca_is_fit_then_embedding():
    X = np.random.default_rng(0).standard_normal((30, 4)).astype(np.float32)
    embedding = np.asarray(ml.TSNE(n_components=2, perplexity=5, init="pca", max_iter=250,
                                   random_state=0).fit_transform(X))
    assert embedding.shape == (30, 2) and np.isfinite(embedding).all()
    fitted = ml.TSNE(n_components=2, perplexity=5, init="pca", max_iter=250, random_state=0).fit(X)
    assert _bytes(fitted.embedding_) == _bytes(embedding)


def test_tsne_refuses_poisoned_input_by_name():
    X = np.random.default_rng(0).standard_normal((30, 4)).astype(np.float32)
    X[0, 0] = np.nan
    for method in ("fit", "fit_transform"):
        with pytest.raises(ValueError, match="Input X contains NaN or infinity"):
            getattr(ml.TSNE(n_components=2, perplexity=5, max_iter=250), method)(X)
    with pytest.raises(ValueError, match=r"perplexity \(50(\.0)?\) must be less than n_samples \(30\)"):
        ml.TSNE(n_components=2, perplexity=50, max_iter=250).fit(np.zeros((30, 4), np.float32))


def test_sequential_layers_sigmoid_and_avg_pool2d():
    X = np.random.default_rng(0).standard_normal((8, 3)).astype(np.float32)
    proba = ml.Sequential().linear(1).sigmoid().compile(loss="mse").fit(X, np.zeros((8, 1), np.float32),
                                                                         epochs=1).predict(X)
    proba = np.asarray(proba)
    assert proba.shape == (8, 1) and ((proba > 0) & (proba < 1)).all()
    images = np.arange(64, dtype=np.float32).reshape(4, 1, 4, 4)
    net = ml.Sequential(input_shape=(1, 4, 4)).avg_pool2d(2).flatten().linear(1)
    assert np.asarray(net.compile().fit(images, np.zeros((4, 1), np.float32), epochs=1).predict(images)).shape \
        == (4, 1)


def _built_and_fitted(build, X, y):
    """The refusal may come when the layer is added or when the model is first fitted: both are the public call."""
    return build().compile(loss="mse").fit(X, y, epochs=1)


@pytest.mark.parametrize("build,match", [
    (lambda: ml.Sequential(input_shape=(1, 4, 4)).avg_pool2d(0).flatten().linear(1), "kernel_size"),
    (lambda: ml.Sequential(input_shape=(1, 4, 4)).avg_pool2d(2, stride=0).flatten().linear(1), "stride"),
    (lambda: ml.Sequential().add("nope"), "kind must name a supported Sequential layer"),
    (lambda: ml.Sequential().linear(1).dropout(1.5), r"p must be in \[0, 1\)"),
])
def test_sequential_layer_arguments_refused_by_name(build, match):
    images = np.zeros((4, 1, 4, 4), np.float32)
    with pytest.raises((ValueError, TypeError), match=match):
        _built_and_fitted(build, images, np.zeros((4, 1), np.float32))


def test_sequential_refuses_bad_layer_stacks_at_fit():
    X = np.zeros((8, 3), np.float32)
    y = np.zeros((8, 1), np.float32)
    with pytest.raises(ValueError, match="add at least one Linear layer"):
        ml.Sequential().sigmoid().compile(loss="mse").fit(X, y, epochs=1)
    images = np.zeros((4, 1, 4, 4), np.float32)
    with pytest.raises(ValueError, match="kernel is larger than the"):
        ml.Sequential(input_shape=(1, 4, 4)).avg_pool2d(8).flatten().linear(1).compile().fit(images, y[:4], epochs=1)
    with pytest.raises(ValueError, match="permute"):
        ml.Sequential(input_shape=(2, 2, 3)).permute((0, 0, 1)).flatten().linear(1).compile().fit(
            np.zeros((8, 2, 2, 3), np.float32), y, epochs=1)


def _tiny_causal_lm():
    """A one-layer Llama of d_model 32 (2 heads, 1 kv head, MLP 64, vocabulary 64) through models.plan_for."""
    config = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 32,
              "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 64, "num_hidden_layers": 1,
              "vocab_size": 64, "rms_norm_eps": 1e-6, "max_position_embeddings": 64, "rope_theta": 10000.0,
              "tie_word_embeddings": False, "hidden_act": "silu"}
    plan = ml.models.plan_for(json.dumps(config))
    rng = np.random.default_rng(7)

    def shape(name):
        if name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight"):
            return (64, 32)
        if name.endswith("norm.weight"):
            return (32,)
        if name.endswith(("k_proj.weight", "v_proj.weight")):
            return (16, 32)
        if name.endswith(("gate_proj.weight", "up_proj.weight")):
            return (64, 32)
        if name.endswith("down_proj.weight"):
            return (32, 64)
        return (32, 32)

    weights = {}
    for name in plan.checkpoint_names():
        s = shape(name)
        weights[name] = np.ones(s, np.float32) if len(s) == 1 else (rng.standard_normal(s) * 0.1).astype(np.float32)
    return ml.CausalLM(plan, weights, numeric_profile="fp32_v1")


def test_causal_lm_counts_refuse_str_and_bool():
    model = _tiny_causal_lm()
    prompt = np.array([[33]], dtype="i4")
    assert np.asarray(model.generate(prompt, 2)).shape == (1, 3)
    assert np.asarray(model.generate(prompt, np.int64(2))).shape == (1, 3)
    with pytest.raises(ValueError, match="max_new_tokens must be nonnegative"):
        model.generate(prompt, -1)
    for bad in ("2", True):
        with pytest.raises(TypeError, match="max_new_tokens must be an integer"):
            model.generate(prompt, bad)
        with pytest.raises(TypeError, match="max_new_tokens must be an integer"):
            list(model.stream(prompt, bad))
    assert model.allocate_state(1, 8).max_tokens == 8
    with pytest.raises(ValueError, match="batch_size and max_tokens must be positive"):
        model.allocate_state(0, 8)
    with pytest.raises(TypeError, match="batch_size and max_tokens must be integers"):
        model.allocate_state("1", 8)


def test_block_allocate_state_counts():
    block = ml.TransformerBlock(_transformer_weights(), n_heads=2, n_kv_heads=1)
    assert block.allocate_state(1, 8) is not None
    with pytest.raises(ValueError, match="batch_size and max_tokens must be positive"):
        block.allocate_state(0, 8)
    with pytest.raises(TypeError):
        block.allocate_state("1", 8)


def test_mamba2_step_refuses_poisoned_arguments_by_name():
    block, dm = _make("mamba2")
    state = block.allocate_state(2)
    token = _x(2, 1, dm)
    assert np.asarray(block.step(token, state)).shape == (2, 1, dm)
    with pytest.raises(ValueError, match="a decode step takes exactly one token per row, got L = 2"):
        block.step(_x(2, 2, dm), state)
    with pytest.raises(ValueError, match="state is required for step"):
        block.step(token, None)
    with pytest.raises(ValueError, match="the weights' d_model 32"):
        block.step(_x(2, 1, dm + 1), state)
    with pytest.raises(ValueError, match="is sized for batch 2, x has B = 3"):
        block.step(_x(3, 1, dm), state)


def test_generator_dropout_backward_refuses_poisoned_arguments_by_name():
    gen = ml.Generator(7)
    x = np.ones((2, 3), np.float32)
    _, key = gen.dropout(x, .3)
    assert np.asarray(gen.dropout_backward(x, key)).shape == (2, 3)
    with pytest.raises(TypeError, match="key must be the dict dropout returned"):
        gen.dropout_backward(x, "key")
    for name in ("seed", "stream", "p", "scale", "offset"):
        missing = {k: v for k, v in key.items() if k != name}
        with pytest.raises(ValueError, match=f"key is missing '{name}'"):
            gen.dropout_backward(x, missing)
        poisoned = dict(key, **{name: "poison"})
        with pytest.raises(TypeError, match=rf"key\['{name}'\] must be an? (int|float)"):
            gen.dropout_backward(x, poisoned)
    with pytest.raises(Exception, match="non-finite dropout input"):
        gen.dropout_backward(np.full((2, 3), np.nan, np.float32), key)
