# SPDX-License-Identifier: Apache-2.0
"""TransformerBlock's options at the Python boundary: what the old package's
bindings/mojolearn/tests/test_transformer_options.py (last at e8b04101e1^) checked there and no current file did (audit
parity-tests E, chunk 8): every unsupported option value or combination refused by name with the value in the message;
an optional tensor present while its option is off, or missing while it is on, or of the wrong shape, refused by its
name (core src/mamba/nn_block_member.mojo "is present but its option is off", "is required by its option but
missing", "gate_proj.weight is present but mlp=..."); an arithmetically inert non-default record (linear scaling at
factor 1.0) giving the default block's bits through forward, a state, step and the caches; backward refusing a
non-default record by name; a decode session carrying the record; the column's device taking the same constructor.

The arithmetic of each option (device against the host oracle, bit for bit, the stage each option moves, decode =
prefill under the record, the max_positions and Cody-Waite refusals) is the native check
src/transformer/checks/transformer_options_check.mojo; the old file's float64 NumPy transcription is not ported (a
NumPy reference). PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

TransformerBlock = ml.TransformerBlock
HERE = ml.column()["device"]
DM, NH, NKV, HD, IT = 32, 2, 1, 16, 64
B, L = 2, 6


def _u(rng, shape, lo, hi):
    return (lo + (hi - lo) * rng.random(shape)).astype(np.float32)


def _weights(seed=0x424C4B, dm=DM, nh=NH, nkv=NKV, hd=HD, it=IT, **flags):
    """The nine, plus the optional tensors the flags switch on. `gated=False` drops gate_proj.weight."""
    rng = np.random.default_rng(seed)
    qw, kw = nh * hd, nkv * hd
    s_in, s_it = float(dm) ** -0.5, float(it) ** -0.5
    w = {
        "input_layernorm.weight": _u(rng, (dm,), 0.5, 1.5),
        "post_attention_layernorm.weight": _u(rng, (dm,), 0.5, 1.5),
        "q_proj.weight": _u(rng, (qw, dm), -s_in, s_in),
        "k_proj.weight": _u(rng, (kw, dm), -s_in, s_in),
        "v_proj.weight": _u(rng, (kw, dm), -s_in, s_in),
        "o_proj.weight": _u(rng, (dm, qw), -s_in, s_in),
        "gate_proj.weight": _u(rng, (it, dm), -s_in, s_in),
        "up_proj.weight": _u(rng, (it, dm), -s_in, s_in),
        "down_proj.weight": _u(rng, (dm, it), -s_it, s_it),
    }
    if not flags.get("gated", True):
        del w["gate_proj.weight"]
    if flags.get("qkv_bias"):
        w["q_proj.bias"] = _u(rng, (qw,), -0.25, 0.25)
        w["k_proj.bias"] = _u(rng, (kw,), -0.25, 0.25)
        w["v_proj.bias"] = _u(rng, (kw,), -0.25, 0.25)
    if flags.get("o_bias"):
        w["o_proj.bias"] = _u(rng, (dm,), -0.25, 0.25)
    if flags.get("norm_bias"):
        w["input_layernorm.bias"] = _u(rng, (dm,), -0.5, 0.5)
        w["post_attention_layernorm.bias"] = _u(rng, (dm,), -0.5, 0.5)
    if flags.get("mlp_bias"):
        w["up_proj.bias"] = _u(rng, (it,), -0.25, 0.25)
        w["down_proj.bias"] = _u(rng, (dm,), -0.25, 0.25)
        if flags.get("gated", True):
            w["gate_proj.bias"] = _u(rng, (it,), -0.25, 0.25)
    if flags.get("qk_norm"):
        w["q_norm.weight"] = _u(rng, (hd,), 0.5, 1.5)
        w["k_norm.weight"] = _u(rng, (hd,), 0.5, 1.5)
    return w


def _x(seed=0x58, b=B, l=L, dm=DM):
    return _u(np.random.default_rng(seed), (b, l, dm), -2.0, 2.0)


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32)).ravel().view(np.uint32)


def _same(a, b):
    return np.shape(a) == np.shape(b) and np.array_equal(_bits(a), _bits(b))


@pytest.mark.parametrize("kwargs, needle", [
    (dict(norm="batchnorm"), "norm='batchnorm'"),
    (dict(mlp="relu"), "mlp='relu'"),
    (dict(rope_scaling={"type": "yarn", "factor": 2.0}), "'yarn'"),
    (dict(rope_scaling={"type": "linear"}), "'factor'"),
    (dict(rope_scaling={"type": "llama3", "factor": 8.0}), "low_freq_factor"),
    (dict(rope_scaling={"type": "llama3", "factor": 8.0, "low_freq_factor": 4.0,
                        "high_freq_factor": 1.0, "original_max_position_embeddings": 8192}),
     "high_freq_factor > low_freq_factor"),
    (dict(rope_dim=7), "rope_dim"),  # odd; 6 is even and legal (half 3)
    (dict(rope_dim=18), "rope_dim"),
    (dict(norm_bias=True), "norm_bias=True needs norm='layernorm'"),
    (dict(norm="rmsnorm", qk_norm=True, norm_bias=True), "norm_bias=True"),
    (dict(norm="layernorm", qk_norm=True), "qk_norm=True with norm='layernorm'"),
    (dict(attn_softcap=0.0), "attn_softcap"),
    (dict(attn_softcap=-1.0), "attn_softcap"),
    (dict(attn_softcap=float("nan")), "attn_softcap"),
    (dict(rope_theta=0.0), "rope_theta"),
    (dict(norm_eps=0.0), "norm_eps"),
    (dict(max_positions=0), "max_positions"),
])
def test_unsupported_option_values_are_refused_by_name(kwargs, needle):
    with pytest.raises((ValueError, TypeError)) as e:
        TransformerBlock(_weights(), n_heads=NH, n_kv_heads=NKV, **kwargs).forward(_x())
    assert needle in str(e.value), str(e.value)


@pytest.mark.parametrize("flag, name", [
    ("qkv_bias", "q_proj.bias"), ("o_bias", "o_proj.bias"),
    ("norm_bias", "input_layernorm.bias"), ("mlp_bias", "up_proj.bias"),
    ("qk_norm", "q_norm.weight"),
])
def test_a_tensor_present_while_its_option_is_off_is_refused_by_its_name(flag, name):
    with pytest.raises(ValueError) as e:
        TransformerBlock(_weights(**{flag: True}), n_heads=NH, n_kv_heads=NKV).forward(_x())
    assert name in str(e.value) and "option is off" in str(e.value)


@pytest.mark.parametrize("flag, kwargs, name", [
    ("qkv_bias", dict(qkv_bias=True), "k_proj.bias"),
    ("o_bias", dict(o_bias=True), "o_proj.bias"),
    ("norm_bias", dict(norm="layernorm", norm_bias=True), "post_attention_layernorm.bias"),
    ("mlp_bias", dict(mlp_bias=True), "gate_proj.bias"),
    ("qk_norm", dict(qk_norm=True), "k_norm.weight"),
])
def test_a_tensor_missing_while_its_option_is_on_is_refused_by_its_name(flag, kwargs, name):
    w = _weights(**{flag: True})
    del w[name]
    with pytest.raises(ValueError) as e:
        TransformerBlock(w, n_heads=NH, n_kv_heads=NKV, **kwargs).forward(_x())
    assert name in str(e.value) and "required" in str(e.value)


def test_gate_projection_presence_follows_the_mlp_form():
    with pytest.raises(ValueError) as e:
        TransformerBlock(_weights(), n_heads=NH, n_kv_heads=NKV, mlp="gelu").forward(_x())
    assert "gate_proj.weight is present" in str(e.value)
    with pytest.raises(ValueError) as e:
        TransformerBlock(_weights(gated=False), n_heads=NH, n_kv_heads=NKV).forward(_x())
    assert "missing" in str(e.value) and "gate_proj.weight" in str(e.value)
    blk = TransformerBlock(_weights(gated=False), n_heads=NH, n_kv_heads=NKV, mlp="gelu")
    assert blk.intermediate == IT
    assert np.asarray(blk.forward(_x())).shape == (B, L, DM)
    blk2 = TransformerBlock(_weights(gated=False, mlp_bias=True), n_heads=NH, n_kv_heads=NKV, mlp="gelu_tanh",
                            mlp_bias=True)
    assert np.asarray(blk2.forward(_x())).shape == (B, L, DM)  # an ungated MLP's bias needs no gate_proj.bias


def test_a_wrong_shaped_optional_tensor_is_refused_by_name():
    w = _weights(qkv_bias=True)
    w["k_proj.bias"] = w["q_proj.bias"]  # qw != kw under GQA
    with pytest.raises(ValueError) as e:
        TransformerBlock(w, n_heads=NH, n_kv_heads=NKV, qkv_bias=True).forward(_x())
    assert "k_proj.bias" in str(e.value) and "shape" in str(e.value)


def test_an_arithmetically_inert_record_reproduces_the_default_bits():
    base = TransformerBlock(_weights(), n_heads=NH, n_kv_heads=NKV)
    inert = TransformerBlock(_weights(), n_heads=NH, n_kv_heads=NKV, rope_scaling={"type": "linear", "factor": 1.0})
    x = _x()
    assert _same(base.forward(x), inert.forward(x))
    st_a, st_b = base.allocate_state(B, L + 2), inert.allocate_state(B, L + 2)
    assert _same(base.forward(x, st_a), inert.forward(x, st_b))
    assert _same(base.step(x[:, :1], st_a), inert.step(x[:, :1], st_b))
    assert _same(st_a.k_cache, st_b.k_cache) and _same(st_a.v_cache, st_b.v_cache)


def test_backward_refuses_a_non_default_record_by_name():
    blk = TransformerBlock(_weights(), n_heads=NH, n_kv_heads=NKV, norm="layernorm")
    with pytest.raises(NotImplementedError) as e:
        blk.backward(_x(), _x(seed=1))
    assert "default block options only" in str(e.value) and "norm='layernorm'" in str(e.value)


def test_decode_session_carries_the_record():
    blk = TransformerBlock(_weights(qkv_bias=True, o_bias=True, mlp_bias=True, qk_norm=True), n_heads=NH,
                           n_kv_heads=NKV, rope_theta=1000000.0, rope_scaling={"type": "linear", "factor": 2.0},
                           rope_dim=8, qkv_bias=True, o_bias=True, norm="rmsnorm_offset", norm_eps=1e-5,
                           mlp="geglu_tanh", mlp_bias=True, qk_norm=True, attn_softcap=30.0)
    x = _x()
    st = blk.allocate_state(B, L)
    with blk.decode_session(st) as sess:
        parts = [sess.forward(x[:, :3])]
        for t in range(3, L):
            parts.append(sess.step(x[:, t:t + 1]))
    assert _same(np.concatenate([np.asarray(p) for p in parts], axis=1), blk.forward(x))


def test_the_columns_device_takes_the_same_constructor():
    w = _weights(qkv_bias=True)
    blk = TransformerBlock(w, n_heads=NH, n_kv_heads=NKV, qkv_bias=True, rope_theta=1000000.0, device=HERE)
    params = blk.get_params()
    assert params["qkv_bias"] is True and params["rope_theta"] == 1000000.0 and params["device"] == HERE
    with pytest.raises(ValueError):
        TransformerBlock(w, n_heads=NH, n_kv_heads=NKV, device=HERE).forward(_x())  # bias without its flag
    default = TransformerBlock(w, n_heads=NH, n_kv_heads=NKV, qkv_bias=True, rope_theta=1000000.0)
    assert _same(blk.forward(_x()), default.forward(_x()))
