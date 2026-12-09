# SPDX-License-Identifier: Apache-2.0
"""TransformerBlock, TransformerState and the decode session at the Python boundary: what the old package's
bindings/mojolearn/tests/test_transformer_surface.py, test_transformer_public_boundary.py,
test_transformer_state_refusals.py and test_transformer_hd128.py (last at e8b04101e1^) checked there and no current
file did (audit parity-tests E, chunk 7):

- the refusals on the Python side and the core's refusals reached from Python, by name and class;
- the block output against the float64 contract reference (configs A and B, the sliding window) and the backward
  against the float64 analytic gradients, read from src/checks/native_tests/fixtures/parity_transformer/
  reference.json (tools/oracle/gen_parity_transformer.py), at the old tolerances;
- the state bookkeeping, decode == prefill, split prefill == whole prefill, the ring, a ring snapshot resumed, and
  repeat calls, through the Python surface (the KV cache crosses the boundary on every call);
- the state's views, its pickled checkpoint, hooks never invoked, the decode session's rules, refused state metadata
  leaving the cache intact, and the head_dim 128 block (frozen weights, ordered non-finite refusal).

The host column's decode == prefill, split prefill, window and backward repeatability are also the native check
src/checks/native_tests/transformer_host_block.mojo. No expected value is computed with NumPy here: the references
are the stored fixture; the other assertions are equalities of two calls, literals, or the cache layout.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import array
import json
import os
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

TransformerBlock = ml.TransformerBlock
TransformerState = ml.TransformerState

W_NAMES = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_proj.weight", "k_proj.weight",
           "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "src", "checks",
                        "native_tests", "fixtures", "parity_transformer", "reference.json")

A_DM, A_NH, A_NKV, A_HD, A_IT = 32, 2, 1, 16, 64
L, BATCH, CAP = 4, 2, 8


def _uniform(rng, shape, lo, hi):
    return (lo + (hi - lo) * rng.random(shape)).astype(np.float32)


def _weights(rng, dm, n_heads, n_kv, head_dim, it):
    """Fan-in-scaled projections, near-one norm weights (input layout only)."""
    qw, kw = n_heads * head_dim, n_kv * head_dim
    s_in = float(dm) ** -0.5
    s_it = float(it) ** -0.5
    return {
        "input_layernorm.weight": _uniform(rng, (dm,), 0.5, 1.5),
        "post_attention_layernorm.weight": _uniform(rng, (dm,), 0.5, 1.5),
        "q_proj.weight": _uniform(rng, (qw, dm), -s_in, s_in),
        "k_proj.weight": _uniform(rng, (kw, dm), -s_in, s_in),
        "v_proj.weight": _uniform(rng, (kw, dm), -s_in, s_in),
        "o_proj.weight": _uniform(rng, (dm, qw), -s_in, s_in),
        "gate_proj.weight": _uniform(rng, (it, dm), -s_in, s_in),
        "up_proj.weight": _uniform(rng, (it, dm), -s_in, s_in),
        "down_proj.weight": _uniform(rng, (dm, it), -s_it, s_it),
    }


def _bits(a):
    return np.ascontiguousarray(np.asarray(a), dtype=np.float32).tobytes()


def _within(got, want, rtol, atol):
    g = np.asarray(got, np.float64).reshape(-1).tolist()
    w = np.asarray(want, np.float64).reshape(-1).tolist()
    return len(g) == len(w) and all(abs(a - b) <= atol + rtol * abs(b) for a, b in zip(g, w))


def _finite(a):
    return all(v == v and abs(v) != float("inf") for v in np.asarray(a, np.float64).reshape(-1).tolist())


def _config_a():
    rng = np.random.default_rng(0x54726E73)
    wa = _weights(rng, A_DM, A_NH, A_NKV, A_HD, A_IT)
    xa = _uniform(rng, (BATCH, L, A_DM), -2.0, 2.0)
    return wa, xa, TransformerBlock(wa, n_heads=A_NH, n_kv_heads=A_NKV)


def _fixture(name):
    if not os.path.exists(_FIXTURE):
        pytest.skip("run tools/oracle/gen_parity_transformer.py --write first")
    with open(_FIXTURE) as f:
        c = json.load(f)[name]
    w = {k: np.asarray(v, np.float32) for k, v in c["weights"].items()}
    return c, w


def _used(state, blk_kv, hd, tokens):
    """The packed used prefix of both caches at `tokens` (the cache layout: batch, kv head, used length, head_dim)."""
    n = state.batch_size * blk_kv * tokens * hd
    return np.asarray(state.k_cache).reshape(-1)[:n], np.asarray(state.v_cache).reshape(-1)[:n]


# ---------------------------------------------------------------- the surface's refusals

def test_surface_refusals():
    wa, xa, blk = _config_a()
    x64 = np.zeros((1, 2, A_DM), np.float64)
    with pytest.raises(TypeError, match="float64"):
        blk.forward(x64)
    with pytest.raises(TypeError, match="bfloat16"):
        blk.forward(x64)
    with pytest.raises(ValueError, match=r"\(B, L, d_model\)"):
        blk.forward(np.zeros((2, A_DM), np.float32))
    with pytest.raises(ValueError, match="d_model"):
        blk.forward(np.zeros((1, 2, A_DM + 1), np.float32))
    with pytest.raises(ValueError, match="exactly one token"):
        blk.step(np.zeros((1, 2, A_DM), np.float32), blk.allocate_state(1, CAP))
    with pytest.raises(ValueError, match="state is required"):
        blk.step(np.zeros((1, 1, A_DM), np.float32), None)
    bad = dict(wa)
    bad["up_proj.weight"] = wa["up_proj.weight"].astype(np.float64)
    with pytest.raises(TypeError, match="up_proj.weight"):
        TransformerBlock(bad, n_heads=A_NH, n_kv_heads=A_NKV)
    bad = dict(wa)
    bad["k_proj.weight"] = wa["k_proj.weight"].T.copy()
    with pytest.raises(ValueError, match="k_proj.weight"):
        TransformerBlock(bad, n_heads=A_NH, n_kv_heads=A_NKV)
    bad = dict(wa)
    del bad["o_proj.weight"]
    with pytest.raises(ValueError, match="missing"):
        TransformerBlock(bad, n_heads=A_NH, n_kv_heads=A_NKV)
    with pytest.raises(ValueError, match="n_heads"):
        TransformerBlock(wa, n_heads=3)
    st_bad = blk.allocate_state(1, CAP)
    st_bad.k_cache = np.asarray(st_bad.k_cache).reshape(-1)[: np.asarray(st_bad.k_cache).size // 2].copy()
    with pytest.raises(ValueError, match="state buffer k_cache"):
        blk.step(np.zeros((1, 1, A_DM), np.float32), st_bad)
    with pytest.raises(ValueError, match="batch_size"):
        blk.forward(xa, blk.allocate_state(1, CAP))


def test_core_refusals_reached_from_python():
    wa, xa, blk = _config_a()
    st_full = blk.allocate_state(1, L)
    blk.forward(xa[:1], st_full)
    with pytest.raises(Exception, match="capacity"):
        blk.step(xa[:1, :1, :], st_full)
    with pytest.raises(Exception, match="ceiling"):
        blk.forward(xa[:1, :1, :], blk.allocate_state(1, 9000))
    st_neg = blk.allocate_state(BATCH, CAP)
    st_neg.cached_tokens = -1
    with pytest.raises(Exception, match="cached_tokens"):
        blk.forward(xa, st_neg)
    x_nan = xa[:1].copy()
    x_nan[0, 1, 2] = np.nan
    with pytest.raises(Exception, match="hidden_states"):
        blk.forward(x_nan)
    w_odd = _weights(np.random.default_rng(5), 5, 1, 1, 5, 8)
    with pytest.raises(Exception, match="even"):
        TransformerBlock(w_odd, n_heads=1).forward(np.zeros((1, 2, 5), np.float32))


# ---------------------------------------------------------------- the float64 contract reference (stored)

@pytest.mark.parametrize("name", ["A", "B", "window"])
def test_forward_matches_the_float64_reference(name):
    c, w = _fixture(name)
    blk = TransformerBlock(w, n_heads=c["n_heads"], n_kv_heads=c["n_kv_heads"], window=c["window"])
    x = np.asarray(c["x"], np.float32)
    y = np.asarray(blk.forward(x))
    assert y.shape == x.shape and _finite(y)
    assert _within(y, c["y"], c["rtol"], c["atol"])


@pytest.mark.parametrize("name", ["backward0", "backward3"])
def test_backward_matches_the_float64_gradients(name):
    c, w = _fixture(name)
    blk = TransformerBlock(w, n_heads=c["n_heads"], n_kv_heads=c["n_kv_heads"], window=c["window"])
    x = np.asarray(c["x"], np.float32)
    dy = np.asarray(c["dy"], np.float32)
    got = blk.backward(x, dy)
    want = c["grads"]
    assert set(got) == set(want)
    for gname in ("x",) + W_NAMES:  # driver-loop: over the ten gradients
        g = np.asarray(got[gname])
        assert g.dtype == np.float32 and list(g.shape) == list(np.asarray(want[gname]).shape), gname
        assert _within(g, want[gname], c["rtol"], c["atol"]), gname
    again = blk.backward(x, dy)
    assert all(_bits(got[n]) == _bits(again[n]) for n in got)


def test_backward_refusals():
    wa, xa, blk = _config_a()
    with pytest.raises(ValueError, match="grad_output"):
        blk.backward(xa, xa[:, :1, :])
    with pytest.raises(TypeError, match="float64"):
        blk.backward(xa, xa.astype(np.float64))


# ---------------------------------------------------------------- state, decode, resumption, determinism

def test_state_bookkeeping_decode_resumption_and_repeat():
    wa, xa, blk = _config_a()
    ya = np.asarray(blk.forward(xa))
    st = blk.allocate_state(BATCH, CAP)
    y_st = blk.forward(xa, st)
    assert st.cached_tokens == L
    assert _bits(y_st) == _bits(ya)
    assert np.asarray(st.keys()).shape == (BATCH, A_NKV, L, A_HD)
    assert np.asarray(st.values()).shape == (BATCH, A_NKV, L, A_HD)
    assert any(v != 0.0 for v in np.asarray(st.keys()).reshape(-1).tolist())
    std = blk.allocate_state(BATCH, CAP)
    for t in range(L):  # driver-loop: over the decode steps
        yt = np.asarray(blk.step(xa[:, t:t + 1, :], std))
        assert _bits(yt[:, 0, :]) == _bits(ya[:, t, :]), t
    assert std.cached_tokens == L
    ks, vs = _used(st, A_NKV, A_HD, L)
    kd, vd = _used(std, A_NKV, A_HD, L)
    assert _bits(kd) == _bits(ks) and _bits(vd) == _bits(vs)
    sts = blk.allocate_state(BATCH, CAP)
    y_head = blk.forward(xa[:, :L - 1, :], sts)
    assert sts.cached_tokens == L - 1
    assert _bits(y_head) == _bits(ya[:, :L - 1, :])
    y_tail = np.asarray(blk.step(xa[:, L - 1:L, :], sts))
    assert sts.cached_tokens == L
    assert _bits(y_tail[:, 0, :]) == _bits(ya[:, L - 1, :])
    k1, v1 = _used(sts, A_NKV, A_HD, L)
    assert _bits(k1) == _bits(ks) and _bits(v1) == _bits(vs)
    assert _bits(blk.forward(xa)) == _bits(ya)


def test_sliding_window_through_the_ring():
    W_WIN, W_L, cut = 3, 8, 5
    wa, xa, blk = _config_a()
    blk_w = TransformerBlock(wa, n_heads=A_NH, n_kv_heads=A_NKV, window=W_WIN)
    xw = _uniform(np.random.default_rng(7), (BATCH, W_L, A_DM), -2.0, 2.0)
    yw = np.asarray(blk_w.forward(xw))
    y_full = np.asarray(blk.forward(xw))
    assert yw.shape == (BATCH, W_L, A_DM)
    assert _bits(yw[:, W_WIN:, :]) != _bits(y_full[:, W_WIN:, :])
    assert _bits(yw[:, :W_WIN, :]) == _bits(y_full[:, :W_WIN, :])
    with pytest.raises(ValueError, match="window"):
        TransformerBlock(wa, n_heads=A_NH, n_kv_heads=A_NKV, window=-1)
    with pytest.raises(ValueError, match="window"):
        blk_w.forward(xw, blk.allocate_state(BATCH, W_L))
    stw = blk_w.allocate_state(BATCH, W_L)
    assert np.asarray(stw.k_cache).reshape(-1).size == BATCH * A_NKV * W_WIN * A_HD
    assert _bits(blk_w.forward(xw, stw)) == _bits(yw)
    assert stw.cached_tokens == W_L
    assert np.asarray(stw.keys()).shape == (BATCH, A_NKV, W_WIN, A_HD)
    stwd = blk_w.allocate_state(BATCH, W_L)
    for t in range(W_L):  # driver-loop: over the ring decode steps
        yt = np.asarray(blk_w.step(xw[:, t:t + 1, :], stwd))
        assert _bits(yt[:, 0, :]) == _bits(yw[:, t, :]), t
    assert _bits(stwd.k_cache) == _bits(stw.k_cache) and _bits(stwd.v_cache) == _bits(stw.v_cache)
    sts = blk_w.allocate_state(BATCH, W_L)
    assert _bits(blk_w.forward(xw[:, :cut, :], sts)) == _bits(yw[:, :cut, :])
    snap_k, snap_v, snap_n = np.asarray(sts.k_cache).copy(), np.asarray(sts.v_cache).copy(), sts.cached_tokens
    y_tail = blk_w.forward(xw[:, cut:, :], sts)
    assert _bits(y_tail) == _bits(yw[:, cut:, :])
    assert _bits(sts.k_cache) == _bits(stw.k_cache)
    st_rt = blk_w.allocate_state(BATCH, W_L)
    st_rt.k_cache = snap_k.copy()
    st_rt.v_cache = snap_v.copy()
    st_rt.cached_tokens = snap_n
    assert _bits(blk_w.forward(xw[:, cut:, :], st_rt)) == _bits(y_tail)
    assert _bits(st_rt.v_cache) == _bits(sts.v_cache)


# ---------------------------------------------------------------- refused state metadata leaves the cache intact

def _refused_without_publication(changes, name, error_type):
    rng = np.random.default_rng(20261029)
    block = TransformerBlock(_weights(rng, 8, 2, 1, 4, 16), n_heads=2, n_kv_heads=1)
    state = block.allocate_state(1, 4)
    x = np.full((1, 1, 8), 0.125, dtype=np.float32)
    assert np.asarray(block.forward(x, state)).shape == x.shape
    assert state.cached_tokens == 1
    before = (_bits(state.k_cache), _bits(state.v_cache))
    original = {field: getattr(state, field) for field in changes}
    for field, value in changes.items():  # driver-loop: over the changed fields
        setattr(state, field, value)
    with pytest.raises(error_type, match=name):
        block.step(x, state)
    assert (_bits(state.k_cache), _bits(state.v_cache)) == before
    for field, value in changes.items():  # driver-loop: over the changed fields
        assert getattr(state, field) == value
    if "cached_tokens" not in changes:
        assert state.cached_tokens == 1
    for field, value in original.items():  # driver-loop: over the changed fields
        setattr(state, field, value)
    assert np.asarray(block.step(x, state)).shape == x.shape
    assert state.cached_tokens == 2


def test_batch_size_refusal_preserves_prior_kv():
    _refused_without_publication({"batch_size": 2}, "batch_size", ValueError)


def test_window_refusal_preserves_prior_kv():
    _refused_without_publication({"window": 1}, "window", ValueError)


def test_negative_cached_tokens_preserves_prior_kv():
    _refused_without_publication({"cached_tokens": -1}, "cached_tokens", Exception)


def test_first_dimension_refusal_keeps_original_precedence():
    _refused_without_publication({"batch_size": 2, "window": 1, "cached_tokens": -1}, "batch_size", ValueError)


# ---------------------------------------------------------------- TransformerState's views and admission

def _cache_state(*, window=0, cached=0, batch=2, kv=2, hd=2, capacity=8):
    slots = window or capacity
    keys = array.array("f", range(batch * kv * slots * hd))
    values = array.array("f", (100 + i for i in range(len(keys))))
    return TransformerState(batch, kv, hd, capacity, keys, values, cached, window)


def test_state_unwindowed_views_retain_owner_and_alias_cache():
    state = _cache_state(cached=3)
    keys = state.keys()
    values = state.values()
    assert np.asarray(keys).shape == np.asarray(values).shape == (2, 2, 3, 2)
    state.k_cache[1] = 71
    assert np.asarray(keys).reshape(-1)[1] == 71
    original = np.asarray(values).copy()
    del state
    assert np.asarray(values).tobytes() == original.tobytes()


@pytest.mark.parametrize("cached", [0, 2, 3, 5, 8])
def test_state_ring_is_chronological_copy(cached):
    state = _cache_state(window=3, cached=cached)
    held = min(cached, 3)
    source = np.frombuffer(state.k_cache, dtype=np.float32).reshape(2, 2, 3, 2)
    order = [(cached - held + i) % 3 for i in range(held)]
    expected = source[:, :, order, :].copy()  # the ring in chronological order (layout)
    actual = state.keys()
    assert np.asarray(actual).tobytes() == expected.tobytes()
    state.k_cache[0] = -99
    assert np.asarray(actual).tobytes() == expected.tobytes()
    assert state.capacity == 3


def test_state_checkpoint_roundtrip_keeps_cache_layout():
    state = _cache_state(window=3, cached=5)
    restored = pickle.loads(pickle.dumps(state))
    assert np.asarray(restored.keys()).tobytes() == np.asarray(state.keys()).tobytes()
    assert restored.cached_tokens == 5 and restored.capacity == 3


def test_state_rejects_scalar_hooks_before_conversion():
    calls = []

    class Hook:
        def __int__(self):
            calls.append("int")
            return 1

        def __index__(self):
            calls.append("index")
            return 1

    with pytest.raises(TypeError):
        TransformerState(Hook(), 1, 1, 1, array.array("f", [0]), array.array("f", [0]))
    assert calls == []
    state = _cache_state()
    state.cached_tokens = Hook()
    with pytest.raises(TypeError):
        state.keys()
    assert calls == []


def test_state_buffer_protocol_is_not_invoked():
    calls = []

    class BufferHook:
        def __buffer__(self, flags):
            calls.append("buffer")
            return memoryview(array.array("f", [0]))

    with pytest.raises(TypeError):
        TransformerState(1, 1, 1, 1, BufferHook(), array.array("f", [0]))
    assert calls == []


# ---------------------------------------------------------------- the decode session

def _small_block_and_weights():
    d, it = 16, 32
    rng = np.random.default_rng(27)
    shapes = ((d,), (d,), (d, d), (d, d), (d, d), (d, d), (it, d), (it, d), (d, it))
    weights = {name: rng.normal(0, .01, shape).astype(np.float32) for name, shape in zip(W_NAMES, shapes)}
    weights[W_NAMES[0]].fill(1)
    weights[W_NAMES[1]].fill(1)
    return TransformerBlock(weights, n_heads=1, numeric_mode="identical"), weights


def _small_block():
    return _small_block_and_weights()[0]


def test_decode_session_state_roundtrip_and_original_route_bits():
    block = _small_block()
    source = np.full((1, 2, 16), .01, dtype=np.float32)
    reference = block.allocate_state(1, 6)
    expected = np.asarray(block.forward(source, reference)).copy()
    state = block.allocate_state(1, 6)
    with block.decode_session(state) as session:
        assert np.asarray(session.forward(source)).tobytes() == expected.tobytes()
        session.sync_state()
        snapshot = np.asarray(state.keys()).copy()
        session.load_state()
        assert np.asarray(state.keys()).tobytes() == snapshot.tobytes()
    assert not session.is_open
    assert state.cached_tokens == 2
    assert np.asarray(state.keys()).tobytes() == np.asarray(reference.keys()).tobytes()


def test_decode_session_kept_steps_match_single_forwards():
    block = _small_block()
    tokens = np.random.default_rng(31).normal(0, .1, (8, 1, 1, 16)).astype(np.float32)
    reference = block.allocate_state(1, 8)
    expected = [np.asarray(block.forward(t, reference)).copy() for t in tokens]
    state = block.allocate_state(1, 8)
    with block.decode_session(state) as session:
        for i, t in enumerate(tokens):  # driver-loop: over the tokens
            assert np.asarray(session.forward(t)).tobytes() == expected[i].tobytes()
            assert state.cached_tokens == i + 1
    assert np.asarray(state.keys()).tobytes() == np.asarray(reference.keys()).tobytes()


def test_decode_session_sees_a_foreign_cached_tokens_write():
    block = _small_block()
    x = np.full((1, 1, 16), .02, dtype=np.float32)
    state = block.allocate_state(1, 6)
    with block.decode_session(state) as session:
        session.step(x)
        session.step(x)
        assert state.cached_tokens == 2
        state.cached_tokens = 0
        with pytest.raises(ValueError, match="cached_tokens = 0"):
            session.step(x)
        state.cached_tokens = 2
        session.step(x)
        assert state.cached_tokens == 3


def test_decode_rejects_mutable_state_hooks_without_invocation():
    block = _small_block()
    state = block.allocate_state(1, 6)
    calls = []

    class Hook:
        def __int__(self):
            calls.append("int")
            return 0

    with block.decode_session(state) as session:
        state.cached_tokens = Hook()
        with pytest.raises(TypeError):
            session.step(np.zeros((1, 1, 16), dtype=np.float32))
        assert calls == []
        state.cached_tokens = 0


def test_decode_session_keeps_the_admitted_weights():
    """Weights edited in place after the block was made do not reach an open session's later steps."""
    tokens = np.random.default_rng(41).normal(0, .1, (6, 1, 16)).astype(np.float32)
    reference_block = _small_block()
    reference = reference_block.allocate_state(1, 8)
    with reference_block.decode_session(reference) as session:
        expected = [np.asarray(session.step(t)).copy() for t in tokens]
    block, weights = _small_block_and_weights()
    state = block.allocate_state(1, 8)
    with block.decode_session(state) as session:
        for i, t in enumerate(tokens):  # driver-loop: over the tokens
            if i == 2:
                for value in weights.values():  # driver-loop: over the caller's arrays
                    value *= 3
            actual = np.asarray(session.step(t))
            assert actual.shape == (1, 1, 16)
            assert actual.tobytes() == expected[i].tobytes()
            assert state.cached_tokens == i + 1
        session.sync_state()
    assert np.asarray(state.keys()).tobytes() == np.asarray(reference.keys()).tobytes()


# ---------------------------------------------------------------- head_dim 128

def test_transformer_hd128_public_block():
    rng = np.random.default_rng(0x128B10C)
    weights = _weights(rng, 128, 1, 1, 128, 256)
    x = _uniform(rng, (2, 5, 128), -2, 2)
    dy = _uniform(rng, x.shape, -0.5, 0.5)
    for window in (0, 3):  # driver-loop: over two windows
        block = TransformerBlock(weights, n_heads=1, n_kv_heads=1, head_dim=128, window=window)
        cache = block.allocate_state(2, 5)
        y = np.asarray(block.forward(x, cache))
        grads = block.backward(x, dy)
        assert set(grads) == {"x"} | set(W_NAMES)
        split = block.allocate_state(2, 5)
        prefix = np.asarray(block.forward(x[:, :4, :], split))
        tail = np.asarray(block.step(x[:, 4:5, :], split))
        assert _bits(np.concatenate((prefix, tail), axis=1)) == _bits(y)
        assert _bits(split.k_cache) == _bits(cache.k_cache)
        assert _bits(split.v_cache) == _bits(cache.v_cache)
        assert split.cached_tokens == cache.cached_tokens == 5
        # an in-place edit of the caller's array after construction never reaches the block
        q = weights["q_proj.weight"].reshape(-1)
        saved_q = q[3]
        q[3] = np.float32(np.nan)
        try:
            assert _bits(block.forward(x)) == _bits(y)
        finally:
            q[3] = saved_q
        # new weights through set_params: the next forward refuses the non-finite one, in named order
        bad = {name: np.array(value, copy=True) for name, value in weights.items()}
        bad["q_proj.weight"].reshape(-1)[3] = np.float32(np.nan)
        bad["k_proj.weight"].reshape(-1)[0] = np.float32(np.inf)
        with pytest.raises(Exception, match="NaN in q_proj.weight at flat index 3"):
            block.set_params(weights=bad)
            block.forward(x)
        block.set_params(weights=weights)
        assert _bits(block.forward(x)) == _bits(y)
