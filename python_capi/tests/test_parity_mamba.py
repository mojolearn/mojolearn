# SPDX-License-Identifier: Apache-2.0
"""The Mamba-1/2/3 blocks at the Python boundary (audit parity-tests E, chunk 4): what the old package's
bindings/mojolearn/tests/test_mamba_boundary.py, test_mamba_surface.py, test_mamba1_backward_surface.py and
test_mamba23_backward_surface.py (last at e8b04101e1^) checked there and no current file did:

- a forward reads the caller's x in place, never writes it, and a strided x gives the contiguous x's bytes;
- the refusals of the block, the step and the state in the core's words (mamba/nn_block_member.mojo);
- the state bookkeeping a caller reads (buffered_tokens, pending, the sealed boundary h, theta in [0, 2 pi), the
  report sizes), the Mamba-3 Input_States pending flag consumed by the next call, a repeated continuation
  byte-identical (identical mode), and a pending continuation on a mid-sequence state refused ("fresh");
- backward: one float32, C-contiguous gradient per leaf (x, then the weights in state_dict order), new storage on
  every call, the same words twice (identical mode), zero for a zero cotangent, a reversed (strided) x and cotangent
  answered as their contiguous copies, new weights by load_state_dict giving new gradients, and the refusals.

The numerics are native: the corpus forwards against their float64 references (pixi.toml check-mamba-corpus,
check-mamba2-corpus, check-mamba3-corpus over src/mamba/checks/mamba*_check.mojo dumps), decode == prefill
(src/mamba/checks/mamba_check.mojo clause_d, mamba2_check.mojo / mamba3_check.mojo gate_d and decode-cross,
src/checks/native_tests/mamba_decode_sessions.mojo, mamba3_prefix_step.mojo), the Input_States continuation
(mamba3_check.mojo continuation), the backward against stored float64 autograd (src/checks/native_tests/
oracle_blocks.mojo, tools/oracle/gen_blocks.py) and its digests (src/mamba/checks/mamba_tape_backward_check.mojo).
Here every expected value is the block's own other route (no NumPy math). The old package's Python-side dtype
refusals (a float64 x or weight refused rather than converted) are replaced by the adapter's convert-once rule
(python_capi/mojolearn_capi/_runtime.py `_block_arrays` / `_function_array`), and are not ported.

PARALLEL PLAN: every test is independent (its own blocks, no shared state, no file written), so `pytest -n <cores>`
splits them over every core."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

DM, DI, NH = 32, 64, 1
TWO_PI_F32 = np.float32(6.2831855)  # bits 0x40C90FDB
IDENTICAL = ml.numeric_mode() == "identical"

SHAPES = {
    "mamba1": {"norm.weight": (DM,), "in_proj.weight": (2 * DI, DM), "conv1d.weight": (DI, 1, 4),
               "conv1d.bias": (DI,), "x_proj.weight": (2 + 32, DI), "dt_proj.weight": (DI, 2),
               "dt_proj.bias": (DI,), "A_log": (DI, 16), "D": (DI,), "out_proj.weight": (DM, DI)},
    "mamba2": {"block_norm.weight": (DM,), "in_proj.weight": (2 * DI + 256 + NH, DM),
               "conv1d.weight": (DI + 256, 1, 4), "conv1d.bias": (DI + 256,), "dt_bias": (NH,), "A_log": (NH,),
               "D": (NH,), "norm.weight": (DI,), "out_proj.weight": (DM, DI)},
    "mamba3": {"block_norm.weight": (DM,), "in_proj.weight": (2 * DI + 256 + 3 * NH + 32, DM), "dt_bias": (NH,),
               "B_norm.weight": (128,), "C_norm.weight": (128,), "B_bias": (NH, 128), "C_bias": (NH, 128),
               "D": (NH,), "out_proj.weight": (DM, DI)},
}
ONES = ("norm.weight", "block_norm.weight", "B_norm.weight", "C_norm.weight")
CLASSES = {"mamba1": "Mamba1Block", "mamba2": "Mamba2Block", "mamba3": "Mamba3Block"}


def _weights(kind, salt=0):
    """The old test's ramp weights (no generator): norms 1, every other tensor ((k + 7 i + salt) % 11 - 5) / 32;
    Mamba-3's dt_bias in [-7, -2] so the chunked recurrence recurses."""
    out = {}
    for i, (name, shape) in enumerate(sorted(SHAPES[kind].items())):
        n = int(np.prod(shape))
        if name in ONES:
            a = np.ones(n, np.float32)
        elif kind == "mamba3" and name == "dt_bias":
            a = np.full(n, -4.0, np.float32)
        else:
            a = ((np.arange(n, dtype=np.float32) + 7 * i + salt) % 11 - 5) / 32.0
        out[name] = np.ascontiguousarray(a.astype(np.float32).reshape(shape))
    return out


def _block(kind, salt=0):
    return getattr(ml, CLASSES[kind])(_weights(kind, salt))


def _tokens(rows, length, salt=0):
    a = ((np.arange(rows * length * DM, dtype=np.float32) + salt) % 13 - 6) / 64.0
    return np.ascontiguousarray(a.reshape(rows, length, DM))


def _cotangent(x):
    i = np.arange(x.size).reshape(x.shape)
    return (((i * 19 + 5) % 43 - 21) / 32).astype(np.float32)


def _grads(result, names):
    if hasattr(result, "keys"):
        assert list(result.keys())[:len(names)] == names
        return [result[n] for n in names]
    items = list(result)
    assert len(items) == len(names)
    return items


def _names(kind):
    return ["x"] + list(SHAPES[kind])


def _bytes(a):
    return np.ascontiguousarray(np.asarray(a)).tobytes()


# ---- test_mamba_boundary.py::test_block_forward_reads_x_in_place_and_matches_the_copy


@pytest.mark.parametrize("kind", ["mamba1", "mamba2", "mamba3"])
def test_block_forward_reads_x_in_place_and_matches_the_copy(kind):
    block = _block(kind)
    x = _tokens(2, 7)
    before = x.tobytes()
    y_in_place = _bytes(block.forward(x))
    y_copy = _bytes(block.forward(x.copy()))
    assert y_in_place == y_copy
    assert x.tobytes() == before
    assert x.flags.writeable  # a forward never freezes its input
    strided = np.ascontiguousarray(np.repeat(x, 2, axis=2))[:, :, ::2]
    assert _bytes(block.forward(strided)) == y_copy


# ---- test_mamba_surface.py REFUSALS


def test_mamba1_refusals_name_the_problem():
    block = _block("mamba1")
    with pytest.raises(Exception, match=r"x must be \(B, L, d_model\)"):
        block.forward(np.zeros((1, 2, DM + 1), np.float32))
    with pytest.raises(Exception, match="exactly one token"):
        block.step(np.zeros((1, 2, DM), np.float32), block.allocate_state(1))
    with pytest.raises(Exception, match="state is required"):
        block.step(np.zeros((1, 1, DM), np.float32), None)
    bad = _weights("mamba1")
    bad["in_proj.weight"] = bad["in_proj.weight"].T.copy()
    with pytest.raises(Exception, match="in_proj.weight"):
        ml.Mamba1Block(bad)
    del bad["D"]
    with pytest.raises(Exception, match="missing"):
        ml.Mamba1Block(bad)
    # a state whose h is not this block's shape is refused by the piece's name
    st = ml.Mamba1State(np.zeros((1, DI, 4), np.float32), np.zeros((1, DI, 8), np.float32))
    with pytest.raises(Exception, match="h has"):
        block.step(np.zeros((1, 1, DM), np.float32), st)


@pytest.mark.parametrize("kind", ["mamba2", "mamba3"])
def test_mamba23_d_model_must_be_a_multiple_of_32(kind):
    w = {n: np.zeros(1, np.float32) for n in SHAPES[kind]}
    w["block_norm.weight"] = np.zeros((40,), np.float32)
    with pytest.raises(Exception, match="multiple of 32"):
        getattr(ml, CLASSES[kind])(w)


def test_mamba3_refusals_name_the_problem():
    block = _block("mamba3")
    with pytest.raises(Exception, match="state is required"):
        block.step(np.zeros((1, 1, DM), np.float32), None)
    with pytest.raises(Exception, match="exactly one token"):
        block.step(np.zeros((1, 2, DM), np.float32), block.allocate_state(1))
    bad = _weights("mamba3")
    bad["in_proj.weight"] = bad["in_proj.weight"].T.copy()
    with pytest.raises(Exception, match="in_proj.weight"):
        ml.Mamba3Block(bad)


# ---- test_mamba_surface.py MAMBA-2 forward / resumption, MAMBA-3 forward / chunk-crossing (the state a caller reads)


def test_mamba2_state_bookkeeping():
    block = _block("mamba2")
    x = _tokens(2, 4)
    st = block.allocate_state(2)
    y = np.asarray(block.forward(x, st))
    assert y.shape == (2, 4, DM)
    assert int(st.buffered_tokens) == 4, "one open chunk after an L = 4 prefill"
    assert not np.any(np.asarray(st.h)), "the boundary h stays zero with no completed chunk"
    split = block.allocate_state(2)
    block.forward(x[:, :3], split)
    assert int(split.buffered_tokens) == 3
    block.step(x[:, 3:4], split)
    assert int(split.buffered_tokens) == 4


def test_mamba3_state_bookkeeping():
    block = _block("mamba3")
    x = _tokens(2, 4)
    st = block.allocate_state(2)
    y = np.asarray(block.forward(x, st))
    assert y.shape == (2, 4, DM) and bool(np.isfinite(y).all())
    assert int(st.buffered_tokens) == 4 and bool(st.pending) is False
    assert not np.any(np.asarray(st.h)), "the sealed boundary h stays zero inside one working chunk"
    theta = np.asarray(st.theta)
    assert bool(np.any(theta)), "theta advanced"
    assert bool((theta >= 0.0).all() and (theta < TWO_PI_F32).all()), "theta stays in [0, 2 pi)"
    h = (2 * DM) // 64
    assert np.asarray(block.h_last_).size == 2 * h * 64 * 128
    assert np.asarray(block.k_last_).size == 2 * h * 128
    assert np.asarray(block.v_last_).size == 2 * h * 64
    assert np.asarray(block.theta_last_).size == 2 * h * 32
    # across the Q = 64 seal: a prefill of 70 keeps the last working chunk's 6 rows and a nonzero sealed h
    long = _tokens(1, 70, salt=3)
    whole = block.allocate_state(1)
    block.forward(long, whole)
    assert int(whole.buffered_tokens) == 70 - 64
    assert bool(np.any(np.asarray(whole.h)))
    split = block.allocate_state(1)
    block.forward(long[:, :60], split)
    assert int(split.buffered_tokens) == 60
    for t in range(60, 70):
        block.step(long[:, t:t + 1], split)
    assert int(split.buffered_tokens) == int(whole.buffered_tokens)


# ---- test_mamba_surface.py MAMBA-3 Input_States continuation


def test_mamba3_input_states_are_pending_until_the_next_call():
    block = _block("mamba3")
    x = _tokens(2, 4)
    fresh = _bytes(block.forward(x, block.allocate_state(2)))
    h = (2 * DM) // 64
    rng = np.random.default_rng(0x4D6D6233)  # inputs only
    theta0 = (6.25 * rng.random((2, h, 32))).astype(np.float32)
    h0 = (rng.random((2, h, 64, 128)) - 0.5).astype(np.float32)
    k0 = (rng.random((2, h, 128)) - 0.5).astype(np.float32)
    v0 = (rng.random((2, h, 64)) - 0.5).astype(np.float32)
    a = block.allocate_state(2)
    a.set_input_states(theta0, h0, k0, v0)
    assert bool(a.pending) is True
    ya = _bytes(block.forward(x, a))
    assert bool(a.pending) is False, "the call consumes the pending pieces"
    assert ya != fresh, "the continuation reached the core"
    b = block.allocate_state(2)
    b.set_input_states(theta0, h0, k0, v0)
    yb = _bytes(block.forward(x, b))
    if IDENTICAL:
        assert ya == yb
        assert _bytes(a.theta) == _bytes(b.theta) and _bytes(a.h) == _bytes(b.h)
    mid = block.allocate_state(2)
    block.forward(x, mid)
    mid.set_input_states(theta0, h0, k0, v0)
    with pytest.raises(Exception, match="fresh"):
        block.forward(x, mid)


# ---- test_mamba1_backward_surface.py and test_mamba23_backward_surface.py


@pytest.mark.parametrize("kind", ["mamba1", "mamba2", "mamba3"])
def test_backward_gradients_are_new_float32_arrays_and_repeat(kind):
    block = _block(kind)
    weights = _weights(kind)
    x = _tokens(2, 4)
    dy = _cotangent(x)
    names = _names(kind)
    got = _grads(block.backward(x, dy), names)
    again = _grads(block.backward(x, dy), names)
    templates = [x] + [weights[n] for n in names[1:]]
    buffers = [x, dy] + list(weights.values())
    for name, value, other, template in zip(names, got, again, templates):
        value = np.asarray(value)
        assert value.dtype == np.float32, name
        assert value.flags["C_CONTIGUOUS"], name
        assert value.size == template.size, name
        for held in buffers:
            assert not np.shares_memory(value, np.asarray(held)), name
        buffers.append(value)
        assert not np.shares_memory(value, np.asarray(other)), name
        if IDENTICAL:
            assert value.tobytes() == np.asarray(other).tobytes(), name


@pytest.mark.parametrize("kind", ["mamba1", "mamba2", "mamba3"])
def test_backward_zero_cotangent_and_strided_inputs(kind):
    block = _block(kind)
    x = _tokens(2, 4)
    names = _names(kind)
    for value in _grads(block.backward(x, np.zeros_like(x)), names):
        assert not np.any(np.asarray(value))
    xr, dyr = x[:, ::-1, :], _cotangent(x)[:, ::-1, :]
    strided = _grads(block.backward(xr, dyr), names)
    packed = _grads(block.backward(np.ascontiguousarray(xr), np.ascontiguousarray(dyr)), names)
    for name, a, b in zip(names, strided, packed):
        assert _bytes(a) == _bytes(b), name


def test_backward_follows_new_weights():
    block = _block("mamba1")
    x = _tokens(2, 4)
    dy = _cotangent(x)
    before = _bytes(_grads(block.backward(x, dy), _names("mamba1"))[0])
    changed = _weights("mamba1")
    changed["out_proj.weight"] = changed["out_proj.weight"] * np.float32(0.75)
    block.load_state_dict(changed)
    after = _bytes(_grads(block.backward(x, dy), _names("mamba1"))[0])
    assert after != before
    assert after == _bytes(_grads(ml.Mamba1Block(changed).backward(x, dy), _names("mamba1"))[0])


@pytest.mark.parametrize("kind", ["mamba1", "mamba2", "mamba3"])
def test_backward_refusals(kind):
    block = _block(kind)
    x = _tokens(2, 4)
    dy = _cotangent(x)
    with pytest.raises(Exception, match="grad_output"):
        block.backward(x, dy[:, :1])
    for bad in (np.nan, np.inf, -np.inf):
        invalid = dy.copy()
        invalid.flat[3] = bad
        with pytest.raises(Exception, match="finite"):
            block.backward(x, invalid)
    with pytest.raises(Exception):
        block.backward(x[:, :0], dy[:, :0])
    with pytest.raises(Exception):
        block.backward(x[:0], dy[:0])
    with pytest.raises(TypeError):
        block.backward(x, dy, state=None)
