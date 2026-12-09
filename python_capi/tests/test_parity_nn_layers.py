# SPDX-License-Identifier: Apache-2.0
"""The nn layer families at the Python boundary: what the old package's bindings/mojolearn/tests/
test_nn_cbw_boundary.py, test_nn_ckpt_boundary.py, test_nn_conv3d_boundary.py, test_gradcheck_boundary.py,
test_nn_pg_boundary.py and test_nn_pgseq_boundary.py (last at e8b04101e1^) checked there and no current file did
(audit parity-tests E, chunk 5): the returned objects (a handle, a tuple of handles), the exception classes and their
attributes, the parameter-group dicts' admission and refusals, the state dicts' form, checkpoints saved and resumed,
and the Sequential 3-D layers' fit-time refusals, fit / predict / state_dict / checkpoint round trips and initial
weight bounds.

The values, gradients and the core's own refusal texts are the native checks src/checks/native_tests/nn_cbw.mojo,
nn_ckpt.mojo, nn_conv3d.mojo, nn_gradcheck.mojo, nn_pg.mojo, nn_pgseq.mojo, parity_nn_layers.mojo and
parity_gradcheck.mojo. No expected value is computed with NumPy math: NumPy only lays out inputs (and draws fixed
seeded inputs); expected values are the old tests' literals or equalities of two calls.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import inspect
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ops = ml.ops


def _x(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _my_tanh(cap, shape):
    zeros = np.zeros(shape, np.float32)
    x = cap.tensor(zeros)
    forward = cap.capture(inputs=[x], outputs=[cap.tanh(x)])
    y, g = cap.tensor(zeros), cap.tensor(zeros)
    backward = cap.capture(inputs=[y, g], outputs=[cap.mul(g, cap.sub(cap.full((1, 1), 1.0), cap.mul(y, y)))])
    return forward, backward


# ---------------------------------------------------------------- custom operations (test_nn_cbw_boundary.py)

def test_custom_op_returns_a_handle_and_several_outputs_a_pair():
    # old: test_my_tanh_equals_builtin_tanh_bit_for_bit (`isinstance(op, int)`) and
    # test_several_outputs_and_saved_extras (`a, b = s.custom(op, w)`, both of x's shape)
    x0 = _x((5, 3), 2)
    zeros = np.zeros(x0.shape, np.float32)
    with ops.Session() as cap:
        forward, backward = _my_tanh(cap, x0.shape)
        x = cap.tensor(zeros)
        two = cap.capture(inputs=[x], outputs=[cap.tanh(x), cap.mul(x, x), x])
        y, xs, g0, g1 = (cap.tensor(zeros) for _ in range(4))
        one, k2 = cap.full((1, 1), 1.0), cap.full((1, 1), 2.0)
        dx = cap.add(cap.mul(g0, cap.sub(one, cap.mul(y, y))), cap.mul(g1, cap.mul(k2, xs)))
        two_backward = cap.capture(inputs=[y, xs, g0, g1], outputs=[dx])
        with ops.Session(record=True) as s:
            op = s.custom_op(forward, backward, saved=[0])
            assert isinstance(op, int)
            pair = s.custom_op(two, two_backward, saved=[0, 2], outputs=2)
            w = s.tensor(x0, requires_grad=True)
            a, b = s.custom(pair, w)
            assert tuple(s.shape(a)) == x0.shape and tuple(s.shape(b)) == x0.shape


def test_custom_op_refusals_are_value_errors():
    # old: test_signature_mismatches_are_refused_by_name, test_call_refusals_and_first_order_only (the class)
    zeros = np.zeros((4, 3), np.float32)
    with ops.Session() as cap:
        forward, backward = _my_tanh(cap, (4, 3))
        with ops.Session(record=True) as s:
            with pytest.raises(ValueError, match="saved entry 0 names forward output 3, which does not exist"):
                s.custom_op(forward, backward, saved=[3])
            with pytest.raises(ValueError, match="is not a custom operation of this session"):
                s.custom(99, s.tensor(zeros))
            op = s.custom_op(forward, backward, saved=[0])
            w = s.tensor(zeros, requires_grad=True)
            loss = s.sum(s.custom(op, w))
            with pytest.raises(ValueError, match="first order only"):
                s.backward(loss, create_graph=True)


# ---------------------------------------------------------------- checkpoints (test_nn_ckpt_boundary.py)

B, F, H, T = 2, 3, 4, 5


def _segment(c, two=False):
    x = c.tensor(np.zeros((B, F), np.float32))
    w1 = c.tensor(np.full((F, H), 0.2, np.float32))
    w2 = c.tensor(np.full((H, F), -0.1, np.float32))
    h = c.tanh(c.matmul(x, w1))
    y = c.tanh(c.matmul(h, w2))
    return c.capture(inputs=[x], outputs=[y, h] if two else [y])


def _cx():
    return np.arange(B * F, dtype=np.float32).reshape(B, F) / np.float32(10.0)


def test_checkpoint_one_output_is_a_handle_and_several_a_tuple():
    # old: test_one_output_is_a_handle_and_several_a_tuple
    with ops.Session() as c:
        one, two = _segment(c), _segment(c, two=True)
        x = c.tensor(_cx())
        y = c.checkpoint(one, x)
        assert isinstance(y, int)
        assert np.asarray(c.numpy(y)).shape == (B, F)
        got = c.checkpoint(two, x)
        assert isinstance(got, tuple) and len(got) == 2
        assert np.asarray(c.numpy(got[1])).shape == (B, H)
        assert np.asarray(c.numpy(got[0])).tobytes() == np.asarray(c.numpy(y)).tobytes()


def test_checkpointed_scan_returns_a_state_handle_and_gradients_of_their_shapes():
    # old: test_a_checkpoint_returns_the_plain_forms_words, test_a_checkpointed_scan_returns_the_plain_scans_words
    # (the returned objects; the words are nn_ckpt.mojo's)
    with ops.Session() as c:
        h = c.tensor(np.zeros((B, H), np.float32))
        x = c.tensor(np.zeros((B, F), np.float32))
        w = c.tensor(np.full((F, H), 0.1, np.float32))
        h2 = c.tanh(c.add(c.matmul(x, w), h))
        cell = c.capture(inputs=[h, x], outputs=[h2, h2])
        seg = _segment(c)
        with ops.Session(record=True) as s:
            xs = s.tensor(np.arange(T * B * F, dtype=np.float32).reshape(T, B, F) / np.float32(50.0),
                          requires_grad=True)
            h0 = s.tensor(np.zeros((B, H), np.float32), requires_grad=True)
            ws = s.tensor(np.full((F, H), 0.1, np.float32), requires_grad=True)
            ys, h_n = s.scan(cell, xs, h0, params=[ws], checkpoint_every=2)
            assert isinstance(h_n, int)
            s.backward(s.sum(s.mul(ys, ys)))
            assert tuple(np.asarray(s.grad(h0)).shape) == (B, H)
            s.reset()
            w1 = s.tensor(np.full((F, H), 0.2, np.float32), requires_grad=True)
            w2 = s.tensor(np.full((H, F), -0.1, np.float32), requires_grad=True)
            xx = s.tensor(_cx(), requires_grad=True)
            y = s.checkpoint(seg, xx, params=[w1, w2])
            s.backward(s.sum(s.mul(y, y)))
            assert np.asarray(s.grad(w1)).shape == (F, H)
            assert np.asarray(s.grad(xx)).shape == (B, F)


@pytest.mark.parametrize("bad, words", [
    ("count", "the segment takes 1 inputs"),
    ("shape", r"input 0 is \(2, 5\) but the segment's input 0 is \(2, 3\)"),
    ("params", "the segment reads 2 parameters; params names 1"),
    ("counter", "counter must be >= 0"),
])
def test_checkpoint_refusals_are_value_errors(bad, words):
    # old: test_refusals_name_the_mismatch (the class; the words are parity_nn_layers.mojo case 3)
    with ops.Session() as c:
        seg = _segment(c)
        x = c.tensor(_cx())
        kwargs = {}
        args = [x]
        if bad == "count":
            args = [[x, x]]
        elif bad == "shape":
            args = [c.tensor(np.zeros((B, 5), np.float32))]
        elif bad == "params":
            kwargs["params"] = [seg.params[0]]
        elif bad == "counter":
            kwargs["counter"] = -1
        with pytest.raises(ValueError, match=words):
            c.checkpoint(seg, *args, **kwargs)


# ---------------------------------------------------------------- gradcheck (test_gradcheck_boundary.py)

def _two_inputs(cap, shape, rule):
    zeros = np.zeros(shape, np.float32)
    a, b = cap.tensor(zeros), cap.tensor(zeros)
    t = cap.tanh(a)
    forward = cap.capture(inputs=[a, b], outputs=[cap.add(t, cap.mul(a, b)), t, a, b])
    st, sa, sb, g = (cap.tensor(zeros) for _ in range(4))
    tanh_path = cap.mul(g, cap.sub(cap.full((1, 1), 1.0), cap.mul(st, st)))
    da = cap.add(tanh_path, cap.scale(cap.mul(g, sb), 0.0 if rule == "drop_path" else 1.0))
    db = cap.mul(cap.full((1, 1), 1.0), sa) if rule == "upstream_one" else cap.mul(g, sa)
    backward = cap.capture(inputs=[st, sa, sb, g], outputs=[da, db])
    return forward, backward


@pytest.mark.parametrize("rule, bad", [("drop_path", 0), ("upstream_one", 1)])
def test_gradcheck_error_names_the_input_and_raise_exception_false(rule, bad):
    # old: test_wrong_rule_fails_and_names_the_input
    inputs = [_x((5, 4), 1), _x((5, 4), 2)]
    with ops.Session() as cap:
        forward, backward = _two_inputs(cap, (5, 4), rule)
        with pytest.raises(ops.GradcheckError, match=f"for input {bad}\\n") as caught:
            ops.gradcheck(forward, backward, *inputs, saved=[1, 2, 3], outputs=1)
        assert [m["input"] for m in caught.value.mismatches] == [bad]
        m = caught.value.mismatches[0]
        assert m["difference"] > m["tolerance"]
        assert ops.gradcheck(forward, backward, *inputs, saved=[1, 2, 3], outputs=1, raise_exception=False) is False


def test_gradcheck_my_tanh_returns_true():
    # old: test_my_tanh_passes (the returned value)
    with ops.Session() as cap:
        forward, backward = _my_tanh(cap, (6, 4))
        assert ops.gradcheck(forward, backward, _x((6, 4), 0), saved=[0]) is True


def test_gradcheck_eps_of_another_type_is_a_type_error():
    # old: test_refusals (the TypeError row; the value refusals are nn_gradcheck.mojo / parity_gradcheck.mojo)
    with ops.Session() as cap:
        forward, backward = _my_tanh(cap, (4, 3))
        with pytest.raises(TypeError, match="eps"):
            ops.gradcheck(forward, backward, _x((4, 3), 0), saved=[0], eps="small")
        with pytest.raises(ValueError, match="eps must be a positive finite number"):
            ops.gradcheck(forward, backward, _x((4, 3), 0), saved=[0], eps=0.0)


# ---------------------------------------------------------------- Sequential's 3-D layers (test_nn_conv3d_boundary.py)

def _volumes(n=12, shape=(1, 4, 4, 4), seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n,) + shape).astype(np.float32), rng.standard_normal((n, 1)).astype(np.float32)


def _conv3d_model():
    return (ml.Sequential(input_shape=(1, 4, 4, 4)).conv3d(3, 3, padding=1).relu().max_pool3d(2)
            .conv3d(4, (1, 2, 2), groups=1, bias=False).avg_pool3d((2, 1, 1)).adaptive_avg_pool3d(1)
            .flatten().linear(1).compile(loss="mse", optimizer="sgd", lr=0.01))


@pytest.mark.parametrize("shape, build, message", [
    ((2, 4, 4), lambda m: m.conv3d(2, 3), "depth"),
    ((2, 4, 4, 4), lambda m: m.conv3d(3, 1, groups=2), "groups"),
    ((2, 4, 4, 4), lambda m: m.conv3d(3, 5), "larger"),
])
def test_conv3d_refusals_at_fit(shape, build, message):
    # old: test_refusals_at_fit
    x = np.zeros((4,) + shape, np.float32)
    m = build(ml.Sequential(input_shape=shape)).flatten().linear(1).compile()
    with pytest.raises(Exception, match=message):
        m.fit(x, np.zeros((4, 1), np.float32), epochs=1)


def test_adaptive_pool3d_takes_uneven_windows():
    # old: test_adaptive_pool_takes_uneven_windows (5 -> 2 on the depth axis)
    x = np.zeros((4, 1, 5, 4, 4), np.float32)
    m = ml.Sequential(input_shape=(1, 5, 4, 4)).adaptive_avg_pool3d((2, 2, 2)).flatten().linear(1).compile()
    m.fit(x, np.zeros((4, 1), np.float32), epochs=1)
    assert np.isfinite(np.asarray(m.predict(x))).all()


def test_conv3d_fit_predict_state_dict_and_checkpoint_round_trip(tmp_path):
    # old: test_fit_predict_state_dict_and_checkpoint_round_trip
    x, y = _volumes()
    m = _conv3d_model().fit(x, y, epochs=2, batch_size=4, shuffle=False, seed=0)
    pred = np.asarray(m.predict(x))
    assert pred.shape == (12, 1) and np.isfinite(pred).all()
    assert np.isfinite(np.asarray(m.params_)).all()
    state = m.state_dict()
    assert np.asarray(state["0.weight"]).shape == (3, 1, 3, 3, 3)
    assert np.asarray(state["0.bias"]).shape == (3,)
    assert np.asarray(state["3.weight"]).shape == (4, 3, 1, 2, 2)
    assert "3.bias" not in state
    fresh = _conv3d_model().fit(x, y, epochs=1, batch_size=12, shuffle=False, seed=1)
    fresh.load_state_dict(state)
    assert np.asarray(fresh.predict(x)).tobytes() == pred.tobytes()
    path = str(tmp_path / "conv3d.ckpt")
    m.save_checkpoint(path)
    loaded = ml.Sequential.from_checkpoint(path)
    assert np.asarray(loaded.predict(x)).tobytes() == pred.tobytes()
    assert np.asarray(loaded.params_).tobytes() == np.asarray(m.params_).tobytes()


def test_conv3d_initial_weights_follow_pytorch_bounds():
    # old: test_initial_weights_follow_pytorch_bounds: |w|, |b| <= 1 / sqrt(fan_in = 27), and the largest above half
    x, y = _volumes()
    m = (ml.Sequential(input_shape=(1, 4, 4, 4)).conv3d(8, 3, padding=1).flatten().linear(1)
         .compile(loss="mse", optimizer="sgd", lr=1e-9))
    m.fit(x, y, epochs=1, batch_size=12, shuffle=False, seed=3)
    w = np.asarray(m.state_dict()["0.weight"])
    b = np.asarray(m.state_dict()["0.bias"])
    bound = 1.0 / math.sqrt(27.0)
    assert float(np.abs(w).max()) <= bound * (1 + 1e-6) and float(np.abs(b).max()) <= bound * (1 + 1e-6)
    assert float(np.abs(w).max()) > 0.5 * bound


# ---------------------------------------------------------------- Session parameter groups (test_nn_pg_boundary.py)

_P = np.array([[1, -2], [0.5, -0.25]], np.float32)
_Q = np.array([[0.75, 0.125], [-1.5, 2]], np.float32)
_A = np.array([[0.5, -1], [2, 0.25]], np.float32)
_B = np.array([[-0.75, 1.5], [0.5, 1]], np.float32)


def _groups(p, q):
    return [{"params": [p], "lr": 0.01, "weight_decay": 0.1},
            {"params": [q], "lr": 0.05, "weight_decay": 0.0, "betas": (0.8, 0.999)}]


def test_param_group_optimizer_signature():
    # old: test_signature
    params = list(inspect.signature(ops.Session.param_group_optimizer).parameters)
    assert params[:4] == ["self", "param_groups", "kind", "lr"]
    assert params[-2:] == ["clip_grad_norm", "clip_grad_value"]
    for name in ("learning_rates", "optimizer_state_dict", "load_optimizer_state_dict"):
        assert callable(getattr(ops.Session, name))


@pytest.mark.parametrize("groups, words", [
    (lambda p, q: [{"params": [p]}, {"lr": 0.1}], "param_groups[1] has no 'params'"),
    (lambda p, q: [{"params": [p], "lrr": 0.1}], "unknown parameter group key 'lrr'"),
    (lambda p, q: [{"params": [p], "momentum": 0.9}], "the adam optimizer does not take 'momentum'"),
    (lambda p, q: [{"params": [p], "clip_grad_norm": 1.0}], "'clip_grad_norm' is optimizer-wide"),
    (lambda p, q: [{"params": [p], "schedule": "step"}], "'schedule' is optimizer-wide"),
    (lambda p, q: [{"params": [p], "betas": (0.9,)}], "must be a pair (beta1, beta2)"),
    (lambda p, q: [[p]], "param_groups[0] must be a dict"),
])
def test_param_group_refusals(groups, words):
    # old: test_refusals (the rows nn_pg.mojo does not have)
    with ops.Session(record=True) as s:
        p = s.tensor(_P, requires_grad=True)
        q = s.tensor(_Q, requires_grad=True)
        with pytest.raises((ValueError, TypeError)) as info:
            s.param_group_optimizer(groups(p, q), "adam")
        assert words in str(info.value)


def test_optimizer_state_dict_form():
    # old: test_state_dict_round_trip_same_bits (the dict's form; the resumed words are nn_pg.mojo unit 10)
    with ops.Session(record=True) as s:
        p = s.tensor(_P, requires_grad=True)
        q = s.tensor(_Q, requires_grad=True)
        a, b = s.tensor(_A), s.tensor(_B)
        opt = s.param_group_optimizer(_groups(p, q), "adamw", clip_grad_norm=1.0)
        s.backward(s.sum(s.add(s.matmul(a, p), s.matmul(b, q))))
        s.step(opt, [p, q])
        sd = s.optimizer_state_dict(opt)
        assert sorted(sd) == ["epoch", "param_groups", "state"]
        assert [g["params"] for g in sd["param_groups"]] == [[0], [1]]
        assert tuple(sd["param_groups"][1]["betas"]) == (np.float32(0.8).item(), np.float32(0.999).item())


def test_load_optimizer_state_dict_refuses_other_groups():
    # old: test_load_refuses_other_groups
    with ops.Session(record=True) as s:
        p = s.tensor(_P, requires_grad=True)
        q = s.tensor(_Q, requires_grad=True)
        opt = s.param_group_optimizer(_groups(p, q), "adam")
        sd = s.optimizer_state_dict(opt)
        sd["param_groups"] = sd["param_groups"][:1]
        with pytest.raises(ValueError) as info:
            s.load_optimizer_state_dict(opt, sd)
        assert "the state has 1 parameter groups and this optimizer has 2" in str(info.value)


def test_program_fit_parameter_outside_groups_refused():
    # old: test_program_fit_parameter_outside_groups_refused
    with ops.Session() as s:
        w = s.tensor(_P)
        v = s.tensor(_Q)
        xin = s.tensor(np.zeros((4, 2), np.float32))
        program = s.capture([xin], [s.matmul(s.matmul(xin, w), v)])
        opt = s.param_group_optimizer([{"params": [w]}], "sgd", lr=0.1)
        with pytest.raises(ValueError) as info:
            program.fit(np.ones((4, 2), np.float32), np.ones((4, 2), np.float32), optimizer=opt, epochs=1)
        assert "in no parameter group" in str(info.value)


# ---------------------------------------------------------------- SGD / Adam / AdamW groups (test_nn_pg_boundary.py)

@pytest.mark.parametrize("cls, groups, words", [
    ("SGD", lambda a, b: [{"params": [a]}, {"params": [a, b]}], "is also in param_groups[0]"),
    ("SGD", lambda a, b: [{"params": [a]}, {"params": []}], "param_groups[1] has no parameters"),
    ("SGD", lambda a, b: [{"params": [a]}, {"lr": 0.1}], "param_groups[1] has no 'params'"),
    ("SGD", lambda a, b: [{"params": [a]}, [b]], "param_groups[1] must be a dict"),
    ("Adam", lambda a, b: [{"params": [a], "momentum": 0.9}], "the adam optimizer does not take 'momentum'"),
    ("AdamW", lambda a, b: [{"params": [a], "lrr": 0.1}], "unknown parameter group key 'lrr'"),
    ("AdamW", lambda a, b: [{"params": [a], "beta1": 0.8}], "give 'betas' as a pair"),
])
def test_training_optimizer_group_refusals(cls, groups, words):
    # old: test_training_refusals
    a, b = np.zeros(4, np.float32), np.zeros(3, np.float32)
    with pytest.raises((ValueError, TypeError)) as info:
        getattr(ml, cls)(groups(a, b))
    assert words in str(info.value)


def test_training_param_groups_keyword_names_the_form():
    # old: test_training_param_groups_keyword_names_the_form
    with pytest.raises(TypeError) as info:
        ml.SGD([np.zeros(2, np.float32)], param_groups=[])
    assert "pass the parameter groups as `params`" in str(info.value)


def test_training_groups_round_trip_same_bits():
    # old: test_training_groups_round_trip_same_bits
    w = [np.full(4, 0.5, np.float32), np.full(3, -0.25, np.float32)]
    opt = ml.AdamW([{"params": [w[0]], "lr": 1e-3}, {"params": [w[1]], "lr": 1e-2, "weight_decay": 0.0}],
                   weight_decay=0.01)
    g = [np.linspace(-1, 1, 4, dtype=np.float32), np.linspace(2, 3, 3, dtype=np.float32)]
    for _ in range(2):
        opt.step([x.copy() for x in g], max_norm=0.5)
    sd = opt.state_dict()
    assert sorted(sd) == ["param_groups", "state"]
    assert [p["params"] for p in sd["param_groups"]] == [[0], [1]]
    again = [x.copy() for x in w]
    loaded = ml.AdamW([{"params": [again[0]]}, {"params": [again[1]]}])
    loaded.load_state_dict(sd)
    opt.step([x.copy() for x in g], max_norm=0.5)
    loaded.step([x.copy() for x in g], max_norm=0.5)
    for x, y in zip(w, again):
        assert x.tobytes() == y.tobytes()
    with pytest.raises(ValueError) as info:
        opt.step([g[0].copy()])
    assert "1 gradients for 2 parameters across the groups" in str(info.value)


# ---------------------------------------------------------------- Sequential.compile groups (test_nn_pgseq_boundary.py)

def _pg_data():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((32, 5)).astype(np.float32)
    y = (X @ np.arange(1, 6, dtype=np.float32) * np.float32(0.1)).astype(np.float32)  # a fixed target layout
    return X, y


def _pg_model():
    return ml.Sequential().linear(8).tanh().linear(1)


def test_compile_param_groups_signature():
    # old: test_signature
    params = inspect.signature(ml.Sequential.compile).parameters
    assert params["param_groups"].default is None
    assert params["no_decay"].default is None


@pytest.mark.parametrize("groups, words", [
    ([{"lr": 0.1}], "takes 'layers'"),
    ([{"layers": [0], "params": ["0.weight"]}], "takes 'layers'"),
    ([{"layers": []}], "has no parameters"),
    (["0.weight"], "list of dicts"),
    ([{"layers": [0], "schedule": "step"}], "optimizer-wide"),
    ([{"layers": [0], "max_grad_norm": 1.0}], "optimizer-wide"),
    ([{"layers": [0], "momentum": 0.5}], "the adamw optimizer does not take 'momentum'"),
    ([{"layers": [0], "colour": 1}], "unknown parameter group key 'colour'"),
    ([{"layers": [0], "lr": -1.0}], "lr must be positive"),
    ([{"layers": [0], "lr": 1e-100}], "lr must be positive"),
    ([{"layers": [0], "lr": 1e100}], "lr must be positive"),
])
def test_compile_param_group_refusals(groups, words):
    # old: test_compile_refusals
    with pytest.raises(Exception, match=words):
        _pg_model().compile(optimizer="adamw", param_groups=groups)


def test_compile_sgd_group_momentum_refused():
    # old: test_sgd_group_momentum_refused
    with pytest.raises(Exception, match="compile with optimizer='momentum'"):
        _pg_model().compile(optimizer="sgd", param_groups=[{"layers": [0], "momentum": 0.9}])


@pytest.mark.parametrize("optimizer", ["adamw", "lamb", "momentum"])
def test_grouped_checkpoint_round_trip(tmp_path, optimizer):
    # old: test_checkpoint_round_trip (nn_pgseq.mojo unit 7 resumes AdamW natively; lamb and momentum only here)
    X, y = _pg_data()
    groups = [{"layers": [2], "lr": 0.05}]
    straight = _pg_model().compile(optimizer=optimizer, lr=0.005, no_decay="bias", param_groups=groups)
    straight.fit(X, y, epochs=4, batch_size=8, seed=1)
    first = _pg_model().compile(optimizer=optimizer, lr=0.005, no_decay="bias", param_groups=groups)
    first.fit(X, y, epochs=2, batch_size=8, seed=1)
    path = tmp_path / "grouped.ckpt"
    first.save_checkpoint(str(path))
    loaded = ml.Sequential.from_checkpoint(str(path))
    loaded.fit(X, y, epochs=2, resume=True)
    assert np.asarray(loaded.params_).tobytes() == np.asarray(straight.params_).tobytes()
    assert np.asarray(loaded.optimizer_m_).tobytes() == np.asarray(straight.optimizer_m_).tobytes()
