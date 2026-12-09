# SPDX-License-Identifier: Apache-2.0
"""Sequential's recurrent options and ops.Session's scan, scatter / segment and per-step operations at the Python
boundary: what the old package's bindings/mojolearn/tests/test_nn_recurrent_boundary.py, test_nn_scan_boundary.py,
test_nn_scatter_boundary.py and test_ops_per_step_boundary.py (last at e8b04101e1^) checked there and no current file
did (audit parity-tests E, chunk 5): the layers a call writes, the parameter names, the exception classes of the
refusals, the returned objects and shapes, save / load round trips and captured Programs saved and loaded again.

The core's own part (the description records, the refusal words, the projected LSTM over padding, the scan's final
state, a negative segment id) is src/checks/native_tests/parity_nn_seq.mojo; the values and gradients are the native
checks nn_recurrent.mojo, nn_scan.mojo, nn_scatter.mojo and ops_per_step.mojo. No expected value is computed with
NumPy: NumPy only lays out inputs; expected values are the literals the old tests asserted or equalities of two calls.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import inspect

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ops = ml.ops


def _tracks(n=24, steps=6):
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, steps + 1, n).astype(np.int64)
    x = rng.standard_normal((n, steps, 2)).astype(np.float32)
    y = (x[:, 0, 0] > 0).astype(np.int64)
    return x, y, lengths


# ---------------------------------------------------------------- Sequential.lstm / gru / rnn


@pytest.mark.parametrize("kind", ["lstm", "gru", "rnn"])
def test_recurrent_defaults_write_the_one_layer_they_always_wrote(kind):
    a = getattr(ml.Sequential(input_shape=(6, 2)), kind)(4)
    b = getattr(ml.Sequential(input_shape=(6, 2)), kind)(4, num_layers=1, bidirectional=False, dropout=0.0,
                                                         output="sequence")
    assert a.layers == b.layers
    assert len(a.layers) == 1


def test_recurrent_stacked_equals_layers_added_one_by_one():
    a = ml.Sequential(input_shape=(6, 2)).lstm(4, num_layers=3)
    b = ml.Sequential(input_shape=(6, 2)).lstm(4).lstm(4).lstm(4)
    assert a.layers == b.layers
    assert len(ml.Sequential(input_shape=(6, 2)).gru(4, num_layers=2, bidirectional=True, dropout=0.25).layers) == 9


@pytest.mark.parametrize("kwargs,message", [
    (dict(num_layers=0), "num_layers"),
    (dict(num_layers=1.5), "num_layers"),
    (dict(bidirectional=1), "bidirectional must be True or False"),
    (dict(dropout=1.0), r"dropout must be in \[0, 1\)"),
    (dict(dropout=-0.1), r"dropout must be in \[0, 1\)"),
    (dict(output="last"), "output must be 'sequence' or 'final'"),
    (dict(output=None), "output must be 'sequence' or 'final'"),
    (dict(proj_size=-1), "proj_size"),
    (dict(proj_size=4), "proj_size"),
    (dict(proj_size=5), "proj_size"),
    (dict(proj_size=1.25), "proj_size"),
])
def test_recurrent_refusals_are_value_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ml.Sequential(input_shape=(6, 2)).lstm(4, **kwargs)


def test_recurrent_unknown_option_is_refused():
    with pytest.raises(TypeError):
        ml.Sequential(input_shape=(6, 2)).gru(4, proj_size=2)


def test_recurrent_final_output_shapes():
    x, y, lengths = _tracks()
    for both in (False, True):
        m = (ml.Sequential(input_shape=(6, 2))
             .lstm(5, num_layers=2, bidirectional=both, output="final").flatten().linear(2)
             .compile(loss="cross_entropy"))
        m.fit(x, y, epochs=1, batch_size=8, lengths=lengths)
        proba = np.asarray(m.predict_proba(x, lengths=lengths))
        assert proba.shape == (24, 2) and np.isfinite(proba).all()
    seq = (ml.Sequential(input_shape=(6, 2)).gru(5, bidirectional=True).flatten().linear(1)
           .compile(loss="mse"))
    seq.fit(x, y.astype(np.float32), epochs=1, batch_size=8, lengths=lengths)
    # (length 6, 2 directions * hidden 5) into the linear layer: 60 weights per output, plus the bias
    weights = sum(np.asarray(v).size for k, v in seq.state_dict().items() if k.startswith("5."))
    assert weights == 61


def _bigru():
    return (ml.Sequential(input_shape=(6, 2))
            .gru(4, num_layers=2, bidirectional=True, dropout=0.1, output="final").flatten().linear(2)
            .compile(loss="cross_entropy"))


def test_recurrent_save_load_round_trip(tmp_path):
    x, y, lengths = _tracks()
    m = _bigru()
    m.fit(x, y, epochs=2, batch_size=8, seed=3, lengths=lengths)
    want = np.asarray(m.predict_proba(x, lengths=lengths))
    for save in ("save_checkpoint", "export"):
        path = str(tmp_path / (save + ".ckpt"))
        getattr(m, save)(path)
        again = ml.Sequential.load(path)
        assert again.layers == m.layers
        assert np.asarray(again.params_).tobytes() == np.asarray(m.params_).tobytes()
        assert np.asarray(again.predict_proba(x, lengths=lengths)).tobytes() == want.tobytes()
    fresh = _bigru()
    fresh.load_state_dict(m.state_dict())
    assert np.asarray(fresh.params_).tobytes() == np.asarray(m.params_).tobytes()


def test_recurrent_projected_stack_widths_and_checkpoint(tmp_path):
    x, y, lengths = _tracks(n=6, steps=3)
    m = (ml.Sequential(input_shape=(3, 2))
         .lstm(4, num_layers=2, bidirectional=True, proj_size=2, output="final")
         .flatten().linear(2).compile(loss="cross_entropy"))
    m.fit(x, y, epochs=1, batch_size=6, seed=5, lengths=lengths)
    state = m.state_dict()

    def shapes(suffix):
        return sorted(tuple(np.shape(v)) for k, v in state.items() if k.endswith(suffix))

    assert shapes(".weight_ih") == [(16, 2), (16, 2), (16, 4), (16, 4)]
    assert shapes(".weight_hh") == [(16, 2)] * 4
    assert shapes(".weight_hr") == [(2, 4)] * 4
    path = str(tmp_path / "projected.ckpt")
    m.save_checkpoint(path)
    restored = ml.Sequential.load(path)
    assert restored.layers == m.layers
    assert np.asarray(restored.params_).tobytes() == np.asarray(m.params_).tobytes()
    assert (np.asarray(restored.predict_proba(x, lengths=lengths)).tobytes()
            == np.asarray(m.predict_proba(x, lengths=lengths)).tobytes())


def _projection_weights(s):
    return [s.tensor(np.full(shape, (i + 1) / 16, np.float32))
            for i, shape in enumerate(((12, 2), (12, 2), (1, 12), (1, 12), (2, 3)))]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1, 0, 1.5, 4])
def test_session_projected_lstm_length_refusal_is_a_value_error(bad):
    with ops.Session() as s:
        x = s.tensor(np.zeros((3, 2, 2), np.float32))
        wi, wh, bi, bh, hr = _projection_weights(s)
        lens = s.tensor(np.array([3, bad], np.float32))
        with pytest.raises(ValueError, match="lengths"):
            s.lstm(x, wi, wh, bi, bh, lengths=lens, weight_hr=hr)


def test_saved_projected_program_resizes_all_three_outputs(tmp_path):
    def inputs(steps, batch):
        return (np.arange(steps * batch * 2, dtype=np.float32).reshape(steps, batch, 2) / 32,
                np.full((batch, 2), 0.25, np.float32), np.full((batch, 3), -0.125, np.float32))

    path = str(tmp_path / "dynamic.mlp")
    with ops.Session() as s:
        wi, wh, bi, bh, hr = _projection_weights(s)
        x, h, c = [s.tensor(a) for a in inputs(3, 2)]
        outputs = s.lstm(x, wi, wh, bi, bh, h_0=h, c_0=c, weight_hr=hr, return_state=True)
        s.capture(inputs=[x, h, c], outputs=list(outputs)).save(path)
    with ops.Session() as s:
        program = s.load_program(path)
        names = [node["op"] for node in program.inspect()["nodes"]]
        assert names.count("projected_lstm") == 1
        assert names.count("projected_lstm_output") == 3
        for dims in ((2, 3), (4, 2)):
            arrays = inputs(*dims)
            actual = program.run(*arrays, dynamic_shapes=True)
            with ops.Session() as eager:
                x, h, c = [eager.tensor(a) for a in arrays]
                wi, wh, bi, bh, hr = _projection_weights(eager)
                outputs = eager.lstm(x, wi, wh, bi, bh, h_0=h, c_0=c, weight_hr=hr, return_state=True)
                assert len(actual) == 3
                for result, handle in zip(actual, outputs):
                    assert np.asarray(result).tobytes() == np.asarray(eager.numpy(handle)).tobytes()


# ---------------------------------------------------------------- Session.scan

B, F, H = 2, 3, 4


def _cell(s):
    h = s.tensor(np.zeros((B, H), np.float32))
    x = s.tensor(np.zeros((B, F), np.float32))
    w = s.tensor(np.full((F, H), 0.1, np.float32))
    h2 = s.tanh(s.add(s.matmul(x, w), h))
    return s.capture(inputs=[h, x], outputs=[h2, h2])


def _xs(steps=5):
    return np.arange(steps * B * F, dtype=np.float32).reshape(steps, B, F) / 50.0


def test_scan_returns_steps_first_and_the_final_state_in_the_init_state_form():
    with ops.Session() as s:
        cell = _cell(s)
        xs = s.tensor(_xs())
        ys, h_n = s.scan(cell, xs, s.tensor(np.zeros((B, H), np.float32)))
        assert isinstance(h_n, int)
        assert np.asarray(s.numpy(ys)).shape == (5, B, H)
        assert np.asarray(s.numpy(ys))[-1].tobytes() == np.asarray(s.numpy(h_n)).tobytes()
        ys2, finals = s.scan(cell, xs, [s.tensor(np.zeros((B, H), np.float32))])
        assert isinstance(finals, tuple) and len(finals) == 1
        assert np.asarray(s.numpy(ys)).tobytes() == np.asarray(s.numpy(ys2)).tobytes()


@pytest.mark.parametrize("bad, words", [
    ("count", "the cell carries 1 state tensors; init_state gives 2"),
    ("shape", "init_state 0 is (2, 5) but the cell's state 0 is (2, 4)"),
    ("params", "the cell reads 1 parameters; params names 0"),
    ("step", "each step of xs is (2, 7) but the cell's step input is (2, 3)"),
])
def test_scan_refusals_are_value_errors(bad, words):
    with ops.Session() as s:
        cell = _cell(s)
        xs = s.tensor(_xs())
        h0 = s.tensor(np.zeros((B, H), np.float32))
        kwargs = {}
        state = h0
        if bad == "count":
            state = [h0, h0]
        elif bad == "shape":
            state = s.tensor(np.zeros((B, 5), np.float32))
        elif bad == "params":
            kwargs["params"] = []
        else:
            xs = s.tensor(np.zeros((5, B, 7), np.float32))
        with pytest.raises(ValueError, match="scan: " + words.replace("(", r"\(").replace(")", r"\)")):
            s.scan(cell, xs, state, **kwargs)


def test_scan_cell_of_another_session_needs_params():
    with ops.Session() as c:
        cell = _cell(c)
        with ops.Session(record=True) as s:
            with pytest.raises(ValueError, match="pass params= with this Session's tensors"):
                s.scan(cell, s.tensor(_xs()), s.tensor(np.zeros((B, H), np.float32)))
            w = s.tensor(np.full((F, H), 0.1, np.float32), requires_grad=True)
            h0 = s.tensor(np.zeros((B, H), np.float32), requires_grad=True)
            ys, h_n = s.scan(cell, s.tensor(_xs()), h0, params=[w])
            s.backward(s.mean(s.mul(ys, ys)))
            gw = np.asarray(s.grad(w))
            assert np.all(np.isfinite(gw)) and np.any(gw != 0)
            assert np.asarray(s.grad(h0)).shape == (B, H)


# ---------------------------------------------------------------- scatter_add and the segment reductions


@pytest.mark.parametrize("name, expected", [
    ("scatter_add", ["self", "x", "dim", "index", "src"]),
    ("segment_sum", ["self", "data", "segment_ids", "num_segments"]),
    ("segment_mean", ["self", "data", "segment_ids", "num_segments"]),
    ("segment_max", ["self", "data", "segment_ids", "num_segments"]),
])
def test_scatter_parameter_names(name, expected):
    assert list(inspect.signature(getattr(ops.Session, name)).parameters) == expected


def test_scatter_shapes_and_admission():
    with ops.Session() as s:
        data = s.tensor(np.ones((5, 3), dtype=np.float32))
        ids = s.ids(np.array([0, 3, 3, 1, 0]))
        for name in ("segment_sum", "segment_mean", "segment_max"):
            assert np.asarray(s.numpy(getattr(s, name)(data, ids, 4))).shape == (4, 3)
        x = s.tensor(np.zeros((2, 4, 3), dtype=np.float32))
        src = s.tensor(np.ones((2, 6, 3), dtype=np.float32))
        index = s.ids(np.zeros((2, 6, 3), dtype=np.int64))
        assert np.asarray(s.numpy(s.scatter_add(x, 1, index, src))).shape == (2, 4, 3)
        # the ids may be any integer dtype; a float array or a float tensor is refused
        with pytest.raises(TypeError, match="segment_ids must be an integer tensor made with Session.ids"):
            s.segment_sum(data, np.array([0, 3, 3, 1, 0]), 4)
        with pytest.raises(ValueError, match="segment_ids must be an integer tensor made with Session.ids"):
            s.segment_sum(data, s.tensor(np.zeros((5, 1), dtype=np.float32)), 4)
        with pytest.raises(TypeError, match="index must be an integer tensor made with Session.ids"):
            s.scatter_add(x, 1, np.zeros((2, 6, 3), dtype=np.int64), src)
        with pytest.raises(ValueError, match="data must be a floating-point tensor"):
            s.segment_mean(ids, ids, 4)


def test_scatter_refusal_classes():
    with ops.Session() as s:
        data = s.tensor(np.ones((4, 2), dtype=np.float32))
        with pytest.raises(ValueError, match=r"segment_max: segment id -1 at position 0 is outside \[0, 3\)"):
            s.segment_max(data, s.ids(np.array([-1, 1, 0, 2])), 3)
        with pytest.raises(ValueError, match="num_segments must be a positive integer, got -2"):
            s.segment_mean(data, s.ids(np.array([0, 1, 0, 1])), -2)
        # the old words were "num_segments must be an integer"; the schema's generic int refusal names the parameter
        with pytest.raises(TypeError, match="num_segments"):
            s.segment_mean(data, s.ids(np.array([0, 1, 0, 1])), 2.5)
        x = s.tensor(np.zeros((3, 2), dtype=np.float32))
        src = s.tensor(np.ones((4, 2), dtype=np.float32))
        with pytest.raises(ValueError, match=r"scatter_add: index 3 at position 3 is outside \[0, 3\)"):
            s.scatter_add(x, 0, s.ids(np.array([[0, 1], [2, 3], [0, 0], [1, 1]])), src)


def test_scatter_program_save_load_round_trip(tmp_path):
    data = np.arange(15, dtype=np.float32).reshape(5, 3)
    seg = np.array([2, 0, 2, 2, 0])
    with ops.Session() as s:
        d = s.tensor(data)
        ids = s.ids(seg)
        base = s.tensor(np.zeros((3, 3), dtype=np.float32))
        index = s.ids(np.repeat(seg[:, None], 3, axis=1))
        out = s.add(s.segment_mean(d, ids, 3), s.scatter_add(base, 0, index, d))
        expected = s.numpy(out)
        program = s.capture(inputs=[d, ids, index], outputs=[out])
        path = str(tmp_path / "segments.program")
        program.save(path, verify=False)
        loaded = s.load_program(path)
        again = loaded.run(data, seg, np.repeat(seg[:, None], 3, axis=1))
        again = again[0] if isinstance(again, (list, tuple)) else again
        assert np.asarray(again).tobytes() == np.asarray(expected).tobytes()


# ---------------------------------------------------------------- the per-step blocks


@pytest.mark.parametrize("name, expected", [
    ("mse", ["self", "prediction", "target", "reduction", "weight"]),
    ("mae", ["self", "prediction", "target", "reduction", "weight"]),
    ("huber", ["self", "prediction", "target", "delta", "reduction", "weight"]),
    ("bce_with_logits", ["self", "logits", "target", "reduction", "weight"]),
    ("cross_entropy", ["self", "logits", "codes", "reduction", "weight", "probabilities"]),
    ("lstm", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "c_0", "lengths", "reverse",
              "return_state", "weight_hr"]),
    ("gru", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "lengths", "reverse",
             "return_state"]),
    ("rnn", ["self", "x", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "h_0", "lengths", "reverse",
             "return_state"]),
])
def test_per_step_parameter_names(name, expected):
    assert list(inspect.signature(getattr(ops.Session, name)).parameters) == expected


def _gru_weights(s, inputs, hidden, gates=3):
    rng = np.random.default_rng(0)
    shapes = ((gates * hidden, inputs), (gates * hidden, hidden), (1, gates * hidden), (1, gates * hidden))
    return [s.tensor(rng.uniform(-0.3, 0.3, sh).astype(np.float32)) for sh in shapes]


def test_per_step_weight_refusals_and_shapes():
    with ops.Session() as s:
        p = s.tensor(np.zeros((6, 3), dtype=np.float32))
        y = s.tensor(np.ones((6, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="weight must hold"):
            s.mse(p, y, weight=s.tensor(np.ones((7, 1), dtype=np.float32)))
        with pytest.raises(ValueError, match="reduction must be"):
            s.bce_with_logits(p, y, reduction="none", weight=s.tensor(np.ones((6, 1), dtype=np.float32)))
        with pytest.raises(ValueError, match="floating-point"):
            s.mae(p, y, weight=s.ids(np.ones((6, 1), dtype=np.int32)))
        # accepted shapes: one per element, one per row
        assert tuple(s.shape(s.mse(p, y, weight=s.tensor(np.ones((6, 3), dtype=np.float32))))) == (1, 1)
        assert tuple(s.shape(s.huber(p, y, weight=s.tensor(np.ones((6,), dtype=np.float32))))) == (1, 1)


def test_per_step_recurrent_option_refusals_and_shapes():
    T, Bn, Fn, Hn = 4, 3, 2, 5
    with ops.Session() as s:
        x = s.tensor(np.zeros((T, Bn, Fn), dtype=np.float32))
        w = _gru_weights(s, Fn, Hn)
        with pytest.raises(ValueError, match="h_0 must be"):
            s.gru(x, *w, h_0=s.tensor(np.zeros((Bn, Hn + 1), dtype=np.float32)))
        with pytest.raises(ValueError, match="lengths must hold"):
            s.gru(x, *w, lengths=s.tensor(np.ones((Bn + 1,), dtype=np.float32)))
        lw = _gru_weights(s, Fn, Hn, gates=4)
        with pytest.raises(ValueError, match="c_0 must be"):
            s.lstm(x, *lw, c_0=s.tensor(np.zeros((Bn, 2), dtype=np.float32)))
        out, h_n = s.gru(x, *w, return_state=True)
        assert tuple(s.shape(out)) == (T, Bn, Hn) and tuple(s.shape(h_n)) == (Bn, Hn)
        out, h_n, c_n = s.lstm(x, *lw, h_0=s.tensor(np.zeros((1, Bn, Hn), dtype=np.float32)), return_state=True)
        assert tuple(s.shape(h_n)) == (Bn, Hn) and tuple(s.shape(c_n)) == (Bn, Hn)
