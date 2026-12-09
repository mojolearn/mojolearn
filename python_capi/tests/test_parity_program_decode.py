# SPDX-License-Identifier: Apache-2.0
"""Program.decode and carried integer state at the Python boundary (audit parity-tests E, chunk 1, 2026-12-09; from
e8b04101e1^ bindings/mojolearn/tests/test_program_decode.py): a captured next-token graph runs n times as a device
loop, the tokens of every step are recorded and returned together, the result is the same for every `unroll`;
while_loop carries integer state word for word; Session.state makes a state tensor that decode resets; a handle that
is not a state is refused. The float-state while_loop is native (checks/native_tests/core_program_loop.mojo).

The C path's decode takes the state as a list of handles with their arrays after the program's inputs
(core/schema/nn_session.json `decode`: "one array per handle of `state` ... in that order"); the old door took a
dict. Expected tokens are the walk (t + 1) mod vocab written out with integer arithmetic, never a NumPy computation.

PARALLEL PLAN: every test is independent (its own session); pytest -n <cores> spreads them.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _next_token_table(vocab):
    """A (vocab, vocab) table whose row t has its maximum at (t + 1) % vocab: embedding + argmax walks the tokens."""
    table = np.zeros((vocab, vocab), np.float32)
    for t in range(vocab):
        table[t, (t + 1) % vocab] = 1.0
    return table


def _walk(first, n, vocab):
    out, cur = [], [int(v) for v in np.asarray(first).reshape(-1)]
    for _ in range(n):
        cur = [(v + 1) % vocab for v in cur]
        out.append(list(cur))
    return out


def _ints(a):
    a = np.asarray(a)
    return a.view(np.int32) if a.dtype.itemsize == 4 and a.dtype != np.int32 else a


@pytest.mark.parametrize("unroll", [1, 2, 3, 8])
def test_decode_records_every_step(unroll):
    vocab = 7
    first = np.array([[2], [5]])
    with ml.ops.Session() as s:
        table = s.tensor(_next_token_table(vocab))
        ids = s.ids(first)
        logits = s.embedding(table, ids)
        nxt = s.argmax(logits, axis=-1, keepdims=True, int32=True)
        step = s.capture([ids], [nxt])
        out = step.decode(first, n=10, unroll=unroll)
        assert out["iterations"] == 10
        tokens = np.asarray(out["tokens"])
        assert tokens.dtype == np.int32 and tokens.shape == (10, 2)
        assert tokens.tolist() == _walk(first, 10, vocab)
        assert np.asarray(out["outputs"][0]).dtype == np.int32


def test_decode_zero_steps():
    with ml.ops.Session() as s:
        table = s.tensor(_next_token_table(4))
        ids = s.ids(np.array([[1]]))
        step = s.capture([ids], [s.argmax(s.embedding(table, ids), axis=-1, keepdims=True, int32=True)])
        out = step.decode(np.array([[1]]), n=0)
        assert out["iterations"] == 0 and np.asarray(out["tokens"]).shape == (0, 1)


@pytest.mark.parametrize("every", [1, 4])
def test_while_loop_carries_integer_state(every):
    vocab = 5
    with ml.ops.Session() as s:
        table = s.tensor(_next_token_table(vocab))
        ids = s.ids(np.array([[0]]))
        nxt = s.argmax(s.embedding(table, ids), axis=-1, keepdims=True, int32=True)
        body = s.capture([ids], [nxt])
        cond = s.capture([ids], [s.full((1, 1), 1)])
        out = body.while_loop(np.array([[0]]), condition=cond, max_iterations=3, check_every=every)
        assert out["iterations"] == 3
        first = np.asarray(out["outputs"][0])
        assert first.dtype == np.int32 and int(first.reshape(-1)[0]) == 3


def test_state_tensor_is_reset_by_decode():
    with ml.ops.Session() as s:
        pos = s.state(np.array([[4]]), ids=True)
        assert int(_ints(s.numpy(pos)).reshape(-1)[0]) == 4
        table = s.tensor(_next_token_table(3))
        ids = s.ids(np.array([[0]]))
        step = s.capture([ids], [s.argmax(s.embedding(table, ids), axis=-1, keepdims=True, int32=True)])
        step.decode(np.array([[0]]), np.array([[0]]), n=1, state=[pos])
        assert int(_ints(s.numpy(pos)).reshape(-1)[0]) == 0


def test_decode_refuses_a_non_state_handle():
    with ml.ops.Session() as s:
        w = s.tensor(np.zeros((1, 1), np.float32))
        table = s.tensor(_next_token_table(3))
        ids = s.ids(np.array([[0]]))
        step = s.capture([ids], [s.argmax(s.embedding(table, ids), axis=-1, keepdims=True, int32=True)])
        with pytest.raises(ValueError):
            step.decode(np.array([[0]]), np.zeros((1, 1), np.float32), n=1, state=[w])
