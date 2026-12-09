# SPDX-License-Identifier: Apache-2.0
"""The training surface at the Python boundary (audit parity-tests E, chunk 5, 2026-12-09): what the old package's
bindings/mojolearn/tests/test_training_surface.py and test_training_boundary.py (at e8b04101e1^) held that no current
file does.

The arithmetic is the pinned torch fixtures (src/checks/native_tests/oracle_training.mojo over
src/checks/oracle_fixtures/training/, written by tools/oracle/gen_training.py: SGD, Adam, AdamW, clip_grad_norm_,
cross_entropy, chunked_lm_head_loss and their numeric refusals); one refusal per function is the conformance replay
(python_capi/tests/conformance_generated.py). Here is the WIRING the old gate held: every refusal of the public
surface by class and words, the in-place writes into the caller's arrays, the carried optimizer state (exp_avg,
exp_avg_sq, buf_initialized, t) and its state_dict round trip, the regrouping of one flat model into other tensors,
the pre-clip norm and the clip coefficient, and the loss gradient's layout with its ignored row stored as +0.0.

The fixtures are EXACT on purpose (the old gate's design): every value is a dyadic rational whose whole chain is
exact in float32, so the hand-written literals below are the answer on every column whatever the spelling of the
arithmetic (fused or not). They are asserted bit for bit in `identical`; in `fast` the bitwise checks are skipped
(the fast build makes no claim about bits) and the refusals and shapes still run. No expected value is computed
with NumPy: every expectation is a literal written below, a class, a refusal text, or the equality of two routes.

Every name called exists in python_capi/mojolearn_capi/_generated_estimators.py (SGD, Adam, AdamW; attributes t,
exp_avg, exp_avg_sq, buf_initialized, clip_coef_; methods step, state_dict, load_state_dict) and
_generated_functions.py (top-level clip_grad_norm_, cross_entropy; 'training': chunked_lm_head_loss).

PARALLEL PLAN: every test is independent (no shared state, no file written): `pytest -n <cores>` splits them.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml

IDENTICAL = ml.column()["numeric_mode"] == "identical"

f32 = np.float32


def _bits(got, want, what):
    g = np.ascontiguousarray(np.asarray(got), dtype=np.float32)
    w = np.ascontiguousarray(np.asarray(want), dtype=np.float32)
    assert g.shape == w.shape, "%s: shapes %s vs %s" % (what, g.shape, w.shape)
    if IDENTICAL:
        assert g.tobytes() == w.tobytes(), "%s: %r vs %r" % (what, g.tolist(), w.tolist())


def _hex(*words):
    return np.array(words, dtype=np.uint32).view(np.float32)


# The exact Adam fixture: beta1 0.5, beta2 0.75, lr 0.5, eps 2.0 make every scalar of one step exact (old gate's
# derivation): g = 2, -6, 14, 2 give m = g / 2, v = g * g / 4, dn = |g| + 2 a power of two.
ADAM = dict(lr=0.5, betas=(0.5, 0.75), eps=2.0)
ADAM_P = [[1.0, -2.0, 0.5], [-0.75]]
ADAM_G = [[2.0, -6.0, 14.0], [2.0]]
ADAM_WANT_P = [[0.75, -1.625, 0.0625], [-1.0]]
ADAM_WANT_M = [1.0, -3.0, 7.0, 1.0]
ADAM_WANT_V = [1.0, 9.0, 49.0, 1.0]

# The clip fixture: per-tensor norms 5, 12, 84 and a two-level total of exactly 85.0. max_norm 8.5 gives the float32
# coefficient 8.5 / 85 = 0x3DCCCCCD (85 + 1e-6 rounds back to 85); the scaled cells are its correctly rounded products.
CLIP_G = [[3.0, 4.0], [12.0, 0.0, 0.0], [84.0]]
CLIP_WANT = [_hex(0x3E99999A, 0x3ECCCCCD), _hex(0x3F99999A, 0, 0), _hex(0x41066667)]

# The exact cross-entropy fixture: a uniform row at V = 4 (softmax 1/4), one ignored row of three, mean over 2.
LOSS_LOGITS = [[0.5] * 4] * 3
LOSS_TARGETS = [1, -100, 3]
LOSS_WANT_GRAD = [[0.125, -0.375, 0.125, 0.125], [0.0, 0.0, 0.0, 0.0], [0.125, 0.125, 0.125, -0.375]]
LOG_4 = 1.3862943611198906


def _arrays(rows):
    return [np.array(r, dtype=np.float32) for r in rows]


def _logits():
    return np.array(LOSS_LOGITS, dtype=np.float32), np.array(LOSS_TARGETS, dtype=np.int32)


# ---------------------------------------------------------------- refusals (old arm_refusals)


def test_optimizer_constructor_refusals():
    p = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError, match="nesterov=True needs momentum"):
        ml.SGD(p, nesterov=True)
    with pytest.raises(ValueError, match="nesterov=True needs momentum"):
        ml.SGD(p, momentum=0.9, dampening=0.1, nesterov=True)
    with pytest.raises(TypeError, match="amsgrad"):
        ml.Adam(p, amsgrad=True)
    with pytest.raises(TypeError, match="foreach"):
        ml.Adam(p, foreach=True)
    with pytest.raises(TypeError, match="unexpected keyword"):
        ml.Adam(p, learning_rate=1.0)
    with pytest.raises(NotImplementedError, match="MIXED PRECISION IS NOT COVERED"):
        ml.Adam(np.zeros(4, dtype=np.float16))
    with pytest.raises(TypeError, match="float32 only"):
        ml.Adam(np.zeros(4, dtype=np.float64))
    with pytest.raises(ValueError, match="REFUSED and not skipped"):
        ml.Adam(np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError):
        ml.Adam([])


def test_optimizer_keywords_refused_by_name_with_the_cores_words():
    # src/training/optimizer_config.mojo optimizer_keyword_refusal: dropout and distributed are NOT optimizer
    # options, refused as NotImplementedError naming where each lives
    p = np.zeros(4, dtype=np.float32)
    with pytest.raises(NotImplementedError, match="dropout is not an OPTIMIZER option"):
        ml.Adam(p, dropout=0.1)
    with pytest.raises(NotImplementedError, match="DISTRIBUTED TRAINING IS NOT COVERED"):
        ml.Adam(p, distributed=True)


def test_step_refusals():
    opt = ml.Adam(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="max_norm must be > 0 or None"):
        opt.step(np.zeros(4, dtype=np.float32), max_norm=0.0)
    with pytest.raises(ValueError, match="gradients for"):
        opt.step([np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)])
    g = np.zeros(4, dtype=np.float32)
    g[2] = np.inf
    with pytest.raises(Exception, match="REFUSED|input.grad|infinity|non-finite"):
        ml.Adam(np.zeros(4, dtype=np.float32)).step([g])


def test_clip_refusals():
    g = np.zeros(4, dtype=np.float32)
    with pytest.raises(NotImplementedError, match="norm_type"):
        ml.clip_grad_norm_(g, 1.0, float("inf"))
    with pytest.raises(NotImplementedError, match="error_if_nonfinite=False"):
        ml.clip_grad_norm_(g, 1.0, 2.0, False)
    with pytest.raises(ValueError, match="max_norm must be > 0"):
        ml.clip_grad_norm_(g, 0.0)


def test_cross_entropy_refusals():
    logits, targets = _logits()
    with pytest.raises(NotImplementedError, match="(?i)no backward"):
        ml.cross_entropy(logits, targets, reduction="none", return_grad=True)
    with pytest.raises(TypeError, match="size_average"):
        ml.cross_entropy(logits, targets, size_average=True)
    with pytest.raises(ValueError, match="reduction"):
        ml.cross_entropy(logits, targets, reduction="avg")
    with pytest.raises(ValueError, match="targets"):
        ml.cross_entropy(logits, np.zeros((3, 4), dtype=np.int32))
    with pytest.raises(Exception, match="neither ignore_index nor in \\[0, vocab\\)"):
        ml.cross_entropy(logits, np.array([0, 9, 1], dtype=np.int32))
    bad = logits.copy()
    bad[1, 2] = np.nan
    with pytest.raises(Exception, match="NaN in logits"):
        ml.cross_entropy(bad, targets)


def _lm_head_inputs():
    rng = np.random.default_rng(23)
    h = rng.uniform(-1.0, 1.0, (5, 8)).astype(np.float32)
    w = rng.uniform(-0.5, 0.5, (513, 8)).astype(np.float32)
    t = np.array([0, 255, 256, 511, 512], dtype=np.int64)  # one target in each chunk and one on the one-token tail
    return h, w, t


def test_chunked_lm_head_loss_refusals_fire_by_name():
    h, w, t = _lm_head_inputs()
    head = ml.training.chunked_lm_head_loss
    with pytest.raises(ValueError, match="vocab must be at least 2"):
        head(h, w[:1], np.zeros(5, dtype=np.int64))
    with pytest.raises(ValueError, match="width"):
        head(h, np.ascontiguousarray(w[:, :4]), t)
    with pytest.raises(ValueError, match="targets for"):
        head(h, w, t[:4])
    with pytest.raises(TypeError, match="float32"):
        head(h.astype(np.float64), w, t)
    bad_t = t.copy()
    bad_t[2] = 513
    with pytest.raises(Exception, match="target outside"):
        head(h, w, bad_t, return_grad=True)
    bad_h = h.copy()
    bad_h[1, 3] = np.nan
    with pytest.raises(Exception, match="hidden at flat index 11"):
        head(bad_h, w, t)


# ---------------------------------------------------------------- wiring (old arms ADAM .. LOSSVALUE)


def test_adam_one_step_against_the_hand_computed_reference():
    params = _arrays(ADAM_P)
    opt = ml.Adam(params, weight_decay=0.0, **ADAM)
    total = opt.step(_arrays(ADAM_G))
    assert total is None, "step() with no max_norm reports no clip"
    assert int(opt.t) == 1, "t is one-based after the first step"
    for j, want in enumerate(ADAM_WANT_P):
        _bits(params[j], want, "param tensor %d (written in place)" % j)
    _bits(opt.exp_avg, ADAM_WANT_M, "exp_avg")
    _bits(opt.exp_avg_sq, ADAM_WANT_V, "exp_avg_sq")
    # the caller's gradient is untouched when the clip is off (one contiguous array: the borrowed path)
    flat_g = np.array([2.0, -6.0, 14.0, 2.0], np.float32)
    seen = flat_g.tobytes()
    ml.Adam(np.array([1.0, -2.0, 0.5, -0.75], np.float32), **ADAM).step(flat_g)
    assert flat_g.tobytes() == seen


def _decayed(cls, wd):
    p = _arrays(ADAM_P)
    cls(p, weight_decay=wd, **ADAM).step(_arrays(ADAM_G))
    return np.concatenate(p)


def test_adamw_equals_adam_at_zero_decay_and_differs_otherwise():
    assert _decayed(ml.AdamW, 0.0).tobytes() == _decayed(ml.Adam, 0.0).tobytes()
    assert _decayed(ml.AdamW, 0.25).tobytes() != _decayed(ml.Adam, 0.25).tobytes(), "the AdamW kind reached the kernel"


def test_sgd_plain_step_and_the_momentum_flag():
    p = [np.array([1.0, -2.0], np.float32)]
    ml.SGD(p, lr=0.5).step([np.array([0.5, 0.25], np.float32)])
    _bits(p[0], [0.75, -2.125], "momentum 0: p - lr * g")
    q = [np.array([1.0, -2.0], np.float32)]
    mom = ml.SGD(q, lr=0.5, momentum=0.5)
    assert int(np.asarray(mom.buf_initialized).ravel()[0]) == 0
    mom.step([np.array([0.5, 0.25], np.float32)])
    assert int(np.asarray(mom.buf_initialized).ravel()[0]) == 1, "the flag comes back out of the call"
    _bits(mom.exp_avg, [0.5, 0.25], "step 1 copies the gradient into the momentum buffer")
    mom.step([np.array([0.5, 0.25], np.float32)])
    _bits(mom.exp_avg, [0.75, 0.375], "step 2 runs the recurrence")


def test_clip_two_level_norm_and_in_place_scale():
    g = _arrays(CLIP_G)
    total = ml.clip_grad_norm_(g, max_norm=8.5)
    _bits(np.float32(total), [85.0][0], "the two-level norm is exactly 85")
    for j in range(3):
        _bits(g[j], CLIP_WANT[j], "tensor %d scaled in place by max_norm / total" % j)
    wide = _arrays(CLIP_G)
    total2 = ml.clip_grad_norm_(wide, max_norm=170.0)
    _bits(np.float32(total2), 85.0, "the reported norm is the pre-clip norm")
    for j in range(3):
        assert wide[j].tobytes() == np.array(CLIP_G[j], np.float32).tobytes(), "untouched when the coefficient is 1"
    # through step as well: the same pre-clip norm, the clamped coefficient recorded, the caller's gradient scaled
    p = [np.zeros(len(r), np.float32) for r in CLIP_G]
    gs = _arrays(CLIP_G)
    opt = ml.SGD(p, lr=0.0)
    _bits(np.float32(opt.step(gs, max_norm=8.5)), 85.0, "step(max_norm=...) reports the pre-clip norm")
    assert opt.clip_coef_ is not None and float(opt.clip_coef_) < 1.0
    for j in range(3):
        _bits(gs[j], CLIP_WANT[j], "step scales the caller's gradient tensor %d in place" % j)


@pytest.mark.parametrize("groups", [[4], [1, 1, 1, 1], [2, 2], [1, 3]])
def test_regrouped_model_takes_the_same_adam_step(groups):
    flat_p = [1.0, -2.0, 0.5, -0.75]
    flat_g = [2.0, -6.0, 14.0, 2.0]

    def run(sizes):
        ps, gs, at = [], [], 0
        for n in sizes:
            ps.append(np.array(flat_p[at:at + n], np.float32))
            gs.append(np.array(flat_g[at:at + n], np.float32))
            at += n
        ml.Adam(ps, **ADAM).step(gs)
        return np.concatenate(ps)

    assert run(groups).tobytes() == run([3, 1]).tobytes()


def test_state_dict_round_trip_reproduces_the_next_step():
    g = [0.5, 0.25]
    a_p = [np.array([1.0, -2.0], np.float32)]
    a = ml.SGD(a_p, lr=0.5, momentum=0.5)
    a.step([np.array(g, np.float32)])
    after1 = a_p[0].copy()
    saved = a.state_dict()
    a.step([np.array(g, np.float32)])
    straight = a_p[0].tobytes()
    assert int(np.asarray(saved["buf_initialized"]).ravel()[0]) == 1, "state_dict carries buf_initialized"
    b_p = [after1.copy()]
    b = ml.SGD(b_p, lr=0.5, momentum=0.5)
    b.load_state_dict(saved)
    b.step([np.array(g, np.float32)])
    assert b_p[0].tobytes() == straight, "a resumed optimizer takes the same second step"
    c_p = [after1.copy()]
    ml.SGD(c_p, lr=0.5, momentum=0.5).step([np.array(g, np.float32)])
    assert c_p[0].tobytes() != straight, "an optimizer that did not load the state lands elsewhere"


def test_cross_entropy_gradient_layout_and_reductions():
    logits, targets = _logits()
    loss, dl = ml.cross_entropy(logits, targets, return_grad=True)
    assert np.asarray(dl).shape == (3, 4)
    _bits(dl, LOSS_WANT_GRAD, "every gradient cell is the closed form; the ignored row is +0.0, stored")
    per_row = np.asarray(ml.cross_entropy(logits, targets, reduction="none"))
    assert per_row.shape == (3,)
    assert per_row[1].tobytes() == np.float32(0.0).tobytes(), "an ignored row contributes +0.0"
    total = ml.cross_entropy(logits, targets, reduction="sum")
    _bits(np.float32(float(total) * 0.5), float(loss), "mean == sum / count (count 2)")
    # label_smoothing reaches the kernel: on non-uniform rows the smoothed loss differs (a tolerance, not bits)
    tilted = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0], [0.0, -1.0, -2.0, -3.0]], np.float32)
    plain = float(ml.cross_entropy(tilted, targets))
    smoothed = float(ml.cross_entropy(tilted, targets, label_smoothing=0.25))
    assert abs(smoothed - plain) > 1e-3


def test_uniform_row_loss_is_log_v():
    logits, targets = _logits()
    assert abs(float(ml.cross_entropy(logits, targets)) - LOG_4) < 1e-5  # a tolerance: identical_log is not libm's
