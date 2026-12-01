# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE p090n-step's IDENTITY LANES (2026-12-01): Sequential's public training step (train_step, loss_and_grads,
# apply_gradients, forward). One seeded step of a small composed model on one full batch, and the lane ASSERTS that
# it is the same batch of fit: train_step's parameters equal those of fit(X, y, epochs=1, batch_size=len(X),
# shuffle=False) with the same seed, byte for byte, and loss_and_grads followed by apply_gradients equals train_step.
# Then one more step continues the held state, and forward gives the training-mode output. The digests of the
# losses, gradient, parameters, training-mode outputs and predictions are the lane's parts. Executed by
# tools/identity_break.py in its own namespace like every fragment (see sequence.py's header); the helpers
# `_sequence_tape_binding`, `_sequence_tape_seeded`, `_sequence_tape_digest` and `_COMPOSED_ROWS` are sequence.py's,
# resolved when the lane runs.


def _nn_step_model(ml, loss):
    """linear(8) over (4, 8) samples, batch_norm1d(4) (batch statistics and running statistics), relu,
    dropout(0.25) (keyed by the seed and the step), flatten, linear(3) for cross_entropy, else linear(1); Adam."""
    out = 3 if loss == "cross_entropy" else 1
    m = (ml.Sequential(numeric_mode="identical", input_shape=(4, 8)).linear(8).batch_norm1d(4).relu()
         .dropout(0.25).flatten().linear(out))
    return m.compile(loss=loss, optimizer="adam", lr=0.01)


def _nn_step_parts(ml, loss, y, yh, stream):
    B = _sequence_tape_binding(ml)
    d = lambda a: _sequence_tape_digest(B, a)
    x = _sequence_tape_seeded(B, (_COMPOSED_ROWS, 32), 31, stream)
    xh = _sequence_tape_seeded(B, (_COMPOSED_ROWS, 32), 37, stream)
    fitted = _nn_step_model(ml, loss).fit(x, y, epochs=1, batch_size=_COMPOSED_ROWS, shuffle=False, seed=0)
    stepped = _nn_step_model(ml, loss)
    loss_step = np.asarray([stepped.train_step(x, y, seed=0)], dtype=np.float32)
    if d(stepped.params_) != d(fitted.params_):
        raise AssertionError(f"Sequential.train_step ({loss}): the parameters differ from the same batch of fit")
    split = _nn_step_model(ml, loss)
    loss_split, grads = split.loss_and_grads(x, y, seed=0)
    split = split.apply_gradients(grads)
    if d(split.params_) != d(stepped.params_):
        raise AssertionError(f"Sequential.loss_and_grads + apply_gradients ({loss}): the parameters differ from "
                             "train_step's")
    if d(np.asarray([loss_split], dtype=np.float32)) != d(loss_step):
        raise AssertionError(f"Sequential.loss_and_grads ({loss}): the loss differs from train_step's")
    train_out = stepped.forward(xh)  # the masks of the next step, on its rows
    loss_next = np.asarray([stepped.train_step(xh, yh)], dtype=np.float32)  # the held state continues
    return _fit(dict(loss=d(loss_step), grads=d(grads), params=d(stepped.params_), train_out=d(train_out),
                     loss_next=d(loss_next), state=d(stepped.optimizer_m_), pred=d(stepped.predict(x)),
                     held_pred=d(stepped.predict(xh))))


@lane("sequence-composed-train-step")
def _(ml, X, yc, yr, Xh=None):
    """mse: one train_step equals the same batch of fit, loss_and_grads + apply_gradients equals train_step, then
    forward on the held-out rows and a second train_step there."""
    B = _sequence_tape_binding(ml)
    y = _sequence_tape_seeded(B, (_COMPOSED_ROWS, 1), 41, 7)
    yh = _sequence_tape_seeded(B, (_COMPOSED_ROWS, 1), 43, 7)
    return _nn_step_parts(ml, "mse", y, yh, 7)


@lane("sequence-composed-train-step-ce")
def _(ml, X, yc, yr, Xh=None):
    """cross_entropy on class indices 0, 1, 2 (every class in the batch, so fit's sorted labels are the indices
    themselves): the same three equalities and parts."""
    y = (np.arange(_COMPOSED_ROWS) % 3).astype(np.int64)
    yh = ((np.arange(_COMPOSED_ROWS) + 1) % 3).astype(np.int64)
    return _nn_step_parts(ml, "cross_entropy", y, yh, 8)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-train-step",
            "sequence-composed-train-step-ce")
