# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE p090n-resident's IDENTITY LANE (2026-12-01): Sequential's training session (the parameters and the optimizer
# buffers kept on the device between steps, sequence/model_train_session_device.mojo) and train_steps (several
# stacked batches in one native call). Three short batches of a small composed model, and the lane ASSERTS, by
# digest, that train_steps' parameters and optimizer state are those of three train_step calls on the same
# batches and of fit(epochs=1, batch_size=the batch, shuffle=False) on their rows; that train_steps on two batches,
# then evaluate and a train_step on the third (the session continues; evaluate reads it in place) gives the same
# parameters; and that state_dict, a fit with resume=True after steps, and predict read the session's last steps.
# Executed by tools/identity_break.py in its own namespace like every fragment (see sequence.py's header); the
# helpers `_sequence_tape_binding`, `_sequence_tape_seeded`, `_sequence_tape_digest` and `_COMPOSED_ROWS` are
# sequence.py's, resolved when the lane runs.

_NN_RESIDENT_STEPS = 3


def _nn_resident_model(ml):
    """linear(8) over (4, 8) samples, batch_norm1d(4) (its running statistics live in the parameters), relu,
    dropout(0.25) (keyed by the seed and the step), flatten, linear(1); mse, Adam."""
    m = (ml.Sequential(numeric_mode="identical", input_shape=(4, 8)).linear(8).batch_norm1d(4).relu()
         .dropout(0.25).flatten().linear(1))
    return m.compile(loss="mse", optimizer="adam", lr=0.01)


@lane("sequence-composed-train-steps")
def _(ml, X, yc, yr, Xh=None):
    """train_steps equals the train_step loop and the same batches of fit; a held session continues through
    evaluate and train_step; state_dict, fit(resume=True) and predict read the session's last steps."""
    B = _sequence_tape_binding(ml)
    d = lambda a: _sequence_tape_digest(B, a)
    S = _NN_RESIDENT_STEPS
    x = _sequence_tape_seeded(B, (S * _COMPOSED_ROWS, 32), 61, 11)
    y = _sequence_tape_seeded(B, (S * _COMPOSED_ROWS, 1), 67, 11)
    xs = x.reshape(S, _COMPOSED_ROWS, 32)
    ys = y.reshape(S, _COMPOSED_ROWS, 1)
    stacked = _nn_resident_model(ml)
    losses = np.asarray(stacked.train_steps(xs, ys, seed=0), dtype=np.float32)
    looped = _nn_resident_model(ml)
    looped_losses = np.asarray([looped.train_step(xs[k], ys[k], seed=0) for k in range(S)], dtype=np.float32)
    fitted = _nn_resident_model(ml).fit(x, y, epochs=1, batch_size=_COMPOSED_ROWS, shuffle=False, seed=0)
    if d(stacked.params_) != d(looped.params_) or d(stacked.optimizer_v_) != d(looped.optimizer_v_):
        raise AssertionError("Sequential.train_steps: the parameters or optimizer state differ from the train_step "
                             "loop's")
    if d(stacked.params_) != d(fitted.params_):
        raise AssertionError("Sequential.train_steps: the parameters differ from the same batches of fit")
    held = _nn_resident_model(ml)
    held.train_steps(xs[:2], ys[:2], seed=0)
    held_eval = np.asarray([held.evaluate(xs[2], ys[2])], dtype=np.float32)  # reads the held session in place
    held.train_step(xs[2], ys[2])  # the session continues
    if d(held.params_) != d(stacked.params_):
        raise AssertionError("Sequential: train_steps, evaluate and train_step on a held session differ from "
                             "train_steps on every batch")
    weights = held.state_dict()
    resumed = _nn_resident_model(ml)
    resumed.train_steps(xs, ys, seed=0)
    resumed.fit(x, y, epochs=1, batch_size=_COMPOSED_ROWS, shuffle=False, resume=True)
    # the losses are parts, not an asserted equality: train_steps' and the loop's are digested apart, so an arm that
    # moves train_steps' loss words moves `losses` alone
    return _fit(dict(losses=d(losses), loop_losses=d(looped_losses), params=d(stacked.params_), moment=d(stacked.optimizer_m_),
                     variance=d(stacked.optimizer_v_), evaluate=d(held_eval),
                     state_dict=d(np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in weights.values()])),
                     resumed=d(resumed.params_), pred=d(stacked.predict(x))))


_batch_decl("n/a:training-step (seeded training steps of a composed model through the tape, several batches in "
            "one call; its forward outputs are train parts, digested whole)", "sequence-composed-train-steps")
