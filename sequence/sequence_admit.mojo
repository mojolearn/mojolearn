# SPDX-License-Identifier: Apache-2.0
"""THE RECURRENT FAMILY'S INPUT ADMISSION IN CORE (lane fam1-g, 2026-12-06): the data checks the public LSTM / GRU /
RNN door makes before the member call (bindings/xseq_neural_native_door.mojo `_rnn_x`, `_rnn_target`), with the
door's words, so a C, R or Mojo caller reaching the member (sequence/sequence_member.mojo) is refused as a Python
caller is. The door keeps its own copy until the generated Python adapter replaces it (AGENTS.md "The order"); its
check runs first, so the Python surface is unchanged.

  sequence_admit_x(cols, steps)
      bindings/xseq_neural_native_door.mojo:245 (`xseq_run_rnn_rank_check`'s words): X is (n_samples, n_timesteps,
      n_features); in the member's flat view, `steps` >= 1 time steps that divide the row's columns.
  sequence_admit_target(classifier, n, y_rows)
      bindings/xseq_neural_native_door.mojo:554-556 (a regressor's y: one row per sequence) and :578-583 (a
      classifier's labels: one per sequence), output='final' (the only form a member fit without option words has).

Cost: integer compares once per FIT / PREDICT call, outside every loop. Python-free.
"""

comptime SEQUENCE_ADMIT_X_TEXT: StaticString = "ValueError: X must be 3-D: (n_samples, n_timesteps, n_features)"
comptime SEQUENCE_ADMIT_Y_SHAPE_TEXT: StaticString = "ValueError: y must have shape (n_samples[, n_outputs])"


def sequence_admit_x(cols: Int, steps: Int) raises:
    """X as the flat (rows, T * F) member view with `steps` = T, in the door's words."""
    if steps < 1 or cols % steps != 0:
        raise Error(SEQUENCE_ADMIT_X_TEXT)


def sequence_admit_target(classifier: Bool, n: Int, y_rows: Int) raises:
    """y against the n sequences of X (one target row, or one label, per sequence), in the door's words."""
    if y_rows == n:
        return
    if classifier:
        raise Error("ValueError: y must hold " + String(n) + " labels, got " + String(y_rows))
    raise Error(SEQUENCE_ADMIT_Y_SHAPE_TEXT)
