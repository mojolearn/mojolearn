# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An X held in the image's member store, read in place by a fit or predict of the sequence model table (audit w981a,
2026-12-28: moved unchanged out of sequence/model_device_dispatch.mojo, so that the operand formats' tables
(sequence/operand_model_device_body.mojo) and the fits' table (sequence/fits_device_dispatch.mojo) read it without a
Sequential's engine). No state: the store is sequence/seq_member_store.mojo's named slot."""
from sequence.neural_model_dispatch import NeuralModelRequest
from sequence.neural_model_ops import RNN_FIT, RNN_PREDICT, CNN_FIT, CNN_PREDICT, MLP_FIT
from sequence.seq_member_store import seq_member_store_ptr


def seq_x_slot_resolve(op: Int, mut r: NeuralModelRequest) raises:
    """Lane vdf-scope-neural: an MLP_FIT / MLP_PREDICT whose X word is
    `-(slot + 1)` reads slot `slot` of the image's member store
    (sequence/seq_member_store.mojo) in place: the word becomes the slot's
    device address (checked to hold the N x D words the options name) and
    `r.x_device` is set. Any other X word is left as it is. A FIT's target word beside it (MLP_FIT: lane w1108;
    RNN_FIT: lane w1121) is resolved the same way, and `r.y_device` is set. An RNN_FIT's validation words, its lengths and
    its initial states are not this store's: their words name slots of the HAND-OFF store, which the kernels' `Exec.take`
    copies (lane w1183; the hold-out's were resolved here, by the numbers of another store)."""
    if len(r.addresses) == 0 or r.addresses[0] >= 0:
        return
    # MLP: ip = [N, D, ...]; RNN: ip = [cell, D, H, L, O, task, N, T, ...];
    # CNN_FIT (lane vdf-scope-neural2): ip = [n, C, H, W, ...]; CNN_PREDICT:
    # ip = [token, kind, sid, n, codes, chunk, row] (the seventh word only
    # with a device-store X).
    var words = 0
    if op == CNN_FIT:
        if len(r.options) < 4:
            raise Error("native CNN: a device-store X needs the row and image words")
        words = r.options[0] * r.options[1] * r.options[2] * r.options[3]
    elif op == CNN_PREDICT:
        if len(r.options) != 7:
            raise Error("native CNN: a device-store X needs the row width word")
        words = r.options[3] * r.options[6]
    elif op == RNN_FIT or op == RNN_PREDICT:
        if len(r.options) < 8:
            raise Error("native model: a device-store X needs the row, step and feature words")
        words = r.options[6] * r.options[7] * r.options[1]
    else:
        if len(r.options) < 2:
            raise Error("native model: a device-store X needs the row and column words")
        words = r.options[0] * r.options[1]
    r.addresses[0] = seq_member_store_ptr(-r.addresses[0] - 1, words)
    r.x_device = True
    if op == RNN_FIT and len(r.addresses) > 1 and r.addresses[1] < 0:
        # (lane w1121) the target beside it, a hand-off y's words in the same store: N S rows of `ycols` words
        # (S = T with output="sequence", the options form's second appended integer; ycols 1 for class codes,
        # else O), as sequence/ops_impl.mojo `rnn_fit_impl` reads them
        var task = r.options[5]
        var seq_out = len(r.options) > 16 and r.options[16] != 0
        var ycols = 1 if task == 1 else r.options[4]
        var steps = r.options[7] if seq_out else 1
        r.addresses[1] = seq_member_store_ptr(-r.addresses[1] - 1, r.options[6] * steps * ycols)
        r.y_device = True
    if op == MLP_FIT and len(r.addresses) > 1 and r.addresses[1] < 0:
        # (lane w1108) the target beside it, a hand-off y's words in the same store: a word a row for class codes (the
        # target-codes flag after the layer sizes), else `O` words a row
        if len(r.options) < 15:
            raise Error("native model: a device-store y needs the fit's option words")
        var flag = 15 + r.options[14]
        var codes = len(r.options) > flag and r.options[flag] != 0
        r.addresses[1] = seq_member_store_ptr(-r.addresses[1] - 1, r.options[0] * (1 if codes else r.options[2]))
        r.y_device = True
    if op == CNN_FIT and len(r.addresses) > 1 and r.addresses[1] < 0:
        # (lane w1132b) the target beside it: an int32 class code a row, or a label indicator's float32 words (the class
        # word is minus the label count: sequence/cnn_classifier_program.mojo MULTILABEL)
        if len(r.options) < 5:
            raise Error("native CNN: a device-store y needs the class word")
        r.addresses[1] = seq_member_store_ptr(-r.addresses[1] - 1, r.options[0] * max(1, -r.options[4]))
        r.y_device = True
