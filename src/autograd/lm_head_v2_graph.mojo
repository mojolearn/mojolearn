# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The chunked LM head and token cross-entropy as one tape operation over tape tensors (lane
neural-blocks-3-lm, 2026-11-22).

    loss = graph_lm_head_v2(hidden (rows, width), weight (vocab, width), codes (rows class values))

is OPS_LM_HEAD_V2 (autograd/lm_head_v2_op.mojo): the mean next-token cross-entropy of
`hidden @ weight^T` against the codes, without the logits. This is the op's ONE recording: the ops
session (`OpsSession._lm_head_v2`, autograd/ops_api.mojo) and a Sequential model's `lm_head` layer
under the `token_cross_entropy` loss (autograd/model.mojo) both call it, so both run the op's device
kernels or its host arm (the same @always_inline bodies, training/chunked_lm_head_panel_math.mojo)
and record the same custom node, `LM_HEAD_V2_TAG`, whose VJP is StepOpRules' (autograd/rules_step_ops.mojo).
"""
from sequence.exec_trait import Exec
from sequence.exec_device import DeviceExec
from sequence.ops import Args, FP
from autograd.tape import Tape, Tensor
from autograd.lm_head_v2_op import (
    LM_HEAD_V2_TAG, lm_head_v2_check, lm_head_v2_forward_device, lm_head_v2_scratch_floats,
)
from autograd.lm_head_ignore import (
    lmi_check, lmi_scratch_floats, lm_head_ignore_forward_device, lm_head_ignore_forward_host,
)


def graph_lm_head_v2[E: Exec](
    mut tape: Tape, mut ex: E, hidden: Tensor, weight: Tensor, codes: Tensor, rows: Int, vocab: Int, width: Int,
    ignore: Bool = False, ignore_index: Int = -100, code_flag: Int = 0,
) raises -> Tensor:
    """The (1, 1) mean loss. hidden holds `rows` rows of `width` values (any rank), weight is (vocab, width),
    codes one class value per row (a code that names no vocabulary entry adds log(denominator)).
    Recorded (when the tape records): one custom node over [hidden, weight]; the row statistics are tape
    storage until the reset. `ignore` (lane p090n-bytelm2; decided once a call by the caller, False for every
    caller whose codes hold no ignore_index): a row whose code is `ignore_index` trains nothing and the mean is
    over the kept rows (autograd/lm_head_ignore.mojo); its scratch is one more tape reservation, and the node's
    saved i3 = 1 tells the VJP.

    `code_flag` (Session.lm_head_loss, 2026-12-16; 0 for the trainer, which admits its ids once a fit): the
    address of the session's code flag word. The head's codes launch (lm_code_target) sets it from a row whose code
    is neither a token in [0, vocab) nor ignore_index (when `ignore`), whose target becomes -1 so nothing past the
    vocabulary is read; the session's next read-back refuses the code by value and position (autograd/ops_api.mojo,
    the deferred code check). No launch, copy or wait is added."""
    lm_head_v2_check(rows, vocab, width)
    var hp = tape.value_of(ex, hidden)
    var wp = tape.value_of(ex, weight)
    var cp = tape.value_of(ex, codes)
    var targets = tape.reserve(ex, rows)
    var maxima = tape.reserve(ex, rows)
    var denom = tape.reserve(ex, rows)
    var row_loss = tape.reserve(ex, rows)
    var loss = tape.reserve(ex, 1)
    # the device kernels' scratch (the host arm has its own; the placeholder is never read there)
    var panel = targets
    var workspace = targets
    var folds = targets
    comptime if E.IS_DEVICE:
        var floats = lm_head_v2_scratch_floats(rows, vocab, width, tape.is_recording())
        panel = tape.reserve(ex, floats[0])
        workspace = tape.reserve(ex, floats[1])
        folds = tape.reserve(ex, floats[2])
        lm_head_v2_forward_device(rebind[DeviceExec](ex), hp, wp, cp, targets, maxima, denom, row_loss,
                                  loss, panel, workspace, folds, rows, vocab, width, code_flag, Float32(ignore_index), ignore)
    else:
        # the host arm (autograd/lm_head_v2_host.mojo) through the executor
        var hb: List[FP] = [hp, wp, cp, targets, maxima, denom, row_loss, loss]
        if code_flag != 0:
            # the checked forward: the flag word and [ignore_index, has ignore_index] in host words (host column)
            var pair = tape.reserve(ex, 2)
            pair.unsafe_store(0, Float32(ignore_index))
            pair.unsafe_store(1, Float32(1) if ignore else Float32(0))
            hb.append(FP(unsafe_from_address=code_flag))
            hb.append(pair)
        ex.lm_head_v2_host(False, hb, rows, vocab, width)
    var kept = targets  # a placeholder: read only when `ignore` (saved.i3 = 1)
    var masked = ignore
    if masked:
        lmi_check(rows)
        kept = tape.reserve(ex, lmi_scratch_floats(rows))
        comptime if E.IS_DEVICE:
            lm_head_ignore_forward_device(rebind[DeviceExec](ex), cp, denom, row_loss, loss, kept, rows,
                                          Float32(ignore_index))
        else:
            # the host runs every launch before it returns: the head's words are final here
            lm_head_ignore_forward_host(cp, denom, row_loss, loss, kept, rows, Float32(ignore_index))
    if not tape.is_recording():
        return tape.variable(ex, loss, 1, 1, False)
    var saved = Args()
    saved.p0 = targets
    saved.p1 = maxima
    saved.p2 = denom
    saved.i0 = rows
    saved.i1 = vocab
    saved.i2 = width
    saved.p3 = kept
    saved.i3 = 1 if masked else 0
    saved.p4 = panel
    saved.p5 = workspace
    saved.p6 = folds
    var rx = List[Tensor]()
    rx.append(hidden)
    rx.append(weight)
    return tape.custom(ex, rx, loss, 1, 1, LM_HEAD_V2_TAG, saved)
