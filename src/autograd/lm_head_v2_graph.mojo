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
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.lm_head_v2_op import LM_HEAD_V2_TAG, lm_head_v2_check, lm_head_v2_forward_device
from autograd.lm_head_ignore import (
    lmi_check, lmi_scratch_floats, lm_head_ignore_forward_device, lm_head_ignore_forward_host,
)


def graph_lm_head_v2[E: Exec](
    mut tape: Tape, mut ex: E, hidden: Tensor, weight: Tensor, codes: Tensor, rows: Int, vocab: Int, width: Int,
    ignore: Bool = False, ignore_index: Int = -100, admit: Bool = False, admit_ignore: Bool = True,
) raises -> Tensor:
    """The (1, 1) mean loss. hidden holds `rows` rows of `width` values (any rank), weight is (vocab, width),
    codes one class value per row (a code that names no vocabulary entry adds log(denominator)).
    Recorded (when the tape records): one custom node over [hidden, weight]; the row statistics are tape
    storage until the reset. `ignore` (lane p090n-bytelm2; decided once a call by the caller, False for every
    caller whose codes hold no ignore_index): a row whose code is `ignore_index` trains nothing and the mean is
    over the kept rows (autograd/lm_head_ignore.mojo); its scratch is one more tape reservation, and the node's
    saved i3 = 1 tells the VJP.

    `admit` (Session.lm_head_loss, 2026-12-16): the codes are admitted AFTER the head's forward, which already
    ends in a wait (the device's mean-loss fold; the host arm runs before it returns), so admission adds no launch
    and no wait: one copy of the rows' code words to the host and a scan across the host's cores. A code that is
    not a whole token in [0, vocab) and not ignore_index (when `admit_ignore`) is refused by value and position
    (the head read nothing past the vocabulary for it); a row holding ignore_index takes the masked form."""
    lm_head_v2_check(rows, vocab, width)
    var hp = tape.value_of(ex, hidden)
    var wp = tape.value_of(ex, weight)
    var cp = tape.value_of(ex, codes)
    var targets = tape.reserve(ex, rows)
    var maxima = tape.reserve(ex, rows)
    var denom = tape.reserve(ex, rows)
    var row_loss = tape.reserve(ex, rows)
    var loss = tape.reserve(ex, 1)
    comptime if E.IS_DEVICE:
        lm_head_v2_forward_device(rebind[DeviceExec](ex), hp, wp, cp, targets, maxima, denom, row_loss,
                                  loss, rows, vocab, width)
    else:
        # the host arm (autograd/lm_head_v2_host.mojo) through the executor
        var hb: List[FP] = [hp, wp, cp, targets, maxima, denom, row_loss, loss]
        ex.lm_head_v2_host(False, hb, rows, vocab, width)
    var kept = targets  # a placeholder: read only when `ignore` (saved.i3 = 1)
    var masked = ignore
    if admit:
        masked = lm_admit_codes(ex, cp, rows, vocab, admit_ignore, ignore_index)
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
    var rx = List[Tensor]()
    rx.append(hidden)
    rx.append(weight)
    return tape.custom(ex, rx, loss, 1, 1, LM_HEAD_V2_TAG, saved)


def lm_admit_codes[E: Exec](
    mut ex: E, codes: FP, rows: Int, vocab: Int, has_ignore: Bool, ignore_index: Int,
) raises -> Bool:
    """graph_lm_head_v2's `admit` (Session.lm_head_loss): called after the head's forward, whose wait has drained
    the queue, so the copy of the rows' code words is no added wait. Refuses the first code (by position) that is
    not a whole token in [0, vocab) and not ignore_index (`has_ignore`), naming its value and position; returns
    whether a row holds ignore_index (the masked form). The scan splits the rows across the host's cores."""
    var words = List[Float32](length=rows, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())), codes, rows)
    comptime _CHUNK = 4096
    var units = (rows + _CHUNK - 1) // _CHUNK
    var first_bad = List[Int](length=units, fill=-1)
    var any_ignored = List[Int](length=units, fill=0)
    var wp = words.unsafe_ptr()
    var bp = first_bad.unsafe_ptr()
    var ip = any_ignored.unsafe_ptr()
    var ignore_word = Float32(ignore_index)
    var top = Float32(vocab)
    def task(u: Int) {imm wp, imm bp, imm ip, imm rows, imm has_ignore, imm ignore_word, imm top}:
        var lo = u * _CHUNK
        var hi = min(rows, lo + _CHUNK)
        for i in range(lo, hi):  # small-loop(one chunk of the rows' codes)
            var v = wp[i]
            if has_ignore and v == ignore_word:
                ip[u] = 1
                continue
            if not (v >= Float32(0) and v < top and Float32(Int(v)) == v):
                bp[u] = i
                return
    host_parallelize(task, units, rows)
    var masked = False
    for u in range(units):  # small-loop(chunk verdicts, in position order)
        if first_bad[u] >= 0:
            var at = first_bad[u]
            var tail = String(" and is not ignore_index (" + String(ignore_index) + ")")
            if not has_ignore:
                tail = " and ignore_index is None"
            raise Error("ValueError: ops: lm_head_loss: target code " + String(words[at]) + " at position "
                        + String(at) + " is outside [0, " + String(vocab) + ")" + tail)
        if any_ignored[u] != 0:
            masked = True
    _ = words^
    _ = first_bad^
    _ = any_ignored^
    return masked
