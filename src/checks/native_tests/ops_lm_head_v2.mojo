# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The executor op OPS_LM_HEAD_V2 (autograd/lm_head_v2_op.mojo, the chunked
LM head as one session op with its VJP) against the oracle
(training/checks/chunked_lm_head_oracle.mojo), word for word, on the host
column and on the device column.

Each case records `loss = lm_head_v2(hidden, weight, codes)` on a session of
the column's executor, runs the backward from the loss and compares the loss
word and every dHidden and dWeight word with the oracle's:

  0 rows 7, vocab 3 x 1024 + 1, width 17: three whole vocabulary panels and
    a one-token tail (the panel loop, the dHidden fold over panels and, under
    the arm, a merged pair plus a carried tail and an odd last leaf).
  1 rows 300, vocab 130, width 5: the mean-loss fold crosses its 256-row leaf
    (a second leaf and one tree level), the vocabulary ends inside a panel.
  2 the upstream factor: backward from `3 * loss`; every gradient word is
    `ftz(oracle word * 3)` (the op's own scale pass; at a loss root the
    factor is 1 and hides a dropped scale).
  3 torch's ignore_index: two rows, row 0's code -100 (ignored), row 1 a
    token: the loss is the oracle's loss of row 1 alone (the mean over the
    kept rows); then a code outside the vocabulary that is not -100 must be
    refused naming its value and position. A recording and an inference
    session must give that word and that refusal.

The op, its host arm and the oracle all run the GEMM-panel fold (the only
profile since 2026-11-20; the scalar serial profile is deleted), so the same
check decides it.

What a sabotage of the kernels changes here: a vocabulary or row fold out of
ascending order (cases 0 and 1: dHidden, dWeight or the denominator move), a
panel boundary that resets the maximum or the denominator (case 0), a loss
leaf boundary off by one or a tree level skipped (case 1), a dropped or
doubled upstream scale (case 2), an off-vocabulary code read as an index or
as a one-hot (case 3), and any difference between the device kernels and the
host arm (both columns compare with the one oracle).

The session uploads and downloads through its own doors; this file queues no
copy of its own.
"""
from autograd.lm_head_v2_op import OPS_LM_HEAD_V2
from autograd.ops_api import OpsSession
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.numerics import ftz, identical_mul
from training.checks.chunked_lm_head_oracle import chunked_lm_head_v2_oracle
from checks.native_tests.ops_higher_common import tensor, scale, values, gradient
from checks.native_tests.core_ops_common import uniform, dims2
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime OPS_LM_HEAD_V2_CASES = 4
# case 3: one whole panel and a tail inside the second
comptime OFF_VOCAB = 1024 + 77
comptime OFF_WIDTH = 9
comptime OFF_TOKEN = 1030


def _same(got: List[Float32], want: List[Float32], what: String) raises:
    require(len(got) == len(want), what + ": extent " + String(len(got)) + " vs " + String(len(want)))
    for i in range(len(got)):
        if got[i].to_bits() != want[i].to_bits():
            raise Error(what + ": at " + String(i) + " got bits " + String(got[i].to_bits())
                        + ", oracle bits " + String(want[i].to_bits()))


def _codes(targets: List[Int32]) -> List[Float32]:
    """The class codes as float values, the op's input convention."""
    var codes = List[Float32](length=len(targets), fill=0)
    for i in range(len(targets)):
        codes[i] = Float32(Int(targets[i]))
    return codes^


def _against_oracle[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], rows: Int, vocab: Int, width: Int, seed: Int, factor: Float32
) raises:
    """The recorded op and its backward against the oracle. `factor` 1 runs
    the backward from the loss; another factor from `factor * loss`."""
    var hidden = uniform(rows * width, seed, -1.0, 1.0)
    var weight = uniform(vocab * width, seed + 1, -0.5, 0.5)
    var targets = List[Int32](length=rows, fill=0)
    for row in range(rows):
        # spread over the vocabulary, the first and the last entry included
        targets[row] = Int32((row * 127) % vocab)
    targets[rows - 1] = Int32(vocab - 1)
    var codes = _codes(targets)
    var h = tensor(s, hidden, dims2(rows, width), True)
    var w = tensor(s, weight, dims2(vocab, width), True)
    var c = tensor(s, codes, dims2(rows, 1), False)
    var hs: List[Int] = [h, w, c]
    var loss = s.op(OPS_LM_HEAD_V2, hs, List[Int](), List[Float32]())
    var loss_word = values(s, loss, dims2(1, 1))
    var root = loss
    if factor != Float32(1.0):
        root = scale(s, loss, factor)
    s.backward(root, False)
    var d_hidden = gradient(s, h, dims2(rows, width))
    var d_weight = gradient(s, w, dims2(vocab, width))

    var want = chunked_lm_head_v2_oracle(hidden, weight, targets, rows, vocab, width)
    var want_loss = List[Float32](length=1, fill=want.loss)
    var want_dh = want.d_hidden.copy()
    var want_dw = want.d_weight.copy()
    if factor != Float32(1.0):
        for i in range(len(want_dh)):
            want_dh[i] = ftz(identical_mul(want_dh[i], factor))
        for i in range(len(want_dw)):
            want_dw[i] = ftz(identical_mul(want_dw[i], factor))
    var shape = "(" + String(rows) + ", " + String(vocab) + ", " + String(width) + ")"
    _same(loss_word, want_loss, "lm_head_v2 loss " + shape)
    _same(d_hidden, want_dh, "lm_head_v2 dHidden " + shape)
    _same(d_weight, want_dw, "lm_head_v2 dWeight " + shape)


def _off_hidden() -> List[Float32]:
    """Two rows: row 0 carries the ignored code, row 1 a token."""
    return uniform(2 * OFF_WIDTH, 41, -1.0, 1.0)


def _off_weight() -> List[Float32]:
    return uniform(OFF_VOCAB * OFF_WIDTH, 42, -0.5, 0.5)


def _off_vocabulary_want() raises -> List[Float32]:
    """torch's ignore_index (-100, given): row 0 trains nothing and the mean is over the kept row, so the
    loss is the oracle's loss of row 1 alone (its own denominator and target; the masked fold adds +0.0 for row 0
    and divides by the kept count 1)."""
    var hidden = _off_hidden()
    var weight = _off_weight()
    var row1 = List[Float32](length=OFF_WIDTH, fill=Float32(0))
    for k in range(OFF_WIDTH):  # small-loop(fixture)
        row1[k] = hidden[OFF_WIDTH + k]
    var targets = List[Int32](length=1, fill=Int32(OFF_TOKEN))
    var valid = chunked_lm_head_v2_oracle(row1, weight, targets, 1, OFF_VOCAB, OFF_WIDTH)
    return List[Float32](length=1, fill=valid.loss)


def _off_vocabulary[E: Exec & Movable & Deinitable](mut s: OpsSession[E], what: String) raises:
    var hidden = _off_hidden()
    var weight = _off_weight()
    var codes: List[Float32] = [Float32(-100.0), Float32(OFF_TOKEN)]
    var record = s.recording()
    var h = tensor(s, hidden, dims2(2, OFF_WIDTH), record)
    var w = tensor(s, weight, dims2(OFF_VOCAB, OFF_WIDTH), record)
    var c = tensor(s, codes, dims2(2, 1), False)
    var hs: List[Int] = [h, w, c]
    var given: List[Int] = [1, -100]  # ignore_index=-100 given: the masked form
    var loss = s.op(OPS_LM_HEAD_V2, hs, given, List[Float32]())
    _same(values(s, loss, dims2(1, 1)), _off_vocabulary_want(), "lm_head_v2 ignored code, " + what)
    # any other code outside the vocabulary is never read past the vocabulary; the session's next read-back (here
    # the loss value) refuses it by value and position (the deferred code check)
    var bad: List[Float32] = [Float32(OFF_TOKEN), Float32(OFF_VOCAB + 5)]
    var cb = tensor(s, bad, dims2(2, 1), False)
    var hb: List[Int] = [h, w, cb]
    var refused = False
    var lb = s.op(OPS_LM_HEAD_V2, hb, given, List[Float32]())
    try:
        _ = values(s, lb, dims2(1, 1))
    except e:
        var message = String(e)
        refused = True
        require(String(OFF_VOCAB + 5) in message and "position 1" in message,
                "lm_head_v2 off-vocabulary code: the refusal must name the code and its position, got '" + message
                + "', " + what)
    require(refused, "lm_head_v2: a code outside the vocabulary that is not ignore_index must raise, " + what)


def ops_lm_head_v2_records(which: Int, second: Bool) -> Bool:
    """Whether the case's session records: all but case 3's second session."""
    return not (which == 3 and second)


def run_ops_lm_head_v2_case[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], mut again: OpsSession[E], which: Int
) raises:
    if which == 0:
        _against_oracle(s, 7, 3 * 1024 + 1, 17, 11, Float32(1.0))
    elif which == 1:
        _against_oracle(s, 300, 130, 5, 21, Float32(1.0))
    elif which == 2:
        _against_oracle(s, 6, 1024 + 3, 8, 31, Float32(3.0))
    else:
        _off_vocabulary(s, "recording session")
        _off_vocabulary(again, "inference session")


# The host column: the cases across host cores, each on its own two host sessions. The device column: DeviceExec
# shares sequence_ctx() and its pool, so concurrent sessions would race that context's ownership (as in
# core_ops_session): the cases run one after another and each kernel keeps its own parallelism.
def test_lm_head_v2() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), ops_lm_head_v2_records(which, False))
            var again = OpsSession[HostExec](HostExec(), ops_lm_head_v2_records(which, True))
            try:
                run_ops_lm_head_v2_case(s, again, which)
            except error:
                s.close()
                again.close()
                raise error
            s.close()
            again.close()
        check_cases("lm_head_v2", OPS_LM_HEAD_V2_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), ops_lm_head_v2_records(which, False))
            var again = OpsSession[DeviceExec](DeviceExec(), ops_lm_head_v2_records(which, True))
            try:
                run_ops_lm_head_v2_case(s, again, which)
            except error:
                s.close()
                again.close()
                raise error
            s.close()
            again.close()
        check_cases_serial("lm_head_v2", OPS_LM_HEAD_V2_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
