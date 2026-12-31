# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A checkpointed segment's FIRST pass keeps no word of an activation (lanes w1200b and w1218; autograd/tape.mojo
`forward_only`, the step record's STEP_RECOMPUTE decision; the word: autograd/kept_ops.mojo, an experiment behind
-D MOJOLEARN_NEURAL_KEEP_INTERMEDIATE=1, default off).

The graph, on x = (0, 0), a tensor that takes a gradient:
  u = silu(x); v = checkpoint(a segment holding one silu)(u); s = sum(v); one backward.
By hand: silu(0) = 0, so u = v = (0, 0) and s = 0; silu'(0) = 1/2, so ds/dx = 1/2 * 1/2 = (0.25, 0.25), exact in float32.

The launches of the whole (forward and backward), COUNTED, in whichever build this is:
  with the define      the keeping forward (OP_KEPT_SILU_FWD) twice: the outer silu, and the segment's RECOMPUTE in the
                       backward, whose graph is differentiated at once; the plain forward (OP_IMP_UNARY_FWD) once: the
                       segment's first pass on the scratch tape, a graph that is dropped (recorded only to learn which
                       operands the output reaches). Without `forward_only` at the door that pass would keep a word
                       nobody reads: three keeping forwards and no plain one.
  without the define   no keeping forward; the plain forward three times.
The value and the gradient are the same words in both.

The fault arm: autograd/sabotage/w1218_first_pass_keeps_its_word.patch (the door's `forward_only` removed): with the
define the counts are 3 and 0.
"""
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.ops_api import OpsSession
from autograd.nn_ckpt_frontend import checkpoint_session
from autograd.import_ops import OP_IMP_UNARY_FWD
from autograd.kept_ops import KEEP_INTERMEDIATE, OP_KEPT_SILU_FWD
from checks.native_tests.ops_higher_common import tensor, op1, total, values, gradient, same_words
from checks.native_tests.core_ops_common import dims2
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, CPU_COLUMN_BUILD, require

comptime _SILU = 51


def run_kept_checkpoint[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var zeros: List[Float32] = [0.0, 0.0]
    # the segment: one silu of its one input
    var cx = tensor(c, zeros, dims2(1, 2))
    var cy = op1(c, _SILU, cx)
    var seg_ins: List[Int] = [cx]
    var seg_outs: List[Int] = [cy]
    var seg = c.program(c.capture(seg_ins, seg_outs))
    s.reset()
    var x = tensor(s, zeros, dims2(1, 2), True)
    s.ex.execution_profile_begin()
    var u = op1(s, _SILU, x)
    var ins: List[Int] = [u]
    var got = checkpoint_session(s, seg, ins, List[Int](), 0, True)
    var y = total(s, got[0])
    s.backward(y, False)
    var counted = s.ex.execution_profile_end()
    var kept = 0
    var plain = 0
    for k in range(len(counted.ops)):  # small-loop(the profile's operation codes)
        if counted.ops[k] == OP_KEPT_SILU_FWD:
            kept = counted.calls[k]
        if counted.ops[k] == OP_IMP_UNARY_FWD:
            plain = counted.calls[k]
    var want_kept = 2 if KEEP_INTERMEDIATE else 0
    var want_plain = 1 if KEEP_INTERMEDIATE else 3
    require(kept == want_kept, "kept word, checkpoint: " + String(kept) + " keeping forwards, expected "
            + String(want_kept) + (" (built with the define)" if KEEP_INTERMEDIATE else " (built without the define)"))
    require(plain == want_plain, "kept word, checkpoint: " + String(plain) + " plain forwards, expected "
            + String(want_plain))
    var quarter: List[Float32] = [0.25, 0.25]
    same_words(values(s, got[0], dims2(1, 2)), zeros, "kept word, checkpoint: the segment's value")
    same_words(gradient(s, x, dims2(1, 2)), quarter, "kept word, checkpoint: ds/dx")


# One case: the host column on its own host sessions; the device column on the one device context.
def test_kept_word_checkpoint() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var c = OpsSession[HostExec](HostExec(), False)
            var s = OpsSession[HostExec](HostExec(), True)
            try:
                run_kept_checkpoint(c, s)
            except error:
                c.close()
                s.close()
                raise error
            c.close()
            s.close()
        check_cases("kept_word_checkpoint", 1, host_case)
    else:
        def device_case(which: Int) raises:
            var c = OpsSession[DeviceExec](DeviceExec(), False)
            var s = OpsSession[DeviceExec](DeviceExec(), True)
            try:
                run_kept_checkpoint(c, s)
            except error:
                c.close()
                s.close()
                raise error
            c.close()
            s.close()
        check_cases_serial("kept_word_checkpoint", 1, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
