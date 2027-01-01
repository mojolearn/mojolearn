# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE LAUNCH A RUN OF TENSORS WRITES THE WORDS A LAUNCH A TENSOR WRITES (lane w1401; src/sequence/opt_resident.mojo
OPT_DEV_RUNS): `opt_resident_step_dev` on a model of 40 parameter tensors, stepped three times, two ways.

  A   the 40 tensors, and their 40 gradients, lie one behind another (slices of one device array each, given in order):
      they are ONE RUN, and a step is one `op_opt` launch over all their words
  B   the same words in a second pair of device arrays, the slices given LAST FIRST: no tensor begins where the one before
      it ends, so every tensor is a run of its own and a step is 40 launches, the form every step had before

Every parameter word of A is compared with the word of B, bit for bit; and most words must have MOVED from the start
(a step that updates nothing would agree with itself). Four optimizers: Adam (two moment slots, the step's scalars),
SGD with momentum (one slot, whose first step is another statement than its later ones), and RAdam and Adadelta, whose launch is
another kernel's (`nn_opt2_launch`).

A build with -D MOJOLEARN_OPT_TABLE=1 steps B's 40 runs of Adam and of SGD in one launch over a table (sequence/opt_table.mojo):
the same comparison then judges the table.

WHAT A FAULT CHANGES: a run's launch that covers its first tensor alone leaves the other 39 tensors of A where they
began (arm w1401-run-first-tensor-only); a run joined on the parameters' addresses alone would step B's gradients of
another tensor (they are reversed with the parameters here, so it cannot show: the join tests both, and the arm drops
neither).

NOT ON APPLE: OPT_DEV_RUNS is not compiled there (a Metal launch reads through one buffer), and a handle over an
address inside another handle's buffer (`seq_tensor_adopt`) is CUDA's and ROCm's form; the test answers at once.
Light: 679 words, three steps, twice. Serial: one device queue."""
from std.testing import TestSuite
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.native_tests.core_ops_common import uniform
from checks.native_tests.testsuite_base import require
from autograd.nn_optim import NN_OPT_ADADELTA, NN_OPT_RADAM
from sequence.ops import OPT_ADAM, OPT_SGD
from sequence.opt_resident import opt_resident_close, opt_resident_open, opt_resident_step_dev
from sequence.seq_tensor import (
    seq_tensor_adopt, seq_tensor_alloc, seq_tensor_disown, seq_tensor_download, seq_tensor_free, seq_tensor_ptr,
    seq_tensor_upload,
)

comptime _TENSORS = 40
comptime _STEPS = 3


def _sizes() -> List[Int]:
    """40 sizes between 3 and 31, 679 words together: none a round number of a device allocator's."""
    var sizes = List[Int](capacity=_TENSORS)
    for j in range(_TENSORS):  # small-loop(the model's tensors)
        sizes.append(3 + (j * 7) % 29)
    return sizes^


def _stepped[OPT2: Bool](kind: Int, fp: List[Float64], start: List[Float32], slopes: List[Float32], sizes: List[Int],
             last_first: Bool) raises -> List[Float32]:
    """The parameters after _STEPS steps of optimizer `kind` from `start` with the gradients `slopes`, the tensors given
    in order (one run) or last first (a run each)."""
    var n = len(start)
    var params = seq_tensor_alloc(n, False)
    var grads = seq_tensor_alloc(n, False)
    var views = List[Int]()
    var handle = -1
    var answer = List[Float32](length=n, fill=Float32(0))
    try:
        _ = seq_tensor_upload(params, Int(start.unsafe_ptr()), n)
        _ = seq_tensor_upload(grads, Int(slopes.unsafe_ptr()), n)
        var p_at = Int(seq_tensor_ptr(params, n, "params"))
        var g_at = Int(seq_tensor_ptr(grads, n, "grads"))
        # each tensor's slice of the two arrays as a handle of its own, in the order they lie
        var starts = List[Int](capacity=_TENSORS)
        var at = 0
        for j in range(_TENSORS):  # small-loop(the model's tensors)
            starts.append(at)
            at += sizes[j]
        var p_views = List[Int](capacity=_TENSORS)
        var g_views = List[Int](capacity=_TENSORS)
        for j in range(_TENSORS):  # small-loop(the model's tensors: two handles each, nothing copied)
            var pv = seq_tensor_adopt(p_at + 4 * starts[j], sizes[j])
            views.append(pv)
            p_views.append(pv)
            var gv = seq_tensor_adopt(g_at + 4 * starts[j], sizes[j])
            views.append(gv)
            g_views.append(gv)
        # the step's lists: the parameters, then the gradients, then the scalars' address; the sizes in the same order
        var scalars = List[Float32](length=3, fill=Float32(0))
        var handles = List[Int](capacity=2 * _TENSORS + 1)
        var given = List[Int](capacity=_TENSORS)
        for i in range(_TENSORS):  # small-loop(the model's tensors)
            handles.append(p_views[(_TENSORS - 1 - i) if last_first else i])
        for i in range(_TENSORS):  # small-loop(the model's tensors)
            handles.append(g_views[(_TENSORS - 1 - i) if last_first else i])
        for i in range(_TENSORS):  # small-loop(the model's tensors)
            given.append(sizes[(_TENSORS - 1 - i) if last_first else i])
        handles.append(Int(scalars.unsafe_ptr()))
        handle = opt_resident_open[OPT2]([n, kind, 0], fp)[0]
        for t in range(1, _STEPS + 1):  # driver-loop: over the steps
            var ip: List[Int] = [_TENSORS, kind, 0, t, t - 1]
            ip.extend(given.copy())
            require(opt_resident_step_dev[False, OPT2](handle, handles, ip, fp) == n, "the step answers the handle's words")
        _ = seq_tensor_download(params, Int(answer.unsafe_ptr()), n)
        _ = len(scalars)  # (read and written through its address by every step)
    except problem:
        _release(views, params, grads, handle)
        raise problem^
    _release(views, params, grads, handle)
    _ = len(start)
    _ = len(slopes)
    return answer^


def _release(views: List[Int], params: Int, grads: Int, handle: Int):
    """Everything one way of the check opened, on every path out; never raises (the error that brought it here stands)."""
    try:
        seq_tensor_disown(views)
        _ = seq_tensor_free(params)
        _ = seq_tensor_free(grads)
        if handle >= 0:
            _ = opt_resident_close(handle)
    except:
        pass


def _both_ways[OPT2: Bool = False](kind: Int, fp: List[Float64], what: String) raises:
    var sizes = _sizes()
    var n = 0
    for j in range(_TENSORS):  # small-loop(the model's tensors)
        n += sizes[j]
    var start = uniform(n, 1401, -1.0, 1.0)
    var slopes = uniform(n, 1402, -0.5, 0.5)
    var one_run = _stepped[OPT2](kind, fp, start, slopes, sizes, False)
    var a_run_each = _stepped[OPT2](kind, fp, start, slopes, sizes, True)
    var moved = 0
    for e in range(n):  # small-loop(the model's 679 words, compared on the host after the two downloads)
        require(one_run[e].to_bits() == a_run_each[e].to_bits(),
                what + ": word " + String(e) + " of the parameters differs between one launch for the run ("
                + String(one_run[e]) + ") and a launch a tensor (" + String(a_run_each[e]) + ")")
        if one_run[e].to_bits() != start[e].to_bits():
            moved += 1
    require(2 * moved > n, what + ": " + String(n - moved) + " of " + String(n) + " parameter words did not move in "
            + String(_STEPS) + " steps")


def test_one_launch_a_run_is_a_launch_a_tensor() raises:
    comptime if TARGET_HAS_APPLE_GPU:
        return  # (module note, NOT ON APPLE)
    # Adam: lr, beta1, beta2, eps, weight_decay, f7
    var adam: List[Float64] = [0.01, 0.9, 0.999, 0.00000001, 0.0, 0.0]
    _both_ways(OPT_ADAM, adam, "Adam")
    # SGD: lr, momentum, -, -, weight_decay, dampening
    var sgd: List[Float64] = [0.01, 0.9, 0.0, 0.0, 0.0, 0.0]
    _both_ways(OPT_SGD, sgd, "SGD with momentum")
    # RAdam: lr, beta1, beta2, eps, weight_decay, -
    _both_ways[True](NN_OPT_RADAM, adam, "RAdam")
    # Adadelta: lr, -, rho, eps, weight_decay, -
    var adadelta: List[Float64] = [1.0, 0.0, 0.9, 0.000001, 0.0, 0.0]
    _both_ways[True](NN_OPT_ADADELTA, adadelta, "Adadelta")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
