# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence-expansion neural RUN half (`sequence/xseq_neural_run.mojo`),
reached without Python (lane doorsplit-cnn-xseq, 2026-11-11). One case per
RUN function group: literal words, the estimators' own refusal texts, and the
descriptor calls against a fake entry that checks each envelope and answers
with words the case can read back. The compiled model entries themselves are
not called here.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from std.math import nan
from checks.native_tests.testsuite_cases import check_cases, require
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_call_output import NativeCallWorkspace
from sequence.neural_model_dispatch import (
    RNN_FIT, RNN_PREDICT, MLP_FIT, MLP_PREDICT, MODEL_ARGMAX, MODEL_MIN, MODEL_THRESHOLD, MODEL_UNIFORM,
)
from sequence.mlp_progress import MLPProgress
from sequence.xseq_steps import (  # moved there unchanged (lane split-build round 2)
    XseqRunF32P, xseq_run_shape_text, xseq_run_size, xseq_run_as_f32_check, xseq_run_class_counts,
)
from core.member_abi import MemberMatrix, MEMBER_I32
from core.member_sequence_steps import sequence_step_labels, sequence_step_codes
from sequence.xseq_neural_run import (
    XseqRnnFitRequest, XseqRnnPredictRequest, XseqMlpFitRequest, XseqMlpPredictRequest,
    XseqNeuralEntry, xseq_neural_run_call, xseq_run_uniform,
    xseq_run_argmax, xseq_run_threshold, xseq_run_curve_min, xseq_run_opt_sgd, xseq_run_opt_adam, xseq_run_opt_nadam,
    xseq_run_opt_lion, xseq_run_opt_rmsprop, xseq_run_opt_adagrad, xseq_run_rnn_cell, xseq_run_rnn_gates,
    xseq_run_rnn_rank_check, xseq_run_rnn_dims_check, xseq_run_rnn_param_count, xseq_run_rnn_bound,
    xseq_run_rnn_schedule, xseq_run_rnn_fit, xseq_run_rnn_layout, xseq_run_rnn_predict, xseq_run_mlp_scalars_check,
    xseq_run_mlp_hidden_check, xseq_run_mlp_out_name, xseq_run_mlp_sizes, xseq_run_mlp_param_count,
    xseq_run_mlp_glorot, xseq_run_mlp_fit, xseq_run_mlp_check_order, xseq_run_copy_f32, xseq_run_mlp_layers_check, xseq_run_mlp_layer_check,
    xseq_run_mlp_pack, xseq_run_mlp_output_check, xseq_run_mlp_predict,
    xseq_run_balanced_class_weights, xseq_run_lengths_check,
)

from sequence.ops import recurrent_step_padded

comptime XSEQ_NEURAL_RUN_CASES = 19


def _refuses(problem: Error, text: String) raises:
    require(String(problem) == text, "refusal text: got '" + String(problem) + "', expected '" + text + "'")


def fake_entry(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
               result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """A model descriptor entry stand-in: checks each operation's envelope
    and answers with words the cases read back."""
    try:
        var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
        var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
        var word = operation * 1000000 + na * 10000 + np * 100 + nf
        if operation == MODEL_UNIFORM:
            require(na == 1 and np == 4 and nf == 2, "uniform envelope")
            # the stream counter lands in the first drawn word
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[0])[] = Float32(p[3])
        elif operation == MODEL_ARGMAX:
            require(na == 2 and np == 2 and nf == 0, "argmax envelope")
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[1])[] = Int64(p[0] * 10 + p[1])
        elif operation == MODEL_THRESHOLD:
            require(na == 2 and np == 1 and nf == 0, "threshold envelope")
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[1])[] = Int64(p[0] + 100)
        elif operation == MODEL_MIN:
            require(na == 2 and np == 1 and nf == 0, "minimum envelope")
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[1])[] = 2.5
        elif operation == RNN_FIT:
            require(na == 5 and np == 15 and nf == 6, "rnn fit envelope")
        elif operation == RNN_PREDICT:
            require((na == 4 or na == 7) and np == 10 and nf == 0, "rnn predict envelope")
            word = 0 if p[8] == 0 else p[6] * p[4]   # chunk 0 answers a short count
        elif operation == MLP_FIT:
            require((na == 4 or na == 10) and nf == 8, "mlp fit envelope")
            if na == 10:
                require(a[4] == 96 and a[5] == 104 and a[6] == 112 and a[7] == 120 and
                        a[8] == 128 and a[9] == 136, "mlp incremental optimizer and shuffle buffers")
            word = p[10]                             # every epoch ran
        elif operation == MLP_PREDICT:
            require(na == 3 or na == 6, "mlp predict envelope")
            word = p[0] * p[2]
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def _fake() -> XseqNeuralEntry:
    """The fake entry with no retained workspace (a private one per call)."""
    return XseqNeuralEntry(fake_entry, 0)


def run_case(unit: Int) raises:
    if unit == 0:
        require(xseq_run_shape_text(List[Int]()) == "()" and xseq_run_shape_text([5]) == "(5,)"
                and xseq_run_shape_text([2, 3]) == "(2, 3)", "shape text")
        require(xseq_run_size([2, 3, 4]) == 24 and xseq_run_size(List[Int]()) == 1, "size words")
    elif unit == 1:
        xseq_run_as_f32_check([3, 2], 2, "X")
        xseq_run_as_f32_check([4], 0, "y")
        try:
            xseq_run_as_f32_check([4], 2, "X")
            require(False, "rank-one X accepted")
        except problem:
            _refuses(problem, "mojolearn: X must be 2-D, got 1-D shape (4,). Reshape your data either using "
                     + "array.reshape(-1, 1) if your data has a single feature or array.reshape(1, -1) if it "
                     + "contains a single sample.")
        try:
            xseq_run_as_f32_check([3, 0], 2, "X")
            require(False, "featureless X accepted")
        except problem:
            _refuses(problem, "mojolearn: X is empty, shape (3, 0): Found array with 0 feature(s) (shape=(3, 0)) "
                     + "while a minimum of 1 is required.")
        try:
            xseq_run_as_f32_check([0], 0, "y")
            require(False, "empty y accepted")
        except problem:
            _refuses(problem, "mojolearn: y is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) "
                     + "while a minimum of 1 is required.")
    elif unit == 2:
        var words = List[Float32](length=4, fill=-1.0)
        var address = Int(words.unsafe_ptr())
        require(xseq_run_uniform(_fake(), address, 3, UInt64(7), 5, -1.0, 1.0) == 8, "uniform counter")
        require(words[0] == 5.0, "uniform draws at the stream counter")
        require(xseq_run_uniform(_fake(), address + 4, 0, UInt64(7), 8, -1.0, 1.0) == 8 and words[1] == -1.0,
                "an empty draw makes no call")
        _ = words
    elif unit == 3:
        var codes = List[Int64](length=1, fill=-1)
        xseq_run_argmax(_fake(), 64, Int(codes.unsafe_ptr()), 0, 3)
        require(codes[0] == -1, "argmax of no rows makes no call")
        xseq_run_argmax(_fake(), 64, Int(codes.unsafe_ptr()), 2, 3)
        require(codes[0] == 23, "argmax words")
        xseq_run_threshold(_fake(), 64, Int(codes.unsafe_ptr()), 4)
        require(codes[0] == 104, "threshold words")
        _ = codes
    elif unit == 4:
        require(xseq_run_curve_min(_fake(), 64, 3) == 2.5, "curve minimum word")
        require(xseq_neural_run_call(_fake(), 3, [1, 2], [3], List[Float64]()) == 3020100, "entry envelope words")
        # A retained provider workspace is leased for the call and free again after it.
        var workspace = List[NativeCallWorkspace]()
        workspace.append(NativeCallWorkspace())
        var held = XseqNeuralEntry(fake_entry, Int(workspace.unsafe_ptr()))
        require(xseq_neural_run_call(held, 3, [1, 2], [3], List[Float64]()) == 3020100, "leased entry words")
        require(xseq_neural_run_call(held, 3, [1, 2], [3], List[Float64]()) == 3020100, "workspace reused")
        require(workspace[0].busy == 0, "workspace lease released")
        _ = workspace
    elif unit == 5:
        var sgd = xseq_run_opt_sgd(1, True, 0.9, 0.01, 0.0)
        require(sgd.kind == 1 and sgd.flags == 1 and len(sgd.floats) == 6 and sgd.floats[0] == 0.9
                and sgd.floats[3] == 0.01 and sgd.floats[4] == 0.0, "sgd slots")
        try:
            _ = xseq_run_opt_sgd(1, True, 0.0, 0.0, 0.0)
            require(False, "nesterov without momentum accepted")
        except problem:
            _refuses(problem, "sgd: nesterov needs momentum > 0 and dampening 0 (torch.optim.SGD)")
        var plain = xseq_run_opt_sgd(1, False, 0.0, 0.0, 0.5)
        require(plain.flags == 0 and plain.floats[4] == 0.5, "plain sgd slots")
    elif unit == 6:
        var adam = xseq_run_opt_adam("adamw", 2, 0.9, 0.999, 1e-8, 0.01)
        require(adam.flags == 0 and adam.floats[1] == 0.999 and adam.floats[2] == 1e-8, "adam slots")
        try:
            _ = xseq_run_opt_adam("adamax", 2, 1.0, 0.999, 1e-8, 0.0)
            require(False, "beta 1 accepted")
        except problem:
            _refuses(problem, "adamax: betas must lie in [0, 1)")
        try:
            _ = xseq_run_opt_nadam(3, 0.9, 0.999, 1e-8, 0.0, -0.1, False)
            require(False, "negative momentum decay accepted")
        except problem:
            _refuses(problem, "nadam: momentum_decay must be >= 0")
        var nadam = xseq_run_opt_nadam(3, 0.9, 0.999, 1e-8, 0.0, 0.004, True)
        require(nadam.flags == 1 and nadam.floats[4] == 0.004, "nadam slots")
        var lion = xseq_run_opt_lion(4, 0.9, 0.99, 0.1)
        require(lion.floats[2] == 0.0 and lion.floats[3] == 0.1, "lion slots")
        var rms = xseq_run_opt_rmsprop(5, True, 0.99, 1e-8, 0.0, 0.5)
        require(rms.flags == 1 and rms.floats[0] == 0.0 and rms.floats[1] == 0.99 and rms.floats[4] == 0.5,
                "rmsprop slots")
        var ada = xseq_run_opt_adagrad(6, 0.1, 1e-10, 0.0, 0.25)
        require(ada.floats[0] == 0.1 and ada.floats[1] == 0.0 and ada.floats[5] == 0.25, "adagrad slots")
    elif unit == 7:
        require(xseq_run_rnn_cell("rnn", True, False) == 0 and xseq_run_rnn_cell("rnn", False, True) == 1
                and xseq_run_rnn_cell("lstm", False, False) == 2 and xseq_run_rnn_cell("gru", False, False) == 3,
                "cell codes")
        try:
            _ = xseq_run_rnn_cell("rnn", False, False)
            require(False, "unknown nonlinearity accepted")
        except problem:
            _refuses(problem, "nonlinearity must be 'tanh' or 'relu' (nn.RNN)")
        require(xseq_run_rnn_gates(2) == 4 and xseq_run_rnn_gates(3) == 3 and xseq_run_rnn_gates(0) == 1, "gates")
        try:
            xseq_run_rnn_rank_check(2)
            require(False, "rank-two X accepted")
        except problem:
            _refuses(problem, "ValueError: X must be 3-D: (n_samples, n_timesteps, n_features)")
        try:
            xseq_run_rnn_dims_check(2, 0)
            require(False, "no time steps accepted")
        except problem:
            _refuses(problem, "ValueError: X needs at least one sample and one time step")
    elif unit == 8:
        # one LSTM layer, D 3, H 2, O 1: 4*2*3 + 4*2*2 + 2*4*2, then 1*2 + 1
        require(xseq_run_rnn_param_count(4, 3, 2, 1, 1) == 24 + 16 + 16 + 3, "recurrent parameter count")
        require(xseq_run_rnn_bound(4.0) == 0.5, "recurrent init bound")
        var schedule = xseq_run_rnn_schedule(4, 10, 3)
        require(schedule.batch == 4 and schedule.steps == 9, "minibatch schedule")
        require(xseq_run_rnn_schedule(0, 10, 1).batch == 1 and xseq_run_rnn_schedule(50, 10, 1).steps == 1,
                "batch clipped to [1, n]")
        try:
            _ = xseq_run_rnn_schedule(1, 2147483647, 1)
            require(False, "too many epoch rows accepted")
        except problem:
            _refuses(problem, "max_epochs * n_samples must be below 2^31 - 1, got 1 * 2147483647")
    elif unit == 9:
        var optimizer = xseq_run_opt_adam("adam", 2, 0.9, 0.999, 1e-8, 0.0)
        var request = XseqRnnFitRequest(2, 3, 2, 1, 1, 0, 4, 5, 2, 2, True, UInt64(0x100000002))
        xseq_run_rnn_fit(_fake(), request, optimizer, 64, 72, 80, 88, 96)
    elif unit == 10:
        var ints: List[Int] = [2, 3, 2, 1, 1]
        require(xseq_run_rnn_layout(ints, 59) == 59, "recurrent layout")
        try:
            _ = xseq_run_rnn_layout(ints, 58)
            require(False, "wrong params_ size accepted")
        except problem:
            _refuses(problem, "ValueError: recurrent params_ size differs from the fitted network layout")
        xseq_run_rnn_predict(_fake(), XseqRnnPredictRequest(ints.copy(), 59, 0, 4, 5, 64, False, 0, 0),
                             64, 72, 80, 88)
        xseq_run_rnn_predict(_fake(), XseqRnnPredictRequest(ints.copy(), 59, 0, 4, 5, 64, True, 4096, 7),
                             64, 72, 80, 88)
        try:
            xseq_run_rnn_predict(_fake(), XseqRnnPredictRequest(ints.copy(), 59, 0, 4, 5, 0, False, 0, 0),
                                 64, 72, 80, 88)
            require(False, "short recurrent result accepted")
        except problem:
            _refuses(problem, "RuntimeError: recurrent prediction returned an invalid result count")
    elif unit == 11:
        xseq_run_mlp_scalars_check(0.001, 1.0, 0.0)
        try:
            xseq_run_mlp_scalars_check(0.001, 0.0, 0.0)
            require(False, "max_iter 0 accepted")
        except problem:
            _refuses(problem, "learning_rate_init > 0, max_iter >= 1 and alpha >= 0 are required")
        xseq_run_mlp_hidden_check([3, 1])
        try:
            xseq_run_mlp_hidden_check([3, 0])
            require(False, "empty hidden layer accepted")
        except problem:
            _refuses(problem, "hidden_layer_sizes must be > 0")
        require(xseq_run_mlp_out_name(0) == "identity" and xseq_run_mlp_out_name(1) == "logistic"
                and xseq_run_mlp_out_name(2) == "tanh" and xseq_run_mlp_out_name(3) == "relu"
                and xseq_run_mlp_out_name(4) == "softmax", "output activation names")
        var sizes = xseq_run_mlp_sizes(2, [3], 1)
        require(len(sizes) == 3 and sizes[0] == 2 and sizes[1] == 3 and sizes[2] == 1, "layer widths")
        require(xseq_run_mlp_param_count(sizes) == 13, "packed parameter count")
    elif unit == 12:
        var block = List[Float32](length=13, fill=-1.0)
        var counter = xseq_run_mlp_glorot(_fake(), Int(block.unsafe_ptr()), [2, 3, 1], False, UInt64(9), 0)
        require(counter == 13, "stream counter after the draws")
        require(block[0] == 0.0 and block[6] == 6.0 and block[9] == 9.0 and block[12] == 12.0 and block[1] == -1.0,
                "w then b of each layer, in layout order")
        _ = block
    elif unit == 13:
        var request = XseqMlpFitRequest(4, 2, 1, 3, 0, 0, 0, 0, True, 2, 7, False, 11, 10, [3], 0)
        var floats = List[Float64](length=8, fill=0.0)
        require(xseq_run_mlp_fit(_fake(), request, floats, 64, 72, 80, 88) == 7, "epochs run")
        require(xseq_run_mlp_fit(_fake(), request, floats, 64, 72, 80, 88, 96, 104, 112, 120, 128,
                                 136) == 7, "partial fit descriptor")
    elif unit == 14:
        var src: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
        var dst = List[Float32](length=5, fill=0.0)
        xseq_run_copy_f32(Int(dst.unsafe_ptr()), Int(src.unsafe_ptr()) + 4, 2)
        require(dst[0] == 2.0 and dst[1] == 3.0 and dst[2] == 0.0, "word copy")
        var w: List[Float32] = [7.0, 8.0]
        var bias: List[Float32] = [9.0]
        var packed = List[Float32](length=3, fill=0.0)
        xseq_run_mlp_pack(Int(packed.unsafe_ptr()), [Int(w.unsafe_ptr())], [2], [Int(bias.unsafe_ptr())], [1])
        require(packed[0] == 7.0 and packed[1] == 8.0 and packed[2] == 9.0, "w then b packing")
        _ = src
        _ = dst
        _ = w
        _ = bias
        _ = packed
        try:
            xseq_run_mlp_layers_check(2, 1)
            require(False, "unmatched layer lists accepted")
        except problem:
            _refuses(problem, "ValueError: MLP fitted weights require matching nonempty layer lists")
        xseq_run_mlp_layer_check([2, 3], [3], 2)
        try:
            xseq_run_mlp_layer_check([2, 3], [3, 1], 2)
            require(False, "matrix bias accepted")
        except problem:
            _refuses(problem, "ValueError: MLP weights must be matrices and biases must be vectors")
        try:
            xseq_run_mlp_layer_check([2, 3], [3], 4)
            require(False, "broken layout accepted")
        except problem:
            _refuses(problem, "ValueError: MLP fitted parameter shapes do not match the layer layout")
    elif unit == 17:
        # lane rnn-review-fixes, P1-a: the class histogram checks each length before it bounds a read. Three
        # sequences of 4 steps, every code 0, then one guard word holding class 1 right after the last sequence:
        # a length of 5 on the last row would count that word.
        var codes: List[Float32] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        var ok: List[Float32] = [4.0, 2.0, 1.0]
        var counts = xseq_run_class_counts[DType.float32](Int(codes.unsafe_ptr()), 3, 4, Int(ok.unsafe_ptr()), 2)
        require(counts[0] == 7 and counts[1] == 0, "valid-step class counts")
        # four bad length rows of three: too long on the last row, zero, fractional, negative
        var bad: List[Float32] = [4.0, 4.0, 5.0, 4.0, 0.0, 4.0, 4.0, 2.5, 4.0, -1.0, 4.0, 4.0]
        for b in range(4):  # small-loop(refusal cases)
            var lengths = Int(bad.unsafe_ptr() + b * 3)
            try:
                _ = xseq_run_class_counts[DType.float32](Int(codes.unsafe_ptr()), 3, 4, lengths, 2)
                require(False, "a bad length reached the class histogram")
            except problem:
                _refuses(problem, "ValueError: fit: every length must be a whole number from 1 to the sequence "
                         + "length 4")
            try:
                _ = xseq_run_balanced_class_weights(Int(codes.unsafe_ptr()), 3, 4, lengths, 2)
                require(False, "a bad length reached the balanced class weights")
            except problem:
                _refuses(problem, "ValueError: fit: every length must be a whole number from 1 to the sequence "
                         + "length 4")
            try:
                xseq_run_lengths_check(lengths, 3, 4, "fit")
                require(False, "the admission accepted a bad length")
            except problem:
                _refuses(problem, "ValueError: fit: every length must be a whole number from 1 to the sequence "
                         + "length 4")
        var nan_row: List[Float32] = [4.0, 4.0, 4.0]
        nan_row[1] = nan[DType.float32]()
        try:
            xseq_run_lengths_check(Int(nan_row.unsafe_ptr()), 3, 4, "fit")
            require(False, "the admission accepted a non-finite length")
        except problem:
            _refuses(problem, "ValueError: fit: every length must be a whole number from 1 to the sequence length 4")
        require(not recurrent_step_padded(16777219, 16777220.0), "the last valid step was rounded into padding")
        require(recurrent_step_padded(16777220, 16777220.0), "the first padded step was admitted")
        var wide: List[Float32] = [16777220.0]
        try:
            xseq_run_lengths_check(Int(wide.unsafe_ptr()), 1, 16777219, "fit")
            require(False, "a rounded-up float32 bound admitted an extra step")
        except problem:
            _refuses(problem, "ValueError: fit: every length must be a whole number from 1 to the sequence length 16777219")
        xseq_run_lengths_check(Int(wide.unsafe_ptr()), 1, 16777220, "fit")
        _ = wide^
        xseq_run_lengths_check(Int(ok.unsafe_ptr()), 3, 4, "fit")
        var both: List[Float32] = [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        var weights = xseq_run_balanced_class_weights(Int(both.unsafe_ptr()), 3, 4, Int(ok.unsafe_ptr()), 2)
        # valid steps: row 0 [0 1 0 1], row 1 [1 1], row 2 [0]: three 0s and four 1s of 7
        require(weights[0] == 7.0 / 6.0 and weights[1] == 7.0 / 8.0, "balanced weights over valid steps")
        _ = codes^
        _ = ok^
        _ = both^
        _ = nan_row^
        _ = bad^
    elif unit == 18:
        # lane rnn-review-fixes, P1-b, now the core's (core/member_sequence_steps.mojo): a label at a padded step is
        # never read, so it is no class, and every padded step's code is 0. Two sequences of 3 steps, lengths 2 and 3;
        # the label 9 sits only at (0, 2), a padded step.
        var codes: List[Int32] = [1, 0, 2, 0, 1, 1]
        var lengths: List[Float32] = [2.0, 3.0]
        var seen = xseq_run_class_counts[DType.int32](Int(codes.unsafe_ptr()), 2, 3, Int(lengths.unsafe_ptr()), 3)
        require(seen[0] == 2 and seen[1] == 3 and seen[2] == 0, "valid-step label counts")
        var rows: List[Int32] = [5, 7, 9, 7, 5, 5]  # (2, 3) row-major
        var cols: List[Int32] = [5, 7, 7, 5, 9, 5]  # the same (2, 3) column-major
        var starts = List[Int]()
        var held = List[UInt8]()
        var view = sequence_step_labels(MemberMatrix(Int(rows.unsafe_ptr()), 2, 3, MEMBER_I32), 2, 3,
                                        Int(lengths.unsafe_ptr()), 2, String("fit"), starts, held)
        var vp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view.data)
        require(view.rows == 5 and view.cols == 1 and vp[0] == 5 and vp[1] == 7 and vp[2] == 7 and vp[3] == 5
                and vp[4] == 5, "the valid steps' labels, row-major: the padded 9 not read")
        require(len(starts) == 3 and starts[1] == 2 and starts[2] == 5, "each sequence's first valid position")
        var held_c = List[UInt8]()
        var view_c = sequence_step_labels(MemberMatrix(Int(cols.unsafe_ptr()), 2, 3, MEMBER_I32 | 256), 2, 3,
                                          Int(lengths.unsafe_ptr()), 2, String("fit"), starts, held_c)
        var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view_c.data)
        require(view_c.rows == 5 and view_c.dtype == MEMBER_I32 and cp[0] == 5 and cp[1] == 7 and cp[2] == 7
                and cp[3] == 5 and cp[4] == 5, "the valid steps' labels, column-major")
        # the codes of those five labels laid out 2 x 3, 0 at the padded step
        var five: List[Int32] = [1, 0, 0, 1, 1]
        sequence_step_codes(five, 2, 3, starts, String(""))
        require(len(five) == 6 and five[0] == 1 and five[1] == 0 and five[2] == 0 and five[3] == 0 and five[4] == 1
                and five[5] == 1, "valid steps laid out, padded steps code 0")
        # a validation target's label the fit did not see, at a valid step: refused in words
        var unseen: List[Int32] = [1, -1, 0, 1, 1]
        try:
            sequence_step_codes(unseen, 2, 3, starts, String("y"))
            require(False, "an unseen label at a valid step was admitted")
        except problem:
            _refuses(problem, "ValueError: y holds a label which is not one of the fitted classes")
        # every step valid, row-major: a view of the caller's words, no copy, no layout pass
        var plain_starts = List[Int]()
        var plain_held = List[UInt8]()
        var plain = sequence_step_labels(MemberMatrix(Int(rows.unsafe_ptr()), 2, 3, MEMBER_I32), 2, 3, 0, 0,
                                         String("fit"), plain_starts, plain_held)
        require(plain.data == Int(rows.unsafe_ptr()) and plain.rows == 6 and len(plain_starts) == 0,
                "every step valid: the labels read in place")
        # a y of another shape and a bad length, refused in the recurrent fit's words
        try:
            _ = sequence_step_labels(MemberMatrix(Int(rows.unsafe_ptr()), 3, 2, MEMBER_I32), 2, 3, 0, 0,
                                     String("fit"), plain_starts, plain_held)
            require(False, "a (3, 2) y of a 2 x 3 fit was admitted")
        except problem:
            _refuses(problem, "ValueError: y must have shape (n_samples, n_timesteps): one label per step")
        var long: List[Float32] = [2.0, 4.0]
        try:
            _ = sequence_step_labels(MemberMatrix(Int(rows.unsafe_ptr()), 2, 3, MEMBER_I32), 2, 3,
                                     Int(long.unsafe_ptr()), 2, String("fit"), plain_starts, plain_held)
            require(False, "a length past the steps was admitted")
        except problem:
            _refuses(problem, "ValueError: fit: every length must be a whole number from 1 to the sequence length 3")
        _ = codes^
        _ = lengths^
        _ = rows^
        _ = cols^
        _ = held^
        _ = held_c^
        _ = long^
    else:
        xseq_run_mlp_output_check(2, 2)
        try:
            xseq_run_mlp_output_check(2, 3)
            require(False, "output width mismatch accepted")
        except problem:
            _refuses(problem, "ValueError: MLP output weights differ from n_outputs_")
        xseq_run_mlp_predict(_fake(), XseqMlpPredictRequest(5, 2, 3, 3, 4, [4], False, 3, 31, 0, 0), 64, 72, 80)
        xseq_run_mlp_predict(_fake(), XseqMlpPredictRequest(5, 2, 3, 3, 4, [4], False, 3, 31, 4096, 7), 64, 72, 80)
        try:
            xseq_run_mlp_predict(_fake(), XseqMlpPredictRequest(5, 2, 1, 3, 1, [4], True, 2, 31, 0, 0), 64, 72, 80)
            require(False, "one-column probability accepted")
        except problem:
            _refuses(problem, "RuntimeError: mlp_predict: this binding predates the two-column probability; rebuild it")


def test_saved_mlp_shuffle_order_requires_every_row_once() raises:
    var order: List[Float32] = [2.0, 0.0, 1.0]
    var address = Int(order.unsafe_ptr())
    xseq_run_mlp_check_order(address, len(order))
    order[2] = 2.0
    try:
        xseq_run_mlp_check_order(address, len(order))
        require(False, "duplicate training row accepted")
    except problem:
        _refuses(problem, "ValueError: duplicate row index in saved MLP shuffle order")
    _ = order^


def test_saved_mlp_counters_leave_room_for_the_next_schedule_step() raises:
    var progress = MLPProgress(2, 6, 1, 4, 4, 0.125, 0.5, 0.75, 1.0)
    progress.check_resume(4, 2, 6, 2)
    progress.samples = Int64(Int.MAX - 4)
    try:
        progress.check_resume(4, 2, Int(progress.samples), 2)
        require(False, "overflowing invscaling denominator admitted")
    except problem:
        _refuses(problem, "ValueError: invalid MLP optimizer checkpoint counters")


def test_cases() raises:
    check_cases("run_case", XSEQ_NEURAL_RUN_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
