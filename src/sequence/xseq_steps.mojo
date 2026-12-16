# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence estimators' shape refusals and per-step word helpers (moved unchanged from
sequence/xseq_neural_run.mojo by lane split-build round 2, 2026-12-08), in a module with no model code: the core's host
door and admission (core/member_host_surface.mojo, core/member_sequence_steps.mojo) call them once per public call,
so the split C library's front compiles them without the recurrent and MLP model glue. xseq_neural_run.mojo imports
them from here; every caller keeps its name and its code. Parallel over sequences as before (host_parallelize, worker
count from the host)."""
from std.sys.compile import is_defined
from sequence.lengths import recurrent_length_valid
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime XseqRunF32P = MutPointer[Float32, MutUntrackedOrigin]


# ---------------------------------------------------------------- shape words

def xseq_run_shape_text(shape: List[Int]) -> String:
    """`str(shape)` of a tuple of ints: `()`, `(5,)`, `(2, 3)`."""
    if len(shape) == 1:
        return "(" + String(shape[0]) + ",)"
    var text = String("(")
    for i in range(len(shape)):  # driver-loop: over shape words
        if i:
            text += ", "
        text += String(shape[i])
    return text + ")"


def xseq_run_size(shape: List[Int]) -> Int:
    var n = 1
    for i in range(len(shape)):  # driver-loop: over shape words
        n *= shape[i]
    return n


def xseq_run_as_f32_check(shape: List[Int], ndim: Int, name: String) raises:
    """`_buffer.as_f32_c`'s rank and emptiness refusals; `ndim` 0 accepts any
    rank."""
    var rank = len(shape)
    if ndim != 0 and rank != ndim:
        var hint = String("")
        if ndim == 2 and rank < 2:
            hint = (". Reshape your data either using array.reshape(-1, 1) if your data "
                    + "has a single feature or array.reshape(1, -1) if it contains a single sample.")
        raise Error("mojolearn: " + name + " must be " + String(ndim) + "-D, got " + String(rank) + "-D shape "
                    + xseq_run_shape_text(shape) + hint)
    if xseq_run_size(shape) == 0:
        var what = String("feature(s)") if rank == 2 and shape[0] != 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + xseq_run_shape_text(shape) + ": Found array with 0 "
                    + what + " (shape=" + xseq_run_shape_text(shape) + ") while a minimum of 1 is required.")


# ---------------------------------------------------------------- per-step words (sequence/xseq_neural_run.mojo's
# note on the review sabotage arms holds for these switches)

comptime RNN_REVIEW_SABOTAGE_LENGTHS_DEVICE = is_defined["MOJOLEARN_RNN_REVIEW_SABOTAGE_LENGTHS_DEVICE"]()
comptime RNN_REVIEW_SABOTAGE_LENGTHS_HOST = is_defined["MOJOLEARN_RNN_REVIEW_SABOTAGE_LENGTHS_HOST"]()
comptime RNN_REVIEW_SABOTAGE_PADDING_DEVICE = is_defined["MOJOLEARN_RNN_REVIEW_SABOTAGE_PADDING_DEVICE"]()
comptime RNN_REVIEW_SABOTAGE_PADDING_HOST = is_defined["MOJOLEARN_RNN_REVIEW_SABOTAGE_PADDING_HOST"]()
comptime _RNN_REVIEW_COUNTS_CHECK_LENGTHS = not (RNN_REVIEW_SABOTAGE_LENGTHS_DEVICE or RNN_REVIEW_SABOTAGE_LENGTHS_HOST)


def xseq_run_class_counts[dt: DType](codes: Int, n: Int, steps: Int, lengths: Int, k: Int) raises -> List[Int]:
    """How many valid steps hold each of the k class codes (dt: float32 fit codes or int32 label-encoder codes):
    n sequences of `steps` codes each; when `lengths` (n float32 words; 0: none) is given, only each sequence's
    first length steps count. Per-worker histograms over contiguous chunks of sequences, added in worker order
    (integers: exact in any order). A length is checked before its row's codes are read (finite, whole, 1 ..
    steps; lane rnn-review-fixes: it bounds the read): a bad one refuses with the admission's words and no read
    past its sequence happens. Codes are the caller's own, in [0, k)."""
    var p = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=codes)
    var lp = XseqRunF32P(unsafe_from_address=lengths if lengths != 0 else codes)
    var has_lens = lengths != 0
    var tasks = host_predict_task_count_work(max(1, n), max(1, n * steps))
    var chunk = host_predict_chunk(max(1, n), tasks)
    var hist = List[Int](length=tasks * k, fill=0)
    var bad = List[Int](length=tasks, fill=0)
    var hp = hist.unsafe_ptr()
    var bp = bad.unsafe_ptr()
    def task(worker: Int) {imm p, imm lp, imm hp, imm bp, imm n, imm steps, imm k, imm chunk, imm has_lens}:
        for i in range(worker * chunk, min((worker + 1) * chunk, n)):
            var valid = steps
            if has_lens:
                var v = lp[i]
                comptime if _RNN_REVIEW_COUNTS_CHECK_LENGTHS:
                    if not recurrent_length_valid(v, steps):
                        bp[worker] = 1
                        continue
                valid = Int(v)
            for s in range(valid):
                hp[worker * k + Int(p[i * steps + s])] += 1
    host_parallelize(task, tasks)
    for worker in range(tasks):  # worker summaries after the join
        if bad[worker] != 0:
            raise Error("ValueError: fit: every length must be a whole number from 1 to the sequence length "
                        + String(steps))
    var counts = List[Int](length=k, fill=0)
    for worker in range(tasks):  # worker summaries after the join
        for c in range(k):  # small-loop(classes)
            counts[c] += hist[worker * k + c]
    _ = hist^
    _ = bad^
    return counts^


def xseq_run_remap_codes[T: DType = DType.float32](codes: Int, n: Int, steps: Int, lengths: Int, mapping: List[Int], dst: Int) raises:
    """dst[i T + s] = Float32(mapping[codes[i T + s]]) at the valid steps of n sequences of `steps` int32 codes
    (a label encoding of its own classes, as float32 codes of the kept or fitted classes: the fit's valid-step
    classes, partial_fit, validation targets), and 0 at each padded step (s >= length_i; `lengths`: n float32
    words, admitted by the boundary, or 0 for none): a padded step's label is never read through `mapping`,
    and its code 0 is a class index the loss weighs 0 there (lane rnn-review-fixes). Contiguous chunks of
    sequences across the host's workers."""
    var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
    var out = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)
    var lp = XseqRunF32P(unsafe_from_address=lengths if lengths != 0 else dst)
    var has_lens = lengths != 0
    var mp = mapping.unsafe_ptr()
    var tasks = host_predict_task_count_work(max(1, n), max(1, n * steps))
    var chunk = host_predict_chunk(max(1, n), tasks)
    def task(worker: Int) {imm src, imm out, imm lp, imm mp, imm has_lens, imm n, imm steps, imm chunk}:
        for i in range(worker * chunk, min((worker + 1) * chunk, n)):
            var valid = Int(lp[i]) if has_lens else steps
            for s in range(steps):
                if s < valid:
                    out[i * steps + s] = Scalar[T](mp[Int(src[i * steps + s])])
                else:
                    out[i * steps + s] = Scalar[T](0)
    host_parallelize(task, tasks)
    _ = mapping


def xseq_run_step_weights(n: Int, steps: Int, lengths: Int, sw: Int, sw_steps: Bool, dst: Int) raises:
    """The score weights of every step of n sequences (output="sequence"): dst[i T + s] = (s < length_i ? 1 : 0)
    times the sample weight (per sequence, or per step when `sw_steps`); 1.0 factors when absent (address 0)."""
    var lp = XseqRunF32P(unsafe_from_address=lengths if lengths != 0 else dst)
    var wp = XseqRunF32P(unsafe_from_address=sw if sw != 0 else dst)
    var out = XseqRunF32P(unsafe_from_address=dst)
    var has_l = lengths != 0
    var has_w = sw != 0
    var tasks = host_predict_task_count_work(max(1, n), max(1, n * steps))
    var chunk = host_predict_chunk(max(1, n), tasks)
    def task(worker: Int) {imm lp, imm wp, imm out, imm has_l, imm has_w, imm sw_steps, imm n, imm steps, imm chunk}:
        for i in range(worker * chunk, min((worker + 1) * chunk, n)):
            var valid = Int(lp[i]) if has_l else steps
            for s in range(steps):
                var w = Float32(1.0) if s < valid else Float32(0.0)
                if has_w and s < valid:
                    w = wp[i * steps + s] if sw_steps else wp[i]
                out[i * steps + s] = w
    host_parallelize(task, tasks)
