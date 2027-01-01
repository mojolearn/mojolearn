# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CNNClassifier fit and predict on the program executor (lane
x8-cnn-on-executor, plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history) row X8).

The classifier's whole fit is ONE captured program trained by `Program.fit`
(autograd/program_runtime.mojo `train_program_control`) in an inference
`OpsSession` on the caller's executor (the device or the host column, the same
code): per conv block one `OPS_CNN_CONV_BLOCK` (conv with stride 1, 'same'
padding k // 2 and the bias, ReLU and, where the map still holds a window, max
pool with window = stride = pool_size), then `OPS_RESHAPE_N` (flatten from axis
1) and the head `OPS_CNN_LINEAR` over the (classes, flat) weight; the loss is
the program loss `cross_entropy` (mean softmax cross-entropy on the class
codes); the optimizer is the session's (SGD with momentum, dampening,
Nesterov and weight decay, Adam, AdamW: one OP_OPT launch per parameter).
The epoch order is Program.fit's `permutation(seed, epoch, n)` (OP_MLP_PERM,
the Feistel order the old x_cnn epoch entry drew) with the classifier's
splitmix64 seed. The block and head kernels are the hand classifier's
(autograd/cnn_block_op.mojo, see below), the loss is the tape's; one fold order
on the host and on every vendor.

predict / predict_proba (lane x8b-cnn-resident-predict): the fitted
parameters live ONCE in a resident registry session (CNN_OPEN, made at the
model's first predict after a fit, a weight replacement or an unpickle, and
closed with the binding's lifetime owner through SESSION_CLOSE) as the
parameters of one captured program, the forward and its `OPS_SOFTMAX`. Each
CNN_PREDICT uploads only the images, once, replays that program over row
chunks on the executor (each chunk's probabilities copied into one (n, k)
buffer), and makes ONE download: the probabilities, or the int32
`OPS_ARGMAX` codes of the whole buffer. The same kernels and fold order as
the per-call forward it replaces, so no word changes.

TOMBSTONE: the per-call CNN predict (a fresh session that uploaded every
parameter at each call and downloaded each chunk) deleted 2026-11-09 by
lane/x8b-cnn-resident-predict; code recoverable at 7c9d9d5575 (it never
reached main).

RESTORED 2026-11-09 (lane r1-restore-measured-winners; AGENTS.md "A measured
winner is never deleted on reasoning"): by default each conv block and the
head are the hand classifier's tuned kernels as executor ops
(OPS_CNN_CONV_BLOCK, OPS_CNN_LINEAR; autograd/cnn_block_op.mojo), captured
by this same program (the only path: lane x8's generic tape chain, the A/B's
B arm, lost 2.45x on cnn-clf fit and was deleted 2026-11-24). The loss and the
optimizer stay the program's.

Python reaches these through the x_sequence whole-model descriptor ABI
(sequence/neural_model_dispatch.mojo CNN_FIT, CNN_PREDICT); no Python runs
here.

TOMBSTONE: the hand CNN epoch (x_cnn/device_entries_impl.mojo fit_epoch_r_device /
fit_epoch_d_device, their x_cnn_fit_epoch_r / x_cnn_fit_epoch_d / x_cnn_fit_d /
x_cnn_predict_r / x_cnn_epoch_rows / x_cnn_adam_hyper_d entries and the tape
wrapper autograd/rules_cnn.mojo) deleted 2026-11-09 by lane/x8-cnn-on-executor;
code recoverable at f59d913b0b.
Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch
(restored 2026-11-09 by lane/r1-restore-measured-winners as ops cnn_conv_block /
cnn_linear: the fused conv block and pinned GEMM head kernels only; the epoch
drivers, per-call uploads and host epoch order stay deleted.)
"""
from sequence.exec_trait import Exec
from sequence.fit_loop_words import FIT_LOOP_MARK
from sequence.ops import FP, Args, OP_COPY, OPT_SGD, OPT_ADAM, OPT_ADAMW
from core.cast_in import CastIn, CAST_KIND_SIGNED
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_shape
from autograd.epoch_schedule import SCHED_CONSTANT
# OPS_RELU: only the coverage sabotage patch (sequence/checks/sabotage/coverage_cnn_classifier_program.patch) uses it.
from autograd.ops_api import (
    OpsSession, OPS_RELU, OPS_RESHAPE_N, OPS_SOFTMAX, OPS_SIGMOID, OPS_SCALE, OPS_BCE_LOGITS, OPS_FULL, OPS_COMPARE,
    OPS_LOGICAL, OPS_CONCAT, OPS_ARGMAX, ops_session_open, ops_session_close, ops_session, ops_session_registry_token,
)
from autograd.program_runtime import train_program_control, parameter_buffers, replay_values_prepared
from autograd.program_inference_metadata import PreparedInferenceReplay
from autograd.ops_api import _SLOT_BITS, _SLOT_MASK
from sequence.exec_device import DeviceExec
from autograd.tape import Tape
from autograd.cast_ops import upload_cast
from autograd.cnn_block_op import OPS_CNN_CONV_BLOCK, OPS_CNN_LINEAR
from core.fold_x_word import LEAVE_CANON
from core.nan_canon import NAN_CANON_ON, nan_canon_f32

# Program.fit's loss kind 5: cross_entropy over (rows, 1) class codes; kind 0: the program's own scalar output.
comptime _LOSS_CROSS_ENTROPY = 5
comptime _LOSS_OUTPUT = 0
# MULTILABEL (lane w1047): the class word k of CNN_FIT and CNN_OPEN is minus the label count, y is then (n, L) float32
# 0 / 1, the head has one logistic output a label, and the program computes its own loss, scikit-learn's MLPClassifier's
# for a label indicator: the binary log loss summed over the labels, a mean over the rows (the mean over every cell
# times L). The open program ends in a sigmoid for the softmax, and CNN_PREDICT's word 4 = 2 answers (n, L) int32 words,
# 1 where a probability is above 0.5 (a NaN is not).
comptime CNN_PREDICT_LABELS = 2

# CNN_FIT options: [n, C, H, W, k, nb, ks, ps, batch, epochs, shuffle, seed_lo,
# seed_hi, optimizer (0 sgd, 1 adam, 2 adamw), nesterov, oc_0 .. oc_{nb-1},
# pool_0 .. pool_{nb-1}]; floats [lr, momentum, beta1, beta2, eps,
# weight_decay, dampening]; addresses [X (n, C*H*W) float32 C order, y codes
# (n) int32, curve (epochs) float32, steps (epochs * ceil(n / batch)) float32,
# then every parameter array, float32 C order, updated in place: w_0, b_0, ..,
# head weight (k, flat), head bias (k)].
comptime CNN_FIT_HEAD = 15
comptime CNN_FIT_FLOATS = 7
comptime CNN_FIT_ARRAYS = 4
# CNN_OPEN options: [1, C, H, W, k, nb, ks, ps, oc_0 .., pool_0 ..];
# addresses [scope (two words written: registry token, executor kind), then
# the parameters as for CNN_FIT]. Returns the session id.
comptime CNN_OPEN_HEAD = 8
comptime CNN_OPEN_ARRAYS = 1
# CNN_PREDICT options: [registry token, executor kind, session id, n, codes
# (0 proba, 1 codes, 2 a multilabel model's 0 / 1 words), chunk rows (, row words C*H*W: only with a device-store
# X, lane vdf-scope-neural2)]; addresses [X (n, C*H*W) float32 C order,
# dst (n, k) float32 or (n) int32].
comptime CNN_PREDICT_WORDS = 6
comptime CNN_PREDICT_ARRAYS = 2
# the resident session's one program: the forward and its softmax
comptime _RESIDENT_PROGRAM = 1

#: Lane restore-neural-call-paths (2026-11-13; AGENTS.md "A measured winner
#: is never deleted on reasoning"): the resident predict's per-call work.
#: Default (A): the images' and the probabilities' device buffers are taken
#: without a zero fill (the upload and the chunk copies write every element
#: before anything reads them), the forward's prepared replay is the
#: session's cached one (OpsSession.program_replays, the inventory
#: `run_program` keeps; built once per resident session, not per call), and a
#: prediction that fits one chunk downloads (or argmaxes) the forward's output
#: in place, with no (n, k) buffer and no OP_COPY. The resident weights of
#: lane x8b stay (a gain). 0.8.55 predicted through the hand path
#: (`_expansion_cnn.py@0e4de0f46e:1651 _run_predict`, x_cnn_conv_block_forward_r
#: / x_cnn_softmax_xent_r / x_cnn_res_argmax) with no per-call zero fills or
#: program copies; the board has no 0.8.55 cell (AMD MI325X 9.21 ms at 0.8.62;
#: the 1.29x of the brief has no source cell). The tuned x_cnn_res_argmax is
#: deleted (7c9d9d5575) and softmax_xent_row_at is not an executor op, so the
#: generic OPS_SOFTMAX / OPS_ARGMAX stay in both arms (swapping them would move
#: the probability bits on every column). Lane x8b's per-call shape (the B
#: arm: zero-filled X and output buffers, a new PreparedProgramReplay per call
#: and the per-chunk copy, the same kernels on the same bytes) is deleted.
# TOMBSTONE: MOJOLEARN_CNN_PREDICT_PROGRAM_COPY (unmeasured B arm, EXP:2411 PENDING: lane x8b's per-call zero fills, new prepared replay and per-chunk copy) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at cc4a5c63c4.
# Restore: git apply experiments/removed/MOJOLEARN_CNN_PREDICT_PROGRAM_COPY.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_CNN_PREDICT_PROGRAM_COPY (removed without measurement: plumbing, rule 2026-11-22; both arms ran the same replay, OPS_SOFTMAX / OPS_ARGMAX and OP_COPY of the same words) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CNN_PREDICT_PROGRAM_COPY.ab-prep.patch; record in docs/TOMBSTONES.md.


def _device_scratch(mut ex: DeviceExec, n: Int) raises -> FP:
    return ex._alloc(n, False)


def _cnn_scratch[E: Exec & Movable & Deinitable](mut s: OpsSession[E], n: Int) raises -> FP:
    """n floats of executor storage that the caller writes in full before
    any read: no zero fill on the device; the host executor keeps `alloc`
    (a plain list)."""
    comptime if E.IS_DEVICE:
        return _device_scratch(rebind[DeviceExec](s.ex), n)
    return s.ex.alloc(n)


struct CnnGeometry(Copyable, Movable):
    """The classifier's layer stack, as CNNClassifier._build lays it out."""

    var c: Int
    var h: Int
    var w: Int
    var k: Int
    var labels: Bool  # MULTILABEL (header): k labels, one logistic output each
    var ks: Int
    var ps: Int
    var oc: List[Int]
    var pool: List[Bool]
    var flat: Int

    def __init__(out self, ints: List[Int], head: Int) raises:
        if len(ints) < head:
            raise Error("native CNN: invalid descriptor")
        var c = ints[1]
        var h = ints[2]
        var w = ints[3]
        self.labels = ints[4] < 0
        var k = -ints[4] if ints[4] < 0 else ints[4]
        var nb = ints[5]
        var ks = ints[6]
        var ps = ints[7]
        if c < 1 or h < 1 or w < 1 or k < 1 or nb < 0 or ks < 1 or ps < 1:
            raise Error("native CNN: positive image dimensions, classes, kernel and pool sizes required")
        if len(ints) != head + 2 * nb:
            raise Error("native CNN: one width and one pool flag per conv block")
        var ocs = List[Int](capacity=nb)
        var pools = List[Bool](capacity=nb)
        var ch = c
        var hh = h
        var ww = w
        var pad = ks // 2
        for j in range(nb):  # driver-loop: over conv blocks (model structure)
            var oc = ints[head + j]
            var pooled = ints[head + nb + j] != 0
            if oc < 1:
                raise Error("native CNN: convolution channels must be positive")
            hh = hh + 2 * pad - ks + 1
            ww = ww + 2 * pad - ks + 1
            if hh < 1 or ww < 1:
                raise Error("native CNN: the kernel is larger than the padded image")
            if pooled:
                if hh < ps or ww < ps:
                    raise Error("native CNN: a pooled block's map is smaller than the window")
                hh = hh // ps
                ww = ww // ps
            ocs.append(oc)
            pools.append(pooled)
            ch = oc
        self.c = c
        self.h = h
        self.w = w
        self.k = k
        self.ks = ks
        self.ps = ps
        self.oc = ocs^
        self.pool = pools^
        self.flat = ch * hh * ww

    def blocks(self) -> Int:
        return len(self.oc)

    def row(self) -> Int:
        return self.c * self.h * self.w

    def image_shape(self, rows: Int) raises -> ShapeN:
        var d: List[Int] = [rows, self.c, self.h, self.w]
        return rn_shape(d, "native CNN: images")

    def param_shapes(self) raises -> List[ShapeN]:
        """Every parameter's shape in descriptor order: per block the
        (oc, C, ks, ks) weight and the (1, oc) bias, then the (k, flat) head
        weight and the (1, k) head bias."""
        var out = List[ShapeN]()
        var ch = self.c
        for j in range(self.blocks()):  # driver-loop: over conv blocks (model structure)
            var wd: List[Int] = [self.oc[j], ch, self.ks, self.ks]
            var bd: List[Int] = [1, self.oc[j]]
            out.append(rn_shape(wd, "native CNN: conv weight"))
            out.append(rn_shape(bd, "native CNN: conv bias"))
            ch = self.oc[j]
        var hw: List[Int] = [self.k, self.flat]
        var hb: List[Int] = [1, self.k]
        out.append(rn_shape(hw, "native CNN: head weight"))
        out.append(rn_shape(hb, "native CNN: head bias"))
        return out^


def _upload_params[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], g: CnnGeometry, addresses: List[Int], first: Int,
) raises -> List[Int]:
    """Upload every parameter array (float32 C order at addresses[first:])
    as a session tensor of its layer shape; returns the handles in order."""
    var shapes = g.param_shapes()
    if len(addresses) != first + len(shapes):
        raise Error("native CNN: one address per parameter array")
    var out = List[Int](capacity=len(shapes))
    for i in range(len(shapes)):  # driver-loop: over parameter arrays (model structure)
        if addresses[first + i] == 0:
            raise Error("native CNN: null parameter address")
        var count = shapes[i].count()
        var src = CastIn.f32_c(addresses[first + i], shapes[i].rows(), shapes[i].cols())
        if src.count() != count:
            raise Error("native CNN: parameter shape mismatch")
        out.append(s.upload_nd(src, shapes[i], False))
    return out^


def _forward[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, params: List[Int], g: CnnGeometry,
) raises -> Int:
    """The classifier's logits (rows, k) of the images `x` (rows, C, H, W),
    as session operations (logged for `capture` in an inference session).

    Lane r1-restore-measured-winners, 2026-11-09: each block is ONE OPS_CNN_CONV_BLOCK (the hand classifier's fused conv +
    ReLU + max pool kernels and pinned GEMM plan) and the head is
    OPS_CNN_LINEAR (its pinned NT GEMM over the (k, flat) weight as stored),
    autograd/cnn_block_op.mojo."""
    var none = List[Float32]()
    var h = x
    var nb = g.blocks()
    # TOMBSTONE: MOJOLEARN_CNN_GENERIC_OPS (unmeasured opt-in arm, EXP:2374 PENDING: lane x8's generic tape chain; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at c599b986ce.
    # Restore: git apply experiments/removed/MOJOLEARN_CNN_GENERIC_OPS.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
    # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
    # TOMBSTONE: MOJOLEARN_CNN_GENERIC_OPS (LOSER: NV L40S cnn-clf fit 161 -> 395 ms (2.45), infer 1.45, median 1.23 over 4 cells) deleted 2026-11-24 by lane/ab2-nseq (ab-outcome-2); code recoverable at ba83d4655f.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CNN_GENERIC_OPS.ab-outcome-2.patch
    # RESTORED 2026-11-09 (lane r1-restore-measured-winners): the X8
    # TOMBSTONE above deleted these kernels' epoch drivers; the kernels
    # return here as ops of the one program, the drivers stay deleted.
    for j in range(nb):  # driver-loop: over conv blocks (model structure)
        var bs: List[Int] = [h, params[2 * j], params[2 * j + 1]]
        var block_ints: List[Int] = [g.ks // 2, 1 if g.pool[j] else 0, g.ps]
        h = s.op(OPS_CNN_CONV_BLOCK, bs, block_ints, none)
    var ffs: List[Int] = [h]
    var fl_ints: List[Int] = [1, 1, -1]
    h = s.op(OPS_RESHAPE_N, ffs, fl_ints, none)
    var hls: List[Int] = [h, params[2 * nb], params[2 * nb + 1]]
    return s.op(OPS_CNN_LINEAR, hls, List[Int](), none)


def _device_nd[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, rows: Int, row: Int, shape: ShapeN,
) raises -> Int:
    """Lane vdf-scope-neural2: `upload_nd` of a device-resident X (`x`: the
    executor address of a fold the member store took on the device,
    sequence/seq_member_store.mojo): the first `rows` images copied on the
    executor (one OP_COPY, no host read) into a session tensor of `shape`.
    The same words as the host upload."""
    var count = rows * row
    var buf = s.ex.alloc_unfilled(count)
    var a = Args()
    a.p0 = FP(unsafe_from_address=x)
    a.p1 = buf
    s.ex.launch[OP_COPY](a, count)
    var t = s.tape.variable_nd(s.ex, buf, shape, False)
    return s._add(t, Int(buf), False, 0)


def _proba_canon(dst: Int, n: Int):
    """The probabilities' NaN words, after their download, become the one
    canonical word (core/nan_canon.mojo NAN_CANON_BITS) on every column.
    Lane r17-session-cnn (2026-12-01): x-cnn-trainer on the `wide` fixture
    (features up to 1e4, so the SGD fit diverges) returned three different
    probability words: NVIDIA 0x7fffffff, Apple 0x7fc00000, AMD and the x86
    host 0xffc00000, the vendors' word for a NaN computed by the head GEMM
    (products overflowing to +inf and -inf) or by the softmax (inf - inf).
    This door was on core/nan_canon.mojo's owed list ("x_cnn"); it now takes
    the pass mlp_fit's predict door takes. Host pass over the caller's pages
    after the synchronous download; no device work. BITS CHANGE on every
    column, only in results that hold a NaN."""
    comptime if NAN_CANON_ON:
        _ = nan_canon_f32(FP(unsafe_from_address=dst), n)


def _download_params[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], params: List[Int], addresses: List[Int], first: Int,
) raises:
    var dsts = List[FP](capacity=len(params))
    for i in range(len(params)):  # driver-loop: over parameter arrays (model structure)
        dsts.append(FP(unsafe_from_address=addresses[first + i]))
    s.download_all(params, dsts)  # (one wait for all of them)
    # the trained weights are computed floats: the one NaN word on every column (_proba_canon)
    comptime if NAN_CANON_ON:
        for i in range(len(params)):  # driver-loop: over parameter arrays (model structure)
            var slot = s._slot(params[i])
            _proba_canon(addresses[first + i], s.rows[slot] * s.cols[slot])


def cnn_fit_program[E: Exec & Movable & Deinitable](
    var ex: E, addresses_in: List[Int], ints_in: List[Int], floats: List[Float64], x_device: Bool = False,
    y_device: Bool = False,
) raises -> Int:
    """CNNClassifier.fit as one captured program and Program.fit (header).
    `y_device` (lane w1132b): addresses[1] is the executor's memory too, the class codes or the label indicator read there
    by the one cast an uploaded y has (autograd/cast_ops.mojo `upload_cast`, `CastIn.there`).
    `x_device` (lane vdf-scope-neural2, 2026-11-24): addresses[0] is already
    the executor's memory (a fold the x_sequence member store took on the
    device, resolved by the device dispatch): the capture's first minibatch
    is copied on the executor and Program.fit's gathers read X in place; no
    upload, nothing of X freed here. Same words in the same order: same bits.
    Writes the trained parameters over the caller's arrays, the epoch curve
    and every minibatch loss; returns the number of optimizer steps.
    Lane alm-neural (2026-11-24): options ending in FIT_LOOP_MARK carry the
    fit loop's record words as the last address (sequence/fit_loop_words.mojo);
    both are taken off here and Program.fit writes the record after its epoch
    loop."""
    var addresses = addresses_in.copy()
    var ints = ints_in.copy()
    var loop_words = 0
    if len(ints) > 0 and len(addresses) > 0 and ints[len(ints) - 1] == FIT_LOOP_MARK:
        _ = ints.pop()
        loop_words = addresses.pop()
    var g = CnnGeometry(ints, CNN_FIT_HEAD)
    var n = ints[0]
    var batch = ints[8]
    var epochs = ints[9]
    var shuffle = ints[10] != 0
    var seed = (UInt64(ints[12]) << 32) | UInt64(ints[11] & 0xFFFFFFFF)
    var kind = ints[13]
    var nesterov = ints[14] != 0
    if n < 1 or batch < 1 or epochs < 1:
        raise Error("native CNN: fit needs rows, a positive batch size and at least one epoch")
    if kind != OPT_SGD and kind != OPT_ADAM and kind != OPT_ADAMW:
        raise Error("native CNN: the optimizer must be sgd, adam or adamw")
    if len(floats) != CNN_FIT_FLOATS:
        raise Error("native CNN: fit takes seven optimizer scalars")
    if len(addresses) < CNN_FIT_ARRAYS:
        raise Error("native CNN: fit takes the data, label, curve and step arrays")
    for i in range(CNN_FIT_ARRAYS):  # small-loop(the four data arrays)
        if addresses[i] == 0:
            raise Error("native CNN: null data address")
    var sgd = kind == OPT_SGD
    var opt_ints: List[Int] = [kind, 1 if nesterov else 0, SCHED_CONSTANT, 1]
    # [lr, momentum, beta1, beta2, eps, weight_decay, gamma, dampening]; the
    # momentum and dampening are SGD's, the betas Adam's
    var opt_fs: List[Float32] = [
        Float32(floats[0]), Float32(floats[1]) if sgd else Float32(0), Float32(floats[2]), Float32(floats[3]),
        Float32(floats[4]), Float32(floats[5]), Float32(0), Float32(floats[6]) if sgd else Float32(0),
    ]
    var s = OpsSession[E](ex^, False)
    try:
        var params = _upload_params(s, g, addresses, CNN_FIT_ARRAYS)
        # The program is captured from one eager forward over the first
        # minibatch's rows; Program.fit replays it at every minibatch size.
        var bs = min(batch, n)
        var x0: Int
        if x_device:
            x0 = _device_nd(s, addresses[0], bs, g.row(), g.image_shape(bs))
        else:
            x0 = s.upload_nd(CastIn.f32_c(addresses[0], bs, g.row()), g.image_shape(bs), False)
        var logits = _forward(s, x0, params, g)
        var ins: List[Int] = [x0]
        var outs: List[Int] = [logits]
        var srcs: List[CastIn] = [CastIn.f32_c(addresses[0], n, g.row())]
        var shapes: List[ShapeN] = [g.image_shape(n)]
        var target = CastIn(addresses[1], CAST_KIND_SIGNED, 4, n, 1, 4, 4)
        target.check("y")
        target.there = y_device
        var loss = _LOSS_CROSS_ENTROPY
        if g.labels:
            # MULTILABEL (header): the indicator is the program's second input and the loss its output
            var none = List[Float32]()
            var head = CastIn.f32_c(addresses[1], bs, g.k)
            head.there = y_device
            var pair: List[Int] = [logits, s.upload_nd(head, ShapeN.matrix(bs, g.k), False)]
            var mean_ints: List[Int] = [0]  # the mean over every cell (autograd/losses.mojo REDUCTION_MEAN)
            var mean: List[Int] = [s.op(OPS_BCE_LOGITS, pair, mean_ints, none)]
            var width: List[Float32] = [Float32(g.k)]
            outs[0] = s.op(OPS_SCALE, mean, List[Int](), width)
            ins.append(pair[1])
            loss = _LOSS_OUTPUT
            if x_device:
                # every source of a device-resident X's fit is on the executor: y is copied there whole, once a fit
                var every = CastIn.f32_c(addresses[1], n, g.k)
                every.there = y_device
                var whole = s.upload_nd(every, ShapeN.matrix(n, g.k), False)
                srcs.append(CastIn.f32_c(Int(s.tape.value_of(s.ex, s.tensor(whole))), n, g.k))
            else:
                srcs.append(CastIn.f32_c(addresses[1], n, g.k))
            shapes.append(ShapeN.matrix(n, g.k))
        var pid = s.capture(ins, outs)
        var opt = s.optimizer(opt_ints, opt_fs)
        _ = train_program_control(
            s, pid, srcs, shapes, target, loss, Float32(1), opt, params, epochs, batch, shuffle,
            seed, FP(unsafe_from_address=addresses[2]), 0, 0, step_curve=addresses[3], loop_words=loop_words,
            device_srcs=x_device,
        )
        _download_params(s, params, addresses, CNN_FIT_ARRAYS)
    except err:
        s.close()
        raise err^
    s.close()
    return epochs * ((n + batch - 1) // batch)




def cnn_open_program[E: Exec & Movable & Deinitable, KIND: Int](
    var ex: E, addresses: List[Int], ints: List[Int],
) raises -> Int:
    """CNNClassifier's resident predict session (CNN_OPEN): a registry
    inference session on `ex` that holds every fitted parameter, uploaded
    once, and the captured forward (the conv blocks, the head and the row
    softmax, program 1) that reads them in place. Writes the registry token
    and the executor kind to the two scope words at addresses[0] (the
    SESSION_CLOSE context the binding's lifetime owner keeps) and returns
    the session id. A later CNN_PREDICT uploads only the images."""
    var g = CnnGeometry(ints, CNN_OPEN_HEAD)
    if len(addresses) < CNN_OPEN_ARRAYS or addresses[0] == 0:
        raise Error("native CNN: null session scope address")
    var sid = ops_session_open[E, KIND](ex^, False)
    try:
        var sp = ops_session[E, KIND](sid)
        var params = _upload_params(sp[], g, addresses, CNN_OPEN_ARRAYS)
        # The forward is captured from one eager pass over one zero image;
        # every op is per row, so the program replays at any chunk size.
        var zeros = List[Float32](length=g.row(), fill=Float32(0))
        var x0 = sp[].upload_nd(CastIn.f32_c(Int(zeros.unsafe_ptr()), 1, g.row()), g.image_shape(1), False)
        var logits = _forward(sp[], x0, params, g)
        var ls: List[Int] = [logits]
        var proba = sp[].op(OPS_SIGMOID if g.labels else OPS_SOFTMAX, ls, List[Int](), List[Float32]())
        var ins: List[Int] = [x0]
        var outs: List[Int] = [proba]
        var pid = sp[].capture(ins, outs)
        _ = len(zeros)  # keep-alive past the staging copy and the eager pass
        if pid != _RESIDENT_PROGRAM:
            raise Error("native CNN: the resident session must hold only the forward program")
        sp[].free(x0)
        sp[].reset()
    except err:
        ops_session_close[E, KIND](sid)
        raise err^
    var scope = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=addresses[0])
    scope[unsafe_offset=0] = ops_session_registry_token()
    scope[unsafe_offset=1] = KIND
    return sid


def _codes_of[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], probabilities: FP, n: Int, k: Int, labels: Bool, mut temps: List[Int],
) raises -> Int:
    """The int32 words of a prediction as one session tensor: the row argmax of the (n, k) probabilities, or (`labels`)
    a word a cell, 1 where it is above 0.5: the argmax of the pair (not above, above), whose first wins a tie, so the
    words are the argmax's own int32 form. `temps` receives every handle made."""
    var none = List[Float32]()
    var am_ints: List[Int] = [1, 0, 0]
    if not labels:
        var ph = s._leaf(probabilities, ShapeN.matrix(n, k))
        temps.append(ph)
        var hs: List[Int] = [ph]
        temps.append(s.run_op(OPS_ARGMAX, hs, am_ints, none))
        return temps[len(temps) - 1]
    var cells = s._leaf(probabilities, ShapeN.matrix(n * k, 1))
    temps.append(cells)
    var shape: List[Int] = [n * k, 1]
    var half: List[Float32] = [Float32(0.5)]
    var bound = s.run_op(OPS_FULL, List[Int](), shape, half)
    temps.append(bound)
    var sides: List[Int] = [cells, bound]
    var greater: List[Int] = [1]
    var above = s.run_op(OPS_COMPARE, sides, greater, none)
    temps.append(above)
    var one: List[Int] = [above]
    var negate: List[Int] = [0]
    var below = s.run_op(OPS_LOGICAL, one, negate, none)
    temps.append(below)
    var pair: List[Int] = [below, above]
    var axis: List[Int] = [1]
    var both = s.run_op(OPS_CONCAT, pair, axis, none)
    temps.append(both)
    var last: List[Int] = [both]
    temps.append(s.run_op(OPS_ARGMAX, last, am_ints, none))
    return temps[len(temps) - 1]


def _resident_predict[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x_addr: Int, dst: Int, n: Int, codes: Bool, chunk: Int, x_row: Int = 0,
    labels: Bool = False,
) raises:
    """Replay the resident forward over the n images at x_addr (uploaded
    once; `x_row` > 0, lane vdf-scope-neural2: x_addr is already executor
    memory of n rows of `x_row` words, read in place, never freed here) in
    chunks of `chunk` rows, each chunk's (m, k) probabilities
    copied on the executor into one (n, k) buffer (one chunk: read in
    place), then ONE download: the probabilities, or
    (codes) the int32 OPS_ARGMAX of the whole buffer. The parameters are the
    session's, read in place; nothing else moves."""
    if len(s.programs) != _RESIDENT_PROGRAM:
        raise Error("native CNN: the resident session holds no forward program")
    var p = s.program(_RESIDENT_PROGRAM)
    if p.n_in != 1 or len(p.outs) != 1 or p.in_shapes[0].ndim != 4 or p.out_shapes[0].ndim != 2:
        raise Error("native CNN: the resident program is not a classifier forward")
    var shape = p.in_shapes[0]
    var row = shape.count() // shape.d[0]
    var k = p.out_shapes[0].d[1]
    var params = parameter_buffers(s, p)
    var trainable = List[Bool](length=len(p.params), fill=False)
    # The session's cached replay inventory for program 1 (built once,
    # loaned to this call and returned on every exit, as run_program does).
    # TOMBSTONE: MOJOLEARN_CNN_PREDICT_PROGRAM_COPY (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CNN_PREDICT_PROGRAM_COPY.ab-prep.patch; record in docs/TOMBSTONES.md.
    var pi = s._program_index(_RESIDENT_PROGRAM)
    if len(s.program_replays[pi]) == 0:
        s.program_replays[pi].append(PreparedInferenceReplay(p, _SLOT_BITS, _SLOT_MASK))
    var loaned = s.program_replays[pi].pop()
    # One chunk: the forward's output is read in place (no (n, k) buffer).
    var direct = n <= chunk
    var temps = List[Int]()
    var phs = List[Int]()
    var x_device = x_row > 0
    if x_device and x_row != row:
        raise Error("native CNN: the device-store images do not match the model input_shape")
    var xb = FP(unsafe_from_address=x_addr) if x_device else _cnn_scratch(s, n * row)
    try:
        var ob = xb
        if not direct:
            ob = _cnn_scratch(s, n * k)
        # the scratch tape in, the session tape aside (Session.run_program's
        # order): the replay's tensors never touch the parameters' tape
        var held = Tape()
        swap(held, s.prog_tape)
        swap(held, s.tape)
        try:
            s.tape.reset()
            if not x_device:
                upload_cast(s.ex, xb, CastIn.f32_c(x_addr, n, row))
            var start = 0
            while start < n:  # driver-loop: over prediction chunks (rows in device-sized batches)
                var m = min(chunk, n - start)
                s._drop_temps(temps)
                temps.clear()
                phs.clear()
                s.tape.reset()
                var ins: List[FP] = [xb.unsafe_offset(start * row)]
                shape.d[0] = m
                var shapes: List[ShapeN] = [shape]
                var outs = replay_values_prepared(s, p, loaned.replay, ins, shapes, params, trainable, temps, phs)
                var src = s.tape.value_of(s.ex, s.tensor(outs[0]))
                if direct:
                    # the whole prediction in one chunk: read the output in place
                    if codes:
                        s.download(_codes_of(s, src, n, k, labels, temps), FP(unsafe_from_address=dst))
                    elif dst < 0:  # a hand-off slot (lane w1041), here and below
                        s.ex.leave(dst, src, n * k, LEAVE_CANON)
                    else:
                        s.ex.download(FP(unsafe_from_address=dst), src, n * k)
                        _proba_canon(dst, n * k)
                else:
                    var a = Args()
                    a.p0 = src
                    a.p1 = ob.unsafe_offset(start * k)
                    s.ex.launch[OP_COPY](a, m * k)
                start += m
            s._drop_temps(temps)
            temps.clear()
            s.tape.reset()
            if not direct:
                if codes:
                    s.download(_codes_of(s, ob, n, k, labels, temps), FP(unsafe_from_address=dst))
                elif dst < 0:
                    s.ex.leave(dst, ob, n * k, LEAVE_CANON)
                else:
                    s.ex.download(FP(unsafe_from_address=dst), ob, n * k)
                    _proba_canon(dst, n * k)
        finally:
            s._drop_temps(temps)
            s.tape.reset()
            swap(held, s.tape)
            swap(held, s.prog_tape)
            if not direct:
                s.ex.free(ob)
    finally:
        if not x_device:
            s.ex.free(xb)
        loaned.clear_live()
        s.program_replays[pi].append(loaned^)


def cnn_predict_program[E: Exec & Movable & Deinitable, KIND: Int](
    addresses: List[Int], ints: List[Int], x_device: Bool = False,
) raises -> Int:
    """CNNClassifier.predict_proba (codes 0: (n, k) float32 probabilities)
    or predict (codes 1: (n) int32 class codes) on the resident session
    `ints[2]` that CNN_OPEN made (header); returns n. `x_device` (lane
    vdf-scope-neural2): X is a device-store slot the device dispatch
    resolved; the descriptor's seventh word is its row width."""
    if len(ints) != CNN_PREDICT_WORDS + (1 if x_device else 0):
        raise Error("native CNN: invalid predict descriptor")
    if ints[0] != ops_session_registry_token() or ints[1] != KIND:
        raise Error("native CNN: the resident session belongs to another registry or executor")
    var n = ints[3]
    var codes = ints[4] != 0
    if codes and len(addresses) == CNN_PREDICT_ARRAYS and addresses[1] < 0:
        raise Error("native CNN: class codes are not left in a hand-off slot of float32 rows")
    var chunk = ints[5]
    if n < 1 or chunk < 1:
        raise Error("native CNN: predict needs rows and a positive chunk size")
    if len(addresses) != CNN_PREDICT_ARRAYS or addresses[0] == 0 or addresses[1] == 0:
        raise Error("native CNN: null data address")
    var sp = ops_session[E, KIND](ints[2])
    _resident_predict(sp[], addresses[0], addresses[1], n, codes, chunk, ints[CNN_PREDICT_WORDS] if x_device else 0,
                      ints[4] == CNN_PREDICT_LABELS)
    return n
