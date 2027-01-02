# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native execution and minibatch training of captured operation graphs.
# All graph/epoch/batch walks, random streams and optimizer state live here.
from sequence.exec_trait import Exec
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from sequence.fit_loop_words import fit_loop_publish
from std.memory import bitcast
from sequence.ops import FP, Args, OP_COPY, OP_SEQ_IOTA, OP_FILL, dummy_ptr
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram, PROGRAM_IN_IDS, same_shape
from autograd.program_choice import ProgramChoice, conditional_program
from autograd.program_replay_metadata import PreparedProgramReplay, random_key_advance
from autograd.rankn import ShapeN
from autograd.tape import Tape, Tensor
# lane w1200: the memory plan of a fit's step (data and the hand-back; no graph pass is reached through it)
from autograd.program_step_record import GRAPH_STEP_PLACEMENT, StepPlacement, StepHandBack, NoHandBack
from autograd.program_step_record import GRAPH_STEP_CHECKPOINT
# lane w1200b: the constants of one fit (data; which nodes: autograd/program_optimize.mojo `fold_nodes`)
from autograd.program_fold import (
    GRAPH_CONSTANT_FOLD, StepFold, StepConstants, NoConstants, FOLD_RUN, FOLD_KEPT,
)
from autograd.cast_ops import upload_cast, upload_cast_i32
from autograd.special_api import SpfCsr, spf_no_csr, spf_csr_rows_into
from core.cast_in import CastIn
from autograd.data import permutation, gather_rows
from autograd.optim import (
    step_lr, optimizer_slots, optimizer_clips, clip_norm_accumulate, step_lr_clipped,
)
from autograd.program_loop import (
    LOOP_DONE, LOOP_ITER, LOOP_WORDS, LOOP_MAX_EXACT, OP_LOOP_COMMIT, OP_LOOP_SHADOW, OP_LOOP_OPEN, OP_LOOP_FIT_TICK,
    fit_epochs_per_read,
)
from autograd.losses import mse, mae, huber, binary_cross_entropy_with_logits, cross_entropy
from autograd.session_layer_rules import LayerRules  # session-ops
from autograd.rules_step_ops import StepOpRules
from autograd.nn_cbw import OPS_CUSTOM_VJP
from autograd.function_node import OPS_FUNCTION, OPS_FUNCTION_OUTPUT
from autograd.nn_scan import OPS_SCAN, OPS_SCAN_CKPT
from autograd.nn_ckpt import OPS_CHECKPOINT
from checks.numerics import identical_div, identical_mul64
# lane mixed-precision2: Program.fit(grad_scaler=), the scaler's bodies (autograd/amp.mojo) and its host state
from autograd.amp import (
    amp_cell_open, amp_cell_read, amp_scale_loss, amp_unscale, amp_prepare_opt, amp_step_gated, amp_update_with,
)
from autograd.amp_ops import (
    AMP_CELL_SCALE, AMP_CELL_TRACKER, AMP_CELL_TAKEN, AMP_CELL_PW1, AMP_CELL_PW2, AMP_CELL_MU,
)
from autograd.amp_scaler import AmpScaler, amp_scaler_tracker
# lane core-asks (item 4): the grouped scaled fit (each group's block of the cell, autograd/amp.mojo amp-fix)
from autograd.amp import (
    AmpBlock, amp_cell_open_blocks, amp_cell_words, amp_prepare_group, amp_group_scalars_at,
)
from autograd.amp_ops import (
    AMP_PREP_OPT, AMP_GROUP_TAKEN, AMP_GROUP_PW1, AMP_GROUP_PW2, AMP_GROUP_MU, AMP_CELL_SKIPPED, amp_group_at,
)
from autograd.nn_optim_ops import OP_NNO_CLIP_APPLY  # lane w1065: the scaled step's clip (Sequential's launch)
from autograd.optim import OptimizerConfig
from autograd.batch_source import (
    BatchSource, BS_FIELD_TARGETS, batch_source_field_rank, batch_source_shape, batch_source_upload,
    batch_source_capacity, BATCH_SOURCE_STAGE_WORDS,
)
# lane w1446: what the loop's KEPT instance hands its steps to (a leaf: the store and its copies)
from autograd.program_fit_keep import FitKeep


def parameter_buffers[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram,
) raises -> List[FP]:
    var out = List[FP]()
    for j in range(len(p.params)):  # driver-loop: over program parameters
        var slot: Int
        try:
            slot = s._slot(p.params[j])
        except:
            raise Error("program parameter was freed or changed shape")
        if s.owned[slot] == 0 or not same_shape(s.shapes[slot], p.param_shapes[j]):
            raise Error("program parameter was freed or changed shape")
        out.append(FP(unsafe_from_address=s.owned[slot]))
    return out^


def replay_values[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, inputs: List[FP], shapes: List[ShapeN],
    params: List[FP], trainable: List[Bool], mut temps: List[Int], mut phs: List[Int],
    step: Int = -1,
    random_stride: Int = 0, random_offset: Int = 0,
) raises -> List[Int]:
    # Existing one-shot callers retain their interface and operation-local
    # ownership. Training below prepares once and reuses across minibatches.
    var prepared = PreparedProgramReplay(p)
    return replay_values_prepared(s, p, prepared, inputs, shapes, params, trainable,
                                  temps, phs, step, random_stride, random_offset)


def replay_values_prepared[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, mut prepared: PreparedProgramReplay,
    inputs: List[FP], shapes: List[ShapeN], params: List[FP], trainable: List[Bool],
    mut temps: List[Int], mut phs: List[Int], step: Int = -1,
    random_stride: Int = 0, random_offset: Int = 0,
) raises -> List[Int]:
    # (lane w1200: the replay's one body is `_replay_values`; this instance hands no storage back and compiles no
    # statement of the hand-back or of the fold: nothing of `none` or `no_fold` is called. Lane w1218, CARE, read for
    # the default build: each is one word on this frame that no statement reads, and this function is the instance's
    # one caller in a build without the experiments' defines: no allocation, no launch, nothing a node.)
    var none = NoHandBack(0)
    var no_fold = NoConstants(0)
    return _replay_values[E, NoHandBack, False, NoConstants, False](
        s, p, prepared, inputs, shapes, params, trainable, temps, phs, none, no_fold, step, random_stride,
        random_offset)


def replay_values_placed[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, mut prepared: PreparedProgramReplay,
    inputs: List[FP], shapes: List[ShapeN], params: List[FP], trainable: List[Bool],
    mut temps: List[Int], mut phs: List[Int], mut places: StepPlacement, step: Int,
) raises -> List[Int]:
    """`replay_values_prepared` for a fit's step that carries a memory plan (lane w1200;
    autograd/program_step_record.mojo `StepPlacement`): each node hands back the storage of the forward values nothing
    reads once it has run. The same nodes through the same doors: where a value lies changes no word. The fit calls
    `places.finish` before the tape's next reset."""
    var no_fold = NoConstants(0)
    return _replay_values[E, StepPlacement, True, NoConstants, False](
        s, p, prepared, inputs, shapes, params, trainable, temps, phs, places, no_fold, step, 0, 0)


def _replay_values[E: Exec & Movable & Deinitable, H: StepHandBack, placed: Bool, F: StepConstants, folding: Bool](
    mut s: OpsSession[E], p: OpsProgram, mut prepared: PreparedProgramReplay,
    inputs: List[FP], shapes: List[ShapeN], params: List[FP], trainable: List[Bool],
    mut temps: List[Int], mut phs: List[Int], mut places: H, mut fold: F, step: Int,
    random_stride: Int, random_offset: Int,
) raises -> List[Int]:
    # Lane w1200b, `folding` (autograd/program_fold.mojo: the constants of one fit): a node that is constant for the fit
    # is run at the fit's first step, where a kept one's words are copied once into a buffer of the fit (queued right
    # behind the node's own launch, so before any hand-back of its slot); from the next step it is not run: a kept one
    # is a leaf over those words at its place among the step's values, one read by constants alone is nothing. Every
    # other instance compiles no statement of it.
    ref vals = prepared.values
    vals.clear()
    for j in range(len(inputs)):  # driver-loop: over program inputs
        var h = s._leaf(inputs[j], shapes[j], p.in_kinds[j] == PROGRAM_IN_IDS)
        temps.append(h)
        vals.append(h)
    for j in range(len(params)):  # driver-loop: over program parameters
        var t = s.tape.variable_nd(s.ex, params[j], p.param_shapes[j], trainable[j])
        var h = s._add(t, 0, trainable[j], 0)
        s.int_words[s._slot(h)] = s.int_words[s._slot(p.params[j])]
        temps.append(h)
        phs.append(h)
    # Handles change with each tape/minibatch and are resolved in the original
    # node order. Integer/float arguments already belong to this native replay
    # inventory: no per-minibatch metadata copy or new scratch allocation.
    ref hs = prepared.handles
    # The random operations of one training step: this graph's, or (`random_stride`) those of both branches of a
    # conditional fit. Their streams are numbered by creation order, never by node (autograd/program_replay_metadata.mojo).
    var stride = random_stride if random_stride > 0 else prepared.randoms
    var before = 0  # (the placed instance alone reads these two)
    var recorded = 0
    comptime if placed:
        places.begin(s.tape)
    for k in range(p.n_nodes()):  # driver-loop: over captured operations
        comptime if folding:
            if fold.live() and fold.kind(k) != FOLD_RUN:
                if fold.kind(k) == FOLD_KEPT:
                    var kept_handle = s._leaf(fold.words(k), fold.shape(k), False)
                    temps.append(kept_handle)
                    vals.append(kept_handle)
                else:
                    vals.append(-1)  # (read by constants alone, none of which runs: no handle)
                comptime if placed:
                    places.skipped(s.tape, k)  # lane w1218: the plan is told the node did not run (the next node's flag)
                continue
        hs.clear()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over node arguments
            var rf = p.args[j]
            hs.append(phs[-rf - 1] if rf < 0 else vals[rf])
        ref node = prepared.nodes[k]
        if node.random_order >= 0:  # dropout, or a scan's key (nn-blocks-scan; autograd/program_replay_metadata.mojo)
            if step >= 0:
                # Advance from the original captured key, never from the prior
                # replay's updated counter. Preserve branch/operation separation.
                node.ints[len(node.ints) - 1] = node.original_last_int + random_key_advance(
                    step, stride, random_offset, node.random_order)
            elif len(node.ints) != 0:
                # A later inference/predicate replay must see the original key.
                node.ints[len(node.ints) - 1] = node.original_last_int
        comptime if placed:
            before = s.tape.slots_taken()
            recorded = s.tape.nodes_recorded()
        var h = s._program_op(node.source, p.code[k], hs, node.ints, node.fs)
        temps.append(h)
        vals.append(h)
        comptime if folding:
            if fold.kind(k) == FOLD_KEPT:
                # the fit's first step (a live fold did not run this node): the words, once, into a buffer of the fit
                var kept_shape = s.shape_nd(h)
                # (lane w1233: taken unfilled: the copy below writes every word of it before anything reads one, so the
                # fill of zeros `alloc` queues, a launch a kept constant a fit, bought nothing)
                var kept_words = s.ex.alloc_unfilled(max(kept_shape.count(), 1))
                var kept_copy = Args()
                kept_copy.p0 = s.tape.value_of(s.ex, s.tensor(h))
                kept_copy.p1 = kept_words
                s.ex.launch[OP_COPY](kept_copy, kept_shape.count())
                fold.keep(k, kept_words, kept_shape)
        comptime if placed:
            places.ran(s.tape, k, before, recorded, s.tensor(h)._index)
    comptime if folding:
        fold.finish()
    var outputs = List[Int]()
    for j in range(len(p.outs)):  # driver-loop: over program outputs
        var rf = p.outs[j]
        outputs.append(phs[-rf - 1] if rf < 0 else vals[rf])
    return outputs^


# TOMBSTONE: MOJOLEARN_CNN_FAST_FLAT_UPDATE (PROGRAM_FLAT_UPDATE, replay_values_flat, the flat buffers of
# train_program_control and its `flat_update` argument: Program.fit kept the trained tensors, gradients and moments
# in flat buffers and stepped them with one optimizer launch a minibatch; NOISE, A/B round 2 NVIDIA L40S, wheel
# 0c68d6cd27, job nvc-ab-20261119T154232Z-0642a5, both cells on NUMA node 1, digests and quality equal: cnn-clf fit
# 187.1 -> 181.4 ms, 0.97, where the row's two bases in the job are 187.1 and 208.9; driver widths 0.98, 0.98 against
# candidates 3 % apart) deleted 2026-11-19 by lane/fx-verdicts4; code recoverable at 8f3f639b13.
# Restore: git apply experiments/removed/MOJOLEARN_CNN_FAST_FLAT_UPDATE.patch; record in docs/TOMBSTONES.md.


def program_loss[E: Exec](
    mut tape: Tape, mut ex: E, output: Tensor, target: Tensor, kind: Int, delta: Float32,
) raises -> Tensor:
    if kind == 0:
        if tape.rows(output) * tape.cols(output) != 1:
            raise Error("loss='output' requires one scalar program output")
        return output
    if kind == 1:
        return mse(tape, ex, output, target)
    if kind == 2:
        return mae(tape, ex, output, target)
    if kind == 3:
        return huber(tape, ex, output, target, delta)
    if kind == 4:
        return binary_cross_entropy_with_logits(tape, ex, output, target)
    if kind == 5:
        return cross_entropy(tape, ex, output, target)
    raise Error("unknown program loss")


def release_training_buffers[E: Exec](
    mut ex: E, full: List[FP], batches: List[FP], ty: Optional[FP], yb: Optional[FP],
    indices: Optional[FP], batch_losses: Optional[FP], losses: Optional[FP],
) raises:
    for k in range(len(full)):  # driver-loop: over acquired full input buffers
        ex.free(full[k])
    for k in range(len(batches)):  # driver-loop: over acquired minibatch buffers
        ex.free(batches[k])
    for buffer in [ty, yb, indices, batch_losses, losses]:  # driver-loop: over nullable setup buffer owners
        if buffer:
            ex.free(buffer.value())


def minibatch_rows(start: Int, n: Int, batch: Int) -> Int:
    """Rows of the optimizer minibatch that starts at row `start` of an epoch
    of `n` rows cut into batches of `batch` rows (the last one may be short).
    Shared scaffolding of Program.fit and the distributed and partitioned fit
    loops; their arithmetic (fold order, loss weighting) stays their own."""
    return min(batch, n - start)


struct _FitMark(Copyable, Movable):
    """The host scalars of Program.fit at the start of one epoch (lane x1b):
    the schedule's epoch, the branch counts, and each trained parameter's
    optimizer step count and running bias-correction products. An epoch
    enqueued past the stop advanced them; the loop puts the first such
    epoch's mark back."""
    var epoch: Int
    var true_batches: Int
    var false_batches: Int
    var t: List[Int]
    var pw1: List[Float32]
    var pw2: List[Float32]
    var mu_prod: List[Float32]

    def __init__[E: Exec & Movable & Deinitable](
        out self, s: OpsSession[E], oi: Int, states: List[Int], true_batches: Int, false_batches: Int,
    ):
        self.epoch = s.opts[oi].epoch
        self.true_batches = true_batches
        self.false_batches = false_batches
        self.t = List[Int]()
        self.pw1 = List[Float32]()
        self.pw2 = List[Float32]()
        self.mu_prod = List[Float32]()
        for j in range(len(states)):  # driver-loop: over the fit's parameters (host optimizer scalars)
            var si = states[j]
            if si >= 0:
                self.t.append(s.opt_states[si].t)
                self.pw1.append(s.opt_states[si].pw1)
                self.pw2.append(s.opt_states[si].pw2)
                self.mu_prod.append(s.opt_states[si].mu_prod)
            else:
                self.t.append(0)
                self.pw1.append(Float32(0.0))
                self.pw2.append(Float32(0.0))
                self.mu_prod.append(Float32(0.0))

    def restore[E: Exec & Movable & Deinitable](self, mut s: OpsSession[E], oi: Int, states: List[Int]):
        s.opts[oi].epoch = self.epoch
        for j in range(len(states)):  # driver-loop: over the fit's parameters (host optimizer scalars)
            var si = states[j]
            if si >= 0:
                s.opt_states[si].t = self.t[j]
                s.opt_states[si].pw1 = self.pw1[j]
                s.opt_states[si].pw2 = self.pw2[j]
                s.opt_states[si].mu_prod = self.mu_prod[j]


def _free_loop_owned[E: Exec](mut ex: E, owned: List[FP]) raises:
    for k in range(len(owned)):  # driver-loop: over the fit loop's register block and shadows
        ex.free(owned[k])


struct FitExtras(Movable):
    """What Program.fit adds for a fit that asks (lane scvi-2, 2026-11-29): a per-step scalar SCHEDULE and a
    VALIDATION pass with its curve and its early stopping. `train_program_extras` hands it to the loop's EXTRAS
    instance (`_train_program_control[..., extras=True]`), chosen once per fit like the grouped, custom and streamed
    instances: every other fit runs the instance it ran before and never reads this struct.

    SCHEDULE. `schedule_param` is the handle of one (1, 1) parameter of the program that is NOT trained; before each
    optimizer step its word is written (one OP_FILL launch) with
        v = start + (end - start) * u / warmup  while u < warmup,  v = end  after (and when warmup is 0),
    u the optimizer's epoch (`schedule_steps` False: once per epoch, before its first step) or the optimizer steps
    taken so far (`schedule_steps` True: before every step). It is scvi-tools' `_compute_kl_weight` (TrainingPlan:
    n_epochs_kl_warmup / n_steps_kl_warmup, min_kl_weight, max_kl_weight): float64 on the host, rounded once to
    float32; the host computes it, so every vendor writes the same word. The optimizer's epoch and step counts are
    the fit's resumable clock (a second fit continues the ramp where the first stopped).

    VALIDATION. `val_srcs` / `val_shapes` (and `val_target` with a named loss) are held-out rows, one array per
    program input with the training inputs' trailing widths; `val_device` as Program.fit's `device_srcs`. Every
    `val_every` epochs, after the epoch's steps, the program `val_program` (0: the trained program; any program of
    the session with the same inputs and one output, typically the evaluation capture: batch norm on its running
    statistics, no dropout) is replayed with no gradient over the held-out rows in minibatches of the fit's
    batch size, in row order, read in place (no gather, no copy); its rows-weighted mean loss is the epoch's
    validation loss (written to `val_curve`, `epochs` float32 words, NaN for an epoch not validated). With
    `n_iter_no_change` > 0 the stopping rule (OP_LOOP_FIT_TICK, scikit-learn's `tol` rule) reads the VALIDATION
    loss instead of the training loss, which then needs `val_every` 1 (scvi-tools' early_stopping monitors
    elbo_validation every epoch with patience = n_iter_no_change and min_delta = tol; the rule counts an epoch as
    stalled when loss > best - tol, Lightning's when loss >= best - min_delta: the two differ only at equality).

    The remaining fields are the loop's own scratch for this fit (filled at admission, freed with the loop's
    buffers): the caller leaves them at their defaults."""
    var schedule_param: Int
    var schedule_start: Float64
    var schedule_end: Float64
    var schedule_warmup: Int
    var schedule_steps: Bool
    var val_srcs: List[CastIn]
    var val_shapes: List[ShapeN]
    var val_target: CastIn
    var val_program: Int
    var val_every: Int
    var val_curve: Int
    var val_device: Bool
    # lane scvi-3: one program input read from a CSR matrix on the executor (-1: none). Its training rows are
    # csr_table[order[...]] (the table: float32 row numbers, the first rows of the training split), its held-out
    # rows csr_table[csr_val_offset + ...]; each minibatch is densified on the device (spf_csr_rows_into), never
    # the whole matrix. The input's `srcs` / `val_srcs` entries carry only its shape (their address is unread).
    var csr_input: Int
    var csr: SpfCsr
    var csr_table: FP
    var csr_val_offset: Int
    # the loop's scratch (lane scvi-2: resolved once per fit, never per batch)
    var sched_j: Int
    var has_val: Bool
    var val_rows: Int
    var val_batches: Int
    var val_inputs: List[FP]
    var val_in_run: List[FP]
    var val_ty: FP
    var val_bl: FP
    var val_losses: FP
    var val_params: List[FP]
    var val_trainable: List[Bool]
    var val_phs: List[Int]
    var val_shapes_run: List[ShapeN]
    var val_prog: OpsProgram
    var val_replay: PreparedProgramReplay
    var csr_val_rows: FP  # the held-out minibatch of the CSR input, densified (bs rows)

    def __init__(out self):
        self.schedule_param = 0
        self.schedule_start = 0.0
        self.schedule_end = 0.0
        self.schedule_warmup = 0
        self.schedule_steps = False
        self.val_srcs = List[CastIn]()
        self.val_shapes = List[ShapeN]()
        self.val_target = CastIn.f32_c(0, 1, 1)
        self.val_program = 0
        self.val_every = 1
        self.val_curve = 0
        self.val_device = False
        self.csr_input = -1
        self.csr = spf_no_csr()
        self.csr_table = dummy_ptr()
        self.csr_val_offset = 0
        self.sched_j = -1
        self.has_val = False
        self.val_rows = 0
        self.val_batches = 0
        self.val_inputs = List[FP]()
        self.val_in_run = List[FP]()
        self.val_ty = dummy_ptr()
        self.val_bl = dummy_ptr()
        self.val_losses = dummy_ptr()
        self.val_params = List[FP]()
        self.val_trainable = List[Bool]()
        self.val_phs = List[Int]()
        self.val_shapes_run = List[ShapeN]()
        self.val_prog = OpsProgram()
        self.val_replay = PreparedProgramReplay()
        self.csr_val_rows = dummy_ptr()


@always_inline
def fit_schedule_value(start: Float64, end: Float64, warmup: Int, u: Int) -> Float32:
    """The schedule's word at clock `u` (FitExtras): scvi-tools `_compute_kl_weight`, float64, rounded once."""
    if warmup > 0 and u < warmup:
        # lane w102-census-rest (2026-12-14, census cpc1-0022: fused 8/0 here on every target's host code): the product
        # is pinned (two roundings on every column) so no backend fuses it with `+ start`; bits change (every column).
        return Float32(identical_mul64(end - start, Float64(u) / Float64(warmup)) + start)
    return Float32(end)


def _fit_schedule_write[E: Exec & Movable & Deinitable](mut s: OpsSession[E], dst: FP, value: Float32) raises:
    var fa = Args()
    fa.p0 = dst
    fa.f0 = value
    s.ex.launch[OP_FILL](fa, 1)


def _fit_extras_admit[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, mut ext: FitExtras, trainable: List[Bool],
    widths: List[Int], tcols: Int, loss_kind: Int, n_iter_no_change: Int, epochs: Int, bs: Int,
    conditional: Bool, mut owned: List[FP],
) raises:
    """Admit a FitExtras once per fit (the EXTRAS instance only) and take its buffers; every buffer goes to `owned`
    (the loop's register block list), which both exits of the loop free."""
    if conditional:
        raise Error("ValueError: Program.fit: a schedule or validation does not combine with a conditional program")
    ext.sched_j = -1
    if ext.schedule_param != 0:
        for j in range(len(p.params)):  # driver-loop: over captured parameters, once per fit
            if p.params[j] == ext.schedule_param:
                ext.sched_j = j
        if ext.sched_j < 0:
            raise Error("ValueError: Program.fit schedule: the scheduled tensor is not a parameter of this program")
        if trainable[ext.sched_j]:
            raise Error("ValueError: Program.fit schedule: the scheduled tensor is also trained; leave it out of "
                        + "the trained parameters")
        if p.param_shapes[ext.sched_j].count() != 1 or s.int_words[s._slot(p.params[ext.sched_j])]:
            raise Error("ValueError: Program.fit schedule: the scheduled tensor must be one float32 value")
        if ext.schedule_warmup < 0:
            raise Error("ValueError: Program.fit schedule: the warm-up must be a nonnegative integer")
    if ext.csr_input >= 0:
        # lane scvi-3: the CSR input, once per fit
        var k = ext.csr_input
        if k >= p.n_in or p.in_kinds[k] == PROGRAM_IN_IDS or ext.csr.rows < 1 or widths[k] != ext.csr.cols:
            raise Error("ValueError: Program.fit: a sparse input must be a float32 program input with the "
                        + "matrix's width")
    ext.has_val = len(ext.val_srcs) > 0
    if not ext.has_val:
        if ext.val_curve != 0:
            raise Error("ValueError: Program.fit: a validation curve needs validation inputs")
        return
    if ext.val_every < 1:
        raise Error("ValueError: Program.fit validation: check every must be a positive integer")
    if n_iter_no_change > 0 and ext.val_every != 1:
        raise Error("ValueError: Program.fit validation: early stopping on the validation loss validates every "
                    + "epoch (check every 1)")
    if ext.val_program == 0:
        ext.val_prog = p.copy()
    else:
        ext.val_prog = s.program(ext.val_program)
    var vp = ext.val_prog.copy()  # once per fit: the admitted snapshot's metadata, read below
    if len(ext.val_srcs) != p.n_in or vp.n_in != p.n_in or len(vp.outs) != 1 or len(ext.val_shapes) != p.n_in:
        raise Error("ValueError: Program.fit validation needs one held-out array per program input and a "
                    + "validation program with the trained program's inputs and one output")
    var nv = ext.val_shapes[0].d[0]
    if nv < 1:
        raise Error("ValueError: Program.fit validation needs at least one held-out row")
    for k in range(p.n_in):  # driver-loop: over program inputs (held-out shape contracts, once per fit)
        var sh = ext.val_shapes[k]
        if (sh.ndim != p.in_shapes[k].ndim or sh.d[0] != nv or sh.count() // nv != widths[k]
                or vp.in_kinds[k] != p.in_kinds[k]):
            raise Error("ValueError: Program.fit validation: held-out input " + String(k) + " must have the "
                        + "training input's rank, kind and width and the held-out row count")
    if loss_kind != 0 and (ext.val_target.rows != nv or ext.val_target.cols != tcols):
        raise Error("ValueError: Program.fit validation targets must have one row per held-out row and the "
                    + "training targets' width")
    ext.val_rows = nv
    ext.val_inputs.clear()
    for k in range(p.n_in):  # driver-loop: over program inputs (held-out arrays, uploaded once per fit)
        if k == ext.csr_input:
            ext.val_inputs.append(dummy_ptr())  # lane scvi-3: densified per held-out minibatch
            continue
        if ext.val_device:
            if p.in_kinds[k] == PROGRAM_IN_IDS or not ext.val_srcs[k].is_f32_c():
                raise Error("Program.fit: device-resident validation inputs are float32 in C order")
            ext.val_inputs.append(FP(unsafe_from_address=ext.val_srcs[k].addr))
            continue
        var buf = s.ex.alloc(ext.val_srcs[k].count())
        owned.append(buf)
        ext.val_inputs.append(buf)
        if p.in_kinds[k] == PROGRAM_IN_IDS:
            upload_cast_i32(s.ex, buf, ext.val_srcs[k], "program ids")
        else:
            upload_cast(s.ex, buf, ext.val_srcs[k])
    ext.val_ty = s.ex.alloc(max(1, nv * tcols))
    owned.append(ext.val_ty)
    if loss_kind != 0:
        upload_cast(s.ex, ext.val_ty, ext.val_target)
    ext.val_params = parameter_buffers(s, vp)
    ext.val_trainable = List[Bool](length=len(vp.params), fill=False)
    ext.val_shapes_run = ext.val_shapes.copy()
    ext.val_replay = PreparedProgramReplay(vp)
    ext.val_batches = (nv + bs - 1) // bs
    ext.val_bl = s.ex.alloc(ext.val_batches)  # one word a held-out minibatch
    owned.append(ext.val_bl)
    ext.val_in_run = List[FP](capacity=p.n_in)
    if ext.csr_input >= 0:
        ext.csr_val_rows = s.ex.alloc(bs * ext.csr.cols)  # one held-out minibatch of the sparse input
        owned.append(ext.csr_val_rows)
    ext.val_losses = s.ex.alloc(epochs)
    owned.append(ext.val_losses)
    var nan = Args()
    nan.p0 = ext.val_losses
    nan.f0 = bitcast[DType.float32](UInt32(0x7FC00000))
    s.ex.launch[OP_FILL](nan, epochs)  # an epoch not validated keeps NaN in the validation curve


def _fit_validate[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], mut ext: FitExtras, bs: Int, tcols: Int, loss_kind: Int, delta: Float32,
    mut temps: List[Int], epoch_index: Int, words: FP,
) raises -> FP:
    """One validation pass (FitExtras): the held-out rows in minibatches of `bs`, no gradient; returns the device
    word of the rows-weighted mean loss, committed behind the epoch's gate to the validation curve. Leaves the
    tape recording, as the loop expects at its next minibatch."""
    var nv = ext.val_rows
    var nvb = ext.val_batches
    for vb in range(nvb):  # driver-loop: over held-out minibatches
        var start = vb * bs
        var count = minibatch_rows(start, nv, bs)
        s._drop_temps(temps)
        temps.clear()
        s.tape.reset()
        s.tape.no_grad()
        ext.val_in_run.clear()
        for k in range(len(ext.val_inputs)):  # driver-loop: over program inputs (in-place views, no copy)
            if k == ext.csr_input:
                # lane scvi-3: the sparse input's held-out minibatch, densified on the device (two launches)
                spf_csr_rows_into(s.ex, ext.csr, ext.csr_table, ext.csr_val_offset, True, dummy_ptr(), False, start,
                                  count, ext.csr_val_rows)
                ext.val_in_run.append(ext.csr_val_rows)
            else:
                var width = ext.val_shapes[k].count() // nv
                ext.val_in_run.append(ext.val_inputs[k].unsafe_offset(start * width))
            ext.val_shapes_run[k].d[0] = count
        ext.val_phs.clear()
        var outs = replay_values_prepared(s, ext.val_prog, ext.val_replay, ext.val_in_run, ext.val_shapes_run,
                                          ext.val_params, ext.val_trainable, temps, ext.val_phs)
        var out = s.tensor(outs[0])
        var y = s.tape.variable(s.ex, ext.val_ty.unsafe_offset(start * tcols), count, max(1, tcols), False)
        var loss = program_loss(s.tape, s.ex, out, y, loss_kind, delta)
        var weighted = s.tape.scale(s.ex, loss, Float32(count))
        var a = Args()
        a.p0 = s.tape.value(weighted)
        a.p1 = ext.val_bl.unsafe_offset(vb)
        s.ex.launch[OP_COPY](a, 1)
    var terms = s.tape.variable(s.ex, ext.val_bl, 1, nvb, False)
    var average = s.tape.scale(s.ex, s.tape.sum(s.ex, terms), identical_div(Float32(1), Float32(nv)))
    var c = Args()
    c.p0 = s.tape.value(average)
    c.p1 = ext.val_losses.unsafe_offset(epoch_index)
    c.p2 = words
    s.ex.launch[OP_LOOP_COMMIT](c, 1)
    s.tape.record()
    return s.tape.value(average)


def train_program_extras[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, srcs: List[CastIn], shapes: List[ShapeN],
    target: CastIn, loss_kind: Int, delta: Float32, optimizer: Int, parameters: List[Int],
    epochs: Int, batch: Int, shuffle_rows: Bool, seed: UInt64, curve: FP,
    tol: Float32, n_iter_no_change: Int, mut extras: FitExtras,
    step_curve: Int = 0, loop_words: Int = 0, device_srcs: Bool = False, scaler_address: Int = 0,
) raises -> Tuple[Int, Int, Int]:
    """Program.fit with a schedule and / or a validation pass (FitExtras, lane scvi-2): the loop's EXTRAS
    instance, chosen here once per fit as `train_program_control` chooses its instance (grouped, custom). Returns
    as `train_program_control`; the validation curve is written to `extras.val_curve` after the loop. The held-out
    buffers are freed before returning; `extras` keeps no executor memory. Lane w1065: `scaler_address` not 0 is an
    enabled GradScaler's state (Program.fit(grad_scaler=); the session member's fit alone gives one)."""
    var address = Int(Pointer(to=extras))
    if scaler_address != 0:
        return train_program_scaled(s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs,
                                    batch, shuffle_rows, seed, curve, scaler_address, tol, n_iter_no_change,
                                    extras_address=address)
    var grouped = optimizer >= 1 and optimizer <= len(s.opts) and s.opts[optimizer - 1].pg >= 0
    var custom = s.cbw.holds_rules() or _fit_may_record_custom(s.programs[s._program_index(pid)])
    if extras.val_program > 0:
        custom = custom or _fit_may_record_custom(s.programs[s._program_index(extras.val_program)])
    comptime if GRAPH_STEP_CHECKPOINT:
        custom = custom or _fit_description_custom(s, pid)  # lane w1200b: the step's kept description (below)
    var none = List[Int]()
    if grouped:
        if custom:
            return _train_program_control[E, True, True, False, True](
                s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
                seed, curve, 0, 0, tol, n_iter_no_change, step_curve, none, loop_words, device_srcs, 0, 0, address)
        return _train_program_control[E, True, False, False, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
            seed, curve, 0, 0, tol, n_iter_no_change, step_curve, none, loop_words, device_srcs, 0, 0, address)
    if custom:
        return _train_program_control[E, False, True, False, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
            seed, curve, 0, 0, tol, n_iter_no_change, step_curve, none, loop_words, device_srcs, 0, 0, address)
    return _train_program_control[E, False, False, False, True](
        s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
        seed, curve, 0, 0, tol, n_iter_no_change, step_curve, none, loop_words, device_srcs, 0, 0, address)


def train_program_kept[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, srcs: List[CastIn], shapes: List[ShapeN], optimizer: Int, parameters: List[Int],
    epochs: Int, batch: Int, shuffle_rows: Bool, seed: UInt64, curve: FP, mut keep: FitKeep, device_srcs: Bool = False,
) raises -> Tuple[Int, Int, Int]:
    """Program.fit of a program whose output is its loss, every step KEPT in `keep` (lane w1446; the loop's KEPT instance,
    chosen here once a fit as `train_program_control` chooses its instance): the steps are `train_program_control`'s of the
    same arguments, word for word, and the fit's transpose reads what was kept (autograd/program_fit_back.mojo, which
    opens `keep` for epochs * batches steps and admits the optimizer). No condition, no stopping rule, no target: a step
    that could be undone or skipped has no transpose here. Returns as `train_program_control`."""
    var address = Int(Pointer(to=keep))
    if optimizer >= 1 and optimizer <= len(s.opts) and s.opts[optimizer - 1].pg >= 0:
        raise Error("ValueError: Program.fit: the gradient of a fit is taken for an optimizer without parameter groups")
    var custom = s.cbw.holds_rules() or _fit_may_record_custom(s.programs[s._program_index(pid)])
    comptime if GRAPH_STEP_CHECKPOINT:
        custom = custom or _fit_description_custom(s, pid)  # (as `train_program_control`: the step's kept description)
    var none = List[Int]()
    if custom:
        return _train_program_control[E, False, True, False, False, False, False, True](
            s, pid, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1.0), optimizer, parameters, epochs, batch, shuffle_rows,
            seed, curve, 0, 0, Float32(0.0), 0, 0, none, 0, device_srcs, 0, 0, 0, 0, 0, 0, address)
    return _train_program_control[E, False, False, False, False, False, False, True](
        s, pid, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1.0), optimizer, parameters, epochs, batch, shuffle_rows,
        seed, curve, 0, 0, Float32(0.0), 0, 0, none, 0, device_srcs, 0, 0, 0, 0, 0, 0, address)


#: lane driver-gaps: a periodic checkpoint writer's C signature: the ProgramFitPeriod's address in, 0 written / 1
#: refused (the words in its `error`)
comptime ProgramPeriodCall = def(Int) thin abi("C") -> Int


struct ProgramFitPeriod(Movable):
    """Lane driver-gaps (2026-12-08): the words of `Program.fit(arrays, checkpoint_every=k, checkpoint_path=p)`,
    made once a fit by the session member (autograd/session_fit_member.mojo `_program_fit`): the writer (`call[0]`,
    which builds THE ARRAY POSITION from these words and calls autograd/program_training_checkpoint.mojo
    `program_training_save_at`), the period, the batches since the last write, the session, program and optimizer,
    the file, the order's words (rows, batch_size, shuffle, seed), and the position the loop sets before each write
    (`epoch`, `batch`; batch 0: an epoch boundary). This module imports nothing of the writer: the call is a C
    function value, so the loop writes without an import cycle."""
    var call: List[ProgramPeriodCall]
    var every: Int
    var since: Int
    var sid: Int
    var pid: Int
    var optimizer: Int
    var path: String
    var rows: Int
    var batch_size: Int
    var shuffle: Bool
    var seed: UInt64
    var epoch: Int
    var batch: Int
    var written: Int
    var error: String
    var context: Int  # the writer's own address word (0 for the session member's writer; a native check's record)
    var scaler: Int  # lane w1065: the fit's enabled GradScaler (its AmpScaler's address), saved with the state; 0: none

    def __init__(out self):
        self.context = 0
        self.scaler = 0
        self.call = List[ProgramPeriodCall]()
        self.every = 0
        self.since = 0
        self.sid = 0
        self.pid = 0
        self.optimizer = 0
        self.path = String("")
        self.rows = 0
        self.batch_size = 0
        self.shuffle = False
        self.seed = 0
        self.epoch = 0
        self.batch = 0
        self.written = 0
        self.error = String("")


def program_fit_period_call(period: Int) raises:
    """Write the period's checkpoint now; its refusal raised in its own words."""
    var p = Pointer[ProgramFitPeriod, MutUntrackedOrigin](unsafe_from_address=period)
    if len(p[].call) != 1:
        raise Error("RuntimeError: mojolearn core: Program.fit's checkpoint period has no writer")
    var entry = p[].call[0]
    if entry(period) != 0:
        raise Error(p[].error)


def _period_write[E: Exec & Movable & Deinitable](mut s: OpsSession[E], mut held: Tape, period: Int) raises:
    """Lane driver-gaps: a period's write from inside the fit loop. The loop trains on the swapped tapes (its own
    recording tape in `s.tape`, the session's tensors in `held`); the writer reads the session's tensors, so the
    tapes go back for the write and are swapped again after it (also when the write fails: the loop's own error
    path expects the training form). The queue is drained first: the write reads the stepped parameters."""
    s.ex.sync()
    swap(held, s.tape)
    swap(held, s.prog_tape)
    var failed = String("")
    try:
        program_fit_period_call(period)
    except err:
        failed = String(err)
    swap(held, s.prog_tape)
    swap(held, s.tape)
    if failed.byte_length() > 0:
        raise Error(failed)


def train_program_control[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, srcs: List[CastIn], shapes: List[ShapeN],
    target: CastIn, loss_kind: Int, delta: Float32, optimizer: Int, parameters: List[Int],
    epochs: Int, batch: Int, shuffle_rows: Bool, seed: UInt64, curve: FP,
    condition_id: Int, otherwise_id: Int, tol: Float32 = Float32(0.0), n_iter_no_change: Int = 0,
    step_curve: Int = 0, grads_out: List[Int] = List[Int](), loop_words: Int = 0,
    device_srcs: Bool = False, period: Int = 0, array_first: Int = 0,
) raises -> Tuple[Int, Int, Int]:
    """Program.fit (the loop is `_train_program_control`, documented there).

    Lane driver-gaps (2026-12-08): `period` (0: none) is the address of a ProgramFitPeriod
    (`Program.fit(arrays, checkpoint_every=, checkpoint_path=)`): the PERIODIC instance, chosen here once a fit,
    writes the training checkpoint every `every` batches at a batch boundary; every fit without it runs the instances
    it ran before. `array_first` (0: an epoch's start) is THE ARRAY POSITION a resumed fit continues at: the first
    epoch starts at that batch (autograd/program_training_checkpoint.mojo).

    nn-blocks-zerocost (2026-11-25): what the batch loop does for a grouped optimizer (lane nn-blocks-pg) and for a
    graph that may hold a user-defined backward rule (lane nn-blocks-cbw) is decided here, once per fit, as the
    loop's instance: the instance for an ungrouped optimizer and a graph without custom nodes is the loop as it was
    (no per-batch or per-epoch test). The two tests below repeat no admission: an invalid optimizer or program
    raises inside the loop's function in its own order."""
    if period != 0:
        if condition_id > 0 or otherwise_id > 0 or n_iter_no_change > 0 or step_curve != 0 or len(grads_out) != 0:
            raise Error("ValueError: Program.fit(checkpoint_every=) on arrays trains a plain fit: no condition, "
                        + "tol / n_iter_no_change (a stop may undo epochs after a checkpoint), step losses or "
                        + "exported gradients")
    if array_first > 0 and (n_iter_no_change > 0 or step_curve != 0):
        raise Error("ValueError: Program.fit continues a checkpoint taken inside an epoch without tol: the stopping "
                    + "rule reads whole epochs")
    var grouped = optimizer >= 1 and optimizer <= len(s.opts) and s.opts[optimizer - 1].pg >= 0
    # a custom node is recorded by a replayed OPS_CUSTOM_VJP node, or by one inside a scan's cell
    var custom = s.cbw.holds_rules() or _fit_may_record_custom(s.programs[s._program_index(pid)])
    if condition_id > 0 and otherwise_id > 0:
        custom = (custom or _fit_may_record_custom(s.programs[s._program_index(condition_id)])
                  or _fit_may_record_custom(s.programs[s._program_index(otherwise_id)]))
    comptime if GRAPH_STEP_CHECKPOINT:
        custom = custom or _fit_description_custom(s, pid)  # lane w1200b: the step's kept description (below)
    if period != 0:
        # lane driver-gaps: the PERIODIC instances (one compare a fit; none a batch for the others)
        if grouped:
            if custom:
                return _train_program_control[E, True, True, False, False, False, True](
                    s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
                    seed, curve, condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words,
                    device_srcs, 0, 0, 0, 0, period, array_first)
            return _train_program_control[E, True, False, False, False, False, True](
                s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
                seed, curve, condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words,
                device_srcs, 0, 0, 0, 0, period, array_first)
        if custom:
            return _train_program_control[E, False, True, False, False, False, True](
                s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
                seed, curve, condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words,
                device_srcs, 0, 0, 0, 0, period, array_first)
        return _train_program_control[E, False, False, False, False, False, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
            seed, curve, condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words,
            device_srcs, 0, 0, 0, 0, period, array_first)
    if grouped:
        if custom:
            return _train_program_control[E, True, True, False](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows, seed, curve,
            condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words, device_srcs, 0, 0,
            0, 0, 0, array_first)
        return _train_program_control[E, True, False, False](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows, seed, curve,
            condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words, device_srcs, 0, 0,
            0, 0, 0, array_first)
    if custom:
        return _train_program_control[E, False, True, False](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows, seed, curve,
            condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words, device_srcs, 0, 0,
            0, 0, 0, array_first)
    return _train_program_control[E, False, False, False](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows, seed, curve,
            condition_id, otherwise_id, tol, n_iter_no_change, step_curve, grads_out, loop_words, device_srcs, 0, 0,
            0, 0, 0, array_first)


def train_program_source[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, mut stream: BatchSource, loss_kind: Int, delta: Float32, optimizer: Int,
    parameters: List[Int], epochs: Int, max_steps: Int, curve: FP, condition_id: Int, otherwise_id: Int,
    scaler_address: Int = 0,
) raises -> Tuple[Int, Int, Int]:
    """Program.fit(source=) (lane batch-source, 2026-11-25): the fit loop's STREAMED instance
    (`_train_program_control[..., streamed=True]`), chosen once per fit like the grouped and custom instances, so a
    fit that passes arrays runs the instance it ran before. The batches come from `stream`
    (autograd/batch_source.mojo) at its consumed position: one loop iteration is the rest of the source's current
    epoch (at most `max_steps` batches in the whole call when > 0); the next batch is read ahead after each step is
    queued; `stream.epoch` / `stream.consumed` are left at the consumed position. Returns as
    `train_program_control`. Lane w1065: `scaler_address` not 0 is an enabled GradScaler's state (no condition)."""
    var srcs = List[CastIn]()
    var shapes = List[ShapeN]()
    var target = CastIn.f32_c(0, 1, 1)
    var address = Int(Pointer(to=stream))
    if scaler_address != 0:
        return train_program_scaled(s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, 1,
                                    False, 0, curve, scaler_address, stream_address=address, max_steps=max_steps)
    var grouped = optimizer >= 1 and optimizer <= len(s.opts) and s.opts[optimizer - 1].pg >= 0
    var custom = s.cbw.holds_rules() or _fit_may_record_custom(s.programs[s._program_index(pid)])
    if condition_id > 0 and otherwise_id > 0:
        custom = (custom or _fit_may_record_custom(s.programs[s._program_index(condition_id)])
                  or _fit_may_record_custom(s.programs[s._program_index(otherwise_id)]))
    comptime if GRAPH_STEP_CHECKPOINT:
        custom = custom or _fit_description_custom(s, pid)  # lane w1200b: the step's kept description (below)
    var none = List[Int]()
    if grouped:
        if custom:
            return _train_program_control[E, True, True, True](
                s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, 1, False, 0, curve,
                condition_id, otherwise_id, Float32(0.0), 0, 0, none, 0, False, address, max_steps)
        return _train_program_control[E, True, False, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, 1, False, 0, curve,
            condition_id, otherwise_id, Float32(0.0), 0, 0, none, 0, False, address, max_steps)
    if custom:
        return _train_program_control[E, False, True, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, 1, False, 0, curve,
            condition_id, otherwise_id, Float32(0.0), 0, 0, none, 0, False, address, max_steps)
    return _train_program_control[E, False, False, True](
        s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, 1, False, 0, curve,
        condition_id, otherwise_id, Float32(0.0), 0, 0, none, 0, False, address, max_steps)


def _fit_may_record_custom(p: OpsProgram) -> Bool:
    """Whether replaying `p` may record a custom-rule node: it holds OPS_CUSTOM_VJP, a scan (whose cell may, and
    which records one itself with checkpoint_every), a checkpointed segment (activation-ckpt) or a function node
    (lane w878: its derivative rule, or its refusal, is a custom node: autograd/function_rules.mojo)."""
    for k in range(p.n_nodes()):  # driver-loop: over captured operations, once per fit
        if (p.code[k] == OPS_CUSTOM_VJP or p.code[k] == OPS_SCAN or p.code[k] == OPS_CHECKPOINT
                or p.code[k] == OPS_SCAN_CKPT or p.code[k] == OPS_FUNCTION or p.code[k] == OPS_FUNCTION_OUTPUT
                or p.code[k] == 127):  # (lane w1418: the pull of a program that calls the library records its rules' nodes)
            return True
    return False


def _fit_description_custom[E: Exec & Movable & Deinitable](s: OpsSession[E], pid: Int) raises -> Bool:
    """Whether the description KEPT for the steps of a fit of program `pid` (autograd/program_kept.mojo
    `keep_training`, which the fit's entry asks before the fit) may record a custom-rule node where the captured program
    does not (lane w1200b): automatic checkpointing makes rows of a step's nodes checkpoint nodes, whose backward is a
    custom rule. THE DOUBT THIS SETTLES (~/mojolearn-evidence/w1200/checkpointing.md 5a.5): the fit's instance (with or
    without custom rules) is chosen HERE, at the entry, from the captured program, before the loop reads the
    description; so the choice also reads the kept description. A description kept for another trained set answers
    too: the instance with custom rules runs a graph without one as the other instance does. Once a fit, in a build
    with the checkpoint's define alone."""
    var at = s._program_index(pid)
    if len(s.program_replays[at]) > 0 and len(s.program_replays[at][0].trained) > 0:
        return _fit_may_record_custom(s.program_replays[at][0].trained[0].program)
    return False


def train_program_scaled[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, srcs: List[CastIn], shapes: List[ShapeN],
    target: CastIn, loss_kind: Int, delta: Float32, optimizer: Int, parameters: List[Int],
    epochs: Int, batch: Int, shuffle_rows: Bool, seed: UInt64, curve: FP, scaler_address: Int,
    tol: Float32 = Float32(0.0), n_iter_no_change: Int = 0, period: Int = 0, array_first: Int = 0,
    stream_address: Int = 0, max_steps: Int = 0, extras_address: Int = 0,
) raises -> Tuple[Int, Int, Int]:
    """lane mixed-precision2: Program.fit(grad_scaler=), the loop's SCALED instance (`_train_program_control`'s
    `scaled`): torch.amp.GradScaler around each minibatch's backward and step, on the device with nothing read back
    (autograd/amp.mojo, the bodies Sequential.compile(grad_scaler=) runs): the loss times the scale before the
    backward, every trained gradient unscaled after it (the found flag in the cell), then the optimizer's clip, the
    step scalars prepared once a step and every tensor's update gated, the scale updated. `scaler_address` is the
    GradScaler's host state (autograd/amp_scaler.mojo), read once before the loop and written back once after it.
    Lane core-asks (2026-12-08): an optimizer with parameter groups runs the GROUPED scaled instance.

    Lane w1065: what torch composes with a scaler, this instance does: every session optimizer with its clips
    (`_fit_scaled_step`), tensors that stand at different step counts (`_FitScaler.blocks`), user-defined backward
    rules (tested once a fit inside this instance), and the loop's other forms, one a call as for an unscaled fit:
    `period` (a ProgramFitPeriod: the checkpoint holds the scaler's state too), `array_first`, `n_iter_no_change`
    with `tol`, `stream_address` with `max_steps` (a BatchSource; no arrays) and `extras_address` (FitExtras: a
    schedule, a validation pass). fit_if takes no scaler."""
    var none = List[Int]()
    var grouped = optimizer >= 1 and optimizer <= len(s.opts) and s.opts[optimizer - 1].pg >= 0
    if stream_address != 0:
        if grouped:
            return _train_program_control[E, True, False, True, False, True](
                s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
                seed, curve, 0, 0, tol, n_iter_no_change, 0, none, 0, False, stream_address, max_steps, 0,
                scaler_address)
        return _train_program_control[E, False, False, True, False, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
            seed, curve, 0, 0, tol, n_iter_no_change, 0, none, 0, False, stream_address, max_steps, 0, scaler_address)
    if extras_address != 0:
        if grouped:
            return _train_program_control[E, True, False, False, True, True](
                s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
                seed, curve, 0, 0, tol, n_iter_no_change, 0, none, 0, False, 0, 0, extras_address, scaler_address)
        return _train_program_control[E, False, False, False, True, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
            seed, curve, 0, 0, tol, n_iter_no_change, 0, none, 0, False, 0, 0, extras_address, scaler_address)
    if period != 0:
        if grouped:
            return _train_program_control[E, True, False, False, False, True, True](
                s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
                seed, curve, 0, 0, tol, n_iter_no_change, 0, none, 0, False, 0, 0, 0, scaler_address, period,
                array_first)
        return _train_program_control[E, False, False, False, False, True, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows,
            seed, curve, 0, 0, tol, n_iter_no_change, 0, none, 0, False, 0, 0, 0, scaler_address, period, array_first)
    if grouped:
        return _train_program_control[E, True, False, False, False, True](
            s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows, seed,
            curve, 0, 0, tol, n_iter_no_change, 0, none, 0, False, 0, 0, 0, scaler_address, 0, array_first)
    return _train_program_control[E, False, False, False, False, True](
        s, pid, srcs, shapes, target, loss_kind, delta, optimizer, parameters, epochs, batch, shuffle_rows, seed, curve,
        0, 0, tol, n_iter_no_change, 0, none, 0, False, 0, 0, 0, scaler_address, 0, array_first)


comptime _ScalerRef = MutPointer[AmpScaler, MutUntrackedOrigin]


struct _FitScaler(Movable):
    """The SCALED fit's words (lane w1065), made once a fit; empty in every other instance.

    `cell` is the scaler's cell on the device. torch's scaler skips the whole optimizer.step, so every trained tensor
    shares the cell's flag; each tensor's step count is its own (torch's state['step']). Tensors of one configuration
    that stand at one count share their step scalars: they are one of `blocks` (`p_block` a tensor's). A fit whose
    trained tensors form ONE block (every fit without parameter groups whose tensors always stepped together) keeps no
    list and reads the cell's own words, one prepare thread a step; else each block has its words in the cell.
    `skipped` is the GradScaler's count of skipped steps before this fit: the key of a dropout is drawn from the
    batches trained (the taken steps and the skipped ones), so a fit continued with its scaler draws the masks the
    uninterrupted fit draws."""
    var cell: FP
    var blocks: List[AmpBlock]
    var p_block: List[Int]
    var skipped: Int
    var growth: Float32
    var backoff: Float32
    var interval: Int

    def __init__(out self):
        self.cell = dummy_ptr()
        self.blocks = List[AmpBlock]()
        self.p_block = List[Int]()
        self.skipped = 0
        self.growth = Float32(0.0)
        self.backoff = Float32(0.0)
        self.interval = 0


def _fit_scaler_open[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], mut amp: _FitScaler, trainable: List[Bool], states: List[Int], scaler_address: Int,
    p_oi: List[Int], p_group: List[Int],
) raises:
    """lane mixed-precision2: the scaler's cell on the device (once a fit): the scale and growth tracker of the
    GradScaler, the trained tensors' step counts and bias-correction products (`_FitScaler`)."""
    var sc = _ScalerRef(unsafe_from_address=scaler_address)
    amp.growth = sc[].growth_factor
    amp.backoff = sc[].backoff_factor
    amp.interval = sc[].growth_interval
    amp.skipped = Int(sc[].cell[AMP_CELL_SKIPPED])
    amp.p_block = List[Int](length=len(states), fill=0)
    for j in range(len(states)):  # driver-loop: over trained parameters (their blocks, once a fit)
        if not trainable[j]:
            continue
        var r = s.opt_states[states[j]]
        var block = AmpBlock(p_oi[j], p_group[j], r.t, r.pw1, r.pw2, r.mu_prod)
        var at = 0
        while at < len(amp.blocks) and not amp.blocks[at].same(block):  # small-loop(the blocks met so far)
            at += 1
        if at == len(amp.blocks):
            amp.blocks.append(block)
        amp.p_block[j] = at
    var scale = sc[].cell[AMP_CELL_SCALE]
    var tracker = amp_scaler_tracker(sc[])
    if len(amp.blocks) > 1:
        amp.cell = amp_cell_open_blocks(s.ex, scale, tracker, amp.skipped, amp.blocks)
        return
    var one = amp.blocks[0]
    amp.blocks.clear()
    amp.cell = amp_cell_open(s.ex, scale, tracker, amp.skipped, one.taken, one.pw1, one.pw2, one.mu)


def _fit_scaler_close[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], amp: _FitScaler, trainable: List[Bool], states: List[Int], scaler_address: Int,
) raises:
    """lane mixed-precision2: after the SCALED fit's last sync (and, lane w1065, before a periodic checkpoint), the
    cell back into the GradScaler (its scale, growth tracker and skipped steps; the flag clear) and into every trained
    tensor's optimizer state (the taken steps and their products: a skipped step advanced none of them): one
    download."""
    var w = List[Float32]()
    amp_cell_read(s.ex, amp.cell, w, len(amp.blocks))
    var sc = _ScalerRef(unsafe_from_address=scaler_address)
    sc[].cell[AMP_CELL_SCALE] = w[AMP_CELL_SCALE]
    sc[].cell[AMP_CELL_TRACKER] = w[AMP_CELL_TRACKER]
    sc[].cell[AMP_CELL_SKIPPED] = w[AMP_CELL_SKIPPED]
    for j in range(len(states)):  # driver-loop: over trained parameters (their optimizer states, once a fit)
        if not trainable[j]:
            continue
        ref r = s.opt_states[states[j]]
        if len(amp.blocks) == 0:
            r.t = Int(w[AMP_CELL_TAKEN])
            r.pw1 = w[AMP_CELL_PW1]
            r.pw2 = w[AMP_CELL_PW2]
            r.mu_prod = w[AMP_CELL_MU]
        else:
            var at = amp_group_at(amp.p_block[j])
            r.t = Int(w[at + AMP_GROUP_TAKEN])
            r.pw1 = w[at + AMP_GROUP_PW1]
            r.pw2 = w[at + AMP_GROUP_PW2]
            r.mu_prod = w[at + AMP_GROUP_MU]


def _period_write_scaled[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], mut held: Tape, period: Int, amp: _FitScaler, trainable: List[Bool], states: List[Int],
    scaler_address: Int,
) raises:
    """Lane w1065: a period's write from inside a SCALED fit: the GradScaler and the optimizer states receive the cell
    as the end of the fit writes them (one download, once a period), the writer saves both, and the host counts go
    back to the batches trained, which the loop's dropout keys read."""
    s.ex.sync()
    var counts = List[Int](length=len(states), fill=0)
    for j in range(len(states)):  # driver-loop: over trained parameters (their host counts, once a period)
        if trainable[j]:
            counts[j] = s.opt_states[states[j]].t
    _fit_scaler_close(s, amp, trainable, states, scaler_address)
    _period_write(s, held, period)
    for j in range(len(states)):  # driver-loop: over trained parameters (their host counts, once a period)
        if trainable[j]:
            s.opt_states[states[j]].t = counts[j]


def _fit_scaled_step[E: Exec & Movable & Deinitable, grouped: Bool](
    mut s: OpsSession[E], amp: _FitScaler, cfg: OptimizerConfig, p: OpsProgram, params: List[FP], phs: List[Int],
    selected: List[Bool], states: List[Int], p_oi: List[Int], p_group: List[Int], lr: Float32, rates: List[Float32],
) raises:
    """One step of the SCALED fit after GradScaler.unscale_ (lane w1065: one body for the grouped and the ungrouped
    instance, which each held one): the optimizer's clip on the unscaled gradients (torch's order: unscale_,
    clip_grad_norm_ / clip_grad_value_, step; one norm over every tensor of every group, the fold of an unscaled
    fit's clip), then GradScaler.step (each block's scalars once, every tensor's update gated on the device by the
    cell's flag) and GradScaler.update. A step with a gradient that is not finite changes no parameter and no state;
    its clipped gradients are never read. The host count advances a batch (the dropout keys' step); the taken count
    replaces it after the loop. Launches: what the two instances made, and with a clip its norm's and one a tensor."""
    if optimizer_clips(cfg):
        var chosen = List[Int]()
        for j in range(len(params)):  # driver-loop: over optimizer parameters
            if selected[j]:
                chosen.append(j)
        var clip_cell = s.opt_states[states[chosen[0]]].cell
        if cfg.clip_global:
            for c in range(len(chosen)):  # driver-loop: over the step's tensors (the norm's fold order)
                var cj = chosen[c]
                var cv = s._state_view(states[cj])
                clip_norm_accumulate(s.ex, cfg, cv, s.tape.gradient(s.tensor(phs[cj])), p.param_shapes[cj].count(),
                                     clip_cell, c, len(chosen))
        for c in range(len(chosen)):  # driver-loop: over the step's tensors (their gradients clipped in place)
            var ca = Args()
            ca.p0 = s.tape.gradient(s.tensor(phs[chosen[c]]))
            ca.p1 = clip_cell
            ca.i0 = (1 if cfg.clip_global else 0) + (2 if cfg.clip_value > Float32(0.0) else 0)
            ca.f0 = cfg.clip_value
            s.ex.launch[OP_NNO_CLIP_APPLY](ca, p.param_shapes[chosen[c]].count())
    var blocks = len(amp.blocks)
    # (every count is a block's own: the cell's shared one is Sequential's grouped step's and is not advanced here)
    for b in range(blocks):  # driver-loop: over the step's blocks (one prepare thread each)
        var bcfg = s.opts[amp.blocks[b].optimizer].cfg
        amp_prepare_group(s.ex, amp.cell, b, AMP_PREP_OPT, bcfg.kind, False,
                          rates[amp.blocks[b].group] if grouped else lr, bcfg.f1(), bcfg.f2(), bcfg.f7())
    var prepared = blocks > 0
    for j in range(len(params)):  # driver-loop: over optimizer parameter updates
        if not selected[j]:
            continue
        var si = states[j]
        var st = s._state_view(si)
        ref ucfg = s.opts[p_oi[j]].cfg
        var rate = rates[p_group[j]] if grouped else lr
        var scalars = 0
        if blocks > 0:
            scalars = amp_group_scalars_at(amp.p_block[j])
        elif not prepared:
            # one block: its scalars in the cell's own words, once, before its first tensor
            prepared = True
            amp_prepare_opt(s.ex, amp.cell, ucfg.kind, rate, ucfg.f1(), ucfg.f2(), ucfg.f7())
        amp_step_gated(s.ex, ucfg.kind, ucfg.flags(), rate, ucfg.f1(), ucfg.f2(), ucfg.eps, ucfg.weight_decay,
                       params[j], s.tape.gradient(s.tensor(phs[j])), st.s1, st.s2, st.s3, p.param_shapes[j].count(),
                       amp.cell, scalars)
        s.opt_states[si].t = s.opt_states[si].t + 1
    amp_update_with(s.ex, amp.cell, amp.growth, amp.backoff, amp.interval)


def _train_program_control[
    E: Exec & Movable & Deinitable, grouped: Bool, custom: Bool, streamed: Bool, extras: Bool = False,
    scaled: Bool = False, periodic: Bool = False, kept: Bool = False,
](
    mut s: OpsSession[E], pid: Int, srcs: List[CastIn], shapes: List[ShapeN],
    target: CastIn, loss_kind: Int, delta: Float32, optimizer: Int, parameters: List[Int],
    epochs: Int, batch: Int, shuffle_rows: Bool, seed: UInt64, curve: FP,
    condition_id: Int, otherwise_id: Int, tol: Float32, n_iter_no_change: Int,
    step_curve: Int, grads_out: List[Int], loop_words: Int,
    device_srcs: Bool, stream_address: Int, max_steps: Int, extras_address: Int = 0, scaler_address: Int = 0,
    period: Int = 0, array_first: Int = 0, keep_address: Int = 0,
) raises -> Tuple[Int, Int, Int]:
    """Program.fit: `epochs` epochs of minibatch steps as the executor's
    bounded device loop (lane x1b-executor-gated-state-chunked-loop).

    The epoch is the loop's iteration. Each one opens the register block's
    gate (OP_LOOP_OPEN), draws the row order on the device (`permutation`
    or iota), gathers every minibatch on the device and steps the optimizer;
    its mean loss goes to the curve behind the gate (OP_LOOP_COMMIT) and to
    the criterion (OP_LOOP_FIT_TICK), which counts the committed epoch in the
    iteration register. With `n_iter_no_change` > 0 the criterion is
    scikit-learn SGD's (`tol`, `n_iter_no_change`): the host reads the block
    once every `fit_epochs_per_read` epochs; epochs enqueued after the stop
    are undone on the device (the trained parameters and their optimizer
    moments are shadowed behind the gate, OP_LOOP_SHADOW) and on the host
    (the optimizer's step counts, bias-correction products and schedule
    epoch go back to the stopping epoch's). Without a criterion there is no
    read before the end. Returns (true batches, false batches, epochs run).
    `step_curve`, when not 0, is the address of epochs * ceil(n / batch)
    float32 words that receive every minibatch's own loss in step order
    (CNNClassifier's `losses_`, lane x8-cnn-on-executor): one OP_COPY per
    minibatch into one device buffer, downloaded once at the end (the
    committed epochs' words only: integ-w3, so an epoch run past the stop
    never reaches the curve).
    `loop_words` (lane alm-neural, 2026-11-24): the address of the fit
    loop's record words (sequence/fit_loop_words.mojo), or 0. The loop
    region is the epoch loop: the clock is read once before epoch 0's first
    launch and once after the existing `s.ex.sync()` that follows it (no
    synchronization added, nothing inside the loop); its iterations are the
    committed epochs.
    `device_srcs` (lane vdf-scope-neural2, 2026-11-24): every `srcs[k].addr`
    is already this executor's float32 C-order memory (a fold the member
    store took on the device, sequence/seq_member_store.mojo): the minibatch
    gathers read it in place, nothing is uploaded and nothing of it is freed
    here (the store owns it). Same words in the same order: same bits.
    `grads_out`, when not empty, holds one executor address per entry of
    `parameters` (that parameter's element count each): the LAST
    minibatch's gradient of each trained parameter is copied there, before
    its update (lane x7-byte-lm-on-executor: the byte LM trainer's
    `export_gradients`, the pre-update gradient of the last step). The
    backward's rules are StepOpRules (ImportRules plus the attention step
    op's tag, autograd/rules_step_ops.mojo), so a program that runs
    OPS_ATTN_STEP trains through it.
    `streamed` (lane batch-source): the instance of `train_program_source`; `stream_address` is its BatchSource
    and `max_steps` its batch cap (0: none). Every `comptime if streamed` below is that instance's only
    difference; the array instances (streamed False, stream_address 0) compile the loop as it was.
    `extras` (lane scvi-2): the instance of `train_program_extras`; `extras_address` is its FitExtras (the
    schedule and the validation pass). Every `comptime if extras` below is that instance's only difference; every
    other instance (extras False, the default) compiles the loop as it was.
    `periodic` (lane driver-gaps, 2026-12-08): the instance of `train_program_control` with a ProgramFitPeriod
    (`period`): after every `every`-th step at a batch boundary inside an epoch the queue is drained and the period's
    writer (the session member's: autograd/program_training_checkpoint.mojo `program_training_save_at`) writes the
    training checkpoint with THE ARRAY POSITION (the schedule epoch, the next batch, the order's words); a period
    that ends on an epoch's last batch is written after the epoch's schedule step, at the next epoch's start. Every
    `comptime if periodic` below is its only difference.
    `array_first` (lane driver-gaps; the array instances): the batch the first epoch starts at (a fit resumed from a
    checkpoint taken inside an epoch; 0 for every other fit). That epoch's loss word is the mean over the rows this
    call trains.
    `kept` (lane w1446, 2027-01-01): the instance of `train_program_kept`; `keep_address` is its FitKeep
    (autograd/program_fit_keep.mojo). Before a step's update each trained tensor's weights, gradient and two moments are
    copied there, with the step's host numbers: what the fit's transpose reads (autograd/program_fit_back.mojo). The one
    `comptime if kept` below is its only difference: every other instance compiles the loop as it was."""
    var keep = Pointer[FitKeep, MutUntrackedOrigin](unsafe_from_address=keep_address)
    var stream = Pointer[BatchSource, MutUntrackedOrigin](unsafe_from_address=stream_address)
    var per = Pointer[ProgramFitPeriod, MutUntrackedOrigin](unsafe_from_address=period)
    var ext = Pointer[FitExtras, MutUntrackedOrigin](unsafe_from_address=extras_address)
    var p = s.program(pid)
    var conditional = condition_id > 0 and otherwise_id > 0
    if (condition_id > 0) != (otherwise_id > 0):
        raise Error("ValueError: conditional training needs condition and otherwise Programs")
    var choice = ProgramChoice()
    if conditional:
        choice = conditional_program(p, s.program(condition_id), s.program(otherwise_id))
        p = choice.body.copy()
    if s.tape.is_recording():
        raise Error("Program.fit uses a captured inference session")
    comptime if streamed:
        if epochs < 1 or len(stream[].spec.inputs) != p.n_in or len(parameters) < 1 or len(p.outs) != 1:
            raise Error("ValueError: Program.fit(source=) needs one source field per program input (the source has "
                        + String(len(stream[].spec.inputs)) + ", the program " + String(p.n_in)
                        + "), trainable parameters, one output and positive epochs")
        if n_iter_no_change > 0:
            raise Error("ValueError: Program.fit(source=) does not take tol: the stopping rule reads whole "
                        + "epochs of arrays; pass tol=None")
        if max_steps < 0:
            raise Error("ValueError: Program.fit steps must be a positive integer or None")
    else:
        if epochs < 1 or batch < 1 or len(srcs) != p.n_in or len(parameters) < 1 or len(p.outs) != 1:
            raise Error("Program.fit needs inputs, trainable parameters, one output, and positive epochs/batch_size")
    if n_iter_no_change < 0:
        raise Error("ValueError: Program.fit n_iter_no_change must be a nonnegative integer")
    if epochs > LOOP_MAX_EXACT:
        raise Error("ValueError: Program.fit epochs must be at most " + String(LOOP_MAX_EXACT))
    var oi = s._opt_index(optimizer)
    var n: Int
    var bs: Int
    var n_batches: Int
    # the target's width: the array's, or the source's target field (lane batch-source)
    var tcols = target.cols
    comptime if streamed:
        n = stream[].n
        bs = min(n, stream[].spec.batch)
        n_batches = stream[].n_batches
        tcols = stream[].twidth
    else:
        n = shapes[0].d[0]
        bs = min(n, batch)
        n_batches = (n + bs - 1) // bs
    var params = parameter_buffers(s, p)
    var trainable = List[Bool](length=len(p.params), fill=False)
    var states = List[Int](length=len(p.params), fill=-1)
    for i in range(len(parameters)):  # driver-loop: over chosen trainable parameters
        var found = False
        for j in range(len(p.params)):  # driver-loop: over captured parameters
            if parameters[i] == p.params[j]:
                if trainable[j]:
                    raise Error("Program.fit lists a parameter twice")
                var slot = s._slot(p.params[j])
                if s.int_words[slot]:
                    raise Error("Program.fit cannot train integer ids")
                if s.is_state(p.params[j]):
                    raise Error("ValueError: Program.fit cannot train carried state (Session.state)")
                if conditional and not choice.body_parameters[j] and not choice.other_parameters[j]:
                    raise Error("ValueError: conditional training cannot update a predicate-only parameter")
                trainable[j] = True
                found = True
        if not found:
            raise Error("Program.fit parameter is not a parameter of this program")
    s.refuse_sparse_program(p, oi, trainable, "Program.fit")
    if conditional:
        s.refuse_sparse_program(choice.otherwise, oi, trainable, "Program.fit")
    if len(grads_out) != 0 and len(grads_out) != len(parameters):
        raise Error("Program.fit takes one gradient destination per trained parameter")
    # program parameter j -> its gradient destination (0: none)
    var grad_dst = List[Int](length=len(p.params), fill=0)
    for i in range(len(grads_out)):  # driver-loop: over chosen trainable parameters (gradient destinations)
        for j in range(len(p.params)):  # driver-loop: over captured parameters
            if parameters[i] == p.params[j]:
                grad_dst[j] = grads_out[i]
    var rules = StepOpRules(s.steps_address())
    var full = List[FP]()
    # The arrays the minibatch gathers read: `full` (owned, uploaded here) or,
    # under `device_srcs`, the caller's executor memory (borrowed).
    var inputs = List[FP]()
    var batches = List[FP]()
    comptime if streamed:
        # each source field against its program input: float32 data, the captured rank, the captured trailing width
        for k in range(p.n_in):  # driver-loop: over program inputs (source fields, once per fit)
            var field = stream[].spec.inputs[k]
            var want = batch_source_shape(stream[], field, 1, 1)
            if p.in_kinds[k] == PROGRAM_IN_IDS or p.in_shapes[k].ndim != batch_source_field_rank(field):
                raise Error("ValueError: Program.fit(source=): program input " + String(k) + " has rank "
                            + String(p.in_shapes[k].ndim) + " or holds ids; the source field it reads is float32 of rank "
                            + String(batch_source_field_rank(field)))
            if want.ndim == 3 and p.in_shapes[k].d[2] != want.d[2]:
                raise Error("ValueError: Program.fit(source=): program input " + String(k) + " was captured with "
                            + String(p.in_shapes[k].d[2]) + " features a step; the source's steps have "
                            + String(want.d[2]))
        if loss_kind != 0 and stream[].spec.target != BS_FIELD_TARGETS:
            raise Error("ValueError: Program.fit(source=) with a named loss needs a source opened with target='targets'")
    else:
        for k in range(len(srcs)):  # driver-loop: over input shape contracts
            if shapes[k].ndim < 2 or shapes[k].d[0] != n or shapes[k].ndim != p.in_shapes[k].ndim:
                raise Error("Program.fit inputs must have equal sample counts and their captured ranks")
        if loss_kind != 0 and target.rows != n:
            raise Error("Program.fit targets must match the input sample count")
    var ty = Optional[FP]()
    var yb = Optional[FP]()
    var indices = Optional[FP]()
    var batch_losses = Optional[FP]()
    var losses = Optional[FP]()
    var step_losses = Optional[FP]()
    var held = Tape()
    var swapped = False
    var temps = List[Int]()
    var true_batches = 0
    var false_batches = 0
    # Program graphs, feature widths and trainable membership belong to this
    # admitted fit. Only the minibatch row count and conditional selection vary.
    # Reuse their native containers throughout the epoch/batch loop.
    var batch_shapes = shapes.copy()
    comptime if streamed:
        for k in range(p.n_in):  # driver-loop: over source fields (shape records, once per fit)
            batch_shapes.append(batch_source_shape(stream[], stream[].spec.inputs[k], bs, stream[].max_len))
    var widths = List[Int]()
    for k in range(len(shapes)):  # driver-loop: over admitted input shape metadata once per fit
        widths.append(shapes[k].count() // n)
    var selected = trainable.copy()
    var no_grad = List[Bool](length=len(params) if conditional else 0, fill=False)
    var phs = List[Int]()
    var pred_params = List[Int]()
    # lane w1176: the step's list of the parameters it updates under a gradient clip, made once a fit and emptied a step
    # (it was a new list every minibatch); its entries are the same, in the same order
    var chosen = List[Int]()
    var gchosen = List[Int]()  # (the grouped instance's)
    # lane w1176, THE STEP'S DESCRIPTION: where the fit's entry kept one for exactly these trained parameters
    # (autograd/program_kept.mojo `keep_training`: the graph passes, off every value a gradient may flow through), every
    # step replays it: the forward's words, every gradient's sum and every random stream are the captured program's
    # (autograd/program_optimize.mojo, the file's note, (2)); a step makes fewer launches. Read here, once a fit, after
    # every admission above read the captured program; nothing is planned in a fit. A conditional fit replays its three
    # captured programs as before. One length test for a fit whose program no pass fits.
    var step_sources = List[Int]()  # (the captured node each of its nodes came from: what a refusal names)
    if not conditional:
        var kept_at = s._program_index(pid)
        if (len(s.program_replays[kept_at]) > 0 and len(s.program_replays[kept_at][0].trained) > 0
                and s.program_replays[kept_at][0].trained_with(trainable)):
            p = s.program_replays[kept_at][0].trained[0].program.copy()
            step_sources = s.program_replays[kept_at][0].trained[0].source_nodes.copy()
    # lane w1200, THE STEP'S MEMORY PLAN (autograd/program_step_record.mojo; an experiment, default off): where the fit's
    # entry kept one for exactly these trained parameters, every step hands back the storage of the forward values no
    # backward reads, each after its last reader. Copied here, once a fit; `placed` is False in a build without the
    # define, for a conditional fit and for a step the plan cannot prove, and every test of it below is then
    # compile-time False or one Bool a step beside a whole forward and backward.
    var step_places = StepPlacement()
    var step_fold = StepFold()  # lane w1200b: the fit's constants (filled below, with the define; else empty)
    var placed = False
    comptime if GRAPH_STEP_PLACEMENT:
        if not conditional:
            var plan_at = s._program_index(pid)
            # (lane w1218, THE ORDER asserted once a fit: the plan is by node of the description this fit replays, made
            # after every rewrite (autograd/program_optimize.mojo, THE ORDER OF THE PASSES, row 11): a plan of another
            # node count is not carried out, as the fold's list below is not)
            if (len(s.program_replays[plan_at]) > 0 and len(s.program_replays[plan_at][0].step_plan) > 0
                    and s.program_replays[plan_at][0].trained_with(trainable)
                    and len(s.program_replays[plan_at][0].step_plan[0].mortal) == p.n_nodes()):
                step_places = s.program_replays[plan_at][0].step_plan[0].plan_copy()
                placed = True
    # Graphs are immutable snapshots for this fit. Prepare their node metadata
    # once; neither predicate selection nor row counts alter those arguments.
    var body_replay = PreparedProgramReplay(p)
    body_replay.name_sources(step_sources)  # (none: the program as captured)
    var predicate_replay = PreparedProgramReplay()
    var otherwise_replay = PreparedProgramReplay()
    if conditional:
        predicate_replay = PreparedProgramReplay(choice.condition)
        otherwise_replay = PreparedProgramReplay(choice.otherwise)
    # the random operations of both branches (0 for a fit with no condition, whose steps hold the body's)
    var branch_stride = body_replay.randoms + otherwise_replay.randoms if conditional else 0
    var cfg = s.opts[oi].cfg
    # nn-blocks-pg: each parameter's optimizer, resolved once per fit: the
    # optimizer itself, or, for an optimizer with parameter groups
    # (autograd/nn_pg.mojo), its group's member and the group's index (the
    # rate of the group each epoch). The clip settings are the optimizer's
    # (`cfg`): one norm over every group's gradients.
    var p_oi = List[Int](length=len(params), fill=oi)
    var p_group = List[Int](length=len(params), fill=0)
    var rates = List[Float32]()
    comptime if grouped:  # the loop's instance (train_program_control)
        for j in range(len(params)):  # driver-loop: over trainable parameters (group membership, once per fit)
            if trainable[j]:
                p_group[j] = s._pg_group(oi, p.params[j], "Program.fit")
                p_oi[j] = s._pg_member(oi, p.params[j], "Program.fit")
    # lane x1b: the loop's register block, the shadows of the trained
    # parameters and their optimizer moments, and the host scalars at the
    # start of every epoch of the current chunk (`marks`).
    var criterion = n_iter_no_change > 0
    var loop_owned = List[FP]()
    var shadow_live = List[FP]()
    var shadow_copy = List[FP]()
    var shadow_n = List[Int]()
    var marks = List[_FitMark]()
    var chunk_start = 0
    var enqueued = 0
    var committed = 0
    var mirror = List[Float32](length=LOOP_WORDS, fill=Float32(0))
    var landing = False  # copies of the fit's end are queued and not landed (the except path drains them)
    try:
        comptime if streamed:
            for k in range(p.n_in):  # driver-loop: over source fields (one batch buffer each, the longest batch's)
                batches.append(s.ex.alloc(batch_source_capacity(stream[], stream[].spec.inputs[k])))
        for k in range(len(srcs)):  # driver-loop: over program input arrays
            comptime if extras:
                if k == ext[].csr_input:
                    # lane scvi-3: a sparse input is never uploaded whole; its minibatches are densified
                    inputs.append(dummy_ptr())
                    batches.append(s.ex.alloc(bs * (shapes[k].count() // n)))
                    continue
            if device_srcs:
                if p.in_kinds[k] == PROGRAM_IN_IDS or not srcs[k].is_f32_c():
                    raise Error("Program.fit: device-resident inputs are float32 in C order")
                inputs.append(FP(unsafe_from_address=srcs[k].addr))
                batches.append(s.ex.alloc(bs * (shapes[k].count() // n)))
                continue
            var buf = s.ex.alloc(srcs[k].count())
            # Register ownership before upload: a failed copy must not leave
            # an executor allocation unreachable until session destruction.
            full.append(buf)
            inputs.append(buf)
            if p.in_kinds[k] == PROGRAM_IN_IDS:
                upload_cast_i32(s.ex, buf, srcs[k], "program ids")
            else:
                upload_cast(s.ex, buf, srcs[k])
            batches.append(s.ex.alloc(bs * (shapes[k].count() // n)))
        ty = s.ex.alloc(max(1, target.count()))
        yb = s.ex.alloc(max(1, bs * tcols))
        comptime if not streamed:
            if loss_kind != 0:
                upload_cast(s.ex, ty.value(), target)
        for j in range(len(params)):  # driver-loop: over trainable parameter state
            if trainable[j]:
                states[j] = s._state_of(p_oi[j], p.params[j], p.param_shapes[j].count())
                s.wants_grad[s._slot(p.params[j])] = True
        indices = s.ex.alloc(1 if streamed else n)
        batch_losses = s.ex.alloc(n_batches)
        losses = s.ex.alloc(epochs)
        var words = s.ex.alloc(LOOP_WORDS)  # zero-filled: running, iteration 0
        loop_owned.append(words)
        # lane mixed-precision2: the SCALED instance's cell and words (empty in every other instance; lane w1065:
        # _FitScaler, the per-group lists replaced by its blocks)
        var amp = _FitScaler()
        var amp_custom = False  # lane w1065: the scaled graph may hold a user-defined backward rule, once a fit
        comptime if scaled:
            _fit_scaler_open(s, amp, trainable, states, scaler_address, p_oi, p_group)
            loop_owned.append(amp.cell)
            amp_custom = s.cbw.holds_rules() or _fit_may_record_custom(p)
            comptime if extras:
                if ext[].val_program > 0:
                    amp_custom = (amp_custom
                                  or _fit_may_record_custom(s.programs[s._program_index(ext[].val_program)]))
        comptime if extras:
            # lane scvi-2: the schedule's parameter and the held-out buffers, once per fit (freed with loop_owned)
            _fit_extras_admit(s, p, ext[], trainable, widths, tcols, loss_kind, n_iter_no_change, epochs, bs,
                              conditional, loop_owned)
        # lane w1200b, THE FIT'S CONSTANTS (autograd/program_fold.mojo; an experiment, default off): which nodes of the
        # step's description are constant for a fit of these trained parameters was looked for by the fit's entry
        # (autograd/program_kept.mojo `keep_training`, for a fit without a schedule) and is copied here, once a fit,
        # after the schedule's parameter is known. A fit WITH a schedule folds nothing (the fit fills that parameter
        # between steps; which constants read it is the planner's to say, and the fit reaches no graph pass), and
        # neither does a conditional fit (it replays three programs).
        comptime if GRAPH_CONSTANT_FOLD:
            if not conditional:
                var fold_schedule = -1
                comptime if extras:
                    fold_schedule = ext[].sched_j
                var fold_at = s._program_index(pid)
                if (fold_schedule < 0 and len(s.program_replays[fold_at]) > 0
                        and len(s.program_replays[fold_at][0].step_fold) == p.n_nodes()
                        and s.program_replays[fold_at][0].trained_with(trainable)):
                    step_fold = StepFold(s.program_replays[fold_at][0].step_fold.copy())
        # The chunk rule (autograd/program_loop.mojo): with no criterion
        # nothing can stop the loop early, so no read before the end and no
        # shadow; with one, whole epochs per read, and the shadow only when
        # an epoch can run past the stop (more than one epoch per read).
        var shadow_floats = 0
        for j in range(len(params)):  # driver-loop: over trained parameters (shadow sizes)
            if trainable[j]:
                var slots = optimizer_slots(s.opts[p_oi[j]].cfg)
                var m = p.param_shapes[j].count()
                shadow_floats += m * (1 + (1 if slots[0] else 0) + (1 if slots[1] else 0) + (1 if slots[2] else 0))
        var chunk = epochs
        if criterion:
            chunk = fit_epochs_per_read(n_batches, epochs, shadow_floats)
        if criterion and chunk > 1:
            for j in range(len(params)):  # driver-loop: over trained parameters (shadow buffers)
                if not trainable[j]:
                    continue
                var m = p.param_shapes[j].count()
                var slots = optimizer_slots(s.opts[p_oi[j]].cfg)
                var r = s.opt_states[states[j]]
                var live = List[FP]()
                live.append(params[j])
                if slots[0]:
                    live.append(r.s1)
                if slots[1]:
                    live.append(r.s2)
                if slots[2]:
                    live.append(r.s3)
                for q in range(len(live)):  # small-loop(live: a parameter and at most three moment buffers): shadow setup, no data
                    var copy = s.ex.alloc(m)
                    loop_owned.append(copy)
                    var c = Args()
                    c.p0 = live[q]
                    c.p1 = copy
                    s.ex.launch[OP_COPY](c, m)
                    shadow_live.append(live[q])
                    shadow_copy.append(copy)
                    shadow_n.append(m)
            comptime if scaled:
                # lane w1065: the scale, its growth count and the taken steps go back with the parameters
                var cell_n = amp_cell_words(len(amp.blocks))
                var kept = s.ex.alloc(cell_n)
                loop_owned.append(kept)
                var c = Args()
                c.p0 = amp.cell
                c.p1 = kept
                s.ex.launch[OP_COPY](c, cell_n)
                shadow_live.append(amp.cell)
                shadow_copy.append(kept)
                shadow_n.append(cell_n)
        if step_curve != 0:
            step_losses = s.ex.alloc(epochs * n_batches)
        swap(held, s.prog_tape)
        swap(held, s.tape)
        swapped = True
        s.tape.record()
        # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
        # clock, outside the loop, so the loop region holds loop work only
        s.ex.sync()
        # lane batch-source: batches trained in this call, the iteration's first and end batch, its rows
        var taken = 0
        var staged = 0  # upload words staged since the loop's last wait (autograd/batch_source.mojo THE WAIT)
        var first_b = 0
        var last_b = n_batches
        var rows_run = n
        var loop_start = fit_loop_start()
        # perf-audit-12: the schedule's word last written in this fit (EXTRAS only). A step schedule is constant
        # after its warm-up, so the fill launch is made only when the word changes (and always once per fit), not on
        # every step; the parameter is untrained and nothing else writes it (`_fit_extras_admit`).
        var sched_written = False
        var sched_word = Float32(0.0)
        for e in range(epochs):  # driver-loop: over epochs, the bounded loop's iterations, read once per chunk
            comptime if streamed:
                # one iteration is the rest of the source's current epoch, within the call's batch cap
                if max_steps > 0 and taken >= max_steps:
                    break
                var at = stream[].pending()
                stream[].epoch = at[0]
                stream[].consumed = at[1]
                first_b = at[1]
                last_b = n_batches
                if max_steps > 0:
                    last_b = min(n_batches, first_b + (max_steps - taken))
                rows_run = 0
            else:
                # lane driver-gaps: THE ARRAY POSITION of a resumed fit: its first epoch starts at `array_first` and
                # its loss word is the mean over the rows this call trains (per epoch, nothing a batch; 0 for every
                # other fit, which keeps first_b 0 and rows_run n)
                if array_first > 0:
                    if e == 0:
                        if array_first >= n_batches:
                            raise Error("ValueError: Program.fit: the training checkpoint's batch "
                                        + String(array_first) + " is past the epoch's " + String(n_batches)
                                        + " batches")
                        first_b = array_first
                        rows_run = n - array_first * bs
                    elif e == 1:
                        first_b = 0
                        rows_run = n
            if criterion:
                marks.append(_FitMark(s, oi, states, true_batches, false_batches))
            var gate = Args()
            gate.p0 = words
            s.ex.launch[OP_LOOP_OPEN](gate, 1)
            var epoch = s.opts[oi].epoch
            # Scheduler advancement occurs only at the end of this epoch.
            var lr = s.learning_rate(optimizer)
            comptime if extras:
                # lane scvi-2: an epoch schedule's word, once before the epoch's first step
                if ext[].sched_j >= 0 and not ext[].schedule_steps:
                    var ev = fit_schedule_value(ext[].schedule_start, ext[].schedule_end, ext[].schedule_warmup, epoch)
                    if not sched_written or ev != sched_word:
                        _fit_schedule_write(s, params[ext[].sched_j], ev)
                        sched_written = True
                        sched_word = ev
            comptime if grouped:
                rates = s._pg_rates(oi)  # nn-blocks-pg: each group's rate, once an epoch
            comptime if not streamed:
                if shuffle_rows:
                    permutation(s.ex, seed, epoch, n, indices.value())
                else:
                    var order = Args()
                    order.p0 = indices.value()
                    s.ex.launch[OP_SEQ_IOTA](order, n)
            for bi in range(first_b, last_b):  # driver-loop: over minibatches
                var jb = bi - first_b  # (lane driver-gaps: first_b is 0 for an array fit unless it resumes a position)
                var start = bi * bs
                var count: Int
                comptime if streamed:
                    jb = bi - first_b
                    count = 0
                else:
                    count = minibatch_rows(start, n, bs)
                s._drop_temps(temps)
                temps.clear()
                if GRAPH_STEP_PLACEMENT and placed:
                    step_places.finish(s.tape)  # lane w1200: the last step's slots back in their order, before the reset
                s.tape.reset()
                comptime if streamed:
                    # the batch read ahead after the previous step (or, for the call's first batch, read here)
                    if not stream[].holds(stream[].epoch, bi, 0):
                        stream[].read(stream[].epoch, bi)
                    if staged >= BATCH_SOURCE_STAGE_WORDS:
                        # the uploads' host staging is released by a wait (sequence/exec_device.mojo); the loop
                        # waits when the staged words reach the bound, not once per batch (lane fable-review-2:
                        # a wait per batch left the device idle while the host uploaded and enqueued each batch)
                        s.ex.sync()
                        staged = 0
                    count = stream[].held_rows
                    rows_run += count
                    for k in range(p.n_in):  # driver-loop: over source fields (one upload each)
                        batch_shapes[k] = batch_source_upload(s.ex, stream[], stream[].spec.inputs[k], batches[k])
                        staged += batch_shapes[k].count()
                    if loss_kind != 0:
                        staged += batch_source_upload(s.ex, stream[], BS_FIELD_TARGETS, yb.value()).count()
                else:
                    for k in range(len(inputs)):  # driver-loop: over program inputs
                        comptime if extras:
                            # lane scvi-3: a sparse input's minibatch densified on the device (FitExtras); the
                            # other instances compile the gather alone, as before
                            if k == ext[].csr_input:
                                spf_csr_rows_into(s.ex, ext[].csr, ext[].csr_table, 0, True, indices.value(), True,
                                                  start, count, batches[k])
                            else:
                                gather_rows(s.ex, inputs[k], indices.value(), start, count, widths[k], batches[k])
                        else:
                            gather_rows(s.ex, inputs[k], indices.value(), start, count, widths[k], batches[k])
                        batch_shapes[k].d[0] = count
                    if loss_kind != 0:
                        gather_rows(s.ex, ty.value(), indices.value(), start, count, target.cols, yb.value())
                phs.clear()
                var step = 0
                for j in range(len(states)):  # driver-loop: over optimizer states
                    if states[j] >= 0:
                        step = max(step, s.opt_states[states[j]].t)
                comptime if scaled:
                    step += amp.skipped  # lane w1065: the batches trained, not the steps taken (_FitScaler)
                comptime if extras:
                    # lane scvi-2: a step schedule's word before this step (u = the steps taken so far)
                    if ext[].sched_j >= 0 and ext[].schedule_steps:
                        var sv = fit_schedule_value(
                            ext[].schedule_start, ext[].schedule_end, ext[].schedule_warmup, step)
                        if not sched_written or sv != sched_word:
                            _fit_schedule_write(s, params[ext[].sched_j], sv)
                            sched_written = True
                            sched_word = sv
                var take_body = True
                var random_stride = 0
                var random_offset = 0
                if conditional:
                    # The predicate sees this minibatch and current shared
                    # parameters, but contributes no derivative. No Python
                    # callback, unselected branch replay or gradient update.
                    s.tape.no_grad()
                    pred_params.clear()
                    var decision = replay_values_prepared(s, choice.condition, predicate_replay,
                                                 batches, batch_shapes, params, no_grad, temps, pred_params)
                    if s.shape_nd(decision[0]).count() != 1:
                        raise Error("ValueError: conditional training predicate must return one scalar")
                    var scalar = s.scalar(decision[0])
                    if (bitcast[DType.uint32](scalar) & UInt32(0x7fffffff)) >= UInt32(0x7f800000):
                        raise Error("ValueError: conditional training predicate must be finite")
                    take_body = scalar != 0
                    if take_body:
                        true_batches += 1
                    else:
                        false_batches += 1
                    for j in range(len(selected)):  # driver-loop: over chosen branch trainable parameters
                        selected[j] = trainable[j] and (choice.body_parameters[j] if take_body else choice.other_parameters[j])
                    s._drop_temps(temps)
                    temps.clear()
                    s.tape.reset()
                    s.tape.record()
                    # Epoch plus minibatch is a persistent native step key.
                    # The other branch's random operations are numbered after
                    # the body's, so the branches cannot reuse dropout keys.
                    step = epoch * n_batches + bi
                    random_stride = branch_stride
                    random_offset = 0 if take_body else body_replay.randoms
                # Borrow the admitted immutable graph. Copying it per batch
                # duplicated every node, argument, shape and output table.
                # (lane w1200b: the step's first output as one handle, an integer assigned on both ways; no list is made
                # here a step: each way keeps the list its replay returns, as the code before the plan did)
                var out_handle = 0
                if GRAPH_CONSTANT_FOLD and step_fold.kept > 0:
                    # lane w1200b: the same replay with the fit's constants: the first step copies each kept constant's
                    # words once, every later step reads them where it ran the node (never a conditional fit: nothing
                    # is kept there); with the memory plan, its hand-back too
                    if GRAPH_STEP_PLACEMENT and placed:
                        var both_outs = _replay_values[E, StepPlacement, True, StepFold, True](
                            s, p, body_replay, batches, batch_shapes, params, selected, temps, phs, step_places,
                            step_fold, step, 0, 0)
                        out_handle = both_outs[0]
                    else:
                        var no_places = NoHandBack(0)
                        var folded_outs = _replay_values[E, NoHandBack, False, StepFold, True](
                            s, p, body_replay, batches, batch_shapes, params, selected, temps, phs, no_places,
                            step_fold, step, 0, 0)
                        out_handle = folded_outs[0]
                    step_fold.hand_over(loop_owned)
                elif GRAPH_STEP_PLACEMENT and placed:
                    # lane w1200: the same replay, handing storage back (never a conditional fit: `placed` is False there)
                    var placed_outs = replay_values_placed(s, p, body_replay, batches, batch_shapes, params, selected,
                                                           temps, phs, step_places, step)
                    out_handle = placed_outs[0]
                else:
                    var outs = replay_values_prepared(s, p, body_replay, batches, batch_shapes, params, selected,
                                         temps, phs, step, random_stride, random_offset) if take_body else replay_values_prepared(
                                         s, choice.otherwise, otherwise_replay, batches, batch_shapes, params, selected,
                                         temps, phs, step, random_stride, random_offset)
                    out_handle = outs[0]
                var out = s.tensor(out_handle)
                var y = s.tape.variable(s.ex, yb.value(), count, max(1, tcols), False)
                var loss = program_loss(s.tape, s.ex, out, y, loss_kind, delta)
                var differentiable = s.tape.requires_grad(loss)
                # lane mixed-precision2: GradScaler.scale(loss) in the SCALED instance (a tape product with the
                # cell's scale word); every other instance backpropagates the loss itself
                var root = loss
                comptime if scaled:
                    root = amp_scale_loss(s.tape, s.ex, loss, amp.cell)
                if differentiable or not conditional:
                    comptime if custom:
                        # nn-blocks-cbw: the graph may hold a user-defined backward rule (decided once per fit)
                        s.cbw_backward_scalar(root, rules, False)
                    elif scaled:
                        # lane w1065: one scaled instance for graphs with and without such a rule (a Bool decided
                        # once a fit, beside a whole backward), so the scaler adds no second set of instances
                        if amp_custom:
                            s.cbw_backward_scalar(root, rules, False)
                        elif s.layer_nodes:
                            s.tape.backward_scalar_with_rules(s.ex, root, LayerRules[StepOpRules](rules))
                        else:
                            s.tape.backward_scalar_with_rules(s.ex, root, rules)
                    else:
                        if s.layer_nodes:
                            # session-ops: the replay recorded a Sequential layer node (the session's Bool, one
                            # test per batch beside a whole backward; a program without layer ops keeps `rules`)
                            s.tape.backward_scalar_with_rules(s.ex, root, LayerRules[StepOpRules](rules))
                        else:
                            s.tape.backward_scalar_with_rules(s.ex, root, rules)
                comptime if scaled:
                    # GradScaler.unscale_: every trained gradient times 1 / scale, the cell's flag set by a word that
                    # is not finite (before the last-step gradient copies: they are the unscaled gradients)
                    for j in range(len(params)):  # driver-loop: over trained parameters (one launch a tensor)
                        if selected[j] and differentiable:  # audit-amp: as the step below
                            amp_unscale(s.ex, s.tape.gradient(s.tensor(phs[j])), p.param_shapes[j].count(), amp.cell)
                if len(grads_out) != 0 and differentiable and e == epochs - 1 and bi == n_batches - 1:
                    for j in range(len(params)):  # driver-loop: over trained parameters (last-step gradient copies)
                        if grad_dst[j] == 0 or not selected[j]:
                            continue
                        var gc = Args()
                        gc.p0 = s.tape.gradient(s.tensor(phs[j]))
                        gc.p1 = FP(unsafe_from_address=grad_dst[j])
                        s.ex.launch[OP_COPY](gc, p.param_shapes[j].count())
                var weighted = s.tape.scale(s.ex, loss, Float32(count))
                var a = Args()
                a.p0 = s.tape.value(weighted)
                a.p1 = batch_losses.value().unsafe_offset(jb)
                s.ex.launch[OP_COPY](a, 1)
                if step_losses:
                    var sa = Args()
                    sa.p0 = s.tape.value(loss)
                    sa.p1 = step_losses.value().unsafe_offset(e * n_batches + bi)
                    s.ex.launch[OP_COPY](sa, 1)
                comptime if kept:
                    # lane w1446, THE KEPT INSTANCE (`train_program_kept`): before the update, each trained tensor's weights,
                    # gradient and moments (queued copies: the update below is queued behind them), and the step's host
                    # numbers. The trained tensors of one fit are at one step count: the transpose reads one a step
                    if differentiable:
                        var kept_t = -1
                        for j in range(len(params)):  # driver-loop: over the trained parameters (the kept instance alone)
                            if not selected[j]:
                                continue
                            var kept_state = states[j]
                            if kept_t < 0:
                                kept_t = s.opt_states[kept_state].t + 1
                            elif kept_t != s.opt_states[kept_state].t + 1:
                                raise Error("ValueError: Program.fit: the gradient of a fit is taken where its trained "
                                            + "tensors have been stepped equally often by this optimizer; one of them was "
                                            + "stepped alone before")
                            keep[].put(s.ex, j, params[j], s.tape.gradient(s.tensor(phs[j])), s.opt_states[kept_state].s1,
                                       s.opt_states[kept_state].s2)
                        if kept_t >= 0:
                            keep[].stepped(kept_t, lr, epoch, start, count)
                comptime if scaled:
                    # audit-amp: a batch whose loss is not differentiable steps nothing (the float32 instance's
                    # `not differentiable` skip; it was stepped with stale gradients and advanced the taken count)
                    if differentiable:
                        _fit_scaled_step[E, grouped](s, amp, cfg, p, params, phs, selected, states, p_oi, p_group, lr,
                                                     rates)
                elif grouped:
                    # nn-blocks-pg: an optimizer with parameter groups, its own
                    # instance of the loop (chosen once per fit; the branch below
                    # is the ungrouped step as it was): each parameter's group
                    # member, configuration and rate, ONE norm over every
                    # selected tensor of every group (the optimizer's clip).
                    if differentiable:
                        gchosen.clear()
                        for j in range(len(params)):  # driver-loop: over optimizer parameters
                            if selected[j]:
                                gchosen.append(j)
                        if len(gchosen) > 0:
                            var gclip = optimizer_clips(cfg)
                            var gcell = s.opt_states[states[gchosen[0]]].cell
                            if gclip and cfg.clip_global:
                                for c in range(len(gchosen)):  # driver-loop: over the step's tensors (the norm's fold order)
                                    var cj = gchosen[c]
                                    var cv = s._state_view(states[cj])
                                    clip_norm_accumulate(s.ex, cfg, cv, s.tape.gradient(s.tensor(phs[cj])),
                                                         p.param_shapes[cj].count(), gcell, c, len(gchosen))
                            for c in range(len(gchosen)):  # driver-loop: over optimizer parameter updates
                                var uj = gchosen[c]
                                var usi = states[uj]
                                var ust = s._state_view(usi)
                                var ut = s.opt_states[usi].t + 1
                                var ucfg = s.opts[p_oi[uj]].cfg
                                if gclip:
                                    step_lr_clipped(s.ex, ucfg, ust, params[uj], s.tape.gradient(s.tensor(phs[uj])),
                                                    p.param_shapes[uj].count(), ut, rates[p_group[uj]], gcell)
                                else:
                                    step_lr(s.ex, ucfg, ust, params[uj], s.tape.gradient(s.tensor(phs[uj])),
                                            p.param_shapes[uj].count(), ut, rates[p_group[uj]])
                                s.opt_states[usi].t = ut
                                s.opt_states[usi].pw1 = ust.pw1
                                s.opt_states[usi].pw2 = ust.pw2
                                s.opt_states[usi].mu_prod = ust.mu_prod
                else:
                    if differentiable and optimizer_clips(cfg):
                        # Lane fx-ops-session-blocks: the clip across the step's
                        # tensors, as OpsSession.step runs it (the norm's fold
                        # order is the selected parameters' order).
                        chosen.clear()
                        for j in range(len(params)):  # driver-loop: over optimizer parameters
                            if selected[j]:
                                chosen.append(j)
                        if len(chosen) > 0:
                            var cell = s.opt_states[states[chosen[0]]].cell
                            if cfg.clip_global:
                                for c in range(len(chosen)):  # driver-loop: over the step's tensors (the norm's fold order)
                                    var cj = chosen[c]
                                    var cv = s._state_view(states[cj])
                                    clip_norm_accumulate(s.ex, cfg, cv, s.tape.gradient(s.tensor(phs[cj])),
                                                         p.param_shapes[cj].count(), cell, c, len(chosen))
                            for c in range(len(chosen)):  # driver-loop: over optimizer parameter updates
                                var uj = chosen[c]
                                var usi = states[uj]
                                var ust = s._state_view(usi)
                                var ut = s.opt_states[usi].t + 1
                                step_lr_clipped(s.ex, cfg, ust, params[uj], s.tape.gradient(s.tensor(phs[uj])),
                                                p.param_shapes[uj].count(), ut, lr, cell)
                                s.opt_states[usi].t = ut
                                s.opt_states[usi].pw1 = ust.pw1
                                s.opt_states[usi].pw2 = ust.pw2
                                s.opt_states[usi].mu_prod = ust.mu_prod
                    for j in range(len(params)):  # driver-loop: over optimizer parameter updates
                        if not selected[j] or not differentiable or optimizer_clips(cfg):
                            continue
                        var si = states[j]
                        var st = s._state_view(si)
                        var t = s.opt_states[si].t + 1
                        var gradient = s.tape.gradient(s.tensor(phs[j]))
                        step_lr(s.ex, cfg, st, params[j], gradient, p.param_shapes[j].count(), t, lr)
                        s.opt_states[si].t = t
                        s.opt_states[si].pw1 = st.pw1
                        s.opt_states[si].pw2 = st.pw2
                        s.opt_states[si].mu_prod = st.mu_prod
                comptime if streamed:
                    # this batch is consumed (its step is queued); then the next batch is read ahead while the
                    # device trains this one. A checkpoint records the consumed position, never the read-ahead.
                    taken += 1
                    stream[].consumed = bi + 1
                    # also after the call's last batch: the source is kept open across fit calls (the handle's
                    # native owner, autograd/batch_source.mojo THE OWNER), so the next call trains this read-ahead
                    var ahead = stream[].next_position(stream[].epoch, bi)
                    stream[].read(ahead[0], ahead[1])
                comptime if periodic:
                    # lane driver-gaps: a period ends at this batch boundary inside the epoch: the step's queue is
                    # drained and the writer saves the training state at the next batch (THE ARRAY POSITION); a period
                    # ending on the epoch's last batch waits for the epoch's schedule step below
                    per[].since += 1
                    if per[].since >= per[].every and bi + 1 < n_batches:
                        per[].since = 0
                        per[].epoch = s.opts[oi].epoch
                        per[].batch = bi + 1
                        comptime if scaled:
                            _period_write_scaled(s, held, period, amp, trainable, states, scaler_address)
                        else:
                            _period_write(s, held, period)
            var terms = s.tape.variable(s.ex, batch_losses.value(), 1, last_b - first_b, False)
            var average = s.tape.scale(s.ex, s.tape.sum(s.ex, terms), identical_div(Float32(1), Float32(rows_run)))
            var a = Args()
            a.p0 = s.tape.value(average)
            a.p1 = losses.value().unsafe_offset(e)
            a.p2 = words
            s.ex.launch[OP_LOOP_COMMIT](a, 1)
            var criterion_word = s.tape.value(average)
            comptime if extras:
                # lane scvi-2: the validation pass; with it the stopping rule reads the validation loss
                if ext[].has_val and (e + 1) % ext[].val_every == 0:
                    criterion_word = _fit_validate(s, ext[], bs, tcols, loss_kind, delta, temps, e, words)
            var tick = Args()
            tick.p0 = words
            tick.p1 = criterion_word
            tick.f0 = tol
            tick.i0 = n_iter_no_change
            s.ex.launch[OP_LOOP_FIT_TICK](tick, 1)
            for k in range(len(shadow_live)):  # driver-loop: over shadowed parameters and moments
                var sh = Args()
                sh.p0 = shadow_live[k]
                sh.p1 = shadow_copy[k]
                sh.p2 = words
                s.ex.launch[OP_LOOP_SHADOW](sh, shadow_n[k])
            comptime if streamed:
                # the schedule advances when the SOURCE's epoch ends, so a run stopped and resumed mid-epoch steps
                # it exactly where the uninterrupted run does
                if last_b == n_batches:
                    s.scheduler_step(optimizer)
            else:
                s.scheduler_step(optimizer)
            comptime if periodic:
                # lane driver-gaps: a period that ended on the epoch's last batch, written at the next epoch's start
                # (batch 0: an epoch boundary, no array position)
                if per[].since >= per[].every:
                    per[].since = 0
                    per[].epoch = s.opts[oi].epoch
                    per[].batch = 0
                    comptime if scaled:
                        _period_write_scaled(s, held, period, amp, trainable, states, scaler_address)
                    else:
                        _period_write(s, held, period)
            enqueued = e + 1
            if criterion and (enqueued - chunk_start == chunk or enqueued == epochs):
                s.ex.download(FP(unsafe_from_address=Int(mirror.unsafe_ptr())), words, LOOP_WORDS)
                if mirror[LOOP_DONE] != Float32(0.0):
                    break
                chunk_start = enqueued
                marks.clear()
        # ONE WAIT AT THE FIT'S END (lane w1131): every launch that writes the register block and the curves is queued by
        # here, so their copies are queued behind them and the wait the loop's clock stops at lands them all (each had
        # a wait of its own after it). The curve of the steps goes with them when no epoch can be undone (no stopping
        # rule: every epoch enqueued is committed); a fit that may stop early learns its length from the register block.
        landing = True
        s.ex.download_async(FP(unsafe_from_address=Int(mirror.unsafe_ptr())), words, LOOP_WORDS)
        s.ex.download_async(curve, losses.value(), epochs)
        comptime if extras:
            if ext[].has_val and ext[].val_curve != 0:
                s.ex.download_async(FP(unsafe_from_address=ext[].val_curve), ext[].val_losses, epochs)
        if step_losses and not criterion:
            s.ex.download_async(FP(unsafe_from_address=step_curve), step_losses.value(), enqueued * n_batches)
        s.ex.sync()
        landing = False
        var loop_record = fit_loop_stop(loop_start, enqueued)
        committed = Int(mirror[LOOP_ITER])
        loop_record.iterations = committed
        fit_loop_publish(loop_words, loop_record)
        if criterion and committed < enqueued:
            # Epochs past the stop: their device writes were undone behind
            # the gate; their host scalars go back to the first of them.
            marks[committed - chunk_start].restore(s, oi, states)
            comptime if grouped:
                s._pg_scheduler_step(oi)  # nn-blocks-pg: every group back at the restored epoch
            true_batches = marks[committed - chunk_start].true_batches
            false_batches = marks[committed - chunk_start].false_batches
        if step_losses and criterion and committed > 0:
            s.ex.download(FP(unsafe_from_address=step_curve), step_losses.value(), committed * n_batches)
        comptime if scaled:
            # lane mixed-precision2: the scaler's state and the taken steps back to the host, once (after the sync)
            _fit_scaler_close(s, amp, trainable, states, scaler_address)
    except err:
        if landing:
            # no queued copy writes the caller's curves or `mirror` after this call has raised
            try:
                s.ex.sync()
            except:
                pass  # the failure below is the one the caller sees
        _ = len(mirror)  # (alive to the wait)
        if swapped:
            s._drop_temps(temps)
            s.tape.no_grad()
            swap(held, s.tape)
            swap(held, s.prog_tape)
        release_training_buffers(s.ex, full, batches, ty, yb, indices, batch_losses, losses)
        _free_loop_owned(s.ex, loop_owned)
        if step_losses:
            s.ex.free(step_losses.value())
        raise err
    s._drop_temps(temps)
    if GRAPH_STEP_PLACEMENT and placed:
        step_places.finish(s.tape)  # lane w1200: the training tape's slots in their order for the next fit
    s.tape.no_grad()
    swap(held, s.tape)
    swap(held, s.prog_tape)
    release_training_buffers(s.ex, full, batches, ty, yb, indices, batch_losses, losses)
    _free_loop_owned(s.ex, loop_owned)
    if step_losses:
        s.ex.free(step_losses.value())
    return (true_batches, false_batches, committed)


# TOMBSTONE: the ops_* per-op session doors and lamb_step_py (dead native entries: reached only through their deleted exports) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch

