# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ordered FP32 data parallelism and single-device replay for ByteTrainer.

The logical shard count and order are independent of the physical device count.
Each shard produces a mean-CE gradient. Reduction is a SUM, never an average:
copy g[0], then add g[1], ..., g[K-1] with the IDENTICAL FTZ/FMA primitive.
No collective chooses the arithmetic order. Qualification is recorded separately.

THE NEGATIVE CONTROL. `-D MOJOLEARN_BYTE_LM_PARALLEL_SABOTAGE=1` makes every
optimizer-column OWNER above 0 read its gradient range one column early during
the pooled reduction. It is a `comptime if`, so no production bit can move, and
it is inert at one device, where owner 0 holds the whole range at offset 0.
That guard is what makes a moved `par-byte-lm`, `par-byte-lm-model-pool` or
`par-byte-lm-offload` cell attributable to the define rather than to the second
device. Owed a two-device column (`MOJOLEARN_PAR_DEVICES=0,1`) AND a byte-LM
GPU binding: those three lanes refuse on a CPU column with
"rebuild bindings/build_byte_lm.sh", not with the cooperative driver's
sentence, so they are owed a build as well as a box.
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.sys.compile import is_defined
from max.gpu.host import DeviceContext, DeviceBuffer
from core.host_parallel import host_parallelize
from core.step_phase import STEP_PHASE_TIMERS
from checks.numerics import ftz, identical_mul_add, GLOBAL_NUMERIC_MODE
from training.byte_lm import (
    ByteTrainer, byte_gradient_device, byte_update_device,
    byte_validate_tokens, byte_validate_optimizer, byte_rollback, _require_device_finite,
    _FAULT_NAN, _BYTE_VALIDATE_CTX,
)
from core.driver_device_ctx import driver_caller_device, driver_keyed_ctx
from training.byte_lm_optimizer_pool import pool_snapshot, pool_update, pool_restore, pool_maybe_fault
from training.checks.optimizer import OPT_RECORD_INTERMEDIATES
from training.byte_lm_config import ByteConfig
from training.checks.optimizer_contract import OptimizerConfig
from training.checks.train_loop import _copy_into, _upload, download_f32, download_f32_into
from core.multi_gpu import transfer_bytes


def _ordered_add_kernel(
    total: MutPointer[Float32, MutAnyOrigin],
    shard: MutPointer[Float32, MutAnyOrigin], n: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        total[unsafe_offset=i] = ftz(identical_mul_add(Float32(1), ftz(total[unsafe_offset=i]), ftz(shard[unsafe_offset=i])))


def _upload_from(
    ctx: DeviceContext, src: MutPointer[Float32, MutUntrackedOrigin], n: Int
) raises -> DeviceBuffer[DType.float32]:
    """Lane cpu4-python: `n` floats from caller memory into a new device
    buffer in one copy (`_upload` walked a List into a host buffer first)."""
    var d = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    if n > 0:
        var head = d.create_sub_buffer[DType.float32](0, n)
        ctx.enqueue_copy(dst_buf=head, src_ptr=src)
        ctx.synchronize()
        _ = head^
    return d^


# THE TIER IS PART OF THE TYPE (lane fast-tier-coexist, 2026-11-29; the note is
# at training/byte_lm_binding_impl.mojo ByteLMSession). MODE is never read.
comptime ByteParallelTrainer = ByteParallelTrainerTier[GLOBAL_NUMERIC_MODE]


struct ByteParallelTrainerTier[MODE: Int](Movable, Writable):
    var contexts: List[DeviceContext]
    var trainers: List[ByteTrainer]
    var total: Optional[DeviceBuffer[DType.float32]]
    var pool_totals: List[DeviceBuffer[DType.float32]]
    var pool_incoming: List[DeviceBuffer[DType.float32]]
    var pool_optimizer: Bool
    var logical_shards: Int
    var busy: Bool
    var usable: Bool
    var fold_started: Bool

    def __init__(out self):
        self.contexts = List[DeviceContext]()
        self.trainers = List[ByteTrainer]()
        self.total = Optional[DeviceBuffer[DType.float32]]()
        self.pool_totals = List[DeviceBuffer[DType.float32]]()
        self.pool_incoming = List[DeviceBuffer[DType.float32]]()
        self.pool_optimizer = False
        self.logical_shards = 0
        self.busy = False
        self.usable = False
        self.fold_started = False

    def write_to(self, mut writer: Some[Writer]):
        writer.write("ByteParallelTrainer")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("ByteParallelTrainer")

    def __deinit__(deinit self):
        # Drain buffer destruction before destroying any device context.
        _ = self.trainers^
        _ = self.total^
        _ = self.pool_totals^
        _ = self.pool_incoming^
        for i in range(len(self.contexts)):
            try:
                self.contexts[i].synchronize()
            except:
                pass
        _ = self.contexts^

    def close(mut self) raises:
        if self.busy:
            raise Error("byte LM parallel: busy")
        self.usable = False
        self.trainers = List[ByteTrainer]()
        self.total = None
        self.pool_totals = List[DeviceBuffer[DType.float32]]()
        self.pool_incoming = List[DeviceBuffer[DType.float32]]()
        for i in range(len(self.contexts)):
            self.contexts[i].synchronize()
        self.contexts = List[DeviceContext]()

    def open(mut self, devices: List[Int], shards: Int,
             p: List[Float32], m: List[Float32], v: List[Float32],
             flags: List[Bool], completed: Int, opt: OptimizerConfig,
             shape: ByteConfig, pool_optimizer: Bool = False) raises:
        if self.busy or len(self.contexts) != 0:
            raise Error("byte LM parallel: already open")
        if shards < 1 or shards > 1024 or len(devices) < 1 or len(devices) > shards:
            raise Error("byte LM parallel: require 1 <= devices <= shards <= 1024")
        comptime if STEP_PHASE_TIMERS:
            if len(devices) > 1:
                raise Error("byte LM parallel: process-global phase counters cannot profile concurrent devices")
        for i in range(len(devices)):  # small-loop(devices: device ids, at most the visible GPUs): negative and duplicate device-id refusal
            if devices[i] < 0:
                raise Error("byte LM parallel: negative device index")
            for j in range(i):  # small-loop(i: earlier device ids, at most the visible GPUs): duplicate-id refusal on the device list
                if devices[i] == devices[j]:
                    raise Error("byte LM parallel: duplicate device index")
        if pool_optimizer and len(devices) > shape.n_total():
            raise Error("byte LM optimizer pool: empty ownership range")
        comptime if OPT_RECORD_INTERMEDIATES:
            if pool_optimizer:
                raise Error("byte LM optimizer pool: recorded intermediates are unsupported")
        self.pool_optimizer = pool_optimizer
        self.logical_shards = shards
        # Each physical replica begins from exactly the same host bytes.
        try:
            var caller = driver_caller_device()  # lane driver-ctx: the opening thread's record, read once
            for i in range(len(devices)):  # small-loop(devices: device ids, at most the visible GPUs): one context and replica trainer per device
                # one process-lifetime context per device (core/neural_context.mojo `process_ctx`; was core/process_device_ctx.mojo,
                # lane metal-long-process): a context per open was a new
                # Metal command queue per trainer, and a long Apple process ran out of them;
                # keyed by (caller, device) (core/driver_device_ctx.mojo, lane driver-ctx)
                self.contexts.append(driver_keyed_ctx[_BYTE_VALIDATE_CTX](caller, devices[i]))
                self.trainers.append(ByteTrainer(self.contexts[i], p, m, v,
                    flags, completed, opt, shape,
                    shape.n_total()*i//len(devices) if pool_optimizer else 0,
                    shape.n_total()*(i+1)//len(devices)-shape.n_total()*i//len(devices) if pool_optimizer else -1))
            if pool_optimizer:
                for i in range(len(devices)):
                    var owned = self.trainers[i].buffers.optimizer_count
                    self.pool_totals.append(self.contexts[i].enqueue_create_buffer[DType.float32](owned))
                    self.pool_incoming.append(self.contexts[i].enqueue_create_buffer[DType.float32](owned))
                    self.contexts[i].synchronize()
            else:
                self.total = self.contexts[0].enqueue_create_buffer[DType.float32](shape.n_total())
                self.contexts[0].synchronize()
        except error:
            self.close()
            raise error
        self.usable = True

    def require_open(self) raises:
        if self.busy or not self.usable or len(self.trainers) == 0:
            raise Error("byte LM parallel: closed, busy or lost; restore an export")

    def set_learning_rate(mut self, lr: Float32) raises:
        """Replace the optimizer's learning rate on every replica before the
        next update (a per-step schedule computed on the host). Every other
        optimizer scalar is untouched; the new configuration is admitted by
        `byte_validate_optimizer` exactly as the one `open` took. The step
        scalars are derived from the configuration at each update
        (`device_step_scalars`), so the change takes effect at the next
        `step` or `apply_gradient` and never inside one."""
        self.require_open()
        var cfg = self.trainers[0].optimizer.copy()
        cfg.lr = lr
        byte_validate_optimizer(cfg)
        for i in range(len(self.trainers)):
            self.trainers[i].optimizer.lr = lr

    def broadcast_parameters(mut self) raises:
        # Every source range is authoritative on exactly one device. Copies
        # never overwrite another device's owned range.
        for source in range(len(self.trainers)):  # small-loop(trainers: replicas, one per device): device-to-device parameter broadcast per owner range
            var first = self.trainers[source].buffers.optimizer_first
            var n = self.trainers[source].buffers.optimizer_count
            var part = self.trainers[source].buffers.param.create_sub_buffer[DType.float32](first,n)
            for target in range(len(self.trainers)):  # small-loop(trainers: replicas, one per device): device-to-device copy of one owner range to each replica
                if target == source:
                    continue
                var dest = self.trainers[target].buffers.param.create_sub_buffer[DType.float32](first,n)
                transfer_bytes(self.contexts[source], self.contexts[target], part, dest, n, True)
        for rank in range(len(self.trainers)):
            self.contexts[rank].synchronize()

    def rollback(mut self) raises:
        # Attempt EVERY replica even when one device is lost. Never expose a
        # surviving subset as a usable group after partial recovery.
        var lost = False
        for i in range(len(self.trainers)):
            try:
                self.trainers[i].grad_step = -1
                if self.pool_optimizer:
                    pool_restore(self.contexts[i], self.trainers[i])
                elif self.trainers[i].shadow_valid:
                    _ = byte_rollback(self.contexts[i], self.trainers[i])
                else:
                    self.trainers[i].validate_device_state(self.contexts[i], self.trainers[i].completed_steps)
                self.trainers[i].healthy = True
            except:
                lost = True
        if self.pool_optimizer and not lost:
            try:
                self.broadcast_parameters()
                for i in range(len(self.trainers)):
                    self.trainers[i].validate_device_state(self.contexts[i], self.trainers[i].completed_steps)
            except:
                lost = True
        if lost:
            self.usable = False
            raise Error("byte LM parallel: replica recovery failed; restore an export")

    def _require_single_replicated(self) raises:
        self.require_open()
        if len(self.trainers) != 1 or self.pool_optimizer:
            raise Error("byte LM parallel: shard_gradient/apply_gradient require one device and a replicated optimizer")
        if not self.trainers[0].healthy or self.busy:
            raise Error("byte LM parallel: replica is not ready")

    def shard_gradient(mut self, ids: List[Int32]) raises -> Float32:
        """One shard's gradient from the CURRENT state, into `buffers.grad`,
        with NO update: the worker half of a step whose shards run in other
        processes (mojolearn.cross_vendor). The same `byte_gradient_device`
        and finiteness scan `step` runs per shard; parameters, moments and
        flags are untouched, so the committed-gradient export is voided."""
        self._require_single_replicated()
        byte_validate_tokens(ids, self.trainers[0].config)
        var n = self.trainers[0].config.n_total()
        self.busy = True
        self.trainers[0].grad_step = -1
        var loss: Float32
        try:
            loss = byte_gradient_device(self.contexts[0], self.trainers[0], ids)
            _require_device_finite(self.contexts[0], self.trainers[0].scan,
                self.trainers[0].buffers.grad, n, "shard gradients")
        except error:
            self.busy = False
            raise error
        self.busy = False
        return loss

    def apply_gradient(mut self, total: MutPointer[Float32, MutUntrackedOrigin]) raises:
        """Commit one step with a summed gradient folded elsewhere (the same
        ordered left fold `step` runs, done by the caller). From here on this
        is `step`'s replicated tail verbatim: the total lands in
        `buffers.grad`, is scanned, and `byte_update_device` updates.
        Lane cpu4-python: `total` is the caller's `n_total` floats, copied
        straight to the device (no host List, no host staging loop)."""
        self._require_single_replicated()
        var n = self.trainers[0].config.n_total()
        if self.trainers[0].completed_steps >= 999999:
            raise Error("byte LM parallel: step bound reached")
        self.busy = True
        self.trainers[0].shadow_valid = False
        self.trainers[0].grad_step = -1
        self.trainers[0].healthy = False
        try:
            var staged = _upload_from(self.contexts[0], total, n)
            _copy_into(self.contexts[0], self.trainers[0].buffers.grad, staged, 0, 0, n)
            self.contexts[0].synchronize()
            _ = staged^
            _require_device_finite(self.contexts[0], self.trainers[0].scan,
                self.trainers[0].buffers.grad, n, "summed gradients")
            byte_update_device(self.contexts[0], self.trainers[0])
            self.contexts[0].synchronize()
            self.trainers[0].healthy = True
        except error:
            self.busy = False
            self.rollback()
            raise error
        self.busy = False

    # ---- the device fold for a live worker (mojolearn.cross_vendor, chained) ----
    # A worker's block of the flat left fold, kept ON THIS DEVICE in `total`
    # (the same accumulator `step` folds into) with the same
    # `_ordered_add_kernel`, so the bits are `step`'s bits and nothing is
    # downloaded per shard. `fold_reset` starts the fold empty or from a
    # received prefix; `shard_gradient_fold` computes one shard's gradient and
    # folds it in; `fold_add` folds in a gradient held on the host (a shard
    # computed before the prefix arrived); `fold_export` downloads the total.

    def fold_clear(mut self) raises:
        """Start this worker's fold empty."""
        self._require_single_replicated()
        self.fold_started = False

    def fold_reset(mut self, prefix: MutPointer[Float32, MutUntrackedOrigin]) raises:
        """Start the fold from a received prefix: the caller's `n_total`
        floats, copied straight to the device (lane cpu4-python)."""
        self._require_single_replicated()
        var n = self.trainers[0].config.n_total()
        var staged = _upload_from(self.contexts[0], prefix, n)
        # pass 3 (N157): the binding hands the caller's buffer over unread;
        # the finiteness refusal is this device scan of the uploaded copy,
        # before the fold changes (it was a host scan of a host copy).
        _require_device_finite(self.contexts[0], self.trainers[0].scan, staged, n, "fold prefix")
        _copy_into(self.contexts[0], self.total.value(), staged, 0, 0, n)
        self.contexts[0].synchronize()
        _ = staged^
        self.fold_started = True

    def shard_gradient_fold(mut self, ids: List[Int32]) raises -> Float32:
        var loss = self.shard_gradient(ids)
        var n = self.trainers[0].config.n_total()
        ref incoming = self.trainers[0].buffers.grad
        if not self.fold_started:
            _copy_into(self.contexts[0], self.total.value(), incoming, 0, 0, n)
            self.fold_started = True
        else:
            self.contexts[0].enqueue_function[_ordered_add_kernel](
                self.total.value().unsafe_ptr(), incoming.unsafe_ptr(), Int32(n),
                grid_dim=((n + 127) // 128, 1, 1), block_dim=(128, 1, 1))
        self.contexts[0].synchronize()
        return loss

    def fold_add(mut self, gradient: MutPointer[Float32, MutUntrackedOrigin]) raises:
        """Fold in a gradient held on the host: the caller's `n_total`
        floats, copied straight to the device (lane cpu4-python)."""
        self._require_single_replicated()
        var n = self.trainers[0].config.n_total()
        var staged = _upload_from(self.contexts[0], gradient, n)
        # pass 3 (N157): device refusal of a non-finite host gradient, before
        # it is folded (the binding no longer scans a host copy).
        _require_device_finite(self.contexts[0], self.trainers[0].scan, staged, n, "fold gradient")
        if not self.fold_started:
            _copy_into(self.contexts[0], self.total.value(), staged, 0, 0, n)
            self.fold_started = True
        else:
            self.contexts[0].enqueue_function[_ordered_add_kernel](
                self.total.value().unsafe_ptr(), staged.unsafe_ptr(), Int32(n),
                grid_dim=((n + 127) // 128, 1, 1), block_dim=(128, 1, 1))
        self.contexts[0].synchronize()
        _ = staged^

    def fold_export(mut self) raises -> List[Float32]:
        self._require_single_replicated()
        if not self.fold_started:
            raise Error("byte LM parallel: nothing has been folded")
        var n = self.trainers[0].config.n_total()
        return download_f32(self.contexts[0], self.total.value(), n)

    def fold_export_into(mut self, dst: MutPointer[Float32, MutUntrackedOrigin]) raises:
        """`fold_export` written straight into caller memory of `n_total`
        floats (DEVIATION 3120): one device-to-host copy, no List."""
        self._require_single_replicated()
        if not self.fold_started:
            raise Error("byte LM parallel: nothing has been folded")
        var n = self.trainers[0].config.n_total()
        download_f32_into(self.contexts[0], self.total.value(), n, dst)

    def step(mut self, shards: List[List[Int32]]) raises -> List[Float32]:
        self.require_open()
        if len(shards) != self.logical_shards:
            raise Error("byte LM parallel: logical shard count mismatch")
        var completed = self.trainers[0].completed_steps
        if completed >= 999999:
            raise Error("byte LM parallel: step bound reached")
        for i in range(len(shards)):
            byte_validate_tokens(shards[i], self.trainers[0].config)
        for i in range(len(self.trainers)):  # small-loop(trainers: replicas, one per device): replica health and step-count admission
            if not self.trainers[i].healthy or self.trainers[i].completed_steps != completed:
                raise Error("byte LM parallel: replica state mismatch")
        self.busy = True
        for i in range(len(self.trainers)):
            self.trainers[i].shadow_valid = False
            self.trainers[i].grad_step = -1
            self.trainers[i].healthy = False
        var losses = List[Float32](length=self.logical_shards, fill=Float32(0))
        var n = self.trainers[0].config.n_total()
        try:
            # A wave owns one trainer/context per task. Lists cannot resize
            # until the join. No task touches a different task's state, and
            # every task has finished before reduction, reuse or rollback.
            var width = len(self.trainers)
            var start = 0
            while start < self.logical_shards:
                var active = min(width, self.logical_shards - start)
                var failed = List[Int](length=active, fill=0)
                var cp = rebind[MutPointer[DeviceContext, MutUntrackedOrigin]](self.contexts.unsafe_ptr())
                var tp = rebind[MutPointer[ByteTrainer, MutUntrackedOrigin]](self.trainers.unsafe_ptr())
                var sp = rebind[MutPointer[List[Int32], MutUntrackedOrigin]](shards.unsafe_ptr())
                var lp = rebind[MutPointer[Float32, MutUntrackedOrigin]](losses.unsafe_ptr())
                var fp = rebind[MutPointer[Int, MutUntrackedOrigin]](failed.unsafe_ptr())
                var base = start

                # One host thread per device: each rank's thread drives only
                # its own context (the multi-GPU dispatch), no host compute.
                def _gradient_task(rank: Int) {imm cp, imm tp, imm sp, imm lp, imm fp, imm base, imm n}:
                    try:
                        ref ctx = cp[unsafe_offset=rank]
                        lp[unsafe_offset=base + rank] = byte_gradient_device(ctx, tp[unsafe_offset=rank], sp[unsafe_offset=base + rank])
                        _require_device_finite(ctx, tp[unsafe_offset=rank].scan,
                            tp[unsafe_offset=rank].buffers.grad, n, "shard gradients")
                        ctx.synchronize()
                    except:
                        fp[unsafe_offset=rank] = 1

                if active == 1:
                    _gradient_task(0)
                else:
                    host_parallelize(_gradient_task, active)
                for rank in range(active):  # small-loop(active: replicas in this wave, one per device): failed-shard flags of the wave
                    if failed[rank] != 0:
                        raise Error("byte LM parallel: gradient shard " + String(start + rank) + " failed")
                # Every parameter keeps the same logical left fold. Owners
                # reduce disjoint ranges, so no cross-owner sum exists.
                for rank in range(active):
                    if self.pool_optimizer:
                        for owner in range(width):
                            var first = self.trainers[owner].buffers.optimizer_first
                            var owned = self.trainers[owner].buffers.optimizer_count
                            var source_first = first
                            comptime if is_defined["MOJOLEARN_BYTE_LM_PARALLEL_SABOTAGE"]():
                                # Check-only arm: later OWNERS read their
                                # gradient columns one column early (`owner`,
                                # not `rank`: `rank` is the microbatch index
                                # within the wave, `owner` is the column-range
                                # rank whose offset the shift is about). The
                                # length `owned` is unchanged, so every
                                # transfer, add and write-back keeps its size,
                                # and the write-back at the bottom of the step
                                # still uses the true `first`. INERT AT ONE
                                # DEVICE: `optimizer_first` is 0 at owner 0.
                                # The step's OWN returned losses are computed
                                # before the reduction, so the move shows in
                                # the parameters and in the next step.
                                if owner > 0:
                                    source_first = first - 1
                            var part = self.trainers[rank].buffers.grad.create_sub_buffer[DType.float32](source_first,owned)
                            transfer_bytes(self.contexts[rank], self.contexts[owner], part,
                                self.pool_incoming[owner], owned, rank != owner)
                            if start + rank == 0:
                                _copy_into(self.contexts[owner],self.pool_totals[owner],self.pool_incoming[owner],0,0,owned)
                            else:
                                self.contexts[owner].enqueue_function[_ordered_add_kernel](
                                    self.pool_totals[owner].unsafe_ptr(),self.pool_incoming[owner].unsafe_ptr(),Int32(owned),
                                    grid_dim=((owned+127)//128,1,1),block_dim=(128,1,1))
                            self.contexts[owner].synchronize()
                    else:
                        # Rank zero's gradient has entered the fold before a
                        # later rank may overwrite it.  Reuse that now-dead
                        # full gradient as the transfer staging buffer rather
                        # than retaining a second full-model allocation on
                        # device zero.  `total` remains a distinct accumulator,
                        # so the logical left fold and every FP operation are
                        # unchanged.  On later waves rank zero first computes
                        # its new shard into the same buffer, consumes it, and
                        # only then can a remote transfer overwrite it again.
                        ref incoming = self.trainers[0].buffers.grad
                        if rank != 0:
                            var source = self.trainers[rank].buffers.grad.create_sub_buffer[DType.float32](0, n)
                            transfer_bytes(self.contexts[rank], self.contexts[0], source, incoming, n, True)
                        if start + rank == 0:
                            _copy_into(self.contexts[0], self.total.value(), incoming, 0, 0, n)
                        else:
                            self.contexts[0].enqueue_function[_ordered_add_kernel](
                                self.total.value().unsafe_ptr(), incoming.unsafe_ptr(), Int32(n),
                                grid_dim=((n + 127) // 128, 1, 1), block_dim=(128, 1, 1))
                        self.contexts[0].synchronize()
                start += active
            # Assemble each committed full-gradient replica from disjoint
            # owner ranges. Complete ALL copies/scans before any update.
            for i in range(len(self.trainers)):
                if self.pool_optimizer:
                    for owner in range(width):  # small-loop(width: optimizer owners, one per device): device-to-device gradient range transfers
                        var first = self.trainers[owner].buffers.optimizer_first
                        var owned = self.trainers[owner].buffers.optimizer_count
                        var target = self.trainers[i].buffers.grad.create_sub_buffer[DType.float32](first,owned)
                        transfer_bytes(self.contexts[owner], self.contexts[i], self.pool_totals[owner], target,
                            owned, owner != i)
                    self.contexts[i].synchronize()
                else:
                    transfer_bytes(self.contexts[0], self.contexts[i], self.total.value(),
                        self.trainers[i].buffers.grad, n, i != 0)
                if self.pool_optimizer:
                    pool_maybe_fault(self.contexts[i], self.trainers[i].buffers.grad, "grad_nonfinite", 0, _FAULT_NAN, self.trainers[i].buffers.optimizer_first)
                _require_device_finite(self.contexts[i], self.trainers[i].scan,
                    self.trainers[i].buffers.grad, n, "summed gradients")
            if self.pool_optimizer:
                for i in range(len(self.trainers)):
                    pool_snapshot(self.contexts[i], self.trainers[i])
                for i in range(len(self.trainers)):
                    pool_update(self.contexts[i], self.trainers[i])
                self.broadcast_parameters()
                for i in range(len(self.trainers)):
                    self.trainers[i].validate_device_state(self.contexts[i], completed + 1)
                for i in range(len(self.trainers)):
                    self.trainers[i].completed_steps = completed + 1
                    self.trainers[i].grad_step = completed + 1
            else:
                for i in range(len(self.trainers)):
                    byte_update_device(self.contexts[i], self.trainers[i])
            for i in range(len(self.trainers)):
                self.contexts[i].synchronize()
                self.trainers[i].healthy = True
        except error:
            self.busy = False
            self.rollback()
            raise error
        self.busy = False
        return losses^
