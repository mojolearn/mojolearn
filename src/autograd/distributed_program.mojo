# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native data-parallel training of user-captured graphs. Logical microbatches,
# their gradient fold order and dropout counters never depend on GPU count.
# Parameters are replicated; optimizer moments and gradient accumulators are
# physically partitioned into disjoint contiguous ranges. Transport stages
# bytes through native host memory (also valid on AMD without peer access).
# No speedup or cross-vendor qualification is inferred from this source.
from std.memory import unsafe_memcpy
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_FILL, OP_SCALE, dummy_ptr
from autograd.ops import OP_AG_ACCUMULATE
from autograd.program_executor import ProgramExecutor
from autograd.program import OpsProgram, PROGRAM_IN_IDS, same_shape
from autograd.program_replay_metadata import PreparedProgramReplay
from autograd.program_runtime import minibatch_rows
from autograd.rankn import ShapeN
from autograd.optim import OptimizerConfig, OptimizerState, step_lr, optimizer_slots
from autograd.epoch_schedule import epoch_lr
from autograd.data import epoch_order, gather_rows, DATA_MAX_ROWS
from autograd.loss_fold import LossFold
from autograd.cast_ops import upload_cast, upload_cast_i32
from core.cast_in import CastIn
from core.host_parallel import host_parallelize
from core.device_plan import device_plan_logical
from checks.numerics import identical_mul, identical_div, identical_mul_add, ftz
# lane dist-train (2026-12-07): the data position, the periodic checkpoint and the Coordinator membership
from std.memory import bitcast
from autograd.program import program_words
from training.checkpoint import Checkpoint, save_checkpoint, CKPT_SECTION_DISTRIBUTED_PROGRAM
from autograd.distributed_join import DistributedJoin, distributed_owned_shards
from training.optimizer_cross_worker import (
    optimizer_state_digest, optimizer_worker_join, optimizer_worker_round, optimizer_worker_commit,
    optimizer_worker_close, optimizer_worker_leave,
)

# the checkpoint record versions (autograd/distributed_checkpoint.mojo reads them): 1 without THE DATA POSITION, 2
# with its three header words, 3 (lane driver-gaps, 2026-12-08) the same words with THE WHOLE-GROUP FOLD: the carried
# loss fold of a joined process covers every logical shard of the group (the Coordinator relays every shard's loss
# and denominator, core/cross_vendor_native_run.mojo CROSS_PROTOCOL_V2), where a version-2 joined process carried its
# own shards' only. A version-2 record standing inside an epoch is refused in words (its carried fold may be one
# process's); at an epoch boundary it carries nothing and loads.
comptime DISTRIBUTED_RECORD_VERSION = 1
comptime DISTRIBUTED_RECORD_VERSION_2 = 2
comptime DISTRIBUTED_RECORD_VERSION_3 = 3
comptime DISTRIBUTED_HEADER_WORDS = 13
comptime DISTRIBUTED_HEADER_WORDS_2 = 16


struct ProgramReplica[E: Exec & Movable & Deinitable](Movable):
    var executor: ProgramExecutor[Self.E]
    var program: OpsProgram
    var params: List[FP]
    var trainable: List[Bool]
    var full: List[FP]
    var dataset_storage: List[FP]
    var batches: List[FP]
    var batch_shapes: List[ShapeN]
    var input_widths: List[Int]
    var replay: PreparedProgramReplay
    var replay_ready: Bool
    var parameter_leaves: List[Int]
    var loss_word: List[Float32]
    # lane rnn-parity-c: the denominator of the last microbatch (a two-output program's second output, (loss sum,
    # denominator) with loss="output"; else the microbatch's rows), read with the loss word
    var den_word: List[Float32]
    var den: Float32
    var target: FP
    var batch_target: FP
    var indices: FP
    var dataset_ready: Bool
    var target_cols: Int
    var gradients: List[FP]
    var loss: Float32
    var states: List[OptimizerState]
    var totals: List[FP]
    var incoming: List[FP]
    var first: List[Int]
    var width: List[Int]

    def __init__(out self, var ex: Self.E, p: OpsProgram, values: List[List[Float32]],
                 trainable: List[Bool], cfg: OptimizerConfig, rank: Int, world: Int) raises:
        self.executor = ProgramExecutor[Self.E](ex^)
        self.program = p.copy()
        self.params = List[FP]()
        self.trainable = trainable.copy()
        self.full = List[FP]()
        self.dataset_storage = List[FP]()
        self.batches = List[FP]()
        self.batch_shapes = List[ShapeN]()
        self.input_widths = List[Int]()
        self.replay = PreparedProgramReplay()
        self.replay_ready = False
        self.parameter_leaves = List[Int](capacity=len(p.params))
        self.loss_word = List[Float32](length=1, fill=Float32(0))
        self.den_word = List[Float32](length=1, fill=Float32(0))
        self.den = Float32(0)
        self.target = dummy_ptr()
        self.batch_target = dummy_ptr()
        self.indices = dummy_ptr()
        self.dataset_ready = False
        self.target_cols = 1
        self.gradients = List[FP]()
        self.loss = Float32(0)
        self.states = List[OptimizerState]()
        self.totals = List[FP]()
        self.incoming = List[FP]()
        self.first = List[Int]()
        self.width = List[Int]()
        for j in range(len(p.params)):  # driver-loop: parameter ownership table
            var sh = p.param_shapes[j]
            var src = CastIn.f32_c(Int(values[j].unsafe_ptr()), sh.rows(), sh.cols())
            var h = self.executor.load_param(src, sh)
            self.program.params[j] = h
            self.params.append(self.executor.param_buffer(h))
            self.gradients.append(dummy_ptr())
            # A shape-independent partition: adjacent owners cover the whole
            # tensor exactly once, including uneven widths and empty owners.
            var lo = sh.count() * rank // world
            var n = sh.count() * (rank + 1) // world - lo
            self.first.append(lo)
            self.width.append(n)
            self.states.append(OptimizerState(self.executor.session.ex, cfg, max(1, n)) if trainable[j] else OptimizerState())
            self.totals.append(self.executor.session.ex.alloc(max(1, n)))
            self.incoming.append(self.executor.session.ex.alloc(max(1, n)))

    def release_dataset(mut self) raises:
        # Register every acquisition immediately, including a partial setup.
        # Full/batch lists borrow these buffers and need not have equal lengths.
        for j in range(len(self.dataset_storage)):  # driver-loop: call-scoped allocation owners
            self.executor.session.ex.free(self.dataset_storage[j])
        self.dataset_storage.clear()
        self.full.clear()
        self.batches.clear()
        self.batch_shapes.clear()
        self.input_widths.clear()
        self.target = dummy_ptr()
        self.batch_target = dummy_ptr()
        self.indices = dummy_ptr()
        self.dataset_ready = False

    def prepare(mut self, srcs: List[CastIn], shapes: List[ShapeN], target: CastIn,
                batch: Int, loss_kind: Int) raises:
        self.release_dataset()
        var rows = shapes[0].d[0]
        try:
            for k in range(len(srcs)):  # driver-loop: input arrays
                var buf = self.executor.session.ex.alloc(srcs[k].count())
                self.dataset_storage.append(buf)
                self.full.append(buf)
                var batch_buf = self.executor.session.ex.alloc(batch * (shapes[k].count() // rows))
                self.dataset_storage.append(batch_buf)
                self.batches.append(batch_buf)
                self.batch_shapes.append(shapes[k])
                self.input_widths.append(shapes[k].count() // rows)
                if self.program.in_kinds[k] == PROGRAM_IN_IDS:
                    upload_cast_i32(self.executor.session.ex, buf, srcs[k], "distributed program ids")
                else:
                    upload_cast(self.executor.session.ex, buf, srcs[k])
            self.target_cols = max(1, target.cols)
            self.target = self.executor.session.ex.alloc(max(1, target.count()))
            self.dataset_storage.append(self.target)
            self.batch_target = self.executor.session.ex.alloc(max(1, batch * self.target_cols))
            self.dataset_storage.append(self.batch_target)
            self.indices = self.executor.session.ex.alloc(rows)
            self.dataset_storage.append(self.indices)
            if loss_kind != 0:
                upload_cast(self.executor.session.ex, self.target, target)
            self.dataset_ready = True
        except error:
            self.release_dataset()
            raise error

    def gradient(mut self, start: Int, count: Int, loss_kind: Int, delta: Float32,
                 stream: Int) raises:
        self.executor.clear()
        self.executor.record()
        # Dataset-invariant widths/shapes were captured during prepare. Only
        # the current logical microbatch's leading dimension changes here.
        for k in range(len(self.full)):  # driver-loop: input arrays
            gather_rows(self.executor.session.ex, self.full[k], self.indices, start, count,
                        self.input_widths[k], self.batches[k])
            self.batch_shapes[k].d[0] = count
        if loss_kind != 0:
            gather_rows(self.executor.session.ex, self.target, self.indices, start, count,
                        self.target_cols, self.batch_target)
        # Each physical replica owns an immutable graph and separate scratch.
        # Prepare only on its first executed microbatch; no sharing between
        # concurrently active workers, and dropout keys still use stream.
        if not self.replay_ready:
            self.replay = PreparedProgramReplay(self.program)
            self.replay_ready = True
        self.parameter_leaves.clear()
        var outs = self.executor.forward(self.program, self.replay, self.batches,
                                         self.batch_shapes, self.params, self.trainable,
                                         self.parameter_leaves, stream)
        var output = self.executor.tensor(outs[0])
        var y = self.executor.target(self.batch_target, count, self.target_cols)
        var loss = self.executor.loss(output, y, loss_kind, delta)
        if self.executor.requires_grad(loss):
            self.executor.backward(loss)
        for j in range(len(self.params)):  # driver-loop: parameter gradients
            if self.trainable[j]:
                # A selected parameter behind detach/copy has the zero
                # derivative. Keep the existing global optimizer clock:
                # momentum/decay still use this explicit zero gradient.
                self.gradients[j] = self.executor.parameter_gradient(
                    self.parameter_leaves[j], self.program.param_shapes[j].count())
        # (one wait for the words: each had its own before the last one)
        self.executor.session.ex.download_async(
            FP(unsafe_from_address=Int(self.loss_word.unsafe_ptr())), self.executor.session.tape.value(loss), 1)
        var num_den = loss_kind == 0 and len(outs) == 2
        if num_den:
            # lane rnn-parity-c: the numerator form, outs = (loss sum, denominator): the denominator word beside it
            var den = self.executor.tensor(outs[1])
            if self.executor.session.tape.rows(den) * self.executor.session.tape.cols(den) != 1:
                raise Error("ValueError: distributed fit: the denominator output must be one scalar")
            self.executor.session.ex.download_async(
                FP(unsafe_from_address=Int(self.den_word.unsafe_ptr())), self.executor.session.tape.value(den), 1)
        self.executor.session.ex.sync()
        self.loss = self.loss_word[0]
        self.den = self.den_word[0] if num_den else Float32(count)

    def clear_totals(mut self) raises:
        for j in range(len(self.params)):  # driver-loop: owned gradient ranges
            if self.trainable[j] and self.width[j] > 0:
                var a = Args()
                a.p0 = self.totals[j]
                a.f0 = Float32(0)
                self.executor.session.ex.launch[OP_FILL](a, self.width[j])

    def scale_totals(mut self, factor: Float32) raises:
        """Lane rnn-parity-c: the folded gradient ranges times `factor` (the loss fold's 1 / D of the numerator
        form, autograd/loss_fold.mojo final_scale); one scale launch an owned range."""
        for j in range(len(self.params)):  # driver-loop: owned gradient ranges
            if self.trainable[j] and self.width[j] > 0:
                var a = Args()
                a.p0 = self.totals[j]
                a.f0 = factor
                self.executor.session.ex.launch[OP_SCALE](a, self.width[j])

    def update(mut self, cfg: OptimizerConfig, step: Int, lr: Float32) raises:
        for j in range(len(self.params)):  # driver-loop: disjoint optimizer ranges
            if self.trainable[j] and self.width[j] > 0:
                step_lr(self.executor.session.ex, cfg, self.states[j], self.params[j].unsafe_offset(self.first[j]),
                        self.totals[j], self.width[j], step, lr)
        self.executor.session.ex.sync()

    def close(mut self) raises:
        self.release_dataset()
        self.executor.clear_temps()
        for j in range(len(self.states)):  # driver-loop: optimizer range owners
            if self.trainable[j]:
                self.states[j].release(self.executor.session.ex)
            self.executor.session.ex.free(self.totals[j])
            self.executor.session.ex.free(self.incoming[j])
        self.states.clear()
        self.executor.close()
        self.replay = PreparedProgramReplay()
        self.replay_ready = False
        self.parameter_leaves = List[Int]()
        self.loss_word = List[Float32]()


struct DistributedProgram[E: Exec & Movable & Deinitable](Movable):
    var workers: List[ProgramReplica[Self.E]]
    var program: OpsProgram
    var trainable: List[Bool]
    var devices: List[Int]
    var logical_shards: Int
    var cfg: OptimizerConfig
    var optimizer_ints: List[Int]
    var optimizer_floats: List[Float32]
    var epoch: Int
    var step: Int
    var seed: UInt64
    var busy: Bool
    var usable: Bool
    # lane dist-train (2026-12-07): THE DATA POSITION. `batch` is the first row of the next minibatch of epoch
    # `epoch` (0: an epoch boundary); `carry_num` / `carry_den` the epoch's loss fold so far (autograd/loss_fold.mojo
    # LossFold's num and den), so a fit resumed inside an epoch continues at that minibatch and its loss_curve word is
    # the uninterrupted run's. Written by a periodic checkpoint (fit(checkpoint_every=)), kept by the checkpoint
    # (record version 2, autograd/distributed_checkpoint.mojo).
    var batch: Int
    var carry_num: Float32
    var carry_den: Float32
    # lane dist-train: the membership of a cross-vendor Coordinator's group (autograd/distributed_join.mojo); not
    # joined: the in-process fold, as before
    var cross: DistributedJoin
    # the host words a range passes through between two devices (every trainable parameter's count; made by the first
    # `fit` over several devices and kept)
    var stage: List[Float32]

    def __init__(out self, p: OpsProgram, trainable: List[Bool], devices: List[Int],
                 logical_shards: Int, cfg: OptimizerConfig, oi: List[Int], of: List[Float32],
                 seed: UInt64) raises:
        if logical_shards < 1 or len(devices) < 1 or len(devices) > logical_shards:
            raise Error("distributed program requires 1 <= physical devices <= logical_shards")
        if len(p.params) < 1 or (len(p.outs) != 1 and len(p.outs) != 2) or p.n_in < 1:
            raise Error("distributed training requires inputs, parameters and one output (or two: the loss sum and "
                        + "its denominator)")
        # (lane w507) a repeat is admitted on the thread of the verify's multi-driver check (core/device_plan.mojo THE
        # MULTI-DRIVER CHECK'S LOGICAL RANKS): each replica still owns its own context on that device
        var logical = len(devices) > 1 and device_plan_logical() > 0
        for i in range(len(devices)):  # small-loop(devices: physical device IDs): admission
            if devices[i] < 0:
                raise Error("distributed program: negative device ID")
            for j in range(0 if logical else i):  # small-loop(i: preceding device IDs): distinct ownership
                if devices[i] == devices[j]:
                    raise Error("distributed program: duplicate physical device ID")
        self.workers = List[ProgramReplica[Self.E]]()
        self.program = p.copy()
        self.trainable = trainable.copy()
        self.devices = devices.copy()
        self.logical_shards = logical_shards
        self.cfg = cfg
        self.optimizer_ints = oi.copy()
        self.optimizer_floats = of.copy()
        self.epoch = 0
        self.step = 0
        self.seed = seed
        self.busy = False
        self.usable = True
        self.batch = 0
        self.carry_num = Float32(0)
        self.carry_den = Float32(0)
        self.cross = DistributedJoin()
        self.stage = List[Float32]()

    def ready(self) raises:
        if self.busy or not self.usable or len(self.workers) != len(self.devices):
            raise Error("distributed program is busy, closed or failed; restore a checkpoint")

    def fold(mut self, source: Int, weight: Float32) raises:
        # Reduction always visits logical shard 0,1,... . Physical owners
        # operate on disjoint element ranges and never reduce each other.
        # Host staging is a byte copy; arithmetic stays on the owning Exec.
        # (lane w1359: the other owners' ranges come home into the kept stage behind ONE wait of the source, where each
        # parameter's each range had a host list and a wait of its own; the source's own ranges never leave its device.
        # The source's gradients are this shard's alone: its next shard makes them again.)
        var wp = rebind[MutPointer[ProgramReplica[Self.E], MutUntrackedOrigin]](self.workers.unsafe_ptr())
        var width = len(self.workers)
        var stage = FP(unsafe_from_address=Int(self.stage.unsafe_ptr()))
        if width > 1:
            var at = 0
            for j in range(len(self.program.params)):  # driver-loop: parameters
                if not self.trainable[j]:
                    continue
                for rank in range(width):  # driver-loop: optimizer slice owners
                    var n = wp[unsafe_offset=rank].width[j]
                    if n > 0 and rank != source:
                        wp[unsafe_offset=source].executor.session.ex.download_async(
                            stage.unsafe_offset(at), wp[unsafe_offset=source].gradients[j].unsafe_offset(wp[unsafe_offset=rank].first[j]), n)
                        at += n
            if at > 0:
                wp[unsafe_offset=source].executor.session.ex.sync()
        var back = 0
        for j in range(len(self.program.params)):  # driver-loop: parameters
            if not self.trainable[j]:
                continue
            for rank in range(width):  # driver-loop: optimizer slice owners
                var n = wp[unsafe_offset=rank].width[j]
                if n == 0:
                    continue
                var a = Args()
                if rank == source:  # an if, never a pointer ternary
                    a.p0 = wp[unsafe_offset=source].gradients[j].unsafe_offset(wp[unsafe_offset=rank].first[j])
                else:
                    a.p0 = wp[unsafe_offset=rank].incoming[j]
                    wp[unsafe_offset=rank].executor.session.ex.upload(a.p0, stage.unsafe_offset(back), n)
                    back += n
                a.f0 = weight
                wp[unsafe_offset=rank].executor.session.ex.launch[OP_SCALE](a, n)
                a.p1 = wp[unsafe_offset=rank].totals[j]
                wp[unsafe_offset=rank].executor.session.ex.launch[OP_AG_ACCUMULATE](a, n)
        _ = len(self.stage)  # (the copies above read and wrote it through its address)

    def broadcast(mut self) raises:
        # (lane w1359: every owner's ranges behind one wait an owner, then the uploads; one device moves nothing)
        var width = len(self.workers)
        if width == 1:
            return  # (`update` waited)
        var wp = rebind[MutPointer[ProgramReplica[Self.E], MutUntrackedOrigin]](self.workers.unsafe_ptr())
        var stage = FP(unsafe_from_address=Int(self.stage.unsafe_ptr()))
        var base = 0
        for j in range(len(self.program.params)):  # driver-loop: parameters
            if not self.trainable[j]:
                continue
            for owner in range(width):  # driver-loop: authoritative parameter ranges
                var n = wp[unsafe_offset=owner].width[j]
                if n > 0:
                    var lo = wp[unsafe_offset=owner].first[j]
                    wp[unsafe_offset=owner].executor.session.ex.download_async(
                        stage.unsafe_offset(base + lo), wp[unsafe_offset=owner].params[j].unsafe_offset(lo), n)
            base += self.program.param_shapes[j].count()
        for owner in range(width):  # driver-loop: the owners' queues (their ranges land)
            wp[unsafe_offset=owner].executor.session.ex.sync()
        base = 0
        for j in range(len(self.program.params)):  # driver-loop: parameters
            if not self.trainable[j]:
                continue
            for owner in range(width):  # driver-loop: authoritative parameter ranges
                var n = wp[unsafe_offset=owner].width[j]
                if n == 0:
                    continue
                var lo = wp[unsafe_offset=owner].first[j]
                for rank in range(width):  # driver-loop: parameter replicas
                    if rank != owner:
                        wp[unsafe_offset=rank].executor.session.ex.upload(
                            wp[unsafe_offset=rank].params[j].unsafe_offset(lo), stage.unsafe_offset(base + lo), n)
            base += self.program.param_shapes[j].count()
        _ = len(self.stage)  # (as `fold`)
        for rank in range(width):  # driver-loop: transfer completion
            self.workers[rank].executor.session.ex.sync()

    def fit(mut self, srcs: List[CastIn], shapes: List[ShapeN], target: CastIn,
            loss_kind: Int, delta: Float32, epochs: Int, batch: Int, shuffle: Bool,
            curve: FP, checkpoint_every: Int = 0, checkpoint_path: String = String("")) raises:
        """Train `epochs` epochs (THE DATA POSITION: a program whose `batch` stands inside an epoch first finishes
        that epoch, from that minibatch; the epoch counts as the call's first). Lane dist-train: with
        `checkpoint_every` k > 0 the program is saved to `checkpoint_path` every k optimizer steps, at a minibatch
        boundary (the atomic writer: a kill during a write leaves the previous file); load_distributed and fit
        continue at the next minibatch with no step lost or repeated, on any device count (the same logical_shards:
        the same bits). Joined to a Coordinator (autograd/distributed_join.mojo) each minibatch is one of its
        rounds."""
        self.ready()
        if checkpoint_every < 0 or (checkpoint_every > 0 and checkpoint_path.byte_length() == 0):
            raise Error("ValueError: distributed fit: checkpoint_every must be >= 0, and a period needs "
                        + "checkpoint_path")
        if epochs < 1 or batch < 1 or len(srcs) != self.program.n_in or len(shapes) != len(srcs):
            raise Error("distributed fit: invalid epochs, batch size or input count")
        var n = shapes[0].d[0]
        if n < 1 or n >= DATA_MAX_ROWS:
            raise Error("distributed fit: row count must be in [1, 2^24)")
        for k in range(len(srcs)):  # driver-loop: shape contracts
            if shapes[k].ndim < 2 or shapes[k].d[0] != n or shapes[k].ndim != self.program.in_shapes[k].ndim:
                raise Error("distributed fit: inputs must retain their captured ranks and share a sample count")
        if loss_kind < 0 or loss_kind > 5 or (loss_kind != 0 and target.rows != n):
            raise Error("distributed fit: invalid loss or target sample count")
        # lane rnn-parity-c: a program with two outputs is (loss sum, denominator) and trains with loss="output":
        # the shards' gradients fold as sum of numerators / sum of denominators (autograd/loss_fold.mojo)
        var num_den = len(self.program.outs) == 2
        if num_den and loss_kind != 0:
            raise Error("ValueError: distributed fit: a program with two outputs (the loss sum and its denominator) "
                        + "trains with loss='output'")
        var bs = min(n, batch)
        var joined = self.cross.joined()
        if joined:
            # lane dist-train: every minibatch is one Coordinator round over ALL logical shards (each shard nonempty);
            # lane driver-gaps: the round carries every shard's loss and denominator (THE WHOLE-GROUP FOLD,
            # autograd/distributed_join.mojo), so a two-output program trains joined
            var tail = n % bs
            if bs < self.logical_shards or (tail != 0 and tail < self.logical_shards):
                raise Error("ValueError: a joined DistributedProgram needs every minibatch to hold at least "
                            + "logical_shards=" + String(self.logical_shards) + " rows (batch_size "
                            + String(bs) + ", " + String(n) + " rows)")
        if self.batch >= n:
            raise Error("ValueError: distributed fit: the saved position (row " + String(self.batch)
                        + ") is past the " + String(n) + " rows given; resume on the data that was trained")
        if len(self.workers) > 1 and len(self.stage) == 0:
            var words = 0
            for j in range(len(self.program.params)):  # driver-loop: parameters (once a program)
                if self.trainable[j]:
                    words += self.program.param_shapes[j].count()
            self.stage = List[Float32](length=words, fill=Float32(0))
        self.busy = True
        try:
            for rank in range(len(self.workers)):  # driver-loop: input residency
                self.workers[rank].prepare(srcs, shapes, target, bs, loss_kind)
            var wp = rebind[MutPointer[ProgramReplica[Self.E], MutUntrackedOrigin]](self.workers.unsafe_ptr())
            var owned_p = rebind[MutPointer[Int, MutUntrackedOrigin]](self.cross.owned.unsafe_ptr())
            var since = 0  # optimizer steps since the last periodic checkpoint
            for e in range(epochs):  # driver-loop: epochs
                for rank in range(len(self.workers) if (shuffle or e == 0) else 0):  # driver-loop: native row permutations (unshuffled: one order)
                    epoch_order(wp[unsafe_offset=rank].executor.session.ex, shuffle, self.seed, self.epoch, n, wp[unsafe_offset=rank].indices)
                # the epoch's loss: sum of numerators / sum of denominators (autograd/loss_fold.mojo); with the
                # built-in losses the numerator of a shard is rows x its mean and the denominator its rows
                var epoch_fold = LossFold(not num_den, 0, Float32(0))
                var start = 0
                if e == 0 and self.batch > 0:
                    # THE DATA POSITION: the epoch continues at its saved minibatch, its loss fold carried
                    start = self.batch
                    epoch_fold.num = self.carry_num
                    epoch_fold.den = self.carry_den
                while start < n:  # driver-loop: optimizer minibatches
                    var count = minibatch_rows(start, n, bs)
                    var shards = min(self.logical_shards, count)
                    # the built-in losses' total denominator is the minibatch's rows, known now; a two-output
                    # program's is learned shard by shard (final_scale after the last wave)
                    var fold = LossFold(not num_den, shards, Float32(0) if num_den else Float32(count))
                    # the shards this process runs: all of them, or (joined) the ones it owns
                    var todo = len(self.cross.owned) if joined else shards
                    if not joined:
                        for rank in range(len(self.workers)):  # driver-loop: reset disjoint accumulators
                            wp[unsafe_offset=rank].clear_totals()
                    var base = 0
                    while base < todo:  # driver-loop: fixed logical shard waves
                        var active = min(len(self.workers), todo - base)
                        var failed = List[String](length=active, fill=String())
                        var fp = rebind[MutPointer[String, MutUntrackedOrigin]](failed.unsafe_ptr())
                        var step = self.step
                        var logical = self.logical_shards
                        def task(rank: Int) {imm wp, imm fp, imm base, imm start, imm count,
                                             imm shards, imm loss_kind, imm delta, imm step, imm logical,
                                             imm joined, imm owned_p}:
                            try:
                                var shard = owned_p[unsafe_offset=base + rank] if joined else base + rank
                                var lo = count * shard // shards
                                var hi = count * (shard + 1) // shards
                                # Stream coordinates are logical, not physical.
                                # (it ends on its rank's wait: nothing is queued when the wave folds)
                                wp[unsafe_offset=rank].gradient(start + lo, hi - lo, loss_kind, delta, step * logical + shard)
                            except err:
                                fp[unsafe_offset=rank] = String(err)
                        if active == 1:
                            task(0)
                        else:
                            host_parallelize(task, active)
                        for rank in range(active):  # driver-loop: propagate every failed shard
                            if failed[rank].byte_length() > 0:
                                raise Error("distributed logical shard " + String(base + rank) + ": " + failed[rank])
                        for rank in range(active):  # driver-loop: immutable logical left fold
                            # rows / count for the built-in losses (den_i = the shard's rows), as before
                            var den_i = wp[unsafe_offset=rank].den
                            if joined:
                                # lane dist-train: the shard's weighted gradient into its slot of the round's reply;
                                # lane driver-gaps: its loss word and denominator beside it (the loss folds run after
                                # the round, over every shard of the group)
                                self._send_shard(rank, base + rank, owned_p[unsafe_offset=base + rank], fold.weight[Self.E](den_i))
                                self.cross.losses[base + rank] = Float64(wp[unsafe_offset=rank].loss)
                                self.cross.dens[base + rank] = Float64(den_i)
                            else:
                                self.fold(rank, fold.weight[Self.E](den_i))
                                if num_den:
                                    fold.add_sum(wp[unsafe_offset=rank].loss, den_i)
                                    epoch_fold.add_sum(wp[unsafe_offset=rank].loss, den_i)
                                else:
                                    epoch_fold.add_mean(wp[unsafe_offset=rank].loss, den_i)
                        _ = len(failed)
                        base += active
                    if joined:
                        self._receive_total()
                        # lane driver-gaps: THE WHOLE-GROUP FOLD: every shard's loss and denominator, in logical
                        # shard order (the order the in-process waves fold them), into the minibatch's and the
                        # epoch's folds; a two-output program's total then takes 1 / (the denominators' sum)
                        for s in range(shards):  # driver-loop: over the group's logical shards (the relayed words)
                            var loss_s = Float32(self.cross.worker.all_losses[s])
                            var den_s = Float32(self.cross.worker.all_dens[s])
                            if num_den:
                                fold.add_sum(loss_s, den_s)
                                epoch_fold.add_sum(loss_s, den_s)
                            else:
                                epoch_fold.add_mean(loss_s, den_s)
                        var joined_scale = fold.final_scale[Self.E]()
                        if joined_scale != Float32(1):
                            for rank in range(len(self.workers)):  # driver-loop: owned gradient ranges, 1 / D
                                wp[unsafe_offset=rank].scale_totals(joined_scale)
                    else:
                        var tail_scale = fold.final_scale[Self.E]()
                        if tail_scale != Float32(1):
                            for rank in range(len(self.workers)):  # driver-loop: owned gradient ranges, 1 / D
                                wp[unsafe_offset=rank].scale_totals(tail_scale)
                    var lr = epoch_lr(self.cfg.lr, self.optimizer_ints[2], self.optimizer_ints[3],
                                      self.optimizer_floats[6], self.epoch)
                    for rank in range(len(self.workers)):  # driver-loop: sharded optimizer updates
                        wp[unsafe_offset=rank].update(self.cfg, self.step + 1, lr)
                    self.broadcast()
                    self.step += 1
                    if joined:
                        optimizer_worker_commit(self.cross.worker)  # THE STATE CHAIN: no parameter read
                    start += count
                    since += 1
                    if checkpoint_every > 0 and since >= checkpoint_every and start < n:
                        # a periodic checkpoint inside the epoch: THE DATA POSITION is the next minibatch
                        since = 0
                        self.batch = start
                        self.carry_num = epoch_fold.num
                        self.carry_den = epoch_fold.den
                        self._save_period(checkpoint_path)
                curve[unsafe_offset=e] = epoch_fold.mean()
                self.epoch += 1
                self.batch = 0
                self.carry_num = Float32(0)
                self.carry_den = Float32(0)
                if checkpoint_every > 0 and since >= checkpoint_every:
                    since = 0
                    self._save_period(checkpoint_path)  # the period ended on the epoch's last minibatch
            for rank in range(len(self.workers)):  # driver-loop: free call-scoped data
                wp[unsafe_offset=rank].release_dataset()
        except err:
            # A failed update may have touched one owner. No later use or save
            # may expose a mixed step: restore the last complete checkpoint.
            self.usable = False
            self.busy = False
            for rank in range(len(self.workers)):  # driver-loop: failed-call dataset owners
                self.workers[rank].release_dataset()
            if self.cross.joined():
                optimizer_worker_close(self.cross.worker)
            raise err
        self.busy = False

    def _save_period(mut self, path: String) raises:
        """A periodic checkpoint at a minibatch boundary (every owner's update and the broadcast have run)."""
        var ck = self.checkpoint()
        _ = save_checkpoint(path, ck)

    def checkpoint(mut self) raises -> Checkpoint:
        """The complete portable state (autograd/distributed_checkpoint.mojo's record; moved here unchanged by lane
        dist-train so a periodic checkpoint inside `fit` writes it without an import cycle), record version 3 (lane
        driver-gaps; version 2's words, THE WHOLE-GROUP FOLD): the header's three last words are THE DATA POSITION
        (the next minibatch's first row, the epoch's loss fold num and den as float32 bits)."""
        var ck = Checkpoint()
        ck.section_kind = CKPT_SECTION_DISTRIBUTED_PROGRAM
        ck.seed = self.seed
        ck.t = self.step
        ck.opt_kind = self.cfg.kind
        ck.lr = self.cfg.lr
        ck.beta1 = self.cfg.beta1
        ck.beta2 = self.cfg.beta2
        ck.eps = self.cfg.eps
        ck.weight_decay = self.cfg.weight_decay
        ck.momentum = self.cfg.momentum
        ck.nesterov = self.cfg.nesterov
        var p = self.program.copy()
        var words = program_words(p)
        # Header: version, logical shards, epoch, step, seed low/high, K,
        # graph integer/float lengths, optimizer's four option integers,
        # (version 2) the next minibatch's first row, the carried loss num / den bits.
        ck.ext_ints = [Int64(DISTRIBUTED_RECORD_VERSION_3), Int64(self.logical_shards), Int64(self.epoch),
                       Int64(self.step), Int64(self.seed & 0xffffffff), Int64(self.seed >> 32), Int64(len(p.params)),
                       Int64(len(words[0])), Int64(len(words[1]))]
        for k in range(4):  # small-loop(4: optimizer option words): metadata
            ck.ext_ints.append(Int64(self.optimizer_ints[k]))
        ck.ext_ints.append(Int64(self.batch))
        ck.ext_ints.append(Int64(Int(bitcast[DType.uint32](self.carry_num))))
        ck.ext_ints.append(Int64(Int(bitcast[DType.uint32](self.carry_den))))
        for k in range(len(self.trainable)):  # driver-loop: parameter flags
            ck.ext_ints.append(Int64(1) if self.trainable[k] else Int64(0))
        for k in range(len(words[0])):  # driver-loop: serialized graph metadata
            ck.ext_ints.append(words[0][k])
        ck.ext_floats = self.optimizer_floats.copy()
        for k in range(len(words[1])):  # driver-loop: graph float arguments
            ck.ext_floats.append(words[1][k])
        var total = 0
        ck.offsets.append(0)
        for j in range(len(p.params)):  # driver-loop: canonical tensor layout
            total += p.param_shapes[j].count()
            ck.offsets.append(total)
            ck.names.append(String("p") + String(j))
            ck.buf_initialized.append(self.trainable[j] and self.step > 0)
        ck.param = List[Float32](length=total, fill=Float32(0))
        ck.m_state = List[Float32](length=total, fill=Float32(0))
        ck.v_state = List[Float32](length=total, fill=Float32(0))
        # (lane w1359: queued, one wait a rank: each tensor and state slice had its own. A failure drains the queues
        # before it is raised, so no copy writes `ck` after it is gone)
        try:
            self._queue_reads(ck, p)
        except err:
            self._drain()
            raise err
        self._drain()
        for j in range(len(p.params)):  # driver-loop: canonical tensor layout (the state's host words)
            var scalar_owner = -1
            for rank in range(len(self.workers)):  # driver-loop: each owned slice once
                if self.workers[rank].width[j] > 0 and self.trainable[j]:
                    scalar_owner = rank
            if scalar_owner >= 0:
                ck.ext_floats.append(self.workers[scalar_owner].states[j].pw1)
                ck.ext_floats.append(self.workers[scalar_owner].states[j].pw2)
                ck.ext_floats.append(self.workers[scalar_owner].states[j].mu_prod)
            else:
                ck.ext_floats.append(Float32(1))
                ck.ext_floats.append(Float32(1))
                ck.ext_floats.append(Float32(1))
        return ck^

    def _queue_reads(mut self, mut ck: Checkpoint, p: OpsProgram) raises:
        """`checkpoint`'s copies from the devices, queued into ck's arrays, which stand until `_drain` returns."""
        var slots = optimizer_slots(self.cfg)
        for j in range(len(p.params)):  # driver-loop: physical owners to canonical bytes
            var off = ck.offsets[j]
            self.workers[0].executor.session.ex.download_async(FP(unsafe_from_address=Int(ck.param.unsafe_ptr())).unsafe_offset(off),
                                                               self.workers[0].params[j], p.param_shapes[j].count())
            for rank in range(len(self.workers)):  # driver-loop: each owned slice once
                var n = self.workers[rank].width[j]
                if n == 0 or not self.trainable[j]:
                    continue
                var at = off + self.workers[rank].first[j]
                if slots[0]:
                    self.workers[rank].executor.session.ex.download_async(
                        FP(unsafe_from_address=Int(ck.m_state.unsafe_ptr())).unsafe_offset(at), self.workers[rank].states[j].s1, n)
                if slots[1]:
                    self.workers[rank].executor.session.ex.download_async(
                        FP(unsafe_from_address=Int(ck.v_state.unsafe_ptr())).unsafe_offset(at), self.workers[rank].states[j].s2, n)

    def _drain(mut self) raises:
        for rank in range(len(self.workers)):  # driver-loop: physical owners (one wait each)
            self.workers[rank].executor.session.ex.sync()

    def _send_shard(mut self, rank: Int, slot: Int, shard: Int, weight: Float32) raises:
        """Lane dist-train (joined): logical shard `shard`'s gradient on `rank`, times its fold weight (as `fold`
        scales it), into reply slot `slot` (owned x n float32, parameter order). Logical shard 0 is sent as 0 + w g
        (one accumulate onto the rank's zero buffer), the in-process fold's first word, so the Coordinator's fold
        (first shard as it is) is the in-process one word for word."""
        var wp = rebind[MutPointer[ProgramReplica[Self.E], MutUntrackedOrigin]](self.workers.unsafe_ptr())
        var n = self.cross.n
        var dst = FP(unsafe_from_address=Int(self.cross.send.unsafe_ptr())).unsafe_offset(slot * n)
        var zero = self.cross.zeros[rank]
        for j in range(len(self.program.params)):  # driver-loop: parameters
            if not self.trainable[j]:
                continue
            var count = self.program.param_shapes[j].count()
            var g = wp[unsafe_offset=rank].gradients[j]
            var a = Args()
            a.p0 = g
            a.f0 = weight
            wp[unsafe_offset=rank].executor.session.ex.launch[OP_SCALE](a, count)
            if shard == 0:
                var z = Args()
                z.p0 = zero
                z.p1 = g
                wp[unsafe_offset=rank].executor.session.ex.launch[OP_AG_ACCUMULATE](z, count)
            wp[unsafe_offset=rank].executor.session.ex.download_async(dst.unsafe_offset(self.cross.offsets[j]), g, count)
        wp[unsafe_offset=rank].executor.session.ex.sync()  # (one wait for the shard's tensors)
        _ = len(self.cross.send)

    def _receive_total(mut self) raises:
        """Lane dist-train (joined): the round (this process's shards sent, the Coordinator's ordered total back),
        then every owner's range of the total uploaded into its accumulator, the in-process fold's result."""
        var total = 0
        # lane driver-gaps: the owned shards' loss words and denominators go with the gradients (version 2); the
        # kept lists are lent to the round by a swap (no copy, nothing allocated)
        var losses = List[Float64]()
        var dens = List[Float64]()
        swap(losses, self.cross.losses)
        swap(dens, self.cross.dens)
        try:
            total = optimizer_worker_round(self.cross.worker, Int(self.cross.send.unsafe_ptr()), losses, dens)
        except err:
            swap(losses, self.cross.losses)
            swap(dens, self.cross.dens)
            optimizer_worker_close(self.cross.worker)
            raise err
        swap(losses, self.cross.losses)
        swap(dens, self.cross.dens)
        var tp = FP(unsafe_from_address=total)
        for rank in range(len(self.workers)):  # driver-loop: optimizer slice owners
            for j in range(len(self.program.params)):  # driver-loop: parameters
                var n = self.workers[rank].width[j]
                if not self.trainable[j] or n == 0:
                    continue
                self.workers[rank].executor.session.ex.upload(self.workers[rank].totals[j],
                                                              tp.unsafe_offset(self.cross.offsets[j]).unsafe_offset(self.workers[rank].first[j]), n)
            self.workers[rank].executor.session.ex.sync()

    def join(mut self, host: String, port: Int, shards: List[Int], name: String, vendor: String,
             connect_timeout: Float64, timeout: Float64) raises:
        """Lane dist-train: join a cross-vendor Coordinator's group as a Worker owning the logical shards `shards`
        (autograd/distributed_join.mojo). The hello declares SHA-256 over the trainable parameters (read once from
        rank 0) and the step count; blocks until the Coordinator admits its whole group. Placed once: the send
        buffer and each rank's zero buffer."""
        self.ready()
        if self.cross.joined():
            raise Error("RuntimeError: DistributedProgram: already joined a Coordinator; leave() first")
        var owned = distributed_owned_shards(shards, self.logical_shards)
        var offsets = List[Int]()
        var n = 0
        var largest = 1
        var host_params = List[List[Float32]]()
        var addresses = List[Int]()
        var nbytes = List[Int]()
        for j in range(len(self.program.params)):  # driver-loop: parameters (once a join)
            if not self.trainable[j]:
                offsets.append(-1)
                continue
            var count = self.program.param_shapes[j].count()
            offsets.append(n)
            n += count
            largest = max(largest, count)
            var data = List[Float32](length=count, fill=Float32(0))
            self.workers[0].executor.session.ex.download(FP(unsafe_from_address=Int(data.unsafe_ptr())),
                                                         self.workers[0].params[j], count)
            host_params.append(data^)
        for k in range(len(host_params)):  # driver-loop: the hello digest's tensors (once a join)
            addresses.append(Int(host_params[k].unsafe_ptr()))
            nbytes.append(4 * len(host_params[k]))
        var state = optimizer_state_digest(addresses, nbytes, self.step)
        _ = len(host_params)
        var zeros = List[FP]()
        for rank in range(len(self.workers)):  # driver-loop: optimizer slice owners (once a join)
            zeros.append(self.workers[rank].executor.session.ex.alloc(largest))  # zero filled
            self.workers[rank].executor.session.ex.sync()
        # lane driver-gaps: a DistributedProgram speaks the denominator protocol (THE WHOLE-GROUP FOLD): a group whose
        # Coordinator or peers speak version 1 refuses it at admission, in words
        self.cross.worker.v2 = True
        try:
            optimizer_worker_join(self.cross.worker, host, port, name, owned, self.logical_shards, vendor,
                                  connect_timeout, timeout, n, state)
        except err:
            self.cross.worker.v2 = False
            for rank in range(len(self.workers)):  # driver-loop: optimizer slice owners
                self.workers[rank].executor.session.ex.free(zeros[rank])
            raise err
        self.cross.owned = owned^
        self.cross.offsets = offsets^
        self.cross.n = n
        self.cross.send = List[Float32](length=len(self.cross.owned) * n, fill=Float32(0))
        self.cross.zeros = zeros^
        self.cross.losses = List[Float64](length=len(self.cross.owned), fill=Float64(0))
        self.cross.dens = List[Float64](length=len(self.cross.owned), fill=Float64(0))

    def leave(mut self) raises -> Int:
        """Lane dist-train: end the membership after the Coordinator's last round; the rounds taken."""
        if not self.cross.joined():
            raise Error("RuntimeError: DistributedProgram: leave() without join()")
        var rounds = optimizer_worker_leave(self.cross.worker)
        self._drop_join()
        return rounds

    def _drop_join(mut self) raises:
        for rank in range(len(self.cross.zeros)):  # driver-loop: optimizer slice owners
            self.workers[rank].executor.session.ex.free(self.cross.zeros[rank])
        self.cross = DistributedJoin()

    def close(mut self) raises:
        if self.busy:
            raise Error("distributed program is busy")
        self.usable = False
        if self.cross.joined():
            optimizer_worker_close(self.cross.worker)  # lane dist-train: drop the membership without reading
        for rank in range(len(self.workers)):  # driver-loop: native worker lifetimes
            self.workers[rank].close()
        self.workers.clear()
