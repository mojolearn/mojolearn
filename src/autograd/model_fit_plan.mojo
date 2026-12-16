# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT PLAN of a Sequential array fit (lane dist-train, 2026-12-07): what `Sequential.fit(..., devices=,
logical_shards=, checkpoint_every=, checkpoint_path=)` asks of the fused trainer (autograd/model.mojo
`_model_fit_state`, its PLANNED instance), carried by address so the one-device fit's instances read none of it.

- `logical_shards` L (0: no devices given, each batch is the one-batch body of the one-device fit): every minibatch
  of B rows is split into min(L, B) logical shards, shard s the rows [B s / S, B (s + 1) / S) of the batch; shard s
  runs on rank s mod D (waves of D shards, D the devices), the SAME fused forward and backward (`_fit_batch_backward`)
  on its rows, dropout keyed by `step * L + s`; the shard gradients are folded on rank 0 in ascending shard order
  (DistributedProgram's fold: autograd/distributed_program.mojo `fold`, the weight rows_s / B of autograd/
  loss_fold.mojo for a mean loss, 1 for reduction='sum'), then ONE optimizer step on rank 0 and the parameters copied
  device to device to every other rank (`fit_peer_copy`). Nothing in the fold depends on D: the same L gives the same
  bits on 1 or D devices (THE DEVICE-COUNT RULE, autograd/model.mojo).
- `replicas`: the addresses of ranks 1 .. D-1's executors (the dispatch owns them for the call); rank 0 is the
  call's own executor.
- `every` (0: none) and `hook`: a checkpoint every `every` optimizer batches, at a batch boundary, written by the
  hook (`FitCheckpointHook`, filled by the Sequential member: autograd/fit_checkpoint_write.mojo writes the MLCKPT01
  file through the core's one builder).
- `held` (lane driver-gaps, 2026-12-08): 0, or the address of a `FitReplicaSet` (autograd/model.mojo) that outlives
  the call: Sequential's training session keeps one for `train_step(devices=)` / `train_steps(devices=)`
  (sequence/model_train_session_device.mojo), so the replicas' parameters, shard buffers and tapes are placed ONCE
  for the session and freed with it. 0: the call places its replicas and frees them at its end (a fit).

The plan of a fit from a batch source (`Sequential.fit(source=, devices=)`) and of a training step reads its rows on
rank 0 (the source's batch upload, the step's caller rows); each other rank receives its shard's rows from rank 0
device to device before the wave (`fit_peer_copy`), so the shards, their rows, keys and fold are the array fit's.

This module imports nothing of autograd/model.mojo (which imports it) or of the checkpoint builder (which imports
autograd/model.mojo): the hook is a C function value, so model.mojo calls the writer without an import cycle."""
from max.gpu.host import DeviceBuffer
from sequence.exec_trait import Exec
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from core.multi_gpu import transfer_bytes

#: the writer's C signature: the hook's address in, 0 written / 1 refused (the words in `FitCheckpointHook.error`)
comptime FitCheckpointCall = def(Int) thin abi("C") -> Int


struct FitPlan(Movable):
    """The planned instance's words (module note)."""
    var logical_shards: Int
    var replicas: List[Int]
    var every: Int
    var hook: Int
    var held: Int

    def __init__(out self, logical_shards: Int, every: Int, hook: Int):
        self.logical_shards = logical_shards
        self.replicas = List[Int]()
        self.every = every
        self.hook = hook
        self.held = 0


struct FitCheckpointHook(Movable):
    """A periodic checkpoint's words, made once per fit by the Sequential member (sequence/sequential_member.mojo
    `_fit`): the file path, the builder's description, option and float words and the classes descriptor
    (autograd/model_checkpoint.mojo `model_checkpoint_build`, the words `save_checkpoint` passes), and the host
    addresses the fit's own results go to (params, optimizer m, v, the training state, the loss curve, and the third
    optimizer buffer when kept). The fit writes those arrays at the period, sets `n_run` (epochs completed) and calls
    `call[0]`; a labels fit's dispatch sets `class_count` before the loop."""
    var call: List[FitCheckpointCall]
    var path: String
    var prog: List[Int]
    var ip: List[Int]
    var fp: List[Float64]
    var classes: List[Int]
    var addrs: List[Int]
    var n_run: Int
    var class_count: Int
    var written: Int
    var error: String

    def __init__(out self):
        self.call = List[FitCheckpointCall]()
        self.path = String("")
        self.prog = List[Int]()
        self.ip = List[Int]()
        self.fp = List[Float64]()
        self.classes = List[Int]()
        self.addrs = List[Int]()
        self.n_run = 0
        self.class_count = 0
        self.written = 0
        self.error = String("")


def fit_checkpoint_call(hook: Int) raises:
    """Write the hook's checkpoint now (the arrays it names are current); its refusal raised in its own words."""
    var h = UnsafePointer[FitCheckpointHook, MutUntrackedOrigin](unsafe_from_address=hook)
    if len(h[].call) != 1:
        raise Error("RuntimeError: mojolearn core: the fit's checkpoint hook has no writer")
    var entry = h[].call[0]
    if entry(hook) != 0:
        raise Error(h[].error)


def fit_peer_copy[E: Exec](mut src_ex: E, src: FP, mut dst_ex: E, dst: FP, n: Int) raises:
    """dst[0:n] (dst_ex's device) = src[0:n] (src_ex's device): core/multi_gpu.mojo `transfer_bytes`, the existing
    byte-preserving device-to-device transport (a peer copy; staged through pinned host memory on AMD only, where a
    peer copy was measured to race, as that function records). No arithmetic. The host column has one executor and
    never calls this (its plans name no replica)."""
    comptime if E.IS_DEVICE:
        _peer_copy_device(rebind[DeviceExec](src_ex), src, rebind[DeviceExec](dst_ex), dst, n)
    else:
        raise Error("RuntimeError: mojolearn core: a host fit has one executor; nothing moves between devices")


def _peer_copy_device(mut s: DeviceExec, src: FP, mut d: DeviceExec, dst: FP, n: Int) raises:
    if n <= 0:
        return
    # non-owning views of the executors' own storage (autograd/block_step_ops.mojo `_view`'s form)
    var sb = DeviceBuffer[DType.float32](s.ctx, src.unsafe_origin_cast[MutAnyOrigin](), n, owning=False)
    var db = DeviceBuffer[DType.float32](d.ctx, dst.unsafe_origin_cast[MutAnyOrigin](), n, owning=False)
    transfer_bytes[DType.float32](s.ctx, d.ctx, sb, db, n, True)
    _ = sb^
    _ = db^
