# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DistributedProgram ACROSS PROCESSES (lane dist-train, 2026-12-07): a DistributedProgram joins the existing
cross-vendor Coordinator as a Worker, the ONE coordination mechanism (core/cross_vendor_native_run.mojo's protocol,
through training/optimizer_cross_worker.mojo, the optimizer's worker: the same hello, rounds and state chain; the
Coordinator is unchanged).

THE SHARDS. The program's logical shards 0 .. L-1 (L = logical_shards) are the Coordinator's shards: each process
owns a subset (`owned`, ascending), the group owns each exactly once. Per minibatch a process runs its owned shards
on its devices (waves, every device at once, as in one process), weights each shard's gradient as the in-process
fold does (autograd/loss_fold.mojo: rows / count), and sends it as that shard's float32[n] (n = every trainable
parameter's elements, in parameter order). The Coordinator folds the shards in logical order with the base entry of
its column (`ordered_fold_step`: the first shard as it is, then ftz(acc + x)); logical shard 0 is sent as 0 + w g
(one accumulate launch onto a zero buffer), so the Coordinator's total is the in-process fold's (0 + q_0) + q_1 + ...
word for word: P processes holding the shards give the bits of one process holding them all (a canonical NaN word
is the only difference: the Coordinator stores NaN canonically). Every process then uploads its devices' owned
ranges of the total and steps them (the in-process update), and declares THE STATE CHAIN.

Serial by nature: one network round per minibatch (the Coordinator's lockstep). The gradient bytes come to the host
because they cross the network; nothing else does.

THE WHOLE-GROUP FOLD (lane driver-gaps, 2026-12-08). A joined process speaks core/cross_vendor_native_run.mojo
CROSS_PROTOCOL_V2: its reply carries each owned shard's loss word and loss denominator, and the apply frame relays
every shard's. So (1) a two-output program (loss sum, denominator; loss="output") trains joined: each shard is sent
with weight 1 (logical shard 0 as 0 + g), the Coordinator folds the numerators' gradients in shard order, and every
process scales the total by 1 / (sum of every shard's denominator, folded in shard order: autograd/loss_fold.mojo
`final_scale`), the in-process fold's words; (2) the loss curve folds every shard of every round in logical order,
so it is the curve of one process holding all shards, on every member of the group."""
from sequence.ops import FP
from training.optimizer_cross_worker import OptimizerWorker

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct DistributedJoin(Movable):
    """A DistributedProgram's membership: the worker (its protocol state allocated once at join), the owned logical
    shards, the flat offsets of the trainable parameters (-1: not trainable), the send buffer (owned x n float32,
    allocated once at join) and, per local rank, a zeroed device buffer of the largest parameter (logical shard 0's
    `0 + w g`), allocated once at join."""
    var worker: OptimizerWorker
    var owned: List[Int]
    var n: Int
    var offsets: List[Int]
    var send: List[Float32]
    var zeros: List[FP]
    # lane driver-gaps (2026-12-08): the round's owned shards' loss words and denominators (one a owned shard, made
    # once at join, refilled in place a round), sent beside the gradients (CROSS_PROTOCOL_V2)
    var losses: List[Float64]
    var dens: List[Float64]

    def __init__(out self):
        self.worker = OptimizerWorker()
        self.owned = List[Int]()
        self.n = 0
        self.offsets = List[Int]()
        self.send = List[Float32]()
        self.zeros = List[FP]()
        self.losses = List[Float64]()
        self.dens = List[Float64]()

    def joined(self) -> Bool:
        return self.worker.joined


def distributed_owned_shards(given: List[Int], logical: Int) raises -> List[Int]:
    """The owned logical shards, admitted once at join: each in 0 .. logical_shards-1, given once; ascending (the
    Coordinator's fold order is the shards' order, the reply names them)."""
    if len(given) < 1:
        raise Error("ValueError: cross_vendor: workers require nonempty shard lists")
    var out = List[Int](capacity=len(given))
    for k in range(len(given)):  # small-loop(the owned shards, at most logical_shards): admission, once
        var s = given[k]
        if s < 0 or s >= logical:
            raise Error("ValueError: DistributedProgram.join: logical shard " + String(s) + " is outside 0.."
                + String(logical - 1) + " (logical_shards " + String(logical) + ")")
        var at = len(out)
        for i in range(len(out)):  # small-loop(the shards admitted so far): sorted insertion, duplicates refused
            if out[i] == s:
                raise Error("ValueError: DistributedProgram.join: logical shard " + String(s) + " is given twice")
            if out[i] > s and at == len(out):
                at = i
        out.insert(at, s)
    return out^
