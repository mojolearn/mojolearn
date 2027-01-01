# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native lifetime table and typed entries for distributed captured programs.
# The Python door (distributed_pyapi.mojo) converts arrays and options and
# builds results; topology, ownership, graph walks and checkpoint bytes stay
# here.
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy
from sequence.exec_trait import Exec
from sequence.ops import FP, OPT_SGD, OPT_ADAM, OPT_ADAMW
from autograd.ops_api import ops_session, _OpsStore
from autograd.distributed_program import ProgramReplica, DistributedProgram
from autograd.distributed_checkpoint import (
    distributed_checkpoint, distributed_graph, restore_distributed_state,
    save_distributed, distributed_header_words,
)
from autograd.program import OpsProgram, PROGRAM_IN_IDS
from autograd.program_io import HostArray
from autograd.program_output_copy import program_outputs_copy
from autograd.program_states import program_carried, program_read_checked
from autograd.rankn import ShapeN
from autograd.cast_ops import upload_cast, upload_cast_i32
from autograd.optim import OptimizerConfig, optimizer_slots, optimizer_config_packed
from core.cast_in import CastIn
from training.checkpoint import read_checkpoint_unchecked
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.shared_slot import SharedSlot
from core.device_plan import device_plan_logical

comptime _DISTRIBUTED_NAME = "MojolearnCapturedDistributedIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnCapturedDistributedFastV1"
comptime _DISTRIBUTED = SharedSlot[_OpsStore, _DISTRIBUTED_NAME]


def check_device_ids(ids: List[Int]) raises:
    """Physical device IDs: nonnegative, distinct, at least one (a repeat is admitted on the thread of the verify's
    multi-driver check: core/device_plan.mojo THE MULTI-DRIVER CHECK'S LOGICAL RANKS)."""
    var logical = len(ids) > 1 and device_plan_logical() > 0
    for k in range(len(ids)):  # driver-loop: over physical device IDs
        var i = ids[k]
        if i < 0:
            raise Error("distributed program: negative physical device ID")
        for j in range(0 if logical else k):  # driver-loop: over preceding physical devices, reject aliasing
            if ids[j] == i:
                raise Error("distributed program: duplicate physical device ID")
    if len(ids) < 1:
        raise Error("distributed program: at least one physical device is required")


def register_distributed[E: Exec & Movable & Deinitable, KIND: Int](var d: DistributedProgram[E]) raises -> Int:
    var p = unsafe_alloc[DistributedProgram[E]](1)
    p.unsafe_write(d^)
    var s = _DISTRIBUTED.get_or_create_ptr()
    var id = s[].next_id
    s[].next_id += 1
    s[].ids.append(id)
    s[].addr.append(Int(p))
    s[].kind.append(KIND)
    return id


def distributed_slot(id: Int, kind: Int) raises -> Int:
    var s = _DISTRIBUTED.get_or_create_ptr()
    for k in range(len(s[].ids)):  # driver-loop: live native distributed handles
        if s[].ids[k] == id and s[].kind[k] == kind:
            return k
    raise Error("distributed program handle is closed or belongs to another binding")


def distributed[E: Exec & Movable & Deinitable, KIND: Int](id: Int) raises -> Pointer[DistributedProgram[E], MutUntrackedOrigin]:
    var slot = distributed_slot(id, KIND)
    return Pointer[DistributedProgram[E], MutUntrackedOrigin](unsafe_from_address=_DISTRIBUTED.get_or_create_ptr()[].addr[slot])


def distributed_open_native[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, device_ids: List[Int], logical_shards: Int,
    opt: Int, parameters: List[Int], seed_int: Int, var executors: List[E],
) raises -> Int:
    # fast-refusals2 (2026-12-07): the refusal outside IDENTICAL is gone. The
    # replicas run this library's own executors (`E`) and the fixed shard fold;
    # a `fast` library has both, so it distributes too (its checkpoints carry
    # the fast slot name, `_DISTRIBUTED_NAME`).
    var s = ops_session[E, KIND](sid)
    # lane w1098: every replica runs the program, on a thread of its own, and its checkpoint is written from these words: the
    # states a loaded program names go by value, so each replica makes its own; one compare a node for any other program
    var p = program_carried(s[].program(pid), String("Program.distribute"), True)
    var o = s[].optimizer_settings(opt)
    # Lane fx-ops-session-blocks (2026-11-19): this program's checkpoint
    # carries sgd, adam and adamw (kinds 0-2) and no clip settings, and its
    # workers step tensors on several devices, where the norm over a step's
    # tensors has no single-queue fold. Refused here, never dropped.
    if o.cfg.kind < 0 or o.cfg.kind > 2:
        raise Error("ValueError: distributed programs train with sgd, adam or adamw")
    if o.cfg.clip > Float32(0) or o.cfg.clip_value > Float32(0):
        raise Error("ValueError: distributed programs do not support clip_grad_norm or clip_grad_value")
    var ip: List[Int] = [o.cfg.kind, 1 if o.cfg.nesterov else 0, o.sched, o.sched_step]
    var fp: List[Float32] = [o.cfg.lr, o.cfg.momentum, o.cfg.beta1, o.cfg.beta2, o.cfg.eps, o.cfg.weight_decay, o.gamma]
    var values = List[List[Float32]]()
    var trainable = List[Bool](length=len(p.params), fill=False)
    for k in range(len(parameters)):  # driver-loop: selected trainable handles
        var found = False
        var h = parameters[k]
        for j in range(len(p.params)):  # driver-loop: captured parameter handles
            if p.params[j] == h:
                if trainable[j]:
                    raise Error("distributed program: duplicate trainable parameter")
                trainable[j] = True
                found = True
        if not found:
            raise Error("distributed program: trainable handle is not a captured parameter")
    var into = List[FP](capacity=len(p.params))
    for j in range(len(p.params)):  # driver-loop: copy canonical source parameter bytes
        if len(parameters) == 0:
            trainable[j] = not s[].is_integer(p.params[j])
        if trainable[j] and s[].is_integer(p.params[j]):
            raise Error("distributed program: integer parameters cannot be trainable")
        var data = List[Float32](length=p.param_shapes[j].count(), fill=Float32(0))
        into.append(FP(unsafe_from_address=Int(data.unsafe_ptr())))  # (a moved list keeps its storage)
        values.append(data^)
    s[].download_all(p.params, into)  # one wait
    _ = len(values)
    s[].refuse_sparse_program(p, s[]._opt_index(opt), trainable, "distribute")
    if seed_int < 0:
        raise Error("distributed program: seed must be a nonnegative signed 64-bit integer")
    var d = DistributedProgram[E](p, trainable, device_ids, logical_shards, o.cfg, ip, fp, UInt64(seed_int))
    for rank in range(len(device_ids)):  # driver-loop: native context/replica construction
        var ex = executors.pop(0)
        d.workers.append(ProgramReplica[E](ex^, p, values, trainable, o.cfg, rank, len(device_ids)))
    # Migrate existing moments and powers too. The source remains independent
    # after construction. A global logical step requires equal selected clocks.
    var ck = distributed_checkpoint(d)
    var clock = -1
    var slots = optimizer_slots(o.cfg)
    var scalar_at = 7 + Int(ck.ext_ints[8])
    var dsts = List[FP]()
    var srcs = List[FP]()
    var counts = List[Int]()
    for j in range(len(p.params)):  # driver-loop: source optimizer migration
        if not trainable[j]:
            continue
        var si = s[].optimizer_state_index(opt, p.params[j])
        var t = s[].optimizer_state_record(si).t if si >= 0 else 0
        if clock >= 0 and clock != t:
            raise Error("distributed program: selected parameters have different optimizer step counts")
        clock = t
        if si < 0:
            continue
        var st = s[].optimizer_state_record(si)
        var n = p.param_shapes[j].count()
        var off = ck.offsets[j]
        if slots[0]:
            dsts.append(FP(unsafe_from_address=Int(ck.m_state.unsafe_ptr())).unsafe_offset(off))
            srcs.append(st.s1)
            counts.append(n)
        if slots[1]:
            dsts.append(FP(unsafe_from_address=Int(ck.v_state.unsafe_ptr())).unsafe_offset(off))
            srcs.append(st.s2)
            counts.append(n)
        ck.ext_floats[scalar_at + 3 * j] = st.pw1
        ck.ext_floats[scalar_at + 3 * j + 1] = st.pw2
        ck.ext_floats[scalar_at + 3 * j + 2] = st.mu_prod
    program_outputs_copy[E, E.IS_DEVICE](s[].ex, dsts, srcs, counts)  # every moment, one wait
    ck.t = max(0, clock)
    ck.ext_ints[2] = Int64(o.epoch)
    ck.ext_ints[3] = Int64(ck.t)
    restore_distributed_state(d, ck)
    return register_distributed[E, KIND](d^)


def distributed_load_native[E: Exec & Movable & Deinitable, KIND: Int](
    file: String, device_ids: List[Int], var executors: List[E],
) raises -> Int:
    var ck = read_checkpoint_unchecked(file)
    var p = program_read_checked(distributed_graph(ck), String("Session.load_distributed"))
    var H = distributed_header_words(ck)  # lane dist-train: 13 (version 1) or 16 (version 2, THE DATA POSITION)
    var ip = List[Int]()
    var fp = List[Float32]()
    var trainable = List[Bool]()
    var values = List[List[Float32]]()
    for k in range(4):  # small-loop(4: optimizer integer options): metadata
        ip.append(Int(ck.ext_ints[9 + k]))
    for k in range(7):  # small-loop(7: optimizer float options): metadata
        fp.append(ck.ext_floats[k])
    for j in range(len(p.params)):  # driver-loop: checkpoint parameter bytes
        trainable.append(ck.ext_ints[H + j] != 0)
        var data = List[Float32](unsafe_uninit_length=p.param_shapes[j].count())
        unsafe_memcpy(dest=data.unsafe_ptr(), src=ck.param.unsafe_ptr().unsafe_offset(ck.offsets[j]), count=len(data))
        values.append(data^)
    var cfg = distributed_optimizer_config(ip, fp)
    var d = DistributedProgram[E](p, trainable, device_ids, Int(ck.ext_ints[1]), cfg, ip, fp, ck.seed)
    var ex0 = executors.pop(0)
    d.workers.append(ProgramReplica[E](ex0^, p, values, trainable, cfg, 0, len(device_ids)))
    for rank in range(1, len(device_ids)):  # driver-loop: changed physical topology
        var ex = executors.pop(0)
        d.workers.append(ProgramReplica[E](ex^, p, values, trainable, cfg, rank, len(device_ids)))
    restore_distributed_state(d, ck)
    return register_distributed[E, KIND](d^)


def distributed_run_native[E: Exec & Movable & Deinitable, KIND: Int](
    id: Int, srcs: List[CastIn], in_shapes: List[ShapeN],
) raises -> HostArray:
    """Inference on rank 0's replica; the first output, on the host."""
    var d = distributed[E, KIND](id)
    d[].ready()
    var p = d[].workers[0].program.copy()
    if len(srcs) != p.n_in:
        raise Error("distributed run: input count differs from captured program")
    ref w = d[].workers[0]
    w.executor.clear()
    w.executor.no_grad()
    var buffers = List[FP]()
    var shapes = List[ShapeN]()
    try:
        for k in range(len(srcs)):  # driver-loop: inference input buffers
            if in_shapes[k].ndim != p.in_shapes[k].ndim:
                raise Error("distributed inference input rank differs from capture")
            var buf = w.executor.session.ex.alloc(in_shapes[k].count())
            buffers.append(buf)
            shapes.append(in_shapes[k])
            if p.in_kinds[k] == PROGRAM_IN_IDS:
                upload_cast_i32(w.executor.session.ex, buf, srcs[k], "distributed ids")
            else:
                upload_cast(w.executor.session.ex, buf, srcs[k])
        var phs = List[Int]()
        var trainable = List[Bool](length=len(w.params), fill=False)
        var outs = w.executor.evaluate(p, buffers, shapes, w.params, trainable, phs)
        var sh = w.executor.shape(outs[0])
        var result = HostArray(sh)
        w.executor.read(outs[0], FP(unsafe_from_address=Int(result.data.unsafe_ptr())))
        w.executor.clear_temps()
        for k in range(len(buffers)):  # driver-loop: temporary inputs
            w.executor.session.ex.free(buffers[k])
        return result^
    except err:
        w.executor.clear_temps()
        for k in range(len(buffers)):  # driver-loop: failed inference cleanup
            w.executor.session.ex.free(buffers[k])
        raise err


struct DistributedState(Movable):
    var parameters: List[HostArray]
    var first_moments: List[HostArray]
    var second_moments: List[HostArray]
    var epoch: Int
    var step: Int
    var seed: UInt64
    var logical_shards: Int
    var batch: Int  # lane dist-train: THE DATA POSITION, the next minibatch's first row (0: an epoch boundary)

    def __init__(out self):
        self.parameters = List[HostArray]()
        self.first_moments = List[HostArray]()
        self.second_moments = List[HostArray]()
        self.epoch = 0
        self.step = 0
        self.seed = 0
        self.logical_shards = 0
        self.batch = 0


def distributed_state_native[E: Exec & Movable & Deinitable, KIND: Int](id: Int) raises -> DistributedState:
    var d = distributed[E, KIND](id)
    var ck = distributed_checkpoint(d[])
    var out = DistributedState()
    for j in range(len(d[].program.params)):  # driver-loop: returned canonical state tensors
        var sh = d[].program.param_shapes[j]
        var p = HostArray(sh)
        var m = HostArray(sh)
        var v = HostArray(sh)
        unsafe_memcpy(dest=p.data.unsafe_ptr(), src=ck.param.unsafe_ptr().unsafe_offset(ck.offsets[j]), count=sh.count())
        unsafe_memcpy(dest=m.data.unsafe_ptr(), src=ck.m_state.unsafe_ptr().unsafe_offset(ck.offsets[j]), count=sh.count())
        unsafe_memcpy(dest=v.data.unsafe_ptr(), src=ck.v_state.unsafe_ptr().unsafe_offset(ck.offsets[j]), count=sh.count())
        out.parameters.append(p^)
        out.first_moments.append(m^)
        out.second_moments.append(v^)
    out.epoch = d[].epoch
    out.step = d[].step
    out.seed = d[].seed
    out.logical_shards = d[].logical_shards
    out.batch = d[].batch
    return out^


def distributed_join_native[E: Exec & Movable & Deinitable, KIND: Int](
    id: Int, host: String, port: Int, shards: List[Int], name: String, vendor: String, connect_timeout: Float64,
    timeout: Float64,
) raises:
    """Lane dist-train: DistributedProgram.join (autograd/distributed_join.mojo)."""
    var d = distributed[E, KIND](id)
    d[].join(host, port, shards, name, vendor, connect_timeout, timeout)


def distributed_leave_native[E: Exec & Movable & Deinitable, KIND: Int](id: Int) raises -> Int:
    """Lane dist-train: DistributedProgram.leave; the Coordinator rounds taken."""
    var d = distributed[E, KIND](id)
    return d[].leave()


struct DistributedResidency(Movable):
    """Per rank: its device, its optimizer elements, and per parameter the
    (first, width) of its owned optimizer range (n_params pairs per rank in
    `first` and `width`)."""
    var devices: List[Int]
    var owned: List[Int]
    var first: List[Int]
    var width: List[Int]
    var n_params: Int
    var logical_shards: Int

    def __init__(out self):
        self.devices = List[Int]()
        self.owned = List[Int]()
        self.first = List[Int]()
        self.width = List[Int]()
        self.n_params = 0
        self.logical_shards = 0


def distributed_residency_native[E: Exec & Movable & Deinitable, KIND: Int](id: Int) raises -> DistributedResidency:
    var d = distributed[E, KIND](id)
    d[].ready()
    var out = DistributedResidency()
    out.n_params = len(d[].program.params)
    for rank in range(len(d[].workers)):  # driver-loop: physical allocation witness
        out.devices.append(d[].devices[rank])
        var count = 0
        for j in range(len(d[].program.params)):  # driver-loop: owned optimizer intervals
            out.first.append(d[].workers[rank].first[j])
            out.width.append(d[].workers[rank].width[j])
            if d[].trainable[j]:
                count += d[].workers[rank].width[j]
        out.owned.append(count)
    out.logical_shards = d[].logical_shards
    return out^


def distributed_save_native[E: Exec & Movable & Deinitable, KIND: Int](id: Int, file: String) raises -> Int:
    var d = distributed[E, KIND](id)
    return save_distributed(d[], file)


def distributed_ready[E: Exec & Movable & Deinitable, KIND: Int](id: Int) raises:
    var d = distributed[E, KIND](id)
    d[].ready()


def distributed_close_native[E: Exec & Movable & Deinitable, KIND: Int](id: Int) raises:
    var table = _DISTRIBUTED.get_or_create_ptr()
    var slot = distributed_slot(id, KIND)
    var p = distributed[E, KIND](id)
    _ = table[].ids.pop(slot)
    _ = table[].addr.pop(slot)
    _ = table[].kind.pop(slot)
    try:
        p[].close()
    except err:
        p.unsafe_deinit_pointee()
        p.unsafe_free()
        raise err
    p.unsafe_deinit_pointee()
    p.unsafe_free()


def distributed_optimizer_config(ip: List[Int], fp: List[Float32]) raises -> OptimizerConfig:
    # The file carries the same three optimizer kinds as OpsSession.
    # Validate before allocating state or accepting corrupted configuration.
    if ip[0] != OPT_SGD and ip[0] != OPT_ADAM and ip[0] != OPT_ADAMW:
        raise Error("distributed checkpoint: unknown optimizer")
    if ip[1] < 0 or ip[1] > 1 or ip[2] < 0 or ip[2] > 2 or ip[3] < 1:
        raise Error("distributed checkpoint: invalid optimizer or schedule flags")
    if not (fp[0] > 0 and fp[1] >= 0 and fp[1] < 1 and fp[2] >= 0 and fp[2] < 1
            and fp[3] >= 0 and fp[3] < 1 and fp[4] > 0 and fp[5] >= 0):
        raise Error("distributed checkpoint: invalid optimizer hyperparameters")
    if ip[2] != 0 and not fp[6] > 0:
        raise Error("distributed checkpoint: invalid schedule gamma")
    if ip[1] != 0 and (ip[0] != OPT_SGD or not fp[1] > 0):
        raise Error("distributed checkpoint: invalid Nesterov configuration")
    return optimizer_config_packed(ip[0], ip[1], fp[1] if ip[0] == OPT_SGD else fp[2],
                                     Float32(0) if ip[0] == OPT_SGD else fp[3], fp[4], fp[5], Float32(0), fp[0])
