# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DistributedProgram AND PartitionedProgram AS C STATES (lane P1c2, 2026-12-07; p1c-RESULT.md "the follow-up
design", nn1-RESULT.md "Still not served"): kinds 5 and 6 of the neural session family (62, autograd/
session_member.mojo), made by Program.distribute / Program.partition (state outputs of a Program) and by
Session.load_distributed / Session.load_partitioned (state outputs of a Session).

ONE BODY. The drivers are already core (autograd/distributed_entries.mojo, autograd/partition_entries.mojo: open, load,
fit, run, state, residency, save, events, close); this file replaces only the Python doors' UNPACK / PACK
(bindings/autograd_distributed_pyapi_*.mojo, bindings/autograd_partition_pyapi_*.mojo, the binding entries of
bindings/_mojolearn_x_sequence.mojo and _host.mojo): the arguments are the admit method's finals and array block, the
answers RESULT fields. The executors are the column's: on a GPU library one `DeviceExec` per physical device, each on
its device's process-lifetime context (sequence/x_sequence_impl.mojo `device_executors`: per-device state placed ONCE,
at open or load; the workers run their devices in parallel as the driver schedules them); on the CPU library one
`HostExec` and devices=(0,) only, in the host door's words.

THE STATE WORD. The session member's slot (kind 5 / 6) keeps the driver's registry id in `pid`; FREE closes it quietly
(the door's `close`). This file imports nothing of autograd/session_member.mojo (which imports it): no module cycle.

QUERIES (admit methods, core/schema/nn_session.json): 2200 fit, 2201 run, 2202 state, 2203 residency, 2204 save,
2205 close, 2206 profile (PartitionedProgram); the makes 2015 Program.partition, 2016 Program.distribute, 9
Session.load_partitioned, 10 Session.load_distributed are minted by the session member with the ids returned here.

CARE (p1c2-RESULT.md): a fit is ONE driver call (the door's), its inputs read in place from the caller's words (the
door borrowed them in place through CastIn); per epoch nothing is added. The answers are copied once into RESULT
fields (the door built Python lists and Arrays). Construction admits the devices once and opens the executors once.

SECOND BINARY: compiled into the C library only. The drivers' registries (`MojolearnCapturedDistributed*V1`,
`MojolearnPartitionedGraphs*V1`) are named process slots shared with a Python image of the same column (same source and
layout); a C state's id is used only through this family's slots, so no binary closes another's program.
"""
from std.memory import unsafe_memcpy
from core.member_abi import MEMBER_F32, MEMBER_I64
from core.member_abi import MEMBER_F64, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MemberMatrix  # rt4r2-rest
from autograd.program import OpsProgram  # rt4r2-rest: the graph words a program's exports view in place
from core.result_store import ResultArray
from core.cast_in import CastIn
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from sequence.exec_trait import Exec  # rt4r2-rest: the export helpers' executor parameter
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from sequence.x_sequence_impl import device_executors
from autograd.rankn import ShapeN
from autograd.program_io import HostArray
from autograd.partition_plan import GraphBytes
from autograd.partition_runtime import PartitionEvent
from autograd.ops_api import OPS_HOST, OPS_DEVICE
from autograd.distributed_entries import (
    check_device_ids, distributed, distributed_open_native, distributed_load_native, distributed_run_native,
    distributed_state_native, distributed_residency_native, distributed_save_native, distributed_close_native,
    DistributedResidency, distributed_join_native, distributed_leave_native,
)
from training.cross_vendor_member import cross_vendor_text  # lane dist-train: the hello's vendor word
from core.member_route_rule import MEMBER_ROUTE_VENDOR
from autograd.partition_entries import (
    partition, partition_open_native, partition_load_native, partition_run_native, partition_save_native,
    partition_state_native, partition_residency_native, partition_events, partition_close_native,
    PartitionResidency,
)
from autograd.autograd_distributed_run import distributed_loss_kind
from autograd.autograd_partition_run import partition_loss_kind
from autograd.session_op_admit import SessionArgs, SessionArrays, SessionSink

comptime OWNED_KIND_DISTRIBUTED = 5
comptime OWNED_KIND_PARTITIONED = 6

# the numbers core/schema/nn_session.json gave these methods (the Session's are its door's _SOP codes)
comptime OWNED_Q_PARTITION = 2015
comptime OWNED_Q_DISTRIBUTE = 2016
comptime OWNED_Q_LOAD_PARTITIONED = 9
comptime OWNED_Q_LOAD_DISTRIBUTED = 10
comptime OWNED_Q_FIT = 2200
comptime OWNED_Q_RUN = 2201
comptime OWNED_Q_STATE = 2202
comptime OWNED_Q_RESIDENCY = 2203
comptime OWNED_Q_SAVE = 2204
comptime OWNED_Q_CLOSE = 2205
comptime OWNED_Q_PROFILE = 2206
# lane dist-train (2026-12-07): DistributedProgram across processes (autograd/distributed_join.mojo)
comptime OWNED_Q_JOIN = 2207
comptime OWNED_Q_LEAVE = 2208

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def owned_class_name(kind: Int) -> String:
    return String("DistributedProgram") if kind == OWNED_KIND_DISTRIBUTED else String("PartitionedProgram")


def _devices(a: SessionArgs, k: Int) raises -> List[Int]:
    """The door's `distributed_devices`: each a native integer >= 0, then `check_device_ids`; the CPU library replays
    on devices=(0,) only (the host door's words)."""
    var ids = a.ints(k, "device", 0)
    check_device_ids(ids)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if len(ids) != 1 or ids[0] != 0:
            raise Error("ValueError: CPU replay uses devices=(0,); logical shards retain the distributed reduction order")
    return ids^


def _host_executors() -> List[HostExec]:
    var executors = List[HostExec]()
    executors.append(HostExec())
    return executors^


def owned_open(kind: Int, sid: Int, pid: Int, a: SessionArgs) raises -> Int:
    """Program.distribute(devices, *, logical_shards, optimizer, parameters, seed) (finals 0-4) or
    Program.partition(devices, *, stages, tensor_shards, microbatches, optimizer, parameters, seed) (finals 0-6): the
    driver's open on this library's executors; its registry id."""
    var ids = _devices(a, 0)
    if kind == OWNED_KIND_DISTRIBUTED:
        var shards = a.integer(1, "logical_shards", 1)
        var optimizer = a.integer(2, "optimizer", 1)
        var selected = a.ints(3, "parameter", 1)
        var seed = a.integer(4, "seed", 0)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return distributed_open_native[HostExec, OPS_HOST](sid, pid, ids, shards, optimizer, selected, seed,
                                                               _host_executors())
        else:
            return distributed_open_native[DeviceExec, OPS_DEVICE](sid, pid, ids, shards, optimizer, selected, seed,
                                                                   device_executors(ids))
    var stages = a.integer(1, "stages", 1)
    var tensor_shards = a.integer(2, "tensor_shards", 1)
    var microbatches = a.integer(3, "microbatches", 1)
    var optimizer = a.integer(4, "optimizer", 1)
    var selected = a.ints(5, "parameter", 1)
    var seed = a.integer(6, "seed", 0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return partition_open_native[HostExec, OPS_HOST](sid, pid, ids, stages, tensor_shards, microbatches, optimizer,
                                                         selected, seed, _host_executors())
    else:
        return partition_open_native[DeviceExec, OPS_DEVICE](sid, pid, ids, stages, tensor_shards, microbatches,
                                                             optimizer, selected, seed, device_executors(ids))


def owned_load(kind: Int, a: SessionArgs) raises -> Int:
    """Session.load_distributed(path, devices) / load_partitioned(path, devices) (finals 0-1): the checkpoint read
    and restored onto this library's executors (any physical topology)."""
    var path = a.text(0)
    if path.byte_length() == 0:
        raise Error("ValueError: path must be a non-empty path")
    var ids = _devices(a, 1)
    if kind == OWNED_KIND_DISTRIBUTED:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return distributed_load_native[HostExec, OPS_HOST](path, ids, _host_executors())
        else:
            return distributed_load_native[DeviceExec, OPS_DEVICE](path, ids, device_executors(ids))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return partition_load_native[HostExec, OPS_HOST](path, ids, _host_executors())
    else:
        return partition_load_native[DeviceExec, OPS_DEVICE](path, ids, device_executors(ids))


def owned_close(kind: Int, id: Int) raises:
    if kind == OWNED_KIND_DISTRIBUTED:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            distributed_close_native[HostExec, OPS_HOST](id)
        else:
            distributed_close_native[DeviceExec, OPS_DEVICE](id)
        return
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        partition_close_native[HostExec, OPS_HOST](id)
    else:
        partition_close_native[DeviceExec, OPS_DEVICE](id)


# ---------------------------------------------------------------- rt4r2-rest: the fitted state's export blocks
# rt4r2-rest (2026-12-08; walk table rt4r2-walk/g7-neural-b.md rows 18-24): a Program, ImportedProgram,
# DistributedProgram and PartitionedProgram served no attribute for what their run / step answers from, so the core's
# digest_ (core/member_digest.mojo) of a fitted program hashed only its class name and a verify lane could not fail on
# a change of its graph or its weights. These blocks are read BY NAME only (core/schema/nn_session.json private
# attributes); never in the index / save walk (the session member answers MEMBER_BLOCK_BY_INDEX with none, as before).
#
#   FAMILY+30 .. +38  the graph the run executes (OpsProgram's words, viewed in place on the host): node codes, argument
#                     offsets, argument refs, integer offsets, integer words, float offsets, float words (F32), output
#                     refs, and one signature block (built once per read: inputs [kind, rank, extents], parameters
#                     [kind, rank, extents], outputs [rank, extents], each list led by its count). The session's
#                     parameter HANDLES are not served (handle numbers of one session, not the model).
#   FAMILY+40 / +41   Distributed / Partitioned: the optimizer's integer and float words the next step reads (in place)
#   FAMILY+42         Distributed: [epoch, step, seed, logical_shards, batch]; Partitioned: [epoch, step, seed, stages,
#                     tensor_shards, microbatches] (the `state` call's counters)
#   FAMILY+100 + 3 i  parameter i (F32), + 1 its first moment, + 2 its second moment (the moments: Distributed and
#                     Partitioned only); the count is SCALARS[0] (float64), the "list" attribute's count_at 0
#
# Where the words live: a Program's parameters are session tensors (on the device on a GPU library): each item is
# downloaded by the session's `download`, the call `numpy(h)` makes (autograd/session_member.mojo `_download_into`), into
# this state's own buffer per item, once per item read. A Distributed / Partitioned program's parameters and moments
# are gathered by the drivers' `state` call (distributed_state_native / partition_state_native, OWNED_Q_STATE's body),
# ONCE per state change: the gathered arrays are swapped (no copy) into `ProgramExport` and kept until the next method
# call on the state clears `ready`. Never on run / fit / step. Bits: nothing here runs a kernel.
comptime PROGRAM_BLOCK_GRAPH_FIRST = MEMBER_BLOCK_FAMILY + 30
comptime PROGRAM_BLOCK_GRAPH_SIGNATURE = MEMBER_BLOCK_FAMILY + 38
comptime PROGRAM_BLOCK_OPTIMIZER_INTS = MEMBER_BLOCK_FAMILY + 40
comptime PROGRAM_BLOCK_OPTIMIZER_FLOATS = MEMBER_BLOCK_FAMILY + 41
comptime PROGRAM_BLOCK_COUNTERS = MEMBER_BLOCK_FAMILY + 42
comptime PROGRAM_BLOCK_TENSORS = MEMBER_BLOCK_FAMILY + 100  # + 3 i + (0 parameter, 1 first, 2 second moment)


struct ProgramExport(Copyable, Movable, Defaultable):
    """The words a program state's exports answer views of, kept in its slot so the views outlive the call and the
    views of several exports are valid together (core/member_abi.mojo: until the state's next operation)."""
    var ready: Bool  # Distributed / Partitioned: `tensors` / `counters` hold the state's current gather
    var tensors: List[List[Float32]]  # Program: parameter i at i; owned: 3 i + w (w 0 parameter, 1 / 2 moments)
    var shapes: List[Int]  # rows, cols of each tensor's view
    var scalars: List[Float64]  # SCALARS: [the parameter count]
    var words: List[Int64]  # the graph signature block
    var counters: List[Int64]  # FAMILY+42

    def __init__(out self):
        self.ready = False
        self.tensors = List[List[Float32]]()
        self.shapes = List[Int]()
        self.scalars = List[Float64]()
        self.words = List[Int64]()
        self.counters = List[Int64]()


def program_export_serves(block: Int) -> Bool:
    """Whether `block` (read by name) is one of the program blocks above (SCALARS included: the list's count)."""
    return block == MEMBER_BLOCK_SCALARS or (
        block >= PROGRAM_BLOCK_GRAPH_FIRST and block <= PROGRAM_BLOCK_COUNTERS) or block >= PROGRAM_BLOCK_TENSORS


def program_graph_block(block: Int) -> Bool:
    return block >= PROGRAM_BLOCK_GRAPH_FIRST and block <= PROGRAM_BLOCK_GRAPH_SIGNATURE


def _int_view(values: List[Int]) -> MemberMatrix:
    """A 1 x n int64 view of a host list of Int (64-bit words), in place."""
    return MemberMatrix(Int(values.unsafe_ptr()), 1, len(values), MEMBER_I64)


def _shape_words(sh: ShapeN, mut words: List[Int64]):
    words.append(Int64(sh.ndim))
    for a in range(sh.ndim):  # small-loop(rank: at most eight axes): shape metadata
        words.append(Int64(sh.d[a]))


def program_graph_view(p: OpsProgram, block: Int, mut words: List[Int64]) -> MemberMatrix:
    """Graph block `block` (FAMILY+30 .. +38) of program `p`: a view of its own words, the signature built into
    `words` (metadata, once per read)."""
    var k = block - PROGRAM_BLOCK_GRAPH_FIRST
    if k == 0:
        return _int_view(p.code)
    if k == 1:
        return _int_view(p.a_at)
    if k == 2:
        return _int_view(p.args)
    if k == 3:
        return _int_view(p.i_at)
    if k == 4:
        return _int_view(p.ints)
    if k == 5:
        return _int_view(p.f_at)
    if k == 6:
        return MemberMatrix(Int(p.fs.unsafe_ptr()), 1, len(p.fs), MEMBER_F32)
    if k == 7:
        return _int_view(p.outs)
    words.clear()
    words.append(Int64(len(p.in_shapes)))
    for j in range(len(p.in_shapes)):  # driver-loop: over the program's input descriptors (metadata, once per read)
        words.append(Int64(p.in_kinds[j] if j < len(p.in_kinds) else 0))
        _shape_words(p.in_shapes[j], words)
    words.append(Int64(len(p.param_shapes)))
    for j in range(len(p.param_shapes)):  # driver-loop: over the program's parameter descriptors (metadata)
        words.append(Int64(p.param_kind(j)))
        _shape_words(p.param_shapes[j], words)
    words.append(Int64(len(p.out_shapes)))
    for j in range(len(p.out_shapes)):  # driver-loop: over the program's output descriptors (metadata)
        _shape_words(p.out_shapes[j], words)
    return MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_I64)


def program_tensor_shape(sh: ShapeN, mut x: ProgramExport, t: Int):
    """The rows, cols of tensor `t`'s view (rank 0: 1 x 1, rank 1: 1 x n, else d0 x the rest); its full shape is in
    the signature block."""
    while len(x.shapes) < 2 * (t + 1):  # small-loop(two words per tensor, grown once)
        x.shapes.append(0)
    var count = sh.count()
    var rows = 1
    if sh.ndim >= 2:
        rows = sh.d[0]
    x.shapes[2 * t] = rows if count > 0 else 0
    x.shapes[2 * t + 1] = (count // rows if rows > 0 else 0) if count > 0 else 0


def program_tensor_view(x: ProgramExport, t: Int) -> MemberMatrix:
    return MemberMatrix(Int(x.tensors[t].unsafe_ptr()), x.shapes[2 * t], x.shapes[2 * t + 1], MEMBER_F32)


def _keep(mut h: HostArray, mut x: ProgramExport):
    """One gathered array kept as the next tensor: swapped in (no copy; AGENTS.md part 6), its view shape noted."""
    var t = len(x.tensors)
    x.tensors.append(List[Float32]())
    swap(x.tensors[t], h.data)
    program_tensor_shape(h.shape, x, t)


def _gather_distributed[E: Exec & Movable & Deinitable, KIND: Int](id: Int, mut x: ProgramExport) raises:
    var s = distributed_state_native[E, KIND](id)
    for j in range(len(s.parameters)):  # driver-loop: over the program's parameters (three arrays each)
        _keep(s.parameters[j], x)
        _keep(s.first_moments[j], x)
        _keep(s.second_moments[j], x)
    x.scalars.append(Float64(len(s.parameters)))
    x.counters.append(Int64(s.epoch))
    x.counters.append(Int64(s.step))
    x.counters.append(Int64(Int(s.seed)))  # as OWNED_Q_STATE's `Int(s.seed)`
    x.counters.append(Int64(s.logical_shards))
    x.counters.append(Int64(s.batch))


def _gather_partitioned[E: Exec & Movable & Deinitable, KIND: Int](id: Int, mut x: ProgramExport) raises:
    var s = partition_state_native[E, KIND](id)
    var n = len(s.arrays[0])
    for j in range(n):  # driver-loop: over the program's parameters (three arrays each)
        _keep(s.arrays[0][j], x)
        _keep(s.arrays[1][j], x)
        _keep(s.arrays[2][j], x)
    x.scalars.append(Float64(n))
    x.counters.append(Int64(s.epoch))
    x.counters.append(Int64(s.step))
    x.counters.append(Int64(Int(s.seed)))
    x.counters.append(Int64(s.stages))
    x.counters.append(Int64(s.tensor_shards))
    x.counters.append(Int64(s.microbatches))


def _owned_graph[E: Exec & Movable & Deinitable, KIND: Int](kind: Int, id: Int, block: Int,
                                                             mut x: ProgramExport) raises -> MemberMatrix:
    """The graph and optimizer-word blocks, views of the driver's own host words."""
    if kind == OWNED_KIND_DISTRIBUTED:
        var d = distributed[E, KIND](id)
        if block == PROGRAM_BLOCK_OPTIMIZER_INTS:
            return _int_view(d[].optimizer_ints)
        if block == PROGRAM_BLOCK_OPTIMIZER_FLOATS:
            return MemberMatrix(Int(d[].optimizer_floats.unsafe_ptr()), 1, len(d[].optimizer_floats), MEMBER_F32)
        return program_graph_view(d[].program, block, x.words)
    var g = partition[E, KIND](id)
    if block == PROGRAM_BLOCK_OPTIMIZER_INTS:
        return _int_view(g[].optimizer_ints)
    if block == PROGRAM_BLOCK_OPTIMIZER_FLOATS:
        return MemberMatrix(Int(g[].optimizer_floats.unsafe_ptr()), 1, len(g[].optimizer_floats), MEMBER_F32)
    return program_graph_view(g[].plan.program, block, x.words)


def owned_export(kind: Int, id: Int, block: Int, mut x: ProgramExport) raises -> MemberMatrix:
    """A DistributedProgram / PartitionedProgram export block (the section note): graph and optimizer words in place;
    SCALARS, the counters and the tensors from the state's one gather (the `state` call), made when `ready` is clear."""
    if program_graph_block(block) or block == PROGRAM_BLOCK_OPTIMIZER_INTS or block == PROGRAM_BLOCK_OPTIMIZER_FLOATS:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _owned_graph[HostExec, OPS_HOST](kind, id, block, x)
        else:
            return _owned_graph[DeviceExec, OPS_DEVICE](kind, id, block, x)
    if not x.ready:
        x.tensors.clear()
        x.shapes.clear()
        x.scalars.clear()
        x.counters.clear()
        if kind == OWNED_KIND_DISTRIBUTED:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                _gather_distributed[HostExec, OPS_HOST](id, x)
            else:
                _gather_distributed[DeviceExec, OPS_DEVICE](id, x)
        else:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                _gather_partitioned[HostExec, OPS_HOST](id, x)
            else:
                _gather_partitioned[DeviceExec, OPS_DEVICE](id, x)
        x.ready = True
    if block == PROGRAM_BLOCK_COUNTERS:
        return MemberMatrix(Int(x.counters.unsafe_ptr()), 1, len(x.counters), MEMBER_I64)
    var n = Int(x.scalars[0])
    if n == 0:
        raise Error("AttributeError: '" + owned_class_name(kind) + "' object has no attribute '_parameters' (the "
                    + "program has no parameters)")
    if block == MEMBER_BLOCK_SCALARS:
        return MemberMatrix(Int(x.scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
    var t = block - PROGRAM_BLOCK_TENSORS
    if t < 0 or t >= len(x.tensors):
        raise Error("IndexError: " + owned_class_name(kind) + ": no parameter block " + String(t // 3))
    return program_tensor_view(x, t)


# ---------------------------------------------------------------- PACK helpers


def _f32_field(var name: String, sh: ShapeN, address: Int, count: Int) -> ResultArray:
    """A float32 RESULT field of `sh`'s rank and extents (one copy of host words)."""
    var data = List[UInt8](length=4 * count, fill=0)
    if count > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address),
                      count=4 * count)
    var rank = sh.ndim
    var rows = sh.d[0] if rank > 0 else 1
    var cols = 0
    if rank == 2:
        cols = sh.d[1]
    elif rank > 2:
        cols = count // rows if rows > 0 else 0
    var field = ResultArray(name^, MEMBER_F32, rank, rows, cols, data^)
    if rank > 2:
        for i in range(rank):  # small-loop(rank: at most eight axes): shape metadata
            field.shape.append(sh.d[i])
    return field^


def _host_field(var name: String, h: HostArray) -> ResultArray:
    return _f32_field(name^, h.shape, Int(h.data.unsafe_ptr()), len(h.data))


def _ints(name: String, values: List[Int], sink: SessionSink) raises:
    var words = List[Int64](capacity=len(values))
    for i in range(len(values)):  # small-loop(one word per device, parameter or node): result packing
        words.append(Int64(values[i]))
    sink.put_int64s(name, words, 1)


def _arrays(name: String, values: List[HostArray], sink: SessionSink) raises:
    """Python's list of arrays: one field per array, `<name>_<k>` in order, and `n_<name>` their count."""
    for k in range(len(values)):  # small-loop(one field per program parameter): result packing
        sink.put_field(_host_field(name + "_" + String(k), values[k]))
    sink.put_int(-1, "n_" + name, len(values))


def _inputs(arrays: SessionArrays, first: Int, mut srcs: List[CastIn], mut shapes: List[ShapeN]) raises:
    """The program's input arrays from array `first` of the block (the door's `program_input(arrays[k], False)`),
    read in place."""
    var k = first
    while arrays.given(k):  # small-loop(one descriptor per program input): argument parsing, no data
        var made = arrays.input(k, "numeric program input", False)
        srcs.append(made[0])
        shapes.append(made[1])
        k += 1


# ---------------------------------------------------------------- the methods


def owned_method(kind: Int, id: Int, query: Int, a: SessionArgs, arrays: SessionArrays, mut sink: SessionSink) raises:
    """A DistributedProgram / PartitionedProgram method (module note): the door's operation of the same name."""
    var distributed_kind = kind == OWNED_KIND_DISTRIBUTED
    if query == OWNED_Q_FIT:
        # fit(*arrays, targets=None, loss, epochs, batch_size, shuffle, huber_delta): array 0 the targets (absent:
        # none), the program inputs from array 1; finals loss, epochs, batch_size, shuffle, huber_delta
        var name = a.text(0)
        var loss = distributed_loss_kind(name) if distributed_kind else partition_loss_kind(name)
        var srcs = List[CastIn]()
        var shapes = List[ShapeN]()
        _inputs(arrays, 1, srcs, shapes)
        var target = CastIn.f32_c(0, 1, 1)
        if loss != 0:
            target = arrays.input(0, "targets", False)[0]
        var epochs = a.integer(1, "epochs", 1)
        if epochs < 1:
            raise Error("ValueError: " + ("distributed" if distributed_kind else "partitioned") + " fit: epochs must be positive")
        var batch = a.integer(2, "batch_size", 1)
        var shuffle = a.truthy(3)
        var delta = Float32(a.real(4, "huber_delta"))
        var curve = List[Float32](length=epochs, fill=Float32(0))
        var out = FP(unsafe_from_address=Int(curve.unsafe_ptr()))
        if distributed_kind:
            # lane dist-train: finals 5 checkpoint_every (None: no period), 6 checkpoint_path (THE DATA POSITION)
            var every = 0 if a.nil(5) else a.integer(5, "checkpoint_every", 1)
            var path = a.text(6)
            if every > 0 and path.byte_length() == 0:
                raise Error("ValueError: distributed fit: checkpoint_every needs checkpoint_path, the file each "
                            + "period replaces")
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                distributed[HostExec, OPS_HOST](id)[].fit(srcs, shapes, target, loss, delta, epochs, batch, shuffle, out,
                                                          every, path)
            else:
                distributed[DeviceExec, OPS_DEVICE](id)[].fit(srcs, shapes, target, loss, delta, epochs, batch, shuffle,
                                                              out, every, path)
        else:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                partition[HostExec, OPS_HOST](id)[].fit(srcs, shapes, target, loss, delta, epochs, batch, shuffle, out)
            else:
                partition[DeviceExec, OPS_DEVICE](id)[].fit(srcs, shapes, target, loss, delta, epochs, batch, shuffle, out)
        sink.put_field(_f32_field("loss_curve", ShapeN.of([epochs]), Int(curve.unsafe_ptr()), epochs))
        _ = len(curve)
    elif query == OWNED_Q_RUN:
        var srcs = List[CastIn]()
        var shapes = List[ShapeN]()
        _inputs(arrays, 0, srcs, shapes)
        if distributed_kind:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                sink.put_field(_host_field("output", distributed_run_native[HostExec, OPS_HOST](id, srcs, shapes)))
            else:
                sink.put_field(_host_field("output", distributed_run_native[DeviceExec, OPS_DEVICE](id, srcs, shapes)))
        else:
            var g = GraphBytes()
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                g = partition_run_native[HostExec, OPS_HOST](id, srcs, shapes)
            else:
                g = partition_run_native[DeviceExec, OPS_DEVICE](id, srcs, shapes)
            sink.put_field(_f32_field("output", g.shape, Int(g.words.unsafe_ptr()), len(g.words)))
    elif query == OWNED_Q_STATE:
        if distributed_kind:
            var r: DistributedStateView
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var s = distributed_state_native[HostExec, OPS_HOST](id)
                _arrays("parameters", s.parameters, sink)
                _arrays("first_moments", s.first_moments, sink)
                _arrays("second_moments", s.second_moments, sink)
                r = DistributedStateView(s.epoch, s.step, Int(s.seed), s.logical_shards, s.batch)
            else:
                var s = distributed_state_native[DeviceExec, OPS_DEVICE](id)
                _arrays("parameters", s.parameters, sink)
                _arrays("first_moments", s.first_moments, sink)
                _arrays("second_moments", s.second_moments, sink)
                r = DistributedStateView(s.epoch, s.step, Int(s.seed), s.logical_shards, s.batch)
            sink.put_int(-1, "epoch", r.epoch)
            sink.put_int(-1, "step", r.step)
            sink.put_int(-1, "seed", r.seed)
            sink.put_int(-1, "logical_shards", r.shards)
            sink.put_int(-1, "batch", r.batch)  # lane dist-train: THE DATA POSITION
        else:
            var counters = List[Int]()
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var s = partition_state_native[HostExec, OPS_HOST](id)
                _arrays("parameters", s.arrays[0], sink)
                _arrays("first_moments", s.arrays[1], sink)
                _arrays("second_moments", s.arrays[2], sink)
                counters = [s.epoch, s.step, Int(s.seed), s.stages, s.tensor_shards, s.microbatches]
            else:
                var s = partition_state_native[DeviceExec, OPS_DEVICE](id)
                _arrays("parameters", s.arrays[0], sink)
                _arrays("first_moments", s.arrays[1], sink)
                _arrays("second_moments", s.arrays[2], sink)
                counters = [s.epoch, s.step, Int(s.seed), s.stages, s.tensor_shards, s.microbatches]
            sink.put_int(-1, "epoch", counters[0])
            sink.put_int(-1, "step", counters[1])
            sink.put_int(-1, "seed", counters[2])
            sink.put_int(-1, "logical_stages", counters[3])
            sink.put_int(-1, "tensor_shards", counters[4])
            sink.put_int(-1, "microbatches", counters[5])
    elif query == OWNED_Q_RESIDENCY:
        if distributed_kind:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                _distributed_residency(distributed_residency_native[HostExec, OPS_HOST](id), sink)
            else:
                _distributed_residency(distributed_residency_native[DeviceExec, OPS_DEVICE](id), sink)
        else:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                _partition_residency(partition_residency_native[HostExec, OPS_HOST](id), sink)
            else:
                _partition_residency(partition_residency_native[DeviceExec, OPS_DEVICE](id), sink)
    elif query == OWNED_Q_SAVE:
        var path = a.text(0)
        if path.byte_length() == 0:
            raise Error("ValueError: path must be a non-empty path")
        var written = 0
        if distributed_kind:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                written = distributed_save_native[HostExec, OPS_HOST](id, path)
            else:
                written = distributed_save_native[DeviceExec, OPS_DEVICE](id, path)
        else:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                written = partition_save_native[HostExec, OPS_HOST](id, path)
            else:
                written = partition_save_native[DeviceExec, OPS_DEVICE](id, path)
        sink.put_int(-1, "bytes", written)
    elif query == OWNED_Q_CLOSE:
        owned_close(kind, id)
    elif query == OWNED_Q_PROFILE and not distributed_kind:
        _profile(id, sink)
    elif query == OWNED_Q_JOIN and distributed_kind:
        _join(id, a)
    elif query == OWNED_Q_LEAVE and distributed_kind:
        var rounds = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            rounds = distributed_leave_native[HostExec, OPS_HOST](id)
        else:
            rounds = distributed_leave_native[DeviceExec, OPS_DEVICE](id)
        sink.put_int(-1, "rounds", rounds)
    else:
        raise Error("NotImplementedError: mojolearn core: " + owned_class_name(kind) + " has no method of query "
                    + String(query))


def _join(id: Int, a: SessionArgs) raises:
    """DistributedProgram.join(address, shards, *, name=None, connect_timeout=60.0, timeout=120.0) (finals 0-4): the
    optimizer join's words (training/optim_member.mojo `_join`), the shards being the program's logical shards this
    process owns. Blocks until the Coordinator admits its whole group."""
    var address = a.text(0)
    var colon = address.rfind(":")
    if colon <= 0 or colon == address.byte_length() - 1:
        raise Error("ValueError: DistributedProgram.join: address must be 'host:port', got '" + address + "'")
    var host = String(address[byte=0:colon])
    var port = 0
    try:
        port = Int(String(address[byte=colon + 1:address.byte_length()]))
    except:
        raise Error("ValueError: DistributedProgram.join: address must be 'host:port', got '" + address + "'")
    if port < 1 or port > 65535:
        raise Error("ValueError: DistributedProgram.join: port must be in 1..65535, got " + String(port))
    var shards = a.ints(1, "shard", 0)
    var name = a.text(2)
    var connect_timeout = 60.0 if a.nil(3) else a.real(3, "TypeError: connect_timeout must be a real number")
    var timeout = 120.0 if a.nil(4) else a.real(4, "TypeError: timeout must be a real number")
    var vendor = String("cpu")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        distributed_join_native[HostExec, OPS_HOST](id, host, port, shards, name, vendor, connect_timeout, timeout)
    else:
        vendor = cross_vendor_text(MEMBER_ROUTE_VENDOR)
        distributed_join_native[DeviceExec, OPS_DEVICE](id, host, port, shards, name, vendor, connect_timeout, timeout)


@fieldwise_init
struct DistributedStateView(ImplicitlyCopyable, Movable):
    var epoch: Int
    var step: Int
    var seed: Int
    var shards: Int
    var batch: Int


def _distributed_residency(r: DistributedResidency, sink: SessionSink) raises:
    """The door's `distributed_residency_py` dict as RESULT fields: devices, optimizer_elements_per_rank, the ranges
    (ranks x parameters x [first, width]), the residency words and logical_shards."""
    _ints("devices", r.devices, sink)
    _ints("optimizer_elements_per_rank", r.owned, sink)
    var ranges = List[Int64](capacity=2 * len(r.first))
    for i in range(len(r.first)):  # small-loop(one pair per rank and parameter): result packing
        ranges.append(Int64(r.first[i]))
        ranges.append(Int64(r.width[i]))
    sink.put_int64s("optimizer_ranges", ranges, 1)
    sink.put_int(-1, "n_params", r.n_params)
    sink.put_text("parameter_residency", "replicated")
    sink.put_text("optimizer_residency", "disjoint contiguous ranges")
    sink.put_int(-1, "logical_shards", r.logical_shards)
    sink.put_text("transport", "native host staging")


def _partition_residency(r: PartitionResidency, sink: SessionSink) raises:
    """The door's `partition_residency_py` dict as RESULT fields."""
    _ints("devices", r.devices, sink)
    _ints("parameter_elements_per_rank", r.counts, sink)
    _ints("parameter_owner_devices", r.owners, sink)
    _ints("node_devices", r.placements, sink)
    sink.put_text("parameter_residency", "one authoritative device owner per tensor shard")
    sink.put_text("optimizer_residency", "same unique owner as its parameter shard")
    sink.put_text("activation_residency", "native host-staged bytes with local recomputation")
    sink.put_int(-1, "logical_stages", r.stages)
    sink.put_int(-1, "tensor_shards", r.tensor_shards)
    sink.put_int(-1, "microbatches", r.microbatches)
    sink.put_int(-1, "partitioned_products", r.partitioned_products)


def _profile(id: Int, sink: SessionSink) raises:
    """PartitionedProgram.profile(): the recorded intervals as one int64 table (rows x [node, microbatch, stage,
    device, backward, start_ns, end_ns]; Python's list of dicts with those keys). (audit-par: ONE body for both columns,
    the rows written straight into the field's bytes, each event read in place: was a struct copy per row, an
    unsized word list grown by appends, then a second copy of it into the field)"""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        sink.put_field(_event_table(partition_events[HostExec, OPS_HOST](id)))
    else:
        sink.put_field(_event_table(partition_events[DeviceExec, OPS_DEVICE](id)))


def _event_table(events: List[PartitionEvent]) -> ResultArray:
    """The intervals as the int64 RESULT field `events` (rows x 7), written once."""
    var rows = len(events)
    var data = List[UInt8](length=8 * 7 * rows, fill=0)
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(rows):  # small-loop(one row per recorded operation interval): result packing
        ref e = events[k]
        var at = 7 * k
        w[at] = Int64(e.node)
        w[at + 1] = Int64(e.microbatch)
        w[at + 2] = Int64(e.stage)
        w[at + 3] = Int64(e.device)
        w[at + 4] = Int64(1 if e.backward else 0)
        w[at + 5] = e.start_ns
        w[at + 6] = e.end_ns
    return ResultArray(String("events"), MEMBER_I64, 2, rows, 7, data^)
