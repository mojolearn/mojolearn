# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The owned programs' words and the program states' export views (audit w981a, 2026-12-28: moved unchanged out of
autograd/owned_program_member.mojo, which imports them back): the kind and method numbers of DistributedProgram and
PartitionedProgram, and the by-name export blocks' numbers, tests and views that a Program's state answers too. So the
session member (autograd/session_member.mojo) names them without reading the distributed and partitioned drivers. A
LEAF of words and views: no driver, no executor, no state."""
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.abi.abi_core import MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MemberMatrix
from autograd.program import OpsProgram  # rt4r2-rest: the graph words a program's exports view in place
from autograd.program_export_words import ProgramExport
from autograd.rankn import ShapeN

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


def owned_class_name(kind: Int) -> String:
    return String("DistributedProgram") if kind == OWNED_KIND_DISTRIBUTED else String("PartitionedProgram")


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


def program_export_serves(block: Int) -> Bool:
    """Whether `block` (read by name) is one of the program blocks above (SCALARS included: the list's count)."""
    return block == MEMBER_BLOCK_SCALARS or (
        block >= PROGRAM_BLOCK_GRAPH_FIRST and block <= PROGRAM_BLOCK_COUNTERS) or block >= PROGRAM_BLOCK_TENSORS


def program_graph_block(block: Int) -> Bool:
    return block >= PROGRAM_BLOCK_GRAPH_FIRST and block <= PROGRAM_BLOCK_GRAPH_SIGNATURE


def program_int_view(values: List[Int]) -> MemberMatrix:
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
        return program_int_view(p.code)
    if k == 1:
        return program_int_view(p.a_at)
    if k == 2:
        return program_int_view(p.args)
    if k == 3:
        return program_int_view(p.i_at)
    if k == 4:
        return program_int_view(p.ints)
    if k == 5:
        return program_int_view(p.f_at)
    if k == 6:
        return MemberMatrix(Int(p.fs.unsafe_ptr()), 1, len(p.fs), MEMBER_F32)
    if k == 7:
        return program_int_view(p.outs)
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
