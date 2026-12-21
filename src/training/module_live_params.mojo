# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SEQUENTIAL'S OWN PARAMETERS, STEPPED IN PLACE BY A STANDALONE OPTIMIZER (lane w600, 2026-12-22; task S1 of
docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md, defect 1 of its part (b), fix F1).

THE DEFECT IT REMOVES. torch's `opt = optim.Adam(model.parameters()); opt.step()` updates the model: a Parameter IS
the model's storage. Ours handed `Sequential.parameters()` out as copies, and an optimizer stepped the arrays it was
given in place, so `Adam(model.parameters())` then `step(grads)` changed the copies and nothing in the model, with no
error: a model trained that way for hours never learned.

THE FORM. An optimizer of the NN_OPTIM family is bound to a model with `bind_params(module=<Sequential>)` (the C form,
every language; the Python adapter's `Adam(model.parameters())` lowers to it: python_capi `_ModuleParameters`) instead
of arrays. The optimizer then keeps ONE float32 buffer of the model's parameter tensors in PyTorch's layouts and
`state_dict` order (the tensors `Sequential.state_dict()` names), and every call that reads or writes its parameters
(step, step_accumulated, params_to_device / params_to_host, step_all_reduce, join, GradScaler.step) runs THE SAME
BODY as for caller arrays, over that buffer (training/optim_member.mojo `_live_prefix`: the buffer's tensors are put
in front of the call's array block, as `_step_reduced` does for the reduced gradient), between two calls of the
model's member:

  EXPORT  before the step: the model's current parameters into the buffer (sequence/sequential_member.mojo
          `_params_live`: the transfer state_dict makes, MODEL_EXPORT_PARAMS);
  IMPORT  after the step: the buffer back into the model's parameters, in place (the transfer load_state_dict makes,
          MODEL_IMPORT_PARAMS), and the model's resident weight token renewed, so its next predict reads the new
          weights. Nothing else of the model changes (its loss curve, its compiled optimizer's state).

So the model is the one owner of its weights: a fit or a train_step between two optimizer steps is seen by the next
step, and the step is seen by the next fit, predict or state_dict. The gradients a step takes are one per tensor in
those layouts and that order (as `state_dict()` returns the tensors).

THE PROTOCOL. One TRANSFORM call of the model's member with query LIVE_QUERY (no schema row: no C function names it;
only this module makes it) and MEMBER_FIT_OPTIONS words (LIVE_W_*). The model's member is reached through its C
state's entry (core/member_state_entry.mojo `member_state_find`: a freed model is refused in words) and its resolved
member ref (the entry's plan), so this module imports no Sequential code (the optimizer's unit stays as it is). The
model is a MEMBER_STATE_LOCKED kind: its own state lock is taken around each call (core/process_lock.mojo, TWO-STATE
CALLS: after the process lock the optimizer's call holds, if any).

CARE. Nothing changes for an optimizer bound to arrays (one Int compare per method call: `live.handle`), for
Sequential.fit, train_step, train_steps or apply_gradients (the compiled path: no word of it is touched) or for any
other model. A bound optimizer pays per step what the form needs: two member calls, one export and one import of the
parameters (one transfer each, as state_dict and load_state_dict), and its kept lists refilled in place (no
allocation after the first step). The buffer, the shapes and the array-block lists are made ONCE at bind.

SECOND BINARY: compiled into the C library only (the optimizer's unit); it keeps no state of its own besides the
optimizer slot's `ModuleLive` value.
"""
from core.member_abi import (
    MemberCall, MEMBER_OP_TRANSFORM, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call, member_call_of,
)
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL
from core.process_lock import ProcessLockHold

#: the model member's query of this protocol (sequence/sequential_member.mojo `_transform`); above every schema query
#: of Sequential (0 .. 127)
comptime LIVE_QUERY = 200
#: the operations (word LIVE_W_OP)
comptime LIVE_OP_SIZE = 0     # answer: the model's parameter count (floats)
comptime LIVE_OP_EXPORT = 1   # the parameters into the buffer; answer: the tensor count, or -(shape words needed)
comptime LIVE_OP_IMPORT = 2   # the buffer into the parameters; answer 0
#: the words (float64; addresses are below 2^53, exact)
comptime LIVE_W_OP = 0
comptime LIVE_W_BUFFER = 1    # the float32 buffer's address
comptime LIVE_W_FLOATS = 2    # its length (must be the model's parameter count)
comptime LIVE_W_SHAPES = 3    # the Int shape words' address: per tensor [layer, slot, offset, rank, dims...]
comptime LIVE_W_CAPACITY = 4  # their capacity (EXPORT) or count (IMPORT)
comptime LIVE_W_COUNT = 5     # IMPORT: the tensor count
comptime LIVE_W_ANSWER = 6    # the address of one Int64 answer word
comptime LIVE_WORDS = 7
#: the shape words of the first export (four words and a rank-4 shape for 16 tensors); a larger model answers the
#: count it needs and is exported again (once, at bind)
comptime _FIRST_SHAPE_WORDS = 128

#: the dtype word of a buffer tensor in the array block: MEMBER_F32 (0) with MOJOLEARN_ARRAY_INOUT (512), as a caller's
#: written parameter array
comptime LIVE_F32_INOUT = 512


struct ModuleLive(Movable, Defaultable):
    """An optimizer's binding to a model's parameters (module note). `handle` 0: not bound to a model."""
    var handle: Int
    var count: Int                # the parameter tensors
    var values: List[Float32]     # the tensors, PyTorch's layouts, state_dict order (never resized after bind)
    var shapes: List[Int]         # the export's shape words
    var dims: List[Int64]         # every tensor's extents, in order (never resized after bind)
    var t_addr: List[Int]         # tensor k's address in `values`
    var t_rank: List[Int64]
    var t_shape: List[Int]        # tensor k's extents' address in `dims`
    var words: List[Float64]      # the protocol's words (kept)
    var answer: List[Int64]       # the answer word (kept)
    # the array block of one call: the tensors, then the call's own arrays (refilled in place)
    var addr: List[Int]
    var ranks: List[Int64]
    var shape_at: List[Int]
    var dtypes: List[Int64]
    var keys: List[Int]
    # the call's own block, restored after the call
    var saved_arrays: Int
    var saved_count: Int
    var saved_ranks: Int
    var saved_shapes: Int
    var saved_dtypes: Int
    var saved_keys: Int

    def __init__(out self):
        self.handle = 0
        self.count = 0
        self.values = List[Float32]()
        self.shapes = List[Int]()
        self.dims = List[Int64]()
        self.t_addr = List[Int]()
        self.t_rank = List[Int64]()
        self.t_shape = List[Int]()
        self.words = List[Float64](length=LIVE_WORDS, fill=0.0)
        self.answer = List[Int64](length=1, fill=Int64(0))
        self.addr = List[Int]()
        self.ranks = List[Int64]()
        self.shape_at = List[Int]()
        self.dtypes = List[Int64]()
        self.keys = List[Int]()
        self.saved_arrays = 0
        self.saved_count = 0
        self.saved_ranks = 0
        self.saved_shapes = 0
        self.saved_dtypes = 0
        self.saved_keys = 0


def _call(mut live: ModuleLive, op: Int, owner: String) raises -> Int:
    """One protocol call of the model's member (module note): the model's entry found again (a freed model refused),
    its state lock held for the call. Answers the answer word."""
    var entry = member_state_find(live.handle)
    if entry[].family != MEMBER_FAMILY_NN_SEQUENTIAL:
        raise Error("TypeError: " + owner + ": module must be a mojolearn Sequential")
    live.words[LIVE_W_OP] = Float64(op)
    live.words[LIVE_W_BUFFER] = Float64(Int(live.values.unsafe_ptr()))
    live.words[LIVE_W_FLOATS] = Float64(len(live.values))
    live.words[LIVE_W_SHAPES] = Float64(Int(live.shapes.unsafe_ptr()))
    live.words[LIVE_W_CAPACITY] = Float64(len(live.shapes))
    live.words[LIVE_W_COUNT] = Float64(live.count)
    live.words[LIVE_W_ANSWER] = Float64(Int(live.answer.unsafe_ptr()))
    live.answer[0] = Int64(0)
    var call = member_call_of(entry[].plan, entry[].state)
    call.params = Int(live.words.unsafe_ptr())
    call.param_count = LIVE_WORDS
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    call.block = LIVE_QUERY
    var hold = ProcessLockHold(0)
    hold.add_state(entry[].state_lock)
    _ = member_call(entry[].plan.member, MEMBER_OP_TRANSFORM, call)
    hold.give()
    # the words, the buffer, the shapes and the answer are read through addresses by the call above
    _ = len(live.words)
    _ = len(live.values)
    _ = len(live.shapes)
    return Int(live.answer[0])


def module_live_open(mut live: ModuleLive, handle: Int, owner: String) raises:
    """Bind to the model `handle` (module note), ONCE: its parameter count, one export into a buffer of that size
    (again with the shape words it asks for when the first are too few), then the tensors' addresses, ranks and extents
    for the array block. `owner` names the optimizer in a refusal."""
    var fresh = ModuleLive()
    fresh.handle = handle
    var n = _call(fresh, LIVE_OP_SIZE, owner)
    if n < 1:
        raise Error("ValueError: " + owner + ": the model has no parameters to optimize")
    fresh.values = List[Float32](length=n, fill=0.0)
    fresh.shapes = List[Int](length=_FIRST_SHAPE_WORDS, fill=0)
    var count = _call(fresh, LIVE_OP_EXPORT, owner)
    if count < 0:
        fresh.shapes = List[Int](length=-count, fill=0)
        count = _call(fresh, LIVE_OP_EXPORT, owner)
        if count < 0:
            raise Error("RuntimeError: " + owner + ": the model's shape words are still too few")
    fresh.count = count
    var base = 0
    var extents = 0
    for _ in range(count):  # driver-loop: over the model's parameter tensors (bind, once)
        var rank = fresh.shapes[base + 3]
        extents += rank
        base += 4 + rank
    fresh.dims = List[Int64](capacity=max(extents, 1))
    base = 0
    for _ in range(count):  # driver-loop: over the model's parameter tensors (bind, once)
        var rank = fresh.shapes[base + 3]
        for k in range(rank):  # small-loop(a tensor's rank)
            fresh.dims.append(Int64(fresh.shapes[base + 4 + k]))
        base += 4 + rank
    var dims_at = Int(fresh.dims.unsafe_ptr())
    var values_at = Int(fresh.values.unsafe_ptr())
    base = 0
    var at = 0
    for _ in range(count):  # driver-loop: over the model's parameter tensors (bind, once)
        var rank = fresh.shapes[base + 3]
        fresh.t_addr.append(values_at + 4 * fresh.shapes[base + 2])
        fresh.t_rank.append(Int64(rank))
        fresh.t_shape.append(dims_at + 8 * at)
        at += rank
        base += 4 + rank
    live = fresh^


def module_live_export(mut live: ModuleLive, owner: String) raises:
    """The model's current parameters into the buffer (before a step reads them)."""
    var count = _call(live, LIVE_OP_EXPORT, owner)
    if count != live.count:
        raise Error("RuntimeError: " + owner + ": the model's parameter tensors changed since this optimizer was "
            + "bound to it (" + String(count) + " tensors now, " + String(live.count) + " then); bind it again")


def module_live_import(mut live: ModuleLive, owner: String) raises:
    """The buffer into the model's parameters, in place (after a step wrote it)."""
    _ = _call(live, LIVE_OP_IMPORT, owner)
