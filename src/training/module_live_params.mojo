# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEQUENTIALS' OWN PARAMETERS, STEPPED IN PLACE BY A STANDALONE OPTIMIZER (lane w600, 2026-12-22; rewritten by its
audit-and-fix lane w600a the same day; task S1 of docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md, defect 1 of its part (b)).

THE DEFECT IT REMOVES. torch's `opt = optim.Adam(model.parameters()); opt.step()` updates the model: a Parameter IS
the model's storage. Ours handed `Sequential.parameters()` out as copies, so an optimizer over them changed nothing in
the model, with no error.

THE FORM, IN EVERY LANGUAGE (the optimizer's construction parameter `module`, one Sequential or several, keyword-only
and last, generated from core/schema/nn_optim.json; Python's `Adam(model.parameters())` sends the same value). The
construction HOLDS each model (its state is not freed while the optimizer lives: the schema's "fitted": "keep") and,
at the optimizer's first call that needs the parameters, each model's LAYOUT once: every tensor's offset, rank and
dims in that model's own storage (params_, the float32 vector the compiled fit, train_step and apply_gradients
update, in their layout and state_dict order: sequence/module_params_words.mojo), model after model in the order
given (torch's optimizer over `list(a.parameters()) + list(b.parameters())`; parameter groups name those tensors by
their counts, as torch's param_groups). Every later call that reads or writes the parameters runs THE OPTIMIZER'S ONE
BODY over VIEWS of that storage put in front of the call's arrays (training/optim_member.mojo `_live_prefix`), exactly
as over a caller's arrays:

  VIEW  before the body: each model's storage address, length and layout key (no data moves);
  DONE  after a body that wrote it: each model's resident weight token renewed, so its next predict reads the step.

NOTHING IS COPIED. The lane's first form exported every weight into a buffer and imported it back each step (two full
transfers and two layout passes per step); that buffer, its export and its import are deleted. The optimizer's own
state (moments, momentum buffers, the step count, per group) is allocated once at the bind and kept across steps.

GRADIENTS in the bound form are given as each model's own gradient: ONE flat vector per model per gradient list, in
the order the models were given, each in params_ order as `Sequential.loss_and_grads` returns it
(`loss, g = model.loss_and_grads(X, y); opt.step(g)`). Each is cut into one view per tensor at the layout's offsets
(no copy). A list of per-tensor arrays is refused in words: a model stores a linear weight (in, out), so a square
(out, in) gradient would be read transposed.

LOCKS. An optimizer kind takes the process lock (no MEMBER_GIL_FREE); a Sequential takes its own state lock. The C root
takes, for every call of an optimizer that holds models, the process lock and then every held model's state lock in
ascending handle order (one order for every caller, so two optimizers over one model, or one over two models, never
deadlock) BEFORE the member call takes the device-work lock (capi/mojolearn_core_capi.mojo `_call_locks`,
core/member_state_table.mojo `member_state_held_into`, `member_state_locks_add`). This module takes no lock itself.

SECOND BINARY: compiled into the C library only (the optimizer's unit); it keeps no state of its own besides the
optimizer slot's `ModuleLive` value.
"""
from core.member_abi import (
    MemberCall, MEMBER_OP_TRANSFORM, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call, member_call_of,
)
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL
from sequence.module_params_words import (
    LIVE_QUERY, LIVE_OP_LAYOUT, LIVE_OP_VIEW, LIVE_OP_DONE, LIVE_W_OP, LIVE_W_ANSWER, LIVE_W_SHAPES, LIVE_W_CAPACITY,
    LIVE_WORDS, LIVE_A_PARAMS, LIVE_A_COUNT, LIVE_A_KEY, LIVE_A_TENSORS, LIVE_ANSWERS, LIVE_SHAPE_HEAD,
)

#: the shape words of the first layout call (two words and a rank-4 shape for 21 tensors); a larger model answers the
#: count it needs and is asked again (once, at bind)
comptime _FIRST_SHAPE_WORDS = 128

#: the dtype word of a parameter view in the array block: MEMBER_F32 (0) with MOJOLEARN_ARRAY_INOUT (512), as a
#: caller's written parameter array
comptime LIVE_F32_INOUT = 512


struct ModuleLive(Movable, Defaultable):
    """An optimizer's binding to models' parameters (module note). `handle` 0: not bound to a model (the first
    model's handle otherwise); `count` 0: the layout not read yet (a model had no parameters at construction)."""
    var handle: Int
    var handles: List[Int]        # the models, in the order given
    var count: Int                # the parameter tensors of every model
    var n_params: List[Int]       # each model's params_ floats
    var keys_at_bind: List[Int64] # each model's layout key the tensors were read under
    var params_at: List[Int]      # each model's params_ address at the current call (VIEW)
    var model_of: List[Int]       # tensor k's model
    var offsets: List[Int]        # tensor k's offset in its model's params_ (floats)
    var first_of: List[Int]       # model m's first tensor; first_of[M] = count
    var t_rank: List[Int64]
    var t_shape: List[Int]        # tensor k's extents' address in `dims`
    var dims: List[Int64]         # every tensor's extents, in order (never resized after the layout)
    var shapes: List[Int]         # the layout call's shape words
    var words: List[Float64]      # the protocol's words (kept)
    var answer: List[Int64]       # the answer words (kept)
    # the array block of one call: the views, then the call's own arrays (refilled in place)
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
        self.handles = List[Int]()
        self.count = 0
        self.n_params = List[Int]()
        self.keys_at_bind = List[Int64]()
        self.params_at = List[Int]()
        self.model_of = List[Int]()
        self.offsets = List[Int]()
        self.first_of = List[Int]()
        self.t_rank = List[Int64]()
        self.t_shape = List[Int]()
        self.dims = List[Int64]()
        self.shapes = List[Int]()
        self.words = List[Float64](length=LIVE_WORDS, fill=0.0)
        self.answer = List[Int64](length=LIVE_ANSWERS, fill=Int64(0))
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

    def models(self) -> Int:
        return len(self.handles)


def _live_model(handle: Int) -> Bool:
    """True when `handle` is still a live state (False: the model was freed by its caller; its free waits for this
    optimizer's release, so nothing of it is read)."""
    try:
        _ = member_state_find(handle)
        return True
    except:
        return False


def _call(mut live: ModuleLive, m: Int, op: Int, owner: String) raises:
    """One protocol call of model `m`'s member (module note), through the model state's own member entry. The caller's
    C entry holds the model's state lock (module note, LOCKS). A freed model is refused in words."""
    if not _live_model(live.handles[m]):
        raise Error("ValueError: mojolearn." + owner + ": a model this optimizer steps has been freed")
    var entry = member_state_find(live.handles[m])
    if entry[].family != MEMBER_FAMILY_NN_SEQUENTIAL:
        raise Error("TypeError: mojolearn." + owner + ": module must be a list of mojolearn Sequentials")
    live.words[LIVE_W_OP] = Float64(op)
    live.words[LIVE_W_ANSWER] = Float64(Int(live.answer.unsafe_ptr()))
    live.words[LIVE_W_SHAPES] = Float64(Int(live.shapes.unsafe_ptr()))
    live.words[LIVE_W_CAPACITY] = Float64(len(live.shapes))
    var call = member_call_of(entry[].plan, entry[].state)
    call.params = Int(live.words.unsafe_ptr())
    call.param_count = LIVE_WORDS
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    call.block = LIVE_QUERY
    _ = member_call(entry[].plan.member, MEMBER_OP_TRANSFORM, call)
    # the words, the answer and the shapes are read and written through addresses by the call above
    _ = len(live.words)
    _ = len(live.answer)
    _ = len(live.shapes)


def module_live_bind(mut live: ModuleLive, handles: List[Int]):
    """Keep the models `handles` (the optimizer's construction `module`), their layouts read later
    (`module_live_ready`). Nothing kept for an empty list."""
    var fresh = ModuleLive()
    if len(handles) > 0:
        fresh.handle = handles[0]
        fresh.handles = handles.copy()
    live = fresh^


def module_live_ready(mut live: ModuleLive, owner: String) raises -> Bool:
    """Read every model's layout ONCE (module note): its tensors' offsets, ranks and dims, and the key they hold under,
    model after model. False, nothing kept, when a model has no parameters yet (asked again at the next call). `owner`
    names the optimizer in a refusal."""
    if live.count > 0:
        return True
    var M = live.models()
    var model_of = List[Int]()
    var offsets = List[Int]()
    var first_of = List[Int](capacity=M + 1)
    var ranks = List[Int64]()
    var dims = List[Int64]()
    var n_params = List[Int](capacity=M)
    var keys = List[Int64](capacity=M)
    for m in range(M):  # driver-loop: over the optimizer's models (bind, once)
        live.shapes = List[Int](length=_FIRST_SHAPE_WORDS, fill=0)
        _call(live, m, LIVE_OP_LAYOUT, owner)
        var count = Int(live.answer[LIVE_A_TENSORS])
        if count < 0:
            live.shapes = List[Int](length=-count, fill=0)
            _call(live, m, LIVE_OP_LAYOUT, owner)
            count = Int(live.answer[LIVE_A_TENSORS])
            if count < 0:
                raise Error("RuntimeError: mojolearn." + owner + ": the model's shape words are still too few")
        if count == 0:
            return False
        first_of.append(len(offsets))
        n_params.append(Int(live.answer[LIVE_A_COUNT]))
        keys.append(live.answer[LIVE_A_KEY])
        var base = 0
        for _ in range(count):  # driver-loop: over one model's parameter tensors (bind, once)
            var rank = live.shapes[base + 1]
            model_of.append(m)
            offsets.append(live.shapes[base])
            ranks.append(Int64(rank))
            for k in range(rank):  # small-loop(a tensor's rank)
                dims.append(Int64(live.shapes[base + LIVE_SHAPE_HEAD + k]))
            base += LIVE_SHAPE_HEAD + rank
    first_of.append(len(offsets))
    var total = len(offsets)
    live.model_of = model_of^
    live.offsets = offsets^
    live.first_of = first_of^
    live.t_rank = ranks^
    live.dims = dims^
    live.n_params = n_params^
    live.keys_at_bind = keys^
    live.params_at = List[Int](length=M, fill=0)
    # the extents' addresses, once the list holds them all (it is never resized after this)
    var dims_at = Int(live.dims.unsafe_ptr())
    live.t_shape = List[Int](capacity=total)
    var at = 0
    for j in range(total):  # driver-loop: over the parameter tensors (bind, once)
        live.t_shape.append(dims_at + 8 * at)
        at += Int(live.t_rank[j])
    var capacity = 2 * total + 8
    live.addr = List[Int](capacity=capacity)
    live.ranks = List[Int64](capacity=capacity)
    live.shape_at = List[Int](capacity=capacity)
    live.dtypes = List[Int64](capacity=capacity)
    live.keys = List[Int](capacity=capacity)
    live.count = total
    return True


def module_live_view(mut live: ModuleLive, owner: String) raises:
    """Every model's storage address for this call (module note, VIEW) into `params_at`, checked against the layout
    read at bind: the same float count and the same layout key, else refused in words (the model's layers or input
    width changed)."""
    for m in range(live.models()):  # driver-loop: over the optimizer's models (one or a few)
        _call(live, m, LIVE_OP_VIEW, owner)
        if Int(live.answer[LIVE_A_COUNT]) != live.n_params[m] or live.answer[LIVE_A_KEY] != live.keys_at_bind[m]:
            raise Error("RuntimeError: mojolearn." + owner + ": the parameters of model " + String(m) + " are no "
                + "longer the tensors this optimizer was given (" + String(Int(live.answer[LIVE_A_COUNT]))
                + " values now, " + String(live.n_params[m]) + " then: its layers or its input width changed); make "
                + "a new optimizer over model.parameters()")
        live.params_at[m] = Int(live.answer[LIVE_A_PARAMS])


def module_live_done(mut live: ModuleLive, owner: String) raises:
    """After a body wrote the storage: every model's resident weights renewed (module note, DONE)."""
    for m in range(live.models()):  # driver-loop: over the optimizer's models (one or a few)
        _call(live, m, LIVE_OP_DONE, owner)
