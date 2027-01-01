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
their counts, as torch's param_groups). The bind, join and step_all_reduce run THE OPTIMIZER'S ONE
BODY over VIEWS of that storage put in front of the call's arrays (training/optim_member.mojo `_live_prefix`), exactly
as over a caller's arrays; every step itself runs where the parameters live (below):

  VIEW  before a body that reads the values (the bind, join): each model's storage address, length and layout key;
  DONE  after the CPU column's step of several models: the other models' resident weight tokens renewed, so their next
        predict reads the step (`module_live_done_others`).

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

THE STEP WHERE THE PARAMETERS LIVE (lane w605, 2026-12-22; sequence/module_params_words.mojo THE STEP IN THE MODEL'S
OWN LIBRARY). Every call that reads or writes the parameters (the steps, the gradients' upload and download, the
state's read and write, params_to_device / params_to_host) is a request to the MODEL'S library: the optimizer builds
it here (`module_live_request` and the `module_live_add_*` sections, into the kept `req` / `fl` lists: no allocation
after the first call) and the first model's member forwards it (LIVE_OP_STEP), after LIVE_OP_OPEN of each other
model (one optimizer over several models). The models' tensors are PACKED in registry order (the runs of adjacent
tensors, `runs`, computed once at the layout read); one model whose tensors tile its storage is stepped in place
(`packed` False). The optimizer's state lives in the model library's block from the optimizer's first step (a
STATE_PUT of its host words, once) until its free (`module_live_release`); its host words (TorchGroup.m / v, the
sequence optimizers' slots) are a mirror read by a state_dict (STATE_GET) and written by a load_state_dict
(STATE_PUT): `host_fresh` / `block_fresh` say which side is newest.

SECOND BINARY: compiled into the C library only (the optimizer's unit); it keeps no state of its own besides the
optimizer slot's `ModuleLive` value.
"""
from core.abi.abi_core import (
    MemberCall, MEMBER_OP_TRANSFORM, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call, member_call_of,
)
from core.member_state_entry import member_state_find
from core.member_state_entry import member_state_find_held  # lane w605a: a held model's block released at the end
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL
from sequence.module_params_words import (
    LIVE_QUERY, LIVE_OP_LAYOUT, LIVE_OP_VIEW, LIVE_OP_DONE, LIVE_W_OP, LIVE_W_ANSWER, LIVE_W_SHAPES, LIVE_W_CAPACITY,
    LIVE_WORDS, LIVE_A_PARAMS, LIVE_A_COUNT, LIVE_A_KEY, LIVE_A_TENSORS, LIVE_ANSWERS, LIVE_SHAPE_HEAD,
)
from sequence.module_params_words import LIVE_BLOCK_WORDS  # lane w703a: each tensor's PyTorch layout
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from training.optimizer_native_api import OptimizerAccumulateCall  # lane w703a: kept across accumulated steps
from sequence.module_params_words import (  # lane w605: the step in the model's own library
    LIVE_OP_OPEN, LIVE_OP_STEP, LIVE_OP_SETTLE, LIVE_W_REQUEST, LIVE_W_REQUEST_COUNT, LIVE_W_FLOATS,
    LIVE_W_FLOATS_COUNT, LIVE_A_OWNER, LIVE_A_TOKEN, LS_PHASE, LS_KEY, LS_FORM, LS_MODELS, LS_N, LS_PACKED, LS_GRAD,
    LS_CLIP, LS_SCALED, LS_WRITE_BACK, LS_RANGES, LS_RUNS, LS_TENSORS, LS_SLOTS, LS_STATES, LS_HEAD, LS_MODEL_WORDS,
    LS_M_GRAD, LF_RANGE, LIVE_PHASE_RELEASE,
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
    # lane w703a: tensor k's layout blocks are `blocks` words [block_at[k], block_at[k + 1]), LIVE_BLOCK_WORDS a block (none:
    # PyTorch lays it out as stored); read by a state_dict and a load, never by a step
    var block_at: List[Int]
    var blocks: List[Int]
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
    # ---- lane w605: the step in the model's library (module note THE STEP WHERE THE PARAMETERS LIVE)
    var sizes: List[Int]          # tensor k's floats
    var packed_at: List[Int]      # tensor k's offset in the packed words (registry order)
    var runs: List[Int]           # the packing runs: [model, offset in its params_, packed offset, floats] each
    var packed: Bool              # False: one model whose tensors tile its params_ (stepped in place)
    var n_total: Int              # the packed words (every tensor of every model)
    var owners: List[Int]         # each model's session owner word (its OPEN answer; model 0's its own STEP)
    var tokens: List[Int]         # each model's session token (OPEN)
    var params_at_open: List[Int] # each model's params_ address (OPEN; the CPU column steps it in place)
    var req: List[Int64]          # the request words (kept, refilled in place)
    var fl: List[Float64]         # its scalars (kept)
    var block_made: Bool          # the model library holds this optimizer's block
    var block_fresh: Bool         # the block's state is the newest (a step ran since the host words were read)
    var host_newer: Bool          # the host words are the newest (a load_state_dict wrote them): put before a step
    # a sequence optimizer's carried host scalars of the step being sent (beta1^t, beta2^t, NAdam's mu product;
    # sequence/recurrent.mojo OptState), one word each a parameter group (lane w703), written into the group's words at
    # the commit (lane w605a: the torch trio carries none, its bias corrections are the contract's, from t)
    var g_pw1: List[Float32]
    var g_pw2: List[Float32]
    var g_mu: List[Float32]
    var acc: List[List[Float32]]  # step_accumulated's accumulated gradient, one vector a model (kept)
    var acc_call: List[OptimizerAccumulateCall]  # its table request (one, made at the first, refilled in place)
    var n_ranges: Int             # sections appended to `req` so far (module_live_add_*)
    var n_tensors: Int
    var n_states: Int
    var own_device: Bool          # lane w703c: the call's gradient vectors, cut into views, are on the device
    var library: Int              # lane w605a: the first model's making library (MEMBER_STATE_LIBRARY; -1 not read)

    def __init__(out self):
        self.handle = 0
        self.own_device = False
        self.library = -1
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
        self.block_at = List[Int]()
        self.blocks = List[Int]()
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
        self.sizes = List[Int]()
        self.packed_at = List[Int]()
        self.runs = List[Int]()
        self.packed = False
        self.n_total = 0
        self.owners = List[Int]()
        self.tokens = List[Int]()
        self.params_at_open = List[Int]()
        self.req = List[Int64]()
        self.fl = List[Float64]()
        self.block_made = False
        self.block_fresh = False
        self.host_newer = False
        self.g_pw1 = List[Float32]()
        self.g_pw2 = List[Float32]()
        self.g_mu = List[Float32]()
        self.acc = List[List[Float32]]()
        self.acc_call = List[OptimizerAccumulateCall]()
        self.n_ranges = 0
        self.n_tensors = 0
        self.n_states = 0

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
    # lane w605a: the block's RELEASE (the optimizer's own free or rebind) also reaches a model its caller freed while
    # this optimizer held it (its free deferred until this optimizer goes: core/member_state_table.mojo
    # `member_state_find_held`), so the block in that model's library is freed with it and never left behind
    var release = (op == LIVE_OP_STEP and len(live.req) > LS_PHASE
                   and Int(live.req[LS_PHASE]) == LIVE_PHASE_RELEASE)
    if not release and not _live_model(live.handles[m]):
        raise Error("ValueError: mojolearn." + owner + ": a model this optimizer steps has been freed")
    var entry = member_state_find_held(live.handles[m]) if release else member_state_find(live.handles[m])
    if entry[].family != MEMBER_FAMILY_NN_SEQUENTIAL:
        raise Error("TypeError: mojolearn." + owner + ": module must be a mojolearn Sequential, a list of them, or None")
    # lane w605a: the step runs in the FIRST model's library, on every model's storage there, and the block lives
    # there: every model must be made by that library, and stay there (one compare a call)
    if live.library < 0:
        live.library = entry[].library
    elif entry[].library != live.library and not release:
        raise Error("ValueError: mojolearn." + owner + ": model " + String(m) + " of this optimizer lives on another "
            + "device or numeric mode than " + (String("the optimizer's first model") if m > 0 else String(
            "it did at this optimizer's first call (set_params(device=...) or numeric_mode= moved it)"))
            + "; one optimizer steps models of one "
            + "device and mode: make a new optimizer over model.parameters() after the move")
    live.words[LIVE_W_OP] = Float64(op)
    live.words[LIVE_W_ANSWER] = Float64(Int(live.answer.unsafe_ptr()))
    live.words[LIVE_W_SHAPES] = Float64(Int(live.shapes.unsafe_ptr()))
    live.words[LIVE_W_CAPACITY] = Float64(len(live.shapes))
    # lane w605: a STEP's request and scalars (the kept lists; their addresses read by the model's library)
    var step = op == LIVE_OP_STEP
    live.words[LIVE_W_REQUEST] = Float64(Int(live.req.unsafe_ptr())) if step else 0.0
    live.words[LIVE_W_REQUEST_COUNT] = Float64(len(live.req)) if step else 0.0
    live.words[LIVE_W_FLOATS] = Float64(Int(live.fl.unsafe_ptr())) if step else 0.0
    live.words[LIVE_W_FLOATS_COUNT] = Float64(len(live.fl)) if step else 0.0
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
    _ = len(live.req)
    _ = len(live.fl)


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
    var block_at = List[Int]()
    var blocks = List[Int]()
    block_at.append(0)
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
            var words = LIVE_BLOCK_WORDS * live.shapes[base + 2]
            base += LIVE_SHAPE_HEAD + rank
            for k in range(words):  # small-loop(a tensor's layout blocks: at most two)
                blocks.append(live.shapes[base + k])
            block_at.append(len(blocks))
            base += words
    first_of.append(len(offsets))
    var total = len(offsets)
    live.model_of = model_of^
    live.offsets = offsets^
    live.first_of = first_of^
    live.t_rank = ranks^
    live.dims = dims^
    live.block_at = block_at^
    live.blocks = blocks^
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
    _live_packing(live)
    return True


# ---- lane w703a: a tensor's state buffer in PyTorch's layout (state_dict, load_state_dict), by the layer's kind


def module_live_relaid(live: ModuleLive, j: Int) -> Bool:
    """Whether PyTorch lays tensor j out otherwise than the model stores it (its layout blocks)."""
    return live.block_at[j + 1] > live.block_at[j]


def module_live_torch_dims(live: ModuleLive, j: Int) -> List[Int]:
    """Tensor j's extents as PyTorch has them: a relaid tensor's (the blocks' rows, the columns), else the stored ones.
    Once per tensor per state_dict or load."""
    var out = List[Int]()
    if not module_live_relaid(live, j):
        var at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=live.t_shape[j])
        for k in range(Int(live.t_rank[j])):  # small-loop(a tensor's rank)
            out.append(Int(at[unsafe_offset=k]))
        return out^
    var rows = 0
    for b in range(live.block_at[j], live.block_at[j + 1], LIVE_BLOCK_WORDS):  # small-loop(at most two blocks)
        rows += live.blocks[b + 1]
    out.append(rows)
    out.append(live.sizes[j] // max(rows, 1))
    return out^


def module_live_relay(live: ModuleLive, j: Int, stored: Int, torch: Int, to_torch: Bool):
    """Relaid tensor j's float32 words between the model's layout at `stored` and PyTorch's at `torch` (`to_torch`: read
    from `stored`; else from `torch`): row o of a block of R rows holds words o, o + R, o + 2 R, ... of its stored
    (in, R) matrix. Words moved, never rounded. Once per buffer per state_dict or load; the rows on every core."""
    var cols = 0
    var rows = 0
    for b in range(live.block_at[j], live.block_at[j + 1], LIVE_BLOCK_WORDS):  # small-loop(at most two blocks)
        rows += live.blocks[b + 1]
    if rows > 0:
        cols = live.sizes[j] // rows
    for b in range(live.block_at[j], live.block_at[j + 1], LIVE_BLOCK_WORDS):  # small-loop(at most two blocks)
        var count = live.blocks[b + 1]
        var s = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=stored + 4 * live.blocks[b + 2])
        var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=torch + 4 * live.blocks[b] * cols)
        var tasks = host_predict_task_count_work(count, count * cols)
        var chunk = host_predict_chunk(count, tasks)

        def rows_of(c: Int) {imm s, imm t, imm chunk, imm count, imm cols, imm to_torch}:
            for o in range(c * chunk, min((c + 1) * chunk, count)):  # PACK: a block's rows (this task's)
                if to_torch:
                    for i in range(cols):  # PACK: one row
                        t[unsafe_offset=o * cols + i] = s[unsafe_offset=i * count + o]
                else:
                    for i in range(cols):  # PACK: one row
                        s[unsafe_offset=i * count + o] = t[unsafe_offset=o * cols + i]

        host_parallelize(rows_of, tasks)


def _live_packing(mut live: ModuleLive):
    """lane w605 (module note): each tensor's floats and packed offset (registry order: model after model, each
    model's tensors in state_dict order), the runs of tensors adjacent in their model's params_, and whether one
    model's tensors tile its params_ exactly (stepped in place, no packing). Once, at the layout read."""
    var total = live.count
    live.sizes = List[Int](capacity=total)
    live.packed_at = List[Int](capacity=total)
    live.runs = List[Int]()
    var at_dims = 0
    var packed = 0
    for j in range(total):  # driver-loop: over the parameter tensors (bind, once)
        var size = 1
        for k in range(Int(live.t_rank[j])):  # small-loop(a tensor's rank)
            size *= Int(live.dims[at_dims + k])
        at_dims += Int(live.t_rank[j])
        live.sizes.append(size)
        live.packed_at.append(packed)
        var m = live.model_of[j]
        var r = len(live.runs) - 4
        if (r >= 0 and live.runs[r] == m and live.runs[r + 1] + live.runs[r + 3] == live.offsets[j]):
            live.runs[r + 3] += size  # adjacent in its model's params_: the same run
        else:
            live.runs.append(m)
            live.runs.append(live.offsets[j])
            live.runs.append(packed)
            live.runs.append(size)
        packed += size
    live.n_total = packed
    live.packed = not (live.models() == 1 and len(live.runs) == 4 and live.runs[1] == 0
                       and live.runs[3] == live.n_params[0])
    var M = live.models()
    live.owners = List[Int](length=M, fill=0)
    live.tokens = List[Int](length=M, fill=0)
    live.params_at_open = List[Int](length=M, fill=0)
    live.block_made = False
    live.block_fresh = False
    live.host_newer = False


def module_live_open(mut live: ModuleLive, owner: String) raises:
    """lane w605: LIVE_OP_OPEN of every model after the first (one optimizer over several models; the first opens
    itself inside its STEP): each one's storage made ready where it lives (a GPU column: its training session, its
    parameters uploaded once when it holds none), its owner word, session token and params_ address kept for the
    request, its float count and layout key checked against the layout read at bind (the words of a changed
    model). Per step: M - 1 member calls of a few words; nothing for one model."""
    for m in range(1, live.models()):  # driver-loop: over the optimizer's other models (one or a few)
        _call(live, m, LIVE_OP_OPEN, owner)
        _check_view(live, m, owner)
        live.owners[m] = Int(live.answer[LIVE_A_OWNER])
        live.tokens[m] = Int(live.answer[LIVE_A_TOKEN])
        live.params_at_open[m] = Int(live.answer[LIVE_A_PARAMS])


def module_live_open_first(mut live: ModuleLive, owner: String) raises:
    """lane w605: params_to_device(): the first model's LIVE_OP_OPEN (the others by `module_live_open`)."""
    _call(live, 0, LIVE_OP_OPEN, owner)
    _check_view(live, 0, owner)
    live.owners[0] = Int(live.answer[LIVE_A_OWNER])
    live.tokens[0] = Int(live.answer[LIVE_A_TOKEN])
    live.params_at_open[0] = Int(live.answer[LIVE_A_PARAMS])


def _check_view(live: ModuleLive, m: Int, owner: String) raises:
    if Int(live.answer[LIVE_A_COUNT]) != live.n_params[m] or live.answer[LIVE_A_KEY] != live.keys_at_bind[m]:
        raise Error("RuntimeError: mojolearn." + owner + ": the parameters of model " + String(m) + " are no "
            + "longer the tensors this optimizer was given (" + String(Int(live.answer[LIVE_A_COUNT]))
            + " values now, " + String(live.n_params[m]) + " then: its layers or its input width changed); make "
            + "a new optimizer over model.parameters()")


def module_live_request(mut live: ModuleLive, phase: Int, key: Int, form: Int, grad: Int, slots: Int):
    """lane w605: the request's head and model words into the kept `req` (and the scalars' header into `fl`), for
    one call of `phase` (sequence/module_params_words.mojo LS_*); the flags (clip, scaled, write-back)
    are set after by `module_live_flag`, the sections appended by `module_live_add_*` in their order
    (runs first: `module_live_add_runs`). Refilled in place: no allocation after the first call."""
    live.req.clear()
    for _ in range(LS_HEAD):  # small-loop(the head's words)
        live.req.append(Int64(0))
    live.req[LS_PHASE] = Int64(phase)
    live.req[LS_KEY] = Int64(key)
    live.req[LS_FORM] = Int64(form)
    live.req[LS_MODELS] = Int64(live.models())
    live.req[LS_N] = Int64(live.n_total)
    live.req[LS_PACKED] = Int64(1 if live.packed else 0)
    live.req[LS_GRAD] = Int64(grad)
    live.req[LS_SLOTS] = Int64(slots)
    for m in range(live.models()):  # driver-loop: over the optimizer's models (one or a few)
        live.req.append(Int64(live.owners[m]))
        live.req.append(Int64(live.tokens[m]))
        live.req.append(Int64(live.n_params[m]))
        live.req.append(Int64(live.params_at_open[m]))
        live.req.append(Int64(0))  # LS_M_GRAD: set by module_live_grad
        live.req.append(live.keys_at_bind[m])
    live.fl.clear()
    for _ in range(LF_RANGE):  # small-loop(the scalars' header)
        live.fl.append(0.0)
    live.n_ranges = 0
    live.n_tensors = 0
    live.n_states = 0


def module_live_flag(mut live: ModuleLive, word: Int, value: Int):
    """One head word of the request (LS_GRAD, LS_CLIP, LS_SCALED, LS_WRITE_BACK)."""
    live.req[word] = Int64(value)


def module_live_grad(mut live: ModuleLive, m: Int, address: Int):
    """Model m's gradient address (a host vector or a device array's device address) into its LS_M_GRAD word."""
    live.req[LS_HEAD + m * LS_MODEL_WORDS + LS_M_GRAD] = Int64(address)


def module_live_add_runs(mut live: ModuleLive):
    """The packing runs (always sent: the device column packs the gradient with them too)."""
    var q = len(live.runs) // 4
    for k in range(len(live.runs)):  # driver-loop: over the runs' words (one run a model when its tensors tile it)
        live.req.append(Int64(live.runs[k]))
    live.req[LS_RUNS] = Int64(q)


def module_live_add_range(mut live: ModuleLive, first: Int, count: Int, kind: Int, flags: Int, step_word: Int,
                          negate: Bool, s0: Float64, s1: Float64, s2: Float64, s3: Float64, s4: Float64, s5: Float64,
                          s6: Float64, s7: Float64):
    """One update range: the packed words of tensors [first, first + count) (a parameter group, or a run of its
    tensors; count >= 1), its kind, flags, step word, maximize and its eight scalars (sequence/module_params_words.mojo
    LS_R_*, LF_RANGE: a float32 scalar is exact in its Float64 word)."""
    var last = first + count - 1
    live.req.append(Int64(live.packed_at[first]))
    live.req.append(Int64(live.packed_at[last] + live.sizes[last]))
    live.req.append(Int64(kind))
    live.req.append(Int64(flags))
    live.req.append(Int64(step_word))
    live.req.append(Int64(1 if negate else 0))
    live.req.append(Int64(first))
    live.req.append(Int64(count))
    live.fl.append(s0)
    live.fl.append(s1)
    live.fl.append(s2)
    live.fl.append(s3)
    live.fl.append(s4)
    live.fl.append(s5)
    live.fl.append(s6)
    live.fl.append(s7)
    live.n_ranges += 1
    live.req[LS_RANGES] = Int64(live.n_ranges)


def module_live_add_tensors(mut live: ModuleLive, rows: List[Int], cols: List[Int]):
    """Every tensor's packed offset, rows and columns (LAMB's table, Adafactor's factors)."""
    for j in range(live.count):  # driver-loop: over the parameter tensors (their shape words)
        live.req.append(Int64(live.packed_at[j]))
        live.req.append(Int64(rows[j]))
        live.req.append(Int64(cols[j]))
    live.n_tensors = live.count
    live.req[LS_TENSORS] = Int64(live.count)


def module_live_add_state(mut live: ModuleLive, slot: Int, at: Int, count: Int, address: Int):
    """One state entry: `count` words of state slot `slot` at block offset `at`, between the host words at
    `address` and the block (STATE_GET / STATE_PUT)."""
    live.req.append(Int64(slot))
    live.req.append(Int64(at))
    live.req.append(Int64(count))
    live.req.append(Int64(address))
    live.n_states += 1
    live.req[LS_STATES] = Int64(live.n_states)


def module_live_scalar(mut live: ModuleLive, k: Int, value: Float64):
    """Header scalar k of the request (LF_MAX_NORM, LF_INV_SCALE)."""
    live.fl[k] = value


def module_live_send(mut live: ModuleLive, owner: String) raises:
    """The request to the first model (LIVE_OP_STEP), which forwards it to its library; its answers in `answer`.
    Its float count and layout key are checked there (the request's model words), the other models' by their OPEN."""
    _call(live, 0, LIVE_OP_STEP, owner)
    live.owners[0] = Int(live.answer[LIVE_A_OWNER])
    live.tokens[0] = Int(live.answer[LIVE_A_TOKEN])


def module_live_settle(mut live: ModuleLive, owner: String) raises:
    """params_to_host(): every model's training session settled (its parameters into params_)."""
    for m in range(live.models()):  # driver-loop: over the optimizer's models (one or a few)
        _call(live, m, LIVE_OP_SETTLE, owner)


def module_live_done_others(mut live: ModuleLive, owner: String) raises:
    """The CPU column after a step of several models: each model after the first renews its resident weight token
    (the first renewed its own in its STEP); a GPU column's sessions hold the truth and renew it when they settle."""
    for m in range(1, live.models()):  # driver-loop: over the optimizer's other models (one or a few)
        _call(live, m, LIVE_OP_DONE, owner)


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


# (`module_live_done`, every model's DONE after a body wrote the storage through views, deleted by lane w703c: no body does:
# every step runs in the model's library, which renews its own token, `module_live_done_others` the other models')
