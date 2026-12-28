# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BOUND OPTIMIZER'S STEP ON A GPU COLUMN (lane w605, 2026-12-22): MODEL_LIVE_STEP of the device model entry
(sequence/model_device_dispatch.mojo), the one body sequence/model_live_step.mojo over the model's TRAINING SESSION
(sequence/model_train_session_device.mojo) and the optimizer's BLOCK kept here.

WHAT MOVES, PER STEP. The parameters stay in the model's session: a step reads and writes them in place (one model
whose tensors tile its storage) or through the block's packed words (device-to-device copies). The gradient:
  a device array (LIVE_GRAD_DEVICE: a CUDA / ROCm array on this library's device, read in place, or copied device to
    device when packed);
  the kept gradient (LIVE_GRAD_KEPT: what grads_to_device put in the block);
  a host vector (LIVE_GRAD_HOST): copied once into the block's pinned staging words and uploaded ONCE, the step's only
    transfer (the caller's choice of a host gradient); written back only when the request asks (the clip wrote it in
    place, as on the CPU column).
Nothing is allocated per step: the block's buffers and its staging words are made once, at the optimizer's first
STATE_PUT (its first step or its load_state_dict), and freed by RELEASE (the optimizer's free). One wait a step (the
call returns with its launches done: the caller may reuse its device gradient at once). The clip's total norm and
coefficient (max_norm given) are queued into pinned words and read after that wait: no wait of their own (lane w605a).
The one read that waits mid-step is GradScaler.step's flag word after a DEVICE unscale: the step is skipped, and the
optimizer's step count, schedule and bias corrections do not advance, exactly when a gradient word was not finite, and
the host decides that (PyTorch reads it the same way, torch/amp/grad_scaler.py `_maybe_opt_step`:
`if not sum(v.item() for v in found_inf_per_device.values())`). The compiled fit keeps that decision on the device
because its step counter lives in the scaler's cell (autograd/amp_ops.mojo op_amp_prepare / op_amp_step); a standalone
optimizer's counter, schedule and state_dict 'step' are host words, so moving the decision there would make every one
of them a device word read back at the next host use: the one wait is kept, and only GradScaler.step with a device
gradient pays it.

THE BLOCK STORE. One SharedSlot (`_STORE`, named per numeric tier), reached by name from every binary holding the
device model entry, built from this one source; the blocks' buffers are made and read by this library's code only
(AGENTS.md part 6: an address made by another library reads zeros on Metal). Its lock covers the lookup, the make and
the free; the step itself runs under the optimizer's C call, which holds every model's state lock and, inside the
model entry, the device-work lock (the order training/module_live_params.mojo LOCKS states), so one block is never
stepped by two calls at once. SECOND BINARY: the store is by name and never moved (core/shared_slot.mojo THE RULE);
the session store is its module's.
"""
from std.atomic import Atomic, Ordering
from std.memory import bitcast, unsafe_memset_zero
from max.gpu.host import DeviceBuffer, HostBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.shared_slot import SharedSlot
from sequence.ops import FP
from sequence.exec_device import DeviceExec, _pcopy
from sequence.adafactor_update import adafactor_partial_words
from autograd.amp_ops import AMP_CELL_WORDS, AMP_CELL_FOUND
from sequence.model_train_session_device import (
    model_train_session_live_open, model_train_session_live_find, model_train_session_unpin,
)
from sequence.model_live_step import (
    LiveRequest, LiveBufs, live_copy, live_pack, live_clip, live_update, live_adafactor_rows_cols,
    live_clip_table, live_lamb_tables,
)
from sequence.grad_unscale import grad_unscale  # lane w703b: the one unscale launch, the array optimizers' too
from sequence.module_params_words import (
    LIVE_OP_OPEN, LIVE_OP_STEP, LIVE_PHASE_STEP, LIVE_PHASE_GRADS_UP, LIVE_PHASE_GRADS_DOWN,
    LIVE_PHASE_STATE_GET, LIVE_PHASE_STATE_PUT, LIVE_PHASE_RELEASE, LIVE_FORM_LAMB,
    LIVE_FORM_ADAFACTOR, LIVE_FORM_AMSGRAD, LIVE_GRAD_HOST, LIVE_GRAD_DEVICE, LIVE_GRAD_PACKED,
    LIVE_GRAD_PACKED_DEVICE, LS_M_OWNER, LS_M_TOKEN,
    LS_M_N,
    LS_M_PARAMS, LS_M_GRAD, LIVE_A_FOUND, LIVE_A_NORM, LIVE_A_COEF,
)

#: the block's device buffers, in this order
comptime _B_G = 0        # the kept gradient (N)
comptime _B_S1 = 1       # the state slots (N, or Adafactor's rows / columns; 1 when the form keeps none)
comptime _B_S2 = 2
comptime _B_S3 = 3
comptime _B_PF = 4       # the packed parameters (N when packed, else 1)
comptime _B_CLIP_NODES = 5  # the clip's leaves, then its norms (autograd/optim.mojo clip_tensors_norm)
comptime _B_CELL = 6     # the clip's cell [total_norm, coef]
comptime _B_AMP = 7      # the GradScaler's cell (AMP_CELL_WORDS; only the flag word is read)
comptime _B_LAMB_U = 8
comptime _B_LAMB_TAB = 9
comptime _B_LAMB_A = 10
comptime _B_LAMB_B = 11
comptime _B_LAMB_NRM = 12
comptime _B_LAMB_RATIO = 13
comptime _B_LAMB_SCAL = 14
comptime _B_AF_U = 15
comptime _B_AF_SC = 16
comptime _B_AF_PARTS = 17
comptime _B_CLIP_TAB = 18   # the clip's table of every tensor
comptime _BUFFERS = 19

comptime _I64W = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32W = MutPointer[Float32, MutUntrackedOrigin]


struct _LiveBlockStore(Defaultable, Movable):
    var keys: List[Int]
    var ns: List[Int]
    var forms: List[Int]
    var packed: List[Bool]
    var clip_leaves: List[Int]
    var clip_tensors: List[Int]
    var lamb_at: List[List[Int]]  # LAMB: each range's [table offset, block count] (`live_lamb_tables`; else empty)
    var sizes: List[Int]          # each buffer's words, _BUFFERS a block (the state reads check against them)
    var bufs: List[DeviceBuffer[DType.float32]]
    var stage: List[HostBuffer[DType.float32]]  # each block's pinned staging words (max of N and its slots)
    var small: List[HostBuffer[DType.float32]]  # each block's few read-back words (the flag, the clip's cell)
    var lock: List[Int64]

    def __init__(out self):
        self.keys = List[Int]()
        self.ns = List[Int]()
        self.forms = List[Int]()
        self.packed = List[Bool]()
        self.clip_leaves = List[Int]()
        self.clip_tensors = List[Int]()
        self.lamb_at = List[List[Int]]()
        self.sizes = List[Int]()
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.stage = List[HostBuffer[DType.float32]]()
        self.small = List[HostBuffer[DType.float32]]()
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _LIVE_STORE_NAME = (
    "MojolearnSequentialLiveBlocksIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnSequentialLiveBlocksFastV1"
)
comptime _STORE = SharedSlot[_LiveBlockStore, _LIVE_STORE_NAME, 1]
comptime _StoreP = Pointer[_LiveBlockStore, MutAnyOrigin]


def _store() raises -> _StoreP:
    return _STORE.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _lock(store: _StoreP):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    while True:  # driver-loop: spin on the store's lock word (held for one lookup, make or free)
        var expected = Int64(0)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, Int64(1)):
            return


def _unlock(store: _StoreP):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(0))


def _find_locked(store: _StoreP, key: Int) -> Int:
    for i in range(len(store[].keys)):  # driver-loop: over the kept blocks (one an optimizer bound to a model)
        if store[].keys[i] == key:
            return i
    return -1


def _buffer(mut ex: DeviceExec, n: Int) raises -> DeviceBuffer[DType.float32]:
    """A block buffer of max(n, 1) words, zero filled (once, when the block is made)."""
    var buf = ex.ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    ex.ctx.enqueue_memset(buf, Float32(0.0))
    return buf^


def _make_locked(store: _StoreP, mut ex: DeviceExec, req: LiveRequest) raises -> Int:
    """The block of the request's optimizer, made ONCE with every buffer its form reads (module note). The caller
    holds the lock and found none."""
    var n = req.n()
    var form = req.form()
    var slots = req.slots()
    var sizes = List[Int](length=_BUFFERS, fill=1)
    sizes[_B_G] = n
    var stage_words = n
    var lamb_at = List[Int]()
    var tab = List[Float32]()
    if form == LIVE_FORM_ADAFACTOR:
        var rc = live_adafactor_rows_cols(req)
        sizes[_B_S1] = rc[0]
        sizes[_B_S2] = max(rc[1], 1)
        sizes[_B_AF_U] = rc[2]
        sizes[_B_AF_SC] = 4
        sizes[_B_AF_PARTS] = adafactor_partial_words(rc[2])
        stage_words = max(stage_words, max(rc[0], rc[1]))
    else:
        if (slots & 1) != 0:
            sizes[_B_S1] = n
        if (slots & 2) != 0:
            sizes[_B_S2] = n
        if (slots & 4) != 0:
            sizes[_B_S3] = n
    if form == LIVE_FORM_LAMB:
        # one table a parameter group (the request's ranges), the scratch sized for the largest
        var most = live_lamb_tables(req, tab, lamb_at)
        sizes[_B_LAMB_U] = n
        sizes[_B_LAMB_TAB] = len(tab)
        sizes[_B_LAMB_A] = most[0]
        sizes[_B_LAMB_B] = most[0]
        sizes[_B_LAMB_NRM] = most[1]
        sizes[_B_LAMB_RATIO] = most[1]
    if req.packed():
        sizes[_B_PF] = n
    var clip_tab = List[Float32]()
    var clip_leaves = live_clip_table(req, clip_tab)
    sizes[_B_CLIP_TAB] = len(clip_tab)
    sizes[_B_CLIP_NODES] = clip_leaves + req.tensors()
    stage_words = max(stage_words, len(tab) + len(clip_tab))
    sizes[_B_CELL] = 2
    sizes[_B_AMP] = AMP_CELL_WORDS
    var at = len(store[].keys)
    var bufs = Pointer(to=store[].bufs).unsafe_origin_cast[MutUntrackedOrigin]()
    for k in range(_BUFFERS):  # small-loop(the block's nineteen buffers, made once)
        bufs[].append(_buffer(ex, sizes[k]))
        store[].sizes.append(max(sizes[k], 1))
    var stage = ex.ctx.enqueue_create_host_buffer[DType.float32](max(stage_words, 1))
    var small = ex.ctx.enqueue_create_host_buffer[DType.float32](16)
    # the clip's table, LAMB's tables and its clip scale's 1.0 (autograd/nn_optim.mojo NnLamb: uploaded once a fit; here
    # once a block), through the staging words
    # lane w605a: the wait first (the zero fills queued above, and the pinned words created by the queue), then the host
    # writes into the pinned words, then the copies
    ex.ctx.synchronize()
    _pcopy(FP(unsafe_from_address=Int(stage.unsafe_ptr())), FP(unsafe_from_address=Int(clip_tab.unsafe_ptr())),
           len(clip_tab))
    ex.ctx.enqueue_copy(dst_buf=bufs[][at * _BUFFERS + _B_CLIP_TAB], src_ptr=stage.unsafe_ptr())
    if form == LIVE_FORM_LAMB:
        var after = stage.unsafe_ptr().unsafe_offset(len(clip_tab))  # past the clip's words, which are still being copied
        _pcopy(FP(unsafe_from_address=Int(after)), FP(unsafe_from_address=Int(tab.unsafe_ptr())), len(tab))
        ex.ctx.enqueue_copy(dst_buf=bufs[][at * _BUFFERS + _B_LAMB_TAB], src_ptr=after)
        small.unsafe_ptr()[unsafe_offset=0] = Float32(1.0)
        ex.ctx.enqueue_copy(dst_buf=bufs[][at * _BUFFERS + _B_LAMB_SCAL], src_ptr=small.unsafe_ptr())
    ex.ctx.synchronize()
    _ = len(tab)
    _ = len(clip_tab)
    store[].keys.append(req.key())
    store[].ns.append(n)
    store[].forms.append(form)
    store[].packed.append(req.packed())
    store[].clip_leaves.append(clip_leaves)
    store[].clip_tensors.append(req.tensors())
    var ats = Pointer(to=store[].lamb_at).unsafe_origin_cast[MutUntrackedOrigin]()
    ats[].append(lamb_at^)
    var stages = Pointer(to=store[].stage).unsafe_origin_cast[MutUntrackedOrigin]()
    stages[].append(stage^)
    var smalls = Pointer(to=store[].small).unsafe_origin_cast[MutUntrackedOrigin]()
    smalls[].append(small^)
    return at


def _free_locked(store: _StoreP, mut ex: DeviceExec, i: Int) raises:
    """Block i freed after every queued launch that may read it."""
    ex.ctx.synchronize()
    _ = store[].keys.pop(i)
    _ = store[].ns.pop(i)
    _ = store[].forms.pop(i)
    _ = store[].packed.pop(i)
    _ = store[].clip_leaves.pop(i)
    _ = store[].clip_tensors.pop(i)
    _ = store[].lamb_at.pop(i)
    for _ in range(_BUFFERS):  # small-loop(the block's buffers)
        _ = store[].bufs.pop(i * _BUFFERS)
        _ = store[].sizes.pop(i * _BUFFERS)
    _ = store[].stage.pop(i)
    _ = store[].small.pop(i)


@always_inline
def _addr(store: _StoreP, i: Int, k: Int) -> Int:
    return Int(store[].bufs[i * _BUFFERS + k].unsafe_ptr())


def _bufs_of(store: _StoreP, i: Int) -> LiveBufs:
    """Block i's addresses (the stepped parameters are set by the caller)."""
    var b = LiveBufs()
    b.G = _addr(store, i, _B_G)
    # every slot the form's kinds read is sized by the request's LS_SLOTS mask (N words); the others are one-word
    # buffers op_opt never reads for those kinds (a model of one parameter has one-word slots that ARE read)
    b.S1 = _addr(store, i, _B_S1)
    b.S2 = _addr(store, i, _B_S2)
    b.S3 = _addr(store, i, _B_S3)
    b.clip_nodes = _addr(store, i, _B_CLIP_NODES)
    b.clip_tab = _addr(store, i, _B_CLIP_TAB)
    b.clip_leaves = store[].clip_leaves[i]
    b.clip_tensors = store[].clip_tensors[i]
    b.cell = _addr(store, i, _B_CELL)
    b.amp = _addr(store, i, _B_AMP)
    b.lamb_U = _addr(store, i, _B_LAMB_U)
    b.lamb_tab = _addr(store, i, _B_LAMB_TAB)
    b.lamb_a = _addr(store, i, _B_LAMB_A)
    b.lamb_b = _addr(store, i, _B_LAMB_B)
    b.lamb_nrm = _addr(store, i, _B_LAMB_NRM)
    b.lamb_ratio = _addr(store, i, _B_LAMB_RATIO)
    b.lamb_scal = _addr(store, i, _B_LAMB_SCAL)
    b.lamb_at = Int(store[].lamb_at[i].unsafe_ptr())  # host words the store keeps (the lock is held for the step)
    b.af_U = _addr(store, i, _B_AF_U)
    b.af_scales = _addr(store, i, _B_AF_SC)
    b.af_parts = _addr(store, i, _B_AF_PARTS)
    return b


def _host_in(store: _StoreP, mut ex: DeviceExec, i: Int, req: LiveRequest) raises:
    """The models' host gradients into the block's kept gradient: copied into the staging words at their packed
    offsets (or whole, in place order), then ONE upload of the N words (the step's one transfer). grads_to_device given
    device arrays (lane w703c): device copies, no transfer."""
    if req.grad() == LIVE_GRAD_DEVICE:
        _device_in(ex, req, _addr(store, i, _B_G), True)
        return
    var stage = Int(store[].stage[i].unsafe_ptr())
    if req.grad() == LIVE_GRAD_PACKED:
        # one vector already in the block's order (step_all_reduce's reduced gradient)
        _pcopy(FP(unsafe_from_address=stage), FP(unsafe_from_address=req.model(0, LS_M_GRAD)), req.n())
    elif req.packed():
        for q in range(req.runs()):  # driver-loop: over the runs of adjacent tensors (host copies, no launch)
            var m = req.run(q, 0)
            var src = req.model(m, LS_M_GRAD)
            if src == 0:
                raise Error("ValueError: a bound optimizer's step was given no gradient for model " + String(m))
            _pcopy(FP(unsafe_from_address=stage + 4 * req.run(q, 2)),
                   FP(unsafe_from_address=src + 4 * req.run(q, 1)), req.run(q, 3))
    else:
        var src = req.model(0, LS_M_GRAD)
        if src == 0:
            raise Error("ValueError: a bound optimizer's step was given no gradient")
        _pcopy(FP(unsafe_from_address=stage), FP(unsafe_from_address=src), req.n())
    ex.ctx.enqueue_copy(dst_buf=store[].bufs[i * _BUFFERS + _B_G], src_ptr=store[].stage[i].unsafe_ptr())


def _host_out(store: _StoreP, mut ex: DeviceExec, i: Int, req: LiveRequest) raises:
    """The block's kept gradient back into the models' host gradients (grads_to_host): ONE download, a wait, then the
    host copies out. Into device arrays (lane w703c): device copies and the wait."""
    if req.grad() == LIVE_GRAD_DEVICE:
        _device_in(ex, req, _addr(store, i, _B_G), False)
        ex.ctx.synchronize()
        return
    _host_out_queue(store, ex, i)
    ex.ctx.synchronize()
    _host_out_copy(store, i, req)


def _host_out_queue(store: _StoreP, mut ex: DeviceExec, i: Int) raises:
    """The kept gradient's download into the staging words, queued (read after a wait: `_host_out_copy`)."""
    ex.ctx.enqueue_copy(dst_ptr=store[].stage[i].unsafe_ptr(), src_buf=store[].bufs[i * _BUFFERS + _B_G])


def _host_out_copy(store: _StoreP, i: Int, req: LiveRequest):
    """The staging words `_host_out_queue` filled into the models' host gradients, after the wait."""
    var stage = Int(store[].stage[i].unsafe_ptr())
    if req.grad() == LIVE_GRAD_PACKED:
        _pcopy(FP(unsafe_from_address=req.model(0, LS_M_GRAD)), FP(unsafe_from_address=stage), req.n())
    elif req.packed():
        for q in range(req.runs()):  # driver-loop: over the runs of adjacent tensors (host copies)
            var m = req.run(q, 0)
            _pcopy(FP(unsafe_from_address=req.model(m, LS_M_GRAD) + 4 * req.run(q, 1)),
                   FP(unsafe_from_address=stage + 4 * req.run(q, 2)), req.run(q, 3))
    else:
        _pcopy(FP(unsafe_from_address=req.model(0, LS_M_GRAD)), FP(unsafe_from_address=stage), req.n())


def _device_in(mut ex: DeviceExec, req: LiveRequest, G: Int, into_block: Bool) raises:
    """The models' device gradients and the block's kept gradient at G: copied device to device run by run
    (`into_block`: before the update; else back, the clip's in-place write)."""
    for q in range(req.runs()):  # driver-loop: over the runs of adjacent tensors (one OP_COPY each)
        var m = req.run(q, 0)
        var at_model = req.model(m, LS_M_GRAD) + 4 * req.run(q, 1)
        var at_block = G + 4 * req.run(q, 2)
        if into_block:
            live_copy(ex, at_block, at_model, req.run(q, 3))
        else:
            live_copy(ex, at_model, at_block, req.run(q, 3))


def _read_small(store: _StoreP, mut ex: DeviceExec, i: Int, k: Int, words: Int) raises -> Int:
    """`words` words of block buffer k into the block's small host words (one download and a wait); their address."""
    var dst = Int(store[].small[i].unsafe_ptr())
    ex.ctx.enqueue_copy(dst_ptr=store[].small[i].unsafe_ptr(), src_buf=store[].bufs[i * _BUFFERS + k])
    ex.ctx.synchronize()
    _ = words
    return dst


def _state_io(store: _StoreP, mut ex: DeviceExec, i: Int, req: LiveRequest, put: Bool) raises:
    """STATE_PUT / STATE_GET: the request's state entries [slot, block offset, floats, host address] between the
    optimizer's host words and the block's slots, through the staging words: one transfer a slot named."""
    var stage = Int(store[].stage[i].unsafe_ptr())
    for slot in range(3):  # small-loop(the three state slots)
        var named = False
        for e in range(req.states()):  # driver-loop: over the state entries (a group's or a tensor's words)
            if req.state(e, 0) == slot:
                named = True
        if not named:
            continue
        var k = _B_S1 + slot
        var words = store[].sizes[i * _BUFFERS + k]
        if put:
            # the staging words cleared before the entries (one memset; the entries name every word of the state)
            unsafe_memset_zero(_F32W(unsafe_from_address=stage), words)
            for e in range(req.states()):  # driver-loop: over the state entries
                if req.state(e, 0) != slot:
                    continue
                if req.state(e, 1) + req.state(e, 2) > words:
                    raise Error("RuntimeError: mojolearn core: a bound optimizer's state entry passes its slot")
                _pcopy(FP(unsafe_from_address=stage + 4 * req.state(e, 1)), FP(unsafe_from_address=req.state(e, 3)),
                       req.state(e, 2))
            ex.ctx.enqueue_copy(dst_buf=store[].bufs[i * _BUFFERS + k], src_ptr=store[].stage[i].unsafe_ptr())
            ex.ctx.synchronize()
        else:
            ex.ctx.enqueue_copy(dst_ptr=store[].stage[i].unsafe_ptr(), src_buf=store[].bufs[i * _BUFFERS + k])
            ex.ctx.synchronize()
            for e in range(req.states()):  # driver-loop: over the state entries
                if req.state(e, 0) != slot:
                    continue
                if req.state(e, 1) + req.state(e, 2) > words:
                    raise Error("RuntimeError: mojolearn core: a bound optimizer's state entry passes its slot")
                _pcopy(FP(unsafe_from_address=req.state(e, 3)), FP(unsafe_from_address=stage + 4 * req.state(e, 1)),
                       req.state(e, 2))


def _step_locked(store: _StoreP, mut ex: DeviceExec, i: Int, req: LiveRequest, answer: Int) raises:
    """One step (module note): the gradient's intake, the device unscale, the clip, the update, the packed words
    back. The caller holds the block store's lock (a block's index is stable only under it) and pinned
    every model's session (their buffers' addresses in the request's LS_M_PARAMS words)."""
    var b = _bufs_of(store, i)
    var n = req.n()
    var packed = req.packed()
    var grad = req.grad()
    b.P = _addr(store, i, _B_PF) if packed else req.model(0, LS_M_PARAMS)
    var ans = _I64W(unsafe_from_address=answer)
    ans[unsafe_offset=LIVE_A_FOUND] = 0
    # where the update's gradient is: the block's (a host gradient, a packed device one, the kept one) or the
    # caller's device array itself (one model, in place)
    if grad == LIVE_GRAD_DEVICE:
        if req.scaled():
            # GradScaler.step: each model's device gradient unscaled in place (torch's unscale_ writes the grads), the
            # flag the OR over the models
            for m in range(req.models()):  # driver-loop: over the optimizer's models (one or a few)
                grad_unscale(ex, req.model(m, LS_M_GRAD), req.model(m, LS_M_N), b.amp, req.inv_scale(), m == 0)
        if packed:
            _device_in(ex, req, b.G, True)
        else:
            b.G = req.model(0, LS_M_GRAD)
    elif grad == LIVE_GRAD_HOST or grad == LIVE_GRAD_PACKED:
        _host_in(store, ex, i, req)
    elif grad == LIVE_GRAD_PACKED_DEVICE:
        b.G = req.model(0, LS_M_GRAD)  # the optimizer's own mean on this device, already in the block's order
    # (lane w703b: the kept gradient's unscale deleted: training/optim_member.mojo sets LS_SCALED for a caller's device
    # gradient only)
    if req.scaled():
        var w = _read_small(store, ex, i, _B_AMP, AMP_CELL_WORDS)
        if _F32W(unsafe_from_address=w)[unsafe_offset=AMP_CELL_FOUND] != Float32(0.0):
            ans[unsafe_offset=LIVE_A_FOUND] = 1  # (the flag's read waited for everything queued: no second wait)
            return  # torch's `if not found_inf: optimizer.step()`: parameters and state untouched
    if packed:
        live_pack(ex, req, b.P, True)
    var to_host = False  # the clipped gradient's words wait in the staging words for the caller's host gradient
    if req.clip():
        live_clip(ex, b, n, req.max_norm())
        # lane w605a: the clip's scale is applied on the device (OP_NNO_CLIP_APPLY reads the cell), so nothing on the
        # host waits for it: the cell's two words are QUEUED into the small host words here and read after the
        # step's one wait below (total_norm_ for the caller), no wait of their own (w605 waited here every step)
        ex.ctx.enqueue_copy(dst_ptr=store[].small[i].unsafe_ptr(), src_buf=store[].bufs[i * _BUFFERS + _B_CELL])
        if req.write_back():
            # the clip wrote the gradient in place: the caller's own gradient receives it (as on the CPU column). A host
            # gradient's download is queued here and copied out after the step's one wait (lane w703a: it waited here;
            # the update only reads the gradient, so the words are the clipped ones either way)
            if grad == LIVE_GRAD_HOST or grad == LIVE_GRAD_PACKED:
                _host_out_queue(store, ex, i)
                to_host = True
            elif grad == LIVE_GRAD_DEVICE and packed:
                _device_in(ex, req, b.G, False)
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.model_live_amsgrad_fast import live_update_amsgrad
        if req.form() == LIVE_FORM_AMSGRAD:
            live_update_amsgrad(ex.ctx, req, b)
        else:
            live_update(ex, req, b)
    else:
        live_update(ex, req, b)
    if packed:
        live_pack(ex, req, b.P, False)
    ex.ctx.synchronize()  # the step's one wait: the caller may reuse its gradient once this returns
    if req.clip():
        var w = Int(store[].small[i].unsafe_ptr())  # the clip's cell, copied in the queue above
        ans[unsafe_offset=LIVE_A_NORM] = Int64(Int(bitcast[DType.uint32](_F32W(unsafe_from_address=w)[unsafe_offset=0])))
        ans[unsafe_offset=LIVE_A_COEF] = Int64(Int(bitcast[DType.uint32](_F32W(unsafe_from_address=w)[unsafe_offset=1])))
    if to_host:
        _host_out_copy(store, i, req)


def model_live_device(aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises -> Int:
    """MODEL_LIVE_STEP of the device model entry (module note). addresses: [0] the answer words (LIVE_ANSWERS
    Int64), [1] the calling model's params_, [2] optimizer_m_ (0: none of its length), [3] optimizer_v_, [4]
    optimizer_w_ (0: none), [5] the request words, [6] their count, [7] the scalars, [8] their count. ints: [0]
    LIVE_OP_OPEN or LIVE_OP_STEP, [1] the calling model's owner word, [2] its session token, [3] its params_ floats,
    [4] 1 when its slot holds that session. Answers 1 when the session holds the model's parameters after the call
    (OPEN, and a STEP phase that steps), else 0 (the model's session words unchanged). The spans are read in place
    (no word list is built: the call allocates nothing on the host either)."""
    if na < 9 or np < 5 or aa == 0 or pp == 0:
        raise Error("RuntimeError: mojolearn core: a bound optimizer's call to the model entry packed too few words")
    var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var ints = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
    var op = ints[unsafe_offset=0]
    var owner = ints[unsafe_offset=1]
    var ex = DeviceExec()
    if op == LIVE_OP_OPEN:
        _ = model_train_session_live_open(ex, owner, ints[unsafe_offset=2], ints[unsafe_offset=3], ints[unsafe_offset=4] != 0, addresses[unsafe_offset=1], addresses[unsafe_offset=2],
                                          addresses[unsafe_offset=3], addresses[unsafe_offset=4])
        model_train_session_unpin(owner)
        return 1
    if op != LIVE_OP_STEP:
        raise Error("RuntimeError: mojolearn core: unknown bound optimizer call " + String(op))
    var req = LiveRequest(addresses[unsafe_offset=5], addresses[unsafe_offset=6], addresses[unsafe_offset=7], addresses[unsafe_offset=8])
    if req.models() < 1 or req.model(0, LS_M_OWNER) != owner or req.model(0, LS_M_N) != ints[unsafe_offset=3]:
        raise Error("RuntimeError: mojolearn core: a bound optimizer's request names another first model")
    var phase = req.phase()
    var steps = phase == LIVE_PHASE_STEP
    var pinned = 0  # models [0, pinned) hold a pin of this call
    try:
        if steps:
            # the parameters where they live: the calling model's session (opened here when it holds none) and each
            # other model's (opened by LIVE_OP_OPEN in the same optimizer call), their addresses into the request
            req.set_model(0, LS_M_PARAMS, model_train_session_live_open(
                ex, owner, ints[unsafe_offset=2], ints[unsafe_offset=3], ints[unsafe_offset=4] != 0, addresses[unsafe_offset=1], addresses[unsafe_offset=2], addresses[unsafe_offset=3], addresses[unsafe_offset=4]))
            pinned = 1
            for m in range(1, req.models()):  # driver-loop: over the optimizer's other models (one or a few)
                req.set_model(m, LS_M_PARAMS, model_train_session_live_find(
                    req.model(m, LS_M_OWNER), req.model(m, LS_M_TOKEN), req.model(m, LS_M_N)))
                pinned = m + 1
        var store = _store()
        _lock(store)  # held for the whole phase: a block's index is stable only under it (blocks are freed by pop)
        try:
            var i = _find_locked(store, req.key())
            if phase == LIVE_PHASE_RELEASE:
                if i >= 0:
                    _free_locked(store, ex, i)
            elif phase == LIVE_PHASE_STATE_PUT:
                if i < 0:
                    i = _make_locked(store, ex, req)
                _state_io(store, ex, i, req, True)
            else:
                if i < 0:
                    raise Error("RuntimeError: mojolearn core: a bound optimizer stepped before its state was "
                        + "placed (STATE_PUT)")
                if store[].ns[i] != req.n() or store[].forms[i] != req.form() or store[].packed[i] != req.packed():
                    raise Error("RuntimeError: mojolearn core: a bound optimizer's request differs from its block")
                if phase == LIVE_PHASE_STEP:
                    _step_locked(store, ex, i, req, addresses[unsafe_offset=0])
                elif phase == LIVE_PHASE_STATE_GET:
                    _state_io(store, ex, i, req, False)
                elif phase == LIVE_PHASE_GRADS_UP:
                    _host_in(store, ex, i, req)
                    ex.ctx.synchronize()
                elif phase == LIVE_PHASE_GRADS_DOWN:
                    _host_out(store, ex, i, req)
                else:
                    raise Error("RuntimeError: mojolearn core: unknown bound optimizer phase " + String(phase))
        except error:
            _unlock(store)
            raise error^
        _unlock(store)
    except error:
        for m in range(pinned):  # driver-loop: over the pinned sessions (one a model)
            model_train_session_unpin(req.model(m, LS_M_OWNER))
        raise error^
    for m in range(pinned):  # driver-loop: over the pinned sessions (one a model)
        model_train_session_unpin(req.model(m, LS_M_OWNER))
    return 1 if steps else 0
