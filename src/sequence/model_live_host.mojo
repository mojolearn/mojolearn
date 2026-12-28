# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BOUND OPTIMIZER'S STEP ON THE CPU COLUMN (lane w605, 2026-12-22): MODEL_LIVE_STEP of the host model entry
(sequence/model_host_dispatch.mojo), the one body sequence/model_live_step.mojo on the host executor over each
model's params_ IN PLACE (the host column's session is the model's own arrays: sequence/model_host_dispatch.mojo)
and the optimizer's block kept here: the same launches on the same words as the GPU column
(sequence/model_live_device.mojo), so the two columns give the same bits.

The gradient: a host vector (LIVE_GRAD_HOST) is read in place when one model's tensors tile its storage (the clip
writes it in place, as before w605); copied into the block when packed; maximize negates it in the kernel, never in
memory; the kept gradient (grads_to_device) is the block's. A device array is refused in words (this
library reads host arrays). Nothing is transferred; nothing is allocated per step (the block is made at the
optimizer's first STATE_PUT and freed by RELEASE).

THE BLOCK STORE: one SharedSlot (`_STORE`, named per numeric tier), its lock held for the whole phase (a block's index
is stable only under it). SECOND BINARY: by name, never moved (core/shared_slot.mojo THE RULE).
"""
from std.atomic import Atomic, Ordering
from std.memory import bitcast, unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.shared_slot import SharedSlot
from sequence.ops import FP, OPT_ADAMW
from training.host.amsgrad_host import amsgrad_host_rows
from sequence.exec import HostExec
from sequence.adafactor_update import adafactor_partial_words
from autograd.amp_ops import AMP_CELL_WORDS
from autograd.optim import CLIP_CELL_WORDS, ClipPlan
from sequence.model_live_step import (
    LiveRequest, LiveBufs, live_pack, live_clip, live_update, live_adafactor_rows_cols, live_clip_table,
    live_lamb_tables,
)
from sequence.module_params_words import (
    LIVE_OP_OPEN, LIVE_OP_STEP, LIVE_PHASE_STEP, LIVE_PHASE_GRADS_UP, LIVE_PHASE_GRADS_DOWN,
    LIVE_PHASE_STATE_GET, LIVE_PHASE_STATE_PUT, LIVE_PHASE_RELEASE, LIVE_FORM_LAMB,
    LIVE_FORM_ADAFACTOR, LIVE_FORM_AMSGRAD, LS_R_HI, LS_R_KIND, LS_R_LO, LS_R_NEGATE, LIVE_GRAD_HOST, LIVE_GRAD_DEVICE, LIVE_GRAD_KEPT, LIVE_GRAD_PACKED, LS_M_OWNER, LS_M_N,
    LS_M_PARAMS,
    LS_M_GRAD, LIVE_A_FOUND, LIVE_A_NORM, LIVE_A_COEF,
)

# the block's buffers (sequence/model_live_device.mojo's order)
comptime _B_G = 0
comptime _B_S1 = 1
comptime _B_S2 = 2
comptime _B_S3 = 3
comptime _B_PF = 4
comptime _B_CLIP_NODES = 5
comptime _B_CELL = 6
comptime _B_AMP = 7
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
comptime _B_CLIP_TAB = 18
comptime _BUFFERS = 19

comptime _I64W = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32W = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def _pcopy(dst: FP, src: FP, n: Int):
    """n float32 words from src to dst (a host copy, bit for bit; this module imports no device code)."""
    if n > 0:
        unsafe_memcpy(dest=dst, src=src, count=n)


struct _LiveHostStore(Defaultable, Movable):
    var keys: List[Int]
    var ns: List[Int]
    var forms: List[Int]
    var packed: List[Bool]
    var clips: List[ClipPlan]
    var lamb_at: List[List[Int]]  # LAMB: each range's [table offset, block count] (`live_lamb_tables`; else empty)
    var bufs: List[List[Float32]]
    var lock: List[Int64]

    def __init__(out self):
        self.keys = List[Int]()
        self.ns = List[Int]()
        self.forms = List[Int]()
        self.packed = List[Bool]()
        self.clips = List[ClipPlan]()
        self.lamb_at = List[List[Int]]()
        self.bufs = List[List[Float32]]()
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _LIVE_HOST_STORE_NAME = (
    "MojolearnSequentialLiveHostBlocksIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnSequentialLiveHostBlocksFastV2"
)  # V2 (lane w995): the clip's plan for its two counts
comptime _STORE = SharedSlot[_LiveHostStore, _LIVE_HOST_STORE_NAME, 2]
comptime _StoreP = Pointer[_LiveHostStore, MutAnyOrigin]


def _store() raises -> _StoreP:
    return _STORE.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _lock(store: _StoreP):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    while True:  # driver-loop: spin on the store's lock word (held for one phase)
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


@always_inline
def _addr(store: _StoreP, i: Int, k: Int) -> Int:
    return Int(store[].bufs[i * _BUFFERS + k].unsafe_ptr())


@always_inline
def _words(store: _StoreP, i: Int, k: Int) -> Int:
    return len(store[].bufs[i * _BUFFERS + k])


def _make_locked(store: _StoreP, req: LiveRequest) raises -> Int:
    """The block of the request's optimizer, made ONCE (sequence/model_live_device.mojo `_make_locked`'s sizes)."""
    var n = req.n()
    var form = req.form()
    var slots = req.slots()
    var sizes = List[Int](length=_BUFFERS, fill=1)
    sizes[_B_G] = n
    var lamb_at = List[Int]()
    var tab = List[Float32]()
    if form == LIVE_FORM_ADAFACTOR:
        var rc = live_adafactor_rows_cols(req)
        sizes[_B_S1] = rc[0]
        sizes[_B_S2] = max(rc[1], 1)
        sizes[_B_AF_U] = rc[2]
        sizes[_B_AF_SC] = 4
        sizes[_B_AF_PARTS] = adafactor_partial_words(rc[2])
    else:
        if (slots & 1) != 0:
            sizes[_B_S1] = n
        if (slots & 2) != 0:
            sizes[_B_S2] = n
        if (slots & 4) != 0:
            sizes[_B_S3] = n
    if form == LIVE_FORM_LAMB:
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
    var clip = live_clip_table(req, clip_tab)
    sizes[_B_CLIP_TAB] = len(clip_tab)
    sizes[_B_CLIP_NODES] = clip.leaves
    sizes[_B_CELL] = CLIP_CELL_WORDS
    sizes[_B_AMP] = AMP_CELL_WORDS
    var at = len(store[].keys)
    var bufs = Pointer(to=store[].bufs).unsafe_origin_cast[MutUntrackedOrigin]()
    for k in range(_BUFFERS):  # small-loop(the block's nineteen buffers, made once)
        bufs[].append(List[Float32](length=max(sizes[k], 1), fill=Float32(0.0)))
    _pcopy(FP(unsafe_from_address=Int(bufs[][at * _BUFFERS + _B_CLIP_TAB].unsafe_ptr())),
           FP(unsafe_from_address=Int(clip_tab.unsafe_ptr())), len(clip_tab))
    _ = len(clip_tab)
    if form == LIVE_FORM_LAMB:
        _pcopy(FP(unsafe_from_address=Int(bufs[][at * _BUFFERS + _B_LAMB_TAB].unsafe_ptr())),
               FP(unsafe_from_address=Int(tab.unsafe_ptr())), len(tab))
        bufs[][at * _BUFFERS + _B_LAMB_SCAL][0] = Float32(1.0)
    _ = len(tab)
    store[].keys.append(req.key())
    store[].ns.append(n)
    store[].forms.append(form)
    store[].packed.append(req.packed())
    store[].clips.append(clip)
    var ats = Pointer(to=store[].lamb_at).unsafe_origin_cast[MutUntrackedOrigin]()
    ats[].append(lamb_at^)
    return at


def _free_locked(store: _StoreP, i: Int):
    _ = store[].keys.pop(i)
    _ = store[].ns.pop(i)
    _ = store[].forms.pop(i)
    _ = store[].packed.pop(i)
    _ = store[].clips.pop(i)
    _ = store[].lamb_at.pop(i)
    for _ in range(_BUFFERS):  # small-loop(the block's buffers)
        _ = store[].bufs.pop(i * _BUFFERS)


def _bufs_of(store: _StoreP, i: Int) -> LiveBufs:
    var b = LiveBufs()
    b.G = _addr(store, i, _B_G)
    # (sequence/model_live_device.mojo `_bufs_of`: every slot the kinds read is sized by LS_SLOTS)
    b.S1 = _addr(store, i, _B_S1)
    b.S2 = _addr(store, i, _B_S2)
    b.S3 = _addr(store, i, _B_S3)
    b.clip_nodes = _addr(store, i, _B_CLIP_NODES)
    b.clip_tab = _addr(store, i, _B_CLIP_TAB)
    b.clip = store[].clips[i]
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


def _grads_copy(req: LiveRequest, G: Int, into_block: Bool):
    """The models' host gradients and the block's gradient at G, run by run (host copies)."""
    if req.packed():
        for q in range(req.runs()):  # driver-loop: over the runs of adjacent tensors
            var at_model = req.model(req.run(q, 0), LS_M_GRAD) + 4 * req.run(q, 1)
            var at_block = G + 4 * req.run(q, 2)
            if into_block:
                _pcopy(FP(unsafe_from_address=at_block), FP(unsafe_from_address=at_model), req.run(q, 3))
            else:
                _pcopy(FP(unsafe_from_address=at_model), FP(unsafe_from_address=at_block), req.run(q, 3))
    elif into_block:
        _pcopy(FP(unsafe_from_address=G), FP(unsafe_from_address=req.model(0, LS_M_GRAD)), req.n())
    else:
        _pcopy(FP(unsafe_from_address=req.model(0, LS_M_GRAD)), FP(unsafe_from_address=G), req.n())


def _state_io(store: _StoreP, i: Int, req: LiveRequest, put: Bool) raises:
    """STATE_PUT / STATE_GET: the state entries between the optimizer's host words and the block's slots."""
    for e in range(req.states()):  # driver-loop: over the state entries (a group's or a tensor's words)
        var slot = req.state(e, 0)
        if slot < 0 or slot > 2:
            raise Error("RuntimeError: mojolearn core: a bound optimizer's state entry names slot " + String(slot))
        var k = _B_S1 + slot
        if req.state(e, 1) + req.state(e, 2) > _words(store, i, k):
            raise Error("RuntimeError: mojolearn core: a bound optimizer's state entry passes its slot")
        var at = _addr(store, i, k) + 4 * req.state(e, 1)
        if put:
            _pcopy(FP(unsafe_from_address=at), FP(unsafe_from_address=req.state(e, 3)), req.state(e, 2))
        else:
            _pcopy(FP(unsafe_from_address=req.state(e, 3)), FP(unsafe_from_address=at), req.state(e, 2))


def _amsgrad_update(req: LiveRequest, b: LiveBufs):
    """A bound Adam / AdamW with amsgrad=True (sequence/model_live_amsgrad.mojo `live_update_amsgrad`'s ranges and words): one
    split over the host's cores a parameter group, on the model's parameters and the block's three state slots."""
    for r in range(req.ranges()):  # driver-loop: over the update ranges (one, or one a parameter group)
        var lo = req.range_word(r, LS_R_LO)
        var n = req.range_word(r, LS_R_HI) - lo
        if n <= 0:
            continue
        amsgrad_host_rows(
            FP(unsafe_from_address=b.P + 4 * lo), FP(unsafe_from_address=b.G + 4 * lo),
            FP(unsafe_from_address=b.S1 + 4 * lo), FP(unsafe_from_address=b.S2 + 4 * lo),
            FP(unsafe_from_address=b.S3 + 4 * lo), n, req.range_word(r, LS_R_KIND) == OPT_ADAMW,
            req.range_word(r, LS_R_NEGATE) != 0, req.range_real(r, 1), req.range_real(r, 2), req.range_real(r, 3),
            req.range_real(r, 4), req.range_real(r, 0), req.range_real(r, 5), req.range_real(r, 6))


def _step_locked(store: _StoreP, i: Int, req: LiveRequest, answer: Int) raises:
    """One step: the gradient (in place, or into the block when packed), the clip, the update, the packed words back
    (sequence/model_live_device.mojo `_step_locked`'s order, on the host executor)."""
    var ex = HostExec()
    var b = _bufs_of(store, i)
    var n = req.n()
    var packed = req.packed()
    var grad = req.grad()
    var ans = _I64W(unsafe_from_address=answer)
    ans[unsafe_offset=LIVE_A_FOUND] = 0
    b.P = _addr(store, i, _B_PF) if packed else req.model(0, LS_M_PARAMS)
    if grad == LIVE_GRAD_PACKED:
        b.G = req.model(0, LS_M_GRAD)  # already in the block's order: read in place
    elif grad == LIVE_GRAD_HOST:
        if packed:
            _grads_copy(req, b.G, True)
        else:
            b.G = req.model(0, LS_M_GRAD)
    elif grad != LIVE_GRAD_KEPT:
        raise Error("TypeError: a device array cannot be read by this library, the CPU library (it reads host arrays "
                    + "only); copy the gradient to the host first (a PyTorch tensor: .cpu())")
    if req.scaled():
        raise Error("RuntimeError: mojolearn core: the CPU column unscales a host gradient on the host")
    if packed:
        live_pack(ex, req, b.P, True)
    if req.clip():
        live_clip(ex, b, n, req.max_norm())
        ans[unsafe_offset=LIVE_A_NORM] = Int64(Int(bitcast[DType.uint32](_F32W(unsafe_from_address=b.cell)[unsafe_offset=0])))
        ans[unsafe_offset=LIVE_A_COEF] = Int64(Int(bitcast[DType.uint32](_F32W(unsafe_from_address=b.cell)[unsafe_offset=1])))
        if req.write_back() and grad == LIVE_GRAD_HOST and packed:
            _grads_copy(req, b.G, False)  # the caller's gradient receives the clip's in-place write
    if req.form() == LIVE_FORM_AMSGRAD:
        _amsgrad_update(req, b)
    else:
        live_update(ex, req, b)
    if packed:
        live_pack(ex, req, b.P, False)
    ex.sync()


def model_live_host(aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises -> Int:
    """MODEL_LIVE_STEP of the host model entry (sequence/model_live_device.mojo `model_live_device`'s words): OPEN
    has nothing to open (the session is params_ itself); a STEP phase runs on params_ in place. Answers 0 (the
    binding holds no session on the host column)."""
    if na < 9 or np < 5 or aa == 0 or pp == 0:
        raise Error("RuntimeError: mojolearn core: a bound optimizer's call to the model entry packed too few words")
    var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var ints = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
    var op = ints[unsafe_offset=0]
    if op == LIVE_OP_OPEN:
        return 0
    if op != LIVE_OP_STEP:
        raise Error("RuntimeError: mojolearn core: unknown bound optimizer call " + String(op))
    var req = LiveRequest(addresses[unsafe_offset=5], addresses[unsafe_offset=6], addresses[unsafe_offset=7], addresses[unsafe_offset=8])
    if req.models() < 1 or req.model(0, LS_M_OWNER) != ints[unsafe_offset=1] or req.model(0, LS_M_N) != ints[unsafe_offset=3]:
        raise Error("RuntimeError: mojolearn core: a bound optimizer's request names another first model")
    req.set_model(0, LS_M_PARAMS, addresses[unsafe_offset=1])  # the calling model's params_, stepped in place
    var phase = req.phase()
    var store = _store()
    _lock(store)
    try:
        var i = _find_locked(store, req.key())
        if phase == LIVE_PHASE_RELEASE:
            if i >= 0:
                _free_locked(store, i)
        elif phase == LIVE_PHASE_STATE_PUT:
            if i < 0:
                i = _make_locked(store, req)
            _state_io(store, i, req, True)
        else:
            if i < 0:
                raise Error("RuntimeError: mojolearn core: a bound optimizer stepped before its state was placed "
                    + "(STATE_PUT)")
            if store[].ns[i] != req.n() or store[].forms[i] != req.form() or store[].packed[i] != req.packed():
                raise Error("RuntimeError: mojolearn core: a bound optimizer's request differs from its block")
            if phase == LIVE_PHASE_STEP:
                _step_locked(store, i, req, addresses[unsafe_offset=0])
            elif phase == LIVE_PHASE_STATE_GET:
                _state_io(store, i, req, False)
            elif phase == LIVE_PHASE_GRADS_UP:
                _grads_copy(req, _addr(store, i, _B_G), True)
            elif phase == LIVE_PHASE_GRADS_DOWN:
                _grads_copy(req, _addr(store, i, _B_G), False)
            else:
                raise Error("RuntimeError: mojolearn core: unknown bound optimizer phase " + String(phase))
    except error:
        _unlock(store)
        raise error^
    _unlock(store)
    return 0
