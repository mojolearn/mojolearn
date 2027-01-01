# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's training session on the device (lane p090n-resident, 2026-12-01).

Before this lane every `train_step`, `loss_and_grads`, `apply_gradients` and `evaluate` uploaded params_ and the
optimizer buffers (optimizer_m_, optimizer_v_, and optimizer_w_ for centered RMSprop) and downloaded them again:
3 to 4 x n_params words each way, every call. A training step now names the model's session (the step request's
FIT_SESSION_MARK words, autograd/model_descriptor.mojo: the model's identity word, the session's token, the
parameter count, and whether the binding holds a session the call must find), and this store keeps the parameters
and the optimizer buffers on the device between calls. The first step uploads the model's arrays once (the step's
own uploads, moved to the session's first call); every later step reads and writes the kept buffers in place
(autograd/model.mojo `_model_fit_state`, `session`) and uploads only its batch and downloads only its loss words.
The training state words (`_fit_state`: the step counter, the optimizer's running products, the seed) stay in the
model's own host array, written by every step as before.

WHO OWNS THE TRUTH. While the binding holds a session record (bindings/sequential_step_pack.mojo), the session's
buffers are the model's parameters and optimizer state, and params_, optimizer_m_, optimizer_v_ and optimizer_w_
are stale. The truth flips to the session at the end of the first step that opens it (the dispatch answers 1) and
back to the arrays when the model is read: any other Sequential operation (predict, fit, state_dict, save, compile,
to, ...), and reading params_ or an optimizer buffer, settles first: one STEP_PART_SETTLE request downloads the four
buffers into the model's arrays and ends the session here. `evaluate` reads the session's parameters in place and
settles nothing. A session whose model's fields were replaced under it (a direct write to the instance dictionary)
is ended without writing (STEP_PART_DROP).

Keys, caps, pins and death. A session is found by the model's identity word on the executor's device; another token
or count is a stale session (freed when unpinned). No session is ever evicted to make room: it may hold the only copy
of the last steps. When the store is full (`_SLOTS` sessions or `_KEEP_BYTES` bytes: memory reasoning, a few models
trained at once in one process, a session four parameter blocks; not any model or data shape) the step runs on the
model's arrays, uploading and downloading them as before, and the binding holds no session. A session is PINNED from
its lookup until the step that reads it has run (model_train_session_unpin). A model's death frees its session: the
records module's dead-key ring is pulled with this store's own sequence word before every lookup (as the host
resident store does, sequence/model_resident_host.mojo); a pinned session's death is retried at the next pull. When
more models died than the ring holds, nothing is freed (which models died is not known, and a live model's session
holds its only copy); a dead model's session then goes when its identity word is reused with another token.

Every free synchronizes the shared sequence context first, so launches queued before it finish before the buffers go.

MIXED PRECISION (amp-fix, 2026-12-08). A model compiled with autocast or grad_scaler also kept, before amp-fix, nothing
between steps: every step uploaded the scaler's cell, allocated the half plan's weight images and scratch, and read the
cell back and freed it all. Each session now carries an AmpSession (autograd/amp_half.mojo), a heap record made empty
at the open (no device memory; a session without autocast or the scaler never places anything in it), whose address is
the step's fifth session word (SESSION_A). The AMP steps place its buffers once and keep them; the scaler's words reach
the model's training state LAZILY, here, when the session settles (the settle names the state words as its address 6:
`_amp_settle`), as the parameters do; a drop discards them with the rest. While a session holds them, the training
state's scaler words are stale like params_ (every reader settles first). Lane core-asks (2026-12-08): the AMP
buffers ARE counted against `_KEEP_BYTES` (AmpSession.words, kept where they are placed; the store adds the change at
the step's unpin), so a later session opens only while the kept bytes, AMP parts included, stay under the cap. A
session is still never evicted for them (it may hold the only copy of its steps).

Module state (Care 5): one SharedSlot (`_STORE`, named per numeric tier), reached by name from every binary that
holds the device model dispatch (sequence/model_device_dispatch.mojo), built from this one source; no other module
variable.

THE SESSION'S PLAN (lane driver-gaps, 2026-12-08). `train_step(X, y, devices=, logical_shards=)` and
`train_steps(...)` train each batch as logical shards over several GPUs (autograd/model.mojo THE DEVICE-COUNT RULE).
The session then also keeps a `StepPlanHeld`: one executor a named device (rank 0 first: the session's own buffers
live on rank 0's device), the device list and the logical shards, and the per-device state (`FitReplicaSet`: each
replica's parameters, shard buffers and tape, rank 0's shard gradient and landing buffers), placed by the session's
first step and kept between steps: a later step places nothing and copies no parameter to a replica (each step ends
with the stepped parameters on every rank). It is freed with the session (settle, drop, death, a stale token), every
rank's queue drained first. A step that names another plan (other devices or shards) frees the held one and places
again; the binding settles the session before any step whose plan differs from the session's, so the replicas never
hold parameters that a step on one device moved. ONE CALL A PLAN (audit-driver, 2026-12-08): a step takes the plan
under the store's lock (`busy`) and releases it after its run; while it is busy, another planned step, a step on one
device, a settle or a drop is refused in words, a death waits for the next pull, and no path frees it.
"""
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from sequence.records_death_ring import records_dead_keys_since, records_death_seq
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from sequence.ops import FP
from sequence.exec_device import DeviceExec, _pcopy, _pool_host, _pool_release_host
from sequence.perf3_seq_resident import seq_resident_upload
from autograd.model_descriptor import NativeModelRequest
from autograd.model import (
    STEP_PART_EVAL, STEP_PART_SETTLE, STEP_PART_DROP, SESSION_P, SESSION_M, SESSION_V, SESSION_W, SESSION_WORDS,
)
# amp-fix (2026-12-08): the session's AMP part (the fifth session word), read back at the settle
from autograd.fit_state_words import IP64
from autograd.model import SESSION_BUFFERS, model_amp_state_write
from autograd.amp_half import AmpSession
from autograd.amp_half import amp_session_words  # lane core-asks (item 4)
from autograd.model import FitReplicaSet, fit_replica_set_release  # lane driver-gaps


struct StepPlanHeld(Movable):
    """Lane driver-gaps: a training session's plan (module note THE SESSION'S PLAN): the executors (rank 0 first),
    the named devices, the logical shards and the per-device state, kept between steps.

    `busy` (audit-driver, 2026-12-08; written only under the store's lock): a step is using the plan. Its replicas'
    tapes, failure words and buffers are host and device state of ONE call, so two calls never share a plan: a second
    planned step, a step on one device, a settle or a drop of the session while it is busy is refused in words (or a
    death retried at the next pull, as for a pinned session), and no path frees a busy plan (before: a second thread
    stepping the same model used the same tapes at once, and a plan of other devices freed the one in use)."""
    var execs: List[DeviceExec]
    var devices: List[Int]
    var shards: Int
    var set: FitReplicaSet
    var busy: Bool
    # audit-driver: the replica executors' addresses (ranks 1 ..), made once with the plan and lent to each step's
    # FitPlan by a swap (was a List built every step); filled by step_plan_make once the plan's address stands
    var replicas: List[Int]

    def __init__(out self, var execs: List[DeviceExec], devices: List[Int], shards: Int):
        self.execs = execs^
        self.devices = devices.copy()
        self.shards = shards
        self.set = FitReplicaSet()
        self.busy = True  # its maker's step uses it first (model_train_session_plan_release)
        self.replicas = List[Int]()

    def serves(self, devices: List[Int], shards: Int) -> Bool:
        return self.shards == shards and self.devices == devices


comptime StepPlanPtr = Pointer[StepPlanHeld, MutUntrackedOrigin]


def step_plan_make(var execs: List[DeviceExec], devices: List[Int], shards: Int) -> Int:
    """A heap-held plan (its address never moves while it lives: the set records rank 0's executor address), BUSY
    for its maker's step."""
    var p = unsafe_alloc[StepPlanHeld](1)
    p.unsafe_write(StepPlanHeld(execs^, devices, shards))
    var hp = StepPlanPtr(unsafe_from_address=Int(p))
    for k in range(1, len(hp[].execs)):  # driver-loop: over the replica devices (their executors' addresses, once)
        hp[].replicas.append(Int(hp[].execs.unsafe_ptr().unsafe_offset(k)))
    return Int(p)


def _plan_busy(address: Int) -> Bool:
    """audit-driver: a step is using the plan at `address` (0: no plan). The caller holds the store's lock."""
    return address != 0 and StepPlanPtr(unsafe_from_address=address)[].busy


def _in_use() -> Error:
    return Error("RuntimeError: Sequential: the model's training session is in use by another call")


def step_plan_free(address: Int) raises:
    """Free a plan: every rank's queue drained, the replicas' state freed on its own executor, then the executors."""
    if address == 0:
        return
    var p = StepPlanPtr(unsafe_from_address=address)
    var e0 = p[].execs.unsafe_ptr()
    fit_replica_set_release(e0[], p[].set)
    for k in range(len(p[].execs)):  # driver-loop: over the plan's devices (drain before the free)
        p[].execs[k].ctx.synchronize()
    p.unsafe_deinit_pointee()
    p.unsafe_free()

comptime _SLOTS = 16
comptime _KEEP_BYTES = 1 << 32
# model_train_session_resolve's answer for a settle or a drop: done in the store, no step runs
comptime TRAIN_SESSION_HANDLED = -1


struct _TrainSessionStore(Defaultable, Movable):
    var owners: List[Int]
    var tokens: List[Int]
    var devices: List[Int]
    var counts: List[Int]
    # the bytes a session holds: 4 * (3 n + n) with the third optimizer buffer, 4 * (3 n + 1) without
    var sizes: List[Int]
    var pins: List[Int]
    # SESSION_BUFFERS buffers a session, in SESSION_P .. SESSION_W order
    var bufs: List[DeviceBuffer[DType.float32]]
    # lane driver-gaps: the session's plan (a StepPlanHeld address; 0: the session trains on one device)
    var plans: List[Int]
    # amp-fix: each session's AmpSession (autograd/amp_half.mojo), a heap record whose address is the step's fifth
    # session word (SESSION_A): made empty at the open, its buffers placed by the session's AMP steps, freed here
    var amps: List[Int]
    # lane core-asks (item 4): the bytes each session's AmpSession held at its last unpin, counted in `bytes`
    var amp_bytes: List[Int]
    var bytes: Int
    # the records module's dead-key sequence word this store pulled to, and the owners whose pinned session outlived
    # its model (retried at the next pull)
    var seen: Int
    var dead: List[Int]
    var lock: List[Int64]

    def __init__(out self):
        self.owners = List[Int]()
        self.tokens = List[Int]()
        self.devices = List[Int]()
        self.counts = List[Int]()
        self.sizes = List[Int]()
        self.pins = List[Int]()
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.plans = List[Int]()
        self.amps = List[Int]()
        self.amp_bytes = List[Int]()
        self.bytes = 0
        self.seen = records_death_seq()
        self.dead = List[Int]()
        self.lock = List[Int64](length=1, fill=Int64(0))


# V2 / version 2 (hand-numbers, 2026-12-08): the store's layout grew since V1 (the session plans, the AMP sessions and
# the busy words of lanes driver-gaps, amp-fix and audit-driver) and neither moved (core/shared_slot.mojo THE RULE).
# The name constant is this file's own word (`_TRAIN_SESSION_STORE_NAME`): a reader of the slot names finds it here,
# never another module's `_STORE_NAME`.
# V3 / version 3 (lane core-asks): the store gained `amp_bytes` (the AMP parts counted against _KEEP_BYTES); name and
# version move together
comptime _TRAIN_SESSION_STORE_NAME = (
    "MojolearnSequentialTrainSessionIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnSequentialTrainSessionFastV3"
)
comptime _STORE = SharedSlot[_TrainSessionStore, _TRAIN_SESSION_STORE_NAME, 3]


def _store() raises -> Pointer[_TrainSessionStore, MutAnyOrigin]:
    return _STORE.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _lock(store: Pointer[_TrainSessionStore, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_lock(word)  # (held for one lookup, open, settle or free)


def _unlock(store: Pointer[_TrainSessionStore, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_unlock(word)


def _find_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], owner: Int) -> Int:
    """The index of the owner's session, or -1. The caller holds the lock. Non-raising."""
    for i in range(len(store[].owners)):  # driver-loop: over kept training sessions (at most _SLOTS), owner lookup
        if store[].owners[i] == owner:
            return i
    return -1


def _free_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], mut ex: DeviceExec, i: Int) raises:
    """Free session i (unpinned: the caller checked), after every queued launch that may still read it."""
    if store[].pins[i] > 0 or _plan_busy(store[].plans[i]):
        raise Error("training session store: a pinned session cannot be freed")
    ex.ctx.synchronize()
    # lane driver-gaps: the session's plan goes with it (every rank drained first, rank 0's queue included: the
    # session's buffers live on rank 0's device)
    var plan = store[].plans.pop(i)
    step_plan_free(plan)
    store[].bytes -= store[].sizes[i]
    store[].bytes -= store[].amp_bytes.pop(i)  # lane core-asks (item 4): its AMP part's counted bytes
    _ = store[].owners.pop(i)
    _ = store[].tokens.pop(i)
    _ = store[].devices.pop(i)
    _ = store[].counts.pop(i)
    _ = store[].sizes.pop(i)
    _ = store[].pins.pop(i)
    for _ in range(SESSION_BUFFERS):  # small-loop(the session's four buffers)
        _ = store[].bufs.pop(i * SESSION_BUFFERS)
    _amp_free(store[].amps.pop(i))  # amp-fix: its AMP buffers too (after the synchronize above)


def _amp_new() -> Int:
    """amp-fix: an empty AmpSession on the heap (no device memory), the session's fifth word. Non-raising."""
    var made = unsafe_alloc[AmpSession](1)
    made.unsafe_write(AmpSession())
    return Int(made)


def _amp_free(address: Int):
    """amp-fix: the AmpSession at `address` and its device buffers (the caller synchronized). Non-raising."""
    if address == 0:
        return
    var p = Pointer[AmpSession, MutUntrackedOrigin](unsafe_from_address=address)
    p.unsafe_deinit_pointee()
    p.unsafe_free()


def _amp_settle(mut ex: DeviceExec, address: Int, state: Int) raises:
    """amp-fix: the session's scaler cell read back LAZILY, once, when the session settles: its words into the
    training state (autograd/model.mojo model_amp_state_write: the products, the scale, the tracker and the true step
    count), as a scaled step without a session writes them at its end. Nothing when the session ran no scaled step or
    the settle names no training state."""
    if address == 0 or state == 0:
        return
    var s = Pointer[AmpSession, MutUntrackedOrigin](unsafe_from_address=address)
    if not s[].live or len(s[].cell) == 0:
        return
    var n = s[].cell_n
    var cw = List[Float32](length=n, fill=Float32(0.0))
    _download(ex, Int(cw.unsafe_ptr()), s[].cell[0], n)
    model_amp_state_write(IP64(unsafe_from_address=state), cw)


def _drop_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], mut ex: DeviceExec, owner: Int) raises:
    var i = _find_locked(store, owner)
    if i < 0:
        return
    if store[].pins[i] > 0 or _plan_busy(store[].plans[i]):
        store[].dead.append(owner)  # a step is between its lookup and its run: retried at the next pull
        return
    _free_locked(store, ex, i)


def _drain_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], mut ex: DeviceExec) raises:
    """Free the sessions of every model released since the last pull (module note: nothing on a ring overflow)."""
    var released = List[Int]()
    var now = records_dead_keys_since(store[].seen, released)
    store[].seen = -now if now < 0 else now
    if len(store[].dead) > 0:
        var retry = store[].dead.copy()
        store[].dead.clear()
        for j in range(len(retry)):  # driver-loop: over deaths of sessions that were pinned at the last pull
            _drop_locked(store, ex, retry[j])
    for j in range(len(released)):  # driver-loop: over models released since the last pull
        _drop_locked(store, ex, released[j])


def _download(mut ex: DeviceExec, dst: Int, buf: DeviceBuffer[DType.float32], n: Int) raises:
    """The n floats of `buf` into the host array at `dst` (one staged copy and a wait: a settle reads them now)."""
    if dst == 0 or n <= 0:
        return
    # lane w1359: the executor's kept pinned stage (a settle reads three or four buffers of one size, and a pinned
    # allocation is a slow call on CUDA: each made and dropped its own)
    if ex.pooled:
        var hi = _pool_host(ex.ctx, ex._own_pool(), n)
        var pool = ex._own_pool()  # (the executor's own sub-pool: no other thread touches it)
        var stage = FP(unsafe_from_address=Int(pool[].host[hi].unsafe_ptr()))
        ex.ctx.enqueue_copy(dst_ptr=stage, src_buf=buf)
        ex.ctx.synchronize()
        _pcopy(FP(unsafe_from_address=dst), stage, n)
        _pool_release_host(ex._own_pool(), hi)
        return
    var host = ex._idle_host_take(n)
    ex.ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=buf)
    ex.ctx.synchronize()
    _pcopy(FP(unsafe_from_address=dst), FP(unsafe_from_address=Int(host.unsafe_ptr())), n)
    ex._idle_host_keep(host^)


def _serve_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], i: Int, mut request: NativeModelRequest):
    """The step reads session i: its four buffer addresses and (amp-fix) its AmpSession's into the request (the slot
    is already pinned): SESSION_WORDS words."""
    var at = i * SESSION_BUFFERS
    # (lane w1382: the step's five words in a list sized once. They were appended one at a time to the request's empty
    # list, which grew under them at every training step: an allocation and a move at each doubling)
    var words = List[Int](capacity=SESSION_WORDS)
    for k in range(SESSION_BUFFERS):  # small-loop(the session's four buffers)
        words.append(Int(store[].bufs[at + k].unsafe_ptr()))
    words.append(store[].amps[i])  # SESSION_A
    request.session_bufs = words^


def _append_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], owner: Int, token: Int, device: Int,
                   n: Int, size: Int, var p: DeviceBuffer[DType.float32], var m: DeviceBuffer[DType.float32],
                   var v: DeviceBuffer[DType.float32], var w: DeviceBuffer[DType.float32], amp: Int):
    """Keep the four buffers (and, amp-fix, the empty AmpSession at `amp`) as the owner's session, PINNED. The caller
    holds the lock, found no session of the owner and checked the caps. Non-raising."""
    store[].amps.append(amp)
    store[].amp_bytes.append(0)  # lane core-asks (item 4): empty at the open, counted at each unpin
    store[].owners.append(owner)
    store[].tokens.append(token)
    store[].devices.append(device)
    store[].counts.append(n)
    store[].sizes.append(size)
    store[].pins.append(1)  # released by model_train_session_unpin after the step has run
    store[].plans.append(0)  # lane driver-gaps: a step with devices attaches its plan after the open
    store[].bytes += size
    # the moves go through an untracked pointer to the list, as the last use of the store (the store pointer carries
    # MutAnyOrigin, which may alias every local: sequence/perf3_seq_resident.mojo _append_locked)
    var bufs = Pointer(to=store[].bufs).unsafe_origin_cast[MutUntrackedOrigin]()
    bufs[].append(p^)
    bufs[].append(m^)
    bufs[].append(v^)
    bufs[].append(w^)


def _lost() -> Error:
    return Error("RuntimeError: Sequential: the model's training session on the device was lost; the steps since "
                 + "its parameters were last read cannot be recovered")


def _resolve_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], mut ex: DeviceExec,
                    mut request: NativeModelRequest) raises -> Int:
    var part = request.step_part
    var owner = request.session_owner
    var token = request.session_token
    var n = request.session_count
    var device = Int(ex.ctx.id())
    _drain_locked(store, ex)
    var i = _find_locked(store, owner)
    # lane driver-gaps: a session with a plan lives on its rank 0's device, which a settle or drop (sent without
    # devices, on the dispatch's executor) names through the plan, not through the call's executor
    var planned = i >= 0 and store[].plans[i] != 0
    var same_device = i >= 0 and store[].devices[i] == device
    if planned and (part == STEP_PART_SETTLE or part == STEP_PART_DROP):
        same_device = True
    var same = i >= 0 and store[].tokens[i] == token and store[].counts[i] == n and same_device
    if part == STEP_PART_SETTLE or part == STEP_PART_DROP:
        if i < 0:
            if part == STEP_PART_SETTLE and request.session_continuing:
                raise _lost()
            return TRAIN_SESSION_HANDLED
        if store[].pins[i] > 0 or _plan_busy(store[].plans[i]):
            raise _in_use()
        if part == STEP_PART_SETTLE and same:
            # the session's words into the model's arrays (addresses 2, 4 and 5 of the stateful fit, and the third
            # buffer's), then the session ends: the arrays own the truth again
            var at = i * SESSION_BUFFERS
            if planned:
                # lane driver-gaps: read through rank 0's executor (the buffers' own device and queue); a planned
                # session ran no AMP step (the plan refuses autocast and the scaler), so its AMP part holds nothing
                var pe = StepPlanPtr(unsafe_from_address=store[].plans[i])[].execs.unsafe_ptr()
                _download(pe[], request.addresses[2], store[].bufs[at + SESSION_P], n)
                _download(pe[], request.addresses[4], store[].bufs[at + SESSION_M], n)
                _download(pe[], request.addresses[5], store[].bufs[at + SESSION_V], n)
                if request.state3 != 0 and store[].sizes[i] == 16 * n:
                    _download(pe[], request.state3, store[].bufs[at + SESSION_W], n)
                _free_locked(store, ex, i)
                return TRAIN_SESSION_HANDLED
            _download(ex, request.addresses[2], store[].bufs[at + SESSION_P], n)
            _download(ex, request.addresses[4], store[].bufs[at + SESSION_M], n)
            _download(ex, request.addresses[5], store[].bufs[at + SESSION_V], n)
            if request.state3 != 0 and store[].sizes[i] == 16 * n:
                _download(ex, request.state3, store[].bufs[at + SESSION_W], n)
            # amp-fix: the scaler's cell, kept on the device by the session's steps, into the training state (the
            # settle's address 6, the stateful fit's state words; 0 from a binding that names none)
            _amp_settle(ex, store[].amps[i], request.addresses[6] if len(request.addresses) > 6 else 0)
        elif part == STEP_PART_SETTLE:
            raise _lost()  # the binding's session is not this one: its steps are not in the store
        _free_locked(store, ex, i)
        return TRAIN_SESSION_HANDLED
    if i >= 0:
        if same:
            if request.plan_given and store[].pins[i] > 0:
                # audit-driver: a step on devices runs on the session alone (another call has it pinned)
                raise _in_use()
            if planned and not request.plan_given:
                # lane driver-gaps: a step on one device moves the parameters the replicas hold: the plan goes (the
                # binding settles first, so this is only a C caller's order); audit-driver: never a plan another
                # call is stepping with
                if _plan_busy(store[].plans[i]):
                    raise _in_use()
                var old = store[].plans[i]
                store[].plans[i] = 0
                step_plan_free(old)
            store[].pins[i] += 1  # released by model_train_session_unpin after the step has run
            _serve_locked(store, i, request)
            return owner
        if request.session_continuing or store[].pins[i] > 0 or _plan_busy(store[].plans[i]):
            raise _lost()
        _free_locked(store, ex, i)  # a stale session of this identity word (a dead model's, or a dropped record's)
    elif request.session_continuing:
        raise _lost()
    var w = n if request.state3 != 0 else 1
    var size = 4 * (3 * n + w)
    if part == STEP_PART_EVAL or token <= 0 or len(store[].owners) >= _SLOTS or store[].bytes + size > _KEEP_BYTES:
        return 0  # evaluate opens no session; a full store keeps none (the step runs on the model's arrays)
    # open: the model's arrays uploaded once (the step's own uploads, moved to the session's first call; queued on the
    # shared in-order context ahead of the step's launches)
    var p = seq_resident_upload(ex, request.addresses[2], n)
    var m = seq_resident_upload(ex, request.addresses[4], n)
    var v = seq_resident_upload(ex, request.addresses[5], n)
    var third: DeviceBuffer[DType.float32]
    if request.state3 != 0:
        third = seq_resident_upload(ex, request.state3, n)
    else:
        third = ex.ctx.enqueue_create_buffer[DType.float32](1)  # a placeholder: the optimizer keeps no third buffer
    # amp-fix: the session's AMP part, empty (a heap record, no device memory; placed by the session's AMP steps)
    _append_locked(store, owner, token, device, n, size, p^, m^, v^, third^, _amp_new())
    _serve_locked(store, len(store[].owners) - 1, request)
    return owner


def model_train_session_resolve(mut ex: DeviceExec, mut request: NativeModelRequest) raises -> Int:
    """A step request that names its model's training session (module note). Returns TRAIN_SESSION_HANDLED for a
    settle or a drop (done here; nothing runs), the owner word whose session is now PINNED (the request's
    session_bufs hold its four buffers; the caller runs the step, then calls model_train_session_unpin with it on
    every path), or 0 when no session serves the call (evaluate without a session, or a full store: the step trains
    on the model's arrays as before). Raises when the binding holds a session the store no longer has, or another
    call is using it."""
    var store = _store()
    _lock(store)
    var held = 0
    try:
        held = _resolve_locked(store, ex, request)
    except error:
        _unlock(store)
        raise error^
    _unlock(store)
    return held


def _zeros(mut ex: DeviceExec, n: Int) raises -> DeviceBuffer[DType.float32]:
    """lane w605: a new device buffer of n zero words (a model with no optimizer buffers yet: one never fitted or
    stepped by train_step). Queued; once per session open."""
    var buf = ex.ctx.enqueue_create_buffer[DType.float32](n)
    ex.ctx.enqueue_memset(buf, Float32(0.0))
    return buf^


def _live_open_locked(store: Pointer[_TrainSessionStore, MutAnyOrigin], mut ex: DeviceExec, owner: Int,
                      token: Int, n: Int, continuing: Bool, p_addr: Int, m_addr: Int, v_addr: Int,
                      w_addr: Int) raises -> Int:
    """lane w605: `model_train_session_live_open` under the store's lock: the index of the owner's session, PINNED,
    opened when the model holds none (its parameters uploaded once; its optimizer buffers too when it has them, else
    zero buffers: the compiled optimizer's state starts there, as a first train_step's would)."""
    _drain_locked(store, ex)
    var device = Int(ex.ctx.id())
    var i = _find_locked(store, owner)
    if i >= 0:
        var planned = store[].plans[i] != 0
        var same = store[].tokens[i] == token and store[].counts[i] == n and (planned or store[].devices[i] == device)
        if same:
            if _plan_busy(store[].plans[i]):
                raise _in_use()
            if planned:
                # a step on one device moves the parameters a plan's replicas hold: the plan goes (as a train_step
                # without devices= does, `_resolve_locked`)
                var old = store[].plans[i]
                store[].plans[i] = 0
                step_plan_free(old)
            store[].pins[i] += 1
            return i
        if continuing or store[].pins[i] > 0 or _plan_busy(store[].plans[i]):
            raise _lost()
        _free_locked(store, ex, i)
    elif continuing:
        raise _lost()
    var w = n if w_addr != 0 else 1
    var size = 4 * (3 * n + w)
    if token <= 0 or len(store[].owners) >= _SLOTS or store[].bytes + size > _KEEP_BYTES:
        raise Error("RuntimeError: Sequential: an optimizer given model.parameters() steps the model's parameters "
            + "where they live, on this device, and the device's training-session store is full (" + String(_SLOTS)
            + " models or " + String(_KEEP_BYTES >> 30) + " GiB in training at once); free a model or read its "
            + "parameters (which ends its session) first")
    if p_addr == 0:
        raise Error("RuntimeError: Sequential: the model's parameters were not given to its session's open")
    var p = seq_resident_upload(ex, p_addr, n)
    var m: DeviceBuffer[DType.float32]
    if m_addr != 0:
        m = seq_resident_upload(ex, m_addr, n)
    else:
        m = _zeros(ex, n)
    var v: DeviceBuffer[DType.float32]
    if v_addr != 0:
        v = seq_resident_upload(ex, v_addr, n)
    else:
        v = _zeros(ex, n)
    var third: DeviceBuffer[DType.float32]
    if w_addr != 0:
        third = seq_resident_upload(ex, w_addr, n)
    else:
        third = ex.ctx.enqueue_create_buffer[DType.float32](1)  # a placeholder: the optimizer keeps no third buffer
    _append_locked(store, owner, token, device, n, size, p^, m^, v^, third^, _amp_new())
    return len(store[].owners) - 1


def model_train_session_live_open(mut ex: DeviceExec, owner: Int, token: Int, n: Int, continuing: Bool, p_addr: Int,
                                  m_addr: Int, v_addr: Int, w_addr: Int) raises -> Int:
    """lane w605 (sequence/model_live_device.mojo): a bound optimizer's step of the owner's model: the device address
    of its session's parameters, the session PINNED (model_train_session_unpin(owner) after the step's launches, on
    every path), opened when the model holds none: params_ uploaded ONCE (the open's only transfer; every later step
    reads and writes the session in place). `continuing`: the model's slot holds this session (a store without it
    raises: the steps since the parameters were last read are lost). Refused in words while another call uses the
    session, or when the store is full (a bound step has no host form to fall back to on a GPU column)."""
    var store = _store()
    _lock(store)
    var i = -1
    try:
        i = _live_open_locked(store, ex, owner, token, n, continuing, p_addr, m_addr, v_addr, w_addr)
    except error:
        _unlock(store)
        raise error^
    var address = Int(store[].bufs[i * SESSION_BUFFERS + SESSION_P].unsafe_ptr())
    _unlock(store)
    return address


def model_train_session_live_find(owner: Int, token: Int, n: Int) raises -> Int:
    """lane w605: the device address of the parameters of the owner's OPEN session (opened by LIVE_OP_OPEN in the
    same optimizer call: one optimizer over several models), PINNED as `model_train_session_live_open`'s; refused in
    words when the store holds no such session (another call ended it: the optimizer's call holds every model's state
    lock, so only a store full of dead sessions reaches this)."""
    var store = _store()
    _lock(store)
    var i = _find_locked(store, owner)
    if i < 0 or store[].tokens[i] != token or store[].counts[i] != n or _plan_busy(store[].plans[i]):
        _unlock(store)
        raise _lost()
    store[].pins[i] += 1
    var address = Int(store[].bufs[i * SESSION_BUFFERS + SESSION_P].unsafe_ptr())
    _unlock(store)
    return address


def model_train_session_plan_take(request: NativeModelRequest) raises -> Int:
    """Lane driver-gaps, audit-driver (2026-12-08): the plan the request's session keeps, TAKEN (busy) for this step
    when it serves the request's devices and shards; 0 when the call makes its own (no session, no plan, a stale
    session: the resolve frees it with its plan, or a plan of other devices: detached here and freed after the lock).
    Refused in words while another call uses the session (its plan busy, or the session pinned). One lookup a call,
    under the store's lock, as the resolve's. The caller releases a taken plan (model_train_session_plan_release)."""
    var store = _store()
    _lock(store)
    var address = 0
    var old = 0
    var i = _find_locked(store, request.session_owner)
    if i >= 0 and store[].plans[i] != 0:
        if store[].pins[i] > 0 or _plan_busy(store[].plans[i]):
            _unlock(store)
            raise _in_use()
        if store[].tokens[i] == request.session_token and store[].counts[i] == request.session_count:
            var p = StepPlanPtr(unsafe_from_address=store[].plans[i])
            if p[].serves(request.plan_devices, request.plan_shards):
                p[].busy = True
                address = store[].plans[i]
            else:
                old = store[].plans[i]  # neither busy nor pinned: no other call reaches it once detached
                store[].plans[i] = 0
    _unlock(store)
    step_plan_free(old)
    return address


def model_train_session_plan_release(address: Int):
    """audit-driver: the step that took or made the session's plan at `address` is done with it. Non-raising."""
    if address == 0:
        return
    try:
        var store = _store()
        _lock(store)
        StepPlanPtr(unsafe_from_address=address)[].busy = False
        _unlock(store)
    except:
        pass


def model_train_session_attach(owner: Int, address: Int) raises -> Bool:
    """Lane driver-gaps: keep `address` (a StepPlanHeld the caller made, busy for its step) as the owner's PINNED
    session's plan; a different plan it held is freed (its ranks drained). False when the owner has no session (the
    store kept none) or (audit-driver) the session's plan is another call's busy one: the caller frees its plan after
    its step. The old plan is freed after the lock (detached, not busy: no other call reaches it)."""
    var store = _store()
    _lock(store)
    var i = _find_locked(store, owner)
    if i < 0:
        _unlock(store)
        return False
    var old = store[].plans[i]
    if old == address:
        _unlock(store)
        return True
    if _plan_busy(old):
        _unlock(store)
        return False
    store[].plans[i] = address
    _unlock(store)
    step_plan_free(old)
    return True


def model_train_session_unpin(owner: Int):
    """Drop the pin model_train_session_resolve took (0 or TRAIN_SESSION_HANDLED: none). Non-raising."""
    if owner <= 0:
        return
    try:
        var store = _store()
        _lock(store)
        var i = _find_locked(store, owner)
        if i >= 0 and store[].pins[i] > 0:
            store[].pins[i] -= 1
            # lane core-asks (item 4): the AMP part's device buffers, placed or grown by the step that just ran,
            # counted against _KEEP_BYTES (one Int read and two adds a step; nothing when unchanged)
            var amp_now = 4 * amp_session_words(store[].amps[i])
            if amp_now != store[].amp_bytes[i]:
                store[].bytes += amp_now - store[].amp_bytes[i]
                store[].amp_bytes[i] = amp_now
        _unlock(store)
    except:
        pass
