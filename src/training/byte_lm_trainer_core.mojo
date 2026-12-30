# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BYTE LANGUAGE MODEL TRAINER IN CORE (lane LM2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.6, family 71
LM_BYTE): the whole state of one `LanguageModelTrainer` (Python: bindings/mojolearn/_byte_lm_impl.py
`LanguageModelTrainer`) and every operation its public methods run, in typed Mojo, reached by the C library's
member (training/byte_lm_member.mojo). No Python object, no call into any language.

THE SAME OPERATIONS AS THE PYTHON DOOR. This is the RUN half of the Python door's state owner
(bindings/byte_lm_trainer_native_run.mojo `ByteLmTrainerState` and its functions), moved into core with two changes
that remove work, never add it:
  1. The three entries (the column's resident sessions, its trainer dispatch and its glue entry) are the C library's
     own compiled functions, resolved ONCE at the state's construction from its route (core/member_route_rows_lm2.mojo:
     `route.entry`, `route.second`, `route.third`), so no table key, no table read and no image admission runs per call
     (the Python door reads the image's profile, vendor and mode back through the glue entry at its first operation
     and caches it; the C library IS the image, so those answers are its own compile-time words).
  2. The request words of every operation (the 17 plan words) and the descriptor list are refilled IN PLACE in two
     lists the state keeps (`plan_ints`, `addr`): the Python door's run file built a fresh `ByteLmPlan` (a List of 17
     words and a COPY of the 8 optimizer scalars) and a fresh descriptor List on every step; here the scalars are read
     where they live (`data.scalars`) and nothing is allocated per step after the first.
The session lifecycle (open on first use, adopt after the first call, the lost verdict, rollbacks, export with or
without release), the stateless route (a call-scoped native session per step, operation 8, operation 9 on the
locked-teardown build), the gradient export and the attention stage words are the door's, step for step, with the
same entry operations, words and buffers: the same bits on every column.

Python door -> here (one row per function; the door's file is bindings/byte_lm_trainer_native_run.mojo, its copy is
deleted in the Python pass, AGENTS.md "the door's copy is deleted in the Python pass, never before"):
  ByteLmStateData / ByteLmTrainerState      ByteCoreData / ByteCoreTrainer
  byte_trainer_require_live                 byte_core_require_live
  byte_trainer_is_resident                  byte_core_is_resident (None resolves to resident: every C library column
                                            compiles its resident session entry, which the Python door probed for)
  byte_trainer_session_ensure / _forget     byte_core_session_ensure / byte_core_forget
  byte_trainer_mark_lost / _adopt_open      byte_core_mark_lost / byte_core_adopt_open
  byte_trainer_after_failure                byte_core_after_failure
  byte_trainer_step                         byte_core_step
  byte_trainer_export / _export_release     byte_core_export / byte_core_export_release
  byte_trainer_session_close                byte_core_session_close
  byte_trainer_logits / _logits_stateless   byte_core_logits / byte_core_logits_stateless
  byte_trainer_gradients_check / _export_gradients   byte_core_gradients_check / byte_core_export_gradients
  byte_trainer_stage_info                   byte_core_stage_info
  byte_trainer_stateless_begin/_call/_commit/_discard   byte_core_stateless_step (one function: there is no GIL to
                                            release between its pieces in core)
  byte_trainer_replace                      byte_core_replace
  byte_trainer_next_indices                 byte_core_next_indices

SERIAL BY NATURE: one call is one entry call into the session, which runs its own device (or the host column's own
workers across the cores); the transitions around it are a handful of scalar writes. Loops here are over model
structure (the parameter tensors: `# driver-loop`) or over a batch's rows for the greedy pick (one argmax per row,
the door's own loop).
"""
from std.memory import unsafe_memcpy
from core.entry_table import EntryRef
from core.host_helpers_impl import argmax_rows_f32
from core.state_registry import StateHandle
from training.byte_lm_entry_table_sessions import byte_lm_resident_open, byte_lm_resident_run, byte_lm_resident_close
from training.byte_lm_glue_abi import byte_lm_trainer_call, byte_lm_session_new, byte_lm_session_free
from training.byte_lm_glue_abi import (
    BYTE_LM_OP_INFER_OPEN, BYTE_LM_OP_INFER_LOGITS, BYTE_LM_OP_INFER_LOSS, BYTE_LM_OP_INFER_CLOSE,
    BYTE_LM_OP_INFER_OPEN_PACKED, BYTE_LM_OP_INFER_PARAMETERS,
)
from training.byte_lm_packed import BytePacked
from training.byte_lm_teardown_switch import BYTE_LM_TEARDOWN_WITH_GIL

# The plan's integer layout: ten shape words (nine dimensions, chunked head), then train, completed steps,
# optimizer kind, nesterov, batch (the step count of operation 1), length, release (the door's ByteLmPlan).
comptime BYTE_CORE_SHAPE_WORDS = 10
comptime BYTE_CORE_PLAN_WORDS = BYTE_CORE_SHAPE_WORDS + 7
# lr, beta1, beta2, eps, weight_decay, momentum, dampening, max_norm.
comptime BYTE_CORE_SCALARS = 8
comptime BYTE_CORE_MAX_STEP = 999999
# The default model (the published small model's registry): batch, length, d_model, n_heads, n_kv, head_dim,
# intermediate, n_layers, vocab_size (bindings/mojolearn/_byte_lm_config.py defaults).
comptime BYTE_CORE_TOKEN_REFUSAL = "token ID outside configured vocabulary"

comptime _F32 = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32 = MutPointer[Int32, MutUntrackedOrigin]


struct ByteCoreEntries(ImplicitlyCopyable, Movable):
    """The column's three byte-LM entries, resolved once from the state's route (module note, change 1): `sessions`
    the resident session entry (training/byte_lm_entry_table_sessions.mojo), `trainer` the trainer dispatch (13
    operations), `glue` the glue entry (training/byte_lm_glue_abi.mojo: call-scoped sessions of the stateless step, the build's
    attention / step-glue arm names)."""
    var sessions: EntryRef
    var trainer: EntryRef
    var glue: EntryRef

    def __init__(out self, sessions: EntryRef, trainer: EntryRef, glue: EntryRef):
        self.sessions = sessions
        self.trainer = trainer
        self.glue = glue


struct ByteCoreData(Movable):
    """The transferable training state: what `export_state()` publishes and a restore replaces whole (the door's
    `ByteLmStateData`, field for field). `parameters`, `m` and `v` are empty while a resident session is open (the
    device holds the only copy)."""
    var shape: List[Int]
    var n_total: Int
    var n_tensors: Int
    var has_model_shape: Bool
    var profile: String
    var mode: Int
    var parameters: List[Float32]
    var m: List[Float32]
    var v: List[Float32]
    var flags: List[Int32]
    var completed: Int
    var scalars: List[Float64]
    var kind: Int
    var nesterov: Int
    var schedule: String

    def __init__(out self, var shape: List[Int], n_total: Int, n_tensors: Int, has_model_shape: Bool,
                 var profile: String, mode: Int, zero_moments: Bool):
        """Buffers sized for the shape. `parameters` is unfilled: the caller writes all `n_total` floats before the
        state is used. The moments are zero-filled for a new trainer and unfilled for a restore (which writes them in
        full)."""
        self.shape = shape^
        self.n_total = n_total
        self.n_tensors = n_tensors
        self.has_model_shape = has_model_shape
        self.profile = profile^
        self.mode = mode
        self.parameters = List[Float32](unsafe_uninit_length=n_total)
        if zero_moments:
            self.m = List[Float32](length=n_total, fill=0.0)
            self.v = List[Float32](length=n_total, fill=0.0)
        else:
            self.m = List[Float32](unsafe_uninit_length=n_total)
            self.v = List[Float32](unsafe_uninit_length=n_total)
        self.flags = List[Int32](length=n_tensors, fill=0)
        self.completed = 0
        self.scalars = List[Float64](length=BYTE_CORE_SCALARS, fill=0.0)
        self.kind = 2
        self.nesterov = 0
        self.schedule = String("")


struct ByteCoreTrainer(Movable):
    """One trainer's state and session lifecycle (the door's `ByteLmTrainerState` plus the resolved entries and the
    two per-step scratch lists of the module note). Mutated by one caller at a time: the C library calls a state from
    one thread (capi/mojolearn_core.h THREADS: kinds without MEMBER_GIL_FREE run under the adapter lock)."""
    var data: ByteCoreData
    var entries: ByteCoreEntries
    # The outputs of the step in flight (the next flags; the stateless route's next parameters and moments),
    # installed by its commit.
    var next_flags: List[Int32]
    var next_p: List[Float32]
    var next_m: List[Float32]
    var next_v: List[Float32]
    # The stateless route's last lean-step gradient, kept for export_gradients(): the flat vector and the per-tensor
    # copy.
    var grad_flat: List[Float32]
    var grad_named: List[Float32]
    var next_grad_flat: List[Float32]
    var next_grad_named: List[Float32]
    var grad_present: Bool
    var grad_valid: Bool
    # One loss word for a single step or evaluation.
    var loss: List[Float32]
    # The resident request words (refilled in place by every step: training/byte_lm_entry_table_sessions.mojo
    # `byte_lm_resident_run`), the plan words and the descriptor list (refilled in place: module note, change 2).
    var words: List[Int]
    var plan_ints: List[Int]
    var addr: List[Int]
    # -1 automatic (resident: module note), 0 stateless, 1 resident.
    var resident: Int
    var lean: Bool
    # The resident session: its handle words in the column's session registry, while `has_session`.
    var has_session: Bool
    var session_index: Int
    var session_generation: UInt64
    var session_open: Bool
    var lost: Bool
    var lost_step: Int
    var lost_export: Int
    var grad_step: Int
    var last_export_step: Int

    def __init__(out self, var data: ByteCoreData, entries: ByteCoreEntries, resident: Int, lean: Bool):
        self.last_export_step = data.completed
        self.data = data^
        self.entries = entries
        self.next_flags = List[Int32]()
        self.next_p = List[Float32]()
        self.next_m = List[Float32]()
        self.next_v = List[Float32]()
        self.grad_flat = List[Float32]()
        self.grad_named = List[Float32]()
        self.next_grad_flat = List[Float32]()
        self.next_grad_named = List[Float32]()
        self.grad_present = False
        self.grad_valid = False
        self.loss = List[Float32](length=1, fill=0.0)
        self.words = List[Int]()
        self.plan_ints = List[Int](capacity=BYTE_CORE_PLAN_WORDS)
        self.addr = List[Int]()
        self.resident = resident
        self.lean = lean
        self.has_session = False
        self.session_index = 0
        self.session_generation = UInt64(0)
        self.session_open = False
        self.lost = False
        self.lost_step = 0
        self.lost_export = 0
        self.grad_step = -1

    def __deinit__(deinit self):
        """The trainer's free releases its resident session (the door: the state's registry release drops the
        session owner, whose finalizer releases the handle). Quiet: a stale handle has nothing to release."""
        if self.has_session:
            try:
                byte_lm_resident_close(self.entries.sessions, StateHandle(self.session_index, self.session_generation))
            except:
                pass


# ---------------------------------------------------------------- the plan words (refilled in place)

def _plan_fill(mut ints: List[Int], data: ByteCoreData, train: Bool, batch: Int, length: Int, release: Bool):
    """The door's `ByteLmPlan` words into `ints` (resized in place: no allocation once its capacity is 17)."""
    ints.resize(BYTE_CORE_PLAN_WORDS, 0)
    for i in range(BYTE_CORE_SHAPE_WORDS):  # driver-loop: over the admitted model shape words
        ints[i] = data.shape[i]
    ints[BYTE_CORE_SHAPE_WORDS] = Int(train)
    ints[BYTE_CORE_SHAPE_WORDS + 1] = data.completed
    ints[BYTE_CORE_SHAPE_WORDS + 2] = data.kind
    ints[BYTE_CORE_SHAPE_WORDS + 3] = data.nesterov
    ints[BYTE_CORE_SHAPE_WORDS + 4] = batch
    ints[BYTE_CORE_SHAPE_WORDS + 5] = length
    ints[BYTE_CORE_SHAPE_WORDS + 6] = Int(release)


def _session_run(mut s: ByteCoreTrainer, operation: Int, addresses: List[Int], train: Bool, batch: Int, length: Int,
                 release: Bool) raises -> Int:
    """One trainer operation on the resident session with the plan words of (train, batch, length, release).
    `addresses` are the descriptors after the session word. The plan and request words are the state's own lists,
    swapped out for the call and back (no allocation after the first call, no aliasing of `s`)."""
    var ints = List[Int]()
    swap(ints, s.plan_ints)
    _plan_fill(ints, s.data, train, batch, length, release)
    var words = List[Int]()
    swap(words, s.words)
    var result = 0
    try:
        result = byte_lm_resident_run(s.entries.sessions, StateHandle(s.session_index, s.session_generation),
                                      operation, addresses, ints, s.data.scalars, words)
    except error:
        swap(ints, s.plan_ints)
        swap(words, s.words)
        raise error^
    swap(ints, s.plan_ints)
    swap(words, s.words)
    return result


def _session_run_raw(mut s: ByteCoreTrainer, operation: Int, addresses: List[Int], ints: List[Int]) raises -> Int:
    """A session operation with its own words and no scalars (5 the session verdict, 4 close, 11 stage words)."""
    var words = List[Int]()
    swap(words, s.words)
    var result = 0
    try:
        result = byte_lm_resident_run(s.entries.sessions, StateHandle(s.session_index, s.session_generation),
                                      operation, addresses, ints, List[Float64](), words)
    except error:
        swap(words, s.words)
        raise error^
    swap(words, s.words)
    return result


# ---------------------------------------------------------------- the session lifecycle

def _lost_refusal(s: ByteCoreTrainer) -> String:
    return ("RuntimeError: Byte-LM session lost at step " + String(s.lost_step) + "; last exported state is step "
            + String(s.lost_export))


def byte_core_require_live(s: ByteCoreTrainer) raises:
    if s.lost:
        raise Error(_lost_refusal(s))


def byte_core_is_resident(mut s: ByteCoreTrainer) -> Bool:
    """Automatic (`resident=None`): resident (module note: the C library's column compiles its session entry, the
    door's `byte_lm_sessions_published` answer for every image that ships); resolved once."""
    if s.resident < 0:
        s.resident = 1
    return s.resident == 1


def byte_core_session_ensure(mut s: ByteCoreTrainer) raises:
    """The resident session, created on first use (a handle only: no device work until the first call admits the
    state)."""
    if not s.has_session:
        var handle = byte_lm_resident_open(s.entries.sessions)
        s.session_index = handle.index
        s.session_generation = handle.generation
        s.has_session = True
        s.session_open = False
        s.grad_step = -1


def byte_core_forget(mut s: ByteCoreTrainer):
    """Drop the session: its handle is released (the device teardown runs when the session's last lease drops)."""
    if s.has_session:
        try:
            byte_lm_resident_close(s.entries.sessions, StateHandle(s.session_index, s.session_generation))
        except:
            pass  # Quiet: a stale handle has nothing to release (the door's finalizer is quiet too).
    s.has_session = False
    s.session_open = False
    s.grad_step = -1


def byte_core_mark_lost(mut s: ByteCoreTrainer):
    if not s.lost:
        s.lost = True
        s.lost_step = s.data.completed
        s.lost_export = s.last_export_step


def byte_core_adopt_open(mut s: ByteCoreTrainer):
    """The device holds the only copy now: the host buffers are freed."""
    if not s.session_open:
        s.session_open = True
        s.grad_step = -1
        s.grad_valid = False
        s.last_export_step = s.data.completed
        s.data.parameters = List[Float32]()
        s.data.m = List[Float32]()
        s.data.v = List[Float32]()


def byte_core_after_failure(mut s: ByteCoreTrainer):
    """The native call's verdict read back after a failed operation."""
    s.grad_step = -1
    if not s.has_session or s.lost:
        return
    var is_open = s.session_open
    var usable = False
    var completed = -1
    try:
        var info = List[Int](length=4, fill=0)
        var a: List[Int] = [Int(info.unsafe_ptr())]
        _ = _session_run_raw(s, 5, a, List[Int]())
        is_open = info[3] != 0
        usable = info[2] != 0
        completed = info[0]
        _ = info^
    except:
        is_open = s.session_open
        usable = False
        completed = -1
    if is_open:
        byte_core_adopt_open(s)
    if s.session_open and (not usable or completed != s.data.completed):
        byte_core_mark_lost(s)


def _commit_step(mut s: ByteCoreTrainer, completed: Int):
    # the previous flags stay in `next_flags` as the next step's buffer (refilled in place by `byte_core_step`: no
    # allocation per step; audit-lm)
    swap(s.data.flags, s.next_flags)
    s.data.completed = completed


def _steps_reconcile(mut s: ByteCoreTrainer, completed: Int, n_steps: Int):
    """After a failed multi-step call: the steps the session reports as committed (it rolled the failed step back)
    are committed here too, with the flags the native call wrote after the last of them; then the usual failure
    verdict."""
    try:
        var info = List[Int](length=4, fill=0)
        var a: List[Int] = [Int(info.unsafe_ptr())]
        _ = _session_run_raw(s, 5, a, List[Int]())
        var done = info[0]
        if info[3] != 0 and info[2] != 0 and done > completed and done <= completed + n_steps:
            _commit_step(s, done)
        _ = info^
    except:
        pass
    byte_core_after_failure(s)


# ---------------------------------------------------------------- the resident operations

def byte_core_step(mut s: ByteCoreTrainer, tokens: Int, n_steps: Int, train: Bool, loss: Int, flat: Int,
                   named: List[Int]) raises -> Int:
    """One native call: `n_steps` training steps (`tokens` the (n_steps, batch, length + 1) int32 stack) or one
    evaluation. `loss` receives one word per step; `flat` and `named` (0 / empty for a lean step) receive the last
    step's gradient. Returns the committed step counter."""
    byte_core_require_live(s)
    var completed = s.data.completed
    if train and completed + n_steps > BYTE_CORE_MAX_STEP:
        raise Error("ValueError: Byte-LM native call step counter is exhausted")
    byte_core_session_ensure(s)
    if train:
        # the step's next flags, zeroed in the kept buffer (the old code allocated a new list per step)
        var tensors = s.data.n_tensors
        s.next_flags.resize(tensors, Int32(0))
        for i in range(tensors):  # driver-loop: one flag per model parameter tensor
            s.next_flags[i] = Int32(0)
    var a = List[Int]()
    swap(a, s.addr)
    a.clear()
    a.append(tokens)
    a.append(Int(s.data.flags.unsafe_ptr()))
    if s.session_open:
        a.append(0)
        a.append(0)
        a.append(0)
    else:
        a.append(Int(s.data.parameters.unsafe_ptr()))
        a.append(Int(s.data.m.unsafe_ptr()))
        a.append(Int(s.data.v.unsafe_ptr()))
    a.append(loss)
    a.append(Int(s.next_flags.unsafe_ptr()) if train else 0)
    a.append(flat)
    for i in range(len(named)):  # driver-loop: one address per model parameter tensor
        a.append(named[i])
    s.grad_step = -1
    var returned = 0
    try:
        # batch slot = the call's step count (operation 1)
        returned = _session_run(s, 1, a, train, n_steps, 0, False)
    except error:
        swap(a, s.addr)
        if n_steps > 1 and train:
            # a column that commits step by step (the host column) may stand past `completed`; the device column
            # commits none
            _steps_reconcile(s, completed, n_steps)
        else:
            byte_core_after_failure(s)
        raise error^
    swap(a, s.addr)
    byte_core_adopt_open(s)
    var expected = completed + (n_steps if train else 0)
    if returned != expected:
        byte_core_mark_lost(s)
        raise Error("RuntimeError: Byte-LM returned an invalid completed-step counter")
    if train:
        _commit_step(s, expected)
        s.grad_step = expected
    return expected


def byte_core_export(mut s: ByteCoreTrainer, out_p: Int, out_m: Int, out_v: Int, out_flags: Int,
                     release: Bool) raises:
    """The open session's state downloaded into the four buffers (operation 3); `release` also releases the device
    state."""
    var completed = s.data.completed
    var a: List[Int] = [Int(s.data.flags.unsafe_ptr()), out_p, out_m, out_v, out_flags]
    var returned = _session_run(s, 3, a, False, 0, 0, release)
    if returned != completed:
        raise Error("RuntimeError: Byte-LM state export returned a different completed step")
    s.last_export_step = completed


def byte_core_export_release(mut s: ByteCoreTrainer) raises:
    """Suspend's export: the device state comes back as the host state. The three float buffers are unfilled: the
    export writes all of each before it returns, and a failed export raises before they are installed."""
    var n = s.data.n_total
    var p = List[Float32](unsafe_uninit_length=n)
    var m = List[Float32](unsafe_uninit_length=n)
    var v = List[Float32](unsafe_uninit_length=n)
    var flags = List[Int32](length=s.data.n_tensors, fill=0)
    byte_core_export(s, Int(p.unsafe_ptr()), Int(m.unsafe_ptr()), Int(v.unsafe_ptr()), Int(flags.unsafe_ptr()), True)
    s.data.parameters = p^
    s.data.m = m^
    s.data.v = v^
    s.data.flags = flags^
    s.grad_valid = False


def byte_core_session_close(mut s: ByteCoreTrainer) raises:
    """Close the session without export (operation 4); the caller then forgets it."""
    if s.has_session:
        _ = _session_run_raw(s, 4, List[Int](), List[Int]())


def byte_core_close_forget(mut s: ByteCoreTrainer) raises:
    """The door's `_close_forget`: close without export, then drop the session, which is forgotten even when the
    close refuses."""
    try:
        byte_core_session_close(s)
    except error:
        byte_core_forget(s)
        raise error^
    byte_core_forget(s)


def byte_core_suspend(mut s: ByteCoreTrainer) raises:
    """The door's `_suspend` (`close()`): an open session's state comes back to the host (one export that releases
    the device), then the session is dropped; otherwise close without export."""
    if s.session_open and not s.lost:
        try:
            byte_core_export_release(s)
        except error:
            # the native export closed the session on its way out
            byte_core_mark_lost(s)
            byte_core_forget(s)
            raise error^
        byte_core_forget(s)
        return
    byte_core_close_forget(s)


def byte_core_logits(mut s: ByteCoreTrainer, tokens: Int, output: Int, row_lengths: Int, direct_next: Bool,
                     batch: Int, length: Int) raises -> Int:
    """The resident forward (operation 2), or its greedy pick on the device (operation 6; `row_lengths` 0 for a full
    batch). Returns the count of values written."""
    byte_core_require_live(s)
    byte_core_session_ensure(s)
    var a = List[Int]()
    swap(a, s.addr)
    a.clear()
    a.append(tokens)
    a.append(output)
    a.append(Int(s.data.flags.unsafe_ptr()))
    if s.session_open:
        a.append(0)
        a.append(0)
        a.append(0)
    else:
        a.append(Int(s.data.parameters.unsafe_ptr()))
        a.append(Int(s.data.m.unsafe_ptr()))
        a.append(Int(s.data.v.unsafe_ptr()))
    if row_lengths != 0:
        a.append(row_lengths)
    var written = 0
    try:
        written = _session_run(s, 6 if direct_next else 2, a, False, batch, length, False)
    except problem:
        swap(a, s.addr)
        byte_core_after_failure(s)
        raise problem^
    swap(a, s.addr)
    byte_core_adopt_open(s)
    return written


def byte_core_logits_stateless(mut s: ByteCoreTrainer, tokens: Int, output: Int, batch: Int, length: Int,
                               device_answer: Bool = False, lengths: Int = 0, answer: Int = 0) raises -> Int:
    """The stateless forward (operation 7) through the column's trainer dispatch. `device_answer` (a GPU column,
    2026-12-17): its five-descriptor form, where the device masks a ragged batch's logits (`lengths`, not 0) or picks
    each row's next byte (`answer` BYTE_LM_ANSWER_NEXT: `output` one int32 a row) and only the answer is downloaded;
    else the three-descriptor form (the logits whole)."""
    var a: List[Int] = [Int(s.data.parameters.unsafe_ptr()), tokens, output]
    if device_answer:
        a.append(lengths)
        a.append(answer)
    var ints = List[Int]()
    swap(ints, s.plan_ints)
    _plan_fill(ints, s.data, False, batch, length, False)
    var written = 0
    try:
        written = byte_lm_trainer_call(s.entries.trainer, 7, a, ints, s.data.scalars)
    except error:
        swap(ints, s.plan_ints)
        raise error^
    swap(ints, s.plan_ints)
    return written


struct ByteCoreInference(Movable):
    """A model made by for_inference on a GPU column (2026-12-17; training/byte_lm_inference.mojo): the address of its
    parameters' device session (0 until its first call: opened by `byte_core_inference_ensure`, closed by
    `byte_core_inference_close` when the model is freed or its parameters are replaced), and the request words its
    calls refill in place (the plan words of an evaluation, eight zero scalars, the descriptors): nothing is allocated
    per call after the first. `packed` (lane w965): the parameters of a model given block-scaled FP8 or FP4 tensors, as
    they were given, which each open decodes on the device (such a model holds no float32 parameters on the host);
    empty for every other model."""
    var session: Int
    var plan: List[Int]
    var scalars: List[Float64]
    var addr: List[Int]
    var loss: List[Float32]
    var packed: BytePacked

    def __init__(out self):
        self.packed = BytePacked()
        self.session = 0
        self.plan = List[Int](length=BYTE_CORE_PLAN_WORDS, fill=0)
        self.scalars = List[Float64](length=BYTE_CORE_SCALARS, fill=0.0)
        self.addr = List[Int](capacity=5)
        self.loss = List[Float32](length=1, fill=0.0)


def _inference_plan(mut c: ByteCoreInference, shape: List[Int], batch: Int, length: Int) raises:
    """`_plan_fill`'s words for an evaluation (train 0, completed 0, AdamW kind 2, no nesterov, no release) with the
    call's batch and length, in place. The operations read no optimizer scalar (eight zeros)."""
    if len(shape) < BYTE_CORE_SHAPE_WORDS:
        raise Error("RuntimeError: byte LM inference: the model shape holds " + String(len(shape)) + " words")
    for i in range(BYTE_CORE_SHAPE_WORDS):  # small-loop(the model shape words)
        c.plan[i] = shape[i]
    for i in range(BYTE_CORE_SHAPE_WORDS, BYTE_CORE_PLAN_WORDS):  # small-loop(the seven request words)
        c.plan[i] = 0
    c.plan[BYTE_CORE_SHAPE_WORDS + 2] = 2
    c.plan[BYTE_CORE_SHAPE_WORDS + 4] = batch
    c.plan[BYTE_CORE_SHAPE_WORDS + 5] = length


def byte_core_inference_ensure(entries: ByteCoreEntries, mut c: ByteCoreInference, shape: List[Int],
                               parameters: Int) raises:
    """The model's parameters (n_total float32 at `parameters`) on the device: uploaded once, at the model's first
    call (operation 13); a no-op afterwards (one compare)."""
    if c.session != 0:
        return
    if c.packed.given():
        # (its bytes opened a session when they were given, so every value is finite)
        if byte_core_inference_open_packed(entries, c, shape) >= 0:
            raise Error("RuntimeError: byte LM inference: the packed parameters changed since they were given")
        return
    _inference_plan(c, shape, 1, 1)
    c.addr.clear()
    c.addr.append(parameters)
    c.session = byte_lm_trainer_call(entries.trainer, BYTE_LM_OP_INFER_OPEN, c.addr, c.plan, c.scalars)


def byte_core_inference_open_packed(entries: ByteCoreEntries, mut c: ByteCoreInference, shape: List[Int]) raises -> Int:
    """The device session of the parameters `c.packed` holds (operation 17: decoded on the device); -1, or the first flat
    index of a value that is not finite, and then no session is open. Once per load and per reopening after a close."""
    _inference_plan(c, shape, 1, 1)
    c.addr.clear()
    c.addr.append(Int(c.packed.payload.unsafe_ptr()))
    c.addr.append(len(c.packed.payload))
    c.addr.append(Int(c.packed.table.unsafe_ptr()))
    var answer = byte_lm_trainer_call(entries.trainer, BYTE_LM_OP_INFER_OPEN_PACKED, c.addr, c.plan, c.scalars)
    if answer < 0:
        return -1 - answer
    c.session = answer
    return -1


def byte_core_inference_parameters(entries: ByteCoreEntries, mut c: ByteCoreInference, shape: List[Int],
                                   output: Int) raises:
    """The parameters of a model given packed, n_total float32 into `output` from its device session (operation 18;
    opened when none is). Once per read of them; no call of the model needs it."""
    byte_core_inference_ensure(entries, c, shape, 0)
    _inference_plan(c, shape, 1, 1)
    c.addr.clear()
    c.addr.append(c.session)
    c.addr.append(output)
    _ = byte_lm_trainer_call(entries.trainer, BYTE_LM_OP_INFER_PARAMETERS, c.addr, c.plan, c.scalars)


def byte_core_inference_close(entries: ByteCoreEntries, mut c: ByteCoreInference):
    """The device session freed (operation 16), quietly: a model's free has nothing to report. A no-op when none is
    open."""
    if c.session == 0:
        return
    var session = c.session
    c.session = 0
    try:
        c.addr.clear()
        c.addr.append(session)
        _ = byte_lm_trainer_call(entries.trainer, BYTE_LM_OP_INFER_CLOSE, c.addr, List[Int](), List[Float64]())
    except:
        pass


def byte_core_inference_logits(entries: ByteCoreEntries, mut c: ByteCoreInference, shape: List[Int], parameters: Int,
                               tokens: Int, output: Int, lengths: Int, answer: Int, batch: Int,
                               length: Int) raises -> Int:
    """logits / next_bytes of a for_inference model on a GPU column (operation 14) over its kept device parameters:
    `answer` BYTE_LM_ANSWER_LOGITS writes batch * length * vocab float32 to `output` (`lengths`, when not 0, a ragged
    batch's int32 row lengths: the logits past them are +0.0, on the device), BYTE_LM_ANSWER_NEXT one int32 next byte
    a row. Returns the values written. One entry call; the request words refilled in place."""
    byte_core_inference_ensure(entries, c, shape, parameters)
    _inference_plan(c, shape, batch, length)
    c.addr.clear()
    c.addr.append(c.session)
    c.addr.append(tokens)
    c.addr.append(output)
    c.addr.append(lengths)
    c.addr.append(answer)
    return byte_lm_trainer_call(entries.trainer, BYTE_LM_OP_INFER_LOGITS, c.addr, c.plan, c.scalars)


def byte_core_inference_loss(entries: ByteCoreEntries, mut c: ByteCoreInference, shape: List[Int], parameters: Int,
                             tokens: Int) raises -> Float32:
    """The mean cross-entropy of a for_inference model on a GPU column (operation 15) over its kept device parameters:
    int32 `tokens` [batch, length + 1] at the model's shape; the one float32 it writes (into the kept word). No
    moment, no optimizer state, no trainer (was one stateless evaluation per call: a whole trainer built and freed).
    One entry call."""
    byte_core_inference_ensure(entries, c, shape, parameters)
    _inference_plan(c, shape, 0, 0)
    c.addr.clear()
    c.addr.append(c.session)
    c.addr.append(tokens)
    c.addr.append(Int(c.loss.unsafe_ptr()))
    if byte_lm_trainer_call(entries.trainer, BYTE_LM_OP_INFER_LOSS, c.addr, c.plan, c.scalars) != 1:
        raise Error("RuntimeError: byte LM inference: the loss wrote an unexpected count")
    return c.loss[0]


def byte_core_gradients_check(s: ByteCoreTrainer) raises:
    """export_gradients() refusals, before any output is allocated."""
    if s.lost:
        raise Error("RuntimeError: Byte-LM session lost; restore state before exporting gradients")
    if not s.session_open:
        if not s.grad_present:
            raise Error("RuntimeError: Byte-LM export_gradients requires an open resident session; the stateless "
                        + "train_step returns its gradients")
        if not s.grad_valid or s.grad_step != s.data.completed:
            raise Error("RuntimeError: Byte-LM has no gradient to export: no step has completed since open, restore, "
                        + "import or rollback")
    elif s.grad_step != s.data.completed:
        raise Error("RuntimeError: Byte-LM has no gradient to export: no step has completed since open, restore, "
                    + "import or rollback")


def byte_core_export_gradients(mut s: ByteCoreTrainer, flat: Int, named: List[Int], sizes: List[Int]) raises:
    """The last completed step's gradient into `flat` and, when given, one buffer per tensor (`sizes` their element
    counts): from the open session (operation 10), or the copy a lean stateless step kept. The caller has run
    `byte_core_gradients_check` (before allocating the outputs)."""
    if not s.session_open:
        unsafe_memcpy(dest=_F32(unsafe_from_address=flat), src=_F32(unsafe_from_address=Int(s.grad_flat.unsafe_ptr())),
                      count=s.data.n_total)
        var base = Int(s.grad_named.unsafe_ptr())
        var offset = 0
        for i in range(len(named)):  # driver-loop: one copy per model parameter tensor
            unsafe_memcpy(dest=_F32(unsafe_from_address=named[i]), src=_F32(unsafe_from_address=base + offset * 4),
                          count=sizes[i])
            offset += sizes[i]
        return
    var completed = s.data.completed
    var a = List[Int](capacity=1 + len(named))
    a.append(flat)
    for i in range(len(named)):  # driver-loop: named parameter gradient descriptors
        a.append(named[i])
    var returned = _session_run(s, 10, a, False, 0, 0, False)
    if returned != completed:
        raise Error("RuntimeError: Byte-LM gradient export returned a different step")


def byte_core_stage_info(mut s: ByteCoreTrainer) raises -> List[Int]:
    """The open session's attention stage words (operation 11); empty when no session is open."""
    var info = List[Int]()
    if not s.session_open or not s.has_session:
        return info^
    var values = List[Int](length=17 + 5 * s.data.shape[7], fill=0)
    var a: List[Int] = [Int(values.unsafe_ptr())]
    var p: List[Int] = [len(values)]
    var size = _session_run_raw(s, 11, a, p)
    for i in range(size):  # driver-loop: over completed native stage metadata
        info.append(values[i])
    _ = values^
    return info^


# ---------------------------------------------------------------- the stateless step
#
# Operation 8 runs on a call-scoped native session the glue entry creates and frees around it (and finalizes with
# operation 9 on the locked-teardown build): the descriptors, the entry call, the commit (the door's three RUN pieces
# in one function: in core there is no interpreter lock to release between them).

def byte_core_stateless_step(mut s: ByteCoreTrainer, tokens: Int, train: Bool, kept: Bool, loss: Int, flat: Int,
                             named: List[Int], sizes: List[Int]) raises -> Int:
    """One stateless step or evaluation. A lean training step (`kept`) writes its gradient into the state's own
    buffers, kept for export_gradients(). Returns the step counter."""
    if train and s.data.completed >= BYTE_CORE_MAX_STEP:
        raise Error("ValueError: Byte-LM native call step counter is exhausted")
    var n = s.data.n_total
    s.next_p = List[Float32](length=n, fill=0.0)
    s.next_m = List[Float32](length=n, fill=0.0)
    s.next_v = List[Float32](length=n, fill=0.0)
    s.next_flags = List[Int32](length=s.data.n_tensors, fill=0)
    if kept:
        s.next_grad_flat = List[Float32](length=n, fill=0.0)
        s.next_grad_named = List[Float32](length=n, fill=0.0)
    var d = List[Int](capacity=12 + len(named) + len(sizes))
    d.append(0)
    d.append(Int(s.data.parameters.unsafe_ptr()))
    d.append(Int(s.data.m.unsafe_ptr()))
    d.append(Int(s.data.v.unsafe_ptr()))
    d.append(Int(s.data.flags.unsafe_ptr()))
    d.append(tokens)
    d.append(Int(s.next_p.unsafe_ptr()))
    d.append(Int(s.next_m.unsafe_ptr()))
    d.append(Int(s.next_v.unsafe_ptr()))
    d.append(Int(s.next_grad_flat.unsafe_ptr()) if kept else flat)
    d.append(Int(s.next_flags.unsafe_ptr()))
    d.append(loss)
    if kept:
        var base = Int(s.next_grad_named.unsafe_ptr())
        var offset = 0
        for i in range(len(sizes)):  # driver-loop: one address per model parameter tensor
            d.append(base + offset * 4)
            offset += sizes[i]
    else:
        for i in range(len(named)):  # driver-loop: one address per model parameter tensor
            d.append(named[i])
    var completed = 0
    var ints = List[Int]()
    swap(ints, s.plan_ints)
    _plan_fill(ints, s.data, train, 0, 0, BYTE_LM_TEARDOWN_WITH_GIL)
    try:
        var session = byte_lm_session_new(s.entries.glue)
        try:
            d[0] = session
            completed = byte_lm_trainer_call(s.entries.trainer, 8, d, ints, s.data.scalars)
            comptime if BYTE_LM_TEARDOWN_WITH_GIL:
                var finalize: List[Int] = [session]
                _ = byte_lm_trainer_call(s.entries.trainer, 9, finalize, List[Int](), List[Float64]())
        finally:
            byte_lm_session_free(s.entries.glue, session)
    except error:
        swap(ints, s.plan_ints)
        _stateless_discard(s)
        raise error^
    swap(ints, s.plan_ints)
    _ = d^  # the descriptors' buffers are the state's; the list itself lives to here
    return _stateless_commit(s, completed, train, kept)


def _stateless_commit(mut s: ByteCoreTrainer, returned: Int, train: Bool, kept: Bool) raises -> Int:
    """Install the step's outputs as the state. Returns the step counter."""
    var expected = s.data.completed + Int(train)
    if returned != expected:
        _stateless_discard(s)
        raise Error("RuntimeError: Byte-LM returned an invalid completed-step counter")
    if not train:
        _stateless_discard(s)
        return expected
    swap(s.data.parameters, s.next_p)
    swap(s.data.m, s.next_m)
    swap(s.data.v, s.next_v)
    swap(s.data.flags, s.next_flags)
    s.data.completed = expected
    if kept:
        swap(s.grad_flat, s.next_grad_flat)
        swap(s.grad_named, s.next_grad_named)
        s.next_grad_flat = List[Float32]()
        s.next_grad_named = List[Float32]()
        s.grad_present = True
        s.grad_valid = True
        s.grad_step = expected
    else:
        s.grad_present = False
        s.grad_valid = False
        s.grad_flat = List[Float32]()
        s.grad_named = List[Float32]()
    _stateless_discard(s)
    return expected


def _stateless_discard(mut s: ByteCoreTrainer):
    """Free the outputs of a step that did not commit."""
    s.next_p = List[Float32]()
    s.next_m = List[Float32]()
    s.next_v = List[Float32]()
    s.next_flags = List[Int32]()
    s.next_grad_flat = List[Float32]()
    s.next_grad_named = List[Float32]()


# ---------------------------------------------------------------- replacement and outputs

def byte_core_replace(mut s: ByteCoreTrainer, var data: ByteCoreData):
    """`load_state_dict`: the validated replacement becomes the state. The caller has closed and forgotten the
    session."""
    s.last_export_step = data.completed
    s.data = data^
    s.lost = False
    s.grad_valid = False


def byte_core_next_indices(output_address: Int, direct_next: Bool, lengths: List[Int], batch: Int, length: Int,
                           vocab: Int) -> List[Int64]:
    """`next_bytes`: each row's next byte. With the device greedy pick (`direct_next`) the int32 words it wrote; else
    the strict first-max argmax of each row's last real step of the float32 logits (batch x length x vocab). The
    door's `byte_trainer_next_indices`, unchanged."""
    var indices = List[Int64](length=batch, fill=0)
    if direct_next:
        var source = _I32(unsafe_from_address=output_address)
        for row in range(batch):  # small-loop(batch: consume the native greedy output)
            indices[row] = Int64(source[unsafe_offset=row])
    else:
        var source = _F32(unsafe_from_address=output_address)
        for row in range(batch):  # small-loop(batch: the strict first-max owner on each last real row)
            argmax_rows_f32(source.unsafe_offset((row * length + lengths[row] - 1) * vocab), 1, vocab,
                            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(indices.unsafe_ptr()) + row * 8))
    return indices^
