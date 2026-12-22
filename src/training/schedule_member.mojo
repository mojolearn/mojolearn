# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN_SCHEDULE FAMILY (67) AS A MEMBER (lane NN2b OPTIM-FN, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.3, 4.3,
8): the six built-in learning-rate schedules (StepLR, ExponentialLR, OneCycleLR of bindings/mojolearn/
_x_sequence_sched.py; training.ConstantLR, WarmupLinearLR, WarmupCosineLR of bindings/mojolearn/_training_impl.py) as
SPEC states of the C library made by name (core/schema/nn_schedule.json), with no Python object.

ONE BODY. Construction is the door's typed plan (training/optimizer_schedule_plan.mojo `optimizer_warmup_schedule`,
`optimizer_decay_schedule`, `optimizer_cycle_schedule`: bindings/optimizer_schedule_native_door.mojo
`schedule_construct` calls the same three, the refusals theirs); every rate is `OptimizerScheduleEvaluation.fill`
over sequence/lr_table.mojo `lr_spec_fill` (the table, the exact big-rational route, the refusals of
`optimizer_schedule_refusal`): the bits Python's `lr_at` / `lr_values` / `bits_at` answer. Host code with no kernel:
the same on every column.

KINDS (NEW word 0; docs/plans/C_LIBRARY_NN_SURFACE.md 8: 67.0 .. 67.5) and the door's schedule codes:
  0 StepLR (door 3)  1 ExponentialLR (door 4)  2 OneCycleLR (door 5)  3 ConstantWithWarmupLR (door 0; was ConstantLR,
  lane w655)  4 WarmupLinearLR (door 1)
  5 WarmupCosineLR (door 2)
NEW WORDS (core/schema/nn_schedule.json packs them):
  StepLR        [1] base_lr [2] step_size [3] gamma
  ExponentialLR [1] base_lr [2] gamma
  OneCycleLR    [1] max_lr [2] total_steps [3] pct_start [4] anneal_strategy (0 'cos', 1 'linear', 2 another word)
                [5] div_factor [6] final_div_factor [7] three_phase
  the warmup three  [1] peak_lr [2] warmup_steps [3] total_steps [4] total_steps given [5] min_lr (ConstantLR passes
                total_steps None and min_lr 0.0 whatever is given, as its Python __init__ does)
METHODS (op TRANSFORM, X-less, flags = query + 1; outputs in export blocks, read as a RESULT):
  0 lr_at(t) -> lr (FAMILY, float64: Python's float of the float32)   1 lr_values(n) -> values (FAMILY+1, float32 1 x n)
  2 bits_at(t) -> bits (FAMILY+2, int64)   3 lrs(n) -> lrs (FAMILY+3, float64 1 x n: Python's list)
  4 config() (the warmup three) -> peak_lr (FAMILY+4), warmup_steps (+5), total_steps (+6, -1 for None), min_lr (+7)
MEMBER_BLOCK_SCALARS: the spec's words [kind (door code), a, b, c, f0, f1, f2, f3] (float64).

SECOND BINARY: compiled into the C library only; its store is the process slot `MojolearnNnScheduleMemberStoreV3` (core/member_store.mojo).
Cost (Care): per call one store lookup under its lock, the option words read once, one output of the call's size, one
fill (the table's own loop). A schedule handed to an optimizer or a sequence estimator as a spec value is read once at
that receiver's construction (`nn2b_schedule_spec`), never per step.
"""
from std.memory import bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_F32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX,
    MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from sequence.lr_table import LrSpec, F32P
from training.optimizer_schedule_plan import (
    optimizer_warmup_schedule, optimizer_decay_schedule, optimizer_cycle_schedule, optimizer_schedule_evaluation,
)

# ---- kinds (NEW word 0) and the door's codes
comptime SCHED_KIND_STEP = 0
comptime SCHED_KIND_EXPONENTIAL = 1
comptime SCHED_KIND_ONECYCLE = 2
comptime SCHED_KIND_CONSTANT = 3
comptime SCHED_KIND_WARMUP_LINEAR = 4
comptime SCHED_KIND_WARMUP_COSINE = 5
# lane w650 (S6): torch's other learning-rate schedules, as the settings Sequential.configure trains with
# (specifications: their NEW words are read by autograd/sequential_compile_admit.mojo `_schedule_into`; no lr_at here):
#   6 MultiStepLR [1] the milestone count [2 .. 9] the milestones [10] gamma [11] last_epoch
#   7 CosineAnnealingLR [1] T_max [2] eta_min [3] last_epoch
#   8 CosineAnnealingWarmRestarts [1] T_0 [2] T_mult [3] eta_min [4] last_epoch
#   9 ReduceLROnPlateau [1] mode (0 'min', 1 'max') [2] factor [3] patience [4] threshold [5] threshold_mode (0 'rel',
#     1 'abs') [6] cooldown [7] min_lr [8] eps
#  10 LinearLR [1] start_factor [2] end_factor [3] total_iters [4] last_epoch
#  11 PolynomialLR [1] total_iters [2] power [3] last_epoch
#  12 CyclicLR [1] base_lr [2] given [3] max_lr [4] given [5] step_size_up [6] step_size_down [7] given [8] mode
#     (0 'triangular', 1 'triangular2', 2 'exp_range') [9] gamma [10] scale_mode (0 'cycle', 1 'iterations')
#     [11] cycle_momentum [12] base_momentum [13] max_momentum [14] last_epoch
#  13 ConstantLR (lane w655, task O: torch's, the rate times factor for total_iters epochs) [1] factor
#     [2] total_iters [3] last_epoch; kind 3 is the warmup form, renamed ConstantWithWarmupLR
comptime SCHED_KIND_SPEC_FIRST = 6
comptime SCHED_KIND_CONSTANT_FACTOR = 13
comptime SCHED_KIND_COUNT = 14

# ---- queries
comptime SCHED_Q_LR_AT = 0
comptime SCHED_Q_LR_VALUES = 1
comptime SCHED_Q_BITS_AT = 2
comptime SCHED_Q_LRS = 3
comptime SCHED_Q_CONFIG = 4

# ---- export blocks
comptime SCHED_BLOCK_LR = MEMBER_BLOCK_FAMILY
comptime SCHED_BLOCK_VALUES = MEMBER_BLOCK_FAMILY + 1
comptime SCHED_BLOCK_BITS = MEMBER_BLOCK_FAMILY + 2
comptime SCHED_BLOCK_LRS = MEMBER_BLOCK_FAMILY + 3
comptime SCHED_BLOCK_PEAK = MEMBER_BLOCK_FAMILY + 4
comptime SCHED_BLOCK_WARMUP = MEMBER_BLOCK_FAMILY + 5
comptime SCHED_BLOCK_TOTAL = MEMBER_BLOCK_FAMILY + 6
comptime SCHED_BLOCK_MIN = MEMBER_BLOCK_FAMILY + 7
# lane nn2b2: the attributes Python stores beside the spec (the SCALARS block holds the spec's numbers: peak_lr /
# base_lr / max_lr f0, min_lr / gamma / div_factor f1, final_div_factor f2, pct_start f3, warmup_steps / step_size a,
# total_steps b (warmup three, -1 None) or c (OneCycleLR)); OneCycleLR's anneal_strategy text and three_phase flag
comptime SCHED_BLOCK_ANNEAL = MEMBER_BLOCK_FAMILY + 8
comptime SCHED_BLOCK_THREE_PHASE = MEMBER_BLOCK_FAMILY + 9
comptime SCHED_BLOCK_COUNT = 11

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def schedule_kind_name(kind: Int) -> String:
    if kind == SCHED_KIND_STEP:
        return String("StepLR")
    if kind == SCHED_KIND_EXPONENTIAL:
        return String("ExponentialLR")
    if kind == SCHED_KIND_ONECYCLE:
        return String("OneCycleLR")
    if kind == SCHED_KIND_CONSTANT:
        return String("ConstantWithWarmupLR")  # lane w655 (task O): renamed (torch's ConstantLR is kind 13)
    if kind == SCHED_KIND_CONSTANT_FACTOR:
        return String("ConstantLR")
    if kind == SCHED_KIND_WARMUP_LINEAR:
        return String("WarmupLinearLR")
    if kind == 6:
        return String("MultiStepLR")
    if kind == 7:
        return String("CosineAnnealingLR")
    if kind == 8:
        return String("CosineAnnealingWarmRestarts")
    if kind == 9:
        return String("ReduceLROnPlateau")
    if kind == 10:
        return String("LinearLR")
    if kind == 11:
        return String("PolynomialLR")
    if kind == 12:
        return String("CyclicLR")
    return String("WarmupCosineLR")


def schedule_door_kind(kind: Int) -> Int:
    """The door's schedule code (bindings/optimizer_schedule_native_door.mojo `schedule_kind`: 0 ConstantLR,
    1 WarmupLinearLR, 2 WarmupCosineLR, 3 StepLR, 4 ExponentialLR, 5 OneCycleLR)."""
    if kind == SCHED_KIND_STEP:
        return 3
    if kind == SCHED_KIND_EXPONENTIAL:
        return 4
    if kind == SCHED_KIND_ONECYCLE:
        return 5
    return kind - SCHED_KIND_CONSTANT


# ---------------------------------------------------------------- the state store


struct ScheduleSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var spec: LrSpec
    var three_phase: Bool
    var lr: List[Float64]
    var values: List[Float32]
    var bits: List[Int64]
    var lrs: List[Float64]
    var config_reals: List[Float64]   # [peak_lr, min_lr]
    var config_ints: List[Int64]      # [warmup_steps, total_steps (-1: None)]
    var scalars: List[Float64]
    var anneal: List[UInt8]           # lane nn2b2: OneCycleLR's anneal_strategy, NUL-ended (a TEXT export block)
    var flag: List[UInt8]             # lane nn2b2: three_phase
    var one: List[Float32]            # audit-nn: lr_at / bits_at's one float32 word, kept (was a List per call)

    def __init__(out self):
        self.kind = 0
        self.spec = LrSpec(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
        self.three_phase = False
        self.lr = List[Float64](length=1, fill=0.0)
        self.values = List[Float32]()
        self.bits = List[Int64](length=1, fill=Int64(0))
        self.lrs = List[Float64]()
        self.config_reals = List[Float64](length=2, fill=0.0)
        self.config_ints = List[Int64](length=2, fill=Int64(0))
        self.scalars = List[Float64](length=8, fill=0.0)
        self.anneal = List[UInt8](length=1, fill=UInt8(0))
        # [0] three_phase (the export block's one word), [1] OneCycleLR's cycle_momentum (lane w655; a list, so the
        # slot's layout and the store's version are unchanged)
        self.flag = List[UInt8](length=2, fill=UInt8(0))
        self.one = List[Float32](length=1, fill=Float32(0))


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as ScheduleStore
# / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state is
# freed after the unlock). V3: the store became MemberStoreTable[ScheduleSlot] (generation / live moved from the slot
# to the store's cell); name and version moved together.
comptime _STORE = MemberStore[ScheduleSlot, "MojolearnNnScheduleMemberStoreV3", 3, "NN_SCHEDULE", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[ScheduleSlot, MutUntrackedOrigin]


def _mint(var slot_in: ScheduleSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_in^)


def nn2b_schedule_spec(handle: Int) raises -> LrSpec:
    """The LrSpec of a live schedule state: what a receiver (an optimizer's or a sequence estimator's `lr_schedule`)
    reads ONCE at its construction (docs/plans/C_LIBRARY_NN_SURFACE.md 4.3: a spec value is cloned by its receiver)."""
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(handle))
    if slot[].kind >= SCHED_KIND_SPEC_FIRST:
        # lane w650 (S6): configure's schedules hold no rate table; an optimizer's own schedule refuses them in words
        raise Error("TypeError: " + schedule_kind_name(slot[].kind) + " is a schedule for Sequential.configure; "
            + "lr_schedule takes StepLR, ExponentialLR, OneCycleLR, ConstantWithWarmupLR, WarmupLinearLR or "
            + "WarmupCosineLR")
    if slot[].kind == SCHED_KIND_ONECYCLE and slot[].flag[1] != 0:
        # lane w655 (task O): the receivers step the rate only; torch's default cycles the momentum too
        raise Error("ValueError: OneCycleLR with cycle_momentum=True (PyTorch's default) cycles the momentum, which "
            + "lr_schedule does not: this schedule sets the learning rate only; pass cycle_momentum=False")
    return slot[].spec


def nn2b_schedule_door_kind(handle: Int) raises -> Int:
    """The door's schedule code of a live schedule state (the code `optimizer_schedule_evaluation` takes), read ONCE by
    a receiver beside its spec (lane nn2b2: a sequence optimizer's `lr_schedule`)."""
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(handle))
    return schedule_door_kind(slot[].kind)


# ---------------------------------------------------------------- the words


@fieldwise_init
struct _Words(ImplicitlyCopyable, Movable):
    var address: Int
    var count: Int

    def given(self) -> Bool:
        return self.count > 0

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[k]

    def int_word(self, k: Int, default: Int) -> Int:
        return Int(self.word(k, Float64(default)))


def _options(call: _CallPtr) -> _Words:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return _Words(0, 0)
    return _Words(call[].params, call[].param_count)


def _new(call: _CallPtr) raises:
    """NEW: the door's typed plan of the kind over the schema's words (module note), in `schedule_construct`'s order."""
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: an NN_SCHEDULE member takes its NEW words")
    var w = _Words(call[].params, call[].param_count)
    var kind = w.int_word(0, -1)
    if kind < 0 or kind >= SCHED_KIND_COUNT:
        raise Error("member ABI: unknown NN_SCHEDULE member kind " + String(kind))
    var label = schedule_kind_name(kind) + ": "
    var slot = ScheduleSlot()
    slot.kind = kind
    if kind >= SCHED_KIND_SPEC_FIRST:
        # lane w650 (S6): a schedule of Sequential.configure: its words are its value (read through its handle)
        if kind == SCHED_KIND_CONSTANT_FACTOR:
            # lane w655 (task O): torch's ConstantLR check, in its words (torch 2.11 lr_scheduler.py:815-818)
            var factor = w.word(1, 1.0 / 3.0)
            if factor > 1.0 or factor < 0.0:
                raise Error("ValueError: Constant multiplicative factor expected to be between 0 and 1.")
        call[].state = _mint(slot^)
        return
    var door = schedule_door_kind(kind)
    if kind == SCHED_KIND_STEP or kind == SCHED_KIND_EXPONENTIAL:
        var step = 1 if kind == SCHED_KIND_EXPONENTIAL else w.int_word(2, 0)
        var gamma = w.word(2 if kind == SCHED_KIND_EXPONENTIAL else 3, 0.0)
        slot.spec = optimizer_decay_schedule(door, w.word(1, 0.0), step, gamma, label)
    elif kind == SCHED_KIND_ONECYCLE:
        var code = w.int_word(4, 0)
        var anneal = String("cos") if code == 0 else (String("linear") if code == 1 else String(""))
        # lane w655 (task O): torch's total_steps / epochs / steps_per_epoch rule and words (torch 2.11
        # lr_scheduler.py:2407-2425): [2] total_steps [11] given, [12] epochs [13] given, [14] steps_per_epoch
        # [15] given; [16] last_epoch must be -1
        var total = 0
        if w.word(11, 0.0) != 0.0:
            total = w.int_word(2, 0)
            if total <= 0:
                raise Error("ValueError: Expected positive integer total_steps, but got " + String(total))
        elif w.word(13, 0.0) != 0.0 and w.word(15, 0.0) != 0.0:
            var epochs = w.int_word(12, 0)
            var per = w.int_word(14, 0)
            if epochs <= 0:
                raise Error("ValueError: Expected positive integer epochs, but got " + String(epochs))
            if per <= 0:
                raise Error("ValueError: Expected positive integer steps_per_epoch, but got " + String(per))
            total = epochs * per
        else:
            raise Error("ValueError: You must define either total_steps OR (epochs AND steps_per_epoch)")
        if w.int_word(16, -1) != -1:
            raise Error("ValueError: " + label + "last_epoch must be -1 (the schedule starts at its first step)")
        slot.three_phase = w.word(7, 0.0) != 0.0
        slot.spec = optimizer_cycle_schedule(w.word(1, 0.0), total, w.word(3, 0.3), anneal,
                                             w.word(5, 25.0), w.word(6, 1e4), slot.three_phase)
        # [8] cycle_momentum (torch's default True): kept for the receivers' refusal (`nn2b_schedule_spec`)
        slot.flag[1] = UInt8(1) if w.word(8, 1.0) != 0.0 else UInt8(0)
        # the attributes Python stores as given (anneal_strategy, three_phase): their export blocks' words, once here
        slot.anneal = List[UInt8]()
        var bytes = anneal.as_bytes()
        for j in range(len(bytes)):  # small-loop(the strategy's bytes)
            slot.anneal.append(bytes[j])
        slot.anneal.append(0)
        slot.flag[0] = UInt8(1) if slot.three_phase else UInt8(0)
    else:
        # ConstantWithWarmupLR (was ConstantLR) passes total_steps None and min_lr 0.0 (its Python __init__; lane w655:
        # the schema no longer takes the two)
        var constant = kind == SCHED_KIND_CONSTANT
        var has_total = not constant and w.word(4, 0.0) != 0.0
        var low = 0.0 if constant else w.word(5, 0.0)
        slot.spec = optimizer_warmup_schedule(door, w.word(1, 0.0), low, w.int_word(2, 0),
                                              w.int_word(3, 0) if has_total else -1, has_total)
    call[].state = _mint(slot^)


def _fill(slot: _SlotPtr, first_or_count: Int, series: Bool, dst: F32P) raises:
    var evaluation = optimizer_schedule_evaluation(schedule_door_kind(slot[].kind), slot[].spec, first_or_count,
                                                   series)
    evaluation.fill(dst)


def _missing(slot: _SlotPtr, method: String, name: String) -> Error:
    return Error("TypeError: " + schedule_kind_name(slot[].kind) + "." + method
                 + "() missing 1 required positional argument: '" + name + "'")


def _call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    if slot[].kind >= SCHED_KIND_SPEC_FIRST:
        raise Error("NotImplementedError: " + schedule_kind_name(slot[].kind) + " holds the settings Sequential."
            + "configure trains with; it has no method " + String(query))
    var o = _options(call)
    if query == SCHED_Q_LR_AT or query == SCHED_Q_BITS_AT:
        if not o.given():
            raise _missing(slot, String("lr_at") if query == SCHED_Q_LR_AT else String("bits_at"), "t")
        if len(slot[].one) != 1:
            slot[].one = List[Float32](length=1, fill=Float32(0))
        _fill(slot, o.int_word(0, 1), False, F32P(unsafe_from_address=Int(slot[].one.unsafe_ptr())))
        if query == SCHED_Q_LR_AT:
            slot[].lr[0] = Float64(slot[].one[0])
        else:
            slot[].bits[0] = Int64(Int(bitcast[DType.uint32](slot[].one[0])))
        return
    if query == SCHED_Q_LR_VALUES or query == SCHED_Q_LRS:
        if not o.given():
            raise _missing(slot, String("lr_values") if query == SCHED_Q_LR_VALUES else String("lrs"), "n")
        var n = max(o.int_word(0, 0), 0)
        slot[].values = List[Float32](unsafe_uninit_length=max(n, 1))
        _fill(slot, o.int_word(0, 0), True, F32P(unsafe_from_address=Int(slot[].values.unsafe_ptr())))
        slot[].values.resize(n, Float32(0))
        if query == SCHED_Q_LRS:
            slot[].lrs = List[Float64](capacity=max(n, 1))
            for i in range(n):  # driver-loop: over the n rates (Python's list of floats; once per call)
                slot[].lrs.append(Float64(slot[].values[i]))
        return
    if query == SCHED_Q_CONFIG and slot[].kind >= SCHED_KIND_CONSTANT:
        slot[].config_reals[0] = slot[].spec.f0
        slot[].config_reals[1] = slot[].spec.f1
        slot[].config_ints[0] = Int64(slot[].spec.a)
        slot[].config_ints[1] = Int64(slot[].spec.b)
        return
    member_unsupported(schedule_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= SCHED_BLOCK_COUNT:
            raise Error("member ABI: an NN_SCHEDULE member has " + String(SCHED_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == SCHED_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    if block == SCHED_BLOCK_LR:
        call[].dst = MemberMatrix(Int(slot[].lr.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == SCHED_BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F32)
    elif block == SCHED_BLOCK_BITS:
        call[].dst = MemberMatrix(Int(slot[].bits.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == SCHED_BLOCK_LRS:
        call[].dst = MemberMatrix(Int(slot[].lrs.unsafe_ptr()), 1, len(slot[].lrs), MEMBER_F64)
    elif block == SCHED_BLOCK_PEAK:
        call[].dst = MemberMatrix(Int(slot[].config_reals.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == SCHED_BLOCK_WARMUP:
        call[].dst = MemberMatrix(Int(slot[].config_ints.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == SCHED_BLOCK_TOTAL:
        call[].dst = MemberMatrix(Int(slot[].config_ints.unsafe_ptr()) + 8, 1, 1, MEMBER_I64)
    elif block == SCHED_BLOCK_MIN:
        call[].dst = MemberMatrix(Int(slot[].config_reals.unsafe_ptr()) + 8, 1, 1, MEMBER_F64)
    elif block == SCHED_BLOCK_ANNEAL:
        call[].dst = MemberMatrix(Int(slot[].anneal.unsafe_ptr()), 1, len(slot[].anneal), 5)  # SCHEMA_DTYPE_TEXT
    elif block == SCHED_BLOCK_THREE_PHASE:
        call[].dst = MemberMatrix(Int(slot[].flag.unsafe_ptr()), 1, 1, 4)  # MEMBER_U8
    elif block == MEMBER_BLOCK_SCALARS:
        var s = slot[].spec
        slot[].scalars[0] = Float64(s.kind)
        slot[].scalars[1] = Float64(s.a)
        slot[].scalars[2] = Float64(s.b)
        slot[].scalars[3] = Float64(s.c)
        slot[].scalars[4] = s.f0
        slot[].scalars[5] = s.f1
        slot[].scalars[6] = s.f2
        slot[].scalars[7] = s.f3
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 8, MEMBER_F64)
    else:
        raise Error("member ABI: an NN_SCHEDULE member has no block " + String(block))
    call[].block = block
    call[].out_cols = SCHED_BLOCK_COUNT


def _schedule_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: an NN_SCHEDULE member's outputs are data-sized: call the "
                    + "method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(schedule_kind_name(slot[].kind), operation)
    _call(slot, call, call[].block)
    return 0


def schedule_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NN_SCHEDULE family (schema `MEMBER_ABI`)."""
    try:
        var word = _schedule_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
