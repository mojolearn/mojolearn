# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN_SCHEDULE FAMILY (67) AS A MEMBER: torch.optim.lr_scheduler's schedules in PyTorch's form (lane w662,
2026-12-23; task O of docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md; the member of lane NN2b OPTIM-FN, 2026-12-07,
rewritten): a schedule TAKES ITS OPTIMIZER FIRST and HOLDS it (`StepLR(optimizer, step_size, gamma=0.1,
last_epoch=-1)`), its construction performs torch's initial step, `step()` advances `last_epoch` and writes each
parameter group's "lr" (and with cycle_momentum its momentum word) into the optimizer, `get_last_lr()` answers the
groups' rates, `state_dict()` / `load_state_dict()` carry its counters and settings.

THE OPTIMIZER. Word 40 .. 44 of every kind's NEW words (core/schema/nn_schedule.json "optimizer": an estimator of
NN_OPTIM, "fitted": "keep", packed {"state_words": 40}: [40] given, [41, 42] its member state word, [43, 44] its C
handle). The schedule reads and writes the optimizer ONLY through training/optim_rates.mojo (one member call of the
optimizer's own entry; this module never imports training/optim_member.mojo: the import cycle the two had is cut).
LIFETIME: the C core keeps the optimizer's state while the schedule lives ("keep": its caller's free is deferred to the
schedule's release, core/member_state_table.mojo `member_state_keep`); an optimizer its caller has freed is refused at
the schedule's next read or write in words ("the optimizer this schedule steps has been freed"), never read.

ONE BODY. The rate of a schedule at its epoch is the fit's own body, here as in Sequential.configure's fit
(autograd/model.mojo `model_epoch_lr` / `epoch_lr`, autograd/nn_optim.mojo `nn_epoch_lr`, `nn_step_spec` over
sequence/lr_table.mojo, `nn_cyclic_rate`, `nn_plateau_better` / `nn_plateau_lr`), with the same words the fit gets
(`_settings`: the fit's code and its eight argument words, as autograd/sequential_compile_admit.mojo builds them from
the same NEW words), from each group's base rate (torch's `initial_lr`; OneCycleLR's max_lr / div_factor, CyclicLR's
base_lr):
  StepLR, ExponentialLR, MultiStepLR       epoch_lr (SCHED_STEP, SCHED_EXPONENTIAL; MultiStepLR at the milestones
                                           passed)
  CosineAnnealingLR, ...WarmRestarts,      nn_epoch_lr (NN_SCHED_COSINE, _WARM_RESTARTS, _LINEAR, _POLYNOMIAL,
  LinearLR, PolynomialLR, ConstantLR       _CONSTANT_FACTOR)
  OneCycleLR, WarmupLinearLR,              the table spec nn_step_spec (lr_table) at one-based step last_epoch + 1
  WarmupCosineLR, ConstantWithWarmupLR     (ConstantWithWarmupLR: lr_table's constant-after-warmup spec, kind 0)
  CyclicLR                                 nn_cyclic_rate at iteration last_epoch
  ReduceLROnPlateau                        nn_plateau_better / nn_plateau_lr on the groups' current rates
  SequentialLR, ChainedScheduler           compositions of the schedules they hold (no Python): SequentialLR the
                                           schedule of its milestone at epoch last_epoch - milestone (torch's
                                           `step(0)` at a milestone); ChainedScheduler each base rate times every
                                           held schedule's factor (its rate over its base) at its own epoch. A held
                                           schedule keeps its own count, last rate and momentum cycle as if stepped
                                           alone (`_held_step`)
  LambdaLR, MultiplicativeLR               refused in words: lr_lambda is a Python function the core cannot call
`step()` without an epoch of StepLR, MultiStepLR, ExponentialLR, ConstantLR, LinearLR and PolynomialLR is torch's
recursive `get_lr` over each group's CURRENT rate, float64 (`_recursive_lr`, audit lane w676): a rate set between
steps is carried on, as torch's; the table above is their closed form (step(epoch), lr_at, lr_values, the fit).
torch's cycled momentum (OneCycleLR, CyclicLR with cycle_momentum=True, torch's default) is lr_table's
`onecycle_momentum` and nn_cyclic_value over [max_momentum, base_momentum], written into the optimizer's "momentum"
(SGD, RMSprop: audit lane w676) or "betas"[0] (Adam, AdamW) word, which their step reads at every step
(training/optim_member.mojo `_group_momentum_set`). The other sequence optimizers' step carries beta1's powers across
steps, so a cycled momentum is refused for them in words (training/optim_member.mojo `_rates`).

KINDS (NEW word 0): 0 StepLR 1 ExponentialLR 2 OneCycleLR 3 ConstantWithWarmupLR 4 WarmupLinearLR 5 WarmupCosineLR
  6 MultiStepLR 7 CosineAnnealingLR 8 CosineAnnealingWarmRestarts 9 ReduceLROnPlateau 10 LinearLR 11 PolynomialLR
  12 CyclicLR 13 ConstantLR 14 SequentialLR 15 ChainedScheduler 16 LambdaLR 17 MultiplicativeLR.
NEW WORDS (core/schema/nn_schedule.json packs them; Sequential.configure's `_schedule_into` reads 0 .. 16 and 40 .. 44):
  StepLR [2] step_size [3] gamma [4] last_epoch      ExponentialLR [2] gamma [3] last_epoch
  OneCycleLR [1] max_lr [2] total_steps [3] pct_start [4] anneal_strategy (0 'cos', 1 'linear') [5] div_factor
             [6] final_div_factor [7] three_phase [8] cycle_momentum [9] base_momentum [10] max_momentum
             [11] total_steps given [12] epochs [13] given [14] steps_per_epoch [15] given [16] last_epoch
  ConstantWithWarmupLR [2] warmup_steps [3] last_epoch
  WarmupLinearLR, WarmupCosineLR [2] warmup_steps [3] total_steps [4] total_steps given [5] min_lr [6] last_epoch
  MultiStepLR [1] the milestone count [2 .. 9] the first eight milestones [10] gamma [11] last_epoch [45 ..] the
             milestones past the eighth (training/schedule_spec_words.mojo `schedule_milestone_word`)
  CosineAnnealingLR [1] T_max [2] eta_min [3] last_epoch
  CosineAnnealingWarmRestarts [1] T_0 [2] T_mult [3] eta_min [4] last_epoch
  ReduceLROnPlateau [1] mode (0 'min', 1 'max') [2] factor [3] patience [4] threshold [5] threshold_mode (0 'rel',
             1 'abs') [6] cooldown [7] min_lr [8] eps
  LinearLR [1] start_factor [2] end_factor [3] total_iters [4] last_epoch
  PolynomialLR [1] total_iters [2] power [3] last_epoch
  CyclicLR [1] base_lr [2] given [3] max_lr [4] given [5] step_size_up [6] step_size_down [7] given [8] mode
             (0 'triangular', 1 'triangular2', 2 'exp_range') [9] gamma [10] scale_mode [11] cycle_momentum
             [12] base_momentum [13] max_momentum [14] last_epoch
  ConstantLR [1] factor [2] total_iters [3] last_epoch
  SequentialLR [1] the milestone count [2 .. 9] the milestones [10] last_epoch [12] the schedule count [13 ..] their
             C handles (low32, high32 each)
  ChainedScheduler [12] the schedule count [13 ..] their C handles; the optimizer word 40 optional
  LambdaLR, MultiplicativeLR [10] last_epoch (refused at NEW)
METHODS. TRANSFORM (X-less, flags = query + 1, outputs in export blocks): 0 lr_at(t), 1 lr_values(n), 2 bits_at(t),
  3 lrs(n) (the closed-form rates of one-based steps from the first group's base rate: lr_at(t) is the rate of epoch
  t - 1), 6 get_last_lr(), 9 get_lr() (`_get_lr`: torch's at the present epoch from the present rates, written nowhere;
  the three without one of their own in torch, 9, 14 and 15, refuse it: core/refused_methods.mojo). PREDICT admit
  (finals in call.values, RESULT fields): 5 step(epoch=None) (ReduceLROnPlateau step(metrics, epoch=None)), 7 state_dict(), 8 load_state_dict(state_dict).

CARE. Nothing here runs inside a training step: a training step reads the optimizer's lr word as it always did (the
torch trio's `hyper.lr`, the sequence optimizers' `lr`), and Sequential.configure reads this schedule's NEW words once
per configure (`_schedule_into`). A standalone `scheduler.step()` costs one closed-form evaluation and one write per
parameter group (one member call of the optimizer for all groups; ReduceLROnPlateau also one read of the groups'
current rates, as torch's `_reduce_lr` reads them); its lists are the slot's, kept (no allocation after construction).

SECOND BINARY: compiled into the C library only; its store is the process slot `MojolearnNnScheduleMemberStoreV5`
(core/member_store.mojo; V4: the slot holds its optimizer's rates, counters and settings, lane w662).
"""
from std.memory import bitcast
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM,
    MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, member_call_from_spans,
    member_unsupported, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE,
)
from core.member_dtypes import MEMBER_F64, MEMBER_I64, MEMBER_F32, MEMBER_U8
# lane w776: a schedule's place handed to a save and taken back from it
from core.member_walk import walk_row_f64, walk_take_f64
from core.saved_parts import MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_damaged
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE, SCHEMA_VALUE_DICT,
)
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_NN_SCHEDULE
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.result_array import ResultArray, ResultNesting
from checks.numerics import identical_mul64, identical_pow64  # audit lane w676: `_recursive_lr`'s float64 words
from sequence.lr_table import LrSpec, F32P, lr_spec_fill, onecycle_momentum
from training.optimizer_schedule_plan import (
    optimizer_warmup_schedule, optimizer_cycle_schedule, optimizer_schedule_refusal,
)
from training.schedule_spec_words import schedule_milestone_word, schedule_milestones_rising, schedule_milestones_sort
from training.optim_rates import (
    OptimRates, optim_rates_read, optim_rates_write, RATES_MOMENTUM_NONE, optim_rates_live, RATES_PER_GROUP,
)
from core.schedule_words import (
    SCHEDULE_BASE_LRS_AT, SCHEDULE_Q_LOAD_STATE_DICT, SCHEDULE_PARAM_NAMES_AT, SCHEDULE_PARAM_WORDS_AT,
)
from core.abi.abi_archive import MEMBER_IMPORT_SET
from core.member_schema_types import SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS
from core.saved_parts import saved_texts, saved_row_u8
from autograd.epoch_schedule import epoch_lr, SCHED_STEP, SCHED_EXPONENTIAL
from autograd.nn_optim import (
    NN_SCHED_ARGS, NN_SCHED_MULTI_STEP, NN_SCHED_COSINE, NN_SCHED_WARM_RESTARTS, NN_SCHED_LINEAR_WARMUP,
    NN_SCHED_ONE_CYCLE, NN_SCHED_PLATEAU, NN_SCHED_LINEAR, NN_SCHED_CONSTANT_FACTOR, NN_SCHED_POLYNOMIAL,
    NN_SCHED_CYCLIC, NN_SCHED_WARMUP_COSINE, nn_epoch_lr, nn_multi_step_count, nn_step_spec, nn_cyclic_rate,
    nn_cyclic_value, nn_plateau_better, nn_plateau_lr, nn_cosine_rate64,
)

# ---- kinds (NEW word 0)
comptime SCHED_KIND_STEP = 0
comptime SCHED_KIND_EXPONENTIAL = 1
comptime SCHED_KIND_ONECYCLE = 2
comptime SCHED_KIND_CONSTANT = 3          # ConstantWithWarmupLR (lane w655: was ConstantLR)
comptime SCHED_KIND_WARMUP_LINEAR = 4
comptime SCHED_KIND_WARMUP_COSINE = 5
comptime SCHED_KIND_MULTI_STEP = 6
comptime SCHED_KIND_COSINE = 7
comptime SCHED_KIND_WARM_RESTARTS = 8
comptime SCHED_KIND_PLATEAU = 9
comptime SCHED_KIND_LINEAR = 10
comptime SCHED_KIND_POLYNOMIAL = 11
comptime SCHED_KIND_CYCLIC = 12
comptime SCHED_KIND_CONSTANT_FACTOR = 13  # torch's ConstantLR (lane w655)
comptime SCHED_KIND_SEQUENTIAL = 14
comptime SCHED_KIND_CHAINED = 15
comptime SCHED_KIND_LAMBDA = 16
comptime SCHED_KIND_MULTIPLICATIVE = 17
comptime SCHED_KIND_COUNT = 18

#: the optimizer's "state_words" pack (every kind)
comptime _W_OPT = 40
#: the compositions' held schedules: an ESTIMATOR_LIST "state_words" pack (count, then low32 / high32 per C handle)
comptime _W_CHILDREN = 12
comptime _MAX_CHILDREN = 8
#: ConstantWithWarmupLR's code: lr_table's constant-after-warmup spec (no fit code: configure serves warmup 0 only)
comptime _CODE_CONSTANT_WARMUP = -2
comptime _CODE_COMPOSITION = -3

# ---- queries
comptime SCHED_Q_LR_AT = 0
comptime SCHED_Q_LR_VALUES = 1
comptime SCHED_Q_BITS_AT = 2
comptime SCHED_Q_LRS = 3
# TOMBSTONE: query 4, config() (the warmup three's settings dict; not an experiment) deleted 2026-12-23 by lane w662
# (task O) with from_config: a schedule's base rate is its optimizer's now; code recoverable at 39dcd3ae75
# (docs/TOMBSTONES.md "The schedules' own base rates, config() and from_config").
comptime SCHED_Q_STEP = 5
comptime SCHED_Q_GET_LAST_LR = 6
comptime SCHED_Q_STATE_DICT = 7
comptime SCHED_Q_LOAD_STATE_DICT = SCHEDULE_Q_LOAD_STATE_DICT
comptime SCHED_Q_GET_LR = 9

# ---- export blocks
comptime SCHED_BLOCK_LR = MEMBER_BLOCK_FAMILY
comptime SCHED_BLOCK_VALUES = MEMBER_BLOCK_FAMILY + 1
comptime SCHED_BLOCK_BITS = MEMBER_BLOCK_FAMILY + 2
comptime SCHED_BLOCK_LRS = MEMBER_BLOCK_FAMILY + 3
# (FAMILY + 4 .. + 7: config()'s words, removed by lane w662 with it; the numbers stay unused)
comptime SCHED_BLOCK_ANNEAL = MEMBER_BLOCK_FAMILY + 8
comptime SCHED_BLOCK_THREE_PHASE = MEMBER_BLOCK_FAMILY + 9
comptime SCHED_BLOCK_LAST_LR = MEMBER_BLOCK_FAMILY + 10    # get_last_lr() (float64 [groups])
comptime SCHED_BLOCK_BASE_LRS = MEMBER_BLOCK_FAMILY + SCHEDULE_BASE_LRS_AT    # base_lrs (FAMILY + 11, float64 [groups])
comptime SCHED_BLOCK_LAST_EPOCH = MEMBER_BLOCK_FAMILY + 12  # last_epoch (int64)
comptime SCHED_BLOCK_OPTIMIZER = MEMBER_BLOCK_FAMILY + 13   # optimizer (int64 C handle)
comptime SCHED_BLOCK_COUNT = 15
# (not of the walk above: asked by name, the names first, by the state operations after a load_state_dict)
comptime SCHED_BLOCK_PARAMS = MEMBER_BLOCK_FAMILY + SCHEDULE_PARAM_NAMES_AT
comptime SCHED_BLOCK_PARAM_WORDS = MEMBER_BLOCK_FAMILY + SCHEDULE_PARAM_WORDS_AT

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _RESULTS = MutPointer[List[ResultArray], MutUntrackedOrigin]


@always_inline
def _inf() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


def schedule_kind_name(kind: Int) -> String:
    if kind == SCHED_KIND_STEP:
        return String("StepLR")
    if kind == SCHED_KIND_EXPONENTIAL:
        return String("ExponentialLR")
    if kind == SCHED_KIND_ONECYCLE:
        return String("OneCycleLR")
    if kind == SCHED_KIND_CONSTANT:
        return String("ConstantWithWarmupLR")
    if kind == SCHED_KIND_WARMUP_LINEAR:
        return String("WarmupLinearLR")
    if kind == SCHED_KIND_WARMUP_COSINE:
        return String("WarmupCosineLR")
    if kind == SCHED_KIND_MULTI_STEP:
        return String("MultiStepLR")
    if kind == SCHED_KIND_COSINE:
        return String("CosineAnnealingLR")
    if kind == SCHED_KIND_WARM_RESTARTS:
        return String("CosineAnnealingWarmRestarts")
    if kind == SCHED_KIND_PLATEAU:
        return String("ReduceLROnPlateau")
    if kind == SCHED_KIND_LINEAR:
        return String("LinearLR")
    if kind == SCHED_KIND_POLYNOMIAL:
        return String("PolynomialLR")
    if kind == SCHED_KIND_CYCLIC:
        return String("CyclicLR")
    if kind == SCHED_KIND_CONSTANT_FACTOR:
        return String("ConstantLR")
    if kind == SCHED_KIND_SEQUENTIAL:
        return String("SequentialLR")
    if kind == SCHED_KIND_CHAINED:
        return String("ChainedScheduler")
    if kind == SCHED_KIND_LAMBDA:
        return String("LambdaLR")
    return String("MultiplicativeLR")


# TOMBSTONE: `schedule_door_kind`, `nn2b_schedule_spec` and `nn2b_schedule_door_kind` (a schedule's spec read by an
# optimizer's `lr_schedule`; not an experiment) deleted 2026-12-23 by lane w662 (task O) with the option; code
# recoverable at 39dcd3ae75 (docs/TOMBSTONES.md "The optimizers' lr_schedule option").


# ---------------------------------------------------------------- the state store


struct ScheduleSlot(Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo)
    var kind: Int
    var code: Int                 # the fit's schedule code (module note ONE BODY)
    var args: List[Float64]       # the fit's eight argument words
    var margs: List[Float64]      # CyclicLR's momentum words: args with max_lr -> base_momentum
    var step_size: Int            # StepLR (1 for ExponentialLR)
    var gamma: Float64            # StepLR / ExponentialLR / MultiStepLR
    var total: Int                # OneCycleLR's total_steps
    var max_lr: Float64           # OneCycleLR's max_lr
    var three_phase: Bool
    var cycle: Bool               # cycle_momentum (OneCycleLR, CyclicLR)
    var base_m: Float64
    var max_m: Float64
    var mode_max: Bool            # ReduceLROnPlateau mode 'max'
    var mode_abs: Bool            # ReduceLROnPlateau threshold_mode 'abs'
    var mins: List[Float64]       # ReduceLROnPlateau: torch's min_lrs, each group's lowest rate (min_lr as constructed)
    var best: Float64
    var bad: Int
    var cool: Int
    var milestones: List[Int]     # SequentialLR
    var children: List[Int]       # SequentialLR / ChainedScheduler: the held schedules' C handles
    var opt: OptimRates           # the optimizer (its C handle) and its groups' rate words (kept)
    var base_lrs: List[Float64]   # torch's base_lrs: each group's initial_lr
    var specs: List[LrSpec]       # the table kinds' spec of each group
    var last_lr: List[Float64]    # get_last_lr()
    var last_epoch: Int
    var step_count: Int           # torch's _step_count
    # kept outputs
    var lr: List[Float64]
    var values: List[Float32]
    var bits: List[Int64]
    var lrs: List[Float64]
    var scalars: List[Float64]
    var anneal: List[UInt8]       # OneCycleLR's anneal_strategy, NUL-ended (a TEXT export block)
    var flag: List[UInt8]         # three_phase
    var one: List[Float32]        # one table value (kept: the step's fill target)
    var w_i64: List[Int64]
    var param_names: List[UInt8]  # `_params_out`'s names, each NUL-ended (empty until a load_state_dict)

    def __init__(out self):
        self.kind = 0
        self.code = 0
        self.args = List[Float64](length=NN_SCHED_ARGS, fill=0.0)
        self.margs = List[Float64]()
        self.step_size = 1
        self.gamma = 0.1
        self.total = 0
        self.three_phase = False
        self.cycle = False
        self.base_m = 0.0
        self.max_m = 0.0
        self.mode_max = False
        self.mode_abs = False
        self.mins = List[Float64]()
        self.max_lr = 0.0
        self.best = _inf()
        self.bad = 0
        self.cool = 0
        self.milestones = List[Int]()
        self.children = List[Int]()
        self.opt = OptimRates()
        self.base_lrs = List[Float64]()
        self.specs = List[LrSpec]()
        self.last_lr = List[Float64]()
        self.last_epoch = -1
        self.step_count = 0
        self.lr = List[Float64](length=1, fill=0.0)
        self.values = List[Float32]()
        self.bits = List[Int64](length=1, fill=Int64(0))
        self.lrs = List[Float64]()
        self.scalars = List[Float64](length=8, fill=0.0)
        self.anneal = List[UInt8](length=1, fill=UInt8(0))
        self.flag = List[UInt8](length=1, fill=UInt8(0))
        self.one = List[Float32](length=1, fill=Float32(0))
        self.w_i64 = List[Int64](length=1, fill=Int64(0))
        self.param_names = List[UInt8]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo. V4 (lane w662): the slot holds the optimizer's
# rate words, the counters and the fit's settings (Movable only: OptimRates is not copyable); V3 shipped in 0.9.1.
comptime _STORE = MemberStore[ScheduleSlot, "MojolearnNnScheduleMemberStoreV5", 5, "NN_SCHEDULE", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[ScheduleSlot, MutUntrackedOrigin]


def _mint(var slot_in: ScheduleSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_in^)


def _live(handle: Int) -> Bool:
    """True when `handle` is still a live state (False: its caller freed it; a holder's "keep" defers its free)."""
    try:
        _ = member_state_find(handle)
        return True
    except:
        return False


def _held(handle: Int, owner: String) raises -> _SlotPtr:
    """The slot of a schedule a composition holds, by its C handle; a schedule its caller freed is refused in words."""
    if not _live(handle):
        raise Error("ValueError: mojolearn." + owner + ": a schedule it steps has been freed")
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_NN_SCHEDULE:
        raise Error("TypeError: mojolearn." + owner + ": schedulers must be learning-rate schedules of mojolearn.optim")
    return _SlotPtr(unsafe_from_address=_STORE.lookup(entry[].state))


# ---------------------------------------------------------------- the words


from core.member_call_words import member_option_span, member_word


@fieldwise_init
struct _Words(ImplicitlyCopyable, Movable):
    var address: Int
    var count: Int

    def given(self) -> Bool:
        return self.count > 0

    def word(self, k: Int, default: Float64) -> Float64:
        return member_word(self.address, self.count, k, default)

    def int_word(self, k: Int, default: Int) -> Int:
        return Int(self.word(k, Float64(default)))

    def handle(self, k: Int) -> Int:
        """The C handle of a "state_words" pack at k (0: None): words k + 3, k + 4."""
        if self.word(k, 0.0) == 0.0:
            return 0
        return self.int_word(k + 3, 0) + (self.int_word(k + 4, 0) << 32)


def _options(call: _CallPtr) -> _Words:
    var span = member_option_span(call)
    return _Words(span[0], span[1])


struct _Vals(ImplicitlyCopyable, Movable):
    """An admit method's FINALS (core/member_abi.mojo `values`), in schema order."""
    var at: Int
    var n: Int

    def __init__(out self, at: Int, n: Int):
        self.at = at
        self.n = n

    def kind(self, k: Int) -> Int:
        if k < 0 or k >= self.n or self.at == 0:
            return SCHEMA_VALUE_NONE
        return _VP(unsafe_from_address=self.at)[unsafe_offset=k].kind

    def nil(self, k: Int) -> Bool:
        return self.kind(k) == SCHEMA_VALUE_NONE

    def real(self, k: Int, what: String) raises -> Float64:
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
            return _VP(unsafe_from_address=self.at)[unsafe_offset=k].number
        raise Error("TypeError: " + what + " must be a real number")

    def integer(self, k: Int, what: String) raises -> Int:
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            return Int(_VP(unsafe_from_address=self.at)[unsafe_offset=k].integer)
        raise Error("TypeError: " + what + " must be an integer")

    def dict_number(self, k: Int, key: String, mut found: Bool) -> Float64:
        found = False
        if self.kind(k) != SCHEMA_VALUE_DICT:
            return 0.0
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        for j in range(len(v.keys)):  # small-loop(the state dict's numeric leaves, once per load)
            if v.keys[j] == key:
                found = True
                return v.numbers[j]
        return 0.0


# ---------------------------------------------------------------- construction


def _first_epoch(mut slot: ScheduleSlot, w: _Words, k: Int, label: String) raises:
    """torch's last_epoch (word k): the epoch the schedule stands after, -1 for a schedule that starts. Kept in the slot,
    from which the initial step advances (`_initial`, which needs every group's initial_lr for a value other than -1)."""
    var epoch = w.int_word(k, -1)
    if epoch < -1:
        raise Error("ValueError: " + label + "last_epoch must be -1 (the schedule starts) or the epoch it goes on from, "
            + "got " + String(epoch))
    slot.last_epoch = epoch


def _t_max_admit(t: Float64) raises:
    """CosineAnnealingLR's T_max: any finite number but 0 (torch 2.11 lr_scheduler.py CosineAnnealingLR checks nothing and
    divides by it, so 0 is its ZeroDivisionError). Once per construction or load."""
    if t == 0.0 or not (abs(t) <= 1.7976931348623157e308):
        raise Error("ValueError: CosineAnnealingLR: T_max must be a finite number other than 0")


def _settings(mut slot: ScheduleSlot, w: _Words, label: String) raises:
    """The fit's code and argument words of the kind (module note ONE BODY), with torch's construction checks."""
    var kind = slot.kind
    if kind == SCHED_KIND_STEP:
        slot.code = SCHED_STEP
        slot.step_size = w.int_word(2, 0)
        slot.gamma = w.word(3, 0.1)
        if slot.step_size < 1:
            raise Error("ValueError: StepLR: step_size must be >= 1")
        _first_epoch(slot, w, 4, label)
    elif kind == SCHED_KIND_EXPONENTIAL:
        slot.code = SCHED_EXPONENTIAL
        slot.step_size = 1
        slot.gamma = w.word(2, 0.0)
        _first_epoch(slot, w, 3, label)
    elif kind == SCHED_KIND_ONECYCLE:
        # torch's total_steps / epochs / steps_per_epoch rule and words (torch 2.11 lr_scheduler.py:2407-2425)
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
        _first_epoch(slot, w, 16, label)
        var code = w.int_word(4, 0)
        var anneal = String("cos") if code == 0 else (String("linear") if code == 1 else String(""))
        slot.three_phase = w.word(7, 0.0) != 0.0
        # the construction's checks (training/optimizer_schedule_plan.mojo, their words)
        _ = optimizer_cycle_schedule(w.word(1, 0.0), total, w.word(3, 0.3), anneal, w.word(5, 25.0), w.word(6, 1e4),
                                     slot.three_phase)
        slot.code = NN_SCHED_ONE_CYCLE
        slot.total = total
        slot.max_lr = w.word(1, 0.0)
        slot.args[0] = Float64(total)
        slot.args[1] = w.word(3, 0.3)
        slot.args[2] = w.word(5, 25.0)
        slot.args[3] = w.word(6, 1e4)
        slot.args[4] = 1.0 if code == 1 else 0.0
        slot.args[5] = 1.0 if slot.three_phase else 0.0
        slot.cycle = w.word(8, 1.0) != 0.0
        slot.base_m = w.word(9, 0.85)
        slot.max_m = w.word(10, 0.95)
        slot.anneal = List[UInt8]()
        var bytes = anneal.as_bytes()
        for j in range(len(bytes)):  # small-loop(the strategy's bytes)
            slot.anneal.append(bytes[j])
        slot.anneal.append(0)
        slot.flag[0] = UInt8(1) if slot.three_phase else UInt8(0)
    elif kind == SCHED_KIND_CONSTANT:
        slot.code = _CODE_CONSTANT_WARMUP
        slot.args[0] = Float64(w.int_word(2, 0))
        if slot.args[0] < 0.0:
            raise Error("ValueError: warmup_steps must be >= 0")
        _first_epoch(slot, w, 3, label)
    elif kind == SCHED_KIND_WARMUP_LINEAR or kind == SCHED_KIND_WARMUP_COSINE:
        var has_total = w.word(4, 0.0) != 0.0
        var warmup = w.int_word(2, 0)
        var total = w.int_word(3, 0) if has_total else -1
        var low = w.word(5, 0.0)
        # the construction's checks over a unit rate (the base rates are the optimizer's, checked at the initial step)
        _ = optimizer_warmup_schedule(kind - SCHED_KIND_CONSTANT, 1.0, low, warmup, total, has_total)
        slot.code = NN_SCHED_LINEAR_WARMUP if kind == SCHED_KIND_WARMUP_LINEAR else NN_SCHED_WARMUP_COSINE
        slot.args[0] = Float64(warmup)
        slot.args[1] = Float64(total)
        slot.args[2] = low
        _first_epoch(slot, w, 6, label)
    elif kind == SCHED_KIND_MULTI_STEP:
        slot.code = NN_SCHED_MULTI_STEP
        # torch's Counter keys, one word each, the list sized by their count (no milestone: an empty list)
        slot.args.clear()
        for k in range(w.int_word(1, 0)):  # small-loop(the milestones, once per construction)
            slot.args.append(w.word(schedule_milestone_word(k), 0.0))
        slot.gamma = w.word(10, 0.1)
        _first_epoch(slot, w, 11, label)
    elif kind == SCHED_KIND_COSINE:
        slot.code = NN_SCHED_COSINE
        slot.args[0] = w.word(1, 0.0)
        slot.args[1] = w.word(2, 0.0)
        _t_max_admit(slot.args[0])
        _first_epoch(slot, w, 3, label)
    elif kind == SCHED_KIND_WARM_RESTARTS:
        slot.code = NN_SCHED_WARM_RESTARTS
        var t0 = w.word(1, 0.0)
        var mult = w.word(2, 1.0)
        # torch 2.11 lr_scheduler.py CosineAnnealingWarmRestarts.__init__'s words
        if t0 <= 0.0 or Float64(Int(t0)) != t0:
            raise Error("ValueError: Expected positive integer T_0, but got " + String(t0))
        if mult < 1.0 or Float64(Int(mult)) != mult:
            raise Error("ValueError: Expected integer T_mult >= 1, but got " + String(mult))
        slot.args[0] = t0
        slot.args[1] = w.word(3, 0.0)
        slot.args[2] = mult
        _first_epoch(slot, w, 4, label)
    elif kind == SCHED_KIND_PLATEAU:
        slot.code = NN_SCHED_PLATEAU
        var factor = w.word(2, 0.1)
        if factor >= 1.0:
            raise Error("ValueError: Factor should be < 1.0.")  # torch's words
        slot.mode_max = w.int_word(1, 0) == 1
        slot.mode_abs = w.int_word(5, 0) == 1
        slot.args[0] = factor
        slot.args[1] = w.word(3, 10.0)
        slot.args[2] = w.word(4, 1e-4)
        slot.args[3] = w.word(6, 0.0)
        slot.args[4] = w.word(7, 0.0)
        slot.args[5] = w.word(8, 1e-8)
        slot.best = -_inf() if slot.mode_max else _inf()  # torch's mode_worse
    elif kind == SCHED_KIND_LINEAR:
        slot.code = NN_SCHED_LINEAR
        var start = w.word(1, 1.0 / 3.0)
        var end = w.word(2, 1.0)
        # torch 2.11 lr_scheduler.py LinearLR.__init__'s words
        if start > 1.0 or start <= 0.0:
            raise Error("ValueError: Starting multiplicative factor expected to be greater than 0 and less or "
                + "equal to 1.")
        if end > 1.0 or end < 0.0:
            raise Error("ValueError: Ending multiplicative factor expected to be between 0 and 1.")
        slot.args[0] = start
        slot.args[1] = end
        slot.args[2] = w.word(3, 5.0)
        if slot.args[2] < 1.0:
            raise Error("ValueError: LinearLR: total_iters must be >= 1")
        _first_epoch(slot, w, 4, label)
    elif kind == SCHED_KIND_POLYNOMIAL:
        slot.code = NN_SCHED_POLYNOMIAL
        slot.args[0] = w.word(1, 5.0)
        slot.args[1] = w.word(2, 1.0)
        if slot.args[0] < 1.0:
            raise Error("ValueError: PolynomialLR: total_iters must be >= 1")
        _first_epoch(slot, w, 3, label)
    elif kind == SCHED_KIND_CYCLIC:
        slot.code = NN_SCHED_CYCLIC
        if w.word(4, 0.0) == 0.0:
            raise Error("TypeError: CyclicLR.__init__() missing 1 required positional argument: 'max_lr'")
        var mode = w.int_word(8, 0)
        slot.args[0] = w.word(1, 0.0) if w.word(2, 0.0) != 0.0 else -1.0
        if w.word(2, 0.0) != 0.0 and slot.args[0] < 0.0:
            raise Error("ValueError: base_lr must be >= 0")
        slot.args[1] = w.word(3, 0.0)
        slot.args[2] = w.word(5, 2000.0)
        slot.args[3] = w.word(6, 0.0) if w.word(7, 0.0) != 0.0 else slot.args[2]
        if slot.args[2] + slot.args[3] <= 0.0:
            raise Error("ValueError: CyclicLR: step_size_up + step_size_down must be > 0")
        slot.args[4] = Float64(mode)
        slot.args[5] = w.word(9, 1.0)
        slot.cycle = w.word(11, 1.0) != 0.0
        slot.base_m = w.word(12, 0.8)
        slot.max_m = w.word(13, 0.9)
        # the momentum words: nn_cyclic_value over [max_momentum, base_momentum] is torch's max_m - (max_m - base_m)
        # scale f (its base is max_momentum, its "max_lr" word base_momentum)
        slot.margs = slot.args.copy()
        slot.margs[1] = slot.base_m
        _first_epoch(slot, w, 14, label)
    elif kind == SCHED_KIND_CONSTANT_FACTOR:
        slot.code = NN_SCHED_CONSTANT_FACTOR
        var factor = w.word(1, 1.0 / 3.0)
        if factor > 1.0 or factor < 0.0:
            raise Error("ValueError: Constant multiplicative factor expected to be between 0 and 1.")
        slot.args[0] = factor
        slot.args[1] = w.word(2, 5.0)
        _first_epoch(slot, w, 3, label)
    elif kind == SCHED_KIND_SEQUENTIAL:
        slot.code = _CODE_COMPOSITION
        var count = w.int_word(1, 0)
        for k in range(count):  # small-loop(1 .. 8 milestones, once per construction)
            slot.milestones.append(w.int_word(2 + k, 0))
        if len(slot.milestones) != len(slot.children) - 1:
            # torch 2.11 lr_scheduler.py SequentialLR.__init__'s words
            raise Error("ValueError: Sequential Schedulers expects number of schedulers provided to be one more than "
                + "the number of milestone points, but got number of schedulers " + String(len(slot.children))
                + " and the number of milestones to be equal to " + String(len(slot.milestones)))
        _first_epoch(slot, w, 10, label)
    else:
        slot.code = _CODE_COMPOSITION  # ChainedScheduler


def _children(mut slot: ScheduleSlot, w: _Words, name: String) raises:
    """A composition's held schedules (words 12 ..): each a closed-form schedule (not ReduceLROnPlateau, not another
    composition) over the composition's optimizer, in torch's words."""
    var count = w.int_word(_W_CHILDREN, 0)
    if count < 1:
        raise Error("ValueError: " + name + " expects at least one scheduler"
            + (String(" to be chained") if slot.kind == SCHED_KIND_CHAINED else String("")) + ", but got no scheduler.")
    if count > _MAX_CHILDREN:
        raise Error("ValueError: " + name + ": at most " + String(_MAX_CHILDREN) + " schedulers")
    for i in range(count):  # small-loop(the held schedules, once per construction)
        var h = w.int_word(_W_CHILDREN + 1 + 2 * i, 0) + (w.int_word(_W_CHILDREN + 2 + 2 * i, 0) << 32)
        var c = _held(h, name)
        if c[].kind == SCHED_KIND_PLATEAU:
            raise Error("ValueError: " + name + " does not support `ReduceLROnPlateau` scheduler as it requires "
                + "additional kwargs to be specified when calling `step`, but got one at index " + String(i)
                + " in the given schedulers sequence.")
        if c[].kind == SCHED_KIND_SEQUENTIAL or c[].kind == SCHED_KIND_CHAINED:
            raise Error("ValueError: " + name + ": scheduler " + String(i) + " is a " + schedule_kind_name(c[].kind)
                + "; give the schedules it holds")
        if slot.opt.handle == 0:
            slot.opt.handle = c[].opt.handle  # ChainedScheduler's optimizer=None: the first schedule's
        if c[].opt.handle != slot.opt.handle:
            raise Error("ValueError: " + name + " expects all schedulers to belong to the same optimizer, but got "
                + "scheduler " + schedule_kind_name(c[].kind) + " at index " + String(i)
                + ", which has another optimizer.")
        slot.children.append(h)


def _new(call: _CallPtr) raises:
    """NEW: the settings, the optimizer's groups read once, torch's initial step (module note)."""
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NN_SCHEDULE member takes its NEW words")
    var w = _Words(call[].params, call[].param_count)
    var kind = w.int_word(0, -1)
    if kind < 0 or kind >= SCHED_KIND_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown NN_SCHEDULE member kind " + String(kind))
    var name = schedule_kind_name(kind)
    if kind == SCHED_KIND_LAMBDA or kind == SCHED_KIND_MULTIPLICATIVE:
        raise Error("TypeError: " + name + " takes lr_lambda, a Python function, which the Mojolearn core cannot call; "
            + "use a closed-form schedule of mojolearn.optim.lr_scheduler: StepLR, MultiStepLR, ExponentialLR, "
            + "ConstantLR, LinearLR, PolynomialLR, CosineAnnealingLR, CosineAnnealingWarmRestarts, CyclicLR, OneCycleLR "
            + "or ReduceLROnPlateau, or a ChainedScheduler or SequentialLR of them")
    var slot = ScheduleSlot()
    slot.kind = kind
    slot.opt.handle = w.handle(_W_OPT)
    if kind == SCHED_KIND_SEQUENTIAL or kind == SCHED_KIND_CHAINED:
        _children(slot, w, name)
    if slot.opt.handle == 0:
        raise Error("TypeError: " + name + ".__init__() missing 1 required positional argument: 'optimizer'")
    _settings(slot, w, name + ": ")
    optim_rates_read(slot.opt, name)
    if slot.cycle:
        _cycle_admit(slot, name)
    # minted first, then the initial step through the store's slot (the one body takes a slot pointer); a refusal
    # of the initial step frees the new state
    var state = _mint(slot^)
    try:
        _initial(_SlotPtr(unsafe_from_address=_STORE.lookup(state)), name)
    except error:
        _ = _STORE.release(state)
        raise error^
    call[].state = state


def _cycle_admit(slot: ScheduleSlot, name: String) raises:
    """cycle_momentum=True (torch's default for OneCycleLR and CyclicLR): torch's refusal when the optimizer has
    neither "momentum" nor "betas", and ours when its step cannot take a cycled word (training/optim_member.mojo
    `_rates`)."""
    if slot.opt.momentum == RATES_MOMENTUM_NONE:
        raise Error("ValueError: optimizer must support momentum or beta1 with `cycle_momentum` option enabled")
    if slot.opt.refused:
        var entry = member_state_find(slot.opt.handle)
        raise Error("ValueError: " + name + ": cycle_momentum=True cycles the momentum word of SGD, RMSprop, Adam and "
            + "AdamW, whose step reads it at every step; " + entry[].record.name
            + "'s step carries its momentum's powers across steps, so a cycled momentum would not give PyTorch's "
            + "update: pass cycle_momentum=False")


def _initial(slot: _SlotPtr, name: String) raises:
    """torch's initial step (LRScheduler._initial_step; ReduceLROnPlateau and ChainedScheduler take none): each
    group's initial_lr (OneCycleLR's max_lr / div_factor, CyclicLR's base_lr when given), the specs, last_epoch 0,
    and the rate of epoch 0 written into the optimizer. A group's initial_lr is the optimizer's (torch's
    `group.setdefault("initial_lr", group["lr"])`: the first schedule over the optimizer sets it, every later one, a
    composition's held schedules and a rebuilt one included, reads the same base rate). A schedule given last_epoch
    goes on from it (the epoch after it takes the place of 0), which needs the groups' initial_lr, as torch's does."""
    var groups = slot[].opt.groups
    var given = slot[].last_epoch  # `_first_epoch`: -1, or the epoch the schedule goes on from
    slot[].base_lrs = List[Float64](capacity=groups)
    slot[].last_lr = List[Float64](capacity=groups)
    for g in range(groups):  # driver-loop: over parameter groups (once per construction)
        var b = slot[].opt.initial(g)
        if b != b:  # NaN: no schedule set it yet
            if given >= 0:
                raise Error("KeyError: param 'initial_lr' is not specified in param_groups[" + String(g) + "] when "
                    + "resuming scheduler with last_epoch >= 0: no schedule was made over this optimizer yet; make it "
                    + "with last_epoch=-1 and give it the saved state with load_state_dict")
            b = slot[].opt.lr(g)
        slot[].base_lrs.append(b)
        slot[].last_lr.append(slot[].opt.lr(g))
    if slot[].kind == SCHED_KIND_PLATEAU:
        slot[].last_epoch = 0
        slot[].mins = List[Float64](length=groups, fill=slot[].args[4])
        return
    if slot[].code == _CODE_COMPOSITION:
        for i in range(len(slot[].children)):  # small-loop(the held schedules)
            var made = len(_held(slot[].children[i], name)[].base_lrs)
            if made != groups:
                # torch's `_update_lr` of that schedule zips its rates with the groups (strict=True): it could not step
                raise Error("RuntimeError: mojolearn." + name + ": the optimizer has " + String(groups)
                    + " parameter groups and its scheduler " + String(i) + " was made over " + String(made))
        slot[].last_epoch = given + 1
        var cycles = False
        if slot[].kind == SCHED_KIND_CHAINED:
            # torch's ChainedScheduler takes no step of its own: the rates its schedules' initial steps compose (their
            # own counters and rates stay as those steps left them)
            for g in range(groups):  # driver-loop: over parameter groups (once per construction)
                var r = slot[].base_lrs[g]
                for i in range(len(slot[].children)):  # small-loop(the held schedules)
                    r = _chained_rate(_held(slot[].children[i], name), g, r, name)
                slot[].opt.set_lr(g, r)
        else:
            # SequentialLR: the held schedules' initial steps undone, the FIRST one's taken again (torch's
            # `_schedulers[0]._initial_step()`, whatever the milestones: its epoch 0, its count 1); the others start at
            # their milestones
            for i in range(len(slot[].children)):  # small-loop(the held schedules)
                _held(slot[].children[i], name)[].last_epoch = -1
            var first = _held(slot[].children[0], name)
            first[].last_epoch = 0
            first[].step_count = 1
            _held_rates(slot, first, name)
            cycles = first[].cycle
        optim_rates_write(slot[].opt, cycles, name)
        for g in range(groups):  # driver-loop: over parameter groups (once per construction)
            slot[].last_lr[g] = slot[].opt.lr(g)
        return
    _specs(slot, name)
    for g in range(groups):  # driver-loop: over parameter groups (once per construction)
        # the group's initial_lr kept in the optimizer (OneCycleLR's and a given CyclicLR base_lr's overwrite it, as
        # torch's do), written with the initial step's rates
        slot[].opt.set_initial(g, slot[].base_lrs[g])
    _step_to(slot, name, -1)  # (from `given`)


def _specs(slot: _SlotPtr, name: String) raises:
    """Each group's table spec (the table kinds) and its base rate as torch keeps it, once per construction / load."""
    slot[].specs = List[LrSpec](capacity=len(slot[].base_lrs))
    for g in range(len(slot[].base_lrs)):  # driver-loop: over parameter groups (once per construction or load)
        var b = Float32(slot[].base_lrs[g])
        if slot[].kind == SCHED_KIND_ONECYCLE:
            # torch: initial_lr = max_lr / div_factor; the cycle's spec is max_lr's (the fit's: Float32(max_lr))
            slot[].specs.append(nn_step_spec(NN_SCHED_ONE_CYCLE, Float32(slot[].max_lr), slot[].args))
            slot[].base_lrs[g] = slot[].max_lr / slot[].args[2]
        elif slot[].code == _CODE_CONSTANT_WARMUP:
            slot[].specs.append(optimizer_warmup_schedule(0, Float64(b), 0.0, Int(slot[].args[0]), -1, False))
        elif slot[].code == NN_SCHED_LINEAR_WARMUP or slot[].code == NN_SCHED_WARMUP_COSINE:
            if not (Float64(b) >= 0.0):
                raise Error("ValueError: " + name + ": the optimizer's lr must be finite and >= 0")
            slot[].specs.append(nn_step_spec(slot[].code, b, slot[].args))
        else:
            if slot[].code == NN_SCHED_CYCLIC:
                # torch: base_lr given sets each group's lr and initial_lr; None (Mojolearn's default) keeps the
                # optimizer's; the fit's rule (autograd/nn_optim.mojo nn_step_lrs: Float64(lr) or args[0])
                slot[].base_lrs[g] = Float64(b) if slot[].args[0] == -1.0 else slot[].args[0]
            slot[].specs.append(LrSpec(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))


# ---------------------------------------------------------------- the rate (ONE BODY)


def _rate(slot: _SlotPtr, g: Int, epoch: Int, name: String) raises -> Float64:
    """The rate of group g at the schedule's epoch `epoch` (module note ONE BODY)."""
    var code = slot[].code
    var base = slot[].base_lrs[g]
    var b = Float32(base)
    if code == SCHED_STEP or code == SCHED_EXPONENTIAL:
        return Float64(epoch_lr(b, code, slot[].step_size, Float32(slot[].gamma), epoch))
    if code == NN_SCHED_MULTI_STEP:
        # model_epoch_lr's multi_step: epoch_lr's exponential form at the milestones passed
        return Float64(epoch_lr(b, SCHED_EXPONENTIAL, 1, Float32(slot[].gamma),
                                nn_multi_step_count(slot[].args, epoch)))
    if code == NN_SCHED_CYCLIC:
        return Float64(nn_cyclic_rate(base, slot[].args, epoch))
    if code == NN_SCHED_ONE_CYCLE or code == NN_SCHED_LINEAR_WARMUP or code == NN_SCHED_WARMUP_COSINE or (
            code == _CODE_CONSTANT_WARMUP):
        var t = epoch + 1
        var status = lr_spec_fill(slot[].specs[g], t, 1, F32P(unsafe_from_address=Int(slot[].one.unsafe_ptr())))
        if status[0] != 0:
            raise optimizer_schedule_refusal(status[0], t, 2 if code == NN_SCHED_ONE_CYCLE else 0, slot[].total)
        return Float64(slot[].one[0])
    if code == _CODE_COMPOSITION:
        raise Error("RuntimeError: mojolearn core: " + name + "'s rate is its schedules'")
    return Float64(nn_epoch_lr(code, b, slot[].args, epoch))


def _momentum(slot: _SlotPtr, epoch: Int) -> Float64:
    """The cycled momentum at the schedule's epoch (OneCycleLR, CyclicLR; module note)."""
    if slot[].kind == SCHED_KIND_ONECYCLE:
        return onecycle_momentum(slot[].specs[0], slot[].base_m, slot[].max_m, epoch)
    return nn_cyclic_value(slot[].max_m, slot[].margs, epoch)


def _chained_rate(c: _SlotPtr, g: Int, r: Float64, name: String) raises -> Float64:
    """Group g's running rate `r` of a ChainedScheduler times the held schedule `c`'s factor at c's epoch."""
    var cb = c[].base_lrs[g]
    return r * (_rate(c, g, c[].last_epoch, name) / cb) if cb != 0.0 else 0.0


def _held_rates(slot: _SlotPtr, c: _SlotPtr, name: String) raises:
    """The held schedule `c`, at the epoch its composition moved it to, sets each group's rate (a ChainedScheduler's: the
    running rate times c's factor) and keeps it as its own _last_lr, as torch's `_update_lr` does; with cycle_momentum
    it sets the groups' momentum too. Once per held schedule stepped."""
    for g in range(slot[].opt.groups):  # driver-loop: over parameter groups (once per schedule step)
        var r = (_chained_rate(c, g, slot[].opt.lr(g), name) if slot[].kind == SCHED_KIND_CHAINED
                 else _rate(c, g, c[].last_epoch, name))
        slot[].opt.set_lr(g, r)
        c[].last_lr[g] = r
        if c[].cycle:
            slot[].opt.set_momentum(g, _momentum(c, c[].last_epoch))


def _held_step(slot: _SlotPtr, name: String) raises -> Bool:
    """A composition's step of the schedules it holds, at its own (advanced) last_epoch; True when one of those stepped
    cycles the momentum. A held schedule's step counts it (`_step_count`); torch's `_update_lr(0)` at a SequentialLR's
    milestone does not."""
    if slot[].kind == SCHED_KIND_SEQUENTIAL:
        # torch's SequentialLR.step: the schedule of the milestone (bisect_right)
        var idx = 0
        for k in range(len(slot[].milestones)):  # small-loop(the milestones)
            if slot[].milestones[k] <= slot[].last_epoch:
                idx = k + 1
        var c = _held(slot[].children[idx], name)
        if idx > 0 and slot[].milestones[idx - 1] == slot[].last_epoch:
            c[].last_epoch = 0
        else:
            c[].last_epoch += 1
            c[].step_count += 1
        _held_rates(slot, c, name)
        return c[].cycle
    var cycles = False
    for g in range(slot[].opt.groups):  # driver-loop: over parameter groups (once per schedule step)
        slot[].opt.set_lr(g, slot[].base_lrs[g])
    for i in range(len(slot[].children)):  # small-loop(the held schedules: torch steps each)
        var c = _held(slot[].children[i], name)
        c[].last_epoch += 1
        c[].step_count += 1
        _held_rates(slot, c, name)
        cycles = cycles or c[].cycle
    return cycles


def _step_to(slot: _SlotPtr, name: String, epoch: Int) raises:
    """torch's `_update_lr` (module note): last_epoch advanced (or set: the deprecated step(epoch), torch's
    `_get_closed_form_lr`), each group's rate written into the optimizer (and the cycled momentum), _last_lr kept.
    One evaluation per group, one write (the six multiplicative kinds' `step()` also one read of the groups' rates:
    torch's recursion, `_recursive_lr`)."""
    # audit lane w676: torch's `step()` without an epoch calls the kind's RECURSIVE `get_lr` (torch 2.11
    # lr_scheduler.py `_update_lr`: `values = self.get_lr()`), which multiplies each group's CURRENT "lr" (so a rate the
    # caller set between steps, set_group_option or opt.lr, is carried on, as torch's); `step(epoch)` calls the closed
    # form (`_get_closed_form_lr`). The six multiplicative kinds follow torch's recursion here, in float64 as torch's
    # Python floats (`_recursive_lr`); the other kinds' torch `get_lr` is itself a closed form of the base rates
    # (OneCycleLR, CyclicLR, CosineAnnealingWarmRestarts, the warmup kinds) or is kept closed (CosineAnnealingLR: its
    # recursion takes a float64 cosine, and the core has no float64 cosine that every host computes alike: the fit's
    # float32 one, lr_table's, is used, from the base rates). Was every kind's closed form, float32.
    var recursive = epoch < 0 and _recursive_kind(slot[].kind)
    var initial = slot[].step_count == 0  # torch's `_is_initial` (the construction's step)
    if epoch >= 0:
        slot[].last_epoch = epoch
    else:
        slot[].last_epoch += 1
    slot[].step_count += 1
    if recursive:
        # the groups' current rates (one member call of the optimizer, as ReduceLROnPlateau's step reads them)
        var made = len(slot[].base_lrs)
        optim_rates_read(slot[].opt, name)
        if slot[].opt.groups != made:
            # torch's `_update_lr` zips the rates with the groups (strict=True): refused, as the optimizer's WRITE does
            raise Error("RuntimeError: mojolearn." + name + ": the optimizer has " + String(slot[].opt.groups)
                + " parameter groups and this schedule was made over " + String(made))
        if initial:
            for g in range(made):  # driver-loop: over parameter groups (once per construction)
                slot[].opt.set_initial(g, slot[].base_lrs[g])  # (the read answered the optimizer's: NaN before)
    if slot[].kind == SCHED_KIND_ONECYCLE and slot[].last_epoch > slot[].total:
        # torch's words (OneCycleLR.get_lr); lr_at keeps lr_table's own refusal of a step past total_steps + 1
        raise Error("ValueError: Tried to step " + String(slot[].last_epoch) + " times. The specified number of total "
            + "steps is " + String(slot[].total))
    var groups = slot[].opt.groups
    var cycles = slot[].cycle
    if slot[].code == _CODE_COMPOSITION:
        cycles = _held_step(slot, name)
    else:
        for g in range(groups):  # driver-loop: over parameter groups (once per schedule step)
            var r: Float64
            if recursive:
                r = _recursive_lr(slot, slot[].opt.lr(g), initial)
            else:
                r = _rate(slot, g, slot[].last_epoch, name)
            slot[].opt.set_lr(g, r)
            if cycles:
                slot[].opt.set_momentum(g, _momentum(slot, slot[].last_epoch))
    optim_rates_write(slot[].opt, cycles, name)
    if len(slot[].last_lr) != groups:
        slot[].last_lr = List[Float64](length=groups, fill=0.0)
    for g in range(groups):  # driver-loop: over parameter groups (once per schedule step)
        slot[].last_lr[g] = slot[].opt.lr(g)


@always_inline
def _recursive_kind(kind: Int) -> Bool:
    """The kinds whose torch `get_lr` multiplies the group's current rate (audit lane w676; `_step_to`)."""
    return (kind == SCHED_KIND_STEP or kind == SCHED_KIND_EXPONENTIAL or kind == SCHED_KIND_MULTI_STEP
            or kind == SCHED_KIND_CONSTANT_FACTOR or kind == SCHED_KIND_LINEAR or kind == SCHED_KIND_POLYNOMIAL)


def _recursive_lr(slot: _SlotPtr, lr: Float64, initial: Bool) -> Float64:
    """torch's recursive `get_lr` of the six multiplicative kinds at the schedule's (advanced) last_epoch `e`, from the
    group's current rate `lr`, in torch's float64 order (torch 2.11 lr_scheduler.py StepLR.get_lr :635, MultiStepLR
    :721, ConstantLR :825, LinearLR :939, ExponentialLR :1040, PolynomialLR :1277; `initial` torch's `_is_initial`).
    Every product that meets an addition is pinned (identical_mul64), so every host computes the same word; a power is
    the core's identical_pow64 (Python's `**` is the C library's pow: an ulp may differ from torch's there). One
    evaluation per group per schedule step (audit lane w676)."""
    var e = slot[].last_epoch
    var kind = slot[].kind
    ref a = slot[].args
    if kind == SCHED_KIND_STEP:
        if e == 0 or e % slot[].step_size != 0:
            return lr
        return lr * slot[].gamma
    if kind == SCHED_KIND_EXPONENTIAL:
        if initial:
            return lr
        return lr * slot[].gamma
    if kind == SCHED_KIND_MULTI_STEP:
        # torch's milestones are a Counter: gamma ** (the milestone's multiplicity) at a milestone, else the rate as is
        var k = 0
        # (a fractional or negative key equals no epoch: it never fires)
        for i in range(len(a)):  # small-loop(the milestones)
            if a[i] == Float64(e):
                k += 1
        if k == 0:
            return lr
        return lr * (slot[].gamma if k == 1 else identical_pow64(slot[].gamma, Float64(k)))
    if kind == SCHED_KIND_CONSTANT_FACTOR:
        # [factor, total_iters]
        if e == 0:
            return lr * a[0]
        if e != Int(a[1]):
            return lr
        return lr * (1.0 / a[0])
    if kind == SCHED_KIND_LINEAR:
        # [start_factor, end_factor, total_iters]
        if e == 0:
            return lr * a[0]
        if initial or e > Int(a[2]):
            return lr
        var span = a[1] - a[0]
        return lr * (1.0 + span / (identical_mul64(a[2], a[0]) + identical_mul64(Float64(e - 1), span)))
    # SCHED_KIND_POLYNOMIAL: [total_iters, power]
    if initial or e > Int(a[0]):
        return lr
    var t = a[0]
    return lr * identical_pow64((1.0 - Float64(e) / t) / (1.0 - Float64(e - 1) / t), a[1])


def _plateau_step(slot: _SlotPtr, metric: Float64, epoch: Int, name: String) raises:
    """torch's ReduceLROnPlateau.step(metrics) (module note): the improve test of the mode, the cooldown, past
    patience each group's current rate reduced (`nn_plateau_lr`); _last_lr the groups' rates."""
    slot[].last_epoch = epoch if epoch >= 0 else slot[].last_epoch + 1
    var better: Bool
    if slot[].mode_max:
        better = (nn_plateau_better[True, True](metric, slot[].best, slot[].args[2]) if slot[].mode_abs
                  else nn_plateau_better[True, False](metric, slot[].best, slot[].args[2]))
    else:
        better = (nn_plateau_better[False, True](metric, slot[].best, slot[].args[2]) if slot[].mode_abs
                  else nn_plateau_better[False, False](metric, slot[].best, slot[].args[2]))
    if better:
        slot[].best = metric
        slot[].bad = 0
    else:
        slot[].bad += 1
    if slot[].cool > 0:
        slot[].cool -= 1
        slot[].bad = 0
    optim_rates_read(slot[].opt, name)
    var groups = slot[].opt.groups
    if slot[].bad > Int(slot[].args[1]):
        if len(slot[].mins) != groups:
            # torch's `_reduce_lr`: the scalar min_lr spread again over the optimizer's groups when one was added
            slot[].mins = List[Float64](length=groups, fill=slot[].args[4])
        for g in range(groups):  # driver-loop: over parameter groups (once per reduction)
            slot[].opt.set_lr(g, nn_plateau_lr(slot[].opt.lr(g), slot[].args[0], slot[].mins[g], slot[].args[5]))
        optim_rates_write(slot[].opt, False, name)
        slot[].cool = Int(slot[].args[3])
        slot[].bad = 0
    if len(slot[].last_lr) != groups:
        slot[].last_lr = List[Float64](length=groups, fill=0.0)
    for g in range(groups):  # driver-loop: over parameter groups (once per schedule step)
        slot[].last_lr[g] = slot[].opt.lr(g)


# ---------------------------------------------------------------- get_lr


def _cosine_get_lr(slot: _SlotPtr, lr: Float64, base: Float64) -> Float64:
    """torch 2.11 CosineAnnealingLR.get_lr at last_epoch `e` from the group's current rate `lr`, whose words are those of
    c(e) = (1 + cos(pi e / T_max)) / 2 (the closed form's own cosine, `nn_cosine_rate64` of base 1 and eta_min 0; even
    in e): c(e) / c(e - 1) (lr - eta_min) + eta_min, and at the epoch after a trough, where c(e - 1) is 0, lr +
    (base - eta_min)(1 - c(1)). One evaluation per group per call."""
    var e = slot[].last_epoch
    var t = slot[].args[0]
    var low = slot[].args[1]
    if slot[].step_count == 1 and e > 0:
        return nn_cosine_rate64(base, low, e, t)
    if (Float64(e - 1) - t) % (2.0 * t) == 0.0:
        return lr + identical_mul64(base - low, 1.0 - nn_cosine_rate64(1.0, 0.0, 1, t))
    var ratio = nn_cosine_rate64(1.0, 0.0, e, t) / nn_cosine_rate64(1.0, 0.0, abs(e - 1), t)
    return identical_mul64(ratio, lr - low) + low


def _get_lr(slot: _SlotPtr, name: String) raises:
    """`get_lr()` into the slot's `lrs`: what torch's answers when a caller asks it, the rate the schedule's rule gives at
    the PRESENT epoch. The kinds whose rule multiplies the current rate apply their factor to it once more (torch's
    documented surprise: get_last_lr() is the rate in use); the others answer the closed form, the rate in use.
    Nothing is written, into the optimizer or into the counters. One read of the groups' rates for the seven kinds that
    multiply, one evaluation per group."""
    var made = len(slot[].base_lrs)
    var recursive = _recursive_kind(slot[].kind)
    var cosine = slot[].kind == SCHED_KIND_COSINE
    if recursive or cosine:
        optim_rates_read(slot[].opt, name)
        var groups = slot[].opt.groups
        if groups != made:
            slot[].opt.groups = made  # as the schedule's own calls left it: its next step refuses in its own words
            raise Error("RuntimeError: mojolearn." + name + ": the optimizer has " + String(groups)
                + " parameter groups and this schedule was made over " + String(made))
    if slot[].kind == SCHED_KIND_ONECYCLE and slot[].last_epoch > slot[].total:
        # torch's words (OneCycleLR.get_lr)
        raise Error("ValueError: Tried to step " + String(slot[].last_epoch) + " times. The specified number of total "
            + "steps is " + String(slot[].total))
    slot[].lrs = List[Float64](length=made, fill=0.0)
    for g in range(made):  # driver-loop: over parameter groups (once per call)
        if recursive:
            slot[].lrs[g] = _recursive_lr(slot, slot[].opt.lr(g), False)
        elif cosine:
            slot[].lrs[g] = _cosine_get_lr(slot, slot[].opt.lr(g), slot[].base_lrs[g])
        else:
            slot[].lrs[g] = _rate(slot, g, slot[].last_epoch, name)


# ---------------------------------------------------------------- the closed-form queries (lr_at, lr_values, ...)


def _missing(slot: _SlotPtr, method: String, name: String) -> Error:
    return Error("TypeError: " + schedule_kind_name(slot[].kind) + "." + method
                 + "() missing 1 required positional argument: '" + name + "'")


def _call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var name = schedule_kind_name(slot[].kind)
    if query == SCHED_Q_GET_LAST_LR:
        return  # the answer is the LAST_LR export block
    if slot[].code == _CODE_COMPOSITION or slot[].kind == SCHED_KIND_PLATEAU:
        member_unsupported(name, MEMBER_OP_TRANSFORM)
    if query == SCHED_Q_GET_LR:
        _get_lr(slot, name)  # the answer is the LRS export block
        return
    var o = _options(call)
    if query == SCHED_Q_LR_AT or query == SCHED_Q_BITS_AT:
        if not o.given():
            raise _missing(slot, String("lr_at") if query == SCHED_Q_LR_AT else String("bits_at"), "t")
        var t = o.int_word(0, 1)
        if t < 1:
            # LR_ONE_BASED, in the words each class answered before (the old door's styles: the warmup three 0,
            # OneCycleLR 2, the others 1)
            var k = slot[].kind
            var style = 0 if (k == SCHED_KIND_CONSTANT or k == SCHED_KIND_WARMUP_LINEAR
                              or k == SCHED_KIND_WARMUP_COSINE) else (2 if k == SCHED_KIND_ONECYCLE else 1)
            raise optimizer_schedule_refusal(4, t, style, slot[].total)
        var r = Float32(_rate(slot, 0, t - 1, name))
        if query == SCHED_Q_LR_AT:
            slot[].lr[0] = Float64(r)
        else:
            slot[].bits[0] = Int64(Int(bitcast[DType.uint32](r)))
        return
    if query == SCHED_Q_LR_VALUES or query == SCHED_Q_LRS:
        if not o.given():
            raise _missing(slot, String("lr_values") if query == SCHED_Q_LR_VALUES else String("lrs"), "n")
        var n = max(o.int_word(0, 0), 0)
        slot[].values = List[Float32](length=n, fill=Float32(0))
        for e in range(n):  # driver-loop: over the n rates asked for (once per call)
            slot[].values[e] = Float32(_rate(slot, 0, e, name))
        if query == SCHED_Q_LRS:
            slot[].lrs = List[Float64](capacity=max(n, 1))
            for i in range(n):  # driver-loop: over the n rates (Python's list of floats; once per call)
                slot[].lrs.append(Float64(slot[].values[i]))
        return
    member_unsupported(name, MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- the admit methods (step, state_dict, load)


def _put(call: _CallPtr, var field: ResultArray):
    if call[].result_sink == 0:
        return
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


def _put_f64(call: _CallPtr, name: String, x: Float64):
    var data = List[UInt8](length=8, fill=0)
    _F64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = x
    _put(call, ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^))


def _put_i64(call: _CallPtr, name: String, x: Int):
    var data = List[UInt8](length=8, fill=0)
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = Int64(x)
    _put(call, ResultArray(name.copy(), MEMBER_I64, 0, 1, 0, data^))


def _put_f64s(call: _CallPtr, name: String, values: List[Float64]):
    var data = List[UInt8](length=len(values) * 8, fill=0)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(the groups' rates, once per state_dict)
        dst[unsafe_offset=k] = values[k]
    _put(call, ResultArray(name.copy(), MEMBER_F64, 1, len(values), 0, data^))


def _setting_names(kind: Int) -> List[String]:
    """Every numeric setting of the kind, in the order of `_setting_values`: written by state_dict, taken by
    load_state_dict (`_take_settings`). Names torch's schedulers have as numbers are torch's (step_size, total_size,
    step_ratio, default_min_lr, ...); lane w800 added what torch's state carries in another form, so that a loaded state
    brings the whole schedule as torch's `__dict__.update` does: OneCycleLR's rates and fractions (torch: its
    `_schedule_phases` and the optimizer's groups), a text choice as the number of its word ("anneal_linear",
    "mode_index", "mode_max", "threshold_abs"), the warmup kinds' own settings. The milestones and the plateau's
    per-group lowest rates are lists (`_state_out`)."""
    var n = List[String]()
    if kind == SCHED_KIND_STEP:
        n.append("step_size")
        n.append("gamma")
    elif kind == SCHED_KIND_EXPONENTIAL or kind == SCHED_KIND_MULTI_STEP:
        n.append("gamma")
    elif kind == SCHED_KIND_ONECYCLE:
        n.append("total_steps")
        n.append("max_lr")
        n.append("pct_start")
        n.append("div_factor")
        n.append("final_div_factor")
        n.append("anneal_linear")
        n.append("three_phase")
        n.append("cycle_momentum")
        n.append("base_momentum")
        n.append("max_momentum")
    elif kind == SCHED_KIND_CONSTANT:
        n.append("warmup_steps")
    elif kind == SCHED_KIND_WARMUP_LINEAR or kind == SCHED_KIND_WARMUP_COSINE:
        n.append("warmup_steps")
        n.append("total_steps")  # (-1: None, left out of the state dict)
        n.append("min_lr")
    elif kind == SCHED_KIND_COSINE:
        n.append("T_max")
        n.append("eta_min")
    elif kind == SCHED_KIND_WARM_RESTARTS:
        n.append("T_0")
        n.append("T_mult")
        n.append("eta_min")
    elif kind == SCHED_KIND_PLATEAU:
        n.append("factor")
        n.append("patience")
        n.append("threshold")
        n.append("cooldown")
        n.append("eps")
        n.append("default_min_lr")
        n.append("mode_max")
        n.append("threshold_abs")
    elif kind == SCHED_KIND_LINEAR:
        n.append("start_factor")
        n.append("end_factor")
        n.append("total_iters")
    elif kind == SCHED_KIND_POLYNOMIAL:
        n.append("total_iters")
        n.append("power")
    elif kind == SCHED_KIND_CONSTANT_FACTOR:
        n.append("factor")
        n.append("total_iters")
    elif kind == SCHED_KIND_CYCLIC:
        n.append("total_size")
        n.append("step_ratio")
        n.append("gamma")
        n.append("max_lr")
        n.append("mode_index")
        n.append("cycle_momentum")
        n.append("base_momentum")
        n.append("max_momentum")
    return n^


def _setting_values(slot: _SlotPtr) -> List[Float64]:
    """The values of `_setting_names`, in its order."""
    var kind = slot[].kind
    ref a = slot[].args
    var v = List[Float64]()
    if kind == SCHED_KIND_STEP:
        v.append(Float64(slot[].step_size))
        v.append(slot[].gamma)
    elif kind == SCHED_KIND_EXPONENTIAL or kind == SCHED_KIND_MULTI_STEP:
        v.append(slot[].gamma)
    elif kind == SCHED_KIND_ONECYCLE:
        v.append(Float64(slot[].total))
        v.append(slot[].max_lr)
        v.append(a[1])
        v.append(a[2])
        v.append(a[3])
        v.append(a[4])
        v.append(a[5])
        v.append(Float64(1.0 if slot[].cycle else 0.0))
        v.append(slot[].base_m)
        v.append(slot[].max_m)
    elif kind == SCHED_KIND_CONSTANT:
        v.append(a[0])
    elif kind == SCHED_KIND_WARMUP_LINEAR or kind == SCHED_KIND_WARMUP_COSINE:
        v.append(a[0])
        v.append(a[1])
        v.append(a[2])
    elif kind == SCHED_KIND_WARM_RESTARTS:
        v.append(a[0])
        v.append(a[2])
        v.append(a[1])
    elif kind == SCHED_KIND_PLATEAU:
        v.append(a[0])
        v.append(a[1])
        v.append(a[2])
        v.append(a[3])
        v.append(a[5])
        v.append(a[4])
        v.append(Float64(1.0 if slot[].mode_max else 0.0))
        v.append(Float64(1.0 if slot[].mode_abs else 0.0))
    elif kind == SCHED_KIND_LINEAR:
        v.append(a[0])
        v.append(a[1])
        v.append(a[2])
    elif kind == SCHED_KIND_COSINE or kind == SCHED_KIND_POLYNOMIAL or kind == SCHED_KIND_CONSTANT_FACTOR:
        v.append(a[0])
        v.append(a[1])
    elif kind == SCHED_KIND_CYCLIC:
        v.append(a[2] + a[3])
        v.append(a[2] / (a[2] + a[3]))
        v.append(a[5])
        v.append(a[1])
        v.append(a[4])
        v.append(Float64(1.0 if slot[].cycle else 0.0))
        v.append(slot[].base_m)
        v.append(slot[].max_m)
    return v^


def _milestones_of(slot: _SlotPtr) -> List[Float64]:
    """The milestones of a MultiStepLR (its argument words) or a SequentialLR; empty for every other kind."""
    var m = List[Float64]()
    if slot[].kind == SCHED_KIND_MULTI_STEP:
        m = slot[].args.copy()
    elif slot[].kind == SCHED_KIND_SEQUENTIAL:
        for k in range(len(slot[].milestones)):  # small-loop(1 .. 7 milestones)
            m.append(Float64(slot[].milestones[k]))
    return m^


struct _Params(Movable):
    """The settings by parameter name (`_params_out`): text k names parameter k (a text choice is "name=word"), words
    2 k and 2 k + 1 are its value kind (SCHEMA_VALUE_*) and its number; the milestones are one entry each, in order."""
    var names: List[String]
    var words: List[Float64]

    def __init__(out self):
        self.names = List[String]()
        self.words = List[Float64]()

    def put(mut self, name: String, kind: Int, x: Float64):
        self.names.append(name.copy())
        self.words.append(Float64(kind))
        self.words.append(x)

    def real(mut self, name: String, x: Float64):
        self.put(name, SCHEMA_VALUE_FLOAT, x)

    def whole(mut self, name: String, x: Float64):
        """An integer parameter (a CyclicLR step size a loaded state split unevenly stays the number it is)."""
        self.put(name, SCHEMA_VALUE_INT if Float64(Int(x)) == x else SCHEMA_VALUE_FLOAT, x)

    def flag(mut self, name: String, x: Bool):
        self.put(name, SCHEMA_VALUE_BOOL, Float64(1.0 if x else 0.0))

    def choice(mut self, name: String, word: String):
        self.put(name + "=" + word, SCHEMA_VALUE_TEXT, 0.0)

    def list(mut self, name: String, values: List[Float64]):
        for k in range(len(values)):  # small-loop(the milestones)
            self.put(name, SCHEMA_VALUE_NUMBERS, values[k])


def _params_out(slot: _SlotPtr):
    """The settings the schedule steps with now, each under its constructor's parameter name and in its type (lane
    w800), into the kept blocks SCHED_BLOCK_PARAMS (the names) and SCHED_BLOCK_PARAM_WORDS; read by
    core/member_state_ops.mojo `member_state_schedule_loaded` after a load_state_dict changed them. A parameter that is
    None as constructed and means so (total_steps of a warmup kind, base_lr of CyclicLR) is left out. Once per load."""
    var kind = slot[].kind
    ref a = slot[].args
    var p = _Params()
    if kind == SCHED_KIND_STEP:
        p.whole("step_size", Float64(slot[].step_size))
        p.real("gamma", slot[].gamma)
    elif kind == SCHED_KIND_EXPONENTIAL:
        p.real("gamma", slot[].gamma)
    elif kind == SCHED_KIND_MULTI_STEP:
        p.list("milestones", _milestones_of(slot))
        p.real("gamma", slot[].gamma)
    elif kind == SCHED_KIND_SEQUENTIAL:
        p.list("milestones", _milestones_of(slot))
    elif kind == SCHED_KIND_ONECYCLE:
        p.whole("total_steps", Float64(slot[].total))
        p.real("max_lr", slot[].max_lr)
        p.real("pct_start", a[1])
        p.real("div_factor", a[2])
        p.real("final_div_factor", a[3])
        p.choice("anneal_strategy", String("linear") if a[4] != 0.0 else String("cos"))
        p.flag("three_phase", slot[].three_phase)
        p.flag("cycle_momentum", slot[].cycle)
        p.real("base_momentum", slot[].base_m)
        p.real("max_momentum", slot[].max_m)
    elif kind == SCHED_KIND_CONSTANT:
        p.whole("warmup_steps", a[0])
    elif kind == SCHED_KIND_WARMUP_LINEAR or kind == SCHED_KIND_WARMUP_COSINE:
        p.whole("warmup_steps", a[0])
        if a[1] >= 0.0:
            p.whole("total_steps", a[1])
        p.real("min_lr", a[2])
    elif kind == SCHED_KIND_COSINE:
        p.whole("T_max", a[0])
        p.real("eta_min", a[1])
    elif kind == SCHED_KIND_WARM_RESTARTS:
        p.whole("T_0", a[0])
        p.whole("T_mult", a[2])
        p.real("eta_min", a[1])
    elif kind == SCHED_KIND_PLATEAU:
        p.choice("mode", String("max") if slot[].mode_max else String("min"))
        p.real("factor", a[0])
        p.whole("patience", a[1])
        p.real("threshold", a[2])
        p.choice("threshold_mode", String("abs") if slot[].mode_abs else String("rel"))
        p.whole("cooldown", a[3])
        p.real("min_lr", a[4])
        p.real("eps", a[5])
    elif kind == SCHED_KIND_LINEAR:
        p.real("start_factor", a[0])
        p.real("end_factor", a[1])
        p.whole("total_iters", a[2])
    elif kind == SCHED_KIND_POLYNOMIAL:
        p.whole("total_iters", a[0])
        p.real("power", a[1])
    elif kind == SCHED_KIND_CONSTANT_FACTOR:
        p.real("factor", a[0])
        p.whole("total_iters", a[1])
    elif kind == SCHED_KIND_CYCLIC:
        if a[0] != -1.0:
            p.real("base_lr", a[0])
        p.real("max_lr", a[1])
        p.whole("step_size_up", a[2])
        p.whole("step_size_down", a[3])
        var mode = Int(a[4])
        p.choice("mode", String("triangular") if mode == 0 else (
            String("triangular2") if mode == 1 else String("exp_range")))
        p.real("gamma", a[5])
        p.flag("cycle_momentum", slot[].cycle)
        p.real("base_momentum", slot[].base_m)
        p.real("max_momentum", slot[].max_m)
    slot[].param_names = saved_texts(p.names)
    swap(slot[].lrs, p.words)


def _state_out(slot: _SlotPtr, call: _CallPtr, p: String, mut nesting: ResultNesting, name: String) raises:
    """One schedule's torch state_dict fields under prefix `p` (module note): its counters, base_lrs and _last_lr
    (lists), its numeric settings, ReduceLROnPlateau's best / num_bad_epochs / cooldown_counter / min_lrs, a
    composition's `_schedulers` (each held schedule's own fields)."""
    _put_i64(call, p + "last_epoch", slot[].last_epoch)
    if slot[].kind != SCHED_KIND_PLATEAU and slot[].kind != SCHED_KIND_CHAINED:
        _put_i64(call, p + "_step_count", slot[].step_count)
        _put_f64s(call, p + "base_lrs", slot[].base_lrs)
        nesting.as_list(p + "base_lrs", len(slot[].base_lrs))
    _put_f64s(call, p + "_last_lr", slot[].last_lr)
    nesting.as_list(p + "_last_lr", len(slot[].last_lr))
    var names = _setting_names(slot[].kind)
    var values = _setting_values(slot)
    for k in range(len(names)):  # small-loop(the kind's settings: at most ten)
        if values[k] < 0.0 and names[k] == "total_steps":
            continue  # a warmup kind's total_steps None: no key, as every None of a state dict
        _put_f64(call, p + names[k], values[k])
    var milestones = _milestones_of(slot)
    if len(milestones) > 0:
        # (torch names them `milestones`, a Counter, and `_milestones`; both are lists of the rising epochs here)
        var key = p + (String("milestones") if slot[].kind == SCHED_KIND_MULTI_STEP else String("_milestones"))
        _put_f64s(call, key, milestones)
        nesting.as_list(key, len(milestones))
    if slot[].kind == SCHED_KIND_PLATEAU:
        _put_f64(call, p + "best", slot[].best)
        _put_i64(call, p + "num_bad_epochs", slot[].bad)
        _put_i64(call, p + "cooldown_counter", slot[].cool)
        _put_f64s(call, p + "min_lrs", slot[].mins)
        nesting.as_list(p + "min_lrs", len(slot[].mins))


def _state_dict(slot: _SlotPtr, call: _CallPtr, name: String) raises:
    """state_dict(): the schedule's fields, and a composition's `_schedulers` (each held schedule's own fields; a held
    schedule is never a composition, so no call here recurses)."""
    var nesting = ResultNesting()
    _state_out(slot, call, String(""), nesting, name)
    if slot[].code == _CODE_COMPOSITION:
        nesting.as_list(String("_schedulers"), len(slot[].children))
        for i in range(len(slot[].children)):  # small-loop(the held schedules)
            _state_out(_held(slot[].children[i], name), call, "_schedulers." + String(i) + ".", nesting, name)
    var fields = nesting.fields()
    for i in range(len(fields)):  # small-loop(the three reserved fields)
        _put(call, fields[i].copy())


def _load_state_dict(slot: _SlotPtr, v: _Vals, name: String) raises:
    """load_state_dict(state_dict): the schedule's fields, then each held schedule's (no recursion: module note)."""
    _state_in(slot, v, String(""), name)
    if slot[].code == _CODE_COMPOSITION:
        for i in range(len(slot[].children)):  # small-loop(the held schedules)
            _state_in(_held(slot[].children[i], name), v, "_schedulers." + String(i) + ".", name)


def _take_cycle(slot: _SlotPtr, cycle: Bool, base_m: Float64, max_m: Float64, name: String) raises:
    """A loaded state's momentum cycle: a cycle turned on is admitted as the construction admits it, before anything
    changes. Once per load."""
    if cycle and not slot[].cycle:
        _cycle_admit(slot[], name)
    slot[].cycle = cycle
    slot[].base_m = base_m
    slot[].max_m = max_m


def _take_milestones(slot: _SlotPtr, v: _Vals, p: String, name: String) raises:
    """A loaded state's milestones, taken as the construction takes them (a MultiStepLR's of any count and order, kept
    rising; a SequentialLR's rising whole epochs, one fewer than its schedules) before anything changes. A state
    without them (torch's own Counter form names none by position) keeps the schedule's. Once per load of the two
    kinds that have them."""
    var multi = slot[].kind == SCHED_KIND_MULTI_STEP
    if not multi and slot[].kind != SCHED_KIND_SEQUENTIAL:
        return
    var key = p + (String("milestones.") if multi else String("_milestones."))
    var m = List[Float64]()
    var found = True
    while found:  # small-loop(the state's milestones, once per load)
        var x = v.dict_number(0, key + String(len(m)), found)
        if found:
            m.append(x)
    if len(m) == 0:
        return
    if multi:
        schedule_milestones_sort(m)
        slot[].args = m^
        return
    schedule_milestones_rising(m, name)
    if len(m) != len(slot[].milestones):
        raise Error("ValueError: " + name + ".load_state_dict: the state has " + String(len(m)) + " milestones and this "
            + "schedule " + String(len(slot[].milestones)))
    for k in range(len(m)):  # small-loop(1 .. 7 milestones)
        slot[].milestones[k] = Int(m[k])


def _take_settings(slot: _SlotPtr, v: List[Float64], name: String) raises:
    """A loaded state's settings (`_setting_values`' order) become the schedule's, as torch's load_state_dict takes
    them (`self.__dict__.update(state_dict)`). A setting a step divides by keeps its construction's check and words.
    Once per load, only when a setting differs (lane w720: a differing setting was refused)."""
    var kind = slot[].kind
    if kind == SCHED_KIND_STEP:
        if not (v[0] >= 1.0):
            raise Error("ValueError: StepLR: step_size must be >= 1")
        slot[].step_size = Int(v[0])
        slot[].gamma = v[1]
    elif kind == SCHED_KIND_EXPONENTIAL or kind == SCHED_KIND_MULTI_STEP:
        slot[].gamma = v[0]
    elif kind == SCHED_KIND_ONECYCLE:
        if not (v[0] >= 1.0):
            raise Error("ValueError: Expected positive integer total_steps, but got " + String(v[0]))
        # the construction's own checks (training/optimizer_schedule_plan.mojo), before anything changes
        var anneal = String("linear") if v[5] != 0.0 else String("cos")
        _ = optimizer_cycle_schedule(v[1], Int(v[0]), v[2], anneal, v[3], v[4], v[6] != 0.0)
        _take_cycle(slot, v[7] != 0.0, v[8], v[9], name)
        slot[].total = Int(v[0])
        slot[].max_lr = v[1]
        slot[].three_phase = v[6] != 0.0
        slot[].args[0] = Float64(slot[].total)
        slot[].args[1] = v[2]
        slot[].args[2] = v[3]
        slot[].args[3] = v[4]
        slot[].args[4] = Float64(1.0 if v[5] != 0.0 else 0.0)
        slot[].args[5] = Float64(1.0 if slot[].three_phase else 0.0)
        slot[].flag[0] = UInt8(1) if slot[].three_phase else UInt8(0)
        slot[].anneal = List[UInt8]()
        var bytes = anneal.as_bytes()
        for j in range(len(bytes)):  # small-loop(the strategy's bytes)
            slot[].anneal.append(bytes[j])
        slot[].anneal.append(0)
        _specs(slot, name)  # (max_lr's cycle over the loaded total_steps; the loaded base_lrs are taken after this)
    elif kind == SCHED_KIND_CONSTANT:
        if not (v[0] >= 0.0):
            raise Error("ValueError: warmup_steps must be >= 0")
        slot[].args[0] = Float64(Int(v[0]))
    elif kind == SCHED_KIND_WARMUP_LINEAR or kind == SCHED_KIND_WARMUP_COSINE:
        # the construction's checks over a unit rate, as `_settings` makes them
        _ = optimizer_warmup_schedule(kind - SCHED_KIND_CONSTANT, 1.0, v[2], Int(v[0]), Int(v[1]), v[1] >= 0.0)
        slot[].args[0] = Float64(Int(v[0]))
        slot[].args[1] = Float64(Int(v[1]))
        slot[].args[2] = v[2]
    elif kind == SCHED_KIND_COSINE:
        _t_max_admit(v[0])
        slot[].args[0] = v[0]
        slot[].args[1] = v[1]
    elif kind == SCHED_KIND_WARM_RESTARTS:
        if not (v[0] >= 1.0):
            raise Error("ValueError: Expected positive integer T_0, but got " + String(v[0]))
        if not (v[1] >= 1.0):
            raise Error("ValueError: Expected integer T_mult >= 1, but got " + String(v[1]))
        slot[].args[0] = v[0]
        slot[].args[2] = v[1]
        slot[].args[1] = v[2]
    elif kind == SCHED_KIND_PLATEAU:
        slot[].args[0] = v[0]
        slot[].args[1] = v[1]
        slot[].args[2] = v[2]
        slot[].args[3] = v[3]
        slot[].args[5] = v[4]
        if v[5] != slot[].args[4]:
            slot[].args[4] = v[5]
            slot[].mins = List[Float64](length=len(slot[].last_lr), fill=v[5])  # (a state's own min_lrs follow)
        slot[].mode_max = v[6] != 0.0
        slot[].mode_abs = v[7] != 0.0
    elif kind == SCHED_KIND_LINEAR:
        slot[].args[0] = v[0]
        slot[].args[1] = v[1]
        slot[].args[2] = v[2]
    elif kind == SCHED_KIND_POLYNOMIAL or kind == SCHED_KIND_CONSTANT_FACTOR:
        slot[].args[0] = v[0]
        slot[].args[1] = v[1]
    elif kind == SCHED_KIND_CYCLIC:
        if not (v[0] > 0.0):
            raise Error("ValueError: CyclicLR: step_size_up + step_size_down must be > 0")
        if not (v[1] >= 0.0 and v[1] <= 1.0):
            raise Error("ValueError: CyclicLR: step_ratio must lie in [0, 1]")
        if not (v[4] == 0.0 or v[4] == 1.0 or v[4] == 2.0):
            raise Error("ValueError: CyclicLR: mode must be 'triangular', 'triangular2' or 'exp_range'")
        _take_cycle(slot, v[5] != 0.0, v[6], v[7], name)
        # torch's state holds the cycle's length and the rising share of it; the words here are the two step sizes,
        # whole numbers whose quotient was rounded: a product within the rounding of a whole number is that number
        var up = identical_mul64(v[0], v[1])
        var whole = Float64(Int(up + 0.5))
        if abs(up - whole) <= v[0] * 1e-12:
            up = whole
        slot[].args[2] = up
        slot[].args[3] = v[0] - up
        slot[].args[5] = v[2]
        slot[].args[1] = v[3]
        slot[].args[4] = v[4]
        slot[].margs = slot[].args.copy()  # the momentum words, as `_settings` makes them
        slot[].margs[1] = slot[].base_m


def _state_in(slot: _SlotPtr, v: _Vals, p: String, name: String) raises:
    """load_state_dict of one schedule under prefix `p`: its settings (`_take_settings`), counters and rates taken, as
    torch's; the key a schedule cannot resume without and the groups' count are checked before anything is written."""
    var found = False
    var names = _setting_names(slot[].kind)
    var values = _setting_values(slot)
    var differs = False
    for k in range(len(names)):  # small-loop(the kind's settings)
        var x = v.dict_number(0, p + names[k], found)
        if found and x != values[k]:
            values[k] = x
            differs = True
    var epoch = v.dict_number(0, p + "last_epoch", found)
    if not found:
        raise Error("KeyError: '" + p + "last_epoch'")
    var groups = len(slot[].last_lr)
    _ = v.dict_number(0, p + "_last_lr." + String(groups), found)
    if found:
        raise Error("ValueError: " + name + ".load_state_dict: the state has more parameter groups than the "
            + "optimizer's " + String(groups))
    _take_milestones(slot, v, p, name)
    if differs:
        _take_settings(slot, values, name)
    slot[].last_epoch = Int(epoch)
    var count = v.dict_number(0, p + "_step_count", found)
    if found:
        slot[].step_count = Int(count)
    for g in range(groups):  # driver-loop: over parameter groups (once per load)
        var x = v.dict_number(0, p + "_last_lr." + String(g), found)
        if found:
            slot[].last_lr[g] = x
        if g < len(slot[].base_lrs):
            x = v.dict_number(0, p + "base_lrs." + String(g), found)
            if found:
                slot[].base_lrs[g] = x
    if slot[].kind == SCHED_KIND_PLATEAU:
        var x = v.dict_number(0, p + "best", found)
        if found:
            slot[].best = x
        x = v.dict_number(0, p + "num_bad_epochs", found)
        if found:
            slot[].bad = Int(x)
        x = v.dict_number(0, p + "cooldown_counter", found)
        if found:
            slot[].cool = Int(x)
        for g in range(len(slot[].mins)):  # driver-loop: over parameter groups (once per load)
            x = v.dict_number(0, p + "min_lrs." + String(g), found)
            if found:
                slot[].mins[g] = x  # (was written by state_dict and not taken)
    elif slot[].kind == SCHED_KIND_CYCLIC:
        # base_lr is the groups' one lower rate when the state gives them one (`_params_out`); groups of several keep
        # their own (base_lrs) and the construction's word
        var one = len(slot[].base_lrs) > 0
        for g in range(1, len(slot[].base_lrs)):  # driver-loop: over parameter groups (once per load)
            one = one and slot[].base_lrs[g] == slot[].base_lrs[0]
        if one and slot[].args[0] != -1.0:
            slot[].args[0] = slot[].base_lrs[0]
            slot[].margs[0] = slot[].args[0]
    elif slot[].code != _CODE_COMPOSITION:
        # the table kinds' specs follow the loaded base rates (OneCycleLR's spec is max_lr's: unchanged)
        if slot[].kind != SCHED_KIND_ONECYCLE:
            _specs(slot, name)  # (rebuilds the specs from base_lrs; changes no base rate of these kinds)


def _method(slot: _SlotPtr, call: _CallPtr) raises:
    var query = call[].block
    var name = schedule_kind_name(slot[].kind)
    var v = _Vals(call[].values, call[].value_count)
    if query == SCHED_Q_STEP:
        if slot[].kind == SCHED_KIND_PLATEAU:
            if v.nil(0):
                raise Error("TypeError: ReduceLROnPlateau.step() missing 1 required positional argument: 'metrics'")
            _plateau_step(slot, v.real(0, "metrics"), -1 if v.nil(1) else v.integer(1, "epoch"), name)
        else:
            _step_to(slot, name, -1 if v.nil(0) else v.integer(0, "epoch"))
        return
    if query == SCHED_Q_STATE_DICT:
        _state_dict(slot, call, name)
        return
    if query == SCHED_Q_LOAD_STATE_DICT:
        _load_state_dict(slot, v, name)
        return
    member_unsupported(name, MEMBER_OP_PREDICT)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= SCHED_BLOCK_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NN_SCHEDULE member has " + String(SCHED_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == SCHED_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    if block == SCHED_BLOCK_LR:
        call[].dst = MemberMatrix(Int(slot[].lr.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == SCHED_BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F32)
    elif block == SCHED_BLOCK_BITS:
        call[].dst = MemberMatrix(Int(slot[].bits.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == SCHED_BLOCK_LRS:
        call[].dst = MemberMatrix(Int(slot[].lrs.unsafe_ptr()), 1, len(slot[].lrs), MEMBER_F64)
    elif block == SCHED_BLOCK_ANNEAL:
        call[].dst = MemberMatrix(Int(slot[].anneal.unsafe_ptr()), 1, len(slot[].anneal), 5)  # SCHEMA_DTYPE_TEXT
    elif block == SCHED_BLOCK_THREE_PHASE:
        call[].dst = MemberMatrix(Int(slot[].flag.unsafe_ptr()), 1, 1, MEMBER_U8)
    elif block == SCHED_BLOCK_LAST_LR:
        call[].dst = MemberMatrix(Int(slot[].last_lr.unsafe_ptr()), 1, len(slot[].last_lr), MEMBER_F64)
    elif block == SCHED_BLOCK_BASE_LRS:
        call[].dst = MemberMatrix(Int(slot[].base_lrs.unsafe_ptr()), 1, len(slot[].base_lrs), MEMBER_F64)
    elif block == SCHED_BLOCK_LAST_EPOCH:
        slot[].w_i64[0] = Int64(slot[].last_epoch)
        call[].dst = MemberMatrix(Int(slot[].w_i64.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == SCHED_BLOCK_OPTIMIZER:
        slot[].w_i64[0] = Int64(slot[].opt.handle)
        call[].dst = MemberMatrix(Int(slot[].w_i64.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == SCHED_BLOCK_PARAMS:
        _params_out(slot)
        call[].dst = saved_row_u8(slot[].param_names)
    elif block == SCHED_BLOCK_PARAM_WORDS:
        call[].dst = walk_row_f64(slot[].lrs)  # (`_params_out` filled them with the names)
    elif block == MEMBER_BLOCK_SCALARS:
        # [kind,the first group's table spec words a, b, c, f0 .. f3] (OneCycleLR's total_steps at 3)
        slot[].scalars[0] = Float64(slot[].kind)
        if len(slot[].specs) > 0:
            var s = slot[].specs[0]
            slot[].scalars[1] = Float64(s.a)
            slot[].scalars[2] = Float64(s.b)
            slot[].scalars[3] = Float64(s.c)
            slot[].scalars[4] = s.f0
            slot[].scalars[5] = s.f1
            slot[].scalars[6] = s.f2
            slot[].scalars[7] = s.f3
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 8, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NN_SCHEDULE member has no block " + String(block))
    call[].block = block
    call[].out_cols = SCHED_BLOCK_COUNT


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
# One part, float64: [kind, last_epoch, step_count, best, bad epochs, cooldown, the group count G, the setting count S, the S
# settings (`_setting_values`: a load_state_dict changes them), each group's base rate, its last rate, then its three words
# in the optimizer now (`OptimRates.rates`), of each held schedule its last_epoch, its step_count and each group's last rate
# (making the composition moved them), a ReduceLROnPlateau's lowest rate per group].
# The optimizer and a composition's schedules are states of their own, saved beside it. THE OPTIMIZER'S RATES ARE PUT BACK:
# making a schedule writes its first epoch's rates into its optimizer (torch's initial step), so without them the loaded
# optimizer would step at the rate of epoch 0.
# THE PLACE (MEMBER_IMPORT_SET, lane w800): core/member_host_params.mojo `_set_plain` hands the same part from the state a
# set_params replaces to the one it made: an edited setting (torch's `scheduler.gamma = x`, a plain attribute) changes no
# counter and no rate, so this state keeps ITS settings and takes the rest. The set_params restarted the schedule at epoch 0
# and wrote epoch 0's rate into the optimizer before.

comptime _SAVED_FIRST = 8


def _export_saved(slot: _SlotPtr, call: _CallPtr) raises:
    if (call[].flags & (MEMBER_SAVED_ASK | MEMBER_SAVED_RELEASE)) != 0:
        call[].out_cols = 1
        return
    var name = schedule_kind_name(slot[].kind)
    if optim_rates_live(slot[].opt.handle):
        optim_rates_read(slot[].opt, name)  # (the caller may have set a group's rate since the last step)
    var groups = len(slot[].base_lrs)
    var live = slot[].opt.groups
    if live != groups or len(slot[].last_lr) != groups:
        slot[].opt.groups = groups  # (a later step still walks the groups it was made over; the optimizer refuses its write)
        raise Error("ValueError: mojolearn." + name + ": the optimizer has " + String(live) + " parameter "
            + "groups and this schedule was made over " + String(groups) + ": it can neither step nor be saved")
    var settings = _setting_values(slot)
    var words: List[Float64] = [Float64(slot[].kind), Float64(slot[].last_epoch), Float64(slot[].step_count), slot[].best,
                                Float64(slot[].bad), Float64(slot[].cool), Float64(groups), Float64(len(settings))]
    words.extend(settings^)
    words.extend(slot[].base_lrs.copy())
    words.extend(slot[].last_lr.copy())
    for k in range(groups * RATES_PER_GROUP):  # small-loop(the groups' rate words)
        words.append(slot[].opt.rates[k])
    for i in range(len(slot[].children)):  # small-loop(the held schedules)
        var c = _held(slot[].children[i], name)
        words.append(Float64(c[].last_epoch))
        words.append(Float64(c[].step_count))
        for g in range(groups):  # driver-loop: over parameter groups (once per save)
            words.append(c[].last_lr[g])
    if slot[].kind == SCHED_KIND_PLATEAU:
        for g in range(groups):  # driver-loop: over parameter groups (once per save)
            words.append(slot[].mins[g] if len(slot[].mins) == groups else slot[].args[4])
    swap(slot[].lrs, words)
    call[].dst = walk_row_f64(slot[].lrs)
    call[].out_cols = 1


def _saved_whole_number(x: Float64) -> Bool:
    """A count of a saved schedule: a whole number of -1 .. 2^53 (never a NaN)."""
    return x >= -1.0 and x <= 9007199254740992.0 and Float64(Int(x)) == x


def _import_saved(slot: _SlotPtr, call: _CallPtr) raises:
    """`_export_saved`'s part into the schedule the load made from its settings over the loaded optimizer; with
    MEMBER_IMPORT_SET into the schedule a set_params made from the new settings over the same optimizer (THE PLACE)."""
    var name = schedule_kind_name(slot[].kind)
    var w = walk_take_f64(call[].x, name, "words")
    var groups = slot[].opt.groups
    var settings = _setting_values(slot)
    var S = len(settings)
    var place_only = (call[].flags & MEMBER_IMPORT_SET) != 0
    var plateau = slot[].kind == SCHED_KIND_PLATEAU
    if (saved_part(call[]) != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0
            or len(w) != (_SAVED_FIRST + S + groups * (2 + RATES_PER_GROUP) + len(slot[].children) * (2 + groups)
                          + (groups if plateau else 0))
            or w[0] != Float64(slot[].kind)
            or w[6] != Float64(groups) or w[7] != Float64(S) or not _saved_whole_number(w[1])
            or not _saved_whole_number(w[2]) or not _saved_whole_number(w[4]) or not _saved_whole_number(w[5])):
        raise saved_damaged(name, "its words are not of its " + String(groups) + " parameter groups")
    # the lowest rates per group are the old schedule's unless a set_params gave another min_lr (default_min_lr, setting 5)
    var keeps_mins = plateau and (not place_only or settings[5] == w[_SAVED_FIRST + 5])
    var differs = False
    for k in range(S):  # small-loop(the kind's settings)
        differs = differs or settings[k] != w[_SAVED_FIRST + k]
        settings[k] = w[_SAVED_FIRST + k]
    if differs and not place_only:
        _take_settings(slot, settings, name)
    slot[].last_epoch = Int(w[1])
    slot[].step_count = Int(w[2])
    slot[].best = w[3]
    slot[].bad = Int(w[4])
    slot[].cool = Int(w[5])
    var at = _SAVED_FIRST + S
    # a base rate that is itself a setting (OneCycleLR's max_lr / div_factor, a given CyclicLR base_lr) stays the new one
    var own_base = place_only and (slot[].kind == SCHED_KIND_ONECYCLE or (
        slot[].kind == SCHED_KIND_CYCLIC and slot[].args[0] != -1.0))
    for turn in range(0 if own_base else 2):  # small-loop(the base rates, and again: `_specs` writes some kinds' own over them)
        for g in range(groups):  # driver-loop: over parameter groups (once per load)
            slot[].base_lrs[g] = w[at + g]
        if turn == 0 and slot[].code != _CODE_COMPOSITION and slot[].kind != SCHED_KIND_PLATEAU:
            _specs(slot, name)
    slot[].last_lr = List[Float64](capacity=groups)
    for g in range(groups):  # driver-loop: over parameter groups (once per load)
        slot[].last_lr.append(w[at + groups + g])
    for k in range(groups * RATES_PER_GROUP):  # small-loop(the groups' rate words)
        slot[].opt.rates[k] = w[at + 2 * groups + k]
    if own_base:
        for g in range(groups):  # driver-loop: over parameter groups (once per set_params)
            slot[].opt.set_initial(g, slot[].base_lrs[g])  # (the new base rate, as the construction wrote it)
    var place = at + groups * (2 + RATES_PER_GROUP)
    var cycles = slot[].cycle  # (a composition wrote the momentum of a held schedule that cycles it: put back too)
    for i in range(len(slot[].children)):  # small-loop(the held schedules: a composition's initial step moved them)
        if not _saved_whole_number(w[place]) or not _saved_whole_number(w[place + 1]):
            raise saved_damaged(name, "a held schedule has no epoch or no step count")
        var c = _held(slot[].children[i], name)
        c[].last_epoch = Int(w[place])
        c[].step_count = Int(w[place + 1])
        for g in range(groups):  # driver-loop: over parameter groups (once per load)
            c[].last_lr[g] = w[place + 2 + g]
        cycles = cycles or c[].cycle
        place += 2 + groups
    if keeps_mins:
        slot[].mins = List[Float64](capacity=groups)
        for g in range(groups):  # driver-loop: over parameter groups (once per load)
            slot[].mins.append(w[place + g])
    optim_rates_write(slot[].opt, cycles, name)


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
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved(slot, call)
        else:
            _export(slot, call)
        return 0
    if operation == MEMBER_OP_IMPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _import_saved(slot, call)
        return 0
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(schedule_kind_name(slot[].kind), operation)
    if operation == MEMBER_OP_TRANSFORM:
        _call(slot, call, call[].block)
        return 0
    if operation == MEMBER_OP_PREDICT:
        _method(slot, call)
        return 0
    member_unsupported(schedule_kind_name(slot[].kind), operation)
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
