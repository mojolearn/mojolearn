# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN_OPTIM FAMILY (66) AS A MEMBER (lane nn2b2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.3, 4.3, 5, 8,
12 row C8): the ten torch-style optimizers of the old Python package and the parameter-group spec value, through the
C library, with no Python object and no call back into a language.

  kind 0 SGD, 1 Adam, 2 AdamW            bindings/mojolearn/_training_impl.py :430, :514, :602; their door
                                         bindings/optimizer_public_door.mojo + bindings/optimizer_native_router_door.mojo
  kind 3 RMSprop, 4 Adagrad, 5 Lion,     bindings/mojolearn/_x_sequence_optim.py :95 .. :449; their door
       6 Adafactor, 7 LAMB, 8 Adamax,    bindings/sequence_optimizer_native_door.mojo
       9 NAdam
  kind 10 ParamGroup                     NEW (docs/plans/C_LIBRARY_NN_SURFACE.md 4.3: the dict of one parameter group as
                                         a spec value; its keys and values are the record's given values, read where a
                                         receiver takes it: `param_group_read`)

ONE BODY. Every step runs the table operation its Python door runs, on this library's column:
  SGD / Adam / AdamW: the optimizer native table (training/optimizer_native_api.mojo OPT_NATIVE_STEP / _IO / _CLIP /
    _DOWNLOAD / _UPLOAD / _CLOSE over `PublicStep`; training/host/optimizer_native.mojo `optimizer_host_v1` on the CPU
    column, training/optimizer_native_gpu.mojo `optimizer_gpu_v1` on a GPU column: the optimizer state stays RESIDENT
    on the device between steps there, as the Python path keeps it (`resident=None`), its handle in the slot);
  the seven sequence optimizers: the sequence optimizer table (sequence/opt_entry_abi.mojo SO_INIT / SO_STEP /
    SO_LAMB_STEP / SO_ADAFACTOR_STEP / SO_STATE / SO_EXPORT / SO_IMPORT / SO_CLOSE; sequence/opt_entry_host.mojo
    `seq_opt_host_v1`, sequence/opt_entry_device.mojo `seq_opt_device_v1`), the same words the door builds.
Configuration refusals are the door's typed plans (training/optimizer_config.mojo) in its order and words.

THE C FORM (core/schema/nn_optim.json):
  NEW words (kind word 0; the options packed by the schema; `lr_schedule` by "state_words" at the words below):
    SGD     [1] lr [2] momentum [3] dampening [4] weight_decay [5] nesterov [6] accumulation_steps [7] maximize
            [8] resident (-1 None, 0 False, 1 True) [9 .. 13] lr_schedule
    Adam(W) [1] lr [2] beta1 [3] beta2 [4] eps [5] weight_decay [6] accumulation_steps [7] maximize [8] resident
            [9 .. 13] lr_schedule
    RMSprop [1] lr [2] alpha [3] eps [4] weight_decay [5] momentum [6] centered
    Adagrad [1] lr [2] lr_decay [3] weight_decay [4] initial_accumulator_value [5] eps
    Lion    [1] lr [2] beta1 [3] beta2 [4] weight_decay
    Adafactor [1] lr [2] beta2_decay [3] eps0 [4] eps0 given (0: None) [5] eps1 [6] d [7] weight_decay [8] maximize
    LAMB    [1] lr [2] bias_correction [3] beta1 [4] beta2 [5] eps [6] weight_decay [7] grad_averaging
            [8] max_grad_norm [9] max_grad_norm given (0: None) [10] trust_clip [11] always_adapt
    Adamax  [1] lr [2] beta1 [3] beta2 [4] eps [5] weight_decay
    NAdam   [1] lr [2] beta1 [3] beta2 [4] eps [5] weight_decay [6] momentum_decay [7] decoupled_weight_decay
    ParamGroup: no words (its given values are its record's: `param_group_read`)
    GradScaler (kind 11, lane mixed-precision2) [1] init_scale [2] growth_factor [3] backoff_factor [4] growth_interval
            [5] enabled: torch.amp.GradScaler over the optimizers of this family (autograd/amp_scaler.mojo; its
            methods Q_GS_* and state_dict / load_state_dict; `step` hands the optimizer's own step block to the
            optimizer unless a gradient was not finite)
  `params` (Python's first argument) is HELD BY THE ADAPTER: the C core keeps no pointer into a caller's array after a
  call (capi/mojolearn_core.h OWNERSHIP), so the adapter keeps the arrays alive and hands them over (1) once after NEW
  through `bind_params` (the registry: sizes and shapes, parameter groups) and (2) as the leading INOUT arrays of every
  call that reads or writes them (step, step_accumulated, params_to_device / params_to_host): the arrays are written IN
  PLACE inside the call, as the Python step writes them. Each such call checks the given arrays against the registry
  (Python re-reads every parameter buffer's layout on every step: the same check, here without a buffer export).
  Or (lane w600 S1, w600a; torch's `optim.Adam(model.parameters())`): the construction's `module=<Sequential>` (every
  language; Python's `model.parameters()` sends it) binds the optimizer to that MODEL'S OWN storage
  (training/module_live_params.mojo): the adapter holds no arrays, and every call that reads or writes the parameters
  (`_live_query`, `_live_grads_only`) runs its one body over VIEWS of the model's params_ put in front of the call's
  gradient vectors cut into views (`_live_step`; GradScaler.step: `_scaler_live_step`): in place, nothing copied. An
  optimizer bound to arrays pays one Int compare.

METHODS (admit, C59; query = call.block): module constants Q_*.

CARE (C8, AGENTS.md "No refactor adds cost on a hot path"). Per step the door: one buffer-protocol export and refusal
check per parameter and per gradient, the instance dictionary read for every hyperparameter, a `PublicStep` built with
four new Lists, one table call through a fresh `List[OptimizerStepCall]`, Python field writes for the results. Here:
the registry (sizes, shapes, offsets, init words) is built ONCE at bind; per step the kept `OptimizerStepCall` /
the kept address / int / float lists of the slot are cleared and refilled in place (capacity kept: no allocation after
the first step), the configuration is the slot's typed words (no lookup), one table call through
`native_descriptor_call_spans` with the slot's kept output words, the results written into the slot. The arrays are
borrowed (never copied) unless the table packs them, exactly where the door's table packs them. The sequence step's
gradient cast (non-float32 integer gradients) is the door's `seq_cast`, into a kept scratch list.

SECOND BINARY: compiled into the C library only; its store is the process slot `MojolearnNnOptimMemberStoreV5`. The
tables it calls keep their own process slots (the host optimizer pool `HOST_OPT_POOL`, the sequence resident pool) by
the names the Python images use: a C optimizer's handle is opened and closed only through this member, so no binary
frees another's slot.
"""
from std.memory import unsafe_memcpy, unsafe_memset_zero, bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_F32, MEMBER_I32, MEMBER_U8, MEMBER_DTYPE_MASK,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX,
    MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_state_entry import member_state_find, MemberStatePtr
from core.meta_nested_device import optim_schedule_device_mismatch  # lane w90-column-forward: the rule's one text
from core.member_families import MEMBER_FAMILY_NN_OPTIM, MEMBER_FAMILY_NN_SCHEDULE
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError, NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call_spans
from core.native_call_output import NativeCallOutput
from core.result_array import ResultArray
from core.result_array import ResultNesting  # lane core-state (rows 13, 30): the dotted RESULT's nesting, from core
from core.member_store import MemberStore
from sequence.lr_table import LrSpec, lr_spec_value
from training.optimizer_native_api import (
    OptimizerStepCall, OptimizerClipCall, OPT_NATIVE_STEP, OPT_NATIVE_IO, OPT_NATIVE_CLIP, OPT_NATIVE_DOWNLOAD,
    OPT_NATIVE_UPLOAD, OPT_NATIVE_CLOSE,
)
from training.optimizer_public_common import (
    PublicStep, PublicStepOut, OptHyper, GRADS_HOST, GRADS_RESIDENT, OPT_IO_VMAX_DOWN, OPT_IO_VMAX_UP, registry_offsets,
    I32P,
)
from training.optimizer_config import (
    optimizer_validate_accumulation, optimizer_validate_nesterov_momentum, optimizer_validate_nesterov_dampening,
    optimizer_keyword_refusal,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
# lane w605a: a bound SGD / Adam / AdamW's bias corrections, the standalone optimizer's own (contract step_scalars)
from checks.numerics import ftz, identical_div, identical_sqrt
from training.checks.optimizer_contract import pow_int_f32
from training.optimizer_schedule_plan import optimizer_schedule_evaluation
from training.schedule_member import nn2b_schedule_spec, nn2b_schedule_door_kind
from training.host.optimizer_native import optimizer_host_v1
from training.optimizer_native_gpu import optimizer_gpu_v1
from sequence.opt_entry_abi import (
    SO_INIT, SO_STEP, SO_LAMB_STEP, SO_ADAFACTOR_STEP, SO_STATE, SO_EXPORT, SO_IMPORT, SO_CLOSE,
)
from training.param_group_spec import ParamGroupSpec, param_group_read
from autograd.nn_pg import pg_admit_key, pg_check_membership
from sequence.opt_entry_host import seq_opt_host_v1
from sequence.opt_entry_device import seq_opt_device_v1
# lane parity-nn2: param_device answers a tensor id of an ops.Session (the one device-tensor mechanism of the C
# library, autograd/session_tensor_io.mojo)
from sequence.exec_device import DeviceExec
from sequence.exec import HostExec
from autograd.session_tensor_io import session_address_of, session_at, session_tensor_new
from training.optimizer_public import resident_param_copy_to
from training.host.optimizer_public_host import host_resident_param_copy_to
# lane mixed-precision2: the standalone GradScaler (kind 11), the fit's scaler bodies over host words
from autograd.amp_scaler import (
    AmpScaler, amp_scaler_open, amp_scaler_scale_value, amp_scaler_scale_into, amp_scaler_unscale,
    amp_scaler_step_begin, amp_scaler_step_end, amp_scaler_update, amp_scaler_tracker, amp_scaler_load,
    amp_scaler_register, amp_scaler_unregister,
)
from autograd.amp_words import amp_scaler_admit
# lane dist-optim (2026-12-07): the gradient all-reduce across the optimizer plan's devices (step_all_reduce) and
# across processes through the cross-vendor Coordinator (join / leave)
from core.device_plan import DevicePlan
from training.optimizer_device_plan import optimizer_device_plan
from training.optimizer_all_reduce import AllReduceDevices, all_reduce_run, ALL_REDUCE_FOLD, ALL_REDUCE_SCALE
from training.optimizer_cross_worker import (
    OptimizerWorker, optimizer_state_digest, optimizer_worker_join, optimizer_worker_exchange,
    optimizer_worker_commit, optimizer_worker_close, optimizer_worker_leave,
)
from training.cross_vendor_words import cross_vendor_text  # lane untangle-nn: the word, not the CrossVendor member
# lane w600 (S1), w600a: an optimizer constructed over a Sequential's own parameters (`module`), stepped in place
from training.module_live_params import (
    ModuleLive, module_live_bind, module_live_ready, module_live_view, module_live_done, LIVE_F32_INOUT,
)
# lane w605: the step where the parameters live (in the model's library, on every column)
from training.module_live_params import (
    module_live_open, module_live_open_first, module_live_request, module_live_flag, module_live_grad,
    module_live_add_runs, module_live_add_range, module_live_add_tensors, module_live_add_state, module_live_scalar,
    module_live_send, module_live_settle, module_live_done_others,
)
from sequence.module_params_words import (
    LIVE_PHASE_STEP, LIVE_PHASE_UNSCALE, LIVE_PHASE_GRADS_UP, LIVE_PHASE_GRADS_DOWN, LIVE_PHASE_STATE_GET,
    LIVE_PHASE_STATE_PUT, LIVE_PHASE_RELEASE, LIVE_FORM_OPT, LIVE_FORM_LAMB, LIVE_FORM_ADAFACTOR, LIVE_GRAD_HOST,
    LIVE_GRAD_DEVICE, LIVE_GRAD_KEPT, LIVE_GRAD_PACKED, LS_GRAD, LS_CLIP, LS_SCALED, LS_WRITE_BACK, LS_NEGATE, LS_T,
    LS_LAMB_FLAGS, LF_MAX_NORM, LF_INV_SCALE, LF_FORM, LIVE_A_FOUND, LIVE_A_NORM, LIVE_A_COEF,
)
from sequence.recurrent import OptConfig, OptState, opt_scalars  # the host scalars of op_opt's step (opt_step's)
from sequence.lamb_core import lamb_bias  # LAMB's bias corrections (lamb_resident_step's)
from training.optimizer_native_api import OptimizerAccumulateCall, OPT_NATIVE_ACCUMULATE
from autograd.amp_scaler import amp_scaler_inv_scale, amp_scaler_device_begin, amp_scaler_device_found
from core.device_route import VENDOR_METAL  # lane w605a: a plain import (was `as _VENDOR_METAL`)
#: capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE (core/member_host_door.mojo MEMBER_LAYOUT_DEVICE), restated as
#: autograd/session_op_admit.mojo restates it (that module is not in this unit's closure)
comptime _LAYOUT_DEVICE = 16384
from core.member_dtypes import member_dtype_bytes  # lane w600a: a gradient vector's item size, cut into views
# lane w600a: the copies a Sequential's parameters() handed out, refused at an array bind (a leaf)
from sequence.param_copy_registry import param_copy_key_start, param_copy_key_add, param_copy_seen
from core.member_route_rule import MEMBER_ROUTE_VENDOR

# ---- kinds (NEW word 0; docs/plans/C_LIBRARY_NN_SURFACE.md 8: 66.0 .. 66.10)
comptime OPTIM_SGD = 0
comptime OPTIM_ADAM = 1
comptime OPTIM_ADAMW = 2
comptime OPTIM_RMSPROP = 3
comptime OPTIM_ADAGRAD = 4
comptime OPTIM_LION = 5
comptime OPTIM_ADAFACTOR = 6
comptime OPTIM_LAMB = 7
comptime OPTIM_ADAMAX = 8
comptime OPTIM_NADAM = 9
comptime OPTIM_PARAM_GROUP = 10
# lane mixed-precision2: torch.amp.GradScaler for the standalone optimizers (autograd/amp_scaler.mojo, the fit's
# bodies). NEW words [1] init_scale [2] growth_factor [3] backoff_factor [4] growth_interval [5] enabled.
comptime OPTIM_GRAD_SCALER = 11
comptime OPTIM_KIND_COUNT = 12

# ---- method queries (core/schema/nn_optim.json)
comptime Q_BIND = 0               # bind_params(*params, groups=None): the registry (the adapter's call after NEW)
comptime Q_STEP = 1               # step(grads, max_norm=None): arrays params (INOUT) then grads
comptime Q_STEP_ACCUMULATED = 2   # step_accumulated(microbatch_grads, tokens, max_norm=None): params then A*J grads
comptime Q_ZERO_GRAD = 3          # zero_grad(grads): +0.0 into each (INOUT)
comptime Q_STATE_DICT = 4         # state_dict(): RESULT fields (the flattened dict)
comptime Q_LOAD_STATE_DICT = 5    # load_state_dict(state): named arrays + a DICT of the numeric leaves
comptime Q_PARAMS_RESIDENT = 6    # params_resident_available()
comptime Q_PARAMS_TO_DEVICE = 7   # params_to_device(): params (INOUT, read)
comptime Q_PARAMS_TO_HOST = 8     # params_to_host(): params (INOUT, written)
comptime Q_GRADS_TO_DEVICE = 9    # grads_to_device(grads)
comptime Q_GRADS_TO_HOST = 10     # grads_to_host(grads): written
comptime Q_STEP_DEVICE = 11       # step_device(grads=None, max_norm=None)
comptime Q_SET_LR = 12            # opt.lr = value
comptime Q_SET_SCHEDULE = 13      # opt.lr_schedule = schedule | None (and `del`)
comptime Q_SET_T = 14             # opt.t = value (the sequence optimizers' step word)
comptime Q_SET_STATE = 15         # opt.exp_avg / exp_avg_sq / state = arrays (finals [0] which: 1 / 2; 0 state)
comptime Q_SET_FLAGS = 16         # LAMB opt.flags = value (state word 8; lane parity-nn: the door's seq_word_set 8)
comptime Q_STATE_ITEMS = 17       # Adafactor's `state`: per parameter row_var / col_var (or variance) (lane parity-nn)
comptime Q_PARAM_DEVICE = 30      # param_device(j, session=): tensor j as a tensor id of the session (lane parity-nn2)
# lane mixed-precision2: the GradScaler's methods (kind 11); state_dict / load_state_dict are Q_STATE_DICT / Q_LOAD_STATE_DICT
comptime Q_GS_SCALE = 40          # scale(outputs): RESULT `scaled`, the outputs times the scale
comptime Q_GS_UNSCALE = 41        # unscale_(optimizer, grads): grads (INOUT) divided by the scale; finals [0] optimizer
comptime Q_GS_STEP = 42           # step(optimizer, params, grads, max_norm=None): finals [0] max_norm [1] optimizer
comptime Q_GS_UPDATE = 43         # update(new_scale=None): finals [0] new_scale
# One query per method (the C functions find a method by its op and query: get_growth_interval and set_growth_interval
# shared get_scale's and set_growth_factor's, so the C call ran theirs; a hidden `which` word told them apart only
# where the caller passed it, and is gone)
comptime Q_GS_GET = 44            # get_scale
comptime Q_GS_SET = 45            # set_growth_factor(new_factor): finals [0] the value
comptime Q_GS_GET_GROWTH_FACTOR = 46
comptime Q_GS_GET_BACKOFF_FACTOR = 47
comptime Q_GS_GET_GROWTH_INTERVAL = 48
comptime Q_GS_IS_ENABLED = 49
comptime Q_GS_SET_BACKOFF_FACTOR = 50   # set_backoff_factor(new_factor): finals [0] the value
comptime Q_GS_SET_GROWTH_INTERVAL = 51  # set_growth_interval(new_interval): finals [0] the value
# lane dist-optim (2026-12-07): the distributed optimizer
comptime Q_STEP_ALL_REDUCE = 31   # step_all_reduce(replica_grads, max_norm=None, world_size=None): params then R*J grads
comptime Q_JOIN = 32              # join(address, ranks, world_size, name=None, connect_timeout=60, timeout=120)
comptime Q_LEAVE = 33             # leave(): the Coordinator's "done"; returns the rounds committed

# ---- export blocks (attributes)
comptime B_T = MEMBER_BLOCK_FAMILY             # t (int64)
comptime B_LR = MEMBER_BLOCK_FAMILY + 1        # lr (float64)
comptime B_LR_USED = MEMBER_BLOCK_FAMILY + 2   # lr_ (float64; NaN None)
comptime B_TOTAL_NORM = MEMBER_BLOCK_FAMILY + 3  # total_norm_ (float64; NaN None)
comptime B_CLIP_COEF = MEMBER_BLOCK_FAMILY + 4   # clip_coef_ (float64; NaN None)
comptime B_PACKED = MEMBER_BLOCK_FAMILY + 5    # packed_ (int64: -1 None, 0, 1)
comptime B_RESIDENT = MEMBER_BLOCK_FAMILY + 6  # resident_ (uint8)
comptime B_N_TOTAL = MEMBER_BLOCK_FAMILY + 7   # n_total (int64)
comptime B_FIRST = MEMBER_BLOCK_FAMILY + 8     # exp_avg / Lion exp_avg / state[0] (float32 [n])
comptime B_SECOND = MEMBER_BLOCK_FAMILY + 9    # exp_avg_sq / square_avg / sum / state[1] (float32 [n])
comptime B_THIRD = MEMBER_BLOCK_FAMILY + 10    # state[2] (float32 [n])
comptime B_INIT = MEMBER_BLOCK_FAMILY + 11     # buf_initialized (int32 [J])
comptime B_SCHEDULE = MEMBER_BLOCK_FAMILY + 12  # lr_schedule (int64 C handle; 0 None)
comptime B_FLAGS = MEMBER_BLOCK_FAMILY + 13    # LAMB flags (int64)
comptime B_COUNT = 15
# rt4r2-walk (2026-12-08): by name only (never in a by-index walk), EVERY group's step state as float32 words
# (`_state_words`), core/schema/nn_optim.json step_state_, hashed by digest_: the blocks above serve group 0's moments
# only, so a grouped optimizer's later groups, amsgrad's max_exp_avg_sq, the sequence optimizers' carried scalars
# `sc` and Adafactor's per-tensor buffers past the third decided later steps but moved no digest
comptime B_STATE_ALL = MEMBER_BLOCK_FAMILY + 14

comptime _CAPABILITIES = MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT
comptime _CHUNK = 64
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _RESULTS = MutPointer[List[ResultArray], MutUntrackedOrigin]
comptime _ARRAY_INOUT = 512

# the sequence door's class codes (bindings/sequence_optimizer_native_door.mojo `seq_class`): RMSprop 0, Adagrad 1,
# Lion 2, Adamax 3, NAdam 4, Adafactor 5, LAMB 6
comptime _SEQ_RMSPROP = 0
comptime _SEQ_ADAGRAD = 1
comptime _SEQ_LION = 2
comptime _SEQ_ADAMAX = 3
comptime _SEQ_NADAM = 4
comptime _SEQ_ADAFACTOR = 5
comptime _SEQ_LAMB = 6


def optim_kind_name(kind: Int) -> String:
    if kind == OPTIM_SGD:
        return String("SGD")
    if kind == OPTIM_ADAM:
        return String("Adam")
    if kind == OPTIM_ADAMW:
        return String("AdamW")
    if kind == OPTIM_RMSPROP:
        return String("RMSprop")
    if kind == OPTIM_ADAGRAD:
        return String("Adagrad")
    if kind == OPTIM_LION:
        return String("Lion")
    if kind == OPTIM_ADAFACTOR:
        return String("Adafactor")
    if kind == OPTIM_LAMB:
        return String("LAMB")
    if kind == OPTIM_ADAMAX:
        return String("Adamax")
    if kind == OPTIM_NADAM:
        return String("NAdam")
    if kind == OPTIM_GRAD_SCALER:
        return String("GradScaler")
    return String("ParamGroup")


def _seq_class(kind: Int) -> Int:
    """The sequence door's class code of a member kind 3 .. 9."""
    if kind == OPTIM_RMSPROP:
        return _SEQ_RMSPROP
    if kind == OPTIM_ADAGRAD:
        return _SEQ_ADAGRAD
    if kind == OPTIM_LION:
        return _SEQ_LION
    if kind == OPTIM_ADAMAX:
        return _SEQ_ADAMAX
    if kind == OPTIM_NADAM:
        return _SEQ_NADAM
    if kind == OPTIM_ADAFACTOR:
        return _SEQ_ADAFACTOR
    return _SEQ_LAMB


@always_inline
def _torch(kind: Int) -> Bool:
    return kind <= OPTIM_ADAMW


# ---------------------------------------------------------------- the column's tables (resolved at compile time)


@always_inline
def _opt_table() -> NativeDescriptorCall:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return optimizer_host_v1
    else:
        return optimizer_gpu_v1


@always_inline
def _seq_table() -> NativeDescriptorCall:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return seq_opt_host_v1
    else:
        return seq_opt_device_v1


# ---------------------------------------------------------------- the state


struct TorchGroup(Copyable, Movable, Defaultable):
    """One registry of SGD / Adam / AdamW (one per parameter group; an optimizer without groups has one): the
    door's owner fields (`params` registry, `offsets`, `n_total`, `buf_initialized`, `_m`, `_v`, `t`, the hyper
    words) and its native control (`handle`, `pristine`, `host_fresh`)."""
    var first: Int            # the group's first tensor in the held params
    var count: Int            # its tensors
    var nbytes: List[Int]     # bytes per tensor (the registry)
    var ranks: List[Int]
    var shapes: List[Int]     # every tensor's extents, back to back
    var offsets: List[Int32]  # J + 1
    var init: List[Int32]     # J (buf_initialized)
    var n_total: Int
    var m: List[Float32]      # the host mirrors (empty: not allocated; lazy, as the door's)
    var v: List[Float32]
    var t: Int
    var hyper: OptHyper
    var handle: Int
    var pristine: Bool
    var host_fresh: Bool
    var params_device: Bool
    var grads_device: Bool
    # options as given (the grouped state_dict's param_groups), presence of each
    var betas_given: Bool
    # fast-kernels2 (2026-12-07): the group's max_exp_avg_sq host array under amsgrad (OptimSlot.amsgrad; n_total
    # floats, zero filled on first need; state_dict writes it, load_state_dict reads it when the checkpoint has it);
    # empty otherwise. late-fix: with a device slot it is a mirror like `m` / `v` (stale while `host_fresh` is
    # False; the slot took it at its first amsgrad step); with a host slot or none the step updates it in place
    var vmax: List[Float32]

    def __init__(out self):
        self.first = 0
        self.count = 0
        self.nbytes = List[Int]()
        self.ranks = List[Int]()
        self.shapes = List[Int]()
        self.offsets = List[Int32]()
        self.init = List[Int32]()
        self.n_total = 0
        self.m = List[Float32]()
        self.v = List[Float32]()
        self.t = 0
        self.hyper = OptHyper(0, 0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.handle = -1
        self.pristine = True
        self.host_fresh = True
        self.params_device = False
        self.grads_device = False
        self.betas_given = False
        self.vmax = List[Float32]()


struct OptimSlot(Movable, Defaultable):
    # Movable only: `step_call` (List[OptimizerStepCall]) is not copyable; a slot is moved into its store, never copied
    var kind: Int
    var bound: Bool
    # ---- the torch trio
    var groups: List[TorchGroup]
    var grouped: Bool
    var accumulation: Int
    var resident_wanted: Int
    var has_sched: Bool
    var sched: LrSpec
    var sched_handle: Int
    var sched_member: Int
    var sched_door: Int       # the schedule's door code (read once where the schedule is taken, never per step)
    # old-python-core r2 F13: the construction's explicit device word ("gpu" / "cpu"; "" for None), stored once by
    # `optim_member_device_set` and compared with a schedule's own word where a schedule is taken (never per step)
    var device_word: String
    var base: OptHyper        # the constructor's options (a group's keys are applied over them at bind)
    var amsgrad: Bool         # fast-kernels2: Adam / AdamW amsgrad=True (a fast GPU library only; read once at NEW)
    var lr: Float64           # the optimizer-wide lr (an ungrouped optimizer's group 0 reads it)
    var lr_used: Float64      # lr_ (NaN: None)
    var total_norm: Float64   # total_norm_ (NaN: None)
    var clip_coef: Float64    # clip_coef_ (NaN: None)
    var packed: Int           # packed_ (-1 None)
    # ---- the sequence optimizers
    var seq: Int              # the door's class code
    var words: List[Int64]    # the 9 state words (sequence/opt_public.mojo W_*)
    var handles: List[Int64]  # the resident handles (one, or one per tensor for Adafactor)
    var slots: List[List[Float32]]  # the state buffers (3, LAMB 2; Adafactor 2 per tensor: row / variance, col)
    var sc: List[Float32]     # the carried host scalars (3, LAMB 2)
    var fp: List[Float64]     # the six element-wise scalars (`_fp`), or Adafactor's / LAMB's
    var seq_kind: Int         # `_kind` (sequence/ops OPT_*)
    var flags: Int            # `_flags`
    var options: List[String]  # the stored option names (state_dict's "options")
    var option_values: List[Float64]
    var n_total: Int
    var sizes: List[Int]
    var ranks: List[Int]
    var shapes: List[Int]
    # ---- scratch kept across calls (Care: cleared, capacity kept)
    var step_call: List[OptimizerStepCall]
    var a: List[Int]
    var p: List[Int]
    var f: List[Float64]
    var cast: List[List[Float32]]
    var lr_word: List[Float32]  # the schedule's lr of the next step (one word, kept)
    var output: NativeCallOutput
    # ---- export words
    var w_i64: List[Int64]
    var w_f64: List[Float64]
    var w_u8: List[UInt8]
    var export_f32: List[Float32]
    var export_i32: List[Int32]
    var scalars: List[Float64]
    # ---- lane mixed-precision2: the GradScaler (kind 11; empty lists for every other kind)
    var scaler: AmpScaler
    var gs_grads: List[Int]
    var gs_counts: List[Int]
    # ---- lane dist-optim: the all-reduce (placed at the first step_all_reduce, kept; empty and untouched by every
    # other method)
    var ar_plan: List[DevicePlan]     # the optimizer device plan, read once
    var ar_devices: AllReduceDevices  # per-device staging, placed once per (n, replicas, form)
    var ar_out: List[Float32]         # the mean (n) or this worker's quotients (replicas x n)
    var ar_parts: List[Int]           # replica gradient addresses (R x J), refilled in place
    var ar_offsets: List[Int]         # J + 1 flat offsets, refilled in place
    var ar_addr: List[Int]            # the step's array block (params, then the reduced gradient's slices)
    var ar_ranks: List[Int64]
    var ar_shapes: List[Int]
    var ar_dtypes: List[Int64]
    var ar_digest_addr: List[Int]
    var ar_digest_bytes: List[Int]
    var worker: OptimizerWorker
    # lane w600 (S1), w600a: constructed over a Sequential's own parameters (module=; training/module_live_params.mojo):
    # the model's handle, its layout and the views' kept lists; live.handle 0: bound to the caller's arrays
    var live: ModuleLive

    def __init__(out self):
        self.live = ModuleLive()
        self.kind = 0
        self.bound = False
        self.groups = List[TorchGroup]()
        self.grouped = False
        self.accumulation = 1
        self.resident_wanted = -1
        self.has_sched = False
        self.sched = LrSpec(-1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
        self.sched_handle = 0
        self.sched_member = 0
        self.sched_door = 0
        self.device_word = String("")
        self.base = OptHyper(0, 0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.amsgrad = False
        self.lr = 0.0
        self.lr_used = _nan()
        self.total_norm = _nan()
        self.clip_coef = _nan()
        self.packed = -1
        self.seq = -1
        self.words = List[Int64](length=9, fill=Int64(0))
        self.handles = List[Int64]()
        self.slots = List[List[Float32]]()
        self.sc = List[Float32]()
        self.fp = List[Float64]()
        self.seq_kind = 0
        self.flags = 0
        self.options = List[String]()
        self.option_values = List[Float64]()
        self.n_total = 0
        self.sizes = List[Int]()
        self.ranks = List[Int]()
        self.shapes = List[Int]()
        self.step_call = List[OptimizerStepCall]()
        self.a = List[Int]()
        self.p = List[Int]()
        self.f = List[Float64]()
        self.cast = List[List[Float32]]()
        self.lr_word = List[Float32](length=1, fill=Float32(0))
        self.output = NativeCallOutput()
        self.w_i64 = List[Int64](length=1, fill=Int64(0))
        self.w_f64 = List[Float64](length=1, fill=0.0)
        self.w_u8 = List[UInt8](length=1, fill=UInt8(0))
        self.export_f32 = List[Float32]()
        self.export_i32 = List[Int32]()
        self.scalars = List[Float64](length=8, fill=0.0)
        self.scaler = AmpScaler()
        self.gs_grads = List[Int]()
        self.gs_counts = List[Int]()
        self.ar_plan = List[DevicePlan]()
        self.ar_devices = AllReduceDevices()
        self.ar_out = List[Float32]()
        self.ar_parts = List[Int]()
        self.ar_offsets = List[Int]()
        self.ar_addr = List[Int]()
        self.ar_ranks = List[Int64]()
        self.ar_shapes = List[Int]()
        self.ar_dtypes = List[Int64]()
        self.ar_digest_addr = List[Int]()
        self.ar_digest_bytes = List[Int]()
        self.worker = OptimizerWorker()


@always_inline
def _nan() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF8000000000000))


@always_inline
def _is_nan(x: Float64) -> Bool:
    return x != x


# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as OptimStore /
# _slot_address / _mint / _lookup (same lock, same handle words, same refusals, chunk 64 kept). The generic store takes
# a Movable-only state since lane stores-rest (its chunks are built cell by cell, as this file's were). FREE's state
# (its lists, worker, all-reduce staging) is now dropped after the store's unlock (was: under it). V4 / 4: the slot
# moved (generation / live from the slot to the store's cell; the store became MemberStoreTable[OptimSlot]). V3 / 3:
# OptimSlot gained `device_word` (old-python-core r2 F13); V2 / 2: lane concurrency. V5 / 5 (lane w600, S1): OptimSlot
# gained `live`, the binding to a Sequential's own parameters (lane w600a: ModuleLive's fields are the model's handle,
# its layout and the views' kept lists; the export buffer is gone; V5 was never released with the earlier layout).
comptime _STORE = MemberStore[OptimSlot, "MojolearnNnOptimMemberStoreV5", 5, "NN_OPTIM", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[OptimSlot, MutUntrackedOrigin]


# ---------------------------------------------------------------- the call's words


@fieldwise_init
struct _Words(ImplicitlyCopyable, Movable):
    var address: Int
    var count: Int

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[k]

    def int_word(self, k: Int, default: Int) -> Int:
        return Int(self.word(k, Float64(default)))

    def state_word(self, k: Int) -> Tuple[Int, Int]:
        """A "state_words" pack at k .. k + 4: (the member state word, the C handle); (0, 0) for None."""
        if self.word(k, 0.0) == 0.0:
            return (0, 0)
        var member = self.int_word(k + 1, 0) + (self.int_word(k + 2, 0) << 32)
        var handle = self.int_word(k + 3, 0) + (self.int_word(k + 4, 0) << 32)
        return (member, handle)


struct _Vals(ImplicitlyCopyable, Movable):
    """The admit method's FINALS (core/member_abi.mojo `values`), in schema order."""
    var at: Int
    var n: Int

    def __init__(out self, at: Int, n: Int):
        self.at = at
        self.n = n

    def kind(self, k: Int) -> Int:
        if k < 0 or k >= self.n or self.at == 0:
            return SCHEMA_VALUE_NONE
        return _VP(unsafe_from_address=self.at)[k].kind

    def nil(self, k: Int) -> Bool:
        return self.kind(k) == SCHEMA_VALUE_NONE

    def real(self, k: Int, what: String) raises -> Float64:
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
            return _VP(unsafe_from_address=self.at)[k].number
        raise Error("TypeError: " + what + " must be a real number")

    def integer(self, k: Int, what: String) raises -> Int:
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            return Int(_VP(unsafe_from_address=self.at)[k].integer)
        raise Error("TypeError: " + what + " must be an integer")

    def handles(self, k: Int) -> List[Int]:
        """An ESTIMATOR or ESTIMATOR_LIST value's C handles (empty: None)."""
        var out = List[Int]()
        var kind = self.kind(k)
        if kind != SCHEMA_VALUE_ESTIMATOR and kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            return out^
        ref v = _VP(unsafe_from_address=self.at)[k]
        for j in range(len(v.handles)):  # driver-loop: over the given states (construction, once)
            out.append(Int(v.handles[j]))
        return out^

    def dict_number(self, k: Int, key: String, mut found: Bool) -> Float64:
        found = False
        if self.kind(k) != SCHEMA_VALUE_DICT:
            return 0.0
        ref v = _VP(unsafe_from_address=self.at)[k]
        for j in range(len(v.keys)):  # small-loop(the checkpoint's numeric leaves, once per load)
            if v.keys[j] == key:
                found = True
                return v.numbers[j]
        return 0.0


struct _Arrays(ImplicitlyCopyable, Movable):
    """The call's ARRAY BLOCK (core/member_abi.mojo `arrays` .. `array_keys`), borrowed for the call."""
    var arrays: Int
    var count: Int
    var ranks: Int
    var shapes: Int
    var dtypes: Int
    var keys: Int

    def __init__(out self, call: _CallPtr):
        self.arrays = call[].arrays
        self.count = call[].array_count
        self.ranks = call[].array_ranks
        self.shapes = call[].array_shapes
        self.dtypes = call[].array_dtypes
        self.keys = call[].array_keys

    def address(self, i: Int) -> Int:
        return _IP(unsafe_from_address=self.arrays)[i]

    def rank(self, i: Int) -> Int:
        return Int(_I64P(unsafe_from_address=self.ranks)[i])

    def dim(self, i: Int, axis: Int) -> Int:
        var shape = _IP(unsafe_from_address=self.shapes)[i]
        return Int(_I64P(unsafe_from_address=shape)[axis])

    def dtype(self, i: Int) -> Int:
        return Int(_I64P(unsafe_from_address=self.dtypes)[i]) & MEMBER_DTYPE_MASK

    def elements(self, i: Int) -> Int:
        var n = 1
        for axis in range(self.rank(i)):  # small-loop(a tensor's rank: at most 8)
            n *= self.dim(i, axis)
        return n

    def name(self, i: Int) -> String:
        if self.keys == 0:
            return String("")
        var c = _IP(unsafe_from_address=self.keys)[i]
        if c == 0:
            return String("")
        var n = 0
        var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=c)
        while p[n] != 0:  # small-loop(one array name's bytes)
            n += 1
        # a name is only compared with the member's own keys: bytes that are not UTF-8 match none (refused as missing)
        return String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=p, length=n)))

    def find(self, key: String) -> Int:
        for i in range(self.count):  # small-loop(the named arrays of one load, once per load)
            if self.name(i) == key:
                return i
        return -1


def _dtype_name(code: Int) -> String:
    if code == MEMBER_F64:
        return String("float64")
    if code == MEMBER_I32:
        return String("int32")
    if code == MEMBER_I64:
        return String("int64")
    if code == MEMBER_U8:
        return String("uint8")
    if code == 6:
        return String("float16")
    if code == 7:
        return String("bfloat16")
    return String("float32") if code == MEMBER_F32 else String("dtype code ") + String(code)


def _shape_text(arr: _Arrays, i: Int) -> String:
    var text = String("(")
    for axis in range(arr.rank(i)):  # small-loop(a tensor's rank)
        if axis > 0:
            text += ", "
        text += String(arr.dim(i, axis))
    if arr.rank(i) == 1:
        text += ","
    return text + ")"


@always_inline
def _f32_ok(arr: _Arrays, i: Int) -> Bool:
    """True exactly when `_check_f32` admits array i (float32, not empty). The per-step loops test this first and
    build the refusal's names only on a refusal (audit-nn: the door built no text per tensor; the first C form built
    the optimizer's name, the call's `where` and each microbatch's label on every step)."""
    return arr.dtype(i) == MEMBER_F32 and arr.elements(i) >= 1


def _step_where(op_device: Bool, a_count: Int) -> String:
    """The step method's name in a refusal (built only when one is raised)."""
    if a_count > 1:
        return String("step_accumulated")
    return String("step_device") if op_device else String("step")


def _query_where(query: Int) -> String:
    if query == Q_STEP:
        return String("step")
    return String("step_device") if query == Q_STEP_DEVICE else String("step_accumulated")


def optim_grad_count_text(kind: Int, query: Int, grouped: Bool, given: Int, count: Int) -> String:
    """The refusal of a gradient list whose length is not the parameter count. Lane nn-gaps2 (checks-c gap 7): a
    grouped optimizer counts in the old door's words, "parameters across the groups" (e8b04101e1^
    bindings/optimizer_native_router_door.mojo `_pg_slices` :1078-1079); an ungrouped one in
    bindings/optimizer_public_door.mojo:712's, "parameter tensors". Built on the refusal path only."""
    var what = String(" parameters across the groups") if grouped else String(" parameter tensors")
    return ("ValueError: mojolearn." + optim_kind_name(kind) + "." + _query_where(query) + ": " + String(given)
            + " gradients for " + String(count) + what)


def _grads_label(a_count: Int, mb: Int) -> String:
    return String("grads") if a_count == 1 else "microbatch_grads[" + String(mb) + "]"


def _check_f32(arr: _Arrays, i: Int, j: Int, name: String, where: String) raises:
    """training/optimizer_input_plan.mojo `_check_view`'s refusals over a C array (dense, C order: the layout check
    always passes; an array lent read-only cannot be expressed through C)."""
    var code = arr.dtype(i)
    if code == 6 or code == 7:
        raise Error("NotImplementedError: mojolearn." + where + ": MIXED PRECISION IS NOT COVERED. Every buffer on this "
            + "surface is float32 and there is no float16 or "
            + "bfloat16 anywhere in the two profiles: no master-weight copy, no loss scaler, no autocast, and no gated "
            + "measurement of what a half-precision accumulation would do to the bits. A float16 array is REFUSED BY NAME "
            + "here rather than upcast, because upcasting it silently would answer a question about float32 and label it "
            + "as an answer about float16.")
    if code != MEMBER_F32:
        raise Error("TypeError: mojolearn." + where + ": " + name + "[" + String(j) + "] has dtype " + _dtype_name(code)
            + "; this surface is float32 only and refuses rather than casts, because a cast changes which "
            + "arithmetic answered and leaves the label unchanged. Pass float32 arrays")
    if arr.elements(i) < 1:
        raise Error("ValueError: mojolearn." + where + ": " + name + "[" + String(j) + "] is empty, shape "
            + _shape_text(arr, i) + "; an empty tensor is REFUSED and not skipped -- the clip would fold a zero-length "
            + "GEMM. Leave empty tensors out of the list")


# ---------------------------------------------------------------- results


def _put(call: _CallPtr, var field: ResultArray):
    if call[].result_sink == 0:
        return
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


def _put_nesting(call: _CallPtr, nesting: ResultNesting):
    """(lane core-state, rows 13 and 30) the RESULT's nesting fields (core/result_store.mojo THE NESTING OF A DOTTED
    RESULT), appended after its fields: which containers are lists / tuples and their counts, which rank-1 leaves are
    a list or a tuple of numbers. Was decided by every adapter (Python `_nest_flat`: "a rank-1 field a list, a
    one-element field its number", lossy for a one-element array; `_list_of_items`'s count from the held arrays).
    Once per state_dict / state read."""
    var fields = nesting.fields()
    for i in range(len(fields)):  # small-loop(the three reserved fields)
        _put(call, fields[i].copy())


def _put_f64(call: _CallPtr, name: String, x: Float64):
    var data = List[UInt8](length=8, fill=0)
    _F64P(unsafe_from_address=Int(data.unsafe_ptr()))[0] = x
    _put(call, ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^))


def _put_i64(call: _CallPtr, name: String, x: Int):
    var data = List[UInt8](length=8, fill=0)
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[0] = Int64(x)
    _put(call, ResultArray(name.copy(), MEMBER_I64, 0, 1, 0, data^))


def _put_u8(call: _CallPtr, name: String, x: Bool):
    var data = List[UInt8](length=1, fill=UInt8(1) if x else UInt8(0))
    _put(call, ResultArray(name.copy(), MEMBER_U8, 0, 1, 0, data^))


def _put_f32s(call: _CallPtr, name: String, src: Int, n: Int):
    """A float32 vector field: one copy of n floats (the door's copy_array of the same buffer)."""
    var data = List[UInt8](length=max(n, 0) * 4, fill=0)
    if n > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src),
                      count=n * 4)
    _put(call, ResultArray(name.copy(), MEMBER_F32, 1, n, 0, data^))


def _put_i32s(call: _CallPtr, name: String, src: Int, n: Int):
    var data = List[UInt8](length=max(n, 0) * 4, fill=0)
    if n > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src),
                      count=n * 4)
    _put(call, ResultArray(name.copy(), MEMBER_I32, 1, n, 0, data^))


def _put_i64s(call: _CallPtr, name: String, values: List[Int]):
    var data = List[UInt8](length=len(values) * 8, fill=0)
    var dst = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(a group's parameter indices, once per state_dict)
        dst[k] = Int64(values[k])
    _put(call, ResultArray(name.copy(), MEMBER_I64, 1, len(values), 0, data^))


def _put_pair(call: _CallPtr, name: String, a: Float64, b: Float64):
    var data = List[UInt8](length=16, fill=0)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    dst[0] = a
    dst[1] = b
    _put(call, ResultArray(name.copy(), MEMBER_F64, 1, 2, 0, data^))


# ---------------------------------------------------------------- one table call with the slot's kept words


def _table(entry: NativeDescriptorCall, slot: _SlotPtr, operation: Int) raises -> Int:
    """One operation of a table over the slot's kept `a` / `p` / `f` lists and its kept output words: no allocation
    per call (core/native_descriptor_call.mojo `native_descriptor_call_spans`)."""
    var result = native_descriptor_call_spans(entry, operation, Int(slot[].a.unsafe_ptr()), len(slot[].a),
        Int(slot[].p.unsafe_ptr()), len(slot[].p), Int(slot[].f.unsafe_ptr()), len(slot[].f), slot[].output)
    _ = slot[].a.unsafe_ptr()
    _ = slot[].p.unsafe_ptr()
    _ = slot[].f.unsafe_ptr()
    return result


# ---------------------------------------------------------------- NEW


def _module_word(kind: Int) -> Int:
    """The NEW word of an optimizer kind's `module` (a "state_words" pack of five words, after every other word of
    the kind: core/schema/nn_optim.json, lane w600a); -1 for ParamGroup and GradScaler, which take no model."""
    if kind == OPTIM_SGD or kind == OPTIM_ADAM or kind == OPTIM_ADAMW:
        return 15  # after Adam's amsgrad word 14
    if kind == OPTIM_PARAM_GROUP or kind == OPTIM_GRAD_SCALER:
        return -1
    return 12  # the sequence optimizers: after LAMB's last word 11


def _new_module(mut slot: OptimSlot, w: _Words) raises:
    """The construction's `module` (lane w600a): the models' C handles kept (`module_live_bind`; the construction holds
    them, the schema's "keep"), their layouts read at the bind. The list's words (core/member_schema.mojo, the
    ESTIMATOR_LIST state_words pack): word `at` the count n, then each handle's low32 and high32. Once per
    construction. Lane w605a: SGD / Adam / AdamW take at most 120 models (their words 16 .. 255; word 256 is
    `groups`), refused in words beyond (the count word itself is never overwritten)."""
    var at = _module_word(slot.kind)
    if at < 0:
        return
    var n = w.int_word(at, 0)
    if n < 1:
        return
    if _torch(slot.kind) and at + 1 + 2 * n > _GROUPS_WORD:
        raise Error("ValueError: mojolearn." + optim_kind_name(slot.kind) + ": module takes at most "
            + String((_GROUPS_WORD - at - 1) // 2) + " models, got " + String(n) + "; group them in fewer "
            + "optimizers (one optimizer over several models packs their tensors in one update)")
    var handles = List[Int](capacity=n)
    for i in range(n):  # small-loop(the models given: one to a few)
        handles.append(w.int_word(at + 1 + 2 * i, 0) + (w.int_word(at + 2 + 2 * i, 0) << 32))
    module_live_bind(slot.live, handles)


comptime _GROUPS_WORD = 256  # lane w605: the NEW word of `groups` (nn_optim.json, clear of the module list's words)


def _new_groups(mut slot: OptimSlot, w: _Words) raises:
    """The construction's `groups` (lane w605; the torch trio): ParamGroup specifications over the models of `module`,
    kept for the bind (`_bind` reads them when its own call names none). The list's words as `_new_module`'s. Refused
    in words without `module` (an optimizer over arrays takes torch's list of group dicts as `params`). Once per
    construction."""
    var n = w.int_word(_GROUPS_WORD, 0)
    if n < 1:
        return
    if slot.live.handle == 0:
        raise Error("TypeError: mojolearn." + optim_kind_name(slot.kind) + ": groups= names the tensors of the models "
            + "given as module=; an optimizer over arrays takes its parameter groups as params, a list of dicts with "
            + "'params' and per-group options, as torch.optim takes them")
    slot.live.group_handles = List[Int](capacity=n)
    for i in range(n):  # small-loop(the groups given: a few)
        slot.live.group_handles.append(w.int_word(_GROUPS_WORD + 1 + 2 * i, 0)
                                       + (w.int_word(_GROUPS_WORD + 2 + 2 * i, 0) << 32))


def _new(call: _CallPtr) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: an NN_OPTIM member takes its NEW words")
    var w = _Words(call[].params, call[].param_count)
    var kind = w.int_word(0, -1)
    if kind < 0 or kind >= OPTIM_KIND_COUNT:
        raise Error("member ABI: unknown NN_OPTIM member kind " + String(kind))
    var slot = OptimSlot()
    slot.kind = kind
    if kind == OPTIM_PARAM_GROUP:
        call[].state = _STORE.mint(slot^)
        return
    if kind == OPTIM_GRAD_SCALER:
        # lane mixed-precision2: GradScaler(init_scale=2.**16, growth_factor=2.0, backoff_factor=0.5,
        # growth_interval=2000, enabled=True), torch's asserts when enabled (autograd/amp_words.mojo)
        amp_scaler_open(slot.scaler, w.word(1, 65536.0), w.word(2, 2.0), w.word(3, 0.5), w.word(4, 2000.0),
                        w.word(5, 1.0) != 0.0)
        call[].state = _STORE.mint(slot^)
        # a session's Program.fit(grad_scaler=) finds the scaler by its state word (autograd/amp_scaler.mojo THE
        # REGISTRY); the slot never moves while it lives
        var sp = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        amp_scaler_register(call[].state, Int(MutPointer(to=sp[].scaler)))
        return
    var name = optim_kind_name(kind)
    if _torch(kind):
        # optimizer_constructor_start / optimizer_configuration (bindings/optimizer_native_router_door.mojo :296-336),
        # in their order: accumulation, maximize (a bool: the schema's kind texts), nesterov, betas
        var accumulation = w.int_word(6, 1)
        optimizer_validate_accumulation(kind, accumulation)
        var g = TorchGroup()
        var maximize = w.word(7, 0.0) != 0.0
        if kind == OPTIM_SGD:
            var nesterov = w.word(5, 0.0) != 0.0
            if nesterov:
                optimizer_validate_nesterov_momentum(w.word(2, 0.0))
                optimizer_validate_nesterov_dampening(w.word(3, 0.0))
            g.hyper = OptHyper(kind, 1 if nesterov else 0, maximize, w.word(1, 1e-3), 0.9, 0.999, 1e-8, w.word(4, 0.0),
                               w.word(2, 0.0), w.word(3, 0.0), 0.0)
        else:
            g.hyper = OptHyper(kind, 0, maximize, w.word(1, 1e-3), w.word(2, 0.9), w.word(3, 0.999), w.word(4, 1e-8),
                               w.word(5, 0.0), 0.0, 0.0, 0.0)
            # fast-kernels2 (2026-12-07): amsgrad (word 14: None -1, False 0, True 1). An identical library refuses
            # any given value with the words the schema refused it with before (identical unchanged); so does the
            # CPU column, whose optimizer table has no amsgrad step. A fast GPU library runs
            # training/adam_amsgrad_fast.mojo for True. Read once here, never per step.
            var ams = w.word(14, -1.0)
            if ams >= 0.0:
                comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
                    optimizer_keyword_refusal("amsgrad", "Adam")
                elif MEMBER_ROUTE_COLUMN_HOST:
                    raise Error("TypeError: mojolearn." + name + ": amsgrad= is served by a fast GPU library; "
                        + "this CPU library has no amsgrad step")
                else:
                    slot.amsgrad = ams != 0.0
        slot.accumulation = accumulation
        slot.resident_wanted = w.int_word(8, -1)
        slot.lr = g.hyper.lr
        var schedule = w.state_word(9)
        if schedule[0] != 0:
            # a spec value: read ONCE here (docs/plans/C_LIBRARY_NN_SURFACE.md 4.3), never per step
            slot.sched = nn2b_schedule_spec(schedule[0])
            slot.sched_door = nn2b_schedule_door_kind(schedule[0])
            slot.has_sched = True
            slot.sched_member = schedule[0]
            slot.sched_handle = schedule[1]
        slot.base = g.hyper
        slot.groups.append(g^)
        _new_module(slot, w)
        _new_groups(slot, w)  # lane w605: parameter groups over the models (every language)
        call[].state = _STORE.mint(slot^)
        return
    # the sequence optimizers (bindings/sequence_optimizer_native_door.mojo `seq_construct`, its checks in order)
    slot.seq = _seq_class(kind)
    slot.lr = w.word(1, 0.0)
    slot.fp = List[Float64](length=6, fill=0.0)
    if kind == OPTIM_RMSPROP:
        slot.fp[1] = w.word(2, 0.99)
        slot.fp[2] = w.word(3, 1e-8)
        slot.fp[3] = w.word(4, 0.0)
        slot.fp[4] = w.word(5, 0.0)
        slot.flags = 1 if w.word(6, 0.0) != 0.0 else 0
        slot.seq_kind = 3
        slot.options = ["alpha", "eps", "weight_decay", "momentum", "centered"]
        slot.option_values = [slot.fp[1], slot.fp[2], slot.fp[3], slot.fp[4], Float64(slot.flags)]
    elif kind == OPTIM_ADAGRAD:
        slot.fp[0] = w.word(2, 0.0)
        slot.fp[3] = w.word(3, 0.0)
        slot.fp[5] = w.word(4, 0.0)
        slot.fp[2] = w.word(5, 1e-10)
        slot.seq_kind = 4
        slot.options = ["lr_decay", "weight_decay", "initial_accumulator_value", "eps"]
        slot.option_values = [slot.fp[0], slot.fp[3], slot.fp[5], slot.fp[2]]
    elif kind == OPTIM_LION or kind == OPTIM_ADAMAX or kind == OPTIM_NADAM:
        slot.fp[0] = w.word(2, 0.9)
        slot.fp[1] = w.word(3, 0.99 if kind == OPTIM_LION else 0.999)
        if kind == OPTIM_ADAMAX and not (0.0 <= slot.fp[0] < 1.0 and 0.0 <= slot.fp[1] < 1.0):
            raise Error("ValueError: Adamax betas must lie in [0, 1)")
        if kind == OPTIM_LION:
            slot.fp[3] = w.word(4, 0.0)
            slot.options = ["betas.0", "betas.1", "weight_decay"]
            slot.option_values = [slot.fp[0], slot.fp[1], slot.fp[3]]
        else:
            slot.fp[2] = w.word(4, 1e-8)
            slot.fp[3] = w.word(5, 0.0)
            if kind == OPTIM_NADAM:
                slot.fp[4] = w.word(6, 4e-3)
                if slot.fp[4] < 0:
                    raise Error("ValueError: NAdam momentum_decay must be >= 0")
                slot.flags = 1 if w.word(7, 0.0) != 0.0 else 0
                slot.options = ["betas.0", "betas.1", "eps", "weight_decay", "momentum_decay", "decoupled_weight_decay"]
                slot.option_values = [slot.fp[0], slot.fp[1], slot.fp[2], slot.fp[3], slot.fp[4], Float64(slot.flags)]
            else:
                slot.options = ["betas.0", "betas.1", "eps", "weight_decay"]
                slot.option_values = [slot.fp[0], slot.fp[1], slot.fp[2], slot.fp[3]]
        # `_kind`: kind + 5 of the door's class code (Lion 7, Adamax 8, NAdam 9)
        slot.seq_kind = slot.seq + 5
    elif kind == OPTIM_ADAFACTOR:
        var beta2_decay = w.word(2, -0.8)
        var d = w.word(6, 1.0)
        var decay = w.word(7, 0.0)
        if beta2_decay > 0 or d < 1 or slot.lr < 0 or decay < 0:
            raise Error("ValueError: Adafactor requires beta2_decay <= 0, d >= 1 and nonnegative lr/weight_decay")
        var eps0 = w.word(3, 0.0) if w.word(4, 0.0) != 0.0 else 1.1920928955078125e-7
        # fp: [beta2_decay, eps0, eps1, d, weight_decay] (seq_step's Adafactor floats after lr)
        slot.fp = [beta2_decay, eps0, w.word(5, 1e-3), d, decay]
        slot.flags = 1 if w.word(8, 0.0) != 0.0 else 0
    else:
        # LAMB
        var first = w.word(3, 0.9)
        var second = w.word(4, 0.999)
        if not (0.0 <= first < 1.0 and 0.0 <= second < 1.0):
            raise Error("ValueError: LAMB betas must lie in [0, 1)")
        var clip_given = w.word(9, 1.0) != 0.0
        # fp: [beta1, beta2, eps, weight_decay, max_grad_norm (1.0 when None)]
        slot.fp = [first, second, w.word(5, 1e-6), w.word(6, 0.01), w.word(8, 1.0) if clip_given else 1.0]
        # the LAMB words (seq_optimizer_init): trust_clip, always_adapt, grad_averaging, bias_correction, has clip
        slot.flags = ((1 if w.word(10, 0.0) != 0.0 else 0) | (2 if w.word(11, 0.0) != 0.0 else 0)
                      | (4 if w.word(7, 1.0) != 0.0 else 0) | (8 if w.word(2, 1.0) != 0.0 else 0)
                      | (16 if clip_given else 0))
    _new_module(slot, w)
    call[].state = _STORE.mint(slot^)


# ---------------------------------------------------------------- bind_params (the registry, once)


def _bind(slot: _SlotPtr, call: _CallPtr) raises:
    """`bind_params(*params, groups=None)`: the registry of the held parameters, built ONCE (the door's
    `optimizer_prepare_registry` / `pg_training_construct` / `seq_construct`'s size reading). A second bind is
    set_params(params=...) of Python: the state starts over, as the door's rebuild."""
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var name = optim_kind_name(slot[].kind)
    if slot[].bound:
        _close(slot)
    var J = arr.count
    if _torch(slot[].kind):
        if J == 0:
            # the deleted door's refusal (old bindings/optimizer_public_door.mojo:376-380 `as_seq_views`, lane
            # deleted-doors-audit): a registry of zero tensors was built and every step answered nothing
            raise Error("ValueError: mojolearn." + name + ": params is empty; there is nothing to do and an "
                + "empty parameter registry is refused rather than answered; pass at least one parameter")
        var group_handles = v.handles(0)
        if len(group_handles) == 0 and slot[].live.handle != 0:
            # lane w605: the construction's `groups` over its models (every language's form; Python's dicts come here
            # as the bind call's own)
            group_handles = slot[].live.group_handles.copy()
        var base = slot[].base
        var groups = List[TorchGroup]()
        if len(group_handles) == 0:
            var g = TorchGroup()
            g.hyper = base
            g.first = 0
            g.count = J
            groups.append(g^)
        else:
            var at = 0
            var members = List[List[Int]]()
            for gi in range(len(group_handles)):  # driver-loop: over parameter groups (construction, once)
                var spec = param_group_read(group_handles[gi])
                var gw = "mojolearn." + name + ": param_groups[" + String(gi) + "]"
                if spec.count < 0:
                    raise Error("ValueError: " + gw + " has no 'params'")
                var g = TorchGroup()
                g.hyper = base
                _apply_torch(spec, slot[].kind, gi, g.hyper, g.betas_given)
                g.first = at
                g.count = spec.count
                var ids = List[Int]()
                for k in range(spec.count):  # driver-loop: over one group's arrays (construction, once)
                    if at + k < J:
                        ids.append(arr.address(at + k))
                members.append(ids^)
                at += spec.count
                groups.append(g^)
            if at != J:
                raise Error("ValueError: mojolearn." + name + ": the groups name " + String(at) + " parameters and "
                    + String(J) + " arrays were given")
            # autograd/nn_pg.mojo pg_check_membership (the door's call), over the arrays' addresses: a parameter in one
            # group, no group empty
            _ = pg_check_membership(members)
        for gi in range(len(groups)):  # driver-loop: over parameter groups (construction, once)
            _registry(groups[gi], arr, name)
        slot[].groups = groups^
        slot[].grouped = len(group_handles) > 0
        slot[].bound = True
        return
    # the sequence optimizers: sizes, the shape rules, SO_INIT, the state buffers
    if len(v.handles(0)) > 0:
        raise Error("TypeError: mojolearn." + name + ": parameter groups are not supported by this optimizer")
    slot[].sizes = List[Int](capacity=J)
    slot[].ranks = List[Int](capacity=J)
    slot[].shapes = List[Int]()
    for i in range(J):  # driver-loop: over the parameter tensors (construction, once)
        if arr.dtype(i) != MEMBER_F32:
            raise Error("TypeError: sequence params must be C-contiguous float32 buffers")
        var n = arr.elements(i)
        var rank = arr.rank(i)
        if slot[].kind == OPTIM_LAMB and n < 1:
            raise Error("TypeError: LAMB params must be nonempty")
        if slot[].kind == OPTIM_ADAFACTOR and rank != 1 and rank != 2:
            raise Error("NotImplementedError: Adafactor parameters must have one or two dimensions")
        slot[].sizes.append(n)
        slot[].ranks.append(rank)
        for axis in range(rank):  # small-loop(a tensor's rank)
            slot[].shapes.append(arr.dim(i, axis))
    slot[].words = List[Int64](length=9, fill=Int64(0))
    var nh = J if slot[].kind == OPTIM_ADAFACTOR else 1
    slot[].handles = List[Int64](length=nh, fill=Int64(-1))
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].p.append(Int(slot[].words.unsafe_ptr()))
    slot[].p.append(2 if slot[].kind == OPTIM_ADAFACTOR else (1 if slot[].kind == OPTIM_LAMB else 0))
    slot[].p.append(J)
    for i in range(J):  # driver-loop: over the parameter tensors (construction, once)
        slot[].p.append(slot[].sizes[i])
    if slot[].kind == OPTIM_ADAFACTOR:
        slot[].p.append(slot[].flags)
    elif slot[].kind == OPTIM_LAMB:
        for bit in range(5):  # small-loop(the five LAMB flag words)
            slot[].p.append(1 if (slot[].flags & (1 << bit)) != 0 else 0)
    var n = _table(_seq_table(), slot, SO_INIT)
    if slot[].kind != OPTIM_ADAFACTOR and slot[].kind != OPTIM_LAMB and n < 1:
        raise Error("ValueError: sequence optimizer has no parameters")
    slot[].n_total = n
    slot[].slots = List[List[Float32]]()
    if slot[].kind == OPTIM_ADAFACTOR:
        var at = 0
        for i in range(J):  # driver-loop: over Adafactor's factored state per tensor (construction, once)
            var rank = slot[].ranks[i]
            var rows = slot[].shapes[at]
            slot[].slots.append(List[Float32](length=max(rows, 1), fill=Float32(0)))
            if rank == 2:
                slot[].slots.append(List[Float32](length=max(slot[].shapes[at + 1], 1), fill=Float32(0)))
            else:
                slot[].slots.append(List[Float32]())
            at += rank
    else:
        var k = 2 if slot[].kind == OPTIM_LAMB else 3
        for i in range(k):  # small-loop(two or three state buffers)
            # Adagrad's accumulator starts at initial_accumulator_value rounded once to float32 (the door's fb-optim)
            var fill = Float32(slot[].fp[5]) if slot[].kind == OPTIM_ADAGRAD and i == 1 else Float32(0)
            slot[].slots.append(List[Float32](length=max(n, 1), fill=fill))
        slot[].sc = List[Float32](length=k, fill=Float32(1.0))
    slot[].bound = True


def _registry(mut g: TorchGroup, arr: _Arrays, name: String) raises:
    """One group's registry over arrays [first, first + count) (optimizer_prepare_registry: check_views, the offsets,
    the init words; the moments lazy)."""
    g.nbytes = List[Int](capacity=g.count)
    g.ranks = List[Int](capacity=g.count)
    g.shapes = List[Int]()
    for j in range(g.count):  # driver-loop: over the group's parameter tensors (construction, once)
        var i = g.first + j
        _check_f32(arr, i, j, "params", name)
        g.nbytes.append(arr.elements(i) * 4)
        g.ranks.append(arr.rank(i))
        for axis in range(arr.rank(i)):  # small-loop(a tensor's rank)
            g.shapes.append(arr.dim(i, axis))
    g.offsets = List[Int32](length=g.count + 1, fill=Int32(0))
    g.n_total = registry_offsets(g.nbytes, I32P(unsafe_from_address=Int(g.offsets.unsafe_ptr())))
    g.init = List[Int32](length=max(g.count, 1), fill=Int32(0))
    g.m = List[Float32]()
    g.v = List[Float32]()
    g.vmax = List[Float32]()
    g.t = 0
    g.handle = -1
    g.pristine = True
    g.host_fresh = True


def _close(slot: _SlotPtr):
    """Release the tables' slots this optimizer opened (the door's finalize / `optimizer_owner_close`). Never raises."""
    _live_release(slot)  # lane w605: a bound optimizer's block in the model's library (nothing otherwise)
    if slot[].worker.joined:
        # lane dist-optim: a joined optimizer freed mid-run drops its connection (the Coordinator refuses the group)
        optimizer_worker_close(slot[].worker)
    if _torch(slot[].kind):
        for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups
            var h = slot[].groups[gi].handle
            if h >= 0:
                slot[].a.clear()
                slot[].p.clear()
                slot[].f.clear()
                slot[].p.append(h)
                try:
                    _ = _table(_opt_table(), slot, OPT_NATIVE_CLOSE)
                except:
                    pass
                slot[].groups[gi].handle = -1
        return
    if slot[].bound and slot[].seq >= 0:
        slot[].a.clear()
        slot[].p.clear()
        slot[].f.clear()
        slot[].p.append(Int(slot[].words.unsafe_ptr()))
        slot[].p.append(Int(slot[].handles.unsafe_ptr()))
        slot[].p.append(len(slot[].handles))
        try:
            _ = _table(_seq_table(), slot, SO_CLOSE)
        except:
            pass


# ---------------------------------------------------------------- the torch trio's step


def _need_bound(slot: _SlotPtr) raises:
    if not slot[].bound:
        raise Error("RuntimeError: mojolearn." + optim_kind_name(slot[].kind) + ": the parameters were not handed "
            + "over (bind_params is the adapter's call after construction)")


def _held_params(slot: _SlotPtr, arr: _Arrays, J: Int, query: Int) raises:
    """The held params at the head of the array block must still be the registry (a caller can resize its own arrays
    between steps: training/optimizer_public_common.mojo `registry_check`'s words), float32, not empty."""
    if arr.count < J:
        raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + _query_where(query)
            + ": the parameters were not "
            + "handed over with the call (" + String(arr.count) + " arrays for " + String(J) + " parameters)")


def _grad_f64_admit(slot: _SlotPtr, g: TorchGroup, arr: _Arrays, i: Int, j: Int, s: Int, op_device: Bool,
                    a_count: Int) raises:
    """A float64 gradient `i` (the group's tensor `j`; `s` its offset in the group's shapes) of a step that writes
    nothing into it: its shape checked as a float32 one is, then converted ONCE into tensor j's kept float32 scratch
    (`_cast_f32_into`, the conversion the sequence step uses; the scratch kept across steps, so no allocation after the
    first), whose address the step reads. Only reached for a float64 gradient: the float32 path never calls it."""
    if arr.elements(i) < 1:
        raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ": grads[" + String(j) + "] is empty, "
            + "shape " + _shape_text(arr, i) + "; an empty tensor is REFUSED and not skipped")
    var same = arr.rank(i) == g.ranks[j]
    if same:
        for axis in range(g.ranks[j]):  # small-loop(a tensor's rank)
            if arr.dim(i, axis) != g.shapes[s + axis]:
                same = False
    if not same:
        raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + _step_where(op_device, a_count)
            + ": grads[" + String(j) + "] has shape " + _shape_text(arr, i) + ", params[" + String(j) + "] has "
            + _shape_text(arr, g.first + j))
    while len(slot[].cast) <= j:  # small-loop(the kept scratch lists, grown once)
        slot[].cast.append(List[Float32]())
    _cast_f32_into(arr, i, arr.elements(i), "gradient", slot[].cast[j])
    ref req = slot[].step_call[0].request
    req.g_addr.append(Int(slot[].cast[j].unsafe_ptr()))
    req.g_bytes.append(g.nbytes[j])


def _fill_step(slot: _SlotPtr, g: TorchGroup, arr: _Arrays, first_grad: Int, grads_per: Int, a_count: Int,
               max_norm: Float64, tokens: Int, op_device: Bool, g_mode: Int) raises:
    """The kept `PublicStep` of group `g` (door_step's request; the door's checks over the C arrays). Its lists are
    cleared and refilled in place: no allocation after the first step."""
    if len(slot[].step_call) == 0:
        slot[].step_call.append(OptimizerStepCall(PublicStep()))
    ref req = slot[].step_call[0].request
    # audit-nn: no text built per step (the optimizer's name, `where`, the microbatch labels are made only when a
    # refusal is raised: `_f32_ok` first)
    req.p_addr.clear()
    req.p_bytes.clear()
    req.g_addr.clear()
    req.g_bytes.clear()
    var at = 0
    for j in range(g.count):  # driver-loop: over the group's parameter tensors (one view check each, as the door)
        var i = g.first + j
        if not _f32_ok(arr, i):
            _check_f32(arr, i, j, "params", optim_kind_name(slot[].kind))
        var n = arr.elements(i)
        if n * 4 != g.nbytes[j] or arr.rank(i) != g.ranks[j]:
            raise Error("ValueError: mojolearn optimizer step: the parameter tensors hold " + String(n)
                + " floats now and held " + String(g.nbytes[j] // 4) + " when this optimizer was built; a parameter "
                + "buffer was resized underneath its registry")
        req.p_addr.append(arr.address(i))
        req.p_bytes.append(g.nbytes[j])
        at += g.ranks[j]
    if g_mode == GRADS_HOST:
        for mb in range(a_count):  # driver-loop: over microbatches
            var base = first_grad + mb * grads_per + g.first
            var s = 0
            for j in range(g.count):  # driver-loop: over the group's gradient tensors
                var i = base + j
                if not _f32_ok(arr, i):
                    if arr.dtype(i) == MEMBER_F64 and max_norm <= 0.0 and a_count == 1:
                        # (Andrew, 2026-12-14: "Accept FP64 gradients through a common core conversion where semantics
                        # permit"): a float64 gradient of a step that writes nothing into it (no max_norm clip) is
                        # converted once, here, into this tensor's kept float32 scratch; the float32 path above and
                        # below is unchanged. With max_norm the clip writes the gradients in place, so float64 is
                        # refused below (`_check_f32`): an in-place update is never lost in a copy
                        _grad_f64_admit(slot, g, arr, i, j, s, op_device, a_count)
                        s += g.ranks[j]
                        continue
                    if arr.dtype(i) == MEMBER_F64 and max_norm > 0.0:
                        raise Error("TypeError: mojolearn." + optim_kind_name(slot[].kind) + ".step: grads["
                            + String(j) + "] is float64 and max_norm clips the gradients in place: give float32 "
                            + "gradients (an in-place update is never written into a converted copy)")
                    _check_f32(arr, i, j, _grads_label(a_count, mb), optim_kind_name(slot[].kind))
                var same = arr.rank(i) == g.ranks[j]
                if same:
                    for axis in range(g.ranks[j]):  # small-loop(a tensor's rank)
                        if arr.dim(i, axis) != g.shapes[s + axis]:
                            same = False
                if not same:
                    raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "."
                        + _step_where(op_device, a_count) + ": grads[" + String(j) + "] has shape "
                        + _shape_text(arr, i) + ", params[" + String(j) + "] has " + _shape_text(arr, g.first + j))
                req.g_addr.append(arr.address(i))
                req.g_bytes.append(g.nbytes[j])
                s += g.ranks[j]
    req.j = g.count
    req.t = g.t
    req.hyper = g.hyper
    req.hyper.max_norm = max_norm
    req.has_sched = slot[].has_sched
    req.sched = slot[].sched
    req.n_total = g.n_total
    req.offsets = Int(g.offsets.unsafe_ptr())
    req.init = Int(g.init.unsafe_ptr())
    req.g_mode = g_mode
    req.a_count = a_count
    req.tokens = tokens
    req.handle = g.handle
    req.resident_wanted = slot[].resident_wanted
    req.pristine = g.pristine
    req.m_addr = Int(g.m.unsafe_ptr()) if len(g.m) == g.n_total else 0
    req.v_addr = Int(g.v.unsafe_ptr()) if len(g.v) == g.n_total else 0
    req.p_dev = g.params_device
    req.g_dev = g.grads_device
    req.device_op = op_device


def _host_moments(mut g: TorchGroup):
    """`host_moments`: the host mirrors, zero filled, on first need."""
    if len(g.m) != g.n_total:
        g.m = List[Float32](length=g.n_total, fill=Float32(0))
    if len(g.v) != g.n_total:
        g.v = List[Float32](length=g.n_total, fill=Float32(0))


def _step_group(slot: _SlotPtr, gi: Int) raises -> PublicStepOut:
    """One group's table step (the request filled by `_fill_step`); its results into the group."""
    if slot[].resident_wanted == 0:
        _host_moments(slot[].groups[gi])
        slot[].step_call[0].request.m_addr = Int(slot[].groups[gi].m.unsafe_ptr())
        slot[].step_call[0].request.v_addr = Int(slot[].groups[gi].v.unsafe_ptr())
    if slot[].amsgrad:
        # fast-kernels2: the group's max_exp_avg_sq, zero filled on first need (one Bool test per step otherwise)
        ref gg = slot[].groups[gi]
        if len(gg.vmax) != gg.n_total:
            gg.vmax = List[Float32](length=gg.n_total, fill=Float32(0))
        slot[].step_call[0].request.amsgrad = True
        slot[].step_call[0].request.vmax_addr = Int(gg.vmax.unsafe_ptr())
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].a.append(Int(slot[].step_call.unsafe_ptr()))
    _ = _table(_opt_table(), slot, OPT_NATIVE_STEP)
    var out = slot[].step_call[0].result
    slot[].groups[gi].t = out.t
    slot[].groups[gi].handle = out.handle
    slot[].groups[gi].host_fresh = out.handle < 0
    slot[].groups[gi].grads_device = out.g_dev
    return out


def _step_torch(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """step / step_accumulated / step_device (door_step's arguments and assignments; grouped: one clip over every
    group's gradients, then each group's step with no clip, as pg_training_operation)."""
    _need_bound(slot)
    if slot[].grouped and query != Q_STEP:
        # the deleted door's refusal (old bindings/optimizer_native_router_door.mojo:693-695, lane deleted-doors-audit):
        # the grouped branch below runs a plain step only; step_device / step_accumulated reached it with their own
        # array layouts (resident grads: J arrays, read past the block's end). One compare per step
        raise Error("ValueError: an optimizer with parameter groups takes step(grads, max_norm) only "
            + "(no step_device or accumulated step)")
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    # audit-nn: the optimizer's name and the method's `where` are built only inside a refusal (was: twice per step)
    var J = 0
    for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups
        J += slot[].groups[gi].count
    var op_device = query == Q_STEP_DEVICE
    var p_dev = slot[].groups[0].params_device
    if op_device and not p_dev:
        raise Error("RuntimeError: mojolearn." + optim_kind_name(slot[].kind)
            + ".step_device: call params_to_device() first")
    # the max_norm word (finals: step [max_norm], step_device [max_norm], step_accumulated [tokens, max_norm])
    var mn_at = 1 if query == Q_STEP_ACCUMULATED else 0
    var max_norm = 0.0
    if not v.nil(mn_at):
        max_norm = v.real(mn_at, "max_norm")
        if not (max_norm > 0.0):
            raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + _query_where(query)
                + ": max_norm must be > 0 or None, got "
                + String(max_norm) + "; None is how 'no clipping' is spelled")
    var a_count = 1
    var tokens = -1
    var g_mode = GRADS_HOST
    if query == Q_STEP_ACCUMULATED:
        if (arr.count - J) % max(J, 1) != 0:
            raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ".step_accumulated: the microbatch gradient lists must each "
                + "hold one gradient per parameter")
        a_count = (arr.count - J) // max(J, 1)
        if a_count != slot[].accumulation:
            raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ".step_accumulated: " + String(a_count)
                + " microbatch gradient lists for accumulation_steps=" + String(slot[].accumulation) + "; the count is "
                + "part of the run's numerical specification; pass one gradient list per microbatch")
        if not v.nil(0):
            tokens = v.integer(0, "tokens")
        if a_count > 1 and not v.nil(0) and tokens < 1:
            raise Error("ValueError: mojolearn.accumulate_grads: tokens must be >= 1")
    elif op_device and arr.count == J:
        g_mode = GRADS_RESIDENT
    else:
        var given = arr.count - J
        if given != J:
            raise Error(optim_grad_count_text(slot[].kind, query, slot[].grouped, given, J))
    _held_params(slot, arr, J, query)
    if slot[].grouped:
        # ONE clip over every group's gradients in group order (contract 3.5), in place; then each group's step
        var total = _nan()
        if max_norm > 0.0:
            var clip = List[OptimizerClipCall]()
            var addresses = List[Int](capacity=J)
            var nbytes = List[Int](capacity=J)
            for i in range(J):  # driver-loop: over every group's gradient tensors
                if not _f32_ok(arr, J + i):
                    _check_f32(arr, J + i, i, "grads", optim_kind_name(slot[].kind))
                addresses.append(arr.address(J + i))
                nbytes.append(arr.elements(J + i) * 4)
            clip.append(OptimizerClipCall(addresses^, nbytes^, Float32(max_norm)))
            slot[].a.clear()
            slot[].p.clear()
            slot[].f.clear()
            slot[].a.append(Int(clip.unsafe_ptr()))
            _ = _table(_opt_table(), slot, OPT_NATIVE_CLIP)
            total = Float64(clip[0].norm)
            _ = clip^
        for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups (each its own step)
            _fill_step(slot, slot[].groups[gi], arr, J, J, 1, 0.0, -1, False, GRADS_HOST)
            var out = _step_group(slot, gi)
            slot[].lr_used = Float64(out.lr)
        slot[].total_norm = total
        if not _is_nan(total):
            _put_f64(call, "total_norm", total)
        return
    _fill_step(slot, slot[].groups[0], arr, J, J, a_count, max_norm, tokens, op_device, g_mode)
    var out = _step_group(slot, 0)
    if out.clip_ran:
        slot[].total_norm = Float64(out.total_norm)
        slot[].clip_coef = Float64(out.coef)
        _put_f64(call, "total_norm", slot[].total_norm)
    else:
        slot[].total_norm = _nan()
        slot[].clip_coef = _nan()
    slot[].lr_used = Float64(out.lr)
    if slot[].has_sched:
        slot[].lr = Float64(out.lr)
        slot[].groups[0].hyper.lr = slot[].lr
    if out.packed >= 0:
        slot[].packed = out.packed


def _io_torch(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """params_resident_available / params_to_device / params_to_host / grads_to_device / grads_to_host
    (`_optimizer_io_admitted`: the io op over the tensors given; grouped: each group's own io in group order)."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var op = 0 if query == Q_PARAMS_RESIDENT else (1 if query == Q_PARAMS_TO_DEVICE else (
        2 if query == Q_PARAMS_TO_HOST else (3 if query == Q_GRADS_TO_DEVICE else 4)))
    if slot[].grouped and op >= 3:
        raise Error("ValueError: an optimizer with parameter groups moves its parameters only (params_to_device, "
            + "params_to_host); it takes step(grads, max_norm), not grads_to_device or step_device")
    var last = 1 if op == 0 else len(slot[].groups)
    for gi in range(last):  # driver-loop: over parameter groups (each its own io call)
        ref g = slot[].groups[gi]
        if op == 2 and not g.params_device:
            continue
        if len(slot[].step_call) == 0:
            slot[].step_call.append(OptimizerStepCall(PublicStep()))
        ref req = slot[].step_call[0].request
        req.g_addr.clear()
        req.g_bytes.clear()
        if op != 0:
            # the held params (op 1 / 2) or the gradients (op 3 / 4): one per tensor of the registry; the label and
            # the optimizer's name are built only inside a refusal (audit-nn)
            if arr.count != g.count and not slot[].grouped:
                raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ": "
                    + (String("params") if op <= 2 else String("grads"))
                    + " does not match the optimizer's registry ("
                    + String(g.count) + " tensors, " + String(g.n_total) + " floats)")
            for j in range(g.count):  # driver-loop: over the group's tensors
                var i = g.first + j
                if not _f32_ok(arr, i):
                    _check_f32(arr, i, j, String("params") if op <= 2 else String("grads"),
                               optim_kind_name(slot[].kind))
                req.g_addr.append(arr.address(i))
                req.g_bytes.append(arr.elements(i) * 4)
        req.j = g.count
        req.n_total = g.n_total
        req.offsets = Int(g.offsets.unsafe_ptr())
        req.handle = g.handle
        req.resident_wanted = slot[].resident_wanted
        req.pristine = g.pristine
        req.m_addr = Int(g.m.unsafe_ptr()) if len(g.m) == g.n_total else 0
        req.v_addr = Int(g.v.unsafe_ptr()) if len(g.v) == g.n_total else 0
        slot[].step_call[0].operation = op
        slot[].step_call[0].tensor = 0
        slot[].a.clear()
        slot[].p.clear()
        slot[].f.clear()
        slot[].a.append(Int(slot[].step_call.unsafe_ptr()))
        _ = _table(_opt_table(), slot, OPT_NATIVE_IO)
        g.handle = slot[].step_call[0].handle
        if op == 0:
            _put_u8(call, "available", slot[].step_call[0].value != 0)
            return
        if op == 1:
            g.params_device = True
        elif op == 3:
            g.grads_device = True


def _download_moments(slot: _SlotPtr, gi: Int) raises:
    """`_sync_host`: the slot's state into the host mirrors when they are stale (one download)."""
    _live_state_down(slot)  # lane w605: a bound optimizer's state from its block in the model's library (one read)
    ref g = slot[].groups[gi]
    if not (g.handle >= 0 and not g.host_fresh):
        _host_moments(g)
        return
    _host_moments(g)
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].p.append(g.handle)
    slot[].p.append(Int(g.m.unsafe_ptr()))
    slot[].p.append(Int(g.v.unsafe_ptr()))
    slot[].p.append(g.n_total)
    _ = _table(_opt_table(), slot, OPT_NATIVE_DOWNLOAD)
    if slot[].amsgrad:
        # late-fix: max_exp_avg_sq comes down with the moments, at the same stale read (never per step)
        if len(slot[].groups[gi].vmax) != slot[].groups[gi].n_total:
            slot[].groups[gi].vmax = List[Float32](length=slot[].groups[gi].n_total, fill=Float32(0))
        _vmax_io(slot, gi, OPT_IO_VMAX_DOWN, Int(slot[].groups[gi].vmax.unsafe_ptr()))
    slot[].groups[gi].host_fresh = True


def _vmax_io(slot: _SlotPtr, gi: Int, op: Int, addr: Int) raises:
    """late-fix (2026-12-07): amsgrad's max_exp_avg_sq between the host words at `addr` (n_total floats) and the
    group's slot (OPT_IO_VMAX_DOWN at a stale read, OPT_IO_VMAX_UP at a load_state_dict), through the table's io
    call; nothing without a slot. The step request's handle, n_total and vmax_addr are refilled by every step."""
    var handle = slot[].groups[gi].handle
    if handle < 0:
        return
    if len(slot[].step_call) == 0:
        slot[].step_call.append(OptimizerStepCall(PublicStep()))
    slot[].step_call[0].request.handle = handle
    slot[].step_call[0].request.n_total = slot[].groups[gi].n_total
    slot[].step_call[0].request.vmax_addr = addr
    slot[].step_call[0].operation = op
    slot[].step_call[0].tensor = 0
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].a.append(Int(slot[].step_call.unsafe_ptr()))
    _ = _table(_opt_table(), slot, OPT_NATIVE_IO)


def _upload_moments(slot: _SlotPtr, gi: Int, m: Int, v: Int) raises:
    """`_store_moments`: the mirrors into the slot (nothing without one)."""
    ref g = slot[].groups[gi]
    if g.handle < 0:
        return
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].p.append(g.handle)
    slot[].p.append(m)
    slot[].p.append(v)
    slot[].p.append(g.n_total)
    _ = _table(_opt_table(), slot, OPT_NATIVE_UPLOAD)


def _state_dict_torch(slot: _SlotPtr, call: _CallPtr) raises:
    """`state_dict()` (door_state STATE_DICT; grouped: pg_training_operation's {"state": {gi: ...}, "param_groups":
    [...]}), flattened into dotted RESULT fields (the manifest's "python_result": "flat_dict" rebuilds the dict)."""
    _need_bound(slot)
    var at = 0
    # lane core-state (row 13): the grouped layout's forms from the core (param_groups a list of the groups, each
    # group's params a list, its betas a tuple; "state" a mapping keyed by the group's integer index, the default)
    var nesting = ResultNesting()
    if slot[].grouped:
        nesting.as_list(String("param_groups"), len(slot[].groups))
    for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups
        _download_moments(slot, gi)
        slot[].groups[gi].pristine = False
        ref g = slot[].groups[gi]
        var prefix = String("") if not slot[].grouped else "state." + String(gi) + "."
        _put_i64(call, prefix + "t", g.t)
        _put_f32s(call, prefix + "exp_avg", Int(g.m.unsafe_ptr()), g.n_total)
        _put_f32s(call, prefix + "exp_avg_sq", Int(g.v.unsafe_ptr()), g.n_total)
        if slot[].amsgrad:
            # fast-kernels2: torch's state key for amsgrad (zeros before the first step)
            if len(g.vmax) != g.n_total:
                g.vmax = List[Float32](length=g.n_total, fill=Float32(0))
            _put_f32s(call, prefix + "max_exp_avg_sq", Int(g.vmax.unsafe_ptr()), g.n_total)
        _put_i32s(call, prefix + "buf_initialized", Int(g.init.unsafe_ptr()), g.count)
        if slot[].grouped:
            var gp = "param_groups." + String(gi) + "."
            var indices = List[Int](capacity=g.count)
            for k in range(g.count):  # driver-loop: over one group's parameters
                indices.append(at + k)
            at += g.count
            nesting.as_list(gp + "params", len(indices))
            _put_i64s(call, gp + "params", indices)
            _put_f64(call, gp + "lr", g.hyper.lr)
            _put_f64(call, gp + "weight_decay", g.hyper.weight_decay)
            if slot[].kind == OPTIM_SGD:
                _put_f64(call, gp + "momentum", g.hyper.momentum)
                _put_f64(call, gp + "dampening", g.hyper.dampening)
                _put_u8(call, gp + "nesterov", g.hyper.nesterov != 0)
            else:
                nesting.as_tuple(gp + "betas", 2)
                _put_pair(call, gp + "betas", g.hyper.beta1, g.hyper.beta2)
                _put_f64(call, gp + "eps", g.hyper.eps)
    _put_nesting(call, nesting)


def _cast_f32(arr: _Arrays, i: Int, n: Int, what: String) raises -> List[Float32]:
    """`optimizer_state_array` / `seq_cast`: a checkpoint array of any real dtype, n elements, as float32 (one copy:
    the optimizer keeps its own, as Python's)."""
    var out = List[Float32]()
    _cast_f32_into(arr, i, n, what, out)
    return out^


def _cast_f32_into(arr: _Arrays, i: Int, n: Int, what: String, mut out: List[Float32]) raises:
    """`_cast_f32` into a kept list (resized only when its length differs: the sequence step's per-step gradient
    cast reuses one scratch per tensor). The dtype is resolved ONCE, outside the element loop (audit-nn: was a dtype
    branch per element)."""
    if arr.elements(i) != n:
        raise Error("ValueError: optimizer " + what + " does not match the optimizer registry")
    var code = arr.dtype(i)
    if n > 0 and code != MEMBER_F32 and code != MEMBER_F64 and code != MEMBER_I32 and code != MEMBER_I64 and (
            code != MEMBER_U8):
        raise Error("TypeError: optimizer checkpoint requires native numeric storage")
    if len(out) != max(n, 1):
        out = List[Float32](length=max(n, 1), fill=Float32(0))
    var dst = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
    var src = arr.address(i)
    if code == MEMBER_F32:
        if n > 0:
            unsafe_memcpy(dest=dst, src=_F32P(unsafe_from_address=src), count=n)
    elif code == MEMBER_F64:
        var p = _F64P(unsafe_from_address=src)
        for k in range(n):  # admission: the checkpoint's elements cast once (the door's optimizer_state_cast)
            dst[k] = Float32(p[k])
    elif code == MEMBER_I32:
        var p = _I32P(unsafe_from_address=src)
        for k in range(n):  # admission: one cast pass
            dst[k] = Float32(p[k])
    elif code == MEMBER_I64:
        var p = _I64P(unsafe_from_address=src)
        for k in range(n):  # admission: one cast pass
            dst[k] = Float32(p[k])
    else:
        var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        for k in range(n):  # admission: one cast pass
            dst[k] = Float32(p[k])


def _cast_i32(arr: _Arrays, i: Int, n: Int) raises -> List[Int32]:
    if arr.elements(i) != n:
        raise Error("ValueError: buf_initialized does not match the optimizer parameter registry")
    var out = List[Int32](length=max(n, 1), fill=Int32(0))
    var code = arr.dtype(i)
    var src = arr.address(i)
    if n > 0 and code != MEMBER_I32 and code != MEMBER_I64 and code != MEMBER_F32 and code != MEMBER_F64 and (
            code != MEMBER_U8):
        raise Error("TypeError: optimizer checkpoint requires native numeric storage")
    # audit-nn: the dtype resolved once, outside the element loop (was a branch per element)
    if code == MEMBER_I32:
        for k in range(n):  # admission: one init word per tensor (once per load)
            out[k] = _I32P(unsafe_from_address=src)[k]
    elif code == MEMBER_I64:
        for k in range(n):  # admission: one init word per tensor (once per load)
            out[k] = Int32(_I64P(unsafe_from_address=src)[k])
    elif code == MEMBER_F32:
        for k in range(n):  # admission: one init word per tensor (once per load)
            out[k] = Int32(Int(_F32P(unsafe_from_address=src)[k]))
    elif code == MEMBER_F64:
        for k in range(n):  # admission: one init word per tensor (once per load)
            out[k] = Int32(Int(_F64P(unsafe_from_address=src)[k]))
    elif code == MEMBER_U8:
        for k in range(n):  # admission: one init word per tensor (once per load)
            out[k] = Int32(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)[k])
    return out^


def _load_torch(slot: _SlotPtr, call: _CallPtr) raises:
    """`load_state_dict(state)` (door_load_state / optimizer_load_buffers; grouped: every check before any change,
    then each group's options, then its state). Finals [0] the DICT of the state's numeric leaves; the arrays by
    their dotted names."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var name = optim_kind_name(slot[].kind)
    var n_groups = len(slot[].groups)
    # every check first (a refusal leaves the optimizer as it was)
    var ms = List[List[Float32]]()
    var vs = List[List[Float32]]()
    var inits = List[List[Int32]]()
    var ts = List[Int]()
    var xs = List[List[Float32]]()
    # lane old-python-core r2 F12 (old bindings/optimizer_native_router_door.mojo:1246-1248): a saved state with MORE
    # groups than this optimizer is refused in the door's words (it loaded silently: the loop below reads only this
    # optimizer's groups; FEWER groups are refused there, in the same words). One name lookup per grouped load; the
    # saved groups are counted only when refusing
    if slot[].grouped and arr.find("state." + String(n_groups) + ".exp_avg") >= 0:
        var saved = n_groups + 1
        while arr.find("state." + String(saved) + ".exp_avg") >= 0:  # small-loop(the saved groups past ours, refusal)
            saved += 1
        raise Error("ValueError: the state has " + String(saved) + " parameter groups and this optimizer has "
                    + String(n_groups))
    for gi in range(n_groups):  # driver-loop: over parameter groups (every check before any change)
        ref g = slot[].groups[gi]
        var prefix = String("") if not slot[].grouped else "state." + String(gi) + "."
        if slot[].grouped and arr.find(prefix + "exp_avg") < 0:
            # lane old-python-core r2 F12: FEWER saved groups (groups 0 .. gi-1 saved, none after) in the door's count
            # words (old :1246-1248); a gap (a later group saved) keeps its own words. Looked up only when refusing
            var later = False
            for gj in range(gi + 1, n_groups):  # small-loop(this optimizer's later groups, refusal only)
                if arr.find("state." + String(gj) + ".exp_avg") >= 0:
                    later = True
                    break
            if not later:
                raise Error("ValueError: the state has " + String(gi) + " parameter groups and this optimizer has "
                            + String(n_groups))
            raise Error("ValueError: the state has no entry for parameter group " + String(gi))
        var found_t = False
        var t = v.dict_number(0, prefix + "t", found_t)
        if not found_t:
            raise Error("KeyError: 't'")
        var ia = arr.find(prefix + "exp_avg")
        var ib = arr.find(prefix + "exp_avg_sq")
        var ic = arr.find(prefix + "buf_initialized")
        if ia < 0:
            raise Error("KeyError: 'exp_avg'")
        if ib < 0:
            raise Error("KeyError: 'exp_avg_sq'")
        if ic < 0:
            raise Error("KeyError: 'buf_initialized'")
        var three: List[Int] = [ia, ib, ic]
        for k in range(3):  # small-loop(three checkpoint arrays)
            if arr.rank(three[k]) != 1 or arr.elements(three[k]) < 1:
                raise Error("ValueError: optimizer checkpoint arrays must be nonempty one-dimensional buffers")
        if arr.elements(ia) != g.n_total:
            raise Error("ValueError: mojolearn." + name + ".load_state_dict: exp_avg holds " + String(arr.elements(ia))
                + " floats, this optimizer's registry is " + String(g.n_total))
        if arr.elements(ib) != g.n_total:
            raise Error("ValueError: mojolearn." + name + ".load_state_dict: exp_avg_sq holds "
                + String(arr.elements(ib)) + " floats, this optimizer's registry is " + String(g.n_total))
        ms.append(_cast_f32(arr, ia, g.n_total, "exp_avg"))
        vs.append(_cast_f32(arr, ib, g.n_total, "exp_avg_sq"))
        inits.append(_cast_i32(arr, ic, g.count))
        ts.append(Int(t))
        # fast-kernels2: max_exp_avg_sq under amsgrad when the checkpoint has it; a checkpoint written without
        # amsgrad loads with zeros (its absence is no refusal); ignored without amsgrad
        var ix = arr.find(prefix + "max_exp_avg_sq") if slot[].amsgrad else -1
        if ix >= 0:
            if arr.rank(ix) != 1 or arr.elements(ix) != g.n_total:
                raise Error("ValueError: mojolearn." + name + ".load_state_dict: max_exp_avg_sq holds "
                    + String(arr.elements(ix)) + " floats, this optimizer's registry is " + String(g.n_total))
            xs.append(_cast_f32(arr, ix, g.n_total, "max_exp_avg_sq"))
        elif slot[].amsgrad:
            xs.append(List[Float32](length=g.n_total, fill=Float32(0)))
        else:
            xs.append(List[Float32]())
    for gi in range(n_groups):  # driver-loop: over parameter groups (options, then state)
        if slot[].grouped:
            _load_group_options(slot, gi, v)
        _upload_moments(slot, gi, Int(ms[gi].unsafe_ptr()), Int(vs[gi].unsafe_ptr()))
        if slot[].amsgrad:
            # late-fix: the loaded max_exp_avg_sq into the group's device slot, once per load (a host slot keeps
            # the member's words, swapped in below; no slot yet: its first amsgrad step uploads them)
            _vmax_io(slot, gi, OPT_IO_VMAX_UP, Int(xs[gi].unsafe_ptr()))
        ref g = slot[].groups[gi]
        swap(g.m, ms[gi])
        swap(g.v, vs[gi])
        swap(g.init, inits[gi])
        swap(g.vmax, xs[gi])
        g.t = ts[gi]
        g.pristine = False
        g.host_fresh = True


def _load_group_options(slot: _SlotPtr, gi: Int, v: _Vals) raises:
    """A grouped load's options of group gi (optimizer_set_params of the member with the saved keys)."""
    ref h = slot[].groups[gi].hyper
    var gp = "param_groups." + String(gi) + "."
    var found = False
    var x = v.dict_number(0, gp + "lr", found)
    if found:
        h.lr = x
    x = v.dict_number(0, gp + "weight_decay", found)
    if found:
        h.weight_decay = x
    if slot[].kind == OPTIM_SGD:
        x = v.dict_number(0, gp + "momentum", found)
        if found:
            h.momentum = x
        x = v.dict_number(0, gp + "dampening", found)
        if found:
            h.dampening = x
        x = v.dict_number(0, gp + "nesterov", found)
        if found:
            h.nesterov = 1 if x != 0.0 else 0
    else:
        x = v.dict_number(0, gp + "betas.0", found)
        if found:
            h.beta1 = x
        x = v.dict_number(0, gp + "betas.1", found)
        if found:
            h.beta2 = x
        x = v.dict_number(0, gp + "eps", found)
        if found:
            h.eps = x


def _zero_grad(slot: _SlotPtr, call: _CallPtr) raises:
    """`zero_grad(grads)`: all-zero bytes (+0.0) into each buffer (training/optimizer_public_common.mojo
    zero_tensors); float32 only, as the door's check_views."""
    var arr = _Arrays(call)
    for i in range(arr.count):  # driver-loop: over the gradient tensors (one memset each)
        if not _f32_ok(arr, i):
            _check_f32(arr, i, i, "grads", optim_kind_name(slot[].kind))
        var n = arr.elements(i)
        if n > 0:
            unsafe_memset_zero(_F32P(unsafe_from_address=arr.address(i)), n)


# ---------------------------------------------------------------- the sequence optimizers' step


def _seq_step(slot: _SlotPtr, call: _CallPtr) raises:
    """`step(grads)` (bindings/sequence_optimizer_native_door.mojo `seq_step`): params (INOUT, held) then grads in the
    array block; the request words the door builds, in the slot's kept lists. Returns self."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var J = len(slot[].sizes)
    var kind = slot[].kind
    if arr.count - J != J:
        raise Error("ValueError: sequence optimizer needs one gradient per parameter")
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    var total = 0
    var at = 0
    var casts = 0
    for i in range(J):  # driver-loop: over parameter tensors (the door's per-tensor admission)
        var n = arr.elements(i)
        if arr.dtype(i) != MEMBER_F32:
            raise Error("TypeError: sequence params must be C-contiguous float32 buffers")
        if kind == OPTIM_ADAFACTOR and arr.rank(i) != slot[].ranks[i]:
            raise Error("ValueError: Adafactor parameter rank changed")
        total += n
        slot[].a.append(arr.address(i))
    if total != slot[].n_total:
        raise Error("ValueError: sequence parameter size changed after construction")
    for i in range(J):  # driver-loop: over gradient tensors
        var gi = J + i
        var same = arr.rank(gi) == arr.rank(i)
        if same:
            for axis in range(arr.rank(i)):  # small-loop(a tensor's rank)
                if arr.dim(gi, axis) != arr.dim(i, axis):
                    same = False
        if not same:
            raise Error("ValueError: gradient shape must match its parameter")
        var code = arr.dtype(gi)
        # (Andrew, 2026-12-14: a float64 gradient is accepted through the common conversion below, as an integer one
        # is: this step reads its gradients and writes nothing into them. Deleted: the float64 refusal here)
        if code == MEMBER_F32:
            slot[].a.append(arr.address(gi))
        else:
            # the door's seq_cast (a non-float32 real gradient converted once, into the slot's kept scratch)
            if casts >= len(slot[].cast):
                slot[].cast.append(List[Float32]())
            # audit-nn: cast into the kept scratch (was a new List per cast tensor per step)
            _cast_f32_into(arr, gi, arr.elements(gi), "gradient", slot[].cast[casts])
            slot[].a.append(Int(slot[].cast[casts].unsafe_ptr()))
            casts += 1
    slot[].p.append(Int(slot[].words.unsafe_ptr()))
    slot[].p.append(Int(slot[].handles.unsafe_ptr()))
    slot[].p.append(J)
    slot[].p.append(0)  # dev: host parameters (a C array is host memory)
    for i in range(J):  # driver-loop: the gradients' kinds (host)
        slot[].p.append(0)
    for i in range(J):  # driver-loop: the sizes
        slot[].p.append(slot[].sizes[i])
    if kind == OPTIM_ADAFACTOR:
        for i in range(J):  # driver-loop: first-moment slots
            slot[].a.append(Int(slot[].slots[2 * i].unsafe_ptr()))
        for i in range(J):  # driver-loop: second-moment slots (the first again for a vector)
            # audit-nn: a reference (was `var second = ...`: a copy of the tensor's state list per tensor per step)
            ref second = slot[].slots[2 * i + 1]
            slot[].a.append(Int(second.unsafe_ptr()) if len(second) > 0 else Int(slot[].slots[2 * i].unsafe_ptr()))
        var s = 0
        for i in range(J):  # driver-loop: rows
            slot[].p.append(slot[].shapes[s])
            s += slot[].ranks[i]
        s = 0
        for i in range(J):  # driver-loop: cols (0 for a vector)
            slot[].p.append(slot[].shapes[s + 1] if slot[].ranks[i] == 2 else 0)
            s += slot[].ranks[i]
    else:
        for i in range(len(slot[].slots)):  # small-loop(two or three state slots)
            slot[].a.append(Int(slot[].slots[i].unsafe_ptr()))
        slot[].a.append(Int(slot[].sc.unsafe_ptr()))
        if kind != OPTIM_LAMB:
            slot[].p.append(slot[].seq_kind)
            slot[].p.append(slot[].flags)
    if slot[].has_sched:
        # `fields["lr"] = schedule.lr_at(t + 1)` (the schedule's own evaluation, read once here per step: one fill)
        # audit-nn: into the slot's kept one-word scratch (was a new List per step)
        if len(slot[].lr_word) != 1:
            slot[].lr_word = List[Float32](length=1, fill=Float32(0))
        var evaluation = optimizer_schedule_evaluation(slot[].sched_door, slot[].sched, Int(slot[].words[0]) + 1,
                                                       False)
        evaluation.fill(_F32P(unsafe_from_address=Int(slot[].lr_word.unsafe_ptr())))
        slot[].lr = Float64(slot[].lr_word[0])
    slot[].f.append(slot[].lr)
    for k in range(len(slot[].fp)):  # small-loop(the optimizer's scalars: at most six)
        slot[].f.append(slot[].fp[k])
    _ = _table(_seq_table(), slot, SO_ADAFACTOR_STEP if kind == OPTIM_ADAFACTOR else (
        SO_LAMB_STEP if kind == OPTIM_LAMB else SO_STEP))
    _ = arr


def _seq_sync(slot: _SlotPtr) raises:
    """SO_STATE: the resident state into the host slots (the door's `state` / slot readings). The device entry
    (sequence/opt_public_device.mojo `seq_optimizer_state_device`) takes three slot addresses per handle, 0 for a slot
    not kept, as the old door's padded `seq_slots` gave them: one handle of two or three slots, or Adafactor's one
    handle per tensor of [row_var or variance, col_var (0 for a vector), 0]. The host entry reads none of them."""
    _live_state_down(slot)  # lane w605: a bound optimizer's state from its block in the model's library (one read)
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    if slot[].kind == OPTIM_ADAFACTOR:
        # was the 2J slot addresses unpadded: every Adafactor state read on a GPU library (state, state_dict, the
        # digest's step_state_) was refused "a state read requires three slot addresses per handle"
        for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (one handle each, once per read)
            slot[].a.append(Int(slot[].slots[2 * i].unsafe_ptr()))
            ref second = slot[].slots[2 * i + 1]
            slot[].a.append(Int(second.unsafe_ptr()) if slot[].ranks[i] == 2 and len(second) > 0 else 0)
            slot[].a.append(0)
    else:
        for i in range(len(slot[].slots)):  # small-loop(the state slots)
            slot[].a.append(Int(slot[].slots[i].unsafe_ptr()))
        if len(slot[].slots) == 2:
            slot[].a.append(0)
    slot[].p.append(Int(slot[].words.unsafe_ptr()))
    slot[].p.append(Int(slot[].handles.unsafe_ptr()))
    _ = _table(_seq_table(), slot, SO_STATE)


def _seq_state_items(slot: _SlotPtr, call: _CallPtr) raises:
    """Adafactor's `state` (Python's property, one dict per parameter: {'row_var', 'col_var'} for a matrix,
    {'variance'} for a vector): RESULT fields "<i>.row_var" / "<i>.col_var" / "<i>.variance", the factored state
    synchronized from the device once per read (SO_STATE, as `_seq_sync`), each field one copy of its slot (lane
    parity-nn; the door's `seq_state` over the same slots)."""
    _need_bound(slot)
    if slot[].kind != OPTIM_ADAFACTOR:
        raise Error("member ABI: " + optim_kind_name(slot[].kind) + " reads its state buffers as the state block")
    _seq_sync(slot)
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (once per read)
        var row_at = Int(slot[].slots[2 * i].unsafe_ptr())
        var rows = len(slot[].slots[2 * i])
        if slot[].ranks[i] == 2:
            _put_f32s(call, String(i) + ".row_var", row_at, rows)
            _put_f32s(call, String(i) + ".col_var", Int(slot[].slots[2 * i + 1].unsafe_ptr()),
                      len(slot[].slots[2 * i + 1]))
        else:
            _put_f32s(call, String(i) + ".variance", row_at, rows)
    # lane core-state (row 30): Python's list of one dict per parameter tensor, its COUNT from the core (was the
    # adapter's len(_held) / len(get_params()[p]))
    var nesting = ResultNesting()
    nesting.as_list(String(""), len(slot[].ranks))
    _put_nesting(call, nesting)


def _adafactor_names(slot: _SlotPtr, i: Int) -> List[String]:
    """The factor names of parameter tensor `i` (its slots 2i, 2i + 1): row_var and col_var for a matrix, variance for
    a vector (torch.optim.Adafactor's per-parameter state keys)."""
    var names = List[String]()
    if slot[].ranks[i] == 2:
        names.append(String("row_var"))
        names.append(String("col_var"))
    else:
        names.append(String("variance"))
    return names^


def _adafactor_state_dict(slot: _SlotPtr, call: _CallPtr) raises:
    """Adafactor's `state_dict()` (torch.optim.Adafactor has one, as every torch optimizer): {"t", "lr", "state": one
    dict per parameter tensor, row_var / col_var (a matrix) or variance (a vector)} flattened as the other sequence
    optimizers' ("state.<i>.<factor>"), the factored state synchronized from the device once (`_seq_sync`, as the
    `state` read). Was refused ("exposes state, without an optimizer checkpoint method"). Once per call."""
    _seq_sync(slot)
    _put_i64(call, "t", Int(slot[].words[0]))
    _put_f64(call, "lr", slot[].lr)
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (once per call)
        var names = _adafactor_names(slot, i)
        for k in range(len(names)):  # small-loop(one parameter's one or two factors)
            ref s = slot[].slots[2 * i + k]
            _put_f32s(call, "state." + String(i) + "." + names[k], Int(s.unsafe_ptr()), len(s))
    var nesting = ResultNesting()
    nesting.as_list(String("state"), len(slot[].ranks))
    _put_nesting(call, nesting)


def _adafactor_load(slot: _SlotPtr, call: _CallPtr) raises:
    """Adafactor's `load_state_dict(sd)`: t, lr and every factor "state.<i>.<factor>" as `_adafactor_state_dict`
    answers them; every factor checked (present, of its slot's size) before any is taken, then each cast once to
    float32 into its slot and the host slots marked current, as the `state` setter does (`_set_state`: words 4 / 5 /
    6). Once per call."""
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var found = False
    var t = v.dict_number(0, "t", found)
    if not found:
        raise Error("KeyError: 't'")
    var lr = v.dict_number(0, "lr", found)
    if not found:
        raise Error("KeyError: 'lr'")
    var copies = List[List[Float32]]()
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (once per call)
        var names = _adafactor_names(slot, i)
        for k in range(len(names)):  # small-loop(one parameter's one or two factors)
            var at = arr.find("state." + String(i) + "." + names[k])
            var n = len(slot[].slots[2 * i + k])
            if at < 0 or arr.elements(at) != n:
                raise Error("ValueError: Adafactor state does not match the parameters")
            copies.append(_cast_f32(arr, at, n, "state"))
    var c = 0
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (each factor swapped in)
        var count = 2 if slot[].ranks[i] == 2 else 1
        for k in range(count):  # small-loop(one parameter's one or two factors)
            swap(slot[].slots[2 * i + k], copies[c])
            c += 1
    slot[].words[0] = Int64(Int(t))
    slot[].lr = lr
    slot[].words[4] = 1
    slot[].words[5] = 1
    slot[].words[6] = 0


def _seq_state_dict(slot: _SlotPtr, call: _CallPtr) raises:
    """`state_dict()` (SO_EXPORT): {"t", "lr", "state": [k copies], "options", "scalars": (sc_t, sc)} flattened."""
    _need_bound(slot)
    if slot[].kind == OPTIM_ADAFACTOR:
        _adafactor_state_dict(slot, call)
        return
    var k = len(slot[].slots)
    var n = slot[].n_total
    var sc_len = len(slot[].sc)
    var out = List[List[Float32]]()
    for i in range(k):  # small-loop(the state slots)
        out.append(List[Float32](length=max(n, 1), fill=Float32(0)))
    var sc = List[Float32](length=sc_len, fill=Float32(0))
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    for i in range(k):  # small-loop(the state slots)
        slot[].a.append(Int(slot[].slots[i].unsafe_ptr()))
    for i in range(k):  # small-loop(the copies)
        slot[].a.append(Int(out[i].unsafe_ptr()))
    slot[].a.append(Int(slot[].sc.unsafe_ptr()))
    slot[].a.append(Int(sc.unsafe_ptr()))
    var copy_words: List[Int] = [Int(slot[].words.unsafe_ptr()), Int(slot[].handles.unsafe_ptr()), k, n, sc_len, k,
                                 Int(slot[].words[0]), 0, 0]
    for i in range(len(copy_words)):  # small-loop(nine copy words)
        slot[].p.append(copy_words[i])
    _ = _table(_seq_table(), slot, SO_EXPORT)
    _put_i64(call, "t", Int(slot[].words[0]))
    _put_f64(call, "lr", slot[].lr)
    for i in range(k):  # small-loop(the state copies)
        _put_f32s(call, "state." + String(i), Int(out[i].unsafe_ptr()), n)
    # the stored options dict (Python's `dict(options)`): one value per name, betas two ("betas.0", "betas.1": a
    # tuple to the flat-dict rule), the two flags as bools
    for i in range(len(slot[].options)):  # small-loop(the stored options: at most six)
        ref key = slot[].options[i]
        if key == "centered" or key == "decoupled_weight_decay":
            _put_u8(call, "options." + key, slot[].option_values[i] != 0.0)
        else:
            _put_f64(call, "options." + key, slot[].option_values[i])
    _put_i64(call, "scalars.0", Int(slot[].words[1]))
    _put_f32s(call, "scalars.1", Int(sc.unsafe_ptr()), sc_len)
    # lane core-state (row 13): Python's {"state": [k copies], "options": {...}, "scalars": (sc_t, sc)}: "state" a list
    # of the k slots, "scalars" a pair, a stored betas option ("options.betas.0" / ".1") a pair
    var nesting = ResultNesting()
    nesting.as_list(String("state"), k)
    var has_betas = False
    for i in range(len(slot[].options)):  # small-loop(the stored options: at most six)
        if slot[].options[i].startswith("betas."):
            has_betas = True
    if has_betas:
        nesting.as_tuple(String("options.betas"), 2)
    nesting.as_tuple(String("scalars"), 2)
    _put_nesting(call, nesting)
    _ = out^
    _ = sc^


def _seq_load(slot: _SlotPtr, call: _CallPtr) raises:
    """`load_state_dict(sd)` (SO_IMPORT): t, lr, state.<i> arrays, scalars (optional pair)."""
    _need_bound(slot)
    if slot[].kind == OPTIM_ADAFACTOR:
        _adafactor_load(slot, call)
        return
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var k = len(slot[].slots)
    var n = slot[].n_total
    var sc_len = len(slot[].sc)
    var found = False
    var t = v.dict_number(0, "t", found)
    if not found:
        raise Error("KeyError: 't'")
    var lr = v.dict_number(0, "lr", found)
    if not found:
        raise Error("KeyError: 'lr'")
    var saved = List[List[Float32]]()
    for i in range(k):  # small-loop(the state slots)
        var at = arr.find("state." + String(i))
        if at < 0:
            break
        if arr.rank(at) > 1:
            # the old door's refusal (bindings/sequence_optimizer_native_door.mojo:302): a state slot is flat; once
            # per slot of the one load, not per element
            raise Error("ValueError: optimizer checkpoint cannot broadcast to its state slot")
        saved.append(_cast_f32(arr, at, n, "state"))
    var sc_t = v.dict_number(0, "scalars.0", found)
    var sc_given = found
    var sc = List[Float32]()
    if sc_given:
        var at = arr.find("scalars.1")
        if at < 0:
            raise Error("TypeError: checkpoint scalars require a native pair")
        if arr.rank(at) > 1:
            raise Error("ValueError: optimizer checkpoint cannot broadcast to its state slot")  # the old door's :302
        sc = _cast_f32(arr, at, sc_len, "scalars")
    else:
        sc = slot[].sc.copy()
    slot[].lr = lr
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    for i in range(k):  # small-loop(the state slots)
        slot[].a.append(Int(slot[].slots[i].unsafe_ptr()))
    for i in range(len(saved)):  # small-loop(the saved copies)
        slot[].a.append(Int(saved[i].unsafe_ptr()))
    slot[].a.append(Int(slot[].sc.unsafe_ptr()))
    slot[].a.append(Int(sc.unsafe_ptr()))
    var copy_words: List[Int] = [Int(slot[].words.unsafe_ptr()), Int(slot[].handles.unsafe_ptr()), k, n, sc_len,
                                 len(saved), Int(t), Int(sc_given), Int(sc_t)]
    for i in range(len(copy_words)):  # small-loop(nine copy words)
        slot[].p.append(copy_words[i])
    _ = _table(_seq_table(), slot, SO_IMPORT)
    _ = saved^
    _ = sc^


# ---------------------------------------------------------------- setters, get_params


def _schedule_device_agrees(mine: String, entry: MemberStatePtr, owner: String) raises:
    """The old door's `schedule_device_agrees` (bindings/schedule_device_unpack.mojo:68-87, called at construction,
    set_params and `opt.lr_schedule = ...`; never per step): an optimizer given device='<mine>' and a schedule
    constructed with a different explicit device is refused in its words. A schedule without a word (None, or
    one made by from_config) serves any optimizer; an optimizer with device=None takes the schedule's side. One
    scan of the schedule's given values (a few), only when the optimizer's word is set."""
    if mine.byte_length() == 0:
        return
    ref rec = entry[].record
    for k in range(len(rec.keys)):  # small-loop(the schedule's given construction values: a few; once per set)
        if rec.keys[k] == "device" and rec.values[k].kind == SCHEMA_VALUE_TEXT:
            # the words: core/meta_nested_device.mojo (lane w90-column-forward: the C root applies the same rule before
            # it forwards a call to another library of the process)
            optim_schedule_device_mismatch(owner, mine, rec.name, rec.values[k].text)
            return


def optim_member_device_set(state: Int, word: String, schedule_handle: Int) raises:
    """The construction's explicit device word (old-python-core r2 F13), from core/member_host_door.mojo
    `_optim_device_word` (the one tail of every construction by name: C, Mojo API, clone, a model file's load) once
    per construction of an NN_OPTIM state: kept in the slot for a later
    `opt.lr_schedule = ...` (Q_SET_SCHEDULE), and compared now with the schedule the construction was given
    (`schedule_handle`, 0: none). `word`: "gpu" / "cpu" ("" for None)."""
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(state))
    if schedule_handle > 0 and word.byte_length() > 0:
        _schedule_device_agrees(word, member_state_find(schedule_handle), optim_kind_name(slot[].kind))
    slot[].device_word = word.copy()


def _set(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = _Vals(call[].values, call[].value_count)
    if query == Q_SET_LR:
        # `opt.lr = x` (read at every step, as Python's)
        slot[].lr = v.real(0, "lr")
        if _torch(slot[].kind) and not slot[].grouped:
            slot[].groups[0].hyper.lr = slot[].lr
            slot[].base.lr = slot[].lr
        return
    if query == Q_SET_SCHEDULE:
        # `opt.lr_schedule = schedule | None` (seq_schedule_attach; read once here, never per step)
        var handles = v.handles(0)
        if len(handles) == 0:
            slot[].has_sched = False
            slot[].sched_handle = 0
            slot[].sched_member = 0
            return
        var entry = member_state_find(handles[0])
        if entry[].family != MEMBER_FAMILY_NN_SCHEDULE:
            raise Error("TypeError: lr_schedule must be a built-in schedule (StepLR, ExponentialLR, OneCycleLR, "
                + "ConstantLR, WarmupLinearLR or WarmupCosineLR) or None")
        _schedule_device_agrees(slot[].device_word, entry, optim_kind_name(slot[].kind))  # before the schedule is taken
        slot[].sched = nn2b_schedule_spec(entry[].state)
        slot[].sched_door = nn2b_schedule_door_kind(entry[].state)
        slot[].has_sched = True
        slot[].sched_handle = handles[0]
        slot[].sched_member = entry[].state
        return
    if query == Q_SET_T:
        var t = v.integer(0, "t")
        if _torch(slot[].kind):
            slot[].groups[0].t = t
        else:
            slot[].words[0] = Int64(t)
        return
    if query == Q_SET_FLAGS:
        # `opt.flags = value` (LAMB; Python's `flags = _word(8)` property: int(value) into state word 8, read by the
        # next step: bindings/sequence_optimizer_native_door.mojo seq_word_set)
        if slot[].kind != OPTIM_LAMB:
            raise Error("AttributeError: '" + optim_kind_name(slot[].kind) + "' object has no attribute 'flags'")
        slot[].words[8] = Int64(v.integer(0, "flags"))
        return
    raise Error("member ABI: NN_OPTIM has no setter " + String(query))


def _set_state(slot: _SlotPtr, call: _CallPtr) raises:
    """`opt.exp_avg = a` / `opt.exp_avg_sq = a` (door_state_set: finals [0] which: 1 exp_avg, 2 exp_avg_sq) and the
    sequence optimizers' `opt.state = buffers` (state slots by "state.<i>")."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    if _torch(slot[].kind):
        if slot[].grouped:
            # the deleted door's refusal (old bindings/optimizer_native_router_door.mojo:698-700, lane
            # deleted-doors-audit): a grouped optimizer's moments are each group's; this setter writes group 0's only
            raise Error("ValueError: an optimizer with parameter groups gives its state through state_dict()")
        var which = v.integer(0, "which")
        ref g = slot[].groups[0]
        if arr.count < 1:
            raise Error("TypeError: optimizer " + ("exp_avg" if which == 1 else "exp_avg_sq")
                + " requires a native state buffer")
        if arr.dtype(0) != MEMBER_F32:
            raise Error("TypeError: optimizer " + ("exp_avg" if which == 1 else "exp_avg_sq")
                + " requires a native float32 buffer")
        if arr.elements(0) != g.n_total:
            raise Error("ValueError: optimizer " + ("exp_avg" if which == 1 else "exp_avg_sq")
                + " does not match the optimizer registry")
        var copy = _cast_f32(arr, 0, g.n_total, "exp_avg" if which == 1 else "exp_avg_sq")
        if which == 1:
            _upload_moments(slot, 0, Int(copy.unsafe_ptr()), 0)
            swap(slot[].groups[0].m, copy)
        else:
            _upload_moments(slot, 0, 0, Int(copy.unsafe_ptr()))
            swap(slot[].groups[0].v, copy)
        slot[].groups[0].pristine = False
        return
    if slot[].kind == OPTIM_ADAFACTOR:
        # lane core10 (api-fix FOR core10 1; api-parity2-a row 54, the old Adafactor `state` setter): the factored state
        # by the names `state` answers (`_seq_state_items`): "<i>.row_var" / "<i>.col_var" for a matrix parameter,
        # "<i>.variance" for a vector, each cast once to float32 into its slot; a missing or mis-sized one refused in
        # the old words. Words 4 / 5 / 6 as the slots below. Once per assignment, over the parameter tensors
        for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (once per assignment)
            var names = List[String]()
            if slot[].ranks[i] == 2:
                names.append(String(i) + ".row_var")
                names.append(String(i) + ".col_var")
            else:
                names.append(String(i) + ".variance")
            for k in range(len(names)):  # small-loop(one parameter's one or two factors)
                var at = arr.find(names[k])
                var n = len(slot[].slots[2 * i + k])
                if at < 0 or arr.elements(at) != n:
                    raise Error("ValueError: Adafactor state does not match the parameters")
                var copy = _cast_f32(arr, at, n, "state")
                swap(slot[].slots[2 * i + k], copy)
        slot[].words[4] = 1
        slot[].words[5] = 1
        slot[].words[6] = 0
        return
    for i in range(len(slot[].slots)):  # small-loop(the state slots)
        var at = arr.find("state." + String(i))
        if at < 0:
            raise Error("ValueError: sequence optimizer state slot count changed")
        var n = len(slot[].slots[i])
        var copy = _cast_f32(arr, at, n, "state")
        swap(slot[].slots[i], copy)
    slot[].words[4] = 1
    slot[].words[5] = 1
    slot[].words[6] = 0


# ---------------------------------------------------------------- export (attributes)


def _f64_words(mut words: List[Float32], x: Float64):
    """A float64 as two float32 words of its bits (exact: the digest sees every bit)."""
    var bits = bitcast[DType.uint64](x)
    words.append(bitcast[DType.float32](UInt32(bits & UInt64(0xFFFFFFFF))))
    words.append(bitcast[DType.float32](UInt32(bits >> UInt64(32))))


def _append_f32(mut words: List[Float32], src: List[Float32]):
    for i in range(len(src)):  # small-loop(one state buffer's words, once per export)
        words.append(src[i])


def _state_words(slot: _SlotPtr, torch: Bool) raises:
    """`B_STATE_ALL` (rt4r2-walk): into `slot.export_f32`, the torch trio's every group (its t, n_total, tensor count
    and hyper words as float64 bits, then m, v, amsgrad's vmax, buf_initialized), each group's mirrors brought down
    once if stale (`_download_moments`, as the B_FIRST read); a sequence optimizer's carried scalars `sc`, its fp
    words and every state buffer (`_seq_sync` first, as the B_FIRST read). Once per export; never on a step."""
    var words = List[Float32]()
    if torch:
        for gi in range(len(slot[].groups)):  # driver-loop: over the parameter groups
            _download_moments(slot, gi)
            slot[].groups[gi].pristine = False
            ref g = slot[].groups[gi]
            _f64_words(words, Float64(g.t))
            _f64_words(words, Float64(g.n_total))
            _f64_words(words, Float64(g.count))
            ref h = g.hyper
            _f64_words(words, Float64(h.kind))
            _f64_words(words, Float64(h.nesterov))
            _f64_words(words, 1.0 if h.maximize else 0.0)
            _f64_words(words, h.lr)
            _f64_words(words, h.beta1)
            _f64_words(words, h.beta2)
            _f64_words(words, h.eps)
            _f64_words(words, h.weight_decay)
            _f64_words(words, h.momentum)
            _f64_words(words, h.dampening)
            _f64_words(words, h.max_norm)
            _append_f32(words, g.m)
            _append_f32(words, g.v)
            _append_f32(words, g.vmax)
            for j in range(len(g.init)):  # small-loop(one group's tensors)
                words.append(Float32(Int(g.init[j])))
    else:
        _seq_sync(slot)
        _append_f32(words, slot[].sc)
        for k in range(len(slot[].fp)):  # small-loop(the element-wise scalars)
            _f64_words(words, slot[].fp[k])
        for k in range(len(slot[].slots)):  # driver-loop: over the state buffers (Adafactor: two per tensor)
            _append_f32(words, slot[].slots[k])
    slot[].export_f32 = words^


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= B_COUNT:
            raise Error("member ABI: an NN_OPTIM member has " + String(B_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == B_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    var torch = _torch(slot[].kind)
    if slot[].kind == OPTIM_GRAD_SCALER:
        # lane mixed-precision2: a GradScaler answers its scalars only (its state is its methods' answers):
        # [kind, scale (get_scale), growth_factor, backoff_factor, growth_interval, _growth_tracker, enabled, 0]
        if block != MEMBER_BLOCK_SCALARS:
            raise Error("AttributeError: 'GradScaler' object has no block " + String(block))
        ref s = slot[].scaler
        slot[].scalars[0] = Float64(slot[].kind)
        slot[].scalars[1] = amp_scaler_scale_value(s)
        slot[].scalars[2] = Float64(s.growth_factor)
        slot[].scalars[3] = Float64(s.backoff_factor)
        slot[].scalars[4] = Float64(s.growth_interval)
        slot[].scalars[5] = Float64(amp_scaler_tracker(s))
        slot[].scalars[6] = 1.0 if s.enabled else 0.0
        slot[].scalars[7] = 0.0
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 8, MEMBER_F64)
        call[].block = block
        call[].out_cols = B_COUNT
        return
    if block == B_T:
        slot[].w_i64[0] = Int64(slot[].groups[0].t if torch and len(slot[].groups) > 0 else Int(slot[].words[0]))
        call[].dst = MemberMatrix(Int(slot[].w_i64.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == B_LR:
        slot[].w_f64[0] = slot[].lr
        call[].dst = MemberMatrix(Int(slot[].w_f64.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == B_LR_USED or block == B_TOTAL_NORM or block == B_CLIP_COEF:
        var x = slot[].lr_used if block == B_LR_USED else (
            slot[].total_norm if block == B_TOTAL_NORM else slot[].clip_coef)
        # None is -1 (the attribute's "none_negative": the three are never negative when set)
        slot[].w_f64[0] = -1.0 if _is_nan(x) else x
        call[].dst = MemberMatrix(Int(slot[].w_f64.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == B_PACKED:
        slot[].w_i64[0] = Int64(slot[].packed)
        call[].dst = MemberMatrix(Int(slot[].w_i64.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == B_RESIDENT:
        var resident = (slot[].groups[0].handle >= 0) if torch and len(slot[].groups) > 0 else (slot[].words[2] >= 0)
        slot[].w_u8[0] = UInt8(1) if resident else UInt8(0)
        call[].dst = MemberMatrix(Int(slot[].w_u8.unsafe_ptr()), 1, 1, MEMBER_U8)
    elif block == B_N_TOTAL:
        slot[].w_i64[0] = Int64(slot[].groups[0].n_total if torch and len(slot[].groups) > 0 else slot[].n_total)
        call[].dst = MemberMatrix(Int(slot[].w_i64.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == B_FIRST or block == B_SECOND or block == B_THIRD:
        _need_bound(slot)
        var k = block - B_FIRST
        if torch:
            if slot[].grouped:
                # the deleted door's refusal (old bindings/optimizer_native_router_door.mojo:698-700, lane
                # deleted-doors-audit): group 0's moments alone would be a partial answer. AttributeError, not the
                # door's ValueError: the digest walk (core/member_digest.mojo `_absent`) reads every attribute block
                # and takes AttributeError as "absent for this fit"; another class would fail a grouped digest
                raise Error("AttributeError: an optimizer with parameter groups gives its state through state_dict()")
            # door_state: the slot's state downloaded once per stale read
            _download_moments(slot, 0)
            slot[].groups[0].pristine = False
            ref g = slot[].groups[0]
            if k == 2:
                raise Error("AttributeError: '" + optim_kind_name(slot[].kind) + "' object has no attribute 'state'")
            call[].dst = MemberMatrix(Int(g.m.unsafe_ptr()) if k == 0 else Int(g.v.unsafe_ptr()), 1, g.n_total,
                                      MEMBER_F32)
        else:
            _seq_sync(slot)
            if k >= len(slot[].slots):
                raise Error("AttributeError: this optimizer keeps " + String(len(slot[].slots)) + " state buffers")
            call[].dst = MemberMatrix(Int(slot[].slots[k].unsafe_ptr()), 1, len(slot[].slots[k]), MEMBER_F32)
    elif block == B_INIT:
        _need_bound(slot)
        ref g = slot[].groups[0]
        call[].dst = MemberMatrix(Int(g.init.unsafe_ptr()), 1, g.count, MEMBER_I32)
    elif block == B_SCHEDULE:
        slot[].w_i64[0] = Int64(slot[].sched_handle if slot[].has_sched else 0)
        call[].dst = MemberMatrix(Int(slot[].w_i64.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == B_FLAGS:
        slot[].w_i64[0] = slot[].words[8]
        call[].dst = MemberMatrix(Int(slot[].w_i64.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == B_STATE_ALL and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _need_bound(slot)
        _state_words(slot, torch)
        call[].dst = MemberMatrix(Int(slot[].export_f32.unsafe_ptr()), 1, len(slot[].export_f32), MEMBER_F32)
    elif block == MEMBER_BLOCK_SCALARS:
        # [kind, lr, the six hyper words of group 0 / the sequence scalars]
        slot[].scalars[0] = Float64(slot[].kind)
        slot[].scalars[1] = slot[].lr
        if torch and len(slot[].groups) > 0:
            ref h = slot[].groups[0].hyper
            slot[].scalars[2] = h.beta1
            slot[].scalars[3] = h.beta2
            slot[].scalars[4] = h.eps
            slot[].scalars[5] = h.weight_decay
            slot[].scalars[6] = h.momentum
            slot[].scalars[7] = h.dampening
        else:
            for k in range(6):  # small-loop(six scalars)
                slot[].scalars[2 + k] = slot[].fp[k] if k < len(slot[].fp) else 0.0
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 8, MEMBER_F64)
    else:
        raise Error("member ABI: an NN_OPTIM member has no block " + String(block))
    call[].block = block
    call[].out_cols = B_COUNT


# ---------------------------------------------------------------- param_device (lane parity-nn2)


def _put_tensor_id(call: _CallPtr, var name: String, id: Int) raises:
    """A tensor id output (C55 kind "tensor"): into dst 0 (int64, or float64 as Python's int read as a double), else
    a rank-0 int64 RESULT field (sequence/nn_graph_layer_member.mojo `nn_put_id`'s form, the one form)."""
    if call[].dsts != 0 and call[].dst_count > 0:
        var at = _IP(unsafe_from_address=call[].dsts)[0]
        if at != 0:
            var dtype = (Int(_I64P(unsafe_from_address=call[].dst_dtypes)[0]) & MEMBER_DTYPE_MASK
                         if call[].dst_dtypes != 0 else MEMBER_I64)
            if dtype == MEMBER_I64:
                _I64P(unsafe_from_address=at)[0] = Int64(id)
                return
            if dtype == MEMBER_F64:
                _F64P(unsafe_from_address=at)[0] = Float64(id)
                return
            raise Error("TypeError: mojolearn core: the output " + name + " is an int64 (a tensor id); its dst dtype "
                + "is MOJOLEARN_DTYPE_I64 or _F64")
    _put_i64(call, name, id)


def _param_device_torch(slot: _SlotPtr, call: _CallPtr) raises:
    """`param_device(j, session=)`: parameter tensor j as a NEW tensor of `session` (an ops.Session), its id
    answered (the C form of Python's TrainDeviceArray: autograd/session_tensor_io.mojo). The door's order and words
    (bindings/optimizer_native_router_door.mojo OPTIMIZER_OPN_PARAM_DEVICE): params_to_device() first, j an
    integer (negative from the end), in range; then one device-to-device copy of the tensor's floats from the
    optimizer's resident parameter copy (`public_io` IO_PARAM_DEVICE's `resident_copy_dev`) into the new tensor,
    queued on the session's own queue (no drain; nothing uploaded or downloaded). The CPU library answers the same
    tensor on its host session: one copy of the tensor's floats out of the host slot's resident parameters (what
    params_to_device stored and step_device updated), nothing kept beside the slot's own words. Finals: [0] j,
    [1] session."""
    _need_bound(slot)
    if not slot[].groups[0].params_device:
        raise Error("RuntimeError: optimizer.param_device: call params_to_device() first")
    var v = _Vals(call[].values, call[].value_count)
    var kind = v.kind(0)
    var j: Int
    if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
        j = v.integer(0, "j")
    elif kind == SCHEMA_VALUE_FLOAT:
        j = Int(v.real(0, "j"))  # the door's PyNumber_Long (truncates)
    else:
        raise Error("TypeError: optimizer.param_device: j must be an integer")
    var total = 0
    for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups
        total += slot[].groups[gi].count
    if j < 0:
        j += total
    if j < 0 or j >= total:
        raise Error("ValueError: optimizer parameter index is out of range")
    var gi = 0
    while gi + 1 < len(slot[].groups) and j >= slot[].groups[gi].first + slot[].groups[gi].count:  # driver-loop: over parameter groups
        gi += 1
    ref g = slot[].groups[gi]
    if not g.params_device:
        raise Error("RuntimeError: optimizer.param_device: call params_to_device() first")
    var k = j - g.first
    var off = Int(g.offsets[k])
    var n = Int(g.offsets[k + 1]) - off
    # the tensor's extents (the registry's shapes, back to back; a rank-0 parameter is one value)
    var at = 0
    for q in range(k):  # driver-loop: over the group's tensors before j (their ranks)
        at += g.ranks[q]
    var dims = List[Int]()
    for axis in range(g.ranks[k]):  # small-loop(rank)
        dims.append(g.shapes[at + axis])
    if len(dims) == 0:
        dims.append(1)
    var given = v.handles(1)
    # care-neural: the refusal's name only on a refusal
    var sess = session_address_of(given[0] if len(given) > 0 else 0, optim_kind_name(slot[].kind),
                                  ".param_device")
    # Only the column's executor is instantiated (autograd/session_tensor_io.mojo THE COLUMN)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        # the CPU library: the session's tensors are host words and the optimizer's resident parameters are the
        # host slot's (training/host/optimizer_public_host.mojo); one copy of the tensor's floats
        var host_session = session_at[HostExec](sess)
        var host_made = session_tensor_new[HostExec](host_session, dims)
        try:
            host_resident_param_copy_to(g.handle, off, n, host_made[1])
        except error:
            host_session[].free(host_made[0])
            raise error^
        _put_tensor_id(call, "tensor", host_made[0])
    else:
        var s = session_at[DeviceExec](sess)
        var made = session_tensor_new[DeviceExec](s, dims)
        try:
            resident_param_copy_to(s[].ex.ctx, g.handle, off, n, made[1])
        except error:
            s[].free(made[0])
            raise error^
        _put_tensor_id(call, "tensor", made[0])


# ---------------------------------------------------------------- lane mixed-precision2: the GradScaler (kind 11)


def _scaler_optimizer(v: _Vals, k: Int) raises -> Tuple[Int, _SlotPtr]:
    """The optimizer value at finals k: (its C handle, its slot). An optimizer of this family that steps (not a
    ParamGroup, not a GradScaler), else torch's isinstance refusal in words."""
    var given = v.handles(k)
    if len(given) == 0:
        raise Error("TypeError: GradScaler: optimizer must be a mojolearn optimizer")
    var entry = member_state_find(given[0])
    if entry[].family != MEMBER_FAMILY_NN_OPTIM:
        raise Error("TypeError: GradScaler: optimizer must be a mojolearn optimizer")
    var opt = _SlotPtr(unsafe_from_address=_STORE.lookup(entry[].state))
    if opt[].kind == OPTIM_PARAM_GROUP or opt[].kind == OPTIM_GRAD_SCALER:
        raise Error("TypeError: GradScaler: optimizer must be a mojolearn optimizer, got "
                    + optim_kind_name(opt[].kind))
    return (given[0], opt)


def _scaler_grads(slot: _SlotPtr, arr: _Arrays, first: Int, where: String) raises:
    """The gradient arrays [first, count) of the call into the slot's kept address / count lists (float32 only:
    the optimizers' own refusal words)."""
    slot[].gs_grads.clear()
    slot[].gs_counts.clear()
    for i in range(first, arr.count):  # driver-loop: over the gradient tensors (their addresses, no data)
        if not _f32_ok(arr, i):
            _check_f32(arr, i, i - first, "grads", where)
        slot[].gs_grads.append(arr.address(i))
        slot[].gs_counts.append(arr.elements(i))


def _scaler_method(slot: _SlotPtr, call: _CallPtr) raises:
    """GradScaler's methods (autograd/amp_scaler.mojo: torch.amp.GradScaler's protocol and words)."""
    var query = call[].block
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    if query == Q_GS_SCALE:
        # scale(outputs): a new array (torch returns outputs * scale), one field per given array, its shape kept
        for i in range(arr.count):  # driver-loop: over the given outputs (usually one loss)
            if not _f32_ok(arr, i):
                _check_f32(arr, i, i, "outputs", "GradScaler.scale")
            var n = arr.elements(i)
            var data = List[UInt8](length=n * 4, fill=0)
            amp_scaler_scale_into(slot[].scaler, arr.address(i), Int(data.unsafe_ptr()), n)
            var rank = arr.rank(i)
            var rows = 1 if rank == 0 else arr.dim(i, 0)
            var cols = 0 if rank <= 1 else n // max(rows, 1)
            var field = ResultArray(String("scaled") if arr.count == 1 else "scaled." + String(i), MEMBER_F32, rank,
                                    rows, cols, data^)
            if rank > 2:
                for axis in range(rank):  # small-loop(the output's rank, at most 8)
                    field.shape.append(arr.dim(i, axis))
            _put(call, field^)
        return
    if query == Q_GS_UNSCALE:
        var o = _scaler_optimizer(v, 0)
        if o[1][].live.handle != 0 and not o[1][].amsgrad and _live_device_grads(arr):
            # lane w605: device gradients of a bound optimizer, unscaled where they live
            _live_scaler_unscale(slot, o[1], o[0], call)
            return
        _refuse_device_arrays(call, o[1][].kind, "unscale_")  # lane w605: host words only below
        _scaler_grads(slot, arr, 0, "GradScaler.unscale_")
        amp_scaler_unscale(slot[].scaler, o[0], slot[].gs_grads, slot[].gs_counts)
        return
    if query == Q_GS_STEP:
        # step(optimizer, params, grads, max_norm=None): the array block is the optimizer's step block (its held
        # params, then the grads), the finals its step's [max_norm] then the optimizer
        var o = _scaler_optimizer(v, 1)
        var opt = o[1]
        var J = 0
        if _torch(opt[].kind):
            for gi in range(len(opt[].groups)):  # driver-loop: over parameter groups
                J += opt[].groups[gi].count
        else:
            J = len(opt[].sizes)
        if opt[].live.handle != 0:
            # lane w600 (S1), w600a: an optimizer constructed over a Sequential: the block holds the model's gradient
            # vector only (the adapter keeps no params); lane w605: its step where the parameters live (the fast
            # library's amsgrad keeps w600a's views)
            if opt[].amsgrad:
                _refuse_device_arrays(call, opt[].kind, "step")
                _scaler_live_step(slot, opt, o[0], call)
            else:
                _live_scaler_step(slot, opt, o[0], call)
            return
        _refuse_device_arrays(call, opt[].kind, "step")  # lane w605: an optimizer bound to arrays reads host words
        if arr.count != 2 * J:
            raise Error("ValueError: GradScaler.step: " + String(arr.count - J) + " gradients for " + String(J)
                        + " parameter tensors")
        _scaler_grads(slot, arr, J, "GradScaler.step")
        if amp_scaler_step_begin(slot[].scaler, o[0], slot[].gs_grads, slot[].gs_counts):
            call[].block = Q_STEP
            if _torch(opt[].kind):
                _step_torch(opt, call, Q_STEP)
            else:
                _seq_step(opt, call)
            call[].block = Q_GS_STEP
        amp_scaler_step_end(slot[].scaler, o[0])
        return
    if query == Q_GS_UPDATE:
        var has_new = not v.nil(0)
        var new_scale = 0.0
        if has_new:
            # torch: "new_scale should be a float or a 1-element torch.cuda.FloatTensor or torch.FloatTensor with
            # requires_grad=False."
            if v.kind(0) != SCHEMA_VALUE_INT and v.kind(0) != SCHEMA_VALUE_FLOAT:
                raise Error("AssertionError: new_scale should be a float or a 1-element torch.cuda.FloatTensor or "
                            + "torch.FloatTensor with requires_grad=False.")
            new_scale = v.real(0, "new_scale")
        amp_scaler_update(slot[].scaler, has_new, new_scale)
        return
    if query == Q_GS_GET:
        _put_f64(call, "value", amp_scaler_scale_value(slot[].scaler))
        return
    if query == Q_GS_GET_GROWTH_FACTOR:
        _put_f64(call, "value", Float64(slot[].scaler.growth_factor))
        return
    if query == Q_GS_GET_BACKOFF_FACTOR:
        _put_f64(call, "value", Float64(slot[].scaler.backoff_factor))
        return
    if query == Q_GS_GET_GROWTH_INTERVAL:
        _put_i64(call, "value", slot[].scaler.growth_interval)
        return
    if query == Q_GS_IS_ENABLED:
        _put_u8(call, "value", slot[].scaler.enabled)
        return
    # the setters: finals [0] the value (torch sets them without checks)
    if query == Q_GS_SET:
        slot[].scaler.growth_factor = Float32(v.real(0, "new_factor"))
        return
    if query == Q_GS_SET_BACKOFF_FACTOR:
        slot[].scaler.backoff_factor = Float32(v.real(0, "new_factor"))
        return
    if query == Q_GS_SET_GROWTH_INTERVAL:
        slot[].scaler.growth_interval = v.integer(0, "new_interval")
        return
    if query == Q_STATE_DICT:
        # torch: {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}, {} when disabled
        ref s = slot[].scaler
        if s.enabled:
            _put_f64(call, "scale", amp_scaler_scale_value(s))
            _put_f64(call, "growth_factor", Float64(s.growth_factor))
            _put_f64(call, "backoff_factor", Float64(s.backoff_factor))
            _put_i64(call, "growth_interval", s.growth_interval)
            _put_i64(call, "_growth_tracker", amp_scaler_tracker(s))
        return
    if query == Q_LOAD_STATE_DICT:
        if not slot[].scaler.enabled:
            return
        var keys: List[String] = ["scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"]
        var got = List[Float64](length=5, fill=0.0)
        var any_key = False
        var missing = String("")
        for k in range(5):  # small-loop(the five state words)
            var found = False
            got[k] = v.dict_number(0, keys[k], found)
            if found:
                any_key = True
            elif missing == "":
                missing = keys[k]
        if not any_key:
            raise Error("RuntimeError: The source state dict is empty, possibly because it was saved from a disabled "
                        + "instance of GradScaler.")
        if missing != "":
            raise Error("KeyError: '" + missing + "'")
        amp_scaler_load(slot[].scaler, got[0], got[1], got[2], got[3], got[4])
        return
    raise Error("member ABI: GradScaler has no method query " + String(query))


# ---------------------------------------------------------------- the entry


# ---------------------------------------------------------------- lane dist-optim: the distributed optimizer
# step_all_reduce = DistributedDataParallel's gradient averaging (sum_r g_r / W, its default allreduce_hook) in a fixed
# order (training/optimizer_all_reduce.mojo), then THIS optimizer's own `step` on the mean: one step path, reached
# through a view of the call whose array block is (params, the mean's per-tensor slices) and whose finals are the
# step's (max_norm first). join / leave make the optimizer a Worker of the existing cross-vendor Coordinator
# (training/optimizer_cross_worker.mojo). Nothing here runs for any other method.


def _ar_where(slot: _SlotPtr, method: String) -> String:
    return "mojolearn." + optim_kind_name(slot[].kind) + "." + method


def _param_count(slot: _SlotPtr) -> Int:
    if _torch(slot[].kind):
        var J = 0
        for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups
            J += slot[].groups[gi].count
        return J
    return len(slot[].sizes)


# lane dist-train (2026-12-07): the refusal of device-resident parameters ("call params_to_host() first") is gone.
# The fold runs on the plan's devices from the replica gradients as before; the optimizer's own `step` then updates
# the parameters where they live (training/optimizer_public.mojo `public_step`, its p_dev arm: the mean is uploaded
# into the slot's gradient buffer once, as `step(grads)` on device parameters does), and a joined worker's per-step
# state is THE STATE CHAIN (training/optimizer_cross_worker.mojo), which reads no parameter back from the device.


def _ar_digest(slot: _SlotPtr, arr: _Arrays, J: Int, t: Int) -> String:
    slot[].ar_digest_addr.clear()
    slot[].ar_digest_bytes.clear()
    for j in range(J):  # driver-loop: over the parameter tensors in registry order
        slot[].ar_digest_addr.append(arr.address(j))
        slot[].ar_digest_bytes.append(arr.elements(j) * 4)
    return optimizer_state_digest(slot[].ar_digest_addr, slot[].ar_digest_bytes, t)


def _step_reduced(slot: _SlotPtr, call: _CallPtr, J: Int, base: Int) raises:
    """This optimizer's `step(grads, max_norm)` with grads = the reduced gradient at `base` (flat, registry order):
    the call's array block is swapped for (params, the gradient's slices) for the step and restored after it. Lane
    w605: a bound optimizer's step runs where its parameters live (`_live_reduced`; the fast amsgrad keeps views)."""
    if slot[].live.handle != 0 and not slot[].amsgrad:
        _live_reduced(slot, call, base)
        return
    var arr = _Arrays(call)
    slot[].ar_addr.clear()
    slot[].ar_ranks.clear()
    slot[].ar_shapes.clear()
    slot[].ar_dtypes.clear()
    var rp = _I64P(unsafe_from_address=arr.ranks)
    var sp = _IP(unsafe_from_address=arr.shapes)
    var dp = _I64P(unsafe_from_address=arr.dtypes)
    for half in range(2):  # small-loop(2: the parameters, then the reduced gradient)
        for j in range(J):  # driver-loop: over the parameter tensors
            slot[].ar_addr.append(arr.address(j) if half == 0 else base + slot[].ar_offsets[j] * 4)
            slot[].ar_ranks.append(rp[j])
            slot[].ar_shapes.append(sp[j])
            slot[].ar_dtypes.append(dp[j] if half == 0 else Int64(MEMBER_F32))
    var saved_arrays = call[].arrays
    var saved_count = call[].array_count
    var saved_ranks = call[].array_ranks
    var saved_shapes = call[].array_shapes
    var saved_dtypes = call[].array_dtypes
    var saved_keys = call[].array_keys
    call[].arrays = Int(slot[].ar_addr.unsafe_ptr())
    call[].array_count = 2 * J
    call[].array_ranks = Int(slot[].ar_ranks.unsafe_ptr())
    call[].array_shapes = Int(slot[].ar_shapes.unsafe_ptr())
    call[].array_dtypes = Int(slot[].ar_dtypes.unsafe_ptr())
    call[].array_keys = 0
    try:
        if _torch(slot[].kind):
            _step_torch(slot, call, Q_STEP)
        else:
            _seq_step(slot, call)
    except error:
        call[].arrays = saved_arrays
        call[].array_count = saved_count
        call[].array_ranks = saved_ranks
        call[].array_shapes = saved_shapes
        call[].array_dtypes = saved_dtypes
        call[].array_keys = saved_keys
        raise error^
    call[].arrays = saved_arrays
    call[].array_count = saved_count
    call[].array_ranks = saved_ranks
    call[].array_shapes = saved_shapes
    call[].array_dtypes = saved_dtypes
    call[].array_keys = saved_keys


def _step_all_reduce(slot: _SlotPtr, call: _CallPtr) raises:
    """step_all_reduce(replica_grads, max_norm=None, world_size=None): finals [0] max_norm (the step's), [1]
    world_size; arrays: the held params (J), then R replica lists of J gradients, replica-major."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var J = _param_count(slot)
    var given = arr.count - J
    if J < 1 or given < J or given % J != 0:
        raise Error("ValueError: " + _ar_where(slot, "step_all_reduce") + ": the replica gradient lists must each "
            + "hold one gradient per parameter")
    var R = given // J
    var world = R
    if not v.nil(1):
        world = v.integer(1, "world_size")
    if slot[].worker.joined:
        if not v.nil(1) and world != slot[].worker.world:
            raise Error("ValueError: " + _ar_where(slot, "step_all_reduce") + ": world_size=" + String(world)
                + " but this optimizer joined its Coordinator with world_size=" + String(slot[].worker.world))
        world = slot[].worker.world
        if R != len(slot[].worker.w.shards):
            raise Error("ValueError: " + _ar_where(slot, "step_all_reduce") + ": " + String(R) + " replica gradient "
                + "lists for the " + String(len(slot[].worker.w.shards)) + " replica ranks this optimizer joined with")
    elif world != R:
        raise Error("ValueError: " + _ar_where(slot, "step_all_reduce") + ": world_size=" + String(world) + " with "
            + String(R) + " replica gradient lists: the other replicas' gradients are in other processes; join() "
            + "their Coordinator first")
    slot[].ar_offsets.clear()
    slot[].ar_offsets.append(0)
    for j in range(J):  # driver-loop: over the parameter tensors (the registry's flat offsets)
        slot[].ar_offsets.append(slot[].ar_offsets[j] + arr.elements(j))
    slot[].ar_parts.clear()
    for r in range(R):  # driver-loop: over the replicas in ascending rank
        for j in range(J):  # driver-loop: over the parameter tensors (one view check each, as step's)
            var i = J + r * J + j
            if not _f32_ok(arr, i):
                _check_f32(arr, i, j, "replica_grads[" + String(r) + "]", optim_kind_name(slot[].kind)
                    + ".step_all_reduce")
            var same = arr.rank(i) == arr.rank(j)
            if same:
                for axis in range(arr.rank(j)):  # small-loop(a tensor's rank)
                    if arr.dim(i, axis) != arr.dim(j, axis):
                        same = False
            if not same:
                raise Error("ValueError: " + _ar_where(slot, "step_all_reduce") + ": replica_grads[" + String(r)
                    + "][" + String(j) + "] has shape " + _shape_text(arr, i) + ", params[" + String(j) + "] has "
                    + _shape_text(arr, j))
            slot[].ar_parts.append(arr.address(i))
    var n = slot[].ar_offsets[J]
    if len(slot[].ar_plan) == 0:
        slot[].ar_plan.append(optimizer_device_plan())  # read once per optimizer
    var base = 0
    if slot[].worker.joined:
        if n != slot[].worker.w.n:
            raise Error("ValueError: " + _ar_where(slot, "step_all_reduce") + ": the parameters hold " + String(n)
                + " floats; they held " + String(slot[].worker.w.n) + " at join()")
        if len(slot[].ar_out) != R * n:
            slot[].ar_out = List[Float32](length=R * n, fill=Float32(0))  # once per membership shape
        all_reduce_run(slot[].ar_devices, slot[].ar_plan[0], Int(slot[].ar_out.unsafe_ptr()), slot[].ar_parts,
                       slot[].ar_offsets, R, world, ALL_REDUCE_SCALE)
        try:
            base = optimizer_worker_exchange(slot[].worker, Int(slot[].ar_out.unsafe_ptr()))
        except error:
            optimizer_worker_close(slot[].worker)
            raise error^
    else:
        if len(slot[].ar_out) != n:
            slot[].ar_out = List[Float32](length=n, fill=Float32(0))  # once per registry size
        all_reduce_run(slot[].ar_devices, slot[].ar_plan[0], Int(slot[].ar_out.unsafe_ptr()), slot[].ar_parts,
                       slot[].ar_offsets, R, world, ALL_REDUCE_FOLD)
        base = Int(slot[].ar_out.unsafe_ptr())
    try:
        _step_reduced(slot, call, J, base)
        if slot[].worker.joined:
            optimizer_worker_commit(slot[].worker)  # THE STATE CHAIN: the total's hash, no parameter read
    except error:
        if slot[].worker.joined:
            optimizer_worker_close(slot[].worker)
        raise error^


def _ar_text(v: _Vals, k: Int, what: String) raises -> String:
    if v.kind(k) != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + what + " must be a str")
    return _VP(unsafe_from_address=v.at)[k].text.copy()


def _join(slot: _SlotPtr, call: _CallPtr) raises:
    """join(address, ranks, world_size, name=None, connect_timeout=60.0, timeout=120.0): finals in that order; the
    held params are the call's arrays. Blocks until the Coordinator admits its whole group."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var J = _param_count(slot)
    _held_params(slot, arr, J, Q_STEP)
    var address = _ar_text(v, 0, "address")
    var colon = address.rfind(":")
    if colon <= 0 or colon == address.byte_length() - 1:
        raise Error("ValueError: " + _ar_where(slot, "join") + ": address must be 'host:port', got '" + address + "'")
    var host = String(address[byte=0:colon])
    var port = 0
    try:
        port = Int(String(address[byte=colon + 1:address.byte_length()]))
    except:
        raise Error("ValueError: " + _ar_where(slot, "join") + ": address must be 'host:port', got '" + address + "'")
    if port < 1 or port > 65535:
        raise Error("ValueError: " + _ar_where(slot, "join") + ": port must be in 1..65535, got " + String(port))
    var kind = v.kind(1)
    if kind != SCHEMA_VALUE_NUMBERS and kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: ranks must be a list of ints")
    var ranks = List[Int]()
    ref rv = _VP(unsafe_from_address=v.at)[1]
    if kind == SCHEMA_VALUE_INT:
        ranks.append(Int(rv.integer))
    else:
        for k in range(len(rv.numbers)):  # driver-loop: over this worker's replica ranks (once per join)
            var x = rv.numbers[k]
            if x != Float64(Int(x)):
                raise Error("TypeError: ranks must be a list of ints")
            ranks.append(Int(x))
    var world = v.integer(2, "world_size")
    if world < 1:
        raise Error("ValueError: " + _ar_where(slot, "join") + ": world_size must be >= 1")
    var name = String("")
    if not v.nil(3):
        name = _ar_text(v, 3, "name")
    var connect_timeout = 60.0 if v.nil(4) else v.real(4, "connect_timeout")
    var timeout = 120.0 if v.nil(5) else v.real(5, "timeout")
    var n = 0
    for j in range(J):  # driver-loop: over the parameter tensors
        n += arr.elements(j)
    var vendor = String("cpu")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        vendor = cross_vendor_text(MEMBER_ROUTE_VENDOR)
    optimizer_worker_join(slot[].worker, host, port, name, ranks, world, vendor, connect_timeout, timeout, n,
                          _ar_digest(slot, arr, J, 0))


# ---------------------------------------------------------------- lane w600 (S1): a Sequential's own parameters


@always_inline
def _live_query(query: Int) -> Bool:
    """The methods whose array block starts with the held parameters (module note of training/module_live_params.mojo):
    the steps (step_device included), the resident parameters' upload and download, the distributed step and join."""
    return (query == Q_STEP or query == Q_STEP_ACCUMULATED or query == Q_STEP_DEVICE or query == Q_PARAMS_TO_DEVICE
            or query == Q_PARAMS_TO_HOST or query == Q_STEP_ALL_REDUCE or query == Q_JOIN)


@always_inline
def _live_grads_only(query: Int) -> Bool:
    """The methods whose array block is the gradients alone (one per tensor): their upload and download."""
    return query == Q_GRADS_TO_DEVICE or query == Q_GRADS_TO_HOST


def _live_prefix(slot: _SlotPtr, call: _CallPtr, head: Bool, own: Bool, where: String) raises:
    """The call's array block as a caller bound to arrays hands it over (module note of
    training/module_live_params.mojo): with `head`, one VIEW per model tensor of each model's storage (its address of
    this call's VIEW, `params_at`; offset, native rank and dims; float32, written in place), then with `own` the call's
    arrays, one flat gradient vector per model per gradient list (models in the order given), each cut into one view
    per tensor of its model at the same offsets (its own dtype and item size); `_step_reduced`'s swap of the block,
    restored by `_live_restore`. Nothing is copied; the kept lists are refilled in place (their capacity is kept: no
    allocation after the first call). A call array that is not such a flat vector is refused in words (a model's linear
    weights are stored (in, out): a per-tensor (out, in) gradient of a square layer would be read transposed)."""
    ref live = slot[].live
    var arr = _Arrays(call)
    var M = live.models()
    if own:
        if arr.count % M != 0:
            raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + where + ": an optimizer over "
                + String(M) + " models takes one gradient vector per model; got " + String(arr.count) + " arrays")
        for i in range(arr.count):  # driver-loop: over the call's gradient vectors (their shapes, no data)
            if arr.rank(i) != 1 or arr.elements(i) != live.n_params[i % M]:
                raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + where + ": an optimizer "
                    + "given model.parameters() takes each gradient as ONE flat vector of the model's "
                    + String(live.n_params[i % M]) + " parameter values in params_ order, as "
                    + "Sequential.loss_and_grads returns it; got an array of shape " + _shape_text(arr, i))
    live.saved_arrays = call[].arrays
    live.saved_count = call[].array_count
    live.saved_ranks = call[].array_ranks
    live.saved_shapes = call[].array_shapes
    live.saved_dtypes = call[].array_dtypes
    live.saved_keys = call[].array_keys
    live.addr.clear()
    live.ranks.clear()
    live.shape_at.clear()
    live.dtypes.clear()
    live.keys.clear()
    if head:
        for j in range(live.count):  # driver-loop: over the models' parameter tensors (their addresses, no data)
            live.addr.append(live.params_at[live.model_of[j]] + 4 * live.offsets[j])
            live.ranks.append(live.t_rank[j])
            live.shape_at.append(live.t_shape[j])
            live.dtypes.append(Int64(LIVE_F32_INOUT))
            live.keys.append(0)
    var views = 0
    if own and arr.count > 0:
        var dp = _I64P(unsafe_from_address=arr.dtypes)
        for i in range(arr.count):  # driver-loop: over the call's gradient vectors (one per model per list)
            var item = member_dtype_bytes(Int(dp[i]))
            var base = arr.address(i)
            var m = i % M
            for j in range(live.first_of[m], live.first_of[m + 1]):  # driver-loop: over model m's tensors (addresses)
                live.addr.append(base + item * live.offsets[j])
                live.ranks.append(live.t_rank[j])
                live.shape_at.append(live.t_shape[j])
                live.dtypes.append(dp[i])
                live.keys.append(0)
        views = (arr.count // M) * live.count
    call[].arrays = Int(live.addr.unsafe_ptr())
    call[].array_count = (live.count if head else 0) + views
    call[].array_ranks = Int(live.ranks.unsafe_ptr())
    call[].array_shapes = Int(live.shape_at.unsafe_ptr())
    call[].array_dtypes = Int(live.dtypes.unsafe_ptr())
    call[].array_keys = Int(live.keys.unsafe_ptr())


def _live_restore(slot: _SlotPtr, call: _CallPtr):
    """The call's own array block back (after `_live_prefix`), on every path."""
    ref live = slot[].live
    call[].arrays = live.saved_arrays
    call[].array_count = live.saved_count
    call[].array_ranks = live.saved_ranks
    call[].array_shapes = live.saved_shapes
    call[].array_dtypes = live.saved_dtypes
    call[].array_keys = live.saved_keys


def _live_bind(slot: _SlotPtr, call: _CallPtr) raises -> Bool:
    """The registry of an optimizer constructed over a model (`module`) built over VIEWS of the model's storage by
    `_bind`, the one body (module note of training/module_live_params.mojo): the model's layout read once, its
    storage's address for this call, the views as the block (the call's own arrays set aside and restored). False,
    nothing built, when the model has no parameters yet (the next call that needs them binds). Once per optimizer
    (and again only after set_params rebuilds it); the optimizer's state is then allocated once, by `_bind`, and kept
    across every step, as for arrays."""
    var name = optim_kind_name(slot[].kind)  # (the refusals add "mojolearn."; no text is built per step)
    if not module_live_ready(slot[].live, name):
        return False
    module_live_view(slot[].live, name)
    _live_prefix(slot, call, True, False, "bind")
    try:
        _bind(slot, call)
    except error:
        _live_restore(slot, call)
        raise error^
    _live_restore(slot, call)
    return True


def _live_unbound_text(slot: _SlotPtr) -> String:
    return ("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ": the model it was given has no parameters "
        + "yet; fit it, take a train_step or call load_state_dict before the optimizer's first step")


def _live_step(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """A method of `_live_query` or `_live_grads_only` on an optimizer constructed over a Sequential (module note of
    training/module_live_params.mojo): the registry bound at the first such call, the model's storage VIEWED (its
    address, nothing copied), the method's own body over the block of views and the call's gradient vectors cut into
    views (`_method_body`, exactly as for caller arrays), then DONE when the body wrote the storage (every method but
    params_to_device, step_device and the gradients' transfers). Per call: two member calls of a few words each and the
    block's address lists refilled in place; no transfer, no allocation after the first call (module note)."""
    if not slot[].bound:
        if not _live_bind(slot, call):
            raise Error(_live_unbound_text(slot))
    var name = optim_kind_name(slot[].kind)  # a literal's String: no text built per step
    var head = not _live_grads_only(query)
    if head:
        module_live_view(slot[].live, name)
    _live_prefix(slot, call, head, query != Q_PARAMS_TO_DEVICE and query != Q_PARAMS_TO_HOST
                 and query != Q_JOIN, _query_where(query))
    try:
        _method_body(slot, call, query, slot[].kind)
    except error:
        _live_restore(slot, call)
        raise error^
    _live_restore(slot, call)
    if head and query != Q_PARAMS_TO_DEVICE and query != Q_STEP_DEVICE:
        module_live_done(slot[].live, name)


def _scaler_live_step(slot: _SlotPtr, opt: _SlotPtr, handle: Int, call: _CallPtr) raises:
    """GradScaler.step(optimizer, grads) of an optimizer constructed over a Sequential (`_scaler_method`'s Q_GS_STEP in
    the same order and words): the call's block is the model's gradient (one flat vector in params_ order); the
    optimizer's registry bound at its first call, the storage viewed and put in front of the gradient's views, the
    unscale and finite check and the optimizer's step as for arrays, the block restored, DONE when the step was
    taken."""
    if not opt[].bound:
        if not _live_bind(opt, call):
            raise Error(_live_unbound_text(opt))
    var name = optim_kind_name(opt[].kind)  # a literal's String: no text built per step
    var J = opt[].live.count
    module_live_view(opt[].live, name)
    _live_prefix(opt, call, True, True, "GradScaler.step")
    var stepped = False
    try:
        var arr = _Arrays(call)
        if arr.count != 2 * J:
            raise Error("ValueError: GradScaler.step: one gradient vector of the model's parameters is taken; got "
                        + String(opt[].live.saved_count))
        _scaler_grads(slot, arr, J, "GradScaler.step")
        if amp_scaler_step_begin(slot[].scaler, handle, slot[].gs_grads, slot[].gs_counts):
            stepped = True
            call[].block = Q_STEP
            if _torch(opt[].kind):
                _step_torch(opt, call, Q_STEP)
            else:
                _seq_step(opt, call)
            call[].block = Q_GS_STEP
        amp_scaler_step_end(slot[].scaler, handle)
    except error:
        call[].block = Q_GS_STEP
        _live_restore(opt, call)
        raise error^
    _live_restore(opt, call)
    if stepped:
        module_live_done(opt[].live, name)


# ---------------------------------------------------------------- lane w605: the step where the parameters live
# (training/module_live_params.mojo THE STEP WHERE THE PARAMETERS LIVE; sequence/module_params_words.mojo THE STEP IN
# THE MODEL'S OWN LIBRARY). Every column: the update runs in the model's library (sequence/model_live_step.mojo, the
# compiled fit's kernels), the state in its block. Per step: one member call of the first model (and an OPEN of each
# other model), the request's kept lists refilled in place, no allocation after the first step, no transfer here.


@always_inline
def _live_form_of(kind: Int) -> Int:
    if kind == OPTIM_LAMB:
        return LIVE_FORM_LAMB
    if kind == OPTIM_ADAFACTOR:
        return LIVE_FORM_ADAFACTOR
    return LIVE_FORM_OPT


@always_inline
def _live_slots_of(kind: Int) -> Int:
    """The block's state slots: the torch trio's exp_avg (SGD's momentum buffer) and exp_avg_sq; the element-wise
    sequence optimizers' three slots; LAMB's two; Adafactor's rows and columns (S1, S2)."""
    if _torch(kind) or kind == OPTIM_LAMB or kind == OPTIM_ADAFACTOR:
        return 3
    return 7


@always_inline
def _live_device_form(query: Int) -> Bool:
    """The methods the step in the model's library serves (lane w605): the steps, the gradients' and the
    parameters' moves. step_all_reduce and join keep the views (training/module_live_params.mojo VIEW), their step the
    one below (`_step_reduced`)."""
    return (query == Q_STEP or query == Q_STEP_DEVICE or query == Q_STEP_ACCUMULATED or query == Q_PARAMS_TO_DEVICE
            or query == Q_PARAMS_TO_HOST or query == Q_GRADS_TO_DEVICE or query == Q_GRADS_TO_HOST)


def _live_shapes(slot: _SlotPtr, mut rows: List[Int], mut cols: List[Int]):
    """Each tensor's rows and columns (Adafactor's factors; LAMB reads only the offsets): the sequence registry's
    shapes, read at bind over the model's native layout (rank 1: the vector's length and 0)."""
    rows.clear()
    cols.clear()
    var s = 0
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (their shape words)
        var rank = slot[].ranks[i]
        rows.append(slot[].shapes[s] if rank >= 1 else 1)
        cols.append(slot[].shapes[s + 1] if rank == 2 else 0)
        s += rank


def _live_head(slot: _SlotPtr, phase: Int, grad: Int):
    """The request's head, its model words and the packing runs (and, for LAMB and Adafactor, their tensors after
    the caller's ranges: `_live_tensors`)."""
    ref live = slot[].live
    module_live_request(live, phase, Int(slot), _live_form_of(slot[].kind), grad, _live_slots_of(slot[].kind))
    module_live_add_runs(live)


def _live_tensors(slot: _SlotPtr):
    """LAMB's and Adafactor's tensors section (after the ranges: none for them)."""
    var kind = slot[].kind
    if kind != OPTIM_LAMB and kind != OPTIM_ADAFACTOR:
        return
    _live_shapes(slot, slot[].gs_grads, slot[].gs_counts)  # the GradScaler lists of a non-scaler: free scratch
    module_live_add_tensors(slot[].live, slot[].gs_grads, slot[].gs_counts)


def _live_state_entries(slot: _SlotPtr) raises:
    """The state entries of a STATE_PUT / STATE_GET: the host words of every slot of the optimizer's state, at their
    offsets in the block (packed order)."""
    ref live = slot[].live
    var kind = slot[].kind
    if _torch(kind):
        for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups (a range each)
            _host_moments(slot[].groups[gi])
            ref g = slot[].groups[gi]
            var lo = live.packed_at[g.first]
            module_live_add_state(live, 0, lo, g.n_total, Int(g.m.unsafe_ptr()))
            module_live_add_state(live, 1, lo, g.n_total, Int(g.v.unsafe_ptr()))
        return
    if kind == OPTIM_ADAFACTOR:
        var row_at = 0
        var col_at = 0
        var s = 0
        for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (a factor pair each)
            var rank = slot[].ranks[i]
            var rows = slot[].shapes[s] if rank >= 1 else 1
            var cols = slot[].shapes[s + 1] if rank == 2 else 0
            module_live_add_state(live, 0, row_at, rows, Int(slot[].slots[2 * i].unsafe_ptr()))
            if cols > 0:
                module_live_add_state(live, 1, col_at, cols, Int(slot[].slots[2 * i + 1].unsafe_ptr()))
            row_at += rows
            col_at += cols
            s += rank
        return
    for k in range(len(slot[].slots)):  # small-loop(two or three state buffers)
        module_live_add_state(live, k, 0, live.n_total, Int(slot[].slots[k].unsafe_ptr()))


def _live_state(slot: _SlotPtr, put: Bool) raises:
    """STATE_PUT (the host words into the block; the block is made by the first) or STATE_GET (the block's state into
    the host words). Once at the first step, at a load, at a state read after steps: never per step."""
    var name = optim_kind_name(slot[].kind)
    _live_head(slot, LIVE_PHASE_STATE_PUT if put else LIVE_PHASE_STATE_GET, LIVE_GRAD_KEPT)
    _live_tensors(slot)
    _live_state_entries(slot)
    module_live_send(slot[].live, name)
    if put:
        slot[].live.block_made = True
        slot[].live.host_newer = False
    slot[].live.block_fresh = False


def _live_ready(slot: _SlotPtr) raises:
    """The block made (its first STATE_PUT) or brought up to the host words a load wrote; nothing otherwise."""
    if not slot[].live.block_made or slot[].live.host_newer:
        _live_state(slot, True)


def _live_state_down(slot: _SlotPtr) raises:
    """A state read (state_dict, the state blocks, the digest's words): the block's state into the host words once
    when a step ran since they were last read (one STATE_GET); nothing for an optimizer bound to arrays."""
    if slot[].live.handle != 0 and slot[].live.block_made and slot[].live.block_fresh:
        _live_state(slot, False)


def _live_release(slot: _SlotPtr):
    """The optimizer's block freed in the model's library (its free, or a rebind). Never raises (a model already
    freed holds nothing of it: its library's block goes with the process, the store being by name)."""
    if slot[].live.handle == 0 or not slot[].live.block_made:
        return
    try:
        _live_head(slot, LIVE_PHASE_RELEASE, LIVE_GRAD_KEPT)
        module_live_send(slot[].live, optim_kind_name(slot[].kind))
    except:
        pass
    slot[].live.block_made = False


def _live_grads(slot: _SlotPtr, arr: _Arrays, first: Int, writes: Bool, where: String) raises -> Int:
    """The call's gradient arrays [first, first + M): ONE vector per model, in params_ order (Sequential.
    loss_and_grads's), as a host float32 vector (read in place; float64 or an integer type converted once into a
    kept scratch, unless the step writes the gradient: the clip or the GradScaler's unscale), or a device array of
    this library's device (MOJOLEARN_LAYOUT_DEVICE: a CUDA / ROCm array on device 0, read in place; refused in words
    on the CPU library, for a Metal array, another device or vendor, a stream word or a strided vector). Their
    addresses into the request's model words; the home they share answered (LIVE_GRAD_HOST / _DEVICE)."""
    ref live = slot[].live
    var M = live.models()
    var name = optim_kind_name(slot[].kind)
    if arr.count - first != M:
        raise Error("ValueError: mojolearn." + name + "." + where + ": an optimizer over " + String(M) + " models "
            + "takes one gradient vector per model; got " + String(arr.count - first) + " arrays")
    var home = -1
    for m in range(M):  # driver-loop: over the optimizer's models (one gradient vector each)
        var i = first + m
        var word = Int(_I64P(unsafe_from_address=arr.dtypes)[i]) if arr.dtypes != 0 else MEMBER_F32
        var device = (word & _LAYOUT_DEVICE) != 0
        var mine = LIVE_GRAD_DEVICE if device else LIVE_GRAD_HOST
        if home >= 0 and home != mine:
            raise Error("ValueError: mojolearn." + name + "." + where + ": the gradients use different devices "
                + "(some host arrays, some device arrays)")
        home = mine
        if arr.rank(i) != 1 or arr.elements(i) != live.n_params[m]:
            raise Error("ValueError: mojolearn." + name + "." + where + ": an optimizer given model.parameters() "
                + "takes each gradient as ONE flat vector of the model's " + String(live.n_params[m])
                + " parameter values in params_ order, as Sequential.loss_and_grads returns it; got an array of "
                + "shape " + _shape_text(arr, i))
        if device:
            module_live_grad(live, m, _live_device_address(arr, i, live.n_params[m], name + "." + where))
            continue
        if arr.dtype(i) == MEMBER_F32:
            module_live_grad(live, m, arr.address(i))
            continue
        if writes:
            raise Error("TypeError: mojolearn." + name + "." + where + ": grads[" + String(m) + "] is "
                + _dtype_name(arr.dtype(i)) + " and this step writes the gradient in place (max_norm's clip or the "
                + "GradScaler's unscale): give float32 gradients (an in-place update is never written into a "
                + "converted copy)")
        while len(slot[].cast) <= m:  # small-loop(the kept scratch lists, grown once)
            slot[].cast.append(List[Float32]())
        _cast_f32_into(arr, i, arr.elements(i), "gradient", slot[].cast[m])
        module_live_grad(live, m, Int(slot[].cast[m].unsafe_ptr()))
    return home


def _live_device_address(arr: _Arrays, i: Int, n: Int, where: String) raises -> Int:
    """A gradient given as a device array (capi/mojolearn_core.h mojolearn_device_array, 22 words at the array's
    address): its device address, when it is a float32 C-ordered vector of n values on THIS library's device and
    vendor, stream word 0 (the caller finished its writes). The words of autograd/session_op_admit.mojo
    `device_input`, the one other reader of a device array."""
    var d = _I64P(unsafe_from_address=arr.address(i))
    var address = Int(d[0])
    var code = Int(d[1])
    var rank = Int(d[2])
    var vendor = Int(d[3])
    var ordinal = Int(d[4])
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("TypeError: mojolearn." + where + ": a device array cannot be read by this library, the CPU "
            + "library (it reads host arrays only); copy the gradient to the host first (a PyTorch tensor: .cpu())")
    if Int(d[5]) != 0:
        raise Error("ValueError: mojolearn." + where + ": a device array's stream word must be 0 (the caller "
            + "finishes its writes before the call)")
    if vendor == VENDOR_METAL:
        raise Error("TypeError: mojolearn." + where + ": a Metal device array cannot be lent to the library; copy "
            + "the gradient to the host first (.cpu())")
    if vendor != MEMBER_ROUTE_VENDOR or ordinal != 0:
        raise Error("TypeError: mojolearn." + where + ": the gradient is on another device (vendor " + String(vendor)
            + ", device " + String(ordinal) + ") than the model's parameters (vendor " + String(MEMBER_ROUTE_VENDOR)
            + ", device 0, this library's); move it there (.to('cuda:0')) or to the host (.cpu())")
    if code != MEMBER_F32 or rank != 1 or Int(d[6]) != n:
        raise Error("ValueError: mojolearn." + where + ": a device gradient must be a float32 vector of the model's "
            + String(n) + " parameter values")
    var stride = Int(d[14])
    if stride != 0 and stride != 4:
        raise Error("ValueError: mojolearn." + where + ": a device gradient must be contiguous (its stride is "
            + String(stride) + " bytes)")
    if address == 0:
        raise Error("ValueError: mojolearn." + where + ": a device array's address is NULL")
    return address


def _live_torch_ranges(slot: _SlotPtr) raises:
    """The torch trio's update ranges: each parameter group's packed words [lo, lo + n_total) with its op_opt kind
    (SGD 0, Adam 1, AdamW 2: sequence/ops.mojo's codes are the member's), flags (nesterov), step word, rate (the
    schedule's value at t + 1, torch's lr_at, or the group's lr) and the host scalars of step t + 1 from the group's
    carried products (sequence/recurrent.mojo opt_scalars, one product a step; recomputed from step 1 once when a load
    set t). The group's new count and products are committed by `_live_torch_commit` when the step ran.

    Lane w605a: the bias corrections are the STANDALONE optimizer's (training/checks/optimizer_contract.mojo
    step_scalars: beta^t by squaring, `pow_int_f32`, DEVIATION 1171), so a bound SGD / Adam / AdamW steps exactly as
    the same optimizer over arrays: one element body (sequence/opt_torch_body.mojo) and one set of scalars. Nothing is
    carried between steps (the products w605 kept per group are gone): O(log t) products a group a step, and a load
    needs no replay from step 1. SGD's momentum start is per TENSOR (torch: `momentum_buffer is None`, a tensor's own
    state): a group's tensors whose buffers exist and those that start are separate runs (one range when they agree:
    every step but the first after a load of a partial state)."""
    ref live = slot[].live
    var G = len(slot[].groups)
    for gi in range(G):  # driver-loop: over parameter groups (a range each)
        ref g = slot[].groups[gi]
        ref h = g.hyper
        var lr = h.lr
        if slot[].has_sched:
            var r = lr_spec_value(slot[].sched, g.t + 1)
            if r.status != 0:
                raise Error("ValueError: mojolearn optimizer: the learning-rate schedule refused step "
                    + String(g.t + 1) + " (status " + String(r.status) + ")")
            lr = Float64(r.value)
        var sgd = h.kind == OPTIM_SGD
        var cfg = OptConfig(h.kind, 1 if h.nesterov != 0 else 0, Float32(h.momentum if sgd else h.beta1),
                            Float32(0.0 if sgd else h.beta2), Float32(h.eps), Float32(h.weight_decay),
                            Float32(h.dampening if sgd else 0.0))
        var t = g.t + 1
        var lr32 = Float32(lr)
        # op_opt's f5 / f6: the contract's step_size = lr / (1 - beta1^t) and sqrt(1 - beta2^t), line for line
        # (SGD reads neither; f7 its dampening)
        var f5 = Float32(0.0)
        var f6 = Float32(0.0)
        if not sgd:
            f5 = ftz(identical_div(lr32, ftz(Float32(1.0) - pow_int_f32(cfg.f1, t))))
            f6 = ftz(identical_sqrt(ftz(Float32(1.0) - pow_int_f32(cfg.f2, t))))
        var lo = live.packed_at[g.first]
        if not sgd or cfg.f1 == Float32(0.0):
            module_live_add_range(live, lo, lo + g.n_total, h.kind, cfg.flags, t, Float64(lr32), Float64(cfg.f1),
                                  Float64(cfg.f2), Float64(cfg.eps), Float64(cfg.wd), f5, f6, cfg.f7)
        else:
            # SGD's step word decides each run's momentum start (op_opt: buf = g at step word 1, continued at 2 and
            # after): a run of the group's adjacent tensors that agree on `init`
            var j0 = 0
            for j in range(1, g.count + 1):  # driver-loop: over the group's tensors (runs of one momentum start)
                if j < g.count and (g.init[j] != 0) == (g.init[j0] != 0):
                    continue
                var a = live.packed_at[g.first + j0]
                var b = live.packed_at[g.first + j - 1] + live.sizes[g.first + j - 1]
                module_live_add_range(live, a, b, h.kind, cfg.flags, max(t, 2) if g.init[j0] != 0 else 1,
                                      Float64(lr32), Float64(cfg.f1), Float64(cfg.f2), Float64(cfg.eps),
                                      Float64(cfg.wd), f5, f6, cfg.f7)
                j0 = j
        slot[].lr_used = Float64(lr32)


def _live_torch_commit(slot: _SlotPtr, stepped: Bool):
    """The groups' counts after the step (nothing after a GradScaler's skipped step: torch's `state['step']` does not
    move; lane w605a: no carried products to put back)."""
    if not stepped:
        return
    for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups
        ref g = slot[].groups[gi]
        g.t += 1
        g.pristine = False
        if g.hyper.kind == OPTIM_SGD and g.hyper.momentum != 0.0:
            for j in range(len(g.init)):  # driver-loop: over the group's tensors (their momentum buffers now exist)
                g.init[j] = Int32(1)
    if stepped and slot[].has_sched and not slot[].grouped:
        slot[].lr = slot[].lr_used
        slot[].groups[0].hyper.lr = slot[].lr


def _live_seq_lr(slot: _SlotPtr) raises -> Float64:
    """A sequence optimizer's rate of step t + 1 (its schedule's value, read once, as `_seq_step`)."""
    if slot[].has_sched:
        if len(slot[].lr_word) != 1:
            slot[].lr_word = List[Float32](length=1, fill=Float32(0))
        var evaluation = optimizer_schedule_evaluation(slot[].sched_door, slot[].sched, Int(slot[].words[0]) + 1,
                                                       False)
        evaluation.fill(_F32P(unsafe_from_address=Int(slot[].lr_word.unsafe_ptr())))
        slot[].lr = Float64(slot[].lr_word[0])
    return slot[].lr


def _live_seq_words(slot: _SlotPtr) raises -> Int:
    """A sequence optimizer's step words (sequence/opt_public.mojo begin_step, LAMB's and the element-wise forms'
    scalars) and form scalars into the request; the step's t. Nothing of the optimizer changes before the commit."""
    ref live = slot[].live
    var kind = slot[].kind
    var t = Int(slot[].words[0]) + 1
    var t0 = Int(slot[].words[1])
    if t0 >= t:
        # a rewound t: the carried scalars restart at 1.0 from step 0 (begin_step), here and at the commit
        for k in range(len(slot[].sc)):  # small-loop(two or three carried scalars)
            slot[].sc[k] = Float32(1.0)
        slot[].words[1] = Int64(0)
        t0 = 0
    var lr = _live_seq_lr(slot)
    if kind == OPTIM_ADAFACTOR or kind == OPTIM_LAMB:
        # the form's scalars at LF_FORM: lr then the optimizer's five words (Adafactor: beta2_decay, eps0, eps1, d,
        # weight_decay; LAMB: beta1, beta2, eps, weight_decay, max_grad_norm), LAMB's two bias corrections after
        module_live_scalar(live, LF_FORM, lr)
        for k in range(5):  # small-loop(the optimizer's five words)
            module_live_scalar(live, LF_FORM + 1 + k, slot[].fp[k])
        module_live_flag(live, LS_T, t)
        if kind == OPTIM_ADAFACTOR:
            module_live_flag(live, LS_NEGATE, 1 if Int(slot[].words[8]) != 0 else 0)
            return t
        var flags = Int(slot[].words[8])
        var bias = lamb_bias(flags, t, t0, Float32(slot[].fp[0]), Float32(slot[].fp[1]),
                             FP(unsafe_from_address=Int(slot[].sc.unsafe_ptr())), True)
        module_live_scalar(live, LF_FORM + 6, Float64(bias[0]))
        module_live_scalar(live, LF_FORM + 7, Float64(bias[1]))
        module_live_flag(live, LS_LAMB_FLAGS, flags)
        return t
    var cfg = OptConfig(slot[].seq_kind, slot[].flags, Float32(slot[].fp[0]), Float32(slot[].fp[1]),
                        Float32(slot[].fp[2]), Float32(slot[].fp[3]), Float32(slot[].fp[4]))
    var st = OptState()
    var k0 = 1
    if t0 > 0:
        st.pw1 = slot[].sc[0]
        st.pw2 = slot[].sc[1]
        st.mu_prod = slot[].sc[2]
        k0 = t0 + 1
    for k in range(k0, t):  # driver-loop: over steps the carried scalars missed (none in a run of steps)
        _ = opt_scalars(cfg, st, k, Float32(lr))
    var sc = opt_scalars(cfg, st, t, Float32(lr))
    module_live_add_range(live, 0, live.n_total, slot[].seq_kind, slot[].flags, t, Float64(Float32(lr)),
                          Float64(cfg.f1), Float64(cfg.f2), Float64(cfg.eps), Float64(cfg.wd), sc[0], sc[1], sc[2])
    # the products of step t, written into the optimizer's carried scalars at the commit (kept one-word lists)
    if len(live.g_pw1) != 1:
        live.g_pw1 = List[Float32](length=1, fill=Float32(1.0))
        live.g_pw2 = List[Float32](length=1, fill=Float32(1.0))
        live.g_mu = List[Float32](length=1, fill=Float32(1.0))
    live.g_pw1[0] = st.pw1
    live.g_pw2[0] = st.pw2
    live.g_mu[0] = st.mu_prod
    return t


def _live_seq_commit(slot: _SlotPtr, t: Int):
    """A sequence optimizer's words after the step (sequence/opt_public.mojo's step bodies' last statements)."""
    var kind = slot[].kind
    slot[].words[0] = Int64(t)
    if kind == OPTIM_ADAFACTOR:
        return
    if kind == OPTIM_LAMB:
        var flags = Int(slot[].words[8])
        if (flags & 8) != 0:
            var bias = lamb_bias(flags, t, Int(slot[].words[1]), Float32(slot[].fp[0]), Float32(slot[].fp[1]),
                                 FP(unsafe_from_address=Int(slot[].sc.unsafe_ptr())), True)
            slot[].sc[0] = bias[2]
            slot[].sc[1] = bias[3]
            slot[].words[1] = Int64(t)
        return
    slot[].sc[0] = slot[].live.g_pw1[0]
    slot[].sc[1] = slot[].live.g_pw2[0]
    slot[].sc[2] = slot[].live.g_mu[0]
    slot[].words[1] = Int64(t)


def _live_begin(slot: _SlotPtr, call: _CallPtr, phase: Int, grad: Int) raises:
    """The registry bound at the first call (its views of the call's block, `_live_bind`), the block ready, every
    other model opened, the request's head and runs (module note)."""
    if not slot[].bound:
        if not _live_bind(slot, call):
            raise Error(_live_unbound_text(slot))
    _live_ready(slot)
    if slot[].live.models() > 1:
        module_live_open(slot[].live, optim_kind_name(slot[].kind))
    _live_head(slot, phase, grad)


def _live_finish(slot: _SlotPtr, call: _CallPtr, max_norm: Float64, scaled: Bool, inv: Float32) raises -> Bool:
    """The step's flags, ranges (or form scalars) and tensors, the request sent, the optimizer's words committed.
    True when the step ran (False: the GradScaler's device unscale found a non-finite word and the step was
    skipped). `total_norm` answered when max_norm clipped."""
    ref live = slot[].live
    var kind = slot[].kind
    if max_norm > 0.0:
        module_live_flag(live, LS_CLIP, 1)
        module_live_flag(live, LS_WRITE_BACK, 1)
        module_live_scalar(live, LF_MAX_NORM, max_norm)
    if scaled:
        module_live_flag(live, LS_SCALED, 1)
        module_live_scalar(live, LF_INV_SCALE, Float64(inv))
    var t = 0
    if _torch(kind):
        if slot[].groups[0].hyper.maximize:
            module_live_flag(live, LS_NEGATE, 1)
        _live_torch_ranges(slot)
    else:
        t = _live_seq_words(slot)
    _live_tensors(slot)
    module_live_send(live, optim_kind_name(kind))
    var stepped = not (scaled and live.answer[LIVE_A_FOUND] != 0)
    if _torch(kind):
        _live_torch_commit(slot, stepped)
    elif stepped:
        _live_seq_commit(slot, t)
    if stepped:
        live.block_fresh = True
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            if live.models() > 1:
                module_live_done_others(live, optim_kind_name(kind))
    if max_norm > 0.0 and stepped:
        slot[].total_norm = Float64(bitcast[DType.float32](UInt32(Int(live.answer[LIVE_A_NORM]) & 0xFFFFFFFF)))
        slot[].clip_coef = Float64(bitcast[DType.float32](UInt32(Int(live.answer[LIVE_A_COEF]) & 0xFFFFFFFF)))
        _put_f64(call, "total_norm", slot[].total_norm)
    elif _torch(kind):
        slot[].total_norm = _nan()
        slot[].clip_coef = _nan()
    return stepped


def _live_max_norm(slot: _SlotPtr, v: _Vals, at: Int, query: Int) raises -> Float64:
    """The step's max_norm (None: no clip), the torch trio's words; the sequence optimizers take none."""
    if not _torch(slot[].kind) or v.nil(at):
        return 0.0
    var max_norm = v.real(at, "max_norm")
    if not (max_norm > 0.0):
        raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + _query_where(query)
            + ": max_norm must be > 0 or None, got " + String(max_norm) + "; None is how 'no clipping' is spelled")
    return max_norm


def _live_accumulate(slot: _SlotPtr, arr: _Arrays, v: _Vals) raises:
    """step_accumulated's mean of the microbatch gradients (the torch trio's table, OPT_NATIVE_ACCUMULATE: the clause
    9.2 balanced tree, its `tokens` weighting) into the kept per-model vectors `live.acc`; their addresses into the
    request (a host gradient, uploaded once on a GPU column). The microbatch lists are microbatch-major, one vector a
    model each."""
    ref live = slot[].live
    var M = live.models()
    var name = optim_kind_name(slot[].kind)
    if arr.count % M != 0:
        raise Error("ValueError: mojolearn." + name + ".step_accumulated: the microbatch gradient lists must each "
            + "hold one gradient vector per model")
    var a_count = arr.count // M
    if a_count != slot[].accumulation:
        raise Error("ValueError: mojolearn." + name + ".step_accumulated: " + String(a_count) + " microbatch "
            + "gradient lists for accumulation_steps=" + String(slot[].accumulation) + "; the count is part of the "
            + "run's numerical specification; pass one gradient list per microbatch")
    var tokens = -1
    if not v.nil(0):
        tokens = v.integer(0, "tokens")
        if a_count > 1 and tokens < 1:
            raise Error("ValueError: mojolearn.accumulate_grads: tokens must be >= 1")
    while len(live.acc) < M:  # small-loop(the kept vectors, made once)
        live.acc.append(List[Float32]())
    var addresses = List[Int](capacity=arr.count)
    var nbytes = List[Int](capacity=M)
    var destinations = List[Int](capacity=M)
    for m in range(M):  # driver-loop: over the optimizer's models
        if len(live.acc[m]) != live.n_params[m]:
            live.acc[m] = List[Float32](length=live.n_params[m], fill=Float32(0))
        nbytes.append(4 * live.n_params[m])
        destinations.append(Int(live.acc[m].unsafe_ptr()))
    for i in range(arr.count):  # driver-loop: over the microbatch gradient vectors (their addresses)
        var m = i % M
        if not _f32_ok(arr, i) or arr.rank(i) != 1 or arr.elements(i) != live.n_params[m]:
            raise Error("ValueError: mojolearn." + name + ".step_accumulated: each microbatch gradient is ONE flat "
                + "float32 vector of the model's " + String(live.n_params[m]) + " parameter values")
        addresses.append(arr.address(i))
    var accumulate = List[OptimizerAccumulateCall]()
    accumulate.append(OptimizerAccumulateCall(addresses^, nbytes^, destinations^, a_count, tokens))
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].a.append(Int(accumulate.unsafe_ptr()))
    _ = _table(_opt_table(), slot, OPT_NATIVE_ACCUMULATE)
    _ = accumulate^
    for m in range(M):  # driver-loop: over the optimizer's models
        module_live_grad(live, m, Int(live.acc[m].unsafe_ptr()))


def _live_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """A method of `_live_device_form` on an optimizer constructed over Sequentials (lane w605, module note)."""
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var name = optim_kind_name(slot[].kind)
    ref live = slot[].live
    if query == Q_PARAMS_TO_DEVICE or query == Q_PARAMS_TO_HOST:
        if not slot[].bound:
            if not _live_bind(slot, call):
                raise Error(_live_unbound_text(slot))
        if query == Q_PARAMS_TO_HOST:
            module_live_settle(live, name)
            return
        # params_to_device(): every model's storage made ready where it lives (its session opened: the parameters
        # uploaded once)
        module_live_open_first(live, name)
        module_live_open(live, name)
        return
    if query == Q_GRADS_TO_DEVICE or query == Q_GRADS_TO_HOST:
        _live_begin(slot, call, LIVE_PHASE_GRADS_UP if query == Q_GRADS_TO_DEVICE else LIVE_PHASE_GRADS_DOWN,
                    LIVE_GRAD_HOST)
        var home = _live_grads(slot, arr, 0, query == Q_GRADS_TO_HOST, String("grads_to_device")
                               if query == Q_GRADS_TO_DEVICE else String("grads_to_host"))
        if home != LIVE_GRAD_HOST:
            raise Error("TypeError: mojolearn." + name + ": grads_to_device / grads_to_host move host arrays; give a "
                + "device gradient to step() itself")
        _live_tensors(slot)
        module_live_send(live, name)
        return
    if slot[].grouped and query != Q_STEP:
        raise Error("ValueError: an optimizer with parameter groups takes step(grads, max_norm) only "
            + "(no step_device or accumulated step)")
    var max_norm = _live_max_norm(slot, v, 1 if query == Q_STEP_ACCUMULATED else 0, query)
    _live_begin(slot, call, LIVE_PHASE_STEP, LIVE_GRAD_HOST)
    if query == Q_STEP_ACCUMULATED:
        if not _torch(slot[].kind):
            raise Error("member ABI: " + name + " has no method query " + String(query))
        _live_accumulate(slot, arr, v)
    elif query == Q_STEP_DEVICE and arr.count == 0:
        module_live_flag(live, LS_GRAD, LIVE_GRAD_KEPT)  # grads_to_device's gradient, in the block
    else:
        module_live_flag(live, LS_GRAD, _live_grads(slot, arr, 0, max_norm > 0.0, _query_where(query)))
    _ = _live_finish(slot, call, max_norm, False, Float32(1.0))


def _live_scaler_step(slot: _SlotPtr, opt: _SlotPtr, handle: Int, call: _CallPtr) raises:
    """GradScaler.step(optimizer, grads) of an optimizer constructed over Sequentials (lane w605): the gradient vectors
    (one a model) unscaled where they are (host vectors by the scaler's own host body, in place, its flag known
    here; device arrays by the same body in the model's library, its flag one word read back), then the optimizer's
    step where the parameters live unless a word was not finite (torch's protocol and words, autograd/amp_scaler.mojo)."""
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var max_norm = _live_max_norm(opt, v, 0, Q_STEP)
    _live_begin(opt, call, LIVE_PHASE_STEP, LIVE_GRAD_HOST)
    var home = _live_grads(opt, arr, 0, True, "GradScaler.step")
    module_live_flag(opt[].live, LS_GRAD, home)
    if home == LIVE_GRAD_HOST:
        _scaler_grads(slot, arr, 0, "GradScaler.step")
        if amp_scaler_step_begin(slot[].scaler, handle, slot[].gs_grads, slot[].gs_counts):
            _ = _live_finish(opt, call, max_norm, False, Float32(1.0))
        amp_scaler_step_end(slot[].scaler, handle)
        return
    var stage = amp_scaler_device_begin(slot[].scaler, handle)
    if stage == 3:
        amp_scaler_step_end(slot[].scaler, handle)  # unscale_ found a non-finite word: the step is skipped
        return
    if stage == 1:
        var stepped = _live_finish(opt, call, max_norm, True, amp_scaler_inv_scale(slot[].scaler))
        amp_scaler_device_found(slot[].scaler, handle, not stepped)
    else:
        _ = _live_finish(opt, call, max_norm, False, Float32(1.0))
    amp_scaler_step_end(slot[].scaler, handle)


def _live_scaler_unscale(slot: _SlotPtr, opt: _SlotPtr, handle: Int, call: _CallPtr) raises:
    """GradScaler.unscale_(optimizer, grads) of a bound optimizer given device gradients: the same body where they
    live (the model's library), in place, the flag recorded (one word read back)."""
    var arr = _Arrays(call)
    _live_begin(opt, call, LIVE_PHASE_UNSCALE, LIVE_GRAD_DEVICE)
    _ = _live_grads(opt, arr, 0, True, "GradScaler.unscale_")
    module_live_scalar(opt[].live, LF_INV_SCALE, Float64(amp_scaler_inv_scale(slot[].scaler)))
    _live_tensors(opt)
    module_live_send(opt[].live, optim_kind_name(opt[].kind))
    amp_scaler_device_found(slot[].scaler, handle, opt[].live.answer[LIVE_A_FOUND] != 0)


def _refuse_device_arrays(call: _CallPtr, kind: Int, method: String) raises:
    """lane w605: the C root admits a device array for a step's gradient (core/member_array_block.mojo
    `member_array_device_method`) only an optimizer bound to a Sequential reads; one bound to arrays (or the fast
    library's amsgrad, which keeps w600a's host views) refuses it in words (its table reads host words). One bit test
    per array of the call; the words built only on a refusal (`method` is a literal)."""
    var arr = _Arrays(call)
    if arr.dtypes == 0:
        return
    for i in range(arr.count):  # small-loop(the call's arrays: one per parameter tensor)
        if (Int(_I64P(unsafe_from_address=arr.dtypes)[i]) & _LAYOUT_DEVICE) != 0:
            raise Error("TypeError: mojolearn." + optim_kind_name(kind) + "." + method + ": a device array is read "
                + "only by an optimizer constructed over a model's parameters (module=model, Python: "
                + "model.parameters()) without amsgrad; copy the gradient to the host first (a PyTorch tensor: "
                + ".cpu())")


def _live_device_grads(arr: _Arrays) -> Bool:
    """The call's arrays are device arrays (their first one's word: `_live_grads` refuses a mix)."""
    return arr.count > 0 and arr.dtypes != 0 and (Int(_I64P(unsafe_from_address=arr.dtypes)[0]) & _LAYOUT_DEVICE) != 0


def _live_reduced(slot: _SlotPtr, call: _CallPtr, base: Int) raises:
    """step_all_reduce's step of a bound optimizer: the reduced gradient at `base` (one host vector in registry order:
    the block's packed order) stepped where the parameters live (LIVE_GRAD_PACKED: uploaded once on a GPU column)."""
    var v = _Vals(call[].values, call[].value_count)
    var max_norm = _live_max_norm(slot, v, 0, Q_STEP)
    _live_begin(slot, call, LIVE_PHASE_STEP, LIVE_GRAD_PACKED)
    module_live_grad(slot[].live, 0, base)
    _ = _live_finish(slot, call, max_norm, False, Float32(1.0))


def _refuse_parameter_copies(slot: _SlotPtr, call: _CallPtr) raises:
    """An optimizer bound to ARRAYS that are exactly the copies a Sequential's parameters() / named_parameters()
    handed out (sequence/param_copy_registry.mojo: their key over the float32 arrays in order) is refused in words:
    stepped, they would change nothing in the model (the silent defect of PYTORCH_ALIGNMENT_2026-12-21 S1). The same
    refusal in every language, here in the core. Once per bind: one pass over the arrays' words."""
    var arr = _Arrays(call)
    var J = arr.count
    if J < 1:
        return
    var key = param_copy_key_start()
    for i in range(J):  # driver-loop: over the parameter arrays (bind, once)
        if arr.dtype(i) != MEMBER_F32:
            return  # (refused by the registry's own float32 check)
        key = param_copy_key_add(key, arr.address(i), 4 * arr.elements(i))
    if param_copy_seen(key, J):
        raise Error("TypeError: mojolearn." + optim_kind_name(slot[].kind) + ": these arrays are the copies a "
            + "Sequential's parameters() handed out; stepping them would not change the model. Construct the "
            + "optimizer with module=model to train the model's own parameters (Python: give it model.parameters() "
            + "itself)")


def _bind_entry(slot: _SlotPtr, call: _CallPtr) raises:
    """bind_params(*params, groups=None): for an optimizer constructed with `module` (a Sequential; NEW keeps its
    handle, the construction holds it), the registry over the model's own storage (`_live_bind`; deferred to the
    first step when the model has no parameters yet; groups then need a model with parameters at construction, as
    their counts name its tensors), arrays given as well refused in words; otherwise `_bind` over the caller's arrays,
    as before. Once per bind (the construction's delivered call, or set_params(params=))."""
    if slot[].live.handle == 0:
        _refuse_parameter_copies(slot, call)
        _bind(slot, call)
        return
    var name = "mojolearn." + optim_kind_name(slot[].kind)
    if call[].array_count > 0:
        raise Error("TypeError: " + name + ": give the parameters as arrays or as model.parameters() (module=), "
            + "not both")
    if not _live_bind(slot, call):
        var v = _Vals(call[].values, call[].value_count)
        if _torch(slot[].kind) and (len(v.handles(0)) > 0 or len(slot[].live.group_handles) > 0):
            raise Error("ValueError: " + name + ": parameter groups over a model name its tensors, and the model "
                + "has none yet; fit it or call load_state_dict before making the optimizer")


def _distributed(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    if query == Q_STEP_ALL_REDUCE:
        _step_all_reduce(slot, call)
    elif query == Q_JOIN:
        _join(slot, call)
    else:
        _put_i64(call, "rounds", optimizer_worker_leave(slot[].worker))


def _method(slot: _SlotPtr, call: _CallPtr) raises:
    var query = call[].block
    var kind = slot[].kind
    if kind == OPTIM_PARAM_GROUP:
        raise Error("NotImplementedError: ParamGroup is a parameter group's settings; it has no method " + String(query))
    if kind == OPTIM_GRAD_SCALER:
        _scaler_method(slot, call)  # lane mixed-precision2
        return
    if query == Q_BIND:
        _bind_entry(slot, call)
        return
    if query == Q_ZERO_GRAD:
        _zero_grad(slot, call)
        return
    if query == Q_SET_LR or query == Q_SET_SCHEDULE or query == Q_SET_T or query == Q_SET_FLAGS:
        _set(slot, call, query)
        return
    if slot[].live.handle != 0:
        # lane w600 (S1), w600a: constructed over a Sequential; lane w605: its steps, the gradients' and the
        # parameters' moves run where the parameters live (`_live_call`: the model's library, every column; the fast
        # library's amsgrad, which op_opt has no update for, keeps the views of w600a); step_all_reduce and join keep
        # the views, their step `_live_reduced`; any other method that reads the registry binds it first when the
        # model had no parameters at construction. One Int compare for an optimizer bound to arrays
        if _live_device_form(query) and not slot[].amsgrad:
            _live_call(slot, call, query)
            return
        if _live_query(query) or _live_grads_only(query):
            if query == Q_STEP or query == Q_STEP_DEVICE:
                _refuse_device_arrays(call, kind, "step")  # (amsgrad's host views)
            _live_step(slot, call, query)
            return
        if not slot[].bound and not _live_bind(slot, call):
            raise Error(_live_unbound_text(slot))
        if query == Q_PARAM_DEVICE and not slot[].amsgrad:
            raise Error("TypeError: mojolearn." + optim_kind_name(kind) + ".param_device: an optimizer given "
                + "model.parameters() steps the model's own parameters where they live and holds no copy of them; "
                + "read them from the model (Sequential.parameters(), named_parameters() or state_dict())")
    if query == Q_SET_STATE:
        _live_state_down(slot)  # lane w605: the host words complete before a part of them is replaced
        _set_state(slot, call)
        if slot[].live.handle != 0:
            slot[].live.host_newer = True  # lane w605: the host words are the newest: put before the next step
        return
    if query == Q_LOAD_STATE_DICT:
        _live_state_down(slot)  # lane w605 (as above; nothing for an optimizer bound to arrays)
    if query == Q_STEP or query == Q_STEP_DEVICE:
        _refuse_device_arrays(call, kind, "step")  # lane w605
    _method_body(slot, call, query, kind)
    if query == Q_LOAD_STATE_DICT and slot[].live.handle != 0:
        slot[].live.host_newer = True  # lane w605: a load wrote the host words: put before the next step


def _method_body(slot: _SlotPtr, call: _CallPtr, query: Int, kind: Int) raises:
    """The methods that read the optimizer's registry and state (`_method`'s dispatch after the settings): the steps,
    the state's export and load, the resident parameters' I/O and the distributed step."""
    if _torch(kind):
        if query == Q_STEP or query == Q_STEP_ACCUMULATED or query == Q_STEP_DEVICE:
            _step_torch(slot, call, query)
        elif query == Q_STATE_DICT:
            _state_dict_torch(slot, call)
        elif query == Q_LOAD_STATE_DICT:
            _load_torch(slot, call)
        elif query >= Q_PARAMS_RESIDENT and query <= Q_GRADS_TO_HOST:
            _io_torch(slot, call, query)
        elif query == Q_PARAM_DEVICE:
            _param_device_torch(slot, call)
        elif query >= Q_STEP_ALL_REDUCE and query <= Q_LEAVE:
            # lane dist-optim: reached only after every existing query's test (nothing added before them)
            _distributed(slot, call, query)
        else:
            raise Error("member ABI: " + optim_kind_name(kind) + " has no method query " + String(query))
        return
    if query == Q_STEP:
        _seq_step(slot, call)
    elif query == Q_STATE_DICT:
        _seq_state_dict(slot, call)
    elif query == Q_LOAD_STATE_DICT:
        _seq_load(slot, call)
    elif query == Q_STATE_ITEMS:
        _seq_state_items(slot, call)
    elif query >= Q_STEP_ALL_REDUCE and query <= Q_LEAVE:
        _distributed(slot, call, query)
    else:
        raise Error("member ABI: " + optim_kind_name(kind) + " has no method query " + String(query))


def _optim_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        _close(slot)
        if slot[].kind == OPTIM_GRAD_SCALER:
            amp_scaler_unregister(call[].state)  # lane mixed-precision2
        _ = _STORE.release(call[].state)  # the state is dropped here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        call[].out_cols = 1
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation != MEMBER_OP_PREDICT or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(optim_kind_name(slot[].kind), operation)
    _method(slot, call)
    return 0


def optim_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NN_OPTIM family (schema `MEMBER_ABI`)."""
    try:
        var word = _optim_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ---------------------------------------------------------------- the ParamGroup spec value, read by its receivers


def _apply_torch(spec: ParamGroupSpec, kind: Int, gi: Int, mut h: OptHyper, mut betas_given: Bool) raises:
    """pg_training_construct's keys over the constructor's (bindings/optimizer_native_router_door.mojo :978-999): a
    `beta1` / `beta2` key refused first, then autograd/nn_pg.mojo `pg_admit_key` (the training kinds 0 / 1 / 2 are
    its OPT_SGD / OPT_ADAM / OPT_ADAMW codes: an unknown key, another kind's key, an optimizer-wide key in its
    words), then lr, betas, eps, weight_decay, momentum, dampening, nesterov put in."""
    var gw = "mojolearn." + optim_kind_name(kind) + ": param_groups[" + String(gi) + "]"
    for k in range(len(spec.keys)):  # driver-loop: over one group's keys (construction, once)
        var key = spec.keys[k].copy()
        ref v = spec.values[k]
        if key == "beta1" or key == "beta2":
            raise Error("ValueError: " + gw + ": give 'betas' as a pair (beta1, beta2)")
        pg_admit_key(kind, key, gi)
        if key == "lr":
            h.lr = v.number
        elif key == "weight_decay":
            h.weight_decay = v.number
        elif key == "momentum":
            h.momentum = v.number
        elif key == "dampening":
            h.dampening = v.number
        elif key == "nesterov":
            h.nesterov = 1 if v.number != 0.0 else 0
        elif key == "eps":
            h.eps = v.number
        elif key == "betas":
            if len(v.numbers) != 2:
                raise Error("ValueError: betas must be a pair (beta1, beta2)")
            h.beta1 = v.numbers[0]
            h.beta2 = v.numbers[1]
            betas_given = True


