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
  NEW words (kind word 0; the options packed by the schema; words 9 .. 13 were `lr_schedule`, removed by lane w662:
  a schedule takes its optimizer, training/optim_rates.mojo):
    SGD     [1] lr [2] momentum [3] dampening [4] weight_decay [5] nesterov [6] accumulation_steps [7] maximize
            [8] resident (-1 None, 0 False, 1 True)
    Adam(W) [1] lr [2] beta1 [3] beta2 [4] eps [5] weight_decay [6] accumulation_steps [7] maximize [8] resident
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
  (training/module_live_params.mojo): the adapter holds no arrays, and every method that reads or writes the parameters
  reaches the model itself: the steps and the gradients' moves run in the model's own library, on its storage there (lane w605:
  `_live_call`; sequence/model_live_step.mojo), every optimizer and every parameter group (one update range a group;
  lane w703), amsgrad too (lane w703c); step_all_reduce and join run their one body over VIEWS of the
  model's params_ put in front of the call's gradient vectors cut into views (`_live_distributed`), nothing copied. An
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

SECOND BINARY: compiled into the C library only; its store is the process slot `MojolearnNnOptimMemberStoreV11`. The
tables it calls keep their own process slots (the host optimizer pool `HOST_OPT_POOL`, the sequence resident pool) by
the names the Python images use: a C optimizer's handle is opened and closed only through this member, so no binary
frees another's slot.
"""
from std.memory import unsafe_memcpy, unsafe_memset_zero, bitcast
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
    MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE,
)
from core.member_dtypes import MEMBER_F64, MEMBER_I64, MEMBER_F32, MEMBER_I32, MEMBER_U8, MEMBER_DTYPE_MASK
# lane w776: an optimizer handed whole to a save and taken back from it
from std.math import isfinite
from core.member_walk import walk_row_f32, walk_row_f64, walk_take_f32, walk_take_f64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_row_u8, saved_texts, saved_damaged,
    saved_part_refused,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_state_entry import member_state_find
from core.nan_canon import nan_f64 as _nan
# lane w662 (task O): the optimizer-schedule device rule's import (optim_schedule_device_mismatch) and the schedule
# family's word removed with `lr_schedule` (a schedule holds its optimizer now: training/optim_rates.mojo)
from core.member_families import MEMBER_FAMILY_NN_OPTIM
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError, NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call_spans
from core.native_call_output import NativeCallOutput
from core.result_array import ResultArray
from core.result_array import result_shaped  # lane w655 (task O): state_dict's per-parameter buffers
from core.result_array import ResultNesting  # lane core-state (rows 13, 30): the dotted RESULT's nesting, from core
from core.member_store import MemberStore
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
)
from sequence.opt_torch_body import amsgrad_step_scalars
# lane w605a: a bound SGD / Adam / AdamW's bias corrections, the standalone optimizer's own (contract step_scalars)
from checks.numerics import ftz, identical_div, identical_sqrt
from training.checks.optimizer_contract import pow_int_f32
# lane w662 (task O, hunk "rates"): THE CYCLE CUT. This module imported training/schedule_member.mojo (and the
# schedule's evaluation) for its `lr_schedule` option, so the schedule could not import it back; `lr_schedule` is
# removed (a schedule takes its optimizer first, as torch's) and both members import only the leaf below
from training.optim_rates import (
    OPTIM_RATES_QUERY, OPTIM_RATES_WRITE, RATES_W_OP, RATES_W_GROUPS, RATES_W_ADDRESS, RATES_W_CAPACITY,
    RATES_W_MOMENTUM, RATES_W_REFUSED, RATES_PER_GROUP, RATES_MOMENTUM_NONE, RATES_MOMENTUM_SGD, RATES_MOMENTUM_BETA1,
)
from training.host.optimizer_native import optimizer_host_v1
from training.optimizer_native_gpu import optimizer_gpu_v1
from sequence.opt_entry_abi import (
    SO_INIT, SO_STEP, SO_STEP_MAXIMIZE, SO_LAMB_STEP, SO_ADAFACTOR_STEP, SO_STATE, SO_EXPORT, SO_IMPORT, SO_CLOSE,
    SO_STEP2, SO_STEP2_MAXIMIZE, SO_LAMB_CLIP, SO_UNSCALE, SO_DEV_CALLER,
)
from training.param_group_spec import ParamGroupSpec, param_group_read
from autograd.nn_pg import pg_admit_key, pg_check_membership
from sequence.opt_entry_host import seq_opt_host_v1
from sequence.opt_entry_device import seq_opt_device_v1
# lane parity-nn2: param_device answers a tensor id of an ops.Session (the one device-tensor mechanism of the C
# library, autograd/session_tensor_io.mojo)
from max.gpu.host import DeviceBuffer  # lane w701b: a caller's device gradient, filled where it lies
from sequence.exec_device import DeviceExec, sequence_ctx
from sequence.exec import HostExec
from sequence.adafactor import af_col_floats, af_shape_words  # Adafactor's factors of a tensor of any rank (lane w1047)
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
    ModuleLive, module_live_bind, module_live_ready, module_live_view, LIVE_F32_INOUT,
)
# lane w703a: a bound optimizer's state buffers in PyTorch's layout (state_dict, load_state_dict, Adafactor's state)
from training.module_live_params import module_live_relaid, module_live_torch_dims, module_live_relay
# lane w605: the step where the parameters live (in the model's library, on every column)
from training.module_live_params import (
    module_live_open, module_live_open_first, module_live_request, module_live_flag, module_live_grad,
    module_live_add_runs, module_live_add_range, module_live_add_tensors, module_live_add_state, module_live_scalar,
    module_live_send, module_live_settle, module_live_done_others,
)
from sequence.module_params_words import (
    LIVE_PHASE_STEP, LIVE_PHASE_GRADS_UP, LIVE_PHASE_GRADS_DOWN, LIVE_PHASE_STATE_GET,
    LIVE_PHASE_STATE_PUT, LIVE_PHASE_RELEASE, LIVE_FORM_OPT, LIVE_FORM_LAMB, LIVE_FORM_ADAFACTOR, LIVE_FORM_AMSGRAD,
    LIVE_GRAD_HOST, LIVE_GRAD_PACKED_DEVICE,
    LIVE_GRAD_DEVICE, LIVE_GRAD_KEPT, LIVE_GRAD_PACKED, LS_GRAD, LS_CLIP, LS_SCALED, LS_WRITE_BACK, LF_MAX_NORM,
    LF_INV_SCALE, LIVE_A_FOUND, LIVE_A_NORM, LIVE_A_COEF,
)
from sequence.recurrent import OptConfig, OptState, opt_scalars, opt_scalars_reach  # op_opt's host scalars (opt_step's)
from sequence.lamb_core import lamb_bias  # LAMB's bias corrections (lamb_resident_step's)
from training.optimizer_native_api import OptimizerAccumulateCall, OPT_NATIVE_ACCUMULATE
from autograd.amp_scaler import (
    amp_scaler_inv_scale, amp_scaler_device_begin, amp_scaler_unscale_begin, amp_scaler_unscaled,
)
from sequence.opt_torch_scalars64 import torch_radam_scalars  # RAdam's step scalars, the fit's one body
from core.device_array_rule import (
    device_array_check, device_array_layout, device_array_served, device_array_written,
)
from core.device_write import DEVICE_ARRAY_BIT
from training.optimizer_device_mean import (  # lane w703c: microbatch and replica gradients that are device tensors
    DeviceMean, device_mean, MEAN_FOLD, MEAN_SCALE, MEAN_TREE, MEAN_HOST,
)
from core.member_dtypes import member_dtype_bytes, member_dtype_name  # lane w600a: a gradient vector's item size, cut into views
from core.schedule_words import SCHEMA_NONE_NAN_BITS  # audit w1065a: a None inside a pair of numbers
# lane w1065: float16 and bfloat16 parameters
from core.member_dtypes import MEMBER_F16, MEMBER_BF16
from sequence.half_optim import (
    HalfOptim, half_optim_open, half_optim_step, half_optim_down, half_optim_drain, half_words, words_of_half,
)
from sequence.half_adafactor import (
    half_adafactor_open, half_adafactor_step, half_adafactor_down, half_lamb_open, half_lamb_begin, half_lamb_cell,
    half_lamb_norms, half_lamb_clip, half_lamb_step,
)
from sequence.ops import OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_ADAM_AMSGRAD, OPT_ADAMW_AMSGRAD
# lane w600a: the copies a Sequential's parameters() handed out, refused at an array bind (a leaf)
from sequence.param_copy_registry import param_copy_key_start, param_copy_key_add, param_copy_seen
from core.member_route_rule import MEMBER_ROUTE_VENDOR
# lane w661 (task O item 1): training.maximize's import removed with `_seq_negate` (the kernel negates: OP_OPT_NEG)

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
# lane w650 (S6): RAdam and Adadelta, the settings Sequential.configure trains with (their NEW words are read by
# autograd/sequential_compile_admit.mojo `_optimizer_into`); lane w703: stepped over a model's own parameters too
# (module=, Python's model.parameters()), by the fit's own kernels in the model's library; lane w703a: over arrays as
# every sequence optimizer (the table's SO_STEP2: the same two kernels). NEW words, RAdam: [1] lr [2] beta1 [3] beta2
# [4] eps [5] weight_decay [6] decoupled_weight_decay [7] maximize; Adadelta: [1] lr [2] rho [3] eps [4] weight_decay
# [5] maximize; `module` and `groups` as every sequence optimizer's
comptime OPTIM_RADAM = 12
comptime OPTIM_ADADELTA = 13
comptime OPTIM_KIND_COUNT = 14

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
# TOMBSTONE: query 13, Q_SET_SCHEDULE (`opt.lr_schedule = schedule | None`; not an experiment) deleted 2026-12-23 by
# lane w662 (task O) with the `lr_schedule` option; code recoverable at 39dcd3ae75 (docs/TOMBSTONES.md "The optimizers'
# lr_schedule option"). A schedule takes its optimizer: `StepLR(opt, ...)`.
comptime Q_SET_T = 14            # opt.t = value (the sequence optimizers' step word)
comptime Q_SET_STATE = 15         # opt.exp_avg / exp_avg_sq / state = arrays (finals [0] which: 1 / 2; 0 state)
comptime Q_SET_FLAGS = 16         # LAMB opt.flags = value (state word 8; lane parity-nn: the door's seq_word_set 8)
comptime Q_STATE_ITEMS = 17       # Adafactor's `state`: per parameter row_var / col_var (or variance) (lane parity-nn)
comptime Q_PARAM_GROUPS = 18      # the `param_groups` property: each group's options and parameter indices (lane w655)
# lane w667 (task O, hunk "groups"): torch's Optimizer.add_param_group and the write of one group's option
comptime Q_ADD_PARAM_GROUP = 19   # add_param_group(param_group, params): held params then the new group's (INOUT)
comptime Q_SET_GROUP_OPTION = 20  # set_group_option(group, name, value): finals [0] group [1] name [2] value
comptime Q_STEP_FUNCTIONAL = 21   # step_functional(params_and_grads): RESULT `updated` and `state_before` (lane w1250)
# lane w662 (task O, hunk "rates"): a schedule's read / write of its optimizer's groups' lr and momentum words (the
# protocol of training/optim_rates.mojo; no schema method: the schedule member calls this member's entry directly)
comptime Q_RATES = OPTIM_RATES_QUERY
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
# TOMBSTONE: block FAMILY + 12, B_SCHEDULE (the `lr_schedule` attribute; not an experiment) deleted 2026-12-23 by lane
# w662 (task O) with the option; code recoverable at 39dcd3ae75. The block number stays unused (a read of it is
# refused as an unknown block); B_COUNT is unchanged so the other blocks keep their numbers.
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
#: the float32 machine epsilon: what Adafactor's eps[0] None is for a float32 parameter (`_eps_take`)
comptime _F32_EPS = 1.1920928955078125e-7
#: OptimSlot.step_query of an optimizer whose parameters are not known to be all float32 (no call's query)
comptime _STEP_OTHER = -1

# the sequence door's class codes (bindings/sequence_optimizer_native_door.mojo `seq_class`): RMSprop 0, Adagrad 1,
# Lion 2, Adamax 3, NAdam 4, Adafactor 5, LAMB 6
comptime _SEQ_RMSPROP = 0
comptime _SEQ_ADAGRAD = 1
comptime _SEQ_LION = 2
comptime _SEQ_ADAMAX = 3
comptime _SEQ_NADAM = 4
comptime _SEQ_ADAFACTOR = 5
comptime _SEQ_LAMB = 6
comptime _SEQ_RADAM = 7      # lane w703 (no class of the door)
comptime _SEQ_ADADELTA = 8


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
    if kind == OPTIM_RADAM:
        return String("RAdam")
    if kind == OPTIM_ADADELTA:
        return String("Adadelta")
    return String("ParamGroup")


def _seq_class(kind: Int) -> Int:
    """The sequence door's class code of a member kind 3 .. 9, 12, 13."""
    if kind == OPTIM_RADAM:
        return _SEQ_RADAM
    if kind == OPTIM_ADADELTA:
        return _SEQ_ADADELTA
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
    # lane w662 (task O, hunk "rates"): torch's group "initial_lr", set by the first schedule made over the optimizer and
    # read by every later one (NaN: none set); never read by a step
    var initial_lr: Float64

    def __init__(out self):
        self.initial_lr = _nan()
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
    # ---- lane w667 (task O, hunk "groups"): THE GROUP MODEL. An optimizer holds an ordered list of parameter groups,
    # each with its tensors and its own option words; the default (a flat parameter list) is ONE group, laid out and
    # stepped exactly as before. The torch trio's groups are `groups` (TorchGroup, below). A sequence optimizer with ONE
    # group is this slot's own sequence fields (unchanged); with several, `seq_groups` holds one slot per group (minted
    # in this store, same kind, held and freed by this one: the same sequence body steps each, `_seq_step_one`), and
    # this slot's own sequence fields are the construction's options only. `group_specs`: the construction's `groups`
    # (ParamGroup states, held by the construction's "keep"), applied at the bind.
    var group_specs: List[Int]
    var seq_groups: List[Int]      # the groups' slots' handles in this store (empty: one group, this slot's own)
    var seq_groups_at: List[Int]   # their slots' addresses (a store cell never moves while it lives), read per step
    var seq_bounds: List[Int]      # G + 1 boundaries of the groups' tensors in the held order (empty: one group)
    var defaults: OptHyper         # the torch trio's construction options (torch's `defaults`: a new group's options)
    var seq_defaults: List[Float64]  # a sequence optimizer's [lr, flags, step_op, fp..., option_values...] at NEW
    # ---- the torch trio
    var groups: List[TorchGroup]
    var grouped: Bool
    var accumulation: Int
    var resident_wanted: Int
    # TOMBSTONE: has_sched / sched / sched_handle / sched_member / sched_door (the `lr_schedule` option's spec, read at
    # every step) and device_word (old-python-core r2 F13: the construction's device word, kept only to compare with a
    # schedule's) deleted 2026-12-23 by lane w662 (task O); code recoverable at 39dcd3ae75. A schedule holds its
    # optimizer and writes each group's lr through `_group_lr_set` (training/optim_rates.mojo).
    var base: OptHyper        # the constructor's options (a group's keys are applied over them at bind)
    var amsgrad: Bool         # fast-kernels2: Adam / AdamW amsgrad=True (read once at NEW)
    var lr: Float64           # the optimizer-wide lr (an ungrouped optimizer's group 0 reads it)
    var initial_lr: Float64   # lane w662: the one group's "initial_lr" of a sequence / configure-only optimizer (NaN)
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
    # lane w661 (task O item 1, hunk "step_op"): the step's table code, chosen ONCE at NEW (and at a load that replaces
    # maximize): SO_STEP, or SO_STEP_MAXIMIZE for RMSprop / Adagrad / Adamax / NAdam maximize=True, whose op_opt launch
    # negates the gradient in the kernel's register on every column (was lane w655's `negate`: a host pass into a copy
    # of every gradient per step, and one Bool test per gradient tensor per step for every caller)
    var step_op: Int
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
    # lane w703c: the two device buffers that combine microbatch or replica gradients given as device tensors
    # (training/optimizer_device_mean.mojo; two empty lists for every other optimizer), freed with the slot
    var combined: DeviceMean
    var worker: OptimizerWorker
    # lane w600 (S1), w600a: constructed over a Sequential's own parameters (module=; training/module_live_params.mojo):
    # the model's handle, its layout and the views' kept lists; live.handle 0: bound to the caller's arrays
    var live: ModuleLive
    # lane w776 (the saved parts): a part's words while a save reads it; a load's parts until the last has come; that the
    # state was saved while it was a Coordinator's worker, told once at the load (`_export_saved`)
    var saved64: List[List[Float64]]
    var saved32: List[List[Float32]]
    var saved_say: List[UInt8]
    var rejoin: Bool
    # lane w1065: parameters in float16 or bfloat16 (sequence/half_optim.mojo): every tensor's dtype in the held order
    # (empty: float32 all, or not known yet after a load), and each group's arena (a sequence group's in its own slot)
    var codes: List[Int]
    var half: List[HalfOptim]
    # audit w1065a: the query `step` answers with the float32 bodies: Q_STEP once every parameter is known to be float32
    # (`_half_codes`), else _STEP_OTHER, which no call carries (`_step_other` takes the step)
    var step_query: Int
    # audit w1065a: Adafactor's eps[0] is None (each parameter's dtype's machine epsilon); fp[1] then holds float32's
    var eps_none: Bool

    def __init__(out self):
        self.codes = List[Int]()
        self.half = List[HalfOptim]()
        self.step_query = _STEP_OTHER
        self.eps_none = False
        self.live = ModuleLive()
        self.saved64 = List[List[Float64]]()
        self.saved32 = List[List[Float32]]()
        self.saved_say = List[UInt8]()
        self.rejoin = False
        self.kind = 0
        self.bound = False
        self.group_specs = List[Int]()
        self.seq_groups = List[Int]()
        self.seq_groups_at = List[Int]()
        self.seq_bounds = List[Int]()
        self.defaults = OptHyper(0, 0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.seq_defaults = List[Float64]()
        self.groups = List[TorchGroup]()
        self.grouped = False
        self.accumulation = 1
        self.resident_wanted = -1
        self.base = OptHyper(0, 0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.amsgrad = False
        self.lr = 0.0
        self.initial_lr = _nan()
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
        self.step_op = SO_STEP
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
        self.combined = DeviceMean()
        self.worker = OptimizerWorker()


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
# Lane w655 (task O): OptimSlot gained `negate` inside V5, which is still unreleased (0.9.1 shipped V4); lane w661
# replaced it with `step_op` (an Int), still inside the unreleased V5. Lane w662 (task O): the schedule fields, device_word
# and lr_word removed, still inside the unreleased V5. Lane w667 (task O): the group fields (group_specs, seq_groups,
# seq_groups_at, seq_bounds, defaults, seq_defaults) added, still inside the unreleased V5.
# V6 / 6 (audit lane w676, task O): the four lanes' layout (step_op, the schedule fields and lr_word removed, the group
# fields, TorchGroup.initial_lr, OptimSlot.initial_lr) against the V5 layout recorded on lane/w506
# (tools/ops/hand_numbers_slots.tsv, hash ffc9de43528a6dc1): ONE bump for the whole of task O, name and version together
# (core/shared_slot.mojo THE RULE: a recorded layout never changes under its name, released or not).
# V7 / 7 (lane w703c): OptimSlot gained `combined` (the device buffers of combined gradients), ModuleLive `own_device`
# V8 / 8 (lane w776): OptimSlot gained `saved64`, `saved32`, `saved_say` and `rejoin` (the saved parts)
# V9 / 9 (lane w1065): OptimSlot gained `codes`, `half` and `step_query` (float16 and bfloat16 parameters), `eps_none`
comptime _STORE = MemberStore[OptimSlot, "MojolearnNnOptimMemberStoreV11", 11, "NN_OPTIM", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[OptimSlot, MutUntrackedOrigin]


# ---------------------------------------------------------------- the call's words


@fieldwise_init
struct _Words(ImplicitlyCopyable, Movable):
    var address: Int
    var count: Int

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[unsafe_offset=k]

    def int_word(self, k: Int, default: Int) -> Int:
        return Int(self.word(k, Float64(default)))

    # (lane w662: `state_word`, the reader of the removed `lr_schedule`'s five words, deleted with it)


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

    def text(self, k: Int, what: String) raises -> String:
        """Lane w667: a TEXT final (set_group_option's option name)."""
        if self.kind(k) == SCHEMA_VALUE_TEXT:
            return _VP(unsafe_from_address=self.at)[unsafe_offset=k].text.copy()
        raise Error("TypeError: " + what + " must be a str")

    def value(self, k: Int) -> SchemaValue:
        """Lane w667: final k as given (set_group_option's value: a number, a bool or betas' pair), a copy."""
        if self.kind(k) == SCHEMA_VALUE_NONE:
            return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        return _VP(unsafe_from_address=self.at)[unsafe_offset=k].copy()

    def handles(self, k: Int) -> List[Int]:
        """An ESTIMATOR or ESTIMATOR_LIST value's C handles (empty: None)."""
        var out = List[Int]()
        var kind = self.kind(k)
        if kind != SCHEMA_VALUE_ESTIMATOR and kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            return out^
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        for j in range(len(v.handles)):  # driver-loop: over the given states (construction, once)
            out.append(Int(v.handles[j]))
        return out^

    def dict_number(self, k: Int, key: String, mut found: Bool) -> Float64:
        found = False
        if self.kind(k) != SCHEMA_VALUE_DICT:
            return 0.0
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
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
        return _IP(unsafe_from_address=self.arrays)[unsafe_offset=i]

    def rank(self, i: Int) -> Int:
        return Int(_I64P(unsafe_from_address=self.ranks)[unsafe_offset=i])

    def dim(self, i: Int, axis: Int) -> Int:
        var shape = _IP(unsafe_from_address=self.shapes)[unsafe_offset=i]
        return Int(_I64P(unsafe_from_address=shape)[unsafe_offset=axis])

    def dtype(self, i: Int) -> Int:
        return Int(_I64P(unsafe_from_address=self.dtypes)[unsafe_offset=i]) & MEMBER_DTYPE_MASK

    def code(self, i: Int) -> Int:
        """`dtype` with the device bit kept (lane w701b): MEMBER_F32 exactly for a float32 HOST array."""
        return Int(_I64P(unsafe_from_address=self.dtypes)[unsafe_offset=i]) & (MEMBER_DTYPE_MASK | DEVICE_ARRAY_BIT)

    def on_device(self, i: Int) -> Bool:
        """Array i is a caller's CUDA / ROCm tensor: its address is the core's record of it (core/dlpack_in.mojo)."""
        return (Int(_I64P(unsafe_from_address=self.dtypes)[unsafe_offset=i]) & DEVICE_ARRAY_BIT) != 0

    def elements(self, i: Int) -> Int:
        var n = 1
        for axis in range(self.rank(i)):  # small-loop(a tensor's rank: at most 8)
            n *= self.dim(i, axis)
        return n

    def name(self, i: Int) -> String:
        if self.keys == 0:
            return String("")
        var c = _IP(unsafe_from_address=self.keys)[unsafe_offset=i]
        if c == 0:
            return String("")
        var n = 0
        var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=c)
        while p[unsafe_offset=n] != 0:  # small-loop(one array name's bytes)
            n += 1
        # a name is only compared with the member's own keys: bytes that are not UTF-8 match none (refused as missing)
        return String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=p, length=n)))

    def find(self, key: String) -> Int:
        for i in range(self.count):  # small-loop(the named arrays of one load, once per load)
            if self.name(i) == key:
                return i
        return -1


struct _DeviceBlock(Movable):
    """A call's array block whose arrays are the caller's CUDA / ROCm tensors (lane w701b), as the steps read a block:
    each tensor's own device address and its plain float32 word. Alive until the call's step returned."""
    var ptrs: List[Int]
    var words: List[Int64]

    def __init__(out self):
        self.ptrs = List[Int]()
        self.words = List[Int64]()


def _refuse_mixed(arr: _Arrays, i: Int, where: String) raises:
    """Array i refused when it is a device tensor among host arrays: one step reads and writes one memory. Refusal path
    only (its float32 test failed)."""
    if arr.on_device(i):
        raise Error("TypeError: mojolearn." + where + ": array " + String(i) + " is a device tensor and the first "
            + "parameter is a host array: give the parameters and the gradients all on the device or all on the host")


def _device_block(slot: _SlotPtr, arr: _Arrays, written: Int, mut lent: _DeviceBlock, loose: Int = 0,
                  last: Int = -1) raises -> _Arrays:
    """`arr`, whose first array is a caller's device tensor, as the block the registry and the steps read: every array a
    float32 tensor in C order on this library's device 0 (core/device_array_rule.mojo; the first `written` ones, the
    parameters and the gradients a max_norm clips, writable), its device address in `lent`. Nothing is read or copied.
    Once per call given device tensors; a host block pays the caller's one bit test. No text is built per step (lane
    w703b: every tensor's name was, on each): `_device_refuse` makes them on a refusal. Lane w703c: arrays [0, `loose`)
    may be host arrays too (parameters a step reads only the shapes of), and arrays from `last` on stay as given (-1:
    none)."""
    for i in range(arr.count):  # driver-loop: over the call's tensors (their records, never their data)
        if (last >= 0 and i >= last) or (i < loose and not arr.on_device(i)):
            lent.ptrs.append(arr.address(i))
            lent.words.append(_I64P(unsafe_from_address=arr.dtypes)[unsafe_offset=i])
            continue
        if arr.code(i) != (MEMBER_F32 | DEVICE_ARRAY_BIT) or not device_array_served(arr.address(i), 4, i < written):
            _device_refuse(slot, arr, i, i < written)
        lent.ptrs.append(Int(_I64P(unsafe_from_address=arr.address(i))[unsafe_offset=0]))
        lent.words.append(Int64(MEMBER_F32))
    var view = arr
    view.arrays = Int(lent.ptrs.unsafe_ptr())
    view.dtypes = Int(lent.words.unsafe_ptr())
    return view


def _device_refuse(slot: _SlotPtr, arr: _Arrays, i: Int, written: Bool) raises:
    """Array i of a `_device_block` that was not served, refused in words (an empty tensor's NULL address is no refusal:
    the step's own check of an empty tensor follows)."""
    var what = "mojolearn." + optim_kind_name(slot[].kind) + ": array " + String(i)
    if not arr.on_device(i):
        raise Error("TypeError: " + what + " is a host array and the call's other arrays are device tensors: give the "
            + "parameters and the gradients all on the device or all on the host")
    _device_array_refuse(what, arr, i, written)
    if arr.elements(i) > 0:
        raise Error("ValueError: " + what + ": a device array's address is NULL")


# ---- lane w703c: where a step's parameters and gradients are

#: a step's gradients are the call's arrays, or the one gradient a step_all_reduce or a step_accumulated of device
#: tensors made of them (`_step_reduced`): flat, in registry order, in host memory or on the device
comptime _AS_GIVEN = 0
comptime _REDUCED_HOST = 1
comptime _REDUCED_DEVICE = 2


@always_inline
def _params_resident(slot: _SlotPtr) -> Bool:
    """SGD / Adam / AdamW after params_to_device: a step reads and writes the optimizer's own device copies, the call's
    parameter arrays only for their shapes."""
    return len(slot[].groups) > 0 and slot[].groups[0].params_device


struct _StepHomes(ImplicitlyCopyable, Movable):
    """One step's array block with every device tensor as its plain address, and where its two halves are."""
    var arr: _Arrays
    var params_device: Bool  # the parameters are the caller's device tensors
    var grads_device: Bool   # the gradients are in device memory

    def __init__(out self, arr: _Arrays, params_device: Bool, grads_device: Bool):
        self.arr = arr
        self.params_device = params_device
        self.grads_device = grads_device


def _step_homes(slot: _SlotPtr, arr: _Arrays, J: Int, reduced: Int, clips: Bool,
                mut lent: _DeviceBlock) raises -> _StepHomes:
    """The step's block of J parameters and their gradients. The parameters and the gradients are all on the device or all
    on the host, except that a params_to_device optimizer's own copies are stepped whatever the parameter arrays are, and
    a reduced gradient (`reduced`) is the optimizer's own. A mix is refused in words, here or by the float32 test of the
    host form. Per step of host arrays: one or two bit tests, nothing built."""
    var on = arr.count > 0 and arr.on_device(0)
    if reduced != _AS_GIVEN:
        if on:
            return _StepHomes(_device_block(slot, arr, J, lent, 0, J), True, reduced == _REDUCED_DEVICE)
        return _StepHomes(arr, False, reduced == _REDUCED_DEVICE)
    if _params_resident(slot):
        var given = arr.count > J and arr.on_device(J)
        if not on and not given:
            return _StepHomes(arr, False, False)
        return _StepHomes(
            _device_block(slot, arr, arr.count if clips else 0, lent, J, arr.count if given else J), on, given)
    if not on:
        return _StepHomes(arr, False, False)  # (a device gradient among them: `_check_f32`'s words)
    return _StepHomes(_device_block(slot, arr, arr.count if clips else J, lent), True, True)


def _device_array_refuse(what: String, arr: _Arrays, i: Int, written: Bool) raises:
    """Device array i, named `what`, against the one rule in its order (core/device_array_rule.mojo), float32 between the
    device's words and the layout's."""
    var record = arr.address(i)
    var words = _I64P(unsafe_from_address=record)
    device_array_check(what, Int(words[unsafe_offset=3]), Int(words[unsafe_offset=4]))
    if arr.dtype(i) != MEMBER_F32:
        raise Error("TypeError: " + what + " has dtype " + member_dtype_name(arr.dtype(i)) + "; the parameters and "
            + "gradients of a step on the device are float32 tensors")
    if written:
        device_array_written(what, record, 4)
    else:
        device_array_layout(what, record, 4)


# ---- lane w1065: float16 and bfloat16 parameters (sequence/half_optim.mojo)


def _half_codes(slot: _SlotPtr, arr: _Arrays, J: Int):
    """The held parameters' dtypes into the slot when one of them is not float32, and which body `step` runs from here on
    (`step_query`): a bind, an added group, or the first step after a load. Once each."""
    slot[].codes.clear()
    var half = False
    for j in range(J):  # driver-loop: over the parameter tensors (their dtypes)
        half = half or _half_ok(arr, j)
        slot[].codes.append(arr.code(j))
    if not half:
        slot[].codes.clear()
    slot[].step_query = _STEP_OTHER if half else Q_STEP


def _step_other(slot: _SlotPtr, call: _CallPtr) raises:
    """`step` when the parameters are not known to be all float32: float16 or bfloat16 ones, or the first step after a
    load, whose arrays say it. The float32 bodies are reached before this one and test nothing for it."""
    if slot[].bound and len(slot[].codes) == 0:
        var arr = _Arrays(call)
        var J = _param_count(slot)
        if arr.count >= J:
            _half_codes(slot, arr, J)
    if len(slot[].codes) > 0:
        try:
            _half_step(slot, call)
        except error:
            # a copy already queued reads or writes the caller's arrays: done before the raise hands them back
            _half_drain(slot)
            raise error^
    elif _torch(slot[].kind):  # (nothing bound, or too few arrays: refused there)
        _step_torch(slot, call, Q_STEP)
    else:
        _seq_step(slot, call)


def _half_drain(slot: _SlotPtr):
    """Wait for what a step that raised had queued (the raise's path only): every arena launches and copies on the one
    sequence context, so the wait of the first there is enough."""
    for gi in range(len(slot[].half)):  # driver-loop: over parameter groups (up to the first arena)
        if len(slot[].half[gi].run) > 0:
            half_optim_drain(slot[].half[gi])
            return
    for gi in range(len(slot[].seq_groups)):  # driver-loop: over parameter groups (up to the first arena)
        var gs = _seq_group(slot, gi)
        if len(gs[].half) > 0 and len(gs[].half[0].run) > 0:
            half_optim_drain(gs[].half[0])
            return


def _half_state(slot: _SlotPtr, gi: Int, swapped: Bool) -> List[Int]:
    """The host words of group `gi`'s state buffers in the step's order (sequence/seq_wide.mojo `_opt_launch`): SGD's
    momentum; the moments and amsgrad's maximum; a sequence optimizer's three slots, a centered RMSprop's first and
    third the other way round (`_opt2_coded` keeps the gradient's average in the first)."""
    if _torch(slot[].kind):
        ref g = slot[].groups[gi]
        var at: List[Int] = [Int(g.m.unsafe_ptr())]
        if slot[].kind != OPTIM_SGD:
            at.append(Int(g.v.unsafe_ptr()))
        if slot[].amsgrad:
            at.append(Int(g.vmax.unsafe_ptr()))
        return at^
    ref s = slot[].slots
    if slot[].kind == OPTIM_ADAFACTOR:
        # two a tensor: the rows' factor (a vector's variance), the columns' (0: none)
        var factors = List[Int](capacity=len(s))
        for i in range(len(s)):  # driver-loop: over the tensors' factors
            factors.append(Int(s[i].unsafe_ptr()) if len(s[i]) > 0 else 0)
        return factors^
    if slot[].kind == OPTIM_LAMB:
        # its two moments; the third range is the step's update, never the host's (0)
        var moments: List[Int] = [Int(s[0].unsafe_ptr()), Int(s[1].unsafe_ptr()), 0]
        return moments^
    var three: List[Int] = [Int(s[2 if swapped else 0].unsafe_ptr()), Int(s[1].unsafe_ptr()),
                            Int(s[0 if swapped else 2].unsafe_ptr())]
    return three^


def _half_factor_shapes(slot: _SlotPtr, mut rows: List[Int], mut columns: List[Int]):
    """Each of the group's tensors' shape words of Adafactor (sequence/adafactor.mojo af_shape_words)."""
    var at = 0
    for i in range(len(slot[].ranks)):  # driver-loop: over the group's tensors (their shapes)
        var words = af_shape_words(slot[].shapes, at, slot[].ranks[i])
        rows.append(words[0])
        columns.append(words[1])
        at += slot[].ranks[i]


def _half_down(slot: _SlotPtr, gi: Int, settle: Bool) raises:
    """Group `gi`'s state from its arena into the host words, before they are read, or (`settle`) before they are
    replaced: the next step then puts them back. Nothing for float32 parameters: one length test."""
    if gi >= len(slot[].half):
        return
    if slot[].kind == OPTIM_ADAFACTOR:
        var rows = List[Int]()
        var columns = List[Int]()
        _half_factor_shapes(slot, rows, columns)
        half_adafactor_down(slot[].half[gi], _half_state(slot, gi, False), rows, columns)
        if settle:
            slot[].half[gi].resident = False
        return
    half_optim_down(slot[].half[gi], _half_state(slot, gi, slot[].half[gi].swapped))
    if settle:
        slot[].half[gi].resident = False
        slot[].half[gi].mu_t = -1


def _half_where(slot: _SlotPtr) -> String:
    """The opening of a refusal of `_half_arrays` (made for a refusal alone: a step makes no text)."""
    return "mojolearn." + optim_kind_name(slot[].kind) + ".step: "


def _half_arrays(slot: _SlotPtr, arr: _Arrays, gi: Int, first: Int, sizes: List[Int], J: Int, ranges: Int,
                 swapped: Bool) raises:
    """Group `gi`'s arrays of this step into its arena's lists, checked: the registry's sizes, each gradient of its
    parameter's shape and dtype. The arena is made at the first step."""
    while len(slot[].half) <= gi:  # small-loop(the groups' arenas, made once)
        slot[].half.append(HalfOptim())
    ref h = slot[].half[gi]
    h.p_addr.clear()
    h.g_addr.clear()
    h.now.clear()
    for j in range(len(sizes)):  # driver-loop: over the group's tensors (their descriptors, never their data)
        var i = first + j
        if not _half_ok(arr, i):
            _check_f32(arr, i, i, "params", optim_kind_name(slot[].kind))
        if arr.elements(i) != sizes[j]:
            raise Error("ValueError: " + _half_where(slot) + "params[" + String(i) + "] holds " + String(arr.elements(i))
                + " values and held " + String(sizes[j]) + " when this optimizer was built")
        if arr.code(J + i) != arr.code(i):
            _refuse_mixed(arr, J + i, optim_kind_name(slot[].kind) + ".step")
            raise Error("TypeError: " + _half_where(slot) + "grads[" + String(i) + "] is " + member_dtype_name(arr.dtype(J + i))
                + " and params[" + String(i) + "] is " + member_dtype_name(arr.dtype(i))
                + "; a gradient has its parameter's dtype")
        if not _same_shape(arr, J + i, i):
            raise Error("ValueError: " + _half_where(slot) + "grads[" + String(i) + "] has shape " + _shape_text(arr, J + i)
                + ", params[" + String(i) + "] has " + _shape_text(arr, i))
        h.p_addr.append(arr.address(i))
        h.g_addr.append(arr.address(J + i))
        h.now.append(arr.code(i))
    if not h.laid_out() or h.swapped != swapped:
        _half_down(slot, gi, True)
        if slot[].kind == OPTIM_ADAFACTOR:
            var rows = List[Int]()
            var columns = List[Int]()
            _half_factor_shapes(slot, rows, columns)
            half_adafactor_open(slot[].half[gi], sizes, columns)
        elif slot[].kind == OPTIM_LAMB:
            half_lamb_open(slot[].half[gi], sizes)
        else:
            half_optim_open(slot[].half[gi], sizes, ranges)
        slot[].half[gi].swapped = swapped


def _half_step(slot: _SlotPtr, call: _CallPtr) raises:
    """`step(grads)` of an optimizer whose parameters are float16 or bfloat16 (float32 ones among them too): torch's
    step in each parameter's own dtype, its state in that dtype. Every array is a host array and each gradient has its
    parameter's dtype. No max_norm: torch's step has none, and the clip here writes float32 gradients. Every group's
    arrays are checked before any group steps."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var kind = slot[].kind
    if not v.nil(0):
        raise Error("TypeError: mojolearn." + optim_kind_name(kind) + ".step: max_norm clips float32 gradients; with "
            + "float16 or bfloat16 parameters leave it None and clip the gradients first")
    var J = _param_count(slot)
    if arr.count != 2 * J:
        raise Error(optim_grad_count_text(kind, Q_STEP, slot[].grouped or len(slot[].seq_groups) > 0, arr.count - J, J))
    if not _torch(kind):
        var first = 0
        for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (their arrays)
            var gs = _seq_group(slot, gi)
            _half_arrays_seq(gs, arr, first, J)
            first += len(gs[].sizes)
        if kind == OPTIM_LAMB:
            _half_step_lamb(slot)
            return
        for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (one step each)
            _half_step_seq(_seq_group(slot, gi))
        return
    var sgd = kind == OPTIM_SGD
    for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups (their arrays)
        _host_moments(slot[].groups[gi])
        ref g = slot[].groups[gi]
        if slot[].amsgrad and len(g.vmax) != g.n_total:
            g.vmax = List[Float32](length=g.n_total, fill=Float32(0))
        var sizes = List[Int](capacity=g.count)
        for j in range(g.count):  # driver-loop: over the group's tensors
            sizes.append(Int(g.offsets[j + 1]) - Int(g.offsets[j]))
        _half_arrays(slot, arr, gi, g.first, sizes, J, 1 if sgd else (3 if slot[].amsgrad else 2), False)
    for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups (one step each)
        ref g = slot[].groups[gi]
        var hyper = g.hyper
        var state = _half_state(slot, gi, False)
        if sgd:
            half_optim_step(slot[].half[gi], OPT_SGD, hyper.lr, hyper.momentum, 0.0, 0.0, hyper.weight_decay,
                            hyper.dampening, hyper.nesterov, hyper.maximize, g.t + 1, g.init, state)
            if hyper.momentum != 0.0:
                for j in range(g.count):  # driver-loop: over the group's tensors (each has its buffer now)
                    slot[].groups[gi].init[j] = 1
        else:
            var decoupled = hyper.kind == OPTIM_ADAMW
            var opt = OPT_ADAMW if decoupled else OPT_ADAM
            if slot[].amsgrad:
                opt = OPT_ADAMW_AMSGRAD if decoupled else OPT_ADAM_AMSGRAD
            half_optim_step(slot[].half[gi], opt, hyper.lr, hyper.beta1, hyper.beta2, hyper.eps, hyper.weight_decay,
                            0.0, 0, hyper.maximize, g.t + 1, List[Int32](), state)
        slot[].groups[gi].t += 1
        slot[].groups[gi].pristine = False
        slot[].lr_used = hyper.lr
    slot[].total_norm = _nan()
    slot[].clip_coef = _nan()


@always_inline
def _half_swapped(slot: _SlotPtr) -> Bool:
    """A centered RMSprop's order of its buffers (`_half_state`)."""
    return slot[].kind == OPTIM_RMSPROP and (slot[].flags & 1) != 0


def _half_arrays_seq(slot: _SlotPtr, arr: _Arrays, first: Int, J: Int) raises:
    """One sequence group's `_half_arrays`, its tensors from array `first`."""
    if slot[].kind == OPTIM_ADAFACTOR:
        for i in range(len(slot[].ranks)):  # driver-loop: over the group's tensors (the float32 step's rank rule)
            if arr.rank(first + i) != slot[].ranks[i]:
                raise Error("ValueError: Adafactor parameter rank changed")
    _half_arrays(slot, arr, 0, first, slot[].sizes, J, 3, _half_swapped(slot))


def _half_step_lamb(slot: _SlotPtr) raises:
    """LAMB's `_half_step`: every group's arrays up, the clip's one divisor over every group's gradients (timm's
    `_get_clip_grad_norm`: a norm a tensor, then the norm of them stacked, whose dtype is the tensors' common one, float32
    when they differ), then each group's step. Nothing is read back but the parameters."""
    var G = _seq_group_count(slot)
    var g0 = _seq_group(slot, 0)
    for gi in range(G):  # driver-loop: over parameter groups (their copies)
        var gs = _seq_group(slot, gi)
        half_lamb_begin(gs[].half[0], _half_state(gs, 0, False))
    var clip = (Int(g0[].words[8]) & 16) != 0
    var cell = half_lamb_cell(g0[].half[0])
    if clip:
        var code = slot[].codes[0]
        for j in range(1, len(slot[].codes)):  # driver-loop: over the parameter tensors (their dtypes)
            if slot[].codes[j] != code:
                code = MEMBER_F32
        for gi in range(G):  # driver-loop: over parameter groups (their gradients' norms)
            half_lamb_norms(_seq_group(slot, gi)[].half[0], cell, gi == 0)
        half_lamb_clip(g0[].half[0], code, cell, g0[].fp[4])
    for gi in range(G):  # driver-loop: over parameter groups (one step each)
        var gs = _seq_group(slot, gi)
        var t = Int(gs[].words[0]) + 1
        # fp: [beta1, beta2, eps, weight_decay, max_grad_norm]; words[8] the flags
        half_lamb_step(gs[].half[0], cell, clip, gs[].lr, gs[].fp[0], gs[].fp[1], gs[].fp[2], gs[].fp[3],
                       Int(gs[].words[8]), t)
        gs[].words[0] = Int64(t)
        gs[].words[1] = Int64(t)


def _half_step_seq(slot: _SlotPtr) raises:
    """One sequence group's step over the arrays `_half_arrays_seq` took: its step words in `_Run`'s meaning (f1, f2, eps,
    weight_decay, then RMSprop's momentum or NAdam's momentum_decay), the step count and NAdam's product of mu kept where
    the float32 step keeps them."""
    var t = Int(slot[].words[0]) + 1
    if slot[].kind == OPTIM_ADAFACTOR:
        var rows = List[Int]()
        var columns = List[Int]()
        _half_factor_shapes(slot, rows, columns)
        # fp: [beta2_decay, eps[0], eps[1], d, weight_decay]
        half_adafactor_step(slot[].half[0], slot[].lr, slot[].fp[0], slot[].fp[1], slot[].eps_none,
                            slot[].fp[2], slot[].fp[3], slot[].fp[4], slot[].flags != 0, t, rows, columns,
                            _half_state(slot, 0, False))
        slot[].words[0] = Int64(t)
        slot[].words[1] = Int64(t)
        return
    half_optim_step(slot[].half[0], slot[].seq_kind, slot[].lr, slot[].fp[0], slot[].fp[1], slot[].fp[2], slot[].fp[3],
                    slot[].fp[4], slot[].flags, _seq_maximizes(slot), t, List[Int32](),
                    _half_state(slot, 0, _half_swapped(slot)))
    slot[].words[0] = Int64(t)
    slot[].words[1] = Int64(t)
    if slot[].kind == OPTIM_NADAM:
        slot[].sc[2] = Float32(slot[].half[0].mu)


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
def _half_ok(arr: _Arrays, i: Int) -> Bool:
    """Array i is a float16 or bfloat16 host array, not empty (lane w1065)."""
    var code = arr.code(i)
    return (code == MEMBER_F16 or code == MEMBER_BF16) and arr.elements(i) >= 1


@always_inline
def _f32_ok(arr: _Arrays, i: Int) -> Bool:
    """True exactly when `_check_f32` admits array i (float32, not empty). The per-step loops test this first and
    build the refusal's names only on a refusal (audit-nn: the door built no text per tensor; the first C form built
    the optimizer's name, the call's `where` and each microbatch's label on every step)."""
    return arr.code(i) == MEMBER_F32 and arr.elements(i) >= 1


def _step_where(op_device: Bool, a_count: Int) -> String:
    """The step method's name in a refusal (built only when one is raised)."""
    if a_count > 1:
        return String("step_accumulated")
    return String("step_device") if op_device else String("step")


def _query_where(query: Int) -> String:
    if query == Q_STEP:
        return String("step")
    if query == Q_ADD_PARAM_GROUP:
        return String("add_param_group")  # lane w667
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
    _refuse_mixed(arr, i, where)
    var code = arr.dtype(i)
    if code == 6 or code == 7:
        raise Error("NotImplementedError: mojolearn." + where + ": float16 and bfloat16 arrays are not supported here. "
            + "Convert the array to float32.")
    if code != MEMBER_F32:
        raise Error("TypeError: mojolearn." + where + ": " + name + "[" + String(j) + "] has dtype " + member_dtype_name(code)
            + "; pass float32 arrays")
    if arr.elements(i) < 1:
        raise Error("ValueError: mojolearn." + where + ": " + name + "[" + String(j) + "] is empty, shape "
            + _shape_text(arr, i) + "; leave empty tensors out of the list")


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
    _F64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = x
    _put(call, ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^))


def _put_i64(call: _CallPtr, name: String, x: Int):
    var data = List[UInt8](length=8, fill=0)
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = Int64(x)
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


# TOMBSTONE: `_put_i32s` (state_dict's buf_initialized field; not an experiment) deleted 2026-12-23 by lane w655 (task
# O) with the flat layout; code recoverable at 34516ce4c4 (docs/TOMBSTONES.md "The optimizers' flat state_dict
# layouts").


def _put_i64s(call: _CallPtr, name: String, values: List[Int]):
    var data = List[UInt8](length=len(values) * 8, fill=0)
    var dst = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(a group's parameter indices, once per state_dict)
        dst[unsafe_offset=k] = Int64(values[k])
    _put(call, ResultArray(name.copy(), MEMBER_I64, 1, len(values), 0, data^))


def _put_pair(call: _CallPtr, name: String, a: Float64, b: Float64):
    var data = List[UInt8](length=16, fill=0)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    dst[unsafe_offset=0] = a
    dst[unsafe_offset=1] = b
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
    construction. (A list long enough to reach the `groups` word is refused by `_new_groups`, called after this.)"""
    var at = _module_word(slot.kind)
    if at < 0:
        return
    var n = w.int_word(at, 0)
    if n < 1:
        return
    var handles = List[Int](capacity=n)
    for i in range(n):  # small-loop(the models given: one to a few)
        handles.append(w.int_word(at + 1 + 2 * i, 0) + (w.int_word(at + 2 + 2 * i, 0) << 32))
    module_live_bind(slot.live, handles)


comptime _GROUPS_WORD = 256  # lane w667 (as lane w605): the NEW word of `groups` (nn_optim.json, past the module list)


def _new_groups(mut slot: OptimSlot, w: _Words) raises:
    """The construction's `groups` (lane w667, task O, hunk "groups"; lane w605's form for every optimizer): a
    ParamGroup or a list of them, each with its parameters' COUNT ('params') and the options it overrides; the held
    arrays (or the model's tensors, `module`) are taken in group order. The ESTIMATOR_LIST state_words pack (word
    `_GROUPS_WORD` the count n, then each handle's low32 and high32: core/member_schema.mojo); the states are held by
    the construction ("fitted": "keep"), read at the bind (`_bind`). Python's torch form `params=[{'params': [...],
    'lr': ...}, ...]` arrives here: its adapter sends the dicts as `groups` with their arrays' counts (the core lifts
    each dict into a ParamGroup). A module list long enough to reach the word is refused in words. Once per
    construction."""
    var at = _module_word(slot.kind)
    if at < 0:
        return
    var models = w.int_word(at, 0)
    if models > 0 and at + 1 + 2 * models > _GROUPS_WORD:
        raise Error("ValueError: mojolearn." + optim_kind_name(slot.kind) + ": an optimizer takes at most "
            + String((_GROUPS_WORD - at - 1) // 2) + " models, got " + String(models))
    var n = w.int_word(_GROUPS_WORD, 0)
    if n < 1:
        return
    slot.group_specs = List[Int](capacity=n)
    for i in range(n):  # small-loop(the groups given: a few)
        slot.group_specs.append(w.int_word(_GROUPS_WORD + 1 + 2 * i, 0)
                                + (w.int_word(_GROUPS_WORD + 2 + 2 * i, 0) << 32))


@always_inline
def _eps_word(eps_none: Bool, value: Float64) -> Float64:
    """Adafactor's eps[0] as a state dict, a saved part and the kept defaults hold it: NaN for None (no eps is a NaN; a
    result's numbers have no None), else its value."""
    return _nan() if eps_none else value


@always_inline
def _eps_take(mut slot: OptimSlot, word: Float64):
    """`_eps_word` read back (any NaN, a None of a caller's pair included): fp[1] is what a float32 parameter's step
    reads, so the float32 step tests nothing."""
    slot.eps_none = _is_nan(word)
    slot.fp[1] = _F32_EPS if slot.eps_none else word


def _eps_admit(eps0: Float64, given: Bool, eps1: Float64) raises:
    """torch's checks of Adafactor's eps, a NaN refused with a negative one (torch 2.11 _adafactor.py `__init__`)."""
    if given and not (eps0 >= 0.0):
        raise Error("ValueError: epsilon1 should be >= 0 but is: " + String(eps0))
    if not (eps1 >= 0.0):
        raise Error("ValueError: epsilon2 should be >= 0 but is: " + String(eps1))


def _seq_defaults_keep(mut slot: OptimSlot):
    """torch's `defaults` of a sequence optimizer (lane w667): [lr, flags, step_op, the fp words, the stored option
    values] as constructed, never changed after NEW (a load or a schedule changes a group's words, not these): every
    group the construction or add_param_group makes starts from them (`_seq_group_new`). Once per construction."""
    slot.seq_defaults = List[Float64](capacity=3 + len(slot.fp) + len(slot.option_values))
    slot.seq_defaults.append(slot.lr)
    slot.seq_defaults.append(Float64(slot.flags))
    slot.seq_defaults.append(Float64(slot.step_op))
    for k in range(len(slot.fp)):  # small-loop(at most six step words)
        slot.seq_defaults.append(slot.fp[k])
    for k in range(len(slot.option_values)):  # small-loop(at most six stored options)
        slot.seq_defaults.append(slot.option_values[k])
    if slot.kind == OPTIM_ADAFACTOR:
        slot.seq_defaults[4] = _eps_word(slot.eps_none, slot.fp[1])  # (3 + its step word 1)


def _new(call: _CallPtr) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NN_OPTIM member takes its NEW words")
    var w = _Words(call[].params, call[].param_count)
    var kind = w.int_word(0, -1)
    if kind < 0 or kind >= OPTIM_KIND_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown NN_OPTIM member kind " + String(kind))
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
            # lane w655 (task O, hunk "decoupled"): Adam(decoupled_weight_decay=True) (word 20, torch's argument) is
            # AdamW's rule: the group takes AdamW's kind, so the one AdamW body steps it (no second body); read once
            var body = OPTIM_ADAMW if kind == OPTIM_ADAM and w.word(20, 0.0) != 0.0 else kind
            g.hyper = OptHyper(body, 0, maximize, w.word(1, 1e-3), w.word(2, 0.9), w.word(3, 0.999), w.word(4, 1e-8),
                               w.word(5, 0.0), 0.0, 0.0, 0.0)
            # fast-kernels2 (2026-12-07): amsgrad (word 14). Lane w655 (task O, hunk "amsgrad"): torch's sixth
            # positional, default False, packed 0 / 1. Served in every mode on every column (sequence/opt_torch_body.mojo;
            # an identical library and the CPU column refused it before lane w1047a). Read once here, never per step.
            slot.amsgrad = w.word(14, 0.0) != 0.0
        slot.accumulation = accumulation
        slot.resident_wanted = w.int_word(8, -1)
        slot.lr = g.hyper.lr
        # (lane w662: words 9 .. 13, the removed `lr_schedule`, are no longer read)
        slot.base = g.hyper
        slot.defaults = g.hyper  # lane w667: torch's `defaults`, never changed after NEW (add_param_group reads them)
        slot.groups.append(g^)
        _new_module(slot, w)
        _new_groups(slot, w)  # lane w667: the construction's parameter groups (every language's form)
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
        slot.step_op = _seq_step_op(w.word(7, 0.0) != 0.0, kind)  # maximize, word 7 (lane w655; the code: lane w661)
        slot.seq_kind = 3
        slot.options = ["alpha", "eps", "weight_decay", "momentum", "centered"]
        slot.option_values = [slot.fp[1], slot.fp[2], slot.fp[3], slot.fp[4], Float64(slot.flags)]
    elif kind == OPTIM_ADAGRAD:
        slot.fp[0] = w.word(2, 0.0)
        slot.fp[3] = w.word(3, 0.0)
        slot.fp[5] = w.word(4, 0.0)
        slot.fp[2] = w.word(5, 1e-10)
        slot.step_op = _seq_step_op(w.word(6, 0.0) != 0.0, kind)  # maximize, word 6 (lane w655; the code: lane w661)
        slot.seq_kind = 4
        slot.options = ["lr_decay", "weight_decay", "initial_accumulator_value", "eps"]
        slot.option_values = [slot.fp[0], slot.fp[3], slot.fp[5], slot.fp[2]]
    elif kind == OPTIM_LION or kind == OPTIM_ADAMAX or kind == OPTIM_NADAM:
        slot.fp[0] = w.word(2, 0.9)
        slot.fp[1] = w.word(3, 0.99 if kind == OPTIM_LION else 0.999)
        # audit lane w676: NAdam's betas checked as Adamax's (torch 2.11 nadam.py:54-57 refuses a beta outside [0, 1),
        # as adamax.py:49-52 does; NAdam's took any value)
        if (kind == OPTIM_ADAMAX or kind == OPTIM_NADAM) and not (0.0 <= slot.fp[0] < 1.0 and 0.0 <= slot.fp[1] < 1.0):
            raise Error("ValueError: " + optim_kind_name(kind) + " betas must lie in [0, 1)")
        if kind == OPTIM_LION:
            slot.fp[3] = w.word(4, 0.0)
            slot.options = ["betas.0", "betas.1", "weight_decay"]
            slot.option_values = [slot.fp[0], slot.fp[1], slot.fp[3]]
        else:
            slot.fp[2] = w.word(4, 1e-8)
            slot.fp[3] = w.word(5, 0.0)
            # lane w655 (task O): maximize, Adamax's word 6, NAdam's word 8
            slot.step_op = _seq_step_op(w.word(8 if kind == OPTIM_NADAM else 6, 0.0) != 0.0, kind)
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
    elif kind == OPTIM_RADAM:
        # lane w703: the fit's kernel (autograd/nn_optim_ops.mojo op_nno_radam), over a model (`_live_seq_range`) or
        # arrays (SO_STEP2); torch 2.11 radam.py refuses a beta outside [0, 1)
        slot.fp[0] = w.word(2, 0.9)
        slot.fp[1] = w.word(3, 0.999)
        slot.fp[2] = w.word(4, 1e-8)
        slot.fp[3] = w.word(5, 0.0)
        if not (0.0 <= slot.fp[0] < 1.0 and 0.0 <= slot.fp[1] < 1.0):
            raise Error("ValueError: RAdam betas must lie in [0, 1)")
        slot.flags = 1 if w.word(6, 0.0) != 0.0 else 0
        slot.step_op = _seq_step_op(w.word(7, 0.0) != 0.0, kind)
        slot.seq_kind = OPTIM_RADAM  # (autograd/nn_optim.mojo NN_OPT_RADAM, the same code)
        slot.options = ["betas.0", "betas.1", "eps", "weight_decay", "decoupled_weight_decay"]
        slot.option_values = [slot.fp[0], slot.fp[1], slot.fp[2], slot.fp[3], Float64(slot.flags)]
    elif kind == OPTIM_ADADELTA:
        # lane w703, as RAdam (op_nno_adadelta reads rho as f2); torch 2.11 adadelta.py refuses a rho outside [0, 1]
        slot.fp[1] = w.word(2, 0.9)
        slot.fp[2] = w.word(3, 1e-6)
        slot.fp[3] = w.word(4, 0.0)
        if not (0.0 <= slot.fp[1] <= 1.0):
            raise Error("ValueError: Adadelta rho must lie in [0, 1]")
        slot.step_op = _seq_step_op(w.word(5, 0.0) != 0.0, kind)
        slot.seq_kind = OPTIM_ADADELTA  # (autograd/nn_optim.mojo NN_OPT_ADADELTA, the same code)
        slot.options = ["rho", "eps", "weight_decay"]
        slot.option_values = [slot.fp[1], slot.fp[2], slot.fp[3]]
    elif kind == OPTIM_ADAFACTOR:
        var beta2_decay = w.word(2, -0.8)
        var d = w.word(6, 1.0)
        var decay = w.word(7, 0.0)
        if beta2_decay > 0 or d < 1 or slot.lr < 0 or decay < 0:
            raise Error("ValueError: Adafactor requires beta2_decay <= 0, d >= 1 and nonnegative lr/weight_decay")
        # fp: [beta2_decay, eps0, eps1, d, weight_decay] (seq_step's Adafactor floats after lr)
        var given = w.word(4, 0.0) != 0.0
        _eps_admit(w.word(3, 0.0), given, w.word(5, 1e-3))
        slot.fp = [beta2_decay, 0.0, w.word(5, 1e-3), d, decay]
        _eps_take(slot, w.word(3, 0.0) if given else _nan())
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
    _seq_defaults_keep(slot)  # lane w667: torch's `defaults` of a sequence optimizer, once
    _new_module(slot, w)
    _new_groups(slot, w)  # lane w667: the construction's parameter groups (every language's form)
    call[].state = _STORE.mint(slot^)


# ---------------------------------------------------------------- bind_params (the registry, once)


def _bind(slot: _SlotPtr, call: _CallPtr) raises:
    """`bind_params(*params, groups=None)`: the registry of the held parameters, built ONCE (the door's
    `optimizer_prepare_registry` / `pg_training_construct` / `seq_construct`'s size reading). A second bind is
    set_params(params=...) of Python: the state starts over, as the door's rebuild."""
    var arr = _Arrays(call)
    var lent = _DeviceBlock()
    if arr.count > 0 and arr.on_device(0):
        arr = _device_block(slot, arr, arr.count, lent)  # lane w701b: the caller's CUDA / ROCm parameters
    _bind_arrays(slot, call, arr)
    _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
    _ = len(lent.words)


def _bind_arrays(slot: _SlotPtr, call: _CallPtr, arr: _Arrays) raises:
    """`_bind` over the admitted arrays (host arrays, or device tensors by their device addresses: a registry reads
    shapes and tells arrays apart by address, never a value)."""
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
        if len(group_handles) == 0:
            # lane w667 (task O, hunk "groups"): the construction's `groups` (every language's form; Python's list of
            # dicts arrives as them). bind_params' own `groups` keyword (the C form the verify lanes call) wins
            group_handles = slot[].group_specs.copy()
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
            # torch's words first (lane w667: Optimizer.add_param_group, which torch's __init__ runs per group), then
            # autograd/nn_pg.mojo pg_check_membership (the door's call), over the arrays' addresses: a parameter in one
            # group, no group empty
            _groups_disjoint(members, 0)
            _ = pg_check_membership(members)
        for gi in range(len(groups)):  # driver-loop: over parameter groups (construction, once)
            _registry(groups[gi], arr, name)
        slot[].groups = groups^
        slot[].grouped = len(group_handles) > 0
        slot[].bound = True
        _half_codes(slot, arr, J)  # lane w1065
        return
    # the sequence optimizers: one group is this slot's own registry (as before); several (lane w667, task O, hunk
    # "groups"; was refused "parameter groups are not supported by this optimizer") one slot per group
    var specs = v.handles(0)
    if len(specs) == 0:
        specs = slot[].group_specs.copy()
    if len(specs) == 0:
        _seq_bind_one(slot, arr, 0, J)
    else:
        _seq_bind_groups(slot, arr, specs, J)
    slot[].bound = True
    _half_codes(slot, arr, J)  # lane w1065


def _seq_bind_one(slot: _SlotPtr, arr: _Arrays, first: Int, J: Int) raises:
    """One sequence group's registry over arrays [first, first + J) of the block: sizes, the shape rules, SO_INIT, the
    state buffers (the door's `seq_construct` reading; lane w667: the body of the one-group bind, `first` 0 there).
    Once per group per bind."""
    slot[].sizes = List[Int](capacity=J)
    slot[].ranks = List[Int](capacity=J)
    slot[].shapes = List[Int]()
    for i in range(J):  # driver-loop: over the parameter tensors (construction, once)
        if arr.code(first + i) != MEMBER_F32 and not _half_ok(arr, first + i):
            _refuse_mixed(arr, first + i, optim_kind_name(slot[].kind))
            raise Error("TypeError: sequence params must be C-contiguous float32 buffers")
        var n = arr.elements(first + i)
        var rank = arr.rank(first + i)
        if slot[].kind == OPTIM_LAMB and n < 1:
            raise Error("TypeError: LAMB params must be nonempty")
        slot[].sizes.append(n)
        slot[].ranks.append(rank)
        for axis in range(rank):  # small-loop(a tensor's rank)
            slot[].shapes.append(arr.dim(first + i, axis))
    _seq_bind_made(slot, J)


def _seq_bind_made(slot: _SlotPtr, J: Int) raises:
    """`_seq_bind_one` once the slot's own sizes, ranks and shapes name its J tensors (lane w776: a load has them from the
    file and no array): SO_INIT and the state buffers. Once per group per bind."""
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
            var factors = af_shape_words(slot[].shapes, at, rank)  # (lane w1047: any rank, torch's last two dimensions)
            slot[].slots.append(List[Float32](length=max(factors[0], 1), fill=Float32(0)))
            if rank >= 2:
                slot[].slots.append(List[Float32](length=max(af_col_floats(factors[1]), 1), fill=Float32(0)))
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


# ---------------------------------------------------------------- lane w667 (task O, hunk "groups"): the groups


def _groups_disjoint(members: List[List[Int]], first_new: Int) raises:
    """torch's refusal of a parameter in two groups (torch 2.11 torch/optim/optimizer.py `add_param_group`: "some
    parameters appear in more than one parameter group"), over the groups' array addresses: groups [first_new, ...)
    against every group before them and each other (0: every pair, a construction). Admission only (a few groups of a
    few tensors, once per construction or add_param_group); a repeat inside one group is pg_check_membership's."""
    for g in range(max(first_new, 1), len(members)):  # driver-loop: over parameter groups (admission, once)
        for h in range(g):  # driver-loop: over the groups before it
            for i in range(len(members[g])):  # driver-loop: over its tensors
                for k in range(len(members[h])):  # driver-loop: over the other group's tensors
                    if members[g][i] == members[h][k]:
                        raise Error("ValueError: some parameters appear in more than one parameter group")


@always_inline
def _seq_group(slot: _SlotPtr, gi: Int) -> _SlotPtr:
    """Sequence group gi's slot: this slot itself with one group, else its group slot (an address kept at the bind:
    no lookup, no lock)."""
    if len(slot[].seq_groups_at) == 0:
        return slot
    return _SlotPtr(unsafe_from_address=slot[].seq_groups_at[gi])


@always_inline
def _seq_group_count(slot: _SlotPtr) -> Int:
    return max(len(slot[].seq_groups), 1)


def _seq_groups_release(slot: _SlotPtr):
    """The group slots of a sequence optimizer closed and released (at its FREE and before a rebind). Never raises."""
    for gi in range(len(slot[].seq_groups)):  # driver-loop: over parameter groups
        var gs = _SlotPtr(unsafe_from_address=slot[].seq_groups_at[gi])
        _seq_close_one(gs)  # (not `_close`, which calls this: no mutual recursion, AGENTS.md part 6)
        try:
            _ = _STORE.release(slot[].seq_groups[gi])
        except:
            pass
    slot[].seq_groups = List[Int]()
    slot[].seq_groups_at = List[Int]()
    slot[].seq_bounds = List[Int]()


def _seq_group_new(slot: _SlotPtr) -> OptimSlot:
    """A new sequence group's slot over this optimizer's `defaults` (`_seq_defaults_keep`; torch's add_param_group:
    `param_group.setdefault(name, default)` for every default): its kind, door class and kernel kind, lr, flags,
    step code, step words and stored options. Unbound. Once per group made."""
    var g = OptimSlot()
    g.kind = slot[].kind
    g.seq = slot[].seq
    g.seq_kind = slot[].seq_kind
    g.options = slot[].options.copy()
    ref d = slot[].seq_defaults
    g.lr = d[0]
    g.flags = Int(d[1])
    g.step_op = Int(d[2])
    var nf = len(slot[].fp)
    g.fp = List[Float64](capacity=nf)
    for k in range(nf):  # small-loop(at most six step words)
        g.fp.append(d[3 + k])
    if g.kind == OPTIM_ADAFACTOR:
        _eps_take(g, d[4])
    g.option_values = List[Float64](capacity=len(slot[].options))
    for k in range(len(slot[].options)):  # small-loop(at most six stored options)
        g.option_values.append(d[3 + nf + k])
    g.seq_defaults = slot[].seq_defaults.copy()
    return g^


def _seq_option_at(slot: _SlotPtr, key: String) -> Int:
    """The stored option index of `key` (-1: none)."""
    for i in range(len(slot[].options)):  # small-loop(the stored options: at most six)
        if slot[].options[i] == key:
            return i
    return -1


def _seq_key(slot: _SlotPtr, key: String, v: SchemaValue, where: String) raises:
    """ONE KEY of a sequence group's options written into its slot (lane w667): a construction group's or an
    add_param_group group's keys over the defaults, and `set_group_option`. torch's per-group options of each class
    (torch 2.11 rmsprop.py, adagrad.py, adamax.py, nadam.py `defaults`; timm's Lamb; torch's Adafactor; Lion's): lr,
    maximize (not Lion's or LAMB's), betas (the Adam family, Lion, LAMB), and each class's own options by their names
    (`options`: RMSprop alpha eps weight_decay momentum centered, Adagrad lr_decay weight_decay
    initial_accumulator_value eps, Adamax / NAdam eps weight_decay (NAdam momentum_decay decoupled_weight_decay), Lion
    weight_decay; LAMB eps weight_decay; Adafactor beta2_decay eps d weight_decay); the construction's checks on the
    new value. Another key refused in words, naming the group. Admission only."""
    var kind = slot[].kind
    if key == "params":
        return
    if key == "lr":
        slot[].lr = v.number
        return
    if key == "maximize" and kind != OPTIM_LION and kind != OPTIM_LAMB:
        var on = v.number != 0.0
        if kind == OPTIM_ADAFACTOR:
            slot[].flags = 1 if on else 0
            slot[].words[8] = Int64(slot[].flags)
        else:
            slot[].step_op = _seq_step_op(on, kind)
        return
    if key == "betas" and (_seq_option_at(slot, "betas.0") >= 0 or kind == OPTIM_LAMB):
        if len(v.numbers) != 2:
            raise Error("ValueError: " + where + ": betas must be a pair (beta1, beta2)")
        if not (0.0 <= v.numbers[0] < 1.0 and 0.0 <= v.numbers[1] < 1.0) and (kind == OPTIM_ADAMAX
                                                                                 or kind == OPTIM_NADAM
                                                                                 or kind == OPTIM_RADAM
                                                                                 or kind == OPTIM_LAMB):
            raise Error("ValueError: " + optim_kind_name(kind) + " betas must lie in [0, 1)")
        if kind == OPTIM_LAMB:
            slot[].fp[0] = v.numbers[0]
            slot[].fp[1] = v.numbers[1]
            return
        for b in range(2):  # small-loop(betas' two values)
            var i = _seq_option_at(slot, "betas." + String(b))
            slot[].option_values[i] = v.numbers[b]
            slot[].fp[_seq_option_word(kind, i)] = v.numbers[b]
        return
    if kind == OPTIM_LAMB and (key == "eps" or key == "weight_decay"):
        slot[].fp[2 if key == "eps" else 3] = v.number
        return
    if kind == OPTIM_ADAFACTOR:
        # fp: [beta2_decay, eps0, eps1, d, weight_decay] (`_new`); eps torch's pair (eps1, eps2), None the machine eps
        if key == "eps":
            if len(v.numbers) != 2:
                raise Error("ValueError: " + where + ": Adafactor's eps is a pair (eps1, eps2)")
            _eps_admit(v.numbers[0], bitcast[DType.uint64](v.numbers[0]) != SCHEMA_NONE_NAN_BITS, v.numbers[1])
            _eps_take(slot[], v.numbers[0])
            slot[].fp[2] = v.numbers[1]
            return
        var w = 0 if key == "beta2_decay" else (3 if key == "d" else (4 if key == "weight_decay" else -1))
        if w >= 0:
            slot[].fp[w] = v.number
            if slot[].fp[0] > 0 or slot[].fp[3] < 1 or slot[].fp[4] < 0:
                raise Error("ValueError: Adafactor requires beta2_decay <= 0, d >= 1 and nonnegative lr/weight_decay")
            return
    var i = _seq_option_at(slot, key)
    if i >= 0:
        var buffers_change = False
        if key == "centered":
            buffers_change = (v.number != 0.0) != (slot[].option_values[i] != 0.0)
        elif key == "momentum":
            buffers_change = (v.number > 0.0) != (slot[].option_values[i] > 0.0)
        if kind == OPTIM_RMSPROP and slot[].bound and buffers_change:
            # as a load's (`_seq_options_saved`): which buffers the state holds was decided at the bind
            raise Error("ValueError: " + where + ": RMSprop's momentum on / off and centered decide which buffers "
                + "the group's state holds; they are set when the group is made")
        if kind == OPTIM_NADAM and key == "momentum_decay" and v.number < 0:
            raise Error("ValueError: NAdam momentum_decay must be >= 0")
        if kind == OPTIM_ADADELTA and key == "rho" and not (0.0 <= v.number <= 1.0):
            raise Error("ValueError: Adadelta rho must lie in [0, 1]")
        slot[].option_values[i] = v.number
        var word = _seq_option_word(kind, i)
        if word >= 0:
            slot[].fp[word] = v.number
        else:
            slot[].flags = 1 if v.number != 0.0 else 0
        return
    raise Error("ValueError: " + where + ": " + optim_kind_name(kind) + " takes no parameter group option '" + key
        + "'")


def _seq_bind_groups(slot: _SlotPtr, arr: _Arrays, specs: List[Int], J: Int) raises:
    """A sequence optimizer's construction groups (lane w667): each ParamGroup's count of the held arrays in group
    order, torch's refusals (a parameter in two groups; a group without 'params'), then one group slot per group made
    over the defaults with the group's keys (`_seq_group_new`, `_seq_key`), minted in this store and bound over its
    arrays (`_seq_bind_one`). A refusal releases every group slot made. Once per bind."""
    var name = "mojolearn." + optim_kind_name(slot[].kind)
    var bounds = List[Int](capacity=len(specs) + 1)
    bounds.append(0)
    var members = List[List[Int]]()
    for gi in range(len(specs)):  # driver-loop: over parameter groups (construction, once)
        var spec = param_group_read(specs[gi])
        if spec.count < 0:
            raise Error("ValueError: " + name + ": param_groups[" + String(gi) + "] has no 'params'")
        var at = bounds[gi]
        var ids = List[Int]()
        for k in range(spec.count):  # driver-loop: over one group's arrays (construction, once)
            if at + k < J:
                ids.append(arr.address(at + k))
        members.append(ids^)
        bounds.append(at + spec.count)
    if bounds[len(specs)] != J:
        raise Error("ValueError: " + name + ": the groups name " + String(bounds[len(specs)]) + " parameters and "
            + String(J) + " arrays were given")
    _groups_disjoint(members, 0)
    _ = pg_check_membership(members)
    _seq_groups_release(slot)
    try:
        for gi in range(len(specs)):  # driver-loop: over parameter groups (construction, once)
            var spec = param_group_read(specs[gi])  # (read again: a spec is Movable only, not kept in a list)
            _seq_group_add(slot, arr, spec, bounds[gi], gi)
    except error:
        _seq_groups_release(slot)
        raise error^
    slot[].seq_bounds = bounds^


def _seq_group_add(slot: _SlotPtr, arr: _Arrays, spec: ParamGroupSpec, first: Int, gi: Int) raises:
    """One sequence group made over the defaults with `spec`'s keys, minted, bound over arrays [first, first +
    spec.count) and appended (its state fresh: zero buffers, Adagrad's sum at its initial_accumulator_value, step 0).
    Once per group made (a construction group, add_param_group)."""
    var made = _seq_group_new(slot)
    var h = _STORE.mint(made^)
    slot[].seq_groups.append(h)
    var addr = _STORE.lookup(h)
    slot[].seq_groups_at.append(addr)
    var gs = _SlotPtr(unsafe_from_address=addr)
    var where = "mojolearn." + optim_kind_name(slot[].kind) + ": param_groups[" + String(gi) + "]"
    for k in range(len(spec.keys)):  # driver-loop: over one group's keys (admission, once)
        if spec.keys[k] != "params":
            _seq_key(gs, spec.keys[k], spec.values[k], where)
    _seq_bind_one(gs, arr, first, spec.count)


def _registry(mut g: TorchGroup, arr: _Arrays, name: String) raises:
    """One group's registry over arrays [first, first + count) (optimizer_prepare_registry: check_views, the offsets,
    the init words; the moments lazy)."""
    g.nbytes = List[Int](capacity=g.count)
    g.ranks = List[Int](capacity=g.count)
    g.shapes = List[Int]()
    for j in range(g.count):  # driver-loop: over the group's parameter tensors (construction, once)
        var i = g.first + j
        if not _half_ok(arr, i):  # (lane w1065: float16 and bfloat16 parameters are stepped by `_half_step`)
            _check_f32(arr, i, j, "params", name)
        g.nbytes.append(arr.elements(i) * 4)
        g.ranks.append(arr.rank(i))
        for axis in range(arr.rank(i)):  # small-loop(a tensor's rank)
            g.shapes.append(arr.dim(i, axis))
    _registry_made(g)


def _registry_made(mut g: TorchGroup) raises:
    """`_registry` once the group's own nbytes, ranks and shapes name its tensors (lane w776: a load has no array): the
    offsets, the init words; the moments lazy."""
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
    slot[].codes.clear()  # lane w1065: its float16 / bfloat16 arenas
    slot[].half.clear()
    slot[].step_query = _STEP_OTHER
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
    if len(slot[].seq_groups) > 0:
        # lane w667: several groups: each group slot's tables closed and the slots released; this slot opened none
        _seq_groups_release(slot)
        return
    _seq_close_one(slot)


def _seq_close_one(slot: _SlotPtr):
    """One sequence group's table slots closed (SO_CLOSE; `_close`'s body for this group, lane w667). Never raises."""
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
        # lane w650 (S6): an optimizer made without parameters (Sequential.configure's form) reaches here at its first
        # step; the words of the empty registry's refusal, which moved here from bind (`_bind_entry`)
        raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ": params is empty; there is nothing to "
            + "do: this optimizer was made without parameters, which is the form Sequential.configure takes; give it "
            + "params or model.parameters() to step it")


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
            + "shape " + _shape_text(arr, i) + "; leave empty tensors out of the list")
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
    # (lane w662: req.has_sched / req.sched, the removed `lr_schedule`'s spec, no longer written: the request keeps
    # has_sched False, so `step_lr` returns the group's lr, which a schedule object writes through `_group_lr_set`)
    req.n_total = g.n_total
    req.offsets = Int(g.offsets.unsafe_ptr())
    req.init = Int(g.init.unsafe_ptr())
    req.caller_device = False  # (`_step_torch` sets the two for the caller's device tensors)
    req.caller_grads = False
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


def _grad_lists(slot: _SlotPtr, arr: _Arrays, J: Int, rows: Int, label: String, method: String) raises:
    """`rows` gradient lists of the block's J parameters (replicas, or microbatches of device tensors): their addresses
    into the kept `ar_parts` (row-major) and the registry's flat offsets into `ar_offsets`, refilled in place; every one
    float32, not empty, of its parameter's shape. No text is built but for a refusal."""
    slot[].ar_offsets.clear()
    slot[].ar_offsets.append(0)
    for j in range(J):  # driver-loop: over the parameter tensors (the registry's flat offsets)
        slot[].ar_offsets.append(slot[].ar_offsets[j] + arr.elements(j))
    slot[].ar_parts.clear()
    for r in range(rows):  # driver-loop: over the microbatches or replicas in ascending order
        for j in range(J):  # driver-loop: over the parameter tensors (one view check each, as step's)
            var i = J + r * J + j
            if not _f32_ok(arr, i):
                _check_f32(arr, i, j, label + "[" + String(r) + "]", optim_kind_name(slot[].kind) + "." + method)
            if not _same_shape(arr, i, j):
                raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + method + ": " + label + "["
                    + String(r) + "][" + String(j) + "] has shape " + _shape_text(arr, i) + ", params[" + String(j)
                    + "] has " + _shape_text(arr, j))
            slot[].ar_parts.append(arr.address(i))


@always_inline
def _same_shape(arr: _Arrays, i: Int, j: Int) -> Bool:
    """Arrays i and j of the block have one shape."""
    if arr.rank(i) != arr.rank(j):
        return False
    for axis in range(arr.rank(j)):  # small-loop(a tensor's rank)
        if arr.dim(i, axis) != arr.dim(j, axis):
            return False
    return True


def _step_torch(slot: _SlotPtr, call: _CallPtr, query: Int, reduced: Int = _AS_GIVEN) raises:
    """step / step_accumulated / step_device (door_step's arguments and assignments; grouped: one clip over every
    group's gradients, then each group's step with no clip, as pg_training_operation). `reduced`: whose the gradients
    are (`_step_reduced`)."""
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
    var lent = _DeviceBlock()
    # lane w701b: the caller's CUDA / ROCm tensors (core/member_array_block.mojo `member_array_device_method`), stepped
    # where they lie; a max_norm writes the gradients too. Lane w703c: every step method takes them, and a
    # params_to_device optimizer (its own copies stepped, `p_dev`) takes device gradients whatever its parameters are
    var homes = _step_homes(slot, arr, J, reduced, max_norm > 0.0 and a_count == 1, lent)
    arr = homes.arr
    if homes.grads_device and a_count > 1:
        # step_accumulated's microbatches combined on the device; the step then reads one gradient, as `step` does
        # (training/optimizer_device_mean.mojo)
        _grad_lists(slot, arr, J, a_count, "microbatch_grads", "step_accumulated")
        var base = device_mean(slot[].combined, MEAN_TREE, slot[].ar_parts, slot[].ar_offsets, a_count, tokens)
        for j in range(J):  # driver-loop: over the parameter tensors (their slices of the combined gradient)
            lent.ptrs[J + j] = base + 4 * slot[].ar_offsets[j]
        arr.count = 2 * J
        a_count = 1
    var caller_params = homes.params_device and not p_dev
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
            clip.append(OptimizerClipCall(addresses^, nbytes^, Float32(max_norm), True, homes.grads_device))
            slot[].a.clear()
            slot[].p.clear()
            slot[].f.clear()
            slot[].a.append(Int(clip.unsafe_ptr()))
            _ = _table(_opt_table(), slot, OPT_NATIVE_CLIP)
            total = Float64(clip[0].norm)
            _ = clip^
        for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups (each its own step)
            _fill_step(slot, slot[].groups[gi], arr, J, J, 1, 0.0, -1, False, GRADS_HOST)
            slot[].step_call[0].request.caller_device = caller_params
            slot[].step_call[0].request.caller_grads = homes.grads_device
            var out = _step_group(slot, gi)
            slot[].lr_used = Float64(out.lr)
        _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
        _ = len(lent.words)
        slot[].total_norm = total
        if not _is_nan(total):
            _put_f64(call, "total_norm", total)
        return
    _fill_step(slot, slot[].groups[0], arr, J, J, a_count, max_norm, tokens, op_device, g_mode)
    slot[].step_call[0].request.caller_device = caller_params
    slot[].step_call[0].request.caller_grads = homes.grads_device
    var out = _step_group(slot, 0)
    _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
    _ = len(lent.words)
    if out.clip_ran:
        slot[].total_norm = Float64(out.total_norm)
        slot[].clip_coef = Float64(out.coef)
        _put_f64(call, "total_norm", slot[].total_norm)
    else:
        slot[].total_norm = _nan()
        slot[].clip_coef = _nan()
    slot[].lr_used = Float64(out.lr)
    # (lane w662: the removed `lr_schedule`'s write-back of the step's scheduled rate deleted; one Bool test per step)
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
    # lane w703c: the caller's CUDA / ROCm tensors, moved device to device (`params_to_host` and `grads_to_host` write them)
    var lent = _DeviceBlock()
    var on_device = op != 0 and arr.count > 0 and arr.on_device(0)
    if on_device:
        arr = _device_block(slot, arr, arr.count if op == 2 or op == 4 else 0, lent)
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
        req.caller_device = on_device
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
    _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
    _ = len(lent.words)


def _download_moments(slot: _SlotPtr, gi: Int) raises:
    """`_sync_host`: the slot's state into the host mirrors when they are stale (one download)."""
    _live_state_down(slot)  # lane w605: a bound optimizer's state from its block in the model's library (one read)
    _half_down(slot, gi, False)  # lane w1065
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
    _half_down(slot, gi, True)  # lane w1065: the host words are the newest from here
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


def _put_half(call: _CallPtr, name: String, code: Int, src: Int, shape: List[Int]):
    """Lane w1065: a state buffer's float32 words as a field of the dtype `code` (float16 or bfloat16) and this shape."""
    var n = 1
    for k in range(len(shape)):  # small-loop(the buffer's axes: at most 8)
        n *= shape[k]
    var data = List[UInt8](length=2 * n, fill=0)
    half_words(code, src, Int(data.unsafe_ptr()), n)
    _put(call, result_shaped(name.copy(), code, shape, data^))


def _put_f32_shaped(call: _CallPtr, name: String, src: Int, shape: List[Int]):
    """Lane w655 (task O): one parameter's state buffer as a float32 field of the parameter's own shape (torch's
    state tensors have their parameter's shape), one copy of its floats. Once per buffer per state_dict."""
    var n = 1
    for k in range(len(shape)):  # small-loop(the parameter's axes: at most 8)
        n *= shape[k]
    var data = List[UInt8](length=max(n, 0) * 4, fill=0)
    if n > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src),
                      count=n * 4)
    _put(call, result_shaped(name.copy(), MEMBER_F32, shape, data^))


def _put_state_buffer(model: _SlotPtr, call: _CallPtr, name: String, src: Int, tensor: Int, shape: List[Int]):
    """One parameter's state buffer as a state_dict answers it: in PyTorch's shape and layout. An optimizer over a model
    keeps the buffer as the model stores the tensor (a linear layer's weight (in, out)); PyTorch's (out, in) is told by
    the layer's kind (lane w703a: `module_live_relaid`; the stored layout was answered, so a square weight's buffer
    read transposed in PyTorch). `model` the optimizer's own slot, `tensor` the parameter's index. One compare for an
    optimizer over arrays; once per buffer per state_dict."""
    ref live = model[].live
    if tensor < len(model[].codes) and model[].codes[tensor] != MEMBER_F32:
        # lane w1065: torch's buffer is `zeros_like(param)`, in the parameter's dtype
        _put_half(call, name, model[].codes[tensor], src, shape)
        return
    if live.handle == 0 or not module_live_relaid(live, tensor):
        _put_f32_shaped(call, name, src, shape)
        return
    var words = List[Float32](length=max(live.sizes[tensor], 1), fill=Float32(0))
    module_live_relay(live, tensor, src, Int(words.unsafe_ptr()), True)
    _put_f32_shaped(call, name, Int(words.unsafe_ptr()), module_live_torch_dims(live, tensor))
    _ = len(words)


def _take_state_buffer(model: _SlotPtr, tensor: Int, given: List[Float32], dst: Int, n: Int):
    """The inverse of `_put_state_buffer`: a loaded buffer of n words in PyTorch's layout (`_live_shape_agrees` checked
    its shape) into the optimizer's words at `dst`, laid out as the model stores the tensor. Once per buffer per load."""
    ref live = model[].live
    if live.handle != 0 and module_live_relaid(live, tensor):
        module_live_relay(live, tensor, dst, Int(given.unsafe_ptr()), False)
    else:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst),
                      src=_F32P(unsafe_from_address=Int(given.unsafe_ptr())), count=n)
    _ = len(given)


def _group_shape(g: TorchGroup, j: Int, at: Int) -> List[Int]:
    """Tensor j's extents in the group's registry (`at`: the sum of the ranks of tensors 0 .. j-1)."""
    var shape = List[Int](capacity=g.ranks[j])
    for axis in range(g.ranks[j]):  # small-loop(a tensor's rank)
        shape.append(g.shapes[at + axis])
    return shape^


def _torch_group_options(slot: _SlotPtr, call: _CallPtr, gi: Int, gp: String, indices: List[Int],
                         mut nesting: ResultNesting):
    """Group gi's options under `gp`, torch's keys (torch 2.11 sgd.py:52-62 and adam.py:89-101 `defaults`, the
    execution knobs left out: they change nothing here), and its parameters' indices: the one writer of
    `state_dict()["param_groups"]` and of the `param_groups` property (lane w655, task O). Once per group per call."""
    ref g = slot[].groups[gi]
    _put_f64(call, gp + "lr", g.hyper.lr)
    if slot[].kind == OPTIM_SGD:
        _put_f64(call, gp + "momentum", g.hyper.momentum)
        _put_f64(call, gp + "dampening", g.hyper.dampening)
        _put_f64(call, gp + "weight_decay", g.hyper.weight_decay)
        _put_u8(call, gp + "nesterov", g.hyper.nesterov != 0)
        _put_u8(call, gp + "maximize", g.hyper.maximize)
    else:
        nesting.as_tuple(gp + "betas", 2)
        _put_pair(call, gp + "betas", g.hyper.beta1, g.hyper.beta2)
        _put_f64(call, gp + "eps", g.hyper.eps)
        _put_f64(call, gp + "weight_decay", g.hyper.weight_decay)
        _put_u8(call, gp + "amsgrad", slot[].amsgrad)
        _put_u8(call, gp + "maximize", g.hyper.maximize)
        # torch's Adam and AdamW keep decoupled_weight_decay in every group (AdamW's True: adamw.py:48)
        _put_u8(call, gp + "decoupled_weight_decay", g.hyper.kind == OPTIM_ADAMW)
    nesting.as_list(gp + "params", len(indices))
    _put_i64s(call, gp + "params", indices)


def _param_groups(slot: _SlotPtr, call: _CallPtr) raises:
    """The `param_groups` property (lane w655, task O; torch's `Optimizer.param_groups`): a list of each group's
    options and its parameters' indices (torch lists the parameter tensors; an optimizer here holds no tensor of its
    own, so a group names its parameters by their index in `state_dict()`, as torch's state_dict does). A method, not
    torch's attribute (an attribute here is an export block of fixed shape; the groups are a list of dicts of any
    length: docs/MIGRATION_0.9.2.md). An option is changed through `set_group_option` (torch's
    `param_groups[g][name] = value`), the optimizer's `lr`, a schedule or `load_state_dict`. Once per read, nothing
    downloaded. Lane w667: every group of every optimizer kind."""
    _need_bound(slot)
    var nesting = ResultNesting()
    if _torch(slot[].kind):
        nesting.as_list(String(""), len(slot[].groups))
        var index = 0
        for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups (once per read)
            var indices = List[Int](capacity=slot[].groups[gi].count)
            for j in range(slot[].groups[gi].count):  # driver-loop: over one group's parameters (their indices)
                indices.append(index + j)
            index += slot[].groups[gi].count
            _torch_group_options(slot, call, gi, String(gi) + ".", indices, nesting)
    else:
        var G = _seq_group_count(slot)
        nesting.as_list(String(""), G)
        var base = 0
        for gi in range(G):  # driver-loop: over parameter groups (once per read)
            var gs = _seq_group(slot, gi)
            _seq_group_options(gs, call, String(gi) + ".", base, nesting)
            base += len(gs[].ranks)
    _put_nesting(call, nesting)


def _state_dict_torch(slot: _SlotPtr, call: _CallPtr) raises:
    """`state_dict()` in torch's layout (lane w655, task O; torch 2.11 torch/optim/optimizer.py `Optimizer.state_dict`):
    {"state": {i: per-parameter buffers}, "param_groups": [{options..., "params": [i, ...]}]}, every optimizer one
    group or more (was: a flat dict of t, exp_avg, exp_avg_sq and buf_initialized over the whole registry, the
    grouped form only with groups). The parameters are numbered 0, 1, ... in group order, as torch numbers them.
    SGD: state[i]["momentum_buffer"] once tensor i's buffer was started and momentum != 0 (torch/optim/sgd.py:144-150:
    no state without momentum), with a "step" beside it (torch's SGD keeps none and ignores it); Adam / AdamW:
    state[i] {"step", "exp_avg", "exp_avg_sq"} (and "max_exp_avg_sq" under amsgrad) once the group has stepped
    (torch: no entry before the first step). Each buffer has its parameter's shape. "step" is a float, as torch's
    float32 step tensor holds it. Flattened into dotted RESULT fields (the manifest's "python_result": "flat_dict"
    rebuilds the dict). Once per call: one download of a stale device state, one copy per buffer."""
    _need_bound(slot)
    var index = 0
    var written = False  # any state[i] entry (torch's "state" is {} before the first step)
    var sgd = slot[].kind == OPTIM_SGD
    # lane core-state (row 13): the forms from the core (param_groups a list of the groups, each group's params a
    # list, its betas a tuple; "state" a mapping keyed by the parameter's integer index, the default)
    var nesting = ResultNesting()
    nesting.as_list(String("param_groups"), len(slot[].groups))
    for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups (once per call)
        _download_moments(slot, gi)
        slot[].groups[gi].pristine = False
        ref g = slot[].groups[gi]
        if slot[].amsgrad and len(g.vmax) != g.n_total:
            g.vmax = List[Float32](length=g.n_total, fill=Float32(0))  # fast-kernels2: zeros before a step
        var indices = List[Int](capacity=g.count)
        var axes = 0
        for j in range(g.count):  # driver-loop: over the group's parameters (once per call)
            var shape = _group_shape(g, j, axes)
            axes += g.ranks[j]
            var off = 4 * Int(g.offsets[j])
            var p = "state." + String(index) + "."
            if sgd:
                if g.hyper.momentum != 0.0 and g.init[j] != 0:
                    # "step" beside torch's momentum_buffer (torch's SGD keeps none; a load reads it back so a
                    # resumed optimizer continues its step count; torch's SGD ignores the extra key)
                    _put_f64(call, p + "step", Float64(g.t))
                    _put_state_buffer(slot, call, p + "momentum_buffer", Int(g.m.unsafe_ptr()) + off, index, shape)
                    written = True
            elif g.t > 0:
                written = True
                _put_f64(call, p + "step", Float64(g.t))
                _put_state_buffer(slot, call, p + "exp_avg", Int(g.m.unsafe_ptr()) + off, index, shape)
                _put_state_buffer(slot, call, p + "exp_avg_sq", Int(g.v.unsafe_ptr()) + off, index, shape)
                if slot[].amsgrad:
                    _put_state_buffer(slot, call, p + "max_exp_avg_sq", Int(g.vmax.unsafe_ptr()) + off, index, shape)
            indices.append(index)
            index += 1
        _torch_group_options(slot, call, gi, "param_groups." + String(gi) + ".", indices, nesting)
    if not written:
        nesting.as_empty_mapping(String("state"))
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
            code != MEMBER_U8) and code != MEMBER_F16 and code != MEMBER_BF16:
        raise Error("TypeError: optimizer checkpoint requires native numeric storage")
    if len(out) != max(n, 1):
        out = List[Float32](length=max(n, 1), fill=Float32(0))
    var dst = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
    var src = arr.address(i)
    if code == MEMBER_F32:
        if n > 0:
            unsafe_memcpy(dest=dst, src=_F32P(unsafe_from_address=src), count=n)
    elif code == MEMBER_F16 or code == MEMBER_BF16:
        words_of_half(code, src, Int(out.unsafe_ptr()), n)  # lane w1065: a float16 / bfloat16 parameter's saved buffer
    elif code == MEMBER_F64:
        var p = _F64P(unsafe_from_address=src)
        for k in range(n):  # admission: the checkpoint's elements cast once (the door's optimizer_state_cast)
            dst[unsafe_offset=k] = Float32(p[unsafe_offset=k])
    elif code == MEMBER_I32:
        var p = _I32P(unsafe_from_address=src)
        for k in range(n):  # admission: one cast pass
            dst[unsafe_offset=k] = Float32(p[unsafe_offset=k])
    elif code == MEMBER_I64:
        var p = _I64P(unsafe_from_address=src)
        for k in range(n):  # admission: one cast pass
            dst[unsafe_offset=k] = Float32(p[unsafe_offset=k])
    else:
        var p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        for k in range(n):  # admission: one cast pass
            dst[unsafe_offset=k] = Float32(p[unsafe_offset=k])


@always_inline
def _seq_step_op(maximize: Bool, kind: Int) -> Int:
    """Lane w661 (task O item 1, hunk "step_op"): the sequence optimizers' step table code, chosen once per optimizer
    (at NEW, and at a load_state_dict that replaces maximize). maximize=True of RMSprop, Adagrad, Adamax and NAdam is
    torch's `grad = grads[i] if not maximize else -grads[i]` (torch/optim/rmsprop.py `_single_tensor_rmsprop`,
    adagrad.py, adamax.py, nadam.py: the first statement of the per-tensor body): SO_STEP_MAXIMIZE runs op_opt's
    compile-time variant OP_OPT_NEG, the sign bit flipped in the kernel's register (training/maximize.mojo DEVIATION
    6200: exact, `-(+0.0)` is `-0.0`) on the host column and inside the device kernel alike. Lane w703a: RAdam and
    Adadelta take SO_STEP2 / SO_STEP2_MAXIMIZE, their own kernels' codes."""
    if kind >= OPTIM_RADAM:
        return SO_STEP2_MAXIMIZE if maximize else SO_STEP2
    return SO_STEP_MAXIMIZE if maximize else SO_STEP


@always_inline
def _seq_maximizes(slot: _SlotPtr) -> Bool:
    """Whether an element-wise sequence optimizer's step code is a maximizing one (`_seq_step_op`)."""
    return slot[].step_op == SO_STEP_MAXIMIZE or slot[].step_op == SO_STEP2_MAXIMIZE


# TOMBSTONE: `_seq_negate` (lane w655's maximize=True: a host pass negating a copy of every gradient per step, also on
# the GPU column; not an experiment) deleted 2026-12-23 by lane w661 (task O item 1): op_opt's OP_OPT_NEG variant
# negates in the kernel; code recoverable at 28d3b25059 (docs/TOMBSTONES.md "The sequence optimizers' host negation").


# TOMBSTONE: `_cast_i32` (the flat checkpoint's buf_initialized words; not an experiment) deleted 2026-12-23 by lane
# w655 (task O) with that layout: torch's state_dict has no init words (a parameter's entry is present or not); code
# recoverable at 34516ce4c4 (docs/TOMBSTONES.md "The optimizers' flat state_dict layouts").


def _load_torch(slot: _SlotPtr, call: _CallPtr) raises:
    """`load_state_dict(state)` in torch's layout (lane w655, task O; torch 2.11 torch/optim/optimizer.py
    `Optimizer.load_state_dict`: the saved groups must match this optimizer's in number and in their parameters'
    count; each group's options are taken from the saved group; state[i] per parameter, numbered in group order), as
    `_state_dict_torch` writes it. Every check before any change (a refusal leaves the optimizer as it was), then each
    group's options, then its state. A parameter with no saved entry starts fresh, as torch's: zero moments, its
    momentum buffer not started; the parameters of one group carry one step count here (they are stepped together),
    so saved entries of one group that differ in "step" are refused. Finals [0] the DICT of the state's numeric
    leaves; the arrays by their dotted names. Once per call: one cast copy per saved buffer. Was: the flat
    t / exp_avg / exp_avg_sq / buf_initialized layout over the whole registry."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var name = optim_kind_name(slot[].kind)
    var where = "mojolearn." + name + ".load_state_dict: "
    var n_groups = len(slot[].groups)
    var sgd = slot[].kind == OPTIM_SGD
    # every check first (a refusal leaves the optimizer as it was)
    var ms = List[List[Float32]]()
    var vs = List[List[Float32]]()
    var inits = List[List[Int32]]()
    var ts = List[Int]()
    var xs = List[List[Float32]]()
    var found = False
    # torch's "loaded state dict has a different number of parameter groups" (optimizer.py load_state_dict); the
    # saved groups are counted only when refusing (lane old-python-core r2 F12 kept: MORE groups never load silently)
    _ = v.dict_number(0, "param_groups." + String(n_groups) + ".lr", found)
    var missing = -1
    for gi in range(n_groups):  # driver-loop: over parameter groups (one lookup each)
        var f2 = False
        _ = v.dict_number(0, "param_groups." + String(gi) + ".lr", f2)
        if not f2 and missing < 0:
            missing = gi
    if found or missing >= 0:
        raise Error("ValueError: " + where + "loaded state dict has a different number of parameter groups (this "
                    + "optimizer has " + String(n_groups) + ")")
    var index = 0
    for gi in range(n_groups):  # driver-loop: over parameter groups (every check before any change)
        ref g = slot[].groups[gi]
        var gp = "param_groups." + String(gi) + "."
        var ip = arr.find(gp + "params")
        if ip >= 0 and arr.elements(ip) != g.count:
            raise Error("ValueError: " + where + "loaded state dict contains a parameter group that doesn't match "
                        + "the size of optimizer's group (group " + String(gi) + ": " + String(arr.elements(ip))
                        + " saved, " + String(g.count) + " here)")
        var saved_ams = v.dict_number(0, gp + "amsgrad", found)
        if found and (saved_ams != 0.0) != slot[].amsgrad:
            var said = String("True") if saved_ams != 0.0 else String("False")
            raise Error("ValueError: " + where + "the saved group " + String(gi) + " has amsgrad=" + said
                        + "; make the optimizer with the same amsgrad")
        var saved_dwd = v.dict_number(0, gp + "decoupled_weight_decay", found)
        if found and not sgd and (saved_dwd != 0.0) != (g.hyper.kind == OPTIM_ADAMW):
            var said = String("True") if saved_dwd != 0.0 else String("False")
            raise Error("ValueError: " + where + "the saved group " + String(gi) + " has decoupled_weight_decay="
                        + said + "; make the optimizer with the same rule")
        if not sgd:
            _ = _saved_number(v, arr, gp + "betas.0", found)  # (a malformed pair is refused here, before any change)
        var m = List[Float32](length=g.n_total, fill=Float32(0))
        var vv = List[Float32](length=g.n_total, fill=Float32(0))  # SGD keeps no second moment: zeros
        var x = List[Float32](length=g.n_total if slot[].amsgrad else 0, fill=Float32(0))
        var init = List[Int32](length=max(g.count, 1), fill=Int32(0))
        var t = g.t if sgd else 0  # torch's SGD keeps no step: an SGD load leaves the count as it was
        var stepped = -1
        for j in range(g.count):  # driver-loop: over the group's parameters (every check before any change)
            var p = "state." + String(index + j) + "."
            var off = Int(g.offsets[j])
            var n = Int(g.offsets[j + 1]) - off
            var bufs = List[String]()
            if sgd:
                bufs.append(String("momentum_buffer"))
            else:
                bufs.append(String("exp_avg"))
                bufs.append(String("exp_avg_sq"))
                if slot[].amsgrad:
                    bufs.append(String("max_exp_avg_sq"))
            var present = 0
            for b in range(len(bufs)):  # small-loop(one parameter's one to three buffers)
                var at = arr.find(p + bufs[b])
                if at < 0:
                    continue
                if arr.elements(at) != n:
                    raise Error("ValueError: " + where + "state[" + String(index + j) + "]['" + bufs[b] + "'] holds "
                                + String(arr.elements(at)) + " values; its parameter has " + String(n))
                _live_shape_agrees(slot, arr, at, g.first + j, where)
                var copy = _cast_f32(arr, at, n, bufs[b])
                var dst = Int(m.unsafe_ptr()) if b == 0 else (Int(vv.unsafe_ptr()) if b == 1 else Int(x.unsafe_ptr()))
                _take_state_buffer(slot, g.first + j, copy, dst + 4 * off, n)
                present += 1
            if sgd:
                init[j] = Int32(1) if present > 0 else Int32(0)
                var sgd_step = v.dict_number(0, p + "step", found)
                if found:
                    t = Int(sgd_step)  # (the step `_state_dict_torch` writes beside the buffer)
                continue
            var s = v.dict_number(0, p + "step", found)
            if present == 0 and not found:
                continue  # torch: no entry before this parameter's first step
            # exp_avg and exp_avg_sq come together with the step (max_exp_avg_sq under amsgrad: zeros when absent)
            if not found or arr.find(p + "exp_avg") < 0 or arr.find(p + "exp_avg_sq") < 0:
                raise Error("KeyError: " + where + "state[" + String(index + j) + "] needs 'step', 'exp_avg' and "
                            + "'exp_avg_sq'")
            if stepped >= 0 and Int(s) != stepped:
                raise Error("ValueError: " + where + "the parameters of group " + String(gi) + " were saved at "
                            + "different steps; this optimizer steps a group's parameters together")
            stepped = Int(s)
            init[j] = Int32(1)
        if not sgd:
            t = stepped if stepped >= 0 else 0
        ms.append(m^)
        vs.append(vv^)
        xs.append(x^)
        inits.append(init^)
        ts.append(t)
        index += g.count
    for gi in range(n_groups):  # driver-loop: over parameter groups (options, then state)
        _load_group_options(slot, gi, v, arr)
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


def _saved_number(v: _Vals, arr: _Arrays, key: String, mut found: Bool) raises -> Float64:
    """A saved option by its dotted name `key`: a number of the state dict, or, for one half of a pair ("....betas.0",
    "....eps.1"), that element of the array state_dict writes the pair as ("....betas", two float64). Such an array of
    another size or type is refused, never dropped. Once per option per load."""
    var x = v.dict_number(0, key, found)
    if found:
        return x
    var half = 0 if key.endswith(".0") else (1 if key.endswith(".1") else -1)
    if half < 0:
        return 0.0
    var pair = String(key[byte = 0 : key.byte_length() - 2])
    var at = arr.find(pair)
    if at < 0:
        return 0.0
    var code = arr.dtype(at)
    if arr.on_device(at) or arr.elements(at) != 2 or (code != MEMBER_F64 and code != MEMBER_F32):
        raise Error("ValueError: load_state_dict: '" + pair + "' must be a pair of numbers (two float64 or float32 values)")
    found = True
    var given = MemberMatrix(arr.address(at), 1, 2, code)
    if code == MEMBER_F64:
        return walk_take_f64(given, "load_state_dict", "pair", 2)[half]
    return Float64(walk_take_f32(given, "load_state_dict", "pair", 2)[half])


def _load_group_options(slot: _SlotPtr, gi: Int, v: _Vals, arr: _Arrays) raises:
    """A load's options of group gi (optimizer_set_params of the member with the saved keys; lane w655: every load,
    as torch's load_state_dict takes every group's options from the saved groups, maximize included)."""
    ref h = slot[].groups[gi].hyper
    var gp = "param_groups." + String(gi) + "."
    var found = False
    var x = v.dict_number(0, gp + "lr", found)
    if found:
        h.lr = x
        if gi == 0 and not slot[].grouped:
            slot[].lr = x  # the optimizer-wide lr an ungrouped optimizer's group 0 reads
    x = v.dict_number(0, gp + "maximize", found)
    if found:
        h.maximize = x != 0.0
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
        x = _saved_number(v, arr, gp + "betas.0", found)
        if found:
            h.beta1 = x
        x = _saved_number(v, arr, gp + "betas.1", found)
        if found:
            h.beta2 = x
        x = v.dict_number(0, gp + "eps", found)
        if found:
            h.eps = x


def _zero_grad(slot: _SlotPtr, call: _CallPtr) raises:
    """`zero_grad(grads)`: all-zero bytes (+0.0) into each buffer (training/optimizer_public_common.mojo
    zero_tensors); float32 only, as the door's check_views. Gradients in device memory (lane w701b) are filled there,
    one fill each and one wait."""
    var arr = _Arrays(call)
    if arr.count > 0 and arr.on_device(0):
        var lent = _DeviceBlock()
        arr = _device_block(slot, arr, arr.count, lent)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = sequence_ctx()
            for i in range(arr.count):  # driver-loop: over the gradient tensors (one device fill each)
                var n = arr.elements(i)
                if n > 0:
                    var view = DeviceBuffer[DType.float32](
                        ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=arr.address(i)), n, owning=False)
                    view.enqueue_fill(Float32(0.0))
                    _ = view^  # the memory is the caller's, alive until this call returns
            ctx.synchronize()
        _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
        _ = len(lent.words)
        return
    for i in range(arr.count):  # driver-loop: over the gradient tensors (one memset each)
        if not _f32_ok(arr, i):
            _check_f32(arr, i, i, "grads", optim_kind_name(slot[].kind))
        var n = arr.elements(i)
        if n > 0:
            unsafe_memset_zero(_F32P(unsafe_from_address=arr.address(i)), n)


# ---------------------------------------------------------------- the sequence optimizers' step


def _seq_step(slot: _SlotPtr, call: _CallPtr, reduced: Int = _AS_GIVEN) raises:
    """`step(grads)` (bindings/sequence_optimizer_native_door.mojo `seq_step`): params (INOUT, held) then grads in the
    array block; the request words the door builds, in the slot's kept lists. `reduced`: whose the gradients are
    (`_step_reduced`). Returns self."""
    _need_bound(slot)
    var arr = _Arrays(call)
    _seq_no_clip(slot, _Vals(call[].values, call[].value_count))
    var G = len(slot[].seq_groups)
    var J = len(slot[].sizes)
    if G > 0:
        J = slot[].seq_bounds[G]  # lane w667: every group's tensors
    if arr.count - J != J:
        raise Error("ValueError: sequence optimizer needs one gradient per parameter")
    var lent = _DeviceBlock()
    var homes = _step_homes(slot, arr, J, reduced, False, lent)  # lane w701b: the caller's CUDA / ROCm tensors
    arr = homes.arr
    if G == 0:
        _seq_step_one(slot, homes, 0, J, -1.0)
        _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
        _ = len(lent.words)
        return
    # lane w703a: LAMB's max_grad_norm coefficient once over every group's gradients, as timm's Lamb takes its norm
    # (each group took its own); -1.0 without the clip
    var clipped = _lamb_clip_groups(slot, arr, J, homes.grads_device) if slot[].kind == OPTIM_LAMB else -1.0
    # lane w667 (task O, hunk "groups"): each group's own step, its words, state and options (a driver loop over the
    # model's structure: the same table launch per group, with that group's lr and option words as its arguments)
    for gi in range(G):  # driver-loop: over parameter groups (one table step each)
        _seq_step_one(_SlotPtr(unsafe_from_address=slot[].seq_groups_at[gi]), homes, slot[].seq_bounds[gi], J, clipped)
    _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
    _ = len(lent.words)


def _seq_no_clip(slot: _SlotPtr, v: _Vals) raises:
    """The sequence optimizers' step takes no max_norm (lane w703a: one given through GradScaler.step or
    step_all_reduce was accepted and ignored). One read a step."""
    if not v.nil(0):
        raise Error("TypeError: mojolearn." + optim_kind_name(slot[].kind) + ": this optimizer's step takes no max_norm "
            + "(leave it None); clip the gradients first with clip_grad_norm_"
            + (String(", or give LAMB its own max_grad_norm") if slot[].kind == OPTIM_LAMB else String("")))


def _lamb_clip_groups(slot: _SlotPtr, arr: _Arrays, J: Int, on_device: Bool) raises -> Float64:
    """A grouped LAMB's clip coefficient ||g|| / max_grad_norm over every group's gradients (SO_LAMB_CLIP: LAMB's own
    norm, sequence/lamb_core.mojo lamb_clip, over all the tensors, host arrays or the caller's device tensors as the
    step's); -1.0 when the optimizer has no max_grad_norm. A
    gradient of another dtype is converted into this slot's kept scratch, as the step converts it. Once per step of a
    grouped LAMB over arrays, one word read back; nothing for any other optimizer."""
    var g0 = _seq_group(slot, 0)
    if (Int(g0[].words[8]) & 16) == 0:
        return -1.0
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].p.append(Int(g0[].words.unsafe_ptr()))
    slot[].p.append(Int(g0[].handles.unsafe_ptr()))
    slot[].p.append(J)
    slot[].p.append(SO_DEV_CALLER if on_device else 0)
    var casts = 0
    for i in range(J):  # driver-loop: over every group's gradient tensors (their addresses)
        var gi = J + i
        var n = arr.elements(i)
        if arr.elements(gi) != n:
            raise Error("ValueError: gradient shape must match its parameter")
        slot[].p.append(n)
        if arr.code(gi) == MEMBER_F32:
            slot[].a.append(arr.address(gi))
            continue
        _refuse_mixed(arr, gi, optim_kind_name(slot[].kind) + ".step")
        if casts >= len(slot[].cast):
            slot[].cast.append(List[Float32]())
        _cast_f32_into(arr, gi, n, "gradient", slot[].cast[casts])
        slot[].a.append(Int(slot[].cast[casts].unsafe_ptr()))
        casts += 1
    var answer = List[Float32](length=1, fill=Float32(0.0))
    slot[].a.append(Int(answer.unsafe_ptr()))
    slot[].f.append(g0[].fp[4])
    _ = _table(_seq_table(), slot, SO_LAMB_CLIP)
    return Float64(answer[0])


def _seq_step_one(slot: _SlotPtr, homes: _StepHomes, first: Int, J_all: Int, clipped: Float64) raises:
    """One sequence group's step over params [first, first + J) and grads [J_all + first, ...) of the block, J the
    group's tensors (lane w667: the body of the one-group step, `first` 0 and `J_all` J there; one Int add per tensor
    index is all it adds). `homes`: the block, and whether its addresses are device tensors' (lane w701b,
    SO_DEV_CALLER). `clipped` other than -1.0: LAMB's clip coefficient, already taken over every group (lane w703a)."""
    var arr = homes.arr
    var on_device = homes.params_device
    # a gradient's kind word: 1 a host gradient for parameters on the device (sequence/opt_public.mojo SeqStep), else 0
    var kind_word = 1 if on_device and not homes.grads_device else 0
    var J = len(slot[].sizes)
    var kind = slot[].kind
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    var total = 0
    var at = 0
    var casts = 0
    for t in range(J):  # driver-loop: over parameter tensors (the door's per-tensor admission)
        var i = first + t
        var n = arr.elements(i)
        if arr.code(i) != MEMBER_F32:
            _refuse_mixed(arr, i, optim_kind_name(kind) + ".step")
            raise Error("TypeError: sequence params must be C-contiguous float32 buffers")
        if kind == OPTIM_ADAFACTOR and arr.rank(i) != slot[].ranks[t]:
            raise Error("ValueError: Adafactor parameter rank changed")
        total += n
        slot[].a.append(arr.address(i))
    if total != slot[].n_total:
        raise Error("ValueError: sequence parameter size changed after construction")
    for t in range(J):  # driver-loop: over gradient tensors
        var i = first + t
        var gi = J_all + i
        if not _same_shape(arr, gi, i):
            raise Error("ValueError: gradient shape must match its parameter")
        var code = arr.code(gi)
        # (Andrew, 2026-12-14: a float64 gradient is accepted through the common conversion below, as an integer one
        # is: this step reads its gradients and writes nothing into them. Deleted: the float64 refusal here)
        # lane w661 (task O item 1): maximize=True no longer copies the gradient (the kernel negates it; op_opt never
        # writes its gradient slot, so the caller's gradient is read, never written, as torch); the test is the old one
        if code == MEMBER_F32:
            slot[].a.append(arr.address(gi))
        else:
            # the door's seq_cast (a non-float32 real gradient converted once, into the slot's kept scratch)
            _refuse_mixed(arr, gi, optim_kind_name(kind) + ".step")
            if casts >= len(slot[].cast):
                slot[].cast.append(List[Float32]())
            # audit-nn: cast into the kept scratch (was a new List per cast tensor per step)
            _cast_f32_into(arr, gi, arr.elements(gi), "gradient", slot[].cast[casts])
            slot[].a.append(Int(slot[].cast[casts].unsafe_ptr()))
            casts += 1
    slot[].p.append(Int(slot[].words.unsafe_ptr()))
    slot[].p.append(Int(slot[].handles.unsafe_ptr()))
    slot[].p.append(J)
    slot[].p.append(SO_DEV_CALLER if on_device else 0)  # dev: the caller's device tensors, or host arrays
    for i in range(J):  # driver-loop: the gradients' kinds
        slot[].p.append(kind_word)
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
            slot[].p.append(af_shape_words(slot[].shapes, s, slot[].ranks[i])[0])
            s += slot[].ranks[i]
        s = 0
        for i in range(J):  # driver-loop: columns words (0 for a vector)
            slot[].p.append(af_shape_words(slot[].shapes, s, slot[].ranks[i])[1])
            s += slot[].ranks[i]
    else:
        for i in range(len(slot[].slots)):  # small-loop(two or three state slots)
            slot[].a.append(Int(slot[].slots[i].unsafe_ptr()))
        slot[].a.append(Int(slot[].sc.unsafe_ptr()))
        if kind != OPTIM_LAMB:
            slot[].p.append(slot[].seq_kind)
            slot[].p.append(slot[].flags)
    # (lane w662: the removed `lr_schedule`'s per-step evaluation deleted; the step reads the lr a schedule object wrote)
    slot[].f.append(slot[].lr)
    for k in range(len(slot[].fp)):  # small-loop(the optimizer's scalars: at most six)
        slot[].f.append(slot[].fp[k])
    if clipped != -1.0:
        slot[].f.append(clipped)  # (LAMB's seventh scalar, only with several groups; a NaN norm's NaN goes along)
    # lane w661: the element-wise kinds' code (SO_STEP or SO_STEP_MAXIMIZE) is the slot's, chosen once at NEW
    _ = _table(_seq_table(), slot, SO_ADAFACTOR_STEP if kind == OPTIM_ADAFACTOR else (
        SO_LAMB_STEP if kind == OPTIM_LAMB else slot[].step_op))
    _ = arr


def _seq_sync(slot: _SlotPtr) raises:
    """SO_STATE: the resident state into the host slots (the door's `state` / slot readings). The device entry
    (sequence/opt_public_device.mojo `seq_optimizer_state_device`) takes three slot addresses per handle, 0 for a slot
    not kept, as the old door's padded `seq_slots` gave them: one handle of two or three slots, or Adafactor's one
    handle per tensor of [row_var or variance, col_var (0 for a vector), 0]. The host entry reads none of them. A bound
    optimizer's block is read by the caller first (`_live_state_down` of the optimizer's own slot, which holds the
    model binding: a group slot has none; lane w703)."""
    _half_down(slot, 0, False)  # lane w1065
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    if slot[].kind == OPTIM_ADAFACTOR:
        # was the 2J slot addresses unpadded: every Adafactor state read on a GPU library (state, state_dict, the
        # digest's step_state_) was refused "a state read requires three slot addresses per handle"
        for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (one handle each, once per read)
            slot[].a.append(Int(slot[].slots[2 * i].unsafe_ptr()))
            ref second = slot[].slots[2 * i + 1]
            slot[].a.append(Int(second.unsafe_ptr()) if slot[].ranks[i] >= 2 and len(second) > 0 else 0)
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
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + optim_kind_name(slot[].kind) + " reads its state buffers as the state block")
    _live_state_down(slot)  # lane w703: a bound optimizer's state from its block, every group's, one read
    var base = 0
    for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (lane w667; one with one group)
        var gs = _seq_group(slot, gi)
        _seq_sync(gs)
        for i in range(len(gs[].ranks)):  # driver-loop: over the parameter tensors (once per read)
            var names = _adafactor_names(slot, gs, i, base + i)
            for k in range(len(names)):  # small-loop(one parameter's one or two factors)
                ref s = gs[].slots[2 * i + k]
                _put_f32s(call, String(base + i) + "." + names[k], Int(s.unsafe_ptr()), len(s))
        base += len(gs[].ranks)
    # lane core-state (row 30): Python's list of one dict per parameter tensor, its COUNT from the core (was the
    # adapter's len(_held) / len(get_params()[p]))
    var nesting = ResultNesting()
    nesting.as_list(String(""), base)
    _put_nesting(call, nesting)


def _adafactor_names(model: _SlotPtr, slot: _SlotPtr, i: Int, tensor: Int) -> List[String]:
    """The factor names of the group's parameter tensor `i` (its slots 2i, 2i + 1; `tensor` its index in the whole
    optimizer, whose own slot is `model`): row_var and col_var for a matrix, variance for a vector
    (torch.optim.Adafactor's per-parameter state keys). A model's linear weight is stored (in, out), PyTorch's
    transpose, so its stored rows' factor is PyTorch's col_var and its columns' the row_var (lane w703a: they were
    answered and read exchanged)."""
    var names = List[String]()
    if slot[].ranks[i] >= 2:
        if model[].live.handle != 0 and module_live_relaid(model[].live, tensor):
            names.append(String("col_var"))
            names.append(String("row_var"))
            return names^
        names.append(String("row_var"))
        names.append(String("col_var"))
    else:
        names.append(String("variance"))
    return names^


def _adafactor_state_group(model: _SlotPtr, slot: _SlotPtr, call: _CallPtr, gi: Int, base: Int,
                           mut nesting: ResultNesting) raises -> Bool:
    """Adafactor's `state_dict()` in torch's layout, one group (lane w655, task O; torch 2.11 torch/optim/_adafactor.py:
    state[p] {"step", "row_var", "col_var"} for a matrix, {"step", "variance"} for a vector; a group of lr,
    beta2_decay, eps, d, weight_decay, foreach, maximize): the group's "state.<base + i>" entries and
    "param_groups.<gi>", the factored state synchronized from the device once (`_seq_sync`, as the `state` read). Was
    {"t", "lr", "state": a list}. torch's eps[0] None is a NaN here (`_eps_word`; a load reads it back). True
    when an entry was written. Once per group per call (lane w667: the group's indices from `base`)."""
    _seq_sync(slot)
    var t = Int(slot[].words[0])
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (once per call)
        if t < 1:
            break  # torch: no entry before the first step
        _put_f64(call, "state." + String(base + i) + ".step", Float64(t))
        var names = _adafactor_names(model, slot, i, base + i)
        for k in range(len(names)):  # small-loop(one parameter's one or two factors)
            ref s = slot[].slots[2 * i + k]
            if base + i < len(model[].codes) and model[].codes[base + i] != MEMBER_F32:
                # lane w1065: torch's factors are `grad.new_zeros`, in the parameter's dtype
                var extents: List[Int] = [len(s)]
                _put_half(call, "state." + String(base + i) + "." + names[k], model[].codes[base + i],
                          Int(s.unsafe_ptr()), extents)
            else:
                _put_f32s(call, "state." + String(base + i) + "." + names[k], Int(s.unsafe_ptr()), len(s))
    _seq_group_options(slot, call, "param_groups." + String(gi) + ".", base, nesting)
    return t >= 1


def _adafactor_load_read(model: _SlotPtr, slot: _SlotPtr, arr: _Arrays, v: _Vals, gi: Int, base: Int,
                         mut options: List[Float64], mut copies: List[List[Float32]]) raises -> Int:
    """Adafactor's `load_state_dict(sd)` in torch's layout, one group, the READ (lane w655, task O; lane w667: one group
    of several, its entries "state.<base + i>", its options "param_groups.<gi>"): the group's saved options
    (`_seq_options_saved`, taken by the apply), then every parameter's step and factors, checked (present, of its
    slot's size, one step for all) before any is taken, cast once to float32 into `copies`; an empty "state" is a fresh
    group (step 0, zero factors). Answers the step. Nothing of the group changes here."""
    var found = False
    # lane w661 (task O): the saved options are taken, as torch's load does (was refused when they differed)
    options = _seq_options_saved(slot, v, arr, String("Adafactor"), gi)
    var t = 0
    var saved_any = False
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (once per call)
        var s = v.dict_number(0, "state." + String(base + i) + ".step", found)
        if i == 0:
            saved_any = found
            t = Int(s) if found else 0
        elif found != saved_any or (found and Int(s) != t):
            raise Error("ValueError: mojolearn.Adafactor.load_state_dict: every parameter is stepped together "
                + "here: the saved state needs one step for every parameter, or none")
        var names = _adafactor_names(model, slot, i, base + i)
        for k in range(len(names)):  # small-loop(one parameter's one or two factors)
            var n = len(slot[].slots[2 * i + k])
            if not saved_any:
                copies.append(List[Float32](length=n, fill=Float32(0)))
                continue
            var at = arr.find("state." + String(base + i) + "." + names[k])
            if at < 0 or arr.elements(at) != n:
                raise Error("ValueError: Adafactor state does not match the parameters")
            copies.append(_cast_f32(arr, at, n, "state"))
    return t


def _adafactor_load_apply(slot: _SlotPtr, lr: Float64, options: List[Float64], mut copies: List[List[Float32]],
                          t: Int):
    """The apply of `_adafactor_load_read` (after every group's read): each factor swapped into its slot, the step, lr
    and options taken, the host slots marked current, as the `state` setter does (`_set_state`: words 4 / 5 / 6)."""
    var c = 0
    for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (each factor swapped in)
        var count = 2 if slot[].ranks[i] >= 2 else 1
        for k in range(count):  # small-loop(one parameter's one or two factors)
            swap(slot[].slots[2 * i + k], copies[c])
            c += 1
    slot[].words[0] = Int64(Int(t))
    slot[].lr = lr
    _seq_options_take(slot, options)  # lane w661: after the last refusal
    slot[].words[4] = 1
    slot[].words[5] = 1
    slot[].words[6] = 0


def _seq_state_dict(slot: _SlotPtr, call: _CallPtr) raises:
    """`state_dict()` in torch's layout (lane w655, task O; torch 2.11 torch/optim/optimizer.py `state_dict` and each
    class's state keys): {"state": {i: {"step", the class's buffers}}, "param_groups": [{"lr", the class's options,
    "maximize" where torch has it, "params": [0 .. J-1]}]}, the state copied out once (SO_EXPORT) and cut per
    parameter, each buffer in its parameter's shape (`_seq_state_names`: RMSprop square_avg, momentum_buffer when
    momentum > 0, grad_avg when centered; Adagrad sum; Adamax exp_avg, exp_inf; NAdam exp_avg, exp_avg_sq and
    mu_product; Lion exp_avg; LAMB exp_avg, exp_avg_sq). torch has no entry before the first step, except Adagrad's
    (made at construction, adagrad.py:73-84). Was {"t", "lr", "state": [k flat slots], "options", "scalars"}: the
    carried bias-correction powers are a function of the step alone (sequence/ops_impl.mojo `opt_step_impl`: a load
    replays them, the same bits), so they are not saved. Once per call. Lane w667 (task O, hunk "groups"): every
    group's entries and "param_groups.<g>" in group order, the parameters numbered on across the groups, as torch's
    state_dict numbers them (one group: the same fields as before)."""
    _need_bound(slot)
    _live_state_down(slot)  # lane w703: a bound optimizer's state from its block first (SO_EXPORT copies host words)
    var G = _seq_group_count(slot)
    var nesting = ResultNesting()
    nesting.as_list(String("param_groups"), G)
    var written = False
    var base = 0
    for gi in range(G):  # driver-loop: over parameter groups (once per call)
        var gs = _seq_group(slot, gi)
        var w: Bool
        if slot[].kind == OPTIM_ADAFACTOR:
            w = _adafactor_state_group(slot, gs, call, gi, base, nesting)
        else:
            w = _seq_state_group(slot, gs, call, gi, base, nesting)
        written = written or w
        base += len(gs[].ranks)
    if not written:
        nesting.as_empty_mapping(String("state"))
    _put_nesting(call, nesting)


def _seq_state_group(model: _SlotPtr, slot: _SlotPtr, call: _CallPtr, gi: Int, base: Int,
                     mut nesting: ResultNesting) raises -> Bool:
    """One element-wise sequence group's state_dict entries ("state.<base + i>") and its "param_groups.<gi>" (lane
    w667: `_seq_state_dict`'s body for one group; `model` the optimizer's own slot). True when its state entries were
    written."""
    var k = len(slot[].slots)
    var n = slot[].n_total
    var sc_len = len(slot[].sc)
    var out = List[List[Float32]]()
    for i in range(k):  # small-loop(the state slots)
        out.append(List[Float32](length=max(n, 1), fill=Float32(0)))
    var sc = List[Float32](length=sc_len, fill=Float32(0))
    _half_down(slot, 0, False)  # lane w1065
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
    var t = Int(slot[].words[0])
    var names = _seq_state_names(slot)
    var J = len(slot[].sizes)
    var written = t > 0 or slot[].kind == OPTIM_ADAGRAD
    var off = 0
    var axes = 0
    for i in range(J):  # driver-loop: over the parameter tensors (once per call)
        var shape = List[Int](capacity=slot[].ranks[i])
        for a in range(slot[].ranks[i]):  # small-loop(a tensor's rank)
            shape.append(slot[].shapes[axes + a])
        axes += slot[].ranks[i]
        if written:
            var p = "state." + String(base + i) + "."
            _put_f64(call, p + "step", Float64(t))
            for s in range(k):  # small-loop(the state slots)
                if names[s].byte_length() > 0:
                    _put_state_buffer(model, call, p + names[s], Int(out[s].unsafe_ptr()) + 4 * off, base + i, shape)
            if slot[].kind == OPTIM_NADAM:
                # torch's per-parameter mu_product (nadam.py: the running product of the momentum schedule), the
                # carried scalar sc[2] (1.0 before the first step)
                _put_f64(call, p + "mu_product", Float64(sc[2]) if t > 0 else 1.0)
        off += slot[].sizes[i]
    # lane core-state (row 13): the nesting from the core: param_groups a list, its params a list, betas a pair
    _seq_group_options(slot, call, "param_groups." + String(gi) + ".", base, nesting)
    _ = out^
    _ = sc^
    return written


def _seq_group_options(slot: _SlotPtr, call: _CallPtr, gp: String, base: Int, mut nesting: ResultNesting):
    """The one group of a sequence optimizer under `gp`: lr, the stored options (Python's `dict(options)`: one value
    per name, betas two ("betas.0", "betas.1": a tuple to the flat-dict rule), the two flags as bools), LAMB's and
    Adafactor's options from their step words, maximize where torch has it, and params (the parameters' indices):
    the one writer of `state_dict()["param_groups"][0]` and of the `param_groups` property (lane w655, task O). Once
    per call."""
    _put_f64(call, gp + "lr", slot[].lr)
    var has_betas = False
    for i in range(len(slot[].options)):  # small-loop(the stored options: at most six)
        ref key = slot[].options[i]
        if key == "centered" or key == "decoupled_weight_decay":
            _put_u8(call, gp + key, slot[].option_values[i] != 0.0)
        else:
            _put_f64(call, gp + key, slot[].option_values[i])
        if key.startswith("betas."):
            has_betas = True
    if slot[].kind == OPTIM_LAMB:
        # fp: [beta1, beta2, eps, weight_decay, max_grad_norm]; flags: trust_clip 1, always_adapt 2, grad_averaging 4,
        # bias_correction 8, max_grad_norm given 16 (`_new`): timm's Lamb group keys
        _put_u8(call, gp + "bias_correction", (slot[].flags & 8) != 0)
        _put_pair(call, gp + "betas", slot[].fp[0], slot[].fp[1])
        has_betas = True
        _put_f64(call, gp + "eps", slot[].fp[2])
        _put_f64(call, gp + "weight_decay", slot[].fp[3])
        _put_u8(call, gp + "grad_averaging", (slot[].flags & 4) != 0)
        if (slot[].flags & 16) != 0:
            _put_f64(call, gp + "max_grad_norm", slot[].fp[4])
        _put_u8(call, gp + "trust_clip", (slot[].flags & 1) != 0)
        _put_u8(call, gp + "always_adapt", (slot[].flags & 2) != 0)
    elif slot[].kind == OPTIM_ADAFACTOR:
        # fp: [beta2_decay, eps0, eps1, d, weight_decay] (`_new`); flags: maximize
        _put_f64(call, gp + "beta2_decay", slot[].fp[0])
        _put_pair(call, gp + "eps", _eps_word(slot[].eps_none, slot[].fp[1]), slot[].fp[2])  # (None: NaN)
        nesting.as_tuple(gp + "eps", 2)
        _put_f64(call, gp + "d", slot[].fp[3])
        _put_f64(call, gp + "weight_decay", slot[].fp[4])
        _put_u8(call, gp + "maximize", slot[].flags != 0)
    elif slot[].kind != OPTIM_LION:
        _put_u8(call, gp + "maximize", _seq_maximizes(slot))  # lane w661: the step code says it
    var J = len(slot[].sizes) if slot[].kind != OPTIM_ADAFACTOR else len(slot[].ranks)
    var indices = List[Int](capacity=J)
    for i in range(J):  # driver-loop: over the parameter tensors (their indices; lane w667: from the group's `base`)
        indices.append(base + i)
    _put_i64s(call, gp + "params", indices)
    nesting.as_list(gp + "params", J)
    if has_betas:
        nesting.as_tuple(gp + "betas", 2)


def _seq_state_names(slot: _SlotPtr) -> List[String]:
    """Torch's name of each state slot of an element-wise sequence optimizer, "" for a slot torch does not keep
    (sequence/ops.mojo op_opt: p2 is slot 0, p3 slot 1, p4 slot 2; LAMB's two slots its m and v). Lane w655."""
    var kind = slot[].kind
    var names = List[String]()
    if kind == OPTIM_RMSPROP:
        # fp[4] momentum, flags bit 0 centered (`_new`): torch keeps momentum_buffer / grad_avg only then
        names.append(String("momentum_buffer") if slot[].fp[4] > 0.0 else String(""))
        names.append(String("square_avg"))
        names.append(String("grad_avg") if (slot[].flags & 1) != 0 else String(""))
    elif kind == OPTIM_ADAGRAD:
        names.append(String(""))
        names.append(String("sum"))
        names.append(String(""))
    elif kind == OPTIM_LION:
        names.append(String("exp_avg"))
        names.append(String(""))
        names.append(String(""))
    elif kind == OPTIM_ADAMAX:
        names.append(String("exp_avg"))
        names.append(String("exp_inf"))
        names.append(String(""))
    elif kind == OPTIM_ADADELTA:
        # lane w703: op_nno_adadelta's s1 the accumulated squared update, s2 the square average (torch's names)
        names.append(String("acc_delta"))
        names.append(String("square_avg"))
        names.append(String(""))
    else:
        # NAdam and RAdam (three slots) and LAMB (two)
        names.append(String("exp_avg"))
        names.append(String("exp_avg_sq"))
        if kind != OPTIM_LAMB:
            names.append(String(""))
    return names^


def _seq_option_word(kind: Int, i: Int) -> Int:
    """The step word (`fp` index) of stored option i of an element-wise sequence optimizer, -1 for the flag word
    (`_new` stores them in this order: RMSprop alpha eps weight_decay momentum centered; Adagrad lr_decay weight_decay
    initial_accumulator_value eps; Lion betas weight_decay; Adamax betas eps weight_decay; NAdam betas eps
    weight_decay momentum_decay decoupled_weight_decay). Lane w661 (task O)."""
    if kind == OPTIM_RMSPROP:
        return i + 1 if i < 4 else -1
    if kind == OPTIM_ADAGRAD:
        var adagrad: List[Int] = [0, 3, 5, 2]
        return adagrad[i]
    if kind == OPTIM_LION:
        return i if i < 2 else 3
    if kind == OPTIM_RADAM:
        return i if i < 4 else -1  # lane w703: betas eps weight_decay decoupled_weight_decay
    if kind == OPTIM_ADADELTA:
        return i + 1  # lane w703: rho eps weight_decay
    return i if i < 5 else -1


def _seq_options_saved(slot: _SlotPtr, v: _Vals, arr: _Arrays, name: String, gi: Int) raises -> List[Float64]:
    """The options a load takes (lane w661, task O; was lane w655's `_seq_options_agree`, which refused saved options
    that differ): torch's `Optimizer.load_state_dict` REPLACES every group's options with the saved ones (torch 2.11
    torch/optim/optimizer.py `update_group`: `new_group["params"] = group["params"]`, every other key the saved
    group's), so the load takes them: the stored options in their order, then Adafactor's / LAMB's step words, then
    maximize (0 / 1), each the saved value or, when the saved group lacks the key, this optimizer's own. Read and
    checked here, before any state is taken (never loaded half); `_seq_options_take` applies them after the last
    refusal. A saved RMSprop momentum on / off or centered that differs is refused in words: it changes which buffers
    the state holds (momentum_buffer, grad_avg), which torch only creates at a parameter's first step, so torch's own
    next step fails on such a dict too. Once per load: one lookup per option. Lane w667: group gi's saved options."""
    var gp = "param_groups." + String(gi) + "."
    var found = False
    var kind = slot[].kind
    var saved = List[Float64](capacity=len(slot[].options) + 6)
    for i in range(len(slot[].options)):  # small-loop(the stored options: at most six)
        var x = _saved_number(v, arr, gp + slot[].options[i], found)
        saved.append(x if found else slot[].option_values[i])
    # Adafactor's and LAMB's options are their step words (`_seq_group_options` writes them from there)
    var keys = List[String]()
    if kind == OPTIM_ADAFACTOR:
        keys = ["beta2_decay", "eps.0", "eps.1", "d", "weight_decay"]
    elif kind == OPTIM_LAMB:
        keys = ["betas.0", "betas.1", "eps", "weight_decay"]
    for i in range(len(keys)):  # small-loop(at most five step words)
        var y = _saved_number(v, arr, gp + keys[i], found)
        if not found:
            y = _eps_word(slot[].eps_none, slot[].fp[1]) if kind == OPTIM_ADAFACTOR and i == 1 else slot[].fp[i]
        saved.append(y)
    var mine = slot[].flags != 0 if kind == OPTIM_ADAFACTOR else _seq_maximizes(slot)
    var saved_max = v.dict_number(0, gp + "maximize", found)
    saved.append((1.0 if saved_max != 0.0 else 0.0) if found else (1.0 if mine else 0.0))
    # the construction's checks, on the saved values (`_new`)
    if kind == OPTIM_RMSPROP:
        var momentum_changes = (saved[3] > 0.0) != (slot[].option_values[3] > 0.0)
        if momentum_changes or (saved[4] != 0.0) != (slot[].option_values[4] != 0.0):
            raise Error("ValueError: mojolearn.RMSprop.load_state_dict: the saved momentum / centered change which "
                + "buffers the state holds (momentum_buffer, grad_avg); make the optimizer with momentum > 0 and "
                + "centered as saved")
    elif kind == OPTIM_ADAMAX:
        if not (0.0 <= saved[0] < 1.0 and 0.0 <= saved[1] < 1.0):
            raise Error("ValueError: Adamax betas must lie in [0, 1)")
    elif kind == OPTIM_NADAM:
        if not (0.0 <= saved[0] < 1.0 and 0.0 <= saved[1] < 1.0):
            raise Error("ValueError: NAdam betas must lie in [0, 1)")  # (audit lane w676: as Adamax's, torch's check)
        if saved[4] < 0:
            raise Error("ValueError: NAdam momentum_decay must be >= 0")
    elif kind == OPTIM_RADAM:
        if not (0.0 <= saved[0] < 1.0 and 0.0 <= saved[1] < 1.0):
            raise Error("ValueError: RAdam betas must lie in [0, 1)")
    elif kind == OPTIM_ADADELTA:
        if not (0.0 <= saved[0] <= 1.0):
            raise Error("ValueError: Adadelta rho must lie in [0, 1]")
    elif kind == OPTIM_ADAFACTOR:
        if saved[0] > 0 or saved[3] < 1 or saved[4] < 0:
            raise Error("ValueError: Adafactor requires beta2_decay <= 0, d >= 1 and nonnegative lr/weight_decay")
    elif kind == OPTIM_LAMB:
        if not (0.0 <= saved[0] < 1.0 and 0.0 <= saved[1] < 1.0):
            raise Error("ValueError: LAMB betas must lie in [0, 1)")
    return saved^


def _seq_options_take(slot: _SlotPtr, saved: List[Float64]):
    """`_seq_options_saved`'s values into the optimizer (lane w661, task O): the stored options and their step words
    (or the flag word), Adafactor's / LAMB's step words, and maximize (Adafactor's flag; the element-wise kinds'
    step code, `_seq_step_op`: chosen here once, never per step). Once per load."""
    var kind = slot[].kind
    var m = len(slot[].options)
    for i in range(m):  # small-loop(the stored options: at most six)
        slot[].option_values[i] = saved[i]
        var word = _seq_option_word(kind, i)
        if word >= 0:
            slot[].fp[word] = saved[i]
        else:
            slot[].flags = 1 if saved[i] != 0.0 else 0
    var words = 5 if kind == OPTIM_ADAFACTOR else (4 if kind == OPTIM_LAMB else 0)
    for i in range(words):  # small-loop(at most five step words)
        slot[].fp[i] = saved[m + i]
    var maximize = saved[m + words] != 0.0
    if kind == OPTIM_ADAFACTOR:
        _eps_take(slot[], saved[m + 1])
        # Adafactor's ascent flag is its state word W_FLAGS (8; sequence/opt_public.mojo), which its step reads
        slot[].flags = 1 if maximize else 0
        slot[].words[8] = Int64(slot[].flags)
    elif kind != OPTIM_LION and kind != OPTIM_LAMB:
        slot[].step_op = _seq_step_op(maximize, kind)


def _seq_load(slot: _SlotPtr, call: _CallPtr) raises:
    """`load_state_dict(sd)` in torch's layout, as `_seq_state_dict` answers it (lane w655, task O): param_groups[0]'s
    lr and the other saved options (taken, as torch's load: `_seq_options_saved` / `_seq_options_take`, lane w661), then every parameter's step and buffers,
    each checked against its parameter's size before any is taken and placed at the parameter's offset in the flat
    slot (SO_IMPORT); the parameters carry one step here, so a saved state is every parameter's or none (an empty
    "state" is a fresh optimizer: step 0, zero buffers, Adagrad's sum at initial_accumulator_value). A buffer torch
    does not keep for these options (`_seq_state_names` "") is zero. The carried scalars are replayed from the step
    (sequence/ops_impl.mojo `opt_step_impl`: the same bits as carried). Once per call. Lane w667 (task O, hunk
    "groups"): every group's options "param_groups.<g>" and its parameters' entries numbered on across the groups, as
    torch's; the saved groups must match in number; EVERY group is read and checked before any group changes."""
    _need_bound(slot)
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var name = optim_kind_name(slot[].kind)
    var G = _seq_group_count(slot)
    var found = False
    var lrs = List[Float64](capacity=G)
    for gi in range(G):  # driver-loop: over parameter groups (one lookup each)
        lrs.append(v.dict_number(0, "param_groups." + String(gi) + ".lr", found))
        if not found:
            if gi == 0:
                raise Error("KeyError: mojolearn." + name + ".load_state_dict: 'param_groups'")
            raise Error("ValueError: loaded state dict has a different number of parameter groups (" + name
                + " has " + String(G) + ")")
    _ = v.dict_number(0, "param_groups." + String(G) + ".lr", found)
    if found:
        raise Error("ValueError: loaded state dict has a different number of parameter groups (" + name
            + " has " + (String("one") if G == 1 else String(G)) + ")")
    var options = List[List[Float64]](capacity=G)
    var saved = List[List[List[Float32]]](capacity=G)
    var steps = List[Int](capacity=G)
    var base = 0
    for gi in range(G):  # driver-loop: over parameter groups (every check before any change)
        var gs = _seq_group(slot, gi)
        var o = List[Float64]()
        var s = List[List[Float32]]()
        if slot[].kind == OPTIM_ADAFACTOR:
            steps.append(_adafactor_load_read(slot, gs, arr, v, gi, base, o, s))
        else:
            steps.append(_seq_load_read(slot, gs, arr, v, gi, base, name, o, s))
        options.append(o^)
        saved.append(s^)
        base += len(gs[].ranks)
    for gi in range(G):  # driver-loop: over parameter groups (each taken)
        var gs = _seq_group(slot, gi)
        if slot[].kind == OPTIM_ADAFACTOR:
            _half_down(gs, 0, True)  # lane w1065: the host words are the newest from here
            _adafactor_load_apply(gs, lrs[gi], options[gi], saved[gi], steps[gi])
        else:
            _seq_load_apply(gs, lrs[gi], options[gi], saved[gi], steps[gi])


def _live_shape_agrees(slot: _SlotPtr, arr: _Arrays, at: Int, tensor: Int, where: String) raises:
    """A saved buffer given to an optimizer over a model has the shape PyTorch gives parameter `tensor` (a linear
    layer's weight (out, in)), what this optimizer's own state_dict answers; it is laid out as the model stores the
    parameter by `_take_state_buffer`. Another shape is refused in words (lane w703a: PyTorch's was the one refused,
    and a square one was read transposed in silence). A one-axis buffer is taken for a tensor PyTorch lays out as the
    model stores it. Nothing for an optimizer over arrays. Once per saved buffer per load."""
    ref live = slot[].live
    if live.handle == 0 or (arr.rank(at) < 2 and not module_live_relaid(live, tensor)):
        return
    var dims = module_live_torch_dims(live, tensor)
    var same = arr.rank(at) == len(dims)
    if same:
        for axis in range(len(dims)):  # small-loop(a tensor's rank)
            if arr.dim(at, axis) != dims[axis]:
                same = False
    if not same:
        var want = String("(")
        for axis in range(len(dims)):  # small-loop(a tensor's rank; refusal path)
            want += (String(", ") if axis > 0 else String("")) + String(dims[axis])
        raise Error("ValueError: " + where + "the buffer " + arr.name(at) + " has shape " + _shape_text(arr, at)
            + "; its parameter's is " + want + (String(",)") if len(dims) == 1 else String(")")) + ", as PyTorch lays "
            + "it out (a linear layer's weight is (out, in))")


def _seq_load_read(model: _SlotPtr, slot: _SlotPtr, arr: _Arrays, v: _Vals, gi: Int, base: Int, name: String,
                   mut options: List[Float64], mut saved: List[List[Float32]]) raises -> Int:
    """One element-wise sequence group's load, the READ (lane w667: `_seq_load`'s body for one group, its entries
    "state.<base + i>"): its saved options and every parameter's buffers, checked and cast into `saved` (the group's
    flat slots). Answers the step. Nothing of the group changes here. `model` is the optimizer's own slot, which holds
    its model binding (`slot` with one group; lane w703)."""
    var k = len(slot[].slots)
    var n = slot[].n_total
    var J = len(slot[].sizes)
    var found = False
    # lane w661 (task O): the saved options are taken, as torch's load does (was refused when they differed)
    options = _seq_options_saved(slot, v, arr, name, gi)
    var names = _seq_state_names(slot)
    # an empty saved state is a fresh optimizer: Adagrad's sum at the SAVED initial_accumulator_value (option 2)
    var fill = Float32(options[2]) if slot[].kind == OPTIM_ADAGRAD else Float32(0)
    for s in range(k):  # small-loop(the state slots)
        saved.append(List[Float32](length=max(n, 1), fill=fill if s == 1 else Float32(0)))
    var t = 0
    var saved_any = False
    var off = 0
    for i in range(J):  # driver-loop: over the parameter tensors (every check before any change)
        var p = "state." + String(base + i) + "."
        var s_step = v.dict_number(0, p + "step", found)
        if i == 0:
            saved_any = found
            t = Int(s_step) if found else 0
        elif found != saved_any or (found and Int(s_step) != t):
            raise Error("ValueError: mojolearn." + name + ".load_state_dict: every parameter is stepped together "
                + "here: the saved state needs one step for every parameter, or none")
        var size = slot[].sizes[i]
        if saved_any:
            for s in range(k):  # small-loop(the state slots)
                if names[s].byte_length() == 0:
                    continue
                var at = arr.find(p + names[s])
                if at < 0:
                    raise Error("KeyError: mojolearn." + name + ".load_state_dict: state[" + String(base + i)
                        + "] has no '" + names[s] + "'")
                if arr.elements(at) != size:
                    raise Error("ValueError: mojolearn." + name + ".load_state_dict: state[" + String(base + i) + "]['"
                        + names[s] + "'] holds " + String(arr.elements(at)) + " values; its parameter has "
                        + String(size))
                if model[].live.handle != 0:
                    _live_shape_agrees(model, arr, at, base + i, "mojolearn." + name + ".load_state_dict: ")
                var copy = _cast_f32(arr, at, size, "state")
                _take_state_buffer(model, base + i, copy, Int(saved[s].unsafe_ptr()) + 4 * off, size)
        off += size
    return t


def _seq_load_apply(slot: _SlotPtr, lr: Float64, options: List[Float64], mut saved: List[List[Float32]], t: Int) raises:
    """The apply of `_seq_load_read` (after every group's read): the lr and options taken, the saved buffers imported
    into the group's slots (SO_IMPORT) with the carried scalars replayed from the step."""
    _half_down(slot, 0, True)  # lane w1065: the host words are the newest from here
    var k = len(slot[].slots)
    var n = slot[].n_total
    var sc_len = len(slot[].sc)
    var sc_given = False
    var sc_t = 0.0
    var sc = slot[].sc.copy()
    slot[].lr = lr
    _seq_options_take(slot, options)  # lane w661: after the last refusal, before the replay reads them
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
    _ = len(saved)  # (the caller's copies, read through their addresses by SO_IMPORT above, live past it)
    _ = sc^


# ---------------------------------------------------------------- setters, get_params


# TOMBSTONE: `_schedule_device_agrees` and `optim_member_device_set` (old-python-core r2 F13: an optimizer's explicit
# device word kept to refuse an `lr_schedule` constructed with another device; not an experiment) deleted 2026-12-23
# by lane w662 (task O) with the option; code recoverable at 39dcd3ae75 (docs/TOMBSTONES.md "The optimizers'
# lr_schedule option"). A schedule holds its optimizer and has no device of its own.


def _group_lr_set(slot: _SlotPtr, gi: Int, x: Float64):
    """THE ONE SETTER OF A GROUP'S LEARNING RATE (lane w662, task O, hunk "rates"): `opt.lr = x` (`_set` Q_SET_LR) and a
    schedule's step (`_rates`) both write here. The torch trio steps group gi with its `hyper.lr` (an ungrouped one also
    keeps the optimizer-wide `lr` and the construction's `base`, which a later bind applies); a sequence optimizer's
    group gi is stepped with its group slot's `lr` (lane w667; this slot's own with one group: `_seq_step` reads it at
    every step). `set_group_option(g, "lr", x)` writes here too."""
    if _torch(slot[].kind):
        slot[].groups[gi].hyper.lr = x
        if not slot[].grouped:
            slot[].lr = x
            slot[].base.lr = x
    else:
        _seq_group(slot, gi)[].lr = x


def _group_momentum_set(slot: _SlotPtr, gi: Int, x: Float64):
    """A group's momentum word, written by a schedule with cycle_momentum=True (lane w662, task O, hunk "rates"):
    SGD's `momentum`, Adam's and AdamW's `betas[0]` (torch's OneCycleLR / CyclicLR `use_beta1`). The torch trio's step
    reads both from the group's `hyper` at every step (`_fill_step`: `req.hyper = g.hyper`; training/optimizer_public.mojo
    passes them to every launch as scalars, and Adam's bias correction takes beta1 ** t of the step's beta1, as torch's
    `1 - beta1 ** step`), so the written word reaches the next step with no kernel edit. RMSprop's `momentum` (audit
    lane w676; torch's OneCycleLR / CyclicLR cycle it, `"momentum" in optimizer.defaults`): the group slot's step word
    fp[4] (`_seq_step_one` passes it to every step) and its stored option, which state_dict reads; RMSprop carries no
    power of its momentum across steps, so the written word is torch's update."""
    if not _torch(slot[].kind):
        var gs = _seq_group(slot, gi)
        gs[].fp[4] = x
        var i = _seq_option_at(gs, "momentum")
        if i >= 0:
            gs[].option_values[i] = x
        return
    ref h = slot[].groups[gi].hyper
    if slot[].kind == OPTIM_SGD:
        h.momentum = x
        if not slot[].grouped:
            slot[].base.momentum = x
    else:
        h.beta1 = x
        if not slot[].grouped:
            slot[].base.beta1 = x


def _rates(slot: _SlotPtr, call: _CallPtr) raises:
    """The schedule's read / write of this optimizer's groups (training/optim_rates.mojo, query Q_RATES; lane w662,
    task O). READ answers the group count, the momentum word's kind (0 none, 1 'momentum', 2 'betas'[0]), whether a
    cycled momentum is refused for this kind, and each group's [lr, momentum, initial_lr]; WRITE takes each group's lr
    through `_group_lr_set` (its momentum through `_group_momentum_set` when asked, its initial_lr when the word is not
    NaN). Once per schedule construction, load and step; never inside an optimizer step. No allocation: the words and
    the buffer are the schedule's."""
    if call[].params == 0 or call[].param_count < 6:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NN_OPTIM member's rates query takes its six words")
    var words = _F64P(unsafe_from_address=call[].params)
    var kind = slot[].kind
    if kind == OPTIM_PARAM_GROUP or kind == OPTIM_GRAD_SCALER:
        # torch's LRScheduler.__init__ words (torch 2.11 lr_scheduler.py:126)
        raise Error("TypeError: " + optim_kind_name(kind) + " is not an Optimizer")
    var torch = _torch(kind)
    var groups = len(slot[].groups) if torch else _seq_group_count(slot)  # (lane w667; the list's own length, w812)
    if groups < 1:
        # every optimizer has one group from its construction on (`_new`, `_import_saved`); the reads below index it
        raise Error("RuntimeError: mojolearn." + optim_kind_name(kind) + ": the optimizer has no parameter group")
    var buf = _F64P(unsafe_from_address=Int(words[unsafe_offset=RATES_W_ADDRESS]))
    if Int(words[unsafe_offset=RATES_W_OP]) == OPTIM_RATES_WRITE:
        if Int(words[unsafe_offset=RATES_W_GROUPS]) != groups:
            # (the group count changes by add_param_group or a bind of grouped params after the schedule was made;
            # torch refuses it too: its `_update_lr` zips the rates with the groups with strict=True, torch 2.11
            # lr_scheduler.py:296; lane w667)
            raise Error("RuntimeError: mojolearn." + optim_kind_name(kind) + ": the optimizer has " + String(groups)
                + " parameter groups and its schedule was made over " + String(Int(words[unsafe_offset=RATES_W_GROUPS])))
        var momentum = Int(words[unsafe_offset=RATES_W_MOMENTUM])
        if momentum != RATES_MOMENTUM_NONE and not torch and kind != OPTIM_RMSPROP:
            raise Error("RuntimeError: mojolearn core: a cycled momentum written to " + optim_kind_name(kind))
        for gi in range(groups):  # driver-loop: over parameter groups (once per schedule step)
            _group_lr_set(slot, gi, buf[unsafe_offset=gi * RATES_PER_GROUP])
            if momentum != RATES_MOMENTUM_NONE:
                _group_momentum_set(slot, gi, buf[unsafe_offset=gi * RATES_PER_GROUP + 1])
            var initial = buf[unsafe_offset=gi * RATES_PER_GROUP + 2]
            if not _is_nan(initial):
                if torch:
                    slot[].groups[gi].initial_lr = initial
                else:
                    _seq_group(slot, gi)[].initial_lr = initial  # (lane w667: each group's own)
        return
    words[unsafe_offset=RATES_W_GROUPS] = Float64(groups)
    # torch's OneCycleLR / CyclicLR `use_beta1 = "betas" in optimizer.defaults`, else "momentum"; neither: none
    var momentum = RATES_MOMENTUM_NONE
    var refused = False
    if kind == OPTIM_SGD or kind == OPTIM_RMSPROP:
        momentum = RATES_MOMENTUM_SGD
    elif kind != OPTIM_ADAGRAD and kind != OPTIM_ADAFACTOR and kind != OPTIM_ADADELTA:
        momentum = RATES_MOMENTUM_BETA1
    if not torch and kind != OPTIM_RMSPROP:
        # the sequence optimizers' step carries beta1's powers across steps as running products (sequence/ops_impl.mojo
        # `opt_step_impl`: scalars pw1, pw2, mu_prod), so a cycled beta1 would not give torch's bias correction
        # `1 - beta1 ** step`; RAdam's and Adadelta's settings are Sequential.configure's too, which trains with an
        # uncycled momentum: a cycled momentum is refused for them in words (training/schedule_member.mojo). RMSprop's
        # momentum has no power carried (audit lane w676: was refused with the others): served (`_group_momentum_set`)
        refused = momentum != RATES_MOMENTUM_NONE
    words[unsafe_offset=RATES_W_MOMENTUM] = Float64(momentum)
    words[unsafe_offset=RATES_W_REFUSED] = 1.0 if refused else 0.0
    if groups > Int(words[unsafe_offset=RATES_W_CAPACITY]):
        return  # the caller sizes its buffer to the count and asks again
    for gi in range(groups):  # driver-loop: over parameter groups (once per schedule read)
        var gs = slot if torch else _seq_group(slot, gi)  # (lane w667: a sequence group's own words)
        var lr = gs[].lr
        var m = 0.0
        var initial = gs[].initial_lr
        if torch:
            ref h = slot[].groups[gi].hyper
            lr = h.lr
            m = h.momentum if kind == OPTIM_SGD else h.beta1
            initial = slot[].groups[gi].initial_lr
        elif kind == OPTIM_RMSPROP:
            m = gs[].fp[4]
        elif momentum == RATES_MOMENTUM_BETA1 and len(gs[].fp) > 0:
            m = gs[].fp[0]
        buf[unsafe_offset=gi * RATES_PER_GROUP] = lr
        buf[unsafe_offset=gi * RATES_PER_GROUP + 1] = m
        buf[unsafe_offset=gi * RATES_PER_GROUP + 2] = initial


def _set(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = _Vals(call[].values, call[].value_count)
    if query == Q_SET_LR:
        # `opt.lr = x` (read at every step, as Python's), through the one setter (lane w662): one group's rate; with
        # several groups refused (audit lane w676)
        var x = v.real(0, "lr")
        if (_torch(slot[].kind) and len(slot[].groups) > 1) or len(slot[].seq_groups) > 1:
            # audit lane w676: was `slot[].lr = x`, a word no step of a grouped optimizer reads (each group steps
            # with its own rate): a setter accepted and ignored. Refused in words naming torch's form
            raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ": this optimizer has parameter "
                + "groups, each with its own lr; set a group's rate with set_group_option(group, 'lr', value) (PyTorch's "
                + "optimizer.param_groups[group]['lr'] = value)")
        _group_lr_set(slot, 0, x)
        return
    # TOMBSTONE: Q_SET_SCHEDULE (`opt.lr_schedule = schedule | None`) deleted 2026-12-23 by lane w662 (task O); code
    # recoverable at 39dcd3ae75. The query is refused below as an unknown setter.
    if query == Q_SET_T:
        var t = v.integer(0, "t")
        if (_torch(slot[].kind) and len(slot[].groups) > 1) or len(slot[].seq_groups) > 1:
            # audit lane w676: was group 0's count only, the other groups' left as they were (a setter that did part of
            # what it says); each group of a grouped optimizer keeps its own step count (state_dict's 'step')
            raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + ": this optimizer has parameter "
                + "groups, each with its own step count; restore them with load_state_dict")
        if _torch(slot[].kind):
            slot[].groups[0].t = t
        else:
            _seq_group(slot, 0)[].words[0] = Int64(t)  # (lane w667: group 0's, as the torch trio's)
        return
    if query == Q_SET_FLAGS:
        # `opt.flags = value` (LAMB; Python's `flags = _word(8)` property: int(value) into state word 8, read by the
        # next step: bindings/sequence_optimizer_native_door.mojo seq_word_set)
        if slot[].kind != OPTIM_LAMB:
            raise Error("AttributeError: '" + optim_kind_name(slot[].kind) + "' object has no attribute 'flags'")
        var flags = Int64(v.integer(0, "flags"))
        for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (lane w667; one: as before)
            _seq_group(slot, gi)[].words[8] = flags
        return
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NN_OPTIM has no setter " + String(query))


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
        if which == 1 and slot[].kind == OPTIM_SGD:
            # torch's SGD starts a buffer as the gradient only while the state has none (torch 2.11 sgd.py
            # `_single_tensor_sgd`): every tensor's buffer is the assigned one now
            for j in range(slot[].groups[0].count):  # driver-loop: over the group's tensors (once per assignment)
                slot[].groups[0].init[j] = 1
        slot[].groups[0].pristine = False
        return
    if len(slot[].seq_groups) > 0:
        # lane w667: as the torch trio's grouped refusal above (this setter writes one flat state)
        raise Error("ValueError: an optimizer with parameter groups gives its state through state_dict()")
    if slot[].kind == OPTIM_ADAFACTOR:
        # lane core10 (api-fix FOR core10 1; api-parity2-a row 54, the old Adafactor `state` setter): the factored state
        # by the names `state` answers (`_seq_state_items`): "<i>.row_var" / "<i>.col_var" for a matrix parameter,
        # "<i>.variance" for a vector, each cast once to float32 into its slot; a missing or mis-sized one refused in
        # the old words. Words 4 / 5 / 6 as the slots below. Once per assignment, over the parameter tensors
        _half_down(slot, 0, True)  # lane w1065: the host words are the newest from here
        for i in range(len(slot[].ranks)):  # driver-loop: over the parameter tensors (once per assignment)
            var names = _adafactor_names(slot, slot, i, i)
            for k in range(len(names)):  # small-loop(one parameter's one or two factors)
                var at = arr.find(String(i) + "." + names[k])
                var n = len(slot[].slots[2 * i + k])
                if at < 0 or arr.elements(at) != n:
                    raise Error("ValueError: Adafactor state does not match the parameters")
                var copy = _cast_f32(arr, at, n, "state")
                swap(slot[].slots[2 * i + k], copy)
        slot[].words[4] = 1
        slot[].words[5] = 1
        slot[].words[6] = 0
        return
    _half_down(slot, 0, True)  # lane w1065: the host words are the newest from here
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
        _live_state_down(slot)  # lane w703: a bound optimizer's state from its block, every group's, one read
        for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (lane w667; one: as before)
            var gs = _seq_group(slot, gi)
            _seq_sync(gs)
            _append_f32(words, gs[].sc)
            for k in range(len(gs[].fp)):  # small-loop(the element-wise scalars)
                _f64_words(words, gs[].fp[k])
            for k in range(len(gs[].slots)):  # driver-loop: over the state buffers (Adafactor: two per tensor)
                _append_f32(words, gs[].slots[k])
    slot[].export_f32 = words^


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= B_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NN_OPTIM member has " + String(B_COUNT) + " blocks")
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
    # lane w667: a sequence optimizer's group 0 (this slot with one group) answers the per-group words below
    var s0 = slot if torch else _seq_group(slot, 0)
    if block == B_T:
        slot[].w_i64[0] = Int64(slot[].groups[0].t if torch and len(slot[].groups) > 0 else Int(s0[].words[0]))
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
        var resident = (slot[].groups[0].handle >= 0) if torch and len(slot[].groups) > 0 else (s0[].words[2] >= 0)
        slot[].w_u8[0] = UInt8(1) if resident else UInt8(0)
        call[].dst = MemberMatrix(Int(slot[].w_u8.unsafe_ptr()), 1, 1, MEMBER_U8)
    elif block == B_N_TOTAL:
        slot[].w_i64[0] = Int64(slot[].groups[0].n_total if torch and len(slot[].groups) > 0 else s0[].n_total)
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
            if len(slot[].seq_groups) > 0:
                # lane w667: as the torch trio's grouped refusal above (AttributeError: the digest walk's "absent")
                raise Error("AttributeError: an optimizer with parameter groups gives its state through state_dict()")
            _live_state_down(slot)  # lane w605: a bound optimizer's state from its block (one read)
            _seq_sync(slot)
            if k >= len(slot[].slots):
                raise Error("AttributeError: this optimizer keeps " + String(len(slot[].slots)) + " state buffers")
            call[].dst = MemberMatrix(Int(slot[].slots[k].unsafe_ptr()), 1, len(slot[].slots[k]), MEMBER_F32)
    elif block == B_INIT:
        _need_bound(slot)
        if not torch:
            # lane w667 (audit of a defect found here): the sequence optimizers keep no init words; was a read of
            # `groups[0]` of a slot with no torch group (an out-of-range index)
            raise Error("AttributeError: '" + optim_kind_name(slot[].kind) + "' object has no attribute "
                + "'buf_initialized'")
        ref g = slot[].groups[0]
        call[].dst = MemberMatrix(Int(g.init.unsafe_ptr()), 1, g.count, MEMBER_I32)
    elif block == B_FLAGS:
        slot[].w_i64[0] = s0[].words[8]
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
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an NN_OPTIM member has no block " + String(block))
    call[].block = block
    call[].out_cols = B_COUNT


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
#   an optimizer   part 0 float64 the head [bound, grouped, the group count G, lr, initial_lr, lr_used, total_norm, clip_coef,
#                  packed, joined, base (11 words), defaults (11 words), seq_defaults], then five parts a group:
#                  its words, and four float32 parts of its state. Words, SGD / Adam / AdamW: [first, count, n_total, t,
#                  hyper (11), betas_given, initial_lr, the ranks, the extents, the init words], state m, v,
#                  max_exp_avg_sq, nothing. Words, a sequence optimizer: [first, count, n_total, words 0, 1 and 8, lr,
#                  initial_lr, flags, maximize, the step words, the stored options, the ranks, the extents], state the
#                  carried scalars, then its buffers (Adafactor: every tensor's rows, every tensor's columns, nothing)
#   a GradScaler   part 0 float64 [scale, growth_factor, backoff_factor, growth_interval, growth tracker]
# A ParamGroup is its settings. An optimizer over arrays is bound at the load by the saved shapes: every step hands the
# parameters over, so nothing is given again; one over a model binds to the model saved with it. A connection to a
# Coordinator (join) is the one thing no file holds: the loaded optimizer says so once, as a warning of its load.

comptime _SAVED_HEAD = 32  # the head without seq_defaults
comptime _SAVED_GROUP = 5  # the parts of one group


def _hyper_words(mut words: List[Float64], h: OptHyper):
    var eleven: List[Float64] = [Float64(h.kind), Float64(h.nesterov), 1.0 if h.maximize else 0.0, h.lr, h.beta1,
                                 h.beta2, h.eps, h.weight_decay, h.momentum, h.dampening, h.max_norm]
    words.extend(eleven^)


def _hyper_from(words: List[Float64], at: Int, kind: Int) -> OptHyper:
    """`_hyper_words` read back; the kind is the optimizer's own, never the file's."""
    return OptHyper(kind, 1 if words[at + 1] != 0.0 else 0, words[at + 2] != 0.0, words[at + 3], words[at + 4],
                    words[at + 5], words[at + 6], words[at + 7], words[at + 8], words[at + 9], words[at + 10])


def _saved_int(words: List[Float64], at: Int, owner: String) raises -> Int:
    """A saved count: a whole number of 0 .. 2^53 (NaN and every other value are refused)."""
    if at >= len(words) or not (words[at] >= 0.0 and words[at] <= 9007199254740992.0) or (
            Float64(Int(words[at])) != words[at]):
        raise saved_damaged(owner, "word " + String(at) + " is no count")
    return Int(words[at])


def _export_saved(slot: _SlotPtr, call: _CallPtr) raises:
    """The saved parts of an optimizer or a GradScaler (section note). The state comes down from its device once, at
    part 0."""
    var kind = slot[].kind
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 0 if kind == OPTIM_PARAM_GROUP else 1
        if slot[].rejoin:
            var say: List[String] = [String("mojolearn.") + optim_kind_name(kind) + ": it was saved while it was "
                + "joined to a Coordinator, and a connection is not saved: call join(address, ranks, world_size) again "
                + "before step_all_reduce, which until then averages the gradients of this process alone"]
            slot[].saved_say = saved_texts(say)
            call[].dst = saved_row_u8(slot[].saved_say)
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].saved64 = List[List[Float64]]()
        slot[].saved32 = List[List[Float32]]()
        slot[].saved_say = List[UInt8]()
        slot[].rejoin = False
        return
    var part = saved_part(call[])
    if kind == OPTIM_GRAD_SCALER:
        ref s = slot[].scaler
        var five: List[Float64] = [amp_scaler_scale_value(s), Float64(s.growth_factor), Float64(s.backoff_factor),
                                   Float64(s.growth_interval), Float64(amp_scaler_tracker(s))]
        slot[].saved64 = List[List[Float64]]()
        slot[].saved64.append(five^)
        call[].dst = walk_row_f64(slot[].saved64[0])
        call[].out_cols = 1
        return
    var torch = _torch(kind)
    var G = 0
    if slot[].bound:
        G = len(slot[].groups) if torch else _seq_group_count(slot)
    call[].out_cols = 1 + _SAVED_GROUP * G
    if part >= call[].out_cols or (part > 0 and len(slot[].saved64) == 0):
        raise saved_part_refused(optim_kind_name(kind), part, call[].out_cols)
    if part == 0:
        if torch and _params_resident(slot):
            raise Error("ValueError: mojolearn." + optim_kind_name(kind) + ": the parameters live on the device "
                + "(params_to_device) and the caller's arrays are behind them; call params_to_host() before saving")
        _live_state_down(slot)
        for gi in range(G):  # driver-loop: over parameter groups (one read each)
            if torch:
                _download_moments(slot, gi)
                slot[].groups[gi].pristine = False
            else:
                _seq_sync(_seq_group(slot, gi))
        var grouped = slot[].grouped if torch else len(slot[].seq_groups) > 0
        # an unbound SGD / Adam / AdamW has no group part: its one group's initial_lr goes in the head (lane w812)
        var initial = slot[].groups[0].initial_lr if torch and G == 0 else slot[].initial_lr
        var head: List[Float64] = [1.0 if slot[].bound else 0.0, 1.0 if grouped else 0.0, Float64(G), slot[].lr,
                                   initial, slot[].lr_used, slot[].total_norm, slot[].clip_coef,
                                   Float64(slot[].packed), 1.0 if slot[].worker.joined else 0.0]
        _hyper_words(head, slot[].base)
        _hyper_words(head, slot[].defaults)
        head.extend(slot[].seq_defaults.copy())
        slot[].saved64 = List[List[Float64]]()
        slot[].saved64.append(head^)
        call[].dst = walk_row_f64(slot[].saved64[0])
        return
    var gi = (part - 1) // _SAVED_GROUP
    var k = (part - 1) % _SAVED_GROUP
    if k == 0:
        var words = _torch_group_words(slot[].groups[gi]) if torch else _seq_group_words(slot, gi)
        swap(slot[].saved64[0], words)
        call[].dst = walk_row_f64(slot[].saved64[0])
    elif torch:
        ref g = slot[].groups[gi]
        if k == 1:
            call[].dst = walk_row_f32(g.m)
        elif k == 2:
            call[].dst = walk_row_f32(g.v)
        elif k == 3:
            call[].dst = walk_row_f32(g.vmax)
        else:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_F32)
    else:
        var gs = _seq_group(slot, gi)
        if k == 1:
            call[].dst = walk_row_f32(gs[].sc)
        elif kind != OPTIM_ADAFACTOR:
            call[].dst = walk_row_f32(gs[].slots[k - 2]) if k - 2 < len(gs[].slots) else (
                MemberMatrix(0, 0, 0, MEMBER_F32))
        else:
            var joined = List[Float32]()
            for i in range(len(gs[].ranks) if k < 4 else 0):  # driver-loop: over the group's tensors (once per save)
                joined.extend(gs[].slots[2 * i + k - 2].copy())
            slot[].saved32 = List[List[Float32]]()
            slot[].saved32.append(joined^)
            call[].dst = walk_row_f32(slot[].saved32[0])


def _torch_group_words(g: TorchGroup) -> List[Float64]:
    var words: List[Float64] = [Float64(g.first), Float64(g.count), Float64(g.n_total), Float64(g.t)]
    _hyper_words(words, g.hyper)
    words.append(1.0 if g.betas_given else 0.0)
    words.append(g.initial_lr)
    for i in range(g.count):  # small-loop(the group's tensors)
        words.append(Float64(g.ranks[i]))
    for i in range(len(g.shapes)):  # small-loop(the tensors' extents)
        words.append(Float64(g.shapes[i]))
    for i in range(g.count):  # small-loop(the group's tensors)
        words.append(Float64(Int(g.init[i])))
    return words^


def _seq_group_words(slot: _SlotPtr, gi: Int) -> List[Float64]:
    var gs = _seq_group(slot, gi)
    var words: List[Float64] = [Float64(_live_group_first(slot, gi)), Float64(len(gs[].ranks)), Float64(gs[].n_total),
                                Float64(Int(gs[].words[0])), Float64(Int(gs[].words[1])), Float64(Int(gs[].words[8])),
                                gs[].lr, gs[].initial_lr, Float64(gs[].flags), 1.0 if _seq_maximizes(gs) else 0.0]
    words.extend(gs[].fp.copy())
    if gs[].kind == OPTIM_ADAFACTOR:
        words[11] = _eps_word(gs[].eps_none, gs[].fp[1])  # (10 + its step word 1; read back by `_eps_take`)
    words.extend(gs[].option_values.copy())
    for i in range(len(gs[].ranks)):  # small-loop(the group's tensors)
        words.append(Float64(gs[].ranks[i]))
    for i in range(len(gs[].shapes)):  # small-loop(the tensors' extents)
        words.append(Float64(gs[].shapes[i]))
    return words^


struct _SavedShapes(Movable):
    """The tensors of one saved group: where they begin, their sizes, ranks and extents."""
    var first: Int
    var total: Int
    var sizes: List[Int]
    var ranks: List[Int]
    var shapes: List[Int]
    var end: Int  # the word after them

    def __init__(out self, words: List[Float64], at: Int, owner: String) raises:
        """The words of a group whose ranks begin at `at`; every count is held to the words there are."""
        self.first = _saved_int(words, 0, owner)
        var count = _saved_int(words, 1, owner)
        self.total = 0
        self.sizes = List[Int]()
        self.ranks = List[Int]()
        self.shapes = List[Int]()
        self.end = at + count
        if count < 1 or count > len(words) - at:
            raise saved_damaged(owner, "a group has no tensor, or more than its words")
        for i in range(count):  # small-loop(the group's tensors)
            var rank = _saved_int(words, at + i, owner)
            if rank > 64:
                raise saved_damaged(owner, "a tensor has " + String(rank) + " axes")
            var n = 1
            for _ in range(rank):  # small-loop(a tensor's rank)
                var e = _saved_int(words, self.end, owner)
                if e < 1 or n > 2147483647 // e:
                    raise saved_damaged(owner, "a tensor has no size")
                n *= e
                self.shapes.append(e)
                self.end += 1
            self.ranks.append(rank)
            self.sizes.append(n)
            self.total += n
        if self.total != _saved_int(words, 2, owner) or self.total > 2147483647:
            raise saved_damaged(owner, "a group's tensors do not add up")

    def are(self, ranks: List[Int], shapes: List[Int]) -> Bool:
        """Whether these are the tensors of a registry (its ranks and extents)."""
        var same = len(ranks) == len(self.ranks) and len(shapes) == len(self.shapes)
        for i in range(len(ranks) if same else 0):  # small-loop(the group's tensors)
            same = same and ranks[i] == self.ranks[i]
        for i in range(len(shapes) if same else 0):  # small-loop(the tensors' extents)
            same = same and shapes[i] == self.shapes[i]
        return same


def _import_saved(slot: _SlotPtr, call: _CallPtr, part: Int) raises:
    """The saved parts into the optimizer the load made from its settings (section note): kept as they come, checked and
    taken with the last. Once per load."""
    var owner = optim_kind_name(slot[].kind)
    if slot[].kind == OPTIM_PARAM_GROUP:
        raise saved_damaged(owner, "it holds nothing beside its settings")
    if part == 0:
        slot[].saved64 = List[List[Float64]]()
        slot[].saved32 = List[List[Float32]]()
    if part == 0 or (part - 1) % _SAVED_GROUP == 0:
        slot[].saved64.append(walk_take_f64(call[].x, owner, "words"))
    else:
        slot[].saved32.append(walk_take_f32(call[].x, owner, "state"))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var words = List[List[Float64]]()
    var state = List[List[Float32]]()
    swap(words, slot[].saved64)
    swap(state, slot[].saved32)
    if len(words) == 0:
        raise saved_damaged(owner, "it has no words")
    if slot[].kind == OPTIM_GRAD_SCALER:
        if len(words[0]) != 5:
            raise saved_damaged(owner, "its words are " + String(len(words[0])))
        for i in range(5):  # small-loop(the five words)
            if not isfinite(words[0][i]):
                raise saved_damaged(owner, "a word is not finite")
        amp_scaler_load(slot[].scaler, words[0][0], words[0][1], words[0][2], words[0][3], words[0][4])
        return
    var torch = _torch(slot[].kind)
    if len(words[0]) != _SAVED_HEAD + len(slot[].seq_defaults):
        raise saved_damaged(owner, "its head is " + String(len(words[0])) + " words")
    var bound = words[0][0] != 0.0
    var G = _saved_int(words[0], 2, owner)
    if len(words) != 1 + G or len(state) != (_SAVED_GROUP - 1) * G or bound != (G > 0):
        raise saved_damaged(owner, "it has not the parts of its " + String(G) + " groups")
    var grouped = words[0][1] != 0.0
    if G > 1 and not grouped:
        raise saved_damaged(owner, "it has several groups and says it has one")
    var over_model = slot[].live.handle != 0
    if over_model and G > 0:
        # the model saved with it, whose tensors the groups must be (`_put_group`)
        if not _live_bind(slot, call):
            raise saved_damaged(owner, "the model it steps has no parameters")
        if (len(slot[].groups) if torch else _seq_group_count(slot)) != G:
            raise saved_damaged(owner, "its model has another number of parameter groups")
    else:
        if slot[].bound:
            _close(slot)
            slot[].bound = False
        slot[].groups = List[TorchGroup]()
        if torch and G == 0:
            # never bound: its one group is the construction's options (`_new`), which its rate, momentum and
            # initial_lr are read and written on before any bind (`_rates`); the words are put below (lane w812)
            slot[].groups.append(TorchGroup())
    slot[].lr = words[0][3]
    slot[].initial_lr = words[0][4]
    slot[].lr_used = words[0][5]
    slot[].total_norm = words[0][6]
    slot[].clip_coef = words[0][7]
    slot[].packed = -1 if not (words[0][8] >= 0.0) else _saved_int(words[0], 8, owner)
    slot[].rejoin = words[0][9] != 0.0
    slot[].base = _hyper_from(words[0], 10, slot[].base.kind)
    slot[].defaults = _hyper_from(words[0], 21, slot[].defaults.kind)
    for i in range(len(slot[].seq_defaults)):  # small-loop(the construction's options)
        if i != 1 and i != 2:  # (the flags and the step code are the construction's: codes, never a file's)
            slot[].seq_defaults[i] = words[0][_SAVED_HEAD + i]
    var at = 0
    for gi in range(G):  # driver-loop: over parameter groups (each made and its state put, once per load)
        var four = List[List[Float32]]()
        for k in range(_SAVED_GROUP - 1):  # small-loop(a group's state parts)
            four.append(List[Float32]())
            swap(four[k], state[gi * (_SAVED_GROUP - 1) + k])
        if torch:
            at = _torch_put_group(slot, gi, at, words[1 + gi], four, over_model)
        else:
            at = _seq_put_group(slot, gi, at, words[1 + gi], four, over_model, grouped)
    if G == 0:
        if torch:
            slot[].groups[0].hyper = slot[].base
            slot[].groups[0].initial_lr = slot[].initial_lr
        return
    if torch and not over_model:
        slot[].grouped = grouped
    slot[].bound = True
    if over_model:
        if at != slot[].live.count:
            raise saved_damaged(owner, "its groups are not its model's tensors")
        slot[].live.host_newer = True  # the block takes the loaded state before the next step (`_live_ready`)


def _torch_put_group(slot: _SlotPtr, gi: Int, at: Int, words: List[Float64], mut state: List[List[Float32]],
                     over_model: Bool) raises -> Int:
    """Saved group `gi` of SGD / Adam / AdamW, its tensors from `at`: made (over a model: bound already, and compared),
    its options, step count and moments put. Answers where the next group's tensors begin."""
    var owner = optim_kind_name(slot[].kind)
    var shapes = _SavedShapes(words, 17, owner)
    var count = len(shapes.ranks)
    var n = shapes.total
    if shapes.first != at or shapes.end + count != len(words):
        raise saved_damaged(owner, "group " + String(gi) + " is not of its words")
    if len(state[0]) != n or len(state[1]) != n or (len(state[2]) != 0 and len(state[2]) != n) or len(state[3]) != 0:
        raise saved_damaged(owner, "the moments of group " + String(gi) + " are not of its tensors")
    if not over_model:
        var fresh = TorchGroup()
        fresh.first = at
        fresh.count = count
        fresh.hyper = slot[].base
        fresh.ranks = shapes.ranks.copy()
        fresh.shapes = shapes.shapes.copy()
        for i in range(count):  # small-loop(the group's tensors)
            fresh.nbytes.append(4 * shapes.sizes[i])
        _registry_made(fresh)
        slot[].groups.append(fresh^)
    ref g = slot[].groups[gi]
    if g.first != at or not shapes.are(g.ranks, g.shapes):
        raise saved_damaged(owner, "group " + String(gi) + " is not of its model's tensors")
    g.t = _saved_int(words, 3, owner)
    g.hyper = _hyper_from(words, 4, g.hyper.kind)
    g.betas_given = words[15] != 0.0
    g.initial_lr = words[16]
    for i in range(count):  # small-loop(the group's tensors)
        g.init[i] = Int32(1 if words[shapes.end + i] != 0.0 else 0)
    swap(g.m, state[0])
    swap(g.v, state[1])
    swap(g.vmax, state[2])
    g.pristine = False
    g.host_fresh = True
    return at + count


def _seq_put_group(slot: _SlotPtr, gi: Int, at: Int, words: List[Float64], mut state: List[List[Float32]],
                   over_model: Bool, grouped: Bool) raises -> Int:
    """`_torch_put_group` for a sequence optimizer: its group slot made over the defaults (one group: this slot itself),
    its options put before its registry, whose device words they decide, then its state words and buffers."""
    var kind = slot[].kind
    var owner = optim_kind_name(kind)
    var nf = len(slot[].fp)
    var no = len(slot[].option_values)
    var shapes = _SavedShapes(words, 10 + nf + no, owner)
    var count = len(shapes.ranks)
    var adafactor = kind == OPTIM_ADAFACTOR
    var whole = shapes.first == at and shapes.end == len(words)
    if adafactor:
        var rows = 0
        var cols = 0
        var s = 0
        for i in range(count):  # small-loop(the group's tensors)
            if not whole:
                break
            var factors = af_shape_words(shapes.shapes, s, shapes.ranks[i])
            rows += factors[0]
            cols += af_col_floats(factors[1])
            s += shapes.ranks[i]
        whole = whole and len(state[1]) == rows and len(state[2]) == cols and len(state[3]) == 0
    else:
        var k = 2 if kind == OPTIM_LAMB else 3
        whole = whole and len(state[0]) == k and len(state[1]) == shapes.total and len(state[2]) == shapes.total and (
            len(state[3]) == (shapes.total if k == 3 else 0))
    if not whole:
        raise saved_damaged(owner, "the state of group " + String(gi) + " is not of its tensors")
    if grouped and not over_model:
        var made = _seq_group_new(slot)
        var h = _STORE.mint(made^)
        slot[].seq_groups.append(h)
        slot[].seq_groups_at.append(_STORE.lookup(h))
        if gi == 0:
            slot[].seq_bounds = [0]
        slot[].seq_bounds.append(at + count)
    var gs = _seq_group(slot, gi)
    var flags = _saved_int(words, 8, owner)
    if flags > 31:
        raise saved_damaged(owner, "its flags are " + String(flags))
    gs[].lr = words[6]
    gs[].initial_lr = words[7]
    gs[].flags = flags
    for i in range(nf):  # small-loop(at most six step words)
        gs[].fp[i] = words[10 + i]
    if adafactor:
        _eps_take(gs[], words[11])
    for i in range(no):  # small-loop(at most six stored options)
        gs[].option_values[i] = words[10 + nf + i]
    if not adafactor and kind != OPTIM_LION and kind != OPTIM_LAMB:
        gs[].step_op = _seq_step_op(words[9] != 0.0, kind)
    if not over_model:
        gs[].sizes = shapes.sizes.copy()
        gs[].ranks = shapes.ranks.copy()
        gs[].shapes = shapes.shapes.copy()
        _seq_bind_made(gs, count)
    elif not shapes.are(gs[].ranks, gs[].shapes):
        raise saved_damaged(owner, "group " + String(gi) + " is not of its model's tensors")
    if adafactor:
        var row_at = 0
        var col_at = 0
        for i in range(count):  # driver-loop: over the group's tensors (their factors, once per load)
            for e in range(len(gs[].slots[2 * i])):  # small-loop(one tensor's rows, once per load)
                gs[].slots[2 * i][e] = state[1][row_at + e]
            for e in range(len(gs[].slots[2 * i + 1])):  # small-loop(one tensor's columns, once per load)
                gs[].slots[2 * i + 1][e] = state[2][col_at + e]
            row_at += len(gs[].slots[2 * i])
            col_at += len(gs[].slots[2 * i + 1])
    else:
        swap(gs[].sc, state[0])
        for k in range(len(gs[].slots)):  # small-loop(two or three state buffers)
            swap(gs[].slots[k], state[1 + k])
    gs[].words[0] = Int64(_saved_int(words, 3, owner))
    gs[].words[1] = Int64(_saved_int(words, 4, owner))
    gs[].words[8] = Int64(_saved_int(words, 5, owner))
    # the host words are the state, no device holds one yet (as `_set_state` leaves them)
    gs[].words[4] = 1
    gs[].words[5] = 1
    gs[].words[6] = 0
    return at + count


# ---------------------------------------------------------------- param_device (lane parity-nn2)


def _put_tensor_id(call: _CallPtr, var name: String, id: Int) raises:
    """A tensor id output (C55 kind "tensor"): into dst 0 (int64, or float64 as Python's int read as a double), else
    a rank-0 int64 RESULT field (sequence/nn_graph_layer_member.mojo `nn_put_id`'s form, the one form)."""
    if call[].dsts != 0 and call[].dst_count > 0:
        var at = _IP(unsafe_from_address=call[].dsts)[unsafe_offset=0]
        if at != 0:
            var dtype = (Int(_I64P(unsafe_from_address=call[].dst_dtypes)[unsafe_offset=0]) & MEMBER_DTYPE_MASK
                         if call[].dst_dtypes != 0 else MEMBER_I64)
            if dtype == MEMBER_I64:
                _I64P(unsafe_from_address=at)[unsafe_offset=0] = Int64(id)
                return
            if dtype == MEMBER_F64:
                _F64P(unsafe_from_address=at)[unsafe_offset=0] = Float64(id)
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


@always_inline
def _device_first(arr: _Arrays) -> Bool:
    """The call's arrays are the caller's CUDA / ROCm tensors (the first one's word: a mix is refused where the arrays are
    read, `_device_block` and `_refuse_mixed`)."""
    return arr.count > 0 and arr.dtypes != 0 and arr.on_device(0)


def _scaler_unscale_device(slot: _SlotPtr) raises -> Bool:
    """The gradients in the scaler's kept address / count lists, device addresses (`_scaler_grads` over a
    `_device_block`), times 1 / scale in place on the device: True when a word was not finite. One table call
    (SO_UNSCALE: one launch a tensor) and one word read back for all of them, which decides on the host whether the
    optimizer steps, as PyTorch's GradScaler reads found_inf; a host gradient's flag is made on the host. The scaler's own
    kept request lists are refilled in place."""
    var J = len(slot[].gs_grads)
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].p.append(J)
    for j in range(J):  # driver-loop: over the gradient tensors (their addresses and sizes)
        slot[].a.append(slot[].gs_grads[j])
        slot[].p.append(slot[].gs_counts[j])
    var answer = List[Float32](length=1, fill=Float32(0.0))
    slot[].a.append(Int(answer.unsafe_ptr()))
    slot[].f.append(Float64(amp_scaler_inv_scale(slot[].scaler)))
    _ = _table(_seq_table(), slot, SO_UNSCALE)
    return answer[0] != Float32(0.0)


def _scaler_begin_device(slot: _SlotPtr, opt: _SlotPtr, handle: Int, arr: _Arrays, J: Int) raises -> Bool:
    """`amp_scaler_step_begin` for an optimizer whose parameters and gradients are the caller's device tensors (lane
    w703b): torch's refusal before any word is written, the gradients unscaled where they lie unless unscale_ did it (or
    the scaler is disabled: they are only read), and whether the optimizer steps. The optimizer's own step then admits
    the block as `step` does."""
    var stage = amp_scaler_device_begin(slot[].scaler, handle)
    if stage != 1:
        return stage != 3
    var lent = _DeviceBlock()
    # (lane w703c: after params_to_device the parameter arrays may be host ones: the optimizer steps its own copies)
    _scaler_grads(slot, _device_block(opt, arr, arr.count, lent, J if _params_resident(opt) else 0), J,
                  "GradScaler.step")
    var found = _scaler_unscale_device(slot)
    _ = len(lent.ptrs)  # read through the block above (AGENTS.md part 6)
    _ = len(lent.words)
    amp_scaler_unscaled(slot[].scaler, handle, found)
    return not found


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
        if _device_first(arr):
            # lane w703b: device gradients, any optimizer's (over a model or over arrays), unscaled where they lie
            var enabled = slot[].scaler.enabled
            var lent = _DeviceBlock()
            _scaler_grads(slot, _device_block(o[1], arr, arr.count if enabled else 0, lent), 0, "GradScaler.unscale_")
            _ = len(lent.ptrs)  # read through the block above (AGENTS.md part 6)
            _ = len(lent.words)
            if amp_scaler_unscale_begin(slot[].scaler, o[0]):
                var found = _scaler_unscale_device(slot)
                amp_scaler_unscaled(slot[].scaler, o[0], found)
            return
        _scaler_grads(slot, arr, 0, "GradScaler.unscale_")
        amp_scaler_unscale(slot[].scaler, o[0], slot[].gs_grads, slot[].gs_counts)
        return
    if query == Q_GS_STEP:
        # step(optimizer, params, grads, max_norm=None): the array block is the optimizer's step block (its held
        # params, then the grads), the finals its step's [max_norm] then the optimizer
        var o = _scaler_optimizer(v, 1)
        var opt = o[1]
        var J = _param_count(opt)  # lane w703: every group's tensors (a grouped sequence optimizer's read 0 here)
        if opt[].live.handle != 0:
            # lane w600 (S1), w600a: an optimizer constructed over a Sequential: the block holds the model's gradient
            # vector only (the adapter keeps no params); lane w605: its step where the parameters live
            _live_scaler_step(slot, opt, o[0], call)
            return
        if arr.count != 2 * J:
            raise Error("ValueError: GradScaler.step: " + String(arr.count - J) + " gradients for " + String(J)
                        + " parameter tensors")
        var steps: Bool
        # where the gradients are decides (lane w703c); device parameters with host gradients are refused there, before
        # a gradient is written, unless the optimizer steps its own copies (params_to_device)
        if J > 0 and (arr.on_device(J) or (arr.on_device(0) and not _params_resident(opt))):
            # lane w703b: the caller's CUDA / ROCm tensors: unscaled where they lie, then the optimizer's own step on them
            steps = _scaler_begin_device(slot, opt, o[0], arr, J)
        else:
            _scaler_grads(slot, arr, J, "GradScaler.step")
            steps = amp_scaler_step_begin(slot[].scaler, o[0], slot[].gs_grads, slot[].gs_counts)
        if steps:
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
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: GradScaler has no method query " + String(query))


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
    if len(slot[].seq_groups) > 0:
        return slot[].seq_bounds[len(slot[].seq_groups)]  # lane w667: every group's tensors
    return len(slot[].sizes)


# lane dist-train (2026-12-07): the refusal of device-resident parameters ("call params_to_host() first") is gone.
# The fold runs on the plan's devices from the replica gradients as before; the optimizer's own `step` then updates
# the parameters where they live (training/optimizer_public.mojo `public_step`, its p_dev arm: the mean is uploaded
# into the slot's gradient buffer once, as `step(grads)` on device parameters does), and a joined worker's per-step
# state is THE STATE CHAIN (training/optimizer_cross_worker.mojo), which reads no parameter back from the device.


def _ar_digest(slot: _SlotPtr, arr: _Arrays, J: Int, t: Int) raises -> String:
    """The digest of the held parameters' words at join (once a membership). Parameters that are the caller's device
    tensors are read back once for it (lane w703c)."""
    slot[].ar_digest_addr.clear()
    slot[].ar_digest_bytes.clear()
    if J > 0 and arr.on_device(0):
        var lent = _DeviceBlock()
        var view = _device_block(slot, arr, 0, lent)
        slot[].ar_offsets.clear()
        slot[].ar_offsets.append(0)
        for j in range(J):  # driver-loop: over the parameter tensors in registry order
            slot[].ar_offsets.append(slot[].ar_offsets[j] + view.elements(j))
        slot[].ar_out = List[Float32](length=max(slot[].ar_offsets[J], 1), fill=Float32(0))
        var at = Int(slot[].ar_out.unsafe_ptr())
        _ = device_mean(slot[].combined, MEAN_HOST, lent.ptrs, slot[].ar_offsets, 1, 1, at)
        for j in range(J):  # driver-loop: over the parameter tensors in registry order
            slot[].ar_digest_addr.append(at + 4 * slot[].ar_offsets[j])
            slot[].ar_digest_bytes.append(view.elements(j) * 4)
        _ = len(lent.words)  # read through `view` above (AGENTS.md part 6)
        return optimizer_state_digest(slot[].ar_digest_addr, slot[].ar_digest_bytes, t)
    for j in range(J):  # driver-loop: over the parameter tensors in registry order
        slot[].ar_digest_addr.append(arr.address(j))
        slot[].ar_digest_bytes.append(arr.elements(j) * 4)
    return optimizer_state_digest(slot[].ar_digest_addr, slot[].ar_digest_bytes, t)


def _step_reduced(slot: _SlotPtr, call: _CallPtr, J: Int, base: Int, reduced: Int) raises:
    """This optimizer's `step(grads, max_norm)` with grads = the reduced gradient at `base` (flat, registry order), in
    host memory (`reduced` _REDUCED_HOST) or on the device (_REDUCED_DEVICE):
    the call's array block is swapped for (params, the gradient's slices) for the step and restored after it. Lane
    w605: a bound optimizer's step runs where its parameters live (`_live_reduced`)."""
    if slot[].live.handle != 0:
        _live_reduced(slot, call, base, reduced == _REDUCED_DEVICE)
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
            slot[].ar_ranks.append(rp[unsafe_offset=j])
            slot[].ar_shapes.append(sp[unsafe_offset=j])
            slot[].ar_dtypes.append(dp[unsafe_offset=j] if half == 0 else Int64(MEMBER_F32))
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
            _step_torch(slot, call, Q_STEP, reduced)
        else:
            _seq_step(slot, call, reduced)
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
    # lane w703c: replica gradients that are the caller's device tensors are averaged on the device. A bound optimizer's
    # views hold their device addresses (`_live_views`); arrays are taken by `_device_block`, the parameters device
    # tensors too unless the optimizer steps its own copies (params_to_device)
    var lent = _DeviceBlock()
    var device = slot[].live.own_device
    if slot[].live.handle == 0 and (arr.on_device(J) or (arr.on_device(0) and not _params_resident(slot))):
        arr = _device_block(slot, arr, 0, lent, J if _params_resident(slot) else 0)
        device = True
    _grad_lists(slot, arr, J, R, "replica_grads", "step_all_reduce")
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
        if device:
            # (the quotients come down once: the Coordinator's connection sends host words)
            _ = device_mean(slot[].combined, MEAN_SCALE, slot[].ar_parts, slot[].ar_offsets, R, world,
                            Int(slot[].ar_out.unsafe_ptr()))
        else:
            all_reduce_run(slot[].ar_devices, slot[].ar_plan[0], Int(slot[].ar_out.unsafe_ptr()), slot[].ar_parts,
                           slot[].ar_offsets, R, world, ALL_REDUCE_SCALE)
        try:
            base = optimizer_worker_exchange(slot[].worker, Int(slot[].ar_out.unsafe_ptr()))
        except error:
            optimizer_worker_close(slot[].worker)
            raise error^
    elif device:
        base = device_mean(slot[].combined, MEAN_FOLD, slot[].ar_parts, slot[].ar_offsets, R, world)
    else:
        if len(slot[].ar_out) != n:
            slot[].ar_out = List[Float32](length=n, fill=Float32(0))  # once per registry size
        all_reduce_run(slot[].ar_devices, slot[].ar_plan[0], Int(slot[].ar_out.unsafe_ptr()), slot[].ar_parts,
                       slot[].ar_offsets, R, world, ALL_REDUCE_FOLD)
        base = Int(slot[].ar_out.unsafe_ptr())
    _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
    _ = len(lent.words)
    try:
        # (a joined worker's total came back over the connection: host words)
        _step_reduced(slot, call, J, base, _REDUCED_DEVICE if device and not slot[].worker.joined else _REDUCED_HOST)
        if slot[].worker.joined:
            optimizer_worker_commit(slot[].worker)  # THE STATE CHAIN: the total's hash, no parameter read
    except error:
        if slot[].worker.joined:
            optimizer_worker_close(slot[].worker)
        raise error^


def _ar_text(v: _Vals, k: Int, what: String) raises -> String:
    if v.kind(k) != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + what + " must be a str")
    return _VP(unsafe_from_address=v.at)[unsafe_offset=k].text.copy()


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
    ref rv = _VP(unsafe_from_address=v.at)[unsafe_offset=1]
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


def _live_prefix(slot: _SlotPtr, call: _CallPtr, own: Bool, where: String) raises:
    """The call's array block as a caller bound to arrays hands it over (module note of
    training/module_live_params.mojo): one VIEW per model tensor of each model's storage (its address of
    the last VIEW, `params_at`; offset, native rank and dims; float32), then with `own` the call's
    arrays, one flat gradient vector per model per gradient list (models in the order given), each cut into one view
    per tensor of its model at the same offsets (its own dtype and item size); `_step_reduced`'s swap of the block,
    restored by `_live_restore`. Nothing is copied; the kept lists are refilled in place (their capacity is kept: no
    allocation after the first call). A call array that is not such a flat vector is refused in words (a model's linear
    weights are stored (in, out): a per-tensor (out, in) gradient of a square layer would be read transposed).
    Gradient vectors on this library's device (lane w703c: all of them, `live.own_device`) are cut the same way at
    their device addresses."""
    ref live = slot[].live
    var arr = _Arrays(call)
    var M = live.models()
    live.own_device = own and arr.count > 0 and arr.on_device(0)
    if own:
        if arr.count % M != 0:
            raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + where + ": an optimizer over "
                + String(M) + " models takes one gradient vector per model; got " + String(arr.count) + " arrays")
        for i in range(arr.count):  # driver-loop: over the call's gradient vectors (their shapes, no data)
            if arr.on_device(i) != live.own_device:
                raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + where + ": the gradients "
                    + "use different devices (some host arrays, some device arrays)")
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
            var item = 4 if live.own_device else member_dtype_bytes(Int(dp[unsafe_offset=i]))
            var word = Int64(MEMBER_F32) if live.own_device else dp[unsafe_offset=i]
            var base = _live_device_address(arr, i, False, optim_kind_name(slot[].kind), where) if (
                live.own_device) else arr.address(i)
            var m = i % M
            for j in range(live.first_of[m], live.first_of[m + 1]):  # driver-loop: over model m's tensors (addresses)
                live.addr.append(base + item * live.offsets[j])
                live.ranks.append(live.t_rank[j])
                live.shape_at.append(live.t_shape[j])
                live.dtypes.append(word)
                live.keys.append(0)
        views = (arr.count // M) * live.count
    call[].arrays = Int(live.addr.unsafe_ptr())
    call[].array_count = live.count + views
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
    _live_prefix(slot, call, False, "bind")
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


def _live_distributed(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """step_all_reduce or join on an optimizer constructed over Sequentials (module note of
    training/module_live_params.mojo): the registry bound at the first such call, then the method's own body over the
    block of views and the call's gradient vectors cut into views (`_distributed`, exactly as for caller arrays).
    step_all_reduce reads the views' shapes only and its step runs where the parameters live (`_live_reduced`), so the
    models are neither viewed nor settled (lane w703c: a VIEW before and a DONE after every step each brought the
    training session's parameters down on a GPU). join reads their values once, for its digest: one VIEW."""
    if not slot[].bound:
        if not _live_bind(slot, call):
            raise Error(_live_unbound_text(slot))
    if query == Q_JOIN:
        module_live_view(slot[].live, optim_kind_name(slot[].kind))
    _live_prefix(slot, call, query != Q_JOIN, "step_all_reduce" if query == Q_STEP_ALL_REDUCE else "join")
    try:
        _distributed(slot, call, query)
    except error:
        _live_restore(slot, call)
        raise error^
    _live_restore(slot, call)


# ---------------------------------------------------------------- lane w605: the step where the parameters live
# (training/module_live_params.mojo THE STEP WHERE THE PARAMETERS LIVE; sequence/module_params_words.mojo THE STEP IN
# THE MODEL'S OWN LIBRARY). Every column: the update runs in the model's library (sequence/model_live_step.mojo, the
# compiled fit's kernels), the state in its block. Per step: one member call of the first model (and an OPEN of each
# other model), the request's kept lists refilled in place, no allocation after the first step, no transfer here.


@always_inline
def _live_form_of(slot: _SlotPtr) -> Int:
    var kind = slot[].kind
    if slot[].amsgrad:
        return LIVE_FORM_AMSGRAD  # (sequence/model_live_amsgrad.mojo; the CPU column: sequence/model_live_host.mojo)
    if kind == OPTIM_LAMB:
        return LIVE_FORM_LAMB
    if kind == OPTIM_ADAFACTOR:
        return LIVE_FORM_ADAFACTOR
    return LIVE_FORM_OPT


@always_inline
def _live_slots_of(slot: _SlotPtr) -> Int:
    """The block's state slots: the torch trio's exp_avg (SGD's momentum buffer) and exp_avg_sq, and amsgrad's
    max_exp_avg_sq; the element-wise sequence optimizers' three slots; LAMB's two; Adafactor's rows and columns
    (S1, S2)."""
    var kind = slot[].kind
    if slot[].amsgrad:
        return 7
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
    """Each tensor's rows and columns (Adafactor's factors; the other optimizers' block reads only the offsets): the
    sequence registries' shapes (one a parameter group, lane w703), read at bind over the model's native layout (rank 1:
    the vector's length and 0); the torch trio's sizes and 0."""
    rows.clear()
    cols.clear()
    if _torch(slot[].kind):
        for j in range(slot[].live.count):  # driver-loop: over the parameter tensors (their sizes; block creation)
            rows.append(slot[].live.sizes[j])
            cols.append(0)
        return
    for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (one without groups)
        var gs = _seq_group(slot, gi)
        var s = 0
        for i in range(len(gs[].ranks)):  # driver-loop: over the group's parameter tensors (their shape words)
            var factors = af_shape_words(gs[].shapes, s, gs[].ranks[i])
            rows.append(factors[0])
            cols.append(factors[1])
            s += gs[].ranks[i]


def _live_head(slot: _SlotPtr, phase: Int, grad: Int):
    """The request's head, its model words and the packing runs (the caller's ranges follow, then the tensors where the
    call reads them: `_live_tensors`)."""
    ref live = slot[].live
    module_live_request(live, phase, Int(slot), _live_form_of(slot), grad, _live_slots_of(slot))
    module_live_add_runs(live)


def _live_tensors(slot: _SlotPtr):
    """The tensors section (after the ranges): every STATE_PUT, whose block makes the clip's table and LAMB's from the
    offsets, and Adafactor's every step, which reads each tensor's rows and columns (lane w703a: LAMB's steps no longer
    send it: the block's tables hold what they read)."""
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
            if slot[].amsgrad:
                if len(g.vmax) != g.n_total:
                    g.vmax = List[Float32](length=g.n_total, fill=Float32(0))
                module_live_add_state(live, 2, lo, g.n_total, Int(g.vmax.unsafe_ptr()))
        return
    # lane w703: a sequence optimizer's every group's buffers (its group slots', this slot's own without groups), each at
    # its group's packed words; Adafactor's factors back to back over every group's tensors
    var row_at = 0
    var col_at = 0
    for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (one without groups)
        var gs = _seq_group(slot, gi)
        if kind != OPTIM_ADAFACTOR:
            var lo = live.packed_at[_live_group_first(slot, gi)]
            for k in range(len(gs[].slots)):  # small-loop(two or three state buffers)
                module_live_add_state(live, k, lo, gs[].n_total, Int(gs[].slots[k].unsafe_ptr()))
            continue
        var s = 0
        for i in range(len(gs[].ranks)):  # driver-loop: over the group's parameter tensors (a factor pair each)
            var factors = af_shape_words(gs[].shapes, s, gs[].ranks[i])
            var rows = factors[0]
            var cols = af_col_floats(factors[1])
            module_live_add_state(live, 0, row_at, rows, Int(gs[].slots[2 * i].unsafe_ptr()))
            if cols > 0:
                module_live_add_state(live, 1, col_at, cols, Int(gs[].slots[2 * i + 1].unsafe_ptr()))
            row_at += rows
            col_at += cols
            s += gs[].ranks[i]


@always_inline
def _live_group_first(slot: _SlotPtr, gi: Int) -> Int:
    """Sequence group gi's first tensor in the registry's (the model's) order (0 without groups)."""
    return slot[].seq_bounds[gi] if len(slot[].seq_bounds) > 0 else 0


def _live_state(slot: _SlotPtr, put: Bool) raises:
    """STATE_PUT (the host words into the block; the block is made by the first) or STATE_GET (the block's state into
    the host words). Once at the first step, at a load, at a state read after steps: never per step."""
    var name = optim_kind_name(slot[].kind)
    _live_head(slot, LIVE_PHASE_STATE_PUT if put else LIVE_PHASE_STATE_GET, LIVE_GRAD_KEPT)
    if put and slot[].kind == OPTIM_LAMB:
        # lane w703: LAMB's block keeps one table a parameter group: the groups' tensors, no scalars (nothing steps)
        for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups
            module_live_add_range(slot[].live, _live_group_first(slot, gi), len(_seq_group(slot, gi)[].ranks),
                                  OPTIM_LAMB, 0, 0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if put:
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
        var word = Int(_I64P(unsafe_from_address=arr.dtypes)[unsafe_offset=i]) if arr.dtypes != 0 else MEMBER_F32
        var device = (word & DEVICE_ARRAY_BIT) != 0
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
            # (lane w703a: the name and the method apart: joined here, a text was built on every device step)
            module_live_grad(live, m, _live_device_address(arr, i, writes, name, where))
            continue
        if arr.dtype(i) == MEMBER_F32:
            module_live_grad(live, m, arr.address(i))
            continue
        if writes:
            raise Error("TypeError: mojolearn." + name + "." + where + ": grads[" + String(m) + "] is "
                + member_dtype_name(arr.dtype(i)) + " and this step writes the gradient in place (max_norm's clip or the "
                + "GradScaler's unscale): give float32 gradients (an in-place update is never written into a "
                + "converted copy)")
        while len(slot[].cast) <= m:  # small-loop(the kept scratch lists, grown once)
            slot[].cast.append(List[Float32]())
        _cast_f32_into(arr, i, arr.elements(i), "gradient", slot[].cast[m])
        module_live_grad(live, m, Int(slot[].cast[m].unsafe_ptr()))
    return home


def _live_device_address(arr: _Arrays, i: Int, writes: Bool, name: String, method: String) raises -> Int:
    """The device address of gradient i, a device array (its record, core/dlpack_in.mojo's 22 words, at the array's
    address) the caller checked to be a vector of the model's n values, when it is a float32 one in C order on THIS
    library's device (writable when the step `writes` it: max_norm's clip, the GradScaler's unscale); else refused in the
    one rule's words (lane w703b: core/device_array_rule.mojo; was a second copy of it here)."""
    var record = arr.address(i)
    if arr.dtype(i) != MEMBER_F32 or not device_array_served(record, 4, writes):
        var what = "mojolearn." + name + "." + method + ": the gradient"
        _device_array_refuse(what, arr, i, writes)
        raise Error("ValueError: " + what + ": a device array's address is NULL")
    return Int(_I64P(unsafe_from_address=record)[unsafe_offset=0])


def _live_torch_ranges(slot: _SlotPtr) raises:
    """The torch trio's update ranges: each parameter group's packed words with its op_opt kind (SGD 0, Adam 1, AdamW
    2: sequence/ops.mojo's codes are the member's; the group's own, AdamW's for Adam(decoupled_weight_decay=True)), flags
    (nesterov), step word, maximize, rate (the group's lr, which a schedule object writes: `_group_lr_set`) and the
    host scalars of step t + 1. The group's new count is committed by `_live_torch_commit` when the step ran.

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
        var sgd = h.kind == OPTIM_SGD
        var cfg = OptConfig(h.kind, 1 if h.nesterov != 0 else 0, Float32(h.momentum if sgd else h.beta1),
                            Float32(0.0 if sgd else h.beta2), Float32(h.eps), Float32(h.weight_decay),
                            Float32(h.dampening if sgd else 0.0))
        var t = g.t + 1
        var lr32 = Float32(h.lr)
        # op_opt's f5 / f6: the contract's step_size = lr / (1 - beta1^t) and sqrt(1 - beta2^t), line for line
        # (SGD reads neither; f7 its dampening)
        var f5 = Float32(0.0)
        var f6 = Float32(0.0)
        if not sgd:
            f5 = ftz(identical_div(lr32, ftz(Float32(1.0) - pow_int_f32(cfg.f1, t))))
            f6 = ftz(identical_sqrt(ftz(Float32(1.0) - pow_int_f32(cfg.f2, t))))
        if slot[].amsgrad:  # (the words above in an identical library; a fast one's step forms them in float64)
            var sc = amsgrad_step_scalars(h.lr, h.beta1, h.beta2, t)
            f5 = sc[0]
            f6 = sc[1]
        if not sgd or cfg.f1 == Float32(0.0):
            module_live_add_range(live, g.first, g.count, h.kind, cfg.flags, t, h.maximize, Float64(lr32),
                                  Float64(cfg.f1), Float64(cfg.f2), Float64(cfg.eps), Float64(cfg.wd), Float64(f5),
                                  Float64(f6), Float64(cfg.f7))
        else:
            # SGD's step word decides each run's momentum start (op_opt: buf = g at step word 1, continued at 2 and
            # after): a run of the group's adjacent tensors that agree on `init`
            var j0 = 0
            for j in range(1, g.count + 1):  # driver-loop: over the group's tensors (runs of one momentum start)
                if j < g.count and (g.init[j] != 0) == (g.init[j0] != 0):
                    continue
                module_live_add_range(live, g.first + j0, j - j0, h.kind, cfg.flags,
                                      max(t, 2) if g.init[j0] != 0 else 1, h.maximize, Float64(lr32),
                                      Float64(cfg.f1), Float64(cfg.f2), Float64(cfg.eps), Float64(cfg.wd),
                                      Float64(f5), Float64(f6), Float64(cfg.f7))
                j0 = j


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
        slot[].lr_used = Float64(Float32(g.hyper.lr))  # the last group's, as `_step_torch` leaves it


def _live_seq_ranges(slot: _SlotPtr):
    """A sequence optimizer's update ranges (lane w703): one a parameter group, each with its group slot's own words
    (`_live_seq_range`; one range, this slot's own words, without groups). Per step: the groups' addresses kept at the
    bind (no lookup), a few scalars a group, no allocation after the first step."""
    ref live = slot[].live
    var G = _seq_group_count(slot)
    if len(live.g_pw1) != G:  # (once, at the first step)
        live.g_pw1 = List[Float32](length=G, fill=Float32(1.0))
        live.g_pw2 = List[Float32](length=G, fill=Float32(1.0))
        live.g_mu = List[Float32](length=G, fill=Float32(1.0))
    for gi in range(G):  # driver-loop: over parameter groups (a range each)
        _live_seq_range(slot, _seq_group(slot, gi), gi)


def _live_seq_range(slot: _SlotPtr, gs: _SlotPtr, gi: Int):
    """Sequence group gi's range: its tensors, kind, flags, one-based step, maximize and eight scalars
    (sequence/module_params_words.mojo LF_RANGE), as the step of the same optimizer over arrays makes them
    (sequence/opt_public.mojo begin_step; lamb_bias, opt_scalars, torch_radam_scalars). The products of the step wait in
    `live.g_*` for the commit; only a rewound step count restarts the carried ones here."""
    ref live = slot[].live
    var kind = gs[].kind
    var first = _live_group_first(slot, gi)
    var count = len(gs[].ranks)
    var t = Int(gs[].words[0]) + 1
    var t0 = Int(gs[].words[1])
    if t0 >= t:
        # a rewound t: the carried scalars restart at 1.0 from step 0 (begin_step)
        for k in range(len(gs[].sc)):  # small-loop(two or three carried scalars)
            gs[].sc[k] = Float32(1.0)
        gs[].words[1] = Int64(0)
        t0 = 0
    if kind == OPTIM_ADAFACTOR:
        # fp: beta2_decay, eps0, eps1, d, weight_decay; maximize is state word 8
        module_live_add_range(live, first, count, kind, 0, t, Int(gs[].words[8]) != 0, gs[].lr, gs[].fp[0], gs[].fp[1],
                              gs[].fp[2], gs[].fp[3], gs[].fp[4], 0.0, 0.0)
        return
    if kind == OPTIM_LAMB:
        # fp: beta1, beta2, eps, weight_decay, max_grad_norm; the flags are state word 8
        var flags = Int(gs[].words[8])
        var bias = lamb_bias(flags, t, Float32(gs[].fp[0]), Float32(gs[].fp[1]))
        module_live_add_range(live, first, count, kind, flags, t, False, gs[].lr, gs[].fp[0], gs[].fp[1], gs[].fp[2],
                              gs[].fp[3], gs[].fp[4], Float64(bias[0]), Float64(bias[1]))
        live.g_pw1[gi] = bias[2]
        live.g_pw2[gi] = bias[3]
        return
    var lr = Float32(gs[].lr)
    var cfg = OptConfig(gs[].seq_kind, gs[].flags, Float32(gs[].fp[0]), Float32(gs[].fp[1]), Float32(gs[].fp[2]),
                        Float32(gs[].fp[3]), Float32(gs[].fp[4]))
    var f5 = Float32(0.0)
    var f6 = Float32(0.0)
    var f7 = cfg.f7
    if kind == OPTIM_RADAM:
        # the fit's scalars of step t (autograd/nn_optim.mojo nn_opt2_step): powers of t, nothing carried
        var rectified = torch_radam_scalars(cfg.f1, cfg.f2, t, lr)
        f5 = rectified[0]
        f6 = rectified[1]
    elif kind != OPTIM_ADADELTA:  # (Adadelta has no step scalar)
        var st = OptState()
        var k0 = 1
        if t0 > 0:
            st.pw1 = gs[].sc[0]
            st.pw2 = gs[].sc[1]
            st.mu_prod = gs[].sc[2]
            k0 = t0 + 1
        opt_scalars_reach(cfg, st, k0, t)  # (NAdam's mu product over steps the carried words missed)
        var sc = opt_scalars(cfg, st, t, lr)
        f5 = sc[0]
        f6 = sc[1]
        f7 = sc[2]
        live.g_pw1[gi] = st.pw1
        live.g_pw2[gi] = st.pw2
        live.g_mu[gi] = st.mu_prod
    module_live_add_range(live, first, count, gs[].seq_kind, gs[].flags, t, _seq_maximizes(gs),
                          Float64(lr), Float64(cfg.f1), Float64(cfg.f2), Float64(cfg.eps), Float64(cfg.wd),
                          Float64(f5), Float64(f6), Float64(f7))


def _live_seq_commit(slot: _SlotPtr):
    """Every group's words after a sequence optimizer's step (sequence/opt_public.mojo's step bodies' last statements:
    the count, and the carried scalars with the step they belong to; LAMB carries them only with bias_correction)."""
    var kind = slot[].kind
    for gi in range(_seq_group_count(slot)):  # driver-loop: over parameter groups (one without groups)
        var gs = _seq_group(slot, gi)
        gs[].words[0] += 1
        if kind == OPTIM_ADAFACTOR or (kind == OPTIM_LAMB and (Int(gs[].words[8]) & 8) == 0):
            continue
        gs[].sc[0] = slot[].live.g_pw1[gi]
        gs[].sc[1] = slot[].live.g_pw2[gi]
        if kind != OPTIM_LAMB:
            gs[].sc[2] = slot[].live.g_mu[gi]
        gs[].words[1] = gs[].words[0]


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
    """The step's flags, ranges and tensors, the request sent, the optimizer's words committed.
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
    if _torch(kind):
        _live_torch_ranges(slot)
    else:
        _live_seq_ranges(slot)
    if kind == OPTIM_ADAFACTOR:
        _live_tensors(slot)
    module_live_send(live, optim_kind_name(kind))
    var stepped = not (scaled and live.answer[LIVE_A_FOUND] != 0)
    if _torch(kind):
        _live_torch_commit(slot, stepped)
    elif stepped:
        _live_seq_commit(slot)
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
    """The step's max_norm (None: no clip), the torch trio's words; the sequence optimizers take none and say so
    (`_seq_no_clip`; step_accumulated is the trio's alone, so theirs is always value 0)."""
    if v.nil(at):
        return 0.0
    if not _torch(slot[].kind):
        _seq_no_clip(slot, v)
        return 0.0
    var max_norm = v.real(at, "max_norm")
    if not (max_norm > 0.0):
        raise Error("ValueError: mojolearn." + optim_kind_name(slot[].kind) + "." + _query_where(query)
            + ": max_norm must be > 0 or None, got " + String(max_norm) + "; None is how 'no clipping' is spelled")
    return max_norm


def _live_accumulate(slot: _SlotPtr, arr: _Arrays, v: _Vals) raises -> Int:
    """step_accumulated's mean of the microbatch gradients (the torch trio's table, OPT_NATIVE_ACCUMULATE: the clause
    9.2 balanced tree, its `tokens` weighting) into the kept per-model vectors `live.acc`; their addresses into the
    request (a host gradient, uploaded once on a GPU column). The microbatch lists are microbatch-major, one vector a
    model each. Device vectors (lane w703c: all of them) are combined on the device by the same tree
    (training/optimizer_device_mean.mojo), nothing crossing the host. Answers where the mean is (LIVE_GRAD_HOST /
    LIVE_GRAD_DEVICE)."""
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
    if arr.count > 0 and arr.on_device(0):
        slot[].ar_offsets.clear()
        slot[].ar_offsets.append(0)
        for m in range(M):  # driver-loop: over the optimizer's models (one vector each)
            slot[].ar_offsets.append(slot[].ar_offsets[m] + live.n_params[m])
        slot[].ar_parts.clear()
        for i in range(arr.count):  # driver-loop: over the microbatch gradient vectors (their records)
            if not arr.on_device(i) or arr.rank(i) != 1 or arr.elements(i) != live.n_params[i % M]:
                raise Error("ValueError: mojolearn." + name + ".step_accumulated: each microbatch gradient is ONE flat "
                    + "float32 vector of the model's " + String(live.n_params[i % M]) + " parameter values, and all of "
                    + "them are on the device or all on the host")
            slot[].ar_parts.append(_live_device_address(arr, i, False, name, "step_accumulated"))
        var base = device_mean(slot[].combined, MEAN_TREE, slot[].ar_parts, slot[].ar_offsets, a_count, tokens)
        for m in range(M):  # driver-loop: over the optimizer's models
            module_live_grad(live, m, base + 4 * slot[].ar_offsets[m])
        return LIVE_GRAD_DEVICE
    while len(live.acc) < M:  # small-loop(the kept vectors, made once)
        live.acc.append(List[Float32]())
    # lane w703a: the table request is kept with the vectors and refilled in place (three lists and the request were
    # allocated on every accumulated step)
    if len(live.acc_call) == 0:
        live.acc_call.append(OptimizerAccumulateCall(List[Int](), List[Int](), List[Int](), a_count, tokens))
    live.acc_call[0].count = a_count
    live.acc_call[0].tokens = tokens
    live.acc_call[0].addresses.clear()
    live.acc_call[0].nbytes.clear()
    live.acc_call[0].destinations.clear()
    for m in range(M):  # driver-loop: over the optimizer's models
        if len(live.acc[m]) != live.n_params[m]:
            live.acc[m] = List[Float32](length=live.n_params[m], fill=Float32(0))
        live.acc_call[0].nbytes.append(4 * live.n_params[m])
        live.acc_call[0].destinations.append(Int(live.acc[m].unsafe_ptr()))
    for i in range(arr.count):  # driver-loop: over the microbatch gradient vectors (their addresses)
        var m = i % M
        if not _f32_ok(arr, i) or arr.rank(i) != 1 or arr.elements(i) != live.n_params[m]:
            raise Error("ValueError: mojolearn." + name + ".step_accumulated: each microbatch gradient is ONE flat "
                + "float32 vector of the model's " + String(live.n_params[m]) + " parameter values")
        live.acc_call[0].addresses.append(arr.address(i))
    slot[].a.clear()
    slot[].p.clear()
    slot[].f.clear()
    slot[].a.append(Int(live.acc_call.unsafe_ptr()))
    _ = _table(_opt_table(), slot, OPT_NATIVE_ACCUMULATE)
    for m in range(M):  # driver-loop: over the optimizer's models
        module_live_grad(live, m, Int(live.acc[m].unsafe_ptr()))
    return LIVE_GRAD_HOST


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
        module_live_flag(live, LS_GRAD, home)  # (lane w703c: device arrays are copied on the device)
        module_live_send(live, name)
        return
    # (lane w703: step_device and step_accumulated take parameter groups here: the gradient is one vector a model and the
    # groups are update ranges, so nothing of the array form's per-group tables is missing. Was the array form's refusal)
    var max_norm = _live_max_norm(slot, v, 1 if query == Q_STEP_ACCUMULATED else 0, query)
    _live_begin(slot, call, LIVE_PHASE_STEP, LIVE_GRAD_HOST)
    if query == Q_STEP_ACCUMULATED:
        if not _torch(slot[].kind):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + name + " has no method query " + String(query))
        module_live_flag(live, LS_GRAD, _live_accumulate(slot, arr, v))
    elif query == Q_STEP_DEVICE and arr.count == 0:
        module_live_flag(live, LS_GRAD, LIVE_GRAD_KEPT)  # grads_to_device's gradient, in the block
    else:
        module_live_flag(live, LS_GRAD, _live_grads(slot, arr, 0, max_norm > 0.0, _query_where(query)))
    _ = _live_finish(slot, call, max_norm, False, Float32(1.0))


def _live_scaler_step(slot: _SlotPtr, opt: _SlotPtr, handle: Int, call: _CallPtr) raises:
    """GradScaler.step(optimizer, grads) of an optimizer constructed over Sequentials (lane w605): the gradient vectors
    (one a model) unscaled where they are (host vectors by the scaler's own host body, in place, its flag known
    here; device arrays by the same body in the model's library, its flag one word read back), then the optimizer's
    step where the parameters live unless a word was not finite (torch's protocol and words, autograd/amp_scaler.mojo).
    A disabled scaler without max_norm only reads them."""
    var arr = _Arrays(call)
    var v = _Vals(call[].values, call[].value_count)
    var max_norm = _live_max_norm(opt, v, 0, Q_STEP)
    _live_begin(opt, call, LIVE_PHASE_STEP, LIVE_GRAD_HOST)
    var home = _live_grads(opt, arr, 0, slot[].scaler.enabled or max_norm > 0.0, "GradScaler.step")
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
        amp_scaler_unscaled(slot[].scaler, handle, not stepped)
    else:
        _ = _live_finish(opt, call, max_norm, False, Float32(1.0))
    amp_scaler_step_end(slot[].scaler, handle)


def _live_reduced(slot: _SlotPtr, call: _CallPtr, base: Int, on_device: Bool) raises:
    """step_all_reduce's step of a bound optimizer: the reduced gradient at `base` (one vector in registry order:
    the block's packed order) stepped where the parameters live (LIVE_GRAD_PACKED: a host vector, uploaded once on a GPU
    column; LIVE_GRAD_PACKED_DEVICE: the mean of device gradients, read in place)."""
    var v = _Vals(call[].values, call[].value_count)
    var max_norm = _live_max_norm(slot, v, 0, Q_STEP)
    _live_begin(slot, call, LIVE_PHASE_STEP, LIVE_GRAD_PACKED_DEVICE if on_device else LIVE_GRAD_PACKED)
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
        if arr.code(i) != MEMBER_F32:
            # (refused by the registry's own float32 check; a device tensor, lane w701b, is never one of those host
            # copies, and its address is the core's record, not its values)
            return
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
        if call[].array_count == 0 and len(_Vals(call[].values, call[].value_count).handles(0)) == 0 and len(
                slot[].group_specs) == 0:
            # lane w650 (S6; the one task O change Sequential.configure needs): an optimizer made WITHOUT parameters
            # (params None, no module, no groups) is a specification configure reads by its words: nothing is
            # bound; the first call that needs the parameters refuses in the old empty-params words (`_need_bound`).
            # Was refused here ("params is empty"), which made `optim.AdamW(lr=1e-3)` impossible to construct
            if slot[].bound:
                _close(slot)
            return
        _refuse_parameter_copies(slot, call)
        _bind(slot, call)
        return
    var name = "mojolearn." + optim_kind_name(slot[].kind)
    if call[].array_count > 0:
        raise Error("TypeError: " + name + ": give the parameters as arrays or as model.parameters() (module=), "
            + "not both")
    if not _live_bind(slot, call):
        var v = _Vals(call[].values, call[].value_count)
        if len(v.handles(0)) > 0 or len(slot[].group_specs) > 0:  # (lane w667: the construction's groups, every kind)
            raise Error("ValueError: " + name + ": parameter groups over a model name its tensors, and the model "
                + "has none yet; fit it or call load_state_dict before making the optimizer")


def _add_param_group(slot: _SlotPtr, call: _CallPtr) raises:
    """torch's `Optimizer.add_param_group(param_group)` (lane w667, task O, hunk "groups"; torch 2.11
    torch/optim/optimizer.py:1107): finals [0] the group (one ParamGroup: its 'params' the count of the new arrays, its
    options), the array block the held parameters then the group's new arrays (the adapter holds them from here on,
    the schema's "holds"). torch's checks in its order and words (param_group must be a dict; 'params'; a parameter
    already in a group: "some parameters appear in more than one parameter group"), then the group made over torch's
    `defaults` (the construction's options: `defaults` / `seq_defaults`, never a load's or a schedule's) with its own
    keys and appended: its state FRESH (zero moments, step 0; Adagrad's sum at its initial_accumulator_value), every
    existing group's state kept, as torch's. A sequence optimizer of one group moves that group's state, unchanged,
    into its first group slot (`_seq_group_split`). Once per call, never on a step."""
    var arr = _Arrays(call)
    var lent = _DeviceBlock()
    if arr.count > 0 and arr.on_device(0):
        arr = _device_block(slot, arr, arr.count, lent)  # lane w701b: the held and the new CUDA / ROCm parameters
    _add_group_arrays(slot, call, arr)
    _ = len(lent.ptrs)  # read through `arr` above (AGENTS.md part 6)
    _ = len(lent.words)


def _add_group_arrays(slot: _SlotPtr, call: _CallPtr, arr: _Arrays) raises:
    """`_add_param_group` over the admitted arrays (`_bind_arrays`' rule: shapes and addresses only)."""
    var name = "mojolearn." + optim_kind_name(slot[].kind)
    if slot[].live.handle != 0:
        raise Error("TypeError: " + name + ".add_param_group adds arrays; an optimizer over model.parameters() "
            + "(module=) takes its parameter groups at construction (groups=)")
    _need_bound(slot)
    var v = _Vals(call[].values, call[].value_count)
    var handles = v.handles(0)
    if len(handles) != 1:
        raise Error("TypeError: param_group must be a dict, but got " + String(len(handles)) + " groups")
    var spec = param_group_read(handles[0])
    var J = _param_count(slot)
    _held_params(slot, arr, J, Q_ADD_PARAM_GROUP)
    var K = arr.count - J
    if spec.count < 0:
        raise Error("KeyError: 'params'")
    if spec.count != K or K < 1:
        raise Error("ValueError: " + name + ".add_param_group: the group's 'params' names " + String(spec.count)
            + " arrays and " + String(K) + " were given (a group holds at least one)")
    var members = List[List[Int]]()
    var held = List[Int](capacity=J)
    for i in range(J):  # driver-loop: over the held parameters (admission, once)
        held.append(arr.address(i))
    var fresh = List[Int](capacity=K)
    for i in range(J, J + K):  # driver-loop: over the new group's arrays (admission, once)
        fresh.append(arr.address(i))
    members.append(held^)
    members.append(fresh.copy())
    _groups_disjoint(members, 1)
    var only = List[List[Int]]()
    only.append(fresh^)
    _ = pg_check_membership(only)  # (a repeat inside the group: the door's refusal; torch warns)
    var kind = slot[].kind
    if _torch(kind):
        for gi in range(len(slot[].groups)):  # driver-loop: over parameter groups
            if slot[].groups[gi].params_device:
                raise Error("RuntimeError: " + name + ".add_param_group: the parameters are resident on the device; "
                    + "call params_to_host() first")
        var gi = len(slot[].groups)
        var g = TorchGroup()
        g.hyper = slot[].defaults
        _apply_torch(spec, kind, gi, g.hyper, g.betas_given)
        g.first = J
        g.count = K
        _registry(g, arr, optim_kind_name(kind))
        slot[].groups.append(g^)
        slot[].grouped = True
        _half_codes(slot, arr, J + K)  # lane w1065
        return
    if len(slot[].seq_groups) == 0:
        _seq_group_split(slot, J)
    var gi = len(slot[].seq_groups)
    try:
        _seq_group_add(slot, arr, spec, J, gi)
    except error:
        # the group slot made before the refusal released (the existing groups untouched)
        if len(slot[].seq_groups) > gi:
            var gs = _SlotPtr(unsafe_from_address=slot[].seq_groups_at[gi])
            _seq_close_one(gs)
            try:
                _ = _STORE.release(slot[].seq_groups[gi])
            except:
                pass
            _ = slot[].seq_groups.pop()
            _ = slot[].seq_groups_at.pop()
        raise error^
    slot[].seq_bounds.append(J + K)
    _half_codes(slot, arr, J + K)  # lane w1065


def _seq_group_split(slot: _SlotPtr, J: Int) raises:
    """A one-group sequence optimizer's group moved, unchanged, into its first group slot (lane w667, before
    add_param_group adds a second): its current options (lr, step words, flags, step code, stored options,
    initial_lr) copied, its registry and state MOVED (the state words, table handles, buffers, carried scalars, sizes
    and shapes: swapped, so each list keeps its storage and the tables' handles stay valid); this slot keeps the
    construction's options only. Once per optimizer."""
    var g = OptimSlot()
    g.kind = slot[].kind
    g.seq = slot[].seq
    g.seq_kind = slot[].seq_kind
    g.lr = slot[].lr
    g.initial_lr = slot[].initial_lr
    g.flags = slot[].flags
    g.step_op = slot[].step_op
    g.fp = slot[].fp.copy()
    g.eps_none = slot[].eps_none
    g.options = slot[].options.copy()
    g.option_values = slot[].option_values.copy()
    g.seq_defaults = slot[].seq_defaults.copy()
    swap(g.words, slot[].words)
    swap(g.handles, slot[].handles)
    swap(g.slots, slot[].slots)
    swap(g.sc, slot[].sc)
    swap(g.sizes, slot[].sizes)
    swap(g.ranks, slot[].ranks)
    swap(g.shapes, slot[].shapes)
    swap(g.cast, slot[].cast)
    swap(g.half, slot[].half)  # lane w1065: its float16 / bfloat16 arena too
    g.n_total = slot[].n_total
    g.bound = True
    var h = _STORE.mint(g^)
    slot[].seq_groups.append(h)
    slot[].seq_groups_at.append(_STORE.lookup(h))
    var bounds: List[Int] = [0, J]
    slot[].seq_bounds = bounds^


def _set_group_option(slot: _SlotPtr, call: _CallPtr) raises:
    """`set_group_option(group, name, value)` (lane w667): torch's `optimizer.param_groups[group][name] = value`, the
    next steps reading it. finals [0] the group's index (negative counts from the end, as a list's) [1] the option's
    name [2] its value. "lr" through the one setter of a group's rate (`_group_lr_set`, the schedules' too); any other
    option through the one writer of a group's keys (`_torch_key`, `_seq_key`: the construction's and add_param_group's
    too), in their refusals' words. Once per call, never on a step."""
    _need_bound(slot)
    var v = _Vals(call[].values, call[].value_count)
    var kind = slot[].kind
    var torch = _torch(kind)
    var G = len(slot[].groups) if torch else _seq_group_count(slot)
    var gi = v.integer(0, "group")
    if gi < 0:
        gi += G
    if gi < 0 or gi >= G:
        raise Error("IndexError: list index out of range (the optimizer has " + String(G) + " parameter groups)")
    var key = v.text(1, "name")
    var x = v.value(2)
    var gw = "mojolearn." + optim_kind_name(kind) + ": param_groups[" + String(gi) + "]"
    if key == "params":
        raise Error("TypeError: " + gw + ": a group's parameters are given when it is made (the construction, "
            + "add_param_group)")
    if x.kind == SCHEMA_VALUE_NONE:
        raise Error("TypeError: " + gw + "['" + key + "'] must be a number")
    if key == "lr":
        if x.kind != SCHEMA_VALUE_INT and x.kind != SCHEMA_VALUE_FLOAT:
            raise Error("TypeError: lr must be a real number")
        _group_lr_set(slot, gi, x.number)
        return
    if not torch:
        _seq_key(_seq_group(slot, gi), key, x, gw)
        return
    var given = slot[].groups[gi].betas_given
    _torch_key(key, x, kind, gi, gw, slot[].groups[gi].hyper, given)
    slot[].groups[gi].betas_given = given
    if not slot[].grouped:
        # an ungrouped optimizer's construction words a later bind applies, kept in step as `_group_lr_set` keeps lr
        var also = False
        _torch_key(key, x, kind, gi, gw, slot[].base, also)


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
    if query == Q_RATES:
        # lane w662 (task O, hunk "rates"): a schedule's read / write of the groups' rates, before every kind's
        # refusal (each kind answers, or refuses in torch's words: `_rates`). One Int compare for every other call
        _rates(slot, call)
        return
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
    if query == Q_SET_LR or query == Q_SET_T or query == Q_SET_FLAGS:
        _set(slot, call, query)
        return
    if query == Q_ADD_PARAM_GROUP:
        _add_param_group(slot, call)  # lane w667 (task O, hunk "groups"): refused over module= in words
        return
    if slot[].live.handle != 0:
        # lane w600 (S1), w600a: constructed over a Sequential; lane w605: its steps, the gradients' and the
        # parameters' moves run where the parameters live (`_live_call`: the model's library, every column);
        # step_all_reduce and join read the views, their step `_live_reduced`; any other method that reads the registry
        # binds it first when the model had no parameters at construction. One Int compare for an optimizer bound to
        # arrays
        if _live_device_form(query):
            _live_call(slot, call, query)
            return
        if query == Q_STEP_ALL_REDUCE or query == Q_JOIN:
            _live_distributed(slot, call, query)
            return
        if not slot[].bound and not _live_bind(slot, call):
            raise Error(_live_unbound_text(slot))
        if query == Q_PARAM_DEVICE:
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
    if query == Q_PARAM_GROUPS:
        _param_groups(slot, call)  # lane w655 (task O, hunk "param_groups"): every optimizer kind
        return
    if query == Q_SET_GROUP_OPTION:
        _set_group_option(slot, call)  # lane w667: after a model-bound optimizer's bind, as param_groups
        return
    _method_body(slot, call, query, kind)
    if query == Q_LOAD_STATE_DICT and slot[].live.handle != 0:
        slot[].live.host_newer = True  # lane w605: a load wrote the host words: put before the next step


def _method_body(slot: _SlotPtr, call: _CallPtr, query: Int, kind: Int) raises:
    """The methods that read the optimizer's registry and state (`_method`'s dispatch after the settings): the steps,
    the state's export and load, the resident parameters' I/O and the distributed step."""
    # (`step_query` is Q_STEP for float32 parameters, chosen at the bind; any other `step` falls to `_step_other`, after
    # every test of a served query, so a float32 step makes the tests it always made)
    if _torch(kind):
        if query == slot[].step_query or query == Q_STEP_ACCUMULATED or query == Q_STEP_DEVICE:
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
        elif query == Q_STEP:
            _step_other(slot, call)
        elif query == Q_STEP_FUNCTIONAL:
            _step_functional(slot, call)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + optim_kind_name(kind) + " has no method query " + String(query))
        return
    if query == slot[].step_query:
        _seq_step(slot, call)
    elif query == Q_STATE_DICT:
        _seq_state_dict(slot, call)
    elif query == Q_LOAD_STATE_DICT:
        _seq_load(slot, call)
    elif query == Q_STATE_ITEMS:
        _seq_state_items(slot, call)
    elif query >= Q_STEP_ALL_REDUCE and query <= Q_LEAVE:
        _distributed(slot, call, query)
    elif query == Q_STEP:
        _step_other(slot, call)
    elif query == Q_STEP_FUNCTIONAL:
        _step_functional(slot, call)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + optim_kind_name(kind) + " has no method query " + String(query))


def _step_functional(slot: _SlotPtr, call: _CallPtr) raises:
    """`step_functional(params_and_grads)` (lane w1250): `step` as a function, whose derivative a Session's rule states
    (training/rules_optimizer_steps.mojo): the caller's arrays are read and never written, the step is `step`'s own body over
    copies of them, and the RESULT holds the copies (`updated`, or updated.<i>) and the state the step started from
    (`state_before`: the step's number, NAdam's product of the schedule before it, the buffers before it, `_state_before`).
    The optimizer's state advances as by `step`. Host arrays: the front hands no device array to this query
    (core/member_array_block.mojo `member_array_device_method`). Reached by this query alone, after every other's test."""
    _need_bound(slot)
    var name = "mojolearn." + optim_kind_name(slot[].kind) + ".step_functional"
    if slot[].live.handle != 0 or slot[].grouped or len(slot[].seq_groups) > 0 or _params_resident(slot):
        raise Error("ValueError: " + name + " takes an optimizer over arrays with one group of parameters, whose parameters "
            + "are not resident (params_to_device): step writes a model's or a resident copy in place")
    var arr = _Arrays(call)
    var J = _param_count(slot)
    if arr.count != 2 * J:
        raise Error("ValueError: " + name + ": " + String(arr.count) + " arrays for " + String(J)
            + " parameters; params_and_grads holds the parameters, then one gradient for each")
    var words = List[List[Float32]](capacity=2 * J)
    var at = List[Int](capacity=2 * J)
    for i in range(2 * J):  # driver-loop: over the parameter and gradient tensors (a copy each)
        var one = List[Float32](length=arr.elements(i), fill=Float32(0))
        _cast_f32_into(arr, i, arr.elements(i), "gradient" if i >= J else "parameter", one)
        at.append(Int(one.unsafe_ptr()))
        words.append(one^)
    var codes = List[Int64](length=2 * J, fill=Int64(MEMBER_F32))
    var before = _state_before(slot)
    var given = call[].arrays
    var dtypes = call[].array_dtypes
    call[].arrays = Int(at.unsafe_ptr())
    call[].array_dtypes = Int(codes.unsafe_ptr())
    try:
        if _torch(slot[].kind):
            _step_torch(slot, call, Q_STEP)
        else:
            _seq_step(slot, call)
    finally:
        call[].arrays = given
        call[].array_dtypes = dtypes
    for i in range(J):  # driver-loop: over the parameter tensors (the stepped copies)
        var shape = List[Int]()
        for axis in range(arr.rank(i)):  # small-loop(a tensor's rank)
            shape.append(arr.dim(i, axis))
        _put_f32_shaped(call, String("updated") if J == 1 else "updated." + String(i), Int(words[i].unsafe_ptr()), shape)
    _put_f32s(call, String("state_before"), Int(before.unsafe_ptr()), len(before))
    _ = len(words)  # read and written through their addresses up to here (AGENTS.md part 6)
    _ = len(codes)
    _ = len(at)
    _ = len(before)


def _state_before(slot: _SlotPtr) raises -> List[Float32]:
    """What the next step finds of the state (`_step_functional`): [its number, NAdam's product of the schedule so far (1
    for every other)], then three buffers of every parameter's values one after another, zeros for one the optimizer does
    not keep, in the order SGD's momentum; exp_avg, exp_avg_sq, max_exp_avg_sq; a sequence optimizer's slots
    (`_seq_state_names`), then a word a tensor, 1 where SGD's momentum was started. Adafactor's: its factors, two a
    tensor, back to back. The state comes home once, as an attribute's reading brings it."""
    var found = List[Float32]()
    if _torch(slot[].kind):
        _download_moments(slot, 0)
        slot[].groups[0].pristine = False
        ref g = slot[].groups[0]
        found.append(Float32(g.t + 1))
        found.append(Float32(1))
        _append_padded(found, g.m, g.n_total)
        _append_padded(found, g.v, g.n_total)
        _append_padded(found, g.vmax, g.n_total)
        for j in range(g.count):  # small-loop(the group's tensors)
            found.append(Float32(Int(g.init[j])) if j < len(g.init) else Float32(0))
        return found^
    _seq_sync(slot)
    var t = Int(slot[].words[0])
    found.append(Float32(t + 1))
    found.append(slot[].sc[2] if slot[].kind == OPTIM_NADAM and t > 0 else Float32(1))
    if slot[].kind == OPTIM_ADAFACTOR:
        for k in range(len(slot[].slots)):  # driver-loop: over the tensors' factors
            _append_f32(found, slot[].slots[k])
        return found^
    for k in range(3):  # small-loop(the state slots)
        if k < len(slot[].slots):
            _append_padded(found, slot[].slots[k], slot[].n_total)
        else:
            _append_padded(found, List[Float32](), slot[].n_total)
    for _ in range(len(slot[].sizes)):  # small-loop(the tensors)
        found.append(Float32(1))
    return found^


def _append_padded(mut words: List[Float32], buffer: List[Float32], n: Int):
    """`buffer`, or n zeros where the state holds none yet."""
    if len(buffer) == n:
        _append_f32(words, buffer)
        return
    words.resize(len(words) + n, Float32(0))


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
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved(slot, call)
        else:
            _export(slot, call)
        return 0
    if operation == MEMBER_OP_IMPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _import_saved(slot, call, saved_part(call[]))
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
        _torch_key(spec.keys[k], spec.values[k], kind, gi, gw, h, betas_given)


def _torch_key(key: String, v: SchemaValue, kind: Int, gi: Int, gw: String, mut h: OptHyper,
               mut betas_given: Bool) raises:
    """ONE KEY of a torch-trio group's options into its hyper words (lane w667: `_apply_torch`'s body for one key, and
    `set_group_option`'s): torch's per-group options of SGD (lr, momentum, dampening, weight_decay, nesterov, maximize)
    and Adam / AdamW (lr, betas, eps, weight_decay, maximize; torch 2.11 sgd.py / adam.py `defaults`), each read at
    every step from the group's hyper (`_fill_step`: `req.hyper = g.hyper`), so no kernel changes. Admission only."""
    if key == "beta1" or key == "beta2":
        raise Error("ValueError: " + gw + ": give 'betas' as a pair (beta1, beta2)")
    if key == "maximize":
        # lane w667: torch's `maximize` is a per-group default (sgd.py / adam.py), read from the group's hyper by the
        # step's kernels (training/optimizer_public.mojo), so a group may take its own
        h.maximize = v.number != 0.0
        return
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


