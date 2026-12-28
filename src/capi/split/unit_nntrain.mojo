# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRAINING STACK UNIT of the split C library (cut out of the nnrt unit, 2026-12-15; capi/split/unit_nnrt.mojo THE
FOUR NEURAL STACK UNITS; core/split_unit.mojo): the byte-LM sessions, trainer and glue tables
(training/byte_lm_*), the cooperative byte-LM schedule table, its session cell and its release
(training/byte_lm_door_run.mojo), the training primitives, the optimizers and the nn2b function table (training/),
reached by the family units (lmbyte, meta, nnsession) through their COARSE calls only (core/seam_ids_nnrt.mojo THE
RULE): a route's entry, once per route, function plan or trainer construction. No closure of theirs holds
autograd/model.mojo or autograd/program_runtime.mojo. It serves no member family and no function table of its own
(tools/ops/capi_units.json "nntrain"). Exports `mjunit_nntrain_v1` only.

This root imports the stack's modules DIRECTLY (never autograd/seam_nnrt_entries.mojo or training/seam_byte_schedule.mojo,
whose split forms call the stack units). State: none of its own; the byte-LM session stores, the schedule sessions and
the device contexts are named shared slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNTRAIN
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_BYTE_LM_SESSIONS, NNRT_ENTRY_BYTE_LM_TRAINER, NNRT_ENTRY_BYTE_LM_GLUE,
    NNRT_ENTRY_TRAIN_PRIMITIVE, NNRT_ENTRY_OPTIMIZER, NNRT_ENTRY_NN2B_FN,
)
# lane w57-trainer (2026-12-13): the cooperative byte-LM schedule table and its session cell, asked once per
# LanguageModelTrainer(devices=) training cell's construction by the meta unit (lane w540-p4: was
# the retired multi-device byte LM trainer class's; training/seam_byte_schedule.mojo's split form); the
# sessions run on training/byte_lm.mojo, which this unit also compiles for byte_lm_native_v1
from core.seam_ids_nnrt import NNRT_ENTRY_BYTE_LM_SCHEDULE, NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL
# lane w58-finish (2026-12-13): the schedule session's destruction, which cannot raise (its own function type and its
# own seam: core/byte_lm_schedule_cell_words.mojo); asked once per trainer construction, called once per trainer free
from core.seam_ids_nnrt import SEAM_NNRT_BYTE_SCHEDULE_RELEASE
from core.byte_lm_schedule_cell_words import ByteScheduleRelease
from training.fn_entry_nn2b import nn2b_fn_entry_v1
# ONE COLUMN'S FORMS, IMPORTED IN ITS OWN BRANCH. Every entry below but nn2b's has a host form and a GPU form; each is
# imported inside the `comptime if MEMBER_ROUTE_COLUMN_HOST` branch that names it (function-local, as
# x_cnn/max_conv_arm.mojo names MAX's conv only in the build that uses it), never at module level. A module-level
# import is parsed and type-checked on every column whether or not the branch naming it is compiled. Box job
# cpc1c-0001 (2026-12-15, Linux CPU column): this unit took 350 s for 1.8 MB of code, the lmbyte unit 113 s for 1.9 MB
# in the same job. The host forms reach 136 modules (45k lines, lmbyte's size); the module-level GPU forms brought
# the unit to 384 modules (167k lines) that the CPU column never calls. In the nnrt unit before the cut those modules
# were reached by its other entries anyway, so the cost only showed once this unit stood alone.


def _release_address_of(entry: ByteScheduleRelease) -> Int:
    """The code address of the schedule session's release entry (core/split_unit.mojo `split_code_of`'s form at that
    entry's type)."""
    var held = entry
    var address = Pointer(to=held).unsafe_bitcast[Int]()[]
    _ = held
    return address


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit on its column: the same names
    autograd/seam_nnrt_entries.mojo's and training/seam_byte_schedule.mojo's single forms return."""
    if which == NNRT_ENTRY_NN2B_FN:
        return nn2b_fn_entry_v1
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from training.byte_lm_host_session_entry import byte_lm_host_sessions_v1
        from training.byte_lm_host_trainer_dispatch import host_trainer_native_v1
        from training.byte_lm_host_glue_entry import byte_lm_host_glue_v1
        from training.host.native_primitive_dispatch import host_primitive_v1
        from training.host.optimizer_native import optimizer_host_v1
        if which == NNRT_ENTRY_BYTE_LM_SESSIONS:
            return byte_lm_host_sessions_v1
        if which == NNRT_ENTRY_BYTE_LM_TRAINER:
            return host_trainer_native_v1
        if which == NNRT_ENTRY_BYTE_LM_GLUE:
            return byte_lm_host_glue_v1
        if which == NNRT_ENTRY_TRAIN_PRIMITIVE:
            return host_primitive_v1
        if which == NNRT_ENTRY_OPTIMIZER:
            return optimizer_host_v1
        # The cooperative schedule's sessions are GPU byte-LM code (device launches in training/byte_lm_parallel.mojo,
        # byte_lm_offload.mojo and the pools): they are named on a GPU column only, as training/
        # cross_vendor_trainer_member.mojo named `byte_lm_schedule_v1` before lane w57-trainer and still asks for them
        # (`comptime if not MEMBER_ROUTE_COLUMN_HOST`). Named on every column, the host build elaborated the device
        # kernels: box job cpc1-0002 (2026-12-13, Linux CPU, no GPU target), "target 'unknown' is not supported by
        # this build", the unit did not build. The host column refuses (split_not_here); it never asks.
    else:
        from training.byte_lm_session_entry import byte_lm_sessions_v1
        from training.byte_lm_native_dispatch import byte_lm_native_v1
        from training.byte_lm_glue_entry import byte_lm_glue_v1
        from training.native_primitive_dispatch import native_primitive_v1
        from training.optimizer_native_gpu import optimizer_gpu_v1
        from training.byte_lm_door_run import byte_lm_schedule_v1, byte_lm_schedule_cell_v1
        if which == NNRT_ENTRY_BYTE_LM_SESSIONS:
            return byte_lm_sessions_v1
        if which == NNRT_ENTRY_BYTE_LM_TRAINER:
            return byte_lm_native_v1
        if which == NNRT_ENTRY_BYTE_LM_GLUE:
            return byte_lm_glue_v1
        if which == NNRT_ENTRY_TRAIN_PRIMITIVE:
            return native_primitive_v1
        if which == NNRT_ENTRY_OPTIMIZER:
            return optimizer_gpu_v1
        if which == NNRT_ENTRY_BYTE_LM_SCHEDULE:
            return byte_lm_schedule_v1
        if which == NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL:
            return byte_lm_schedule_cell_v1
    raise split_not_here("nntrain", "entry " + String(which))


def _schedule_release_address() raises -> Int:
    # A GPU column only (the schedule entries in `_entry` above say why). The import sits directly under the
    # function's `comptime if`: Mojo refuses an import nested any deeper ("'import' statements must be at module
    # or function scope").
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise split_not_here("nntrain", "seam " + String(SEAM_NNRT_BYTE_SCHEDULE_RELEASE))
    else:
        from training.byte_lm_door_run import byte_lm_schedule_session_release_v1
        return _release_address_of(byte_lm_schedule_session_release_v1)


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    elif seam == SEAM_NNRT_BYTE_SCHEDULE_RELEASE:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _schedule_release_address()
    else:
        raise split_not_here("nntrain", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNTRAIN, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nntrain")
        raise split_not_here("nntrain", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nntrain_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
