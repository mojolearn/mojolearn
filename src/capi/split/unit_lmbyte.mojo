# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BYTE-LM UNIT of the split C library (lane split-build round 3, 2026-12-08: the language unit, measured 14.5 GiB,
split by rows file; core/split_unit.mojo): LmByte (lm2), the byte_lm function table, the byte-LM schema hooks, and the
front's byte-LM seams (core/seam_language.mojo: save, load, digest). core/member_route_resolve.mojo's and
core/function_route_rows.mojo's statements for them. Exports `mjunit_lmbyte_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.device_route import DeviceRoute
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM,
    SEAM_SCHEMA_HOOK, SEAM_BYTE_LM_MODEL_SAVE, SEAM_BYTE_LM_FROM_CHECKPOINT, SEAM_BYTE_LM_DIGEST,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_LMBYTE
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_lmbyte.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_lmbyte import schema_rows_lmbyte
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_lmbyte.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_lmbyte import function_schema_rows_lmbyte
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_lmbyte import verify_lmbyte_answer
from core.split_unit_fn import split_put_function_route
from core.split_hooks_lmbyte import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from training.member_route_rows_lm2 import lm2_route_serves, lm2_route, lm2_route_refusal
from training.function_rows_lm2b import fn_lm2b_route_serves, fn_lm2b_route
from training.byte_lm_member import byte_lm_model_save, byte_lm_trainer_from_checkpoint_bytes, byte_lm_member_digest
from core.split_unit import SEAM_BYTE_LM_CONFIG_FINISH
from training.byte_lm_schema import byte_lm_config_finish
# lane w57-trainer (2026-12-13): a LanguageModelTrainer state's typed copy for the CrossVendor family's trainers
# (training/seam_byte_lm_state.mojo's split form; this unit imports the member directly, never that seam module)
from core.seam_ids_w57 import SEAM_BYTE_LM_STATE_COPY
from training.byte_lm_trainer_core import ByteCoreData
from training.byte_lm_member import byte_lm_trainer_state_copy
# lane w540-p4: a LanguageModelTrainer(devices=)'s training cell, read by the CrossVendor family's Worker / state_hash
from core.seam_ids_w57 import SEAM_BYTE_LM_PARALLEL_CELL
from training.byte_lm_member import byte_lm_parallel_cell_of


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)
    elif seam == SEAM_BYTE_LM_MODEL_SAVE:
        MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            byte_lm_model_save(split_int(pp, np, 1)))
    elif seam == SEAM_BYTE_LM_FROM_CHECKPOINT:
        var route = MutPointer[DeviceRoute, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        split_put_result(result, byte_lm_trainer_from_checkpoint_bytes(split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), route[]))
    elif seam == SEAM_BYTE_LM_DIGEST:
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            byte_lm_member_digest(split_int(pp, np, 1), split_int(pp, np, 2) != 0))
    elif seam == SEAM_BYTE_LM_CONFIG_FINISH:
        # the schema table's finish for LanguageModelConfig (core/seam_language.mojo): once per construction
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        byte_lm_config_finish(split_int(pp, np, 1), words[])
    elif seam == SEAM_BYTE_LM_STATE_COPY:
        # once per LanguageModelTrainer(devices=) cell / cross_vendor.Worker built from a LanguageModelTrainer state
        MutPointer[ByteCoreData, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            byte_lm_trainer_state_copy(split_int(pp, np, 1)))
    elif seam == SEAM_BYTE_LM_PARALLEL_CELL:
        # lane w540-p4: a Worker's trainer / state_hash(trainer=): the training cell of a trainer made with devices
        split_put_result(result, byte_lm_parallel_cell_of(split_int(pp, np, 1)))
    else:
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_lmbyte(split_int(pp, np, 1)), aa, na)
            return
        if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
            schema_rows_put(function_schema_rows_lmbyte(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
            return
        raise split_not_here("lmbyte", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was fourth)
        _seam(aa, na, pp, np, result)
        return
    if operation == SPLIT_OP_VERIFY:
        verify_lmbyte_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_lmbyte.mojo)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LMBYTE, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if not fn_lm2b_route_serves(table[]):
            raise split_not_here("lmbyte", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_lm2b_route(table[]))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        var family = split_int(pp, np, 0)
        if not lm2_route_serves(family):
            raise split_not_here("lmbyte", "the " + member_family_name(family) + " member family")
        if operation == SPLIT_OP_REFUSAL:
            split_put_text(split_int(aa, na, 0), lm2_route_refusal(family, split_int(pp, np, 2), split_int(pp, np, 3),
                split_int(pp, np, 4)))
        elif operation == SPLIT_OP_ROUTE:
            split_put_plan(split_int(aa, na, 0), split_with_kind(lm2_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
        else:
            raise split_not_here("lmbyte", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_lmbyte_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
