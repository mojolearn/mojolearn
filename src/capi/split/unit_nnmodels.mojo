# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL ESTIMATORS UNIT of the split C library (lane split-build round 3, 2026-12-08: the neural unit, over
16 GiB before code generation, split by rows file; core/split_unit.mojo): Mlp, Sequence, Cnn, ForecastSeq
(sequence/member_route_rows_fam2g.mojo), Forecast (tsa/member_route_rows_forecast.mojo, its rows beside the series
code it names: lane layer-seq) and their schema hooks, with core/member_route_resolve.mojo's statements for them.
Exports `mjunit_nnmodels_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_with_kind,
    split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_NNMODELS
# lane w1110e: the perceptrons' derivative rule lives with them (sequence/rule_rows_perceptron.mojo) and is answered here
# (core/split_unit.mojo SPLIT_OP_RULE); the forecasters' are the unit series' (capi/split/front/autograd/rule_rows.mojo `_beside`)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from sequence.rule_rows_perceptron import rule_rows_perceptron
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_nnmodels.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_nnmodels import schema_rows_nnmodels
from core.split_hooks_nnmodels import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from sequence.member_route_rows_fam2g import fam2g_route_serves, fam2g_route
from tsa.member_route_rows_forecast import forecast_route_serves, forecast_route
# the host door's Sequence state_dict seams (seams-a ids 37, 38), answered directly
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.result_array import ResultArray
from core.seam_ids_a import SEAM_SEQUENCE_STATE_DICT, SEAM_SEQUENCE_LOAD_STATE_DICT
from sequence.sequence_state_dict import sequence_state_dict, sequence_load_state_dict
from tsa.archive_unit_arima import archive_unit_arima_answer
from sequence.member_admit_nnmodels import member_admit_nnmodels_answer
from sequence.sequence_steps_run import sequence_steps_run_answer


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        # audit2-seams (2026-12-09): SEAM first of the operations (was third), and in it by how often each is asked:
        # the admission (62 per public call, 68 per shape read), the step words (74 / 75 per fit or score with
        # lengths), state_dict (per call), then the schema hooks (per param admission) and the archive (save / load)
        var seam = split_int(pp, np, 0)
        if member_admit_nnmodels_answer(seam, aa, na, pp, np):  # split-seams-b: core/seam_admit.mojo
            pass
        elif sequence_steps_run_answer(seam, aa, na, pp, np):  # split-seams-b: core/seam_seq_steps.mojo
            pass
        elif seam == SEAM_SEQUENCE_STATE_DICT:
            # the host door's Sequence state_dict (core/seam_sequence.mojo, seams-a id 37): once per call
            sequence_state_dict(MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[],
                MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[],
                split_int(pp, np, 1),
                MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[])
        elif seam == SEAM_SEQUENCE_LOAD_STATE_DICT:
            sequence_load_state_dict(
                MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[],
                MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[],
                split_int(pp, np, 1),
                MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[],
                MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[])
        elif seam == SEAM_SCHEMA_HOOK:
            split_hooks_answer(aa, na, pp, np)
        elif not archive_unit_arima_answer(seam, aa, na, pp, np):  # split-seams-b: core/seam_archive.mojo
            if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
                schema_rows_put(schema_rows_nnmodels(split_int(pp, np, 1)), aa, na)
                return
            raise split_not_here("nnmodels", "seam " + String(seam))
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNMODELS, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # fam2g / forecast have no rule of their own in the resolver
    elif operation == SPLIT_OP_ROUTE:
        var family = split_int(pp, np, 0)
        if fam2g_route_serves(family):
            split_put_plan(split_int(aa, na, 0), split_with_kind(fam2g_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
        elif forecast_route_serves(family):
            split_put_plan(split_int(aa, na, 0), split_with_kind(forecast_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
        else:
            raise split_not_here("nnmodels", "the " + member_family_name(family) + " member family")
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_perceptron(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("nnmodels", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from core.experiment_guards_series import SERIES_GUARDS_OK  # Forecast, ForecastSeq


@export
def mjunit_nnmodels_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    comptime assert SERIES_GUARDS_OK, "invalid integrated experiment configuration (series guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
