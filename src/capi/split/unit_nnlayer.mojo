# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL LAYERS UNIT of the split C library (lane split-build round 3, 2026-12-08: from the neural unit, split by
rows file; core/split_unit.mojo): NnSequential and NnLayer by kind (nn2a, nn-cnn, nn-graph: one unit, since NnLayer's
route depends on its kind across the three rows files), their schema hooks and the archive's Sequential model bytes
(core/seam_neural.mojo), with core/member_route_resolve.mojo's statements (`_nn_layer_rows`, `_nn_layer_refusal`) for
them. Exports `mjunit_nnlayer_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.device_route import DeviceRoute
from core.member_families import MEMBER_FAMILY_NN_LAYER, member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM,
    SEAM_SCHEMA_HOOK, SEAM_SEQUENTIAL_MODEL_BYTES, split_int, split_unit_hello, split_put_text, split_put_plan,
    split_put_result, split_unit_fail, split_with_kind, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_NNLAYER
# lane w1110e: the layers' derivative rule (a layer's own backward) lives with them (sequence/rule_rows_layers.mojo) and is answered
# here (core/split_unit.mojo SPLIT_OP_RULE), for the unit nnsession's blocks too (capi/split/front/autograd/rule_rows.mojo `_beside`)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from sequence.rule_rows_layers import rule_rows_layers
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_nnlayer.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_nnlayer import schema_rows_nnlayer
from core.split_hooks_nnlayer import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from sequence.member_route_rows_nn2a import nn2a_route_serves, nn2a_route, nn2a_route_refusal, nn2a_layer_kind_served
from x_cnn.member_route_rows_nncnn import nncnn_route, nncnn_route_refusal, nncnn_kind_served
from x_cnn.member_route_rows_nngraph import nngraph_route_serves, nngraph_route, nngraph_route_refusal
from sequence.sequential_member import (
    sequential_model_bytes, sequential_recipe_into, sequential_recipe_load, sequential_file_report,
)
from core.native_json_value import JsonDoc
from core.model_verify_report import VerifyGiven
from core.seam_ids_nnrt import SEAM_NN_SEQ_RECIPE_INTO, SEAM_NN_SEQ_RECIPE_LOAD, SEAM_NN_SEQ_FILE_REPORT
from sequence.archive_unit_nnlayer import archive_unit_nnlayer_answer
from sequence.front_seam_answer import front_seam_nnlayer_answer  # lane untangle-front: core/seam_door_family.mojo

comptime _KIND_NONE = -1


def _nn_layer_rows(kind: Int) -> Int:
    """core/member_route_resolve.mojo `_nn_layer_rows`: 0 nn-cnn's rows, 1 nn-graph's, 2 nn2a's, -1 none."""
    if nncnn_kind_served(kind):
        return 0
    if nngraph_route_serves(MEMBER_FAMILY_NN_LAYER, kind):
        return 1
    if nn2a_layer_kind_served(kind):
        return 2
    return -1


def _nn_layer_refusal(kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """core/member_route_resolve.mojo `_nn_layer_refusal`."""
    var rows = _nn_layer_rows(kind)
    if rows == 0:
        return nncnn_route_refusal(MEMBER_FAMILY_NN_LAYER, device, mode, vendor)
    if rows == 1:
        return nngraph_route_refusal(MEMBER_FAMILY_NN_LAYER, kind, device, mode, vendor)
    if rows == 2:
        return nn2a_route_refusal(MEMBER_FAMILY_NN_LAYER, device, mode, vendor)
    if kind == _KIND_NONE:
        return ("ValueError: mojolearn core: the " + member_family_name(MEMBER_FAMILY_NN_LAYER) + " member family's "
            + "route depends on the estimator's kind (NEW word 0), and none was given")
    return ("ValueError: mojolearn core: the " + member_family_name(MEMBER_FAMILY_NN_LAYER) + " member family has no "
        + "kind " + String(kind))


def _refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    if family == MEMBER_FAMILY_NN_LAYER:
        return _nn_layer_refusal(kind, device, mode, vendor)
    if nn2a_route_serves(family):
        return nn2a_route_refusal(family, device, mode, vendor)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if family == MEMBER_FAMILY_NN_LAYER:
        var rows = _nn_layer_rows(kind)
        if rows == 0:
            return split_with_kind(nncnn_route(family, device, mode, vendor), kind)
        if rows == 1:
            return nngraph_route(family, kind, device, mode, vendor)  # sets plan.kind itself
        if rows == 2:
            return split_with_kind(nn2a_route(family, device, mode, vendor), kind)
        raise Error(_nn_layer_refusal(kind, device, mode, vendor))
    if nn2a_route_serves(family):
        return split_with_kind(nn2a_route(family, device, mode, vendor), kind)
    raise split_not_here("nnlayer", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was third)
        var seam = split_int(pp, np, 0)
        if seam == SEAM_SCHEMA_HOOK:
            split_hooks_answer(aa, na, pp, np)
        elif seam == SEAM_SEQUENTIAL_MODEL_BYTES:
            var route = MutPointer[DeviceRoute, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = (
                sequential_model_bytes(route[], split_int(pp, np, 1)))
        elif seam == SEAM_NN_SEQ_RECIPE_INTO:  # split-stack-nn W12: the recipe tools' and verify_model's Sequential
            sequential_recipe_into(split_int(pp, np, 1),
                MutPointer[JsonDoc, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[], split_int(pp, np, 2))
        elif seam == SEAM_NN_SEQ_RECIPE_LOAD:
            sequential_recipe_load(split_int(pp, np, 1),
                MutPointer[JsonDoc, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[], split_int(pp, np, 2))
        elif seam == SEAM_NN_SEQ_FILE_REPORT:
            # addresses: route, path, sha256, execution device, VerifyGiven, the caller's String; ints: nbytes, seed,
            # rows, id range, graph nodes, graph edges (sequence/seam_nn_sequential.mojo split form)
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))[] = sequential_file_report(
                MutPointer[DeviceRoute, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[],
                MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[],
                MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[],
                split_int(pp, np, 1),
                MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[],
                split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 5),
                split_int(pp, np, 6),
                MutPointer[VerifyGiven, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))[])
        elif front_seam_nnlayer_answer(seam, aa, na, pp, np):  # lane untangle-front: Sequential.layers (443)
            pass
        elif not archive_unit_nnlayer_answer(seam, aa, na, pp, np):  # split-seams-b: core/seam_archive.mojo
            if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
                schema_rows_put(schema_rows_nnlayer(split_int(pp, np, 1)), aa, na)
                return
            raise split_not_here("nnlayer", "seam " + String(seam))
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNLAYER, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        # core/member_route_resolve.mojo `member_route_new_kind` for NnLayer: NEW word 0
        var params = split_int(pp, np, 1)
        var kind = _KIND_NONE
        if split_int(pp, np, 0) == MEMBER_FAMILY_NN_LAYER and params != 0 and split_int(pp, np, 2) >= 1:
            kind = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])
        split_put_result(result, kind)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_layers(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("nnlayer", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnlayer_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
