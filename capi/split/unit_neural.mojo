# SPDX-License-Identifier: Apache-2.0
"""THE NEURAL FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo): the route rows
of Mlp, Sequence, Cnn, Forecast, ForecastSeq (core/member_route_rows_fam2g.mojo), NnSession (nn1), NnSequential and
NnLayer (nn2a, nn-cnn, nn-graph by kind), NnBlock (nn3), NnOptim, NnSchedule, NnGenerator (nn2b), NnScvi (nnscvi), and
the function tables of nn1 and nn2b, with every member and kernel they import. Built as its own
`mojo build --emit shared-lib -j 1` (libmojolearn_unit_neural<suffix>) by `tools/ops/capi_build.sh --split`; it exports
ONE symbol, `mjunit_neural_v1`, and no mojolearn_* symbol.

THE STATEMENTS ARE THE SINGLE LIBRARY'S. Each operation runs, for this unit's families, exactly the dispatch of
core/member_route_resolve.mojo (`member_route_refusal`'s family rules, `_member_route_rows`, `_nn_layer_rows`,
`_nn_layer_refusal`, `member_route_new_kind`) and of core/function_route_rows.mojo (`function_rows_route`), in the same
order, calling the same rows functions; the front asks only for a family or table tools/ops/capi_units.json gives this
unit (tools/ops/capi_split.py checks the map against the rows). Once per state's construction or route question and
once per function plan; nothing here runs per call.

LATE-BOUND MEMBERS (core/member_late_entry.mojo): NnScvi's member entry is published at HELLO, before any route of
this unit is asked, as core/member_state_ops.mojo `member_state_publish_late` does before a construction.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import MEMBER_FAMILY_NN_LAYER, MEMBER_FAMILY_NN_SCVI, member_family_name
from core.member_late_entry import member_late_publish
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_function_route, split_put_result,
    split_unit_fail,
)
from core.split_unit_map import SPLIT_UNIT_NEURAL
from core.member_route_rows_fam2g import fam2g_route_serves, fam2g_route
from core.member_route_rows_nn1 import nn1_route_serves, nn1_route
from core.member_route_rows_nn3 import nn3_route_serves, nn3_route
from core.member_route_rows_nn2b import nn2b_route_serves, nn2b_route, nn2b_route_refusal
from core.member_route_rows_nn2a import nn2a_route_serves, nn2a_route, nn2a_route_refusal, nn2a_layer_kind_served
from core.member_route_rows_nncnn import nncnn_route, nncnn_route_refusal, nncnn_kind_served
from core.member_route_rows_nngraph import nngraph_route_serves, nngraph_route, nngraph_route_refusal
from core.member_route_rows_nnscvi import nnscvi_route_serves, nnscvi_route, nnscvi_route_refusal
from core.function_rows_nn1 import fn_nn1_route_serves, fn_nn1_route
from core.function_rows_nn2b import fn_nn2b_route_serves, fn_nn2b_route
# NnScvi's member (late-bound: core/member_late_entry.mojo)
from autograd.scvi_member import scvi_member_v2
# the front's calls into this unit (core/seam_neural.mojo, core/seam_nn_optim.mojo: SPLIT_OP_SEAM), answered with the
# direct calls those modules make in the single library
from core.archive_member_common import ArchiveLoad
from core.device_route import DeviceRoute
from core.member_schema_types import SchemaValue
from core.split_unit import (
    SPLIT_OP_SEAM, SEAM_SCVI_SETTINGS, SEAM_SCVI_DEVICE_SET, SEAM_SCVI_FILE_BYTES, SEAM_SCVI_ARCHIVE_LOAD,
    SEAM_SEQUENTIAL_MODEL_BYTES, SEAM_OPTIM_DEVICE_SET, SEAM_SCHEMA_HOOK, split_not_here,
)
from core.split_hooks_neural import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from autograd.scvi_member import scvi_member_settings, scvi_member_device_set, scvi_member_file_bytes
from autograd.scvi_archive import scvi_archive_load
from sequence.sequential_member import sequential_model_bytes
from training.optim_member import optim_member_device_set


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_neural.mojo)
    elif seam == SEAM_SCVI_SETTINGS:
        var keys = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var values = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        scvi_member_settings(split_int(pp, np, 1), keys[], values[])
    elif seam == SEAM_SCVI_DEVICE_SET:
        var device = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        scvi_member_device_set(split_int(pp, np, 1), device[])
    elif seam == SEAM_SCVI_FILE_BYTES:
        MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            scvi_member_file_bytes(split_int(pp, np, 1)))
    elif seam == SEAM_SCVI_ARCHIVE_LOAD:
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = scvi_archive_load(
            split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
    elif seam == SEAM_SEQUENTIAL_MODEL_BYTES:
        var route = MutPointer[DeviceRoute, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = (
            sequential_model_bytes(route[], split_int(pp, np, 1)))
    elif seam == SEAM_OPTIM_DEVICE_SET:
        var word = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        optim_member_device_set(split_int(pp, np, 1), word[], split_int(pp, np, 2))
    else:
        raise split_not_here("neural", "seam " + String(seam))

#: core/member_route_resolve.mojo MEMBER_ROUTE_KIND_NONE.
comptime _KIND_NONE = -1


@always_inline
def _with_kind(var plan: MemberPlan, kind: Int) -> MemberPlan:
    """core/member_route_resolve.mojo `_with_kind`."""
    if kind >= 0:
        plan.kind = kind
    return plan^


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
    """`member_route_refusal`'s family rules for this unit's families, in the resolver's order (the library's own
    rules and the not-routed words are the front's)."""
    if nn2b_route_serves(family):
        return nn2b_route_refusal(family, device, mode, vendor)
    if family == MEMBER_FAMILY_NN_LAYER:
        return _nn_layer_refusal(kind, device, mode, vendor)
    if nn2a_route_serves(family):
        return nn2a_route_refusal(family, device, mode, vendor)
    if nnscvi_route_serves(family):
        return nnscvi_route_refusal(family, device, mode, vendor)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`_member_route_rows` for this unit's families, in the resolver's order."""
    if fam2g_route_serves(family):
        return _with_kind(fam2g_route(family, device, mode, vendor), kind)
    if nn1_route_serves(family):
        return _with_kind(nn1_route(family, device, mode, vendor), kind)
    if nn3_route_serves(family):
        return _with_kind(nn3_route(family, device, mode, vendor), kind)
    if nn2b_route_serves(family):
        return _with_kind(nn2b_route(family, device, mode, vendor), kind)
    if family == MEMBER_FAMILY_NN_LAYER:
        var rows = _nn_layer_rows(kind)
        if rows == 0:
            return _with_kind(nncnn_route(family, device, mode, vendor), kind)
        if rows == 1:
            return nngraph_route(family, kind, device, mode, vendor)  # sets plan.kind itself
        if rows == 2:
            return _with_kind(nn2a_route(family, device, mode, vendor), kind)
        raise Error(_nn_layer_refusal(kind, device, mode, vendor))
    if nn2a_route_serves(family):
        return _with_kind(nn2a_route(family, device, mode, vendor), kind)
    if nnscvi_route_serves(family):
        return _with_kind(nnscvi_route(family, device, mode, vendor), kind)
    raise Error("RuntimeError: mojolearn core: the " + member_family_name(family) + " member family (" + String(family)
        + ") is not in the neural unit (tools/ops/capi_units.json and the rows differ)")


def _new_kind(family: Int, params: Int, count: Int) -> Int:
    """`member_route_new_kind` for this unit's kind-dependent family (NnLayer: NEW word 0)."""
    if family == MEMBER_FAMILY_NN_LAYER and params != 0 and count >= 1:
        return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])
    return _KIND_NONE


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NEURAL, aa, na)
        member_late_publish(MEMBER_FAMILY_NN_SCVI, scvi_member_v2)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, _new_kind(split_int(pp, np, 0), split_int(pp, np, 1), split_int(pp, np, 2)))
    elif operation == SPLIT_OP_WORDS:
        pass  # no family of this unit has route words (core/member_route_resolve.mojo `member_route_words`)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        if fn_nn1_route_serves(table[]):
            split_put_function_route(split_int(aa, na, 1), fn_nn1_route(table[]))
        elif fn_nn2b_route_serves(table[]):
            split_put_function_route(split_int(aa, na, 1), fn_nn2b_route(table[]))
        else:
            raise Error("RuntimeError: mojolearn core: the function entry table '" + table[] + "' is not in the neural "
                + "unit (tools/ops/capi_units.json and the rows differ)")
        split_put_result(result, 1)
    elif operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    else:
        raise Error("RuntimeError: mojolearn core: the neural unit has no operation " + String(operation))


@export
def mjunit_neural_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                     sink: NativeDescriptorError) abi("C") -> Int:
    """The neural unit's entry (core/split_unit.mojo SPLIT_OP_*): 0, or 1 with the refusal in the caller's sink."""
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
