# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IMAGE FAMILY UNIT of the split C library (lane w860, 2026-12-25: out of the series unit; core/split_unit.mojo):
ImageFeatures (patches), and the image, ndimage, medimg, neural-operator and feature_extraction.image function tables.
core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them. It answers the filters unit's rank
filters (image/seam_ndi.mojo). Exports `mjunit_image_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_IMAGE
# lane w1110b: the derivative rules of image, medimg and ndimage live with them (image/rule_rows_image.mojo) and are answered
# here (core/split_unit.mojo SPLIT_OP_RULE); an edit of one rebuilds this unit alone
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from image.rule_rows_extractors import rule_rows_extractors
from image.rule_rows_image import rule_rows_image
# this unit's estimators' and functions' packed schema rows (generated), answered once per estimator per asking binary and
# twice per function per process
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_image import schema_rows_image
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_image import function_schema_rows_image
from core.split_unit_fn import split_put_function_route
from image.member_route_rows_patches import patches_route_serves, patches_route  # lane w742: ImageFeatures (82)
from image.function_rows_image import fn_image_route_serves, fn_image_route
# scipy.signal's rank filters (image/seam_ndi.mojo), by ndimage's own run
from core.seam_ids_series import SEAM_NDI_RANKED
from image.ndi_program import NdiProgram
from image.ndi_ranked_run import ndi_ranked_run


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit: a rank filter's run (once per call of order_filter, medfilt or medfilt2d), or a
    schema row (once per estimator per binary, twice per function per process)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NDI_RANKED:
        var program = MutPointer[NdiProgram, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        ndi_ranked_run[not MEMBER_ROUTE_COLUMN_HOST](split_int(aa, na, 0), program[], split_int(pp, np, 1) != 0,
                                                     split_int(aa, na, 2), split_int(pp, np, 2) != 0)
    elif seam == SEAM_SCHEMA_ROWS:
        schema_rows_put(schema_rows_image(split_int(pp, np, 1)), aa, na)
    elif seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_image(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
    else:
        raise split_not_here("image", "seam " + String(seam))


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if patches_route_serves(family):
        return split_with_kind(patches_route(family, device, mode, vendor), kind)
    raise split_not_here("image", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_image_route_serves(table[]):
        split_put_function_route(route_at, fn_image_route(table[]))
    else:
        raise split_not_here("image", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_IMAGE, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # no family of this unit has a refusal of its own
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_image(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: PatchExtractor
            handled = rule_rows_extractors(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("image", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_image_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
