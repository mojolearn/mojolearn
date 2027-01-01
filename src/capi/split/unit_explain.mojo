# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPLAIN FAMILY AND TREES GLUE UNIT of the split C library (lane w981, 2026-12-28: cut out of the trees unit,
whose host compile took 221 s; capi/split/unit_trees.mojo CUT ON 2026-12-28; core/split_unit.mojo): Explain
(xtrees/member_route_rows_explain.mojo: the explainers' late-bound member, published at HELLO, and ImportedTreeModel's),
with core/member_route_resolve.mojo's statements for it, and the x_trees glue entry (xtrees/glue_runs.mojo
`x_trees_glue_v1`), whose code address it hands to every route that names it. Exports `mjunit_explain_v1` only.

WHAT IT HOLDS. The glue entry is the Explain route's own entry (the image an imported model is loaded into and
predicted on, TreeSHAP's and the agnostic explainers' stages) and the `third` or `second` slot of the Forest, Tree,
ExtraTrees and Dart routes and of the META plan (the forests' auxiliary queries, the calibrated and voting stages). ONE
unit compiles it: this one, with the family whose members are written over it; the others ask for its address
(xtrees/seam_trees_glue.mojo: once per process and section, then one acquire load per route) and call it through their
route's EntryRef, as the meta unit always has. So an edit of the glue, of TreeSHAP or of the importers rebuilds this
library and not the forests' or the booster's, and an edit of a forest entry does not rebuild this one.

STATE (Care, a second binary): none is added. The glue was compiled into the trees unit and is compiled into this
one instead, once per column as before; what it keeps (its device contexts, the retained SHAP caches, the imported
models) is in the named shared slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE), as when the meta
unit called the trees unit's compile of it.

WHAT A CALL PAYS. The Explain route is asked of this unit once per construction, as it was asked of the trees unit;
the glue's address is asked once per process and section (as the META rows asked it of the trees unit) and every call
of the glue is the indirect call through the EntryRef it was."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import MEMBER_FAMILY_EXPLAIN, member_family_name
from core.member_late_entry import member_late_publish
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM,
    SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_EXPLAIN
# this unit's estimators' packed schema rows (core/member_schema_rows_explain.mojo, generated), answered to
# SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_explain import schema_rows_explain
from xtrees.member_route_rows_explain import explain_route_serves, explain_route_kind
# Explain's member (late-bound: core/member_late_entry.mojo)
from xtrees.explain_member import explain_member_v1
# this unit's schema hooks (SEAM_SCHEMA_HOOK, core/split_hooks_explain.mojo, generated into the split stage by
# tools/ops/capi_split.py from the map's hook_modules: xtrees.import_schema)
from core.split_hooks_explain import split_hooks_answer
# lane untangle2-meta: the trees glue handed to the META rows / model-selection store entries, and since lane w981 to
# the forest, tree and DART rows (xtrees/seam_trees_glue.mojo). The root names the glue DIRECTLY (never through the
# seam module, whose split form asks this unit)
from core.seam_ids_meta import SEAM_TREES_GLUE
from xtrees.glue_runs import x_trees_glue_v1


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """One call of the front or another unit (core/split_unit.mojo SPLIT_OP_SEAM): ints [seam id, words...]."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:  # per param admission of a construction (ImportedTreeModel's)
        split_hooks_answer(aa, na, pp, np)
        return
    if seam == SEAM_TREES_GLUE:
        # xtrees/seam_trees_glue.mojo (id 540): the glue's code address, asked once per process and section by the
        # rows that name it (SplitTreesGlue keeps it)
        split_put_result(result, split_code_of(x_trees_glue_v1))
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary
        schema_rows_put(schema_rows_explain(split_int(pp, np, 1)), aa, na)
        return
    raise split_not_here("explain", "seam " + String(seam))


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if explain_route_serves(family):
        return split_with_kind(explain_route_kind(family, kind, device, mode, vendor), kind)
    raise split_not_here("explain", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first, before the operations asked once per process or route
        _seam(aa, na, pp, np, result)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_EXPLAIN, aa, na)
        member_late_publish(MEMBER_FAMILY_EXPLAIN, explain_member_v1)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # no rule of its own (the trees root's `_refusal` for it)
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        raise split_not_here("explain", "operation " + String(operation) + " (it holds no function table)")


# the experiment-define refusals of this unit's families (the front root asserts all): the trees unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_trees import TREES_GUARDS_OK


@export
def mjunit_explain_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
