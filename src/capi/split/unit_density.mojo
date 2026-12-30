# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSITY AND HIERARCHY FAMILY UNIT of the split C library (lane w981, 2026-12-28: cut out of the cluster unit,
whose host compile took 231 s; capi/split/unit_cluster.mojo CUT ON 2026-12-28; core/split_unit.mojo): Density, Hdbscan
and Hierarchy (dbscan/member_route_rows_density.mojo: Density's kind rule, Hierarchy's route word), with
core/member_route_resolve.mojo's statements for them, and the cluster.hierarchy function tables (lane w530-t9: linkage,
fcluster, cophenet, leaves_list, inconsistent and the tree functions on the agglomerative body this unit compiles).
Exports `mjunit_density_v1` only.

WHAT IT HOLDS. The kernel density, DBSCAN, HDBSCAN and hierarchy entries and their three members. The three are one
unit because Hierarchy's labeled reference is DBSCAN's entry and HDBSCAN runs the hierarchy's linkage bodies; the
hierarchy tables run the body the Hierarchy member runs. The neighbor entries two of the rows name are the nbr stack
unit's, asked once per route. So an edit of a k-means or mixture fit, of a neighbors member or of a spectral solver
does not rebuild this unit.

WHAT A CALL PAYS. Nothing new: a route, Density's kind and Hierarchy's route word are asked of this unit once per
construction, as they were asked of the cluster unit (the front asks the kind only of Density and the words only of
Hierarchy: one or two unit calls fewer per construction of the others); the admission, model file and schema seams are
answered by modules this unit alone compiles (hdbscan/member_admit_density.mojo, dbscan/archive_unit_density.mojo:
lane w1083), with fewer compares before them than the one root had."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM,
    SPLIT_OP_FN_ROUTE, SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan,
    split_put_result, split_unit_fail, split_not_here, split_table_at,
)
from core.split_unit_names import SPLIT_UNIT_DENSITY
# lane w1110d: the derivative rules of cluster.hierarchy live with it (hierarchy/rule_rows_hierarchy.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from hierarchy.rule_rows_hierarchy import rule_rows_hierarchy
from hierarchy.rule_rows_merges import rule_rows_merges
# this unit's function tables (mojolearn.hierarchy.functions.v1 and the tree functions' table of the one rows file) and
# their packed rows (core/function_schema_rows_density.mojo, generated)
from core.split_unit_fn import split_put_function_route
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_density import function_schema_rows_density
from hierarchy.function_rows_hierarchy import fn_hierarchy_route_serves, fn_hierarchy_route
# this unit's estimators' packed schema rows (core/member_schema_rows_density.mojo, generated), answered to
# SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_density import schema_rows_density
from dbscan.member_route_rows_density import (
    dens_route_serves, dens_route_refusal, dens_route, dens_new_kind, dens_route_words,
)
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from dbscan.archive_unit_density import archive_unit_density_answer
from hdbscan.member_admit_density import member_admit_density_answer
from core.split_hooks_density import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses; each family
    module answers its own seams (`*_answer`: True when the seam is its). The cluster root's order for these seams."""
    var seam = split_int(pp, np, 0)
    # the per-public-call admission answers first, then per param admission, per save / load
    if member_admit_density_answer(seam, aa, na, pp, np):
        return
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_density.mojo)
        return
    if archive_unit_density_answer(seam, aa, na, pp, np):
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # lane w530-t9: twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_density(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_density(split_int(pp, np, 1)), aa, na)
        return
    raise split_not_here("density", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    """This unit's function tables (lane w530-t9), once per function per process."""
    var table = split_table_at(table_at)
    if fn_hierarchy_route_serves(table[]):
        split_put_function_route(route_at, fn_hierarchy_route(table[]))
    else:
        raise split_not_here("density", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first (per public call), before HELLO
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_DENSITY, aa, na)
        return
    if operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_hierarchy(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: Birch, FeatureAgglomeration
            handled = rule_rows_merges(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
        return
    var family = split_int(pp, np, 0)
    if not dens_route_serves(family):
        raise split_not_here("density", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), dens_route_refusal(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), dens_route(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, dens_new_kind(family, split_int(pp, np, 1), split_int(pp, np, 2)))
    elif operation == SPLIT_OP_WORDS:
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        dens_route_words(family, split_int(pp, np, 1), words[])
    else:
        raise split_not_here("density", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all): the cluster unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK


@export
def mjunit_density_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
