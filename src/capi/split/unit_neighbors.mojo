# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBORS FAMILY UNIT of the split C library (lane w981, 2026-12-28: cut out of the cluster unit, whose host
compile took 231 s; capi/split/unit_cluster.mojo CUT ON 2026-12-28; core/split_unit.mojo): Neighbors and XNeighbors
(cluster/member_route_rows_fam2d.mojo: XNeighbors' kind rule and route words) and Graph (lane untangle2-meta), with
core/member_route_resolve.mojo's statements for them. No function table. Exports `mjunit_neighbors_v1` only.

WHAT IT HOLDS. The three members (cluster/neighbors_member.mojo, cluster/xneighbors_member.mojo,
cluster/graph_member.mojo). Their kernel entries are not here: the neighbor searches are the nbr STACK unit's
(capi/split/unit_nbr.mojo), asked once per route through neighbors/seam_entries.mojo, as before; KernelPCA's
eigensolver is the linalg stack's and its pre-image map the kernel unit's, each asked once per route. So an edit of a
clustering fit, a mixture, a hierarchy or a spectral solver rebuilds no neighbors member, and the reverse.

WHAT A CALL PAYS. Nothing new: a route, XNeighbors' kind and its route words are asked of this unit once per
construction, as they were asked of the cluster unit (the front asks the kind and the words only of XNeighbors: one
or two unit calls fewer per construction of a Neighbors or a Graph); the admission, model file, outlier-label and
schema seams are answered by modules this unit alone compiles (cluster/member_admit_neighbors.mojo,
cluster/archive_unit_neighbors.mojo: lane w1083), with fewer compares before them than the one root had."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM,
    SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail,
    split_not_here, split_with_kind,
)
from core.split_unit_names import SPLIT_UNIT_NEIGHBORS
# this unit's estimators' packed schema rows (core/member_schema_rows_neighbors.mojo, generated), answered to
# SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_neighbors import schema_rows_neighbors
from cluster.member_route_rows_fam2d import (
    fam2d_route_serves, fam2d_route_refusal, fam2d_route, fam2d_new_kind, fam2d_route_words,
)
# lane untangle2-meta (2026-12-09, O5): Graph (cluster/ code since lane untangle2-map): its rows (no kind rule, no
# route words: core/member_route_resolve.mojo's `_with_kind` over its row) and its admission answer, unchanged
from cluster.member_route_rows_graph import graph_route_serves, graph_route_refusal, graph_route
from cluster.member_admit_stats import member_admit_stats_answer
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from cluster.archive_unit_neighbors import archive_unit_neighbors_answer
from cluster.member_admit_neighbors import member_admit_neighbors_answer
from cluster.front_seam_answer import front_seam_cluster_answer  # lane untangle-front: the outlier-label block
from core.split_hooks_neighbors import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
# lanes w1249 and w1250: the derivative rules of the nearest rows' classes (neighbors/rule_rows_neighbors.mojo), and of the indexes, the
# imputer and a graph's groups (neighbors/rule_rows_searches.mojo), live with them and are answered here (core/split_unit.mojo
# SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from neighbors.rule_rows_neighbors import rule_rows_neighbors
from neighbors.rule_rows_searches import rule_rows_searches


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses; each family
    module answers its own seams (`*_answer`: True when the seam is its). The cluster root's order for these seams."""
    var seam = split_int(pp, np, 0)
    # the per-public-call admission answers first, then per param admission, per save / load
    if member_admit_neighbors_answer(seam, aa, na, pp, np):
        return
    if member_admit_stats_answer(seam, aa, na, pp, np):  # lane untangle2-meta: Graph's X-shape rule (SEAM_ADMIT_SHAPE)
        return
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_neighbors.mojo)
        return
    if archive_unit_neighbors_answer(seam, aa, na, pp, np):
        return
    if front_seam_cluster_answer(seam, aa, na, pp, np):  # lane untangle-front: core/seam_door_family.mojo (440)
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_neighbors(split_int(pp, np, 1)), aa, na)
        return
    raise split_not_here("neighbors", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first (per public call), before HELLO
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NEIGHBORS, aa, na)
        return
    if operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var ask = rule_ask_at(split_int(aa, na, 0))
        var handled = rule_rows_neighbors(split_int(pp, np, 0), ask[], made[]) or rule_rows_searches(split_int(pp, np, 0), ask[], made[])
        split_put_result(result, 1 if handled else 0)
        return
    var family = split_int(pp, np, 0)
    if not fam2d_route_serves(family):
        # Graph (lane untangle2-meta, O5: asked only after the neighbors families, so their route questions pay no added
        # compare), as the stats unit answered it (no kind rule, no route words)
        if not graph_route_serves(family):
            raise split_not_here("neighbors", "the " + member_family_name(family) + " member family")
        if operation == SPLIT_OP_REFUSAL:
            split_put_text(split_int(aa, na, 0), graph_route_refusal(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)))
        elif operation == SPLIT_OP_ROUTE:
            split_put_plan(split_int(aa, na, 0), split_with_kind(graph_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
        elif operation == SPLIT_OP_NEW_KIND:
            split_put_result(result, -1)  # no kind-dependent rule (core/member_route_resolve.mojo MEMBER_ROUTE_KIND_NONE)
        elif operation == SPLIT_OP_WORDS:
            pass  # no route words
        else:
            raise split_not_here("neighbors", "operation " + String(operation))
        return
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), fam2d_route_refusal(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), fam2d_route(family, split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, fam2d_new_kind(family, split_int(pp, np, 1), split_int(pp, np, 2)))
    elif operation == SPLIT_OP_WORDS:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        fam2d_route_words(family, split_int(pp, np, 1), plan[], words[])
    else:
        raise split_not_here("neighbors", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all): the cluster unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK


@export
def mjunit_neighbors_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
