from core.shared_slot import SharedSlot
from bindings.operation_names_density import operation_names_density
from bindings.operation_names_kmeans import operation_names_kmeans
from bindings.operation_names_km import operation_names_km
from bindings.operation_names_svm import operation_names_svm
from bindings.operation_names_xc import operation_names_xc
from bindings.operation_names_metric import operation_names_metric
from bindings.operation_names_chol import operation_names_chol
from bindings.operation_names_svc import operation_names_svc
from bindings.operation_names_gp import operation_names_gp
from bindings.operation_names_mcls import operation_names_mcls
from bindings.operation_names_mexp import operation_names_mexp
from bindings.operation_names_hdbscan import operation_names_hdbscan
from bindings.operation_names_cfa import operation_names_cfa
from bindings.operation_names_cfb import operation_names_cfb
from bindings.operation_names_mix import operation_names_mix
from bindings.operation_names_mani import operation_names_mani
from bindings.operation_names_low import operation_names_low
from bindings.operation_names_linops import operation_names_linops, operation_names_pm
from bindings.operation_names_classical import (
    operation_names_classical, CLASSICAL_LEAF_TREES_DOOR, CLASSICAL_LEAF_COMPOSITION_DOOR,
)
from bindings.operation_names_trees import operation_names_trees
from bindings.operation_names_pkpd import operation_names_pkpd
# A leaf (operation name constants only): which `trees_*` leaves are the composition door's.
from bindings.classical_door_routes import classical_composition_trees_leaf, classical_composition_classical_leaf


# ---- from bindings/operation_names_xn.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The `family_xn_*` operation names of the classical owner's code table
# (bindings/native_operation_codes.mojo reads this file once per process, at
# table fill; lane bw2-core, 2026-11-20). A leaf: no Python, no imports of an
# owner.
#
# NOT YET CODED: the owner still receives the operation NAME (the table's own
# String, never built per call) and matches it. The lane that converts this
# owner gives each name a leaf code here (`comptime <FAMILY>_OPN_<NAME upper> =
# n`, numbered by sub-owner so a group is one range test) and appends it beside
# the name (`leaves.append(...)`, the form of
# bindings/operation_names_gp.mojo); the owner then takes `operation: Int`.
# Add every name a caller can pass: a name that is missing here still runs,
# through the door's String path (one failed lookup, then the old route).


def operation_names_xn(mut names: List[String], mut leaves: List[Int]):
    """Straight-line appends, once per process."""
    names.append("family_xn_ann_cagra_fit")
    names.append("family_xn_ann_cagra_search")
    names.append("family_xn_ann_getstate")
    names.append("family_xn_ann_ivf_fit")
    names.append("family_xn_ann_pq_fit")
    names.append("family_xn_ann_pq_search")
    names.append("family_xn_ann_rabitq_fit")
    names.append("family_xn_ann_rabitq_search")
    names.append("family_xn_ann_knn_graph")
    names.append("family_xn_ann_neighbors_graph")
    names.append("family_xn_ann_refine")
    names.append("family_xn_ann_sq_fit")
    names.append("family_xn_ann_sq_search")
    names.append("family_xn_graph_connected_components")
    names.append("family_xn_graph_leiden_fit")
    names.append("family_xn_graph_leiden_fit_predict")
    names.append("family_xn_graph_louvain_fit")
    names.append("family_xn_graph_louvain_fit_predict")
    names.append("family_xn_graph_paga_fit")
    names.append("family_xn_graph_pagerank_fit")
    names.append("family_xn_graph_snn")
    names.append("family_xn_graph_svgp_fit")
    names.append("family_xn_graph_svgp_predict")
    names.append("family_xn_graph_svgp_predict_f")
    names.append("family_xn_graph_svgp_predict_y")
    names.append("family_xn_graph_svgp_score")
    names.append("family_xn_kde_fit")
    names.append("family_xn_kde_score")
    names.append("family_xn_kde_score_samples")
    names.append("family_xn_knn_clf_classes")
    names.append("family_xn_knn_clf_fit")
    names.append("family_xn_knn_clf_predict")
    names.append("family_xn_knn_clf_predict_proba")
    names.append("family_xn_knn_clf_score")
    names.append("family_xn_knn_dist_params")
    names.append("family_xn_knn_getstate")
    names.append("family_xn_knn_nn_fit")
    names.append("family_xn_knn_refusals")
    names.append("family_xn_knn_reg_fit")
    names.append("family_xn_knn_reg_predict")
    names.append("family_xn_knn_reg_score")
    names.append("family_xn_knn_release")
    names.append("family_xn_knn_setstate")
    names.append("family_xn_loc_imp_fit")
    names.append("family_xn_loc_imp_fit_transform")
    names.append("family_xn_loc_imp_transform")
    names.append("family_xn_loc_lof_decision_function")
    names.append("family_xn_loc_lof_fit")
    names.append("family_xn_loc_lof_fit_predict")
    names.append("family_xn_loc_lof_predict")
    names.append("family_xn_loc_lof_score_samples")
    names.append("family_xn_loc_nc_decision_function")
    names.append("family_xn_loc_nc_fit")
    names.append("family_xn_loc_nc_predict")
    names.append("family_xn_loc_nc_predict_log_proba")
    names.append("family_xn_loc_nc_predict_proba")
    names.append("family_xn_loc_nc_score")
    names.append("family_xn_names_achi2")
    names.append("family_xn_names_imputer")
    names.append("family_xn_names_kpca")
    names.append("family_xn_names_schi2")
    names.append("family_xn_pcs_feature_names")
    names.append("family_xn_pcs_fit")
    names.append("family_xn_pcs_fit_transform")
    names.append("family_xn_pcs_transform")
    names.append("family_xn_radius_fit")
    names.append("family_xn_radius_refusals")
    names.append("family_xn_schi2_set_weights")
    names.append("family_xn_schi2_weights")
    names.append("family_xn_semi_achi2_fit")
    names.append("family_xn_semi_achi2_fit_transform")
    names.append("family_xn_semi_achi2_transform")
    names.append("family_xn_semi_lp_fit")
    names.append("family_xn_semi_lp_predict")
    names.append("family_xn_semi_lp_predict_proba")
    names.append("family_xn_semi_lp_score")
    names.append("family_xn_semi_schi2_fit")
    names.append("family_xn_semi_schi2_fit_transform")
    names.append("family_xn_semi_schi2_transform")
    # lane chem-graph-1 (2026-11-29): the fingerprint functions (bindings/fingerprint_native_door.mojo), after
    # every older name; neighbors_operation tests their prefix after every older prefix
    names.append("family_xn_fp_pairs")
    names.append("family_xn_fp_kneighbors")
    names.append("family_xn_fp_radius")
    # lane spatial-1 (2026-11-29): the spatial-statistics door (bindings/neighbors_spatial_native_door.mojo);
    # integrator: bump MojolearnOperationCodesV<n> once per wave
    names.append("family_xn_spatial_neighbors")
    # lane sc-cyto-2 (2026-11-29): PhenoGraph (bindings/neighbors_graph_native_door.mojo, the graph owner matches
    # the name); placed after every older name by merge-wave-3 so no integration code moves
    names.append("family_xn_graph_phenograph_fit")
    names.append("family_xn_graph_phenograph_fit_predict")
    # lane spatial-2 (2026-11-29): the spatial statistics (the same door, after spatial_neighbors)
    names.append("family_xn_spatial_autocorr")
    names.append("family_xn_spatial_ripley")
    names.append("family_xn_spatial_nhood_enrichment")
    names.append("family_xn_spatial_co_occurrence")
    # lane radius-est-1 (2026-11-29): the radius estimators' fits (bindings/radius_estimators_door.mojo), after every
    # older name; neighbors_operation tests their prefix last
    names.append("family_xn_rn_clf_fit")
    names.append("family_xn_rn_reg_fit")

# ---- from bindings/operation_names_par.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The `family_par_*` operation names of the classical owner's code table
# (bindings/native_operation_codes.mojo reads this file once per process, at
# table fill; lane bw2-core, 2026-11-20). A leaf: no Python, no imports of an
# owner.
#
# NOT YET CODED: the owner still receives the operation NAME (the table's own
# String, never built per call) and matches it. The lane that converts this
# owner gives each name a leaf code here (`comptime <FAMILY>_OPN_<NAME upper> =
# n`, numbered by sub-owner so a group is one range test) and appends it beside
# the name (`leaves.append(...)`, the form of
# bindings/operation_names_gp.mojo); the owner then takes `operation: Int`.
# Add every name a caller can pass: a name that is missing here still runs,
# through the door's String path (one failed lookup, then the old route).


def operation_names_par(mut names: List[String], mut leaves: List[Int]):
    """Straight-line appends, once per process."""
    names.append("family_par_public")
    names.append("family_par_run")

# ---- from bindings/operation_names_msel.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The `family_msel_*` operation names of the classical owner's code table
# (bindings/native_operation_codes.mojo reads this file once per process, at
# table fill; lane bw2-core, 2026-11-20). A leaf: no Python, no imports of an
# owner.
#
# NOT YET CODED: the owner still receives the operation NAME (the table's own
# String, never built per call) and matches it. The lane that converts this
# owner gives each name a leaf code here (`comptime <FAMILY>_OPN_<NAME upper> =
# n`, numbered by sub-owner so a group is one range test) and appends it beside
# the name (`leaves.append(...)`, the form of
# bindings/operation_names_gp.mojo); the owner then takes `operation: Int`.
# Add every name a caller can pass: a name that is missing here still runs,
# through the door's String path (one failed lookup, then the old route).


def operation_names_msel(mut names: List[String], mut leaves: List[Int]):
    """Straight-line appends, once per process."""
    names.append("family_msel_check_cv")
    names.append("family_msel_cross_val_predict")
    names.append("family_msel_cross_val_score")
    names.append("family_msel_cross_validate")
    names.append("family_msel_default_folds")
    names.append("family_msel_delegate")
    names.append("family_msel_estimator_call")
    names.append("family_msel_estimator_clone")
    names.append("family_msel_get_scorer")
    names.append("family_msel_grid_init")
    names.append("family_msel_grid_item")
    names.append("family_msel_grid_iter")
    names.append("family_msel_grid_len")
    names.append("family_msel_learning_curve")
    names.append("family_msel_make_scorer")
    names.append("family_msel_n_splits")
    names.append("family_msel_parallel_capture")
    names.append("family_msel_parallel_initialize")
    names.append("family_msel_parallel_inventory")
    names.append("family_msel_parallel_last_run")
    names.append("family_msel_parallel_require_batch")
    names.append("family_msel_parallel_require_inventory")
    names.append("family_msel_parallel_score")
    names.append("family_msel_parallel_wire")
    names.append("family_msel_parallel_worker")
    names.append("family_msel_permutation_test_score")
    names.append("family_msel_sampler_init")
    names.append("family_msel_sampler_iter")
    names.append("family_msel_sampler_len")
    names.append("family_msel_scorer_call")
    names.append("family_msel_scorer_names")
    names.append("family_msel_scorer_repr")
    names.append("family_msel_search_classes")
    names.append("family_msel_search_estimator_type")
    names.append("family_msel_search_fit")
    names.append("family_msel_search_get_params")
    names.append("family_msel_search_init")
    names.append("family_msel_search_score")
    names.append("family_msel_search_set_params")
    names.append("family_msel_search_vendor_used")
    names.append("family_msel_split")
    names.append("family_msel_split_descriptor")
    names.append("family_msel_split_logo_at")
    names.append("family_msel_split_loo_at")
    names.append("family_msel_split_lpgo_at")
    names.append("family_msel_split_lpo_at")
    names.append("family_msel_splitter_init")
    names.append("family_msel_splitter_repr")
    names.append("family_msel_train_test_split")
    names.append("family_msel_validation_curve")

# SPDX-License-Identifier: Apache-2.0
# The one table of integer operation codes for the classical owner's door
# (lane ne1-h-labels, plan NATIVE_ENTRY_POINTS_AFTER_0866 section H, lesson
# 12: dispatch on integer codes through a table, not string chains).
#
# The Python shells (`_expansion_{neighbors,trees,metrics}.py`,
# `_metrics_impl.py`, `_forest_host.py`, `_gbdt_host.py`) passed each
# operation as a str; `classical_native_call` copied it into a Mojo String and
# matched it against a chain of exact and prefix tests, then
# bindings/family_native.mojo ran about 32 more prefix tests before the
# family owner. Now a shell reads this table once at import
# (python/mojolearn/_native_ops.py, door operation "operation_codes") and
# passes the integer code; the door reads the route, the family route and
# the name from the table (filled once per process) and calls the owner
# directly.
#
# THE LEAF COLUMN (lane bw2-core, 2026-11-20: the prefix route of the boundary
# conversion). A dispatcher that tested name prefixes and forwarded the name
# String to another owner now resolves the name ONCE to its code here, and a
# converted owner switches on the name's LEAF code (`leaves`), an integer the
# owner's own file defines (bindings/operation_names_<owner>.mojo:
# `<FAMILY>_OPN_<NAME upper>`, numbered by sub-owner so a group is one range
# test). A str caller (a shell that passes the name, the parallel driver's
# owner, model selection) is resolved by ONE dictionary lookup with its own
# str object (`operation_code`, bindings/native_operation_names_unpack.mojo);
# no String is built and no prefix chain runs for a name of the table. An
# owner that is not converted yet has `OP_LEAF_NONE` and still receives the
# operation name: the table's own String, borrowed, never built per call. A
# name the table does not hold keeps the String path (`family_route` on the
# name), which is also where an unknown name gets its error text.
#
# Codes are the index in `names` (registration order: the trees names, then
# each family owner's file); they hold within one build only, and Python
# never hard-codes them. Every `family_*` name a caller can pass belongs in
# its owner's file; `trees_*` names are in bindings/operation_names_trees.mojo
# and the `host_tree_*` names passed by code in `_operation_names` below.

#: The leaf of a name whose owner still matches the name.
comptime OP_LEAF_NONE = -1

comptime OP_ROUTE_FAMILY = 1
comptime OP_ROUTE_TREES = 2
comptime OP_ROUTE_HOST_TREE = 3
# The classical door's and its tree door's own string operations (lane
# bw2-classical): registered LAST (bindings/operation_names_classical.mojo),
# so they follow every code Python maps; never passed by code (the coded
# doors refuse this route) and never in `operation_code_names`.
comptime OP_ROUTE_CLASSICAL = 4

# Family owner routes (`family_route`), in the priority order of the former
# prefix chain of bindings/family_native.mojo.
comptime FR_UNKNOWN = 0
comptime FR_DENSITY = 1
comptime FR_PAR_PUBLIC = 2
comptime FR_PAR_RUN = 3
comptime FR_KMEANS = 4
comptime FR_KM = 5
comptime FR_SVM = 6
comptime FR_XC = 7
comptime FR_METRIC = 8
comptime FR_XN = 9
comptime FR_CHOL = 10
comptime FR_MSEL = 11
comptime FR_SVC = 12
comptime FR_GP = 13
comptime FR_MCLS = 14
comptime FR_MEXP = 15
comptime FR_HDBSCAN_PUBLIC = 16
comptime FR_CFA = 17
comptime FR_CFB = 18
comptime FR_MIX = 19
comptime FR_MANI = 20
comptime FR_LOW = 21
comptime FR_LINALG_OPS = 22
# lane pk-ode-1 (2026-11-29): the pharmacometrics functions (`family_pk_*`), served by the linalg door.
comptime FR_PKPD = 23
# `family_pm_*` (lane nlme-sim-1, 2026-11-29; owner word renumbered 23 -> 24 by merge-wave-3, after pk-ode-1's
# FR_PKPD): the pharmacometrics diagnostics, bindings/linalg_ops_pmx_door.mojo on the linalg door, after every older
# owner so the linalg owners stay one block (FR_LOW .. FR_PMX).
comptime FR_PMX = 24
# The estimator-argument binding step that runs before the owner.
comptime FR_PRE_NONE = 0
# TOMBSTONE: FR_PRE_ESTIMATORS (1: the per-call `estimator_arguments(model, "_mojolearn_estimators", ...)` step of
# every `family_svc_linear_*` / `family_svm_linear_*` call, a binding-route read and a new args tuple per call)
# deleted 2026-11-21 by lane ma-pub-linear: LinearSVC / LinearSVR hold their driver on their device route
# (bindings/linear_svc_boundary_unpack.mojo `linear_svc_route`). Word 1 stays unused.
comptime FR_PRE_SVM = 2
comptime FR_PRE_BASE = 3
comptime FR_PRE_X_NEIGHBORS = 4
# A packed family route word: owner + 64 * pre + 1024 * cluster flag.
comptime FR_PRE_SCALE = 64
comptime FR_CLUSTER_FLAG = 1024


def family_route_owner(route: Int) -> Int:
    return route % FR_PRE_SCALE


def family_route_pre(route: Int) -> Int:
    return (route // FR_PRE_SCALE) % (FR_CLUSTER_FLAG // FR_PRE_SCALE)


def family_route_cluster(route: Int) -> Bool:
    return route >= FR_CLUSTER_FLAG


# The host door that serves a family owner (lane family-host-split-1,
# 2026-11-28; docs/build/HOT_GROUPS.md section 9). `family_native_call` routed
# every owner above from one host binding, whose closure therefore held the
# clustering, kernel, linalg and metrics families together. Each owner is now
# compiled in the host binding of its release family, and
# `classical_native_call` forwards a `family_*` operation to that binding's
# door, chosen here from the owner word the operation table already holds: integer
# compares only (no table, no name compare, no indirect call). `classical_native_call` does not run these
# compares per call: the door of every operation is resolved ONCE per process, at table fill, into the `doors`
# column (`OP_DOOR_*` below), and a call reads that one word.
#   FAMILY_DOOR_KERNEL    `family_native_call`, `_mojolearn_runtime_family_host`:
#                         FR_KM, FR_SVM, FR_SVC, FR_GP, the context forwards
#                         FR_MSEL and FR_MANI, and FR_UNKNOWN (refused there)
#   FAMILY_DOOR_CLUSTER   `family_cluster_native_call`, `_mojolearn_runtime_cluster_host`:
#                         FR_DENSITY, FR_KMEANS, FR_XC, FR_XN, FR_HDBSCAN_PUBLIC,
#                         FR_CFA, FR_CFB, FR_MIX
#   FAMILY_DOOR_METRICS   `family_metrics_native_call`, `_mojolearn_runtime_metrics_host`:
#                         FR_METRIC, FR_MCLS, FR_MEXP
#   FAMILY_DOOR_LINALG    `family_linalg_native_call`, `_mojolearn_runtime_linalg_host`:
#                         FR_CHOL, FR_LOW, FR_LINALG_OPS, FR_PKPD, FR_PMX
#   FAMILY_DOOR_PARALLEL  `family_parallel_native_call`, `_mojolearn_runtime_parallel_host`:
#                         FR_PAR_PUBLIC, FR_PAR_RUN (the drivers run an owner of
#                         any family)
comptime FAMILY_DOOR_KERNEL = 0
comptime FAMILY_DOOR_CLUSTER = 1
comptime FAMILY_DOOR_METRICS = 2
comptime FAMILY_DOOR_LINALG = 3
comptime FAMILY_DOOR_PARALLEL = 4

# The compiled door of `classical_native_call` that serves an operation (the `doors` column of the table, filled
# once per process): one read per call replaces the route read and compares, the tree leaf's read and range tests
# (bindings/classical_door_routes.mojo `classical_composition_trees_leaf`, lane host-split-1) and the family owner
# compares above. OP_DOOR_NONE: the classical door's own string operations (never forwarded by code). The family
# doors after the kernel one are OP_DOOR_COMPOSITION + `FAMILY_DOOR_*`; bindings/classical_native_pack.mojo reads
# a door back as the leaf CLASSICAL_LEAF_TREES_DOOR - door.
comptime OP_DOOR_NONE = -1
comptime OP_DOOR_TREES = 0
comptime OP_DOOR_FAMILY = 1
comptime OP_DOOR_COMPOSITION = 2
comptime OP_DOOR_CLUSTER = 3
comptime OP_DOOR_METRICS = 4
comptime OP_DOOR_LINALG = 5
comptime OP_DOOR_PARALLEL = 6
#: The number of doors (`OP_DOOR_TREES` .. `OP_DOOR_PARALLEL`).
comptime OP_DOOR_COUNT = 7

# THE DOOR SETS OF THE GLUE FAMILIES (lane family-door-1, 2026-11-28; docs/build/HOT_GROUPS.md section 9). The host
# binding behind each door is connected by the glue of the families whose operations go through that door, at that
# family's import (python/mojolearn/_native_classical_bridge.py `connect_doors`, one call per family module with the
# family's name as a literal), never on a call. Until this lane the first connection context of ANY family connected
# all seven doors, so every classical lane loaded seven host binaries and tools/lane_select.py charged all seven to
# every lane. A glue family's set is the doors of the operations its modules pass to `classical_native_call` (the
# `doors` column above, by name prefix):
#   "trees"       OP_DOOR_TREES and OP_DOOR_COMPOSITION: the tree-ensemble connection context
#                 (python/mojolearn/_native_trees_bridge.py) serves the tree ensembles, whose operations are the tree
#                 door's, and the estimators that hold a member (Bagging*, AdaBoost*, DART*, Voting*, ...), whose
#                 operations are the composition door's
#   "host"        OP_DOOR_TREES and OP_DOOR_COMPOSITION: the explicit CPU host models and saved-model inference
#                 (python/mojolearn/_host_common.py): `host_infer_*`, `host_tree_*` (tree door) and the archive readers
#                 `host_archive_*` (composition door)
#   "composition" OP_DOOR_COMPOSITION: `load(path)` of every public estimator (`host_archive_load`,
#                 python/mojolearn/_native_archive_bridge.py) and the composition estimators' own modules
#   "kernel"      OP_DOOR_FAMILY: `family_km_*`, `family_svm_*`, `family_svc_*`, `family_gp_*` (and the two context
#                 forwards `family_msel_*`, `family_mani_*`, which no package module passes through this entry today:
#                 model selection and manifold call their own hosts' entries)
#   "cluster"     OP_DOOR_CLUSTER: `family_density_*`, `family_kmeans_*`, `family_xc_*`, `family_xn_*`,
#                 `family_hdbscan_public_*`, `family_cfa_*`, `family_cfb_*`, `family_mix_*`
#   "metrics"     OP_DOOR_METRICS: `family_metric_*`, `family_mcls_*`, `family_mexp_*`
#   "linalg"      OP_DOOR_LINALG: `family_chol_*`, `family_low_*`, `family_lin_*`, `family_rs_*`, `family_pg_*`, `family_pk_*`,
#                 `family_pm_*`
#   "parallel"    OP_DOOR_PARALLEL: `family_par_public`, `family_par_run` (the drivers run every family's owner
#                 statically, inside the parallel host)
#   "family"      every door of a `family_*` operation: what python/mojolearn/_native_family_bridge.py `connect()`
#                 connects when its caller names no family (the doors that shared context's operations can reach)
# A NESTED MEMBER (a meta-estimator, a search, a parallel driver holding an estimator of another family) needs no
# door of its own in the meta-estimator's set: its operations run natively inside the meta-estimator's host or are
# passed with the member family's own context, and the member's class exists only after its family module was
# imported, which connected that family's set. The linear, prep, decomposition, series and neural glue pass no
# operation of a door: they connect none (their `load` connects "composition" through the archive bridge).
#: The number of glue families (`classical_glue_family`).
comptime CLASSICAL_GLUE_FAMILIES = 9


def classical_glue_family(index: Int) -> String:
    """The name of glue family `index` (0 .. CLASSICAL_GLUE_FAMILIES - 1), for the one read of the table
    (bindings/classical_native_pack.mojo `classical_door_sets`)."""
    if index == 0:
        return "trees"
    if index == 1:
        return "host"
    if index == 2:
        return "composition"
    if index == 3:
        return "kernel"
    if index == 4:
        return "cluster"
    if index == 5:
        return "metrics"
    if index == 6:
        return "linalg"
    if index == 7:
        return "parallel"
    if index == 8:
        return "family"
    return ""


def classical_glue_doors(family: String) -> Int:
    """The door set of a glue family: bit `d` set for door `OP_DOOR_*` == d. -1 for a name that is not a glue
    family (python/mojolearn/_native_classical_bridge.py refuses it; tools/lane_select.py charges every door)."""
    comptime assert OP_DOOR_COUNT == OP_DOOR_PARALLEL + 1, "operation doors: OP_DOOR_PARALLEL is the last door"
    if family == "trees" or family == "host":
        return (1 << OP_DOOR_TREES) | (1 << OP_DOOR_COMPOSITION)
    if family == "composition":
        return 1 << OP_DOOR_COMPOSITION
    if family == "kernel":
        return 1 << OP_DOOR_FAMILY
    if family == "cluster":
        return 1 << OP_DOOR_CLUSTER
    if family == "metrics":
        return 1 << OP_DOOR_METRICS
    if family == "linalg":
        return 1 << OP_DOOR_LINALG
    if family == "parallel":
        return 1 << OP_DOOR_PARALLEL
    if family == "family":
        return ((1 << OP_DOOR_FAMILY) | (1 << OP_DOOR_CLUSTER) | (1 << OP_DOOR_METRICS) | (1 << OP_DOOR_LINALG)
                | (1 << OP_DOOR_PARALLEL))
    return -1


def family_route_door(route: Int) -> Int:
    """The `OP_DOOR_*` of a family route word: OP_DOOR_FAMILY for the kernel door, else OP_DOOR_COMPOSITION plus
    the owner's `FAMILY_DOOR_*`. Run at table fill, and per call only for a name the table does not hold."""
    comptime assert OP_DOOR_CLUSTER == OP_DOOR_COMPOSITION + FAMILY_DOOR_CLUSTER, "operation doors: the family doors follow the composition door"
    comptime assert OP_DOOR_METRICS == OP_DOOR_COMPOSITION + FAMILY_DOOR_METRICS, "operation doors: the family doors follow the composition door"
    comptime assert OP_DOOR_LINALG == OP_DOOR_COMPOSITION + FAMILY_DOOR_LINALG, "operation doors: the family doors follow the composition door"
    comptime assert OP_DOOR_PARALLEL == OP_DOOR_COMPOSITION + FAMILY_DOOR_PARALLEL, "operation doors: the family doors follow the composition door"
    var family = family_owner_door(family_route_owner(route))
    if family >= FAMILY_DOOR_CLUSTER:
        return OP_DOOR_COMPOSITION + family
    return OP_DOOR_FAMILY


@always_inline
def family_owner_door(owner: Int) -> Int:
    """The `FAMILY_DOOR_*` of a family owner word (`family_route_owner`). At
    most thirteen integer compares."""
    comptime assert FR_CFA == FR_HDBSCAN_PUBLIC + 1, "family owners: HDBSCAN, CFA, CFB and MIX are one block"
    comptime assert FR_CFB == FR_HDBSCAN_PUBLIC + 2, "family owners: HDBSCAN, CFA, CFB and MIX are one block"
    comptime assert FR_MIX == FR_HDBSCAN_PUBLIC + 3, "family owners: HDBSCAN, CFA, CFB and MIX are one block"
    if owner == FR_KMEANS or owner == FR_XC or owner == FR_XN or owner == FR_DENSITY:
        return FAMILY_DOOR_CLUSTER
    if owner >= FR_HDBSCAN_PUBLIC and owner <= FR_MIX:
        return FAMILY_DOOR_CLUSTER
    if owner == FR_METRIC or owner == FR_MCLS or owner == FR_MEXP:
        return FAMILY_DOOR_METRICS
    comptime assert FR_LINALG_OPS == FR_LOW + 1 and FR_PKPD == FR_LOW + 2 and FR_PMX == FR_LOW + 3, "family owners: LOW, LINALG_OPS, PKPD and PMX are one block"
    # one range test for the block (it was two equality tests for LOW and LINALG_OPS, then pk-ode-1's FR_PKPD test
    # after the parallel one; merge-wave-3 folded FR_PKPD into the block): no owner pays more
    if owner == FR_CHOL or (owner >= FR_LOW and owner <= FR_PMX):
        return FAMILY_DOOR_LINALG
    if owner == FR_PAR_PUBLIC or owner == FR_PAR_RUN:
        return FAMILY_DOOR_PARALLEL
    return FAMILY_DOOR_KERNEL


def family_route(operation: String) -> Int:
    """The packed route word of one `family_*` operation name: the same
    tests, in the same order, the family dispatcher ran on every call (now
    run once per name for coded calls, at table fill)."""
    var pre = FR_PRE_NONE
    if operation.startswith("family_svc_svc_") or operation.startswith("family_svc_svr_"):
        pre = FR_PRE_SVM
    elif operation.startswith("family_kmeans_"):
        pre = FR_PRE_BASE
    if (operation.startswith("family_xn_loc_") or operation.startswith("family_xn_semi_")
            or operation.startswith("family_xn_graph_") or operation.startswith("family_svc_ocsvm_")):
        pre = FR_PRE_X_NEIGHBORS
    if operation == "family_xn_graph_connected_components" or operation == "family_xn_graph_snn":
        # connected_components and shared_neighbors_graph select their own
        # binding once, after reading their `device`
        # (bindings/neighbors_graph_native_door.mojo; lanes vdf-misc,
        # sc-graph-1): the family door resolves nothing for them.
        pre = FR_PRE_NONE
    var cluster = ((operation.startswith("family_cfa_") and not operation.startswith("family_cfa_hdbscan_"))
                   or (operation.startswith("family_xc_") and operation != "family_xc_dbscan_predict"
                       and operation != "family_xc_agglo_predict") or operation.startswith("family_mix_bgmm_"))
    var owner = FR_UNKNOWN
    if operation.startswith("family_density_"):
        owner = FR_DENSITY
    elif operation == "family_par_public":
        owner = FR_PAR_PUBLIC
    elif operation == "family_par_run":
        owner = FR_PAR_RUN
    elif operation.startswith("family_kmeans_"):
        owner = FR_KMEANS
    elif operation.startswith("family_km_"):
        owner = FR_KM
    elif operation.startswith("family_svm_"):
        owner = FR_SVM
    elif operation.startswith("family_xc_"):
        owner = FR_XC
    elif operation.startswith("family_metric_"):
        owner = FR_METRIC
    elif operation.startswith("family_xn_"):
        owner = FR_XN
    elif operation.startswith("family_chol_"):
        owner = FR_CHOL
    elif operation.startswith("family_msel_"):
        owner = FR_MSEL
    elif operation.startswith("family_svc_"):
        owner = FR_SVC
    elif operation.startswith("family_gp_"):
        owner = FR_GP
    elif operation.startswith("family_mcls_"):
        owner = FR_MCLS
    elif operation.startswith("family_mexp_"):
        owner = FR_MEXP
    elif operation.startswith("family_hdbscan_public_"):
        owner = FR_HDBSCAN_PUBLIC
    elif operation.startswith("family_cfa_"):
        owner = FR_CFA
    elif operation.startswith("family_cfb_"):
        owner = FR_CFB
    elif operation.startswith("family_mix_"):
        owner = FR_MIX
    elif operation.startswith("family_mani_"):
        owner = FR_MANI
    elif operation.startswith("family_low_"):
        owner = FR_LOW
    elif (operation.startswith("family_lin_") or operation.startswith("family_rs_")
            or operation.startswith("family_pg_")):
        owner = FR_LINALG_OPS
    elif operation.startswith("family_pk_"):  # lane pk-ode-1: after every older prefix
        owner = FR_PKPD
    elif operation.startswith("family_pm_"):  # lane nlme-sim-1: after every older prefix (pk-ode-1's included)
        owner = FR_PMX
    return owner + FR_PRE_SCALE * pre + (FR_CLUSTER_FLAG if cluster else 0)


def _operation_names(mut names: List[String], mut leaves: List[Int]):
    """The `host_tree_*` operations a shell passes by code, then every
    `trees_*` name with its leaf (bindings/operation_names_trees.mojo, lane
    bw3-trees). Straight-line appends (no branch per name)."""
    names.append("host_tree_count")
    names.append("host_tree_ctr_dim")
    names.append("host_tree_ctr_predict")
    names.append("host_tree_engine")
    names.append("host_tree_getstate")
    names.append("host_tree_hash")
    names.append("host_tree_init_forest")
    names.append("host_tree_init_gbdt")
    names.append("host_tree_parse")
    names.append("host_tree_predict")
    names.append("host_tree_proba")
    names.append("host_tree_setstate")
    names.append("host_tree_vote")
    names.append("host_tree_importances")
    _leaves_pad(names, leaves)
    operation_names_trees(names, leaves)


def _family_names(mut names: List[String], mut leaves: List[Int]):
    """Every family owner's names, in the owners' route order. An owner
    that is not converted appends names only; its leaves are filled with
    `OP_LEAF_NONE` here."""
    operation_names_density(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_par(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_kmeans(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_km(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_svm(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_xc(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_metric(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_xn(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_chol(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_msel(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_svc(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_gp(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_mcls(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_mexp(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_hdbscan(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_cfa(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_cfb(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_mix(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_mani(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_low(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_linops(names, leaves)
    _leaves_pad(names, leaves)
    operation_names_pkpd(names, leaves)  # lane pk-ode-1: after every family owner's names (codes hold within one build)
    _leaves_pad(names, leaves)
    operation_names_pm(names, leaves)  # lane nlme-sim-1 (placed by merge-wave-3): after pk-ode-1's names
    _leaves_pad(names, leaves)


def _leaves_pad(names: List[String], mut leaves: List[Int]):
    """`OP_LEAF_NONE` for every name registered without a leaf."""
    while len(leaves) < len(names):  # driver-loop: over the fixed operation names, once per process
        leaves.append(OP_LEAF_NONE)


struct OperationTable(Defaultable, Movable):
    """The names, routes, family route words, leaf codes and doors, filled once per
    process. No Python here: the name -> code dictionary of the str callers
    is bindings/native_operation_names_unpack.mojo's."""
    var names: List[String]
    var routes: List[Int]
    var family_routes: List[Int]
    var leaves: List[Int]
    var doors: List[Int]
    # What the classical door's STRING path acts on for each name (bindings/classical_native_pack.mojo
    # `classical_operation_leaf`), resolved once here (lane sc-hotpath-fix-1, 2026-11-28): this door's own leaf; for
    # the five host archive readers the composition door's leaf (they are compiled there: it was a two-compare
    # test on every string call, Ridge's included); for another door's name that door's leaf. `leaves` and
    # `doors` are unchanged, so every refusal that reads them is the one it was.
    var sent: List[Int]

    def __init__(out self):
        var names = List[String]()
        var leaves = List[Int]()
        _operation_names(names, leaves)
        _leaves_pad(names, leaves)
        _family_names(names, leaves)
        var first_classical = len(names)
        operation_names_classical(names, leaves)
        _leaves_pad(names, leaves)
        self.names = names^
        self.leaves = leaves^
        self.routes = List[Int]()
        self.family_routes = List[Int]()
        self.doors = List[Int]()
        self.sent = List[Int]()
        for i in range(len(self.names)):  # driver-loop: over the fixed operation names, once per process
            if i >= first_classical:
                self.routes.append(OP_ROUTE_CLASSICAL)
                self.family_routes.append(FR_UNKNOWN)
                self.doors.append(OP_DOOR_NONE)
            elif self.names[i].startswith("trees_"):
                self.routes.append(OP_ROUTE_TREES)
                self.family_routes.append(FR_UNKNOWN)
                if classical_composition_trees_leaf(self.leaves[i]):
                    self.doors.append(OP_DOOR_COMPOSITION)
                else:
                    self.doors.append(OP_DOOR_TREES)
            elif self.names[i].startswith("host_tree_"):
                self.routes.append(OP_ROUTE_HOST_TREE)
                self.family_routes.append(FR_UNKNOWN)
                self.doors.append(OP_DOOR_TREES)
            else:
                self.routes.append(OP_ROUTE_FAMILY)
                var word = family_route(self.names[i])
                self.family_routes.append(word)
                self.doors.append(family_route_door(word))
            # the string path's word (the field's note): this door's own leaf, the composition door's
            # for an archive reader, else the leaf of the name's door
            if i >= first_classical:
                if classical_composition_classical_leaf(self.leaves[i]):
                    self.sent.append(CLASSICAL_LEAF_COMPOSITION_DOOR)
                else:
                    self.sent.append(self.leaves[i])
            else:
                self.sent.append(CLASSICAL_LEAF_TREES_DOOR - self.doors[i])


# Shared by every Mojo extension in the process; bump the version whenever a
# name is added, removed or reordered (the codes are indices) or a field
# changes. V4: the leaf column and every family name. (bw2-classical adds the
# OP_ROUTE_CLASSICAL names at the end; the integrator bumps once per wave.)
# V5 (lane family-host-split-1): the `doors` column.
# V6 (lane sc-hotpath-fix-1): the `sent` column.
# V7 (lane family-door-1): bumped for the classical name "door_sets"; wave5-audit (2026-11-28) took that name out
# of the table again (it is routed as an unlisted name in bindings/classical_native_pack.mojo), the bump is kept.
# V8 (wave 6 integration, merge-spatial-1, 2026-11-29): the x_neighbors names of chem-graph-1 (family_xn_fp_*) and
# spatial-1 (family_xn_spatial_neighbors), one bump for the wave.
# V9 (wave 6 integration, merge-pk-ode-1, 2026-11-29): the `family_pk_*` names of pk-ode-1, appended after every
# other family owner's names (after the linalg owner's) and before the classical names, which stay last.
# V10 (wave 6 integration, merge-wave-3, 2026-11-29): the PhenoGraph names of sc-cyto-2 (family_xn_graph_phenograph_*)
# and the pmx names of nlme-sim-1 (family_pm_*), one bump for both merges.
# V11 (wave 6 integration, merge-wave-5, 2026-11-29): the four spatial-statistics names of spatial-2
# (family_xn_spatial_autocorr, _ripley, _nhood_enrichment, _co_occurrence), appended after PhenoGraph's.
# V12 (wave 6 integration, merge-wave-6, 2026-11-29): the SelfOrganizingMap and FlowSOM names of flowsom-1
# (family_cfa_som_*, family_cfa_flowsom_*, family_xc_som_predict, family_xc_flowsom_predict), appended to their
# families' lists after every older name.
# V13 (wave 6 integration, merge-wave-8, 2026-11-29): the radius estimators' names of radius-est-1
# (family_xn_rn_clf_fit, family_xn_rn_reg_fit), appended after the spatial-statistics names.
comptime OPERATION_TABLE = SharedSlot[OperationTable, "MojolearnOperationCodesV13"]


def operation_table() raises -> UnsafePointer[OperationTable, MutAnyOrigin]:
    """The process-wide table, filled at first use."""
    return OPERATION_TABLE.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()
