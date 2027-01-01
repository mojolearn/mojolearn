# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRAPH AND ANN FUNCTIONS' TYPED ENTRY (lane P3-F7 FN-GRAPH, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences" and row F7 of 7.1): the work the Python doors do between their UNPACK and the family's RUN,
moved into core, Python-free. The generic C function call (core/function_call.mojo) reaches it through the route row
of core/function_rows_f7.mojo. ONE BODY: every op below calls the doors' own core RUN functions (neighbors/
graph_fit_run.mojo, neighbors/fp_run.mojo, neighbors/spatial_run.mojo, neighbors/spatial_stats_run.mojo,
x_ann/neighbors_ann_run.mojo, x_ann/knn_graph_plan.mojo, core/neighbors_entry_table_ann.mojo,
core/neighbors_entry_table_umap.mojo) with the same requests on the same column's entries, never a copy of a
kernel. The doors' VALUE CHECKS that lived only in bindings/ (the spatial doors', neighbors_graph's, the label
encoding of ripley / nhood_enrichment / co_occurrence) are written here once, in the doors' words and order; the
Python pass switches the doors to them (p3-f7-RESULT.md "PYTHON PASS SWITCHES").

  op  function                              door (bindings/)                                   RUN
  0   connected_components                  neighbors_graph_native_door.mojo `_connected_components`  components_run
  1   shared_neighbors_graph                neighbors_graph_native_door.mojo `_snn`            snn_run
  2   tanimoto_similarity                   fingerprint_native_door.mojo `_fp_pairs`           fp_pairs_run
  3   minmax_similarity                     (the same, metric MinMax)                          fp_pairs_run
  4   fingerprint_distances                 (the same, distances)                              fp_pairs_run
  5   fingerprint_kneighbors                fingerprint_native_door.mojo `_fp_kneighbors`      fp_knn_run
  6   fingerprint_radius_neighbors_graph    fingerprint_native_door.mojo `_fp_radius`          fp_radius_run
  7   spatial_neighbors                     neighbors_spatial_native_door.mojo `_spatial_neighbors`  spatial_graph_run
  8   spatial_autocorr                      neighbors_spatial_native_door.mojo `_spatial_autocorr`   spatial_autocorr_run
  9   ripley                                neighbors_spatial_native_door.mojo `_ripley`        spatial_ripley_run
  10  nhood_enrichment                      neighbors_spatial_native_door.mojo `_nhood_enrichment`   spatial_nhood_run
  11  co_occurrence                         neighbors_spatial_native_door.mojo `_co_occurrence`  spatial_cooccur_run
  12  refine                                neighbors_ann_native_door.mojo `_refine`            ann ops ANN_OP_REFINE
  13  knn_graph                             neighbors_ann_native_door.mojo `_knn_graph`         ann ops ANN_OP_KNN_GRAPH
  14  neighbors_graph                       neighbors_ann_native_door.mojo `_neighbors_graph`   umap ops UMAP_OP_GRAPH
  15  neighbors.kneighbors_graph            (w520-s2; scikit-learn's function)                  NearestNeighbors member
  16  neighbors.radius_neighbors_graph      (w520-s2; scikit-learn's function)                  NearestNeighbors member
  17  sparse.csgraph.laplacian              (w530-t7; SciPy's function)                        x_neighbors/csgraph_run.mojo
  18  sparse.csgraph.shortest_path          (the same)                                        csg_shortest_path
  19  sparse.csgraph.dijkstra               (the same)                                        csg_shortest_path
  20  sparse.csgraph.minimum_spanning_tree  (the same)                                        csg_minimum_spanning_tree
  21  utils.graph.single_source_shortest_path_length (scikit-learn's)                      csg_shortest_path
  22  neighbors.sort_graph_by_row_values    (w530-t16; scikit-learn's function)               row_values_sort_run
  23  sparse.csgraph.bellman_ford           (w780; SciPy's function)                          csg_bellman_ford
  24  sparse.csgraph.floyd_warshall         (the same)                                        x_neighbors/csgraph_more.mojo
  25  sparse.csgraph.johnson                (the same)                                        csg_shortest_path
  26  sparse.csgraph.breadth_first_order    (the same)                                        csg_breadth_first
  27  sparse.csgraph.depth_first_order      (the same)                                        csg_depth_first
  28  sparse.csgraph.reverse_cuthill_mckee  (the same)                                        x_neighbors/csgraph_order.mojo
  29  sparse.csgraph.maximum_flow           (the same)                                        x_neighbors/csgraph_flow.mojo
  30  sparse.csgraph.min_weight_full_bipartite_matching  (the same)                           x_neighbors/csgraph_match.mojo
  31  spatial.ConvexHull                    (w780; SciPy's class, its attributes the result's fields)  x_neighbors/hull.mojo
  32  spatial.Delaunay                      (the same)                                        x_neighbors/hull.mojo
  33  spatial.Voronoi                       (the same)                                        x_neighbors/hull.mojo
  (op 0, connected_components, is sparse.csgraph.connected_components since w530-t7: the same op, its module moved)

THE REQUEST (one layout for every op; all words borrowed until return; core/schema/functions/graph.json and ann.json
pack each function's values into it):
  addresses (GRAPH_FN_ADDRESSES = 12)
    0 .. 3  the function's arrays, in its JSON order; a SPARSE array (its dtype word carries MEMBER_LAYOUT_SPARSE)
            is the address of the caller's twelve-word mojolearn_sparse descriptor, admitted here by THE one CSR
            admission (core/member_csr_input.mojo `member_csr_admit`, lane M-MANI)
    4       reserved (the caller passes 0): the entry puts here, in ITS OWN COPY of the address words, the list its
            op appends its data-sized outputs to; the entry then mints them as ONE RESULT (core/result_store.mojo
            `result_mint`) and answers its handle in the result word (audit-p3-f7: the "entry_result" form of lanes
            F2a S10 / F3b SN2, one mechanism for every output sized after the call; the lane's "result sink" of
            core/function_call.mojo is withdrawn). A sparse output NAME is four fields NAME.indptr (I64, rows + 1),
            NAME.indices (I32), NAME.data (F32), NAME.shape (I64 [2]) (docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.6)
    5, 6    array outputs (the caller's dst or a core buffer) / a scalar frame word
    7, 8    values lent by address (float64 elements; their counts in the op's ints)
    9       the x_neighbors native entry of this column (a `NativeDescriptorCall`, the route row's companion)
    10      the ANN operations entry of this column (the route row's companion)
    11      the UMAP operations entry of this column (the route row's companion)
  ints (GRAPH_FN_INTS = 24) and floats (GRAPH_FN_FLOATS = 8): per op, listed at each op below.

Labels (ripley, nhood_enrichment, co_occurrence): numeric labels of any of the four dtypes, encoded by THE core label
encoder (core/labels_prepare.mojo `labels_prepare_targets`, the call the Python door's numeric path makes through
`classical_encode_labels`): sorted classes, one int32 code per row. TEXT labels (the function surface's TEXT array,
dtype 5, lane F6b S-TEXT; audit-p3-f7) by THE str-label encoder the door's str path runs (core/member_labels.mojo
`member_labels_encode_text`): classes in code-point order; "clusters" then comes back as a TEXT field.

CARE: once per call: the doors' checks (a handful of compares), the CSR admission of a sparse input (borrowed or one
parallel pass), the narrowing of its int64 offsets to the kernels' int32 (one parallel pass over rows + 1 words), the
label encoder's pass, the family's RUN (the doors'), the outputs' copies into the result (the doors' PACK makes the
same copies into Python arrays). No serial loop over rows or elements is added: every per-row or per-element pass
below is split over the host's workers. State: none (the entry keeps nothing between calls; two libraries in one
process share nothing of it).
"""
from std.memory import unsafe_memcpy, bitcast
from cluster.clext_words import CX_METRIC_PERIODIC
from checks.numerics import _nd_inf, identical_mul64
from core.device_lent import LentAnswers, LentSlots, lent_home, lent_home_counted, words_home
from core.device_write import on_device
from core.lent_sparse import HomeSparse
from x_neighbors.lent_out import GraphLent  # lane w911a: the graph functions' answers that stay on the device
from core.fn_entry_kit import fn_numbers
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.host_column import host_items
from x_neighbors.csgraph_run import (
    CsgGraph, CsgCsr, csg_laplacian, csg_shortest_path, csg_minimum_spanning_tree, CSG_SOURCES_ALL, CSG_SOURCES_ROWS,
    CSG_SOURCES_MIN_ONLY, CsgPaths, csg_bellman_ford, CSG_NEGATIVE_REFUSED, CSG_NEGATIVE_JOHNSON, _host_check_columns,
    csg_lap_dense_row, csg_level, csg_levels_stay, _ip, _fp,
)
# lanes w780 and w781
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.fn_entry_kit import fn_ints, fn_lent
from core.hostptr import read_i8, read_i32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.host_bytes_equal import host_bytes_equal  # sort_graph_by_row_values: whether the sort moved a value
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_EFFICIENCY
from core.result_words import result_bytes, result_words
from core.sparse_typed import SparseTriples64, dense_triples64, sparse_triples64
from x_neighbors.csgraph_more import (
    csg_strong_components, csg_floyd_warshall, csg_breadth_first, csg_depth_first, CsgOrder,
)
from x_neighbors.csgraph_order import csg_reverse_cuthill_mckee
from x_neighbors.csgraph_flow import CsgFlow, FLOW_NOT_WHOLE, FLOW_PAST_FLOAT32, csg_maximum_flow, csg_maximum_flow_lent
from x_neighbors.csgraph_match import (
    csg_full_matching, csg_full_matching_lent, csg_most_pairs, csg_most_pairs_lent, csg_pairs_lent,
)
from x_neighbors.csgraph_tools import (
    Arcs, arcs_of, dense_form, dense_form_lent, distances_along, distances_along_lent, distances_table_lent, null_mask,
    null_mask_lent, shortest_ways, shortest_ways_lent, sparse_form, sparse_form_lent, tree_lent, tree_of, ways_before,
)  # lane w804
from core.lent_wide import LentWide
from x_neighbors.hull import (
    DelaunayEdges, convex_hull_of, delaunay_of, halfspace_of, spherical_voronoi_of, tsearch_lent, tsearch_of, voronoi_of,
)
from x_neighbors.hull_dev import HullGiven, HullPart
from x_neighbors.hull_tables import HullField
from x_neighbors.pair_weights import (  # lanes w842, w1024
    pair_bounds, pair_ranks, pair_totals_home, pair_weight_lent, pair_weight_sums, pair_weight_there,
)
# lane w1024: scipy.spatial's tree functions over arrays lent on the device
from cluster.seam_tree_asked import seam_tree_asked
from cluster.tree_ask import TREE_ASK_LENGTHS, TREE_ASK_NEAREST, TREE_ASK_PAIRS, TREE_ASK_WITHIN, TreeAsk
from core.device_lent import LENT_NAN, device_view, handed_words, lent_marks
from x_neighbors.kdtree_lent import (
    KD_BOX_ABOVE, KD_BOX_BELOW, KdRadii, kd_bins_lent, kd_bins_refuse, kd_box_fault, kd_box_place, kd_box_refuse, kd_boxed_lent,
    kd_first_above, kd_nearest_lent, kd_pairs_lent, kd_radii_lent,
)
from x_neighbors.hull_tables import PARAM_NEAR, PARAM_NEAR2, PARAM_RADIUS, PARAM_RADIUS2, PARAM_WORDS
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_dtypes import MEMBER_I8 as _FP_I8, MEMBER_I16 as _FP_I16, MEMBER_U16 as _FP_U16, MEMBER_U32 as _FP_U32
from core.member_dtypes import MEMBER_U64 as _FP_U64, MEMBER_BOOL as _FP_BOOL
from core.member_convert import member_convert
from core.member_csr_input import MemberCsr, member_csr_admit, member_csr_offsets_check, MEMBER_LAYOUT_SPARSE
from core.member_csr_input import MEMBER_SPARSE_CSR  # audit w530-t16a: sort_graph_by_row_values' CSR test (copy)
from core.sparse_admit import sparse_densify, sparse_desc_read
from core.decomp_csr_impl import csr_index_words
from core.result_store import ResultArray, result_mint
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_finite_scan import host_all_finite_f32_strided
from core.resident_scope import resident_scope_block  # lane doors-device (P1): a dense A kept in the caller's scope
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from core.member_labels import member_labels_encode_text, MEMBER_LABELS_ANY_NUMBER, MEMBER_LABELS_TEXT
from x_neighbors.spatial_lent import dense_graph_there, nan_zero_there
from x_prep.lent_labels import lent_label_codes
from neighbors.neighbors_native_driver import XnDriver
from x_ann.neighbors_entry_table_ann import ann_function_call, ANN_OP_REFINE, ANN_OP_KNN_GRAPH
from umap.neighbors_entry_table_umap import umap_neighbors_graph_call
from umap.graph_out import umap_graph_capacity
from neighbors.graph_fit_run import ComponentsRequest, components_run, SnnRequest, SnnOutcome, snn_fill, snn_run
from neighbors.neighbors_graph_run import (
    xn_graph_square_check, xn_graph_dense_counts, xn_graph_dense_fill, xn_snn_prune_check, xn_snn_room, xn_snn_shape_check,
)
from neighbors.fp_run import (
    FpRows, FpRadiusOutcome, fp_shape_check, fp_width_check, fp_neighbors_check, fp_pairs_run, fp_knn_run,
    fp_radius_run, fp_admit_run, fp_radius_cells, fp_radius_count_into, fp_radius_emit_from, fp_radius_request_check,
)
from neighbors.radius_run import radius_widen_run
from neighbors.radius_run import row_values_sort_run  # lane w530-t16: sort_graph_by_row_values
from neighbors.spatial_run import (
    SPATIAL_GRAPH_RUNS, SpatialGraphRequest, SpatialGraphOutcome, spatial_graph_fill, spatial_graph_room, spatial_graph_run,
)
from x_neighbors.spatial_par import SP_INFO_WORDS
from neighbors.spatial_stats_run import (
    AutocorrRunRequest, AutocorrOutcome, spatial_autocorr_run, RipleyRunRequest, RipleyOutcome, spatial_ripley_run,
    NhoodRunRequest, NhoodOutcome, spatial_nhood_run, CooccurRunRequest, CooccurOutcome, spatial_cooccur_run,
)
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX
from neighbors.impl.distance.detail.distance_cells import PD_HAVERSINE  # lane w1012: ripley's metric
from x_neighbors.spatial_par import (
    SP_SOURCE_DELAUNAY, SP_SOURCE_GIVEN, SP_SOURCE_KNN, SP_SOURCE_RADIUS, SP_TRANSFORM_NONE,
)
from x_neighbors.spatial_stats_words import (
    RP_MODE_F, RP_MODE_G, RP_MODE_L, RP_MODE_K, RP_CORR_SQUIDPY, RP_CORR_ISOTROPIC, RP_CORR_TRANSLATION,
    RP_WINDOW_HULL, RP_WINDOW_GIVEN, M_AREA, SA_MORAN, SA_ALT_SQUIDPY, SA_CORR_NONE, SA_CORR_BH, SA_R_COLS,
    SA_R_STAT, SA_R_PNORM, SA_R_VNORM, SA_R_PRAND, SA_R_VRAND, SA_R_PZSIM, SA_R_PSIM, SA_R_VSIM, SA_R_ADJ, ripley_correction_serves,
)
from x_ann.neighbors_ann_run import (
    refine_candidates_refusal, refine_check_candidate_kind, refine_narrow_ids, refine_check_status,
)
from x_ann.knn_graph_plan import knn_graph_check, KG_AUTO
# w520-s2: ops 15 / 16 run the NearestNeighbors member on this column (spectral/fn_entry.mojo's form)
from core.abi.abi_core import (
    MemberPlan, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY,
    MEMBER_BLOCK_FAMILY, member_block_view, member_new, member_call, member_call_of, member_free,
)
from core.member_families import MEMBER_FAMILY_NEIGHBORS
# lane w849: the two graph functions' metric_params
from core.lent_options import lent_options
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_DICT
from neighbors.metric_params_schema import metric_params_words
from core.member_family_cluster_ext import MEMBER_FAMILY_CLUSTER_EXT  # lane w807: the KDTree member, for spatial.cKDTree
from core.tensor_view import shape_text
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_route_resolve import member_route

comptime GRAPH_FN_ABI = "mojolearn.graph.functions.v1"
comptime GRAPH_FN_CONNECTED_COMPONENTS = 0
comptime GRAPH_FN_SNN = 1
comptime GRAPH_FN_TANIMOTO = 2
comptime GRAPH_FN_MINMAX = 3
comptime GRAPH_FN_FP_DISTANCES = 4
comptime GRAPH_FN_FP_KNEIGHBORS = 5
comptime GRAPH_FN_FP_RADIUS = 6
comptime GRAPH_FN_SPATIAL_NEIGHBORS = 7
comptime GRAPH_FN_SPATIAL_AUTOCORR = 8
comptime GRAPH_FN_RIPLEY = 9
comptime GRAPH_FN_NHOOD = 10
comptime GRAPH_FN_COOCCUR = 11
comptime GRAPH_FN_REFINE = 12
comptime GRAPH_FN_KNN_GRAPH = 13
comptime GRAPH_FN_NEIGHBORS_GRAPH = 14
# w520-s2 (scikit-learn alignment): sklearn.neighbors.kneighbors_graph / radius_neighbors_graph, the module functions
# scikit-learn has beside the methods (a duplicate the reference itself has: necessary). ONE BODY: each makes a
# NearestNeighbors member state on this column, fits X and runs the method's own query (cluster/neighbors_member.mojo
# NB_QUERY_KNEIGHBORS_GRAPH / NB_QUERY_RADIUS_GRAPH), so the graph is the estimator's.
comptime GRAPH_FN_KNEIGHBORS_GRAPH = 15
comptime GRAPH_FN_RADIUS_NEIGHBORS_GRAPH = 16
# lane w530-t7 (w522 task T7): the sparse.csgraph functions and scikit-learn's utils.graph one, on
# x_neighbors/csgraph_run.mojo (the one body of each: the spectral Laplacian, Isomap's Dijkstra row, THE MST order)
comptime GRAPH_FN_LAPLACIAN = 17
comptime GRAPH_FN_SHORTEST_PATH = 18
comptime GRAPH_FN_DIJKSTRA = 19
comptime GRAPH_FN_MST = 20
comptime GRAPH_FN_SSSPL = 21
# lane w530-t16: scikit-learn's neighbors.sort_graph_by_row_values on THE segmented row sort radius_neighbors'
# sort_results reads (neighbors/radius_run.mojo `row_values_sort_run`, one body)
comptime GRAPH_FN_SORT_GRAPH = 22
# lane w780: the other sparse.csgraph functions (x_neighbors/csgraph_run.mojo, csgraph_more.mojo)
comptime GRAPH_FN_BELLMAN_FORD = 23
comptime GRAPH_FN_FLOYD_WARSHALL = 24
comptime GRAPH_FN_JOHNSON = 25
comptime GRAPH_FN_BREADTH_FIRST = 26
comptime GRAPH_FN_DEPTH_FIRST = 27
comptime GRAPH_FN_CUTHILL_MCKEE = 28
comptime GRAPH_FN_MAXIMUM_FLOW = 29
comptime GRAPH_FN_BIPARTITE_MATCHING = 30
# lane w780: scipy.spatial's hulls (x_neighbors/hull.mojo)
comptime GRAPH_FN_CONVEX_HULL = 31
comptime GRAPH_FN_DELAUNAY = 32
comptime GRAPH_FN_VORONOI = 33
# lane w804: the forms and trees of a graph (x_neighbors/csgraph_tools.mojo)
comptime GRAPH_FN_BREADTH_TREE = 34
comptime GRAPH_FN_DEPTH_TREE = 35
comptime GRAPH_FN_RECONSTRUCT_PATH = 36
comptime GRAPH_FN_DIST_MATRIX = 37
comptime GRAPH_FN_FROM_DENSE = 38
comptime GRAPH_FN_TO_DENSE = 39
comptime GRAPH_FN_FROM_MASKED = 40
comptime GRAPH_FN_MASKED_FROM_DENSE = 41
comptime GRAPH_FN_TO_MASKED = 42
comptime GRAPH_FN_MOST_PAIRS = 43
comptime GRAPH_FN_STRUCTURAL_RANK = 44
comptime GRAPH_FN_YEN = 45
# lane w807: scipy.spatial's other answers of the exact hull (x_neighbors/hull.mojo)
comptime GRAPH_FN_SPHERICAL_VORONOI = 46
comptime GRAPH_FN_HALFSPACES = 47
comptime GRAPH_FN_TSEARCH = 48
comptime GRAPH_FN_OPERATION_COUNT = 49
# lane w807: scipy.spatial's cKDTree and KDTree, on the cluster family's KDTree member (`_kdtree`): the operations of a table
# of their own since lane w1024 (x_neighbors/kdtree_fn_entry.mojo), whose request has four ints more than this one's: the
# arrays' dtype words, whose device bit says where an array lies
comptime GRAPH_FN_KD_QUERY = 0
comptime GRAPH_FN_KD_BALL_POINT = 1
comptime GRAPH_FN_KD_BALL_TREE = 2
comptime GRAPH_FN_KD_PAIRS = 3
comptime GRAPH_FN_KD_COUNT = 4
comptime GRAPH_FN_KD_SPARSE = 5
comptime KD_INT_DATA = 24
comptime KD_INT_ASKED = 25
#: this tree's weights, then the other's
comptime KD_INT_WEIGHTS = 26
comptime KD_INT_RADIUS = 28
comptime GRAPH_FN_ADDRESSES = 12
comptime GRAPH_FN_INTS = 24
comptime GRAPH_FN_FLOATS = 8
#: The operation list GEN reads (code, public name, the float words' parameter).
comptime GRAPH_FN_OPERATIONS = "0 connected_components -;1 shared_neighbors_graph prune_snn;2 tanimoto_similarity -;3 minmax_similarity -;4 fingerprint_distances -;5 fingerprint_kneighbors -;6 fingerprint_radius_neighbors_graph radius;7 spatial_neighbors percentile;8 spatial_autocorr -;9 ripley max_dist;10 nhood_enrichment -;11 co_occurrence -;12 refine -;13 knn_graph -;14 neighbors_graph set_op_mix_ratio;15 kneighbors_graph p;16 radius_neighbors_graph radius;17 laplacian -;18 shortest_path -;19 dijkstra limit;20 minimum_spanning_tree -;21 single_source_shortest_path_length -;22 sort_graph_by_row_values -;23 bellman_ford -;24 floyd_warshall -;25 johnson -;26 breadth_first_order -;27 depth_first_order -;28 reverse_cuthill_mckee -;29 maximum_flow -;30 min_weight_full_bipartite_matching -;31 ConvexHull -;32 Delaunay -;33 Voronoi -;34 breadth_first_tree -;35 depth_first_tree -;36 reconstruct_path -;37 construct_dist_matrix null_value;38 csgraph_from_dense null_value;39 csgraph_to_dense null_value;40 csgraph_from_masked -;41 csgraph_masked_from_dense null_value;42 csgraph_to_masked -;43 maximum_bipartite_matching -;44 structural_rank -;45 yen -;46 SphericalVoronoi radius;47 HalfspaceIntersection -;48 tsearch -"
#: An int param's None (the schema's union / number packs None as this Int64 where 0 or -1 is a value a caller
#: may give and the door refuses or reads differently).
comptime GRAPH_FN_NONE = -9223372036854775808
#: The request's address slots (module note).
comptime GRAPH_FN_SINK = 4
comptime GRAPH_FN_OUT0 = 5
comptime GRAPH_FN_OUT1 = 6
comptime GRAPH_FN_LENT0 = 7
comptime GRAPH_FN_LENT1 = 8
comptime GRAPH_FN_XN = 9
comptime GRAPH_FN_ANN = 10
comptime GRAPH_FN_UMAP = 11

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _SinkPtr = MutPointer[List[ResultArray], MutUntrackedOrigin]
comptime _CallPtr = MutPointer[NativeDescriptorCall, MutUntrackedOrigin]
comptime _DTYPE_MASK = 255


# ---- the request's words


@always_inline
def _sparse(dtype: Int) -> Bool:
    """The array's dtype word marks a mojolearn_sparse descriptor (C_LIBRARY_SPARSE_INPUT.md 2.1)."""
    return (dtype & MEMBER_LAYOUT_SPARSE) != 0


@always_inline
def _f(ff: Int, k: Int) -> Float64:
    return _F64P(unsafe_from_address=ff)[unsafe_offset=k]


def _xn(a: _IP) raises -> XnDriver:
    if a[unsafe_offset=GRAPH_FN_XN] == 0:
        raise Error("RuntimeError: graph function entry: the request names no x_neighbors entry")
    return XnDriver(_CallPtr(unsafe_from_address=a[unsafe_offset=GRAPH_FN_XN])[unsafe_offset=0])


def _entry(a: _IP, slot: Int, what: String) raises -> NativeDescriptorCall:
    if a[unsafe_offset=slot] == 0:
        raise Error("RuntimeError: graph function entry: the request names no " + what + " entry")
    return _CallPtr(unsafe_from_address=a[unsafe_offset=slot])[unsafe_offset=0]


# ---- the result (the fields of the RESULT the entry mints: THE ENTRY below; "sink" in an op's note is that list)


def _bytes(count: Int, item: Int) -> List[UInt8]:
    return List[UInt8](unsafe_uninit_length=max(count * item, 8))


def _copied(src: Int, count: Int, item: Int) -> List[UInt8]:
    """`count` elements of `item` bytes at `src`, as a result field's bytes (one copy: the door's PACK copy)."""
    var out = _bytes(count, item)
    if count > 0 and src != 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(out.unsafe_ptr())), src=_U8P(unsafe_from_address=src),
                      count=count * item)
    return out^


def _keep(a: _IP, var name: String, dtype: Int, rank: Int, rows: Int, cols: Int, var data: List[UInt8]) raises:
    """One field into the call's result (rank 0 scalar, 1 vector `rows` long with cols 0, 2 matrix)."""
    if a[unsafe_offset=GRAPH_FN_SINK] == 0:
        raise Error("RuntimeError: graph function entry: the request names no result sink")
    _SinkPtr(unsafe_from_address=a[unsafe_offset=GRAPH_FN_SINK])[].append(ResultArray(name^, dtype, rank, rows, cols, data^))


def _keep_f32(a: _IP, var name: String, src: Int, rows: Int, cols: Int) raises:
    """A float32 vector (cols 0) or rows x cols matrix copied from `src`."""
    var count = rows * (cols if cols > 0 else 1)
    _keep(a, name^, MEMBER_F32, 2 if cols > 0 else 1, rows, cols, _copied(src, count, 4))


def _put(a: _IP, var field: ResultArray) raises:
    """One finished field (core/result_words.mojo) into the call's result."""
    if a[unsafe_offset=GRAPH_FN_SINK] == 0:
        raise Error("RuntimeError: graph function entry: the request names no result sink")
    _SinkPtr(unsafe_from_address=a[unsafe_offset=GRAPH_FN_SINK])[].append(field^)


def _keep_csr(a: _IP, name: String, indptr32: Int, rows: Int, cols: Int, indices: Int, data: Int, nnz: Int) raises:
    """A CSR result as the four fields of docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.6: the int32 offsets widened to
    int64 (one parallel pass, `radius_widen_run`), the columns and values copied (the door's PACK copies)."""
    var offsets = _bytes(rows + 1, 8)
    radius_widen_run(indptr32, Int(offsets.unsafe_ptr()), rows + 1)
    _keep(a, name + ".indptr", MEMBER_I64, 1, rows + 1, 0, offsets^)
    _keep(a, name + ".indices", MEMBER_I32, 1, nnz, 0, _copied(indices, nnz, 4))
    _keep(a, name + ".data", MEMBER_F32, 1, nnz, 0, _copied(data, nnz, 4))
    _keep_shape(a, name, rows, cols)


def _keep_shape(a: _IP, name: String, rows: Int, cols: Int) raises:
    var shape: List[Int64] = [Int64(rows), Int64(cols)]
    _put(a, result_words(name + ".shape", shape))


# ---- the inputs


struct _Graph(Movable):
    """A square graph as the kernels read it: int32 `indptr` (n + 1) and `indices` (nnz), float32 weights or 0
    (`data`: the pattern form, every weight 1), from a CSR descriptor (`member_csr_admit`, the one admission) or from
    the nonzeros of a dense square float32 adjacency (`xn_graph_dense_counts` / `_fill`, the door's `_csr_of_dense`).
    It holds what it converted, named past the kernels' calls by its owner (lane w911a: `lent` too, a CSR's values brought
    home and a dense graph's hand-off slot, of a call that was lent them on the device)."""
    var n: Int
    var nnz: Int
    var indptr: Int
    var indices: Int
    var data: Int
    var csr: MemberCsr
    var offsets: List[Int32]
    var columns: List[Int32]
    var weights: List[Float32]
    var lent: HomeSparse
    var rooms: LentAnswers  # the words of a CSR made on the device
    var slots: LentSlots

    def __init__(out self):
        self.lent = HomeSparse()
        self.rooms = LentAnswers(True)
        self.slots = LentSlots()
        self.n = 0
        self.nnz = 0
        self.indptr = 0
        self.indices = 0
        self.data = 0
        self.csr = MemberCsr()
        self.offsets = List[Int32]()
        self.columns = List[Int32]()
        self.weights = List[Float32]()


def _graph_csr(address: Int, dtype: Int, rows: Int, cols: Int, est: String, pattern_ok: Bool) raises -> _Graph:
    """A CSR descriptor admitted by `member_csr_admit` (borrowed or converted once; `pattern_ok`: a NULL data, the
    Python (indptr, indices, n) tuple's form, every weight 1), square (`xn_graph_square_check`, the door's words for
    a stored CSR), its first and last offsets checked, the int64 offsets narrowed to the kernels' int32 (one parallel
    pass, `csr_index_words`)."""
    var g = _Graph()
    g.csr = member_csr_admit(MemberMatrix(g.lent.address_of(address), rows, cols, dtype), est, pattern_ok)
    xn_graph_square_check(rows, cols)
    member_csr_offsets_check(g.csr, est)
    g.n = rows
    g.nnz = g.csr.nnz
    g.offsets = List[Int32](unsafe_uninit_length=rows + 1)
    if not csr_index_words(g.csr.words[0], 8, 8, True, rows + 1, Int(g.offsets.unsafe_ptr())):
        raise Error("TypeError: mojolearn: indptr holds an offset that does not fit <i4")
    g.indptr = Int(g.offsets.unsafe_ptr())
    g.indices = g.csr.words[1]
    g.data = g.csr.words[2]
    return g^


def _graph_dense(address: Int, n: Int, m: Int) raises -> _Graph:
    """The nonzeros of a dense square float32 adjacency, row by row in ascending column, with their weights (the
    door's `_adjacency` square refusal, then `_csr_of_dense`)."""
    xn_graph_square_check(n, m)
    var g = _Graph()
    g.n = n
    g.offsets = List[Int32](length=n + 1, fill=Int32(0))
    var nnz = xn_graph_dense_counts(n, address, Int(g.offsets.unsafe_ptr()))
    g.columns = List[Int32](unsafe_uninit_length=max(nnz, 1))
    g.weights = List[Float32](unsafe_uninit_length=max(nnz, 1))
    xn_graph_dense_fill(n, address, Int(g.offsets.unsafe_ptr()), Int(g.columns.unsafe_ptr()),
                        Int(g.weights.unsafe_ptr()), nnz)
    g.nnz = nnz
    g.indptr = Int(g.offsets.unsafe_ptr())
    g.indices = Int(g.columns.unsafe_ptr())
    g.data = Int(g.weights.unsafe_ptr())
    return g^


def _graph_of(address: Int, dtype: Int, rows: Int, cols: Int, est: String) raises -> _Graph:
    """The connectivities in the forms every graph function admits (the door's `_sp_graph`): a CSR descriptor (with
    its weights, or the pattern form), else a dense square matrix (float32: the generic call cast it)."""
    if _sparse(dtype):
        return _graph_csr(address, dtype, rows, cols, est, True)
    if on_device(dtype) and rows > 0:
        # (lent on the device: its CSR is made there, in slots that the run copies)
        xn_graph_square_check(rows, cols)
        var g = _Graph()
        g.n = rows
        var word = _lent_word(g.slots, address, rows * rows, dtype)
        g.nnz = dense_graph_there(g.rooms, g.slots, word, rows, g.indptr, g.indices, g.data)
        return g^
    return _graph_dense(address, rows, cols)


def _densify(address: Int, dtype: Int, rows: Int, cols: Int, est: String) raises -> List[Float32]:
    """A CSR X as the exact dense float32 rows x cols the Python door makes of a SciPy X
    (bindings/host_sparse_native_door.mojo `host_sparse_dense`: repeated entries summed in stored order), split over
    the host's workers by rows (each row writes only its own words). Once per call of an op whose X may be sparse.
    Lane sparse: the core's ONE densify (core/sparse_admit.mojo `sparse_densify`: every layout, structure checked
    once, a float64 / integer X summed in its own dtype then cast, as the door), not a second copy here."""
    var out = List[Float32]()
    var lent = HomeSparse()
    _ = sparse_densify(sparse_desc_read(lent.address_of(address), rows, cols, est), est, out)
    _ = lent^  # (a lent matrix's values, read above)
    return out^


def _f32_rows(address: Int, dtype: Int, rows: Int, cols: Int) raises -> List[Float32]:
    """An integer (or float64) matrix as float32 rows (`member_convert`, row tasks over the host's workers): the
    Python door's `admit_typed(..., "<f4")` of counts given as integers. Once per call."""
    var out = List[Float32](unsafe_uninit_length=max(rows * cols, 1))
    member_convert(address, dtype & _DTYPE_MASK, cols, Int(out.unsafe_ptr()), MEMBER_F32, rows, cols, False)
    return out^


struct _Labels(Movable):
    """Encoded labels: `codes` one int32 class index per row, `classes` the sorted classes (int64 values or float64
    bits by `dtype`), `count` the class count; `word` what a run reads the codes by: their address, or the hand-off slot of
    codes made on the device."""
    var word: Int
    var codes: List[Int32]
    var classes: List[UInt64]
    var count: Int
    var dtype: Int
    var text: List[UInt8]  # TEXT classes (dtype MEMBER_LABELS_TEXT): NUL-ended UTF-8 values in class order

    def __init__(out self):
        self.word = 0
        self.codes = List[Int32]()
        self.classes = List[UInt64]()
        self.count = 0
        self.dtype = MEMBER_I64
        self.text = List[UInt8]()


def _encode(address: Int, dtype: Int, n: Int, mut stay: GraphLent) raises -> _Labels:
    """THE core label encoder (`labels_prepare_targets`, the call `classical_encode_labels` makes for a numeric label
    vector): the sorted distinct labels and each row's class index. Once per call. Labels lent on the device are coded there
    (x_prep/lent_labels.mojo), in a room and a slot of `stay`."""
    if on_device(dtype) and n > 0:
        var there = _Labels()
        var at = 0
        var made = lent_label_codes(stay.answers, address, dtype, n, "graph function", at, MEMBER_LABELS_ANY_NUMBER)
        there.count = made.count()
        there.dtype = made.dtype
        there.classes = made.words.copy()
        there.word = stay.slots.word(at, n, True)
        return there^
    var base = dtype & _DTYPE_MASK
    if base == MEMBER_LABELS_TEXT:
        # TEXT labels (audit-p3-f7; the function surface's TEXT array of lane F6b S-TEXT: `n` NUL-ended UTF-8 values
        # packed one after another): THE str-label encoder the Python door's str path runs (`classical_encode_labels`
        # -> bindings/str_labels_native_door.mojo `str_encode`; core/member_labels.mojo `member_labels_encode_text`):
        # the classes in code-point order, each label's code its class's rank. Once per call.
        var text = _Labels()
        var held = member_labels_encode_text(MemberMatrix(address, n, 1, MEMBER_LABELS_TEXT), "graph function",
                                             text.codes)
        text.count = held.count()
        text.dtype = MEMBER_LABELS_TEXT
        text.text = held.text_bytes()
        text.word = Int(text.codes.unsafe_ptr())
        return text^
    var code: Int
    if base == MEMBER_F32:
        code = 0
    elif base == MEMBER_F64:
        code = 1
    elif base == MEMBER_I32:
        code = 2
    elif base == MEMBER_I64:
        code = 3
    else:
        raise Error("TypeError: mojolearn core C API: labels of dtype code " + String(base) + " are not encoded "
            + "(float32, float64, int32 and int64 labels are)")
    var out = _Labels()
    out.codes = List[Int32](unsafe_uninit_length=max(n, 1))
    var wide = List[UInt64](unsafe_uninit_length=max(n, 1))
    var k = 0
    if n > 0:
        k = labels_prepare_targets[LabelsHostKernels](LabelsPrepareRequest(address, Int(wide.unsafe_ptr()),
                                                                           Int(out.codes.unsafe_ptr()), 0, code, n,
                                                                           0, 0))
    out.classes = List[UInt64](capacity=max(k, 1))
    for i in range(k):  # small-loop(the distinct classes, once per call)
        out.classes.append(wide[i])
    _ = len(wide)
    out.count = k
    out.dtype = MEMBER_F64 if code < 2 else MEMBER_I64
    out.word = Int(out.codes.unsafe_ptr())
    return out^


def _keep_classes(a: _IP, var name: String, labels: _Labels) raises:
    """The sorted classes as a vector in the labels' own kind (int64 or float64), as Python returns them; TEXT
    classes as a TEXT field (core/result_store.mojo TEXT form: `count` NUL-ended values back to back, rank 1)."""
    if labels.dtype == MEMBER_LABELS_TEXT:
        _keep(a, name^, MEMBER_LABELS_TEXT, 1, labels.count, 0, labels.text.copy())
        return
    _keep(a, name^, labels.dtype, 1, labels.count, 0, _copied(Int(labels.classes.unsafe_ptr()), labels.count, 8))


# ---- 0 connected_components (ints 0 A's dtype, 1 n, 2 m, 3 directed, 4 connection, 5 return_labels, 6 labels'
#      capacity; A5 labels (I32 [n]), A6 n_components (one Int64 frame word))


def _connected_components(a: _IP, q: _IP) raises:
    if q[unsafe_offset=3] != 0 and q[unsafe_offset=4] == 1:  # lane w780: the strong components of a directed graph
        _strong_components(a, q)
        return
    var n: Int
    var g = _Graph()
    var dense = 0
    if _sparse(q[unsafe_offset=0]):
        g = _graph_csr(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], "connected_components", True)
        n = g.n
    else:
        xn_graph_square_check(q[unsafe_offset=1], q[unsafe_offset=2])
        n = q[unsafe_offset=1]
        dense = a[unsafe_offset=0]
    # the labels: the caller's buffer, or the entry's own when return_labels is False (the kernel writes them), or for a
    # call lent its graph on the device and given no dst (address 0 though they are asked: core/function_call.mojo
    # `_answered_there`; lane w911a) the RESULT field "labels", a dense graph's on the device
    var own = List[Int32]()
    var labels = a[unsafe_offset=GRAPH_FN_OUT0]
    var asked = labels == 0 and q[unsafe_offset=5] != 0
    var stay = GraphLent()
    var held = LentSlots()
    if dense != 0 and on_device(q[unsafe_offset=0]) and n > 0:
        dense = _lent_word(held, dense, n * n, q[unsafe_offset=0])
        if asked:
            labels = stay.place(MEMBER_I32, n)
    if labels == 0:
        own = List[Int32](unsafe_uninit_length=max(n, 1))
        labels = Int(own.unsafe_ptr())
    elif labels > 0 and q[unsafe_offset=6] < n:
        raise Error("RuntimeError: graph function entry: the labels buffer is shorter than n")
    var components = 0
    # lane doors-device (P1): inside the calling thread's resident scope (core/resident_scope.mojo) a dense A is the
    # image store's resident slot of its words (found, or put once: x_neighbors/iter_device.mojo `op_cc_iterate`), as
    # the old door's scope block gave it; 0 outside a scope, for a sparse A and on the CPU column (one atomic load)
    var scope_block = List[Int]()
    var block_at = 0
    if dense > 0 and n > 0:
        block_at = resident_scope_block(dense, n * n, scope_block)
    if n > 0:
        components = components_run(_xn(a), ComponentsRequest(_sparse(q[unsafe_offset=0]), g.indptr, g.indices, g.nnz, dense,
                                                              labels, n, block_at))
    _ = len(scope_block)  # read by the image through `block_at` during the run
    _ = g^  # the admitted lists, read by the kernels above
    held.keep()
    if asked and stay.made():
        _put(a, stay.field(0, String("labels"), [n]))
    elif asked:
        _keep(a, String("labels"), MEMBER_I32, 1, n, 0, _copied(labels, n, 4))
    _ = len(own)
    if a[unsafe_offset=GRAPH_FN_OUT1] != 0:
        _I64P(unsafe_from_address=a[unsafe_offset=GRAPH_FN_OUT1])[unsafe_offset=0] = Int64(components)


def _strong_components(a: _IP, q: _IP) raises:
    """Operation 0 with connection='strong' of a directed graph (x_neighbors/csgraph_more.mojo)."""
    var n = q[unsafe_offset=1]
    var held = _Graph()
    xn_graph_square_check(n, q[unsafe_offset=2])
    # (lane w911a: a dense graph lent on the device leaves its labels there, answered as the field "labels" when the call
    # was given no dst for them, brought to the dst otherwise)
    var g = _csg_graph(a, q, "", "connected_components", held)
    var labels = List[Int32]()
    var stay = GraphLent()
    var count = csg_strong_components(g, labels, stay)
    if a[unsafe_offset=GRAPH_FN_OUT0] != 0:
        if q[unsafe_offset=6] < n:
            raise Error("RuntimeError: graph function entry: the labels buffer is shorter than n")
        if stay.made():
            var home = words_home(stay.address(0), n)  # (the answer's own words, to the caller's dst)
            unsafe_memcpy(dest=_F32P(unsafe_from_address=a[unsafe_offset=GRAPH_FN_OUT0]), src=home.unsafe_ptr(), count=n)
        elif n > 0:
            unsafe_memcpy(dest=_I32P(unsafe_from_address=a[unsafe_offset=GRAPH_FN_OUT0]), src=labels.unsafe_ptr(), count=n)
    elif q[unsafe_offset=5] != 0 and stay.made():
        _put(a, stay.field(0, String("labels"), [n]))
    elif q[unsafe_offset=5] != 0:
        _put(a, result_words(String("labels"), labels))
    if a[unsafe_offset=GRAPH_FN_OUT1] != 0:
        _I64P(unsafe_from_address=a[unsafe_offset=GRAPH_FN_OUT1])[unsafe_offset=0] = Int64(count)
    _ = held^  # the graph, read by the run above
    _ = len(labels)


# ---- 1 shared_neighbors_graph (ints 0 knn's dtype, 1 n, 2 k; floats 0 prune_snn; sink: graph)


def _snn(a: _IP, q: _IP, ff: Int) raises:
    var prune = _f(ff, 0)
    xn_snn_prune_check(prune)
    var g = _Graph()
    var n = q[unsafe_offset=1]
    # the neighbor lists: a CSR graph (each row's stored columns, rows of any length) or an (n, k) int32 array
    var lists = a[unsafe_offset=0]
    var offsets = 0
    var entries = 0
    var k_uniform = 0
    if _sparse(q[unsafe_offset=0]):
        g = _graph_csr(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], "shared_neighbors_graph", True)
        n = g.n
        lists = g.indices
        offsets = g.indptr
        entries = g.nnz
    else:
        k_uniform = q[unsafe_offset=2]
        xn_snn_shape_check(n, k_uniform)
        entries = n * k_uniform
        if on_device(q[unsafe_offset=0]):
            _snn_lent(a, SnnRequest(0, lists, entries, k_uniform, 0, n, prune), q[unsafe_offset=0])
            return
    var indptr = List[Int32](length=n + 1, fill=Int32(0))
    var outcome = snn_run(_xn(a), SnnRequest(offsets, lists, entries, k_uniform, Int(indptr.unsafe_ptr()), n, prune))
    _ = g^  # the admitted lists, read by the kernel above
    _keep_csr(a, "graph", Int(indptr.unsafe_ptr()), n, n, Int(outcome.indices.unsafe_ptr()),
              Int(outcome.data.unsafe_ptr()), outcome.nnz)
    _ = len(indptr)
    _ = outcome^


def _snn_lent(a: _IP, given: SnnRequest, dtype: Int) raises:
    """`_snn` of an (n, k) table lent on the device (lane w911a: knn_graph's, refine's or fingerprint_kneighbors' int32
    indices): read there, and the graph's three arrays stay there. As `snn_run`, a first room and then the counted one."""
    var slots = LentSlots()
    var stay = GraphLent()
    var request = given.copy()
    request.indices = _lent_word(slots, given.indices, given.nnz, dtype)
    request.out_indptr = stay.place_ids(given.n + 1)
    var info = List[Int32](length=2, fill=Int32(0))
    var spare = List[Int32](length=1, fill=Int32(0))
    var cap = xn_snn_room(given.n, given.nnz)
    for _ in range(2):  # driver-loop: the first room, then the room the run counted
        var ids = stay.place_ids(cap)
        var weights = stay.place_ids(cap)
        var nnz = snn_fill(_xn(a), request, ids, weights, cap, info, spare)
        if nnz <= cap:
            slots.keep()
            stay.widen(request.out_indptr, given.n + 1)
            stay.land(ids, MEMBER_I32, nnz)
            stay.land(weights, MEMBER_F32, nnz)
            _put(a, stay.field(0, String("graph.indptr"), [given.n + 1]))
            _put(a, stay.field(1, String("graph.indices"), [nnz]))
            _put(a, stay.field(2, String("graph.data"), [nnz]))
            _keep_shape(a, "graph", given.n, given.n)
            return
        cap = nnz
    raise Error("RuntimeError: shared_neighbors_graph: the image refused the room it counted")


# ---- 2-6 the fingerprint functions (ints 0 X's dtype, 1 Y's dtype (Y absent: its address 0), 2 n, 3 X's columns,
#      4 m, 5 Y's columns, 6 metric (FP_TANIMOTO / FP_MINMAX); 5: 7 n_neighbors, 8 return_distance, 9 / 10 the
#      outputs' capacities, A5 distances (F32 [n,k]), A6 indices (I64 [n,k]); 6: floats 0 radius)


struct _Fp(Movable):
    """One admitted fingerprint matrix (bindings/fingerprint_input_unpack.mojo `fp_input`): its address, rows and
    width (packed BYTES per row for Tanimoto, features for MinMax) and the float32 counts it converted."""
    var address: Int
    var rows: Int
    var width: Int
    var held: List[Float32]

    def __init__(out self):
        self.address = 0
        self.rows = 0
        self.width = 0
        self.held = List[Float32]()


def _lent_word(mut slots: LentSlots, address: Int, words: Int, dtype: Int) raises -> Int:
    """The address an array of `words` 4-byte words is handed to the family's kernels by: a host array's own, or for one
    lent on the device (its dtype word's device bit; lane w911) its slot in the hand-off store, a negative word that they
    copy device to device (core/fold_x_device.mojo). They run on their own context, so the session's queue, which may
    still write the array, is drained first."""
    if not on_device(dtype) or words < 1:
        return address
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        sequence_ctx().synchronize()
    return slots.word(address, words, True)


def _fp_input(address: Int, dtype: Int, rows: Int, cols: Int, metric: Int, caller: String,
              name: String, mut slots: LentSlots) raises -> _Fp:
    """`fp_input` in its words: Tanimoto keeps the caller's integer words as they are (their bytes are the packed
    bits: int32 words four bytes a column, int64 eight), MinMax reads float32 counts (an integer matrix converted
    once, as `admit_typed(..., "<f4")`)."""
    var out = _Fp()
    var base = dtype & _DTYPE_MASK
    out.address = address
    out.rows = rows
    if metric == FP_MINMAX:
        if base != MEMBER_F32:
            out.held = _f32_rows(address, dtype, rows, cols)
            out.address = Int(out.held.unsafe_ptr())
        else:
            out.address = _lent_word(slots, address, rows * cols, dtype)
        out.width = cols
        fp_shape_check(caller, rows, cols, name)
        return out^
    # lane doors-data D5 (the deleted door bindings/fingerprint_input_unpack.mojo `fp_input`: any integer words): uint8
    # / int8 bytes, int16 / uint16 words two bytes a column, int32 / uint32 four, int64 / uint64 eight (taken by pointer:
    # core/function_call.mojo, graph.json's dtypes), their bytes the packed bits. Boolean rows (lane fn-gaps: BOOL is in
    # graph.json's X / Y dtypes, so a dense bool array is no longer refused and a strided one is no longer widened to
    # int64 words) are taken by pointer one byte a column, as the old door took a numpy bool array as '<u1'
    # (bindings/fingerprint_input_unpack.mojo:56-66 at 216b2387dc): a 0 / 1 byte's popcount counts the set columns
    var item = 0
    if base == MEMBER_U8 or base == _FP_I8 or base == _FP_BOOL:
        item = 1
    elif base == _FP_I16 or base == _FP_U16:
        item = 2
    elif base == MEMBER_I32 or base == _FP_U32:
        item = 4
    elif base == MEMBER_I64 or base == _FP_U64:
        item = 8
    if item == 0:
        raise Error("TypeError: " + caller + ": " + name + " must hold bit-packed fingerprints as an integer "
                    + "array (numpy.packbits(bits, axis=1) gives uint8 rows; uint32 or uint64 words also serve) "
                    + "or boolean rows with one column per bit, got an array of kind 'f'")
    # uint8 rows (audit-p3-f7; the function surface's U8 array, lane F6b S-U8): numpy.packbits' bytes, or boolean rows
    # one byte a column (a 0 / 1 byte: the popcounts of the bytes count the set columns exactly, the door's
    # bindings/fingerprint_input_unpack.mojo:56-66 note); wider words `item` bytes a column
    out.width = cols * item
    fp_shape_check(caller, rows, out.width, name)
    # (only int32 and int64 words are marked "device_read": whole 4-byte words, as the hand-off store holds)
    out.address = _lent_word(slots, address, rows * out.width // 4, dtype)
    return out^


def _fp_caller(operation: Int) -> String:
    if operation == GRAPH_FN_TANIMOTO:
        return String("tanimoto_similarity")
    if operation == GRAPH_FN_MINMAX:
        return String("minmax_similarity")
    if operation == GRAPH_FN_FP_DISTANCES:
        return String("fingerprint_distances")
    if operation == GRAPH_FN_FP_KNEIGHBORS:
        return String("fingerprint_kneighbors")
    return String("fingerprint_radius_neighbors_graph")


def _fingerprint(operation: Int, a: _IP, q: _IP, ff: Int) raises:
    var caller = _fp_caller(operation)
    var metric = q[unsafe_offset=6]
    var slots = LentSlots()
    var x = _fp_input(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=2], q[unsafe_offset=3], metric, caller, "X", slots)
    var has_y = a[unsafe_offset=1] != 0
    var y = _Fp()
    if has_y:
        y = _fp_input(a[unsafe_offset=1], q[unsafe_offset=1], q[unsafe_offset=4], q[unsafe_offset=5], metric, caller, "Y", slots)
    else:
        # X again as the index rows (the door's `_fp_alias`: the same address, no second admission)
        y.address = x.address
        y.rows = x.rows
        y.width = x.width
    fp_width_check(caller, x.width, y.width)
    var rows = FpRows(x.address, y.address, x.rows, y.rows, x.width, metric)
    var driver = _xn(a)
    # rows lent on the device: the answers are device fields of the RESULT (lanes w911, w911a)
    var there = on_device(q[unsafe_offset=0]) or (has_y and on_device(q[unsafe_offset=1]))
    if operation == GRAPH_FN_FP_KNEIGHBORS:
        var k = q[unsafe_offset=7]
        var cells = rows.n * k
        fp_neighbors_check(caller, k, rows.m if has_y else rows.m - 1)
        if (a[unsafe_offset=GRAPH_FN_OUT0] != 0 and q[unsafe_offset=9] < cells) or q[unsafe_offset=10] < cells:
            raise Error("RuntimeError: graph function entry: a neighbors buffer is shorter than n x n_neighbors")
        var stay = GraphLent()
        # which outputs this call answers itself (address 0 though asked: core/function_call.mojo `_answered_there`)
        var keeps_near = there and a[unsafe_offset=GRAPH_FN_OUT0] == 0 and q[unsafe_offset=8] != 0
        var keeps_ids = there and a[unsafe_offset=GRAPH_FN_OUT1] == 0
        # the distances: the caller's buffer, or the entry's own when return_distance is False (the kernel writes them)
        var own = List[Float32]()
        var dist = stay.place(MEMBER_F32, cells) if keeps_near else a[unsafe_offset=GRAPH_FN_OUT0]
        if dist == 0:
            own = List[Float32](unsafe_uninit_length=max(cells, 1))
            dist = Int(own.unsafe_ptr())
        # the kernels write int32 ids; the public indices are int64, as NearestNeighbors.kneighbors returns them
        if keeps_ids:
            var ids = stay.place_ids(max(cells, 1))
            fp_knn_run(driver, rows, dist, ids, k, not has_y, caller)
            stay.widen(ids, cells)
        else:
            var idx = List[Int32](unsafe_uninit_length=max(cells, 1))
            fp_knn_run(driver, rows, dist, Int(idx.unsafe_ptr()), k, not has_y, caller)
            radius_widen_run(Int(idx.unsafe_ptr()), a[unsafe_offset=GRAPH_FN_OUT1], cells)
            _ = len(idx)
        _ = len(own)
        if keeps_near:
            _put(a, stay.field(0, String("distances"), [rows.n, k]))
        if keeps_ids:
            _put(a, stay.field(1 if keeps_near else 0, String("indices"), [rows.n, k]))
    elif operation == GRAPH_FN_FP_RADIUS and there:
        # `fp_radius_run` over the call's device words: its refusals, the count (the total is the one word home), the
        # offsets of the cells and of the rows left there, the columns and distances sized from the total
        var radius = _f(ff, 0)
        fp_radius_request_check(caller, rows, radius)
        fp_admit_run(driver, rows, caller)
        var stay = GraphLent()
        var cells = stay.place_ids(max(fp_radius_cells(rows), 1))
        var starts = stay.place_ids(rows.n + 1)
        var nnz = fp_radius_count_into(driver, rows, starts, cells, radius, not has_y)
        stay.widen(starts, rows.n + 1)
        var ids = stay.place(MEMBER_I32, nnz)
        var near = stay.place(MEMBER_F32, nnz)
        if nnz > 0:
            fp_radius_emit_from(driver, rows, cells, nnz, radius, not has_y, ids, near)
        _put(a, stay.field(0, String("graph.indptr"), [rows.n + 1]))
        _put(a, stay.field(1, String("graph.indices"), [nnz]))
        _put(a, stay.field(2, String("graph.data"), [nnz]))
        _keep_shape(a, String("graph"), rows.n, rows.m)
    elif operation == GRAPH_FN_FP_RADIUS:
        var indptr = List[Int32](length=rows.n + 1, fill=Int32(0))
        var outcome = fp_radius_run(driver, rows, Int(indptr.unsafe_ptr()), _f(ff, 0), not has_y, caller)
        _keep_csr(a, "graph", Int(indptr.unsafe_ptr()), rows.n, rows.m, Int(outcome.indices.unsafe_ptr()),
                  Int(outcome.data.unsafe_ptr()), outcome.nnz)
        _ = len(indptr)
        _ = outcome^
    else:
        var name = String("distances") if operation == GRAPH_FN_FP_DISTANCES else String("similarity")
        var words = rows.n * rows.m
        if there and words > 0:
            var answers = LentAnswers(True)
            var dst = slots.word(answers.alloc(4 * words), words, True)
            fp_pairs_run(driver, rows, dst, operation == GRAPH_FN_FP_DISTANCES, caller)
            _put(a, answers.field(0, name^, MEMBER_F32, [rows.n, rows.m]))
        else:
            var res = _bytes(words, 4)
            fp_pairs_run(driver, rows, Int(res.unsafe_ptr()), operation == GRAPH_FN_FP_DISTANCES, caller)
            _keep(a, name^, MEMBER_F32, 2, rows.n, rows.m, res^)
    slots.keep()
    _ = x^  # the admitted rows, read by the kernels above
    _ = y^


# ---- 7 spatial_neighbors (ints 0 coords' dtype, 1 n, 2 d, 3 coord_type (0 generic / None, 1 grid), 4 n_neighs, 5 radius's count
#      (0: None) with its values lent at A7, 6 delaunay, 7 n_rings, 8 transform, 9 set_diag; floats 0 percentile
#      (-1: None); sink: connectivities, distances)

comptime _SPATIAL = "spatial_neighbors"


def _float_text(v: Float64) -> String:
    """A float as the door's refusals print it (`String(Float64)`, the door's own call)."""
    return String(v)


def _spatial_number(name: String, v: Float64) raises -> Float64:
    """`_sp_number`'s value rule: finite and not negative (its type rule is the schema's)."""
    if not (v >= 0.0) or v > 1.7976931348623157e308:
        raise Error("ValueError: " + _SPATIAL + ": " + name + " must be finite and not negative, got "
                    + _float_text(v))
    return v


def _spatial_neighbors(a: _IP, q: _IP, ff: Int) raises:
    # the door's order (bindings/neighbors_spatial_native_door.mojo:103-197): coord_type, n_neighs, delaunay,
    # n_rings, set_diag, transform, percentile, radius, then the coordinates
    var grid = q[unsafe_offset=3] == 1
    var n_neighs = q[unsafe_offset=4]
    var delaunay = q[unsafe_offset=6] != 0
    var n_rings = q[unsafe_offset=7]
    if grid:
        if n_rings < 1:
            raise Error("ValueError: " + _SPATIAL + ": n_rings must be at least 1, got " + String(n_rings))
    elif n_rings != 1:
        raise Error("ValueError: " + _SPATIAL + ": n_rings applies to coord_type='grid' only; with generic "
                    + "coordinates it must be 1, got " + String(n_rings))
    var set_diag = q[unsafe_offset=9] != 0
    var transform = q[unsafe_offset=8]
    var percentile = _f(ff, 0)
    if percentile > 100.0:
        raise Error("ValueError: " + _SPATIAL + ": percentile must be in [0, 100], got " + String(percentile))
    var radius = 0.0
    var has_radius = q[unsafe_offset=5] > 0
    var interval = False
    var lo = 0.0
    var hi = 0.0
    if has_radius:
        var values = _F64P(unsafe_from_address=a[unsafe_offset=GRAPH_FN_LENT0])
        if q[unsafe_offset=5] == 1:
            radius = _spatial_number("radius", values[unsafe_offset=0])
        elif q[unsafe_offset=5] == 2:
            var r0 = _spatial_number("radius", values[unsafe_offset=0])
            var r1 = _spatial_number("radius", values[unsafe_offset=1])
            lo = min(r0, r1)
            hi = max(r0, r1)
            interval = True
            radius = hi
        else:
            raise Error("ValueError: " + _SPATIAL + ": radius as an interval must hold two numbers")
    var source = SP_SOURCE_KNN
    if delaunay:
        source = SP_SOURCE_DELAUNAY
    elif has_radius and not grid:
        source = SP_SOURCE_RADIUS
    if grid:
        if percentile >= 0.0:
            raise Error("ValueError: " + _SPATIAL + ": percentile is not supported for grid coordinates; it only "
                        + "applies to generic (non-grid) graphs")
        interval = False
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    if n < 1:
        raise Error("ValueError: " + _SPATIAL + ": coords must hold at least one point")
    if d < 1:
        raise Error("ValueError: " + _SPATIAL + ": coords must have at least one column")
    if delaunay and d < 2:
        raise Error("ValueError: Need at least 2-D data")  # (scipy.spatial.Delaunay's words)
    if source == SP_SOURCE_KNN and (n_neighs < 1 or n_neighs > n - 1):
        raise Error("ValueError: " + _SPATIAL + ": n_neighs must be in [1, n_points - 1] = [1, " + String(n - 1)
                    + "], got " + String(n_neighs))
    var slots = LentSlots()
    var coords = _lent_word(slots, a[unsafe_offset=0], n * d, q[unsafe_offset=0])
    var request = SpatialGraphRequest(coords, n, source, n_neighs, radius, interval, lo, hi, percentile, set_diag,
                                      transform, d, grid, n_rings, 0, 0, 0)
    if delaunay and d > 3:  # the exact triangulation of any dimension makes the edges, the graph's stages the rest
        var edges = DelaunayEdges(coords, n, d)
        request.source = SP_SOURCE_GIVEN
        request.given = edges.count
        request.given_starts = edges.starts
        request.given_items = edges.items
        _spatial_neighbors_made(a, request)
        edges.keep()
    else:
        _spatial_neighbors_made(a, request)
    slots.keep()


def _spatial_neighbors_made(a: _IP, request: SpatialGraphRequest) raises:
    """The run and its answers: on the device for coordinates lent there, else host fields."""
    var n = request.n
    if request.coords < 0:
        _spatial_neighbors_lent(a, request)
        return
    var outcome = spatial_graph_run(_xn(a), request)
    _keep_csr(a, "connectivities", Int(outcome.conn_indptr.unsafe_ptr()), n, n, Int(outcome.conn_indices.unsafe_ptr()),
              Int(outcome.conn_data.unsafe_ptr()), outcome.conn_nnz)
    _keep_csr(a, "distances", Int(outcome.dist_indptr.unsafe_ptr()), n, n, Int(outcome.dist_indices.unsafe_ptr()),
              Int(outcome.dist_data.unsafe_ptr()), outcome.dist_nnz)
    _ = outcome^


def _spatial_neighbors_lent(a: _IP, request: SpatialGraphRequest) raises:
    """The graphs of points lent on the device (lane w911a): the six arrays stay there. As `spatial_graph_run`, a first
    room and then the counted ones."""
    var n = request.n
    var stay = GraphLent()
    var info = List[Int32](length=SP_INFO_WORDS, fill=Int32(0))
    var starts = stay.place_ids(n + 1)
    var dist_starts = stay.place_ids(n + 1)
    var room = spatial_graph_room(request)
    for _ in range(SPATIAL_GRAPH_RUNS):  # driver-loop: the first room, then the rooms the run counted
        var at: Array[Int, 6] = [starts, stay.place_ids(room), stay.place_ids(room), dist_starts, stay.place_ids(room),
                                 stay.place_ids(room)]
        var need = spatial_graph_fill(_xn(a), request, at, room, info)
        if need == 0:
            for g in range(2):  # small-loop(the two graphs)
                var nnz = Int(info[g])
                var name = String("distances") if g == 1 else String("connectivities")
                stay.widen(at[3 * g], n + 1)
                stay.land(at[3 * g + 1], MEMBER_I32, nnz)
                stay.land(at[3 * g + 2], MEMBER_F32, nnz)
                _put(a, stay.field(3 * g, name + ".indptr", [n + 1]))
                _put(a, stay.field(3 * g + 1, name + ".indices", [nnz]))
                _put(a, stay.field(3 * g + 2, name + ".data", [nnz]))
                _keep_shape(a, name, n, n)
            return
        room = need
    raise Error("RuntimeError: spatial_neighbors: the image refused the room it counted")


# ---- 8 spatial_autocorr (ints 0 X's dtype, 1 connectivities' dtype, 2 n (X rows), 3 f (X columns), 4 the
#      connectivities' rows, 5 their columns, 6 the genes' count (A2: int32, absent 0), 7 mode, 8 transformation,
#      9 n_perms (GRAPH_FN_NONE: None), 10 two_tailed, 11 corr_method (SA_CORR_NONE: None), 12 seed (GRAPH_FN_NONE:
#      None), 13 alternative (SA_ALT_SQUIDPY: None), 14 genes' dtype; sink: Squidpy's columns)


def _spatial_autocorr(a: _IP, q: _IP) raises:
    comptime who = "spatial_autocorr"
    var mode = q[unsafe_offset=7]
    var n_perms = 0
    if q[unsafe_offset=9] != GRAPH_FN_NONE:
        n_perms = q[unsafe_offset=9]
        if n_perms < 1:
            raise Error("ValueError: " + who + ": n_perms must be None or at least 1, got " + String(n_perms))
    var two_tailed = q[unsafe_offset=10] != 0
    var corr = q[unsafe_offset=11]
    var seed = 0
    if q[unsafe_offset=12] != GRAPH_FN_NONE:
        seed = q[unsafe_offset=12]
        if seed < 0:
            raise Error("ValueError: " + who + ": seed must not be negative, got " + String(seed))
    var alternative = q[unsafe_offset=13]
    if alternative != SA_ALT_SQUIDPY and two_tailed:
        raise Error("ValueError: " + who + ": give two_tailed=True or alternative, not both (alternative="
                    + "'two-sided' is the two-tailed test)")
    var g = _graph_of(a[unsafe_offset=1], q[unsafe_offset=1], q[unsafe_offset=4], q[unsafe_offset=5], who)
    var n = g.n
    var nnz = g.nnz
    if n < 2:
        raise Error("ValueError: " + who + ": the connectivities must hold at least two cells, got " + String(n))
    if nnz < 1:
        raise Error("ValueError: " + who + ": the connectivities hold no edge")
    var x_rows = q[unsafe_offset=2]
    var mf = q[unsafe_offset=3]
    var dense = List[Float32]()
    var slots = LentSlots()
    var x = a[unsafe_offset=0]
    if _sparse(q[unsafe_offset=0]):
        dense = _densify(a[unsafe_offset=0], q[unsafe_offset=0], x_rows, mf, who)
        x = Int(dense.unsafe_ptr())
    else:  # (lane w911a: a dense X lent on the device is a slot the run copies there, x_neighbors/spatial_dev.mojo `up_f`)
        x = _lent_word(slots, x, x_rows * mf, q[unsafe_offset=0])
    if x_rows != n:
        raise Error("ValueError: " + who + ": X has " + String(x_rows) + " rows but the connectivities have "
                    + String(n) + " cells")
    var m = mf
    if a[unsafe_offset=2] != 0:
        m = q[unsafe_offset=6]
    if m < 1:
        raise Error("ValueError: " + who + ": there is no feature to test (X has no column or genes is empty)")
    var genes = _lent_word(slots, a[unsafe_offset=2], m, q[unsafe_offset=14]) if a[unsafe_offset=2] != 0 else 0
    # an array lent on the device: Squidpy's columns stay there
    var there = on_device(q[unsafe_offset=0] | q[unsafe_offset=1] | (q[unsafe_offset=14] if genes != 0 else 0))
    var stay = GraphLent()
    var lands = List[Int]()
    var v = 0
    if there:
        v = stay.answers.room(SA_R_COLS * m)
        lands.append(stay.slots.word(v, SA_R_COLS * m, True))
        lands.append(stay.place(MEMBER_I32, m))
    var outcome = spatial_autocorr_run(_xn(a), AutocorrRunRequest(g.indptr, g.indices, g.data, x, genes, n, nnz, mf,
                                                                 m, mode, q[unsafe_offset=8] != 0, n_perms, seed, two_tailed,
                                                                 alternative, corr), lands)
    _ = g^  # the admitted graph, read by the kernels above
    _ = len(dense)
    slots.keep()
    # PACK: Squidpy's columns in the door's order (bindings/neighbors_spatial_native_door.mojo:395-416)
    if there:
        _put(a, stay.field(0, String("genes"), [m]))
    else:
        _keep(a, "genes", MEMBER_I32, 1, m, 0, _copied(Int(outcome.order.unsafe_ptr()), m, 4))
        v = Int(outcome.values.unsafe_ptr())
    _column(a, String("I") if mode == SA_MORAN else String("C"), v, SA_R_STAT, m, there, stay)
    _column(a, "pval_norm", v, SA_R_PNORM, m, there, stay)
    _column(a, "var_norm", v, SA_R_VNORM, m, there, stay)
    if n_perms > 0:
        _column(a, "pval_z_sim", v, SA_R_PZSIM, m, there, stay)
        _column(a, "pval_sim", v, SA_R_PSIM, m, there, stay)
        _column(a, "var_sim", v, SA_R_VSIM, m, there, stay)
    _column(a, "pval_rand", v, SA_R_PRAND, m, there, stay)
    _column(a, "var_rand", v, SA_R_VRAND, m, there, stay)
    if corr != SA_CORR_NONE:
        var suffix = String("_fdr_bh") if corr == SA_CORR_BH else String("_bonferroni")
        _column(a, "pval_norm" + suffix, v, SA_R_ADJ + 0, m, there, stay)
        if n_perms > 0:
            _column(a, "pval_z_sim" + suffix, v, SA_R_ADJ + 2, m, there, stay)
            _column(a, "pval_sim" + suffix, v, SA_R_ADJ + 3, m, there, stay)
        _column(a, "pval_rand" + suffix, v, SA_R_ADJ + 1, m, there, stay)
    _ = outcome^
    _ = stay^  # (the room the columns are copied from)


def _column(a: _IP, var name: String, values: Int, k: Int, m: Int, there: Bool, mut stay: GraphLent) raises:
    """Column k of the run's m-row values at `values` into the call's result, on the device where they lie there."""
    if not there:
        _keep_f32(a, name^, values + 4 * k * m, m, 0)
        return
    stay.own(values + 4 * k * m, MEMBER_F32, m)
    _put(a, stay.field(len(stay.at) - 1, name^, [m]))


# ---- 9 ripley (ints 0 clusters' dtype, 1 n, 2 d, 3 the clusters' count, 4 the support's count (A2: float32, absent
#      0), 5 mode, 6 metric, 7 n_neigh, 8 n_simulations, 9 n_observations, 10 n_steps, 11 seed, 12 edge_correction
#      (RP_CORR_SQUIDPY: None), 13 window's count (its values lent at A7), 14 coords' dtype, 15 support's; floats 0 max_dist (-1: None), 1 area (-1:
#      None), 2 the window code (RP_WINDOW_*); sink: the mode's stat, sims_stat, bins, pvalues, clusters, area)


def _mode_name(mode: Int) -> String:
    if mode == RP_MODE_F:
        return String("F")
    if mode == RP_MODE_G:
        return String("G")
    if mode == RP_MODE_L:
        return String("L")
    return String("K")


def _corr_name(corr: Int) -> String:
    if corr == RP_CORR_ISOTROPIC:
        return String("isotropic")
    if corr == RP_CORR_TRANSLATION:
        return String("translation")
    if corr == 1:
        return String("border")
    return String("none")


def _ripley(a: _IP, q: _IP, ff: Int) raises:
    comptime who = "ripley"
    var mode = q[unsafe_offset=5]
    var n_neigh = q[unsafe_offset=7]
    var n_sims = q[unsafe_offset=8]
    var n_obs = q[unsafe_offset=9]
    var max_dist = _f(ff, 0)
    var seed = q[unsafe_offset=11]
    var steps: Int
    var support = 0
    if a[unsafe_offset=2] != 0:
        steps = q[unsafe_offset=4]
        support = a[unsafe_offset=2]
        if steps < 2:
            raise Error("ValueError: " + who + ": support must hold at least two radii")
    else:
        steps = q[unsafe_offset=10]
        if steps < 2:
            raise Error("ValueError: " + who + ": n_steps must be at least 2, got " + String(steps))
    var area = _f(ff, 1)
    if area != -1.0:
        if not (area > 0.0):
            raise Error("ValueError: " + who + ": area must be positive")
    else:
        area = 0.0
    var corr = q[unsafe_offset=12]
    if corr != RP_CORR_SQUIDPY and (mode == RP_MODE_F or mode == RP_MODE_G):
        raise Error("ValueError: " + who + ": edge_correction applies to mode 'K' and 'L' (spatstat's Kest); "
                    + "mode 'F' and 'G' take None")
    # the metric (lane w1012): the distance body's code (0 the euclidean distance), refused where the statistic has no meaning
    var metric = q[unsafe_offset=6]
    if not ripley_correction_serves(metric, corr):
        if corr == RP_CORR_ISOTROPIC:
            raise Error("ValueError: " + who + ": edge_correction='isotropic' weighs a pair by the arc of the euclidean circle "
                        + "through it that lies in the window; pass metric='euclidean', or another edge_correction")
        raise Error("ValueError: " + who + ": edge_correction='" + _corr_name(corr) + "' needs a distance of the two points' "
                    + "difference: metric 'euclidean', 'sqeuclidean', 'manhattan' or 'chebyshev'; pass one of them, or "
                    + "edge_correction=None or 'none'")
    if metric == PD_HAVERSINE and (mode == RP_MODE_L or mode == RP_MODE_K):
        raise Error("ValueError: Unsupported metric 'haversine' (" + who + ": mode 'L' and 'K' compare the pairs with a "
                    + "plane area; mode 'F' and 'G' take it)")
    var window = Int(_f(ff, 2))
    var wx0 = 0.0
    var wx1 = 0.0
    var wy0 = 0.0
    var wy1 = 0.0
    if window == RP_WINDOW_GIVEN:
        if q[unsafe_offset=13] != 4:
            raise Error("ValueError: " + who + ": window as a rectangle must hold (xmin, xmax, ymin, ymax)")
        var w = _F64P(unsafe_from_address=a[unsafe_offset=GRAPH_FN_LENT0])
        wx0 = w[unsafe_offset=0]
        wx1 = w[unsafe_offset=1]
        wy0 = w[unsafe_offset=2]
        wy1 = w[unsafe_offset=3]
        if not (wx1 > wx0) or not (wy1 > wy0):
            raise Error("ValueError: " + who + ": window must have xmax > xmin and ymax > ymin")
    if window == RP_WINDOW_HULL and (corr == RP_CORR_ISOTROPIC or corr == RP_CORR_TRANSLATION):
        raise Error("ValueError: " + who + ": edge_correction='" + _corr_name(corr) + "' needs a rectangular "
                    + "window; pass window='bbox' or (xmin, xmax, ymin, ymax)")
    var n = q[unsafe_offset=1]
    if q[unsafe_offset=2] != 2:
        raise Error("NotImplementedError: " + who + ": coords must have two columns (x, y); got " + String(q[unsafe_offset=2]))
    if q[unsafe_offset=3] != n:
        raise Error("ValueError: " + who + ": coords has " + String(n) + " rows but clusters has " + String(q[unsafe_offset=3])
                    + " labels")
    var stay = GraphLent()
    var labels = _encode(a[unsafe_offset=1], q[unsafe_offset=0], n, stay)
    var k = labels.count
    var slots = LentSlots()
    var coords = _lent_word(slots, a[unsafe_offset=0], 2 * n, q[unsafe_offset=14])
    if support != 0:
        support = _lent_word(slots, support, steps, q[unsafe_offset=15])
    # an array lent on the device: the curves stay there
    var there = on_device(q[unsafe_offset=0] | q[unsafe_offset=14] | (q[unsafe_offset=15] if support != 0 else 0))
    var lands = List[Int]()
    if there:
        lands = [stay.place(MEMBER_F32, k * steps), stay.place(MEMBER_F32, n_sims * steps), stay.place(MEMBER_F32, k * steps),
                 stay.place(MEMBER_F32, steps)]
    var outcome = spatial_ripley_run(_xn(a), RipleyRunRequest(coords, labels.word, support, n, k,
                                                             mode, n_neigh, n_sims, n_obs, steps, seed, corr, window,
                                                             metric, max_dist, area, wx0, wx1, wy0, wy1), lands)
    slots.keep()
    # what came home of a call that was lent an array: the clusters' names (`_encode`), the window with its area, and the radii given
    # (spatial_ripley.mojo `rp_drive` decides by both); a session's record says so
    if on_device(q[unsafe_offset=0]):
        lent_home_counted()
    if there:
        lent_home_counted()
    if support != 0 and on_device(q[unsafe_offset=15]):
        lent_home_counted()
    # PACK: Squidpy's result (bindings/neighbors_spatial_native_door.mojo:601-608)
    if there:
        _put(a, _landed(stay, 0, _mode_name(mode) + "_stat", [k, steps]))
        _put(a, _landed(stay, 1, String("sims_stat"), [n_sims, steps]))
        _put(a, _landed(stay, 3, String("bins"), [steps]))
        _put(a, _landed(stay, 2, String("pvalues"), [k, steps]))
    else:
        _keep_f32(a, _mode_name(mode) + "_stat", Int(outcome.obs.unsafe_ptr()), k, steps)
        _keep_f32(a, "sims_stat", Int(outcome.sims.unsafe_ptr()), n_sims, steps)
        _keep_f32(a, "bins", Int(outcome.support.unsafe_ptr()), steps, 0)
        _keep_f32(a, "pvalues", Int(outcome.pvalues.unsafe_ptr()), k, steps)
    _keep_classes(a, "clusters", labels)
    var area_word: List[Float64] = [Float64(outcome.meta[M_AREA])]
    _put(a, result_words(String("area"), area_word, 0))
    _ = outcome^
    _ = labels^
    _ = stay^


def _landed(mut stay: GraphLent, k: Int, var name: String, shape: List[Int]) raises -> ResultArray:
    """Float32 answer k, which the run wrote where it lies, published, as the RESULT field `name`."""
    var count = 1
    for x in range(len(shape)):  # small-loop(the field's axes)
        count *= shape[x]
    if count > 0:
        stay.publish(k, count)
    return stay.field(k, name^, shape)


# ---- 10 nhood_enrichment (ints 0 clusters' dtype, 1 connectivities' dtype, 2 libraries' dtype (A2 absent: 0), 3
#      n (clusters), 4 / 5 the connectivities' rows / columns, 6 the libraries' count, 7 normalization (0 none, 1
#      total, 2 conditional), 8 min_cell_count, 9 handle_nan (0 keep, 1 zero), 10 n_perms, 11 seed; sink: zscore,
#      count)


def _nhood(a: _IP, q: _IP) raises:
    comptime who = "nhood_enrichment"
    # (lane w1379: 2, normalization='conditional', and min_cell_count above 0 are `_nhood_kept`'s, at the file's end)
    if q[unsafe_offset=8] > 0 or q[unsafe_offset=7] == 2:
        _nhood_kept(a, q)
        return
    var n_perms = q[unsafe_offset=10]
    var seed = q[unsafe_offset=11]
    var g = _graph_of(a[unsafe_offset=1], q[unsafe_offset=1], q[unsafe_offset=4], q[unsafe_offset=5], who)
    var n = g.n
    var nnz = g.nnz
    if q[unsafe_offset=3] != n:
        raise Error("ValueError: " + who + ": the connectivities have " + String(n) + " cells but clusters has "
                    + String(q[unsafe_offset=3]) + " labels")
    var stay = GraphLent()
    var labels = _encode(a[unsafe_offset=0], q[unsafe_offset=0], n, stay)
    var k = labels.count
    var libs = _Labels()
    var libraries = 0
    if a[unsafe_offset=2] != 0:
        if q[unsafe_offset=6] != n:
            raise Error("ValueError: " + who + ": libraries has " + String(q[unsafe_offset=6]) + " labels for " + String(n)
                        + " cells")
        libs = _encode(a[unsafe_offset=2], q[unsafe_offset=2], n, stay)
        libraries = libs.word
    if nnz < 1:
        raise Error("ValueError: " + who + ": the connectivities hold no edge")
    # an array lent on the device: the scores and the counts stay there
    var there = on_device(q[unsafe_offset=0] | q[unsafe_offset=1] | (q[unsafe_offset=2] if libraries != 0 else 0))
    var lands = List[Int]()
    if there:
        lands = [stay.place(MEMBER_F32, k * k), stay.place(MEMBER_I32, k * k)]
    var outcome = spatial_nhood_run(_xn(a), NhoodRunRequest(g.indptr, g.indices, labels.word,
                                                           libraries, n, nnz, k, n_perms, seed), lands)
    _ = g^  # the admitted graph and the codes, read by the kernels above
    _ = libs^
    if there:
        if q[unsafe_offset=9] == 1:
            nan_zero_there(stay.address(0), k * k)
        _put(a, _landed(stay, 0, String("zscore"), [k, k]))
        _put(a, stay.field(1, String("count"), [k, k]))
        _ = outcome^
        _ = labels^
        _ = stay^
        return
    if q[unsafe_offset=9] == 1:
        # Squidpy's `np.nan_to_num(zscore, nan=0.0)` (the door's handle_nan='zero', only for callers who ask)
        for t in range(k * k):  # small-loop(the K x K result cells)
            if outcome.zscore[t] != outcome.zscore[t]:
                outcome.zscore[t] = Float32(0)
    _keep_f32(a, "zscore", Int(outcome.zscore.unsafe_ptr()), k, k)
    _keep(a, "count", MEMBER_I32, 2, k, k, _copied(Int(outcome.count.unsafe_ptr()), k * k, 4))
    _ = outcome^
    _ = labels^


# ---- 11 co_occurrence (ints 0 clusters' dtype, 1 n, 2 d, 3 the clusters' count, 4 interval's count (a list / array lent
#      at A7), 5 n_splits (GRAPH_FN_NONE: None), 6 interval as an int, 7 interval's form (0 absent, 1 int, 2 list),
#      8 coords' dtype;
#      result: occ (F32 [k,k,steps-1]), interval)


def _cooccur(a: _IP, q: _IP) raises:
    comptime who = "co_occurrence"
    var steps: Int
    var given = List[Float32]()
    # interval (audit-p3-f7): the caller's value KIND decides, never the length (the door's `type(interval) is int`,
    # bindings/neighbors_spatial_native_door.mojo:716-725): int 7 is 1 for an int (its value in int 6), 2 for a list /
    # array (lent at A7, its count in int 4), 0 when absent (Python's default 50)
    var has_given = q[unsafe_offset=7] == 2
    if q[unsafe_offset=7] == 0:
        steps = 50
    elif not has_given:
        steps = q[unsafe_offset=6]
        if steps < 2:
            raise Error("ValueError: " + who + ": interval must be at least 2, got " + String(steps))
    else:
        var values = _F64P(unsafe_from_address=a[unsafe_offset=GRAPH_FN_LENT0])
        steps = q[unsafe_offset=4]
        if steps < 2:
            raise Error("ValueError: " + who + ": interval must hold at least two values")
        given = List[Float32](capacity=steps)
        for i in range(steps):  # small-loop(the caller's thresholds, once per call)
            given.append(Float32(values[unsafe_offset=i]))
    if q[unsafe_offset=5] != GRAPH_FN_NONE and q[unsafe_offset=5] != 1:
        raise Error("ValueError: " + who + ": n_splits=" + String(q[unsafe_offset=5]) + " is not supported: the pairs are "
                    + "counted without the n x n distance matrix, so no split is needed; Squidpy's average of "
                    + "split scores differs from the score. Use None or 1")
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    if d < 1:
        raise Error("ValueError: " + who + ": coords must have at least one column")
    if n < 2:
        raise Error("ValueError: " + who + ": coords must hold at least two points")
    if q[unsafe_offset=3] != n:
        raise Error("ValueError: " + who + ": coords has " + String(n) + " rows but clusters has " + String(q[unsafe_offset=3])
                    + " labels")
    var stay = GraphLent()
    var labels = _encode(a[unsafe_offset=1], q[unsafe_offset=0], n, stay)
    var k = labels.count
    var slots = LentSlots()
    var coords = _lent_word(slots, a[unsafe_offset=0], d * n, q[unsafe_offset=8])
    # an array lent on the device: the scores and the thresholds stay there
    var there = on_device(q[unsafe_offset=0] | q[unsafe_offset=8])
    var lands = List[Int]()
    if there:
        lands = [stay.place(MEMBER_F32, k * k * (steps - 1)), stay.place(MEMBER_F32, steps)]
    var outcome = spatial_cooccur_run(_xn(a), CooccurRunRequest(coords, labels.word,
                                                               Int(given.unsafe_ptr()) if has_given else 0, n, k,
                                                               steps, d), lands)
    slots.keep()
    _ = len(given)
    if there:
        _put(a, _landed(stay, 0, String("occ"), [k, k, steps - 1]))
        _put(a, _landed(stay, 1, String("interval"), [steps]))
        _ = outcome^
        _ = labels^
        _ = stay^
        return
    # PACK: Squidpy's (occ, interval); occ of rank 3 keeps every extent
    var occ = ResultArray(String("occ"), MEMBER_F32, 3, k, k * (steps - 1),
                          _copied(Int(outcome.occ.unsafe_ptr()), k * k * (steps - 1), 4))
    occ.shape.append(k)
    occ.shape.append(k)
    occ.shape.append(steps - 1)
    if a[unsafe_offset=GRAPH_FN_SINK] == 0:
        raise Error("RuntimeError: graph function entry: the request names no result sink")
    _SinkPtr(unsafe_from_address=a[unsafe_offset=GRAPH_FN_SINK])[].append(occ^)
    _keep_f32(a, "interval", Int(outcome.interval.unsafe_ptr()), steps, 0)
    _ = outcome^
    _ = labels^


# ---- 12 refine (ints 0 candidates' dtype, 1 n, 2 d, 3 m, 4 the candidates' rows, 5 k0, 6 k, 7 metric (0
#      sqeuclidean, 1 euclidean), 8 / 9 the outputs' capacities, 10 / 11 the dataset's and the queries' dtypes;
#      A5 distances (F32 [m,k]), A6 indices (I32 [m,k]))


def _refine(a: _IP, q: _IP) raises:
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var m = q[unsafe_offset=3]
    var k0 = q[unsafe_offset=5]
    var k = q[unsafe_offset=6]
    if q[unsafe_offset=4] != m:
        raise Error(refine_candidates_refusal(m))
    var base = q[unsafe_offset=0] & _DTYPE_MASK
    refine_check_candidate_kind(base == MEMBER_I32 or base == MEMBER_I64, m)
    if q[unsafe_offset=8] < m * k or q[unsafe_offset=9] < m * k:
        raise Error("RuntimeError: graph function entry: a refine buffer is shorter than m x k")
    # int32 C-order candidates are read in place (the door's `in_place`); int64 ones narrowed once to int32, an id
    # beyond int32 refused (`refine_narrow_ids`, its words)
    # rows, queries and int32 candidates lent on the device (lane w911a; ints 10 and 11 the rows' and the queries' dtype
    # words) are slots the run copies there, and an output of address 0 is then a device field of the RESULT
    var slots = LentSlots()
    var data = _lent_word(slots, a[unsafe_offset=0], n * d, q[unsafe_offset=10])
    var queries = _lent_word(slots, a[unsafe_offset=1], m * d, q[unsafe_offset=11])
    var near = a[unsafe_offset=GRAPH_FN_OUT0]
    var ids = a[unsafe_offset=GRAPH_FN_OUT1]
    var stay = GraphLent()
    var keeps_near = near == 0 and _refine_lent(q)
    var keeps_ids = ids == 0 and _refine_lent(q)
    if keeps_near:
        near = stay.place(MEMBER_F32, m * k)
    if keeps_ids:
        ids = stay.place(MEMBER_I32, m * k)
    var narrowed = List[Int32]()
    var candidates = _lent_word(slots, a[unsafe_offset=2], m * k0, q[unsafe_offset=0])
    if base == MEMBER_I64:
        narrowed = List[Int32](unsafe_uninit_length=max(m * k0, 1))
        refine_narrow_ids(a[unsafe_offset=2], 8 * k0, 8, m, k0, 8, True, False, Int(narrowed.unsafe_ptr()))
        candidates = Int(narrowed.unsafe_ptr())
    var status = List[Int32](length=1, fill=Int32(0))
    var addresses: List[Int] = [data, queries, candidates, near, ids]
    # (int 7: x_ann/refine_core.mojo's metric word, 0 squared, 1 its root, 2 the inner product)
    var words: List[Int] = [n, d, m, k0, k, q[unsafe_offset=7], Int(status.unsafe_ptr())]
    _ = ann_function_call(_entry(a, GRAPH_FN_ANN, "ANN"), ANN_OP_REFINE, addresses, words)
    _ = len(narrowed)
    slots.keep()
    refine_check_status(Int(status[0]))
    if keeps_near:
        if m * k > 0:
            stay.publish(0, m * k)
        _put(a, stay.field(0, String("distances"), [m, k]))
    if keeps_ids:
        _put(a, stay.field(1 if keeps_near else 0, String("indices"), [m, k]))


@always_inline
def _refine_lent(q: _IP) -> Bool:
    """Whether an array of refine was lent on the device: one test of its three dtype words together."""
    return on_device(q[unsafe_offset=0] | q[unsafe_offset=10] | q[unsafe_offset=11])


# ---- 13 knn_graph (ints 0 X's dtype, 1 n, 2 d, 3 n_neighbors, 4 method, 5 n_lists (KG_AUTO: None), 6 n_probes
#      (KG_AUTO: None), 7 random_state (GRAPH_FN_NONE: None), 8 metric, 9 / 10 the outputs' capacities; A5 distances
#      (F32 [n,k]), A6 indices (I32 [n,k]))


def _x_dense(a: _IP, q: _IP, who: String, mut held: List[Float32]) raises -> Int:
    """X as float32 rows: the caller's (cast by the generic call), or a CSR X densified once (the door's `dense`
    admission), with the door's finite refusal for the densified words."""
    if not _sparse(q[unsafe_offset=0]):
        return a[unsafe_offset=0]
    held = _densify(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], who)
    if q[unsafe_offset=1] * q[unsafe_offset=2] > 0 and not host_all_finite_f32_strided(Int(held.unsafe_ptr()), q[unsafe_offset=2] * 4, 4, q[unsafe_offset=1], q[unsafe_offset=2]):
        raise Error("Input X contains NaN or infinity (" + who + ").")
    return Int(held.unsafe_ptr())


def _knn_graph(a: _IP, q: _IP) raises:
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var k = q[unsafe_offset=3]
    if q[unsafe_offset=7] != GRAPH_FN_NONE and q[unsafe_offset=7] < 0:
        raise Error("ValueError: mojolearn knn_graph: random_state must be None or >= 0")
    var random_state = -1 if q[unsafe_offset=7] == GRAPH_FN_NONE else q[unsafe_offset=7]
    knn_graph_check(n, d, k, q[unsafe_offset=4], q[unsafe_offset=5], q[unsafe_offset=6])
    if q[unsafe_offset=9] < n * k or q[unsafe_offset=10] < n * k:
        raise Error("RuntimeError: graph function entry: a knn_graph buffer is shorter than n x n_neighbors")
    var held = List[Float32]()
    # X lent on the device (lane w911a) is a slot the run copies there. An output of address 0 is a field of the RESULT this
    # call then mints: on the device, but for a sparse X, whose dense rows the host makes
    var slots = LentSlots()
    var x = _lent_word(slots, _x_dense(a, q, "knn_graph", held), n * d, 0 if _sparse(q[unsafe_offset=0]) else q[unsafe_offset=0])
    var cells = n * k
    var near = a[unsafe_offset=GRAPH_FN_OUT0]
    var ids = a[unsafe_offset=GRAPH_FN_OUT1]
    var stay = GraphLent()
    var keeps_near = near == 0
    var keeps_ids = ids == 0
    var own_near = List[UInt8]()  # a host answer is written where the RESULT keeps it: no copy
    var own_ids = List[UInt8]()
    if keeps_near and x < 0:
        near = stay.place(MEMBER_F32, cells)
    elif keeps_near:
        own_near = _bytes(cells, 4)
        near = Int(own_near.unsafe_ptr())
    if keeps_ids and x < 0:
        ids = stay.place(MEMBER_I32, cells)
    elif keeps_ids:
        own_ids = _bytes(cells, 4)
        ids = Int(own_ids.unsafe_ptr())
    var addresses: List[Int] = [x, near, ids]
    var words: List[Int] = [n, d, k, q[unsafe_offset=4], q[unsafe_offset=5], q[unsafe_offset=6], random_state, 1 if q[unsafe_offset=8] == 1 else 0]
    _ = ann_function_call(_entry(a, GRAPH_FN_ANN, "ANN"), ANN_OP_KNN_GRAPH, addresses, words)
    _ = len(held)
    slots.keep()
    if keeps_near and x < 0:
        stay.publish(0, cells)
        _put(a, stay.field(0, String("distances"), [n, k]))
    elif keeps_near:
        var made = List[UInt8]()
        swap(made, own_near)
        _keep(a, String("distances"), MEMBER_F32, 2, n, k, made^)
    if keeps_ids and x < 0:
        _put(a, stay.field(1 if keeps_near else 0, String("indices"), [n, k]))
    elif keeps_ids:
        var made = List[UInt8]()
        swap(made, own_ids)
        _keep(a, String("indices"), MEMBER_I32, 2, n, k, made^)


# ---- 14 neighbors_graph (ints 0 X's dtype, 1 n, 2 d, 3 n_neighbors, 4 method, 5 n_lists, 6 n_probes, 7
#      random_state (GRAPH_FN_NONE: None, each); floats 0 set_op_mix_ratio, 1 local_connectivity; sink: distances,
#      connectivities)


def neighbors_graph_check(n: Int, d: Int, k: Int, n_lists: Int, n_probes: Int, random_state: Int, mix: Float64,
                          connectivity: Float64) raises:
    """`neighbors_graph`'s refusals before any allocation, in the door's words and order
    (bindings/neighbors_ann_native_door.mojo:1171-1192; GRAPH_FN_NONE: the argument is None). The Python door
    switches to this body in the Python pass."""
    if not (mix - mix == 0.0):
        raise Error("ValueError: mojolearn neighbors_graph: set_op_mix_ratio must be finite")
    if not (connectivity - connectivity == 0.0):
        raise Error("ValueError: mojolearn neighbors_graph: local_connectivity must be finite")
    if n < 2 or d < 1:
        raise Error("ValueError: mojolearn neighbors_graph: X needs at least 2 rows and 1 feature")
    if k < 2 or k > n:
        raise Error("ValueError: mojolearn neighbors_graph: n_neighbors must be in [2, n_samples], got " + String(k))
    if n_lists != GRAPH_FN_NONE and (n_lists < 1 or n_lists > n):
        raise Error("ValueError: mojolearn neighbors_graph: n_lists must be None or in [1, n_samples], got "
                    + String(n_lists))
    if n_probes != GRAPH_FN_NONE and n_probes < 1:
        raise Error("ValueError: mojolearn neighbors_graph: n_probes must be None or >= 1, got " + String(n_probes))
    if n_lists != GRAPH_FN_NONE and n_probes != GRAPH_FN_NONE and n_probes > n_lists:
        raise Error("ValueError: mojolearn neighbors_graph: n_probes must not exceed n_lists")
    if random_state != GRAPH_FN_NONE and random_state < 0:
        raise Error("ValueError: mojolearn neighbors_graph: random_state must be None or >= 0")
    if not (mix >= 0.0 and mix <= 1.0):
        raise Error("ValueError: mojolearn neighbors_graph: set_op_mix_ratio must be in [0, 1]")
    if connectivity < 0.0:
        raise Error("ValueError: mojolearn neighbors_graph: local_connectivity must be >= 0")
    if n * k >= 2147483647:
        raise Error("ValueError: mojolearn neighbors_graph: n_samples * n_neighbors must be below 2^31")


@always_inline
def _auto(word: Int) -> Int:
    """A None of n_lists / n_probes / random_state as the plan reads it (KG_AUTO / -1, the door's
    `_knn_graph_opt_int`)."""
    return KG_AUTO if word == GRAPH_FN_NONE else word


def _neighbors_graph(a: _IP, q: _IP, ff: Int) raises:
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var k = q[unsafe_offset=3]
    var mix = _f(ff, 0)
    var connectivity = _f(ff, 1)
    neighbors_graph_check(n, d, k, q[unsafe_offset=5], q[unsafe_offset=6], q[unsafe_offset=7], mix, connectivity)
    var held = List[Float32]()
    # X lent on the device (lane w911a) is a slot the run copies there, and the distances stay there; the connectivities come
    # home once: UMAP's own graph build ends in host lists (umap/sparse_graph.mojo SparseFuzzySimplicialGraph)
    var slots = LentSlots()
    var x = _lent_word(slots, _x_dense(a, q, "neighbors_graph", held), n * d, 0 if _sparse(q[unsafe_offset=0]) else q[unsafe_offset=0])
    var stays = x < 0
    var stay = GraphLent()
    var kept = n * (k - 1)
    var cap = umap_graph_capacity(n, k, 0, k)
    var dist_ptr = _bytes(0 if stays else n + 1, 8)
    var dist_idx = _bytes(0 if stays else kept, 4)
    var dist_val = _bytes(0 if stays else kept, 4)
    var conn_ptr = _bytes(n + 1, 8)
    var conn_idx = _bytes(cap, 4)
    var conn_val = _bytes(cap, 4)
    var at_ptr = stay.place(MEMBER_I64, n + 1) if stays else Int(dist_ptr.unsafe_ptr())
    var at_idx = stay.place(MEMBER_I32, kept) if stays else Int(dist_idx.unsafe_ptr())
    var at_val = stay.place(MEMBER_F32, kept) if stays else Int(dist_val.unsafe_ptr())
    _ = umap_neighbors_graph_call(_entry(a, GRAPH_FN_UMAP, "UMAP"), x, at_ptr, at_idx, at_val,
                                  Int(conn_ptr.unsafe_ptr()), Int(conn_idx.unsafe_ptr()), Int(conn_val.unsafe_ptr()),
                                  n, d, k, q[unsafe_offset=4], _auto(q[unsafe_offset=5]), _auto(q[unsafe_offset=6]), _auto(q[unsafe_offset=7]), mix, connectivity)
    _ = len(held)
    slots.keep()
    # the connectivities' edge count is the writer's last offset (bindings/umap_graph_pack.mojo `umap_graph_pack`)
    var nnz = Int(_I64P(unsafe_from_address=Int(conn_ptr.unsafe_ptr()))[unsafe_offset=n])
    if nnz < 0 or nnz > cap:
        raise Error("RuntimeError: UMAP fitted graph exceeds its output capacity")
    if stays:
        stay.publish(2, kept)
        _put(a, stay.field(0, String("distances.indptr"), [n + 1]))
        _put(a, stay.field(1, String("distances.indices"), [kept]))
        _put(a, stay.field(2, String("distances.data"), [kept]))
    else:
        _keep(a, "distances.indptr", MEMBER_I64, 1, n + 1, 0, dist_ptr^)
        _keep(a, "distances.indices", MEMBER_I32, 1, kept, 0, dist_idx^)
        _keep(a, "distances.data", MEMBER_F32, 1, kept, 0, dist_val^)
    _keep_shape(a, "distances", n, n)
    # the edge stores are sized by the bound and the result keeps their first nnz words (the door trims in place)
    _keep(a, "connectivities.indptr", MEMBER_I64, 1, n + 1, 0, conn_ptr^)
    _keep(a, "connectivities.indices", MEMBER_I32, 1, nnz, 0, conn_idx^)
    _keep(a, "connectivities.data", MEMBER_F32, 1, nnz, 0, conn_val^)
    _keep_shape(a, "connectivities", n, n)


# ---- 15 kneighbors_graph (ints 0 X's dtype, 1 n, 2 d, 3 n_neighbors, 4 mode (0 connectivity, 1 distance), 5 metric
#      (NearestNeighbors' brute-force code), 6 include_self; floats 0 p; sink: graph) and
#      16 radius_neighbors_graph (ints 0 .. 2 as 15, 3 mode, 4 metric, 5 include_self; floats 0 radius, 1 p; sink:
#      graph) (w520-s2, scikit-learn's sklearn.neighbors functions); both: metric_params, `_NN_PARAMS_COUNT` below


#: the two graph functions' metric_params (lane w849): the lent numbers at GRAPH_FN_LENT0, their keys at GRAPH_FN_LENT1
#: ("aux_keys"), the two lengths in these ints
comptime _NN_PARAMS_COUNT = 8
comptime _NN_PARAMS_LENGTH = 9


def _nn_plan(a: _IP, q: _IP, k: Int, metric: Int, p: Float64, radius: Float64, cover: Bool) raises -> MemberPlan:
    """The plan of a NearestNeighbors member on this column with its eight member-form NEW words (kind 2, n_neighbors,
    the metric code, p, weights 0, query_tile 0, brute force, the radius) and the tail of the call's metric_params (the
    class's one reading, neighbors/metric_params_schema.mojo `metric_params_words`). A radius graph (`cover`) of a metric
    only a ball tree searches within a radius (canberra 8, haversine 13, braycurtis 14: lane w1096) asks for that tree,
    as scikit-learn's 'auto' does. Once per call."""
    var plan = member_route(MEMBER_FAMILY_NEIGHBORS, 2, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR)
    var algorithm = -4.0 if cover and (metric == 8 or metric == 13 or metric == 14) else -1.0  # NEW word [6]'s spellings
    var words: List[Float64] = [2.0, Float64(k), Float64(metric), p, 0.0, 0.0, algorithm, radius]
    var given = lent_options(a[unsafe_offset=GRAPH_FN_LENT0], a[unsafe_offset=GRAPH_FN_LENT1], q[unsafe_offset=_NN_PARAMS_COUNT], q[unsafe_offset=_NN_PARAMS_LENGTH])
    var matrix = metric == 16 or metric == 17  # 'seuclidean' and 'mahalanobis', which need a value
    if given.given or matrix:
        var names: List[String] = ["sqeuclidean", "euclidean", "cosine", "manhattan", "", "", "inner_product",
            "chebyshev", "canberra", "minkowski", "correlation", "", "", "haversine", "braycurtis", "jensenshannon", "seuclidean",
            "mahalanobis"]  # the metric codes' names (core/schema/neighbors.json)
        var dict = SchemaValue(SCHEMA_VALUE_DICT, given.values.copy(), 0, given.keys.copy())
        metric_params_words(String("NearestNeighbors"), cover, names[metric], dict, words)
    plan.params = words^
    return plan^


def _nn_state(plan: MemberPlan, x: Int, n: Int, d: Int) raises -> Int:
    """A new state of `plan` fitted on X (borrowed: the caller keeps X alive until the state is freed); the caller
    frees it with `member_free` on every path. A failed fit frees it here."""
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(x, n, d, MEMBER_F32)
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except problem:
        member_free(plan, call)
        raise problem^
    return call.state


def _nn_graph_query(plan: MemberPlan, state: Int, block: Int, x: Int, n: Int, d: Int, var options: List[Float64]) raises:
    """The method's family query `block` (cluster/neighbors_member.mojo NB_QUERY_*_GRAPH) with its option words; X not
    given when `x` is 0 (the fitted rows, each row left out of its own neighbours)."""
    var call = member_call_of(plan, state)
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    call.block = block
    call.params = Int(options.unsafe_ptr())
    call.param_count = len(options)
    if x != 0:
        call.x = MemberMatrix(x, n, d, MEMBER_F32)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    _ = len(options)  # read by the member through `call.params`


def _nn_rows(a: _IP, q: _IP, who: String, metric: Int, mut held: List[Float32], mut slots: LentSlots) raises -> Int:
    """`_x_dense` for the member's fit and queries, or an X lent on the device (lane w928) as the word of its slot, which
    their uploads copy there: the state is freed before the slot. It is brought home, counted, where the class reads its
    rows on the host: Jensen-Shannon's sign test (metric 15) and the move of a metric with parameters (16, 17,
    metric_params)."""
    if _sparse(q[unsafe_offset=0]) or not on_device(q[unsafe_offset=0]):
        return _x_dense(a, q, who, held)
    if metric >= 15 or a[unsafe_offset=GRAPH_FN_LENT0] != 0 or q[unsafe_offset=_NN_PARAMS_LENGTH] != 0:
        held = lent_home(a[unsafe_offset=0], q[unsafe_offset=1] * q[unsafe_offset=2])
        return Int(held.unsafe_ptr())
    return _lent_word(slots, a[unsafe_offset=0], q[unsafe_offset=1] * q[unsafe_offset=2], q[unsafe_offset=0])


def _kneighbors_graph_fn(a: _IP, q: _IP, ff: Int) raises:
    comptime who = "kneighbors_graph"
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var k = q[unsafe_offset=3]
    var include_self = q[unsafe_offset=6] != 0
    var held = List[Float32]()
    var slots = LentSlots()
    var x = _nn_rows(a, q, who, q[unsafe_offset=5], held, slots)
    var plan = _nn_plan(a, q, k, q[unsafe_offset=5], _f(ff, 0), 1.0, False)
    var state = _nn_state(plan, x, n, d)
    var call = member_call_of(plan, state)
    try:
        # include_self=True queries X itself (each row its own nearest neighbour); False is the method's X=None, the
        # fitted rows each left out of its own neighbours by the member's one rule (w520-s2-audit: scikit-learn's
        # `dup_gr_nbrs` rule and its n_neighbors < n_samples_fit refusal, cluster/neighbors_member.mojo
        # `_member_kneighbors_self`; this function kept a copy of that drop, which left out the farthest entry where
        # scikit-learn leaves out the first)
        var options: List[Float64] = [Float64(k), Float64(q[unsafe_offset=4])]
        _nn_graph_query(plan, state, 10, x if include_self else 0, n, d, options^)  # NB_QUERY_KNEIGHBORS_GRAPH
        var starts = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 6)
        var cols = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 7)
        var vals = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 8)
        _keep_csr(a, String("graph"), starts.data, n, n, cols.data, vals.data, n * k)
    finally:
        member_free(plan, call)
    _ = len(held)  # X, read by the state until its free above, as the slot is
    slots.keep()


def _radius_neighbors_graph_fn(a: _IP, q: _IP, ff: Int) raises:
    comptime who = "radius_neighbors_graph"
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var include_self = q[unsafe_offset=5] != 0
    var radius = _f(ff, 0)
    var held = List[Float32]()
    var slots = LentSlots()
    var x = _nn_rows(a, q, who, q[unsafe_offset=4], held, slots)
    var plan = _nn_plan(a, q, 1, q[unsafe_offset=4], _f(ff, 1), radius, True)
    var state = _nn_state(plan, x, n, d)
    var call = member_call_of(plan, state)
    try:
        # include_self=True queries X itself (each row its own neighbour at distance 0); False the fitted rows, each
        # left out of its own neighbours (the method's X=None), scikit-learn's two forms
        var options: List[Float64] = [radius, Float64(q[unsafe_offset=3]), 0.0]
        _nn_graph_query(plan, state, 9, x if include_self else 0, n, d, options^)  # NB_QUERY_RADIUS_GRAPH
        var starts = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 6)
        var cols = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 7)
        var vals = member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 8)
        var nnz = cols.rows * cols.cols
        _keep_csr(a, String("graph"), starts.data, n, n, cols.data, vals.data, nnz)
    finally:
        member_free(plan, call)
    _ = len(held)  # (as above)
    slots.keep()


# ---- 17 .. 21 the `sparse.csgraph` and `utils.graph` functions (lane w530-t7, w522 task T7): each admits the graph in
#      the one form every graph function admits (`_graph_of`: a CSR descriptor, or a dense matrix's nonzeros), reads
#      its parameters once, and runs x_neighbors/csgraph_run.mojo on this column (the one body of each operation;
#      that file's module note). Every refusal names the function, in SciPy's (or scikit-learn's) words where it has
#      them.


def _word_int(q: _IP, slot: Int) -> Int:
    """An int slot a union form wrote (x_fft/fn_entry.mojo `_word_int`: the plain float64 of the value, or its
    Int64's bits): an Int64 of magnitude below 2**52 is the integer itself, anything else a float64's bits."""
    var raw = q[unsafe_offset=slot]
    if raw > -4503599627370496 and raw < 4503599627370496:
        return raw
    return Int(bitcast[DType.float64](Int64(raw)))


def _csg_graph(a: _IP, q: _IP, square_text: String, who: String, mut held: _Graph) raises -> CsgGraph:
    """The graph (address 0, dtype int 0, rows int 1, columns int 2) as the csgraph runs read it; `held` keeps what
    the admission converted alive for the call. A dense graph lent on the device (lane w911a) is its hand-off slot, whose
    CSR the run makes there, and whose answers stay there."""
    if q[unsafe_offset=1] != q[unsafe_offset=2]:
        raise Error(square_text)
    if on_device(q[unsafe_offset=0]) and not _sparse(q[unsafe_offset=0]) and q[unsafe_offset=1] > 0:
        return CsgGraph(q[unsafe_offset=1], 0, 0, 0, 0, _lent_word(held.slots, a[unsafe_offset=0], q[unsafe_offset=1] * q[unsafe_offset=1], q[unsafe_offset=0]))
    held = _graph_of(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], who)
    return CsgGraph(held.n, held.nnz, held.indptr, held.indices, held.data)


def _csg_sources(a: _IP, q: _IP, form_slot: Int, value_slot: Int, count_slot: Int, n: Int,
                 mut sources: List[Int32]) raises -> Int:
    """SciPy's `indices` (the union's form word: 0 None, 1 a sequence lent as float64 at address GRAPH_FN_LENT0, 2 one
    int): the source nodes, each a whole number in [0, n) (SciPy: "indices out of range 0...N"). Returns the form."""
    var form = _word_int(q, form_slot)
    sources = List[Int32]()
    if form == 2:
        sources.append(Int32(_word_int(q, value_slot)))
    elif form == 1:
        var count = q[unsafe_offset=count_slot]
        var lent = a[unsafe_offset=GRAPH_FN_LENT0]
        for i in range(count):  # driver-loop: over the caller's source list (validated once)
            var v = _F64P(unsafe_from_address=lent)[unsafe_offset=i]
            if v != v or Float64(Int(v)) != v:
                raise Error("TypeError: indices must be integers")
            sources.append(Int32(Int(v)))
    for i in range(len(sources)):  # driver-loop: over the source list (one compare each)
        if Int(sources[i]) < 0 or Int(sources[i]) >= n:
            raise Error("ValueError: indices out of range 0..." + String(n))
    return form


def _keep_dense_f32(a: _IP, var name: String, src: List[Float32], rows: Int, n: Int, one_row: Bool) raises:
    """A paths field: (rows, n), or one row as an n-vector (SciPy's shape for one source or min_only)."""
    _keep(a, name^, MEMBER_F32, 1 if one_row else 2, n if one_row else rows, 0 if one_row else n,
          result_bytes(src.unsafe_ptr(), rows * n))


def _keep_dense_i32(a: _IP, var name: String, src: List[Int32], rows: Int, n: Int, one_row: Bool) raises:
    _keep(a, name^, MEMBER_I32, 1 if one_row else 2, n if one_row else rows, 0 if one_row else n,
          result_bytes(src.unsafe_ptr(), rows * n))


def _put_paths(a: _IP, mut paths: CsgPaths, n: Int, one: Bool, want_pred: Bool) raises:
    """The distances and, asked, the predecessors: device fields where the run left them there (`CsgPaths.stay`)."""
    if not paths.stay.made():
        _keep_dense_f32(a, String("dist_matrix"), paths.dist, paths.rows, n, one)
        if want_pred:
            _keep_dense_i32(a, String("predecessors"), paths.pred, paths.rows, n, one)
        return
    var shape: List[Int] = [n]
    if not one:
        shape = [paths.rows, n]
    _put(a, paths.stay.field(0, String("dist_matrix"), shape))
    if want_pred:
        _put(a, paths.stay.field(1, String("predecessors"), shape))


def _keep_csr32(a: _IP, name: String, mut res: CsgCsr, n: Int) raises:
    """A csgraph CSR result (int32 offsets) as the four sparse fields, on the device where the run left them there."""
    if res.stay.made():
        _put(a, res.stay.field(0, name + ".indptr", [n + 1]))
        _put(a, res.stay.field(1, name + ".indices", [res.nnz]))
        _put(a, res.stay.field(2, name + ".data", [res.nnz]))
        _keep_shape(a, name, n, n)
        return
    var nnz = Int(res.indptr[n]) if n > 0 else 0
    _keep_csr(a, name, Int(res.indptr.unsafe_ptr()), n, n, Int(res.indices.unsafe_ptr()), Int(res.data.unsafe_ptr()),
              nnz)


def _keep_dense_of_csr32(a: _IP, var name: String, res: CsgCsr, n: Int) raises:
    """A csgraph CSR result packed as the dense n x n float32 field SciPy returns for a dense input
    (x_neighbors/csgraph_run.mojo `csg_lap_dense_row`, the one body of this packing and of a lent graph's kernel). Rows
    split over the host's workers, each writing only its own row. The PACK step of a dense call: nothing of a sparse
    call's path changes."""
    var out = _bytes(n * n, 4)
    var dst = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(out.unsafe_ptr()))
    var ip = _ip(res.indptr)
    var ix = _ip(res.indices)
    var dv = _fp(res.data)

    def row(u: Int) {imm dst, imm ip, imm ix, imm dv, imm n}:
        csg_lap_dense_row(u, n, ip, ix, dv, dst)

    host_items(row, n, n * n + len(res.data))
    _keep(a, name^, MEMBER_F32, 2, n, n, out^)


# 17 laplacian (ints 0 csgraph's dtype, 1 n, 2 m, 3 normed, 4 return_diag, 5 use_out_degree, 6 copy, 7 form (0
#    'array': the row refuses the matrix-free forms), 8 dtype, 9 symmetrized; sink: lap (CSR for a sparse csgraph,
#    dense N x N for a dense one), diag)
def _laplacian(a: _IP, q: _IP) raises:
    comptime who = "laplacian"
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: csgraph must be a square matrix or array", who, held)
    var res = csg_laplacian(g, q[unsafe_offset=3] != 0, q[unsafe_offset=5] != 0, q[unsafe_offset=9] != 0)
    # SciPy returns the form it was given: a sparse csgraph's Laplacian as CSR (the four fields), a dense one's as the
    # dense N x N array (the field `lap` itself); the adapters read whichever fields the RESULT holds
    if res.stay.made():  # a dense graph lent on the device: its dense Laplacian is there
        _put(a, res.stay.field(0, String("lap"), [g.n, g.n]))
    elif _sparse(q[unsafe_offset=0]):
        _keep_csr32(a, String("lap"), res, g.n)
    else:
        _keep_dense_of_csr32(a, String("lap"), res, g.n)
    if q[unsafe_offset=4] != 0 and res.stay.made():
        _put(a, res.stay.field(1, String("diag"), [g.n]))
    elif q[unsafe_offset=4] != 0:
        _keep_f32(a, String("diag"), Int(res.diag.unsafe_ptr()), g.n, 0)
    _ = res^  # lane w611a: `diag` is copied through its address above; the Laplacian outlives that read
    _ = held^


# 18 shortest_path (ints 0 dtype, 1 n, 2 m, 3 method, 4 directed, 5 return_predecessors, 6 unweighted, 7 overwrite,
#    8 indices' form, 9 its one int, 10 its count; address GRAPH_FN_LENT0 its sequence; sink: dist_matrix,
#    predecessors)
def _shortest_path(a: _IP, q: _IP) raises:
    comptime who = "shortest_path"
    # method (int 3; lane w780: each word runs its own method): 0 'auto' Dijkstra, or Johnson when a weight is negative;
    # 1 'D' Dijkstra (a negative weight is refused); 2 'FW' Floyd and Warshall; 3 'BF' Bellman and Ford; 4 'J' Johnson
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: compressed-sparse graph must be shape (N, N)", who, held)
    var sources = List[Int32]()
    var form = _csg_sources(a, q, 8, 9, 10, g.n, sources)
    var source_form = CSG_SOURCES_ALL if form == 0 else CSG_SOURCES_ROWS
    var paths: CsgPaths
    if q[unsafe_offset=3] == 2:
        if form != 0:
            raise Error("ValueError: Cannot specify indices with method == 'FW'.")
        paths = csg_floyd_warshall(g, q[unsafe_offset=4] != 0, q[unsafe_offset=6] != 0, q[unsafe_offset=5] != 0)
    elif q[unsafe_offset=3] == 3:
        paths = csg_bellman_ford(g, q[unsafe_offset=4] != 0, q[unsafe_offset=6] != 0, source_form, sources, q[unsafe_offset=5] != 0)
    else:
        paths = csg_shortest_path(g, q[unsafe_offset=4] != 0, q[unsafe_offset=6] != 0, source_form, sources, q[unsafe_offset=5] != 0, False, Float32(0), who,
                                  CSG_NEGATIVE_REFUSED if q[unsafe_offset=3] == 1 else CSG_NEGATIVE_JOHNSON)
    _put_paths(a, paths, g.n, form == 2, q[unsafe_offset=5] != 0)
    _ = held^


# 19 dijkstra (ints 0 dtype, 1 n, 2 m, 3 directed, 4 indices' form, 5 its one int, 6 its count, 7 return_predecessors,
#    8 unweighted, 9 min_only; floats 0 limit; sink: dist_matrix, predecessors, sources)
def _dijkstra(a: _IP, q: _IP, ff: Int) raises:
    comptime who = "dijkstra"
    var limit = _f(ff, 0)
    if limit != limit or limit < 0.0:
        raise Error("ValueError: limit must be >= 0")
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: compressed-sparse graph must be shape (N, N)", who, held)
    var sources = List[Int32]()
    var form = _csg_sources(a, q, 4, 5, 6, g.n, sources)
    var min_only = q[unsafe_offset=9] != 0
    var want_pred = q[unsafe_offset=7] != 0
    if min_only and form == 0:
        # SciPy: every node a source, so every distance 0
        for v in range(g.n):  # driver-loop: over the nodes (the all-sources list, once)
            sources.append(Int32(v))
    var source_form = CSG_SOURCES_MIN_ONLY if min_only else (CSG_SOURCES_ALL if form == 0 else CSG_SOURCES_ROWS)
    var has_limit = limit < Float64(Float32.MAX)
    var paths = csg_shortest_path(g, q[unsafe_offset=3] != 0, q[unsafe_offset=8] != 0, source_form, sources, want_pred, has_limit,
                                  Float32(limit) if has_limit else Float32(0), who)
    var one = min_only or form == 2
    _put_paths(a, paths, g.n, one, want_pred)
    if want_pred and min_only:
        if paths.stay.made():
            _put(a, paths.stay.field(2, String("sources"), [g.n]))
        else:
            _keep_dense_i32(a, String("sources"), paths.origin, paths.rows, g.n, True)
    _ = held^


# 20 minimum_spanning_tree (ints 0 dtype, 1 n, 2 m, 3 overwrite; sink: span_tree (CSR))
def _minimum_spanning_tree(a: _IP, q: _IP) raises:
    comptime who = "minimum_spanning_tree"
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: compressed-sparse graph must be shape (N, N)", who, held)
    var res = csg_minimum_spanning_tree(g)
    _keep_csr32(a, String("span_tree"), res, g.n)
    _ = held^


# ---- 23 .. 30 the other `sparse.csgraph` functions (lane w780), on x_neighbors/csgraph_run.mojo and csgraph_more.mojo


def _host_ran(a: _IP, name: String, part: String, why: String) raises:
    """On a GPU library, the call's notice that `part` ran on the CPU (core/host_ran.mojo); nothing on the CPU library."""
    comptime if HOST_RAN_REPORTS:
        if a[unsafe_offset=GRAPH_FN_SINK] != 0:
            var texts: List[String] = [host_ran_text(name, part, why)]
            var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
            result_notices_append(_SinkPtr(unsafe_from_address=a[unsafe_offset=GRAPH_FN_SINK])[], texts, kinds)


# 23 bellman_ford, 25 johnson (ints 0 dtype, 1 n, 2 m, 3 directed, 4 indices' form, 5 its one int, 6 its count, 7
#    return_predecessors, 8 unweighted; address GRAPH_FN_LENT0 its sequence; sink: dist_matrix, predecessors)
def _negative_paths(a: _IP, q: _IP, johnson: Bool) raises:
    var who = String("johnson") if johnson else String("bellman_ford")
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: compressed-sparse graph must be shape (N, N)", who, held)
    var sources = List[Int32]()
    var form = _csg_sources(a, q, 4, 5, 6, g.n, sources)
    var source_form = CSG_SOURCES_ALL if form == 0 else CSG_SOURCES_ROWS
    var want_pred = q[unsafe_offset=7] != 0
    var paths: CsgPaths
    if johnson:
        paths = csg_shortest_path(g, q[unsafe_offset=3] != 0, q[unsafe_offset=8] != 0, source_form, sources, want_pred, False, Float32(0), who,
                                  CSG_NEGATIVE_JOHNSON)
    else:
        paths = csg_bellman_ford(g, q[unsafe_offset=3] != 0, q[unsafe_offset=8] != 0, source_form, sources, want_pred)
    _put_paths(a, paths, g.n, form == 2, want_pred)
    _ = held^


# 24 floyd_warshall (ints 0 dtype, 1 n, 2 m, 3 directed, 7 return_predecessors, 8 unweighted, 9 overwrite; sink:
#    dist_matrix, predecessors)
def _floyd_warshall(a: _IP, q: _IP) raises:
    comptime who = "floyd_warshall"
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: compressed-sparse graph must be shape (N, N)", who, held)
    var paths = csg_floyd_warshall(g, q[unsafe_offset=3] != 0, q[unsafe_offset=8] != 0, q[unsafe_offset=7] != 0)
    _put_paths(a, paths, g.n, False, q[unsafe_offset=7] != 0)
    _ = held^


# 26 breadth_first_order, 27 depth_first_order (ints 0 dtype, 1 n, 2 m, 3 directed, 4 i_start, 5 return_predecessors;
#    sink: node_array, predecessors)
def _traversal(a: _IP, q: _IP, depth: Bool) raises:
    var who = String("depth_first_order") if depth else String("breadth_first_order")
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: compressed-sparse graph must be shape (N, N)", who, held)
    var start = q[unsafe_offset=4]
    if start < 0 or start >= g.n:
        raise Error("ValueError: mojolearn " + who + ": i_start must be a node, 0 to " + String(g.n - 1) + ", got "
                    + String(start))
    var walk = CsgOrder()
    if depth:
        walk = csg_depth_first(g, start, q[unsafe_offset=3] != 0)
    else:
        walk = csg_breadth_first(g, start, q[unsafe_offset=3] != 0)
    if walk.stay.made():
        _put(a, walk.stay.field(0, String("node_array"), [walk.met]))
        if q[unsafe_offset=5] != 0:
            _put(a, walk.stay.field(1, String("predecessors"), [g.n]))
    else:
        _put(a, result_words(String("node_array"), walk.order))
        if q[unsafe_offset=5] != 0:
            _put(a, result_words(String("predecessors"), walk.pred))
    if depth:
        _host_ran(a, "sparse.csgraph." + who, "the walk", "its next node depends on every node it has met")
    _ = held^


# 28 reverse_cuthill_mckee (ints 0 dtype, 1 n, 2 m, 3 symmetric_mode; sink: perm)
def _reverse_cuthill_mckee(a: _IP, q: _IP) raises:
    comptime who = "reverse_cuthill_mckee"
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: mojolearn reverse_cuthill_mckee: graph must be a square matrix", who, held)
    var stay = GraphLent()
    var perm = csg_reverse_cuthill_mckee(g, q[unsafe_offset=3] != 0, stay)
    if stay.made():
        _put(a, stay.field(0, String("perm"), [g.n]))
    else:
        _put(a, result_words(String("perm"), perm))
    _ = held^  # the graph, read by the run above


# 29 maximum_flow (ints 0 dtype, 1 n, 2 m, 3 source, 4 sink, 5 method; sink: flow_value, flow (CSR, int32))
def _maximum_flow(a: _IP, q: _IP) raises:
    # SciPy takes a CSR matrix alone; here a dense array or another sparse layout is read too, as every graph function
    # reads it: through float32, which holds whole numbers to 2^24
    var exact = 0  # the caller's own capacities (a CSR matrix's) and their dtype
    var exact_dtype = MEMBER_F32
    var lent = HomeSparse()  # (a sparse matrix's values that lie on the device, home for its admission)
    if _sparse(q[unsafe_offset=0]):
        a[unsafe_offset=0] = lent.address_of(a[unsafe_offset=0])  # (`a` is the entry's own copy of the words)
        var desc = sparse_desc_read(a[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], "maximum_flow")
        var kept = desc.data_dtype
        if desc.layout == MEMBER_SPARSE_CSR and (kept == MEMBER_F32 or kept == MEMBER_F64 or kept == MEMBER_I32
                                                 or kept == MEMBER_I64):
            exact = desc.data
            exact_dtype = kept
    var n = q[unsafe_offset=1]
    if n != q[unsafe_offset=2]:
        raise Error("ValueError: graph must be specified as a square matrix.")
    var source = q[unsafe_offset=3]
    var sink = q[unsafe_offset=4]
    if source < 0 or source >= n:
        raise Error("ValueError: source value (" + String(source) + ") must be between 0 and " + String(n - 1))
    if sink < 0 or sink >= n:
        raise Error("ValueError: sink value (" + String(sink) + ") must be between 0 and " + String(n - 1))
    if source == sink:
        raise Error("ValueError: source and sink vertices must differ")
    if on_device(q[unsafe_offset=0]) and not _sparse(q[unsafe_offset=0]):
        var slots = LentSlots()
        var word = _lent_word(slots, a[unsafe_offset=0], n * n, q[unsafe_offset=0])
        var there: CsgFlow
        if (q[unsafe_offset=0] & 255) == MEMBER_I32:
            there = csg_maximum_flow_lent[True](word, n, source, sink, q[unsafe_offset=5])
        else:
            there = csg_maximum_flow_lent[False](word, n, source, sink, q[unsafe_offset=5])
        slots.keep()
        var size: List[Int64] = [there.value]
        _put(a, result_words(String("flow_value"), size, 0))
        _put(a, there.stay.field(0, String("flow.indptr"), [n + 1]))
        _put(a, there.stay.field(1, String("flow.indices"), [there.size]))
        _put(a, there.stay.field(2, String("flow.data"), [there.size]))
        _keep_shape(a, String("flow"), n, n)
        return
    var held = _graph_of(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], "maximum_flow")
    var g = CsgGraph(held.n, held.nnz, held.indptr, held.indices, held.data)
    _host_check_columns(g)
    var rows = List[Int32](length=max(g.nnz, 1), fill=Int32(0))
    var caps = List[Int64](length=max(g.nnz, 1), fill=Int64(0))
    var marks = List[Int32](length=n, fill=Int32(0))  # per row what is wrong with a capacity of it
    var pr = rows.unsafe_ptr()
    var pc = caps.unsafe_ptr()
    var pm = marks.unsafe_ptr()
    var po = held.offsets.unsafe_ptr()
    var given = exact if exact != 0 else held.data  # the words the capacities are read from
    var kind = exact_dtype if exact != 0 else MEMBER_F32
    var narrow = exact == 0

    def row(u: Int) {imm pr, imm pc, imm pm, imm po, imm given, imm kind, imm narrow}:
        for e in range(Int(po[unsafe_offset=u]), Int(po[unsafe_offset=u + 1])):  # row u, once per call
            var c = Int64(1)
            if given != 0 and kind == MEMBER_I32:
                c = Int64(_I32P(unsafe_from_address=given)[unsafe_offset=e])
            elif given != 0 and kind == MEMBER_I64:
                c = _I64P(unsafe_from_address=given)[unsafe_offset=e]
            elif given != 0:
                var v = _F64P(unsafe_from_address=given)[unsafe_offset=e] if kind == MEMBER_F64 else Float64(
                    _F32P(unsafe_from_address=given)[unsafe_offset=e])
                if narrow and (v > 16777216.0 or v < -16777216.0):
                    pm[unsafe_offset=u] = Int32(1)
                    return
                if not (v > -4294967296.0 and v < 4294967296.0) or Float64(Int(v)) != v:
                    pm[unsafe_offset=u] = Int32(2)
                    return
                c = Int64(Int(v))
            if c > Int64(2147483647) or c < Int64(-2147483648):
                pm[unsafe_offset=u] = Int32(3)
                return
            pr[unsafe_offset=e] = Int32(u)
            pc[unsafe_offset=e] = c

    host_items(row, n, g.nnz + n)
    for u in range(n):  # the rows' marks (one compare each)
        if marks[u] == 1:
            raise Error(FLOW_PAST_FLOAT32)
        if marks[u] == 2:
            raise Error(FLOW_NOT_WHOLE)
        if marks[u] == 3:
            raise Error("ValueError: mojolearn maximum_flow: a capacity passes the range of int32")
    if g.nnz == 0:
        rows.clear()
        caps.clear()
    var cols = List[Int32]()
    if g.nnz > 0:
        cols = read_i32(held.indices, g.nnz)
    _ = held^  # the graph, read through its addresses above
    _ = lent^
    var net = csg_maximum_flow(n, rows, cols, caps, source, sink, q[unsafe_offset=5])
    var value: List[Int64] = [net.value]
    _put(a, result_words(String("flow_value"), value, 0))
    # the flow as a CSR field, its values int32 (`_keep_csr`'s are float32)
    var starts = _bytes(n + 1, 8)
    var wide = starts.unsafe_ptr().unsafe_bitcast[Int64]()

    def widen(u: Int) {imm net, imm wide}:
        wide[unsafe_offset=u] = Int64(net.indptr[u])

    host_items(widen, n + 1, n + 1)
    _keep(a, String("flow.indptr"), MEMBER_I64, 1, n + 1, 0, starts^)
    _put(a, result_words(String("flow.indices"), net.indices))
    _put(a, result_words(String("flow.data"), net.flow))
    _keep_shape(a, String("flow"), n, n)


# 30 min_weight_full_bipartite_matching (ints 0 dtype, 1 rows, 2 cols, 3 maximize; sink: row_ind, col_ind), on
#    x_neighbors/csgraph_match.mojo: the graph stays sparse, a dense array's nonzeros are its edges
def _bipartite_matching(a: _IP, q: _IP) raises:
    comptime who = "min_weight_full_bipartite_matching"
    var nr = q[unsafe_offset=1]
    var nc = q[unsafe_offset=2]
    if nr * nc > 0 and _dense_there(q):
        var stay = GraphLent()
        csg_full_matching_lent(a[unsafe_offset=0], q[unsafe_offset=0], nr, nc, q[unsafe_offset=3] != 0, stay)
        _put(a, stay.field(0, String("row_ind"), [min(nr, nc)]))
        _put(a, stay.field(1, String("col_ind"), [min(nr, nc)]))
        return
    var given = _given64(a, q, who)  # the weights as float64, the numbers the caller gave
    var rows = List[Int32]()
    var cols = List[Int32]()
    csg_full_matching(nr, nc, given, q[unsafe_offset=3] != 0, rows, cols)
    _put(a, result_words(String("row_ind"), rows))
    _put(a, result_words(String("col_ind"), cols))


# 31 spatial.ConvexHull, 32 spatial.Delaunay, 33 spatial.Voronoi (lane w780; address 0 the points, float64; ints 1 n, 2 d,
#    3 furthest_site), on x_neighbors/hull.mojo


def _spatial_hull(operation: Int, a: _IP, q: _IP) raises:
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    if n < 1:
        raise Error("ValueError: No points given")
    if d < 2:
        raise Error("ValueError: Need at least 2-D data")
    # the coordinates as their 64-bit words: a GPU column computes on them as whole numbers
    var points = List[UInt64](unsafe_uninit_length=n * d)
    unsafe_memcpy(dest=points.unsafe_ptr(), src=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=0]),
                  count=n * d)
    _hull_answers(operation, a, HullGiven(points^), n, d, q[unsafe_offset=3] != 0)


def _hull_answers(operation: Int, a: _IP, var points: HullGiven, n: Int, d: Int, furthest: Bool) raises:
    """`_spatial_hull`'s run and its fields, wherever the points lie."""
    var stay = GraphLent()
    if operation == GRAPH_FN_CONVEX_HULL:
        var answer = convex_hull_of(points^, n, d, stay)
        _put_ids(a, String("vertices"), answer.vertices, stay)
        _put_ids(a, String("simplices"), answer.simplices, stay, d)
        _put_ids(a, String("neighbors"), answer.neighbors, stay, d)
        _put_numbers(a, String("equations"), answer.equations, stay, 2, d + 1)
        _put_numbers(a, String("area"), answer.area, stay, 0)
        _put_numbers(a, String("volume"), answer.volume, stay, 0)
    elif operation == GRAPH_FN_DELAUNAY:
        var answer = delaunay_of(points^, n, d, furthest, stay)
        _put_ids(a, String("simplices"), answer.simplices, stay, d + 1)
        _put_ids(a, String("neighbors"), answer.neighbors, stay, d + 1)
        _put_ids(a, String("convex_hull"), answer.outline, stay, d)
        _put_ids(a, String("vertex_to_simplex"), answer.one, stay)
        _put_ids(a, String("vertex_neighbor_indptr"), answer.near_ptr, stay)
        _put_ids(a, String("vertex_neighbor_indices"), answer.near, stay)
    else:
        var answer = voronoi_of(points^, n, d, furthest, stay)
        _put_numbers(a, String("vertices"), answer.vertices, stay, 2, d)
        _put_ids(a, String("ridge_points"), answer.ridge_points, stay, 2)
        _put_ids(a, String("ridge_vertices"), answer.ridges, stay)
        _put_ids(a, String("ridge_indptr"), answer.ridge_ptr, stay)
        _put_ids(a, String("regions"), answer.regions, stay)
        _put_ids(a, String("region_indptr"), answer.region_ptr, stay)


def _put_ids(a: _IP, var name: String, words: HullField[DType.int32], mut stay: GraphLent, cols: Int = 0) raises:
    """A hull's int32 table as a field: a vector, or rows of `cols`."""
    if words.kept < 0:
        _put(a, result_words(name^, words.words, 2 if cols > 0 else 1, cols))
        return
    var shape: List[Int] = [words.count]
    if cols > 0:
        shape = [words.count // cols, cols]
    _put(a, stay.field(words.kept, name^, shape))


def _put_numbers(
    a: _IP, var name: String, words: HullField[DType.uint64], mut stay: GraphLent, rank: Int, cols: Int = 0
) raises:
    """A hull's float64 numbers as a field (`_float64_field`'s ranks)."""
    if words.kept < 0:
        _put(a, _float64_field(name^, words.words, rank, cols))
        return
    var shape = List[Int]()
    if rank == 2:
        shape = [words.count // cols, cols]
    elif rank == 1:
        shape = [words.count]
    _put(a, stay.field(words.kept, name^, shape))


# the same functions of arrays lent on the device (ints 16, 17 and 18 the dtype words of addresses 0, 2 and 1)
comptime _HULL_DTYPE = 16
comptime _HULL_DTYPE_ADDED = 17
comptime _HULL_DTYPE_SECOND = 18


def _spatial_lent(operation: Int, a: _IP, given: _IP, ff: Int) raises:
    """31 .. 33 and 46 .. 48 of a call lent an array on the device (`_spatial_growing` and `_spatial_more` in the same words):
    every array is read where it lies, a float32 one widened there, and the answer stays there."""
    var n = given[unsafe_offset=1]
    var cols = given[unsafe_offset=2]
    if n < 1:
        raise Error("ValueError: No points given")
    var grows = operation < GRAPH_FN_SPHERICAL_VORONOI or operation == GRAPH_FN_HALFSPACES
    var added = grows and a[unsafe_offset=2] != 0
    var incremental = grows and given[unsafe_offset=7] != 0
    if added and not incremental:
        raise Error("RuntimeError: incremental mode not enabled or already closed")
    var more = given[unsafe_offset=8] if added else 0
    if more > 0 and given[unsafe_offset=9] != cols:
        raise Error("ValueError: mojolearn.spatial: the rows added have " + String(given[unsafe_offset=9]) + " columns, those before "
                    + String(cols))
    var d = cols - 1 if operation == GRAPH_FN_HALFSPACES else cols
    var second = 0  # the numbers of the second array: a center, an interior point, the points to find
    var rank = given[unsafe_offset=4]
    if operation == GRAPH_FN_HALFSPACES:
        if a[unsafe_offset=1] == 0 or rank != d:
            raise Error("ValueError: Feasible point must be a (ndim-1,) array")
        second = d
    if d < 2:
        raise Error("ValueError: Need at least 2-D data")
    if operation == GRAPH_FN_SPHERICAL_VORONOI and a[unsafe_offset=1] != 0:
        if rank != d:
            raise Error("ValueError: mojolearn.spatial.SphericalVoronoi: center must have the points' " + String(d)
                + " coordinates, got " + String(rank))
        second = d
    elif operation == GRAPH_FN_TSEARCH:
        _tsearch_shape_check(given, d)
        second = _tsearch_asked(given) * d
    var wide = LentWide(Int(a), GRAPH_FN_ADDRESSES, Int(given), GRAPH_FN_INTS)
    wide.array(0, _HULL_DTYPE, n * cols)
    wide.array(2, _HULL_DTYPE_ADDED, more * cols)
    wide.array(1, _HULL_DTYPE_SECOND, second)
    var at = fn_ints(wide.aa)
    var q = fn_ints(wide.pp)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        sequence_ctx().synchronize()  # (the runs below are on a context of their own)
    var first = HullPart(at[unsafe_offset=0], n * cols, on_device(q[unsafe_offset=_HULL_DTYPE]))
    var after = HullPart(at[unsafe_offset=2], more * cols, on_device(q[unsafe_offset=_HULL_DTYPE_ADDED]))
    var beside = HullPart(at[unsafe_offset=1], second, on_device(q[unsafe_offset=_HULL_DTYPE_SECOND]))
    var parts: List[HullPart] = [first.copy()]
    if more > 0:
        parts.append(after.copy())
    if operation == GRAPH_FN_SPHERICAL_VORONOI:
        _sphere_answers(a, HullGiven(parts^), n, d, _sphere_param(ff, d, 0), beside)
    elif operation == GRAPH_FN_HALFSPACES:
        parts.append(beside.copy())
        _halfspace_answers(a, HullGiven(parts^), n + more, d)
    elif operation == GRAPH_FN_TSEARCH:
        if second < 1:  # (nothing is asked)
            _put_found(a, given, List[Int32]())
        else:
            parts.append(beside.copy())
            var stay = GraphLent()
            tsearch_lent(HullGiven(parts^), n, second // d, d, stay)
            var shape = List[Int]()
            for k in range(rank - 1):  # small-loop(xi's axes but the last)
                shape.append(given[unsafe_offset=5 + k])
            _put(a, stay.field(0, String("i"), shape))
    else:
        _hull_answers(operation, a, HullGiven(parts^), n + more, d, given[unsafe_offset=3] != 0)
    if incremental:
        _put(a, _grown_lent(String("points") if operation != GRAPH_FN_HALFSPACES else String("halfspaces"), first, after, cols))
    wide.keep()


def _grown_lent(var name: String, first: HullPart, after: HullPart, cols: Int) raises -> ResultArray:
    """The rows of `_spatial_growing`'s answer, `first`'s then `after`'s, on the device."""
    var stay = GraphLent()
    var count = first.count + after.count
    var dst = stay.answer(MEMBER_F64, count)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var there = device_view[DType.uint64](ctx, dst, count)
        first.into(ctx, there, 0)
        after.into(ctx, there, first.count)  # (each waits)
        _ = there^  # a view of the answer's words
    return stay.field(0, name^, [count // cols, cols])


def _spatial_growing(operation: Int, a: _IP, q: _IP, ff: Int) raises:
    """31 .. 33 and 47 with SciPy's incremental mode (lane w844): int 7 incremental, address 2 the rows added to the first
    array's (ints 8 rows, 9 columns), which come after them. The answer is that of all the rows together, and holds them
    (the field "points" or "halfspaces") for the next call to add to. The hull is made from every point again: its facets
    are decided exactly, so they are those of the union whatever the points came in."""
    var hull = operation != GRAPH_FN_HALFSPACES
    if on_device(q[unsafe_offset=_HULL_DTYPE] | q[unsafe_offset=_HULL_DTYPE_ADDED] | q[unsafe_offset=_HULL_DTYPE_SECOND]):
        _spatial_lent(operation, a, q, ff)
        return
    if q[unsafe_offset=7] == 0:
        if a[unsafe_offset=2] != 0:
            raise Error("RuntimeError: incremental mode not enabled or already closed")
        if hull:
            _spatial_hull(operation, a, q)
        else:
            _spatial_more(operation, a, q, ff)
        return
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var more = q[unsafe_offset=8] if a[unsafe_offset=2] != 0 else 0
    if more > 0 and q[unsafe_offset=9] != d:
        raise Error("ValueError: mojolearn.spatial: the rows added have " + String(q[unsafe_offset=9]) + " columns, those before " + String(d))
    var rows = List[Float64](capacity=(n + more) * d)
    rows.extend(fn_lent[DType.float64](a[unsafe_offset=0], n * d))
    rows.extend(fn_lent[DType.float64](a[unsafe_offset=2], more * d))
    var addresses = List[Int](capacity=GRAPH_FN_ADDRESSES)
    for k in range(GRAPH_FN_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(a[unsafe_offset=k])
    var ints = List[Int](capacity=GRAPH_FN_INTS)
    for k in range(GRAPH_FN_INTS):  # small-loop(the request's ints)
        ints.append(q[unsafe_offset=k])
    addresses[0] = Int(rows.unsafe_ptr())
    addresses[2] = 0
    ints[1] = n + more
    if hull:
        _spatial_hull(operation, fn_ints(Int(addresses.unsafe_ptr())), fn_ints(Int(ints.unsafe_ptr())))
    else:
        _spatial_more(operation, fn_ints(Int(addresses.unsafe_ptr())), fn_ints(Int(ints.unsafe_ptr())), ff)
    _ = len(addresses)  # read through their addresses by the call
    _ = len(ints)
    _put(a, result_words(String("points") if hull else String("halfspaces"), rows, 2, d))


def _float64_field(var name: String, words: List[UInt64], rank: Int, cols: Int) -> ResultArray:
    """A float64 field of numbers given as their words: rank 0 the one, rank 1 all of them, rank 2 rows of `cols`."""
    var rows = 1
    if rank == 2:
        rows = len(words) // cols
    elif rank == 1:
        rows = len(words)
    return ResultArray(name^, MEMBER_F64, rank, rows, cols, result_bytes(words.unsafe_ptr(), len(words)))


# 46 spatial.SphericalVoronoi (address 0 the points, float64; 1 the center, float64, or 0; ints 1 n, 2 d, 4 the center's
#    length; floats 0 radius, 1 threshold), 47 spatial.HalfspaceIntersection (address 0 the halfspaces, float64; 1 the
#    interior point; ints 1 n, 2 d + 1, 4 the point's length), 48 spatial.tsearch (address 0 the triangulation's points,
#    1 xi; ints 1 n, 2 d, 4 xi's rank, 5 .. its extents): lane w807, on x_neighbors/hull.mojo


def _u64_into(mut dst: List[UInt64], at: Int, address: Int, count: Int):
    """`count` float64 words of a caller's array at `address`, as they are, to dst[at ..]: one copy."""
    if count > 0:
        unsafe_memcpy(dest=dst.unsafe_ptr().unsafe_offset(at),
                      src=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address), count=count)


def _sphere_param(ff: Int, d: Int, center: Int) -> List[UInt64]:
    """`spherical_voronoi_of`'s `param`: the center, d float64 words at host address `center` (0: the origin), then the radius
    and the threshold's words."""
    var param = List[UInt64](length=d + PARAM_WORDS, fill=UInt64(0))
    if center != 0:
        _u64_into(param, 0, center, d)
    var radius = _f(ff, 0)
    var near = identical_mul64(_f(ff, 1), radius)
    param[d + PARAM_RADIUS] = bitcast[DType.uint64](radius)
    param[d + PARAM_NEAR] = bitcast[DType.uint64](near)
    param[d + PARAM_NEAR2] = bitcast[DType.uint64](identical_mul64(near, near))
    param[d + PARAM_RADIUS2] = bitcast[DType.uint64](identical_mul64(radius, radius))
    return param^


def _sphere_answers(a: _IP, var points: HullGiven, n: Int, d: Int, param: List[UInt64], center: HullPart) raises:
    """`spherical_voronoi_of` and its fields, wherever the arrays lie."""
    var stay = GraphLent()
    try:
        var answer = spherical_voronoi_of(points^, n, d, param, center, stay)
        _put_numbers(a, String("vertices"), answer.vertices, stay, 2, d)
        _put_ids(a, String("regions"), answer.regions, stay)
        _put_ids(a, String("region_indptr"), answer.region_ptr, stay)
        _put_ids(a, String("sorted_regions"), answer.ordered, stay)
        _put_numbers(a, String("areas"), answer.areas, stay, 1)
    except problem:
        if String(problem).startswith("QhullError: QH6214"):  # (HULL_FEW_TEXT) SciPy's own words for such points
            raise Error("ValueError: Rank of input points must be at least " + String(d))
        raise problem


def _halfspace_answers(a: _IP, halves: HullGiven, n: Int, d: Int) raises:
    """`halfspace_of` and its fields, wherever the arrays lie."""
    var stay = GraphLent()
    var duals = HullField[DType.uint64]()
    var answer = halfspace_of(halves, n, d, duals, stay)
    _put_numbers(a, String("intersections"), answer.meets, stay, 2, d)
    _put_numbers(a, String("dual_points"), duals, stay, 2, d)
    _put_ids(a, String("dual_facets"), answer.facets, stay)
    _put_ids(a, String("dual_facet_indptr"), answer.facet_ptr, stay)
    _put_ids(a, String("dual_vertices"), answer.vertices, stay)
    _put_numbers(a, String("dual_equations"), answer.planes, stay, 2, d + 1)
    _put_numbers(a, String("dual_area"), answer.area, stay, 0)
    _put_numbers(a, String("dual_volume"), answer.volume, stay, 0)


def _tsearch_shape_check(q: _IP, d: Int) raises:
    var rank = q[unsafe_offset=4]
    if rank < 1 or rank > 3:
        raise Error("ValueError: mojolearn.spatial.tsearch: xi takes one point, a list of points or a table of them "
            + "(one to three axes), got " + String(rank) + " axes")
    if q[unsafe_offset=5 + rank - 1] != d:
        raise Error("ValueError: wrong dimensionality in xi")


def _tsearch_asked(q: _IP) -> Int:
    var asked = 1
    for k in range(q[unsafe_offset=4] - 1):  # small-loop(xi's axes but the last)
        asked *= q[unsafe_offset=5 + k]
    return asked


def _put_found(a: _IP, q: _IP, found: List[Int32]) raises:
    """tsearch's answer in xi's shape without its last axis."""
    var rank = q[unsafe_offset=4]
    if rank == 1:
        _put(a, result_words(String("i"), found, 0))
    elif rank == 2:
        _put(a, result_words(String("i"), found))
    else:
        _put(a, result_words(String("i"), found, 2, q[unsafe_offset=6]))


def _spatial_more(operation: Int, a: _IP, q: _IP, ff: Int) raises:
    var n = q[unsafe_offset=1]
    if operation == GRAPH_FN_SPHERICAL_VORONOI:
        var d = q[unsafe_offset=2]
        if n < 1:
            raise Error("ValueError: No points given")
        if d < 2:
            raise Error("ValueError: Need at least 2-D data")
        if a[unsafe_offset=1] != 0 and q[unsafe_offset=4] != d:
            raise Error("ValueError: mojolearn.spatial.SphericalVoronoi: center must have the points' " + String(d)
                + " coordinates, got " + String(q[unsafe_offset=4]))
        var points = List[UInt64](length=n * d, fill=UInt64(0))
        _u64_into(points, 0, a[unsafe_offset=0], n * d)
        _sphere_answers(a, HullGiven(points^), n, d, _sphere_param(ff, d, a[unsafe_offset=1]), HullPart(0, 0, False))
    elif operation == GRAPH_FN_HALFSPACES:
        var d = q[unsafe_offset=2] - 1
        if n < 1:
            raise Error("ValueError: No points given")
        if a[unsafe_offset=1] == 0 or q[unsafe_offset=4] != d:
            raise Error("ValueError: Feasible point must be a (ndim-1,) array")
        if d < 2:
            raise Error("ValueError: Need at least 2-D data")
        var halves = List[UInt64](length=n * (d + 1) + d, fill=UInt64(0))
        _u64_into(halves, 0, a[unsafe_offset=0], n * (d + 1))
        _u64_into(halves, n * (d + 1), a[unsafe_offset=1], d)
        _halfspace_answers(a, HullGiven(halves^), n, d)
    else:
        var d = q[unsafe_offset=2]
        if n < 1:
            raise Error("ValueError: No points given")
        if d < 2:
            raise Error("ValueError: Need at least 2-D data")
        _tsearch_shape_check(q, d)
        var asked = _tsearch_asked(q)
        var points = List[UInt64](length=(n + asked) * d, fill=UInt64(0))
        _u64_into(points, 0, a[unsafe_offset=0], n * d)
        _u64_into(points, n * d, a[unsafe_offset=1], asked * d)
        # a point that is not finite is in no simplex (SciPy answers -1): it is given the first point's place for the
        # tables, which hold finite numbers only, and its answer is put right below
        var unfit = List[Int32](length=asked, fill=Int32(0))
        var some: List[Int32] = [Int32(0)]
        var px = points.unsafe_ptr()
        var pu = unfit.unsafe_ptr()
        var ps = some.unsafe_ptr()

        def scan(i: Int) {imm px, imm pu, imm ps, imm n, imm d}:
            var finite = True
            for c in range(d):
                if ((px[unsafe_offset=(n + i) * d + c] >> 52) & UInt64(0x7FF)) == UInt64(0x7FF):
                    finite = False
            if not finite:
                for c in range(d):
                    px[unsafe_offset=(n + i) * d + c] = px[unsafe_offset=c]
                pu[unsafe_offset=i] = Int32(1)
                ps[unsafe_offset=0] = Int32(1)

        host_items(scan, asked, asked * d)
        var any_unfit = some[0] != 0  # (the lists are named after the last write through their addresses)
        var found = tsearch_of(points^, n, asked, d)
        if any_unfit:
            for i in range(asked):  # only with a point that is not finite
                if unfit[i] != 0:
                    found[i] = Int32(-1)
        _put_found(a, q, found)


# THE TABLE OF x_neighbors/kdtree_fn_entry.mojo, operations 0 .. 5:
#    scipy.spatial's cKDTree / KDTree (lane w807): the functions its object calls, each on the product's own
#    tree, the KDTree member of the cluster family on this library's column (cluster/clext_trees.mojo: built and
#    searched on the device by a GPU library, over the host's cores by a CPU one, the same answers; float32, ties by
#    the lower row). NOT a second tree: a plan of that member, its fit, one of its queries, its answer's blocks.
#    address 0 data (float32, n x d: ints 1, 2), 1 x or other (float32; int 3 its rank, 4 .. its extents), 2 r
#    (float64; int 12 its rank, 13 .. its extents); ints 21 k, 22 return_length / cumulative, 23 leafsize; floats 0 p,
#    1 eps, 2 distance_upper_bound / max_distance. query: int 12 k's form (1 an int, 2 a list: address GRAPH_FN_LENT0,
#    int 13 its count). count_neighbors: addresses GRAPH_FN_LENT0 and GRAPH_FN_LENT1 the weights (float64) of this tree's
#    points and of the other's. ints 24 .. 28 the dtype words of data, of x or other, of the two weights and of r (float32
#    where it was lent on the device).
#    A GPU LIBRARY HAS ONE ROUTE (lane w1024; every call since audit w1024a): `_kdtree_lent`, the same questions of the same
#    tree, whose answer is made on the device. An array lent there is read there, a host array goes up once, and the answer
#    stays there when an array was lent, else comes home once, whole. `_kdtree_over`, the host's making of an answer's own
#    lists from the member's blocks (query's float64 and padded columns, the pairs i < j, the matrix' int32 columns), is a CPU
#    library's; a GPU library reaches it only where there is nothing to search or the call is refused.
#    WITHIN A RADIUS: at a distance of at most r, as SciPy's (_kdtree.py, count_neighbors: "distance(x1, x2, p) <= r"), decided
#    for every function here by d^2 <= r^2 at p = 2 (cluster/space_tree_cells.mojo `tree_bound`; the weighted counts:
#    x_neighbors/pair_weights.mojo `pair_bounds`).
#    AGAINST SCIPY, whose distances are float64: the coordinates and the radius are rounded to float32 first and a distance
#    is the float32 one, so a pair whose distance is within float32's rounding of a radius may fall on its other side,
#    distances that are one float32 number are ties, and ties are given in the order of the rows (SciPy's in the order its
#    heap leaves them).


#    boxsize (lane w844): floats 3 its one number, 4 its form (0 None, 1 a number, 2 an array: float64 at address 5, int 0 its
#    count). A periodic space is the same tree over rows of twice the coordinates, the box's lengths after the point, under
#    the periodic distance (cluster/space_tree_cells.mojo THE PERIODIC MINKOWSKI DISTANCE).


def _kd_box(a: _IP, q: _IP, ff: Int, d: Int) raises -> List[Float64]:
    """The box's length along each coordinate, 0 where it is not periodic; empty without a box (SciPy's
    `np.broadcast_to(boxsize, m)`, a length of 0 or below being no period)."""
    var form = Int(_f(ff, 4))
    if form == 0:
        return List[Float64]()
    var box = List[Float64](length=d, fill=_f(ff, 3))
    if form == 2:
        var given = fn_numbers(a[unsafe_offset=5], q[unsafe_offset=0])
        if len(given) != d and len(given) != 1:
            raise Error("ValueError: operands could not be broadcast together: boxsize holds " + String(len(given))
                + " lengths and the points have " + String(d) + " coordinates")
        for c in range(d):  # small-loop(the coordinates)
            box[c] = given[c if len(given) > 1 else 0]
    var periodic = False
    for c in range(d):  # small-loop(the coordinates)
        if not (abs(box[c]) < 1.0e30):
            raise Error("ValueError: mojolearn.spatial.cKDTree: boxsize must hold finite numbers")
        box[c] = Float64(Float32(box[c])) if box[c] > 0.0 else 0.0
        periodic = periodic or box[c] > 0.0
    return box^ if periodic else List[Float64]()


def _kd_boxed(address: Int, n: Int, d: Int, box: List[Float64], tree: Bool) raises -> List[Float32]:
    """The n points at `address`, each followed by the box's lengths. A tree's own points must lie in the box (SciPy's
    words); others are wrapped into it: x - floor(x / L) L, as SciPy wraps a query's (x_neighbors/kdtree_lent.mojo, the
    cells of both columns)."""
    var src = _F32P(unsafe_from_address=address)
    var rows = List[Float32](length=max(2 * n * d, 1), fill=Float32(0.0))
    var out_of = List[Int32](length=2, fill=Int32(0))
    var pr = rows.unsafe_ptr()
    var po = out_of.unsafe_ptr()

    def row(i: Int) {imm src, imm pr, imm po, imm box, imm d, imm tree}:
        for c in range(d):  # one point's coordinates
            var v = src[unsafe_offset=i * d + c]
            var side = Float32(box[c])  # (`_kd_box` made it a float32 number)
            if side > Float32(0.0):
                if tree:
                    var fault = kd_box_fault(v, side)
                    if fault == KD_BOX_ABOVE:
                        po[unsafe_offset=0] = Int32(1)
                    elif fault == KD_BOX_BELOW:
                        po[unsafe_offset=1] = Int32(1)
                else:
                    v = kd_box_place(v, side)
            pr[unsafe_offset=2 * i * d + c] = v
            pr[unsafe_offset=2 * i * d + d + c] = side

    host_items(row, n, 2 * n * d)
    kd_box_refuse(out_of[0] != 0, out_of[1] != 0)
    return rows^


def _kd_admit(leafsize: Int, p: Float64) raises:
    if leafsize < 1:
        raise Error("ValueError: leafsize must be at least 1")
    if not (p >= 1.0):
        raise Error("ValueError: Only p-norms with 1<=p<=infinity permitted")


def _kd_plan(leafsize: Int, p: Float64, boxed: Bool) raises -> MemberPlan:
    """The plan of a KDTree member on this column with its eight NEW words (cluster/clext_words.mojo: kind 1, the leaf
    size, the minkowski metric's code, or the periodic one's, and p, no weights). Once per call."""
    _kd_admit(leafsize, p)
    var plan = member_route(MEMBER_FAMILY_CLUSTER_EXT, 1, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR)
    var metric = Float64(CX_METRIC_PERIODIC) if boxed else 9.0
    var words: List[Float64] = [1.0, Float64(leafsize), metric, p, 0.0, 0.0, 0.0, 0.0]
    plan.params = words^
    return plan^


def _kd_shape(q: _IP, at: Int) -> String:
    """The shape of the array whose rank is int `at` and whose extents follow, as Python prints it."""
    var dims = List[Int]()
    for k in range(q[unsafe_offset=at]):  # small-loop(an array's axes)
        dims.append(q[unsafe_offset=at + 1 + k])
    return shape_text(dims)


def _kd_points(q: _IP, d: Int) raises -> Int:
    """How many points x holds: one (a vector of the tree's d coordinates) or a list of them."""
    if q[unsafe_offset=3] == 1 and q[unsafe_offset=4] == d:
        return 1
    if q[unsafe_offset=3] == 2 and q[unsafe_offset=5] == d:
        return q[unsafe_offset=4]
    if q[unsafe_offset=3] > 2 and q[unsafe_offset=4 + q[unsafe_offset=3] - 1] == d:
        raise Error("ValueError: mojolearn.spatial.cKDTree: x takes one point or a list of points (one or two axes), got "
            + String(q[unsafe_offset=3]) + " axes")
    raise Error("ValueError: x must consist of vectors of length " + String(d) + " but has shape " + _kd_shape(q, 3))


def _kd_other(q: _IP, d: Int, method: String) raises -> Int:
    """The rows of the other tree's points (array 1), of the same d coordinates."""
    if q[unsafe_offset=3] != 2:
        raise Error("ValueError: mojolearn.spatial.cKDTree." + method + ": other takes the other tree's points, a "
            + "matrix, got shape " + _kd_shape(q, 3))
    if q[unsafe_offset=5] != d:
        raise Error("ValueError: Trees passed to " + method + " have different dimensionality")
    return q[unsafe_offset=4]


def _kd_radii(a: _IP, q: _IP, head: Int, flags: List[Float64], wanted: Int, who: String) raises -> List[Float64]:
    """The option words of a tree query that takes r as a number or an array (cluster/clext_trees.mojo: [0] 1 a number,
    2 an array, [1] the number, [2] the array's count, then `flags`, then the array). `wanted`: the count an array must
    have (-1: any, one axis)."""
    var rank = q[unsafe_offset=12]
    var count = _kd_radii_count(q, wanted, who)
    var src = _F64P(unsafe_from_address=a[unsafe_offset=2])
    var options = List[Float64](length=head + (count if rank > 0 else 0), fill=0.0)
    if rank == 0:
        options[0] = 1.0
        options[1] = src[unsafe_offset=0]
    else:
        options[0] = 2.0
        options[2] = Float64(count)
        if count > 0:
            unsafe_memcpy(dest=options.unsafe_ptr().unsafe_offset(head), src=src, count=count)
    for k in range(len(flags)):  # small-loop(the query's own flags)
        options[3 + k] = flags[k]
    return options^


def _kd_radius_cells(q: _IP) -> Int:
    var count = 1
    for k in range(q[unsafe_offset=12]):  # small-loop(r's axes)
        count *= q[unsafe_offset=13 + k]
    return count


def _kd_radii_count(q: _IP, wanted: Int, who: String) raises -> Int:
    """How many radii r holds, its shape admitted (`_kd_radii`)."""
    var count = _kd_radius_cells(q)
    if q[unsafe_offset=12] == 0:
        return 1
    if wanted >= 0 and count != wanted and count != 1:
        raise Error("ValueError: mojolearn.spatial.cKDTree." + who + ": r must be one number or one for each point "
            + "of x, got shape " + _kd_shape(q, 12))
    if wanted < 0 and q[unsafe_offset=12] != 1:
        raise Error("ValueError: r must be either a single value or a one-dimensional array of values")
    return count


def _kd_number_check(q: _IP, who: String) raises:
    if _kd_radius_cells(q) != 1:
        raise Error("ValueError: mojolearn.spatial.cKDTree." + who + ": r must be one number, got shape "
            + _kd_shape(q, 12))


def _kd_number(a: _IP, q: _IP, who: String) raises -> Float64:
    """r of a method that takes one radius (array 2: a number, or an array of one)."""
    _kd_number_check(q, who)
    return _F64P(unsafe_from_address=a[unsafe_offset=2])[unsafe_offset=0]


def _kd_ask_lent_radii(mut ask: TreeAsk, mut slots: LentSlots, a: _IP, q: _IP, count: Int) raises:
    """The `count` radii of a radius question where r was lent on the device: they stay there. Refused where one is a NaN, in
    the tree's words (cluster/clext_trees.mojo `_radii_refuse`), by one word read back."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if (lent_marks(sequence_ctx(), a[unsafe_offset=2], count) & LENT_NAN) != 0:
            raise Error("ValueError: Input r contains NaN.")
    ask.radii_word = _lent_word(slots, a[unsafe_offset=2], count, q[unsafe_offset=KD_INT_RADIUS])
    ask.radii_count = count


def _kd_one_radius(r: Float64, distances: Float64) -> List[Float64]:
    """query_radius's option words for one radius: its lists (not their counts), unsorted by distance. `distances`: 0 none, 1
    beside the rows, 2 as the words the radius was compared with (cluster/clext_trees.mojo `tree_query_radius`)."""
    var options: List[Float64] = [1.0, r, 0.0, distances, 0.0, 0.0]
    return options^


@always_inline
def _kd_squared(p: Float64, boxed: Bool) -> Bool:
    """Whether the tree compares squared distances: at p = 2, asked as it asks (cluster/clext_trees.mojo
    `tree_minkowski_code`; in a box cluster/space_tree_cells.mojo `tree_bound`, of the float32 p)."""
    return Float32(p) == Float32(2.0) if boxed else p == 2.0


def _kd_block[dt: DType](plan: MemberPlan, state: Int, which: Int) raises -> MutPointer[Scalar[dt], MutUntrackedOrigin]:
    """The words of block `which` of the tree query's answer (cluster/clext_trees.mojo: 8 distances, 9 rows, 10 the
    lists' starts, 11 counts), valid until the state's next query or its free: the one place here where a block's address
    becomes a pointer."""
    return MutPointer[Scalar[dt], MutUntrackedOrigin](
        unsafe_from_address=member_block_view(plan, state, MEMBER_BLOCK_FAMILY + which).data)


def _kd_ranks(address: Int, count: Int) raises -> List[Int]:
    """The `count` ranks of query's list k, one or more whole numbers."""
    if count < 1:
        raise Error("ValueError: k must be an integer or a sequence of integers")
    var ranks = List[Int](capacity=count)
    var lent = fn_numbers(address, count)
    for j in range(len(lent)):  # small-loop(the ranks asked for)
        if lent[j] != lent[j] or Float64(Int(lent[j])) != lent[j]:
            raise Error("ValueError: k must be an integer or a sequence of integers")
        ranks.append(Int(lent[j]))
    return ranks^


def _kd_query_asks(a: _IP, q: _IP, ff: Int, mut ranks: List[Int]) raises -> Int:
    """query's k and its bound, admitted: the greatest rank asked for, and into `ranks` a list k's ranks (none for a
    number)."""
    var most = _word_int(q, 21)
    var least = most
    if _word_int(q, 12) == 2:
        ranks = _kd_ranks(a[unsafe_offset=GRAPH_FN_LENT0], q[unsafe_offset=13])
        most = ranks[0]
        least = ranks[0]
        for j in range(1, len(ranks)):  # small-loop(the ranks asked for)
            most = max(most, ranks[j])
            least = min(least, ranks[j])
    if least < 1:
        raise Error("ValueError: mojolearn.spatial.cKDTree.query: k must be at least 1, got " + String(least))
    if not (_f(ff, 2) >= 0.0):
        raise Error("ValueError: distance_upper_bound must be non-negative")
    return most


def _kd_count_options(a: _IP, q: _IP) raises -> List[Float64]:
    """count_neighbors' radii as `_kd_radii`'s words (no flag), refused where the ends of its bins decrease."""
    var none = List[Float64]()
    var options = _kd_radii(a, q, 3, none, -1, String("count_neighbors"))
    if q[unsafe_offset=22] == 0:
        for j in range(4, len(options)):  # small-loop(the caller's radii)
            if not (options[j] >= options[j - 1]):
                kd_bins_refuse()
    return options^


def _kd_radius_words(options: List[Float64]) -> List[Float32]:
    """The radii of `_kd_radii`'s words without flags, as the float32 numbers the distances are compared with."""
    var radii = List[Float32](capacity=max(len(options), 1))
    if options[0] == 1.0:
        radii.append(Float32(options[1]))
    for j in range(3, len(options)):  # native data loop (one radius a point of x, or the caller's few)
        radii.append(Float32(options[j]))
    return radii^


def _kd_count_limits(options: List[Float64]) -> List[Float32]:
    """`_kd_radius_words` of a count: a NaN holds no pair, as a radius below 0."""
    var limits = _kd_radius_words(options)
    for j in range(len(limits)):  # small-loop(the caller's radii)
        if limits[j] != limits[j]:
            limits[j] = Float32(-1.0)
    return limits^


def _kd_weights(address: Int, count: Int) -> List[UInt64]:
    """The weights of one tree's points as float64 words; not given (address 0): 1 each."""
    var words = List[UInt64](length=count, fill=bitcast[DType.uint64](Float64(1.0)))
    if address != 0:
        _u64_into(words, 0, address, count)
    return words^


def _kd_weighted_count(plan: MemberPlan, a: _IP, mine_at: Int, theirs_at: Int, n: Int, no: Int, d: Int,
                       radii: List[Float32], squared: Bool, cumulative: Bool) raises -> List[Float64]:
    """count_neighbors with weights (address GRAPH_FN_LENT0 this tree's, GRAPH_FN_LENT1 the other's; one not given: 1
    each): the pairs within the greatest radius are the member's query_radius of this tree's points against the other,
    with the words it compared (`squared`: squared distances), and their products are added up on the host's cores
    (x_neighbors/pair_weights.mojo)."""
    var widest = Float32(-1.0)
    for j in range(len(radii)):  # small-loop(the caller's radii)
        widest = max(widest, radii[j])
    if n == 0 or no == 0 or not (widest >= Float32(0.0)):
        return List[Float64](length=len(radii), fill=0.0)
    var mine = _kd_weights(a[unsafe_offset=GRAPH_FN_LENT0], n)
    var theirs = _kd_weights(a[unsafe_offset=GRAPH_FN_LENT1], no)
    var sums = List[Float64]()
    var state = _nn_state(plan, theirs_at, no, d)
    var call = member_call_of(plan, state)
    try:
        _nn_graph_query(plan, state, 2, mine_at, n, d, _kd_one_radius(Float64(widest), 2.0))  # CX_QUERY_RADIUS
        var starts = _kd_block[DType.int32](plan, state, 10)
        var rows = _kd_block[DType.int64](plan, state, 9)
        var near = _kd_block[DType.float32](plan, state, 8)
        sums = _kd_weighted(starts, rows, near, mine, theirs, pair_bounds(radii, squared), cumulative)
    finally:
        member_free(plan, call)
    return sums^


def _kd_weighted(starts: _I32P, rows: _I64P, near: _F32P, mine: List[UInt64], theirs: List[UInt64],
                 radii: List[Float32], cumulative: Bool) raises -> List[Float64]:
    """For each radius of `pair_bounds` the sum of mine[i] * theirs[j] over the pairs at a distance of at most it, or (not
    `cumulative`) beyond the radius before it. Pair t of point i is row rows[t], near[t] the word the tree compared, t in
    starts[i] .. starts[i + 1].
    Each pair is added once, at the first radius that holds it (`pair_weight_sums`), then the radii: float64."""
    var bounds = radii.copy()
    sort(bounds)
    var words = pair_totals_home(pair_weight_sums(starts, rows, near, mine, theirs, bounds), pair_ranks(radii, bounds),
                                 cumulative)
    var totals = List[Float64](capacity=max(len(words), 1))
    for j in range(len(words)):  # small-loop(the caller's radii)
        totals.append(bitcast[DType.float64](words[j]))
    return totals^


def _kdtree(operation: Int, a: _IP, q: _IP, ff: Int) raises:
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    if _f(ff, 1) < 0.0:
        raise Error("ValueError: eps must be non-negative")
    var box = _kd_box(a, q, ff, d)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var lent = (on_device(q[unsafe_offset=KD_INT_DATA])
                    or (a[unsafe_offset=1] != 0 and on_device(q[unsafe_offset=KD_INT_ASKED]))
                    or on_device(q[unsafe_offset=KD_INT_RADIUS])
                    or (operation == GRAPH_FN_KD_COUNT and (_kd_weight_lent(a, q, 0) or _kd_weight_lent(a, q, 1))))
        var widened = LentWide(Int(a), GRAPH_FN_ADDRESSES, Int(q), KD_INT_RADIUS + 1)
        if operation == GRAPH_FN_KD_COUNT:  # (weights lent as float32 are read as float64)
            widened.array(GRAPH_FN_LENT0, KD_INT_WEIGHTS, n)
            widened.array(GRAPH_FN_LENT1, KD_INT_WEIGHTS + 1, q[unsafe_offset=4])
        _kdtree_lent(operation, fn_ints(widened.aa), fn_ints(widened.pp), ff, box, not lent)
        widened.keep()
    else:
        # where the tree's points and the asked ones (the other tree's) are read, and their words a row
        var data_at = a[unsafe_offset=0]
        var asked_at = a[unsafe_offset=1]
        var wide = d
        var boxed_data = List[Float32]()
        var boxed_asked = List[Float32]()
        if len(box) > 0:
            boxed_data = _kd_boxed(a[unsafe_offset=0], n, d, box, True)
            data_at = Int(boxed_data.unsafe_ptr())
            wide = 2 * d
            var asked_rows = _kd_asked_rows(a, q, d)
            if asked_rows > 0:
                boxed_asked = _kd_boxed(a[unsafe_offset=1], asked_rows, d, box, False)
                asked_at = Int(boxed_asked.unsafe_ptr())
        _kdtree_over(operation, a, q, ff, data_at, asked_at, wide)
        _ = len(boxed_data)  # read through their addresses by the member
        _ = len(boxed_asked)


@always_inline
def _kd_weight_lent(a: _IP, q: _IP, which: Int) -> Bool:
    """Whether count_neighbors' weights of this tree (0) or of the other (1) were given, and lie on the device."""
    return a[unsafe_offset=GRAPH_FN_LENT0 + which] != 0 and on_device(q[unsafe_offset=KD_INT_WEIGHTS + which])


def _kd_asked_rows(a: _IP, q: _IP, d: Int) -> Int:
    """The points array 1 holds, of the tree's d coordinates; 0 where it is not given or of another shape, which the
    operation refuses in words where it reads it."""
    if a[unsafe_offset=1] == 0:
        return 0
    if q[unsafe_offset=3] == 2 and q[unsafe_offset=5] == d:
        return q[unsafe_offset=4]
    return 1 if q[unsafe_offset=3] == 1 and q[unsafe_offset=4] == d else 0


def _kdtree_lent(operation: Int, a: _IP, q: _IP, ff: Int, box: List[Float64], home: Bool) raises:
    """`_kdtree` of a GPU library (lane w1024): the tree is built and asked on the device over the lent words
    (cluster/tree_ask.mojo, one question through cluster/seam_tree_asked.mojo), SciPy's form of the answer is made there
    (x_neighbors/kdtree_lent.mojo), and every data-sized field stays there; or, `home`, for a call that was lent nothing, comes
    home once (x_neighbors/lent_out.mojo `field_to`). A host array goes up once. What else comes to host memory is a radius
    answer's size, one word, and the two marks of a box's refusals. The refusals are the CPU library's, by the same functions,
    and a call with nothing to search (no point, no query, no radius) is answered by its body, which then reads no row."""
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var boxed = len(box) > 0
    var wide = 2 * d if boxed else d
    var asked_rows = _kd_asked_rows(a, q, d)
    var slots = LentSlots()
    var stay = GraphLent()
    var data_at = a[unsafe_offset=0]
    var asked_at = a[unsafe_offset=1]
    if n > 0:
        data_at = _kd_rows_lent(slots, stay, data_at, n, d, box, True, q[unsafe_offset=KD_INT_DATA])
    if asked_rows > 0:
        asked_at = _kd_rows_lent(slots, stay, asked_at, asked_rows, d, box, False, q[unsafe_offset=KD_INT_ASKED])
    var leafsize = q[unsafe_offset=23]
    var p = _f(ff, 0)
    _kd_admit(leafsize, p)
    var r_there = on_device(q[unsafe_offset=KD_INT_RADIUS])
    if n < 1 or (asked_rows < 1 and operation != GRAPH_FN_KD_PAIRS):
        if r_there:
            _kd_nothing(operation, a, q, ff, data_at, asked_at, wide)
        else:
            _kdtree_over(operation, a, q, ff, data_at, asked_at, wide)
        return
    if operation == GRAPH_FN_KD_QUERY:
        var ranks = List[Int]()
        var most = _kd_query_asks(a, q, ff, ranks)
        var k = len(ranks) if len(ranks) > 0 else most
        var kk = min(most, n)
        var ask = TreeAsk(TREE_ASK_NEAREST, data_at, n, wide, leafsize, p, boxed, asked_at, asked_rows)
        ask.k = kk
        ask.distances = stay.place_ids(asked_rows * kk)
        ask.ids = stay.place_ids(asked_rows * kk)
        seam_tree_asked(ask)
        kd_nearest_lent(stay, ask.distances, ask.ids, asked_rows, k, kk, n, ranks, _f(ff, 2))
        # x one point: no axis of points; k one number, 1: no axis of neighbours (SciPy's shapes)
        var shape = List[Int]()
        if q[unsafe_offset=3] == 2:
            shape.append(asked_rows)
        if k > 1 or len(ranks) > 0:
            shape.append(k)
        _put(a, stay.field_to(home, 0, String("d"), shape))
        _put(a, stay.field_to(home, 1, String("i"), shape))
        slots.keep()
        return
    if operation == GRAPH_FN_KD_COUNT:
        _ = _kd_other(q, d, String("count_neighbors"))
        var cumulative = q[unsafe_offset=22] != 0
        var limits = List[Float32]()
        var there = KdRadii()  # (r lent on the device: its order, made there)
        var m = 0
        if r_there:
            m = _kd_radii_count(q, -1, String("count_neighbors"))
            if m > 0:
                sequence_ctx().synchronize()
                there = kd_radii_lent(stay, a[unsafe_offset=2], m, _kd_squared(p, boxed), not cumulative)
        else:
            limits = _kd_count_limits(_kd_count_options(a, q))
            m = len(limits)
        var widest = Float32(-1.0)
        for j in range(len(limits)):  # small-loop(the caller's radii)
            widest = max(widest, limits[j])
        var weighted = a[unsafe_offset=GRAPH_FN_LENT0] != 0 or a[unsafe_offset=GRAPH_FN_LENT1] != 0
        if m == 0 or (weighted and not r_there and widest < Float32(0.0)):
            if r_there:
                _kd_nothing(operation, a, q, ff, data_at, asked_at, wide)
            else:
                _kdtree_over(operation, a, q, ff, data_at, asked_at, wide)  # (no pair is asked for)
            return
        if weighted:
            # `_kd_weighted_count`'s question: this tree's points against the other, within the greatest radius
            var ask = TreeAsk(TREE_ASK_WITHIN, asked_at, asked_rows, wide, leafsize, p, boxed, data_at, n)
            if r_there:
                ask.radii_word = there.widest
                ask.radii_count = 1
            else:
                ask.radii.append(widest)
            ask.want_distance = True
            ask.compared = True
            seam_tree_asked(ask)
            var ctx = sequence_ctx()
            var words = max(ask.pairs, 1)
            var starts = handed_words[DType.int32](ctx, ask.starts, n + 1)
            var rows = handed_words[DType.int32](ctx, ask.ids, words)
            var near = handed_words[DType.float32](ctx, ask.distances, words)
            var dst = stay.answer(MEMBER_F64, m)
            if r_there:
                var bounds = handed_words[DType.float32](ctx, there.bounds, m)
                var ranks = handed_words[DType.int32](ctx, there.ranks, m)
                pair_weight_there(ctx, n, asked_rows, ask.pairs, starts, rows, near, a[unsafe_offset=GRAPH_FN_LENT0],
                                  _kd_weight_lent(a, q, 0), a[unsafe_offset=GRAPH_FN_LENT1], _kd_weight_lent(a, q, 1),
                                  bounds, ranks, m, cumulative, dst)  # (waits)
                _ = bounds^  # views of the words `stay` keeps
                _ = ranks^
            else:
                pair_weight_lent(ctx, n, asked_rows, ask.pairs, starts, rows, near, a[unsafe_offset=GRAPH_FN_LENT0],
                                 _kd_weight_lent(a, q, 0), a[unsafe_offset=GRAPH_FN_LENT1], _kd_weight_lent(a, q, 1),
                                 pair_bounds(limits, _kd_squared(p, boxed)), cumulative, dst)  # (waits)
            _ = starts^  # views of the tree's slots, which `ask` owns
            _ = rows^
            _ = near^
            _ = ask^
        else:
            var ask = TreeAsk(TREE_ASK_PAIRS, data_at, n, wide, leafsize, p, boxed, asked_at, asked_rows)
            ask.radii = limits^
            ask.radii_word = there.bounds
            ask.radii_count = m
            ask.ranks_word = there.ranks
            ask.counts = stay.place(MEMBER_I64, m) if cumulative else stay.place_ids(2 * m)
            seam_tree_asked(ask)
            if not cumulative:
                kd_bins_lent(stay, ask.counts, m)
        var shape = List[Int]()
        if q[unsafe_offset=12] > 0:
            shape.append(m)
        _put(a, stay.field_to(home, 0, String("result"), shape))
        slots.keep()
        return
    # the four answers of the rows within a radius: for query_ball_point and query_pairs the tree is this one's points
    var other = operation == GRAPH_FN_KD_BALL_TREE or operation == GRAPH_FN_KD_SPARSE
    if other:
        _ = _kd_other(q, d, String("query_ball_tree") if operation == GRAPH_FN_KD_BALL_TREE
                      else String("sparse_distance_matrix"))
    var asks_own = other or operation == GRAPH_FN_KD_PAIRS  # (the queries are this tree's points)
    var nq = n if asks_own else asked_rows
    var ask = TreeAsk(TREE_ASK_WITHIN, asked_at if other else data_at, asked_rows if other else n, wide, leafsize, p, boxed,
                      data_at if asks_own else asked_at, nq)
    if operation == GRAPH_FN_KD_BALL_POINT:
        if r_there:
            _kd_ask_lent_radii(ask, slots, a, q, _kd_radii_count(q, nq, String("query_ball_point")))
        else:
            var none = List[Float64]()
            var options = _kd_radii(a, q, 3, none, nq, String("query_ball_point"))
            ask.radii = _kd_radius_words(options)
        if q[unsafe_offset=22] != 0:
            ask.what = TREE_ASK_LENGTHS
            ask.counts = stay.place_ids(nq)
            seam_tree_asked(ask)
            stay.widen(ask.counts, nq)
            var shape = List[Int]()
            if q[unsafe_offset=3] == 2:
                shape.append(nq)
            _put(a, stay.field_to(home, 0, String("results"), shape))
            var empty = List[Int32]()
            _put(a, result_words(String("results_indptr"), empty))
            # (counts, no rows: no index base is added to them, capi `_function_add_base`)
            _put(a, result_words(String("@values.results"), empty))
            slots.keep()
            return
    elif operation == GRAPH_FN_KD_SPARSE:
        ask.radii.append(Float32(_f(ff, 2)))
        ask.want_distance = True
    else:
        var who = String("query_pairs") if operation == GRAPH_FN_KD_PAIRS else String("query_ball_tree")
        if r_there:
            _kd_number_check(q, who)
            _kd_ask_lent_radii(ask, slots, a, q, 1)
        else:
            ask.radii.append(Float32(_kd_number(a, q, who)))
    seam_tree_asked(ask)
    if operation == GRAPH_FN_KD_PAIRS:
        var found = kd_pairs_lent(stay, ask)
        _put(a, stay.field_to(home, 0, String("pairs"), [found, 2]))
    elif operation == GRAPH_FN_KD_SPARSE:
        stay.widen(ask.starts, nq + 1)
        stay.land(ask.ids, MEMBER_I32, ask.pairs)
        stay.land(ask.distances, MEMBER_F32, ask.pairs)
        _put(a, stay.field_to(home, 0, String("matrix.indptr"), [nq + 1]))
        _put(a, stay.field_to(home, 1, String("matrix.indices"), [ask.pairs]))
        _put(a, stay.field_to(home, 2, String("matrix.data"), [ask.pairs]))
        _keep_shape(a, String("matrix"), nq, asked_rows)
    else:
        stay.widen(ask.ids, ask.pairs)
        stay.land(ask.starts, MEMBER_I32, nq + 1)
        _put(a, stay.field_to(home, 0, String("results"), [ask.pairs]))
        _put(a, stay.field_to(home, 1, String("results_indptr"), [nq + 1]))
    _ = ask^  # the tree's slots, read by the launches above, each waited for
    slots.keep()


def _kd_nothing(operation: Int, a: _IP, q: _IP, ff: Int, data_at: Int, asked_at: Int, wide: Int) raises:
    """`_kdtree_over` of a call with nothing to search whose r was lent on the device: the radii, which decide the refusals
    and the shape of the empty answer, come home."""
    var single = lent_home(a[unsafe_offset=2], _kd_radius_cells(q))
    var radii = List[Float64](capacity=len(single))
    for j in range(len(single)):  # small-loop(a call that searches nothing)
        radii.append(Float64(single[j]))
    var own = List[Int](capacity=GRAPH_FN_ADDRESSES)
    for k in range(GRAPH_FN_ADDRESSES):  # small-loop(the request's twelve address words)
        own.append(a[unsafe_offset=k])
    own[2] = Int(radii.unsafe_ptr())
    _kdtree_over(operation, fn_ints(Int(own.unsafe_ptr())), q, ff, data_at, asked_at, wide)
    _ = len(radii)  # both read through their addresses above
    _ = len(own)


def _kd_rows_lent(mut slots: LentSlots, mut stay: GraphLent, address: Int, n: Int, d: Int, box: List[Float64], tree: Bool,
                  dtype: Int) raises -> Int:
    """Where a tree asked on the device reads n >= 1 points: the lent words' slot or the caller's host words, or in a
    periodic box the rows `_kd_boxed` makes, made there."""
    if len(box) > 0:
        return kd_boxed_lent(stay, address, n, d, box, tree, on_device(dtype))
    return _lent_word(slots, address, n * d, dtype)


def _kdtree_over(operation: Int, a: _IP, q: _IP, ff: Int, data_at: Int, asked_at: Int, wide: Int) raises:
    """`_kdtree` over the points at `data_at` and `asked_at`, `wide` words a row (d, or 2 d in a periodic box)."""
    var n = q[unsafe_offset=1]
    var d = q[unsafe_offset=2]
    var plan = _kd_plan(q[unsafe_offset=23], _f(ff, 0), wide != d)
    if operation == GRAPH_FN_KD_QUERY:
        # query(x, k, eps, p, distance_upper_bound): the member's query of min(k, n) neighbours; a neighbour that is
        # missing (k above n) or not nearer than the bound has the distance infinity and the index n, as SciPy's
        # (int 12 k's form, 21 its value). A list (lane w819; int 13 its count): the neighbours of those ranks, in the
        # list's order, each a column of the one search for the greatest of them
        var ranks = List[Int]()
        var most = _kd_query_asks(a, q, ff, ranks)
        var listed = len(ranks) > 0
        var k = len(ranks) if listed else most
        var upper = _f(ff, 2)
        var nq = _kd_points(q, d)
        var kk = min(most, n)
        var dist = List[Float64](length=nq * k, fill=Float64(_nd_inf()))
        var ids = List[Int64](length=nq * k, fill=Int64(n))
        if kk > 0 and nq > 0:
            var state = _nn_state(plan, data_at, n, wide)
            var call = member_call_of(plan, state)
            try:
                var options: List[Float64] = [Float64(kk)]
                _nn_graph_query(plan, state, 1, asked_at, nq, wide, options^)  # CX_QUERY_KNN
                var near = _kd_block[DType.float32](plan, state, 8)
                var rows = _kd_block[DType.int64](plan, state, 9)
                var pd = dist.unsafe_ptr()
                var pi = ids.unsafe_ptr()

                def row(i: Int) {imm near, imm rows, imm pd, imm pi, imm k, imm kk, imm upper}:
                    for j in range(kk):  # the query's neighbours, nearest first
                        var v = Float64(near[unsafe_offset=i * kk + j])
                        if v < upper:
                            pd[unsafe_offset=i * k + j] = v
                            pi[unsafe_offset=i * k + j] = rows[unsafe_offset=i * kk + j]

                def chosen(i: Int) {imm near, imm rows, imm pd, imm pi, imm ranks, imm k, imm kk, imm upper}:
                    for j in range(k):  # the neighbours of the list's ranks
                        var at = ranks[j] - 1
                        if at < kk and Float64(near[unsafe_offset=i * kk + at]) < upper:
                            pd[unsafe_offset=i * k + j] = Float64(near[unsafe_offset=i * kk + at])
                            pi[unsafe_offset=i * k + j] = rows[unsafe_offset=i * kk + at]

                if listed:
                    host_items(chosen, nq, nq * k)
                else:
                    host_items(row, nq, nq * kk)
            finally:
                member_free(plan, call)
        # x one point: the answers lose the points' axis; k = 1 (not a list of one): they lose the neighbours' axis
        # (SciPy's shapes)
        if q[unsafe_offset=3] == 2 and (k > 1 or listed):
            _put(a, result_words(String("d"), dist, 2, k))
            _put(a, result_words(String("i"), ids, 2, k))
        elif q[unsafe_offset=3] == 1 and k == 1 and not listed:
            _put(a, result_words(String("d"), dist, 0))
            _put(a, result_words(String("i"), ids, 0))
        else:
            _put(a, result_words(String("d"), dist))
            _put(a, result_words(String("i"), ids))
        return
    if operation == GRAPH_FN_KD_COUNT:
        # count_neighbors(other, r, p, weights, cumulative): the member's pair count of the other tree's points against
        # this tree, one total a radius; with weights the pairs themselves (`_kd_weighted_count`)
        var no = _kd_other(q, d, String("count_neighbors"))
        var options = _kd_count_options(a, q)
        var radii = len(options) - 3 if q[unsafe_offset=12] > 0 else 1
        var totals = List[Int64](length=radii, fill=Int64(0))
        if a[unsafe_offset=GRAPH_FN_LENT0] != 0 or a[unsafe_offset=GRAPH_FN_LENT1] != 0:
            var limits = _kd_count_limits(options)
            var sums = _kd_weighted_count(plan, a, data_at, asked_at, n, no, wide, limits,
                                          _kd_squared(_f(ff, 0), wide != d), q[unsafe_offset=22] != 0)
            _put(a, result_words(String("result"), sums, 0 if q[unsafe_offset=12] == 0 else 1))
            return
        if n > 0 and no > 0 and radii > 0:
            var state = _nn_state(plan, data_at, n, wide)
            var call = member_call_of(plan, state)
            try:
                _nn_graph_query(plan, state, 3, asked_at, no, wide, options^)  # CX_QUERY_TWO_POINT
                var found = _kd_block[DType.int64](plan, state, 11)
                for j in range(radii):  # small-loop(the caller's radii)
                    totals[j] = found[unsafe_offset=j]
            finally:
                member_free(plan, call)
        if q[unsafe_offset=22] == 0:
            for back in range(1, radii):  # small-loop(the caller's radii, the last first): each bin its own pairs
                var j = radii - back
                totals[j] -= totals[j - 1]
        if q[unsafe_offset=12] == 0:
            _put(a, result_words(String("result"), totals, 0))
        else:
            _put(a, result_words(String("result"), totals))
        return
    # the four answers that are lists of the rows within a radius: which points make the tree and which are asked
    var tree = data_at
    var tn = n
    var asked = data_at
    var nq = n
    var lengths = False
    var options: List[Float64]
    if operation == GRAPH_FN_KD_BALL_POINT:
        asked = asked_at
        nq = _kd_points(q, d)
        lengths = q[unsafe_offset=22] != 0
        var flags: List[Float64] = [0.0, 1.0 if lengths else 0.0, 0.0]
        options = _kd_radii(a, q, 6, flags, nq, String("query_ball_point"))
    elif operation == GRAPH_FN_KD_PAIRS:
        options = _kd_one_radius(_kd_number(a, q, String("query_pairs")), 0.0)
    else:
        # query_ball_tree and sparse_distance_matrix: for each point of this tree, the other tree's points
        tn = _kd_other(q, d, String("query_ball_tree") if operation == GRAPH_FN_KD_BALL_TREE
                       else String("sparse_distance_matrix"))
        tree = asked_at
        if operation == GRAPH_FN_KD_SPARSE:
            options = _kd_one_radius(_f(ff, 2), 1.0)
        else:
            options = _kd_one_radius(_kd_number(a, q, String("query_ball_tree")), 0.0)
    var starts = List[Int32](length=nq + 1, fill=Int32(0))
    var cols = List[Int64]()
    var pairs = List[Int64]()
    var narrow = List[Int32]()
    var near = _bytes(0, 4)
    var counts = List[Int64](length=nq if lengths else 0, fill=Int64(0))
    if tn > 0 and nq > 0:
        var state = _nn_state(plan, tree, tn, wide)
        var call = member_call_of(plan, state)
        try:
            _nn_graph_query(plan, state, 2, asked, nq, wide, options^)  # CX_QUERY_RADIUS
            if lengths:
                var found = _kd_block[DType.int64](plan, state, 11)
                unsafe_memcpy(dest=counts.unsafe_ptr(), src=found, count=nq)
            else:
                var begin = _kd_block[DType.int32](plan, state, 10)
                unsafe_memcpy(dest=starts.unsafe_ptr(), src=begin, count=nq + 1)
                var total = Int(starts[nq])
                var rows = _kd_block[DType.int64](plan, state, 9)
                if operation == GRAPH_FN_KD_PAIRS:
                    pairs = _kd_pairs(starts, rows, nq)
                elif operation == GRAPH_FN_KD_SPARSE:
                    narrow = List[Int32](length=total, fill=Int32(0))
                    var pn = narrow.unsafe_ptr()

                    def lower(t: Int) {imm rows, imm pn}:
                        pn[unsafe_offset=t] = Int32(rows[unsafe_offset=t])

                    host_items(lower, total, total)
                    near = _copied(member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 8).data, total, 4)
                else:
                    cols = List[Int64](length=total, fill=Int64(0))
                    if total > 0:
                        unsafe_memcpy(dest=cols.unsafe_ptr(), src=rows, count=total)
        finally:
            member_free(plan, call)
    if lengths:
        if q[unsafe_offset=3] == 1:
            _put(a, result_words(String("results"), counts, 0))
        else:
            _put(a, result_words(String("results"), counts))
        var none = List[Int32]()
        _put(a, result_words(String("results_indptr"), none))
        _put(a, result_words(String("@values.results"), none))  # (counts, no rows: as the device's branch)
    elif operation == GRAPH_FN_KD_PAIRS:
        _put(a, result_words(String("pairs"), pairs, 2, 2))
    elif operation == GRAPH_FN_KD_SPARSE:
        var total = Int(starts[nq])
        var offsets = _bytes(nq + 1, 8)
        radius_widen_run(Int(starts.unsafe_ptr()), Int(offsets.unsafe_ptr()), nq + 1)
        _keep(a, String("matrix.indptr"), MEMBER_I64, 1, nq + 1, 0, offsets^)
        _put(a, result_words(String("matrix.indices"), narrow))
        _keep(a, String("matrix.data"), MEMBER_F32, 1, total, 0, near^)
        _keep_shape(a, String("matrix"), nq, tn)
    else:
        _put(a, result_words(String("results"), cols))
        _put(a, result_words(String("results_indptr"), starts))
    _ = len(starts)  # (read through its address above)


def _kd_pairs(starts: List[Int32], rows: _I64P, n: Int) -> List[Int64]:
    """query_pairs' answer: (i, j), i < j, of each point i's list `rows[starts[i] .. starts[i + 1])` (ascending), in
    lexicographic order: a count and a fill over the host's cores, the places between them a running sum."""
    var first = List[Int32](length=n, fill=Int32(0))
    var at = List[Int](length=n + 1, fill=0)
    var ps = starts.unsafe_ptr()
    var pf = first.unsafe_ptr()
    var pa = at.unsafe_ptr()

    def tally(i: Int) {imm ps, imm pf, imm pa, imm rows}:
        var low = kd_first_above(ps, rows, i)  # the first of the row's ascending numbers above i
        pf[unsafe_offset=i] = Int32(low)
        pa[unsafe_offset=i + 1] = Int(ps[unsafe_offset=i + 1]) - low

    host_items(tally, n, 8 * n)
    for i in range(n):  # the running sum: each place is the sum of the counts before it
        at[i + 1] += at[i]
    var pairs = List[Int64](length=2 * at[n], fill=Int64(0))
    var pp = pairs.unsafe_ptr()

    def place(i: Int) {imm ps, imm pf, imm pa, imm pp, imm rows}:
        var to = pa[unsafe_offset=i]
        for t in range(Int(pf[unsafe_offset=i]), Int(ps[unsafe_offset=i + 1])):  # the row's numbers above i
            pp[unsafe_offset=2 * to] = Int64(i)
            pp[unsafe_offset=2 * to + 1] = rows[unsafe_offset=t]
            to += 1

    host_items(place, n, 2 * at[n] + n)
    _ = len(first)  # (the three lists are read through their addresses until here)
    _ = len(at)
    return pairs^


# 21 utils.graph.single_source_shortest_path_length (ints 0 dtype, 1 n, 2 m, 3 source, 4 cutoff's form (0 None, 1 an
#    int), 5 its value; sink: paths)
def _single_source_shortest_path_length(a: _IP, q: _IP) raises:
    comptime who = "single_source_shortest_path_length"
    var held = _Graph()
    var g = _csg_graph(a, q, "ValueError: single_source_shortest_path_length: graph must be a square matrix", who,
                       held)
    var source = q[unsafe_offset=3]
    if source < 0:
        raise Error("ValueError: The 'source' parameter of single_source_shortest_path_length must be an int in the "
            + "range [0, inf). Got " + String(source) + " instead.")
    if source >= g.n:
        raise Error("IndexError: single_source_shortest_path_length: source " + String(source)
            + " is not a node of a graph of " + String(g.n) + " nodes")
    var has_cutoff = _word_int(q, 4) != 0
    var cutoff = _word_int(q, 5) if has_cutoff else 0
    if has_cutoff and cutoff < 0:
        raise Error("ValueError: The 'cutoff' parameter of single_source_shortest_path_length must be an int in the "
            + "range [0, inf) or None. Got " + String(cutoff) + " instead.")
    var sources = List[Int32]()
    sources.append(Int32(source))
    # scikit-learn's breadth-first levels are the unweighted directed distances; cutoff is their limit
    var paths = csg_shortest_path(g, True, True, CSG_SOURCES_ROWS, sources, False, has_cutoff, Float32(cutoff), who)
    if paths.stay.made():
        csg_levels_stay(paths, g.n)  # the answer after the distances: their levels
        _put(a, paths.stay.field(1, String("paths"), [g.n]))
        _ = held^
        return
    var lengths = _bytes(g.n, 8)
    var out = lengths.unsafe_ptr().unsafe_bitcast[Int64]()
    var dist = paths.dist.unsafe_ptr()

    def level(v: Int) {imm out, imm dist}:
        out[unsafe_offset=v] = csg_level(dist[unsafe_offset=v])

    host_items(level, g.n, g.n)
    _ = len(paths.dist)  # read through `dist` above
    _keep(a, String("paths"), MEMBER_I64, 1, g.n, 0, lengths^)
    _ = held^


# 22 neighbors.sort_graph_by_row_values (ints 0 dtype, 1 rows, 2 cols, 3 copy, 4 warn_when_not_sorted; sink:
#    sorted_graph (CSR)). scikit-learn's: each row's stored entries by increasing value, ties in stored order (its stable argsort);
#    the same columns and offsets otherwise. The graph is admitted by THE one CSR admission (a CSC or COO graph
#    grouped by row, repeated entries summed: scipy's tocsr()) and sorted by THE segmented row sort radius_neighbors'
#    sort_results reads (`row_values_sort_run`, on this column's x_neighbors entry: device kernels on a GPU column).
#    scikit-learn's contract (audit w530-t16a; sklearn/neighbors/_base.py:188-264): the graph is a SPARSE matrix (its
#    validate_params refuses a dense array, in its InvalidParameterError words, a ValueError); a CSC or COO graph is
#    converted to CSR only with copy=True (else its ValueError, word for word). warn_when_not_sorted: its
#    EfficiencyWarning as a notice of the RESULT, for a CSC or COO graph and for a CSR one the sort changes. A CSR graph
#    with copy=False is sorted in place by scikit-learn; the C interface never writes into a caller's arrays, so the
#    answer is a new matrix either way (said in the docstring).
comptime _NOT_SORTED_TEXT: StaticString = "Precomputed sparse input was not sorted by row values. Use the function sklearn.neighbors.sort_graph_by_row_values to sort the input by row values, with warn_when_not_sorted=False to remove this warning."


def _sort_graph_by_row_values(a: _IP, q: _IP) raises:
    comptime who = "sort_graph_by_row_values"
    var rows = q[unsafe_offset=1]
    var cols = q[unsafe_offset=2]
    if not _sparse(q[unsafe_offset=0]):
        raise Error("ValueError: The 'graph' parameter of sort_graph_by_row_values must be a sparse matrix. Got a "
            + "dense array of shape (" + String(rows) + ", " + String(cols) + ") instead.")
    var layout = Int(_I64P(unsafe_from_address=a[unsafe_offset=0])[unsafe_offset=0])  # the mojolearn_sparse descriptor's first word
    if layout != MEMBER_SPARSE_CSR and q[unsafe_offset=3] == 0:
        raise Error("ValueError: The input graph is not in CSR format. Use copy=True to allow the conversion to CSR "
            + "format.")
    var csr = member_csr_admit(MemberMatrix(a[unsafe_offset=0], rows, cols, q[unsafe_offset=0]), who, False)
    member_csr_offsets_check(csr, who)
    var nnz = csr.nnz
    var offsets = List[Int32](unsafe_uninit_length=rows + 1)
    if not csr_index_words(csr.words[0], 8, 8, True, rows + 1, Int(offsets.unsafe_ptr())):
        raise Error("TypeError: mojolearn: indptr holds an offset that does not fit <i4")
    var row_starts = Int(offsets.unsafe_ptr())
    var ids = csr.words[1]
    var values = csr.words[2]
    var sorted_cols = List[Int32](unsafe_uninit_length=max(nnz, 1))
    var sorted_vals = List[Float32](unsafe_uninit_length=max(nnz, 1))
    if nnz > 0:
        row_values_sort_run(_xn(a), row_starts, rows, nnz, ids, values, Int(sorted_cols.unsafe_ptr()),
                            Int(sorted_vals.unsafe_ptr()))
    _keep_csr(a, String("sorted_graph"), row_starts, rows, cols, Int(sorted_cols.unsafe_ptr()),
              Int(sorted_vals.unsafe_ptr()), nnz)
    # scikit-learn's EfficiencyWarning: a graph that is no CSR, or whose values the sort moved (a sorted graph's values
    # are the same words after it: one parallel compare, only for a caller who asks the warning)
    if q[unsafe_offset=4] != 0 and (layout != MEMBER_SPARSE_CSR or (nnz > 0 and not host_bytes_equal(
            values, Int(sorted_vals.unsafe_ptr()), nnz * 4))):
        var texts: List[String] = [String(_NOT_SORTED_TEXT)]
        var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_EFFICIENCY]
        result_notices_append(_SinkPtr(unsafe_from_address=a[unsafe_offset=GRAPH_FN_SINK])[], texts, kinds)
    _ = len(offsets)  # read through raw addresses above
    _ = len(sorted_cols)
    _ = len(sorted_vals)
    _ = csr^  # the admitted vectors (borrowed or converted) outlive the sort and the result's copies


# ---- 34 .. 45: the forms and trees of a graph (lane w804; x_neighbors/csgraph_tools.mojo). The graph is float64: address 0,
#      ints 0 dtype, 1 n, 2 m; a second array at address 1, ints 10 rows and 11 columns


@always_inline
def _dense_there(q: _IP) -> Bool:
    """Whether array 0 is a dense matrix that lies on the device."""
    return on_device(q[unsafe_offset=0]) and not _sparse(q[unsafe_offset=0])


def _given64(a: _IP, q: _IP, who: String) raises -> SparseTriples64:
    """Array 0's entries on the host. A sparse matrix' values that lie on the device come home for it, counted: its entries
    are brought together by row there."""
    if _sparse(q[unsafe_offset=0]):
        var home = HomeSparse()
        var got = sparse_triples64(home.address_of(a[unsafe_offset=0]), q[unsafe_offset=1], q[unsafe_offset=2], who)
        _ = home^  # (the values brought home, read above)
        return got^
    if q[unsafe_offset=1] * q[unsafe_offset=2] > 0:
        return dense_triples64(_F64P(unsafe_from_address=a[unsafe_offset=0]), q[unsafe_offset=1], q[unsafe_offset=2])
    return SparseTriples64()


def _put_arcs(a: _IP, name: String, g: Arcs) raises:
    """A float64 CSR result as the sparse fields."""
    var starts = List[Int64](capacity=g.n + 1)
    for u in range(g.n + 1):  # small-loop(one word per row, once per call)
        starts.append(Int64(g.starts[u]))
    _put(a, result_words(name + ".indptr", starts))
    _put(a, result_words(name + ".indices", g.to))
    _put(a, result_words(name + ".data", g.weights))
    var shape: List[Int64] = [Int64(g.n), Int64(g.n)]
    _put(a, result_words(name + ".shape", shape))


def _put_mask(a: _IP, mask: List[Int32], n: Int) raises:
    var bytes = List[UInt8](capacity=n * n)
    for k in range(n * n):  # small-loop(the answer's bytes, once per call)
        bytes.append(UInt8(mask[k]))
    _keep(a, String("mask"), MEMBER_U8, 2, n, n, bytes^)


def _predecessors_shape_check(q: _IP, rows: Int, n: Int, who: String) raises:
    if q[unsafe_offset=10] != rows or q[unsafe_offset=11] != n:
        raise Error("ValueError: mojolearn " + who + ": predecessors has shape (" + String(q[unsafe_offset=10]) + ", " + String(q[unsafe_offset=11])
                    + "), expected (" + String(rows) + ", " + String(n) + ")")


def _predecessors(a: _IP, q: _IP, rows: Int, n: Int, who: String) raises -> List[Int32]:
    _predecessors_shape_check(q, rows, n, who)
    return read_i32(a[unsafe_offset=1], rows * n)


def _mask_shape_check(q: _IP, n: Int) raises:
    if q[unsafe_offset=10] != n or q[unsafe_offset=11] != n:
        raise Error("ValueError: mojolearn csgraph_from_masked: mask has shape (" + String(q[unsafe_offset=10]) + ", "
                    + String(q[unsafe_offset=11]) + "), expected (" + String(n) + ", " + String(n) + ")")


def _dense_forms_lent(operation: Int, a: _IP, q: _IP, n: Int, null_value: Float64) raises:
    """`_dense_forms` of n >= 1 nodes whose graph or mask was lent on the device (lane w911a): read there, answered there."""
    var stay = GraphLent()
    if operation == GRAPH_FN_MASKED_FROM_DENSE:
        null_mask_lent(a[unsafe_offset=0], q[unsafe_offset=0], n, null_value, q[unsafe_offset=3] != 0, q[unsafe_offset=4] != 0, stay)
        _put(a, stay.field(0, String("data"), [n, n]))
        _put(a, stay.field(1, String("mask"), [n, n]))
        return
    var masked = operation == GRAPH_FN_FROM_MASKED
    if masked:
        _mask_shape_check(q, n)
    var kept = sparse_form_lent(a[unsafe_offset=0], q[unsafe_offset=0], a[unsafe_offset=1] if masked else 0, on_device(q[unsafe_offset=12]), n, null_value,
                                q[unsafe_offset=3] != 0, q[unsafe_offset=4] != 0, stay)
    _put_sparse_there(a, "csgraph", stay, n, kept)


def _put_sparse_there(a: _IP, name: String, mut stay: GraphLent, n: Int, kept: Int) raises:
    """The first three answers of `stay` as the fields of an n x n CSR matrix of `kept` entries."""
    _put(a, stay.field(0, name + ".indptr", [n + 1]))
    _put(a, stay.field(1, name + ".indices", [kept]))
    _put(a, stay.field(2, name + ".data", [kept]))
    _keep_shape(a, name, n, n)


def _dense_forms(operation: Int, a: _IP, q: _IP, ff: Int) raises:
    """csgraph_from_dense, csgraph_masked_from_dense and csgraph_from_masked: a dense graph's own numbers. Float 0
    null_value; ints 0 the graph's dtype, 3 nan_null, 4 infinity_null; csgraph_from_masked's mask (uint8) at address 1, its
    dtype int 12."""
    var n = q[unsafe_offset=1]
    if n != q[unsafe_offset=2]:
        raise Error("ValueError: compressed sparse graph must be shape (N, N)")
    var null_value = _f(ff, 0)
    if n > 0 and on_device(q[unsafe_offset=0] | q[unsafe_offset=12]):
        _dense_forms_lent(operation, a, q, n, null_value)
        return
    var v = fn_numbers(a[unsafe_offset=0], n * n)
    if operation == GRAPH_FN_MASKED_FROM_DENSE:
        var mask = null_mask(v, n, null_value, q[unsafe_offset=3] != 0, q[unsafe_offset=4] != 0)
        _put(a, result_words(String("data"), v, 2, max(n, 1)))
        _put_mask(a, mask, n)
        return
    var given = List[Int32]()
    if operation == GRAPH_FN_FROM_MASKED:
        _mask_shape_check(q, n)
        if n > 0:
            var flags = read_i8(a[unsafe_offset=1], n * n)
            given.reserve(n * n)
            for k in range(n * n):  # small-loop(one flag per entry, once per call)
                given.append(Int32(1 if flags[k] != 0 else 0))
    _put_arcs(a, String("csgraph"), sparse_form(v, given, n, null_value, q[unsafe_offset=3] != 0, q[unsafe_offset=4] != 0))


def _one_predecessor_check(q: _IP, n: Int) raises:
    if q[unsafe_offset=10] != n or q[unsafe_offset=11] != 1:
        raise Error("ValueError: mojolearn reconstruct_path: predecessors must hold one node per node, (" + String(n) + ",)")


def _yen_check(q: _IP, n: Int) raises:
    var source = q[unsafe_offset=4]
    var sink = q[unsafe_offset=5]
    if source < 0 or source >= n or sink < 0 or sink >= n:
        raise Error("ValueError: mojolearn yen: source and sink must be nodes, 0 to " + String(n - 1) + ", got "
                    + String(source) + " and " + String(sink))
    if q[unsafe_offset=6] < 1:
        raise Error("ValueError: mojolearn yen: K must be at least 1, got " + String(q[unsafe_offset=6]))


def _tools_there(operation: Int, a: _IP, q: _IP, ff: Int, n: Int, directed: Bool, name: String) raises:
    """reconstruct_path, construct_dist_matrix, csgraph_to_dense, csgraph_to_masked and yen of a dense graph of n >= 1 nodes
    when it, or the predecessors, lie on the device: read there, answered there."""
    var stay = GraphLent()
    var graph = a[unsafe_offset=0]
    var dtype = q[unsafe_offset=0]
    var pred_there = on_device(q[unsafe_offset=12])
    if operation == GRAPH_FN_RECONSTRUCT_PATH:
        _one_predecessor_check(q, n)
        var kept = tree_lent(graph, dtype, a[unsafe_offset=1], pred_there, n, 0, directed, stay)
        _put_sparse_there(a, "cstree", stay, n, kept)
    elif operation == GRAPH_FN_DIST_MATRIX:
        _predecessors_shape_check(q, n, n, name)
        distances_table_lent(graph, dtype, a[unsafe_offset=1], pred_there, n, directed, _f(ff, 0), stay)
        _put(a, stay.field(0, String("dist_matrix"), [n, n]))
    elif operation == GRAPH_FN_TO_DENSE or operation == GRAPH_FN_TO_MASKED:
        var masked = operation == GRAPH_FN_TO_MASKED
        dense_form_lent(graph, dtype, n, _f(ff, 0), masked, stay)
        _put(a, stay.field(0, String("data") if masked else String("graph"), [n, n]))
        if masked:
            _put(a, stay.field(1, String("mask"), [n, n]))
    else:
        _yen_check(q, n)
        var want_pred = q[unsafe_offset=7] != 0
        var count = shortest_ways_lent(graph, dtype, n, directed, q[unsafe_offset=8] != 0, q[unsafe_offset=4], q[unsafe_offset=5],
                                       q[unsafe_offset=6], want_pred, stay)
        _put(a, stay.field(0, String("dist_array"), [count]))
        if want_pred:
            _put(a, stay.field(1, String("predecessors"), [count, n]))


def _tools(operation: Int, a: _IP, q: _IP, ff: Int) raises:
    """One function of x_neighbors/csgraph_tools.mojo. Ints 3 directed, 4 i_start / source / perm_type, 5 sink, 6 K, 7
    return_predecessors, 8 unweighted; float 0 null_value."""
    var name = _tool_name(operation)
    if operation == GRAPH_FN_FROM_DENSE or operation == GRAPH_FN_MASKED_FROM_DENSE or operation == GRAPH_FN_FROM_MASKED:
        _dense_forms(operation, a, q, ff)
        return
    if (operation == GRAPH_FN_MOST_PAIRS or operation == GRAPH_FN_STRUCTURAL_RANK) and _dense_there(q) and (
            q[unsafe_offset=1] * q[unsafe_offset=2] > 0):
        if operation == GRAPH_FN_STRUCTURAL_RANK:
            var rank: List[Int64] = [Int64(csg_pairs_lent(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2]))]
            _put(a, result_words(String("rank"), rank, 0))
            return
        var by_row = q[unsafe_offset=4] != 0
        var stay = GraphLent()
        csg_most_pairs_lent(a[unsafe_offset=0], q[unsafe_offset=0], q[unsafe_offset=1], q[unsafe_offset=2], by_row, stay)
        _put(a, stay.field(0, String("perm"), [q[unsafe_offset=1] if by_row else q[unsafe_offset=2]]))
        return
    if operation == GRAPH_FN_MOST_PAIRS or operation == GRAPH_FN_STRUCTURAL_RANK:
        var given = _given64(a, q, name)
        var of_row = csg_most_pairs(q[unsafe_offset=1], q[unsafe_offset=2], given)
        var pairs = 0
        var of_col = List[Int32](length=q[unsafe_offset=2], fill=Int32(-1))
        for u in range(len(of_row)):  # small-loop(one word per row)
            if of_row[u] >= 0:
                pairs += 1
                of_col[Int(of_row[u])] = Int32(u)
        if operation == GRAPH_FN_STRUCTURAL_RANK:
            var rank: List[Int64] = [Int64(pairs)]
            _put(a, result_words(String("rank"), rank, 0))
        elif q[unsafe_offset=4] == 0:
            _put(a, result_words(String("perm"), of_col))
        else:
            _put(a, result_words(String("perm"), of_row))
        return
    var n = q[unsafe_offset=1]
    if n != q[unsafe_offset=2]:
        raise Error("ValueError: compressed-sparse graph must be shape (N, N)")
    var directed = q[unsafe_offset=3] != 0
    if operation == GRAPH_FN_BREADTH_TREE or operation == GRAPH_FN_DEPTH_TREE:
        var start = q[unsafe_offset=4]
        if start < 0 or start >= n:
            raise Error("ValueError: mojolearn " + name + ": i_start must be a node, 0 to " + String(n - 1) + ", got "
                        + String(start))
        if operation == GRAPH_FN_BREADTH_TREE and _dense_there(q):
            var stay = GraphLent()
            var kept = tree_lent(a[unsafe_offset=0], q[unsafe_offset=0], 0, False, n, start, directed, stay)
            _put_sparse_there(a, "cstree", stay, n, kept)
            return
        var given = _given64(a, q, name)
        var g = arcs_of(given, n, not _sparse(q[unsafe_offset=0]))
        var walked = CsgGraph(n, len(g.to), Int(g.starts.unsafe_ptr()), Int(g.to.unsafe_ptr()), 0)
        var walk = csg_depth_first(walked, start, directed) if operation == GRAPH_FN_DEPTH_TREE else csg_breadth_first(
            walked, start, directed)
        _ = len(g.starts)  # read through the graph's addresses above
        _ = len(g.to)
        _put_arcs(a, String("cstree"), tree_of(g, walk.pred, directed))
        if operation == GRAPH_FN_DEPTH_TREE:
            _host_ran(a, "sparse.csgraph." + name, "the walk", "its next node depends on every node it has met")
        return
    # (an array on the device is a whole table there: the predecessors of a sparse graph's tree alone come home, below)
    if n > 0 and not _sparse(q[unsafe_offset=0]) and on_device(q[unsafe_offset=0] | q[unsafe_offset=12]):
        _tools_there(operation, a, q, ff, n, directed, name)
        return
    var given = _given64(a, q, name)
    var g = arcs_of(given, n, not _sparse(q[unsafe_offset=0]))
    if operation == GRAPH_FN_RECONSTRUCT_PATH:
        _one_predecessor_check(q, n)
        # (a sparse graph is a list of arcs on the host: predecessors on the device come home to it, counted)
        var pred = lent_home[DType.int32](a[unsafe_offset=1], n) if on_device(q[unsafe_offset=12]) else read_i32(a[unsafe_offset=1], n)
        _put_arcs(a, String("cstree"), tree_of(g, pred, directed))
    elif operation == GRAPH_FN_DIST_MATRIX and n > 0 and on_device(q[unsafe_offset=12]):
        # the predecessors (int 12 their dtype) lent on the device, where shortest_path left them (lane w911a)
        _predecessors_shape_check(q, n, n, name)
        var stay = GraphLent()
        distances_along_lent(g, a[unsafe_offset=1], directed, _f(ff, 0), stay)
        _put(a, stay.field(0, String("dist_matrix"), [n, n]))
    elif operation == GRAPH_FN_DIST_MATRIX:
        var dist = distances_along(g, _predecessors(a, q, n, n, name), directed, _f(ff, 0))
        _put(a, result_words(String("dist_matrix"), dist, 2, max(n, 1)))
    elif operation == GRAPH_FN_TO_DENSE or operation == GRAPH_FN_TO_MASKED:
        var masked = operation == GRAPH_FN_TO_MASKED
        var made = dense_form(g, _f(ff, 0), masked)
        _put(a, result_words(String("data") if masked else String("graph"), made.values, 2, max(n, 1)))
        if masked:
            _put_mask(a, made.mask, n)
    else:
        var source = q[unsafe_offset=4]
        var sink = q[unsafe_offset=5]
        _yen_check(q, n)
        var ways = shortest_ways(g, directed, q[unsafe_offset=8] != 0, source, sink, q[unsafe_offset=6])
        var lengths = List[Float64](capacity=len(ways))
        for k in range(len(ways)):  # small-loop(one word per path)
            lengths.append(ways[k].length)
        _put(a, result_words(String("dist_array"), lengths))
        if q[unsafe_offset=7] != 0:
            _put(a, result_words(String("predecessors"), ways_before(ways, n), 2, n))


def _tool_name(operation: Int) -> String:
    var names: List[String] = [
        "breadth_first_tree", "depth_first_tree", "reconstruct_path", "construct_dist_matrix", "csgraph_from_dense",
        "csgraph_to_dense", "csgraph_from_masked", "csgraph_masked_from_dense", "csgraph_to_masked",
        "maximum_bipartite_matching", "structural_rank", "yen",
    ]
    return names[operation - GRAPH_FN_BREADTH_TREE].copy()


# ---- THE ENTRY


def kdtree_answer(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """`_kdtree` for x_neighbors/kdtree_fn_entry.mojo, which checked the request: its RESULT, minted as `graph_fn_entry_v1`
    mints one, into the word at `result`."""
    var fields = List[ResultArray]()
    var given = fn_ints(aa)
    var own = List[Int](capacity=GRAPH_FN_ADDRESSES)
    for k in range(GRAPH_FN_ADDRESSES):  # small-loop(the request's twelve address words)
        own.append(given[unsafe_offset=k])
    own[GRAPH_FN_SINK] = Int(MutPointer(to=fields))
    _kdtree(operation, fn_ints(Int(own.unsafe_ptr())), fn_ints(pp), ff)
    _ = len(own)  # read through its address above
    fn_ints(result)[] = result_mint(-1, fields^)


def graph_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != GRAPH_FN_ADDRESSES or np != GRAPH_FN_INTS or nf != GRAPH_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: graph function entry: the request layout differs")
        if operation < 0 or operation >= GRAPH_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown graph function " + String(operation))
        var q = _IP(unsafe_from_address=pp)
        # the fields of the RESULT this entry mints (audit-p3-f7: the one mechanism of lanes F2a S10 / F3b SN2,
        # "entry_result": the entry's result word is a RESULT handle, 0 when the op keeps none). The ops append to
        # `fields` through request slot GRAPH_FN_SINK of this entry's own copy of the twelve address words (the
        # caller's words are borrowed and never written).
        var fields = List[ResultArray]()
        var own = List[Int](length=GRAPH_FN_ADDRESSES, fill=0)
        unsafe_memcpy(dest=_IP(unsafe_from_address=Int(own.unsafe_ptr())), src=_IP(unsafe_from_address=aa),
                      count=GRAPH_FN_ADDRESSES)
        own[GRAPH_FN_SINK] = Int(MutPointer(to=fields))
        var a = _IP(unsafe_from_address=Int(own.unsafe_ptr()))
        if operation == GRAPH_FN_CONNECTED_COMPONENTS:
            _connected_components(a, q)
        elif operation == GRAPH_FN_SNN:
            _snn(a, q, ff)
        elif operation <= GRAPH_FN_FP_RADIUS:
            _fingerprint(operation, a, q, ff)
        elif operation == GRAPH_FN_SPATIAL_NEIGHBORS:
            _spatial_neighbors(a, q, ff)
        elif operation == GRAPH_FN_SPATIAL_AUTOCORR:
            _spatial_autocorr(a, q)
        elif operation == GRAPH_FN_RIPLEY:
            _ripley(a, q, ff)
        elif operation == GRAPH_FN_NHOOD:
            _nhood(a, q)
        elif operation == GRAPH_FN_COOCCUR:
            _cooccur(a, q)
        elif operation == GRAPH_FN_REFINE:
            _refine(a, q)
        elif operation == GRAPH_FN_KNN_GRAPH:
            _knn_graph(a, q)
        elif operation == GRAPH_FN_KNEIGHBORS_GRAPH:
            _kneighbors_graph_fn(a, q, ff)
        elif operation == GRAPH_FN_LAPLACIAN:
            _laplacian(a, q)
        elif operation == GRAPH_FN_SHORTEST_PATH:
            _shortest_path(a, q)
        elif operation == GRAPH_FN_DIJKSTRA:
            _dijkstra(a, q, ff)
        elif operation == GRAPH_FN_MST:
            _minimum_spanning_tree(a, q)
        elif operation == GRAPH_FN_SSSPL:
            _single_source_shortest_path_length(a, q)
        elif operation == GRAPH_FN_RADIUS_NEIGHBORS_GRAPH:
            _radius_neighbors_graph_fn(a, q, ff)
        elif operation == GRAPH_FN_SORT_GRAPH:
            _sort_graph_by_row_values(a, q)
        elif operation == GRAPH_FN_BELLMAN_FORD or operation == GRAPH_FN_JOHNSON:
            _negative_paths(a, q, operation == GRAPH_FN_JOHNSON)
        elif operation == GRAPH_FN_FLOYD_WARSHALL:
            _floyd_warshall(a, q)
        elif operation == GRAPH_FN_BREADTH_FIRST or operation == GRAPH_FN_DEPTH_FIRST:
            _traversal(a, q, operation == GRAPH_FN_DEPTH_FIRST)
        elif operation == GRAPH_FN_CUTHILL_MCKEE:
            _reverse_cuthill_mckee(a, q)
        elif operation == GRAPH_FN_MAXIMUM_FLOW:
            _maximum_flow(a, q)
        elif operation == GRAPH_FN_BIPARTITE_MATCHING:
            _bipartite_matching(a, q)
        elif operation == GRAPH_FN_HALFSPACES:
            _spatial_growing(operation, a, q, ff)
        elif operation >= GRAPH_FN_SPHERICAL_VORONOI:
            if on_device(q[unsafe_offset=_HULL_DTYPE] | q[unsafe_offset=_HULL_DTYPE_SECOND]):
                _spatial_lent(operation, a, q, ff)
            else:
                _spatial_more(operation, a, q, ff)
        elif operation >= GRAPH_FN_BREADTH_TREE:
            _tools(operation, a, q, ff)
        elif operation >= GRAPH_FN_CONVEX_HULL:
            _spatial_growing(operation, a, q, ff)
        else:
            _neighbors_graph(a, q, ff)
        _ = len(own)  # read through `a` above
        var handle = 0
        if len(fields) > 0:
            handle = result_mint(-1, fields^)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


# ---- 10 nhood_enrichment with min_cell_count above 0 or normalization='conditional' (`_nhood` calls it; at the file's end, where it
#      moves no other line); the latter's sink holds conditional_ratio too


def _labels_home(address: Int, dtype: Int, n: Int, mut stay: GraphLent) raises -> _Labels:
    """`_encode` with the codes in host memory, wherever the labels are (a lent label is one 4-byte word)."""
    if on_device(dtype) and n > 0:
        var words = words_home[DType.int32](address, n)
        var labels = _encode(Int(words.unsafe_ptr()), dtype & _DTYPE_MASK, n, stay)
        _ = len(words)  # read through its address above
        return labels^
    return _encode(address, dtype, n, stay)


def _nhood_kept(a: _IP, q: _IP) raises:
    """nhood_enrichment with min_cell_count (lane w1379), as Squidpy's: the cells of a cluster of fewer cells leave the graph before
    anything is counted or permuted. The answer keeps every cluster's place: a cluster that left has counts of 0 and z-scores of NaN,
    whatever handle_nan says. The cells that stay are chosen on the host; the statistic is the column's one run over them.
    normalization='conditional': that run's conditional form, and conditional_ratio, the part of a cluster's cells that have a
    neighbour of the other, NaN for a cluster that left."""
    comptime who = "nhood_enrichment"
    var n = q[unsafe_offset=4]
    var g: _Graph
    if on_device(q[unsafe_offset=1]) and not _sparse(q[unsafe_offset=1]) and n > 0:
        xn_graph_square_check(n, q[unsafe_offset=5])
        var dense = words_home(a[unsafe_offset=1], n * n)
        g = _graph_dense(Int(dense.unsafe_ptr()), n, n)
        _ = len(dense)  # read through its address above
    else:
        g = _graph_of(a[unsafe_offset=1], q[unsafe_offset=1], n, q[unsafe_offset=5], who)
    if q[unsafe_offset=3] != n:
        raise Error("ValueError: " + who + ": the connectivities have " + String(n) + " cells but clusters has "
                    + String(q[unsafe_offset=3]) + " labels")
    var stay = GraphLent()
    var labels = _labels_home(a[unsafe_offset=0], q[unsafe_offset=0], n, stay)
    var k = labels.count
    var libs = _Labels()
    var split = a[unsafe_offset=2] != 0
    if split:
        if q[unsafe_offset=6] != n:
            raise Error("ValueError: " + who + ": libraries has " + String(q[unsafe_offset=6]) + " labels for " + String(n)
                        + " cells")
        libs = _labels_home(a[unsafe_offset=2], q[unsafe_offset=2], n, stay)
    if g.nnz < 1:
        raise Error("ValueError: " + who + ": the connectivities hold no edge")
    # the clusters that stay, and the cells' new places (-1: left)
    var sizes = List[Int](length=k, fill=0)
    for i in range(n):  # one pass over the codes: a sum by cluster
        sizes[Int(labels.codes[i])] += 1
    var place = List[Int](length=k, fill=-1)
    var clusters = List[Int]()
    for c in range(k):  # small-loop(the clusters)
        if sizes[c] >= q[unsafe_offset=8]:
            place[c] = len(clusters)
            clusters.append(c)
    var cells = List[Int32](length=max(n, 1), fill=Int32(-1))
    var codes = List[Int32](capacity=n)
    var libraries = List[Int32](capacity=n)
    var rows = List[Int](capacity=n)
    for i in range(n):  # one pass over the codes: each place follows the one before
        var c = place[Int(labels.codes[i])]
        if c >= 0:
            cells[i] = Int32(len(rows))
            rows.append(i)
            codes.append(Int32(c))
            if split:
                libraries.append(libs.codes[i])
    # the graph between them: each row's count, then its columns
    var m = len(rows)
    var nnz = g.nnz
    var starts = List[Int32](length=m + 1, fill=Int32(0))
    var bad = List[Int32](length=max(m, 1), fill=Int32(0))
    var old_start = _I32P(unsafe_from_address=g.indptr)
    var old_column = _I32P(unsafe_from_address=g.indices)
    var cell = _I32P(unsafe_from_address=Int(cells.unsafe_ptr()))
    var start = _I32P(unsafe_from_address=Int(starts.unsafe_ptr()))
    var fault = _I32P(unsafe_from_address=Int(bad.unsafe_ptr()))
    var row = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(rows.unsafe_ptr()))

    def count(u: Int) {imm old_start, imm old_column, imm cell, imm start, imm fault, imm row, imm n, imm nnz}:
        var at = row[unsafe_offset=u]
        var lo = Int(old_start[unsafe_offset=at])
        var hi = Int(old_start[unsafe_offset=at + 1])
        if lo < 0 or hi < lo or hi > nnz:
            fault[unsafe_offset=u] = Int32(1)
            return
        var some = 0
        for e in range(lo, hi):
            var j = Int(old_column[unsafe_offset=e])
            if j < 0 or j >= n:
                fault[unsafe_offset=u] = Int32(2)
                return
            some += 1 if cell[unsafe_offset=j] >= Int32(0) else 0
        start[unsafe_offset=u + 1] = Int32(some)

    host_items(count, m, nnz + m)
    for u in range(m):  # the rows' marks, and the starts: each follows the one before
        if bad[u] == Int32(1):
            raise Error("ValueError: nhood_enrichment: the connectivities' indptr is not a valid CSR row span at row " + String(rows[u]))
        if bad[u] == Int32(2):
            raise Error("ValueError: nhood_enrichment: row " + String(rows[u]) + " of the connectivities has a column index outside [0, n_cells)")
        starts[u + 1] += starts[u]
    var left = Int(starts[m])
    var columns = List[Int32](length=max(left, 1), fill=Int32(0))
    var column = _I32P(unsafe_from_address=Int(columns.unsafe_ptr()))

    def fill(u: Int) {imm old_start, imm old_column, imm cell, imm start, imm column, imm row}:
        var to = Int(start[unsafe_offset=u])
        var at = row[unsafe_offset=u]
        for e in range(Int(old_start[unsafe_offset=at]), Int(old_start[unsafe_offset=at + 1])):
            var j = cell[unsafe_offset=Int(old_column[unsafe_offset=e])]
            if j >= Int32(0):
                column[unsafe_offset=to] = j
                to += 1

    host_items(fill, m, nnz + m)
    _ = g^  # the graph, read through its addresses above
    var kept = len(clusters)
    var not_known = bitcast[DType.float32](UInt32(0x7FC00000))
    var unknown = not_known if q[unsafe_offset=9] == 0 else Float32(0)  # a kept pair's NaN: handle_nan decides
    var zscore = List[Float32](length=max(k * k, 1), fill=not_known)
    var counts = List[Int32](length=max(k * k, 1), fill=Int32(0))
    var conditional = q[unsafe_offset=7] == 2
    var ratio = List[Float32](length=max(k * k, 1) if conditional else 1, fill=not_known)
    var outcome = NhoodOutcome()
    if left > 0:
        outcome = spatial_nhood_run(_xn(a), NhoodRunRequest(Int(starts.unsafe_ptr()), Int(columns.unsafe_ptr()),
                                                            Int(codes.unsafe_ptr()), Int(libraries.unsafe_ptr()) if split else 0,
                                                            m, left, kept, q[unsafe_offset=10], q[unsafe_offset=11]), List[Int](),
                                    conditional)
    _ = len(codes)  # the request names these words
    _ = len(libraries)
    for x in range(kept):  # small-loop(the K x K result cells)
        for y in range(kept):
            var z = outcome.zscore[x * kept + y] if left > 0 else not_known
            zscore[clusters[x] * k + clusters[y]] = z if z == z else unknown
            if left > 0:
                counts[clusters[x] * k + clusters[y]] = outcome.count[x * kept + y]
            if conditional:
                var near = Float32(outcome.count[(kept + x) * kept + y]) if left > 0 else Float32(0)
                ratio[clusters[x] * k + clusters[y]] = near / Float32(sizes[clusters[x]])
    _ = stay^
    _keep_f32(a, "zscore", Int(zscore.unsafe_ptr()), k, k)
    _keep(a, "count", MEMBER_I32, 2, k, k, _copied(Int(counts.unsafe_ptr()), k * k, 4))
    if conditional:
        _keep_f32(a, "conditional_ratio", Int(ratio.unsafe_ptr()), k, k)
    _ = len(zscore)
    _ = len(counts)
    _ = len(ratio)
    _ = len(cells) + len(starts) + len(rows) + len(columns)  # read through their addresses by the two passes and the run
