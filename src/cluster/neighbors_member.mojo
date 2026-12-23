# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KNeighborsClassifier and KNeighborsRegressor as MEMBERS
(core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `neighbors_member_v2`, published by each image that publishes the
neighbors operations table (core/neighbors_entry_table.mojo): the base
binding `_mojolearn` (the device column) and `_mojolearn_core_host` (the CPU
column), beside that table. It runs the family's existing typed k-NN RUN
(neighbors/neighbors_knn_run.mojo `knn_classify_run` / `knn_regress_run`,
core/neighbors_entry_table.mojo `nb_index_prepare_call` /
`nb_index_release_call`) through the ONE route slot it reads: `entry` = the
neighbors operations entry of the image the route resolved to
(`route.vendor` 0: the CPU column, no resident index; otherwise the device
column, whose resident copy of the index is minted at the state's first
query and reused by every later one, as the estimator's own door does). No
kernel is touched.

Lane mf-member8 (2026-11-23): NearestNeighbors (kind 2) and RadiusNeighbors
(kind 3; merged into kind 2 by lane w520-s2, plan P10, and refused at NEW
since) are FIT + EXPORT members (no predict: their kneighbors / radius
graphs are not member operations). Their fit is the estimator's own: the
fitted points ARE X (bindings/neighbors_knn_native_door.mojo `_nn_fit`: the
metric input check, nothing else; providers/python/radius_public_lifecycle_
pyapi_door.mojo `radius_fit`: X admitted finite by the caller, nothing else),
borrowed as the k-NN kinds borrow it; `y` is not read (scikit-learn's
`fit(X, y=None)` ignores it). One block, the points. A caller that fits one
as a final estimator (RFE with no elimination round, scikit-learn's
`_fit` with n_features_to_select >= n_features) PACKs `_index`,
`n_samples_fit_`, `n_features_in_` as the estimator's own fit writes them.

MEMBER_OP_NEW parameters (Float64 words, count 6): [0] kind (0
KNeighborsClassifier, 1 KNeighborsRegressor, 2 NearestNeighbors (3, the
merged RadiusNeighbors, is refused); kind 2 reads only [2], -1 for no metric
input check;
4 RadiusNeighborsClassifier and 5 RadiusNeighborsRegressor, THE DOOR ROUTE
only, lane L4f: NB_KIND_RADIUS_* below the imports; 6 IVFIndex's resident
index, THE IVF KIND, lane IVF: core/neighbors_ivf_words.mojo and the section
of that name below),
[1] n_neighbors, [2] metric
code (the brute-force distance codes of neighbors/neighbors_knn_run.mojo:
0 sqeuclidean, 1 euclidean, 2 cosine, 3 manhattan, 6 inner_product,
7 chebyshev, 8 canberra, 9 minkowski, 10 correlation, 14 braycurtis,
15 jensenshannon), [3] metric argument (Minkowski's p; 2.0 otherwise),
[4] weights (0 uniform, 1 distance), [5] query_tile.

Views (all host, dense row-major; a device-home view, a column index and a
sample weight are refused in words): X float32 rows x features. A host int32
/ int64 ROW INDEX (MEMBER_CAN_ROW_INDEX, the k-NN kinds; lane
vdf-scope-cluster2a) selects the fold's rows of X and y: on the device column
inside a resident scope with X pinned (MEMBER_CAN_SCOPE) X stays resident once
per search and the fit's index and the queries are the fold's rows gathered
on the device (THE FOLD INDEX, NB_OP_INDEX_PREPARE_FOLD; THE FOLD QUERIES,
the resident entries' NbFold); otherwise the rows are gathered on the host
once per call. y's rows are gathered into the slot either way.
Classifier: y = class CODES 0 .. classes-1 as one int32 column
(`MEMBER_I32`), `call.classes` the class count at fit / import; predict
writes int32 codes (rows x 1); predict_proba writes float32 rows x classes
(a class absent from the fitted rows has probability 0). Regressor: y one
float32 column; predict writes float32 rows x 1. THE 2-D y (lane w3f3-k,
MEMBER_CAN_MULTI_OUTPUT, core/member_abi.mojo layout 4), as the estimators'
own multi-output fit and predict (scikit-learn's KNeighbors* take a 2-D y):
y rows x outputs (the classifier's codes per output, `call.class_counts`
each output's count); predict writes rows x outputs, predict_proba rows x
the counts' sum (each output's columns in turn); the same RUN calls with
`outputs` target columns. The caller's UNPACK admits X and y (finite,
shapes) as for every member; the member tests no word again. OUTPUTS with
no state answers from the NEW words: predict_proba `call.classes` columns
(the classifier), predict `max(1, y.cols)`; `out_dtype` int32 for the
classifier's predict, float32 otherwise. MEMBER_CAN_TEST_ROWS is clear (no
finite test in the RUN). Score is not
published: the caller predicts and runs its own metric.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
`MEMBER_BLOCK_FAMILY` (64) float32 rows x features, the fitted points;
`MEMBER_BLOCK_FAMILY + 1` (65) outputs x rows, the targets (int32 codes for
the classifier, float32 for the regressor; one row per output). An import
needs both; `MEMBER_IMPORT_DONE` reads `call.classes` for a one-output
classifier, `call.class_counts` (one count per output) for several, or
without them the walk's last block, NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT.

The fitted state (the class set present in the targets, the resident index
handle, the per-state query buffers) is OWNED here, in a process-wide store
of fixed chunks (the core/linear_member.mojo form): a slot never moves once
minted; the store's lock covers only mint, free and the handle lookup.

LIFETIME: a fit BORROWS the caller's X and y views, exactly as the
estimator's own fit borrows the user's array (k-NN is a lazy learner: the
fitted points ARE X). The caller keeps the words of X and y alive and
unchanged until this state's next fit, import or free; no copy is made per
fit (a copy per fit is a copy per fold inside cross-validation), but for a
y of several outputs: the RUN reads `outputs` contiguous target columns
(POLICY 6 of neighbors/estimator.mojo), so that fit copies y once into the
slot in that layout (the estimator's own fit makes the same transpose). The first
MEMBER_OP_EXPORT of a block copies that block once into the slot, and the
state reads the slot's copy from then on, so an exported view lives until
the state's next fit, import or free whatever the caller does with X. An
import copies its blocks in. Parallel: the
class-presence scan of the codes and the probability scatter split their
rows across the host's cores; the search and vote are the device or host
entry's.

THE DOOR ROUTE (lane L4c, wave 6; `NB_ROUTE_DOOR` and its companions below the
imports): the public KNeighborsClassifier / KNeighborsRegressor request form,
moved here from their door (bindings/neighbors_knn_native_door.mojo) so the
public classes run on this member with the same entry calls: the raw labels in
the caller's column layout and the entry's own class set (no presence pass, no
second transposed copy of y), this call's words read per query as the door
read its fields, the deferred finite tests where the door's entries made them,
the fold queries of a DeviceRows X on the device, the door's refusals with the
estimator's class name, the query tile in `call.value`; and THE SHARED INDEX
(`_door_handle`): one resident device index per state, minted once, read by
predict and by `kneighbors` alike. The family queries (audit lane L4e):
kneighbors and the two radius passes, on every door-route kind (the points
kinds of NearestNeighbors and RadiusNeighbors included).
"""
from std.memory import unsafe_memcpy
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_same
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_I32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_MULTI_OUTPUT,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_abi import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_GIL_FREE, MEMBER_IGNORES_Y
from core.member_abi import MEMBER_OP_TRANSFORM, MEMBER_CAN_TRANSFORM  # lane w743: the neighbour transformers
from core.member_families import MEMBER_FAMILY_NEIGHBORS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from neighbors.neighbors_entry_table import nb_index_prepare_call, nb_index_release_call
# Lane vdf-scope-cluster2a (2026-11-24): THE FOLD INDEX and THE FOLD QUERIES.
from neighbors.neighbors_entry_table import nb_index_prepare_fold_call, nb_fold_ready_call, NbFold
from neighbors.neighbors_entry_table import NB_FOLD_TEST_NONE, NB_FOLD_TEST_COSINE, NB_FOLD_TEST_JS
from core.member_abi import (
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE, MEMBER_I64, MEMBER_HOME_DEVICE,
)
from core.member_abi import MEMBER_NONE  # audit adapter-split-key: a one-output fit's n_classes_per_output_
from core.host_parallel import host_widen_index_i64
from core.admitted_rows_gather import admitted_gather_rows_f32, ARG_OUT_OF_RANGE
from cluster.kmeans_fold_transport import kmeans_fold_store_ref
from core.arena_cache_run import arena_scope_store_put, arena_cache_put, arena_cache_free
from core.shared_slot import shared_slot_unlock, shared_slot_wait_lock
from core.member_store import MemberStore, MEMBER_STORE_GONE
# The resident mint's lock order (lane AUDIT-P3-M-NBR, `_resident_handle`): the device-work lock before `mint_lock`.
from core.device_work_lock import DeviceWorkHold, device_work_at
# RadiusNeighborsRegressor's predict notice (lane AUDIT-P3-M-NBR; MEMBER_NOTICE_RADIUS_NAN is the SHARED NEED of
# ~/mojolearn-evidence/briefs-20261206/audit-p3-m-nbr-RESULT.md, added to core/member_notices.mojo by the wiring).
from core.member_abi import MEMBER_BLOCK_NOTICES, MEMBER_CAN_NOTICES, MEMBER_F64
from core.member_notices import MEMBER_NOTICE_WORDS, MEMBER_NOTICE_RADIUS_NAN
from core.member_notices import MEMBER_NOTICE_RADIUS_OUTLIER, member_notice_add  # lane doors-meta D4
from std.atomic import Atomic, Ordering
from neighbors.neighbors_knn_run import (
    KnnDistWords, KnnQueryRequest, KnnQueryOutcome, knn_classify_run, knn_regress_run,
    knn_check_metric_input, knn_check_width, knn_refuse_metric_status, KNN_DIST_COSINE, KNN_DIST_JS,
)
# THE DOOR ROUTE (lane L4c, wave 6): the public estimators' own request form.
from core.member_abi import MEMBER_X_UNTESTED, MEMBER_HOME_HOST, MEMBER_FIT_OPTIONS
from core.admitted_refusals import admitted_finite_refuse, door_rows_refuse
from core.cluster_member_words import member_words_take_text
from neighbors.neighbors_native_driver import XnDriver
from neighbors.neighbors_knn_run import knn_vote_classify_run, knn_vote_regress_run
from neighbors.fp_run import KNN_DIST_FP_TANIMOTO, FpRows, fp_knn_metric_word, fp_knn_fitted_run
# THE DOOR ROUTE's family queries (audit lane L4e, wave 6): kneighbors and the radius passes.
from core.member_abi import MEMBER_FAMILY_QUERY
from neighbors.neighbors_knn_run import knn_search_run, knn_rbc_search_run
# THE MEMBER FORM's queries (lane M-NBR, pass 3): the ball cover's metric codes and the query checks of the
# public kneighbors / radius_neighbors (moved typed Mojo, core/parallel_neighbor_worker_run.mojo).
from neighbors.neighbors_knn_run import (
    KNN_DIST_L2_SQRT_EXPANDED, KNN_DIST_L2_SQRT_UNEXPANDED, KNN_DIST_L1, KNN_DIST_LINF, KNN_DIST_LP,
)
from parallel.parallel_neighbor_worker_run import (
    neighbor_features_admit, neighbor_k_admit, neighbor_filled_admit, neighbor_radius_admit, neighbor_sort_admit,
)
from neighbors.neighbors_knn_run import knn_rbc_metric_resolve
from neighbors.radius_vote import radius_compact_count_run, radius_compact_run, rn_most_frequent_code
from core.member_schema_text import schema_float_repr
from std.math import isfinite
# lane w749a: THE TREE ROUTE (algorithm='kd_tree' / 'ball_tree'; 'auto' by the entry's cost rule): the one
# neighbour-search entry of the algorithm word (cluster/neighbor_search.mojo)
from core.host_finite_scan import host_all_finite_f32
from cluster.neighbor_search import (
    NeighborSearch, NEIGHBOR_EXEC_WORDS, neighbor_auto_kind, neighbor_search_drop,
    neighbor_leaf_export, neighbor_leaf_import,
    neighbor_auto_takes_tree, neighbor_tree_build, neighbor_tree_knn, neighbor_tree_radius,
)
from cluster.neighbor_words import (
    NEIGHBOR_ALGORITHM_AUTO, NEIGHBOR_ALGORITHM_BALL_TREE, NEIGHBOR_ALGORITHM_BRUTE, NEIGHBOR_ALGORITHM_KD_TREE,
    neighbor_algorithm_refuse, neighbor_tree_serves,
)
# THE INDEX STAMP's radius scan (lane LEFT, wave 6): NB_QUERY_INDEX_SCAN.
from neighbors.neighbors_knn_run import knn_finite_status
from neighbors.radius_run import RadiusRequest, radius_count_run, radius_fill_run, radius_sort_run
from neighbors.radius_run import row_values_sort_run  # lane w530-t16: the segmented row sort's one entry
from neighbors.radius_run import radius_widen_run
from neighbors.fp_run import fp_query_admit_run, fp_radius_count_into, fp_radius_emit_from
# lane parity-large-a: the member form's fingerprint metrics (fit admission, radius request check, offsets' size)
from neighbors.fp_run import fp_admit_run, fp_shape_check, fp_radius_request_check, fp_radius_cells
from x_neighbors.fp_cells import FP_MINMAX
# The radius estimators' vote (lane L4f, wave 6): NB_QUERY_RADIUS_VOTE.
from neighbors.radius_vote import RnVoteRequest, nb_radius_classify_call, nb_radius_regress_call
# THE IVF KIND (lane IVF, wave 6): `IVFIndex`'s resident index, owned by a state of this member.
from neighbors.neighbors_ivf_words import (
    NB_KIND_IVF, NB_QUERY_IVF_SEARCH, NB_QUERY_IVF_EXPORT, NB_IVF_BUILD, NB_IVF_FIT_WORDS, NB_IVF_SEARCH_WORDS,
)
from ivf.ivf_entry_table import IvfEntryKey, IvfIndexSpans, IvfIndexWords
from ivf.ivf_query_run import (
    IVF_NO_HANDLE, IvfBuildRequest, IvfSearchRequest, ivf_build_run, ivf_export_run, ivf_prepare_run,
    ivf_release_run, ivf_search_run,
)
# THE INDEX KINDS' MEMBER FORM (lane M-NBR, pass 3): IVFIndex (kind 6) and the four ANN indexes (kinds 7 to 10) made
# through the C library own their fitted arrays (cluster/ann_member_form.mojo), over the tables of the route's `third`.
from cluster.ann_member_form import (
    AnnFitted, ANN_FITTED_IVF, ann_member_owner, ann_member_fit, ann_member_search, ann_member_export,
    ann_member_release, ivf_member_fit, ivf_member_search, ivf_member_extend, ann_member_walk, ann_member_import,
    ann_member_set_candidates, ANN_BLOCK_CANDIDATES,  # audit w540-p4a: n_candidates_ of a search over devices
)
from core.member_abi import MEMBER_OP_PARTIAL_FIT, MEMBER_CAN_PARTIAL_FIT, MEMBER_BLOCK_SCALARS
# parity-main G05: an ANN search's filter (`_ann_search_flags`), one byte per indexed row as the door took it
from core.member_abi import MEMBER_U8
# lane doors-data D5: the fingerprint word dtypes the member form reads, and the capability that has the C entry take
# them by pointer (core/member_abi.mojo MEMBER_X_FP_WORDS)
from core.member_abi import MEMBER_I8, MEMBER_BOOL, MEMBER_I16, MEMBER_U16, MEMBER_U32, MEMBER_U64, MEMBER_X_FP_WORDS
from core.member_convert import member_convert
from cluster.neighbors_ann_query_run import ann_mask_refusal
# lane w709: metric_params, the rows of a state in its metric's space (`_space_fit`, `_space_rows`)
from neighbors.metric_space import (
    MetricSpace, metric_space_take, metric_space_build, metric_space_overflow, MSPACE_TAIL, MSPACE_FORM_NONE,
    MSPACE_FORM_MISSING_V, MSPACE_FORM_MISSING_VI, MSPACE_FORM_W, MSPACE_FORM_VI,
)
from neighbors.metric_params_schema import metric_params_packed
from neighbors.neighbors_entry_table import nb_metric_space_call
comptime _ANN_FILTER_DTYPE = MEMBER_U8

comptime _CHUNK = 256
# ---------------------------------------------------------------- THE DOOR ROUTE
# (lane L4c, wave 6; audit lane L4e, wave 6: the route's selector is the SHARED `MEMBER_FIT_OPTIONS` bit in its
# documented meaning, `call.params` holds this kind's option words for the one call, and the route's own bits
# are THE FAMILY WORD below, one of those option words: no `call.flags` value is taken from the shared word.
# Before L4e the four bits sat at 2^59 .. 2^62 of `call.flags`, the shared values reserved to lanes 5 to 8,
# which a later shared MEMBER_* flag sent by a meta caller to every member could have set.)
#: MEMBER_OP_FIT / MEMBER_OP_PREDICT / MEMBER_OP_PREDICT_PROBA / MEMBER_OP_EXPORT of the k-NN kinds 0 and 1:
#: THE PUBLIC DOOR'S REQUEST FORM, moved here from bindings/neighbors_knn_native_door.mojo (`_classify_on`,
#: `_reg_predict_on`, `knn_query_unpack`, `_resident_handle`, `knn_query_refuse`). FIT: `x` the borrowed
#: float32 points (the estimator's `_index`), `y` the borrowed targets IN THE RUN'S COLUMN LAYOUT, outputs x
#: rows (the estimator's `_y_cols`: the classifier's RAW int32 labels, any values, the regressor's float32
#: targets): no copy, no transpose, no class-code presence scan, no class count read (the vote's class set
#: is the entry's own `getUniquelabels`, POLICY 7); the caller ran the fit's checks (the metric input check
#: with the estimator's name), so the member runs none; `call.params` holds TWO words: THE FAMILY WORD, then the
#: handle of the model's previous door-route state still held (0: none; THE INDEX STAMP below). A query:
#: `call.params` holds seven words: THIS call's six in the NEW layout (the estimator's `n_neighbors`, metric,
#: metric argument, weights, `query_tile` as its door read them per call), then THE FAMILY WORD; the
#: classifier's `call.class_counts` the address of `call.classes` Int words (each output's class count, as
#: the door counted `_classes_list` per call: at most the fitted outputs, and the entry votes on that many, as
#: it did for the door) and `call.y` the call's own class-set buffer (int32, at least max(1, the counts' sum)
#: words: the door's per-call `uniq`, which the entry writes and the caller's POLICY 7 check reads; the state
#: keeps no class set, so two calls share no buffer); the caller ran the query checks
#: (metric input, width, k) with the estimator's name; MEMBER_X_UNTESTED: the queries' finite test behind the
#: resident entry's upload (device column) or one host scan (CPU column); the device index is minted at the
#: state's first query with its finite test (the door's `_resident_handle`), once per state; refusals in the
#: door's order and words with the estimator's name (NEW words [6..]); `call.value` receives the entry's word
#: (the query tile that ran: `used_query_tile_`). predict_proba: `dst` rows x (the counts' sum) holds the
#: entry's per-output blocks as the door's flat buffer did (output after output, rows x count each).
comptime NB_ROUTE_DOOR = MEMBER_FIT_OPTIONS
#: THE FAMILY WORD's bits (a Float64 option word holding a small integer; read by this member only).
# TOMBSTONE (lane LEFT, wave 6): NB_SCAN_INDEX (bit 2 of THE FAMILY WORD: "the fitted index's host finite scan is
# due", decided per query by the door's record `knn_index_scan_due` / `knn_index_scan_done`, the model's
# `_resident_holder["index_finite"]` keyed on the index's address and shape, and `call.out_cols` 1 back when the
# scan passed) deleted: THE INDEX STAMP is the state's own word (`index_scanned`, below), which the member reads and
# writes itself. Bit 2 is not reused. Recoverable at 7b534421fe.
#: THE INDEX STAMP (lane LEFT, wave 6; moved from the door's record above): a door-route state's `index_scanned`
#: is True once its fitted index passed the host finite scan. The scans that read it: a query on the CPU column and
#: every ball-cover kneighbors (PREDICT / PREDICT_PROBA / NB_QUERY_KNEIGHBORS: the scan inside the entry's RUN,
#: with the GIL released, where the door ran it), and a k-NN estimator's or NearestNeighbors' radius query
#: (NB_QUERY_INDEX_SCAN, with the GIL held, where the door ran it). Each scans only while the stamp is False and
#: sets it the moment the scan passed (before any later refusal of the same call, as the door recorded it); a
#: query that finds it set pays one slot read. Lifetime: the stamp goes with the state, i.e. with the index the
#: state borrows: a refit, a replaced `_index`, a setstate, a META pack and a release drop the state, and a new
#: state starts unstamped. A new state made on a miss while the model's previous door-route state is still held
#: (a device move to another table, a replaced `_y_cols`, a radius estimator switching between its vote's kind and
#: its kneighbors' kind) takes the previous state's stamp when that state borrowed the same index address, rows
#: and features: exactly the door's key (address, shape), so an index edited in place keeps its stamp as before.
#: The previous state is named by the door-form FIT's second option word (its handle; 0 none). THE FOLD QUERIES of a DeviceRows X the resident entry gathers on the
#: device (the door's `_knn_fold`): `x` MEMBER_HOME_DEVICE with `data` the base store id, `rows` the base's
#: rows, `cols` the features; `row_index` MEMBER_HOME_DEVICE with `data` the fold's int64 row-number store id
#: and `rows` the fold's rows. Refused in `door_rows_refuse`'s words.
comptime NB_QUERY_FOLD = 4
#: NB_ROUTE_FP, at FIT: THE FINGERPRINT ROUTE (moved from bindings/neighbors_fp_knn_door.mojo `knn_fp_classify` /
#: `knn_fp_regress`, lane chem-graph-2). FIT: `x` the estimator's `_fp_index` words as its fit admitted them
#: (`data` their address, `rows` the fitted rows, `cols` the width: packed bytes for Tanimoto, float32 features
#: for MinMax; no dtype is read), NEW word [2] the fingerprint metric code (neighbors/fp_run.mojo
#: KNN_DIST_FP_*); the fit's MinMax count check was the caller's (`knn_fp_fit`). A query: `x` the query rows in
#: the same form (the caller admitted them and checked their width and k), the neighbours from the
#: fingerprint search (`fp_knn_fitted_run` over `route.second`, the x_neighbors entry), the vote the
#: neighbors table's on given neighbours (`knn_vote_*_run` over `route.entry`). No resident copy (the door
#: uploads the rows per query); `call.value` is -1 (the door reports no query tile). A state fitted on it is
#: queried on it (its queries carry no fingerprint bit).
comptime NB_ROUTE_FP = 1
# TOMBSTONE (audit lane L4e, wave 6): NEIGHBORS_BLOCK_INDEX (MEMBER_BLOCK_FAMILY + 2, the export of the
# state's resident handle for the door's kneighbors) deleted: THE SHARED INDEX is read inside the state by
# predict and NB_QUERY_KNEIGHBORS alike (`_door_handle`). Block ids 66 and 67 are not reused.
# TOMBSTONE (audit lane L4e, wave 6): NEIGHBORS_BLOCK_UNIQ (MEMBER_BLOCK_FAMILY + 3, the last classifier query's
# class set kept in the state and exported for POLICY 7) deleted: the state's one buffer was written by every
# query with the GIL released, so two threads querying one model shared it (and its regrowth freed a buffer a
# running entry wrote); the class set is the caller's per-call `call.y` again, as the door's `uniq` was.
#: THE DOOR ROUTE's FAMILY QUERIES (audit lane L4e, wave 6): MEMBER_OP_PREDICT with NB_ROUTE_DOOR and the shared
#: MEMBER_FAMILY_QUERY, `call.block` naming the query, on any door-route state (kinds 0 to 3: the k-NN
#: estimators' own state, NearestNeighbors 2, RadiusNeighbors 3). Seven option words as a query's: [kind
#: (unread), the query's first word, metric, metric argument, the query's fifth word, query_tile, THE FAMILY
#: WORD]; the caller ran the public checks (k, width, radius, the metric input) with the estimator's name and
#: allocated every output the public call returns; the member allocates only the passes' temporaries the
#: door made and never returned.
#: NB_QUERY_KNEIGHBORS (moved from bindings/parallel_neighbor_worker_door.mojo `neighbor_kneighbors`' RUN with
#: `knn_query_unpack`, the resident handle and `knn_query_refuse`, and from bindings/neighbors_fp_knn_door.mojo
#: `knn_fp_kneighbors`' RUN): words [1] k, [2] / [3] the metric words (the ball cover's under NB_KN_RBC), [4]
#: the weights word (unread by the search), [5] query_tile; `x` the queries (dense float32 host; a fingerprint
#: state's rows in their own form), `dst` the n_queries x k float32 distances, `y` the ids: int32 words
#: n_queries x k (the ball cover's int32, the neighbors table's uint32 words, the door's arrays), a fingerprint
#: state's int64 ids (the door's `wide`; the int32 ids are the member's temporary, widened as the door did);
#: MEMBER_X_UNTESTED: the queries' finite test behind the resident upload (device) or one host scan (CPU, RBC);
#: THE INDEX STAMP: the fitted index's host scan while it is unset (CPU column, RBC);
#: the device column's search reads THE SHARED INDEX (`_door_handle`); refusals in `knn_query_refuse`'s order;
#: `call.value` the entry's word (query tile or the ball cover's candidate count; -1 after a fingerprint search).
comptime NB_QUERY_KNEIGHBORS = 1
#: NB_QUERY_RADIUS_COUNT / NB_QUERY_RADIUS_FILL (moved from bindings/parallel_neighbor_worker_door.mojo
#: `radius_query_csr`' two RUN stages and bindings/neighbors_fp_radius_door.mojo `_fp_radius_triple`'s, with the
#: caller's allocation between them as before): words [1] the radius, [2] / [3] the ball cover's metric words,
#: [4] FILL: the edge count COUNT returned; `x` the queries (NB_RADIUS_SELF: the fitted rows themselves, `x`
#: their view), `y` the int32 row starts (n_queries + 1 words: COUNT writes them, FILL reads them). COUNT:
#: `call.value` receives the edge count; MEMBER_X_UNTESTED: the queries' finite word from the count pass's
#: upload (device), refused in `admitted_finite_refuse`'s words. FILL: `dst` the int64 ids, `weights` the
#: float32 distances (1 x max(edges, 1) each; NB_RADIUS_SORT: each row by ascending distance, the x_neighbors
#: row sort over `call.route.second`, which the caller sets for this call). A fingerprint state: `column_index`
#: the caller's per-cell offsets (int32, neighbors/fp_run.mojo `fp_radius_cells` words; COUNT writes, FILL
#: reads: the plan the door kept between its two passes), its x_neighbors entry `route.second`.
comptime NB_QUERY_RADIUS_COUNT = 2
comptime NB_QUERY_RADIUS_FILL = 3
#: NB_QUERY_RADIUS_VOTE (lane L4f, wave 6; moved from bindings/radius_estimators_door.mojo `_rn_classify` /
#: `_rn_regress`' RUN: the request and the one NB_OP_RADIUS_CLASSIFY / NB_OP_RADIUS_REGRESS entry call): the
#: radius estimators' vote over the CSR their COUNT / FILL just wrote, on a door-route state of kind 4
#: (RadiusNeighborsClassifier: its targets are the fit's class INDEX codes `_y_codes`, outputs x rows int32) or
#: 5 (RadiusNeighborsRegressor: `_y_cols`, outputs x rows float32). Words [1] the edge count; THE FAMILY WORD:
#: NB_RADIUS_SELF (X=None: each query row leaves itself out), NB_VOTE_PROBA (predict_proba), NB_VOTE_WEIGHTED
#: (weights='distance'), NB_VOTE_OUTLIER (an outlier label is set). Operands: `x` the int32 row starts (1 x
#: n_queries + 1), `y` the int64 ids and `weights` the float32 distances (1 x max(edges, 1) each), `dst` the
#: per-row results (the classifier's int32 labels max(n_queries, 1) x outputs; the regressor's float32
#: n_queries x outputs), `column_index` the int32 per-row neighbour counts (1 x max(n_queries, 1)); the
#: classifier only: `row_index` its float32 probability blocks (1 x max(n_queries * the counts' sum, 1), the
#: door's buffer, passed on predict too as the door passed it), `call.classes` the outputs it votes on (at
#: most the fitted outputs, as the door counted `_classes_list`) and `call.class_counts` the address of
#: 2 * outputs + 2 Int words: each output's class count, each output's outlier class column (-1: none), then
#: the addresses of the int32 class values (`_class_values`) and outlier values (`_outlier_values`). The
#: entry's host or device column runs the vote; the GIL is the caller's to release.
comptime NB_QUERY_RADIUS_VOTE = 4
#: NB_QUERY_INDEX_SCAN (lane LEFT, wave 6; moved from bindings/radius_estimators_door.mojo `_csr`, the radius query
#: of a k-NN estimator or NearestNeighbors): THE INDEX STAMP's scan for that query: while the stamp is unset, one
#: parallel host scan of the fitted index (`knn_finite_status` over the rows x features words the state borrows,
#: the door's `index.shape[0] * index.shape[1]`), refused in `admitted_finite_refuse`'s words with the estimator's
#: name, then the stamp; nothing when it is set. Seven option words as every family query (only THE FAMILY WORD is
#: read; it holds no bit here); no operand. The caller keeps the GIL held around it (the door scanned with it
#: held). Block codes 5 and 6 are THE IVF KIND's (core/neighbors_ivf_words.mojo).
comptime NB_QUERY_INDEX_SCAN = 7
#: THE MEMBER FORM's family queries (lane M-NBR, pass 3; `_member_family`): on a state fitted through the member's own
#: fit (the C library), MEMBER_OP_PREDICT + MEMBER_FAMILY_QUERY with `call.block`: NB_QUERY_KNEIGHBORS (1, as the
#: door's code: the schema's kneighbors query), NB_QUERY_RADIUS_NEIGHBORS (`radius_neighbors`, a RESULT) and
#: NB_QUERY_RADIUS_GRAPH (`radius_neighbors_graph`, a RESULT). 8 and 9: after the highest code (7, above).
comptime NB_QUERY_RADIUS_NEIGHBORS = 8
comptime NB_QUERY_RADIUS_GRAPH = 9
#: w520-s2 (scikit-learn alignment): `kneighbors_graph(X, n_neighbors=None, mode='connectivity')` of the k-NN kinds'
#: member form (`_member_kneighbors_graph`), a RESULT in the radius graph's three blocks (CSR starts, int32 columns,
#: float32 data). 10: after the highest code (9, above).
comptime NB_QUERY_KNEIGHBORS_GRAPH = 10
#: THE FAMILY WORD's bits of the family queries.
comptime NB_KN_RBC = 8
comptime NB_RADIUS_SELF = 16
comptime NB_RADIUS_SORT = 32
comptime NB_VOTE_PROBA = 64
comptime NB_VOTE_WEIGHTED = 128
comptime NB_VOTE_OUTLIER = 256
#: The radius estimators' kinds (lane L4f, wave 6): door-route states only (their public fit keeps its label
#: steps; the state is made at the first query, borrowing `_index` and the targets above). A META fit of either
#: kind is refused: no meta caller reaches them (their classes carry no `_mojolearn_member` mark).
comptime NB_KIND_RADIUS_CLASSIFIER = 4
comptime NB_KIND_RADIUS_REGRESSOR = 5
#: THE ANN KINDS (lane M-NBR, pass 3; C_LIBRARY_PASS3_SPEC.md 5.1 "NEIGHBORS (11) new kinds"): IVFPQIndex 7,
#: IVFSQIndex 8, IVFRaBitQIndex 9, CagraIndex 10 (after IVFIndex's 6), the member form only (cluster/ann_member_form.mojo;
#: their Python doors keep their own state). NEW: ten words, [0] the kind, [1 ..] the constructor's words in
#: core/schema/ann.json's layout (kind - 7 is the x_ann search kind, ANN_SEARCH_*).
comptime NB_KIND_ANN_PQ = 7
comptime NB_KIND_ANN_SQ = 8
comptime NB_KIND_ANN_RABITQ = 9
comptime NB_KIND_ANN_CAGRA = 10
comptime NB_ANN_WORDS = 10
#: THE NEIGHBOUR TRANSFORMERS (lane w743, 2026-12-23): KNeighborsTransformer and RadiusNeighborsTransformer, a state of
#: NearestNeighbors (kind 2 in the slot: its fit, queries, export and import) whose NEW word [4] is the graph's mode (0
#: 'connectivity', 1 'distance') and which answers TRANSFORM: the graph query of its class with the constructor's
#: values (`_member_graph_transform`), in the graph's own RESULT blocks.
comptime NB_KIND_KNN_TRANSFORMER = 11
comptime NB_KIND_RADIUS_TRANSFORMER = 12
#: The scope cache's family prefix of the k-NN folds (on model selection's fold store, the KMeans fold store's
#: transport entry: core/kmeans_fold_transport.mojo).
comptime NB_FOLD_PREFIX = "neighbors_fold"
comptime _INDEX_SPAN = 16777216
comptime NEIGHBORS_BLOCK_POINTS = MEMBER_BLOCK_FAMILY
comptime NEIGHBORS_BLOCK_TARGETS = MEMBER_BLOCK_FAMILY + 1
#: THE MEMBER FORM's export blocks (lane M-NBR; by name only, after the tombstoned 66 and 67, which are not reused):
#: the last query's reports `used_query_tile_` (68) and `n_candidate_distances_` (69), each a 1 x 1 int64 block
#: (refused in Python's words before any query and when Python's value is None), and the radius RESULT's three
#: arrays (70 row starts int32, 71 ids int64 / the graph's int32 indices, 72 float32 distances / graph data, each
#: 1 x count), read right after the query that made them (core/member_host_door.mojo `member_host_call`).
comptime NEIGHBORS_BLOCK_REPORT_TILE = MEMBER_BLOCK_FAMILY + 4
comptime NEIGHBORS_BLOCK_REPORT_CANDIDATES = MEMBER_BLOCK_FAMILY + 5
#: `execution_` (90; lane w749a, by name only): 1 x 3 int32, cluster/neighbor_search.mojo NEIGHBOR_EXEC_* (whether the
#: last search ran on the device asked for, what answered it: 0 brute force, 1 the ball cover, 2 the KD tree, 3 the
#: ball tree, and a tree's route). The k-NN and radius kinds' member form; refused before any search.
comptime NEIGHBORS_BLOCK_EXECUTION = MEMBER_BLOCK_FAMILY + 26
comptime NEIGHBORS_BLOCK_CSR_STARTS = MEMBER_BLOCK_FAMILY + 6
comptime NEIGHBORS_BLOCK_CSR_IDS = MEMBER_BLOCK_FAMILY + 7
comptime NEIGHBORS_BLOCK_CSR_DATA = MEMBER_BLOCK_FAMILY + 8
#: `n_samples_fit_` (73), 1 x 1 int64 (lane M-NBR; by name only).
comptime NEIGHBORS_BLOCK_ROWS = MEMBER_BLOCK_FAMILY + 9
#: `effective_metric_` (74) of the radius estimators' member form (lane AUDIT-P3-M-NBR; by name only): 1 x 1 int32,
#: the index of scikit-learn's value in core/schema/neighbors.json's text_codes (`_EFFECTIVE_*` below).
comptime NEIGHBORS_BLOCK_EFFECTIVE_METRIC = MEMBER_BLOCK_FAMILY + 10
#: lane lack-b3 (by name only; the radius estimators' member form): `effective_metric_params_` (FAMILY + 20), float64
#: 1 x k, the dict's values in the schema's key order ("dict_keys": ["p"]; 0 x 0: the empty dict), and the radius
#: classifier's `outlier_label_` (FAMILY + 21), int32 1 x outputs, each output's outlier CLASS CODE (the schema's
#: codes_as_labels: the adapter shows the label in y's own type, as classes_; 0 x 0: Python's None, no outlier rule).
#: A given label's (class column, code) pairs come from the core at fit and travel with the walk (leftovers2:
#: NEIGHBORS_BLOCK_OUTLIER_GIVEN, `_radius_tables`).
comptime NEIGHBORS_BLOCK_METRIC_PARAMS = MEMBER_BLOCK_FAMILY + 20
comptime NEIGHBORS_BLOCK_OUTLIER_LABEL = MEMBER_BLOCK_FAMILY + 21
#: lane lack-b3: `outputs_2d_` (FAMILY + 22) of a supervised state, float64 1 x 1 (0 / 1; the schema's "as": "BOOL")
comptime NEIGHBORS_BLOCK_OUTPUTS_2D = MEMBER_BLOCK_FAMILY + 22
#: leftovers2: a RadiusNeighborsClassifier's GIVEN outlier_label as the walk carries it (index 2 of a member-form
#: radius classifier fitted with one): int32 2 x outputs, each output's (class column, code) (`outlier_given`)
comptime NEIGHBORS_BLOCK_OUTLIER_GIVEN = MEMBER_BLOCK_FAMILY + 23
#: audit adapter-split-key: `n_classes_per_output_` (FAMILY + 24) of a classifier, by name: int64 1 x outputs, each
#: output's class count (predict_proba's column count per output, MultiOutputClassifier's attribute of the same name);
#: MEMBER_NONE (Python's None) for a one-output fit, whose predict_proba is one (n, c) array
comptime NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT = MEMBER_BLOCK_FAMILY + 24
#: lane w709 (by name only; a state with metric_params): the fitted rows in the metric's space, float32 rows x features,
#: which the reference blocks of several devices search (parallel/parallel_devices_kept.mojo `_reference`). A state
#: without metric_params answers rows 0: its points are the searched rows
comptime NEIGHBORS_BLOCK_SPACE_POINTS = MEMBER_BLOCK_FAMILY + 25
#: lane w749b: the leaf size of a state with a tree word (algorithm 'kd_tree' / 'ball_tree' / 'auto'), int32 1 x 1,
#: THE LAST BLOCK OF SUCH A STATE'S SAVE WALK (cluster/neighbor_search.mojo `neighbor_leaf_export` /
#: `neighbor_leaf_import`): leaf_size reaches the state as a FIT option word, so without this block a loaded model
#: built its tree with the default. A brute-force state walks the blocks it walked
comptime NEIGHBORS_BLOCK_LEAF_SIZE = MEMBER_BLOCK_FAMILY + 27
#: lane w709: a family query of the member form beside them: `x` moved into the fitted metric's space, into `dst`
comptime NB_QUERY_SPACE_ROWS = 11
#: THE METRICS THAT TAKE A MATRIX OR VARIANCES (lane w709), as the schema's spellings pack them: the k-NN kinds' brute
#: codes 16 'seuclidean' and 17 'mahalanobis' (also their `effective_metric_` text codes); the radius kinds' spellings
#: 37 and 53, the ball cover's L2 (5) with the variants 2 and 3, whose text codes are 9 and 10. Both search by the
#: euclidean body, over rows the map of metric_params moved.
comptime _METRIC_SEUCLIDEAN = 16
comptime _METRIC_MAHALANOBIS = 17
comptime _SPELLED_SEUCLIDEAN = 37
comptime _SPELLED_MAHALANOBIS = 53
comptime _EFFECTIVE_SEUCLIDEAN = 9
comptime _EFFECTIVE_MAHALANOBIS = 10
#: THE RADIUS ESTIMATORS' METRIC SPELLINGS (lane AUDIT-P3-M-NBR): RadiusNeighborsClassifier / Regressor pack NEW word
#: [2] as the ball cover's code (low four bits: 3 L1, 5 L2, 7 Linf, 9 Lp) plus 16 x the spelling's variant
#: (euclidean 5, l2 21; cityblock 3, l1 19, manhattan 35, taxicab 51; chebyshev 7, linf 23; minkowski 9, lp 25), so the
#: member keeps the name the caller chose for `effective_metric_` (scikit-learn's value is the caller's metric, or
#: 'manhattan' / 'euclidean' for minkowski at p = 1 / 2: bindings/radius_estimators_door.mojo `_effective_metric`).
comptime _COVER_BITS = 15
#: `effective_metric_`'s text codes, in core/schema/neighbors.json's "text_codes" order.
comptime _EFFECTIVE_EUCLIDEAN = 0
comptime _EFFECTIVE_MANHATTAN = 4
comptime _EFFECTIVE_MINKOWSKI = 8
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


struct NeighborsMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var regressor: Bool
    # Lane mf-member8: kinds 2 (NearestNeighbors) and 3 (RadiusNeighbors) fit
    # the points only (no targets, no predict).
    var unsupervised: Bool
    var kind: Int
    var k: Int
    var metric: Int
    var metric_arg: Float64
    var weights: Int
    var query_tile: Int
    var fitted: Bool
    var rows: Int
    var features: Int
    var classes: Int
    # The words every query reads: the caller's borrowed views after a fit,
    # the slot's own lists below after an import or an export.
    var points_addr: Int
    var targets_addr: Int
    # Slot-owned copies: filled by an import, or by the first export of a
    # borrowed block; empty while the state borrows.
    var points: List[Float32]
    var codes: List[Int32]
    var targets: List[Float32]
    # The class codes present in the fitted rows, ascending (the entry's
    # vote sizes its class set by them), and their count as the entry's
    # one-output class-count list (allocated at fit, never per query).
    var present: List[Int32]
    var counts: List[Int]
    # THE 2-D y (lane w3f3-k): the target columns (1: the borrowed column),
    # and the running offsets of each output's class count (the classifier)
    # and of its present classes (`outputs + 1` words each, made at fit /
    # import, never per query).
    var outputs: Int
    var class_off: List[Int]
    var present_off: List[Int]
    # Per-state buffers a query reuses: the entry's class set, the one-word
    # sentinel of the output it does not write, the probabilities of the
    # present classes when some class is absent.
    var uniq: List[Int32]
    var one_i32: List[Int32]
    var one_f32: List[Float32]
    var proba: List[Float32]
    # The resident copy of `points` on the route's device and the entry
    # that minted it (released through its minter).
    var handle: Int
    var handle_entry: EntryRef
    # THE SHARED INDEX's mint (wave 7 round 3, lane R3-NEI): the slot's own lock word for the one prepare a
    # door-route query makes at the state's first query (`_door_handle`). Two first queries on one state (two
    # threads, the GIL released) mint once; `handle` is published with release order after `handle_entry`.
    var mint_lock: Int64
    # THE FOLD INDEX (lane vdf-scope-cluster2a): a fit under a row index in a
    # resident scope builds the resident index on the device from the fold's
    # rows; the slot then holds no host points: `fold_base` (the borrowed
    # host X, `fold_base_rows` rows) and the fold's int64 row numbers, which
    # the first export (or a re-mint on another entry) gathers on the host.
    var fold_base: Int
    var fold_base_rows: Int
    var fold_rows: List[Int64]
    # THE FOLD QUERIES: set by `_indexed_query` for one query only.
    var query_fold: NbFold
    # THE DOOR ROUTE (lane L4c): the state was fitted on the door's request
    # form (NB_ROUTE_DOOR), its refusals carry `name` (the estimator's class
    # name, NEW words [6..]; empty: the kind's name). Its queries write no
    # slot word but the resident index's mint (L4e: no class set is kept).
    var door_route: Bool
    var name: String
    # THE INDEX STAMP (lane LEFT, wave 6): the door route's fitted index passed its host finite scan.
    var index_scanned: Bool
    # THE FINGERPRINT ROUTE (NB_ROUTE_FP): the fitted rows are fingerprint
    # words of metric word `fp_metric` (x_neighbors/fp_cells.mojo), `features`
    # wide.
    var fp: Bool
    var fp_metric: Int
    # THE IVF KIND (NB_KIND_IVF, lane IVF): `handle` is the IVF image's
    # resident index (minted by its BUILD or PREPARE, released at FREE through
    # the table of `ivf_key`, the image's `ivf_native_key` word); `rows` /
    # `features` are the index's rows and features.
    var ivf_key: Int
    var ivf_lists: Int
    var ivf_metric: Int
    # THE MEMBER FORM's queries (lane M-NBR, C_LIBRARY_PASS3_SPEC.md 9.6): NEW word [6] the algorithm (-2: the
    # ball cover, NearestNeighbors only) and the ball cover's own metric code (`_rbc_code`, from the brute code at
    # NEW; -1: a metric the cover refuses), the default radius of radius_neighbors and the radius kinds (NEW word
    # [7]), the radius classifier's outlier rule (NEW word [5]: 0 none, 1 'most_frequent'), and the last query's reports
    # (`used_query_tile_`, `n_candidate_distances_`: -2 not set yet, -1 None), exported as 1 x 1 int64 blocks.
    var rbc: Bool
    var rbc_metric: Int
    var radius: Float64
    var outlier: Int
    var report_tile: Int
    var report_candidates: Int
    var report_words: List[Int64]
    # `effective_metric_`'s text code (lane AUDIT-P3-M-NBR; the radius estimators' member form, made at NEW; -1 none)
    # and the regressor's PREDICT NOTICES (the last predict's words: core/member_notices.mojo
    # MEMBER_NOTICE_RADIUS_NAN, scikit-learn's "predicting NaN" UserWarning; empty: none)
    var effective: List[Int32]
    var notices: List[Float64]
    # `effective_metric_params_` (lane lack-b3; the radius estimators' member form, made at NEW): Python's dict as its
    # values in the schema's key order (core/schema/neighbors.json "dict_keys": ["p"]): [p] for minkowski / lp at any
    # p but 1 and 2, else empty (the empty dict); with metric_params given (lane w709), the entries laid out as
    # neighbors/metric_params_schema.mojo `metric_params_packed` writes them
    var metric_params: List[Float64]
    # metric_params (lane w709): the values as given and the map every fit and import makes from them; `moved` the
    # fitted rows in that space, rows x features, which every search reads in place of `points_addr`
    # (`_search_points`). Off and empty without metric_params
    var space: MetricSpace
    var moved: List[Float32]
    # THE TREE ROUTE (lane w749a): the algorithm word of the member form (NEW word [6]: brute force, a tree by name,
    # or 'auto'), the leaf size (the FIT option word 0) and the tree over the fitted rows, built at the state's first
    # tree search and dropped at every fit and import (cluster/neighbor_search.mojo). `searched`: a search ran since
    # the fit (execution_ is refused before one). A brute-force state reads `search.algorithm` once a search call.
    var search: NeighborSearch
    var searched: Bool
    # `outputs_2d_` (lane lack-b3; a supervised state, by name): one float64 word written at its export, 1.0 when the
    # fit's y had more than one column (Python's `len(y.shape) == 2 and y.shape[1] != 1`,
    # bindings/neighbors_knn_native_door.mojo:1232: a C y of one column is Python's (n,) or (n, 1), both False)
    var outputs_2d: List[Float64]
    # `n_classes_per_output_` (audit adapter-split-key; a classifier, by name): each output's class count as int64
    # (the differences of `class_off`), written at its export of a multi-output fit; its capacity reused export after
    # export. The per-output cut every adapter applies to predict_proba (the method's "split_by_attribute")
    var per_output: List[Int64]
    # THE MEMBER FORM's RESULT (a radius query's CSR, kept for the export that follows the call: the one state
    # one thread rule of the C library's THREADS paragraph): row starts int32 (n + 1), ids (int64, or int32 for
    # the graph form) and float32 data, replaced by the next radius query and dropped at fit, import and free.
    var csr_starts: List[Int32]
    var csr_ids: List[Int64]
    var csr_ids32: List[Int32]
    var csr_data: List[Float32]
    var csr_rows: Int
    var csr_edges: Int
    var csr_graph: Bool
    # THE MEMBER FORM's radius vote (kinds 4 / 5 fitted through the member's own fit): the class values the vote
    # writes (each output's codes 0 .. count-1, output after output: the C path's labels are the core's codes), and
    # per output the outlier's value and class column (-1: no outlier rule), made once per fit.
    var class_values: List[Int32]
    var outlier_values: List[Int32]
    var outlier_cols: List[Int]
    # A GIVEN outlier_label's (class column, code) per output, int32 2 x outputs (leftovers2): kept from the fit's
    # one-array block so the walk saves it (NEIGHBORS_BLOCK_OUTLIER_GIVEN) and an import rebuilds the tables from it
    var outlier_given: List[Int32]
    # THE INDEX KINDS' MEMBER FORM (IVFIndex made through the C library, the ANN kinds): the state was made from the
    # member form's NEW words; the fitted index it owns (`handle` its resident copy, minted through `handle_entry`,
    # the route's `third`); the ANN kinds' NEW words, read by their fit and search.
    var member_form: Bool
    var ann: AnnFitted
    var ann_words: List[Float64]
    # THE NEIGHBOUR TRANSFORMERS (lane w743): the class's kind (0 for every other state) and its graph's mode
    var transformer: Int
    var graph_mode: Int

    def __init__(out self):
        self.regressor = False
        self.unsupervised = False
        self.kind = 0
        self.k = 5
        self.metric = 1
        self.metric_arg = 2.0
        self.weights = 0
        self.query_tile = 0
        self.fitted = False
        self.rows = 0
        self.features = 0
        self.classes = 0
        self.points_addr = 0
        self.targets_addr = 0
        self.points = List[Float32]()
        self.codes = List[Int32]()
        self.targets = List[Float32]()
        self.present = List[Int32]()
        self.counts = List[Int]()
        self.outputs = 1
        self.class_off = List[Int]()
        self.present_off = List[Int]()
        self.uniq = List[Int32]()
        self.one_i32 = List[Int32](length=1, fill=Int32(0))
        self.one_f32 = List[Float32](length=1, fill=Float32(0.0))
        self.proba = List[Float32]()
        self.handle = 0
        self.handle_entry = entry_ref_unresolved()
        self.mint_lock = 0
        self.fold_base = 0
        self.fold_base_rows = 0
        self.fold_rows = List[Int64]()
        self.query_fold = NbFold.none()
        self.door_route = False
        self.name = String("")
        self.index_scanned = False
        self.fp = False
        self.fp_metric = 0
        self.ivf_key = 0
        self.ivf_lists = 0
        self.ivf_metric = 0
        self.rbc = False
        self.rbc_metric = -1
        self.radius = 1.0
        self.outlier = 0
        self.report_tile = -2
        self.report_candidates = -2
        self.report_words = List[Int64](length=3, fill=Int64(0))
        self.effective = List[Int32](length=1, fill=Int32(-1))
        self.notices = List[Float64]()
        self.metric_params = List[Float64]()
        self.space = MetricSpace()
        self.moved = List[Float32]()
        self.search = NeighborSearch()
        self.searched = False
        self.outputs_2d = List[Float64](length=1, fill=0.0)
        self.per_output = List[Int64]()
        self.csr_starts = List[Int32]()
        self.csr_ids = List[Int64]()
        self.csr_ids32 = List[Int32]()
        self.csr_data = List[Float32]()
        self.csr_rows = -1
        self.csr_edges = 0
        self.csr_graph = False
        self.class_values = List[Int32]()
        self.outlier_values = List[Int32]()
        self.outlier_cols = List[Int]()
        self.outlier_given = List[Int32]()
        self.member_form = False
        self.ann = AnnFitted()
        self.ann_words = List[Float64]()
        self.transformer = 0
        self.graph_mode = 0


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# NeighborsMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE releases the index first (`_release_index`), then the state's lists are freed after the unlock).
# V10: the store became MemberStoreTable[NeighborsMemberSlot] (generation / live moved from the slot to the store's
# cell); name and version moved together.
# V3 (audit XC, wave 6): NeighborsMemberSlot gained `door_route`, `fp`, `fp_metric`, `name` this wave (THE RULE,
# core/shared_slot.mojo).
# V4 (lane IVF, wave 6; set at the integration merge, where both changes met): the slot's three IVF words (the slot
# type lives in the store's chunks; its layout changed again, so the name and the version move together).
# V5 (lane LEFT, wave 6): the slot's `index_scanned` (THE INDEX STAMP).
# V6 (wave 7 round 3, lane R3-NEI): the slot's `mint_lock` (THE SHARED INDEX's mint).
# V7 (lane M-NBR, pass 3): THE MEMBER FORM's words (algorithm, ball-cover metric, radius, outlier rule, the query
# reports) and its radius RESULT.
# V8 (lane lack-b3): the slot's `metric_params` (effective_metric_params_).
# V11 (lane w709): the slot's `space` and `moved` (metric_params).
# V12 (lane w743): the slot's `transformer` and `graph_mode`.
# V13 (lane w749b): `search` and `searched` (audit w749a's tree search state, added without a new name) and
# NeighborSearch's `saved` and `log_total` (cluster/neighbor_search.mojo: the slot holds that struct, so its layout
# is the slot's).
comptime _STORE = MemberStore[NeighborsMemberSlot, "MojolearnNeighborsMemberStoreV13", 13, "k-NN", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[NeighborsMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _rbc_code(brute: Int) -> Int:
    """The ball cover's own metric code (neighbors/neighbors_knn_run.mojo `knn_rbc_metric_code`) of a brute-force
    metric code (`knn_metric_code`, the schema's packed word [2]): 'euclidean' / 'l2' is L2SqrtUnexpanded on the
    cover, the L1, Linf and Lp rows are the same codes; -1 for every metric the cover refuses (sqeuclidean, cosine
    and the brute-only rows: the member refuses them by name at the query, `_rbc_refuse`, where Python's
    `kneighbors` and `radius_neighbors` resolve the cover's metric). Once per NEW."""
    if brute == KNN_DIST_L2_SQRT_EXPANDED:
        return KNN_DIST_L2_SQRT_UNEXPANDED
    if brute == KNN_DIST_L1 or brute == KNN_DIST_LINF or brute == KNN_DIST_LP:
        return brute
    return -1


def _effective_metric_code(spelled: Int, p: Float64) -> Int:
    """`effective_metric_`'s text code of a radius estimator's packed metric spelling (THE RADIUS ESTIMATORS' METRIC
    SPELLINGS; lane AUDIT-P3-M-NBR): the spelling's own name (euclidean 0, l2 1, cityblock 2, l1 3, manhattan 4,
    taxicab 5, chebyshev 6, linf 7), except minkowski / lp: 'manhattan' at p = 1, 'euclidean' at p = 2, else
    'minkowski' (bindings/radius_estimators_door.mojo `_effective_metric`, scikit-learn's rule). Once per NEW."""
    var cover = spelled & _COVER_BITS
    var variant = spelled // (_COVER_BITS + 1)
    if cover == KNN_DIST_LP:
        if p == 1.0:
            return _EFFECTIVE_MANHATTAN
        if p == 2.0:
            return _EFFECTIVE_EUCLIDEAN
        return _EFFECTIVE_MINKOWSKI
    if cover == KNN_DIST_L2_SQRT_UNEXPANDED:
        return variant  # euclidean 0, l2 1
    if cover == KNN_DIST_L1:
        return 2 + variant  # cityblock, l1, manhattan, taxicab
    return 6 + variant  # chebyshev, linf


def knn_effective_metric_code(code: Int, p: Float64) -> Int:
    """The k-NN kinds' (0 KNeighborsClassifier, 1 KNeighborsRegressor, 2 NearestNeighbors) brute-force metric code
    with scikit-learn's minkowski rule applied (w520-s2; sklearn/neighbors/_base.py `_fit`, effective_metric_):
    metric='minkowski' (or 'lp', code KNN_DIST_LP) at p = 2 is 'euclidean' (KNN_DIST_L2_SQRT_EXPANDED) and at p = 1
    'manhattan' (KNN_DIST_L1), so the default metric='minkowski', p=2 runs the euclidean body, never the generic
    power form; any other code or p is returned as given. The same code is `effective_metric_`'s text code (the
    schema's k-NN "text_codes" are indexed by the brute-force code). One compare, once per NEW and once per query."""
    if code == KNN_DIST_LP:
        if p == 2.0:
            return KNN_DIST_L2_SQRT_EXPANDED
        if p == 1.0:
            return KNN_DIST_L1
    return code


def _reports_reset(slot: _SlotPtr):
    """The query reports unset (a new state, every fit and import): Python's holder dict is emptied after every
    fit (bindings/mojolearn/neighbors.py `_mojolearn_after_fit`). The predict notices go with them."""
    slot[].report_tile = -2
    slot[].report_candidates = -2
    slot[].notices = List[Float64]()


def _csr_drop(slot: _SlotPtr):
    """The radius RESULT dropped (a new state, every fit, import and release)."""
    slot[].csr_starts = List[Int32]()
    slot[].csr_ids = List[Int64]()
    slot[].csr_ids32 = List[Int32]()
    slot[].csr_data = List[Float32]()
    slot[].csr_rows = -1
    slot[].csr_edges = 0
    slot[].csr_graph = False


def _mint(words: MutPointer[Float64, MutUntrackedOrigin], algorithm: Int, radius: Float64,
          member_form: Bool, count: Int = 0) raises -> Int:
    # the state is built here, outside the store's lock (a default state has the reports unset, no radius RESULT,
    # no resident handle and no index), then minted (core/member_store.mojo)
    var state = NeighborsMemberSlot()
    state.regressor = words[0] == 1.0 or words[0] == Float64(NB_KIND_RADIUS_REGRESSOR)
    state.kind = Int(words[0])
    state.unsupervised = words[0] == 2.0
    state.k = Int(words[1])
    state.metric = Int(words[2])
    state.metric_arg = words[3]
    state.weights = Int(words[4])
    state.query_tile = Int(words[5])
    # THE MEMBER FORM (lane M-NBR): the algorithm of an eight-word NEW (`algorithm`, decoded from word [6] by
    # the dispatcher's NEW), the ball cover's metric code, the default radius (word [7]) and the radius
    # classifier's outlier rule [5]; the reports unset
    state.rbc = algorithm == 1
    if state.kind == NB_KIND_KNN_TRANSFORMER or state.kind == NB_KIND_RADIUS_TRANSFORMER:
        # lane w743: a NearestNeighbors state that knows its class; word [4] is the graph's mode, not vote weights
        state.transformer = state.kind
        state.graph_mode = state.weights
        state.weights = 0
        state.kind = 2
        state.unsupervised = True
    # metric_params (lane w709): the words past the eight, and the two metrics that search by the euclidean body over
    # moved rows; `matrix` 1 'seuclidean', 2 'mahalanobis'. Two compares for a state without either
    var matrix = 0
    if member_form and state.kind != NB_KIND_IVF and state.kind < NB_KIND_ANN_PQ:
        var radius_kind = state.kind >= 3
        if state.metric == (_SPELLED_SEUCLIDEAN if radius_kind else _METRIC_SEUCLIDEAN):
            matrix = 1
        elif state.metric == (_SPELLED_MAHALANOBIS if radius_kind else _METRIC_MAHALANOBIS):
            matrix = 2
        if matrix != 0 or count > MSPACE_TAIL:
            state.space = metric_space_take(words, count, MSPACE_FORM_NONE if matrix == 0 else (
                MSPACE_FORM_MISSING_V if matrix == 1 else MSPACE_FORM_MISSING_VI))
            if matrix != 0:
                state.metric = KNN_DIST_L2_SQRT_UNEXPANDED if radius_kind else KNN_DIST_L2_SQRT_EXPANDED
    # the radius kinds (3, 4, 5) pack the ball cover's own code (their schema's spellings); the k-NN kinds the
    # brute-force code, whose cover row is looked up once here
    if state.kind <= 2:
        # w520-s2: scikit-learn's minkowski rule (`knn_effective_metric_code`) and `effective_metric_` /
        # `effective_metric_params_` of the k-NN kinds, once here (-1: no metric input check, no effective metric)
        state.metric = knn_effective_metric_code(state.metric, words[3])
        if state.metric >= 0:
            state.effective[0] = Int32(state.metric)
            if state.space.form != MSPACE_FORM_NONE or state.space.p_given:
                # lane w709: scikit-learn's names and dict with metric_params ('minkowski' whatever p with weights)
                var weighted = state.space.form == MSPACE_FORM_W
                if matrix != 0:
                    state.effective[0] = Int32(_METRIC_SEUCLIDEAN if matrix == 1 else _METRIC_MAHALANOBIS)
                elif weighted:
                    state.effective[0] = Int32(KNN_DIST_LP)
                state.metric_params = metric_params_packed(state.space, words[3],
                    weighted or state.metric == KNN_DIST_LP)
            elif state.metric == KNN_DIST_LP:
                state.metric_params.append(words[3])  # {'p': p} for minkowski at any p but 1 and 2
    state.rbc_metric = Int(words[2]) if state.kind >= 3 else _rbc_code(state.metric)
    if member_form and (state.kind == NB_KIND_RADIUS_CLASSIFIER or state.kind == NB_KIND_RADIUS_REGRESSOR):
        # lane AUDIT-P3-M-NBR: the radius estimators' spelling codes (THE RADIUS ESTIMATORS' METRIC SPELLINGS):
        # the cover's code in the low bits, `effective_metric_`'s text code once here
        var spelled = Int(words[2])
        if spelled >= 0 and spelled < KNN_DIST_FP_TANIMOTO:
            state.rbc_metric = spelled & _COVER_BITS
            state.metric = state.rbc_metric
            state.effective[0] = Int32(_effective_metric_code(spelled, words[3]))
            if state.space.form != MSPACE_FORM_NONE or state.space.p_given:
                # lane w709: as the k-NN kinds above
                if matrix != 0:
                    state.effective[0] = Int32(_EFFECTIVE_SEUCLIDEAN if matrix == 1 else _EFFECTIVE_MAHALANOBIS)
                elif state.space.form == MSPACE_FORM_W:
                    state.effective[0] = Int32(_EFFECTIVE_MINKOWSKI)
                state.metric_params = metric_params_packed(state.space, words[3],
                    Int(state.effective[0]) == _EFFECTIVE_MINKOWSKI)
            elif Int(state.effective[0]) == _EFFECTIVE_MINKOWSKI:
                # lane lack-b3: effective_metric_params_ {'p': p} (the door's `_effective_metric`), once here
                state.metric_params.append(words[3])
    state.radius = radius
    state.outlier = Int(words[5]) if member_form and state.kind == NB_KIND_RADIUS_CLASSIFIER else 0
    state.member_form = member_form
    if algorithm >= NEIGHBOR_ALGORITHM_KD_TREE:
        # THE TREE ROUTE (lane w749a): 'kd_tree' / 'ball_tree' / 'auto' of the member form (a tree named with a
        # metric it does not search is refused at fit, `_search_admit`)
        state.search.algorithm = algorithm
    return _STORE.mint(state^)


def _search_admit(slot: _SlotPtr) raises:
    """THE TREE ROUTE at the start of a fit: a tree named with a metric its tree does not search is refused by name
    (the k-NN kinds search their brute-force code, the radius kinds the radius search's: both are the tree module's
    distance codes), before the state is touched. At FIT, as scikit-learn checks its parameters (round r27c: it was
    refused at construction, where set_params(algorithm=...) before set_params(metric=...) could not pass). One
    compare for 'auto' and brute force."""
    var algorithm = slot[].search.algorithm
    if algorithm != NEIGHBOR_ALGORITHM_KD_TREE and algorithm != NEIGHBOR_ALGORITHM_BALL_TREE:
        return
    var code = slot[].rbc_metric if slot[].kind >= 3 else slot[].metric
    var fingerprint = _fp_state(slot)
    if fingerprint or not neighbor_tree_serves(algorithm, code):
        neighbor_algorithm_refuse(_name(slot), algorithm,
            String("tanimoto, jaccard or minmax") if fingerprint else _brute_metric_name(code))


def _index_stamp_of(previous: Int, points: Int, rows: Int, features: Int) raises -> Bool:
    """THE INDEX STAMP a new door-route state takes from `previous` (the model's previous door-route state, still
    held while the new one is made): True when that state is live, its index passed the scan, and it borrowed the
    same index (address, rows, features: the door's key). Never a stale read and never a refusal: a handle that is
    0, released or not this store's gives False (the store's refusal is caught here). Once per state, at its door-form
    FIT. The previous state is the caller's own while the new one is made, so its words are read after the store's
    unlock as every member call reads its state."""
    if previous <= 0:
        return False
    var address = 0
    try:
        address = _STORE.lookup(previous)
    except problem:
        # only the store's refusal (released, not this store's) answers False; any other error propagates (audit
        # store-rollout: was a bare except)
        if String(problem) != MEMBER_STORE_GONE:
            raise problem^
        return False
    var slot = _SlotPtr(unsafe_from_address=address)
    return (slot[].door_route and not slot[].fp and slot[].index_scanned and slot[].points_addr == points
            and slot[].rows == rows and slot[].features == features)


# ---------------------------------------------------------------- THE METRIC'S SPACE (lane w709: metric_params)
# neighbors/metric_space.mojo: a state with metric_params holds its fitted rows moved by its metric's map (`moved`), and
# every query's rows are moved by the same map before the search, so each search below runs unchanged. The rows as given
# stay the state's points (`_fit_X`, the saved file, the queries of X=None). A state without metric_params pays one
# compare per call and per search request.


@always_inline
def _search_points(slot: _SlotPtr) -> Int:
    """The address of the rows a search compares with: the moved rows of a state with metric_params, else its points."""
    return Int(slot[].moved.unsafe_ptr()) if slot[].space.on() else slot[].points_addr


def _search_fit(slot: _SlotPtr, call: _CallPtr, fit: Bool) raises:
    """THE TREE ROUTE at the end of a fit or an import (lane w749a): the rows changed, so a tree over the previous
    ones is dropped (it is built again at the next tree search) and the execution words are unset; a FIT's leaf_size
    is taken (the FIT option word 0 of the five neighbour estimators, core/schema/neighbors.json; an import keeps the
    state's). One compare for a brute-force state."""
    slot[].searched = False
    if slot[].search.algorithm == NEIGHBOR_ALGORITHM_BRUTE:
        return
    neighbor_search_drop(slot[].search)  # (a GPU library's tree releases its device words: lane w748's audit)
    if fit:
        var leaf = Int(_option(call, 0, Float64(slot[].search.leaf_size)))
        if leaf < 1:
            raise Error("ValueError: The 'leaf_size' parameter of " + _name(slot) + " must be an int in the range "
                + "[1, inf). Got " + String(leaf) + " instead.")
        slot[].search.leaf_size = leaf


def _search_kind(slot: _SlotPtr, k: Int, queries: Int) -> Int:
    """The tree a search of this state takes (NEIGHBOR_ALGORITHM_KD_TREE / _BALL_TREE), or NEIGHBOR_ALGORITHM_BRUTE
    for the estimator's own search. One compare for a brute-force state; 'auto' by the entry's cost rule
    (cluster/neighbor_search.mojo `neighbor_auto_takes_tree`: brute force in a build without its define), and a tree
    already built is used as it is."""
    var algorithm = slot[].search.algorithm
    if algorithm == NEIGHBOR_ALGORITHM_BRUTE or slot[].fp or slot[].query_fold.has_fold != 0:
        # (fold queries are a scope's device rows, which the resident brute-force search gathers: 'auto' only; a
        # tree named by the caller takes no fold route, `_fold_route`)
        return NEIGHBOR_ALGORITHM_BRUTE
    if algorithm != NEIGHBOR_ALGORITHM_AUTO:
        return algorithm
    var code = slot[].rbc_metric if slot[].kind >= 3 else slot[].metric
    if not neighbor_auto_takes_tree(slot[].rows, slot[].features, k, slot[].search.leaf_size, queries, code):
        return NEIGHBOR_ALGORITHM_BRUTE
    return neighbor_auto_kind(code)


def _search_tree(slot: _SlotPtr, estimator: String, kind: Int) raises:
    """The state's tree of `kind`, built once (at the state's first tree search since its fit) over the rows a search
    compares with (`_search_points`: the moved rows under metric_params; a fold-built index's rows are gathered to the
    host first, as the ball cover's are). Under the slot's `mint_lock`, as the resident index's mint: two threads'
    first searches build once. A built tree costs one load and one compare a search."""
    if slot[].search.built and slot[].search.built_kind == kind:
        return
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(UnsafePointer(to=slot[].mint_lock)))
    shared_slot_wait_lock(lock)
    try:
        if not (slot[].search.built and slot[].search.built_kind == kind):
            if slot[].fold_base != 0:
                _own_points(slot)
            var code = slot[].rbc_metric if slot[].kind >= 3 else slot[].metric
            neighbor_tree_build(slot[].search, estimator, kind, _search_points(slot), slot[].rows, slot[].features,
                                code, slot[].metric_arg)
    finally:
        shared_slot_unlock(lock)


def _space_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """The end of a fit or an import: the map made from metric_params (its refusals: the sizes against X's columns, a
    matrix that is not positive definite) and the fitted rows moved by it, on the route's column. One compare without
    metric_params; with them one launch (or one pass over the host's cores) per fit."""
    slot[].moved = List[Float32]()
    if slot[].space.form == MSPACE_FORM_NONE:
        return
    metric_space_build(slot[].space, slot[].metric_arg, slot[].features, slot[].points_addr)
    slot[].moved = _space_rows(slot, call, slot[].points_addr, slot[].rows)


def _space_rows(slot: _SlotPtr, call: _CallPtr, rows_addr: Int, rows: Int) raises -> List[Float32]:
    """`rows` float32 rows of the fitted width at `rows_addr`, moved by the state's map (NB_OP_METRIC_SPACE of the
    route's image). A value float32 cannot hold is refused."""
    var moved = List[Float32](unsafe_uninit_length=max(rows * slot[].features, 1))  # every word written by the move
    metric_space_overflow(nb_metric_space_call(call[].route.entry.call, rows_addr,
        Int(slot[].space.centre.unsafe_ptr()), Int(slot[].space.words.unsafe_ptr()), Int(moved.unsafe_ptr()), rows,
        slot[].features, slot[].space.kind))
    return moved^


def _space_query(slot: _SlotPtr, call: _CallPtr, x: MemberMatrix, mut held: List[Float32]) raises -> MemberMatrix:
    """A query's rows in the metric's space (the caller checked their width): `held` owns them for the call; the fitted
    rows themselves (X=None) are the state's moved rows. Only for a state with metric_params."""
    if x.data == slot[].points_addr:
        return MemberMatrix(Int(slot[].moved.unsafe_ptr()), x.rows, x.cols, MEMBER_F32)
    held = _space_rows(slot, call, x.data, x.rows)
    return MemberMatrix(Int(held.unsafe_ptr()), x.rows, x.cols, MEMBER_F32)


def _member_space_rows(slot: _SlotPtr, call: _CallPtr) raises:
    """NB_QUERY_SPACE_ROWS (parallel/parallel_devices_kept.mojo `_reference`): `x` moved into `dst`, both float32 rows x
    the fitted width."""
    var estimator = _name(slot)
    if not slot[].fitted or not slot[].space.on():
        raise Error("member ABI: a " + estimator + " member without metric_params moves no rows")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    neighbor_features_admit(call[].x.cols, slot[].features)
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != call[].x.rows or call[].dst.cols != call[].x.cols:
        raise Error("member ABI: the moved rows' buffer holds X's shape in float32")
    metric_space_overflow(nb_metric_space_call(call[].route.entry.call, call[].x.data,
        Int(slot[].space.centre.unsafe_ptr()), Int(slot[].space.words.unsafe_ptr()), call[].dst.data, call[].x.rows,
        slot[].features, slot[].space.kind))


def _name(slot: _SlotPtr) -> String:
    if slot[].name.byte_length() > 0:
        # THE DOOR ROUTE: the estimator's own class name (a subclass's too),
        # as its door's refusals read `type(self).__name__`.
        return slot[].name.copy()
    if slot[].transformer == NB_KIND_KNN_TRANSFORMER:
        return String("KNeighborsTransformer")
    if slot[].transformer == NB_KIND_RADIUS_TRANSFORMER:
        return String("RadiusNeighborsTransformer")
    if slot[].kind == 2:
        return String("NearestNeighbors")
    if slot[].kind == NB_KIND_RADIUS_CLASSIFIER:
        return String("RadiusNeighborsClassifier")
    if slot[].kind == NB_KIND_RADIUS_REGRESSOR:
        return String("RadiusNeighborsRegressor")
    return String("KNeighborsRegressor") if slot[].regressor else String("KNeighborsClassifier")


def _whole(call: _CallPtr, estimator: String) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads whole host views (no row or column index)")


def _dense(view: MemberMatrix, dtype: Int, what: String, estimator: String) raises:
    if not view.dense_host(dtype):
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host "
            + (String("int32") if dtype == MEMBER_I32 else String("float32")) + " view")


def _release_index(slot: _SlotPtr):
    """Drop the resident copy of the points through the entry that minted
    it. Quiet: a handle the image already released is nothing to free."""
    if slot[].handle == 0:
        return
    var handle = slot[].handle
    if slot[].member_form and (slot[].kind == NB_KIND_IVF or slot[].kind >= NB_KIND_ANN_PQ):
        # THE INDEX KINDS' MEMBER FORM (lane M-NBR): released through the route's table that minted it
        var held = slot[].handle
        ann_member_release(held, slot[].handle_entry.call, slot[].kind == NB_KIND_IVF)
        slot[].handle = held
        slot[].handle_entry = entry_ref_unresolved()
        return
    slot[].handle = 0
    if slot[].kind == NB_KIND_IVF:
        # THE IVF KIND: the IVF image's registry pop through the table of the image that minted it (the
        # door's `ivf_release_held` before lane IVF: quiet on a handle already gone). GIL: held on a GPU
        # image (its registry is serialized by it), as the door released it; the owner's `__del__` and the
        # doors' drops run with it held.
        try:
            ivf_release_run(_ivf_key(slot), handle)
        except:
            pass
        return
    try:
        nb_index_release_call(slot[].handle_entry.call, handle)
    except:
        pass
    slot[].handle_entry = entry_ref_unresolved()


def _set_class_counts(slot: _SlotPtr, call: _CallPtr, outputs: Int) raises:
    """Each output's class count (lane w3f3-k): `call.classes` for one
    output, the `outputs` words at `call.class_counts` for several (layout
    4), kept as their running offsets `class_off` (in the slot's own list,
    its capacity reused fit after fit: no allocation per fit)."""
    if outputs > 1 and call[].class_counts == 0:
        raise Error("ValueError: a " + _name(slot) + " member needs each output's class count")
    var given = _IntP(unsafe_from_address=call[].class_counts)
    slot[].class_off.clear()
    slot[].class_off.append(0)
    for j in range(outputs):  # small-loop(the outputs' class counts)
        var count = call[].classes if outputs == 1 else given.unsafe_load(j)
        if count < 1:
            raise Error("ValueError: a " + _name(slot) + " member needs each output's class count")
        slot[].class_off.append(slot[].class_off[j] + count)
    slot[].classes = call[].classes if outputs == 1 else 0


def _present_codes(slot: _SlotPtr) raises:
    """The class codes present in the fitted codes (ascending), per output
    (the slot's `outputs` code columns, each output's count from
    `class_off`), with a code outside 0 .. count-1 refused. Parallel:
    each task marks the codes of its rows in its own presence row; the merge
    reads tasks x (the counts' sum) bytes. `counts` is the entry's class
    count per output (the present classes), `present` their codes, output
    after output."""
    var rows = slot[].rows
    var outputs = slot[].outputs
    var total = slot[].class_off[outputs]
    var tasks = max(host_predict_task_count_work(rows, rows * outputs), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var marks = List[UInt8](length=tasks * total, fill=UInt8(0))
    var bad = List[UInt8](length=tasks, fill=UInt8(0))
    var marks_ptr = _U8P(unsafe_from_address=Int(marks.unsafe_ptr()))
    var bad_ptr = _U8P(unsafe_from_address=Int(bad.unsafe_ptr()))
    var codes_ptr = _I32P(unsafe_from_address=slot[].targets_addr)
    var off_ptr = _IntP(unsafe_from_address=Int(slot[].class_off.unsafe_ptr()))

    def _scan(t: Int) {imm marks_ptr, imm bad_ptr, imm codes_ptr, imm off_ptr, imm rows, imm outputs, imm total,
                       imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for i in range(lo, hi):  # member fit: this task's rows, one presence mark per output
            for j in range(outputs):
                var first = off_ptr.unsafe_load(j)
                var v = Int(codes_ptr.unsafe_load(j * rows + i))
                if v < 0 or v >= off_ptr.unsafe_load(j + 1) - first:
                    bad_ptr.unsafe_store(t, UInt8(1))
                    return
                marks_ptr.unsafe_store(t * total + first + v, UInt8(1))

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    for t in range(tasks):  # driver-loop: over the tasks' refusal words
        if bad[t] != 0:
            if outputs == 1:
                raise Error("ValueError: a k-NN classifier member reads class codes 0 .. "
                    + String(slot[].classes - 1) + " in y")
            raise Error("ValueError: a k-NN classifier member reads each output's class codes 0 .. count-1 in y")
    var present = List[Int32]()
    # The slot's own count lists, their capacity reused fit after fit.
    slot[].counts.clear()
    slot[].present_off.clear()
    slot[].present_off.append(0)
    for j in range(outputs):  # driver-loop: over the outputs
        var found = 0
        for c in range(slot[].class_off[j + 1] - slot[].class_off[j]):  # driver-loop: over classes, merging the tasks' presence rows
            for t in range(tasks):  # driver-loop: over tasks (cores)
                if marks[t * total + slot[].class_off[j] + c] != 0:
                    present.append(Int32(c))
                    found += 1
                    break
        slot[].counts.append(found)
        slot[].present_off.append(slot[].present_off[j] + found)
    _ = marks^
    _ = bad^
    slot[].present = present^
    slot[].uniq = List[Int32](length=len(slot[].present), fill=Int32(0))


def _wide_index(index: MemberMatrix, estimator: String) raises -> List[Int64]:
    """A host int32 / int64 row index as owned int64 row numbers (one widening
    pass in row tasks for int32)."""
    if index.home == MEMBER_HOME_DEVICE or index.cols != 1 or not (
            index.dense_host(MEMBER_I32) or index.dense_host(MEMBER_I64)):
        raise Error("TypeError: a " + estimator + " member reads a row index as a dense host int32 or int64 column")
    var n = index.rows
    var wide = List[Int64](length=max(n, 1), fill=Int64(0))
    if index.dtype == MEMBER_I64:
        unsafe_memcpy(dest=wide.unsafe_ptr(), src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index.data),
                      count=n)
    else:
        host_widen_index_i64(index.data, Int(wide.unsafe_ptr()), n)
    return wide^


def _gather_rows(base: Int, base_rows: Int, width: Int, wide: List[Int64], n: Int, dst: Int,
                 estimator: String) raises:
    """Rows `wide[0:n]` of the host words at `base` (`width` 4-byte words a
    row, float32 or int32: words are copied, never converted) into `dst`, in
    row tasks across the host's cores. An index outside the base is refused."""
    var status = admitted_gather_rows_f32[DType.int64](base, base_rows, width, Int(wide.unsafe_ptr()), n, dst)
    if status == ARG_OUT_OF_RANGE:
        raise Error("IndexError: a " + estimator + " member's row index holds a row outside X's "
                    + String(base_rows) + " rows")


def _fold_route(slot: _SlotPtr, call: _CallPtr) raises -> Bool:
    """THE FOLD ROUTE: a call inside a resident scope with X pinned, on the
    device column, whose resident index lives on the fold store's context.
    Every metric: cosine's zero-row refusals (lane vdf-scope-cluster7) and
    Jensen-Shannon's sign test of the fold queries (lane vdf-scope-cluster8,
    the fold's metric status word) run on the device rows."""
    if call[].scope == MEMBER_SCOPE_NONE or call[].pin == 0 or call[].route.vendor == 0:
        return False
    if slot[].space.form != MSPACE_FORM_NONE:
        return False  # lane w709: metric_params: the fold's rows are moved into the metric's space, not X's own
    if (slot[].search.algorithm == NEIGHBOR_ALGORITHM_KD_TREE
            or slot[].search.algorithm == NEIGHBOR_ALGORITHM_BALL_TREE):
        return False  # lane w749a: a tree named by the caller is built over the fold's rows gathered once
    return nb_fold_ready_call(call[].route.entry.call)


def _put_fold(call: _CallPtr, wide: List[Int64], n: Int) raises -> NbFold:
    """The whole X found in (or put ONCE into) the scope's fold-store cache
    (`call.pin_kept` on publish: THE PIN RULE) and this call's int64 row
    numbers put (the caller frees `.index` after the call)."""
    var x = call[].x
    var store = kmeans_fold_store_ref(call[].route.mode, call[].route.vendor)
    var put = arena_scope_store_put(call[].scope, store, NB_FOLD_PREFIX, x.data, x.rows * x.cols, call[].pin)
    if put.pinned:
        call[].pin_kept = 1
    var index_id = arena_cache_put(store, Int(wide.unsafe_ptr()), 2 * n)
    return NbFold(1, put.store_id, x.rows, index_id)


# ---------------------------------------------------------------- THE MEMBER FORM's FINGERPRINT METRICS
# Lane parity-large-a (G07; origin/main python/mojolearn/neighbors.py:125-140, bindings/neighbors_fp_knn_door.mojo
# `knn_fp_fit` :81, the fp radius door): a state made by name with metric 'tanimoto' / 'jaccard' (code
# KNN_DIST_FP_TANIMOTO) or 'minmax' (KNN_DIST_FP_MINMAX) fits and queries FINGERPRINT ROWS on the member form, through
# the door route's bodies: the fingerprint search (`fp_knn_fitted_run`, the fp radius count / emit over the x_neighbors
# entry `route.second`) and the neighbors table's vote on given neighbours (`knn_vote_*_run`, `nb_radius_*_call`).
# X: Tanimoto / Jaccard packed bytes (uint8 rows, `features` bytes each; the C ABI's bool dtype is not taken: pack it);
# MinMax float32 counts (any number the core cast; uint8 counts widened once over the host's cores), the fit's counts
# checked once (`fp_admit_run`) and each query's (`fp_query_admit_run`). The fit OWNS one copy of the rows (the C
# caller's X lives for the call only), in `points` (its bytes in float32 words). save refuses such a model in the old
# words (core/archive_member_neighbors.mojo).


struct _FpX(Movable):
    """Fingerprint rows as the search reads them: their address, rows and width, and the float32 counts this call
    made when MinMax was given uint8 counts (empty otherwise)."""
    var address: Int
    var rows: Int
    var width: Int
    var held: List[Float32]

    def __init__(out self, address: Int, rows: Int, width: Int, var held: List[Float32]):
        self.address = address
        self.rows = rows
        self.width = width
        self.held = held^


def _fp_state(slot: _SlotPtr) -> Bool:
    """A member-form state whose metric is a fingerprint metric (its NEW word [2], kept in `metric`)."""
    return slot[].metric >= KNN_DIST_FP_TANIMOTO


def _fp_x(slot: _SlotPtr, x: MemberMatrix, estimator: String, fitted: Bool) raises -> _FpX:
    """The member form's fingerprint X (section note), admitted as the door's `fp_input` (the words of
    chem/host_entry.mojo `_prints`, the same admission): its shape, its dtype by the metric, and on a query the
    fitted width. Once per call; the uint8 -> float32 widening of MinMax counts runs over row tasks."""
    fp_shape_check(estimator, x.rows if x.given() else 0, x.cols if x.given() else 0, "X")
    if x.home != MEMBER_HOME_HOST or x.data == 0:
        raise Error("TypeError: a " + estimator + " member reads fingerprint rows as host words")
    var minmax = fp_knn_metric_word(slot[].metric) == FP_MINMAX
    var dtype = x.dtype & 255
    if minmax:
        if fitted:
            knn_check_width(x.cols, slot[].features)
        if x.dense_host(MEMBER_F32):
            return _FpX(x.data, x.rows, x.cols, List[Float32]())
        # counts of any integer or bool dtype (lane doors-data D5: the deleted door fingerprint_input_unpack.mojo
        # `fp_input` admitted MinMax counts as float32 of any number) widened ONCE to float32 over row tasks by the one
        # output converter (was a uint8-only loop here)
        if _fp_word_bytes(dtype) == 0 or not _fp_dense(x):
            raise Error("TypeError: " + estimator + ": X must hold the MinMax counts as numbers")
        var n = x.rows
        var c = x.cols
        var held = List[Float32](unsafe_uninit_length=max(n * c, 1))  # every count written by the convert
        member_convert(x.data, dtype, c, Int(held.unsafe_ptr()), MEMBER_F32, n, c, False)
        return _FpX(Int(held.unsafe_ptr()), n, c, held^)
    # Tanimoto / Jaccard (lane doors-data D5; the deleted door's `fp_input`): the caller's integer WORDS of any width
    # (uint8 bytes, uint16 / uint32 / uint64 words, the signed ones) or BOOLEAN rows, one column per bit, read as their
    # bytes as they are: the popcount of the AND / OR of the bytes is the same Tanimoto index (a bool byte is 0 or 1),
    # no value converted and no packing step. The width the search reads is in bytes; a query's columns are checked
    # against the fitted width in the caller's own units
    var item = _fp_word_bytes(dtype)
    if item == 0 or not _fp_dense(x):
        raise Error("TypeError: " + estimator + ": X must hold bit-packed fingerprints as an integer array "
                    + "(numpy.packbits(bits, axis=1) gives uint8 rows; uint32 or uint64 words also serve) or boolean "
                    + "rows with one column per bit, got an array of kind 'f'")
    if fitted and x.cols * item != slot[].features:
        knn_check_width(x.cols, slot[].features // item)  # the k-NN words when the columns differ
        raise Error("ValueError: X has " + String(x.cols * item) + " fingerprint bytes per row, but " + estimator
                    + " was fitted on " + String(slot[].features) + " bytes per row")
    return _FpX(x.data, x.rows, x.cols * item, List[Float32]())


def _fp_word_bytes(dtype: Int) -> Int:
    """The bytes of one fingerprint word of `dtype` (lane doors-data D5): uint8 / int8 / bool 1, uint16 / int16 2,
    uint32 4, uint64 8; 0 for any other dtype (a float, or an int32 / int64 the core cast to float32 first)."""
    if dtype == MEMBER_U8 or dtype == MEMBER_I8 or dtype == MEMBER_BOOL:
        return 1
    if dtype == MEMBER_U16 or dtype == MEMBER_I16:
        return 2
    if dtype == MEMBER_U32:
        return 4
    if dtype == MEMBER_U64:
        return 8
    return 0


def _fp_dense(x: MemberMatrix) -> Bool:
    """A dense row-major host view (no layout bit, its rows packed)."""
    return (x.dtype & ~255) == 0 and x.home == MEMBER_HOME_HOST and (x.rows <= 1 or x.stride == x.cols) and x.offset == 0


def _fp_fit_rows(slot: _SlotPtr, call: _CallPtr, estimator: String) raises:
    """THE MEMBER FORM's fingerprint fit of the rows (section note): admitted, MinMax counts checked once on the
    route's x_neighbors entry, ONE owned copy into `points` (bytes in float32 words), the fp words set."""
    if call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits fingerprint rows whole (no row index)")
    if not call[].route.has_second:
        raise Error("RuntimeError: mojolearn core: the fingerprint metrics need the x_neighbors entry, which this "
            + "route does not hold")
    var fx = _fp_x(slot, call[].x, estimator, False)
    var metric = fp_knn_metric_word(slot[].metric)
    fp_admit_run(XnDriver(call[].route.second.call), FpRows(fx.address, fx.address, fx.rows, fx.rows, fx.width,
                 metric), estimator)
    var bytes = fx.rows * fx.width * (4 if metric == FP_MINMAX else 1)
    _release_index(slot)
    slot[].points = List[Float32](length=max((bytes + 3) // 4, 1), fill=Float32(0.0))
    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(slot[].points.unsafe_ptr())),
                  src=_U8P(unsafe_from_address=fx.address), count=bytes)
    _ = len(fx.held)  # read by the copy above
    slot[].points_addr = Int(slot[].points.unsafe_ptr())
    slot[].fold_base = 0
    slot[].fold_base_rows = 0
    slot[].fold_rows = List[Int64]()
    slot[].rows = fx.rows
    slot[].features = fx.width
    slot[].fp = True
    slot[].fp_metric = metric


def _fp_neighbors(slot: _SlotPtr, call: _CallPtr, estimator: String, k: Int, dist: Int, idx: Int) raises -> Int:
    """The k nearest fitted rows of every query row (the door route's `fp_knn_fitted_run`): `call.x` admitted as
    fingerprint queries, k checked against the fitted rows; distances into `dist`, int32 ids into `idx` (n x k).
    Returns the query count."""
    var fx = _fp_x(slot, call[].x, estimator, True)
    neighbor_k_admit(k, slot[].rows)
    var rows = FpRows(fx.address, slot[].points_addr, fx.rows, slot[].rows, fx.width, slot[].fp_metric)
    fp_knn_fitted_run(XnDriver(call[].route.second.call), rows, dist, idx, k, estimator)
    slot[].search.ran_other(0)  # execution_: the fingerprint search compares every row
    slot[].searched = True
    _ = len(fx.held)  # the widened counts, read by the search above
    return fx.rows


def _fp_vote(slot: _SlotPtr, call: _CallPtr, estimator: String, labels: Int, proba: Int, want_proba: Bool,
             regress_dst: Int) raises:
    """THE MEMBER FORM's fingerprint predict / predict_proba (the door route's `_door_fp_query` body): the search, then
    the neighbors table's vote on those neighbours over the state's targets (the regressor's mean into
    `regress_dst`, n x outputs; the classifier's labels / probabilities, the class set the state's `uniq`, the counts
    its `counts`). The neighbour buffers are this call's, as the door's."""
    var nq = call[].x.rows
    var k = slot[].k
    var dist = List[Float32](length=max(nq * k, 1), fill=Float32(0.0))
    var idx = List[Int32](length=max(nq * k, 1), fill=Int32(0))
    if slot[].fp:
        _ = _fp_neighbors(slot, call, estimator, k, Int(dist.unsafe_ptr()), Int(idx.unsafe_ptr()))
    else:
        # THE TREE ROUTE (lane w749a; `_predict` and `_predict_proba` send a tree state here): the same vote over
        # the tree's neighbours, which are the brute-force search's
        var kind = _search_kind(slot, k, nq)
        if kind == NEIGHBOR_ALGORITHM_BRUTE:
            raise Error("member ABI: a " + estimator + " member's vote over given neighbours needs a tree route")
        _ = _tree_neighbors(slot, call, estimator, kind, Int(dist.unsafe_ptr()), Int(idx.unsafe_ptr()))
    var entry = call[].route.entry.call
    if slot[].regressor:
        knn_vote_regress_run(entry, Int(dist.unsafe_ptr()), Int(idx.unsafe_ptr()), slot[].targets_addr, regress_dst,
            slot[].rows, nq, k, slot[].outputs, slot[].weights)
    else:
        knn_vote_classify_run(entry, Int(dist.unsafe_ptr()), Int(idx.unsafe_ptr()), slot[].targets_addr, labels,
            proba, Int(slot[].uniq.unsafe_ptr()), slot[].rows, nq, k, want_proba, slot[].counts, slot[].weights)
    _ = len(dist) + len(idx)
    slot[].report_tile = -1  # the fingerprint search reports no query tile (the door's -1)


def _fit_points(slot: _SlotPtr, call: _CallPtr) raises:
    """Lane mf-member8: NearestNeighbors / RadiusNeighbors `fit(X, y=None)`:
    the estimator's own fit over the caller's admitted X (its metric input
    check for NearestNeighbors, word [2] >= 0), the points borrowed, `y`
    not read."""
    var estimator = _name(slot)
    _whole(call, estimator)
    # lane w743: a neighbour transformer's fit_transform (fit(X), then transform(X): each row finds itself too)
    var transform = slot[].transformer != 0 and call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not transform:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    if _fp_state(slot):
        # the fingerprint metrics (lane parity-large-a): one owned copy of the admitted rows
        slot[].fitted = False
        slot[].targets_addr = 0
        _fp_fit_rows(slot, call, estimator)
        _search_fit(slot, call, True)  # execution_ is unset by this fit too, and leaf_size taken
        slot[].fitted = True
        if transform:
            _member_graph_transform(slot, call)
        return
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var cols = call[].x.cols
    if slot[].metric >= 0:
        knn_check_metric_input(estimator, slot[].metric, call[].x.data, rows * cols)
    _release_index(slot)
    slot[].fitted = False
    slot[].points = List[Float32]()
    slot[].fold_base = 0
    slot[].fold_base_rows = 0
    slot[].fold_rows = List[Int64]()
    slot[].points_addr = call[].x.data
    slot[].targets_addr = 0
    slot[].rows = rows
    slot[].features = cols
    _search_fit(slot, call, True)  # lane w749a: the tree route's reset and leaf_size
    _space_fit(slot, call)  # lane w709: metric_params
    slot[].fitted = True
    if transform:
        _member_graph_transform(slot, call)


def _door_word(call: _CallPtr, count: Int, estimator: String) raises -> Int:
    """THE FAMILY WORD of a door-route query: the last of its `count` (7) option words. (Lane LEFT, wave 6: the
    door-form FIT reads its two words itself, `_fit_door`.)"""
    if call[].param_count != count or not call[].params:
        raise Error("member ABI: a " + estimator + " member's door-form query takes " + String(count)
            + " option words")
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    return Int(words[count - 1])


def _fit_door(slot: _SlotPtr, call: _CallPtr) raises:
    """THE DOOR ROUTE's fit (NB_ROUTE_DOOR; moved from bindings/neighbors_knn_native_door.mojo `_clf_fit` /
    `_reg_fit`, whose kernel-facing state is exactly this): the estimator's `_index` and `_y_cols` borrowed as
    its door's queries read them, nothing copied, scanned or transposed. The caller kept every admission,
    label step and check of that fit (they run with the estimator's objects and name)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    # Two option words (lane LEFT, wave 6): THE FAMILY WORD, then the previous state's handle (THE INDEX STAMP).
    if call[].param_count != 2 or not call[].params:
        raise Error("member ABI: a " + estimator + " member's door-form fit takes 2 option words")
    var option = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var fp = (Int(option[0]) & NB_ROUTE_FP) != 0
    var previous = Int(option[1])
    if fp:
        # THE FINGERPRINT ROUTE: the rows in their own form (no dtype read).
        if call[].x.home != MEMBER_HOME_HOST or call[].x.data == 0 or call[].x.rows < 1 or call[].x.cols < 1:
            raise Error("TypeError: a " + estimator + " member reads fingerprint rows as host words")
        if slot[].metric < KNN_DIST_FP_TANIMOTO:
            raise Error("member ABI: a " + estimator + " member's fingerprint fit needs a fingerprint metric")
    else:
        _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    # y: one row per output (the RUN's column layout, `_y_cols`). The point kinds (NearestNeighbors 2,
    # RadiusNeighbors 3; audit lane L4e) read none: their door's fit holds the points only.
    var outputs = 0
    if slot[].unsupervised:
        if call[].y.rows > 0:
            raise Error("TypeError: a " + estimator + " member's door-form fit reads no y")
    else:
        outputs = call[].y.rows
        if outputs < 1 or call[].y.cols != rows:
            raise Error("ValueError: X and y have different numbers of rows")
        if slot[].regressor:
            _dense(call[].y, MEMBER_F32, "y (one row of targets per output)", estimator)
        else:
            _dense(call[].y, MEMBER_I32, "y (one row of labels per output)", estimator)
    _release_index(slot)
    slot[].fitted = False
    slot[].points = List[Float32]()
    slot[].codes = List[Int32]()
    slot[].targets = List[Float32]()
    slot[].present = List[Int32]()
    slot[].counts.clear()
    slot[].class_off = List[Int]()
    slot[].present_off = List[Int]()
    slot[].fold_base = 0
    slot[].fold_base_rows = 0
    slot[].fold_rows = List[Int64]()
    slot[].points_addr = call[].x.data
    slot[].targets_addr = 0 if slot[].unsupervised else call[].y.data
    slot[].rows = rows
    slot[].features = call[].x.cols
    slot[].outputs = outputs
    slot[].classes = 0
    slot[].fp = fp
    slot[].fp_metric = fp_knn_metric_word(slot[].metric) if fp else 0
    # THE INDEX STAMP: unset, or the previous held state's when it borrowed this same index (one store lock).
    slot[].index_scanned = (not fp) and _index_stamp_of(previous, call[].x.data, rows, call[].x.cols)
    slot[].door_route = True
    slot[].fitted = True


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    _reports_reset(slot)  # the query reports and the radius RESULT go with the previous fit (every form)
    _csr_drop(slot)
    _search_admit(slot)  # the tree word against the metric, scikit-learn's refusal at fit
    # MEMBER_FIT_OPTIONS on a fit is the schema's fit option words (word 0: leaf_size, `_search_fit`). Round r27c: the
    # deleted Python package's fit form was told by the same bit, so every fit of the family was read as that form and
    # refused ("door-form fit takes 2 option words"); the form is gone (docs/TOMBSTONES.md NEIGHBORS_DOOR_ROUTE).
    # Lane M-NBR: the radius estimators (kinds 4 / 5) fit here too: the k-NN kinds' supervised body below (points and
    # targets borrowed in the RUN's column layout, the class counts), then their vote's tables (`_radius_tables`).
    slot[].fp = False
    if slot[].unsupervised:
        _fit_points(slot, call)
        return
    var estimator = _name(slot)
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads every column of X (no column index)")
    var indexed = call[].row_index.rows > 0
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var fp = _fp_state(slot)  # the fingerprint metrics (lane parity-large-a): X is fingerprint rows
    if not fp:
        _dense(call[].x, MEMBER_F32, "X", estimator)
    var base_rows = call[].x.rows
    var rows = call[].row_index.rows if indexed else base_rows
    var cols = call[].x.cols
    # THE 2-D y (lane w3f3-k): `outputs` target columns.
    var outputs = call[].y.cols
    if outputs < 1:
        raise Error("ValueError: a " + estimator + " member fits one target column or more")
    if call[].y.rows != base_rows:
        raise Error("ValueError: X and y have different numbers of rows")
    if slot[].regressor:
        _dense(call[].y, MEMBER_F32, "y", estimator)
    else:
        _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
        if outputs == 1 and call[].classes < 1:
            raise Error("ValueError: a " + estimator + " member needs the class count at fit")
    if not indexed and not fp:
        knn_check_metric_input(estimator, slot[].metric, call[].x.data, rows * cols)
    _release_index(slot)
    slot[].fitted = False
    # Borrow, never copy (LIFETIME in the module docstring). A copy a
    # previous import or export left in the slot is dropped.
    slot[].points = List[Float32]()
    slot[].codes = List[Int32]()
    slot[].targets = List[Float32]()
    slot[].fold_base = 0
    slot[].fold_base_rows = 0
    slot[].fold_rows = List[Int64]()
    slot[].points_addr = call[].x.data
    slot[].targets_addr = call[].y.data
    slot[].rows = rows
    slot[].features = cols
    slot[].outputs = outputs
    if fp:
        _fp_fit_rows(slot, call, estimator)  # the admitted rows, owned (sets points, rows, features, fp)
    if indexed:
        _fit_indexed(slot, call, estimator, rows, cols, outputs)
    elif outputs > 1:
        # Several outputs: the RUN's contiguous target columns, copied once.
        _target_columns(slot, call[].y.data, rows, outputs)
    if not slot[].regressor:
        _set_class_counts(slot, call, outputs)
        _present_codes(slot)
    if slot[].kind == NB_KIND_RADIUS_CLASSIFIER:
        _radius_tables(slot, call)
    _search_fit(slot, call, True)  # lane w749a: the tree route's reset and leaf_size
    if not fp:
        _space_fit(slot, call)  # lane w709: metric_params (the fingerprint metrics take none)
    slot[].fitted = True


def _radius_tables(slot: _SlotPtr, call: _CallPtr, imported: Bool = False) raises:
    """THE MEMBER FORM's radius vote tables, once per fit of a RadiusNeighborsClassifier (lane M-NBR; the C-path
    form of bindings/radius_estimators_door.mojo `_class_tables` / `_outlier_tables`): the class values the vote
    writes are each output's codes 0 .. count-1 (the core encoded the labels; the adapter maps an index through
    classes_), and the outlier rule's value and class column per output: 'most_frequent' (NEW word [5] 1) is the
    class index with the most training rows (neighbors/radius_vote.mojo `rn_most_frequent_code`, scikit-learn's
    `np.bincount(y).argmax()`, one histogram per core), none (0) column -1. A label given as the outlier is refused
    by the schema on the C path (it needs the fit's classes, which the member does not see). Serial over the outputs
    (a handful); the histogram is parallel inside."""
    var outputs = slot[].outputs
    var rows = slot[].rows
    var total = slot[].class_off[outputs]
    slot[].class_values = List[Int32](capacity=max(total, 1))
    for j in range(outputs):  # driver-loop: over the outputs
        for c in range(slot[].class_off[j + 1] - slot[].class_off[j]):  # small-loop(one output's classes)
            slot[].class_values.append(Int32(c))
    if len(slot[].class_values) == 0:
        slot[].class_values.append(Int32(0))
    slot[].outlier_values = List[Int32](length=max(outputs, 1), fill=Int32(0))
    slot[].outlier_cols = List[Int](length=outputs, fill=-1)
    if slot[].outlier == 1:
        for j in range(outputs):  # driver-loop: over the outputs, one parallel histogram each
            var code = rn_most_frequent_code(slot[].targets_addr + 4 * j * rows, rows,
                                             slot[].class_off[j + 1] - slot[].class_off[j])
            slot[].outlier_values[j] = Int32(code)
            slot[].outlier_cols[j] = code
    elif slot[].outlier == 2:
        # a GIVEN outlier_label (NEW word [5] 2; lane wire-core3, lack-b3 W-OUTLIER): the core matched it to the fit's
        # classes (core/member_outlier_label.mojo) and hands each output's (class column, code) as the fit's one-array
        # block, int32 2 x outputs (`_outlier_tables`' columns and values, a code being a class index here). A FIT
        # (`imported` False) reads that block and keeps a copy (`outlier_given`, which the walk saves); an IMPORT
        # (a loaded model, a hand-over, a set_params carry) reads the copy its walk brought back (leftovers2: it read
        # the fit-only block there, so a load with a given outlier_label was refused)
        if not imported:
            if call[].array_count != 1 or call[].arrays == 0:
                raise Error("member ABI: a " + _name(slot) + " fit with a given outlier_label reads its (column, "
                    + "code) block from the core")
            var given = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=MutPointer[
                Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[0])
            slot[].outlier_given = List[Int32](length=2 * outputs, fill=Int32(0))
            for k in range(2 * outputs):  # small-loop(two words per output)
                slot[].outlier_given[k] = given[k]
        elif len(slot[].outlier_given) != 2 * outputs:
            raise Error("ValueError: mojolearn: the fitted " + _name(slot) + " was made with a given outlier_label; "
                + "the restored state holds " + String(len(slot[].outlier_given) // 2) + " of its " + String(outputs)
                + " outputs' (class, code) pairs")
        for j in range(outputs):  # driver-loop: over the outputs
            var col = Int(slot[].outlier_given[2 * j])
            var classes = slot[].class_off[j + 1] - slot[].class_off[j]
            # lane doors-meta D4: column -1 with the code `classes` is a label that is no class (its outlier rows'
            # probabilities zero, the code decoded by the core to the label: core/outlier_label_decode.mojo)
            var outside = col == -1 and Int(slot[].outlier_given[2 * j + 1]) == classes
            if imported and not outside and (col < 0 or col >= classes):
                raise Error("ValueError: mojolearn: the model bytes name outlier class column " + String(col)
                    + " of output " + String(j) + ", which has " + String(classes) + " classes")
            slot[].outlier_cols[j] = col
            slot[].outlier_values[j] = slot[].outlier_given[2 * j + 1]


def _fit_indexed(slot: _SlotPtr, call: _CallPtr, estimator: String, rows: Int, cols: Int, outputs: Int) raises:
    """A fit under a host row index (MEMBER_CAN_ROW_INDEX, lane
    vdf-scope-cluster2a). THE FOLD INDEX on the fold route (`_fold_route`):
    the whole X found in (or put once into) the scope's cache, the fold's row
    numbers put for this call, and the resident index built from them ON THE
    DEVICE (NB_OP_INDEX_PREPARE_FOLD: the same rows in the same order as the
    host gather, so the same index words and the same neighbours); no host
    points, no per-fold upload of X. Otherwise the fold's points are gathered
    once into the slot (row tasks). Either way the fold's targets (rows x
    outputs words) are gathered into the slot (row tasks), then laid out as
    the RUN reads them."""
    var wide = _wide_index(call[].row_index, estimator)
    var x = call[].x
    # A cosine fit builds its index on the device too (lane vdf2-tail): the prepare makes the index rows'
    # zero-row test on the device once (NB_FOLD_TEST_COSINE) and the resident index keeps its word, which every later
    # cosine search plan takes in place of the host scan of index words a fold-built index does not have
    # (neighbors/estimator.mojo `_knn_search_plan(index_zero_row=)`); host query rows are still scanned there.
    # A Jensen-Shannon fit builds its index on the device too (lane vdf2-tail): its X >= 0 refusal is a FIT
    # refusal (the class refuses at fit), made by the prepare on the gathered device rows (the third status
    # word, `knn_refuse_metric_status`: `knn_check_metric_input`'s words), in the host path's order (the
    # range refusal, then the sign, then the finite test).
    if _fold_route(slot, call):
        var fold = _put_fold(call, wide, rows)
        var store = kmeans_fold_store_ref(call[].route.mode, call[].route.vendor)
        var status = List[Int32](length=3, fill=Int32(0))
        var metric_test = NB_FOLD_TEST_NONE
        if slot[].metric == KNN_DIST_COSINE:
            metric_test = NB_FOLD_TEST_COSINE
        elif slot[].metric == KNN_DIST_JS:
            metric_test = NB_FOLD_TEST_JS
        var handle = 0
        try:
            handle = nb_index_prepare_fold_call(call[].route.entry.call, Int(status.unsafe_ptr()), fold, rows, cols,
                                                metric_test)
        finally:
            arena_cache_free(store, fold.index)
        if handle == 0:
            if status[1] != 0:
                raise Error("IndexError: a " + estimator + " member's row index holds a row outside X's "
                            + String(x.rows) + " rows")
            knn_refuse_metric_status(estimator, Int(status[2]))
            raise Error("ValueError: Input X contains NaN or infinity.")
        slot[].handle = handle
        slot[].handle_entry = call[].route.entry
        # The resident index holds the fold's rows. `points_addr` names the
        # borrowed base only as the entries' non-null index word: a metric on
        # this route reads no host index rows (`_fold_route`); a re-mint or an
        # export gathers the rows first (`_own_points`).
        slot[].fold_base = x.data
        slot[].fold_base_rows = x.rows
        slot[].points_addr = x.data
    else:
        slot[].points = List[Float32](length=max(rows * cols, 1), fill=Float32(0.0))
        _gather_rows(x.data, x.rows, cols, wide, rows, Int(slot[].points.unsafe_ptr()), estimator)
        slot[].points_addr = Int(slot[].points.unsafe_ptr())
        knn_check_metric_input(estimator, slot[].metric, slot[].points_addr, rows * cols)
    # The targets: words of y's rows (float32 targets or int32 codes).
    # care-classical (2026-12-08): one regressor output is gathered straight into the slot's own targets (words are
    # copied, never converted): before, into an int32 temporary, then a second rows-word copy into `targets`, per fold
    # fit. The fold's row list moves into the slot by swap (`fold_rows` was emptied above), where it was copied.
    if outputs == 1 and slot[].regressor:
        slot[].targets = List[Float32](length=max(rows, 1), fill=Float32(0.0))
        _gather_rows(call[].y.data, call[].y.rows, 1, wide, rows, Int(slot[].targets.unsafe_ptr()), estimator)
        slot[].targets_addr = Int(slot[].targets.unsafe_ptr())
        if slot[].fold_base != 0:
            swap(slot[].fold_rows, wide)  # rows x 8 bytes: the export's gather list
        _ = len(wide)
        return
    var gathered = List[Int32](length=max(rows * outputs, 1), fill=Int32(0))
    _gather_rows(call[].y.data, call[].y.rows, outputs, wide, rows, Int(gathered.unsafe_ptr()), estimator)
    if slot[].fold_base != 0:
        swap(slot[].fold_rows, wide)  # rows x 8 bytes: the export's gather list
    _ = len(wide)
    if outputs > 1:
        _target_columns(slot, Int(gathered.unsafe_ptr()), rows, outputs)
        _ = len(gathered)
    else:
        slot[].codes = gathered^
        slot[].targets_addr = Int(slot[].codes.unsafe_ptr())


def _target_columns(slot: _SlotPtr, source: Int, rows: Int, outputs: Int):
    """THE 2-D y (lane w3f3-k): the caller's rows x `outputs` targets at
    `source` as the k-NN RUN reads them, `outputs` contiguous columns of
    `rows` words (POLICY 6 of neighbors/estimator.mojo; the estimator's own
    fit makes the same layout with `knn_transpose_targets_run`), owned by the
    slot (codes for the classifier, float32 targets for the regressor). An
    exact copy, once per fit of a multi-output y. Parallel: each task moves
    its own rows."""
    var count = rows * outputs
    var tasks = max(host_predict_task_count_work(rows, count), 1)
    var chunk = host_predict_chunk(rows, tasks)
    if slot[].regressor:
        slot[].targets = List[Float32](length=count, fill=Float32(0.0))
        var dst_f = _F32P(unsafe_from_address=Int(slot[].targets.unsafe_ptr()))
        var src_f = _F32P(unsafe_from_address=source)

        def _move_f(t: Int) {imm dst_f, imm src_f, imm rows, imm outputs, imm chunk}:
            var lo = t * chunk
            var hi = min(lo + chunk, rows)
            for i in range(lo, hi):  # member fit: this task's rows, one word per output
                for j in range(outputs):
                    dst_f.unsafe_store(j * rows + i, src_f.unsafe_load(i * outputs + j))

        if tasks <= 1:
            _move_f(0)
        else:
            host_parallelize(_move_f, tasks)
        slot[].targets_addr = Int(slot[].targets.unsafe_ptr())
        return
    slot[].codes = List[Int32](length=count, fill=Int32(0))
    var dst_i = _I32P(unsafe_from_address=Int(slot[].codes.unsafe_ptr()))
    var src_i = _I32P(unsafe_from_address=source)

    def _move_i(t: Int) {imm dst_i, imm src_i, imm rows, imm outputs, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for i in range(lo, hi):  # member fit: this task's rows, one code per output
            for j in range(outputs):
                dst_i.unsafe_store(j * rows + i, src_i.unsafe_load(i * outputs + j))

    if tasks <= 1:
        _move_i(0)
    else:
        host_parallelize(_move_i, tasks)
    slot[].targets_addr = Int(slot[].codes.unsafe_ptr())


def _request(slot: _SlotPtr, call: _CallPtr) raises -> KnnQueryRequest:
    """One query's typed request, with the estimator's predict checks (its
    width and k wording) and the resident index of a device route."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    _whole(call, estimator)
    # THE FOLD QUERIES (`_indexed_query`): the queries are the fold's rows of
    # the scope's resident X, gathered on the device by the resident entry.
    var folded = slot[].query_fold.has_fold != 0
    if not folded:
        _dense(call[].x, MEMBER_F32, "X", estimator)
    knn_check_width(call[].x.cols, slot[].features)
    if slot[].k < 1 or slot[].k > slot[].rows:
        raise Error("mojolearn: n_neighbors must be in [1, " + String(slot[].rows) + "], got " + String(slot[].k))
    if not folded:
        knn_check_metric_input(estimator, slot[].metric, call[].x.data, call[].x.rows * call[].x.cols)
    var request = KnnQueryRequest(_search_points(slot), 0 if folded else call[].x.data, slot[].rows, call[].x.rows,
        slot[].features, slot[].k, slot[].query_tile,
        KnnDistWords(slot[].metric, slot[].metric_arg, slot[].weights))
    if folded:
        request.fold = slot[].query_fold.copy()
    var route = call[].route
    if route.vendor != 0:
        # The index stays on the device: minted at this state's first query
        # (the estimator's own rule), reused while the state keeps its fit.
        # Lane M-NBR (loop-cluster-RESULT.md doubt 1): the mint runs under the slot's lock word, as THE SHARED
        # INDEX's (`_resident_handle`): two threads' first queries on one state mint once (before: a plain read and
        # write of `slot.handle`, so both minted and one device copy leaked). No finite test here: the C path's
        # admission scanned X at fit (status address 0, as before).
        request.handle = _resident_handle(slot, route, False)
        # A fold-built index was gathered into the slot by the mint (`_own_points`): read its words from there.
        request.index = _search_points(slot)
        request.resident = True
    return request^


def _fold_outcome(outcome: KnnQueryOutcome, slot: _SlotPtr) raises:
    """A fold query's range word (the entry's device gather of the query
    rows): an index outside X is refused in the member's words."""
    if outcome.range_status != 0:
        raise Error("IndexError: a " + _name(slot) + " member's row index holds a row outside X")
    knn_refuse_metric_status(_name(slot), outcome.metric_status)  # lane vdf-scope-cluster8: Jensen-Shannon


def _query(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """PREDICT / PREDICT_PROBA of a member-form state. With metric_params (lane w709) X is moved into the metric's space
    first, and the caller's view is restored whether the query returns or raises; one compare for every other state."""
    if not slot[].space.on():
        _answer(slot, call, operation)
        return
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    var estimator = _name(slot)
    _whole(call, estimator)
    var x = call[].x
    _dense(x, MEMBER_F32, "X", estimator)
    knn_check_width(x.cols, slot[].features)
    var held = List[Float32]()
    call[].x = _space_query(slot, call, x, held)
    try:
        _answer(slot, call, operation)
    finally:
        call[].x = x
    _ = len(held)  # the moved queries, read through call.x above


def _answer(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    if operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    else:
        _predict_proba(slot, call)


def _indexed_query(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """PREDICT / PREDICT_PROBA under a host row index (MEMBER_CAN_ROW_INDEX,
    lane vdf-scope-cluster2a). THE FOLD QUERIES on the fold route: the whole
    X found in (or put once into) the scope's cache, the fold's row numbers
    put for this call and freed after it, and the resident entry gathers the
    query rows on the device (`NbFold`, the entry's existing fold form): no
    host gather, no per-fold upload of X. Otherwise the fold's query rows are
    gathered once on the host (row tasks) and run as plain host words. The
    caller's views are restored whether the query returns or raises."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads every column of X (no column index)")
    if slot[].fp:
        raise Error("TypeError: a " + estimator + " member queries fingerprint rows whole (no row index)")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var index = call[].row_index
    var x = call[].x
    var n = index.rows
    var wide = _wide_index(index, estimator)
    if _fold_route(slot, call):
        var fold = _put_fold(call, wide, n)
        var store = kmeans_fold_store_ref(call[].route.mode, call[].route.vendor)
        var queries = MemberMatrix(fold.base, n, x.cols)
        queries.home = MEMBER_HOME_DEVICE
        call[].x = queries
        call[].row_index = MemberMatrix()
        slot[].query_fold = fold.copy()
        try:
            _query(slot, call, operation)
        finally:
            call[].x = x
            call[].row_index = index
            slot[].query_fold = NbFold.none()
            arena_cache_free(store, fold.index)
        _ = len(wide)
        return
    var rows = List[Float32](length=max(n * x.cols, 1), fill=Float32(0.0))
    _gather_rows(x.data, x.rows, x.cols, wide, n, Int(rows.unsafe_ptr()), estimator)
    call[].x = MemberMatrix(Int(rows.unsafe_ptr()), n, x.cols)
    call[].row_index = MemberMatrix()
    try:
        _query(slot, call, operation)
    finally:
        call[].x = x
        call[].row_index = index
    _ = len(rows) + len(wide)


def _predict(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    if slot[].fp:
        _fp_predict(slot, call, estimator)  # the fingerprint metrics (lane parity-large-a)
        return
    if _search_kind(slot, slot[].k, call[].x.rows) != NEIGHBOR_ALGORITHM_BRUTE:
        # THE TREE ROUTE (lane w749a): the tree's neighbours, then the neighbours table's vote on them (the
        # fingerprint route's form, `_fp_vote`: the search and the vote as two steps). One compare otherwise.
        _fp_predict(slot, call, estimator)
        return
    slot[].search.ran_other(0)
    slot[].searched = True
    var request = _request(slot, call)
    var rows = call[].x.rows
    var entry = call[].route.entry.call
    var outcome = KnnQueryOutcome()
    # THE 2-D y (lane w3f3-k): the entry writes rows x outputs, row-major.
    var outputs = slot[].outputs
    if slot[].regressor:
        _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one value per row of X"
                        + (String("") if outputs == 1 else String(" and output")))
        outcome = knn_regress_run(entry, request, slot[].targets_addr, call[].dst.data, outputs)
    else:
        _dense(call[].dst, MEMBER_I32, "the prediction buffer (class codes)", estimator)
        if call[].dst.rows != rows or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one class code per row of X"
                        + (String("") if outputs == 1 else String(" and output")))
        outcome = knn_classify_run(entry, request, slot[].targets_addr, call[].dst.data,
            Int(slot[].one_f32.unsafe_ptr()), Int(slot[].uniq.unsafe_ptr()), False, slot[].counts)
    _fold_outcome(outcome, slot)
    slot[].report_tile = outcome.used  # lane M-NBR: `used_query_tile_`, as the estimator's predict reports it


def _counts_total(slot: _SlotPtr) -> Int:
    """The sum of the state's class counts (the vote's probability block width; a handful of outputs)."""
    var total = 0
    for j in range(len(slot[].counts)):  # small-loop(the outputs' class counts)
        total += slot[].counts[j]
    return total


def _fp_predict(slot: _SlotPtr, call: _CallPtr, estimator: String) raises:
    """`_predict` of a fingerprint-metric state (lane parity-large-a): the same output checks, then `_fp_vote`."""
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    _whole(call, estimator)
    var rows = call[].x.rows
    var outputs = slot[].outputs
    if slot[].regressor:
        _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one value per row of X"
                        + (String("") if outputs == 1 else String(" and output")))
        _fp_vote(slot, call, estimator, 0, 0, False, call[].dst.data)
        return
    _dense(call[].dst, MEMBER_I32, "the prediction buffer (class codes)", estimator)
    if call[].dst.rows != rows or call[].dst.cols != outputs:
        raise Error("ValueError: the prediction buffer holds one class code per row of X"
                    + (String("") if outputs == 1 else String(" and output")))
    # the vote writes both outputs of the classifier (the door's): the probabilities into this call's scratch, rows x
    # the class counts' sum (the door's `proba` of nq * total words)
    var proba = List[Float32](length=max(rows * _counts_total(slot), 1), fill=Float32(0.0))
    _fp_vote(slot, call, estimator, call[].dst.data, Int(proba.unsafe_ptr()), False, 0)
    _ = len(proba)


def _predict_proba(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    if slot[].regressor:
        member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
    if slot[].fp:
        _fp_predict_proba(slot, call, estimator)  # the fingerprint metrics (lane parity-large-a)
        return
    if _search_kind(slot, slot[].k, call[].x.rows) != NEIGHBOR_ALGORITHM_BRUTE:
        _fp_predict_proba(slot, call, estimator)  # THE TREE ROUTE (lane w749a), as `_predict`
        return
    slot[].search.ran_other(0)
    slot[].searched = True
    if slot[].outputs > 1:
        _predict_proba_outputs(slot, call)
        return
    var request = _request(slot, call)
    var rows = call[].x.rows
    var classes = slot[].classes
    var present = len(slot[].present)
    _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != classes:
        raise Error("ValueError: the probability buffer holds one row of " + String(classes)
            + " class probabilities per row of X")
    var target = call[].dst.data
    if present != classes:
        # Some class is absent from the fitted rows: the entry writes the
        # present classes' columns, scattered below into the class columns.
        if len(slot[].proba) < rows * present:
            slot[].proba = List[Float32](length=rows * present, fill=Float32(0.0))
        target = Int(slot[].proba.unsafe_ptr())
    var outcome = knn_classify_run(call[].route.entry.call, request, slot[].targets_addr,
        Int(slot[].one_i32.unsafe_ptr()), target, Int(slot[].uniq.unsafe_ptr()), True, slot[].counts)
    _fold_outcome(outcome, slot)
    slot[].report_tile = outcome.used  # lane M-NBR: `used_query_tile_`, as the estimator's predict reports it
    if present == classes:
        return
    var dst_ptr = _F32P(unsafe_from_address=call[].dst.data)
    var src_ptr = _F32P(unsafe_from_address=target)
    var present_ptr = _I32P(unsafe_from_address=Int(slot[].present.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(rows, rows * classes), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _scatter(t: Int) {imm dst_ptr, imm src_ptr, imm present_ptr, imm rows, imm classes, imm present, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # member predict_proba: this task's rows
            for c in range(classes):
                dst_ptr.unsafe_store(r * classes + c, Float32(0.0))
            for j in range(present):
                dst_ptr.unsafe_store(r * classes + Int(present_ptr.unsafe_load(j)),
                    src_ptr.unsafe_load(r * present + j))

    if tasks <= 1:
        _scatter(0)
    else:
        host_parallelize(_scatter, tasks)


def _fp_predict_proba(slot: _SlotPtr, call: _CallPtr, estimator: String) raises:
    """`_predict_proba` of a fingerprint-metric state, one output or several (lane parity-large-a): the vote's
    per-output blocks of the present classes (rows x the output's present count, output after output: the layout of
    the member form's own vote) into this call's scratch, then placed into `dst` (rows x the class counts' sum, each
    output's columns in turn, an absent class 0), as `_predict_proba_outputs` places them. Parallel over rows."""
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    _whole(call, estimator)
    var rows = call[].x.rows
    var outputs = slot[].outputs
    var width = slot[].class_off[outputs]
    var present = slot[].present_off[outputs]
    _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the probability buffer holds one row of " + String(width)
            + " class probabilities" + (String("") if outputs == 1 else String(" (every output's)")) + " per row of X")
    var blocks = List[Float32](length=max(rows * present, 1), fill=Float32(0.0))
    var labels = List[Int32](length=max(rows * outputs, 1), fill=Int32(0))
    _fp_vote(slot, call, estimator, Int(labels.unsafe_ptr()), Int(blocks.unsafe_ptr()), True, 0)
    var dst_ptr = _F32P(unsafe_from_address=call[].dst.data)
    var src_ptr = _F32P(unsafe_from_address=Int(blocks.unsafe_ptr()))
    var present_ptr = _I32P(unsafe_from_address=Int(slot[].present.unsafe_ptr()))
    var class_off = _IntP(unsafe_from_address=Int(slot[].class_off.unsafe_ptr()))
    var present_off = _IntP(unsafe_from_address=Int(slot[].present_off.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(rows, rows * width), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _place(t: Int) {imm dst_ptr, imm src_ptr, imm present_ptr, imm class_off, imm present_off, imm rows,
                        imm outputs, imm width, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # member predict_proba: this task's rows
            for c in range(width):
                dst_ptr.unsafe_store(r * width + c, Float32(0.0))
            for j in range(outputs):
                var first = present_off.unsafe_load(j)
                var m = present_off.unsafe_load(j + 1) - first
                var block = rows * first + r * m
                var column = r * width + class_off.unsafe_load(j)
                for q in range(m):
                    dst_ptr.unsafe_store(column + Int(present_ptr.unsafe_load(first + q)),
                        src_ptr.unsafe_load(block + q))

    if tasks <= 1:
        _place(0)
    else:
        host_parallelize(_place, tasks)
    _ = len(blocks)  # read through src_ptr above
    _ = len(labels)


def _predict_proba_outputs(slot: _SlotPtr, call: _CallPtr) raises:
    """THE 2-D y's predict_proba (lane w3f3-k): the entry's per-output
    blocks (rows x the output's present classes, output after output,
    neighbors/estimator.mojo `out_proba_ptr`) into `dst`, rows x the class
    counts' sum, each output's columns in turn (layout 4: scikit-learn's
    list of per-output probabilities side by side); a class absent from the
    fitted rows has probability 0. Parallel over rows."""
    var estimator = _name(slot)
    var request = _request(slot, call)
    var rows = call[].x.rows
    var outputs = slot[].outputs
    var width = slot[].class_off[outputs]
    var present = slot[].present_off[outputs]
    _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the probability buffer holds one row of " + String(width)
            + " class probabilities (every output's) per row of X")
    if len(slot[].proba) < rows * present:
        slot[].proba = List[Float32](length=rows * present, fill=Float32(0.0))
    var target = Int(slot[].proba.unsafe_ptr())
    var outcome = knn_classify_run(call[].route.entry.call, request, slot[].targets_addr,
        Int(slot[].one_i32.unsafe_ptr()), target, Int(slot[].uniq.unsafe_ptr()), True, slot[].counts)
    _fold_outcome(outcome, slot)
    slot[].report_tile = outcome.used  # lane M-NBR: `used_query_tile_`
    var dst_ptr = _F32P(unsafe_from_address=call[].dst.data)
    var src_ptr = _F32P(unsafe_from_address=target)
    var present_ptr = _I32P(unsafe_from_address=Int(slot[].present.unsafe_ptr()))
    var class_off = _IntP(unsafe_from_address=Int(slot[].class_off.unsafe_ptr()))
    var present_off = _IntP(unsafe_from_address=Int(slot[].present_off.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(rows, rows * width), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _scatter(t: Int) {imm dst_ptr, imm src_ptr, imm present_ptr, imm class_off, imm present_off, imm rows,
                          imm outputs, imm width, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # member predict_proba: this task's rows
            for c in range(width):
                dst_ptr.unsafe_store(r * width + c, Float32(0.0))
            for j in range(outputs):
                var first = present_off.unsafe_load(j)
                var m = present_off.unsafe_load(j + 1) - first
                var block = rows * first + r * m
                var column = r * width + class_off.unsafe_load(j)
                for q in range(m):
                    dst_ptr.unsafe_store(column + Int(present_ptr.unsafe_load(first + q)),
                        src_ptr.unsafe_load(block + q))

    if tasks <= 1:
        _scatter(0)
    else:
        host_parallelize(_scatter, tasks)


def _door_handle(slot: _SlotPtr, call: _CallPtr) raises -> Int:
    """THE SHARED INDEX of a device route (moved from bindings/neighbors_knn_native_door.mojo
    `_resident_handle`): the state's one resident copy of its points, prepared at its first query (or
    `kneighbors`) and reused by every later one; a copy another image minted is released through its minter
    and this image prepares its own (`identical` and `fast` keep separate registries). The prepare that mints
    tests the points behind its one upload: a non-finite index is refused in `admitted_finite_refuse`'s words
    and nothing is held (the copy it made, if any, released). A reused handle is never tested again. 0 on
    the CPU column, which keeps none.
    THREADS (wave 7 round 3, lane R3-NEI): door-route queries run with the GIL released, two at once on one
    state (two threads predicting on one model). A minted handle is read with one acquire load (the repeated
    call's only cost); the mint, and a foreign copy's release, run once under the slot's own lock word
    (`mint_lock`, waited on with a yield: the holder uploads the index), re-checked inside. Before, two first
    queries both prepared and both wrote `handle`: one device copy was never released, and a torn
    `handle` / `handle_entry` pair could release the copy the other thread was searching."""
    var route = call[].route
    if slot[].fp:
        raise Error("member ABI: a " + _name(slot) + " member fitted on fingerprint rows keeps no resident index")
    if route.vendor == 0:
        return 0
    return _resident_handle(slot, route, True)


def _resident_handle(slot: _SlotPtr, route: DeviceRoute, test: Bool) raises -> Int:
    """THE MINT of the state's one resident index on the route's device, for every query form (lane M-NBR: one
    body for `_door_handle` and the member form's `_request`, whose own unlocked copy minted twice under two
    threads). A minted handle of this route's entry is read with one acquire load; otherwise, under the slot's
    `mint_lock`, a copy another image minted is released through its minter and this image prepares its own.
    `test`: the prepare tests the points behind its upload (the door form; a non-finite index is refused in
    `admitted_finite_refuse`'s words and nothing is held); the member form passes no status word (its fit's
    admission scanned X), as before.
    LOCK ORDER (lane AUDIT-P3-M-NBR): the mint takes the device-work lock (core/device_work_lock.mojo, re-entrant)
    BEFORE the slot's `mint_lock`, so every path takes the two in one order: the C path's `member_call` already
    holds the device lock (this take is a nested level: one load, one add), and the Python door's form (no work
    address on its member ref; the prepare entry takes the device lock inside) took `mint_lock` first and the
    device lock second, the reverse order, a deadlock of two threads meeting on one state. Paid on the mint only
    (once per state and route): the minted handle's acquire load above returns before any lock."""
    var cell = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(UnsafePointer(to=slot[].handle)))
    var seen = Int(Atomic.load[ordering=Ordering.ACQUIRE](cell))
    if seen != 0 and entry_ref_same(slot[].handle_entry, route.entry):
        return seen
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(UnsafePointer(to=slot[].mint_lock)))
    var handle = 0
    var device = DeviceWorkHold(device_work_at(route.vendor))
    try:
        _resident_mint(slot, route, test, lock, cell, handle)
    finally:
        device.give()  # named after the mint: the hold lives to here (AGENTS.md part 6)
    return handle


def _resident_mint(slot: _SlotPtr, route: DeviceRoute, test: Bool, lock: MutPointer[Int64, MutUntrackedOrigin],
                   cell: MutPointer[Int64, MutUntrackedOrigin], mut handle: Int) raises:
    """`_resident_handle`'s locked section, under the device-work lock its caller holds: the re-check, a foreign
    copy's release, the prepare (and its test), the publication."""
    shared_slot_wait_lock(lock)
    try:
        if slot[].handle != 0 and not entry_ref_same(slot[].handle_entry, route.entry):
            _release_index(slot)
        handle = slot[].handle
        if handle == 0:
            # A fold-built index (the row-index fit) is re-minted from its host rows;
            # borrowed points are minted from the caller's words, never copied.
            if slot[].fold_base != 0:
                _own_points(slot)
            var status = List[Int32](length=1, fill=Int32(0))
            handle = nb_index_prepare_call(route.entry.call, _search_points(slot),
                Int(status.unsafe_ptr()) if test else 0, slot[].rows, slot[].features)
            var word = Int(status[0])
            _ = status^
            if word != 0:
                if handle != 0:
                    try:
                        nb_index_release_call(route.entry.call, handle)
                    except:
                        pass
                admitted_finite_refuse(word, _name(slot))
            slot[].handle_entry = route.entry
            Atomic.store[ordering=Ordering.RELEASE](cell, Int64(handle))
    finally:
        shared_slot_unlock(lock)


def _door_counts(slot: _SlotPtr, call: _CallPtr, estimator: String, mut total: Int) raises -> List[Int]:
    """The `call.classes` class counts the caller counted for this call (the door's per-call count of
    `_classes_list`), as this call's own list (the door built the same list per call), and the check that
    the call's class-set buffer `call.y` holds their sum. `total` receives the sum. The entry votes on as
    many outputs as there are counts, as it did for the door (the door handed it the list it counted); a
    count list LONGER than the fitted outputs is refused: the door's entry read the labels and wrote the
    prediction past the ends of the fitted `_y_cols` and its own output (audit lane L4e, wave 6)."""
    var n = call[].classes
    if n < 0 or n > slot[].outputs:
        raise Error("TypeError: neighbor classes must be the native list fit stored")
    if n > 0 and call[].class_counts == 0:
        raise Error("ValueError: a " + estimator + " member needs each output's class count")
    var counts = List[Int](capacity=max(n, 1))
    total = 0
    if n > 0:
        var given = _IntP(unsafe_from_address=call[].class_counts)
        for j in range(n):  # small-loop(the outputs' class counts)
            var count = given.unsafe_load(j)
            counts.append(count)
            total += count
    if not call[].y.dense_host(MEMBER_I32) or call[].y.rows * call[].y.cols < max(total, 1):
        raise Error("TypeError: a " + estimator + " member's query writes the class set to the caller's int32 "
            + "buffer `y` of the counts' sum")
    return counts^


def _door_fp_query(slot: _SlotPtr, call: _CallPtr, operation: Int, k: Int, weights: Int) raises:
    """THE FINGERPRINT ROUTE's query (NB_ROUTE_FP; moved from bindings/neighbors_fp_knn_door.mojo
    `_fp_neighbors` + `knn_fp_classify` / `knn_fp_regress`): the `k` nearest fitted rows of every query from
    the fingerprint search (its MinMax query-count check with the estimator's name), then the neighbors
    table's vote on those neighbours. The two neighbour buffers and the output the call does not ask for are
    made per query, as the door made them (the vote writes both outputs of the classifier)."""
    var estimator = _name(slot)
    var x = call[].x
    if x.home != MEMBER_HOME_HOST or x.cols != slot[].features:
        raise Error("TypeError: a " + estimator + " member reads fingerprint queries as host words of the "
            + "fitted width")
    var nq = x.rows
    var rows = FpRows(x.data, slot[].points_addr, nq, slot[].rows, x.cols, slot[].fp_metric)
    var dist = List[Float32](length=max(nq * k, 1), fill=Float32(0.0))
    var idx = List[Int32](length=max(nq * k, 1), fill=Int32(0))
    var dist_address = Int(dist.unsafe_ptr())
    var idx_address = Int(idx.unsafe_ptr())
    fp_knn_fitted_run(XnDriver(call[].route.second.call), rows, dist_address, idx_address, k, estimator)
    var entry = call[].route.entry.call
    var outputs = slot[].outputs
    if slot[].regressor:
        _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
        if call[].dst.rows != nq or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one value per row of X and output")
        knn_vote_regress_run(entry, dist_address, idx_address, slot[].targets_addr, call[].dst.data, slot[].rows,
            nq, k, outputs, weights)
    else:
        var total = 0
        var counts = _door_counts(slot, call, estimator, total)
        var uniq = call[].y.data
        if operation == MEMBER_OP_PREDICT:
            _dense(call[].dst, MEMBER_I32, "the prediction buffer (labels)", estimator)
            if call[].dst.rows != nq or call[].dst.cols != outputs:
                raise Error("ValueError: the prediction buffer holds one label per row of X and output")
            var proba = List[Float32](length=max(nq * total, 1), fill=Float32(0.0))
            knn_vote_classify_run(entry, dist_address, idx_address, slot[].targets_addr, call[].dst.data,
                Int(proba.unsafe_ptr()), uniq, slot[].rows, nq, k, False, counts, weights)
            _ = len(proba)
        else:
            _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
            if call[].dst.rows != nq or call[].dst.cols != total:
                raise Error("ValueError: the probability buffer holds every output's class probabilities "
                    + "per row of X")
            var labels = List[Int32](length=max(nq * outputs, 1), fill=Int32(0))
            knn_vote_classify_run(entry, dist_address, idx_address, slot[].targets_addr, Int(labels.unsafe_ptr()),
                call[].dst.data, uniq, slot[].rows, nq, k, True, counts, weights)
            _ = len(labels)
    _ = len(dist) + len(idx)
    call[].value = -1.0


def _door_query(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """THE DOOR ROUTE's PREDICT / PREDICT_PROBA (NB_ROUTE_DOOR; moved from
    bindings/neighbors_knn_native_door.mojo `_classify_on` / `_reg_predict_on` with `knn_query_unpack` and
    `knn_query_refuse`): this call's words, the door's request, one entry call, the door's refusals in its
    order. Per query row and per neighbour nothing is added: the entry runs as the door called it."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    if not slot[].door_route:
        raise Error("member ABI: a " + estimator + " member queries on the door's form only after a door-form fit")
    if slot[].kind >= NB_KIND_RADIUS_CLASSIFIER:
        raise Error("member ABI: a " + estimator + " member votes on its radius rows (NB_QUERY_RADIUS_VOTE), "
            + "never on k nearest neighbours")
    if operation == MEMBER_OP_PREDICT_PROBA and slot[].regressor:
        member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
    # Seven words: the six (kind, n_neighbors, metric, metric argument, weights, query_tile), THE FAMILY WORD.
    var family = _door_word(call, 7, estimator)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    if slot[].fp:
        _door_fp_query(slot, call, operation, Int(words[1]), Int(words[4]))
        return
    # (w520-s2: scikit-learn's minkowski rule on this call's metric word, as at NEW; one compare per call)
    var dist = KnnDistWords(knn_effective_metric_code(Int(words[2]), words[3]), words[3], Int(words[4]))
    var folded = (family & NB_QUERY_FOLD) != 0
    var x = call[].x
    var rows = call[].row_index.rows if folded else x.rows
    if folded:
        if x.home != MEMBER_HOME_DEVICE or call[].row_index.home != MEMBER_HOME_DEVICE:
            raise Error("TypeError: a " + estimator + " member reads a fold as device store ids")
    else:
        _whole(call, estimator)
        _dense(x, MEMBER_F32, "X", estimator)
    var request = KnnQueryRequest(slot[].points_addr, 0 if folded else x.data, slot[].rows, rows, slot[].features,
        Int(words[1]), Int(words[5]), dist)
    if folded:
        request.fold = NbFold(1, x.data, x.rows, call[].row_index.data)
    var untested = (call[].flags & MEMBER_X_UNTESTED) != 0
    var entry = call[].route.entry.call
    if call[].route.vendor != 0:
        # THE INDEX STAYS ON THE DEVICE (DEVIATION 3002): minted once per state.
        request.resident = True
        request.handle = _door_handle(slot, call)
        request.device_status = untested
    else:
        # The CPU column's index test while THE INDEX STAMP is unset, and the borrowed queries.
        request.scan_index = not slot[].index_scanned
        request.scan_queries = untested
    var outputs = slot[].outputs
    var outcome = KnnQueryOutcome()
    if slot[].regressor:
        _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one value per row of X and output")
        outcome = knn_regress_run(entry, request, slot[].targets_addr, call[].dst.data, outputs)
    else:
        var total = 0
        var counts = _door_counts(slot, call, estimator, total)
        var uniq = call[].y.data
        if operation == MEMBER_OP_PREDICT:
            _dense(call[].dst, MEMBER_I32, "the prediction buffer (labels)", estimator)
            if call[].dst.rows != rows or call[].dst.cols != outputs:
                raise Error("ValueError: the prediction buffer holds one label per row of X and output")
            outcome = knn_classify_run(entry, request, slot[].targets_addr, call[].dst.data,
                Int(slot[].one_f32.unsafe_ptr()), uniq, False, counts)
        else:
            _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
            if call[].dst.rows != rows or call[].dst.cols != total:
                raise Error("ValueError: the probability buffer holds every output's class probabilities "
                    + "per row of X")
            outcome = knn_classify_run(entry, request, slot[].targets_addr, Int(slot[].one_i32.unsafe_ptr()),
                call[].dst.data, uniq, True, counts)
    # The door's PACK of the status words (`knn_query_refuse`), in its order.
    if request.scan_index:
        admitted_finite_refuse(outcome.index_status, estimator)
        slot[].index_scanned = True  # THE INDEX STAMP: the scan ran and passed (before any later refusal)
    if folded:
        door_rows_refuse(outcome.status, outcome.range_status, estimator, x.rows)
        knn_refuse_metric_status(estimator, outcome.metric_status)  # lane vdf-scope-cluster8: Jensen-Shannon
    else:
        admitted_finite_refuse(outcome.status, estimator)
    call[].value = Float64(outcome.used)


def _door_family_state(slot: _SlotPtr, call: _CallPtr, estimator: String) raises -> Int:
    """The family queries' shared preamble: a fitted door-route state, and THE FAMILY WORD."""
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before the query")
    if not slot[].door_route:
        raise Error("member ABI: a " + estimator + " member answers the door's queries only after a door-form fit")
    return _door_word(call, 7, estimator)


def _door_kneighbors(slot: _SlotPtr, call: _CallPtr) raises:
    """NB_QUERY_KNEIGHBORS (see its constant). Moved unchanged (file:line at 2ca8738664): the brute request and refusals are
    bindings/parallel_neighbor_worker_door.mojo `neighbor_kneighbors` :207-216 (with `knn_query_unpack`,
    bindings/neighbors_knn_native_door.mojo, and `knn_query_refuse`), the ball cover :191-202, the fingerprint
    search bindings/neighbors_fp_knn_door.mojo `knn_fp_kneighbors` :172-183. Per query row and neighbour
    nothing is added: one entry call, as the door made it."""
    var estimator = _name(slot)
    var family = _door_family_state(slot, call, estimator)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var k = Int(words[1])
    var x = call[].x
    var nq = x.rows
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nq or call[].dst.cols != k:
        raise Error("ValueError: the distance buffer holds k float32 words per row of X")
    if slot[].fp:
        # THE FINGERPRINT ROUTE: the search, then the int32 ids widened into the caller's int64 ids.
        if x.home != MEMBER_HOME_HOST or x.cols != slot[].features:
            raise Error("TypeError: a " + estimator + " member reads fingerprint queries as host words of the "
                + "fitted width")
        if not call[].y.dense_host(MEMBER_I64) or call[].y.rows != nq or call[].y.cols != k:
            raise Error("ValueError: the id buffer holds k int64 words per row of X")
        var rows = FpRows(x.data, slot[].points_addr, nq, slot[].rows, x.cols, slot[].fp_metric)
        var idx = List[Int32](length=max(nq * k, 1), fill=Int32(0))
        fp_knn_fitted_run(XnDriver(call[].route.second.call), rows, call[].dst.data, Int(idx.unsafe_ptr()), k,
            estimator)
        radius_widen_run(Int(idx.unsafe_ptr()), call[].y.data, nq * k)
        _ = len(idx)
        call[].value = -1.0
        return
    _whole(call, estimator)
    _dense(x, MEMBER_F32, "X", estimator)
    if not call[].y.dense_host(MEMBER_I32) or call[].y.rows != nq or call[].y.cols != k:
        raise Error("ValueError: the id buffer holds k 32-bit words per row of X")
    var rbc = (family & NB_KN_RBC) != 0
    # ONE BODY (lane M-NBR): the search and its refusals are `_kneighbors_run`'s, shared with the member form; the
    # door's words, its index stamp and its minted-and-tested shared index as before.
    var used = _kneighbors_run(slot, call, estimator, k, rbc,
        KnnDistWords(knn_effective_metric_code(Int(words[2]), words[3]), words[3], Int(words[4])),
        Int(words[5]), (call[].flags & MEMBER_X_UNTESTED) != 0, not slot[].index_scanned, True, call[].dst.data,
        call[].y.data)
    call[].value = Float64(used)


def _kneighbors_run(slot: _SlotPtr, call: _CallPtr, estimator: String, k: Int, rbc: Bool, dist: KnnDistWords,
                    query_tile: Int, untested: Bool, index_scan: Bool, mint_test: Bool, distances: Int,
                    ids: Int) raises -> Int:
    """THE ONE BODY OF kneighbors' SEARCH (lane M-NBR; the design of lane AUDIT-W1B, C_LIBRARY_PASS3_SPEC.md 9.6 (1)):
    the request over `call.x` (dense float32 host queries, the caller's checks made), the ball cover's search
    (`rbc`: host rows on every image, int32 ids, -1 in an unfilled slot) or the neighbors table's (the state's
    resident index on a device column, minted once by `_resident_handle`, tested behind its upload when
    `mint_test`; the host rows on the CPU column, uint32 ids), the `n_queries x k` float32 distances into
    `distances` and the ids into `ids`; then `knn_query_refuse`'s refusals in its order: the fitted index's host
    scan when `index_scan` (THE INDEX STAMP set the moment it passed), then the queries' finite word (`untested`:
    behind the resident upload, or one host scan). Returns the entry's word (the query tile that ran; the ball
    cover's candidate count). Called by the door form (`_door_kneighbors`, its words as before) and the member form
    (`_member_kneighbors`). Per query row and neighbour nothing is added: one entry call, as before. `estimator`:
    the caller's class name (built once per call by the caller: lane AUDIT-P3-M-NBR, the door form built it twice)."""
    var x = call[].x
    var request = KnnQueryRequest(_search_points(slot), x.data, slot[].rows, x.rows, slot[].features, k,
        0 if rbc else query_tile, dist)
    var entry = call[].route.entry.call
    var outcome = KnnQueryOutcome()
    if rbc:
        # The ball cover reads host rows on every image: no resident handle; the index test while asked.
        request.scan_index = index_scan
        request.scan_queries = untested
        outcome = knn_rbc_search_run(entry, request, ids, distances)
    else:
        if call[].route.vendor != 0:
            # THE SHARED INDEX: the state's one resident copy, minted at its first query.
            request.resident = True
            request.handle = _resident_handle(slot, call[].route, mint_test)
            request.index = _search_points(slot)  # a fold-built index was gathered by the mint
            request.device_status = untested
        else:
            request.scan_index = index_scan
            request.scan_queries = untested
        outcome = knn_search_run(entry, request, distances, ids)
    # `knn_query_refuse` (no fold), in its order.
    if request.scan_index:
        admitted_finite_refuse(outcome.index_status, estimator)
        slot[].index_scanned = True  # THE INDEX STAMP: the scan ran and passed (before any later refusal)
    admitted_finite_refuse(outcome.status, estimator)
    return outcome.used


def _door_radius(slot: _SlotPtr, call: _CallPtr, which: Int) raises:
    """NB_QUERY_RADIUS_COUNT / NB_QUERY_RADIUS_FILL (see their constants). Moved unchanged (file:line at
    2ca8738664): the dense passes are bindings/parallel_neighbor_worker_door.mojo `radius_query_csr` :287-322
    (count, the finite refusal, then fill, the optional row sort and the widening), the fingerprint passes
    bindings/neighbors_fp_radius_door.mojo `_fp_radius_triple` :133-167 (the query's MinMax admission and the
    count; then emit, the optional sort, the widening; its request check stays the caller's, first, as
    there). The radius entries take host addresses: the index is uploaded by the count pass per call, as
    before (no resident radius entry exists)."""
    var estimator = _name(slot)
    var family = _door_family_state(slot, call, estimator)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var r = words[1]
    var x = call[].x
    var nq = x.rows
    var self_query = (family & NB_RADIUS_SELF) != 0
    var starts = call[].y
    if not starts.dense_host(MEMBER_I32) or starts.rows * starts.cols != nq + 1:
        raise Error("ValueError: the row-start buffer holds n_queries + 1 int32 words")
    var edges = 0
    if which == NB_QUERY_RADIUS_FILL:
        edges = Int(words[4])
        # An empty result writes nothing (the outputs may be zero-length arrays at any address).
        if edges > 0 and (not call[].dst.dense_host(MEMBER_I64) or call[].dst.rows * call[].dst.cols < edges
                or not call[].weights.dense_host(MEMBER_F32) or call[].weights.rows * call[].weights.cols < edges):
            raise Error("ValueError: the radius fill writes the edges' int64 ids and float32 distances")
    var sort = (family & NB_RADIUS_SORT) != 0
    if slot[].fp:
        if x.home != MEMBER_HOME_HOST or x.cols != slot[].features:
            raise Error("TypeError: a " + estimator + " member reads fingerprint queries as host words of the "
                + "fitted width")
        var rows = FpRows(slot[].points_addr if self_query else x.data, slot[].points_addr, nq, slot[].rows,
            slot[].features, slot[].fp_metric)
        var off = call[].column_index
        if not off.dense_host(MEMBER_I32):
            raise Error("ValueError: a fingerprint radius query keeps its per-cell offsets in the caller's buffer")
        var driver = XnDriver(call[].route.second.call)
        if which == NB_QUERY_RADIUS_COUNT:
            # `fp_radius_request_check` is the caller's: it runs before the caller sizes the offsets.
            fp_query_admit_run(driver, rows, estimator)
            call[].value = Float64(fp_radius_count_into(driver, rows, starts.data, off.data, r, False))
            return
        if sort and edges > 0:
            # sort_results: each row ascending by distance. The emit pass writes a row's ids ascending, so the
            # segmented sort (the older metrics') breaks a distance tie by the lower index, as they do.
            var ids = List[Int32](length=edges, fill=Int32(0))
            var dist = List[Float32](length=edges, fill=Float32(0.0))
            var sorted_ids = List[Int32](length=edges, fill=Int32(0))
            fp_radius_emit_from(driver, rows, off.data, edges, r, False, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()))
            # lane w530-t16: THE segmented row sort's own entry (it read only the request's row starts and count:
            # the request built here only to carry them is gone)
            row_values_sort_run(driver, starts.data, nq, edges, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()),
                Int(sorted_ids.unsafe_ptr()), call[].weights.data)
            radius_widen_run(Int(sorted_ids.unsafe_ptr()), call[].dst.data, edges)
            _ = len(ids) + len(dist) + len(sorted_ids)
        else:
            var ids = List[Int32](length=max(edges, 1), fill=Int32(0))
            if edges > 0:
                fp_radius_emit_from(driver, rows, off.data, edges, r, False, Int(ids.unsafe_ptr()),
                    call[].weights.data)
            radius_widen_run(Int(ids.unsafe_ptr()), call[].dst.data, edges)
            _ = len(ids)
        return
    _dense(x, MEMBER_F32, "X", estimator)  # the width was the caller's check (`neighbor_features_admit`)
    var request = RadiusRequest(slot[].points_addr, slot[].points_addr if self_query else x.data, starts.data,
        slot[].rows, nq, slot[].features, Int(words[2]), r, words[3], (call[].flags & MEMBER_X_UNTESTED) != 0)
    var entry = call[].route.entry.call
    if which == NB_QUERY_RADIUS_COUNT:
        var count = radius_count_run(entry, request)
        if count.status != 0:
            admitted_finite_refuse(count.status, estimator)
        call[].value = Float64(count.edges)
        return
    # ONE BODY (lane M-NBR): the fill, the optional row sort and the widening are `_radius_fill_wide`'s, shared with
    # the member form's radius query; the same calls in the same order as before.
    _radius_fill_wide(call, request, edges, sort, call[].dst.data, call[].weights.data)


def _radius_fill_wide(call: _CallPtr, request: RadiusRequest, edges: Int, sort: Bool, ids: Int,
                      distances: Int) raises:
    """THE ONE BODY OF A RADIUS QUERY'S SECOND PASS (lane M-NBR; moved from `_door_radius`, unchanged): the fill of
    `edges` int32 ids and float32 distances in CSR order (`radius_fill_run`; nothing for an empty result), under
    `sort` each row by ascending distance (the x_neighbors segmented row sort over `call.route.second`; the fill
    writes a row's ids ascending, so a distance tie breaks by the lower index), and the int32 ids widened into the
    int64 `ids` (`radius_widen_run`); the distances land in `distances`. The int32 ids (and under `sort` the
    unsorted distances and the sorted ids) are this call's temporaries. Called by the door form (`_door_radius`'s
    FILL) and the member form (`_radius_csr`)."""
    var entry = call[].route.entry.call
    if sort and edges > 0:
        var raw_ids = List[Int32](length=edges, fill=Int32(0))
        var raw_dist = List[Float32](length=edges, fill=Float32(0.0))
        var sorted_ids = List[Int32](length=edges, fill=Int32(0))
        radius_fill_run(entry, request, edges, Int(raw_ids.unsafe_ptr()), Int(raw_dist.unsafe_ptr()))
        radius_sort_run(XnDriver(call[].route.second.call), request, edges, Int(raw_ids.unsafe_ptr()),
            Int(raw_dist.unsafe_ptr()), Int(sorted_ids.unsafe_ptr()), distances)
        radius_widen_run(Int(sorted_ids.unsafe_ptr()), ids, edges)
        _ = len(raw_ids) + len(raw_dist) + len(sorted_ids)
    else:
        var raw_ids = List[Int32](length=max(edges, 1), fill=Int32(0))
        radius_fill_run(entry, request, edges, Int(raw_ids.unsafe_ptr()), distances)
        radius_widen_run(Int(raw_ids.unsafe_ptr()), ids, edges)
        _ = len(raw_ids)


def _door_radius_vote(slot: _SlotPtr, call: _CallPtr) raises:
    """NB_QUERY_RADIUS_VOTE (see its constant). Moved unchanged (file:line at 2ca8738664):
    bindings/radius_estimators_door.mojo `_rn_classify` :463-471 (the RnVoteRequest over the search's CSR, the
    fit's codes, class values and outlier values, and NB_OP_RADIUS_CLASSIFY) and `_rn_regress` :536-543
    (`_y_cols` and NB_OP_RADIUS_REGRESS). The training rows are the state's (`slot.rows`: the borrowed targets
    were checked to hold that many columns at the fit, where the door read `n_samples_fit_`, the same count).
    Per query row and neighbour nothing is added: the entry's vote runs as the door called it."""
    var estimator = _name(slot)
    var family = _door_family_state(slot, call, estimator)
    if slot[].kind < NB_KIND_RADIUS_CLASSIFIER:
        raise Error("member ABI: a " + estimator + " member's state votes on no radius rows")
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var nnz = Int(words[1])
    var starts = call[].x
    if not starts.dense_host(MEMBER_I32) or starts.rows * starts.cols < 1:
        raise Error("ValueError: the radius vote reads the int32 row starts (n_queries + 1 words)")
    var nq = starts.rows * starts.cols - 1
    if nnz < 0 or (nnz > 0 and (not call[].y.dense_host(MEMBER_I64) or call[].y.rows * call[].y.cols < nnz
            or not call[].weights.dense_host(MEMBER_F32) or call[].weights.rows * call[].weights.cols < nnz)):
        raise Error("ValueError: the radius vote reads the edges' int64 ids and float32 distances")
    var counts = call[].column_index
    if not counts.dense_host(MEMBER_I32) or counts.rows * counts.cols < max(nq, 1):
        raise Error("ValueError: the radius vote writes one int32 neighbour count per query row")
    var weighted = (family & NB_VOTE_WEIGHTED) != 0
    var skip = (family & NB_RADIUS_SELF) != 0
    var entry = call[].route.entry.call
    if slot[].regressor:
        var outputs = slot[].outputs
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nq or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one value per row of X and output")
        var request = RnVoteRequest(starts.data, call[].y.data, call[].weights.data, slot[].targets_addr,
            call[].dst.data, 0, counts.data, 0, 0, slot[].rows, nq, nnz, outputs, False, weighted, skip, False,
            List[Int](), List[Int]())
        nb_radius_regress_call(entry, request)
        return
    # The classifier: the outputs the caller counted (`_classes_list`), at most the fitted ones (the door's
    # entry read the codes past their end otherwise), and their class counts and outlier columns.
    var n_out = call[].classes
    if n_out < 0 or n_out > slot[].outputs or call[].class_counts == 0:
        raise Error("TypeError: neighbor classes must be the native list fit stored")
    var table = _IntP(unsafe_from_address=call[].class_counts)
    var n_classes = List[Int](capacity=n_out)
    var outlier_cols = List[Int](capacity=n_out)
    var total = 0
    for j in range(n_out):  # small-loop(the outputs' class counts and outlier columns)
        n_classes.append(table.unsafe_load(j))
        outlier_cols.append(table.unsafe_load(n_out + j))
        total += table.unsafe_load(j)
    var values = table.unsafe_load(2 * n_out)
    var outliers = table.unsafe_load(2 * n_out + 1)
    if not call[].dst.dense_host(MEMBER_I32) or call[].dst.rows * call[].dst.cols < max(nq, 1) * n_out:
        raise Error("ValueError: the label buffer holds one int32 label per row of X and output")
    var proba = call[].row_index
    if not proba.dense_host(MEMBER_F32) or proba.rows * proba.cols < max(nq * total, 1):
        raise Error("ValueError: the probability buffer holds every output's class probabilities per row of X")
    var request = RnVoteRequest(starts.data, call[].y.data, call[].weights.data, slot[].targets_addr,
        call[].dst.data, proba.data, counts.data, values, outliers, slot[].rows, nq, nnz, n_out,
        (family & NB_VOTE_PROBA) != 0, weighted, skip, (family & NB_VOTE_OUTLIER) != 0, n_classes^, outlier_cols^)
    nb_radius_classify_call(entry, request)


def _door_index_scan(slot: _SlotPtr, call: _CallPtr) raises:
    """NB_QUERY_INDEX_SCAN (see its constant). Moved unchanged from bindings/radius_estimators_door.mojo `_csr`
    (file:line at 7b534421fe: :319-323, `knn_index_scan_due` then `admitted_finite_refuse(knn_finite_status(
    address, rows * features), name)` then `knn_index_scan_done`): the record is THE INDEX STAMP."""
    var estimator = _name(slot)
    _ = _door_family_state(slot, call, estimator)
    if slot[].index_scanned:
        return
    if slot[].fp:
        raise Error("member ABI: a " + estimator + " member's fingerprint rows have no float index scan")
    admitted_finite_refuse(knn_finite_status(slot[].points_addr, slot[].rows * slot[].features), estimator)
    slot[].index_scanned = True


def _door_family(slot: _SlotPtr, call: _CallPtr) raises:
    """THE DOOR ROUTE's family queries (MEMBER_FAMILY_QUERY on MEMBER_OP_PREDICT, `call.block`)."""
    var which = call[].block
    if which == NB_QUERY_KNEIGHBORS:
        _door_kneighbors(slot, call)
    elif which == NB_QUERY_RADIUS_COUNT or which == NB_QUERY_RADIUS_FILL:
        _door_radius(slot, call, which)
    elif which == NB_QUERY_RADIUS_VOTE:
        _door_radius_vote(slot, call)
    elif which == NB_QUERY_INDEX_SCAN:
        _door_index_scan(slot, call)
    else:
        raise Error("member ABI: a k-NN member has no family query " + String(which))


# ---------------------------------------------------------------- THE MEMBER FORM's queries
# (lane M-NBR, pass 3; C_LIBRARY_PASS3_SPEC.md 2.1, 2.2, 9.6.) A state fitted through the member's own fit (the C
# library's mojolearn_member_fit; `door_route` False) answers the public queries of its class here, from the method's
# keywords (the schema's option words under MEMBER_FIT_OPTIONS; none given: the constructor's values) and its NEW
# words, with the Python door's checks in its order and words, over the SAME bodies as the door form
# (`_kneighbors_run`, `_radius_fill_wide`, the radius vote's entry call). The caller (core/member_host_door.mojo) cast
# and admitted X (its finite scan: no MEMBER_X_UNTESTED on this path) and sized the outputs; X's width and every
# value check of the query are made here. Nothing per row or neighbour is added to any entry.


def _option(call: _CallPtr, at: Int, default: Float64) -> Float64:
    """Option word `at` of this call's method keywords (MEMBER_FIT_OPTIONS: the schema packed every keyword of the
    method, given or default), else `default` (a call made without keywords)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or at >= call[].param_count:
        return default
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[at]


def _lowest_i32(address: Int, count: Int) raises -> Int:
    """The lowest of `count` int32 words (the Python door's one native minimum), split across the host's cores: each
    task its own minimum, merged in task order. 0 words: 0. Once per query, over its ids or its row counts."""
    if count <= 0:
        return 0
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var lows = List[Int32](length=tasks, fill=Int32(2147483647))
    var lows_ptr = _I32P(unsafe_from_address=Int(lows.unsafe_ptr()))
    var src = _I32P(unsafe_from_address=address)

    def _scan(t: Int) {imm lows_ptr, imm src, imm count, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        var low = Int32(2147483647)
        for i in range(lo, hi):  # member query: this task's words
            var v = src.unsafe_load(i)
            if v < low:
                low = v
        lows_ptr.unsafe_store(t, low)

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    var low = Int(lows[0])
    for t in range(1, tasks):  # driver-loop: over the tasks' minima (one word per core)
        low = min(low, Int(lows[t]))
    _ = len(lows)
    return low


def _brute_metric_name(code: Int) -> String:
    """The canonical lower-case name of a brute-force metric code (neighbors/neighbors_knn_run.mojo
    `knn_metric_code`'s rows) that the random ball cover refuses."""
    if code == 0:
        return String("sqeuclidean")
    if code == KNN_DIST_COSINE:
        return String("cosine")
    if code == 6:
        return String("inner_product")
    if code == 8:
        return String("canberra")
    if code == 10:
        return String("correlation")
    if code == 14:
        return String("braycurtis")
    if code == KNN_DIST_JS:
        return String("jensenshannon")
    if code == 13:
        # fast-kernels2: haversine, a fast library's brute-force row
        return String("haversine")
    return String("code ") + String(code)


def _rbc_refuse(slot: _SlotPtr, estimator: String) raises:
    """The random ball cover's metric refusals of a state fitted on a brute-force metric code (kinds 0 to 2), made
    at the query, where Python's `kneighbors` (algorithm='rbc') and every `radius_neighbors` of these classes resolve
    the cover's metric from `metric` and `p` (bindings/neighbors_metric_refusals_door.mojo:14
    `host_archive_rbc_metric_object`): the name refusals are neighbors/neighbors_knn_run.mojo
    `knn_rbc_metric_resolve`'s words for the metric's canonical name (DOUBT: Python shows the name as the user spelled
    it, 'Cosine' where this shows 'cosine'), then Minkowski's p >= 1 (`_rbc_refuse_p`). The radius kinds (3 to 5)
    pack the cover's own code: their schema refused every other name at fit."""
    if slot[].rbc_metric < 0:
        var name = _brute_metric_name(slot[].metric)
        _ = knn_rbc_metric_resolve(estimator, name, "'" + name + "'")
        raise Error("mojolearn " + estimator + ": metric " + name + " has no random ball cover row")
    if slot[].rbc_metric == KNN_DIST_LP:
        _rbc_refuse_p(estimator, slot[].metric_arg)


def _rbc_refuse_p(estimator: String, p: Float64) raises:
    """Minkowski's p on the random ball cover (bindings/neighbors_metric_refusals_door.mojo:44-62, moved here typed;
    the door switches to this body in the Python pass): finite, and at least 1 (the pruning is the triangle
    inequality). p as Python's repr of the float (core/member_schema_text.mojo `schema_float_repr`)."""
    var shown = schema_float_repr(p)
    if p != p or (p > 0.0 and not isfinite(p)):
        raise Error("mojolearn " + estimator + ": metric='minkowski' needs a finite "
            + "p >= 1, got " + shown + ". p = infinity is metric='chebyshev', "
            + "which IS admitted here.")
    if p < 1.0:
        raise Error("mojolearn " + estimator + ": metric='minkowski' with p=" + shown + " is "
            + "REFUSED on the random ball cover. The pruning here IS THE "
            + "TRIANGLE INEQUALITY on the landmark radii, "
            + "and |x|^p is not subadditive below p = 1, "
            + "so Lp at p < 1 is not a metric at all: at p = 1/2 the "
            + "points (0,0), (1,0), (1,1) give a direct distance of 4 "
            + "against a two-leg path of 1 + 1. p >= 1 is admitted and "
            + "p = 1 is Manhattan. Use NearestNeighbors with "
            + "algorithm='brute' for p < 1, which is exact brute force "
            + "and needs no inequality.")


def _member_family(slot: _SlotPtr, call: _CallPtr) raises:
    """THE MEMBER FORM's family queries (MEMBER_FAMILY_QUERY on MEMBER_OP_PREDICT, `call.block`)."""
    var which = call[].block
    # a fingerprint-metric state answers kneighbors and the radius queries through the fingerprint search (lane
    # parity-large-a; was refused "answers the door's form only")
    if which == NB_QUERY_KNEIGHBORS:
        if slot[].kind >= 3:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'kneighbors'")
        _member_kneighbors(slot, call)
    elif which == NB_QUERY_RADIUS_NEIGHBORS:
        _member_radius(slot, call, False)
    elif which == NB_QUERY_RADIUS_GRAPH:
        _member_radius(slot, call, True)
    elif which == NB_QUERY_KNEIGHBORS_GRAPH:
        if slot[].kind >= 3:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'kneighbors_graph'")
        _member_kneighbors_graph(slot, call)
    elif which == NB_QUERY_SPACE_ROWS:
        _member_space_rows(slot, call)  # lane w709
    else:
        raise Error("member ABI: a k-NN member's member form has no family query " + String(which))


def _member_family_outputs(slot: _SlotPtr, call: _CallPtr) raises:
    """THE MEMBER FORM's size of a family query (lane fix-classical): the core asks a query with no schema size rule AS
    ITSELF (core/member_host_door.mojo `member_host_call_result`: MEMBER_OP_OUTPUTS with MEMBER_FAMILY_QUERY, `block`
    the query, the call's option words under MEMBER_FIT_OPTIONS) and sizes it only when the member answers its rows.
    kneighbors: n_queries x k float32 distances (the int64 ids, its second output, take the same shape), k and its
    checks as `_member_kneighbors` reads them; n_queries the queries' rows (X=None: the fitted rows). The radius queries
    are RESULT methods the core keeps (never sized here): refused in member-ABI words, the core's "not sized" refusal.
    Once per sizing call."""
    var which = call[].block
    if which != NB_QUERY_KNEIGHBORS:
        raise Error("member ABI: a k-NN member's member form sizes no family query " + String(which))
    if slot[].kind >= 3:
        raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'kneighbors'")
    if not slot[].fitted:
        raise Error("ValueError: mojolearn: call fit before kneighbors")
    var given = _option(call, 0, -1.0)
    var k = slot[].k if given < 0.0 else Int(given)
    # lane w694: X is given when it has rows: the core SIZES a call with X's extents and no words yet (data 0), so
    # `x.given()` read a sized X as None and refused n_neighbors in the X=None words (member case
    # csmoke_b.p3nbr_kneighbors_case: n_neighbors=7 of 6 fitted rows with 2 queries); the dst rows below read the same
    # (lane w696: by its extents, rows or columns: an EMPTY X (0 rows, its columns) is a given X, sized 0 rows for the
    # core's empty-X path, never the X=None self query)
    var x_given = call[].x.rows > 0 or call[].x.cols > 0
    if x_given:
        neighbor_k_admit(k, slot[].rows)
    else:
        _knn_self_k_admit(k, slot[].rows)  # w520-s2-audit: X=None leaves each row out of its own neighbours
    call[].dst.rows = call[].x.rows if x_given else slot[].rows
    call[].out_cols = k
    call[].out_dtype = MEMBER_F32
    call[].classes = 0


def _knn_self_k_admit(k: Int, rows: Int) raises:
    """scikit-learn's check of `kneighbors(X=None)` (w520-s2-audit; sklearn/neighbors/_base.py
    KNeighborsMixin.kneighbors, query_is_train): each fitted row is left out of its own neighbours, so n_neighbors
    must be at least 1 and below n_samples_fit_, in scikit-learn's words. Once per call."""
    if k < 1:
        raise Error("ValueError: Expected n_neighbors > 0. Got " + String(k))
    if k >= rows:
        raise Error("ValueError: Expected n_neighbors < n_samples_fit, but n_neighbors = " + String(k)
            + ", n_samples_fit = " + String(rows) + ", n_samples = " + String(rows))


def _member_kneighbors(slot: _SlotPtr, call: _CallPtr) raises:
    """`kneighbors(X=None, n_neighbors=None, return_distance=True)` of the k-NN kinds' member form: X given, the query
    body `_member_kneighbors_x`; X None (w520-s2-audit), the fitted rows each left out of its own neighbours
    (`_member_kneighbors_self`, over the same body)."""
    if call[].x.given():
        _member_kneighbors_x(slot, call)
    else:
        _member_kneighbors_self(slot, call)


def _member_kneighbors_self(slot: _SlotPtr, call: _CallPtr) raises:
    """`kneighbors(X=None)` (w520-s2-audit; scikit-learn's KNeighborsMixin.kneighbors with query_is_train, as
    `radius_neighbors(X=None)` here): the fitted rows are the queries, searched for n_neighbors + 1 neighbours by the
    query body (`_member_kneighbors_x`: its checks, routes and refusals; the fingerprint metrics by their fitted-rows
    search over the state's own words, as the radius self query reads them), then each row's own index is left out:
    the entry equal to the row's index or, when duplicates tied ahead and pushed it past the last column, the first
    entry (scikit-learn's `dup_gr_nbrs` rule). Outputs as the query body's: `dst` the float32 n x k distances (when
    given; return_distance=True needs it), `y` the int64 n x k ids. Two n x (k + 1) buffers and one parallel pass
    over the rows per call; nothing per neighbour beyond the copy."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("ValueError: mojolearn: call fit before kneighbors")
    var given = _option(call, 0, -1.0)
    var k = slot[].k if given < 0.0 else Int(given)
    var return_distance = _option(call, 1, 1.0) != 0.0
    _whole(call, estimator)
    _knn_self_k_admit(k, slot[].rows)
    var nq = slot[].rows
    if not call[].y.dense_host(MEMBER_I64) or call[].y.rows != nq or call[].y.cols != k:
        raise Error("ValueError: kneighbors writes its indices into the second output, int64 n_queries x n_neighbors ("
            + String(nq) + " x " + String(k) + ")")
    var with_dist = call[].dst.given()
    if with_dist:
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nq or call[].dst.cols != k:
            raise Error("ValueError: kneighbors writes its distances into the call's output, float32 n_queries x "
                + "n_neighbors (" + String(nq) + " x " + String(k) + ")")
    elif return_distance:
        raise Error("ValueError: kneighbors writes its distances into the call's output (float32 n_queries x "
            + "n_neighbors); pass return_distance=False to read the indices only")
    var k1 = k + 1
    var dist1 = List[Float32](length=max(nq * k1, 1), fill=Float32(0.0))
    var ids1 = List[Int64](length=max(nq * k1, 1), fill=Int64(0))
    if slot[].fp:
        # the fingerprint metrics: the fitted-rows search over the state's own words (`_fp_radius_csr`'s self query)
        var ids32 = List[Int32](length=max(nq * k1, 1), fill=Int32(0))
        var rows = FpRows(slot[].points_addr, slot[].points_addr, nq, slot[].rows, slot[].features, slot[].fp_metric)
        fp_knn_fitted_run(XnDriver(call[].route.second.call), rows, Int(dist1.unsafe_ptr()),
            Int(ids32.unsafe_ptr()), k1, estimator)
        radius_widen_run(Int(ids32.unsafe_ptr()), Int(ids1.unsafe_ptr()), nq * k1)
        _ = len(ids32)
        slot[].search.ran_other(0)
        slot[].searched = True
        slot[].report_tile = -1
        call[].value = -1.0
    else:
        # the query body over the fitted rows, asked for k + 1 (its option words this call's own)
        var words: List[Float64] = [Float64(k1), 1.0 if with_dist else 0.0]
        var saved_x = call[].x
        var saved_dst = call[].dst
        var saved_y = call[].y
        var saved_params = call[].params
        var saved_count = call[].param_count
        var saved_flags = call[].flags
        call[].x = MemberMatrix(slot[].points_addr, nq, slot[].features, MEMBER_F32)
        call[].dst = MemberMatrix(Int(dist1.unsafe_ptr()), nq, k1, MEMBER_F32) if with_dist else MemberMatrix()
        call[].y = MemberMatrix(Int(ids1.unsafe_ptr()), nq, k1, MEMBER_I64)
        call[].params = Int(words.unsafe_ptr())
        call[].param_count = len(words)
        call[].flags = (saved_flags | MEMBER_FIT_OPTIONS) & ~MEMBER_X_UNTESTED  # the fitted rows were tested at fit
        try:
            _member_kneighbors_x(slot, call)
        finally:
            call[].x = saved_x
            call[].dst = saved_dst
            call[].y = saved_y
            call[].params = saved_params
            call[].param_count = saved_count
            call[].flags = saved_flags
        _ = len(words)  # read through call.params above
    var src_ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(ids1.unsafe_ptr()))
    var src_dist = _F32P(unsafe_from_address=Int(dist1.unsafe_ptr()))
    var out_ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].y.data)
    var out_dist = _F32P(unsafe_from_address=call[].dst.data if with_dist else Int(dist1.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(nq, nq * k1), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _drop_self(t: Int) {imm src_ids, imm src_dist, imm out_ids, imm out_dist, imm nq, imm k, imm k1, imm chunk, imm with_dist}:
        var lo = t * chunk
        var hi = min(lo + chunk, nq)
        for i in range(lo, hi):  # member query: this task's fitted rows
            var drop = 0  # scikit-learn: the first entry when the row's own index is not among the k + 1
            for j in range(k1):  # member query: the row's k + 1 neighbours, nearest first
                if src_ids.unsafe_load(i * k1 + j) == Int64(i):
                    drop = j
                    break
            var o = 0
            for j in range(k1):  # member query: the kept k
                if j == drop:
                    continue
                out_ids.unsafe_store(i * k + o, src_ids.unsafe_load(i * k1 + j))
                if with_dist:
                    out_dist.unsafe_store(i * k + o, src_dist.unsafe_load(i * k1 + j))
                o += 1

    if tasks <= 1:
        _drop_self(0)
    else:
        host_parallelize(_drop_self, tasks)
    _ = len(ids1) + len(dist1)  # read by the pass above


def _member_kneighbors_x(slot: _SlotPtr, call: _CallPtr) raises:
    """THE MEMBER FORM OF `kneighbors(X, n_neighbors=None, return_distance=True)` (NearestNeighbors,
    KNeighborsClassifier, KNeighborsRegressor; lane M-NBR, the design of AUDIT-W1B, C_LIBRARY_PASS3_SPEC.md 9.6):
    option words [0] n_neighbors (-1: None, the constructor's), [1] return_distance. The checks in the door's order
    and words (bindings/parallel_neighbor_worker_door.mojo `neighbor_kneighbors` :182-232): Jensen-Shannon's X >= 0
    (brute force), X's width, k in [1, n_samples_fit_], then the ball cover's metric refusals (algorithm='rbc':
    NEW word [6]). The search is `_kneighbors_run` (the door's body): the state's resident index on a device column
    (minted once, under the slot's lock), the host rows on the CPU column and under the ball cover. Outputs: `dst` the
    float32 n_queries x k distances (may be omitted with return_distance False: then a temporary), `y` (the second
    output) the int64 ids: the search's 32-bit ids widened once (`radius_widen_run`, row tasks), after the ball
    cover's unfilled-slot check (`neighbor_filled_admit`, one parallel minimum). `used_query_tile_` /
    `n_candidate_distances_` are kept for the attributes; `call.value` the entry's word."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("ValueError: mojolearn: call fit before kneighbors")
    var given = _option(call, 0, -1.0)
    var k = slot[].k if given < 0.0 else Int(given)
    var return_distance = _option(call, 1, 1.0) != 0.0
    _whole(call, estimator)
    var x = call[].x
    if slot[].fp:
        _fp_kneighbors(slot, call, estimator, k, return_distance)  # the fingerprint metrics (lane parity-large-a)
        return
    _dense(x, MEMBER_F32, "X", estimator)
    var rbc = slot[].rbc
    if not rbc:
        knn_check_metric_input(estimator, slot[].metric, x.data, x.rows * x.cols)
    neighbor_features_admit(x.cols, slot[].features)
    neighbor_k_admit(k, slot[].rows)
    if rbc:
        _rbc_refuse(slot, estimator)
    var nq = x.rows
    if not call[].y.dense_host(MEMBER_I64) or call[].y.rows != nq or call[].y.cols != k:
        raise Error("ValueError: kneighbors writes its indices into the second output, int64 n_queries x n_neighbors ("
            + String(nq) + " x " + String(k) + ")")
    var scratch = List[Float32]()
    var distances = call[].dst.data
    if call[].dst.given():
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nq or call[].dst.cols != k:
            raise Error("ValueError: kneighbors writes its distances into the call's output, float32 n_queries x "
                + "n_neighbors (" + String(nq) + " x " + String(k) + ")")
    elif return_distance:
        raise Error("ValueError: kneighbors writes its distances into the call's output (float32 n_queries x "
            + "n_neighbors); pass return_distance=False to read the indices only")
    elif call[].route.vendor != 0:
        # return_distance=False on a device column (the RESULT leaves the distances out: the method's "when" output):
        # the resident search and the ball cover keep them on the device and download the indices only
        # (neighbors/estimator.mojo `_knn_search_on_device_index` and `rbc_knn_search`, a NULL distance address). One
        # compare per call
        distances = 0
    else:
        scratch = List[Float32](length=max(nq * k, 1), fill=Float32(0.0))
        distances = Int(scratch.unsafe_ptr())
    if slot[].fold_base != 0 and rbc:
        _own_points(slot)  # the ball cover reads host rows (unreachable: kind 2 fits no fold)
    var ids = List[Int32](length=max(nq * k, 1), fill=Int32(0))
    var dist = KnnDistWords(slot[].rbc_metric, slot[].metric_arg, 0) if rbc else KnnDistWords(
        slot[].metric, slot[].metric_arg, slot[].weights)
    # lane w709: with metric_params the search reads the moved queries (the caller's view restored either way)
    var held = List[Float32]()
    if slot[].space.on():
        call[].x = _space_query(slot, call, x, held)
    var used = 0
    # THE TREE ROUTE (lane w749a): algorithm='kd_tree' / 'ball_tree' (or 'auto' by its cost rule) answers this search
    # from the state's tree (cluster/neighbor_search.mojo: the brute-force answer, bit for bit) into the same two
    # buffers; -1 for the query tile, as every search that runs none. One compare for a brute-force state.
    var tree_kind = NEIGHBOR_ALGORITHM_BRUTE if rbc else _search_kind(slot, k, nq)
    try:
        if tree_kind != NEIGHBOR_ALGORITHM_BRUTE:
            _tree_queries_admit(call, estimator)
            _search_tree(slot, estimator, tree_kind)
            neighbor_tree_knn(slot[].search, estimator, call[].x.data, nq, k, distances, Int(ids.unsafe_ptr()))
            used = -1
        else:
            used = _kneighbors_run(slot, call, estimator, k, rbc, dist, slot[].query_tile,
                (call[].flags & MEMBER_X_UNTESTED) != 0, False, False, distances, Int(ids.unsafe_ptr()))
            slot[].search.ran_other(1 if rbc else 0)
    finally:
        call[].x = x
    slot[].searched = True
    _ = len(held)  # read through call.x above
    if rbc:
        neighbor_filled_admit(_lowest_i32(Int(ids.unsafe_ptr()), nq * k))
        slot[].report_candidates = used
        slot[].report_tile = -1
    else:
        slot[].report_tile = used
    radius_widen_run(Int(ids.unsafe_ptr()), call[].y.data, nq * k)
    _ = len(ids)
    _ = len(scratch)  # written through `distances` above
    call[].value = Float64(used)


def _member_kneighbors_graph(slot: _SlotPtr, call: _CallPtr) raises:
    """THE MEMBER FORM OF `kneighbors_graph(X, n_neighbors=None, mode='connectivity')` (w520-s2, scikit-learn's
    KNeighborsMixin.kneighbors_graph; NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor): option words [0]
    n_neighbors (-1: None, the constructor's), [1] mode (0 'connectivity', 1 'distance'). ONE BODY: the search is
    `_member_kneighbors`' (its checks, words and refusals; the fingerprint and ball-cover routes included) into this
    call's own distance and id buffers, so the graph holds exactly kneighbors' answer. The CSR is THE RESULT the caller
    copies right after the call, in the radius graph's blocks (NEIGHBORS_BLOCK_CSR_STARTS int32 n_queries + 1 starts
    i * k, _CSR_IDS int32 fitted-row columns nearest first, _CSR_DATA float32 1.0 or the distance), shape (n_queries,
    n_samples_fit_). X None (w520-s2-audit): the fitted rows, each left out of its own neighbours, as
    `kneighbors(X=None)` (`_member_kneighbors_self`). Two buffers and one parallel pass over the n_queries x k entries
    per call; nothing per neighbour beyond the copy."""
    if not slot[].fitted:
        raise Error("ValueError: mojolearn: call fit before kneighbors_graph")
    var given = _option(call, 0, -1.0)
    var k = slot[].k if given < 0.0 else Int(given)
    var distance_mode = _option(call, 1, 0.0) != 0.0
    if call[].x.given():
        neighbor_k_admit(k, slot[].rows)
    else:
        _knn_self_k_admit(k, slot[].rows)
    var nq = call[].x.rows if call[].x.given() else slot[].rows
    var total = nq * k
    var dist = List[Float32](length=max(total, 1), fill=Float32(0.0))
    var ids = List[Int64](length=max(total, 1), fill=Int64(0))
    var saved_dst = call[].dst
    var saved_y = call[].y
    call[].dst = MemberMatrix(Int(dist.unsafe_ptr()), nq, k, MEMBER_F32)
    call[].y = MemberMatrix(Int(ids.unsafe_ptr()), nq, k, MEMBER_I64)
    try:
        _member_kneighbors(slot, call)
    finally:
        call[].dst = saved_dst
        call[].y = saved_y
    _csr_drop(slot)
    var starts = List[Int32](length=nq + 1, fill=Int32(0))
    var cols32 = List[Int32](length=max(total, 1), fill=Int32(0))
    var data = List[Float32](length=max(total, 1), fill=Float32(1.0))
    var starts_ptr = _I32P(unsafe_from_address=Int(starts.unsafe_ptr()))
    var cols_ptr = _I32P(unsafe_from_address=Int(cols32.unsafe_ptr()))
    var data_ptr = _F32P(unsafe_from_address=Int(data.unsafe_ptr()))
    var ids_ptr = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))
    var dist_ptr = _F32P(unsafe_from_address=Int(dist.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(nq, total), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _fill(t: Int) {imm starts_ptr, imm cols_ptr, imm data_ptr, imm ids_ptr, imm dist_ptr, imm nq, imm k, imm chunk, imm distance_mode}:
        var lo = t * chunk
        var hi = min(lo + chunk, nq)
        for i in range(lo, hi):  # member query: this task's query rows
            starts_ptr.unsafe_store(i + 1, Int32((i + 1) * k))
            for j in range(k):  # member query: the row's k neighbours, nearest first
                var at = i * k + j
                cols_ptr.unsafe_store(at, Int32(ids_ptr.unsafe_load(at)))
                if distance_mode:
                    data_ptr.unsafe_store(at, dist_ptr.unsafe_load(at))

    if tasks <= 1:
        _fill(0)
    else:
        host_parallelize(_fill, tasks)
    _ = len(ids) + len(dist)  # read by the fill above
    slot[].csr_starts = starts^
    slot[].csr_ids32 = cols32^
    slot[].csr_data = data^
    slot[].csr_rows = nq
    slot[].csr_edges = total
    slot[].csr_graph = True
    call[].value = Float64(total)


def _tree_queries_admit(call: _CallPtr, estimator: String, always: Bool = False) raises:
    """THE TREE ROUTE (lane w749a): a tree search's queries are finite. When the caller deferred the test
    (MEMBER_X_UNTESTED: the brute-force search tests them behind its upload) they are tested here, one scan across the
    host's cores (core/host_finite_scan.mojo, the admission scan of every tree: cluster/clext_trees.mojo), and a
    NaN or an infinity is refused in the brute-force search's words. One flag test otherwise. `always`: the radius
    search's rule (its count pass tests every query call)."""
    if always or (call[].flags & MEMBER_X_UNTESTED) != 0:
        if not host_all_finite_f32(_F32P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols):
            admitted_finite_refuse(1, estimator)


def _tree_radius_csr(slot: _SlotPtr, call: _CallPtr, estimator: String, kind: Int, r: Float64, self_query: Bool,
                     sort: Bool, mut starts: List[Int32], mut ids: List[Int64],
                     mut dist: List[Float32], want_dist: Bool) raises -> Int:
    """THE TREE ROUTE's `_radius_csr` (lane w749a): the rows within `r` of each query from the state's tree of
    `kind` (cluster/neighbor_search.mojo `neighbor_tree_radius`: the radius search's own comparison, so its rows),
    in `_radius_csr`'s layout: `starts`, `ids` ascending in a row (by distance with `sort`), `dist` beside them, or
    empty without `want_dist`, as `_radius_csr` leaves it (audit w761: they were computed and downloaded). The
    queries are `call.x` (moved into the metric's space under metric_params, tested finite) or the fitted rows."""
    var nq = len(starts) - 1
    _search_tree(slot, estimator, kind)
    var held = List[Float32]()
    var queries = _search_points(slot)
    if not self_query:
        _tree_queries_admit(call, estimator, True)
        queries = call[].x.data
        if slot[].space.on():
            queries = _space_query(slot, call, call[].x, held).data
    var edges = neighbor_tree_radius[DType.int64](slot[].search, estimator, queries, nq, r, want_dist, sort, starts, ids,
                                                  dist)
    if not want_dist:
        dist = List[Float32]()
    slot[].searched = True
    _ = len(held)  # the moved queries, read by the search through their address
    return edges


def _tree_neighbors(slot: _SlotPtr, call: _CallPtr, estimator: String, kind: Int, dist: Int, idx: Int) raises -> Int:
    """THE TREE ROUTE's search of a predict (lane w749a): the k nearest fitted rows of every row of `call.x` from the
    state's tree of `kind`, with `_request`'s checks in its words (the width, k against the fitted rows, the
    metric's input check); distances into `dist`, int32 ids into `idx` (n x k), the two buffers the vote reads.
    Returns the query count."""
    _dense(call[].x, MEMBER_F32, "X", estimator)
    knn_check_width(call[].x.cols, slot[].features)
    if slot[].k < 1 or slot[].k > slot[].rows:
        raise Error("mojolearn: n_neighbors must be in [1, " + String(slot[].rows) + "], got " + String(slot[].k))
    knn_check_metric_input(estimator, slot[].metric, call[].x.data, call[].x.rows * call[].x.cols)
    _tree_queries_admit(call, estimator)
    _search_tree(slot, estimator, kind)
    neighbor_tree_knn(slot[].search, estimator, call[].x.data, call[].x.rows, slot[].k, dist, idx)
    slot[].searched = True
    return call[].x.rows


def _member_graph_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """KNeighborsTransformer.transform(X) and RadiusNeighborsTransformer.transform(X) (lane w743; scikit-learn's
    sklearn/neighbors/_graph.py): THE GRAPH QUERY of the class with the constructor's values as its option words.
    `_member_kneighbors_graph` with n_neighbors, one more when mode is 'distance' (each fitted row is its own first
    neighbour), or `_member_radius` with the radius, each row's entries sorted by distance. The CSR is the queries'
    RESULT, in their blocks. X is always the call's (a row equal to a fitted one finds it): never the self query. One
    list of three words per call."""
    if not call[].x.given():
        raise Error("TypeError: " + _name(slot) + ".transform() missing 1 required positional argument: 'X'")
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    var mode = Float64(slot[].graph_mode)
    var by_count = slot[].transformer == NB_KIND_KNN_TRANSFORMER
    if by_count and slot[].k < 1:
        # (the graph query below reads n_neighbors + 1, which would pass its own check for 0)
        raise Error("InvalidParameterError: The 'n_neighbors' parameter of KNeighborsTransformer must be an int in the "
            + "range [1, inf) or None. Got " + String(slot[].k) + " instead.")
    var words: List[Float64] = [Float64(slot[].k + slot[].graph_mode), mode, 0.0]
    if not by_count:
        words[0] = -1.0  # the constructor's radius (its range refused as the query refuses it)
        words[2] = 1.0  # sort_results
    var saved_params = call[].params
    var saved_count = call[].param_count
    var saved_flags = call[].flags
    call[].params = Int(words.unsafe_ptr())
    call[].param_count = len(words)
    call[].flags = saved_flags | MEMBER_FIT_OPTIONS
    try:
        if by_count:
            _member_kneighbors_graph(slot, call)
        else:
            _member_radius(slot, call, True)
    finally:
        call[].params = saved_params
        call[].param_count = saved_count
        call[].flags = saved_flags
    _ = len(words)  # read through call.params above


def _fp_kneighbors(slot: _SlotPtr, call: _CallPtr, estimator: String, k: Int, return_distance: Bool) raises:
    """`_member_kneighbors` of a fingerprint-metric state (lane parity-large-a; the door's `knn_fp_kneighbors` body,
    `_door_kneighbors`' fingerprint branch): the search, its int32 ids widened into the caller's int64 ids; the
    distances into `dst` (or this call's scratch under return_distance=False)."""
    var nq = call[].x.rows
    if not call[].y.dense_host(MEMBER_I64) or call[].y.rows != nq or call[].y.cols != k:
        raise Error("ValueError: kneighbors writes its indices into the second output, int64 n_queries x n_neighbors ("
            + String(nq) + " x " + String(k) + ")")
    var scratch = List[Float32]()
    var distances = call[].dst.data
    if call[].dst.given():
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nq or call[].dst.cols != k:
            raise Error("ValueError: kneighbors writes its distances into the call's output, float32 n_queries x "
                + "n_neighbors (" + String(nq) + " x " + String(k) + ")")
    elif return_distance:
        raise Error("ValueError: kneighbors writes its distances into the call's output (float32 n_queries x "
            + "n_neighbors); pass return_distance=False to read the indices only")
    else:
        scratch = List[Float32](length=max(nq * k, 1), fill=Float32(0.0))
        distances = Int(scratch.unsafe_ptr())
    var ids = List[Int32](length=max(nq * k, 1), fill=Int32(0))
    _ = _fp_neighbors(slot, call, estimator, k, distances, Int(ids.unsafe_ptr()))
    radius_widen_run(Int(ids.unsafe_ptr()), call[].y.data, nq * k)
    _ = len(ids)
    _ = len(scratch)  # written through `distances` above
    slot[].report_tile = -1
    call[].value = -1.0


def _fp_radius_csr(slot: _SlotPtr, call: _CallPtr, estimator: String, r: Float64, self_query: Bool, sort: Bool,
                   mut starts: List[Int32], mut ids: List[Int64], mut dist: List[Float32]) raises -> Int:
    """`_radius_csr` of a fingerprint-metric state (lane parity-large-a; the door's `_fp_radius_triple` passes,
    `_door_radius`' fingerprint branch): the queries' MinMax admission, the count into `starts` with the per-cell
    offsets this call keeps between its two passes, the emit, the optional row sort, the widening. Every row keeps
    its own id (the caller's compaction leaves it out for an X-less query, as for the dense metrics)."""
    var nq = len(starts) - 1
    var fx = _FpX(slot[].points_addr, nq, slot[].features, List[Float32]())
    if not self_query:
        fx = _fp_x(slot, call[].x, estimator, True)
    var rows = FpRows(fx.address, slot[].points_addr, nq, slot[].rows, slot[].features, slot[].fp_metric)
    fp_radius_request_check(estimator, rows, r)
    var driver = XnDriver(call[].route.second.call)
    fp_query_admit_run(driver, rows, estimator)
    var off = List[Int32](length=max(fp_radius_cells(rows), 1), fill=Int32(0))
    var edges = fp_radius_count_into(driver, rows, Int(starts.unsafe_ptr()), Int(off.unsafe_ptr()), r, False)
    ids = List[Int64](length=max(edges, 1), fill=Int64(0))
    dist = List[Float32](length=max(edges, 1), fill=Float32(0.0))
    var raw_ids = List[Int32](length=max(edges, 1), fill=Int32(0))
    if sort and edges > 0:
        # sort_results: each row ascending by distance; the emit writes a row's ids ascending, so a distance tie breaks
        # by the lower index (the door's)
        var raw_dist = List[Float32](length=edges, fill=Float32(0.0))
        var sorted_ids = List[Int32](length=edges, fill=Int32(0))
        fp_radius_emit_from(driver, rows, Int(off.unsafe_ptr()), edges, r, False, Int(raw_ids.unsafe_ptr()),
                            Int(raw_dist.unsafe_ptr()))
        # lane w530-t16: THE segmented row sort's own entry (the request built here only for its row starts is gone)
        row_values_sort_run(driver, Int(starts.unsafe_ptr()), nq, edges, Int(raw_ids.unsafe_ptr()),
                            Int(raw_dist.unsafe_ptr()), Int(sorted_ids.unsafe_ptr()), Int(dist.unsafe_ptr()))
        radius_widen_run(Int(sorted_ids.unsafe_ptr()), Int(ids.unsafe_ptr()), edges)
        _ = len(raw_dist) + len(sorted_ids)
    elif edges > 0:
        fp_radius_emit_from(driver, rows, Int(off.unsafe_ptr()), edges, r, False, Int(raw_ids.unsafe_ptr()),
                            Int(dist.unsafe_ptr()))
        radius_widen_run(Int(raw_ids.unsafe_ptr()), Int(ids.unsafe_ptr()), edges)
    _ = len(raw_ids) + len(off)
    _ = len(fx.held)  # the widened query counts, read by the passes above
    return edges


def _radius_csr(slot: _SlotPtr, call: _CallPtr, estimator: String, r: Float64, self_query: Bool, sort: Bool,
                mut starts: List[Int32], mut ids: List[Int64], mut dist: List[Float32],
                want_dist: Bool = True) raises -> Int:
    """THE MEMBER FORM's radius search (the door's `radius_query_csr` RUN, one call): the count pass into `starts`
    (n_queries + 1 int32 words, sized by the caller), its finite word refused in the door's words, `ids` / `dist`
    sized to the edge count, then the second pass (`_radius_fill_wide`: the fill, the optional row sort, the
    widening). The queries are `call.x`, or the fitted rows (`self_query`). The ball cover's metric code and p are
    the state's (`rbc_metric`, `metric_arg`). Returns the edge count. `estimator`: the caller's class name."""
    if slot[].fp:
        slot[].search.ran_other(0)
        slot[].searched = True
        return _fp_radius_csr(slot, call, estimator, r, self_query, sort, starts, ids, dist)  # lane parity-large-a
    # THE TREE ROUTE (lane w749a): algorithm='kd_tree' / 'ball_tree' (or 'auto' by its cost rule) answers the radius
    # search from the state's tree; one compare for a brute-force state
    var tree_kind = _search_kind(slot, 1, len(starts) - 1)
    if tree_kind != NEIGHBOR_ALGORITHM_BRUTE:
        return _tree_radius_csr(slot, call, estimator, tree_kind, r, self_query, sort, starts, ids, dist,
                                want_dist or sort or call[].route.vendor == 0)
    slot[].search.ran_other(0)
    slot[].searched = True
    if slot[].fold_base != 0:
        _own_points(slot)  # a fold-built index has no host rows of its own until this gathers them (once)
    if sort and not call[].route.has_second:
        raise Error("RuntimeError: mojolearn core: sort_results needs the x_neighbors row sort, which this route "
            + "does not hold")
    var nq = len(starts) - 1
    # lane w709: a state with metric_params compares the moved rows; the queries are moved once for both passes
    var points = _search_points(slot)
    var held = List[Float32]()
    var queries = points if self_query else call[].x.data
    if slot[].space.on() and not self_query:
        queries = _space_query(slot, call, call[].x, held).data
    var request = RadiusRequest(points, queries,
        Int(starts.unsafe_ptr()), slot[].rows, nq, slot[].features, slot[].rbc_metric, r, slot[].metric_arg, False)
    var count = radius_count_run(call[].route.entry.call, request)
    if count.status != 0:
        admitted_finite_refuse(count.status, estimator)
    var edges = count.edges
    ids = List[Int64](length=max(edges, 1), fill=Int64(0))
    # radius_neighbors(return_distance=False) on a device column (`want_dist` False; never with sort_results, which
    # needs them): the distances are neither computed nor downloaded (neighbors/estimator.mojo `radius_neighbors_fill`,
    # a NULL distance address) and `dist` stays empty; the host column's fill keeps writing them. One compare per call
    var no_dist = not want_dist and not sort and call[].route.vendor != 0
    dist = List[Float32](length=0 if no_dist else max(edges, 1), fill=Float32(0.0))
    _radius_fill_wide(call, request, edges, sort, Int(ids.unsafe_ptr()), 0 if no_dist else Int(dist.unsafe_ptr()))
    _ = len(held)  # the moved queries, read by both passes through the request
    return edges


def _member_radius(slot: _SlotPtr, call: _CallPtr, graph: Bool) raises:
    """THE MEMBER FORM OF `radius_neighbors(X=None, radius=None, return_distance=True, sort_results=False)` and
    `radius_neighbors_graph(X=None, radius=None, mode='connectivity', sort_results=False)` (lane M-NBR): option words
    [0] radius (-1: None, the constructor's: NEW word [7]), [1] return_distance (radius_neighbors) or mode (the
    graph: 0 connectivity, 1 distance), [2] sort_results. The checks in Python's order and words by class:
    NearestNeighbors, the k-NN classes and the radius estimators (bindings/radius_estimators_door.mojo `_rn_neighbors`,
    `_rn_graph`, `_csr`): return_distance against sort_results, the ball cover's metric (kinds 0 to 2), then the
    radius, X's width; RadiusNeighbors (bindings/parallel_neighbor_worker_door.mojo `radius_query_csr`): the radius,
    then sort_results against return_distance in its own words. X not given: the fitted rows, each row's own id left
    out (`radius_compact_*`), except RadiusNeighbors, which keeps it (its DEVIATION 2375). The CSR is THE RESULT the
    caller copies right after the call: blocks NEIGHBORS_BLOCK_CSR_STARTS (int32 row starts, n_queries + 1),
    _CSR_IDS (int64 ids; the graph's int32 indices), _CSR_DATA (float32 distances; the graph's data: 1.0 or the
    distance). The search computes the distances whatever return_distance says (they decide the radius and the sort);
    under return_distance=False the core does not copy their block into the RESULT and marks them absent (the schema's
    "when" on the distances output, core/member_host_door.mojo `_result_exports`)."""
    var estimator = _name(slot)
    var kind = slot[].kind
    if not slot[].fitted:
        raise Error("ValueError: fit the estimator before radius_neighbors")
    var given_radius = _option(call, 0, -1.0)
    var second = _option(call, 1, 0.0 if graph else 1.0)
    var sort = _option(call, 2, 0.0) != 0.0
    var distances = graph or second != 0.0
    var connectivity = graph and second == 0.0
    if not graph and sort and not distances:
        raise Error("ValueError: return_distance must be True if sort_results is True.")
    if kind < 3 and not slot[].fp:
        _rbc_refuse(slot, estimator)  # (a fingerprint metric searches by brute force: no cover metric)
    var r = slot[].radius if given_radius < 0.0 else given_radius
    neighbor_radius_admit(r)
    # (w520-s2: kind 3, RadiusNeighbors, merged into NearestNeighbors (plan P10): its own sort check and its kept self
    # entries for X=None are gone; X=None leaves each row out of its own neighbours, scikit-learn's rule, on every kind)
    var self_query = not call[].x.given()
    if not self_query:
        _whole(call, estimator)
        if not slot[].fp:  # fingerprint queries: admitted by the fingerprint search (`_fp_radius_csr`)
            _dense(call[].x, MEMBER_F32, "X", estimator)
            neighbor_features_admit(call[].x.cols, slot[].features)
    var nq = slot[].rows if self_query else call[].x.rows
    var starts = List[Int32](length=nq + 1, fill=Int32(0))
    var ids = List[Int64]()
    var dist = List[Float32]()
    # (`distances` False: radius_neighbors(return_distance=False), whose RESULT holds no distances: a device column
    # computes and downloads none, `_radius_csr`)
    var edges = _radius_csr(slot, call, estimator, r, self_query, sort, starts, ids, dist, distances)
    var no_dist = len(dist) == 0  # none computed: the compaction below writes 1.0 into data no RESULT holds
    _csr_drop(slot)
    var skip = self_query
    if skip or graph:
        # the self entries left out and / or the graph's int32 indices and data (neighbors/radius_vote.mojo: one
        # parallel pass for the new starts, one for the kept entries)
        var kept_starts = List[Int32](length=nq + 1, fill=Int32(0))
        var kept = radius_compact_count_run(Int(starts.unsafe_ptr()), Int(ids.unsafe_ptr()), nq, skip,
                                            Int(kept_starts.unsafe_ptr()))
        var data = List[Float32](length=max(kept, 1), fill=Float32(0.0))
        if graph:
            var ids32 = List[Int32](length=max(kept, 1), fill=Int32(0))
            radius_compact_run(Int(starts.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()), nq, skip,
                Int(kept_starts.unsafe_ptr()), Int(ids32.unsafe_ptr()), False, Int(data.unsafe_ptr()), connectivity)
            slot[].csr_ids32 = ids32^
        else:
            var ids64 = List[Int64](length=max(kept, 1), fill=Int64(0))
            radius_compact_run(Int(starts.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()), nq, skip,
                Int(kept_starts.unsafe_ptr()), Int(ids64.unsafe_ptr()), True, Int(data.unsafe_ptr()), no_dist)
            slot[].csr_ids = ids64^
        _ = len(starts) + len(ids) + len(dist)  # read by the compaction above
        slot[].csr_starts = kept_starts^
        if no_dist:
            slot[].csr_data = List[Float32]()  # no distances held (the compaction's 1.0 words are not an answer)
            _ = len(data)  # written by the compaction above
        else:
            slot[].csr_data = data^
        edges = kept
    else:
        slot[].csr_starts = starts^
        slot[].csr_ids = ids^
        slot[].csr_data = dist^
    slot[].csr_rows = nq
    slot[].csr_edges = edges
    slot[].csr_graph = graph
    call[].value = Float64(edges)


def _member_radius_vote(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """THE MEMBER FORM OF THE RADIUS ESTIMATORS' predict / predict_proba (RadiusNeighborsClassifier kind 4,
    RadiusNeighborsRegressor kind 5, fitted through the member's own fit; lane M-NBR): one radius search of X at the
    constructor's radius (`_radius_csr`, the door's `_csr`), then the vote's ONE entry call
    (NB_OP_RADIUS_CLASSIFY / NB_OP_RADIUS_REGRESS, neighbors/radius_vote.mojo, as `_door_radius_vote` makes it) over
    the state's targets in the RUN's column layout, the class values and outlier words of `_radius_tables`. The
    classifier writes each row's class index (int32 n_queries x outputs; the caller decodes a fit on labels) or
    each output's probabilities (n_queries x the counts' sum; several outputs written side by side once, row tasks);
    a query row with no training point within the radius is refused in scikit-learn's words when no outlier rule is
    set (bindings/radius_estimators_door.mojo:559-563). The regressor writes the targets' (weighted) mean, NaN for a
    row with no neighbour (scikit-learn's UserWarning has no C channel yet: doubt in the lane RESULT)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn " + estimator + ": call fit before predict")
    if operation == MEMBER_OP_PREDICT_PROBA and slot[].regressor:
        member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
    _whole(call, estimator)
    var x = call[].x
    # lane doors-meta P5: X not given (predict(X=None) / predict_proba(X=None)) queries the training rows, each row
    # left out of its own neighbours, as the deleted door did (e8b04101e1^ bindings/radius_estimators_door.mojo:
    # 483-520 `_rn_classify`: `skip = source is None`, NB_RADIUS_SELF; scikit-learn's RadiusNeighborsMixin with
    # X=None). The search reads the fitted rows (`_radius_csr`'s self_query) and the vote skips each row's own id
    # (RnVoteRequest.skip_self, neighbors/radius_vote.mojo `_skipped`). One Bool test for every other predict
    var self_query = not x.given()
    if not self_query:
        if not slot[].fp:  # fingerprint queries: admitted by the fingerprint search (`_fp_radius_csr`, lane parity-large-a)
            _dense(x, MEMBER_F32, "X", estimator)
    neighbor_radius_admit(slot[].radius)
    if not self_query and not slot[].fp:
        neighbor_features_admit(x.cols, slot[].features)
    var nq = slot[].rows if self_query else x.rows
    var outputs = slot[].outputs
    var starts = List[Int32](length=nq + 1, fill=Int32(0))
    var ids = List[Int64]()
    var dist = List[Float32]()
    var nnz = _radius_csr(slot, call, estimator, slot[].radius, self_query, False, starts, ids, dist)
    var counts = List[Int32](length=max(nq, 1), fill=Int32(0))
    var weighted = slot[].weights == 1
    var entry = call[].route.entry.call
    if slot[].regressor:
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nq or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one value per row of X and output")
        var average = RnVoteRequest(Int(starts.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()),
            slot[].targets_addr, call[].dst.data, 0, Int(counts.unsafe_ptr()), 0, 0, slot[].rows, nq, nnz, outputs,
            False, weighted, self_query, False, List[Int](), List[Int]())
        nb_radius_regress_call(entry, average)
        _ = len(starts) + len(ids) + len(dist)  # read by the entry through their addresses
        # lane AUDIT-P3-M-NBR: scikit-learn's UserWarning "One or more samples have no neighbors within specified
        # radius; predicting NaN." (bindings/radius_estimators_door.mojo:652-654) as this predict's notice (the
        # state's notices are its last predict's: MEMBER_CAN_NOTICES, read by mojolearn_estimator_notice). One
        # parallel minimum over the row counts, once per predict.
        slot[].notices = List[Float64]()
        if nq > 0 and _lowest_i32(Int(counts.unsafe_ptr()), nq) == 0:
            var notice: List[Float64] = [Float64(MEMBER_NOTICE_RADIUS_NAN), 0.0, 0.0]
            slot[].notices = notice^
        _ = len(counts)
        return
    var total = slot[].class_off[outputs]
    var n_classes = List[Int](capacity=max(outputs, 1))
    var outlier_cols = List[Int](capacity=max(outputs, 1))
    for j in range(outputs):  # small-loop(the outputs' class counts and outlier columns)
        n_classes.append(slot[].class_off[j + 1] - slot[].class_off[j])
        outlier_cols.append(slot[].outlier_cols[j])
    var has_outlier = slot[].outlier != 0  # 1 'most_frequent', 2 a given label (lane wire-core3)
    var want_proba = operation == MEMBER_OP_PREDICT_PROBA
    var labels_held = List[Int32]()
    var proba_held = List[Float32]()
    var labels = 0
    var proba = 0
    if want_proba:
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nq or call[].dst.cols != total:
            raise Error("ValueError: the probability buffer holds every output's class probabilities per row of X")
        labels_held = List[Int32](length=max(nq * outputs, 1), fill=Int32(0))
        labels = Int(labels_held.unsafe_ptr())
        if outputs == 1:
            proba = call[].dst.data  # one output: the vote's block IS n_queries x classes, row-major
        else:
            proba_held = List[Float32](length=max(nq * total, 1), fill=Float32(0.0))
            proba = Int(proba_held.unsafe_ptr())
    else:
        if not call[].dst.dense_host(MEMBER_I32) or call[].dst.rows != nq or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one class index per row of X and output")
        labels = call[].dst.data
        proba_held = List[Float32](length=max(nq * total, 1), fill=Float32(0.0))
        proba = Int(proba_held.unsafe_ptr())
    var vote = RnVoteRequest(Int(starts.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()),
        slot[].targets_addr, labels, proba, Int(counts.unsafe_ptr()), Int(slot[].class_values.unsafe_ptr()),
        Int(slot[].outlier_values.unsafe_ptr()), slot[].rows, nq, nnz, outputs, want_proba, weighted, self_query,
        has_outlier, n_classes^, outlier_cols^)
    nb_radius_classify_call(entry, vote)
    _ = len(starts) + len(ids) + len(dist)  # read by the entry through their addresses
    # lane doors-meta D4 (doors-audit-ADDITIONS.md): an output whose given outlier_label is no class (column -1) and a
    # query row with no neighbour: scikit-learn's UserWarning "Outlier label <repr> is not in training classes. ..."
    # (the deleted door's e8b04101e1^ bindings/radius_estimators_door.mojo:564-570), one per such output, as this
    # predict's notice (the state's notices are its last predict's, as the regressor's). One small loop over the
    # outputs when an outlier label is set; the parallel minimum over the row counts only when it can matter
    slot[].notices = List[Float64]()
    var outside = False
    if has_outlier:
        for j in range(outputs):  # small-loop(the outputs' outlier columns)
            if slot[].outlier_cols[j] < 0:
                outside = True
    var any_empty = (not has_outlier or outside) and nq > 0 and _lowest_i32(Int(counts.unsafe_ptr()), nq) == 0
    if any_empty and has_outlier:
        for j in range(outputs):  # small-loop(the outputs: one notice per output given a label that is no class)
            if slot[].outlier_cols[j] < 0:
                member_notice_add(slot[].notices, MEMBER_NOTICE_RADIUS_OUTLIER, Float64(j))
    if any_empty and not has_outlier:
        var empty = String("array([")
        var first = True
        for i in range(nq):  # driver-loop: over the query rows, the refusal message only
            if counts[i] == 0:
                if not first:
                    empty += ", "
                empty += String(i)
                first = False
        raise Error("ValueError: No neighbors found for test samples " + empty + "]), you can try using larger "
            + "radius, giving a label for outliers, or considering removing them from your dataset.")
    _ = len(counts)
    if want_proba and outputs > 1:
        # several outputs: the vote's blocks (each n_queries x its count, output after output) side by side
        var dst_ptr = _F32P(unsafe_from_address=call[].dst.data)
        var src_ptr = _F32P(unsafe_from_address=proba)
        var off_ptr = _IntP(unsafe_from_address=Int(slot[].class_off.unsafe_ptr()))
        var tasks = max(host_predict_task_count_work(nq, nq * total), 1)
        var chunk = host_predict_chunk(nq, tasks)

        def _place(t: Int) {imm dst_ptr, imm src_ptr, imm off_ptr, imm nq, imm outputs, imm total, imm chunk}:
            var lo = t * chunk
            var hi = min(lo + chunk, nq)
            for r in range(lo, hi):  # member predict_proba: this task's rows
                for j in range(outputs):
                    var first_class = off_ptr.unsafe_load(j)
                    var m = off_ptr.unsafe_load(j + 1) - first_class
                    var block = nq * first_class + r * m
                    for q in range(m):
                        dst_ptr.unsafe_store(r * total + first_class + q, src_ptr.unsafe_load(block + q))

        if tasks <= 1:
            _place(0)
        else:
            host_parallelize(_place, tasks)
    _ = len(labels_held)  # written by the vote through `labels`
    _ = len(proba_held)


def _own_points(slot: _SlotPtr):
    """Copy borrowed points into the slot once (first export); the state
    reads its own copy from then on. A resident device index is a copy of
    the same words and stays valid."""
    if slot[].fp and not slot[].door_route:
        return  # a member-form fingerprint fit owns its rows already (`_fp_fit_rows`; lane parity-large-a)
    var count = slot[].rows * slot[].features
    if slot[].fold_base != 0:
        # THE FOLD INDEX: the fold's rows gathered from the borrowed base once.
        var gathered = List[Float32](length=max(count, 1), fill=Float32(0.0))
        try:
            _gather_rows(slot[].fold_base, slot[].fold_base_rows, slot[].features, slot[].fold_rows, slot[].rows,
                         Int(gathered.unsafe_ptr()), _name(slot))
        except:
            pass  # the index was range-checked when the fit gathered it on the device
        slot[].points = gathered^
        slot[].points_addr = Int(slot[].points.unsafe_ptr())
        slot[].fold_base = 0
        slot[].fold_base_rows = 0
        slot[].fold_rows = List[Int64]()
        return
    if slot[].points_addr == Int(slot[].points.unsafe_ptr()) and len(slot[].points) == count:
        return
    var owned = List[Float32](length=count, fill=Float32(0.0))
    unsafe_memcpy(dest=owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].points_addr), count=count)
    slot[].points = owned^
    slot[].points_addr = Int(slot[].points.unsafe_ptr())


def _own_targets(slot: _SlotPtr):
    """Copy borrowed targets (float32) or class codes (int32) into the slot
    once (first export); a multi-output fit's columns are the slot's own
    already (lane w3f3-k)."""
    var count = slot[].rows * slot[].outputs
    if slot[].regressor:
        if slot[].targets_addr == Int(slot[].targets.unsafe_ptr()) and len(slot[].targets) == count:
            return
        var owned = List[Float32](length=count, fill=Float32(0.0))
        unsafe_memcpy(dest=owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].targets_addr), count=count)
        slot[].targets = owned^
        slot[].targets_addr = Int(slot[].targets.unsafe_ptr())
    else:
        if slot[].targets_addr == Int(slot[].codes.unsafe_ptr()) and len(slot[].codes) == count:
            return
        var owned = List[Int32](length=count, fill=Int32(0))
        unsafe_memcpy(dest=owned.unsafe_ptr(), src=_I32P(unsafe_from_address=slot[].targets_addr), count=count)
        slot[].codes = owned^
        slot[].targets_addr = Int(slot[].codes.unsafe_ptr())


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block. A block the state still borrows from the
    caller's fit views is copied into the slot here, once; the slot owns the
    words until this state's next fit, import or free."""
    if call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & (MEMBER_BLOCK_BY_INDEX | MEMBER_EXPORT_OWN)) == 0:
        # lane AUDIT-P3-M-NBR: the last predict's notices (RadiusNeighborsRegressor's member form; rows 0: none),
        # fitted or not (a caller takes them after any call, as core/member_notices.mojo `member_notices_take`)
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
        call[].block = MEMBER_BLOCK_NOTICES
        return
    if not slot[].fitted:
        raise Error("NotFittedError: this " + _name(slot) + " member is not fitted yet")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: both borrowed blocks, once; no view is answered.
        _own_points(slot)
        if not slot[].unsupervised:
            _own_targets(slot)
        return
    var block = call[].block
    # TOMBSTONE (audit lane L4e, wave 6): the by-name export of NEIGHBORS_BLOCK_INDEX (the resident handle the
    # door's kneighbors searched) deleted: kneighbors runs on the state (NB_QUERY_KNEIGHBORS).
    var count = 1 if slot[].unsupervised else 2
    # leftovers2: a radius classifier fitted with a GIVEN outlier_label walks one block more, its (class, code) pairs
    # (the import rebuilds the vote tables from them: `_radius_tables`); one compare for every other state
    var given_walk = slot[].kind == NB_KIND_RADIUS_CLASSIFIER and slot[].outlier == 2 and len(slot[].outlier_given) > 0
    if given_walk:
        count = 3
    # A classifier fitted on several outputs walks each output's class count last: a fit on class codes keeps no labels
    # in the record, so its save, set_params and fitted copy had no counts for the import, which refused the state
    var counts_walk = not slot[].unsupervised and not slot[].regressor and slot[].outputs > 1
    if counts_walk:
        count += 1
    # lane w749b: a tree-word state walks its leaf size last (NEIGHBORS_BLOCK_LEAF_SIZE); one compare otherwise
    var leaf_walk = slot[].search.algorithm != NEIGHBOR_ALGORITHM_BRUTE
    if leaf_walk:
        count += 1
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("member ABI: a " + _name(slot) + " member has " + String(count) + " fitted blocks")
        if leaf_walk and block == count - 1:
            block = NEIGHBORS_BLOCK_LEAF_SIZE
        elif counts_walk and block == count - 1 - (1 if leaf_walk else 0):
            block = NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT
        else:
            block = NEIGHBORS_BLOCK_OUTLIER_GIVEN if block == 2 else NEIGHBORS_BLOCK_POINTS + block
    if block == NEIGHBORS_BLOCK_LEAF_SIZE:
        call[].dst = MemberMatrix(neighbor_leaf_export(slot[].search), 1, 1, MEMBER_I32)
        call[].block = block
        call[].out_cols = count
        call[].classes = 0 if slot[].unsupervised else slot[].classes
        return
    if block == NEIGHBORS_BLOCK_OUTLIER_GIVEN:
        if not given_walk:
            raise Error("member ABI: a " + _name(slot) + " member holds no given outlier_label")
        call[].dst = MemberMatrix(Int(slot[].outlier_given.unsafe_ptr()), slot[].outputs, 2, MEMBER_I32)
        call[].block = block
        call[].out_cols = count
        call[].classes = slot[].classes
        return
    if block == NEIGHBORS_BLOCK_TARGETS and slot[].unsupervised:
        raise Error("member ABI: a " + _name(slot) + " member has no fitted targets")
    if block == NEIGHBORS_BLOCK_POINTS:
        if slot[].fp and not slot[].door_route and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
            # rt4r2-walk (2026-12-08): a BY-NAME read of a member-form fingerprint fit (the digest's _fit_X) is the
            # fingerprint words the queries read, as the fit stored them (`_fp_fit_rows`: the rows' bytes in float32
            # words, one row of words); a save's walk below is still refused
            call[].dst = MemberMatrix(Int(slot[].points.unsafe_ptr()), 1, len(slot[].points))
            call[].block = block
            call[].out_cols = count
            call[].classes = 0 if slot[].unsupervised else slot[].classes
            return
        if slot[].fp and not slot[].door_route:
            # lane parity-large-a: a member-form fingerprint fit holds fingerprint words, no float32 points block (its
            # save is refused in origin/main's words: core/archive_member_neighbors.mojo)
            raise Error("ValueError: mojolearn: save does not store a model fitted on a fingerprint metric ('tanimoto', "
                + "'jaccard', 'minmax'); keep the fingerprints and call fit again")
        _own_points(slot)
        call[].dst = MemberMatrix(Int(slot[].points.unsafe_ptr()), slot[].rows, slot[].features)
    elif block == NEIGHBORS_BLOCK_TARGETS:
        _own_targets(slot)
        # One row per output (lane w3f3-k: outputs x rows).
        if slot[].regressor:
            call[].dst = MemberMatrix(Int(slot[].targets.unsafe_ptr()), slot[].outputs, slot[].rows)
        else:
            call[].dst = MemberMatrix(Int(slot[].codes.unsafe_ptr()), slot[].outputs, slot[].rows, MEMBER_I32)
    elif block == NEIGHBORS_BLOCK_REPORT_TILE or block == NEIGHBORS_BLOCK_REPORT_CANDIDATES:
        # THE MEMBER FORM's query reports (lane M-NBR): Python's holder values, set by the last query since the fit
        var tile = block == NEIGHBORS_BLOCK_REPORT_TILE
        var word = slot[].report_tile if tile else slot[].report_candidates
        var attribute = String("used_query_tile_") if tile else String("n_candidate_distances_")
        if word == -2:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute '" + attribute + "'")
        if word == -1:
            raise Error("ValueError: mojolearn core C API: " + _name(slot) + "." + attribute + " is None: the last "
                + "search ran no query tile (the random ball cover, a tree or a fingerprint search answered it)")
        slot[].report_words[0 if tile else 1] = Int64(word)
        call[].dst = MemberMatrix(Int(slot[].report_words.unsafe_ptr()) + (0 if tile else 8), 1, 1, MEMBER_I64)
    elif block == NEIGHBORS_BLOCK_EXECUTION:
        # lane w749a: `execution_` (cluster/neighbor_search.mojo NEIGHBOR_EXEC_*), the last search's words since the
        # fit: where it ran against the device asked for, what answered it, a tree's route. A view of the state's
        # three int32 words; refused before any search, as the query reports are
        if not slot[].searched:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'execution_'")
        call[].dst = MemberMatrix(Int(slot[].search.execution.unsafe_ptr()), 1, NEIGHBOR_EXEC_WORDS, MEMBER_I32)
    elif block == NEIGHBORS_BLOCK_ROWS:
        # lane M-NBR: `n_samples_fit_` (the fitted rows the state holds), 1 x 1 int64: the family's shape reading has
        # no rows entry (core/member_host_surface.mojo `member_host_shape`: -1), so the attribute was refused before
        slot[].report_words[2] = Int64(slot[].rows)
        call[].dst = MemberMatrix(Int(slot[].report_words.unsafe_ptr()) + 16, 1, 1, MEMBER_I64)
    elif block == NEIGHBORS_BLOCK_EFFECTIVE_METRIC:
        # lane AUDIT-P3-M-NBR: `effective_metric_` (the radius estimators' member form), 1 x 1 int32 text code
        if slot[].effective[0] < 0:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'effective_metric_'")
        call[].dst = MemberMatrix(Int(slot[].effective.unsafe_ptr()), 1, 1, MEMBER_I32)
    elif block == NEIGHBORS_BLOCK_METRIC_PARAMS:
        # lane lack-b3: `effective_metric_params_` (made at NEW), a view
        if slot[].effective[0] < 0:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'effective_metric_params_'")
        var k = len(slot[].metric_params)
        call[].dst = MemberMatrix(Int(slot[].metric_params.unsafe_ptr()), 1 if k > 0 else 0, k, MEMBER_F64)
    elif block == NEIGHBORS_BLOCK_OUTLIER_LABEL:
        # lane lack-b3: the radius classifier's `outlier_label_` as class codes (made by the fit's `_radius_tables`)
        if slot[].kind != NB_KIND_RADIUS_CLASSIFIER or not slot[].member_form:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'outlier_label_'")
        var outs = slot[].outputs if slot[].outlier != 0 else 0
        call[].dst = MemberMatrix(Int(slot[].outlier_values.unsafe_ptr()), 1 if outs > 0 else 0, outs, MEMBER_I32)
    elif block == NEIGHBORS_BLOCK_OUTPUTS_2D:
        # lane lack-b3: `outputs_2d_` of a supervised state (the fit's y columns, which the state holds)
        if slot[].unsupervised:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'outputs_2d_'")
        slot[].outputs_2d[0] = 1.0 if slot[].outputs > 1 else 0.0
        call[].dst = MemberMatrix(Int(slot[].outputs_2d.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT:
        # audit adapter-split-key: `n_classes_per_output_` of a classifier, the per-output cut of predict_proba (the
        # schema method key "split_by_attribute"): each output's class count, the differences of `class_off` (the
        # running offsets predict_proba's columns follow, made at fit / import), int64 1 x outputs; Python's None
        # (MEMBER_NONE, rows 0) for a one-output fit, whose predict_proba every adapter answers whole. Once per read
        if slot[].unsupervised or slot[].regressor:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'n_classes_per_output_'")
        var outs = slot[].outputs
        if outs <= 1:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_NONE)
        else:
            if len(slot[].class_off) != outs + 1:
                raise Error("RuntimeError: mojolearn core: a " + _name(slot) + " member holds no class count per "
                    + "output for its " + String(outs) + " outputs")
            slot[].per_output.clear()
            for j in range(outs):  # small-loop(the fit's outputs, once per read)
                slot[].per_output.append(Int64(slot[].class_off[j + 1] - slot[].class_off[j]))
            call[].dst = MemberMatrix(Int(slot[].per_output.unsafe_ptr()), 1, outs, MEMBER_I64)
    elif block == NEIGHBORS_BLOCK_SPACE_POINTS:
        # lane w709: the moved rows of a state with metric_params, a view; rows 0 without
        call[].dst = MemberMatrix(_search_points(slot), slot[].rows, slot[].features) if slot[].space.on() else (
            MemberMatrix(0, 0, 0))
    elif block == NEIGHBORS_BLOCK_CSR_STARTS or block == NEIGHBORS_BLOCK_CSR_IDS or block == NEIGHBORS_BLOCK_CSR_DATA:
        # THE MEMBER FORM's radius RESULT (lane M-NBR), each array 1 x its count
        if slot[].csr_rows < 0:
            raise Error("member ABI: a " + _name(slot) + " member holds no radius result to export")
        if block == NEIGHBORS_BLOCK_CSR_STARTS:
            call[].dst = MemberMatrix(Int(slot[].csr_starts.unsafe_ptr()), 1, slot[].csr_rows + 1, MEMBER_I32)
        elif block == NEIGHBORS_BLOCK_CSR_IDS and slot[].csr_graph:
            call[].dst = MemberMatrix(Int(slot[].csr_ids32.unsafe_ptr()), 1, slot[].csr_edges, MEMBER_I32)
        elif block == NEIGHBORS_BLOCK_CSR_IDS:
            call[].dst = MemberMatrix(Int(slot[].csr_ids.unsafe_ptr()), 1, slot[].csr_edges, MEMBER_I64)
        elif len(slot[].csr_data) < slot[].csr_edges:
            # radius_neighbors(return_distance=False) on a device column held no distances (`_radius_csr`): none to
            # export (the core leaves that output out of the RESULT and marks it absent, so it does not ask)
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_F32)
        else:
            call[].dst = MemberMatrix(Int(slot[].csr_data.unsafe_ptr()), 1, slot[].csr_edges)
    else:
        raise Error("member ABI: a k-NN member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count
    call[].classes = 0 if slot[].unsupervised else slot[].classes


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    if call[].block == NEIGHBORS_BLOCK_POINTS:
        _dense(call[].x, MEMBER_F32, "the fitted points", estimator)
        var count = call[].x.rows * call[].x.cols
        _reports_reset(slot)  # lane M-NBR: an import is a new fit for the reports and the radius RESULT
        _csr_drop(slot)
        _release_index(slot)
        slot[].fitted = False
        slot[].door_route = False
        slot[].fp = False
        slot[].points_addr = 0
        slot[].fold_base = 0
        slot[].fold_base_rows = 0
        slot[].fold_rows = List[Int64]()
        slot[].outlier_given = List[Int32]()  # leftovers2: a given outlier_label comes back with its own block
        slot[].per_output = List[Int64]()  # and so do the class counts of several outputs
        slot[].points = List[Float32](length=count, fill=Float32(0.0))
        unsafe_memcpy(dest=slot[].points.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].rows = call[].x.rows
        slot[].features = call[].x.cols
    elif call[].block == NEIGHBORS_BLOCK_TARGETS and not slot[].unsupervised:
        var count = call[].x.rows * call[].x.cols
        slot[].fitted = False
        slot[].targets_addr = 0
        # One row per output (lane w3f3-k: outputs x rows).
        slot[].outputs = max(call[].x.rows, 1)
        if slot[].regressor:
            _dense(call[].x, MEMBER_F32, "the fitted targets", estimator)
            slot[].targets = List[Float32](length=count, fill=Float32(0.0))
            unsafe_memcpy(dest=slot[].targets.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data),
                count=count)
        else:
            _dense(call[].x, MEMBER_I32, "the fitted class codes", estimator)
            slot[].codes = List[Int32](length=count, fill=Int32(0))
            unsafe_memcpy(dest=slot[].codes.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data),
                count=count)
    elif call[].block == NEIGHBORS_BLOCK_OUTLIER_GIVEN and slot[].kind == NB_KIND_RADIUS_CLASSIFIER:
        # leftovers2: the given outlier_label's (class column, code) per output, outputs x 2 int32, copied once; the
        # completing import rebuilds the vote tables from it (`_radius_tables`, checked against the classes there)
        _dense(call[].x, MEMBER_I32, "the given outlier_label's classes", estimator)
        var count = call[].x.rows * call[].x.cols
        if call[].x.cols != 2:
            raise Error("ValueError: mojolearn: the model bytes hold the given outlier_label as " + String(call[].x.rows)
                + " x " + String(call[].x.cols) + "; outputs x 2 (class column, code) expected")
        slot[].outlier_given = List[Int32](length=count, fill=Int32(0))
        unsafe_memcpy(dest=slot[].outlier_given.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data),
            count=count)
    elif (call[].block == NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT and not slot[].unsupervised and not slot[].regressor):
        # each output's class count (the walk's last block of a classifier of several outputs), read by the completing
        # import below when the caller gives none
        if not call[].x.dense_host(MEMBER_I64):
            raise Error("TypeError: a " + estimator + " member reads the class counts as a dense host int64 view")
        var count = call[].x.rows * call[].x.cols
        slot[].per_output = List[Int64](length=count, fill=Int64(0))
        unsafe_memcpy(dest=slot[].per_output.unsafe_ptr(), src=MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=call[].x.data), count=count)
    elif call[].block == NEIGHBORS_BLOCK_LEAF_SIZE:
        # lane w749b: the leaf size of a tree-word state (the walk's last block); the tree is built at the first
        # search after the completing import
        if not call[].x.dense_host(MEMBER_I32):
            raise Error("TypeError: a " + estimator + " member reads its leaf_size as a dense host int32 view")
        neighbor_leaf_import(slot[].search, estimator, call[].x.data, call[].x.rows * call[].x.cols)
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a k-NN member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    _search_admit(slot)  # (a model file that pairs a tree word with a metric no tree searches)
    if slot[].unsupervised:
        # Lane mf-member8: the points are the whole fitted state.
        if slot[].rows == 0 or len(slot[].points) != slot[].rows * slot[].features:
            raise Error("member ABI: a fitted " + _name(slot) + " state needs its points")
        slot[].points_addr = Int(slot[].points.unsafe_ptr())
        _search_fit(slot, call, False)  # lane w749a: the tree route's reset
        _space_fit(slot, call)  # lane w709: metric_params (the file and the blocks hold the rows as given)
        slot[].fitted = True
        return
    var targets = len(slot[].targets) if slot[].regressor else len(slot[].codes)
    if (slot[].rows == 0 or len(slot[].points) != slot[].rows * slot[].features
            or targets != slot[].rows * slot[].outputs):
        raise Error("member ABI: a fitted k-NN state needs its points and one target per point and output")
    slot[].points_addr = Int(slot[].points.unsafe_ptr())
    slot[].targets_addr = Int(slot[].targets.unsafe_ptr()) if slot[].regressor else Int(slot[].codes.unsafe_ptr())
    if not slot[].regressor:
        if slot[].outputs == 1 and call[].classes < 1:
            raise Error("member ABI: a k-NN classifier import needs the class count")
        var outs = slot[].outputs
        if outs > 1 and call[].class_counts == 0 and len(slot[].per_output) == outs:
            # the walk's own counts (positive and in int32's range, as the file's reader checks a head's), as the words
            # `_set_class_counts` reads
            var counts = List[Int](capacity=outs)
            for j in range(outs):  # small-loop(the outputs, once per import)
                if slot[].per_output[j] < 1 or slot[].per_output[j] > 2147483647:
                    raise Error("ValueError: mojolearn: a fitted " + estimator + " state holds a class count of "
                        + String(slot[].per_output[j]) + "; the state is damaged")
                counts.append(Int(slot[].per_output[j]))
            call[].class_counts = Int(counts.unsafe_ptr())
            try:
                _set_class_counts(slot, call, outs)
            finally:
                call[].class_counts = 0
            _ = len(counts)  # read through its address above
        else:
            _set_class_counts(slot, call, outs)
        _present_codes(slot)
        if slot[].kind == NB_KIND_RADIUS_CLASSIFIER:
            # lane M-NBR: the member form's vote tables, as its fit makes them; a given outlier_label from the walk's
            # block (leftovers2), never the fit-only array block
            _radius_tables(slot, call, True)
    _search_fit(slot, call, False)  # lane w749a: the tree route's reset
    _space_fit(slot, call)  # lane w709: metric_params
    slot[].fitted = True


# ---------------------------------------------------------------- THE IVF KIND
# (lane IVF, wave 6; the numbers are core/neighbors_ivf_words.mojo's.) `IVFIndex`'s resident IVF-Flat index is
# the state of this member: its handle is minted here (the resident BUILD of a GPU fit, or the PREPARE of the
# five fitted arrays at the first search after a CPU fit, a load, an extend or a replaced array), read by every
# search and by the list-vector export (save, clone, pickle, a shard split, the extend of a device index), and
# released here at FREE, once: the doors' `_resident` tuple `(key, handle, binding)` and its releases (fit /
# extend / a stale key: `ivf_release_held`; the native finalizer, bindings/host_archive_lifetime_door.mojo) are
# gone; the state's owner object sits in the estimator's `_resident` field. Moved unchanged (file:line at
# d3d5ebf6e1): the BUILD bindings/neighbors_ann_native_door.mojo `_ivf_fit` :457-464 (`ivf_door_build` on a
# device key); the PREPARE bindings/neighbor_query_native_door.mojo `_ivf_snapshot_resident` :591; the search
# :399-402 (`ivf_door_search` with the handle); the export :279 / :520 / :644,
# bindings/parallel_neighbor_worker_door.mojo :718, bindings/archive_schema_native_door.mojo :1009 (the image's
# `ivf_flat_index_export` through the archive export table: the same IVF_OP_INDEX_EXPORT body); the release
# bindings/neighbors_ann_native_door.mojo `ivf_release_held` :307-310, bindings/host_archive_lifetime_door.mojo
# :98 / :121 (the image's `ivf_flat_index_release` export: the same IVF_OP_INDEX_RELEASE body). The same table
# calls with the same words: no kernel, word or order changes. THE GIL is the caller's, as the door's
# `ivf_door_*` decided it from the image's key: HELD around every call on a GPU image (its registry and its
# DeviceContext are serialized by it), released around the BUILD / PREPARE / search on a CPU image (its
# registry is locked); the export and the release always run with it held.


def _ivf_key(slot: _SlotPtr) -> IvfEntryKey:
    """The IVF table key of the image that minted the state's handle."""
    var word = slot[].ivf_key
    return IvfEntryKey(word & 255, (word >> 8) & 255, (word >> 16) & 255)


def _ivf_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """MEMBER_OP_FIT of the IVF kind (NB_ROUTE_DOOR). Option words (NB_IVF_FIT_WORDS): [THE FAMILY WORD, the
    IVF table key word of the image to run on, n_lists, metric code, kmeans_n_iters, random_state]. Views: `x`
    float32 n x dim (NB_IVF_BUILD: the rows to build from; else the fitted list vectors `list_data_`), `dst`
    the centres (float32 n_lists x dim), `weights` their squared norms (float32 n_lists x 1), `y` the list
    offsets (int32 (n_lists + 1) x 1), `column_index` the row ids (int32 n x 1): the BUILD's four outputs, or
    the fitted arrays the PREPARE admits and copies (both images copy them into their own index: nothing is
    borrowed after FIT returns). The caller ran every check of the public fit or search (words, shapes,
    dtypes, the metric, the frozen arrays) with the estimator's name; this is the one table call. A state that
    held an index releases it first."""
    if call[].param_count != NB_IVF_FIT_WORDS or not call[].params:
        raise Error("member ABI: an IVFIndex member's fit takes " + String(NB_IVF_FIT_WORDS) + " option words")
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var build = (Int(words[0]) & NB_IVF_BUILD) != 0
    var key_word = Int(words[1])
    var key = IvfEntryKey(key_word & 255, (key_word >> 8) & 255, (key_word >> 16) & 255)
    var n_lists = Int(words[2])
    var metric = Int(words[3])
    var n = call[].x.rows
    var dim = call[].x.cols
    var spans = IvfIndexSpans(call[].dst.data, call[].weights.data, call[].y.data, call[].column_index.data,
                              0 if build else call[].x.data)
    _release_index(slot)
    slot[].fitted = False
    var handle = IVF_NO_HANDLE
    if build:
        if not key.on_device():
            raise Error("member ABI: an IVFIndex member builds a resident index on a GPU image only")
        handle = ivf_build_run(key, IvfBuildRequest(call[].x.data, spans^, IvfIndexWords(n, dim, n_lists, metric),
                                                    Int(words[4]), Int(words[5])))
    else:
        # A read argument: passed as the other callers pass it (bindings/ivf_ops_native_door.mojo:81).
        handle = ivf_prepare_run(key, spans, IvfIndexWords(n, dim, n_lists, metric), False)
    if handle <= 0:
        # Unreachable (both registries mint handles from 1); a state never holds a handle it cannot release.
        raise Error("RuntimeError: mojolearn IVFIndex: the IVF image kept no resident index")
    slot[].handle = handle
    slot[].ivf_key = key_word
    slot[].rows = n
    slot[].features = dim
    slot[].ivf_lists = n_lists
    slot[].ivf_metric = metric
    slot[].door_route = True
    slot[].fitted = True


def _ivf_query(slot: _SlotPtr, call: _CallPtr) raises:
    """The IVF kind's family queries (MEMBER_OP_PREDICT, NB_ROUTE_DOOR | MEMBER_FAMILY_QUERY, `call.block`).
    NB_QUERY_IVF_SEARCH: option words [n_neighbors, n_probes] (NB_IVF_SEARCH_WORDS); `x` the queries (float32
    m x dim, as the caller admitted them), `dst` the distances (float32 m x k), `y` the ids (int32 m x k),
    `column_index` the per-query candidate counts (int32 m x 1), `row_index` the sample filter (int32 n x 1;
    not given: none): the search of the resident index, as the door's `ivf_door_search` with the handle (no
    fitted array is read). NB_QUERY_IVF_EXPORT: `dst` float32 n x dim receives the index's list vectors (the
    device index's export), the state unchanged."""
    if not slot[].fitted or slot[].handle == 0:
        raise Error("RuntimeError: resident IVF index was released before its list data was read")
    var which = call[].block
    if which == NB_QUERY_IVF_EXPORT:
        var count = slot[].rows * slot[].features
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows * call[].dst.cols != count:
            raise Error("ValueError: the IVF list-vector buffer holds n_rows_ x n_features_in_ float32 words")
        ivf_export_run(_ivf_key(slot), slot[].handle, call[].dst.data, count)
        return
    if which != NB_QUERY_IVF_SEARCH:
        raise Error("member ABI: an IVFIndex member has no family query " + String(which))
    if call[].param_count != NB_IVF_SEARCH_WORDS or not call[].params:
        raise Error("member ABI: an IVFIndex member's search takes " + String(NB_IVF_SEARCH_WORDS) + " option words")
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var index = IvfIndexWords(slot[].rows, slot[].features, slot[].ivf_lists, slot[].ivf_metric)
    ivf_search_run(_ivf_key(slot), IvfSearchRequest(
        index^, slot[].handle, IvfIndexSpans(0, 0, 0, 0, 0), call[].x.data, call[].dst.data, call[].y.data,
        call[].column_index.data, call[].row_index.data, call[].x.rows, Int(words[0]), Int(words[1]), False))


def _ivf_member(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """Every operation on a state of the IVF kind (its NEW, FREE and CAPABILITIES are the dispatcher's)."""
    var door = (call[].flags & NB_ROUTE_DOOR) != 0
    if operation == MEMBER_OP_FIT and door:
        _ivf_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and door and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        _ivf_query(slot, call)
    else:
        member_unsupported(String("IVFIndex"), operation)


def _ann_search_flags(call: _CallPtr, owner: String, n: Int) raises -> Int:
    """An ANN search's `filter` (parity-main G05; core/schema/ann.json: array 0 of the search's block, optional):
    0 when not given, else the address of its n one-byte flags. The door's refusal and its condition (origin/main
    bindings/neighbors_ann_query_native_door.mojo `_mask`: rank 1, n_rows_ long, a one-byte bool, row-major), in
    its words (cluster/neighbors_ann_query_run.mojo `ann_mask_refusal`). Once per search; nothing for a search without
    a filter."""
    if call[].array_count < 1 or call[].arrays == 0:
        return 0
    var data = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[0]
    if data == 0:
        return 0
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_ranks)[0]) if (
        call[].array_ranks != 0) else 1
    var extents = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].array_shapes)[0] if (
        call[].array_shapes != 0) else 0
    var length = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)[0]) if extents != 0 else -1
    var word = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_dtypes)[0]) if (
        call[].array_dtypes != 0) else -1
    # the dtype word's low byte is the MEMBER dtype (bool and uint8 alike: one byte); 256 is column-major, which a
    # rank-1 view does not need
    if rank != 1 or length != n or (word & 255) != _ANN_FILTER_DTYPE:
        raise Error(ann_mask_refusal(owner, n))
    return data


#: capi/mojolearn_core.h MOJOLEARN_DTYPE_BOOL (one byte, 0 false): a bool filter's dtype word (parity-main G07)
comptime _IVF_FILTER_BOOL = 16


def _ivf_search_flags(call: _CallPtr, n: Int) raises -> Int:
    """IVFIndex.search's `filter` (parity-main G07; array 0 of the search's block, optional, as `_ann_search_flags`):
    0 when not given, else the address of its n one-byte flags. origin/main's refusals in their order and words
    (bindings/neighbor_query_native_door.mojo:291-329 `_ivf_filter`): the dtype (bool: one byte), the rank (1), then
    one flag per indexed row. Once per search; nothing for a search without a filter."""
    if call[].array_count < 1 or call[].arrays == 0:
        return 0
    var data = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[0]
    if data == 0:
        return 0
    var word = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_dtypes)[0]) if (
        call[].array_dtypes != 0) else -1
    var byte_kind = word & 255
    if byte_kind != _IVF_FILTER_BOOL and byte_kind != _ANN_FILTER_DTYPE:
        raise Error("ValueError: IVF filter must have boolean dtype")
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_ranks)[0]) if (
        call[].array_ranks != 0) else 1
    if rank != 1:
        raise Error("mojolearn: filter must be 1-D, got " + String(rank) + "-D")
    var extents = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].array_shapes)[0] if (
        call[].array_shapes != 0) else 0
    var length = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)[0]) if extents != 0 else -1
    if length != n:
        raise Error("ValueError: IVF filter must have one flag per indexed row")
    return data


def _ivf_metric_name(code: Int) -> String:
    """An IVFIndex metric code's name (core/schema/neighbors.json spellings: 0 'sqeuclidean', 1 'euclidean')."""
    return String("euclidean") if code == 1 else String("sqeuclidean")


def _index_member(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """THE INDEX KINDS' MEMBER FORM (lane M-NBR, pass 3): every operation on IVFIndex made through the C library
    (kind 6, member form) and on the four ANN indexes (kinds 7 to 10), over cluster/ann_member_form.mojo's bodies and
    the table of the route's `third` (core/member_route_rows_p3nbr.mojo; on a device column the image's resident
    index, minted through it and released at refit and FREE). FIT: X (dense float32 host, admitted by the caller);
    IVFIndex reads its fit option words (MEMBER_FIT_OPTIONS: [2] n_lists, [3] metric, [4] kmeans_n_iters,
    [5] random_state; the schema's fit_option words), the ANN kinds their NEW words. PARTIAL_FIT (IVFIndex only):
    `extend(X)`. MEMBER_OP_PREDICT + MEMBER_FAMILY_QUERY, block NB_QUERY_IVF_SEARCH: `search(queries)` into `dst`
    (float32 distances) and `y` (the second output: int32 ids), m x n_neighbors (IVFIndex: option words [0]
    n_neighbors, [1] n_probes, the schema's call_option words; the ANN kinds: their NEW words). EXPORT: the fitted
    arrays by name (MEMBER_BLOCK_FAMILY + ANN_BLOCK_*, MEMBER_BLOCK_SCALARS)."""
    var ivf = slot[].kind == NB_KIND_IVF
    var kind = ANN_FITTED_IVF if ivf else slot[].kind - NB_KIND_ANN_PQ
    var owner = ann_member_owner(kind)
    if operation == MEMBER_OP_EXPORT:
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
            # THE SAVE WALK (lane SFIX-RESTORE; cluster/ann_member_form.mojo `ann_member_walk`): index i is the kind's
            # i-th fitted array, answered by its name; before, the walk was refused ("has no fitted block 0")
            if not slot[].fitted:
                raise Error("NotFittedError: mojolearn " + owner + ": call fit before reading its fitted arrays")
            var walk = ann_member_walk(kind)
            if call[].block < 0 or call[].block >= len(walk):
                raise Error("member ABI: a fitted " + owner + " has " + String(len(walk)) + " fitted blocks")
            var at = walk[call[].block]
            call[].block = MEMBER_BLOCK_SCALARS if at < 0 else MEMBER_BLOCK_FAMILY + at
            call[].out_cols = len(walk)
        var offset = -1 if call[].block == MEMBER_BLOCK_SCALARS else call[].block - MEMBER_BLOCK_FAMILY
        if offset < -1:
            raise Error("member ABI: a " + owner + " member has no fitted block " + String(call[].block))
        var held = slot[].handle
        call[].dst = ann_member_export(slot[].ann, slot[].handle_entry.call, held, offset)
        return
    if operation == MEMBER_OP_IMPORT:
        if (call[].block == MEMBER_BLOCK_FAMILY + ANN_BLOCK_CANDIDATES and (call[].flags & MEMBER_IMPORT_DONE) == 0
                and slot[].fitted):
            # audit w540-p4a: a fitted IVFIndex's `n_candidates_` from its search over devices (cluster/ann_member_form
            # .mojo `ann_member_set_candidates`); not a block of the SAVE walk, the fit and resident index untouched.
            # One compare for every RESTORE block
            ann_member_set_candidates(slot[].ann, call[].x)
            return
        # THE RESTORE of the SAVE walk (lane SFIX-RESTORE): the previous resident index goes at the first block; the
        # restored state prepares its own at its first search (`ann_member_search` / `ivf_member_search`)
        _release_index(slot)
        slot[].fitted = False
        var done = (call[].flags & MEMBER_IMPORT_DONE) != 0
        var at = -3  # not a block of the walk
        if call[].block == MEMBER_BLOCK_SCALARS:
            at = -1
        elif call[].block == 0:
            at = -2  # a bare completion
        elif call[].block >= MEMBER_BLOCK_FAMILY:
            at = call[].block - MEMBER_BLOCK_FAMILY
        if at == -3 or (at == -2 and not done):
            raise Error("member ABI: a " + owner + " member imports no fitted block " + String(call[].block))
        if ann_member_import(slot[].ann, kind, at, call[].x, done):
            slot[].rows = slot[].ann.n
            slot[].features = slot[].ann.dim
            slot[].fitted = True
        return
    if not call[].route.has_third:
        raise Error("NotImplementedError: mojolearn core: this library was built without the " + owner
            + " operations (an internal error of this build; please report it)")
    var entry = call[].route.third.call
    var on_device = call[].route.vendor != 0
    if operation == MEMBER_OP_FIT or operation == MEMBER_OP_PARTIAL_FIT:
        _whole(call, owner)
        if call[].weights.rows > 0:
            raise Error("TypeError: a " + owner + " member fits no sample_weight")
        _dense(call[].x, MEMBER_F32, "X", owner)
        var x = call[].x
        if operation == MEMBER_OP_PARTIAL_FIT:
            if not ivf:
                member_unsupported(owner, operation)
            if not slot[].fitted:
                raise Error("ValueError: mojolearn IVFIndex: call fit (or load) before extend")
            # the handle through a local (one mutable reference into the slot per argument list)
            var held = slot[].handle
            ivf_member_extend(slot[].ann, slot[].handle_entry.call if held != 0 else entry, held, x.data, x.rows,
                              x.cols)
            slot[].handle = held
            slot[].rows = slot[].ann.n
            return
        # lane nf-pa (wave 4): the CPU column BUILDS the index (route.third is ivf/ops_entry_host_build.mojo
        # `ivf_ops_host_v1`, the host build `host_ivf_build` that checks/native_tests/ivf_host_brute_force.mojo checks;
        # `ivf_member_fit` takes it when not on a device). The refusal that stood here (the old Python door's
        # CPU-only-install ImportError) refused a build the core serves: removed (AGENTS.md "No release without CPU and
        # GPU working").
        _release_index(slot)  # a refit replaces the index: the previous resident copy goes
        slot[].fitted = False
        var handle = 0
        if ivf:
            if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < 6 or call[].params == 0:
                raise Error("member ABI: an IVFIndex member's fit takes its six fit option words")
            var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
            var options = List[Float64](capacity=6)
            for i in range(6):  # small-loop(the six fit option words, once per fit)
                options.append(given[i])
            options[3] = Float64(slot[].ivf_metric)  # lane w19-core: the state's metric (NEW word 5), not an option word
            handle = ivf_member_fit(slot[].ann, entry, on_device, options, x.data, x.rows, x.cols)
        else:
            var words = slot[].ann_words.copy()  # ten words, once per fit (the slot's `ann` is the mutable one)
            handle = ann_member_fit(slot[].ann, entry, on_device, kind, words, x.data, x.rows, x.cols)
        slot[].handle = handle
        slot[].handle_entry = call[].route.third
        slot[].rows = x.rows
        slot[].features = x.cols
        slot[].fitted = True
        return
    if (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == NB_QUERY_IVF_SEARCH):
        if not slot[].fitted:
            # the doors' first check of a search (bindings/neighbor_query_native_door.mojo:326-327,
            # bindings/neighbors_ann_query_native_door.mojo:417-418)
            if ivf:
                raise Error("ValueError: call fit or load before search")
            raise Error("ValueError: mojolearn " + owner + ": call fit before search")
        _whole(call, owner)
        _dense(call[].x, MEMBER_F32, "the queries", owner)
        var q = call[].x
        var k = 0
        if ivf:
            if slot[].ann.metric != slot[].ivf_metric:
                # lane w19-core (w16-pa tail4 row 8, the old package's _ivf_impl.search): the metric is a property of
                # the BUILT index; after set_params(metric=...) carried the fit, a search under the new name is refused
                # naming both (was answered under the built metric while get_params said the new one). One compare
                raise Error("ValueError: mojolearn IVFIndex: metric='" + _ivf_metric_name(slot[].ivf_metric)
                    + "' no longer names the metric the index was built under ('"
                    + _ivf_metric_name(slot[].ann.metric) + "'): fit again to search under it")
            if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < 2 or call[].params == 0:
                raise Error("member ABI: an IVFIndex member's search takes its two option words")
            k = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[0])
        else:
            k = Int(slot[].ann_words[3])
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != q.rows or call[].dst.cols != k:
            raise Error("ValueError: search writes its distances into the call's output, float32 n_queries x "
                + "n_neighbors (" + String(q.rows) + " x " + String(k) + ")")
        if not call[].y.dense_host(MEMBER_I32) or call[].y.rows != q.rows or call[].y.cols != k:
            raise Error("ValueError: search writes its indices into the second output, int32 n_queries x "
                + "n_neighbors (" + String(q.rows) + " x " + String(k) + ")")
        # the handle through a local (one mutable reference into the slot per argument list); written back at once
        var held = slot[].handle
        var minted = held == 0
        if ivf:
            var probes = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[1])
            var ivf_flags = _ivf_search_flags(call, slot[].ann.n)
            ivf_member_search(slot[].ann, entry, held, k, probes, q.data, q.rows, q.cols, call[].dst.data,
                              call[].y.data, ivf_flags)
        else:
            # the ten words lent out of the slot by swap for the call and swapped back (the slot's `ann` is the mutable
            # one); care-classical (2026-12-08): was a `.copy()`, a heap list per search
            var flags = _ann_search_flags(call, owner, slot[].ann.n)
            var words = List[Float64]()
            swap(words, slot[].ann_words)
            try:
                ann_member_search(slot[].ann, entry, on_device, held, words, q.data, q.rows, q.cols, call[].dst.data,
                                  call[].y.data, flags)
            finally:
                swap(words, slot[].ann_words)
        slot[].handle = held
        if minted and held != 0:
            slot[].handle_entry = call[].route.third  # the resident index this search prepared
        return
    if (operation == MEMBER_OP_OUTPUTS and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == NB_QUERY_IVF_SEARCH):
        # lane fix-classical (smoke 2afcec3334: "IVFPQIndex.search's output is not sized by the core", the IVF and
        # the four ANN kinds): THE SEARCH'S SIZE for the core's sizing ask (core/member_host_door.mojo
        # `member_host_call_result` asks a query with no schema size rule AS ITSELF and takes the member's rows):
        # n_queries x n_neighbors float32 distances (the int32 ids, the second output, take the same shape), k read
        # as the search reads it. Once per sizing call; nothing on the search itself
        if not slot[].fitted:
            if ivf:
                raise Error("ValueError: call fit or load before search")
            raise Error("ValueError: mojolearn " + owner + ": call fit before search")
        var k = 0
        if ivf:
            if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < 2 or call[].params == 0:
                raise Error("member ABI: an IVFIndex member's search takes its two option words")
            k = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[0])
        else:
            k = Int(slot[].ann_words[3])
        call[].dst.rows = call[].x.rows
        call[].out_cols = k
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return
    member_unsupported(owner, operation)


def _out_dtype(regressor: Bool, asked: Int) -> Int:
    """The element type of `dst` for the asked operation: the classifier's
    predict writes int32 codes, every other output float32."""
    if not regressor and asked == MEMBER_OP_PREDICT:
        return MEMBER_I32
    return MEMBER_F32


# MEMBER_CAN_TEST_ROWS: none: bit clear. The k-NN RUN makes no finite test of
# X or y: `knn_check_metric_input` (neighbors/neighbors_knn_run.mojo:285)
# refuses only negative X for jensenshannon, and the search entries return
# no status. The caller's admission makes the finite scan.


def _neighbors_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    # MEMBER_BORROWS_FIT (both kinds): a fitted state reads the caller's X
    # and y views until MEMBER_EXPORT_OWN, or the export of both blocks, has
    # copied them (LIFETIME in the module docstring).
    # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device,
    # 2026-12-09, trace in ~/mojolearn-evidence/briefs-20261209/
    # lock-device-RESULT.md "neighbors"): every process-wide registry the
    # kinds reach has its own lock: this store (`shared_slot_lock`), the k-NN
    # resident index (neighbors/resident_index.mojo, lock word + leases), the
    # IVF-Flat and ANN resident registries (ivf/resident.mojo,
    # x_ann/resident.mojo: core/registry_lock.mojo + ArcPointer leases), the
    # arena cache (core/arena_cache_run.mojo); the images' process contexts
    # and rings are used only under the device-work lock (`member_call`, the
    # entries' DeviceWorkHold). So its C calls take no process lock and two
    # states run at once, as two threads did through the old door (which
    # released the GIL around the same RUN functions). Was MEMBER_GIL_DOOR.
    # MEMBER_CAN_MULTI_OUTPUT (lane w3f3-k): both kinds take a 2-D y, as
    # scikit-learn's KNeighborsClassifier / KNeighborsRegressor and the
    # estimators' own fit do (THE 2-D y in the module docstring).
    comptime _REGRESSOR = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        | MEMBER_BORROWS_FIT | MEMBER_GIL_FREE | MEMBER_CAN_MULTI_OUTPUT)
    comptime _CLASSIFIER = _REGRESSOR | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_CLASSIFIER
    # Lane mf-member8: NearestNeighbors / RadiusNeighbors fit, export and
    # import their points; no predict, no coef_ or importances.
    comptime _POINTS = (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT | MEMBER_GIL_FREE
        | MEMBER_IGNORES_Y)
    if operation == MEMBER_OP_CAPABILITIES:
        # ROW_INDEX | SCOPE (lane vdf-scope-cluster2a): the k-NN kinds take a
        # host row index (a fold) on both columns; on the device column a
        # pinned X in a resident scope stays resident and the index and the
        # queries are the fold's rows gathered on the device.
        var folds = MEMBER_CAN_ROW_INDEX | (MEMBER_CAN_SCOPE if call[].route.vendor != 0 else 0)
        if call[].state == 0:
            return _CLASSIFIER | folds
        var kind = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if kind[].kind == NB_KIND_IVF and kind[].member_form:
            # lane M-NBR: IVFIndex's member form: fit, search, extend (PARTIAL_FIT) and its fitted arrays.
            # lane SFIX2: and IMPORT, the RESTORE of the SAVE walk that `_index_member` serves (MEMBER_OP_IMPORT,
            # lane SFIX-RESTORE 020b63288a); the bit was left clear, so the declaration denied a served operation
            return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PARTIAL_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        if kind[].kind >= NB_KIND_ANN_PQ:
            # lane M-NBR: the ANN kinds (member form only): fit, search and their fitted arrays; nothing borrowed.
            # lane SFIX2: IMPORT as IVFIndex's above (the same `_index_member` RESTORE, `ann_member_import`)
            return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        if kind[].kind == NB_KIND_IVF:
            # THE IVF KIND (lane IVF): its door-form fit and family queries only; nothing is borrowed after
            # FIT; the GIL rule is the image key's (see THE IVF KIND), so no MEMBER_GIL_* bit is claimed.
            return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT
        # lane doors-data D5: a fingerprint-metric state takes X as fingerprint words (MEMBER_X_FP_WORDS); 0 otherwise
        var fp_words = MEMBER_X_FP_WORDS if _fp_state(kind) else 0
        if kind[].unsupervised:
            return _POINTS | fp_words | (MEMBER_CAN_TRANSFORM if kind[].transformer != 0 else 0)
        if kind[].kind >= NB_KIND_RADIUS_CLASSIFIER:
            # lane M-NBR: the radius estimators' member form reads whole host views (no fold form)
            if kind[].regressor:
                # lane AUDIT-P3-M-NBR: the member form's predict leaves scikit-learn's "predicting NaN" notice
                return _REGRESSOR | (MEMBER_CAN_NOTICES if kind[].member_form else 0) | fp_words
            # lane doors-meta D4: the classifier's member form leaves scikit-learn's "Outlier label ... is not in
            # training classes" notice (MEMBER_NOTICE_RADIUS_OUTLIER)
            return _CLASSIFIER | (MEMBER_CAN_NOTICES if kind[].member_form else 0) | fp_words
        return (_REGRESSOR if kind[].regressor else _CLASSIFIER) | folds | fp_words
    if operation == MEMBER_OP_NEW:
        # Six words; THE DOOR ROUTE (lane L4c) may append the estimator's
        # class name for its refusals: [6] its UTF-8 byte count, then the
        # bytes packed eight per word (core/cluster_member_words.mojo).
        if call[].param_count < 6 or not call[].params:
            raise Error("member ABI: a k-NN member takes six parameters (kind, n_neighbors, metric, "
                + "metric argument, weights, query_tile)")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if words[0] >= Float64(NB_KIND_ANN_PQ) and words[0] <= Float64(NB_KIND_ANN_CAGRA):
            # THE ANN KINDS (lane M-NBR): the member form only, ten words in core/schema/ann.json's layout, kept for
            # their fit and search (no k-NN word is read)
            if call[].param_count != NB_ANN_WORDS or words[0] != Float64(Int(words[0])):
                raise Error("member ABI: an ANN index member takes " + String(NB_ANN_WORDS) + " parameters")
            var zero = List[Float64](length=8, fill=0.0)
            zero[0] = words[0]
            zero[3] = 2.0
            zero[6] = -1.0
            call[].state = _mint(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(zero.unsafe_ptr())),
                                 0, 0.0, True)
            _ = len(zero)  # read by `_mint` through its address
            var minted = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            var kept = List[Float64](capacity=NB_ANN_WORDS)
            for i in range(NB_ANN_WORDS):  # small-loop(the ten NEW words, once per construction)
                kept.append(words[i])
            minted[].ann_words = kept^
            return 0
        # Kinds 4 / 5 (lane L4f): the radius estimators' door-route states.
        # Kind 6 (lane IVF): THE IVF KIND (its words [1..5] are unread: 0, 0, 2.0, 0, 0).
        # (w520-s2: kind 3, RadiusNeighbors, was merged into kind 2, NearestNeighbors (plan P10): an unknown kind now)
        if words[0] != 0.0 and words[0] != 1.0 and words[0] != 2.0 and words[0] != Float64(
                NB_KIND_RADIUS_CLASSIFIER) and words[0] != Float64(NB_KIND_RADIUS_REGRESSOR) and words[0] != Float64(
                NB_KIND_IVF) and words[0] != Float64(NB_KIND_KNN_TRANSFORMER) and words[0] != Float64(
                NB_KIND_RADIUS_TRANSFORMER):
            raise Error("member ABI: unknown k-NN member kind")
        if words[4] != 0.0 and words[4] != 1.0:
            raise Error("member ABI: unknown k-NN weights code")
        var name = String("")
        var algorithm = 0
        var radius = 1.0
        var member_form = False
        if call[].param_count >= 8 and words[6] < 0.0:
            # (more than eight words: metric_params' tail, neighbors/metric_space.mojo THE WORDS, lane w709)
            # THE MEMBER FORM (lane M-NBR; the design of AUDIT-W1B, C_LIBRARY_PASS3_SPEC.md 9.6 (3)): eight words,
            # [6] the form and the algorithm, NEGATIVE (-1 brute force, -2 the random ball cover: NearestNeighbors'
            # 'rbc'; a negative word is never the door's name byte count, so the two forms never meet), [7] the
            # default radius of `radius_neighbors` (and the radius kinds' search). [5] of the radius classifier (kind
            # 4): its outlier rule (0 none, 1 'most_frequent').
            member_form = True
            # (lane w749a: -3 'kd_tree', -4 'ball_tree', -5 'auto': THE TREE ROUTE, cluster/neighbor_search.mojo's
            # NEIGHBOR_ALGORITHM_KD_TREE 2, _BALL_TREE 3, _AUTO 4; every k-NN and radius kind takes them)
            algorithm = -1 - Int(words[6])
            if algorithm < 0 or algorithm > NEIGHBOR_ALGORITHM_AUTO:
                raise Error("member ABI: unknown k-NN algorithm code " + String(Int(words[6])))
            if algorithm == 1 and words[0] != 2.0 and words[0] < Float64(NB_KIND_KNN_TRANSFORMER):
                raise Error("member ABI: only NearestNeighbors (kind 2) and the neighbour transformers search a random "
                    + "ball cover")
            radius = words[7]
            if words[0] == Float64(NB_KIND_RADIUS_CLASSIFIER) and words[5] != 0.0 and words[5] != 1.0 and (
                    words[5] != 2.0):  # 2: a given label (lane wire-core3, W-OUTLIER)
                raise Error("member ABI: unknown radius outlier rule " + String(words[5]))
        elif call[].param_count > 6:
            var count = Int(words[6])
            if count < 0 or call[].param_count < 7 + (count + 7) // 8:
                raise Error("member ABI: a k-NN member's name words are short")
            name = member_words_take_text(call[].params, 7, count)
        call[].state = _mint(words, algorithm, radius, member_form, call[].param_count)
        if name.byte_length() > 0:
            _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].name = name^
        if member_form and words[0] == Float64(NB_KIND_IVF):
            # lane w19-core: IVFIndex's metric is its NEW word [5] (core/schema/neighbors.json; was fit option 3), kept
            # as the state's setting: the fit builds under it, a search of an index built under another refuses
            var minted = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            minted[].ivf_metric = Int(words[5])
            minted[].query_tile = 0  # (word 5 is the k-NN kinds' query tile, which an IVF state never reads)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        _release_index(held)
        if held[].search.built:
            # lane w749a: a tree state's device words go with the state (cluster/neighbor_search.mojo
            # `neighbor_search_drop`); one compare for every other state. Quiet, as the index's release
            try:
                neighbor_search_drop(held[].search)
            except:
                pass
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # No state (member_outputs): answer from the NEW words, as a state made
        # from them and fitted on `x.cols` features, `y.cols` targets would.
        # (Lane M-NBR: six words, or the member form's eight; the ANN kinds' ten are refused below.)
        if call[].param_count < 6 or not call[].params:
            raise Error("member ABI: a k-NN member takes six parameters (kind, n_neighbors, metric, "
                + "metric argument, weights, query_tile)")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if words[0] == 2.0 or words[0] >= Float64(NB_KIND_KNN_TRANSFORMER):
            raise Error("member ABI: NearestNeighbors and the neighbour transformers have no predict")
        if words[0] >= Float64(NB_KIND_IVF):
            raise Error("member ABI: IVFIndex and the ANN indexes have no predict (their search is a query)")
        # The radius estimators (lane M-NBR): their member form answers as the k-NN kinds' (one column, or the class
        # count; several outputs as below)
        var regressing = words[0] == 1.0 or words[0] == Float64(NB_KIND_RADIUS_REGRESSOR)
        if regressing:
            if call[].flags == MEMBER_OP_PREDICT_PROBA:
                raise Error("member ABI: " + (String("KNeighborsRegressor") if words[0] == 1.0
                    else String("RadiusNeighborsRegressor")) + " has no predict_proba")
            call[].classes = 0
        var proba_cols = call[].classes
        if call[].y.cols > 1 and call[].class_counts != 0:
            # THE 2-D y (lane w3f3-k): every output's columns in turn.
            var given = _IntP(unsafe_from_address=call[].class_counts)
            proba_cols = 0
            for j in range(call[].y.cols):  # small-loop(the outputs' class counts)
                proba_cols += given.unsafe_load(j)
        call[].out_cols = proba_cols if call[].flags == MEMBER_OP_PREDICT_PROBA else max(1, call[].y.cols)
        call[].out_dtype = _out_dtype(regressing, call[].flags)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if slot[].kind >= NB_KIND_IVF:
        # THE IVF KIND (lane IVF) and the ANN kinds (lane M-NBR): one compare for every other kind.
        if slot[].member_form:
            _index_member(slot, call, operation)
        else:
            _ivf_member(slot, call, operation)
        return 0
    if operation == MEMBER_OP_OUTPUTS and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and not slot[].door_route:
        # lane fix-classical (smoke 2afcec3334: "NearestNeighbors.kneighbors's output is not sized by the core", 13
        # verify lanes): THE MEMBER FORM's size of a family query, for the core's sizing ask. One compare for every
        # other OUTPUTS ask
        _member_family_outputs(slot, call)
        return 0
    if operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and not slot[].door_route:
        # THE MEMBER FORM's family queries (lane M-NBR): a state fitted through the member's own fit, whose method
        # keywords arrive as option words under MEMBER_FIT_OPTIONS (the bit NB_ROUTE_DOOR shares), so the state's
        # own form decides, never the bit. Before, such a call reached `_predict` (or the door's refusal).
        _member_family(slot, call)
        return 0
    if (operation == MEMBER_OP_PREDICT and (call[].flags & NB_ROUTE_DOOR) != 0
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0):
        # THE DOOR ROUTE's family queries (audit lane L4e): every door-route kind, the point kinds included.
        _door_family(slot, call)
        return 0
    if ((operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA)
            and slot[].kind >= NB_KIND_RADIUS_CLASSIFIER and not slot[].door_route):
        # THE MEMBER FORM's radius vote (lane M-NBR): the radius estimators fitted through the member's own fit
        _member_radius_vote(slot, call, operation)
        return 0
    if slot[].unsupervised and (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA):
        # scikit-learn's own failure (round b): no predict on these classes.
        raise Error("AttributeError: '" + _name(slot) + "' object has no attribute '"
                    + ("predict" if operation == MEMBER_OP_PREDICT else "predict_proba") + "'")
    if slot[].unsupervised and operation == MEMBER_OP_OUTPUTS:
        member_unsupported(_name(slot), operation)
    if operation == MEMBER_OP_OUTPUTS:
        if slot[].fitted and slot[].kind >= NB_KIND_RADIUS_CLASSIFIER and not slot[].door_route and call[].x.rows == 0:
            # lane doors-meta P5: a radius estimator's predict / predict_proba with X not given answers the training
            # rows (`_member_radius_vote`'s self query): its output rows are the fitted rows (`call.dst.rows`, the
            # member's own rows, core/member_host_door.mojo `member_host_outputs`). Two compares otherwise
            call[].dst.rows = slot[].rows
        if slot[].fitted and slot[].outputs > 1:
            # THE 2-D y (lane w3f3-k): rows x outputs, or every output's
            # class columns in turn.
            call[].classes = 0
            call[].out_cols = (slot[].class_off[slot[].outputs]
                               if call[].flags == MEMBER_OP_PREDICT_PROBA and not slot[].regressor
                               else slot[].outputs)
            call[].out_dtype = _out_dtype(slot[].regressor, call[].flags)
            return 0
        call[].classes = 0 if slot[].regressor else (slot[].classes if slot[].fitted else call[].classes)
        call[].out_cols = call[].classes if call[].flags == MEMBER_OP_PREDICT_PROBA else 1
        call[].out_dtype = _out_dtype(slot[].regressor, call[].flags)
        return 0
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA) and (
            call[].flags & NB_ROUTE_DOOR) != 0:
        # THE DOOR ROUTE (lane L4c): a fold's row index is NB_QUERY_FOLD's store id, not a host row index.
        _door_query(slot, call, operation)
    elif (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA) and call[].row_index.rows > 0:
        _indexed_query(slot, call, operation)
    elif operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA:
        _query(slot, call, operation)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and slot[].transformer != 0:
        _member_graph_transform(slot, call)  # lane w743
    else:
        member_unsupported(_name(slot), operation)
    return 0


def neighbors_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of KNeighborsClassifier and KNeighborsRegressor
    (schema `MEMBER_ABI`)."""
    try:
        var word = _neighbors_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def neighbors_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's k-NN member entry. One line in the image's
    module initialization, after its neighbors operations table."""
    member_publish[MEMBER_FAMILY_NEIGHBORS](mode, vendor, publisher, neighbors_member_v2)
