# SPDX-License-Identifier: Apache-2.0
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
(kind 3) are FIT + EXPORT members (no predict: their kneighbors / radius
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
KNeighborsClassifier, 1 KNeighborsRegressor, 2 NearestNeighbors, 3
RadiusNeighbors; kinds 2 and 3 read only [2], -1 for no metric input check;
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
classifier, `call.class_counts` (one count per output) for several.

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
from std.sys.info import size_of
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
from core.member_abi import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_GIL_DOOR, MEMBER_IGNORES_Y
from core.member_families import MEMBER_FAMILY_NEIGHBORS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neighbors_entry_table import nb_index_prepare_call, nb_index_release_call
# Lane vdf-scope-cluster2a (2026-11-24): THE FOLD INDEX and THE FOLD QUERIES.
from core.neighbors_entry_table import nb_index_prepare_fold_call, nb_fold_ready_call, NbFold
from core.neighbors_entry_table import NB_FOLD_TEST_NONE, NB_FOLD_TEST_COSINE, NB_FOLD_TEST_JS
from core.member_abi import (
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE, MEMBER_I64, MEMBER_HOME_DEVICE,
)
from core.host_parallel import host_widen_index_i64
from core.admitted_rows_gather import admitted_gather_rows_f32, ARG_OUT_OF_RANGE
from core.kmeans_fold_transport import kmeans_fold_store_ref
from core.arena_cache_run import arena_scope_store_put, arena_cache_put, arena_cache_free
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock
from std.atomic import Atomic, Ordering
from neighbors.neighbors_knn_run import (
    KnnDistWords, KnnQueryRequest, KnnQueryOutcome, knn_classify_run, knn_regress_run,
    knn_check_metric_input, knn_check_width, knn_refuse_metric_status, KNN_DIST_COSINE, KNN_DIST_JS,
)
# THE DOOR ROUTE (lane L4c, wave 6): the public estimators' own request form.
from core.member_abi import MEMBER_X_UNTESTED, MEMBER_HOME_HOST, MEMBER_FIT_OPTIONS
from core.admitted_refusals import admitted_finite_refuse, door_rows_refuse
from core.cluster_member_words import member_words_take_text
from core.neighbors_native_driver import XnDriver
from neighbors.neighbors_knn_run import knn_vote_classify_run, knn_vote_regress_run
from neighbors.fp_run import KNN_DIST_FP_TANIMOTO, FpRows, fp_knn_metric_word, fp_knn_fitted_run
# THE DOOR ROUTE's family queries (audit lane L4e, wave 6): kneighbors and the radius passes.
from core.member_abi import MEMBER_FAMILY_QUERY
from neighbors.neighbors_knn_run import knn_search_run, knn_rbc_search_run
# THE INDEX STAMP's radius scan (lane LEFT, wave 6): NB_QUERY_INDEX_SCAN.
from neighbors.neighbors_knn_run import knn_finite_status
from neighbors.radius_run import RadiusRequest, radius_count_run, radius_fill_run, radius_sort_run
from neighbors.radius_run import radius_widen_run
from neighbors.fp_run import fp_query_admit_run, fp_radius_count_into, fp_radius_emit_from
# The radius estimators' vote (lane L4f, wave 6): NB_QUERY_RADIUS_VOTE.
from neighbors.radius_vote import RnVoteRequest, nb_radius_classify_call, nb_radius_regress_call
# THE IVF KIND (lane IVF, wave 6): `IVFIndex`'s resident index, owned by a state of this member.
from core.neighbors_ivf_words import (
    NB_KIND_IVF, NB_QUERY_IVF_SEARCH, NB_QUERY_IVF_EXPORT, NB_IVF_BUILD, NB_IVF_FIT_WORDS, NB_IVF_SEARCH_WORDS,
)
from core.ivf_entry_table import IvfEntryKey, IvfIndexSpans, IvfIndexWords
from ivf.ivf_query_run import (
    IVF_NO_HANDLE, IvfBuildRequest, IvfSearchRequest, ivf_build_run, ivf_export_run, ivf_prepare_run,
    ivf_release_run, ivf_search_run,
)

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
#: The scope cache's family prefix of the k-NN folds (on model selection's fold store, the KMeans fold store's
#: transport entry: core/kmeans_fold_transport.mojo).
comptime NB_FOLD_PREFIX = "neighbors_fold"
comptime _INDEX_SPAN = 16777216
comptime NEIGHBORS_BLOCK_POINTS = MEMBER_BLOCK_FAMILY
comptime NEIGHBORS_BLOCK_TARGETS = MEMBER_BLOCK_FAMILY + 1
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


struct NeighborsMemberSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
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

    def __init__(out self):
        self.generation = 0
        self.live = False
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


struct NeighborsMemberStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[NeighborsMemberSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[NeighborsMemberSlot]]()
        self.free = List[Int]()
        self.count = 0


# V3 (audit XC, wave 6): NeighborsMemberSlot gained `door_route`, `fp`, `fp_metric`, `name` this wave (THE RULE,
# core/shared_slot.mojo).
# V4 (lane IVF, wave 6; set at the integration merge, where both changes met): the slot's three IVF words (the slot
# type lives in the store's chunks; its layout changed again, so the name and the version move together).
# V5 (lane LEFT, wave 6): the slot's `index_scanned` (THE INDEX STAMP).
# V6 (wave 7 round 3, lane R3-NEI): the slot's `mint_lock` (THE SHARED INDEX's mint).
comptime _STORE = SharedSlot[NeighborsMemberStore, "MojolearnNeighborsMemberStoreV6", 6]
comptime _SlotPtr = MutPointer[NeighborsMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock; a chunk's buffer never grows.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[NeighborsMemberSlot]()


def _mint(words: MutPointer[Float64, MutUntrackedOrigin]) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live k-NN member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[NeighborsMemberSlot](length=_CHUNK, fill=NeighborsMemberSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        slot[].generation += 1
        slot[].live = True
        slot[].regressor = words[0] == 1.0 or words[0] == Float64(NB_KIND_RADIUS_REGRESSOR)
        slot[].kind = Int(words[0])
        slot[].unsupervised = words[0] == 2.0 or words[0] == 3.0
        slot[].k = Int(words[1])
        slot[].metric = Int(words[2])
        slot[].metric_arg = words[3]
        slot[].weights = Int(words[4])
        slot[].query_tile = Int(words[5])
        slot[].fitted = False
        slot[].outputs = 1
        slot[].handle = 0
        slot[].handle_entry = entry_ref_unresolved()
        slot[].door_route = False
        slot[].name = String("")
        slot[].index_scanned = False
        slot[].fp = False
        slot[].ivf_key = 0
        slot[].ivf_lists = 0
        slot[].ivf_metric = 0
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up
    handle is refused (never a stale read)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            slot[].live = False
            slot[].fitted = False
            slot[].points_addr = 0
            slot[].targets_addr = 0
            slot[].points = List[Float32]()
            slot[].codes = List[Int32]()
            slot[].targets = List[Float32]()
            slot[].present = List[Int32]()
            slot[].counts = List[Int]()
            slot[].class_off = List[Int]()
            slot[].present_off = List[Int]()
            slot[].uniq = List[Int32]()
            slot[].proba = List[Float32]()
            slot[].door_route = False
            slot[].name = String("")
            slot[].index_scanned = False
            slot[].fp = False
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


def _index_stamp_of(previous: Int, points: Int, rows: Int, features: Int) raises -> Bool:
    """THE INDEX STAMP a new door-route state takes from `previous` (the model's previous door-route state, still
    held while the new one is made): True when that state is live, its index passed the scan, and it borrowed the
    same index (address, rows, features: the door's key). Never a stale read and never a refusal: a handle that is
    0, released or not this store's gives False. Once per state, at its door-form FIT."""
    if previous <= 0:
        return False
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = previous % _INDEX_SPAN - 1
        if index < 0 or index >= store[].count:
            return False
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        if not slot[].live or slot[].generation != previous // _INDEX_SPAN:
            return False
        return (slot[].door_route and not slot[].fp and slot[].index_scanned and slot[].points_addr == points
                and slot[].rows == rows and slot[].features == features)
    finally:
        shared_slot_unlock(lock)


def _name(slot: _SlotPtr) -> String:
    if slot[].name.byte_length() > 0:
        # THE DOOR ROUTE: the estimator's own class name (a subclass's too),
        # as its door's refusals read `type(self).__name__`.
        return slot[].name.copy()
    if slot[].kind == 2:
        return String("NearestNeighbors")
    if slot[].kind == 3:
        return String("RadiusNeighbors")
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


def _fit_points(slot: _SlotPtr, call: _CallPtr) raises:
    """Lane mf-member8: NearestNeighbors / RadiusNeighbors `fit(X, y=None)`:
    the estimator's own fit over the caller's admitted X (its metric input
    check for NearestNeighbors, word [2] >= 0), the points borrowed, `y`
    not read."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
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
    slot[].fitted = True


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
    if (call[].flags & NB_ROUTE_DOOR) != 0:
        _fit_door(slot, call)
        return
    if slot[].kind >= NB_KIND_RADIUS_CLASSIFIER:
        raise Error("member ABI: a " + _name(slot) + " member fits on its door's form only")
    slot[].door_route = False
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
    if not indexed:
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
    if indexed:
        _fit_indexed(slot, call, estimator, rows, cols, outputs)
    elif outputs > 1:
        # Several outputs: the RUN's contiguous target columns, copied once.
        _target_columns(slot, call[].y.data, rows, outputs)
    if not slot[].regressor:
        _set_class_counts(slot, call, outputs)
        _present_codes(slot)
    slot[].fitted = True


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
    var gathered = List[Int32](length=max(rows * outputs, 1), fill=Int32(0))
    _gather_rows(call[].y.data, call[].y.rows, outputs, wide, rows, Int(gathered.unsafe_ptr()), estimator)
    if slot[].fold_base != 0:
        slot[].fold_rows = wide.copy()  # rows x 8 bytes: the export's gather list
    _ = len(wide)
    if outputs > 1:
        _target_columns(slot, Int(gathered.unsafe_ptr()), rows, outputs)
        _ = len(gathered)
    elif slot[].regressor:
        slot[].targets = List[Float32](length=max(rows, 1), fill=Float32(0.0))
        unsafe_memcpy(dest=slot[].targets.unsafe_ptr(), src=_F32P(unsafe_from_address=Int(gathered.unsafe_ptr())),
                      count=rows)
        slot[].targets_addr = Int(slot[].targets.unsafe_ptr())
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
    var request = KnnQueryRequest(slot[].points_addr, 0 if folded else call[].x.data, slot[].rows, call[].x.rows,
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
        request.index = slot[].points_addr
        request.resident = True
    return request^


def _fold_outcome(outcome: KnnQueryOutcome, slot: _SlotPtr) raises:
    """A fold query's range word (the entry's device gather of the query
    rows): an index outside X is refused in the member's words."""
    if outcome.range_status != 0:
        raise Error("IndexError: a " + _name(slot) + " member's row index holds a row outside X")
    knn_refuse_metric_status(_name(slot), outcome.metric_status)  # lane vdf-scope-cluster8: Jensen-Shannon


def _query(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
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


def _predict_proba(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    if slot[].regressor:
        member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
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
    admission scanned X), as before."""
    var cell = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(UnsafePointer(to=slot[].handle)))
    var seen = Int(Atomic.load[ordering=Ordering.ACQUIRE](cell))
    if seen != 0 and entry_ref_same(slot[].handle_entry, route.entry):
        return seen
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(UnsafePointer(to=slot[].mint_lock)))
    var handle = 0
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
            handle = nb_index_prepare_call(route.entry.call, slot[].points_addr,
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
    return handle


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
    var dist = KnnDistWords(Int(words[2]), words[3], Int(words[4]))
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
    var request = KnnQueryRequest(slot[].points_addr, x.data, slot[].rows, nq, slot[].features, k,
        0 if rbc else Int(words[5]), KnnDistWords(Int(words[2]), words[3], Int(words[4])))
    var untested = (call[].flags & MEMBER_X_UNTESTED) != 0
    var entry = call[].route.entry.call
    var outcome = KnnQueryOutcome()
    if rbc:
        # The ball cover reads host rows on every image: no resident handle; the index test while THE INDEX
        # STAMP is unset.
        request.scan_index = not slot[].index_scanned
        request.scan_queries = untested
        outcome = knn_rbc_search_run(entry, request, call[].y.data, call[].dst.data)
    else:
        if call[].route.vendor != 0:
            # THE SHARED INDEX: the state's one resident copy, minted (and tested) at its first query.
            request.resident = True
            request.handle = _door_handle(slot, call)
            request.device_status = untested
        else:
            request.scan_index = not slot[].index_scanned
            request.scan_queries = untested
        outcome = knn_search_run(entry, request, call[].dst.data, call[].y.data)
    # `knn_query_refuse` (no fold), in its order.
    if request.scan_index:
        admitted_finite_refuse(outcome.index_status, estimator)
        slot[].index_scanned = True  # THE INDEX STAMP: the scan ran and passed (before any later refusal)
    admitted_finite_refuse(outcome.status, estimator)
    call[].value = Float64(outcome.used)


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
            var shape = RadiusRequest(0, 0, starts.data, rows.m, nq, rows.width, 0, r, 0.0, False)
            fp_radius_emit_from(driver, rows, off.data, edges, r, False, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()))
            radius_sort_run(driver, shape, edges, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()),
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
    if sort and edges > 0:
        var ids = List[Int32](length=edges, fill=Int32(0))
        var dist = List[Float32](length=edges, fill=Float32(0.0))
        var sorted_ids = List[Int32](length=edges, fill=Int32(0))
        radius_fill_run(entry, request, edges, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()))
        radius_sort_run(XnDriver(call[].route.second.call), request, edges, Int(ids.unsafe_ptr()),
            Int(dist.unsafe_ptr()), Int(sorted_ids.unsafe_ptr()), call[].weights.data)
        radius_widen_run(Int(sorted_ids.unsafe_ptr()), call[].dst.data, edges)
        _ = len(ids) + len(dist) + len(sorted_ids)
    else:
        var ids = List[Int32](length=max(edges, 1), fill=Int32(0))
        radius_fill_run(entry, request, edges, Int(ids.unsafe_ptr()), call[].weights.data)
        radius_widen_run(Int(ids.unsafe_ptr()), call[].dst.data, edges)
        _ = len(ids)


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


def _own_points(slot: _SlotPtr):
    """Copy borrowed points into the slot once (first export); the state
    reads its own copy from then on. A resident device index is a copy of
    the same words and stays valid."""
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
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("member ABI: a " + _name(slot) + " member has " + String(count) + " fitted blocks")
        block = NEIGHBORS_BLOCK_POINTS + block
    if block == NEIGHBORS_BLOCK_TARGETS and slot[].unsupervised:
        raise Error("member ABI: a " + _name(slot) + " member has no fitted targets")
    if block == NEIGHBORS_BLOCK_POINTS:
        _own_points(slot)
        call[].dst = MemberMatrix(Int(slot[].points.unsafe_ptr()), slot[].rows, slot[].features)
    elif block == NEIGHBORS_BLOCK_TARGETS:
        _own_targets(slot)
        # One row per output (lane w3f3-k: outputs x rows).
        if slot[].regressor:
            call[].dst = MemberMatrix(Int(slot[].targets.unsafe_ptr()), slot[].outputs, slot[].rows)
        else:
            call[].dst = MemberMatrix(Int(slot[].codes.unsafe_ptr()), slot[].outputs, slot[].rows, MEMBER_I32)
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
        _release_index(slot)
        slot[].fitted = False
        slot[].door_route = False
        slot[].fp = False
        slot[].points_addr = 0
        slot[].fold_base = 0
        slot[].fold_base_rows = 0
        slot[].fold_rows = List[Int64]()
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
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a k-NN member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if slot[].unsupervised:
        # Lane mf-member8: the points are the whole fitted state.
        if slot[].rows == 0 or len(slot[].points) != slot[].rows * slot[].features:
            raise Error("member ABI: a fitted " + _name(slot) + " state needs its points")
        slot[].points_addr = Int(slot[].points.unsafe_ptr())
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
        _set_class_counts(slot, call, slot[].outputs)
        _present_codes(slot)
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
    # MEMBER_GIL_DOOR (THE GIL RULE, core/member_abi.mojo; fx-gil-RESULT.md,
    # round 4): still one member operation at a time on the public thread;
    # the caller releases the GIL around it, as the family's own door
    # (bindings/neighbors_knn_native_door.mojo) does around the same RUN
    # functions (`nb_index_prepare_call`, `nb_index_release_call`,
    # `knn_classify_run`, `knn_regress_run`). The two checks the door runs
    # with the GIL held read the call's own words; the store has its own
    # lock. NOT `MEMBER_GIL_FREE`: the resident index and the images behind
    # the route are not traced for parallel workers.
    # MEMBER_CAN_MULTI_OUTPUT (lane w3f3-k): both kinds take a 2-D y, as
    # scikit-learn's KNeighborsClassifier / KNeighborsRegressor and the
    # estimators' own fit do (THE 2-D y in the module docstring).
    comptime _REGRESSOR = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        | MEMBER_BORROWS_FIT | MEMBER_GIL_DOOR | MEMBER_CAN_MULTI_OUTPUT)
    comptime _CLASSIFIER = _REGRESSOR | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_CLASSIFIER
    # Lane mf-member8: NearestNeighbors / RadiusNeighbors fit, export and
    # import their points; no predict, no coef_ or importances.
    comptime _POINTS = (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT | MEMBER_GIL_DOOR
        | MEMBER_IGNORES_Y)
    if operation == MEMBER_OP_CAPABILITIES:
        # ROW_INDEX | SCOPE (lane vdf-scope-cluster2a): the k-NN kinds take a
        # host row index (a fold) on both columns; on the device column a
        # pinned X in a resident scope stays resident and the index and the
        # queries are the fold's rows gathered on the device.
        var folds = MEMBER_CAN_ROW_INDEX | (MEMBER_CAN_SCOPE if call[].route.vendor != 0 else 0)
        if call[].state == 0:
            return _CLASSIFIER | folds
        var kind = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
        if kind[].kind == NB_KIND_IVF:
            # THE IVF KIND (lane IVF): its door-form fit and family queries only; nothing is borrowed after
            # FIT; the GIL rule is the image key's (see THE IVF KIND), so no MEMBER_GIL_* bit is claimed.
            return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT
        if kind[].unsupervised:
            return _POINTS
        return (_REGRESSOR if kind[].regressor else _CLASSIFIER) | folds
    if operation == MEMBER_OP_NEW:
        # Six words; THE DOOR ROUTE (lane L4c) may append the estimator's
        # class name for its refusals: [6] its UTF-8 byte count, then the
        # bytes packed eight per word (core/cluster_member_words.mojo).
        if call[].param_count < 6 or not call[].params:
            raise Error("member ABI: a k-NN member takes six parameters (kind, n_neighbors, metric, "
                + "metric argument, weights, query_tile)")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        # Kinds 4 / 5 (lane L4f): the radius estimators' door-route states.
        # Kind 6 (lane IVF): THE IVF KIND (its words [1..5] are unread: 0, 0, 2.0, 0, 0).
        if words[0] != 0.0 and words[0] != 1.0 and words[0] != 2.0 and words[0] != 3.0 and words[0] != Float64(
                NB_KIND_RADIUS_CLASSIFIER) and words[0] != Float64(NB_KIND_RADIUS_REGRESSOR) and words[0] != Float64(
                NB_KIND_IVF):
            raise Error("member ABI: unknown k-NN member kind")
        if words[4] != 0.0 and words[4] != 1.0:
            raise Error("member ABI: unknown k-NN weights code")
        var name = String("")
        if call[].param_count > 6:
            var count = Int(words[6])
            if count < 0 or call[].param_count < 7 + (count + 7) // 8:
                raise Error("member ABI: a k-NN member's name words are short")
            name = member_words_take_text(call[].params, 7, count)
        call[].state = _mint(words)
        if name.byte_length() > 0:
            _SlotPtr(unsafe_from_address=_lookup(call[].state, False))[].name = name^
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
        _release_index(held)
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # No state (member_outputs): answer from the NEW words, as a state made
        # from them and fitted on `x.cols` features, `y.cols` targets would.
        if call[].param_count != 6 or not call[].params:
            raise Error("member ABI: a k-NN member takes six parameters (kind, n_neighbors, metric, "
                + "metric argument, weights, query_tile)")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if words[0] == 2.0:
            raise Error("member ABI: NearestNeighbors has no predict")
        if words[0] == 3.0:
            raise Error("member ABI: RadiusNeighbors has no predict")
        if words[0] == Float64(NB_KIND_IVF):
            raise Error("member ABI: IVFIndex has no predict")
        if words[0] >= Float64(NB_KIND_RADIUS_CLASSIFIER):
            raise Error("member ABI: the radius estimators' door-route kinds answer no output width without a state")
        if words[0] == 1.0:
            if call[].flags == MEMBER_OP_PREDICT_PROBA:
                raise Error("member ABI: KNeighborsRegressor has no predict_proba")
            call[].classes = 0
        var proba_cols = call[].classes
        if call[].y.cols > 1 and call[].class_counts != 0:
            # THE 2-D y (lane w3f3-k): every output's columns in turn.
            var given = _IntP(unsafe_from_address=call[].class_counts)
            proba_cols = 0
            for j in range(call[].y.cols):  # small-loop(the outputs' class counts)
                proba_cols += given.unsafe_load(j)
        call[].out_cols = proba_cols if call[].flags == MEMBER_OP_PREDICT_PROBA else max(1, call[].y.cols)
        call[].out_dtype = _out_dtype(words[0] == 1.0, call[].flags)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
    if slot[].kind == NB_KIND_IVF:
        # THE IVF KIND (lane IVF): one compare for every other kind.
        _ivf_member(slot, call, operation)
        return 0
    if (operation == MEMBER_OP_PREDICT and (call[].flags & NB_ROUTE_DOOR) != 0
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0):
        # THE DOOR ROUTE's family queries (audit lane L4e): every door-route kind, the point kinds included.
        _door_family(slot, call)
        return 0
    if slot[].unsupervised and (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA):
        # scikit-learn's own failure (round b): no predict on these classes.
        raise Error("AttributeError: '" + _name(slot) + "' object has no attribute '"
                    + ("predict" if operation == MEMBER_OP_PREDICT else "predict_proba") + "'")
    if slot[].unsupervised and operation == MEMBER_OP_OUTPUTS:
        member_unsupported(_name(slot), operation)
    if operation == MEMBER_OP_OUTPUTS:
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
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _predict_proba(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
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
