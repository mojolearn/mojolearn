# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The XNeighbors family as MEMBERS (core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `xneighbors_member_v2`, published by each x_neighbors image
(bindings/_mojolearn_x_neighbors.mojo: the device column, its
`COMPILED_VENDOR`; bindings/_mojolearn_x_neighbors_host.mojo: the CPU column,
vendor 0). It runs the family's existing typed RUN through the ONE route slot
it reads: `entry` = the x_neighbors native operations entry of the image the
route resolved to (`x_neighbors_native_api_v1`, the `XnDriver` entry every
x_neighbors door uses). No kernel is touched.

Kinds (MEMBER_OP_NEW word 0): 0 NearestCentroid, 1 LocalOutlierFactor,
2 OneClassSVM, 3 KernelPCA, 4 PolynomialCountSketch, 5 AdditiveChi2Sampler,
6 SkewedChi2Sampler, 7 LabelPropagation, 8 LabelSpreading, 9 KNNImputer,
10 SVGP. OUTPUTS with no state answers from the kind word and `call.classes`
(NearestCentroid: proba `classes`, decision 1 for two classes else
`classes`, predict 1; LabelPropagation / LabelSpreading: proba `classes`,
predict 1; the outlier detectors: 1 column).

NearestCentroid (kind 0). RUN: neighbors/nearest_centroid_run.mojo
(`nc_fit_count_run`, `nc_fit_priors_run`, `nc_fit_run`, `nc_labels_run`,
`nc_decision_run`, `nc_proba_run`), in the order the estimator's own door
(bindings/neighbors_local_native_door.mojo `_nc_fit`) runs them; empirical
priors are the host label ratio (core/array_helpers_impl.mojo
`class_ratio_f64` mode 1, count / rows: the host label kernel's own step).
MEMBER_OP_NEW parameters (Float64 words, count 6, or 6 + classes with given
priors): [0] kind 0, [1] metric (0 euclidean, 1 manhattan), [2] priors (0
empirical, 1 uniform, 2 given), [3] shrink_threshold (0 none), [4] the image's
fused capability (0 / 1), [5] the image's wide-probability capability (0 /
1), [6 ..] the given priors, one per class (checked against `call.classes`
at fit, normalized by the fit).
Views (all host, dense row-major; a device-home view, a row or column index,
a sample weight and a nonzero `fit_output` are refused in words): X float32
rows x features; y = class CODES 0 .. classes-1 as one int32 column
(`MEMBER_I32`), `call.classes` the class count (at least two, and every class
present in the fit rows: the estimator fits the classes it sees, so a fold
missing a class is refused in words). predict writes int32 codes (rows x 1);
decision (euclidean only) writes float32 rows x 1 for two classes (the second
class's score minus the first's), else rows x classes; predict_proba
(euclidean only) writes rows x classes as float32 or float64 (the dtype of
`dst`; the image computes one width and the other is cast from a slot-owned
scratch); with `call.block` = NC_PROBA_LOG (lane typed-core-L4 wave 5) their
logarithm (`predict_log_proba`). Score is not published: the caller predicts
and runs its own metric.
Fitted-state blocks (EXPORT / IMPORT), in index order: 64 centroids float32
classes x features, 65 within_class_std_dev float32 1 x features, 66
deviations float32 classes x features, 67 class_prior float64 1 x classes.
An import needs all four; `MEMBER_IMPORT_DONE` reads `call.classes`.

LocalOutlierFactor (kind 1). RUN: neighbors/lof_run.mojo (`lof_fit_run`,
`lof_fit_labels_run`, `lof_query_run`), as the estimator's door
(the deleted bindings/neighbors_local_native_door.mojo `_lof_fit`, `_lof_query`) ran
them. MEMBER_OP_NEW parameters (count 7): [0] kind 1, [1] n_neighbors, [2]
novelty (0 / 1), [3] contamination 'auto' (0 / 1), [4] contamination (when
not auto), [5] the unfused-kNN switch (the context flag the door reads),
[6] reserved, 0 (was the old-items switch, deleted 2026-12-02). Views: X float32 rows x features (host,
dense; no y, no weights, no index, no device view). FIT with `fit_output =
MEMBER_OP_PREDICT` (novelty 0 only: fit_predict) also writes the fit rows'
labels to `dst` as int64 (-1 outlier, 1 inlier), rows x 1. With novelty 1:
PREDICT (int64 labels), DECISION and SCORE_SAMPLES (float32, rows x 1).
Blocks: 64 the fitted rows float32 rows x features, 65 their k-distances
float32 rows x k, 66 local reachability densities float32 1 x rows, 67
negative_outlier_factor float32 1 x rows, 68 the offset (float64 1 x 1).

OneClassSVM (kind 2). RUN: svm/svc_ocsvm_native_run.mojo (`oc_fit_run`,
`oc_query_run`, `oc_decision_run`, `oc_labels_run`) and
core/ocsvm_plan.mojo `oc_take_rows_into`, as the estimator's door
(bindings/svc_ocsvm_native_door.mojo) runs them. Route slots: `entry` = the
x_neighbors native operations entry; `second` = the image's resident
OneClassSVM solve (`ocsvm_resident_native_api_v1`, read only when word 9 is
the resident solve). MEMBER_OP_NEW parameters (count 14): [0] kind 2, [1]
kernel code (the family's `family_svc_xn_kernels` code), [2] nu, [3] degree,
[4] coef0, [5] gamma (0 the value in word 6, 1 'scale', 2 'auto' = 1 /
features), [6] gamma value, [7] the solve's iteration cap (max_iter, or
10000000 for -1), [8] tol, [9] the solve (svm/svc_ocsvm_native_run.mojo
OC_SOLVE_*), [10] the resident solve's fast tier (0 / 1), [11] the image's
fused labels (0 / 1), [12] weighted fits (0 / 1, default 0; was the old-items
switch, deleted 2026-12-02: the public door's weighted fit, wave 4i: call.weights
float32 rows x 1, the rows with a positive weight solved, a support that dropped
rows mapped by the labels gather on `route.third` (has_third) else the host),
[13] a precomputed kernel (lane mf-nbr6: X is the square Gram matrix, the
Gram solve, no support vectors kept (supports x 0), queries on the support
columns, OC_QUERY_GRAM_PRECOMPUTED). Views: X float32
rows x features (host, dense; no y; weights only under word [12]:
MEMBER_CAN_SAMPLE_WEIGHT is not set, no index, no device view). FIT with `fit_output = MEMBER_OP_PREDICT`
also writes fit_predict's int64 labels. PREDICT int64 (-1 / 1), DECISION and
SCORE_SAMPLES float32, rows x 1. Blocks: 64 support vectors float32
supports x features, 65 dual coefficients float32 1 x supports, 66 support
indices int32 1 x supports, 67 scalars float64 1 x 4 (gamma used, offset
(rho), n_iter, features). A fit reads X only during the call (the support
vectors it keeps are gathered into the slot).

KernelPCA (kind 3). RUN: core/kpca_native_plan.mojo (`KPCADenseFit`,
`KPCANeighborDriver.alpha` / `.fused_query`, `KPCACenteredQuery`) and the
eigensolver `KPCANativeDriver.eigen`, as bindings/kpca_native_door.mojo
runs them. Route slots: `entry` = the x_neighbors native operations entry of
the estimator's decomposition route (its neighbors connection), `second` =
the eigensolver image's KernelPCA entry, `third` = that image's reduction
entry, `fourth` = the column's kernel methods provider (fit_inverse_transform's
pre-image map: KernelRidge's fit and predict on the transformed rows, lane
w7-core). MEMBER_OP_NEW parameters (count 12): [0] kind 3, [1] kernel code (the
`kpca_kernels` table), [2] n_components (-1 None), [3] eigen_solver 'auto'
(0 / 1), [4] the image's resident route (0 / 1), [5] gamma given (0: 1 /
features), [6] gamma, [7] degree, [8] coef0, [9] remove_zero_eig, [10]
fit_inverse_transform (0 / 1; was reserved), [11] alpha (the pre-image ridge).
INVERSE_TRANSFORM (fit_inverse_transform only): rows x features float32 from
rows x kept; blocks 70 dual_coef_ float32 rows x features and 71
X_transformed_fit_ float32 rows x kept (eight blocks by index then; six
otherwise). A precomputed kernel is the kernel word
KPCA_PRECOMPUTED (lane mf-nbr6): a square X at fit, queries of one column per
fitted row, in `kpca_fit` / `kpca_transform`'s words.
Views: X float32 rows x features (host, dense; no y, weights, index or
device view). FIT with `fit_output = MEMBER_OP_TRANSFORM` writes
fit_transform's rows x kept float32. TRANSFORM: rows x kept float32 (the
scaled alphas are computed once per fitted state). OUTPUTS needs a fitted
state (the kept count is the fit's). Blocks: 64 the fitted rows float32 rows
x features, 65 eigenvalues float32 1 x kept, 66 eigenvectors float32 rows x
kept, 67 the fitted column means float32 1 x rows, 68 their total float32
1 x 1, 69 gamma used (float64 1 x 1). A fit BORROWS X as its fitted rows
(LIFETIME below, as LocalOutlierFactor).

PolynomialCountSketch (kind 4). RUN: core/pcs_native_api.mojo
`PCSNativeDriver.draw` / `.query` over the x_neighbors entry (`entry`), as
the deleted door (bindings/neighbors_native_unpack.mojo `_pcs_fit` and
bindings/neighbors_native_pack.mojo `_pcs_transform`) ran them. MEMBER_OP_NEW
parameters (count 6, the schema's words: core/schema/xneighbors.json): [0]
kind 4, [1] gamma, [2] degree, [3] coef0, [4] n_components, [5] random_state's
int64 bits (None: 0, seed 0). Views: fit
reads only the width of X; transform X float32 rows x features -> float32
rows x n_components (host, dense). OUTPUTS answers n_components with no
state. Blocks: 64 indexHash int32 degree x augmented, 65 bitHash int32 degree
x augmented, 66 n_features_in (float64 1 x 1).

AdditiveChi2Sampler (kind 5). RUN: neighbors/chi2_run.mojo `achi2_fit_run`
(the negative-entry refusal), `achi2_interval_check`, `achi2_transform_run`
over the x_neighbors entry, as bindings/neighbors_semi_native_door.mojo runs
them. MEMBER_OP_NEW parameters (count 5): [0] kind 5, [1] sample_steps, [2]
the interval (given, or the steps' default), [3] interval valid (0: refused
at fit, as the estimator refuses), [4] the image's device scan (kfeat bit 1).
Views: X float32 rows x features (host, dense; sparse input is not a
member) -> float32 rows x features * (2 steps - 1). OUTPUTS answers from
`x.cols` with no state. Block: 64 n_features_in (float64 1 x 1). A fit reads
X only during the call.

SkewedChi2Sampler (kind 6). RUN: neighbors/chi2_run.mojo `schi2_fit_run`
(the counter-based draw of the weights and offsets), `schi2_check_run` and
`schi2_transform_run` (log(x + skewedness) into the call's scratch, then the
map) over the x_neighbors entry, as bindings/neighbors_semi_native_door.mojo
`_schi2_fit` / `_schi2_transform` run them with eager weights (the
`identical` tier), or the image's one-call transform over the stored
weights (kfeat bit 4, SCHI2_LAZYW: `schi2_lazy_transform`, word [4]).
MEMBER_OP_NEW parameters (count 5): [0] kind 6, [1] n_components, [2]
skewedness, [3] the seed word (the low 32 bits of `_semi_seed`'s int: an
exact int, or one native draw from a RandomState / None at the admission),
[4] the one-call transform (0 / 1).
Views: fit reads only the width of X; transform X float32 rows x features
(host, dense) -> float32 rows x n_components. OUTPUTS answers n_components
with no state. Blocks: 64 random_weights float32 features x n_components,
65 random_offset float32 1 x n_components (an import whose width differs from
n_components is refused).

KNNImputer (kind 9). RUN: neighbors/knn_imputer_run.mojo `imp_fit_run`
(the fit's column masks; the missing number's cells masked into the slot's
rows) and `imp_transform_run`, over the x_neighbors entry, as
the deleted bindings/neighbors_local_native_door.mojo `_imp_fit` / `_imp_transform`
ran them; the kept-column plan (`imp_keep_plan`) is built once per fitted
state (the door builds it per transform). MEMBER_OP_NEW parameters (count
10): [0] kind 9, [1] n_neighbors, [2] weights 'distance' (0 / 1), [3]
missing_values is a number (0: NaN), [4] that number as a float32 word, [5]
keep_empty_features, [6] add_indicator, [7] the uncompact-impute switch, [8]
reserved, 0 (was the old-items switch), [9] the image's lean
fit entry (`x_neighbors_nc_fit_lean`). An n_neighbors below 1 fits and is
refused at transform, as the door. Views: X float32 rows x features
(host, dense) -> float32 rows x (kept columns + one indicator column per
feature missing at fit). OUTPUTS with no state answers only when the width is
not chosen by the fit (keep_empty_features and no indicator: `x.cols`).
Blocks: 64 the fitted rows float32 rows x features, 65 the columns valid at
fit int32 1 x features (0 / 1), 66 the columns missing at fit int32 1 x count
(absent when none). A fit BORROWS X as its fitted rows when no number is
masked (as the estimator keeps the user's array), else the slot owns the
masked copy (the door allocates the same new array).

SVGP (kind 10, a regressor). RUN: neighbors/svgp_run.mojo `svgp_fit_run`
(the inducing rows: n_inducing evenly spaced rows of X; then the variational
fit) and `svgp_query_run` (the mean), over the x_neighbors entry, as
bindings/neighbors_graph_native_door.mojo `_svgp_fit` / `_svgp_query` run
them. MEMBER_OP_NEW parameters (count 10): [0] kind 10, [1] n_inducing, [2]
gamma (`_svgp_gamma`: 1 / (2 lengthscale^2)), [3] kernel_variance, [4]
noise_variance, [5] jitter, [6] bits, 0 for every earlier caller (lane
typed-core-L4 wave 5b: SV_Z_LENT, the state BORROWS the caller-given
inducing points as Z, no copy: the public adapter, whose Z_ is that array as
the door's was; was the old-items switch; lane AUDIT-P3-M-XNB: SV_LENGTHSCALE_GIVEN, the schema form's word [2]
is lengthscale, from which NEW derives gamma), [7] the address of caller-given inducing points
(float32 C order, admitted and pinned with the plan at UNPACK; 0: the rows
are picked from X), [8] their rows, [9] their columns (lane mf-nbr6). Under `call.flags` MEMBER_SEEDS_LENT
(lane M-XNB, the C library's aux lending) the given inducing points are `call.eval_x` instead (float32 m x
features, lent for that fit only, copied into Z), and a PREDICT with SV_QUERY_NOISY given no word reads the
state's own noise_variance (word [4]). Views: X float32 rows x features, y float32
rows x 1 (host, dense; no weights, index or device view). PREDICT writes the
mean, float32 rows x 1; with `call.block` SV_QUERY_LATENT / SV_QUERY_NOISY
(family-local, lane typed-core-L4 wave 5b: predict_f / predict_y) also the
variance into `call.y` (float32 rows x 1), predict_y's noise_variance the
one word at `call.params`. Score is not published (the caller predicts and runs
its own metric). Blocks: 64 Z float32 m x features, 65 alpha float32 1 x m,
66 C float32 m x m, 67 q_mu float32 1 x m, 68 q_sqrt float32 m x m, 69
scalars float64 1 x 2 (elbo, features). A fit reads X and y only during the
call.

LabelPropagation / LabelSpreading (kinds 7, 8, classifiers; lane
mf-entries5). RUN: neighbors/label_propagation_run.mojo `lp_fit_run` and
`lp_query_run`, the bodies the estimator's door
(bindings/neighbors_semi_native_door.mojo `_lp_fit`, `_lp_query`) runs.
The member fits the caller's class codes. THE UNLABELED MARKER (lane
mf-meta5, word [13]): the caller's code of the label -1, or -1 for none.
With a marker its rows take part in the graph and not in classes_, as the
door reads them (`lp_fit_run`'s marker word: the code itself; the fitted
classes are the caller's others, `call.classes - 1` of them); predict writes
the caller's codes (a fitted class c at or above the marker is the caller's
c + 1), predict_proba the fitted classes' columns. Without one the marker
word is the class count (every row labeled). MEMBER_OP_NEW parameters (count
14): [0] kind 7 / 8, [1] knn (0 rbf / 1 knn), [2] n_neighbors, [3] the
'rbf' kernel code (`family_svc_xn_kernels`), [4] gamma, [5] the image's
raw-graph switch (`x_neighbors_classical_graph_normalization`), [6] the
label step's clamp weight (1 for propagation, `xn_lp_static_weight(alpha)`
for spreading), [7] alpha as the float32 word (0 for propagation), [8] tol,
[9] max_iter, [10] the unfused-kNN arm, [11] family-local bits, 0 for every earlier caller (was the
old-items arm; lane typed-core-L4 wave 5: LP_CODES_ADMITTED, LP_FITTED_CODES), [12] the
image's dense-proba operation (`lp_dense_available`), [13] the marker code. Views: X float32 rows
x features, y int32 codes rows x 1 (host, dense; no weights, index or
device view; every class present). THE SCHEMA FORM (lane M-XNB, the C
library's construction by name, core/schema/xneighbors.json): word [11] adds
LP_ALPHA_GIVEN (word [7] is alpha as given, float64: NEW derives the clamp
weight float32(1 - alpha) and alpha's float32 word, as the door derives them,
and propagation's 1.0 / 0.0) and LP_UNLABELED_CODES (y is the core's C43
encoding, core/member_labels.mojo `member_labels_encode_unlabeled`: an
unlabeled row's code is -1, `call.classes` counts the labeled classes only;
word [13] is not read). Such a fit makes ONE parallel pass over the codes
(`_lp_core_codes`: the presence check and the codes shifted by one with the
marker code 0, which `lp_fit_run` reads exactly as the door's codes, whose
-1 class sorts first) and predicts the fitted classes' codes. An all-unlabeled
y fits nothing and is refused in the words the door's transduction_ decode
raised ("IndexError: list index out of range"), after X's finite refusal.
PREDICT int32 codes rows x 1;
PREDICT_PROBA float32 (or float64, cast) rows x classes. Blocks: 64 the
fitted rows float32 rows x features, 65 label_distributions float32 rows x
classes, 66 the transduction's codes int32 1 x rows (absent after an import
without it), 67 scalars float64 1 x 2 (n_iter, features). A fit BORROWS X
as its fitted rows (LIFETIME below, as LocalOutlierFactor).

LIFETIME: a NearestCentroid fit reads X and y only during the call (its
fitted state is the centroids it computes); nothing of X is kept or copied.
A LocalOutlierFactor fit BORROWS X as its fitted rows, as the estimator's
fit keeps the user's array (`_fit_X`): the caller keeps X alive and
unchanged until the state's next fit, import or free; the first export of
block 64 copies it into the slot once, and the state reads that copy from
then on.

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
core/linear_member.mojo form): a slot never moves once minted; the store's
lock covers only mint, free and the handle lookup. Per-state scratch (the
predicted codes, a probability cast) is grown once and reused by every later
query of the state.
"""
from core.abi.abi_reads import MEMBER_READS_SQUARE, MEMBER_READS_RESULT_THERE, MEMBER_READS_FIT_MARKS
from std.memory import ArcPointer, unsafe_memcpy
from std.memory import bitcast
from std.atomic import Atomic, Ordering
from core.array_helpers_impl import class_ratio_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_CAN_SCORE_SAMPLES, MEMBER_OP_TRANSFORM, MEMBER_CAN_TRANSFORM, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_TEST_ROWS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_sparse import MEMBER_DST_NONZEROS
from core.abi.abi_sparse import MEMBER_X_FROM_SPARSE  # lane parity-large-c (G15): AdditiveChi2Sampler's CSR answer
from core.sparse_result import sparse_csr_result  # lane parity-large-c (G15)
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.abi.abi_core import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_PREDICT
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES  # lane w1132b: a predict's codes in an int32 slot
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT  # a OneClassSVM fit's sample weights in one
# lane w1179: LocalOutlierFactor's kneighbors
from core.abi.abi_residency import MEMBER_DEVICE_X_QUERY
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.member_predict_dst import MemberLeft, member_call_at
from core.io.io_core import member_handoff_new, member_handoff_read, member_x_word  # lane w1144: `_labels_open`
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_finite, member_handoff_route, member_word_view
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1090i: a label propagation's y in a slot (`_lp_fit_bits`)
from core.io.io_words import member_handoff_class_counts, member_handoff_mapped
# lane w1042: the transformer kinds
from core.io.io_tests import HANDED_NEGATIVE, member_handoff_marks
from core.io.io_columns import member_handoff_columns, member_identity_columns
from core.io.io_enter import member_handoff_enter
from core.io.io_core import member_handoff_home, member_handoff_write_list, member_is_handoff, member_words_view
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM
from core.member_handed_dst import MemberHandedDst, MemberHandedSecond, member_second_there
from neighbors.neighbors_semi_run import xn_achi2_negative_check
# lane w997: a tree's answer left on the device for LocalOutlierFactor's stages, in slots the member owns
from core.fold_x_word import fold_x_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from neighbors.handed_slot import HandedSlot, handed_attribute_home, handed_words
from core.abi.abi_core import MEMBER_FAMILY_QUERY  # lane fix-classical: the SVGP queries' sizing ask
from core.abi.abi_core import MEMBER_OP_INVERSE_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM  # lane w7-core: KernelPCA's pre-image
# KernelPCA's pre-image map (fit_inverse_transform=True, lane w7-core): KernelRidge's fit and predict on the route's
# fourth slot, the kernel methods provider (kernel_methods/seam_km.mojo), on the transformed rows
from kernel_methods.native_call_run import KmKernel, km_krr_fit_call, km_krr_predict_call, KM_OP_KRR_PREDICT
from kernel_methods.km_chi2_refusal import km_check_nonnegative
from core.native_descriptor_call import native_descriptor_leased_call
from core.family_cast_impl import family_min_f32
from core.device_route import DEVICE_GPU
# lane vdf-scope-cluster3: THE FOLD X WORD (core/fold_x_device.mojo), the member side (lane vdf-scope-linear).
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_take_view, member_fold_store_ready,
)
# lane vdf-scope-cluster5: THE FITTED-ROWS SLOT (the fold's rows kept resident by the fitted state).
from core.entry_table import EntryRef, entry_ref_unresolved
from core.arena_cache_run import arena_cache_free
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.admitted_refusals import admitted_finite_refuse
from core.fit_loop_clock import FitLoop
from neighbors.nearest_centroid_plan import NcFitPlan
from neighbors.lof_run import (
    LofFitRequest, LofFitOutcome, LofQueryRequest, lof_fit_run, lof_fit_labels_run, lof_query_run,
    lof_fit_given_run, lof_query_given_run,
)
# audit w749a: LocalOutlierFactor's algorithm='kd_tree' / 'ball_tree' through the ONE shared neighbour-search entry
from cluster.neighbor_search import (
    NeighborSearch, neighbor_search_drop, neighbor_tree_build, neighbor_tree_knn, neighbor_tree_knn_others,
    neighbor_leaf_export, neighbor_leaf_import,
)
from cluster.neighbor_words import (
    NEIGHBOR_ALGORITHM_BALL_TREE, NEIGHBOR_ALGORITHM_BRUTE, NEIGHBOR_ALGORITHM_KD_TREE, NEIGHBOR_CODE_EUCLIDEAN,
)
from core.host_finite_scan import host_all_finite_f32
# lane w849: LocalOutlierFactor's search under another metric (THE METRIC'S SEARCH)
from cluster.neighbors_member import (
    NB_QUERY_KNEIGHBORS, NEIGHBORS_BLOCK_EFFECTIVE_METRIC, NEIGHBORS_BLOCK_METRIC_PARAMS, knn_effective_metric_code,
    neighbors_member_v2,
)
from core.device_route import DeviceRoute
from core.hotpath_impl import HP_I32, HP_I64, cast_elements
from core.abi.abi_core import MemberRef, member_call
from neighbors.neighbors_knn_run import KNN_DIST_L2_SQRT_EXPANDED
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from checks.numerics import identical_mul64  # w520-s2: OneClassSVM coef_'s pinned products
# w520-s2: LocalOutlierFactor.kneighbors / kneighbors_graph run the fit's own neighbor search (neighbors/lof_plan.mojo)
from neighbors.lof_plan import LofPlan
from core.host_parallel import host_widen_index_i64
from core.abi.abi_core import MEMBER_FIT_OPTIONS
from svm.ocsvm_resident_api import OcResidentDriver
from svm.ocsvm_plan import oc_take_rows_into
from x_decomp.kpca_native_api import KPCAEigenRequest, KPCANativeDriver
# lane w749a: KernelPCA's named eigensolvers (eigen_solver='arpack' / 'randomized')
from x_decomp.kpca_native_api import KPCASolverRequest, KPCA_SOLVER_AUTO, KPCA_SOLVER_ARPACK, KPCA_SOLVER_RANDOMIZED
from x_decomp.kpca_run import (
    _f32_scalar, kpca_gamma, kpca_check_precomputed_fit, kpca_check_precomputed_query, kpca_check_query_features,
    kpca_query_fused,
)
from x_decomp.kpca_member_words import (
    KPCA_BLOCK_ROWS, KPCA_BLOCK_VALUES, KPCA_BLOCK_VECTORS, KPCA_BLOCK_COLUMNS, KPCA_BLOCK_TOTAL,
    KPCA_BLOCK_GAMMA, KPCA_BLOCK_DUAL, KPCA_BLOCK_TRANSFORMED,
)
from cluster.pcs_native_api import PCSFitPlan, PCSNativeDriver, pcs_options, pcs_feature_width
from neighbors.chi2_run import (
    Achi2FitRequest, Achi2Request, achi2_fit_run, achi2_interval_check, achi2_transform_run, achi2_csr_run,
    Schi2FitRequest, Schi2Request, schi2_fit_run, schi2_check_run, schi2_transform_run,
)
from neighbors.neighbors_semi_run import xn_achi2_width, xn_schi2_missing_fit, xn_semi_knn_k, xn_lp_static_weight
from neighbors.label_propagation_run import LpFitRequest, LpQueryRequest, lp_fit_run, lp_query_run
from neighbors.xn_request_run import XnSteps
from x_decomp.kpca_native_plan import (
    KPCA_PRECOMPUTED, KPCAKernelOptions, KPCAFitRoute, KPCAEigenRoom, KPCADenseFit, KPCAFitPrepareRequest, KPCAAlphaRequest,
    KPCAQueryRequest, KPCACenteredQuery, KPCANeighborDriver,
    kpca_fit_means, kpca_center_query,  # lane w550-a1: KernelCenterer
)
from svm.svc_ocsvm_native_run import (
    OC_SOLVE_RESIDENT, OC_SOLVE_GRAM, OC_QUERY_FUSED_LABELS, OC_QUERY_KERNEL_PRODUCT, OC_QUERY_GRAM_KERNEL,
    OC_QUERY_GRAM_PRECOMPUTED,
    OcFitRequest, OcQueryRequest, oc_fit_run, oc_query_run, oc_decision_run, oc_labels_run,
)
from neighbors.neighbors_native_driver import XnDriver
from cluster.knn_graph_there import KnnGraphKept, KnnGraphThere, knn_graph_kept  # lane w1179: `_lof_kneighbors_graph`
from neighbors.nearest_centroid_run import (
    NC_PRIORS_EMPIRICAL, NC_PRIORS_UNIFORM, NC_PRIORS_GIVEN,
    NcFitRequest, NcFitOutcome, NcQueryRequest,
    nc_fit_count_run, nc_fit_priors_run, nc_fit_run, nc_labels_run, nc_decision_run, nc_proba_wide, nc_proba_run,
)
from neighbors.neighbors_local_run import (
    LOF_RESULT_SCORES, LOF_RESULT_DECISION, LOF_RESULT_LABELS, lof_check_fit_rows, lof_fit_neighbors,
    lof_check_novelty, lof_refuse_fit_predict_novelty, local_check_n_neighbors,
    nc_check_classes, nc_check_priors_size, nc_check_variance, nc_refuse_decision_metric,
    ImpKeepPlan, imp_keep_plan, imp_check_features,
)
from core.labels_native_api import LabelsNativeDriver, LabelsGatherRequest
from core.labels_native_host import LabelsHostKernels
from neighbors.svgp_run import SVGP_VARIANCE_NONE, SvgpFitRequest, SvgpQueryRequest, svgp_fit_run, svgp_query_run
from neighbors.svgp_run import SVGP_VARIANCE_LATENT, SVGP_VARIANCE_NOISY
from neighbors.graph_fit_run import PageRankRequest, pagerank_fit_run
from neighbors.graph_fit_run import LouvainRequest, LouvainOutcome, louvain_fit_run, size_relabel_run
from neighbors.graph_fit_run import LeidenRequest, leiden_fit_run
from neighbors.graph_fit_run import PagaRequest, paga_run, paga_group_csr
from neighbors.graph_fit_run import PhenographRequest, phenograph_run
from neighbors.neighbors_graph_run import xn_rows_match_check, xn_svgp_definite_check, xn_f32_word
from neighbors.neighbors_graph_run import xn_svgp_gamma, xn_svgp_zero_denominator
from neighbors.knn_imputer_run import ImpFitRequest, ImpTransformRequest, imp_fit_run, imp_transform_run, imp_result_columns
from neighbors.knn_imputer_run import imp_selected_columns, imp_selects  # audit w1042a: `_im_slot_transform`
# the kind words (and LabelPropagation / LabelSpreading's LP_MARKER_WORD) moved unchanged to
# cluster/xneighbors_kinds.mojo (lane untangle-series-stats, 2026-12-09: a layering leaf the meta vote admission
# reads); imported back here, so every importer of them from this module keeps them
from cluster.xneighbors_kinds import (
    XNEIGHBORS_KIND_NEAREST_CENTROID, XNEIGHBORS_KIND_LOF, XNEIGHBORS_KIND_OCSVM, XNEIGHBORS_KIND_KERNEL_PCA,
    XNEIGHBORS_KIND_PCS, XNEIGHBORS_KIND_ACHI2, XNEIGHBORS_KIND_SCHI2, XNEIGHBORS_KIND_LABEL_PROPAGATION,
    XNEIGHBORS_KIND_LABEL_SPREADING, XNEIGHBORS_KIND_IMPUTER, XNEIGHBORS_KIND_SVGP, XNEIGHBORS_KIND_PAGERANK,
    XNEIGHBORS_KIND_LOUVAIN, XNEIGHBORS_KIND_LEIDEN, XNEIGHBORS_KIND_PAGA, XNEIGHBORS_KIND_PHENOGRAPH,
    XNEIGHBORS_KIND_COUNT, LP_MARKER_WORD,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _PH_WORDS = 16
#: With directed=True, jaccard=False or another primary_metric (cluster/graph_member.mojo `_ph_fit` sends them only then):
#: [16] directed, [17] the Gaussian kernel weights, [18] the address of the kNN graph's stored distances (nnz float32; 0
#: for a data matrix), [19] the metric of a data matrix's search (NearestNeighbors' code, neighbors.json).
comptime _PH_WORDS_FULL = 20
#: Leiden's words with [12] the asymmetric-adjacency word (neighbors/neighbors_graph_run.mojo XN_ASYM_*; cluster/
#: graph_member.mojo `_ld_fit` sends it always; twelve words refuse an asymmetric adjacency as before).
comptime _LD_WORDS_ASYM = 13
#: PhenoGraph's blocks: the labels (1 x max(n, 1) int32), the published graph's indptr (1 x n + 1), indices and data
#: (1 x nnz), the scalars [communities, quality, iterations].
comptime PH_BLOCK_LABELS = MEMBER_BLOCK_FAMILY
comptime PH_BLOCK_INDPTR = MEMBER_BLOCK_FAMILY + 1
comptime PH_BLOCK_INDICES = MEMBER_BLOCK_FAMILY + 2
comptime PH_BLOCK_DATA = MEMBER_BLOCK_FAMILY + 3
comptime PH_BLOCK_SCALARS = MEMBER_BLOCK_FAMILY + 4
comptime _LD_WORDS = 12
comptime _PA_WORDS = 7
#: PAGA's blocks: the connectivities' CSR (indptr 1 x c+1, indices, data), the tree's, the group sizes (1 x c).
comptime PA_BLOCK_CONN_PTR = MEMBER_BLOCK_FAMILY
comptime PA_BLOCK_CONN_IDX = MEMBER_BLOCK_FAMILY + 1
comptime PA_BLOCK_CONN_VAL = MEMBER_BLOCK_FAMILY + 2
comptime PA_BLOCK_TREE_PTR = MEMBER_BLOCK_FAMILY + 3
comptime PA_BLOCK_TREE_IDX = MEMBER_BLOCK_FAMILY + 4
comptime PA_BLOCK_TREE_VAL = MEMBER_BLOCK_FAMILY + 5
comptime PA_BLOCK_SIZES = MEMBER_BLOCK_FAMILY + 6
comptime PR_BLOCK_RANK = MEMBER_BLOCK_FAMILY
comptime PR_BLOCK_SCALARS = MEMBER_BLOCK_FAMILY + 1
comptime _PR_WORDS = 14
comptime LV_BLOCK_LABELS = MEMBER_BLOCK_FAMILY
comptime LV_BLOCK_SCALARS = MEMBER_BLOCK_FAMILY + 1
comptime _LV_WORDS = 11
comptime NC_BLOCK_CENTROIDS = MEMBER_BLOCK_FAMILY
comptime NC_BLOCK_STD = MEMBER_BLOCK_FAMILY + 1
comptime NC_BLOCK_DEVIATIONS = MEMBER_BLOCK_FAMILY + 2
comptime NC_BLOCK_PRIOR = MEMBER_BLOCK_FAMILY + 3
comptime _NC_BLOCKS = 4
#: `call.block` of MEMBER_OP_PREDICT_PROBA of a NearestCentroid state (lane typed-core-L4 wave 5, family-local, a
#: value no NearestCentroid block takes): the LOGARITHM of the probabilities (`predict_log_proba`, the door's
#: `nc_proba_run(..., logarithmic=True)`; the width of `dst` then follows `nc_proba_wide(request, True)`). Any
#: other block word (0, every existing caller): the probabilities, as before.
comptime NC_PROBA_LOG = MEMBER_BLOCK_FAMILY + 40
comptime LOF_BLOCK_ROWS = MEMBER_BLOCK_FAMILY
comptime LOF_BLOCK_DISTANCES = MEMBER_BLOCK_FAMILY + 1
comptime LOF_BLOCK_DENSITIES = MEMBER_BLOCK_FAMILY + 2
comptime LOF_BLOCK_SCORES = MEMBER_BLOCK_FAMILY + 3
comptime LOF_BLOCK_OFFSET = MEMBER_BLOCK_FAMILY + 4
comptime _LOF_BLOCKS = 5
comptime OC_BLOCK_VECTORS = MEMBER_BLOCK_FAMILY
comptime OC_BLOCK_DUAL = MEMBER_BLOCK_FAMILY + 1
comptime OC_BLOCK_SUPPORT = MEMBER_BLOCK_FAMILY + 2
comptime OC_BLOCK_SCALARS = MEMBER_BLOCK_FAMILY + 3
comptime _OC_BLOCKS = 4
#: w520-s2 (scikit-learn's OneClassSVM.coef_, kernel='linear' only; by name only, never by index nor imported): float32
#: 1 x features, dual_coef_ times support_vectors_ (`_oc_coef`), made per read; any other kernel refuses it in
#: scikit-learn's words. 42: after the highest block id of this member (41).
comptime OC_BLOCK_COEF = MEMBER_BLOCK_FAMILY + 42
#: w520-s2 (scikit-learn's shape_fit_; by name only): int64 1 x 2 [n_samples, n_features] of the fit's X (the slot's
#: rows and features); a state with no fitted rows (an imported query state) refuses it in AttributeError's words.
comptime OC_BLOCK_SHAPE_FIT = MEMBER_BLOCK_FAMILY + 43
#: lane w530-t11 (task T11; scikit-learn's fit_status_; by name only, export only): float64 1 x 1, 1 when the solve
#: ran to its iteration cap (`oc_iterations` reached `oc_cap`: scikit-learn's "Solver terminated early"), else 0; made
#: at the read into word 5 of `oc_scalars` from the words a fit and a model file both hold. 48: after LOF's 47.
comptime OC_BLOCK_FIT_STATUS = MEMBER_BLOCK_FAMILY + 48
#: w520-s2 (scikit-learn's LocalOutlierFactor.effective_metric_params_; by name only): float64 0 x 0, the empty dict
comptime LOF_BLOCK_METRIC_PARAMS = MEMBER_BLOCK_FAMILY + 44
#: w520-s2 (scikit-learn's KNeighborsMixin on LocalOutlierFactor): the family query codes of kneighbors (two outputs,
#: sized by OUTPUTS) and kneighbors_graph (a RESULT in the three CSR blocks below, by name only) on PREDICT
#: (core/schema/xneighbors.json "query"); `_lof_kneighbors` / `_lof_kneighbors_graph`.
comptime LOF_QUERY_KNEIGHBORS = 120
comptime LOF_QUERY_KNEIGHBORS_GRAPH = 121
comptime LOF_BLOCK_CSR_STARTS = MEMBER_BLOCK_FAMILY + 45
comptime LOF_BLOCK_CSR_COLS = MEMBER_BLOCK_FAMILY + 46
comptime LOF_BLOCK_CSR_DATA = MEMBER_BLOCK_FAMILY + 47
#: lane w749b: the leaf size of a LocalOutlierFactor state with a tree word, int32 1 x 1, the sixth and last block of
#: such a state's save walk (cluster/neighbor_search.mojo `neighbor_leaf_export` / `neighbor_leaf_import`): leaf_size
#: is a FIT option word, so a loaded model built its tree with the default. A brute-force state walks its five blocks
comptime LOF_BLOCK_LEAF_SIZE = MEMBER_BLOCK_FAMILY + 49
#: effective_metric_ of a LocalOutlierFactor state (lane w849; by name only): int32 1 x 1, the text code of
#: core/schema/neighbors.json's row
comptime LOF_BLOCK_EFFECTIVE_METRIC = MEMBER_BLOCK_FAMILY + 50
# KernelPCA's block ids live in x_decomp/kpca_member_words.mojo.
comptime KP_BLOCK_ROWS = KPCA_BLOCK_ROWS
comptime KP_BLOCK_VALUES = KPCA_BLOCK_VALUES
comptime KP_BLOCK_VECTORS = KPCA_BLOCK_VECTORS
comptime KP_BLOCK_COLUMNS = KPCA_BLOCK_COLUMNS
comptime KP_BLOCK_TOTAL = KPCA_BLOCK_TOTAL
comptime KP_BLOCK_GAMMA = KPCA_BLOCK_GAMMA
comptime KP_BLOCK_DUAL = KPCA_BLOCK_DUAL
comptime KP_BLOCK_TRANSFORMED = KPCA_BLOCK_TRANSFORMED
comptime _KP_BLOCKS = 6
#: a state with fit_inverse_transform=True also holds dual_coef_ and X_transformed_fit_ (`_kp_blocks`)
comptime _KP_BLOCKS_INVERSE = 8
#: KernelCenterer (lane w550-a1): kind 3's NEW words with a thirteenth (1); its two fitted blocks by index are
#: K_fit_rows_ (KP_BLOCK_COLUMNS, 1 x n) and K_fit_all_ (KP_BLOCK_TOTAL, 1 x 1)
comptime _KC_WORDS = 13
comptime _KC_BLOCKS = 2
#: the KernelPCA kernel codes (the `kpca_kernels` table: linear 0, poly 1, rbf 2, sigmoid 3, laplacian 4, cosine 5,
#: chi2 6, additive_chi2 7) as the kernel methods provider's (kernel_methods/km_door_run.mojo: precomputed is its 4,
#: so laplacian .. additive_chi2 are 5 .. 8)
comptime _KP_KM_SHIFT_FROM = 4
comptime PC_BLOCK_INDEX_HASH = MEMBER_BLOCK_FAMILY
comptime PC_BLOCK_BIT_HASH = MEMBER_BLOCK_FAMILY + 1
comptime PC_BLOCK_FEATURES = MEMBER_BLOCK_FAMILY + 2
comptime _PC_BLOCKS = 3
comptime AC_BLOCK_FEATURES = MEMBER_BLOCK_FAMILY
comptime SC_BLOCK_WEIGHTS = MEMBER_BLOCK_FAMILY
comptime SC_BLOCK_OFFSET = MEMBER_BLOCK_FAMILY + 1
comptime _SC_BLOCKS = 2
comptime IM_BLOCK_ROWS = MEMBER_BLOCK_FAMILY
comptime IM_BLOCK_VALID = MEMBER_BLOCK_FAMILY + 1
comptime IM_BLOCK_MISSING = MEMBER_BLOCK_FAMILY + 2
comptime _IM_BLOCKS = 3
comptime SV_BLOCK_Z = MEMBER_BLOCK_FAMILY
comptime SV_BLOCK_ALPHA = MEMBER_BLOCK_FAMILY + 1
comptime SV_BLOCK_C = MEMBER_BLOCK_FAMILY + 2
comptime SV_BLOCK_QMU = MEMBER_BLOCK_FAMILY + 3
comptime SV_BLOCK_QSQRT = MEMBER_BLOCK_FAMILY + 4
comptime SV_BLOCK_SCALARS = MEMBER_BLOCK_FAMILY + 5
comptime _SV_BLOCKS = 6
#: Lane typed-core-L4 wave 5b (SVGP, family-local, default 0): NEW word [6] bit: the state borrows the given
#: inducing rows as Z; and PREDICT's `call.block` words for predict_f (the latent variance) and predict_y (plus
#: noise_variance) into `call.y` (no export block has these numbers).
comptime SV_Z_LENT = 1
#: NEW word [6] bit: the caller makes the definite check itself (FIT answers `call.value` 1.0 definite, 0.0 not)
#: so it can publish precision_ before refusing, in the old door's order.
comptime SV_DEFINITE_CALLER = 2
#: NEW word [6] bit of THE SCHEMA FORM (lane AUDIT-P3-M-XNB; only the C library's construction by name sets it,
#: core/schema/xneighbors.json SVGP "fixed" 6): word [2] is lengthscale as given, not gamma; NEW derives gamma as the
#: door's `_svgp_gamma` does (bindings/neighbors_graph_native_door.mojo: `xn_svgp_gamma`, 1 / (2 ls ls)). Before it
#: the C path packed lengthscale into the gamma word, so every C fit ran gamma = lengthscale (1.0 for the default,
#: the door's 0.5): a silent difference.
comptime SV_LENGTHSCALE_GIVEN = 4
#: Member-internal bit set by NEW under SV_LENGTHSCALE_GIVEN when 2 ls ls is 0: fit and the queries refuse it in
#: the words the door's division raised ("ZeroDivisionError: float division by zero", the core's wording, as
#: core/member_score.mojo and core/nearest_centroid_plan.mojo give it).
comptime SV_LENGTHSCALE_ZERO = 8
comptime SV_QUERY_LATENT = MEMBER_BLOCK_FAMILY + 40
comptime SV_QUERY_NOISY = MEMBER_BLOCK_FAMILY + 41
comptime LP_BLOCK_ROWS = MEMBER_BLOCK_FAMILY
comptime LP_BLOCK_DISTRIBUTIONS = MEMBER_BLOCK_FAMILY + 1
comptime LP_BLOCK_TRANSDUCTION = MEMBER_BLOCK_FAMILY + 2
comptime LP_BLOCK_SCALARS = MEMBER_BLOCK_FAMILY + 3
comptime _LP_BLOCKS = 4
comptime _LP_WORDS = 14
# LP_MARKER_WORD (word [13], the unlabeled marker): cluster/xneighbors_kinds.mojo (imported above)
#: LabelPropagation / LabelSpreading's word [11] (lane typed-core-L4 wave 5; family-local bits, 0 for every
#: earlier caller): THE PUBLIC ADAPTER'S WORDS (bindings/xneighbors_public_door.mojo, section
#: "LabelPropagation / LabelSpreading"). LP_CODES_ADMITTED: the codes are the caller's own encoder's (every code
#: 0 .. classes-1 present, none outside), so the fit skips `_lp_codes_check` (the estimator's door never made that
#: pass). LP_FITTED_CODES: predict writes the FITTED classes' codes (0 .. fitted classes - 1, the marker's code
#: not shifted back: the caller decodes them through its classes_, as the door's `_lp_predict` decodes the RUN's
#: codes), no per-row shift pass.
comptime LP_FLAGS_WORD = 11
comptime LP_CODES_ADMITTED = 1
comptime LP_FITTED_CODES = 2
#: Word [11] bits of THE SCHEMA FORM (lane M-XNB; the C library's construction by name packs them, no other caller
#: sets them). LP_ALPHA_GIVEN: word [7] is alpha as given (a float64); NEW derives the clamp weight
#: (`xn_lp_static_weight`) and alpha's float32 word for spreading, 1.0 and 0.0 for propagation, as the door derives
#: them (bindings/xneighbors_public_door.mojo `_lp_public_fit`: `xn_lp_static_weight(alpha)`, `_lp_alpha_f32`);
#: word [6] is not read. LP_UNLABELED_CODES: y holds the core's C43 codes (an unlabeled row -1, the labeled classes
#: 0 .. call.classes - 1; core/member_labels.mojo `member_labels_encode_unlabeled`); word [13] is not read.
comptime LP_ALPHA_GIVEN = 4
comptime LP_UNLABELED_CODES = 8
#: Fitted block, by name only (not counted in the block count, not imported; lane typed-core-L4 wave 5): float64
#: 1 x 2 (n_iter, the propagation loop's milliseconds), the estimator's `fit_loop_` (core/fit_loop_clock.mojo
#: `FitLoop`, the door's pair); absent (refused) after an import.
comptime LP_BLOCK_LOOP = MEMBER_BLOCK_FAMILY + 4
#: OneClassSVM gamma words (MEMBER_OP_NEW word 5).
comptime OC_GAMMA_VALUE = 0
comptime OC_GAMMA_SCALE = 1
comptime OC_GAMMA_AUTO = 2
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct XNeighborsMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var fitted: Bool
    var rows: Int
    var features: Int
    var classes: Int
    # NearestCentroid words (kind 0).
    var euclidean: Bool
    var priors: Int
    var shrink: Float64
    var fused: Bool
    var wide: Bool
    var given: List[Float64]
    var centroids: List[Float32]
    var std: List[Float32]
    var deviations: List[Float32]
    var prior: List[Float64]
    # Per-state query scratch, grown once: the probabilities of the other
    # width when `dst` differs from the image's. (Lane typed-core-L4 wave 5:
    # the predicted-codes scratch `pred` went; predict writes `dst` in place.)
    var proba32: List[Float32]
    var proba64: List[Float64]
    # LocalOutlierFactor words (kind 1). `rows_addr` = the borrowed fit X,
    # or `fit_rows` after an import or the first export.
    var k: Int
    var novelty: Bool
    var auto: Bool
    var contamination: Float64
    var unfused: Bool
    # audit w749a: the algorithm word (NEW word 6: 0 brute force, 2 kd_tree, 3 ball_tree), the leaf size and, under a
    # tree word, the tree over the fitted rows (built at fit and at an import's end, released at the next of either
    # and at free)
    var lof_search: NeighborSearch
    # lane w849 (THE METRIC'S SEARCH below `_lof_opt`): under a metric that is not the euclidean distance, the
    # NearestNeighbors NEW words its searches run by (empty: euclidean, the plan's own search) and the
    # NearestNeighbors state over the fitted rows (0: not fitted), freed with this one. PhenoGraph (kind 15) under
    # another primary_metric keeps its words here too; its search's state lives inside the fit only
    var near_words: List[Float64]
    var near: Int
    var near_code: List[Int32]
    var neighbors: Int
    var offset: Float64
    var rows_addr: Int
    var fit_rows: List[Float32]
    # THE FITTED-ROWS SLOT (lane vdf-scope-cluster5): a model-selection fold fit on a GPU route keeps its fold's
    # rows resident in the slot of the x_prep store it took them into (`rows_slot`, of `rows_store`; -1: none),
    # and `rows_addr` is that slot's negative X address word (core/fold_x_word.mojo), read device to device by
    # every x_neighbors op. The state owns the slot until its next fit, import or free; `fit_rows` is then only
    # the host copy an export downloaded.
    var rows_slot: Int
    var rows_store: EntryRef
    # lane w1011: a tree-word fit's rows x k distances where a GPU library's tree left them (`near_slot`, a slot of
    # `near_store`; -1: none, `distances` holds them). The queries read the slot; `distances` is empty until the
    # attribute is first read (`_lof_distances_home`). The state owns the slot until its next fit, import or free.
    var near_slot: Int
    var near_store: EntryRef
    var distances: List[Float32]
    var densities: List[Float32]
    var scores: List[Float32]
    var offset_word: List[Float64]
    # OneClassSVM words (kind 2) and its fitted state (owned: the support
    # vectors are gathered from X by the fit, as the door's PACK allocates them).
    var oc_kernel: Int
    var oc_nu: Float64
    var oc_degree: Int
    var oc_coef0: Float64
    var oc_gamma_mode: Int
    var oc_gamma_given: Float64
    var oc_cap: Int
    var oc_tol: Float64
    var oc_solve: Int
    var oc_fast: Bool
    var oc_labels: Bool
    var oc_precomputed: Bool
    var oc_weighted: Bool
    var oc_gamma: Float64
    var oc_rho: Float64
    var oc_iterations: Int
    var oc_support: List[Int32]
    var oc_vectors: List[Float32]
    var oc_dual: List[Float32]
    var oc_scalars: List[Float64]
    var oc_coef: List[Float32]  # w520-s2: coef_ of kernel='linear' (OC_BLOCK_COEF), made per read
    var oc_shape: List[Int64]  # w520-s2: shape_fit_ [rows, features] (OC_BLOCK_SHAPE_FIT), made per read
    # w520-s2: LocalOutlierFactor.kneighbors_graph's RESULT (LOF_BLOCK_CSR_*), made per call
    var lof_csr_starts: List[Int32]
    var lof_csr_cols: List[Int32]
    var lof_csr_data: List[Float32]
    var lof_csr_rows: Int
    var lof_csr_there: KnnGraphKept  # (lane w1179) the same arrays where a search of rows on the device left them
    # KernelPCA words (kind 3) and its fitted state; the fitted X is the
    # borrowed `rows_addr` (or `fit_rows`), as for LocalOutlierFactor.
    var kp_kernel: Int
    var kp_requested: Int
    var kp_auto: Bool
    # lane w749a: eigen_solver's code (x_decomp/kpca_native_api.mojo KPCA_SOLVER_*: 0 dense, 1 auto, 2 arpack,
    # 3 randomized), word 3; `kp_auto` is code 1
    var kp_solver: Int
    var kp_resident: Bool
    var kp_gamma_given: Bool
    var kp_gamma_value: Float64
    var kp_degree: Int
    var kp_coef0: Float64
    var kp_remove_zero: Bool
    var kp_gamma: Float64
    var kp_kept: Int
    var kp_values: List[Float32]
    var kp_vectors: List[Float32]
    var kp_columns: List[Float32]
    var kp_total: List[Float32]
    var kp_alphas: List[Float32]
    var kp_alphas_ready: Bool
    # fit_inverse_transform=True (lane w7-core): NEW words [10] and [11]; the pre-image map's dual_coef_ (rows x
    # features), X_transformed_fit_ (rows x kept) and the provider's fit info word
    var kp_inverse: Bool
    var kp_ridge: Float64
    var kp_dual: List[Float32]
    var kp_transformed: List[Float32]
    var kp_info: Int
    # KernelCenterer (lane w550-a1): kind 3's thirteen-word form, NEW word [12] 1: the centering alone (fit: the
    # kernel's column means and their mean, no eigensolve, no rows kept; transform: the centered kernel)
    var kp_center: Bool
    # PolynomialCountSketch words (kind 4) and its two hash tables.
    var pc_degree: Int
    var pc_components: Int
    var pc_gamma: Float64
    var pc_coef0: Float64
    var pc_seed: Int
    var pc_augmented: Int
    var pc_indices: List[Int32]
    var pc_signs: List[Int32]
    # AdditiveChi2Sampler words (kind 5); its fitted state is the width.
    var ac_steps: Int
    var ac_interval: Float64
    var ac_valid: Bool
    var ac_scan: Bool
    # SkewedChi2Sampler words (kind 6), its fitted weights and offsets (the
    # transform's log scratch is the call's own: wave 7 round 3, lane R3-NEI).
    var sc_components: Int
    var sc_skew: Float64
    var sc_seed: Int
    var sc_lazy: Bool
    var sc_weights: List[Float32]
    var sc_offset: List[Float32]
    # KNNImputer words (kind 9) and its fitted columns; the fitted rows are
    # `rows_addr` (borrowed X, or `fit_rows`), as for LocalOutlierFactor.
    var im_k: Int
    var im_distance: Bool
    var im_mask: Bool
    var im_missing: Float64
    var im_keep_empty: Bool
    var im_indicator: Bool
    var im_uncompact: Bool
    var im_lean: Bool
    var im_valid: List[Int32]
    var im_miss: List[Int]
    var im_miss32: List[Int32]
    var im_plan: ImpKeepPlan
    # SVGP words (kind 10) and its fitted arrays (m inducing rows).
    var sv_inducing: Int
    var sv_gamma: Float64
    var sv_kernel_variance: Float64
    var sv_noise_variance: Float64
    var sv_jitter: Float64
    var sv_given: Int
    var sv_given_rows: Int
    var sv_given_cols: Int
    # Lane typed-core-L4 wave 5b: NEW word [6] bits (SV_Z_LENT), and the caller's given inducing rows the state
    # BORROWS under it (0: the state's own `sv_z`).
    var sv_flags: Int
    var sv_z_lent: Int
    var sv_m: Int
    var sv_elbo: Float64
    var sv_z: List[Float32]
    var sv_alpha: List[Float32]
    var sv_c: List[Float32]
    var sv_qmu: List[Float32]
    var sv_qsqrt: List[Float32]
    var sv_scalars: List[Float64]
    # PageRank words (kind 11, lane typed-core-L4 wave 5b) and its fitted ranks: the fit's graph and vectors are
    # the caller's admitted buffers, read during FIT only (their addresses are NEW words, as SVGP's given points).
    var pr_max_iter: Int
    var pr_tol: Float64
    var pr_binary: Bool
    var pr_alpha: Float64
    var pr_csr: Bool
    var pr_indptr: Int
    var pr_indices: Int
    var pr_vals: Int
    var pr_nnz: Int
    var pr_n: Int
    var pr_personalization: Int
    var pr_dangling: Int
    var pr_nstart: Int
    var pr_rank: List[Float32]
    var pr_iterations: Int
    var pr_scalars: List[Float64]
    # Louvain words (kind 12, lane typed-core-L4 wave 5b) and its fitted labels and scalars [communities,
    # modularity, levels]; the graph as PageRank's (pr_csr .. pr_n: the same words, the same borrowing).
    var lv_max_level: Int
    var lv_resolution: Float64
    var lv_threshold: Float64
    var lv_by_size: Bool
    var lv_labels: List[Int32]
    # lane w1144: the labels a fit left in a slot of the state's own (one, or none: `lv_labels` has them; `_labels_host`)
    var lv_there: List[ArcPointer[MemberLeft]]
    var lv_scalars: List[Float64]
    # Leiden words (kind 13, lane typed-core-L4 wave 5b); its labels, scalars [communities, quality, iterations] and
    # label order are Louvain's fields, its graph PageRank's words.
    var ld_iterations: Int
    var ld_quality: Int
    var ld_seed: Int
    var ld_resolution: Float64
    # PAGA (kind 14, lane typed-core-L4 wave 5b): the caller's int32 group labels (address, read during FIT), the
    # group count, the two c x c results as CSR lists (indptr, indices, data) and the group sizes.
    var pa_labels: Int
    var pa_groups: Int
    var pa_conn_ptr: List[Int32]
    var pa_conn_idx: List[Int32]
    var pa_conn_val: List[Float32]
    var pa_tree_ptr: List[Int32]
    var pa_tree_idx: List[Int32]
    var pa_tree_val: List[Float32]
    var pa_sizes: List[Int32]
    # PhenoGraph (kind 15, lane typed-core-L4 wave 5b): its words (the kNN graph as PageRank's CSR words, or X in
    # call.x with `ph_k` neighbors), the labels, the published graph (indptr n + 1, indices / data of `ph_nnz`) and
    # [communities, quality, iterations] in the Louvain fields' place (`lv_labels`, `lv_scalars`).
    var ph_k: Int
    var ph_prune: Bool
    var ph_algo: Int
    var ph_weighted: Bool
    var ph_min_size: Int
    # directed=True and jaccard=False (NEW words [16] .. [18], read only when a caller sends them): the kernel's
    # graph clustered as a directed graph; the Gaussian kernel weights, of the exact search's distances or of the
    # kNN graph's stored values (`ph_distances`, an admitted float32 address read during FIT only)
    var ph_directed: Bool
    var ph_gaussian: Bool
    var ph_distances: Int
    # Leiden (kind 13), NEW word [12], read only when a caller sends it: how an asymmetric adjacency is served
    # (neighbors/neighbors_graph_run.mojo XN_ASYM_*; 0 refuses it, the fit of before)
    var ld_asym: Int
    var ph_indptr: List[Int32]
    var ph_indices: List[Int32]
    var ph_data: List[Float32]
    var ph_nnz: Int
    # LabelPropagation / LabelSpreading words (kinds 7, 8) and the fitted
    # state; the fitted X is the borrowed `rows_addr` (or `fit_rows`), as for
    # LocalOutlierFactor. `lp_codes` are the transduction's class codes.
    var lp_knn: Bool
    var lp_neighbors: Int
    var lp_kernel: Int
    var lp_gamma: Float64
    var lp_raw: Bool
    var lp_weight: Float64
    var lp_alpha: Float64
    var lp_tol: Float64
    var lp_max_iter: Int
    var lp_unfused: Bool
    var lp_fused: Bool
    var lp_marker: Int
    var lp_k: Int
    var lp_iterations: Int
    var lp_dist: List[Float32]
    var lp_codes: List[Int32]
    var lp_scalars: List[Float64]
    # Lane typed-core-L4 wave 5: word [11]'s bits (LP_CODES_ADMITTED, LP_FITTED_CODES) and the fit's loop
    # (`fit_loop_`: block LP_BLOCK_LOOP; `lp_loop_ns` -1 after an import, which carries no loop).
    var lp_flags: Int
    var lp_loop_ns: Int
    var lp_loop: List[Float64]

    def __init__(out self):
        self.kind = 0
        self.fitted = False
        self.rows = 0
        self.features = 0
        self.classes = 0
        self.euclidean = True
        self.priors = NC_PRIORS_UNIFORM
        self.shrink = 0.0
        self.fused = False
        self.wide = False
        self.given = List[Float64]()
        self.centroids = List[Float32]()
        self.std = List[Float32]()
        self.deviations = List[Float32]()
        self.prior = List[Float64]()
        self.proba32 = List[Float32]()
        self.proba64 = List[Float64]()
        self.k = 20
        self.novelty = False
        self.auto = True
        self.contamination = 0.0
        self.unfused = False
        self.lof_search = NeighborSearch()
        self.near_words = List[Float64]()
        self.near = 0
        self.near_code = List[Int32](length=1, fill=Int32(KNN_DIST_L2_SQRT_EXPANDED))
        self.neighbors = 0
        self.offset = 0.0
        self.rows_addr = 0
        self.fit_rows = List[Float32]()
        self.rows_slot = -1
        self.rows_store = entry_ref_unresolved()
        self.near_slot = -1
        self.near_store = entry_ref_unresolved()
        self.distances = List[Float32]()
        self.densities = List[Float32]()
        self.scores = List[Float32]()
        self.offset_word = List[Float64](length=1, fill=0.0)
        self.oc_kernel = 0
        self.oc_nu = 0.5
        self.oc_degree = 3
        self.oc_coef0 = 0.0
        self.oc_gamma_mode = OC_GAMMA_SCALE
        self.oc_gamma_given = 0.0
        self.oc_cap = 10000000
        self.oc_tol = 0.001
        self.oc_solve = 0
        self.oc_fast = False
        self.oc_labels = False
        self.oc_precomputed = False
        self.oc_weighted = False
        self.oc_gamma = 0.0
        self.oc_rho = 0.0
        self.oc_iterations = 0
        self.oc_support = List[Int32]()
        self.oc_vectors = List[Float32]()
        self.oc_dual = List[Float32]()
        self.oc_scalars = List[Float64](length=6, fill=0.0)  # word 5: fit_status_ (OC_BLOCK_FIT_STATUS, lane w530-t11)
        self.oc_coef = List[Float32]()
        self.oc_shape = List[Int64](length=2, fill=Int64(0))
        self.lof_csr_starts = List[Int32]()
        self.lof_csr_cols = List[Int32]()
        self.lof_csr_data = List[Float32]()
        self.lof_csr_rows = -1
        self.lof_csr_there = KnnGraphKept()
        self.kp_kernel = 0
        self.kp_requested = -1
        self.kp_auto = True
        self.kp_solver = KPCA_SOLVER_AUTO
        self.kp_resident = False
        self.kp_gamma_given = False
        self.kp_gamma_value = 0.0
        self.kp_degree = 3
        self.kp_coef0 = 1.0
        self.kp_remove_zero = False
        self.kp_gamma = 0.0
        self.kp_kept = 0
        self.kp_values = List[Float32]()
        self.kp_vectors = List[Float32]()
        self.kp_columns = List[Float32]()
        self.kp_total = List[Float32]()
        self.kp_alphas = List[Float32]()
        self.kp_alphas_ready = False
        self.kp_inverse = False
        self.kp_ridge = 1.0
        self.kp_dual = List[Float32]()
        self.kp_transformed = List[Float32]()
        self.kp_info = 0
        self.kp_center = False
        self.pc_degree = 2
        self.pc_components = 100
        self.pc_gamma = 1.0
        self.pc_coef0 = 0.0
        self.pc_seed = 0
        self.pc_augmented = 0
        self.pc_indices = List[Int32]()
        self.pc_signs = List[Int32]()
        self.ac_steps = 2
        self.ac_interval = 0.5
        self.ac_valid = True
        self.ac_scan = False
        self.sc_components = 100
        self.sc_skew = 1.0
        self.sc_seed = 0
        self.sc_lazy = False
        self.sc_weights = List[Float32]()
        self.sc_offset = List[Float32]()
        self.im_k = 5
        self.im_distance = False
        self.im_mask = False
        self.im_missing = 0.0
        self.im_keep_empty = False
        self.im_indicator = False
        self.im_uncompact = False
        self.im_lean = False
        self.im_valid = List[Int32]()
        self.im_miss = List[Int]()
        self.im_miss32 = List[Int32]()
        self.im_plan = ImpKeepPlan(List[Int](), List[Int](), True)
        self.sv_inducing = 100
        self.sv_gamma = 0.5
        self.sv_kernel_variance = 1.0
        self.sv_noise_variance = 1.0
        self.sv_jitter = 0.0
        self.sv_given = 0
        self.sv_given_rows = 0
        self.sv_given_cols = 0
        self.sv_flags = 0
        self.sv_z_lent = 0
        self.sv_m = 0
        self.sv_elbo = 0.0
        self.sv_z = List[Float32]()
        self.sv_alpha = List[Float32]()
        self.sv_c = List[Float32]()
        self.sv_qmu = List[Float32]()
        self.sv_qsqrt = List[Float32]()
        self.sv_scalars = List[Float64](length=2, fill=0.0)
        self.pr_max_iter = 100
        self.pr_tol = 0.0
        self.pr_binary = True
        self.pr_alpha = 0.85
        self.pr_csr = False
        self.pr_indptr = 0
        self.pr_indices = 0
        self.pr_vals = 0
        self.pr_nnz = 0
        self.pr_n = 0
        self.pr_personalization = 0
        self.pr_dangling = 0
        self.pr_nstart = 0
        self.pr_rank = List[Float32]()
        self.pr_iterations = 0
        self.pr_scalars = List[Float64](length=1, fill=0.0)
        self.lv_max_level = 0
        self.lv_resolution = 1.0
        self.lv_threshold = 0.0
        self.lv_by_size = False
        self.lv_labels = List[Int32]()
        self.lv_there = List[ArcPointer[MemberLeft]]()
        self.lv_scalars = List[Float64](length=3, fill=0.0)
        self.ld_iterations = -1
        self.ld_quality = 0
        self.ld_seed = 0
        self.ld_resolution = 1.0
        self.pa_labels = 0
        self.pa_groups = 0
        self.pa_conn_ptr = List[Int32]()
        self.pa_conn_idx = List[Int32]()
        self.pa_conn_val = List[Float32]()
        self.pa_tree_ptr = List[Int32]()
        self.pa_tree_idx = List[Int32]()
        self.pa_tree_val = List[Float32]()
        self.pa_sizes = List[Int32]()
        self.ph_k = 0
        self.ph_prune = False
        self.ph_algo = 0
        self.ph_weighted = True
        self.ph_min_size = 0
        self.ph_directed = False
        self.ph_gaussian = False
        self.ph_distances = 0
        self.ld_asym = 0
        self.ph_indptr = List[Int32]()
        self.ph_indices = List[Int32]()
        self.ph_data = List[Float32]()
        self.ph_nnz = 0
        self.lp_knn = False
        self.lp_neighbors = 7
        self.lp_kernel = 0
        self.lp_gamma = 20.0
        self.lp_raw = False
        self.lp_weight = 1.0
        self.lp_alpha = 0.0
        self.lp_tol = 0.001
        self.lp_max_iter = 1000
        self.lp_unfused = False
        self.lp_marker = -1
        self.lp_fused = False
        self.lp_k = 0
        self.lp_iterations = 0
        self.lp_dist = List[Float32]()
        self.lp_codes = List[Int32]()
        self.lp_scalars = List[Float64](length=2, fill=0.0)
        self.lp_flags = 0
        self.lp_loop_ns = -1
        self.lp_loop = List[Float64](length=2, fill=0.0)


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# XNeighborsMemberStore / _slot_address / _lookup / the store half of _mint / _release_slot's store half, and
# `_clear` (what a reused slot was reset to: a minted state is now a default one). Same lock, same handle words, same
# refusals; FREE's state comes back from `release` and its resident rows and lists are freed after the unlock; THE
# FIRST QUERY'S CACHE takes the same word through `lock_word()`. V5: the store became
# MemberStoreTable[XNeighborsMemberSlot] (generation / live moved from the slot to the store's cell); name and version
# moved together.
# V3 (audit XC, wave 6): XNeighborsMemberSlot gained the graph kinds' fields (`ld_*`, `lp_*`, `lv_*`, ...) this
# wave (THE RULE, core/shared_slot.mojo).
# V4 (wave 7 round 3, lane R3-NEI): `sc_scratch` removed (SkewedChi2Sampler's log scratch is per call).
# V7 (w520-s2): `oc_coef`, `oc_shape` (OneClassSVM's coef_ and shape_fit_) and `lof_csr_*` (LocalOutlierFactor's
# kneighbors_graph RESULT).
# V8 (w550-a1): `kp_center` (KernelCenterer, kind 3's centering-only form).
# V9 (lane w749b): `lof_search` (audit w749a's tree search state, added without a new name) and NeighborSearch's
# `saved` and `log_total` (cluster/neighbor_search.mojo: the slot holds that struct, so its layout is the slot's).
# V10 (lane w849): `near_words`, `near`, `near_code` (LocalOutlierFactor's search under another metric).
# V11 (lane w1011): `near_slot`, `near_store` (a LocalOutlierFactor tree fit's distances left on the device).
# V12 (lane w1010): `ph_directed`, `ph_gaussian`, `ph_distances` (PhenoGraph's directed=True and jaccard=False) and
# `ld_asym` (Leiden on an asymmetric adjacency).
# V13 (lane w1144): `lv_there` (Louvain's, Leiden's and PhenoGraph's labels left in a slot).
# V14 (lane w1179): `lof_csr_there` (LocalOutlierFactor's kneighbors_graph left on the device).
comptime _STORE = MemberStore[XNeighborsMemberSlot, "MojolearnXNeighborsMemberStoreV14", 14, "XNeighbors", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[XNeighborsMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(words: _F64P, count: Int) raises -> Int:
    """A new state holding the kind's parameter words (built here, outside the store's lock; a default state is what
    `_clear` leaves, with no resident rows)."""
    var state = XNeighborsMemberSlot()
    state.kind = Int(words[unsafe_offset=0])
    if state.kind == XNEIGHBORS_KIND_NEAREST_CENTROID:
        state.euclidean = words[unsafe_offset=1] == 0.0
        state.priors = Int(words[unsafe_offset=2])
        state.shrink = words[unsafe_offset=3]
        state.fused = words[unsafe_offset=4] != 0.0
        state.wide = words[unsafe_offset=5] != 0.0
        for i in range(6, count):  # driver-loop: over the given priors (one word per class)
            state.given.append(words[unsafe_offset=i])
    elif state.kind == XNEIGHBORS_KIND_OCSVM:
        state.oc_kernel = Int(words[unsafe_offset=1])
        state.oc_nu = words[unsafe_offset=2]
        state.oc_degree = Int(words[unsafe_offset=3])
        state.oc_coef0 = words[unsafe_offset=4]
        state.oc_gamma_mode = Int(words[unsafe_offset=5])
        state.oc_gamma_given = words[unsafe_offset=6]
        state.oc_cap = Int(words[unsafe_offset=7])
        state.oc_tol = words[unsafe_offset=8]
        state.oc_solve = Int(words[unsafe_offset=9])
        state.oc_fast = words[unsafe_offset=10] != 0.0
        state.oc_labels = words[unsafe_offset=11] != 0.0
        state.oc_weighted = words[unsafe_offset=12] != 0.0
        state.oc_precomputed = words[unsafe_offset=13] != 0.0
    elif state.kind == XNEIGHBORS_KIND_KERNEL_PCA:
        # The schema packs kernel='precomputed' as -1 (core/schema/xneighbors.json KernelPCA `kernel` spellings); the
        # member, its kernels and the x_neighbors ops name it KPCA_PRECOMPUTED (100). Read as -1 it was taken for a
        # computed kernel: fit ran the kernel op with code -1 ("x_neighbors: a negative size was passed") before the
        # precomputed square check and the fit_inverse_transform refusal (wave 16 parity_a tail4 rows 11, 30). Once
        # per construction.
        var kernel_word = Int(words[unsafe_offset=1])
        state.kp_kernel = KPCA_PRECOMPUTED if kernel_word < 0 else kernel_word
        state.kp_requested = Int(words[unsafe_offset=2])
        # lane w749a: word 3 is eigen_solver's code: 1 'auto' (the rule of KPCAFitRoute), 0 'dense', 2 'arpack',
        # 3 'randomized'; before, any nonzero word was 'auto'. Once per construction.
        state.kp_solver = Int(words[unsafe_offset=3])
        state.kp_auto = state.kp_solver == KPCA_SOLVER_AUTO
        state.kp_resident = words[unsafe_offset=4] != 0.0
        state.kp_gamma_given = words[unsafe_offset=5] != 0.0
        state.kp_gamma_value = words[unsafe_offset=6]
        state.kp_degree = Int(words[unsafe_offset=7])
        state.kp_coef0 = words[unsafe_offset=8]
        state.kp_remove_zero = words[unsafe_offset=9] != 0.0
        state.kp_inverse = words[unsafe_offset=10] != 0.0
        state.kp_ridge = words[unsafe_offset=11]
        state.kp_center = count == _KC_WORDS and words[unsafe_offset=12] != 0.0  # lane w550-a1: KernelCenterer
    elif state.kind == XNEIGHBORS_KIND_PCS:
        # THE SCHEMA'S SIX WORDS (core/schema/xneighbors.json PolynomialCountSketch: [kind, gamma, degree, coef0,
        # n_components, random_state's int64 bits (None: 0)]). lane fix-classical (smoke 2afcec3334: "degree and
        # n_components must be >= 1", 2 verify lanes): the member read a seven-word layout no caller packs any more
        # (degree from gamma's word, so gamma=0.5 read as degree 0)
        state.pc_gamma = words[unsafe_offset=1]
        state.pc_degree = Int(words[unsafe_offset=2])
        state.pc_coef0 = words[unsafe_offset=3]
        state.pc_components = Int(words[unsafe_offset=4])
        state.pc_seed = Int(bitcast[DType.int64](words[unsafe_offset=5]))
    elif state.kind == XNEIGHBORS_KIND_ACHI2:
        state.ac_steps = Int(words[unsafe_offset=1])
        state.ac_interval = words[unsafe_offset=2]
        state.ac_valid = words[unsafe_offset=3] != 0.0
        state.ac_scan = words[unsafe_offset=4] != 0.0
    elif state.kind == XNEIGHBORS_KIND_SCHI2:
        state.sc_components = Int(words[unsafe_offset=1])
        state.sc_skew = words[unsafe_offset=2]
        state.sc_seed = Int(words[unsafe_offset=3])
        state.sc_lazy = words[unsafe_offset=4] != 0.0
    elif state.kind == XNEIGHBORS_KIND_IMPUTER:
        state.im_k = Int(words[unsafe_offset=1])
        state.im_distance = words[unsafe_offset=2] != 0.0
        state.im_mask = words[unsafe_offset=3] != 0.0
        state.im_missing = words[unsafe_offset=4]
        state.im_keep_empty = words[unsafe_offset=5] != 0.0
        state.im_indicator = words[unsafe_offset=6] != 0.0
        state.im_uncompact = words[unsafe_offset=7] != 0.0
        state.im_lean = words[unsafe_offset=9] != 0.0
    elif state.kind == XNEIGHBORS_KIND_LABEL_PROPAGATION or state.kind == XNEIGHBORS_KIND_LABEL_SPREADING:
        state.lp_knn = words[unsafe_offset=1] != 0.0
        state.lp_neighbors = Int(words[unsafe_offset=2])
        state.lp_kernel = Int(words[unsafe_offset=3])
        state.lp_gamma = words[unsafe_offset=4]
        state.lp_raw = words[unsafe_offset=5] != 0.0
        state.lp_weight = words[unsafe_offset=6]
        state.lp_alpha = words[unsafe_offset=7]
        state.lp_tol = words[unsafe_offset=8]
        state.lp_max_iter = Int(words[unsafe_offset=9])
        state.lp_unfused = words[unsafe_offset=10] != 0.0
        state.lp_flags = Int(words[unsafe_offset=LP_FLAGS_WORD])
        state.lp_fused = words[unsafe_offset=12] != 0.0
        state.lp_marker = Int(words[unsafe_offset=LP_MARKER_WORD])
        if (state.lp_flags & LP_ALPHA_GIVEN) != 0:
            # THE SCHEMA FORM (lane M-XNB): the door's two derived words, from alpha as given, once per state
            if state.kind == XNEIGHBORS_KIND_LABEL_SPREADING:
                state.lp_weight = xn_lp_static_weight(words[unsafe_offset=7])
                state.lp_alpha = xn_f32_word(words[unsafe_offset=7])
            else:
                state.lp_weight = 1.0
                state.lp_alpha = 0.0
        if (state.lp_flags & LP_UNLABELED_CODES) != 0:
            state.lp_marker = -1  # the unlabeled rows are the codes -1 (`_lp_core_codes`), never a marker code
    elif state.kind == XNEIGHBORS_KIND_SVGP:
        state.sv_inducing = Int(words[unsafe_offset=1])
        state.sv_gamma = words[unsafe_offset=2]
        state.sv_kernel_variance = words[unsafe_offset=3]
        state.sv_noise_variance = words[unsafe_offset=4]
        state.sv_jitter = words[unsafe_offset=5]
        state.sv_flags = Int(words[unsafe_offset=6])
        state.sv_given = Int(words[unsafe_offset=7])
        state.sv_given_rows = Int(words[unsafe_offset=8])
        state.sv_given_cols = Int(words[unsafe_offset=9])
        if (state.sv_flags & SV_LENGTHSCALE_GIVEN) != 0:
            # THE SCHEMA FORM (lane AUDIT-P3-M-XNB): word [2] is lengthscale as given; gamma is the door's
            # `_svgp_gamma` (`xn_svgp_gamma`, the same IEEE double 1 / (2 ls ls)), once per state. A zero
            # denominator is refused at fit and at a query, where the door computes it (SV_LENGTHSCALE_ZERO).
            state.sv_flags &= ~SV_LENGTHSCALE_ZERO
            if xn_svgp_zero_denominator(words[unsafe_offset=2]):
                state.sv_flags |= SV_LENGTHSCALE_ZERO
                state.sv_gamma = 0.0
            else:
                state.sv_gamma = xn_svgp_gamma(words[unsafe_offset=2], 0)
    elif state.kind == XNEIGHBORS_KIND_PAGERANK:
        state.pr_max_iter = Int(words[unsafe_offset=1])
        state.pr_tol = words[unsafe_offset=2]
        state.pr_binary = words[unsafe_offset=3] != 0.0
        state.pr_alpha = words[unsafe_offset=4]
        state.pr_csr = words[unsafe_offset=5] != 0.0
        state.pr_indptr = Int(words[unsafe_offset=6])
        state.pr_indices = Int(words[unsafe_offset=7])
        state.pr_vals = Int(words[unsafe_offset=8])
        state.pr_nnz = Int(words[unsafe_offset=9])
        state.pr_n = Int(words[unsafe_offset=10])
        state.pr_personalization = Int(words[unsafe_offset=11])
        state.pr_dangling = Int(words[unsafe_offset=12])
        state.pr_nstart = Int(words[unsafe_offset=13])
    elif state.kind == XNEIGHBORS_KIND_LOUVAIN:
        state.lv_max_level = Int(words[unsafe_offset=1])
        state.lv_resolution = words[unsafe_offset=2]
        state.lv_threshold = words[unsafe_offset=3]
        state.lv_by_size = words[unsafe_offset=4] != 0.0
        state.pr_csr = words[unsafe_offset=5] != 0.0
        state.pr_indptr = Int(words[unsafe_offset=6])
        state.pr_indices = Int(words[unsafe_offset=7])
        state.pr_vals = Int(words[unsafe_offset=8])
        state.pr_nnz = Int(words[unsafe_offset=9])
        state.pr_n = Int(words[unsafe_offset=10])
    elif state.kind == XNEIGHBORS_KIND_LEIDEN:
        state.ld_iterations = Int(words[unsafe_offset=1])
        state.ld_quality = Int(words[unsafe_offset=2])
        state.ld_seed = Int(bitcast[DType.int64](words[unsafe_offset=3]))
        state.ld_resolution = words[unsafe_offset=4]
        state.lv_by_size = words[unsafe_offset=5] != 0.0
        state.pr_csr = words[unsafe_offset=6] != 0.0
        state.pr_indptr = Int(words[unsafe_offset=7])
        state.pr_indices = Int(words[unsafe_offset=8])
        state.pr_vals = Int(words[unsafe_offset=9])
        state.pr_nnz = Int(words[unsafe_offset=10])
        state.pr_n = Int(words[unsafe_offset=11])
        if count > _LD_WORDS:
            state.ld_asym = Int(words[unsafe_offset=12])
    elif state.kind == XNEIGHBORS_KIND_PAGA:
        state.pr_csr = words[unsafe_offset=1] != 0.0
        state.pr_indptr = Int(words[unsafe_offset=2])
        state.pr_indices = Int(words[unsafe_offset=3])
        state.pr_nnz = Int(words[unsafe_offset=4])
        state.pr_n = Int(words[unsafe_offset=5])
        state.pa_labels = Int(words[unsafe_offset=6])
    elif state.kind == XNEIGHBORS_KIND_PHENOGRAPH:
        state.ph_k = Int(words[unsafe_offset=1])
        state.pr_csr = words[unsafe_offset=2] != 0.0
        state.pr_indptr = Int(words[unsafe_offset=3])
        state.pr_indices = Int(words[unsafe_offset=4])
        state.pr_nnz = Int(words[unsafe_offset=5])
        state.pr_n = Int(words[unsafe_offset=6])
        state.ph_prune = words[unsafe_offset=7] != 0.0
        state.ph_algo = Int(words[unsafe_offset=8])
        state.ph_weighted = words[unsafe_offset=9] != 0.0
        state.ld_resolution = words[unsafe_offset=10]
        state.lv_threshold = words[unsafe_offset=11]
        state.ld_iterations = Int(words[unsafe_offset=12])
        state.ld_quality = Int(words[unsafe_offset=13])
        state.ld_seed = Int(bitcast[DType.int64](words[unsafe_offset=14]))
        state.ph_min_size = Int(words[unsafe_offset=15])
        if count > _PH_WORDS:
            state.ph_directed = words[unsafe_offset=16] != 0.0
            state.ph_gaussian = words[unsafe_offset=17] != 0.0
            state.ph_distances = Int(words[unsafe_offset=18])
            if Int(words[unsafe_offset=19]) != KNN_DIST_L2_SQRT_EXPANDED:
                # primary_metric: the NearestNeighbors words of THE METRIC'S SEARCH (`_near_words`; p is not read by
                # phenograph's metrics; brute force, the exact search)
                state.near_words = [2.0, words[unsafe_offset=1], words[unsafe_offset=19], 2.0, 0.0, 0.0, -1.0, 1.0]
    else:
        state.k = Int(words[unsafe_offset=1])
        state.novelty = words[unsafe_offset=2] != 0.0
        state.auto = words[unsafe_offset=3] != 0.0
        state.contamination = words[unsafe_offset=4]
        state.unfused = words[unsafe_offset=5] != 0.0
        # audit w749a: word 6 (was reserved, 0) is the algorithm; an older caller's 0 is the brute-force search
        var algorithm = Int(words[unsafe_offset=6]) if count > 6 else NEIGHBOR_ALGORITHM_BRUTE
        if (algorithm != NEIGHBOR_ALGORITHM_BRUTE and algorithm != NEIGHBOR_ALGORITHM_KD_TREE
                and algorithm != NEIGHBOR_ALGORITHM_BALL_TREE):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocalOutlierFactor member's algorithm word is 0 (brute force), 2 (kd_tree) "
                + "or 3 (ball_tree), got " + String(algorithm))
        state.lof_search.algorithm = algorithm
        if count >= _LOF_WORDS:
            _near_words(state, words, count, algorithm)
    return _STORE.mint(state^)


def _release_slot(handle: Int) raises:
    """FREE (once per free; lane concurrency): the state comes back from the store and its resident rows (a device
    slot of another image's arena store) are freed AFTER the store's unlock, with its lists (was: `_clear` ->
    `_rows_dev_free` -> `arena_cache_free`, a call into another image with device work, inside this store's spin
    lock; then the rows were taken out under the lock; now `release` swaps the whole state out)."""
    var gone = _STORE.release(handle)
    if gone.lof_search.built:
        # audit w749a: a LocalOutlierFactor tree's device words go with the state (cluster/neighbor_search.mojo
        # `neighbor_search_drop`); one compare for every other state. Quiet, as the rows' release below
        try:
            neighbor_search_drop(gone.lof_search)
        except:
            pass
    _near_free(gone.near)
    if gone.rows_slot >= 0:
        try:
            arena_cache_free(gone.rows_store, gone.rows_slot)
        except:
            pass  # the store is gone with its image (process teardown): nothing left to free (`_clear`'s rule)
    if gone.near_slot >= 0:
        try:
            arena_cache_free(gone.near_store, gone.near_slot)
        except:
            pass  # (as the rows' slot above)


def _name(slot: _SlotPtr) -> String:
    if slot[].kind == XNEIGHBORS_KIND_NEAREST_CENTROID:
        return String("NearestCentroid")
    if slot[].kind == XNEIGHBORS_KIND_OCSVM:
        return String("OneClassSVM")
    if slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA:
        return String("KernelCenterer") if slot[].kp_center else String("KernelPCA")
    if slot[].kind == XNEIGHBORS_KIND_PCS:
        return String("PolynomialCountSketch")
    if slot[].kind == XNEIGHBORS_KIND_ACHI2:
        return String("AdditiveChi2Sampler")
    if slot[].kind == XNEIGHBORS_KIND_SCHI2:
        return String("SkewedChi2Sampler")
    if slot[].kind == XNEIGHBORS_KIND_IMPUTER:
        return String("KNNImputer")
    if slot[].kind == XNEIGHBORS_KIND_SVGP:
        return String("SVGP")
    if slot[].kind == XNEIGHBORS_KIND_LABEL_PROPAGATION:
        return String("LabelPropagation")
    if slot[].kind == XNEIGHBORS_KIND_LABEL_SPREADING:
        return String("LabelSpreading")
    if slot[].kind == XNEIGHBORS_KIND_PAGERANK:
        return String("PageRank")
    if slot[].kind == XNEIGHBORS_KIND_LOUVAIN:
        return String("Louvain")
    if slot[].kind == XNEIGHBORS_KIND_LEIDEN:
        return String("Leiden")
    if slot[].kind == XNEIGHBORS_KIND_PAGA:
        return String("PAGA")
    if slot[].kind == XNEIGHBORS_KIND_PHENOGRAPH:
        return String("PhenoGraph")
    return String("LocalOutlierFactor")


from core.member_refusals import member_whole_views as _whole


def _dense(view: MemberMatrix, dtype: Int, what: String, estimator: String) raises:
    if not view.dense_host(dtype):
        # int64 named too (LocalOutlierFactor's and OneClassSVM's labels): it read "float32" before (cfix-d)
        var word = String("int32") if dtype == MEMBER_I32 else (
            String("int64") if dtype == MEMBER_I64 else (
                String("float64") if dtype == MEMBER_F64 else String("float32")))
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host " + word + " view")


# ------------------------------------------------------------ NearestCentroid


def _nc_fit(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    if call[].y.cols != 1 or call[].y.rows != rows:
        raise Error("X and y have different numbers of rows")
    var classes = call[].classes
    nc_check_classes(classes)
    if slot[].priors == NC_PRIORS_GIVEN:
        nc_check_priors_size(len(slot[].given), classes)
    var driver = XnDriver(call[].route.entry.call)
    slot[].fitted = False
    slot[].proba32 = List[Float32]()
    slot[].proba64 = List[Float64]()
    # The four fitted arrays are the state's own (the estimator's door
    # allocates the same four as its published attributes).
    slot[].prior = List[Float64](length=classes, fill=0.0)
    slot[].std = List[Float32](length=features, fill=Float32(0.0))
    slot[].centroids = List[Float32](length=classes * features, fill=Float32(0.0))
    slot[].deviations = List[Float32](length=classes * features, fill=Float32(0.0))
    if slot[].priors == NC_PRIORS_GIVEN:
        unsafe_memcpy(dest=slot[].prior.unsafe_ptr(), src=slot[].given.unsafe_ptr(), count=classes)
    var request = NcFitRequest(call[].x.data, call[].y.data, rows, features, classes,
        slot[].euclidean, slot[].priors, slot[].shrink)
    request.prior = Int(slot[].prior.unsafe_ptr())
    request.stats = Int(slot[].std.unsafe_ptr())
    request.centroids = Int(slot[].centroids.unsafe_ptr())
    request.deviations = Int(slot[].deviations.unsafe_ptr())
    var plan = NcFitPlan(rows, features, classes)
    nc_fit_count_run(driver, request, plan)
    for c in range(classes):  # driver-loop: over classes (the fit's class counts)
        if plan.wide_counts[c] == 0:
            raise Error("ValueError: a " + estimator + " member needs every class code 0 .. "
                + String(classes - 1) + " present in its fit rows (class " + String(c) + " is absent)")
    if slot[].priors == NC_PRIORS_EMPIRICAL:
        # The label family's ratio step, mode 1: Float64(count) / Float64(rows).
        _ = class_ratio_f64(_I64P(unsafe_from_address=Int(plan.wide_counts.unsafe_ptr())),
            _F64P(unsafe_from_address=request.prior), classes, rows, 1)
    else:
        nc_fit_priors_run(request)
    var outcome = nc_fit_run(driver, request, plan)
    if outcome.status != 0:
        admitted_finite_refuse(outcome.status, estimator)
    nc_check_variance(outcome.constant)
    _ = plan^
    slot[].rows = rows
    slot[].features = features
    slot[].classes = classes
    slot[].fitted = True


def _nc_request(slot: _SlotPtr, call: _CallPtr, scored: Bool) raises -> NcQueryRequest:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    _whole(call, estimator)
    if scored and not slot[].euclidean:
        nc_refuse_decision_metric()
    _dense(call[].x, MEMBER_F32, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")
    return NcQueryRequest(call[].x.data, Int(slot[].centroids.unsafe_ptr()), Int(slot[].std.unsafe_ptr()),
        Int(slot[].prior.unsafe_ptr()), call[].x.rows, slot[].features, slot[].classes,
        slot[].euclidean, slot[].fused, slot[].wide)


def _nc_predict(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    var request = _nc_request(slot, call, False)
    var rows = request.rows
    _dense(call[].dst, MEMBER_I32, "the prediction buffer (class codes)", estimator)
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one class code per row of X")
    if rows == 0:
        return
    # The RUN writes the caller's dense int32 codes in place (lane typed-core-L4 wave 5: was the state's
    # scratch `pred` and a rows-word copy into `dst` per query; the old public door's RUN wrote its own code
    # holder, no copy). On a refused (non-finite) query `dst` holds no result, as before the copy.
    var status = nc_labels_run(XnDriver(call[].route.entry.call), request, call[].dst.data)
    if status != 0:
        admitted_finite_refuse(status, estimator)


def _nc_decision(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    var request = _nc_request(slot, call, True)
    var width = 1 if slot[].classes == 2 else slot[].classes
    _dense(call[].dst, MEMBER_F32, "the decision buffer", estimator)
    if call[].dst.rows != request.rows or call[].dst.cols != width:
        raise Error("ValueError: the decision buffer holds " + String(width) + " scores per row of X")
    var both = HandedSlot()  # (lane w1149) the two classes' scores, whose difference is the answer
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if slot[].classes == 2 and request.rows > 0 and member_handoff_route(call[].route):
            _ = both.make(call[].route, request.rows, 2)
    var status = nc_decision_run(XnDriver(call[].route.entry.call), request, call[].dst.data, both.word())
    _ = both.given()  # (read by the difference above)
    if status != 0:
        admitted_finite_refuse(status, estimator)


def _nc_proba(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    var request = _nc_request(slot, call, True)
    var rows = request.rows
    var classes = slot[].classes
    var logarithmic = call[].block == NC_PROBA_LOG
    var wide = nc_proba_wide(request, logarithmic)
    var asked_wide = call[].dst.dtype == MEMBER_F64
    _dense(call[].dst, MEMBER_F64 if asked_wide else MEMBER_F32, "the probability buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != classes:
        raise Error("ValueError: the probability buffer holds one row of " + String(classes)
            + " class probabilities per row of X")
    var count = rows * classes
    var target = call[].dst.data
    if target < 0:
        asked_wide = wide  # a hand-off slot (lane w1041): the image's own width rounded on the device (`op_nc_proba`)
    if wide != asked_wide:
        # The image computes the other width: into the state's scratch,
        # cast below (parallel over rows).
        if wide:
            if len(slot[].proba64) < count:
                slot[].proba64 = List[Float64](length=count, fill=0.0)
            target = Int(slot[].proba64.unsafe_ptr())
        else:
            if len(slot[].proba32) < count:
                slot[].proba32 = List[Float32](length=count, fill=Float32(0.0))
            target = Int(slot[].proba32.unsafe_ptr())
    var status = nc_proba_run(XnDriver(call[].route.entry.call), request, target, logarithmic)
    if status != 0:
        admitted_finite_refuse(status, estimator)
    if wide == asked_wide or count == 0:
        return
    var src = target
    var dst = call[].dst.data
    var tasks = max(host_predict_task_count_work(rows, count), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _cast(t: Int) {imm src, imm dst, imm rows, imm classes, imm chunk, imm wide}:
        var lo = t * chunk * classes
        var hi = min((t + 1) * chunk, rows) * classes
        if wide:
            var s = _F64P(unsafe_from_address=src)
            var d = _F32P(unsafe_from_address=dst)
            for i in range(lo, hi):  # member predict_proba: this task's words
                d.unsafe_store(i, Float32(s.unsafe_load(i)))
        else:
            var s = _F32P(unsafe_from_address=src)
            var d = _F64P(unsafe_from_address=dst)
            for i in range(lo, hi):  # member predict_proba: this task's words
                d.unsafe_store(i, Float64(s.unsafe_load(i)))

    if tasks <= 1:
        _cast(0)
    else:
        host_parallelize(_cast, tasks)


def _nc_block(slot: _SlotPtr, block: Int) raises -> MemberMatrix:
    if block == NC_BLOCK_CENTROIDS:
        return MemberMatrix(Int(slot[].centroids.unsafe_ptr()), slot[].classes, slot[].features)
    if block == NC_BLOCK_STD:
        return MemberMatrix(Int(slot[].std.unsafe_ptr()), 1, slot[].features)
    if block == NC_BLOCK_DEVIATIONS:
        return MemberMatrix(Int(slot[].deviations.unsafe_ptr()), slot[].classes, slot[].features)
    if block == NC_BLOCK_PRIOR:
        return MemberMatrix(Int(slot[].prior.unsafe_ptr()), 1, slot[].classes, MEMBER_F64)
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NearestCentroid member has no fitted block " + String(block))


def _nc_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this
    state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This NearestCentroid instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _NC_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NearestCentroid member has four fitted blocks")
        block = NC_BLOCK_CENTROIDS + block
    call[].dst = _nc_block(slot, block)
    call[].block = block
    call[].out_cols = _NC_BLOCKS
    call[].classes = slot[].classes


def _nc_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == NC_BLOCK_PRIOR:
        _dense(call[].x, MEMBER_F64, "the class priors", estimator)
        slot[].fitted = False
        slot[].prior = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].prior.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
    elif block == NC_BLOCK_CENTROIDS or block == NC_BLOCK_STD or block == NC_BLOCK_DEVIATIONS:
        _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        slot[].fitted = False
        var words = List[Float32](length=count, fill=Float32(0.0))
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == NC_BLOCK_CENTROIDS:
            slot[].centroids = words^
            slot[].features = call[].x.cols
        elif block == NC_BLOCK_STD:
            slot[].std = words^
        else:
            slot[].deviations = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NearestCentroid member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var classes = call[].classes
    var features = slot[].features
    nc_check_classes(classes)
    if (len(slot[].prior) != classes or len(slot[].centroids) != classes * features
            or len(slot[].deviations) != classes * features or len(slot[].std) != features
            or features == 0):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted NearestCentroid state needs its centroids, deviations, "
            + "standard deviations and one prior per class")
    slot[].classes = classes
    slot[].proba32 = List[Float32]()
    slot[].proba64 = List[Float64]()
    slot[].fitted = True


# ------------------------------------------------------------ LocalOutlierFactor


# ------------------------------------------------------------ THE FITTED-ROWS SLOT (lane vdf-scope-cluster5)

#: Rows of one host task of the export's index fill.
comptime _ROWS_IOTA_CHUNK = 16384


def _rows_dev_free(slot: _SlotPtr) raises:
    """Free the state's fitted-rows slot (its next fit, import or free); a host-borrowed or owned state has none."""
    if slot[].rows_slot >= 0:
        var held = slot[].rows_slot
        slot[].rows_slot = -1
        arena_cache_free(slot[].rows_store, held)


def _near_dev_free(slot: _SlotPtr) raises:
    """Free the slot of a LocalOutlierFactor tree fit's distances (the state's next fit or import); one compare for a
    state that has none."""
    if slot[].near_slot >= 0:
        var held = slot[].near_slot
        slot[].near_slot = -1
        arena_cache_free(slot[].near_store, held)


def _lof_distances_home(slot: _SlotPtr) raises:
    """The fitted distances of a state whose tree fit left them on the device, brought to host words ONCE, when the
    attribute or a save first reads them (lane w1011: every such fit read them). The queries keep reading the slot."""
    if slot[].near_slot < 0 or len(slot[].distances) > 0:
        return
    slot[].distances = handed_words(slot[].near_store, slot[].near_slot, slot[].rows, slot[].neighbors)


def _rows_view(slot: _SlotPtr) -> Int:
    """The host address an export of the fitted rows answers: the downloaded copy of a resident state, else the
    borrowed or owned rows."""
    if slot[].rows_slot >= 0:
        return Int(slot[].fit_rows.unsafe_ptr())
    return slot[].rows_addr


def _rows_dev_download(slot: _SlotPtr, call: _CallPtr, count: Int) raises -> List[Float32]:
    """The resident fitted rows downloaded once for an export: the image's `take_rows` op over the slot word
    (one device-to-device read of the slot, the rows in order, then the op's download), bit for bit. Only the
    `rows` int32 index words cross the bus to the device (filled in row chunks across the host's cores)."""
    var rows = slot[].rows
    var host = List[Float32](length=count, fill=Float32(0.0))
    if count == 0:
        return host^
    var index = List[Int32](length=rows, fill=Int32(0))
    var at = Int(index.unsafe_ptr())
    var tasks = (rows + _ROWS_IOTA_CHUNK - 1) // _ROWS_IOTA_CHUNK

    def _iota(t: Int) {imm at, imm rows}:
        var o = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)
        var lo = t * _ROWS_IOTA_CHUNK
        var hi = min(rows, lo + _ROWS_IOTA_CHUNK)
        for r in range(lo, hi):  # the task's rows (one chunk of the split)
            o[unsafe_offset=r] = Int32(r)

    host_parallelize(_iota, tasks, rows)
    var a: Array[Int, 3] = [slot[].rows_addr, Int(index.unsafe_ptr()), Int(host.unsafe_ptr())]
    var p: Array[Int, 3] = [rows, slot[].features, rows]
    var f: Array[Float64, 0] = []
    _ = XnDriver(call[].route.entry.call).run("take_rows", a, p, f)
    _ = len(index)
    return host^


def _rows_fold_kind(kind: Int) -> Bool:
    """The kinds that keep the fit X as their fitted rows and read X ONLY through the x_neighbors ops' uploads
    (`_buf`, `_up_direct`, `op_knn_sq_tiled`: THE FOLD X WORD), so a fold fit keeps its rows in THE FITTED-ROWS
    SLOT: LocalOutlierFactor and KernelPCA (lane vdf-scope-cluster5). OneClassSVM reads X the same way (gamma's
    variance, the Gram / resident solve, its query ops) and gathers its support vectors ON THE DEVICE from the
    fold slot (`oc_take_rows_into`: the x_neighbors `take_rows` op over the fold word; only supports x features
    words come back, into the state's own vectors), so its fold slot is freed after the call. LabelPropagation /
    LabelSpreading (lane vdf-scope-cluster6, audited): `lp_fit_run` and `lp_query_run`
    (neighbors/label_propagation_run.mojo) read X ONLY as the address of their x_neighbors ops (`sqdist`,
    `knn_select`, `knn_sq`, `knn_sq_tiled`, `kernel`, `lp_dense_proba`), each of which uploads it through
    `_buf` / `fold_x_fill`; the fitted `X_` is the query's `fit_x`, so the fold slot is KEPT as the fitted rows,
    as LocalOutlierFactor. The fit's class codes are y's rows taken through the same index on the host (4-byte
    words; `_lp_codes_check` reads them there, as the host path does). The KNNImputer (lane vdf-scope-cluster6):
    `imp_fit_run` / `imp_transform_run` (neighbors/knn_imputer_run.mojo) read X only through the ops'
    uploads (`p2m_mask_value`, `nan_cells` (x_neighbors/nan_cells_device.mojo, THE FOLD X WORD now), the cell
    ops, which start their result from the uploaded X on the device, and `p2m_nan_indicator`); an unmasked fit
    KEEPS the slot as its fitted rows, a masked fit owns its masked host copy (the fold slot is freed)."""
    return (kind == XNEIGHBORS_KIND_LOF or kind == XNEIGHBORS_KIND_KERNEL_PCA or kind == XNEIGHBORS_KIND_OCSVM
            or _lp_kind(kind) or kind == XNEIGHBORS_KIND_IMPUTER)


def _lp_kind(kind: Int) -> Bool:
    return kind == XNEIGHBORS_KIND_LABEL_PROPAGATION or kind == XNEIGHBORS_KIND_LABEL_SPREADING


@always_inline
def _kp_folds(slot: _SlotPtr) -> Bool:
    """False only for a KernelPCA state with fit_inverse_transform=True (lane w7-core): its pre-image fit reads X's host
    words as KernelRidge's targets, which a device fold's rows are not, so it takes no device fold (MEMBER_CAN_ROW_INDEX
    clear: the caller gathers the fold's host rows, as for every kind outside `_rows_fold_kind`). One compare. A
    KernelCenterer (lane w550-a1) keeps no rows either: the caller gathers a fold's host rows for it too. (Lane w1144: a
    LocalOutlierFactor's tree, and the NearestNeighbors state of another metric, are built from a slot as from host rows;
    both had their folds gathered on the host.)"""
    return slot[].kind != XNEIGHBORS_KIND_KERNEL_PCA or not (slot[].kp_inverse or slot[].kp_center)


def _rows_kept(kind: Int) -> Bool:
    """The `_rows_fold_kind` kinds whose fitted state reads its fit rows past the fit (THE FITTED-ROWS SLOT)."""
    return kind == XNEIGHBORS_KIND_LOF or kind == XNEIGHBORS_KIND_KERNEL_PCA or _lp_kind(kind)


# Removed (lane vdf-scope-cluster6): `_rows_fold_kp_host` (a KernelPCA fold fit on the eigensolver's
# resident route took its rows on the host) is removed: that entry's kit upload (x_decomp/device.mojo `_up_into`)
# now reads THE FOLD X WORD, so the fold slot serves every KernelPCA route.


def _rows_fold_operation(kind: Int, operation: Int) -> Bool:
    """The operations `_rows_fold_op` serves for a `_rows_fold_kind` kind (every other one refuses a row index
    through the kind's own `_whole`)."""
    if operation == MEMBER_OP_FIT:
        return True
    if kind == XNEIGHBORS_KIND_LOF or kind == XNEIGHBORS_KIND_OCSVM:
        return (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_DECISION
                or operation == MEMBER_OP_SCORE_SAMPLES)
    if _lp_kind(kind):
        return operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
    return operation == MEMBER_OP_TRANSFORM


def _rows_fold_dispatch(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    if slot[].kind == XNEIGHBORS_KIND_LOF:
        if operation == MEMBER_OP_FIT:
            _lof_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _lof_query(slot, call, LOF_RESULT_LABELS, "predict")
        elif operation == MEMBER_OP_DECISION:
            _lof_query(slot, call, LOF_RESULT_DECISION, "decision_function")
        else:
            _lof_query(slot, call, LOF_RESULT_SCORES, "score_samples")
    elif slot[].kind == XNEIGHBORS_KIND_OCSVM:
        if operation == MEMBER_OP_FIT:
            _oc_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _oc_query(slot, call, LOF_RESULT_LABELS, "predict")
        elif operation == MEMBER_OP_DECISION:
            _oc_query(slot, call, LOF_RESULT_DECISION, "decision_function")
        else:
            _oc_query(slot, call, LOF_RESULT_SCORES, "score_samples")
    elif _lp_kind(slot[].kind):
        if operation == MEMBER_OP_FIT:
            _lp_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _lp_predict(slot, call)
        else:
            _lp_proba(slot, call)
    elif slot[].kind == XNEIGHBORS_KIND_IMPUTER:
        if operation == MEMBER_OP_FIT:
            _im_fit(slot, call)
        else:
            _im_transform(slot, call)
    elif operation == MEMBER_OP_FIT:
        _kp_fit(slot, call)
    else:
        _kp_transform(slot, call)


def _rows_fold_op(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """A LocalOutlierFactor or OneClassSVM FIT / PREDICT / DECISION / SCORE_SAMPLES or a KernelPCA FIT / TRANSFORM
    over the rows
    `call.row_index` of the WHOLE host X (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE on a GPU route; the pattern of
    `_nc_fold_op`, lane vdf-scope-cluster5): X found in the caller's scope's x_prep cache, or put ONCE and
    published with the pin (THE PIN RULE), or, outside a scope, put into a slot this call owns; the fold's rows
    taken ON THE DEVICE into a fresh slot (`member_fold_x_open`) and every x_neighbors op of the RUN reads them
    there (THE FOLD X WORD). A FIT then KEEPS that slot as the state's fitted rows (THE FITTED-ROWS SLOT: the
    rows the model reads at every later query stay resident, the scope's X can be released, and nothing points
    into the caller's X: no MEMBER_BORROWS_FIT); a query, and a OneClassSVM fit (its support vectors are gathered
    from the slot into its own words), free it after the call. Same rows in the same order
    as the host gather: the same bytes as the host-index path and the CPU column. A KernelPCA fit on the
    eigensolver's resident route reads the slot through that entry's kit upload (x_decomp/device.mojo
    `_up_into`, lane vdf-scope-cluster6). The call's views are restored and an unkept fold slot freed whether the operation returns or raises."""
    if not _rows_fold_kind(slot[].kind):
        raise Error("TypeError: a " + _name(slot) + " member reads whole host views (no row or column index)")
    var estimator = _name(slot)
    var x = call[].x
    var y = call[].y
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[Int32]()
    var failure = String("")
    var kept = False
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if operation == MEMBER_OP_FIT and _lp_kind(slot[].kind):
            # The class codes: y's rows through the same index (4-byte words, row chunks across the cores).
            _dense(y, MEMBER_I32, "y (class codes)", estimator)
            if y.rows != x.rows or y.cols != 1:
                raise Error("X and y have different numbers of rows")
            host_y = List[Int32](length=max(fold.rows, 1), fill=Int32(0))
            member_fold_take_view(y, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
            call[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1, MEMBER_I32)
        call[].row_index = MemberMatrix()
        _rows_fold_dispatch(slot, call, operation)
        if operation == MEMBER_OP_FIT and (_rows_kept(slot[].kind) or (slot[].kind == XNEIGHBORS_KIND_IMPUTER
                and slot[].rows_addr == fold.word())):
            # THE FITTED-ROWS SLOT: the fold slot becomes the state's (the fit set `rows_addr` to its word).
            slot[].rows_slot = fold.slot
            slot[].rows_store = fold.store
            fold.slot = -1
            kept = True
    except error:
        failure = String(error)
        if operation == MEMBER_OP_FIT and not kept:
            slot[].fitted = False
            slot[].rows_addr = 0
    call[].x = x
    call[].y = y
    call[].row_index = index
    member_fold_x_finish(fold, estimator, failure^)
    _ = host_y^


# ------------------------------------------------------------ LocalOutlierFactor (fit)


def _lof_fit(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var labels = call[].fit_output == MEMBER_OP_PREDICT
    if call[].fit_output != 0 and not labels:
        member_unsupported(estimator, call[].fit_output)
    if labels and slot[].novelty:
        lof_refuse_fit_predict_novelty()
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    lof_check_fit_rows(rows, features)
    if labels:
        # (int64 in host words, int32 in a slot, lane w1149)
        _dense(call[].dst, MEMBER_I64 if call[].dst.data >= 0 else MEMBER_I32, "the label buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != 1:
            raise Error("ValueError: the label buffer holds one label per row of X")
    var k = lof_fit_neighbors(slot[].k, rows)
    # The fit runs into its own buffers and replaces the state only when it succeeds: a refit refused inside the run
    # (its fused finite scan: a NaN or an infinity in X) leaves the last good fit answering, as scikit-learn's
    # validation leaves the previous fit's attributes (box run 0090, parity_a tail row 11: the state was dropped
    # before the run, so a refused refit left "call fit before score_samples"). The same three allocations as before.
    # (lane w1011: a GPU library's tree fit leaves its distances in `dist_slot`, which the state keeps, and makes no
    # host words for them: `_lof_distances_home`; lane w1149: every search's fit, and the densities and the scores of the
    # stages stay in slots beside it until the labels are made: each stage downloaded its answer, which the next uploaded)
    var dist_slot = HandedSlot()
    var density_slot = HandedSlot()
    var score_slot = HandedSlot()
    var dist_word = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if k >= 1 and member_handoff_route(call[].route):
            dist_word = dist_slot.make(call[].route, rows, k)
    var distances = List[Float32](length=0 if dist_word < 0 else rows * k, fill=Float32(0.0))
    var densities = List[Float32](length=rows, fill=Float32(0.0))
    var scores = List[Float32](length=rows, fill=Float32(0.0))
    var request = LofFitRequest(call[].x.data, rows, features, k, slot[].unfused,
        slot[].auto, slot[].contamination)
    request.distances = Int(distances.unsafe_ptr())
    request.densities = Int(densities.unsafe_ptr())
    request.scores = Int(scores.unsafe_ptr())
    if dist_word < 0:
        request.there = True
        request.route = call[].route
        request.distances = dist_word
        request.densities = density_slot.make(call[].route, rows, 1)
        request.scores = score_slot.make(call[].route, rows, 1)
    var driver = XnDriver(call[].route.entry.call)
    var outcome = LofFitOutcome()
    var near = 0
    if slot[].lof_search.algorithm != NEIGHBOR_ALGORITHM_BRUTE and k >= 1:
        # audit w749a: algorithm='kd_tree' / 'ball_tree' RUN THEIR TREE (they were refused; before lane w749 they ran
        # the brute-force search under the tree's name). The rows are tested finite first, so a refused refit still
        # leaves the last good fit answering; then the state's tree is replaced (the state is unfitted until this
        # fit ends: a failure past this line cannot leave the old scores over the new tree), each row's k nearest
        # other rows come from one tree query, and the densities, scores and offset are the fit's own stages
        # (neighbors/lof_run.mojo `lof_fit_given_run`). Once per fit.
        _lof_rows_finite(call, estimator)  # (lane w1144: host rows, or a slot's, tested where they lie)
        var leaf = Int(_lof_opt(call, _LOF_OPTION_LEAF_SIZE, 30.0))
        if leaf < 1:
            raise Error("ValueError: leaf_size must be >= 1, got " + String(leaf))
        slot[].fitted = False
        slot[].lof_search.leaf_size = leaf
        neighbor_tree_build(slot[].lof_search, estimator, slot[].lof_search.algorithm, call[].x.data, rows, features,
                            NEIGHBOR_CODE_EUCLIDEAN, 2.0)
        # lane w997 (OPEN_WORK E2 (1)): on a GPU library THE TREE'S ANSWER STAYS ON THE DEVICE for the stages that
        # read it there: the distances and the row numbers go into two slots OWNED HERE (named again after the
        # stages, so they outlive every read), and the density and score stages are given the slots' words. The
        # distances are also a fitted attribute: the state takes their slot below, for its queries and for the
        # attribute's first read (lane w1011: they were read here at every fit). Before lane w997 both came down, and
        # the stages uploaded the distances twice and the row numbers twice.
        var ids_slot = HandedSlot()
        var ids_word = 0
        var ids = List[Int32]()
        if dist_word < 0:
            ids_word = ids_slot.make(call[].route, rows, k)
            neighbor_tree_knn_others(slot[].lof_search, estimator, call[].x.data, rows, k, dist_word, ids_word)
        else:
            ids = List[Int32](length=rows * k, fill=Int32(0))
            neighbor_tree_knn_others(slot[].lof_search, estimator, call[].x.data, rows, k, request.distances,
                                     Int(ids.unsafe_ptr()))
        outcome = lof_fit_given_run(driver, request, ids^, ids_word, dist_word)
        _ = ids_slot^  # the stages returned: each one's copy out of a slot was waited for inside it
    elif len(slot[].near_words) > 0 and k >= 1:
        # lane w849: another metric's neighbours, then the same stages. A refused refit leaves the last good fit
        _lof_rows_finite(call, estimator)
        near = _near_fit(slot, call, call[].x.data, rows, features)
        try:
            if dist_word < 0:
                var ids_slot = HandedSlot()
                var ids_word = ids_slot.make(call[].route, rows, k)
                _near_self_there(call, near, call[].x.data, rows, features, k, dist_word, ids_word)
                outcome = lof_fit_given_run(driver, request, List[Int32](), ids_word, dist_word)
                _ = ids_slot^  # (as the tree's)
            else:
                var ids = _near_search(call, near, 0, rows, features, k, request.distances)
                outcome = lof_fit_given_run(driver, request, ids^)
        except error:
            _near_free(near)
            raise error^
    else:
        outcome = lof_fit_run(driver, request)
    if outcome.status != 0:
        admitted_finite_refuse(outcome.status, estimator)
    if near != 0:
        _near_free(slot[].near)
        slot[].near = near
    if labels:
        lof_fit_labels_run(driver, request.scores, rows, outcome.offset, call[].dst.data)
    if dist_word < 0:
        # the fitted attributes and the densities the state's queries read: the words the stages downloaded before
        handed_attribute_home(call[].route, request.densities, rows, Int(densities.unsafe_ptr()))
        handed_attribute_home(call[].route, request.scores, rows, Int(scores.unsafe_ptr()))
    _ = density_slot^
    _ = score_slot^
    slot[].fitted = False
    # Borrow the rows (LIFETIME); a copy a previous import or export left is dropped, a resident slot freed.
    _rows_dev_free(slot)
    slot[].fit_rows = List[Float32]()
    slot[].rows_addr = call[].x.data
    _near_dev_free(slot)
    if dist_word < 0:
        # the state is the slot's owner from here; `dist_slot` gives it up (-1: its end frees nothing)
        slot[].near_store = dist_slot.slot.store
        slot[].near_slot = dist_slot.slot.slot
        dist_slot.slot.slot = -1
    _ = dist_slot^  # (a fit that raised above freed it)
    slot[].distances = distances^  # a move keeps each buffer's address (the request's)
    slot[].densities = densities^
    slot[].scores = scores^
    slot[].rows = rows
    slot[].features = features
    slot[].neighbors = k
    slot[].offset = outcome.offset
    slot[].fitted = True


def _lof_query(slot: _SlotPtr, call: _CallPtr, kind: Int, what: String) raises:
    var estimator = _name(slot)
    lof_check_novelty(slot[].novelty, what)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before " + what)
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")
    var rows = call[].x.rows
    # (labels: int64 in host words, int32 in a slot, lane w1132b)
    _dense(call[].dst, (MEMBER_I64 if call[].dst.data >= 0 else MEMBER_I32) if kind == LOF_RESULT_LABELS else MEMBER_F32,
           "the result buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the result buffer holds one value per row of X")
    # (lane w1011: a tree fit's distances are read in the slot they were left in, -(slot + 1) its word)
    var fitted_near = fold_x_word(slot[].near_slot) if slot[].near_slot >= 0 else Int(slot[].distances.unsafe_ptr())
    var request = LofQueryRequest(call[].x.data, slot[].rows_addr, fitted_near,
        Int(slot[].densities.unsafe_ptr()), rows, slot[].rows, slot[].features, slot[].neighbors, slot[].rows,
        slot[].unfused, kind, 0.0 if kind == LOF_RESULT_SCORES else -slot[].offset)
    request.dst = call[].dst.data
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # (lane w1149) the steps between the stages stay on the device: `LofPlan.stay` (they came home, and up again)
        request.there = member_handoff_route(call[].route)
        request.route = call[].route
    if slot[].lof_search.algorithm != NEIGHBOR_ALGORITHM_BRUTE and rows > 0:
        # audit w749a: the query rows' neighbours from the state's tree, then the query's own stages on them
        _lof_tree_queries(slot, call, estimator)
        # lane w997 (OPEN_WORK E2 (1)): on a GPU library the query's neighbours stay on the device, in two slots
        # OWNED HERE until the query's stages have read them (the slots' words in place of the two lists'
        # addresses); nothing of the tree's answer comes to host memory
        var dist_slot = HandedSlot()
        var ids_slot = HandedSlot()
        var dist_word = 0
        var ids_word = 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if member_handoff_route(call[].route):
                dist_word = dist_slot.make(call[].route, rows, slot[].neighbors)
                ids_word = ids_slot.make(call[].route, rows, slot[].neighbors)
        if dist_word < 0:
            neighbor_tree_knn(slot[].lof_search, estimator, call[].x.data, rows, slot[].neighbors, dist_word,
                              ids_word)
            lof_query_given_run(XnDriver(call[].route.entry.call), request, List[Float32](), List[Int32](),
                                dist_word, ids_word)
        else:
            var found = List[Float32](length=rows * slot[].neighbors, fill=Float32(0.0))
            var ids = List[Int32](length=rows * slot[].neighbors, fill=Int32(0))
            neighbor_tree_knn(slot[].lof_search, estimator, call[].x.data, rows, slot[].neighbors,
                              Int(found.unsafe_ptr()), Int(ids.unsafe_ptr()))
            lof_query_given_run(XnDriver(call[].route.entry.call), request, found^, ids^)
        _ = dist_slot^  # the stages returned
        _ = ids_slot^
        return
    if slot[].near != 0 and rows > 0:
        _lof_rows_finite(call, estimator)  # lane w849: another metric's neighbours, then the same stages
        if request.there:
            var dist_slot = HandedSlot()
            var ids_slot = HandedSlot()
            var dist_word = dist_slot.make(call[].route, rows, slot[].neighbors)
            var ids_word = ids_slot.make(call[].route, rows, slot[].neighbors)
            _near_there(call, slot[].near, call[].x.data, rows, slot[].features, slot[].neighbors, dist_word, ids_word)
            lof_query_given_run(XnDriver(call[].route.entry.call), request, List[Float32](), List[Int32](), dist_word,
                                ids_word)
            _ = dist_slot^  # the stages returned
            _ = ids_slot^
            return
        var found = List[Float32](length=rows * slot[].neighbors, fill=Float32(0.0))
        var ids = _near_search(call, slot[].near, call[].x.data, rows, slot[].features, slot[].neighbors,
                               Int(found.unsafe_ptr()))
        lof_query_given_run(XnDriver(call[].route.entry.call), request, found^, ids^)
        return
    var status = lof_query_run(XnDriver(call[].route.entry.call), request)
    admitted_finite_refuse(status, estimator)


#: audit w749a: LocalOutlierFactor.fit's option word (core/schema/xneighbors.json: leaf_size's "fit_option")
comptime _LOF_OPTION_LEAF_SIZE = 0


def _lof_tree_queries(slot: _SlotPtr, call: _CallPtr, estimator: String) raises:
    """THE TREE ROUTE's admission of a query's rows (audit w749a): the state's tree stands (a fit or an import's end
    built it), and the rows are finite: one scan across the host's cores (core/host_finite_scan.mojo, the admission
    scan of every tree), refused in the brute-force search's words. Once per call."""
    if not slot[].lof_search.built:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this " + estimator + " state holds no tree (its fit or its import did not end)")
    _lof_rows_finite(call, estimator)


def _lof_rows_finite(call: _CallPtr, estimator: String) raises:
    """A query's rows tested finite before a search that does not test them (a tree's, another metric's)."""
    if call[].x.data < 0:
        _slot_finite(call, estimator)
        return
    if not host_all_finite_f32(_F32P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols):
        admitted_finite_refuse(1, estimator)


def _slot_finite(call: _CallPtr, estimator: String) raises:
    """A query's rows in a hand-off slot (lane w833: `MemberHanded` in the ABI entry left the slot's word in `x.data`),
    tested finite on the device and refused in the host scan's words. For the kinds whose operations upload X without
    testing it: the tree route's queries and OneClassSVM's. Once per call."""
    if not member_handoff_finite(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols)):
        admitted_finite_refuse(1, estimator)


from core.member_call_words import member_option as _lof_opt


# THE METRIC'S SEARCH (lane w849): LocalOutlierFactor under any metric but the euclidean distance (metric, p,
# metric_params; they were refused). scikit-learn's LocalOutlierFactor is a KNeighborsMixin: its neighbours are
# NearestNeighbors' under the same words. So this state holds a NearestNeighbors state (cluster/neighbors_member.mojo) over
# its fitted rows, its fit and its queries take their distances and row numbers from that state's kneighbors, and the
# densities, scores and offset are the euclidean fit's own stages on them (neighbors/lof_run.mojo `*_given_run`). The
# route's `second` slot is the neighbours provider (cluster/member_route_rows_fam2d.mojo). PhenoGraph's primary_metric
# is served by the same search (`_ph_fit`; cluster/member_route_rows_graph.mojo). NEW words past the first seven:
# [7] the metric code (neighbors.json's), [8] p, [9 ..] metric_params' tail (neighbors/metric_space.mojo THE WORDS).
comptime _LOF_WORDS = 9


def _near_words(mut state: XNeighborsMemberSlot, words: _F64P, count: Int, algorithm: Int):
    """The NearestNeighbors NEW words of this state's metric; none for the euclidean distance, whatever its spelling.
    Once per NEW."""
    var code = Int(words[unsafe_offset=7])
    var tail = count > _LOF_WORDS and words[unsafe_offset=_LOF_WORDS] != 0.0
    if not tail and knn_effective_metric_code(code, words[unsafe_offset=8]) == KNN_DIST_L2_SQRT_EXPANDED:
        return
    # NearestNeighbors' algorithm words: -1 brute force, -3 the KD tree, -4 the ball tree
    var search = -3.0 if algorithm == NEIGHBOR_ALGORITHM_KD_TREE else (
        -4.0 if algorithm == NEIGHBOR_ALGORITHM_BALL_TREE else -1.0)
    state.lof_search.algorithm = NEIGHBOR_ALGORITHM_BRUTE  # the inner state holds the tree
    state.near_words = [2.0, words[unsafe_offset=1], words[unsafe_offset=7], words[unsafe_offset=8], 0.0, 0.0, search, 1.0]
    for i in range(_LOF_WORDS, count):  # small-loop(the metric's own values, once per construction)
        state.near_words.append(words[unsafe_offset=i])


def _near_member(call: _CallPtr, state: Int) -> MemberCall:
    var inner = MemberCall(call[].route, state)
    inner.route.entry = call[].route.second
    return inner^


@always_inline
def _near_ref() -> MemberRef:
    """The NEIGHBORS member entry, with no device-work address: the outer call of this member holds the lock."""
    return MemberRef(EntryRef(neighbors_member_v2, 0), 0)


def _near_free(state: Int):
    """Free a NearestNeighbors state (0: none). Never raises: it runs on refusal paths and at FREE."""
    if state == 0:
        return
    try:
        var inner = MemberCall(DeviceRoute(0), state)
        _ = member_call(_near_ref(), MEMBER_OP_FREE, inner)
    except:
        pass


def _near_fit(slot: _SlotPtr, call: _CallPtr, x: Int, rows: Int, features: Int) raises -> Int:
    """A new NearestNeighbors state of this metric over the `rows` at `x`, borrowed as this state borrows them; `x` a
    slot's word (lane w1144): it keeps a device copy of its own. The caller frees it."""
    var words = slot[].near_words.copy()
    var inner = _near_member(call, 0)
    inner.params = Int(words.unsafe_ptr())
    inner.param_count = len(words)
    _ = member_call(_near_ref(), MEMBER_OP_NEW, inner)
    _ = len(words)  # read through the address above
    try:
        inner.x = member_word_view(x, rows, features)
        var leaf = List[Float64](length=1, fill=_lof_opt(call, _LOF_OPTION_LEAF_SIZE, 30.0))
        inner.flags = MEMBER_FIT_OPTIONS
        inner.params = Int(leaf.unsafe_ptr())
        inner.param_count = 1
        _ = member_call(_near_ref(), MEMBER_OP_FIT, inner)
        _ = len(leaf)
        _ = len(words)  # `inner` was made over its address (the pointer lint names the owner past `inner`'s last use)
    except error:
        _near_free(inner.state)
        raise error^
    return inner.state


def _near_search(call: _CallPtr, state: Int, x: Int, nq: Int, features: Int, k: Int, distances: Int) raises -> List[Int32]:
    """`_near_search_into` with the row numbers returned."""
    var ids = List[Int32](length=nq * k, fill=Int32(0))
    _near_search_into(call, state, x, nq, features, k, distances, Int(ids.unsafe_ptr()))
    return ids^


def _near_search_into(call: _CallPtr, state: Int, x: Int, nq: Int, features: Int, k: Int, distances: Int, ids: Int) raises:
    """kneighbors of `state`: the float32 nq x k distances into `distances`, the int32 row numbers into `ids` (both host
    addresses), nearest first. `x` 0: the fitted rows, each left out of its own neighbours; a slot's word: the hand-off
    rows."""
    var inner = _near_member(call, state)
    var options: List[Float64] = [Float64(k), 1.0]
    var wide = List[Int64](length=nq * k, fill=Int64(0))
    inner.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    inner.block = NB_QUERY_KNEIGHBORS
    inner.params = Int(options.unsafe_ptr())
    inner.param_count = len(options)
    if x != 0:
        inner.x = member_word_view(x, nq, features)
    inner.dst = MemberMatrix(distances, nq, k, MEMBER_F32)
    inner.y = MemberMatrix(Int(wide.unsafe_ptr()), nq, k, MEMBER_I64)
    _ = member_call(_near_ref(), MEMBER_OP_PREDICT, inner)
    _ = len(options)  # read through the address above
    _ = cast_elements(Int(wide.unsafe_ptr()), HP_I64, ids, HP_I32, nq * k)
    _ = len(wide)


def _near_there(call: _CallPtr, state: Int, x: Int, nq: Int, features: Int, k: Int, dist_word: Int, ids_word: Int) raises:
    """`_near_search` of the rows at `x` (an address or a slot's word) with both answers left on the device (lane w1149; that
    member's own form, lane w1132c): the float32 distances in the slot `dist_word` names, the int32 row numbers in
    `ids_word`'s."""
    var inner = _near_member(call, state)
    var options: List[Float64] = [Float64(k), 1.0]
    inner.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    inner.block = NB_QUERY_KNEIGHBORS
    inner.params = Int(options.unsafe_ptr())
    inner.param_count = len(options)
    inner.x = member_word_view(x, nq, features)
    inner.dst = member_word_view(dist_word, nq, k)
    var ids = member_word_view(ids_word, nq, k)
    ids.dtype = MEMBER_I32
    inner.y = ids
    _ = member_call(_near_ref(), MEMBER_OP_PREDICT, inner)
    _ = len(options)  # read through the address above


def _near_self_there(call: _CallPtr, state: Int, x: Int, rows: Int, features: Int, k: Int, dist_word: Int,
                     ids_word: Int) raises:
    """`_near_search` of the fitted rows (`x`: where the fit read them), each left out of its own neighbours, with both
    answers in slots: one neighbour more is asked and the row's own entry dropped on the device (x_neighbors
    `knn_drop_self`, the rule of that member's X=None). The caller has 1 <= k < rows."""
    var wide_dist = HandedSlot()
    var wide_ids = HandedSlot()
    var wide_dist_word = wide_dist.make(call[].route, rows, k + 1)
    var wide_ids_word = wide_ids.make(call[].route, rows, k + 1)
    _near_there(call, state, x, rows, features, k + 1, wide_dist_word, wide_ids_word)
    var a: Array[Int, 4] = [wide_ids_word, wide_dist_word, ids_word, dist_word]
    var p: Array[Int, 2] = [rows, k]
    var f: Array[Float64, 0] = []
    _ = XnDriver(call[].route.entry.call).run("knn_drop_self", a, p, f)
    _ = wide_dist.given()  # (read by the operation above)
    _ = wide_ids.given()


def _near_view(slot: _SlotPtr, call: _CallPtr, block: Int) raises -> MemberMatrix:
    """A block of the NearestNeighbors state, a view of its words."""
    var inner = _near_member(call, slot[].near)
    inner.block = block
    _ = member_call(_near_ref(), MEMBER_OP_EXPORT, inner)
    return inner.dst


def _near_own(slot: _SlotPtr, call: _CallPtr) raises:
    """The NearestNeighbors state copies its borrowed rows with this one (THE LIFETIME RULE)."""
    var inner = _near_member(call, slot[].near)
    inner.flags = MEMBER_EXPORT_OWN
    _ = member_call(_near_ref(), MEMBER_OP_EXPORT, inner)


def _lof_query_rows(slot: _SlotPtr, call: _CallPtr) raises -> Int:
    """The query rows of kneighbors / kneighbors_graph: X's (admitted dense, its width the fit's), or the fitted rows
    when X is not given."""
    if not call[].x.given():
        return slot[].rows
    var estimator = _name(slot)
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")
    return call[].x.rows


def _lof_k(slot: _SlotPtr, call: _CallPtr, nq: Int) raises -> Int:
    """n_neighbors of this call (option word 0; -1: None, the fit's n_neighbors_), checked against the fitted rows
    (one fewer when X is not given: each row is left out of its own neighbours), scikit-learn's words."""
    var given = Int(_lof_opt(call, 0, -1.0))
    var k = slot[].neighbors if given < 0 else given
    # w520-s2-audit: scikit-learn's words (KNeighborsMixin.kneighbors): '>' 0 first, then '<' for X None (each row
    # left out of its own neighbours), '<=' for a given X
    if k < 1:
        raise Error("ValueError: Expected n_neighbors > 0. Got " + String(k))
    # (lane w694) extents, not words: the sizing call carries X's extents only; (lane w696) rows OR columns, so an
    # EMPTY X (0 rows, its columns) is a given X, never the X=None self query
    var self_query = call[].x.rows == 0 and call[].x.cols == 0
    var limit = slot[].rows - 1 if self_query else slot[].rows
    if k > limit:
        raise Error("ValueError: Expected n_neighbors " + (String("<") if self_query else String("<="))
            + " n_samples_fit, but n_neighbors = " + String(k) + ", n_samples_fit = " + String(slot[].rows)
            + ", n_samples = " + String(nq))
    return k


def _lof_search(slot: _SlotPtr, call: _CallPtr, nq: Int, k: Int, distances: Int, ids: Int) raises:
    """ONE BODY with the fit (w520-s2): the LOF plan's own neighbor search (neighbors/lof_plan.mojo `LofPlan.select`,
    then `roots` for the euclidean distances) of the query rows against the fitted rows, nearest first; X not given:
    the fitted rows, each row's own entry left out (the plan's exclude_self, as the fit's). `distances` receives the
    float32 nq x k distances, `ids` the int32 row numbers: two host addresses, or the words of two slots, in which a GPU
    library's search leaves them (lane w1179). Once per call."""
    var estimator = _name(slot)
    var self_query = not call[].x.given()
    var x = slot[].rows_addr if self_query else call[].x.data
    if slot[].lof_search.algorithm != NEIGHBOR_ALGORITHM_BRUTE and nq > 0:
        # audit w749a: kneighbors / kneighbors_graph under a tree word read the state's tree, as the fit did
        if self_query:
            if not slot[].lof_search.built:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this " + estimator + " state holds no tree (its fit or its import did not "
                    + "end)")
            neighbor_tree_knn_others(slot[].lof_search, estimator, x, nq, k, distances, ids)
        else:
            _lof_tree_queries(slot, call, estimator)
            neighbor_tree_knn(slot[].lof_search, estimator, x, nq, k, distances, ids)
        return
    if slot[].near != 0 and nq > 0:
        if not self_query:
            _lof_rows_finite(call, estimator)
        if ids >= 0:
            _near_search_into(call, slot[].near, 0 if self_query else x, nq, slot[].features, k, distances, ids)
        elif self_query:
            _near_self_there(call, slot[].near, x, nq, slot[].features, k, distances, ids)
        else:
            _near_there(call, slot[].near, x, nq, slot[].features, k, distances, ids)
        return
    var plan = LofPlan(nq, slot[].rows, slot[].features, k, self_query, slot[].unfused)
    plan.ids_into(ids)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # (lane w1179) the squared distances stay where `roots` reads them (they came home, and went up again)
        if member_handoff_route(call[].route):
            plan.stay(call[].route)
    var driver = XnDriver(call[].route.entry.call)
    var status = plan.select(driver, x, slot[].rows_addr)
    admitted_finite_refuse(status, estimator)
    plan.roots(driver, distances)


def _lof_kneighbors(slot: _SlotPtr, call: _CallPtr) raises:
    """LocalOutlierFactor.kneighbors(X=None, n_neighbors=None, return_distance=True) (w520-s2; scikit-learn's
    KNeighborsMixin): option words [0] n_neighbors (-1 None), [1] return_distance. `dst` the float32 n_queries x k
    distances (a temporary under return_distance=False when not given), `y` the int64 ids (widened once, host pool). Both
    in hand-off slots (lane w1179; `_both_there`), their words here: the int32 ids are left in `y`'s, which the core widens
    there."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before kneighbors")
    var nq = _lof_query_rows(slot, call)
    var k = _lof_k(slot, call, nq)
    var return_distance = _lof_opt(call, 1, 1.0) != 0.0
    var there = call[].y.data < 0
    if not call[].y.dense_host(MEMBER_I32 if there else MEMBER_I64) or call[].y.rows != nq or call[].y.cols != k:
        raise Error("ValueError: kneighbors writes its indices into the second output, int64 n_queries x n_neighbors ("
            + String(nq) + " x " + String(k) + ")")
    if there and call[].dst.data >= 0:
        raise Error("TypeError: a " + estimator + " member leaves kneighbors' ids in a slot beside the distances in one")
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
    var ids = List[Int32](length=0 if there else max(nq * k, 1), fill=Int32(0))
    _lof_search(slot, call, nq, k, distances, call[].y.data if there else Int(ids.unsafe_ptr()))
    if not there:
        host_widen_index_i64(Int(ids.unsafe_ptr()), call[].y.data, nq * k)
    _ = len(ids)  # written and read through its address above
    _ = len(scratch)  # written through `distances` above


def _lof_kneighbors_graph(slot: _SlotPtr, call: _CallPtr) raises:
    """LocalOutlierFactor.kneighbors_graph(X=None, n_neighbors=None, mode='connectivity') (w520-s2): option words [0]
    n_neighbors (-1 None), [1] mode (0 connectivity, 1 distance). kneighbors' search (`_lof_search`), then THE RESULT
    in LOF_BLOCK_CSR_*: int32 starts i * k (n_queries + 1), int32 fitted-row columns nearest first, float32 1.0 or the
    distance; shape (n_queries, n_samples_fit). One parallel pass over the entries per call. (lane w1179) Of rows that lie
    in a slot, the same search into two slots and the graph left there (cluster/knn_graph_there.mojo)."""
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before kneighbors_graph")
    var nq = _lof_query_rows(slot, call)
    var k = _lof_k(slot, call, nq)
    var distance_mode = _lof_opt(call, 1, 0.0) != 0.0
    var total = nq * k
    if (call[].x.data if call[].x.given() else slot[].rows_addr) < 0 and member_handoff_route(call[].route):
        var graph = KnnGraphThere(call[].route, nq, k)
        _lof_search(slot, call, nq, k, graph.values.word(), graph.columns.word())
        graph.finish(XnDriver(call[].route.entry.call), distance_mode)
        slot[].lof_csr_starts = List[Int32]()
        slot[].lof_csr_cols = List[Int32]()
        slot[].lof_csr_data = List[Float32]()
        slot[].lof_csr_there = knn_graph_kept(graph^)
        slot[].lof_csr_rows = nq
        call[].value = Float64(total)
        return
    var dist = List[Float32](length=max(total, 1), fill=Float32(0.0))
    var ids = List[Int32](length=total, fill=Int32(0))
    _lof_search(slot, call, nq, k, Int(dist.unsafe_ptr()), Int(ids.unsafe_ptr()))
    var starts = List[Int32](length=nq + 1, fill=Int32(0))
    var data = List[Float32](length=max(total, 1), fill=Float32(1.0))
    var sp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(starts.unsafe_ptr()))
    var dp = _F32P(unsafe_from_address=Int(data.unsafe_ptr()))
    var src = _F32P(unsafe_from_address=Int(dist.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(nq, total), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _fill(t: Int) {imm sp, imm dp, imm src, imm nq, imm k, imm chunk, imm distance_mode}:
        var lo = t * chunk
        var hi = min(lo + chunk, nq)
        for i in range(lo, hi):  # member query: this task's query rows
            sp.unsafe_store(i + 1, Int32((i + 1) * k))
            if distance_mode:
                for j in range(k):  # member query: the row's k distances
                    dp.unsafe_store(i * k + j, src.unsafe_load(i * k + j))

    if tasks <= 1:
        _fill(0)
    else:
        host_parallelize(_fill, tasks)
    _ = len(dist)  # read by the fill above
    slot[].lof_csr_starts = starts^
    slot[].lof_csr_cols = ids^
    slot[].lof_csr_data = data^
    slot[].lof_csr_there = KnnGraphKept()
    slot[].lof_csr_rows = nq
    call[].value = Float64(total)


def _lof_own_rows(slot: _SlotPtr, call: _CallPtr, download: Bool) raises:
    """Copy the borrowed fit rows into the slot once (first export). A state whose rows are resident in THE
    FITTED-ROWS SLOT borrows nothing: an export of its rows block (`download`) reads them back once into
    `fit_rows`, and its queries keep reading the slot; MEMBER_EXPORT_OWN has nothing to do."""
    var count = slot[].rows * slot[].features
    if slot[].rows_slot >= 0:
        if download and len(slot[].fit_rows) != count:
            slot[].fit_rows = _rows_dev_download(slot, call, count)
        return
    if slot[].rows_addr == Int(slot[].fit_rows.unsafe_ptr()) and len(slot[].fit_rows) == count:
        return
    var owned = List[Float32](length=count, fill=Float32(0.0))
    unsafe_memcpy(dest=owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].rows_addr), count=count)
    slot[].fit_rows = owned^
    slot[].rows_addr = Int(slot[].fit_rows.unsafe_ptr())
    if slot[].near != 0:
        _near_own(slot, call)


def _lof_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this
    state's next fit, import or free (the borrowed rows are copied here)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This LocalOutlierFactor instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the borrowed fit rows, once; no view is answered.
        _lof_own_rows(slot, call, False)
        return
    var block = call[].block
    # lane w749b: a tree-word state walks its leaf size last (LOF_BLOCK_LEAF_SIZE); one compare otherwise
    var walked = _LOF_BLOCKS + (1 if slot[].lof_search.algorithm != NEIGHBOR_ALGORITHM_BRUTE else 0)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= walked:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocalOutlierFactor member has " + String(walked) + " fitted blocks")
        block = LOF_BLOCK_LEAF_SIZE if block == _LOF_BLOCKS else LOF_BLOCK_ROWS + block
    if block == LOF_BLOCK_LEAF_SIZE:
        call[].dst = MemberMatrix(neighbor_leaf_export(slot[].lof_search), 1, 1, MEMBER_I32)
    elif block == LOF_BLOCK_ROWS:
        _lof_own_rows(slot, call, True)
        call[].dst = MemberMatrix(_rows_view(slot), slot[].rows, slot[].features)
    elif block == LOF_BLOCK_DISTANCES:
        _lof_distances_home(slot)
        call[].dst = MemberMatrix(Int(slot[].distances.unsafe_ptr()), slot[].rows, slot[].neighbors)
    elif block == LOF_BLOCK_DENSITIES:
        call[].dst = MemberMatrix(Int(slot[].densities.unsafe_ptr()), 1, slot[].rows)
    elif block == LOF_BLOCK_SCORES:
        call[].dst = MemberMatrix(Int(slot[].scores.unsafe_ptr()), 1, slot[].rows)
    elif block == LOF_BLOCK_OFFSET:
        slot[].offset_word[0] = slot[].offset
        call[].dst = MemberMatrix(Int(slot[].offset_word.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == LOF_BLOCK_METRIC_PARAMS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2: effective_metric_params_: the empty dict under the euclidean distance (0 x 0), else the
        # NearestNeighbors state's (lane w849)
        call[].dst = _near_view(slot, call, NEIGHBORS_BLOCK_METRIC_PARAMS) if slot[].near != 0 else MemberMatrix(
            0, 0, 0, MEMBER_F64)
    elif block == LOF_BLOCK_EFFECTIVE_METRIC and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = _near_view(slot, call, NEIGHBORS_BLOCK_EFFECTIVE_METRIC) if slot[].near != 0 else MemberMatrix(
            Int(slot[].near_code.unsafe_ptr()), 1, 1, MEMBER_I32)
    elif (block == LOF_BLOCK_CSR_STARTS or block == LOF_BLOCK_CSR_COLS or block == LOF_BLOCK_CSR_DATA) and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2: kneighbors_graph's RESULT, each array 1 x its count
        if slot[].lof_csr_rows < 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocalOutlierFactor member holds no kneighbors_graph result to export")
        if len(slot[].lof_csr_there) > 0 and call[].dst.home != MEMBER_HOME_HANDOFF:
            # (lane w1179) a graph left on the device, asked for as numbers: home once, for its three arrays
            var starts = List[Int32]()
            var columns = List[Int32]()
            var values = List[Float32]()
            slot[].lof_csr_there[0][].home(starts, columns, values)
            slot[].lof_csr_starts = starts^
            slot[].lof_csr_cols = columns^
            slot[].lof_csr_data = values^
            slot[].lof_csr_there = KnnGraphKept()
        var edges = len(slot[].lof_csr_cols)
        if len(slot[].lof_csr_there) > 0:
            call[].dst = slot[].lof_csr_there[0][].view(block - LOF_BLOCK_CSR_STARTS)
        elif block == LOF_BLOCK_CSR_STARTS:
            call[].dst = MemberMatrix(Int(slot[].lof_csr_starts.unsafe_ptr()), 1, slot[].lof_csr_rows + 1, MEMBER_I32)
        elif block == LOF_BLOCK_CSR_COLS:
            call[].dst = MemberMatrix(Int(slot[].lof_csr_cols.unsafe_ptr()), 1, edges, MEMBER_I32)
        else:
            call[].dst = MemberMatrix(Int(slot[].lof_csr_data.unsafe_ptr()), 1, edges)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocalOutlierFactor member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = walked


def _lof_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == LOF_BLOCK_OFFSET:
        _dense(call[].x, MEMBER_F64, "the offset", estimator)
        if count != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocalOutlierFactor offset is one float64 word")
        slot[].fitted = False
        slot[].offset = _F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0]
    elif block >= LOF_BLOCK_ROWS and block <= LOF_BLOCK_SCORES:
        _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        slot[].fitted = False
        var words = List[Float32](length=count, fill=Float32(0.0))
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == LOF_BLOCK_ROWS:
            _rows_dev_free(slot)
            slot[].fit_rows = words^
            slot[].rows_addr = Int(slot[].fit_rows.unsafe_ptr())
            slot[].rows = call[].x.rows
            slot[].features = call[].x.cols
        elif block == LOF_BLOCK_DISTANCES:
            _near_dev_free(slot)
            slot[].distances = words^
            slot[].neighbors = call[].x.cols
        elif block == LOF_BLOCK_DENSITIES:
            slot[].densities = words^
        else:
            slot[].scores = words^
    elif block == LOF_BLOCK_LEAF_SIZE:
        # lane w749b: the leaf size of a tree-word state (the walk's last block); the completing import builds the
        # tree with it
        if not call[].x.dense_host(MEMBER_I32):
            raise Error("TypeError: a LocalOutlierFactor member reads its leaf_size as a dense host int32 view")
        neighbor_leaf_import(slot[].lof_search, estimator, call[].x.data, count)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocalOutlierFactor member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var rows = slot[].rows
    if (rows == 0 or len(slot[].fit_rows) != rows * slot[].features or slot[].neighbors < 1
            or len(slot[].distances) != rows * slot[].neighbors or len(slot[].densities) != rows
            or len(slot[].scores) != rows):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted LocalOutlierFactor state needs its rows, k-distances, densities, "
            + "scores and offset")
    if slot[].lof_search.algorithm != NEIGHBOR_ALGORITHM_BRUTE:
        # audit w749a: an imported state under a tree word gets its tree here, over the imported rows (a fitted
        # state's queries read it), with the leaf size the save walk carried (lane w749b: LOF_BLOCK_LEAF_SIZE; a
        # model saved before that block keeps the state's default, which changes no answer). Once per import.
        neighbor_tree_build(slot[].lof_search, _name(slot), slot[].lof_search.algorithm, slot[].rows_addr, rows,
                            slot[].features, NEIGHBOR_CODE_EUCLIDEAN, 2.0)
    if len(slot[].near_words) > 0:
        var near = _near_fit(slot, call, slot[].rows_addr, rows, slot[].features)
        _near_free(slot[].near)
        slot[].near = near
    slot[].fitted = True


# ------------------------------------------------------------ OneClassSVM


def _oc_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`OneClassSVM.fit` (bindings/svc_ocsvm_native_door.mojo `_ocsvm_fit`):
    the request the door's UNPACK builds, `oc_fit_run`, the support prefix
    and the support vectors gathered from X, in the door's order."""
    var estimator = _name(slot)
    _whole(call, estimator)
    var weighted = call[].weights.rows > 0
    if weighted and not slot[].oc_weighted:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var labels = call[].fit_output == MEMBER_OP_PREDICT
    if call[].fit_output != 0 and not labels:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    if weighted:
        # NEW word [12] (the public door's weighted fit): the admitted float32
        # weights, one per row of X (`oc_fit_unpack` refused a mismatch first).
        _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
        if call[].weights.rows * call[].weights.cols != rows:
            raise Error("sample_weight and X have different numbers of samples")
    if labels:
        # (int64 in host words, int32 in a slot, lane w1149: `_oc_query` below writes either)
        _dense(call[].dst, MEMBER_I64 if call[].dst.data >= 0 else MEMBER_I32, "the label buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != 1:
            raise Error("ValueError: the label buffer holds one label per row of X")
    var precomputed = slot[].oc_precomputed
    if precomputed and rows != features:
        # `oc_fit_unpack`'s words, after X's admission.
        raise Error("Precomputed matrix must be a square matrix.")
    var request = OcFitRequest()
    request.x = call[].x.data
    request.rows = rows
    request.features = features
    request.precomputed = precomputed
    request.nu = slot[].oc_nu
    request.degree = slot[].oc_degree
    request.coef0 = slot[].oc_coef0
    if slot[].oc_gamma_mode == OC_GAMMA_SCALE:
        request.gamma_scale = True  # 1 / (features * variance of X), read by RUN
    elif slot[].oc_gamma_mode == OC_GAMMA_AUTO:
        request.gamma = 1.0 / Float64(features)
    else:
        request.gamma = slot[].oc_gamma_given
    request.cap = slot[].oc_cap
    request.tol = slot[].oc_tol
    request.kernel = slot[].oc_kernel
    request.solve = slot[].oc_solve
    request.resident_fast = slot[].oc_fast
    if weighted:
        request.weighted = True
        request.weights = call[].weights.data
    var driver = XnDriver(call[].route.entry.call)
    var resident = Optional[OcResidentDriver]()
    if slot[].oc_solve == OC_SOLVE_RESIDENT:
        # Only a `fast` GPU library fills `second` for this kind (cluster/member_route_rows_fam2d.mojo `_device_slots`): a
        # state made from raw NEW words that name this solve reaches here on every other library.
        if not call[].route.has_second:
            raise Error("mojolearn: internal error (please report it): a OneClassSVM member's resident solve needs the route's second entry")
        resident = Optional(OcResidentDriver(call[].route.second.call))
    slot[].fitted = False
    var run = oc_fit_run(driver, resident, request)
    var supports = run.state.supports
    # Unweighted: the support is the solve's compacted prefix (the door's
    # `svc_prefix`); the vectors are those rows of X (`oc_take_rows_into`).
    slot[].oc_support = List[Int32](length=supports, fill=Int32(0))
    slot[].oc_dual = List[Float32](length=supports, fill=Float32(0.0))
    if supports > 0:
        if run.weights.selected:
            # A weighted fit that dropped rows (bindings/svc_ocsvm_boundary_pack.mojo
            # `oc_fit_outputs`): the prefix mapped through the kept rows by the
            # labels gather (int32), on the labels image the caller put in
            # route.third (the estimator's labels scope), else the host kernels
            # (a CPU labels scope), as the door's `labels_gather`.
            var gather = LabelsGatherRequest(Int(run.weights.rows.unsafe_ptr()),
                Int(run.state.support_rows.unsafe_ptr()), Int(slot[].oc_support.unsafe_ptr()), run.weights.count,
                supports)
            if call[].route.has_third:
                LabelsNativeDriver(call[].route.third.call).gather(0, gather)
            else:
                LabelsHostKernels.gather(0, gather)
        else:
            unsafe_memcpy(dest=slot[].oc_support.unsafe_ptr(), src=run.state.support_rows.unsafe_ptr(),
                count=supports)
        unsafe_memcpy(dest=slot[].oc_dual.unsafe_ptr(), src=run.state.support_values.unsafe_ptr(), count=supports)
    # A precomputed kernel keeps no support vectors (the door's PACK: supports x 0).
    var width = 0 if precomputed else features
    slot[].oc_vectors = List[Float32](length=supports * width, fill=Float32(0.0))
    if not precomputed:
        oc_take_rows_into(driver, call[].x.data, rows, features, Int(slot[].oc_support.unsafe_ptr()), supports,
            Int(slot[].oc_vectors.unsafe_ptr()))
    slot[].oc_gamma = run.gamma
    slot[].oc_rho = run.rho
    slot[].oc_iterations = Int(run.state.iterations[0])
    _ = run^
    slot[].rows = rows
    slot[].features = features
    slot[].fitted = True
    if labels:
        # fit_predict: the door's fit, then its predict on the same rows.
        _oc_query(slot, call, LOF_RESULT_LABELS, "predict")


def _oc_query(slot: _SlotPtr, call: _CallPtr, result: Int, what: String) raises:
    """score_samples / decision_function / predict, the request as the door's
    `oc_query_unpack` builds it (labels: predict; offset: decision and
    predict) and its RUN (`oc_query_run`, `oc_decision_run`,
    `oc_labels_run`). `result` is the LOF result word of the same meaning."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before " + what)
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")
    var rows = call[].x.rows
    var labels = result == LOF_RESULT_LABELS
    var offset = result != LOF_RESULT_SCORES
    # (labels: int64 in host words, int32 in a slot, lane w1132b)
    _dense(call[].dst, (MEMBER_I64 if call[].dst.data >= 0 else MEMBER_I32) if labels else MEMBER_F32, "the result buffer",
           estimator)
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the result buffer holds one value per row of X")
    var supports = len(slot[].oc_dual)
    var request = OcQueryRequest()
    request.rows = rows
    request.supports = supports
    request.kernel = slot[].oc_kernel
    request.degree = slot[].oc_degree
    request.gamma = slot[].oc_gamma
    request.coef0 = slot[].oc_coef0
    request.features = call[].x.cols
    request.query = call[].x.data
    request.references = Int(slot[].oc_vectors.unsafe_ptr())
    request.coefficients = Int(slot[].oc_dual.unsafe_ptr())
    if slot[].oc_precomputed:
        # `oc_query_unpack`'s precomputed path: the support columns of X.
        request.path = OC_QUERY_GRAM_PRECOMPUTED
        request.support = Int(slot[].oc_support.unsafe_ptr())
        request.support_count = len(slot[].oc_support)
    elif supports > 0 and rows > 0:
        request.path = OC_QUERY_KERNEL_PRODUCT
        if labels and slot[].oc_labels:
            request.offset = slot[].oc_rho
            request.path = OC_QUERY_FUSED_LABELS
    else:
        request.path = OC_QUERY_GRAM_KERNEL
        request.reference_rows = supports
    if offset and request.path != OC_QUERY_FUSED_LABELS:
        request.offset = slot[].oc_rho
    # the steps between the operations: the kernel matrix before the product, the scores before the offset, the decision
    # before its sign. (lane w1144) Of rows in a slot answered into one they stay in slots of this call's own
    var gram = HandedSlot()
    var scores = HandedSlot()
    var decision = HandedSlot()
    var product = request.path == OC_QUERY_KERNEL_PRODUCT
    if request.path != OC_QUERY_FUSED_LABELS and (offset or not product):
        if call[].x.data < 0 and call[].dst.data < 0:
            if not product:
                _ = gram.make(call[].route, rows, max(supports, 1))
            if offset:
                _ = scores.make(call[].route, rows, 1)
            if labels:
                _ = decision.make(call[].route, rows, 1)
        else:
            call[].came_home()
    var driver = XnDriver(call[].route.entry.call)
    if labels:
        oc_labels_run(driver, request, call[].dst.data, gram.word(), scores.word(), decision.word())
    elif offset:
        oc_decision_run(driver, request, call[].dst.data, gram.word(), scores.word())
    else:
        oc_query_run(driver, request, call[].dst.data, gram.word())
    _ = gram.given()  # (each slot is read by the operations above: `HandedSlot` frees it when this value ends)
    _ = scores.given()
    _ = decision.given()


def _oc_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this
    state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This OneClassSVM instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _OC_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a OneClassSVM member has four fitted blocks")
        block = OC_BLOCK_VECTORS + block
    var supports = len(slot[].oc_dual)
    if block == OC_BLOCK_VECTORS:
        call[].dst = MemberMatrix(Int(slot[].oc_vectors.unsafe_ptr()), supports,
            0 if slot[].oc_precomputed else slot[].features)
    elif block == OC_BLOCK_DUAL:
        call[].dst = MemberMatrix(Int(slot[].oc_dual.unsafe_ptr()), 1, supports)
    elif block == OC_BLOCK_SUPPORT:
        call[].dst = MemberMatrix(Int(slot[].oc_support.unsafe_ptr()), 1, supports, MEMBER_I32)
    elif block == OC_BLOCK_SCALARS:
        slot[].oc_scalars[0] = slot[].oc_gamma
        slot[].oc_scalars[1] = slot[].oc_rho
        slot[].oc_scalars[2] = Float64(slot[].oc_iterations)
        slot[].oc_scalars[3] = Float64(slot[].features)
        slot[].oc_scalars[4] = Float64(slot[].rows)  # lane w723a: the fit's row count, so shape_fit_ is saved
        call[].dst = MemberMatrix(Int(slot[].oc_scalars.unsafe_ptr()), 1, 5, MEMBER_F64)
    elif block == OC_BLOCK_COEF and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2: coef_ of kernel='linear' (code 0), dual_coef_ @ support_vectors_: per feature a float64 sum of pinned
        # products over the supports in index order, rounded once to float32, so every column writes the same words.
        # Into the slot's scalar-free scratch `oc_coef` (one allocation per read); the read is no fit's or row's path
        if slot[].oc_kernel != 0 or slot[].oc_precomputed:
            raise Error("AttributeError: coef_ is only available when using a linear kernel")
        var d = slot[].features
        slot[].oc_coef = List[Float32](length=max(d, 1), fill=Float32(0.0))
        # w520-s2-audit: the features are independent sums: split across the host's cores (each feature's sum stays in
        # index order, so the words are the same on every column and at every task count)
        var coef_ptr = _F32P(unsafe_from_address=Int(slot[].oc_coef.unsafe_ptr()))
        var dual_ptr = _F32P(unsafe_from_address=Int(slot[].oc_dual.unsafe_ptr()))
        var sv_ptr = _F32P(unsafe_from_address=Int(slot[].oc_vectors.unsafe_ptr()))
        var n_sv = supports
        var tasks = max(host_predict_task_count_work(d, d * max(n_sv, 1)), 1)
        var chunk = host_predict_chunk(d, tasks)

        def _coef_task(t: Int) {imm coef_ptr, imm dual_ptr, imm sv_ptr, imm n_sv, imm d, imm chunk}:
            var lo = t * chunk
            var hi = min(lo + chunk, d)
            for j in range(lo, hi):  # attribute read: this task's features
                var s = Float64(0.0)
                for i in range(n_sv):  # attribute read: the support vectors, in index order
                    s = s + identical_mul64(Float64(dual_ptr.unsafe_load(i)), Float64(sv_ptr.unsafe_load(i * d + j)))
                coef_ptr.unsafe_store(j, Float32(s))

        if tasks <= 1:
            _coef_task(0)
        else:
            host_parallelize(_coef_task, tasks)
        call[].dst = MemberMatrix(Int(slot[].oc_coef.unsafe_ptr()), 1, d)
    elif block == OC_BLOCK_SHAPE_FIT and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2: shape_fit_, the fit's rows and features
        if slot[].rows <= 0:
            raise Error("AttributeError: 'OneClassSVM' object has no attribute 'shape_fit_'")
        slot[].oc_shape[0] = Int64(slot[].rows)
        slot[].oc_shape[1] = Int64(slot[].features)
        call[].dst = MemberMatrix(Int(slot[].oc_shape.unsafe_ptr()), 1, 2, MEMBER_I64)
    elif block == OC_BLOCK_FIT_STATUS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane w530-t11: fit_status_, 1 when the solve stopped at its iteration cap
        slot[].oc_scalars[5] = 1.0 if (slot[].oc_cap > 0 and slot[].oc_iterations >= slot[].oc_cap) else 0.0
        call[].dst = MemberMatrix(Int(slot[].oc_scalars.unsafe_ptr()) + 40, 1, 1, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a OneClassSVM member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _OC_BLOCKS


def _oc_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == OC_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the scalars (gamma, offset, n_iter, features, rows)", estimator)
        if count != 5:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a OneClassSVM member's scalars are five float64 words")
        slot[].fitted = False
        var words = _F64P(unsafe_from_address=call[].x.data)
        slot[].oc_gamma = words[unsafe_offset=0]
        slot[].oc_rho = words[unsafe_offset=1]
        slot[].oc_iterations = Int(words[unsafe_offset=2])
        slot[].features = Int(words[unsafe_offset=3])
        slot[].rows = Int(words[unsafe_offset=4])
    elif block == OC_BLOCK_SUPPORT:
        _dense(call[].x, MEMBER_I32, "the support indices", estimator)
        slot[].fitted = False
        slot[].oc_support = List[Int32](length=count, fill=Int32(0))
        if count > 0:
            unsafe_memcpy(dest=slot[].oc_support.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data),
                count=count)
    elif block == OC_BLOCK_VECTORS or block == OC_BLOCK_DUAL:
        _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        slot[].fitted = False
        var words = List[Float32](length=count, fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == OC_BLOCK_VECTORS:
            slot[].oc_vectors = words^
        else:
            slot[].oc_dual = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a OneClassSVM member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var supports = len(slot[].oc_dual)
    var width = 0 if slot[].oc_precomputed else slot[].features
    if (slot[].features < 1 or len(slot[].oc_support) != supports or len(slot[].oc_vectors) != supports * width):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted OneClassSVM state needs its support vectors, dual coefficients, "
            + "support indices and scalars")
    slot[].fitted = True


# ------------------------------------------------------------ KernelPCA


# `_f32_scalar` (a copy of x_decomp/kpca_run.mojo's) is gone: imported from there (lane typed-core-L1 wave 2).


def _kp_neighbor(call: _CallPtr) -> KPCANeighborDriver:
    return KPCANeighborDriver(XnDriver(call[].route.entry.call))


# ------------------------------------------------------------ KernelCenterer (lane w550-a1)


def _kc_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`KernelCenterer.fit` (scikit-learn 1.9.1 sklearn/preprocessing/_data.py): a square kernel K (n x n), its column
    means K_fit_rows_ and their mean K_fit_all_ (`kpca_fit_means`, the body of KernelPCA's fit centering, on the route's
    x_neighbors ops and reduction). No eigensolve, no rows kept. fit_transform: then `_kc_transform` of the same K
    (scikit-learn's TransformerMixin: fit(K).transform(K), whose row means are K's own)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var transformed = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not transformed:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, MEMBER_F32, "K", estimator)
    var rows = call[].x.rows
    if rows != call[].x.cols:
        raise Error("ValueError: Kernel matrix must be a square matrix. Input is a " + String(rows) + "x"
            + String(call[].x.cols) + " matrix.")
    slot[].fitted = False
    slot[].kp_columns = List[Float32](length=max(rows, 1), fill=Float32(0.0))
    slot[].kp_total = List[Float32](length=1, fill=Float32(0.0))
    if rows > 0:
        kpca_fit_means(_kp_neighbor(call), call[].route.third.call, call[].x.data, Int(slot[].kp_columns.unsafe_ptr()),
            Int(slot[].kp_total.unsafe_ptr()), rows)
    _rows_dev_free(slot)
    slot[].fit_rows = List[Float32]()
    slot[].rows_addr = 0
    slot[].rows = rows
    slot[].features = rows
    slot[].kp_kept = rows
    slot[].fitted = True
    if transformed:
        _kc_transform(slot, call)


def _kc_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """`KernelCenterer.transform`: K (m x n_fit) centered as scikit-learn centers it, K - K_fit_rows_ - K_pred_cols +
    K_fit_all_ with K_pred_cols the row sums over n_fit (`kpca_center_query`, the body of KernelPCA's centered query),
    written straight into dst (no scratch copy)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This KernelCenterer instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "K", estimator)
    var n = slot[].rows
    if call[].x.cols != n:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but KernelCenterer is expecting "
            + String(n) + " features as input.")
    var rows = call[].x.rows
    _dense(call[].dst, MEMBER_F32, "the transform buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != n:
        raise Error("ValueError: the transform buffer holds " + String(n) + " values per row of K")
    if rows * n == 0:
        return
    kpca_center_query(_kp_neighbor(call), call[].x.data, Int(slot[].kp_columns.unsafe_ptr()),
        Int(slot[].kp_total.unsafe_ptr()), call[].dst.data, rows, n)


#: KernelPCA's FIT option words (lane w749a; core/schema/xneighbors.json "pack": {"fit_option": 0 .. 3}):
#: iterated_power (-1 'auto') and random_state's low 32 bits (0 for None: an unseeded fit is fixed); tol and max_iter
#: (0 for None) of the Lanczos iteration
comptime _KP_OPTION_ITERATED_POWER = 0
comptime _KP_OPTION_SEED = 1
comptime _KP_OPTION_TOL = 2
comptime _KP_OPTION_MAX_ITER = 3


def _kp_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`KernelPCA.fit` (bindings/kpca_native_door.mojo `kpca_fit`): the
    dense prepare (unless the resident route), the eigensolve, the kept
    eigenpairs, in the door's order. fit_transform: the door's unscaled
    alpha step into `dst`."""
    if slot[].kp_center:
        _kc_fit(slot, call)  # lane w550-a1: KernelCenterer, kind 3's thirteen-word form
        return
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var transformed = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not transformed:
        member_unsupported(estimator, call[].fit_output)
    if slot[].kp_inverse and slot[].kp_kernel == KPCA_PRECOMPUTED:
        # scikit-learn's KernelPCA.fit, after its parameter check and before X's (lane w7-core)
        raise Error("ValueError: Cannot fit_inverse_transform with a precomputed kernel.")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    # `kpca_fit`'s RUN, after X's admission and before its route (lane mf-nbr6)
    kpca_check_precomputed_fit(slot[].kp_kernel == KPCA_PRECOMPUTED, rows, features)
    var gamma = kpca_gamma(slot[].kp_gamma_given, slot[].kp_gamma_value, features)  # RUN, as the door
    var near = _kp_neighbor(call)
    var decomp = KPCANativeDriver(call[].route.second.call)
    var reduction = call[].route.third.call
    var route = KPCAFitRoute(rows, slot[].kp_requested, slot[].kp_kernel, slot[].kp_auto, slot[].kp_resident)
    # tol and max_iter are the Lanczos iteration's. Where 'auto' picks it and one of them is stated, the fit is the
    # named one ('arpack'), which reads them and raises when it does not converge, as scikit-learn's 'auto' does; with
    # neither stated 'auto' is the request it was. Read once a fit.
    var solver = slot[].kp_solver
    var tol = _lof_opt(call, _KP_OPTION_TOL, 0.0)
    var max_iter = Int(_lof_opt(call, _KP_OPTION_MAX_ITER, 0.0))
    if route.lanczos and (tol > 0.0 or max_iter > 0):
        solver = KPCA_SOLVER_ARPACK
        route.resident = False
    slot[].fitted = False
    slot[].kp_alphas_ready = False
    slot[].kp_dual = List[Float32]()
    slot[].kp_transformed = List[Float32]()
    # The fitted column means and total (the door's `_fit_cols`, `_fit_all`).
    slot[].kp_columns = List[Float32](length=max(rows, 1), fill=Float32(0.0))
    slot[].kp_total = List[Float32](length=1, fill=Float32(0.0))
    var prepared: Optional[KPCADenseFit] = None
    var centered = Int(slot[].kp_columns.unsafe_ptr())  # the door's unread resident-route dummy
    if not route.resident:
        var options = KPCAKernelOptions(slot[].kp_kernel, slot[].kp_degree, gamma, _f32_scalar(slot[].kp_coef0))
        var prepare = KPCAFitPrepareRequest(call[].x.data, Int(slot[].kp_columns.unsafe_ptr()),
            Int(slot[].kp_total.unsafe_ptr()), rows, features, options^)
        prepared = Optional[KPCADenseFit](KPCADenseFit(near, reduction, prepare))
        centered = prepared.value().address()
    var room = KPCAEigenRoom(rows, route.room)
    var kept: Int
    # lane w749a (AGENTS.md part 2 "A name runs what it names"): eigen_solver='arpack' and 'randomized' run their own
    # bodies on the eigensolver image (KPCA_EIGEN_SOLVER, x_decomp/kpca_owner.mojo `kpca_eig_solver_run`), over the
    # centered kernel the dense prepare above made (a named solver is never the resident route). 'arpack' with
    # n_components None or not below n_samples is the dense eigensolver, as SciPy's eigsh answers a dense matrix with
    # k >= n (the schema's doc says so). iterated_power and random_state are the FIT option words 0 and 1, read here
    # once a fit; 'auto' and 'dense' take the request below, unchanged.
    var arpack = solver == KPCA_SOLVER_ARPACK and slot[].kp_requested > 0 and slot[].kp_requested < rows
    if arpack or solver == KPCA_SOLVER_RANDOMIZED:
        var named = KPCASolverRequest(centered, room.values_address(), room.vectors_address(), rows,
            slot[].kp_requested, solver, Int(_lof_opt(call, _KP_OPTION_ITERATED_POWER, -1.0)),
            Int(_lof_opt(call, _KP_OPTION_SEED, 0.0)), slot[].kp_remove_zero, max_iter, tol)
        kept = decomp.eigen_solver(named)
    else:
        var request = KPCAEigenRequest(centered, call[].x.data, room.values_address(), room.vectors_address(),
            Int(slot[].kp_columns.unsafe_ptr()), Int(slot[].kp_total.unsafe_ptr()), route.resident, rows, features,
            slot[].kp_requested, route.lanczos, slot[].kp_remove_zero, gamma)
        kept = decomp.eigen(request)
    _ = prepared^
    slot[].kp_values = List[Float32](length=kept, fill=Float32(0.0))
    slot[].kp_vectors = List[Float32](length=rows * kept, fill=Float32(0.0))
    if kept:
        unsafe_memcpy(dest=slot[].kp_values.unsafe_ptr(), src=room.values.unsafe_ptr(), count=kept)
        unsafe_memcpy(dest=slot[].kp_vectors.unsafe_ptr(), src=room.vectors.unsafe_ptr(), count=rows * kept)
    _ = room^
    # Borrow the rows as the fitted X (LIFETIME); a copy a previous import or export left is dropped, a
    # resident slot freed.
    _rows_dev_free(slot)
    slot[].fit_rows = List[Float32]()
    slot[].rows_addr = call[].x.data
    slot[].rows = rows
    slot[].features = features
    slot[].kp_gamma = gamma
    slot[].kp_kept = kept
    if slot[].kp_inverse:
        _kp_fit_inverse(slot, call, near)  # before the state is fitted: a refusal there leaves it unfitted
    slot[].fitted = True
    if transformed:
        _dense(call[].dst, MEMBER_F32, "the transform buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != kept:
            raise Error("ValueError: the transform buffer holds " + String(kept) + " components per row of X")
        if slot[].kp_inverse:
            # fit_transform's result IS X_transformed_fit_ (the same unscaled alphas): copied, not computed twice
            if call[].dst.data < 0:  # (a hand-off slot's word, audit w1042a: the host words go up once, counted)
                member_handoff_write_list(call[].route, member_word_view(call[].dst.data, rows, kept),
                                          slot[].kp_transformed)
            elif rows * kept > 0:
                unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
                    src=slot[].kp_transformed.unsafe_ptr(), count=rows * kept)
        else:
            _kp_fit_alphas(slot, near, call[].dst.data)


def _kp_km_kernel(slot: _SlotPtr) -> KmKernel:
    """The fitted kernel in the kernel methods provider's words (the `_KP_KM_SHIFT_FROM` note): the code, degree, the
    gamma the fit used (scikit-learn's gamma_, as float32 as the KernelPCA kernels read it) and coef0."""
    var code = slot[].kp_kernel
    if code >= _KP_KM_SHIFT_FROM:
        code += 1
    return KmKernel(code, slot[].kp_degree, slot[].kp_gamma, slot[].kp_coef0)


def _kp_chi2_refuse(slot: _SlotPtr, address: Int, count: Int) raises:
    """scikit-learn's chi2 kernels refuse negative input (its `_fit_inverse_transform` / `inverse_transform` run them
    on the transformed rows): the provider's words, a parallel host minimum, chi2 kernels only (KernelRidge's rule)."""
    if (slot[].kp_kernel == 6 or slot[].kp_kernel == 7) and count > 0:
        km_check_nonnegative(Float64(family_min_f32(_F32P(unsafe_from_address=address), count)), "KernelPCA")


def _kp_fit_inverse(slot: _SlotPtr, call: _CallPtr, near: KPCANeighborDriver) raises:
    """scikit-learn's `KernelPCA._fit_inverse_transform` (lane w7-core): X_transformed_fit_ = eigenvectors_ *
    sqrt(eigenvalues_) (fit_transform's unscaled alphas, `_kp_fit_alphas`), then the kernel ridge of X on it with
    `alpha`: dual_coef_ = solve(K(X_t, X_t) + alpha I, X). That ridge IS KernelRidge's fit (the same kernel, ridge and
    solve), so it runs as the kernel methods provider's KernelRidge fit on the route's fourth slot (host or device
    column, the provider's own parallel kernels; no second kernel matrix or solve is written). Once per fit."""
    var rows = slot[].rows
    var kept = slot[].kp_kept
    var features = slot[].features
    slot[].kp_transformed = List[Float32](length=max(rows * kept, 1), fill=Float32(0.0))
    if kept > 0:
        _kp_fit_alphas(slot, near, Int(slot[].kp_transformed.unsafe_ptr()))
    _kp_chi2_refuse(slot, Int(slot[].kp_transformed.unsafe_ptr()), rows * kept)
    slot[].kp_dual = List[Float32](length=max(rows * features, 1), fill=Float32(0.0))
    var scalars = List[Float64](length=3, fill=0.0)
    # ORDER MATCHES kernel_methods/native_call_run.mojo `km_krr_fit_call`: x (the transformed rows), y (X, the
    # caller's fit rows, read during this call), dual_out, scalars_out; n, d (kept), t (features), kernel, alpha. Rows in
    # a hand-off slot are the targets where they lie: the pointer form reads a slot's word (kernel_methods/estimator.mojo)
    var fit = km_krr_fit_call(call[].x.data < 0, Int(slot[].kp_transformed.unsafe_ptr()), call[].x.data,
        Int(slot[].kp_dual.unsafe_ptr()), Int(scalars.unsafe_ptr()), rows, kept, features, _kp_km_kernel(slot),
        slot[].kp_ridge)
    slot[].kp_info = native_descriptor_leased_call(call[].route.fourth.call, 0, fit.operation, fit.a, fit.p, fit.f)
    _ = scalars^
    if slot[].kp_info != 0:
        # (KernelRidge takes the least-squares solution here, as scikit-learn's does; its KernelPCA solves and raises)
        raise Error("LinAlgError: KernelPCA: the kernel matrix of the transformed rows plus alpha on its diagonal is not "
            + "positive definite (its leading minor of order " + String(slot[].kp_info) + "); raise alpha")


def _kp_inverse(slot: _SlotPtr, call: _CallPtr) raises:
    """`KernelPCA.inverse_transform` (lane w7-core): scikit-learn's K(X, X_transformed_fit_) @ dual_coef_, which is
    KernelRidge's predict of the fitted pre-image map: the provider's predict on the route's fourth slot over the
    state's own words (read only: concurrent calls share nothing mutable). The provider uploads the fitted words per
    call on a device column (a resident copy, as KernelRidge's member keeps one, is a later optimization of this new
    method, not a cost added to an existing path)."""
    var estimator = _name(slot)
    if slot[].kp_center:
        member_unsupported(estimator, MEMBER_OP_INVERSE_TRANSFORM)  # lane w550-a1: KernelCenterer has no inverse
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before inverse_transform")
    if not slot[].kp_inverse:
        raise Error("NotFittedError: The fit_inverse_transform parameter was not set to True when instantiating and "
            + "hence the inverse transform is not available.")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var kept = slot[].kp_kept
    var features = slot[].features
    if call[].x.cols != kept:
        # scikit-learn's pairwise check of K(X, X_transformed_fit_)
        raise Error("ValueError: Incompatible dimension for X and Y matrices: X.shape[1] == " + String(call[].x.cols)
            + " while Y.shape[1] == " + String(kept))
    _dense(call[].dst, MEMBER_F32, "the inverse_transform buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != features:
        raise Error("ValueError: the inverse_transform buffer holds " + String(features) + " features per row of X")
    if rows == 0:
        return
    _kp_chi2_refuse(slot, call[].x.data, rows * kept)
    # ORDER MATCHES `km_krr_predict_call`: n, d (kept), t (features), kernel, alpha, info, q; then x_fit (the
    # transformed rows), dual, x_new, out
    var predict = km_krr_predict_call(KM_OP_KRR_PREDICT, slot[].rows, kept, features, _kp_km_kernel(slot),
        slot[].kp_ridge, slot[].kp_info, rows)
    predict.address(Int(slot[].kp_transformed.unsafe_ptr()))
    predict.address(Int(slot[].kp_dual.unsafe_ptr()))
    predict.address(call[].x.data)
    predict.address(call[].dst.data)
    _ = native_descriptor_leased_call(call[].route.fourth.call, 0, predict.operation, predict.a, predict.p, predict.f)


def _kp_fit_alphas(slot: _SlotPtr, near: KPCANeighborDriver, dst: Int) raises:
    """fit_transform's result: the fitted rows' unscaled alphas into `dst` (fitted rows x kept), the old door's
    `kpca_fit_transform` alpha step (`kpca_run_alpha(..., scale=False)`). The one body of the FIT
    `fit_output = MEMBER_OP_TRANSFORM` result and of X_transformed_fit_."""
    near.alpha(KPCAAlphaRequest(Int(slot[].kp_vectors.unsafe_ptr()), Int(slot[].kp_values.unsafe_ptr()),
        dst, slot[].rows, slot[].kp_kept, False))


def _kp_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """`KernelPCA.transform` (`kpca_transform`): the scaled alphas (computed
    once per fitted state), then the fused query, or the centered query and
    its finish (an empty query or no components)."""
    if slot[].kp_center:
        _kc_transform(slot, call)  # lane w550-a1: KernelCenterer
        return
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before transform")
    _whole(call, estimator)
    var count = slot[].kp_kept
    _dense(call[].x, MEMBER_F32, "X", estimator)
    # `kpca_transform`'s RUN: a precomputed query holds one column per fitted row, else the fitted width
    var precomputed = slot[].kp_kernel == KPCA_PRECOMPUTED
    kpca_check_precomputed_query(precomputed, call[].x.cols, slot[].rows)
    kpca_check_query_features(precomputed, call[].x.cols, slot[].features)
    var rows = call[].x.rows
    _dense(call[].dst, MEMBER_F32, "the transform buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != count:
        raise Error("ValueError: the transform buffer holds " + String(count) + " components per row of X")
    var near = _kp_neighbor(call)
    # lane leftovers-a (concurrency latent item): the ready byte read with ACQUIRE (stored with RELEASE below), so
    # a query that sees it True never reads the list's words before they were swapped in
    var ready_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].kp_alphas_ready)))
    if Atomic.load[ordering=Ordering.ACQUIRE](ready_at) == UInt8(0):
        # THE FIRST QUERY'S CACHE (wave 7 round 3, lane R3-DEC):
        # computed into this call's own words, then kept under the store's lock, first keep wins. Two first
        # transforms of one state (a meta path's queries run at once) each assigned the list
        # here, so the second freed the words the first was writing and reading.
        var built = List[Float32](length=max(slot[].rows * count, 1), fill=Float32(0.0))
        near.alpha(KPCAAlphaRequest(Int(slot[].kp_vectors.unsafe_ptr()), Int(slot[].kp_values.unsafe_ptr()),
            Int(built.unsafe_ptr()), slot[].rows, count, True))
        var lock = _STORE.lock_word()  # the store's lock word, as before (core/member_store.mojo)
        shared_slot_lock(lock)
        try:
            if not slot[].kp_alphas_ready:
                swap(slot[].kp_alphas, built)  # the empty list the fit left goes with `built`
                Atomic.store[ordering=Ordering.RELEASE](ready_at, UInt8(1))
        finally:
            shared_slot_unlock(lock)
        _ = len(built)  # a loser's words (or the empty list) freed after the lock
    var alphas = Int(slot[].kp_alphas.unsafe_ptr())
    var options = KPCAKernelOptions(slot[].kp_kernel, slot[].kp_degree, slot[].kp_gamma, slot[].kp_coef0)
    if kpca_query_fused(rows, count):  # RUN, as the door
        near.fused_query(KPCAQueryRequest(call[].x.data, slot[].rows_addr, Int(slot[].kp_columns.unsafe_ptr()),
            Int(slot[].kp_total.unsafe_ptr()), alphas, call[].dst.data, rows, slot[].rows, call[].x.cols, count,
            options^))
    else:
        var request = KPCAQueryRequest(call[].x.data, slot[].rows_addr, Int(slot[].kp_columns.unsafe_ptr()),
            Int(slot[].kp_total.unsafe_ptr()), alphas, 0, rows, slot[].rows, call[].x.cols, count, options^)
        var centered = KPCACenteredQuery(near, request)
        centered.finish(near, alphas, call[].dst.data, count)
        _ = centered^


def _kp_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this
    state's next fit, import or free (the borrowed rows are copied here)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the borrowed fit rows, once; no view is answered (a KernelCenterer borrows none)
        if not slot[].kp_center:
            _lof_own_rows(slot, call, False)
        return
    var block = call[].block
    if slot[].kp_center:
        # KernelCenterer (lane w550-a1): K_fit_rows_ and K_fit_all_, by index 0 and 1 (no rows, no eigenpairs)
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
            if block < 0 or block >= _KC_BLOCKS:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelCenterer member has " + String(_KC_BLOCKS) + " fitted blocks")
            block = KP_BLOCK_COLUMNS + block
        if block == KP_BLOCK_COLUMNS:
            call[].dst = MemberMatrix(Int(slot[].kp_columns.unsafe_ptr()), 1, slot[].rows)
        elif block == KP_BLOCK_TOTAL:
            call[].dst = MemberMatrix(Int(slot[].kp_total.unsafe_ptr()), 1, 1)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelCenterer member has no fitted block " + String(block))
        call[].block = block
        call[].out_cols = _KC_BLOCKS
        return
    var blocks = _KP_BLOCKS_INVERSE if slot[].kp_inverse else _KP_BLOCKS
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= blocks:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelPCA member has " + String(blocks) + " fitted blocks")
        block = KP_BLOCK_ROWS + block
    if block == KP_BLOCK_ROWS:
        _lof_own_rows(slot, call, True)
        call[].dst = MemberMatrix(_rows_view(slot), slot[].rows, slot[].features)
    elif block == KP_BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(slot[].kp_values.unsafe_ptr()), 1, slot[].kp_kept)
    elif block == KP_BLOCK_VECTORS:
        call[].dst = MemberMatrix(Int(slot[].kp_vectors.unsafe_ptr()), slot[].rows, slot[].kp_kept)
    elif block == KP_BLOCK_COLUMNS:
        call[].dst = MemberMatrix(Int(slot[].kp_columns.unsafe_ptr()), 1, slot[].rows)
    elif block == KP_BLOCK_TOTAL:
        call[].dst = MemberMatrix(Int(slot[].kp_total.unsafe_ptr()), 1, 1)
    elif block == KP_BLOCK_GAMMA:
        slot[].offset_word[0] = slot[].kp_gamma
        call[].dst = MemberMatrix(Int(slot[].offset_word.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == KP_BLOCK_DUAL or block == KP_BLOCK_TRANSFORMED:
        if not slot[].kp_inverse:
            # scikit-learn sets dual_coef_ / X_transformed_fit_ only with fit_inverse_transform=True
            raise Error("AttributeError: 'KernelPCA' object has no attribute '"
                + ("dual_coef_" if block == KP_BLOCK_DUAL else "X_transformed_fit_") + "'")
        if block == KP_BLOCK_DUAL:
            call[].dst = MemberMatrix(Int(slot[].kp_dual.unsafe_ptr()), slot[].rows, slot[].features)
        else:
            call[].dst = MemberMatrix(Int(slot[].kp_transformed.unsafe_ptr()), slot[].rows, slot[].kp_kept)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelPCA member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = blocks


def _kp_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == KP_BLOCK_GAMMA:
        _dense(call[].x, MEMBER_F64, "gamma", estimator)
        if count != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelPCA gamma is one float64 word")
        slot[].fitted = False
        slot[].kp_gamma = _F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0]
    elif block >= KP_BLOCK_ROWS and block <= KP_BLOCK_TOTAL:
        _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        slot[].fitted = False
        slot[].kp_alphas_ready = False
        var words = List[Float32](length=count, fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == KP_BLOCK_ROWS:
            _rows_dev_free(slot)
            slot[].fit_rows = words^
            slot[].rows_addr = Int(slot[].fit_rows.unsafe_ptr())
            slot[].rows = call[].x.rows
            slot[].features = call[].x.cols
        elif block == KP_BLOCK_VALUES:
            slot[].kp_values = words^
        elif block == KP_BLOCK_VECTORS:
            slot[].kp_vectors = words^
            slot[].kp_kept = call[].x.cols
        elif block == KP_BLOCK_COLUMNS:
            slot[].kp_columns = words^
        else:
            slot[].kp_total = words^
    elif (block == KP_BLOCK_DUAL or block == KP_BLOCK_TRANSFORMED) and slot[].kp_inverse:
        # the pre-image map's words (lane w7-core); the provider's fit info word is not read by its predict
        _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        slot[].fitted = False
        var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == KP_BLOCK_DUAL:
            slot[].kp_dual = words^
        else:
            slot[].kp_transformed = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelPCA member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if slot[].kp_center:
        # KernelCenterer (lane w550-a1): K_fit_rows_ gives n_fit; K_fit_all_ is one word
        var n = len(slot[].kp_columns)
        if n == 0 or len(slot[].kp_total) != 1:
            raise Error("KernelCenterer: the fitted K_fit_rows_ and K_fit_all_ are needed (n_samples words and one)")
        slot[].rows = n
        slot[].features = n
        slot[].kp_kept = n
        slot[].rows_addr = 0
        slot[].fitted = True
        return
    var rows = slot[].rows
    if (rows == 0 or len(slot[].fit_rows) != rows * slot[].features or len(slot[].kp_values) < slot[].kp_kept
            or len(slot[].kp_vectors) != rows * slot[].kp_kept or len(slot[].kp_columns) < rows
            or len(slot[].kp_total) < 1):
        raise Error("KernelPCA: fitted query buffers do not cover the fitted row count")
    if slot[].kp_inverse and (len(slot[].kp_dual) < rows * slot[].features
            or len(slot[].kp_transformed) < rows * slot[].kp_kept):
        raise Error("KernelPCA: the pre-image map's dual_coef_ and X_transformed_fit_ do not cover the fitted rows")
    slot[].fitted = True


# ------------------------------------------------------------ PolynomialCountSketch


def _pc_plan(slot: _SlotPtr) raises -> PCSFitPlan:
    return PCSFitPlan(pcs_options(slot[].pc_degree, slot[].pc_components), slot[].features, slot[].pc_coef0)


def _pc_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`PolynomialCountSketch.fit` (bindings/neighbors_native_unpack.mojo
    `_pcs_fit`): the two hash tables drawn from the seed word (zeros when
    there is no augmented column), as the door draws them. The fit reads only
    the width of X. fit_transform: then the transform of the same rows."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var transformed = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not transformed:
        member_unsupported(estimator, call[].fit_output)
    slot[].fitted = False
    slot[].features = call[].x.cols
    var plan = _pc_plan(slot)
    var count = plan.options.degree * plan.augmented
    slot[].pc_indices = List[Int32](length=max(count, 1), fill=Int32(0))
    slot[].pc_signs = List[Int32](length=max(count, 1), fill=Int32(0))
    if plan.augmented > 0:
        var driver = PCSNativeDriver(XnDriver(call[].route.entry.call))
        driver.require_draw()
        driver.draw(plan.draw(slot[].pc_seed, Int(slot[].pc_indices.unsafe_ptr()), Int(slot[].pc_signs.unsafe_ptr())))
    slot[].pc_augmented = plan.augmented
    slot[].rows = call[].x.rows
    slot[].fitted = True
    if transformed:
        _pc_transform(slot, call)


def _pc_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """`PolynomialCountSketch.transform` (bindings/neighbors_native_pack.mojo
    `_pcs_transform`): the query over the state's own hash tables."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before transform")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    pcs_feature_width(call[].x.cols, slot[].features)
    var rows = call[].x.rows
    _dense(call[].dst, MEMBER_F32, "the transform buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != slot[].pc_components:
        raise Error("ValueError: the transform buffer holds " + String(slot[].pc_components)
            + " components per row of X")
    var plan = _pc_plan(slot)
    var driver = PCSNativeDriver(XnDriver(call[].route.entry.call))
    driver.query(plan.query(call[].x.data, Int(slot[].pc_indices.unsafe_ptr()), Int(slot[].pc_signs.unsafe_ptr()),
        call[].dst.data, rows, slot[].pc_gamma, slot[].pc_coef0))


def _pc_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this
    state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This PolynomialCountSketch instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _PC_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PolynomialCountSketch member has three fitted blocks")
        block = PC_BLOCK_INDEX_HASH + block
    if block == PC_BLOCK_INDEX_HASH:
        call[].dst = MemberMatrix(Int(slot[].pc_indices.unsafe_ptr()), slot[].pc_degree, slot[].pc_augmented,
            MEMBER_I32)
    elif block == PC_BLOCK_BIT_HASH:
        call[].dst = MemberMatrix(Int(slot[].pc_signs.unsafe_ptr()), slot[].pc_degree, slot[].pc_augmented,
            MEMBER_I32)
    elif block == PC_BLOCK_FEATURES:
        slot[].offset_word[0] = Float64(slot[].features)
        call[].dst = MemberMatrix(Int(slot[].offset_word.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PolynomialCountSketch member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _PC_BLOCKS


def _pc_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == PC_BLOCK_FEATURES:
        _dense(call[].x, MEMBER_F64, "n_features_in_", estimator)
        if count != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PolynomialCountSketch feature count is one float64 word")
        slot[].fitted = False
        slot[].features = Int(_F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0])
    elif block == PC_BLOCK_INDEX_HASH or block == PC_BLOCK_BIT_HASH:
        _dense(call[].x, MEMBER_I32, "a hash table", estimator)
        if call[].x.rows != slot[].pc_degree:
            raise Error("ValueError: PolynomialCountSketch hash tables must match degree")
        slot[].fitted = False
        var words = List[Int32](length=max(count, 1), fill=Int32(0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
        if block == PC_BLOCK_INDEX_HASH:
            slot[].pc_indices = words^
        else:
            slot[].pc_signs = words^
        slot[].pc_augmented = call[].x.cols
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PolynomialCountSketch member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var plan = _pc_plan(slot)
    var count_words = plan.options.degree * plan.augmented
    plan.admit_hash_widths(slot[].pc_augmented, slot[].pc_augmented)
    if len(slot[].pc_indices) < count_words or len(slot[].pc_signs) < count_words:
        raise Error("ValueError: PolynomialCountSketch hash tables do not match the fitted features")
    slot[].fitted = True


# ------------------------------------------------------------ AdditiveChi2Sampler


def _ac_slot_check(call: _CallPtr) raises:
    """The refusal of a negative entry for an X that is a slot's word (lane w1042): one pass on the device, where a host X
    is scanned on the host (neighbors/chi2_run.mojo `chi2_minimum`)."""
    var marks = member_handoff_marks(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols))
    xn_achi2_negative_check((marks & HANDED_NEGATIVE) != 0)


def _ac_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`AdditiveChi2Sampler.fit` (bindings/neighbors_semi_native_door.mojo
    `_achi2_fit`): the negative-entry refusal (the device scan when the image
    has it), the interval check, the width. fit_transform: then the map of the
    same rows without the transform's second scan (the door's `checked`)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var transformed = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not transformed:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var count = call[].x.rows * call[].x.cols
    slot[].fitted = False
    if call[].x.data < 0:
        _ac_slot_check(call)
    else:
        achi2_fit_run(XnDriver(call[].route.entry.call),
            Achi2FitRequest(call[].x.data, count, count != 0 and slot[].ac_scan))
    achi2_interval_check(slot[].ac_valid)
    slot[].features = call[].x.cols
    slot[].rows = call[].x.rows
    slot[].fitted = True
    if transformed:
        _ac_transform(slot, call, True)


def _ac_transform(slot: _SlotPtr, call: _CallPtr, checked: Bool) raises:
    """`_achi2_transform` of a dense X: rows x features * (2 steps - 1) float32.
    The map reads no fitted state (the width comes from X, the words from the
    parameters), so an unfitted state transforms, as the public class does
    (stateless: its transform needs no fit). MEMBER_DST_NONZEROS: the map's
    stored-entry count (its CSR form, the door's sparse input) into
    `call.value`; the caller builds the CSR arrays from `dst`."""
    var estimator = _name(slot)
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    var width = xn_achi2_width(features, slot[].ac_steps)
    if (call[].flags & MEMBER_X_FROM_SPARSE) != 0 and not call[].dst.given() and call[].result_sink != 0:
        # lane parity-large-c (G15): a SPARSE X (densified by its schema rule, core/member_host_sparse.mojo) answers
        # the map's nonzeros as a NEW CSR, as origin/main's door did (bindings/neighbors_semi_native_door.mojo:
        # 302-333): the dense map into a member buffer with its stored-entry count, the CSR arrays filled from it
        # (`achi2_csr_run`: row-major, columns ascending), then the RESULT's four fields (core/sparse_result.mojo).
        # Once per call; the dense path below is unchanged
        var dense = List[Float32](length=max(rows * width, 1), fill=0.0)
        var nnz = achi2_transform_run(XnDriver(call[].route.entry.call), Achi2Request(call[].x.data,
            Int(dense.unsafe_ptr()), rows, features, slot[].ac_steps, slot[].ac_interval, slot[].ac_valid, checked,
            True))
        var data = List[Float32](length=max(nnz, 1), fill=0.0)
        var indices = List[Int32](length=max(nnz, 1), fill=Int32(0))
        var indptr = List[Int32](length=rows + 1, fill=Int32(0))
        achi2_csr_run(Int(dense.unsafe_ptr()), rows, width, Int(data.unsafe_ptr()), Int(indices.unsafe_ptr()),
                      Int(indptr.unsafe_ptr()))
        sparse_csr_result(call[].result_sink, rows, width, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()),
                          Int(data.unsafe_ptr()))
        _ = len(dense)  # read through its address by both runs above
        _ = len(data)
        _ = len(indices)
        _ = len(indptr)
        return
    _dense(call[].dst, MEMBER_F32, "the transform buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the transform buffer holds " + String(width) + " columns per row of X")
    var sparse = (call[].flags & MEMBER_DST_NONZEROS) != 0
    var tested = checked
    if call[].x.data < 0 and not checked:
        _ac_slot_check(call)
        tested = True
    var stored = achi2_transform_run(XnDriver(call[].route.entry.call), Achi2Request(call[].x.data, call[].dst.data,
        rows, features, slot[].ac_steps, slot[].ac_interval, slot[].ac_valid, tested, sparse))
    if sparse:
        call[].value = Float64(stored)


def _ac_export(slot: _SlotPtr, call: _CallPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This AdditiveChi2Sampler instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block != 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AdditiveChi2Sampler member has one fitted block")
        block = AC_BLOCK_FEATURES
    if block != AC_BLOCK_FEATURES:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AdditiveChi2Sampler member has no fitted block " + String(block))
    slot[].offset_word[0] = Float64(slot[].features)
    call[].dst = MemberMatrix(Int(slot[].offset_word.unsafe_ptr()), 1, 1, MEMBER_F64)
    call[].block = block
    call[].out_cols = 1


def _ac_import(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    if call[].block == AC_BLOCK_FEATURES:
        _dense(call[].x, MEMBER_F64, "n_features_in_", estimator)
        if call[].x.rows * call[].x.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AdditiveChi2Sampler feature count is one float64 word")
        slot[].fitted = False
        slot[].features = Int(_F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0])
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AdditiveChi2Sampler member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    achi2_interval_check(slot[].ac_valid)
    slot[].fitted = True


# ------------------------------------------------------------ SkewedChi2Sampler


def _sc_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`SkewedChi2Sampler.fit` (bindings/neighbors_semi_native_door.mojo
    `_schi2_fit`): the weights (features x n_components) and offsets
    (n_components) from the counter-based draw of the seed word, eager (the
    `identical` tier's form). The fit reads only the width of X.
    fit_transform: then the transform of the same rows (the door's order)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var transformed = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not transformed:
        member_unsupported(estimator, call[].fit_output)
    slot[].fitted = False
    var features = call[].x.cols
    var components = slot[].sc_components
    if features < 1 or components < 1:
        xn_schi2_missing_fit(features, components)
    slot[].sc_weights = List[Float32](length=features * components, fill=Float32(0.0))
    slot[].sc_offset = List[Float32](length=components, fill=Float32(0.0))
    schi2_fit_run(XnDriver(call[].route.entry.call), Schi2FitRequest(slot[].sc_seed, features, components,
        Int(slot[].sc_weights.unsafe_ptr()), Int(slot[].sc_offset.unsafe_ptr())))
    slot[].features = features
    slot[].rows = call[].x.rows
    slot[].fitted = True
    if transformed:
        _sc_transform(slot, call)


def _sc_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """`_schi2_transform` with eager weights: the refusal of an entry at or
    below -skewedness (non-empty X), log(x + skewedness) into the slot's
    scratch, the map into `dst` (rows x n_components float32)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before transform")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    var components = slot[].sc_components
    if features != slot[].features:
        raise Error("ValueError: X has " + String(features) + " features, but SkewedChi2Sampler is expecting "
            + String(slot[].features) + " features as input.")
    _dense(call[].dst, MEMBER_F32, "the transform buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != components:
        raise Error("ValueError: the transform buffer holds " + String(components) + " columns per row of X")
    var count = rows * features
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if call[].x.data < 0:
            # lane w1042: X is a slot's word, so the logarithms stay in a slot too, and the refusal is read from them: an
            # entry at or below -skewedness has none that is finite. Only then do the rows come home, for the host
            # column's own test, whose words name the refusal
            var logs = HandedSlot()
            var word = logs.make(call[].route, rows, features)
            schi2_transform_run(XnDriver(call[].route.entry.call), Schi2Request(call[].x.data,
                Int(slot[].sc_weights.unsafe_ptr()), 0, Int(slot[].sc_offset.unsafe_ptr()), word, call[].dst.data, rows,
                features, components, slot[].sc_skew, False, False))
            if not member_handoff_finite(call[].route, member_word_view(word, rows, features)):
                var home = member_handoff_home(call[].route, member_word_view(call[].x.data, rows, features))
                schi2_check_run(member_words_view(home, rows, features).data, count, slot[].sc_skew)
                _ = len(home)  # read through its address above
            _ = logs.given()  # the slot is read up to here
            return
    schi2_check_run(call[].x.data, count, slot[].sc_skew)
    if slot[].sc_lazy:
        # The image's one-call transform over the stored weights (kfeat bit 4,
        # SCHI2_LAZYW), as the door's `_schi2_transform` takes it (lane mf-nbr6).
        schi2_transform_run(XnDriver(call[].route.entry.call), Schi2Request(call[].x.data,
            Int(slot[].sc_weights.unsafe_ptr()), 0, Int(slot[].sc_offset.unsafe_ptr()), 0, call[].dst.data, rows,
            features, components, slot[].sc_skew, True, False))
        return
    # THE CALL'S SCRATCH (wave 7 round 3, lane R3-NEI): the log of X, every word written by the entry before it is
    # read, one per call as the old door's `_schi2_transform` made it (a zero-filled Array per call; here no fill).
    # The state's grown-once scratch it replaced was written per call with the GIL released: two threads
    # transforming with one model wrote the same words, and a larger X's resize freed the other call's buffer.
    var scratch = List[Float32](unsafe_uninit_length=max(count, 1))
    schi2_transform_run(XnDriver(call[].route.entry.call), Schi2Request(call[].x.data,
        Int(slot[].sc_weights.unsafe_ptr()), 0, Int(slot[].sc_offset.unsafe_ptr()), Int(scratch.unsafe_ptr()),
        call[].dst.data, rows, features, components, slot[].sc_skew, False, False))
    _ = len(scratch)  # the entry wrote and read the scratch by address


def _sc_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this
    state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This SkewedChi2Sampler instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _SC_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SkewedChi2Sampler member has two fitted blocks")
        block = SC_BLOCK_WEIGHTS + block
    if block == SC_BLOCK_WEIGHTS:
        call[].dst = MemberMatrix(Int(slot[].sc_weights.unsafe_ptr()), slot[].features, slot[].sc_components,
            MEMBER_F32)
    elif block == SC_BLOCK_OFFSET:
        call[].dst = MemberMatrix(Int(slot[].sc_offset.unsafe_ptr()), 1, slot[].sc_components, MEMBER_F32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SkewedChi2Sampler member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _SC_BLOCKS


def _sc_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state (both
    blocks, n_components wide)."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == SC_BLOCK_WEIGHTS or block == SC_BLOCK_OFFSET:
        _dense(call[].x, MEMBER_F32, String("random_weights_") if block == SC_BLOCK_WEIGHTS
            else String("random_offset_"), estimator)
        if call[].x.cols != slot[].sc_components or (block == SC_BLOCK_OFFSET and call[].x.rows != 1):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: SkewedChi2Sampler fitted arrays must be n_components = "
                + String(slot[].sc_components) + " wide")
        # lane core10 (api-fix FOR core10 4; core/member_schema_run.mojo `schema_attribute_assign`): ONE block with
        # flags 0 into a FITTED state is an attribute assignment (`random_weights_ = a`, at its fitted shape): the
        # state stays fitted (was: unfitted by the assignment). A load walk imports into a fresh state, never fitted
        var assigning = slot[].fitted and (call[].flags & MEMBER_IMPORT_DONE) == 0 and (
            block != SC_BLOCK_WEIGHTS or call[].x.rows == slot[].features)
        if not assigning:
            slot[].fitted = False
        var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == SC_BLOCK_WEIGHTS:
            slot[].sc_weights = words^
            slot[].features = call[].x.rows
        else:
            slot[].sc_offset = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SkewedChi2Sampler member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if (slot[].features < 1 or len(slot[].sc_weights) < slot[].features * slot[].sc_components
            or len(slot[].sc_offset) < slot[].sc_components):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SkewedChi2Sampler import needs random_weights_ and random_offset_")
    slot[].fitted = True


# ------------------------------------------------------------ KNNImputer


def _im_columns(slot: _SlotPtr, valid: List[Bool], missing: List[Int]):
    """The fitted column words and the kept-column plan, once per fitted state."""
    slot[].im_valid = List[Int32](length=max(len(valid), 1), fill=Int32(0))
    for f in range(len(valid)):  # driver-loop: over the d feature columns (the fit's column masks)
        slot[].im_valid[f] = Int32(1) if valid[f] else Int32(0)
    slot[].im_miss = missing.copy()
    slot[].im_miss32 = List[Int32](length=max(len(missing), 1), fill=Int32(0))
    for i in range(len(missing)):  # driver-loop: over the columns missing at fit
        slot[].im_miss32[i] = Int32(missing[i])
    slot[].im_plan = imp_keep_plan(valid)


def _im_width(slot: _SlotPtr, rows: Int) -> Int:
    """The transform's columns: the kept ones, then one indicator column per
    feature missing at fit (none without add_indicator or without rows)."""
    var indicator = len(slot[].im_miss) if (slot[].im_indicator and rows != 0) else 0
    return imp_result_columns(slot[].features, slot[].im_keep_empty, slot[].im_plan, indicator)


def _im_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`KNNImputer.fit` (bindings/neighbors_local_native_door.mojo
    `_imp_fit`): the missing number's cells masked into the slot's rows (or
    X borrowed as the fitted rows), then the column masks. fit_transform:
    then the transform of the same rows (the door's order)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var transformed = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not transformed:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    var count = rows * features
    var mask = slot[].im_mask and count != 0
    slot[].fitted = False
    _rows_dev_free(slot)  # THE FITTED-ROWS SLOT of a previous fold fit (a new one is kept after this returns)
    slot[].fit_rows = List[Float32]()
    var masked = 0
    if mask:
        slot[].fit_rows = List[Float32](length=count, fill=Float32(0.0))
        masked = Int(slot[].fit_rows.unsafe_ptr())
    var columns = imp_fit_run(XnDriver(call[].route.entry.call),
        ImpFitRequest(call[].x.data, masked, rows, features, slot[].im_missing, slot[].im_lean))
    slot[].rows_addr = masked if mask else call[].x.data
    slot[].rows = rows
    slot[].features = features
    _im_columns(slot, columns.valid, columns.missing)
    slot[].fitted = True
    if transformed:
        _im_transform(slot, call)


def _im_slot_transform(slot: _SlotPtr, call: _CallPtr, driver: XnDriver, request: ImpTransformRequest) raises:
    """`_im_transform`'s stages for a caller's hand-off dst (audit w1042a): what one stage hands the next stays on the
    device too, in slots of this call (before: host lists, a download and an upload a stage). In float32 words: the masked
    rows n x d when the missing value is a number, the imputed rows n x d when a stage follows the imputation, the kept
    columns n x c when the indicator block follows them; each freed when this returns or raises. Once per such call."""
    var n = request.rows
    var d = request.features
    var missing = slot[].im_miss.copy() if slot[].im_indicator else List[Int]()
    var selects = imp_selects(n, d, request.keep_empty, slot[].im_plan)
    var kept = imp_selected_columns(d, request.keep_empty, slot[].im_plan)
    var masked = HandedSlot()
    var imputed = HandedSlot()
    var selected = HandedSlot()
    var masked_at = masked.make(call[].route, n, d) if request.mask else 0
    var imputed_at = imputed.make(call[].route, n, d) if (selects or len(missing) > 0) else 0
    var selected_at = selected.make(call[].route, n, kept) if (selects and len(missing) > 0 and kept > 0) else 0
    imp_transform_run(driver, request, slot[].im_plan, missing, masked_at, imputed_at, selected_at)
    _ = masked.given()  # the slots are written and read through their words up to here
    _ = imputed.given()
    _ = selected.given()


def _im_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """`_imp_transform`: mask, impute from the fitted rows, select the kept
    columns, append the indicator block."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before transform")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    imp_check_features(features, slot[].features)
    # `_imp_transform`'s n_neighbors refusal, after the feature check (its fit took the value).
    local_check_n_neighbors(slot[].im_k)
    var width = _im_width(slot, rows)
    _dense(call[].dst, MEMBER_F32, "the transform buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the transform buffer holds " + String(width) + " columns per row of X")
    var request = ImpTransformRequest(call[].x.data, slot[].rows_addr, call[].dst.data, rows, slot[].rows, features,
        slot[].im_k, slot[].im_distance, slot[].im_mask and rows * features != 0, slot[].im_missing,
        slot[].im_uncompact, slot[].im_keep_empty)
    var driver = XnDriver(call[].route.entry.call)
    if call[].dst.data < 0 and rows * features != 0:
        _im_slot_transform(slot, call, driver, request)
    elif slot[].im_indicator and rows != 0 and len(slot[].im_miss) > 0:
        imp_transform_run(driver, request, slot[].im_plan, slot[].im_miss)
    else:
        imp_transform_run(driver, request, slot[].im_plan, List[Int]())


def _im_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block (the borrowed rows are copied here once)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This KNNImputer instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the borrowed fit rows, once; no view is answered.
        _lof_own_rows(slot, call, False)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _IM_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KNNImputer member has three fitted blocks")
        block = IM_BLOCK_ROWS + block
    if block == IM_BLOCK_ROWS:
        _lof_own_rows(slot, call, True)
        call[].dst = MemberMatrix(_rows_view(slot), slot[].rows, slot[].features)
    elif block == IM_BLOCK_VALID:
        call[].dst = MemberMatrix(Int(slot[].im_valid.unsafe_ptr()), 1, slot[].features, MEMBER_I32)
    elif block == IM_BLOCK_MISSING:
        call[].dst = MemberMatrix(Int(slot[].im_miss32.unsafe_ptr()), 1, len(slot[].im_miss), MEMBER_I32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KNNImputer member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _IM_BLOCKS


def _im_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state (the
    rows and the valid columns are required; no missing block = none)."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == IM_BLOCK_ROWS:
        _dense(call[].x, MEMBER_F32, "_fit_X", estimator)
        slot[].fitted = False
        var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        _rows_dev_free(slot)
        slot[].fit_rows = words^
        slot[].rows_addr = Int(slot[].fit_rows.unsafe_ptr())
        slot[].rows = call[].x.rows
        slot[].features = call[].x.cols
    elif block == IM_BLOCK_VALID or block == IM_BLOCK_MISSING:
        slot[].fitted = False
        var words = List[Int](capacity=count)
        if count > 0:
            _dense(call[].x, MEMBER_I32, "a column list", estimator)
            var source = _I32P(unsafe_from_address=call[].x.data)
            for i in range(count):  # driver-loop: over the feature columns of a fitted column list
                words.append(Int(source[unsafe_offset=i]))
        if block == IM_BLOCK_VALID:
            slot[].im_valid = List[Int32](length=max(count, 1), fill=Int32(0))
            for i in range(count):  # driver-loop: over the d feature columns
                slot[].im_valid[i] = Int32(1) if words[i] != 0 else Int32(0)
            slot[].classes = count   # the valid-column count, checked at DONE
        else:
            slot[].im_miss = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KNNImputer member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var features = slot[].features
    if (slot[].rows < 1 or len(slot[].fit_rows) < slot[].rows * features or slot[].classes != features):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KNNImputer import needs _fit_X and one valid word per feature")
    var valid = List[Bool](capacity=features)
    for f in range(features):  # driver-loop: over the d feature columns
        valid.append(slot[].im_valid[f] != 0)
    for i in range(len(slot[].im_miss)):  # driver-loop: over the columns missing at fit
        if slot[].im_miss[i] < 0 or slot[].im_miss[i] >= features:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KNNImputer missing column is outside the fitted features")
    var missing = slot[].im_miss.copy()
    _im_columns(slot, valid, missing)
    slot[].classes = 0
    slot[].fitted = True


# ------------------------------------------------------------ SVGP


def _sv_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`SVGP.fit(X, y)` (bindings/neighbors_graph_native_door.mojo
    `_svgp_fit`) with the inducing rows taken from X: m = min(n_inducing,
    rows) evenly spaced rows, then the variational fit; the definite check
    after the RUN, as the door's PACK makes it."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    _dense(call[].y, MEMBER_F32, "y", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    if call[].y.cols != 1:
        raise Error("ValueError: an SVGP member fits one target column")
    xn_rows_match_check(call[].y.rows, rows)
    # Caller-given inducing points (lane mf-nbr6): the rows the plan pinned at
    # UNPACK, copied into the slot's Z (the door's fit reads them as given).
    var given = slot[].sv_given
    var given_rows = slot[].sv_given_rows
    var given_cols = slot[].sv_given_cols
    if (call[].flags & MEMBER_SEEDS_LENT) != 0:
        # THE AUX LENDING (C_LIBRARY_PASS3_SPEC.md 2.5, lane M-XNB): the C library's state lends its own float32 copy
        # of inducing_points (made once at construction, core/member_host_door.mojo `_aux_copy` / `_aux_lend`) in
        # `call.eval_x` (SVGP is a regressor: its y is its targets) for this fit only; its NEW words [7 .. 9] are 0.
        # Copied into the slot's Z below (never borrowed: the lending lives for the call). The door's admission of an
        # empty array (bindings/xneighbors_public_door.mojo `_svgp_public_fit`: `admit_family`, its words
        # bindings/admitted_family_door.mojo `admit_family_refuse_empty`) before the width check, as the door orders them.
        given_rows = call[].eval_x.rows
        given_cols = call[].eval_x.cols
        if given_rows <= 0:
            # (an empty array has no words, so its view may have no address: refused before the view's check)
            var shown = String("(0, ") + String(given_cols) + ")"
            raise Error("mojolearn: inducing_points is empty, shape " + shown + ": Found array with 0 sample(s) "
                + "(shape=" + shown + ") while a minimum of 1 is required.")
        _dense(call[].eval_x, MEMBER_F32, "inducing_points", estimator)
        given = call[].eval_x.data
    var pick_rows = given == 0
    var m = min(slot[].sv_inducing, rows)
    if not pick_rows:
        m = given_rows
        if given_cols != features:
            raise Error("ValueError: inducing_points has " + String(given_cols) + " features, but X has "
                + String(features) + " features")
    elif m <= 0:
        raise Error("mojolearn: rows is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) "
            + "while a minimum of 1 is required.")
    if (slot[].sv_flags & SV_LENGTHSCALE_ZERO) != 0:
        # the door's `_svgp_gamma` after the inducing points, before kernel_variance (lane AUDIT-P3-M-XNB)
        raise Error("ZeroDivisionError: float division by zero")
    slot[].fitted = False
    slot[].sv_z_lent = 0
    if not pick_rows and (slot[].sv_flags & SV_Z_LENT) != 0 and given == slot[].sv_given:
        # The caller's given inducing rows, BORROWED as Z (lane typed-core-L4 wave 5b: the public adapter keeps
        # them as Z_ and pins them in its held owner, as the door read them in place): no copy. (Never the C
        # library's lent copy: that view lives for the call.)
        slot[].sv_z = List[Float32]()
        slot[].sv_z_lent = given
    else:
        slot[].sv_z = List[Float32](length=max(m * features, 1), fill=Float32(0.0))
        if not pick_rows and m * features > 0:
            unsafe_memcpy(dest=slot[].sv_z.unsafe_ptr(), src=_F32P(unsafe_from_address=given),
                count=m * features)
    slot[].sv_alpha = List[Float32](length=m, fill=Float32(0.0))
    slot[].sv_c = List[Float32](length=m * m, fill=Float32(0.0))
    slot[].sv_qmu = List[Float32](length=m, fill=Float32(0.0))
    slot[].sv_qsqrt = List[Float32](length=m * m, fill=Float32(0.0))
    var fitted = svgp_fit_run(XnDriver(call[].route.entry.call), SvgpFitRequest(call[].x.data, call[].y.data,
        _sv_z_address(slot), Int(slot[].sv_alpha.unsafe_ptr()), Int(slot[].sv_c.unsafe_ptr()),
        Int(slot[].sv_qmu.unsafe_ptr()), Int(slot[].sv_qsqrt.unsafe_ptr()), rows, m, features, pick_rows,
        slot[].sv_gamma, slot[].sv_kernel_variance, slot[].sv_noise_variance, slot[].sv_jitter))
    if (slot[].sv_flags & SV_DEFINITE_CALLER) != 0:
        # The public adapter refuses after publishing precision_, as the door's PACK did (it frees this state).
        call[].value = 1.0 if fitted[1] else 0.0
    else:
        xn_svgp_definite_check(fitted[1])
    slot[].sv_m = m
    slot[].sv_elbo = fitted[0]
    slot[].rows = rows
    slot[].features = features
    slot[].fitted = True


def _sv_z_address(slot: _SlotPtr) -> Int:
    """Z's words: the borrowed given rows (SV_Z_LENT) or the state's own."""
    if slot[].sv_z_lent != 0:
        return slot[].sv_z_lent
    return Int(slot[].sv_z.unsafe_ptr())


def _sv_predict(slot: _SlotPtr, call: _CallPtr) raises:
    """`SVGP.predict(X)`: the mean (`_svgp_query`, SVGP_VARIANCE_NONE); with `call.block` SV_QUERY_LATENT
    (predict_f) or SV_QUERY_NOISY (predict_y, noise_variance the word at `call.params`) also the variance into
    `call.y` (lane typed-core-L4 wave 5b: the same `svgp_query_run` request the door made per kind)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but SVGP is expecting "
            + String(slot[].features) + " features as input.")
    if (slot[].sv_flags & SV_LENGTHSCALE_ZERO) != 0:
        # an imported state of the schema form with a zero lengthscale: the door's query computes gamma (after X and
        # the fitted arrays) and raises (lane AUDIT-P3-M-XNB); one bit test per query
        raise Error("ZeroDivisionError: float division by zero")
    _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one column per row of X")
    var kind = SVGP_VARIANCE_NONE
    var variance = 0
    var noise = Float64(0.0)
    if call[].block == SV_QUERY_LATENT or call[].block == SV_QUERY_NOISY:
        kind = SVGP_VARIANCE_LATENT if call[].block == SV_QUERY_LATENT else SVGP_VARIANCE_NOISY
        _dense(call[].y, MEMBER_F32, "the variance buffer", estimator)
        if call[].y.rows != rows or call[].y.cols != 1:
            raise Error("ValueError: the variance buffer holds one column per row of X")
        variance = call[].y.data
        if kind == SVGP_VARIANCE_NOISY:
            if call[].param_count == 0:
                # THE SCHEMA FORM (lane M-XNB: the C library's predict_y carries no word): the state's own
                # noise_variance, NEW word [4] (the door reads the estimator's noise_variance at each query; the C
                # path's set_params makes the state again, so the two agree)
                noise = slot[].sv_noise_variance
            elif call[].param_count != 1 or not call[].params:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SVGP predict_y reads noise_variance by name: make the state with mojolearn_estimator_new_named")
            else:
                noise = _F64P(unsafe_from_address=call[].params)[unsafe_offset=0]
    svgp_query_run(XnDriver(call[].route.entry.call), SvgpQueryRequest(call[].x.data, _sv_z_address(slot),
        Int(slot[].sv_alpha.unsafe_ptr()), Int(slot[].sv_c.unsafe_ptr()), call[].dst.data, variance, rows,
        slot[].sv_m, slot[].features, slot[].sv_gamma, slot[].sv_kernel_variance, noise, kind))


def _sv_export(slot: _SlotPtr, call: _CallPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This SVGP instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _SV_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SVGP member has six fitted blocks")
        block = SV_BLOCK_Z + block
    var m = slot[].sv_m
    if block == SV_BLOCK_Z:
        call[].dst = MemberMatrix(_sv_z_address(slot), m, slot[].features)
    elif block == SV_BLOCK_ALPHA:
        call[].dst = MemberMatrix(Int(slot[].sv_alpha.unsafe_ptr()), 1, m)
    elif block == SV_BLOCK_C:
        call[].dst = MemberMatrix(Int(slot[].sv_c.unsafe_ptr()), m, m)
    elif block == SV_BLOCK_QMU:
        call[].dst = MemberMatrix(Int(slot[].sv_qmu.unsafe_ptr()), 1, m)
    elif block == SV_BLOCK_QSQRT:
        call[].dst = MemberMatrix(Int(slot[].sv_qsqrt.unsafe_ptr()), m, m)
    elif block == SV_BLOCK_SCALARS:
        slot[].sv_scalars[0] = slot[].sv_elbo
        slot[].sv_scalars[1] = Float64(slot[].features)
        call[].dst = MemberMatrix(Int(slot[].sv_scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SVGP member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _SV_BLOCKS


def _sv_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state (Z,
    alpha, C and the scalars are required; q_mu / q_sqrt only round-trip)."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == SV_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the SVGP scalars", estimator)
        if count != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SVGP scalars are two float64 words (elbo, features)")
        slot[].fitted = False
        var words = _F64P(unsafe_from_address=call[].x.data)
        slot[].sv_elbo = words[unsafe_offset=0]
        slot[].features = Int(words[unsafe_offset=1])
    elif block >= SV_BLOCK_Z and block <= SV_BLOCK_QSQRT:
        _dense(call[].x, MEMBER_F32, "a fitted SVGP array", estimator)
        slot[].fitted = False
        var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == SV_BLOCK_Z:
            slot[].sv_z = words^
            slot[].sv_z_lent = 0
            slot[].sv_m = call[].x.rows
        elif block == SV_BLOCK_ALPHA:
            slot[].sv_alpha = words^
        elif block == SV_BLOCK_C:
            slot[].sv_c = words^
        elif block == SV_BLOCK_QMU:
            slot[].sv_qmu = words^
        else:
            slot[].sv_qsqrt = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SVGP member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var m = slot[].sv_m
    if (m < 1 or slot[].features < 1 or len(slot[].sv_z) < m * slot[].features or len(slot[].sv_alpha) < m
            or len(slot[].sv_c) < m * m):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SVGP import needs Z_, _alpha, _C and the scalars of one fit")
    slot[].fitted = True


# ------------------------------------------------------------ PageRank


def _graph_history(call: _CallPtr) -> Int:
    """store_history of PageRank / Louvain / Leiden (lane w530-t11b): the GRAPH member (cluster/graph_member.mojo
    `_inner_fit`) hands the address of ITS state's core FitHistory as this FIT's one option word
    (MEMBER_FIT_OPTIONS); 0 (no option words: every other caller) keeps none. Read once per fit."""
    return Int(_lof_opt(call, 0, 0.0))


def _pr_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`PageRank.fit(A)` (lane typed-core-L4 wave 5b; bindings/neighbors_graph_native_door.mojo `_pagerank_fit`'s
    RUN, moved): the power iteration as one resident operation (neighbors/graph_fit_run.mojo `pagerank_fit_run`, the
    same request) over the caller's admitted graph: its CSR lists (NEW words [5] .. [10]) or the dense n x n
    adjacency (`call.x`), and the admitted personalization / dangling / nstart vectors (words [11] .. [13], 0:
    none). The ranks are the state's block. `call.value` answers converged (1.0) or not (0.0): the caller refuses
    in its words (the old door's `xn_pagerank_converged_check` with the estimator's max_iter text)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var n = slot[].pr_n
    var adjacency = 0
    if not slot[].pr_csr:
        _dense(call[].x, MEMBER_F32, "the adjacency", estimator)
        if call[].x.rows != n or call[].x.cols != n:
            raise Error("mojolearn: PageRank takes a square adjacency matrix, one row and one column a node")
        adjacency = call[].x.data
    slot[].fitted = False
    slot[].pr_rank = List[Float32](length=max(n, 1), fill=Float32(0.0))
    var got = pagerank_fit_run(XnDriver(call[].route.entry.call), PageRankRequest(slot[].pr_csr,
        slot[].pr_indptr if slot[].pr_csr else 0, slot[].pr_indices if slot[].pr_csr else 0,
        slot[].pr_vals if slot[].pr_csr else 0, slot[].pr_nnz if slot[].pr_csr else 0, adjacency,
        Int(slot[].pr_rank.unsafe_ptr()), n, slot[].pr_personalization, slot[].pr_dangling, slot[].pr_nstart,
        slot[].pr_max_iter, slot[].pr_tol, slot[].pr_binary, slot[].pr_alpha), _graph_history(call))
    call[].value = 1.0 if got[1] else 0.0
    slot[].pr_iterations = got[0]
    slot[].rows = n
    slot[].features = n
    slot[].fitted = True


def _pr_export(slot: _SlotPtr, call: _CallPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This PageRank instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PageRank member has two fitted blocks")
        block = PR_BLOCK_RANK + block
    if block == PR_BLOCK_RANK:
        call[].dst = MemberMatrix(Int(slot[].pr_rank.unsafe_ptr()), 1, slot[].rows)
    elif block == PR_BLOCK_SCALARS:
        slot[].pr_scalars[0] = Float64(slot[].pr_iterations)
        call[].dst = MemberMatrix(Int(slot[].pr_scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PageRank member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 2


def _pr_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy pagerank_ (1 x n float32) or the scalars (n_iter_) in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == PR_BLOCK_RANK:
        _dense(call[].x, MEMBER_F32, "pagerank_", estimator)
        slot[].fitted = False
        slot[].pr_rank = List[Float32](length=max(count, 1), fill=Float32(0.0))
        unsafe_memcpy(dest=slot[].pr_rank.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].rows = count
        slot[].features = count
    elif block == PR_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the PageRank scalars", estimator)
        if count != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the PageRank scalars are one float64 word (n_iter_)")
        slot[].fitted = False
        slot[].pr_iterations = Int(_F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0])
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PageRank member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if slot[].rows < 0 or len(slot[].pr_rank) < slot[].rows:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PageRank import needs pagerank_ and its scalars")
    slot[].fitted = True


# ------------------------------------------------------------ Louvain


def _labels_open(slot: _SlotPtr, call: _CallPtr, n: Int, mut raw: HandedSlot) raises -> Int:
    """Where a Louvain, Leiden or PhenoGraph fit writes its labels: the state's host words, or (lane w1144) the word of a
    slot of the state's own when the caller wants them in one (`call.dst`, cluster/graph_member.mojo `_inner_fit`), with
    `raw` the slot between the clustering and its renumbering. One compare for a fit into host words."""
    slot[].lv_there = List[ArcPointer[MemberLeft]]()
    if call[].dst.data >= 0:
        slot[].lv_labels = List[Int32](length=max(n, 1), fill=Int32(0))
        return Int(slot[].lv_labels.unsafe_ptr())
    slot[].lv_labels = List[Int32]()
    _ = raw.make(call[].route, n, 1)
    slot[].lv_there.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, 1, MEMBER_I32))))
    return member_x_word(slot[].lv_there[0][].slot.view())


def _labels_answer(slot: _SlotPtr, call: _CallPtr, n: Int) raises:
    """The state's labels into the slot the caller gave: one device copy of 32-bit words."""
    if len(slot[].lv_there) > 0:
        member_handoff_columns(call[].route, slot[].lv_there[0][].slot.view(), member_identity_columns(1),
                               member_word_view(call[].dst.data, n, 1), 0, 1.0)


def _labels_host(slot: _SlotPtr) raises:
    """THE KEPT LABELS read home at their first host reader, once a fit, counted; one compare for host ones."""
    if len(slot[].lv_there) == 0:
        return
    var words = List[Int32](length=max(slot[].rows, 1), fill=Int32(0))
    member_handoff_read(slot[].lv_there[0][].slot, Int(words.unsafe_ptr()))
    slot[].lv_labels = words^
    slot[].lv_there = List[ArcPointer[MemberLeft]]()


def _lv_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`Louvain.fit(A)` (lane typed-core-L4 wave 5b; bindings/neighbors_graph_native_door.mojo `_louvain_fit`'s
    RUN, moved): the aggregation levels as one resident operation (neighbors/graph_fit_run.mojo `louvain_fit_run`,
    the same request), then, with labels by size, `size_relabel_run` on the same driver, as the door ran them inside
    one GIL release. The graph is the caller's admitted CSR lists (NEW words [5] .. [10]) or the dense n x n
    adjacency (`call.x`), read during FIT only. The labels (max(n, 1) int32, one word for an empty graph, as the
    door's array) and [communities, modularity, levels] are the state's."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var n = slot[].pr_n
    var adjacency = 0
    if not slot[].pr_csr:
        _dense(call[].x, MEMBER_F32, "the adjacency", estimator)
        if call[].x.rows != n or call[].x.cols != n:
            raise Error("mojolearn: Louvain takes a square adjacency matrix, one row and one column a node")
        adjacency = call[].x.data
    slot[].fitted = False
    var raw = HandedSlot()  # (what the clustering hands the renumbering, of a fit whose labels stay on the device)
    var labels = _labels_open(slot, call, n, raw)
    var driver = XnDriver(call[].route.entry.call)
    if slot[].kind == XNEIGHBORS_KIND_LEIDEN:
        # Leiden (kind 13, bindings/neighbors_graph_native_door.mojo `_leiden_fit`'s RUN, moved): the same request.
        var leiden = leiden_fit_run(driver, LeidenRequest(slot[].pr_csr, slot[].pr_indptr if slot[].pr_csr else 0,
            slot[].pr_indices if slot[].pr_csr else 0, slot[].pr_vals if slot[].pr_csr else 0,
            slot[].pr_nnz if slot[].pr_csr else 0, adjacency, labels, n, slot[].ld_iterations, slot[].ld_quality,
            slot[].ld_seed, slot[].ld_resolution), _graph_history(call), slot[].ld_asym, raw.word())
        if slot[].lv_by_size:
            size_relabel_run(driver, labels, n, leiden.communities)
        slot[].lv_scalars[0] = Float64(leiden.communities)
        slot[].lv_scalars[1] = leiden.quality
        slot[].lv_scalars[2] = leiden.iterations
    else:
        var request = LouvainRequest(slot[].pr_csr, slot[].pr_indptr if slot[].pr_csr else 0,
            slot[].pr_indices if slot[].pr_csr else 0, slot[].pr_vals if slot[].pr_csr else 0,
            slot[].pr_nnz if slot[].pr_csr else 0, adjacency, labels, n,
            slot[].lv_max_level, slot[].lv_resolution, slot[].lv_threshold)
        var outcome = louvain_fit_run(driver, request, _graph_history(call), raw_at=raw.word())
        if slot[].lv_by_size:
            size_relabel_run(driver, request.labels, n, outcome.communities)
        slot[].lv_scalars[0] = Float64(outcome.communities)
        slot[].lv_scalars[1] = outcome.modularity
        slot[].lv_scalars[2] = outcome.levels
    _ = raw.given()  # read by the operations above
    _labels_answer(slot, call, n)
    slot[].rows = n
    slot[].features = n
    slot[].fitted = True


def _lv_export(slot: _SlotPtr, call: _CallPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This Louvain instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Louvain member has two fitted blocks")
        block = LV_BLOCK_LABELS + block
    if block == LV_BLOCK_LABELS:
        _labels_host(slot)
        call[].dst = MemberMatrix(Int(slot[].lv_labels.unsafe_ptr()), 1, len(slot[].lv_labels), MEMBER_I32)
    elif block == LV_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].lv_scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Louvain member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 2


def _lv_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy labels_ (1 x max(n, 1) int32) or the scalars [n_communities_, modularity_, n_levels_] in;
    MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == LV_BLOCK_LABELS:
        _dense(call[].x, MEMBER_I32, "labels_", estimator)
        slot[].fitted = False
        slot[].lv_there = List[ArcPointer[MemberLeft]]()
        slot[].lv_labels = List[Int32](length=max(count, 1), fill=Int32(0))
        unsafe_memcpy(dest=slot[].lv_labels.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
        slot[].rows = count
        slot[].features = count
    elif block == LV_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the Louvain scalars", estimator)
        if count != 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Louvain scalars are three float64 words (communities, modularity, levels)")
        slot[].fitted = False
        var words = _F64P(unsafe_from_address=call[].x.data)
        slot[].lv_scalars[0] = words[unsafe_offset=0]
        slot[].lv_scalars[1] = words[unsafe_offset=1]
        slot[].lv_scalars[2] = words[unsafe_offset=2]
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Louvain member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].lv_labels) < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Louvain import needs labels_ and its scalars")
    slot[].fitted = True


# ------------------------------------------------------------ PhenoGraph


def _ph_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`PhenoGraph.fit(X)` (lane typed-core-L4 wave 5b; bindings/neighbors_graph_native_door.mojo `_phenograph_fit`'s
    RUN, moved): neighbors/graph_fit_run.mojo `phenograph_run` with the same request over the caller's admitted
    float32 rows (`call.x`, n x d, `ph_k` neighbors) or kNN graph lists (NEW words [2] .. [6]), read during FIT
    only. X's finite status (nonzero: nothing else ran) is answered in `call.value` and the state stays unfitted:
    the caller refuses in the model's own class name, as the door's PACK did. Kept: the labels (max(n, 1)), the
    published graph's indptr (n + 1), its indices and data (moved in by swap, `nnz` of them), the scalars."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var n = slot[].pr_n
    var x = 0
    var d = 0
    if not slot[].pr_csr:
        _dense(call[].x, MEMBER_F32, "X", estimator)
        if call[].x.rows != n:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PhenoGraph member's X holds the n rows it was made for (parameter word 6)")
        x = call[].x.data
        d = call[].x.cols
    slot[].fitted = False
    # primary_metric that is not the euclidean distance: the neighbours and their distances are NearestNeighbors' on
    # this column (THE METRIC'S SEARCH), each row left out of its own, as phenograph's `find_neighbors` leaves it out;
    # the graph operation then reads them as it reads the euclidean search's. Once per fit.
    var ids = List[Int32]()
    var apart = List[Float32]()
    # (lane w1144) of rows in a slot, the exact search's neighbours and distances go to the graph operation in slots too, and
    # (lane w1149) another metric's search's
    var near_ids = HandedSlot()
    var near_apart = HandedSlot()
    var searched = not slot[].pr_csr and len(slot[].near_words) > 0
    if searched:
        var finite = member_handoff_finite(call[].route, member_word_view(x, n, d)) if x < 0 else (
            host_all_finite_f32(_F32P(unsafe_from_address=x), n * d))
        if not finite:
            call[].value = 1.0
            return
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            # (lane w1149) of rows the search can leave its answer for on the device; k of n rows or more is refused below
            if slot[].ph_k >= 1 and slot[].ph_k < n and member_handoff_route(call[].route):
                _ = near_ids.make(call[].route, n, slot[].ph_k)
                _ = near_apart.make(call[].route, n, slot[].ph_k)
        apart = List[Float32](length=0 if near_ids.given() else n * slot[].ph_k, fill=Float32(0))
        var near = _near_fit(slot, call, x, n, d)
        try:
            if near_ids.given():
                _near_self_there(call, near, x, n, d, slot[].ph_k, near_apart.word(), near_ids.word())
            else:
                ids = _near_search(call, near, 0, n, d, slot[].ph_k, Int(apart.unsafe_ptr()))
        except error:
            _near_free(near)
            raise error^
        _near_free(near)
    var raw = HandedSlot()
    var labels = _labels_open(slot, call, n, raw)
    if x < 0 and not searched:
        _ = near_ids.make(call[].route, n, slot[].ph_k)
        _ = near_apart.make(call[].route, n, slot[].ph_k)
    slot[].ph_indptr = List[Int32](length=n + 1, fill=Int32(0))
    var found_there = searched and near_ids.given()
    var indices = slot[].pr_indices if slot[].pr_csr else (
        near_ids.word() if found_there else (Int(ids.unsafe_ptr()) if searched else 0))
    var distances = slot[].ph_distances if slot[].pr_csr else (
        near_apart.word() if found_there else (Int(apart.unsafe_ptr()) if searched else 0))
    var outcome = phenograph_run(XnDriver(call[].route.entry.call), PhenographRequest(0 if searched else x, d,
        slot[].ph_k, slot[].pr_indptr if slot[].pr_csr else 0, indices,
        slot[].pr_nnz if slot[].pr_csr else (n * slot[].ph_k if searched else 0), n, Int(slot[].ph_indptr.unsafe_ptr()),
        labels, slot[].ph_prune, slot[].ph_algo, slot[].ph_weighted, slot[].ld_resolution,
        slot[].lv_threshold, slot[].ld_iterations, slot[].ld_quality, slot[].ld_seed, slot[].ph_min_size),
        slot[].ph_directed, slot[].ph_gaussian, distances, searched, near_ids.word(), near_apart.word(), raw.word())
    _ = raw.given()  # (the slots are read by the operations above: each is freed when its value ends)
    _ = near_ids.given()
    _ = near_apart.given()
    _ = len(ids)  # the neighbours and their distances are read by the graph operation through their addresses
    _ = len(apart)
    call[].value = Float64(outcome.status)
    if outcome.status != 0:
        return
    _labels_answer(slot, call, n)
    swap(slot[].ph_indices, outcome.indices)
    swap(slot[].ph_data, outcome.data)
    slot[].ph_nnz = outcome.nnz
    slot[].lv_scalars[0] = Float64(outcome.communities)
    slot[].lv_scalars[1] = outcome.quality
    slot[].lv_scalars[2] = outcome.iterations
    _ = outcome^
    slot[].rows = n
    slot[].features = d
    slot[].fitted = True


def _ph_export(slot: _SlotPtr, call: _CallPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This PhenoGraph instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= 5:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PhenoGraph member has five fitted blocks")
        block = PH_BLOCK_LABELS + block
    if block == PH_BLOCK_LABELS:
        _labels_host(slot)
        call[].dst = MemberMatrix(Int(slot[].lv_labels.unsafe_ptr()), 1, len(slot[].lv_labels), MEMBER_I32)
    elif block == PH_BLOCK_INDPTR:
        call[].dst = MemberMatrix(Int(slot[].ph_indptr.unsafe_ptr()), 1, len(slot[].ph_indptr), MEMBER_I32)
    elif block == PH_BLOCK_INDICES:
        call[].dst = MemberMatrix(Int(slot[].ph_indices.unsafe_ptr()), 1, slot[].ph_nnz, MEMBER_I32)
    elif block == PH_BLOCK_DATA:
        call[].dst = MemberMatrix(Int(slot[].ph_data.unsafe_ptr()), 1, slot[].ph_nnz)
    elif block == PH_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].lv_scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PhenoGraph member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 5


def _graph_i32(view: MemberMatrix, what: String, estimator: String) raises -> List[Int32]:
    """An imported int32 block copied (lane META-SAVE): an EMPTY block (0 words, any address) is an empty list, as the
    export answers one (sfix-restore: a member imports every block it exports, empties included)."""
    var count = view.rows * view.cols
    if count <= 0:
        return List[Int32]()
    _dense(view, MEMBER_I32, what, estimator)
    var words = List[Int32](unsafe_uninit_length=count)  # every word is copied below (care-functions: no zero pass)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_I32P(unsafe_from_address=view.data), count=count)
    return words^


def _graph_f32(view: MemberMatrix, what: String, estimator: String) raises -> List[Float32]:
    """As `_graph_i32`, float32 words."""
    var count = view.rows * view.cols
    if count <= 0:
        return List[Float32]()
    _dense(view, MEMBER_F32, what, estimator)
    var words = List[Float32](unsafe_uninit_length=count)  # every word is copied below (care-functions: no zero pass)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=count)
    return words^


def _csr_ok(ptr: List[Int32], idx_count: Int, val_count: Int, rows: Int) -> Bool:
    """A CSR's row pointers: rows + 1 non-decreasing words from 0 to the indices' count, as many values."""
    if len(ptr) != rows + 1 or idx_count != val_count or rows < 0:
        return False
    if Int(ptr[0]) != 0 or Int(ptr[rows]) != idx_count:
        return False
    for i in range(rows):  # driver-loop: over the CSR's rows (once per restore)
        if ptr[i + 1] < ptr[i]:
            return False
    return True


def _ph_import(slot: _SlotPtr, call: _CallPtr) raises:
    """IMPORT of a PhenoGraph state (lane META-SAVE; sfix-restore doubt 3: it exported, nothing imported): its five
    blocks by the names `_ph_export` answers, any order; MEMBER_IMPORT_DONE checks the graph against the labels
    (n + 1 row pointers, as many indices as values) and completes the state. X's width is not kept by the blocks: an
    imported state reads features 0."""
    var estimator = _name(slot)
    var block = call[].block
    slot[].fitted = False
    if block == PH_BLOCK_LABELS:
        slot[].lv_there = List[ArcPointer[MemberLeft]]()
        slot[].lv_labels = _graph_i32(call[].x, "labels_", estimator)
    elif block == PH_BLOCK_INDPTR:
        slot[].ph_indptr = _graph_i32(call[].x, "the graph's indptr", estimator)
    elif block == PH_BLOCK_INDICES:
        slot[].ph_indices = _graph_i32(call[].x, "the graph's indices", estimator)
    elif block == PH_BLOCK_DATA:
        slot[].ph_data = _graph_f32(call[].x, "the graph's data", estimator)
    elif block == PH_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the PhenoGraph scalars", estimator)
        if call[].x.rows * call[].x.cols != 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the PhenoGraph scalars are three float64 words (communities, quality, iterations)")
        var words = _F64P(unsafe_from_address=call[].x.data)
        slot[].lv_scalars[0] = words[unsafe_offset=0]
        slot[].lv_scalars[1] = words[unsafe_offset=1]
        slot[].lv_scalars[2] = words[unsafe_offset=2]
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PhenoGraph member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var n = len(slot[].ph_indptr) - 1
    if n < 0 or len(slot[].lv_labels) != max(n, 1) or not _csr_ok(slot[].ph_indptr, len(slot[].ph_indices),
                                                                   len(slot[].ph_data), n):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PhenoGraph import needs labels_ (max(n, 1)), the graph's n + 1 row pointers and "
            + "as many indices as values")
    slot[].ph_nnz = len(slot[].ph_indices)
    slot[].rows = n
    slot[].features = 0
    slot[].fitted = True


def _pa_import(slot: _SlotPtr, call: _CallPtr) raises:
    """IMPORT of a PAGA state (lane META-SAVE; sfix-restore doubt 3): its seven blocks by the names `_pa_export`
    answers, any order; MEMBER_IMPORT_DONE checks both CSRs against the group sizes (c + 1 row pointers each) and
    completes the state (rows: the groups' total, as the fit's n)."""
    var estimator = _name(slot)
    var block = call[].block
    slot[].fitted = False
    if block == PA_BLOCK_CONN_PTR:
        slot[].pa_conn_ptr = _graph_i32(call[].x, "the connectivities' indptr", estimator)
    elif block == PA_BLOCK_CONN_IDX:
        slot[].pa_conn_idx = _graph_i32(call[].x, "the connectivities' indices", estimator)
    elif block == PA_BLOCK_CONN_VAL:
        slot[].pa_conn_val = _graph_f32(call[].x, "the connectivities' data", estimator)
    elif block == PA_BLOCK_TREE_PTR:
        slot[].pa_tree_ptr = _graph_i32(call[].x, "the tree's indptr", estimator)
    elif block == PA_BLOCK_TREE_IDX:
        slot[].pa_tree_idx = _graph_i32(call[].x, "the tree's indices", estimator)
    elif block == PA_BLOCK_TREE_VAL:
        slot[].pa_tree_val = _graph_f32(call[].x, "the tree's data", estimator)
    elif block == PA_BLOCK_SIZES:
        slot[].pa_sizes = _graph_i32(call[].x, "the group sizes", estimator)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PAGA member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var c = len(slot[].pa_sizes)
    if (not _csr_ok(slot[].pa_conn_ptr, len(slot[].pa_conn_idx), len(slot[].pa_conn_val), c)
            or not _csr_ok(slot[].pa_tree_ptr, len(slot[].pa_tree_idx), len(slot[].pa_tree_val), c)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PAGA import needs the group sizes and both CSRs over them (c + 1 row pointers, as "
            + "many indices as values)")
    var n = 0
    for g in range(c):  # small-loop(the groups)
        if slot[].pa_sizes[g] < 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PAGA import's group sizes are not negative")
        n += Int(slot[].pa_sizes[g])
    slot[].pa_groups = c
    slot[].rows = n
    slot[].features = n
    slot[].fitted = True


# ------------------------------------------------------------ PAGA


def _pa_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`PAGA.fit(A, labels)` (lane typed-core-L4 wave 5b; bindings/neighbors_graph_native_door.mojo `_paga_fit`'s RUN,
    moved): neighbors/graph_fit_run.mojo `paga_run` with the same request over the caller's admitted graph (its CSR
    lists, NEW words [1] .. [5], or the dense n x n adjacency in `call.x`) and int32 group labels (word [6]), read
    during FIT only; the two c x c results kept as the CSR lists `paga_group_csr` makes of them (the door's PACK
    copied the same lists into its public arrays: the state answers them as views), and the group sizes."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    var n = slot[].pr_n
    var adjacency = 0
    if not slot[].pr_csr:
        _dense(call[].x, MEMBER_F32, "the adjacency", estimator)
        if call[].x.rows != n or call[].x.cols != n:
            raise Error("mojolearn: PAGA takes a square adjacency matrix, one row and one column a node")
        adjacency = call[].x.data
    slot[].fitted = False
    var outcome = paga_run(XnDriver(call[].route.entry.call), PagaRequest(slot[].pr_csr,
        slot[].pr_indptr if slot[].pr_csr else 0, slot[].pr_indices if slot[].pr_csr else 0,
        slot[].pr_nnz if slot[].pr_csr else 0, adjacency, slot[].pa_labels, n))
    var c = outcome.groups
    var conn = paga_group_csr(outcome.connectivities, c)
    var tree = paga_group_csr(outcome.tree, c)
    swap(slot[].pa_conn_ptr, conn.indptr)
    swap(slot[].pa_conn_idx, conn.indices)
    swap(slot[].pa_conn_val, conn.data)
    swap(slot[].pa_tree_ptr, tree.indptr)
    swap(slot[].pa_tree_idx, tree.indices)
    swap(slot[].pa_tree_val, tree.data)
    swap(slot[].pa_sizes, outcome.sizes)
    _ = conn^
    _ = tree^
    _ = outcome^
    slot[].pa_groups = c
    slot[].rows = n
    slot[].features = n
    slot[].fitted = True


def _pa_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one PAGA block (1 x count words; an empty block answers address 0 and count 0)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This PAGA instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= 7:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PAGA member has seven fitted blocks")
        block = PA_BLOCK_CONN_PTR + block
    if block == PA_BLOCK_CONN_PTR:
        call[].dst = MemberMatrix(Int(slot[].pa_conn_ptr.unsafe_ptr()), 1, len(slot[].pa_conn_ptr), MEMBER_I32)
    elif block == PA_BLOCK_CONN_IDX:
        call[].dst = MemberMatrix(Int(slot[].pa_conn_idx.unsafe_ptr()), 1, len(slot[].pa_conn_idx), MEMBER_I32)
    elif block == PA_BLOCK_CONN_VAL:
        call[].dst = MemberMatrix(Int(slot[].pa_conn_val.unsafe_ptr()), 1, len(slot[].pa_conn_val))
    elif block == PA_BLOCK_TREE_PTR:
        call[].dst = MemberMatrix(Int(slot[].pa_tree_ptr.unsafe_ptr()), 1, len(slot[].pa_tree_ptr), MEMBER_I32)
    elif block == PA_BLOCK_TREE_IDX:
        call[].dst = MemberMatrix(Int(slot[].pa_tree_idx.unsafe_ptr()), 1, len(slot[].pa_tree_idx), MEMBER_I32)
    elif block == PA_BLOCK_TREE_VAL:
        call[].dst = MemberMatrix(Int(slot[].pa_tree_val.unsafe_ptr()), 1, len(slot[].pa_tree_val))
    elif block == PA_BLOCK_SIZES:
        call[].dst = MemberMatrix(Int(slot[].pa_sizes.unsafe_ptr()), 1, len(slot[].pa_sizes), MEMBER_I32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PAGA member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 7


# ------------------------------------------------------------ LabelPropagation / LabelSpreading


def _lp_codes_check(codes: Int, rows: Int, classes: Int, marker: Int, estimator: String) raises:
    """Every code in 0 .. classes-1 and every class but the unlabeled
    marker (`marker`, -1: none) present in the fit rows: the estimator fits
    the classes it sees, so a fold or a draw missing a class is refused in
    words and the caller's own loop fits it (as for NearestCentroid). One
    presence row per task, parallel over the rows, then one pass over the
    classes."""
    if rows == 0:
        raise Error("ValueError: a " + estimator + " member needs at least one fit row")
    var tasks = max(host_predict_task_count_work(rows, rows), 1)
    var chunk = host_predict_chunk(rows, tasks)
    # Row t of `seen`: task t's presence words (classes), then its foreign-code word.
    var width = classes + 1
    var seen = List[Int32](length=tasks * width, fill=Int32(0))
    var seen_at = Int(seen.unsafe_ptr())

    def _scan(t: Int) {imm codes, imm rows, imm classes, imm chunk, imm width, imm seen_at}:
        var lo = t * chunk
        var hi = min((t + 1) * chunk, rows)
        var c = _I32P(unsafe_from_address=codes)
        var mark = _I32P(unsafe_from_address=seen_at + t * width * 4)
        for i in range(lo, hi):  # member fit: this task's rows
            var code = Int(c.unsafe_load(i))
            if code < 0 or code >= classes:
                mark.unsafe_store(classes, Int32(1))
            else:
                mark.unsafe_store(code, Int32(1))

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    var foreign = False
    for t in range(tasks):  # driver-loop: over the scan's tasks (their foreign-code words)
        if seen[t * width + classes] != 0:
            foreign = True
    if foreign:
        raise Error("ValueError: a " + estimator + " member reads class codes 0 .. " + String(classes - 1))
    for c in range(classes):  # driver-loop: over classes (the tasks' presence words)
        if c == marker:
            continue  # the unlabeled rows: none is a class
        var present = False
        for t in range(tasks):  # driver-loop: over the scan's tasks
            if seen[t * width + c] != 0:
                present = True
        if not present:
            raise Error("ValueError: a " + estimator + " member needs every class code 0 .. "
                + String(classes - 1) + " present in its fit rows (class " + String(c) + " is absent)")
    _ = seen^


def _lp_core_codes(codes: Int, rows: Int, classes: Int, estimator: String, shifted: Int) raises:
    """THE SCHEMA FORM's codes (LP_UNLABELED_CODES, lane M-XNB): y is the core's C43 encoding (-1 an unlabeled row,
    0 .. classes-1 the labeled classes). ONE pass, parallel over the rows: each code shifted by one into `shifted`
    (int32, rows words; the unlabeled rows become 0, the marker code `lp_fit_run` reads, and class c becomes c + 1, so
    `lp_fit_run` numbers the classes c exactly as it numbers the door's codes, where the label -1 sorts first), and
    `_lp_codes_check`'s presence words (one row per task): a code outside -1 .. classes-1 is refused, and every class
    must be present (a C caller's class codes with their count are not the encoder's). The core's encoder always
    passes; only a fit of this form pays the pass (no other caller)."""
    if rows == 0:
        raise Error("ValueError: a " + estimator + " member needs at least one fit row")
    var tasks = max(host_predict_task_count_work(rows, rows), 1)
    var chunk = host_predict_chunk(rows, tasks)
    # Row t of `seen`: task t's presence words (classes), then its foreign-code word.
    var width = classes + 1
    var seen = List[Int32](length=tasks * width, fill=Int32(0))
    var seen_at = Int(seen.unsafe_ptr())

    def _scan(t: Int) {imm codes, imm rows, imm classes, imm chunk, imm width, imm seen_at, imm shifted}:
        var lo = t * chunk
        var hi = min((t + 1) * chunk, rows)
        var c = _I32P(unsafe_from_address=codes)
        var dst = _I32P(unsafe_from_address=shifted)
        var mark = _I32P(unsafe_from_address=seen_at + t * width * 4)
        for i in range(lo, hi):  # member fit: this task's rows
            var code = Int(c.unsafe_load(i))
            if code < -1 or code >= classes:
                mark.unsafe_store(classes, Int32(1))
                dst.unsafe_store(i, Int32(0))
            else:
                if code >= 0:
                    mark.unsafe_store(code, Int32(1))
                dst.unsafe_store(i, Int32(code + 1))

    if tasks <= 1:
        _scan(0)
    else:
        host_parallelize(_scan, tasks)
    var foreign = False
    for t in range(tasks):  # driver-loop: over the scan's tasks (their foreign-code words)
        if seen[t * width + classes] != 0:
            foreign = True
    if foreign:
        raise Error("ValueError: a " + estimator + " member reads class codes -1 (unlabeled) .. "
            + String(classes - 1))
    for c in range(classes):  # driver-loop: over classes (the tasks' presence words)
        var present = False
        for t in range(tasks):  # driver-loop: over the scan's tasks
            if seen[t * width + c] != 0:
                present = True
        if not present:
            raise Error("ValueError: a " + estimator + " member needs every class code 0 .. "
                + String(classes - 1) + " present in its fit rows (class " + String(c) + " is absent)")
    _ = seen^


def _lp_core_codes_there(call: _CallPtr, classes: Int, estimator: String, mut held: HandedSlot) raises -> Int:
    """`_lp_core_codes` of codes in a device slot (lane w1090i; `call.y` the slot's word): the rows of each code counted there
    (classes + 1 integers come home) for the same two refusals, and every code moved up by one by a launch over a small
    table (core/member_device_io.mojo `member_handoff_mapped`), in a slot `held` owns, whose word is the answer. Two
    launches and two waits, once a fit; no row of y home."""
    var counts = List[Int64]()
    if not member_handoff_class_counts(call[].route, call[].y, classes, counts, True):
        raise Error("ValueError: a " + estimator + " member reads class codes -1 (unlabeled) .. "
            + String(classes - 1))
    for c in range(classes):  # small-loop(the classes)
        if counts[1 + c] == 0:
            raise Error("ValueError: a " + estimator + " member needs every class code 0 .. "
                + String(classes - 1) + " present in its fit rows (class " + String(c) + " is absent)")
    var table = List[Int32](capacity=classes + 1)
    for c in range(classes + 1):  # small-loop(the code -1, then the classes)
        table.append(Int32(c))
    held.slot = member_handoff_mapped(call[].route, call[].y, table)
    if not held.given():
        raise Error("ValueError: a " + estimator + " member reads class codes -1 (unlabeled) .. " + String(classes - 1))
    return held.word()


def _lp_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """`_LabelPropagationBase.fit(X, y)` (bindings/neighbors_semi_native_door.mojo
    `_lp_fit`, the same `lp_fit_run`) on the caller's class codes with every
    row labeled: the marker word is the class count (the admission answers
    False for a caller whose labels hold the -1 marker)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits no sample_weight")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
    var rows = call[].x.rows
    var features = call[].x.cols
    if call[].y.cols != 1:
        raise Error("ValueError: a " + estimator + " member reads one column of class codes")
    xn_rows_match_check(call[].y.rows, rows)
    var given = call[].classes
    # THE SCHEMA FORM (LP_UNLABELED_CODES, lane M-XNB): the core's C43 codes; `call.classes` counts the labeled
    # classes only, so an all-unlabeled y comes with zero classes (below)
    var core_codes = (slot[].lp_flags & LP_UNLABELED_CODES) != 0
    if given < 1 and not (core_codes and given == 0):
        raise Error("ValueError: a " + estimator + " member is a classifier: it reads class codes and a class count")
    # THE UNLABELED MARKER: the caller's code of -1 is not a class; `lp_fit_run` reads it as the door does
    # (its marker word is that code; without one, the class count).
    var marker = slot[].lp_marker
    # THE ALL-UNLABELED y (lane typed-core-L4 wave 5b): the estimator's door handed `lp_fit_run` zero classes
    # (marker 0, nc 0) and refused only when it decoded transduction_ through the empty classes_ ("IndexError:
    # list index out of range", after X's finite refusal and the fit's publications). The public adapter
    # (LP_CODES_ADMITTED) keeps that run; another caller is refused here, as before.
    var admitted = (slot[].lp_flags & LP_CODES_ADMITTED) != 0
    var classes: Int
    var marker_word: Int
    var y_codes = call[].y.data
    var shifted = List[Int32]()
    var shifted_there = HandedSlot()
    if y_codes < 0:
        # y IN A HAND-OFF SLOT (lane w1090i; `_lp_fit_bits`): counted and moved up by one where the codes lie
        if not core_codes:
            raise Error("TypeError: a " + estimator + " member reads host class codes in this form")
        classes = given
        marker_word = 0
        y_codes = _lp_core_codes_there(call, given, estimator, shifted_there)
    elif core_codes:
        # the codes shifted by one with the marker code 0 (`_lp_core_codes`: `lp_fit_run` then sees the door's
        # numbering), into the member's own words for this fit, with the presence check in the same pass
        classes = given
        marker_word = 0
        shifted = List[Int32](length=rows, fill=Int32(0))
        _lp_core_codes(call[].y.data, rows, given, estimator, Int(shifted.unsafe_ptr()))
        y_codes = Int(shifted.unsafe_ptr())
    else:
        if marker >= given or (marker >= 0 and given < 2 and not admitted):
            raise Error("ValueError: a " + estimator + " member's unlabeled marker is not one of its " + String(given)
                        + " class codes")
        classes = given - 1 if marker >= 0 else given
        marker_word = marker if marker >= 0 else given
        if not admitted:
            # A caller whose codes are not its own encoder's (a fold, a draw): the presence pass. The public
            # adapter's codes are its encoder's (LP_CODES_ADMITTED): no pass, as the estimator's door made none.
            _lp_codes_check(call[].y.data, rows, given, marker, estimator)
    var k = xn_semi_knn_k(slot[].lp_neighbors, rows) if slot[].lp_knn else 0
    slot[].fitted = False
    slot[].proba32 = List[Float32]()
    slot[].proba64 = List[Float64]()
    # Borrow the rows (LIFETIME, as LocalOutlierFactor: the door publishes the
    # admitted X itself as X_); a copy a previous import or export left is dropped, a resident slot freed
    # (THE FITTED-ROWS SLOT: a fold fit's `_rows_fold_op` keeps the new one after this returns).
    _rows_dev_free(slot)
    slot[].fit_rows = List[Float32]()
    slot[].rows_addr = call[].x.data
    # At least one word: with zero classes (the all-unlabeled y above) the final argmax reads word 0 of each
    # row, as the door's (n, 0) array was read; never a null address. rows * classes >= 1 otherwise: unchanged.
    slot[].lp_dist = List[Float32](length=max(rows * classes, 1), fill=Float32(0.0))
    slot[].lp_codes = List[Int32](length=rows, fill=Int32(0))
    var request = LpFitRequest(call[].x.data, y_codes, Int(slot[].lp_dist.unsafe_ptr()),
        Int(slot[].lp_codes.unsafe_ptr()), rows, features, classes, marker_word,
        slot[].kind == XNEIGHBORS_KIND_LABEL_SPREADING, slot[].lp_knn, k, slot[].lp_kernel, slot[].lp_gamma,
        slot[].lp_raw, slot[].lp_weight, slot[].lp_alpha, slot[].lp_tol, slot[].lp_max_iter, slot[].lp_unfused)
    var steps = _steps(call)
    var outcome = lp_fit_run(XnDriver(call[].route.entry.call), request, steps)
    _ = len(shifted)  # the shifted codes are read by the run above through their address: kept alive past it
    _ = shifted_there.given()  # (or through their slot's word)
    if outcome.status != 0:
        admitted_finite_refuse(outcome.status, estimator)
    if core_codes and classes == 0:
        # THE ALL-UNLABELED y of the schema form: the door's run above, then the refusal its transduction_ decode
        # raised through the empty classes_ (the state stays unfitted; the door had published the fit's fields)
        raise Error("IndexError: list index out of range")
    slot[].rows = rows
    slot[].features = features
    slot[].classes = classes
    slot[].lp_k = k
    slot[].lp_iterations = outcome.iterations
    slot[].lp_loop_ns = outcome.loop_ns
    slot[].fitted = True


def _lp_request(slot: _SlotPtr, call: _CallPtr, want_labels: Bool) raises -> LpQueryRequest:
    """`lp_query_unpack`'s words (bindings/neighbors_lp_query_unpack.mojo)
    over the fitted state: the query reads the unfused arm only on the
    compact kNN graph, the image's dense-proba operation only
    on the RBF kernel. `q`, `dst` / `labels` are set by the caller."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: call fit before predict")
    _whole(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")
    var knn = slot[].lp_knn
    var unfused = knn and slot[].lp_unfused
    var kind = 0 if knn else slot[].lp_kernel
    var gamma = 0.0 if knn else slot[].lp_gamma
    var fused = (not knn) and slot[].lp_fused
    return LpQueryRequest(call[].x.data, slot[].rows_addr, Int(slot[].lp_dist.unsafe_ptr()), 0, 0, call[].x.rows,
        slot[].rows, slot[].features, slot[].classes, knn, slot[].lp_k, kind, gamma, fused, want_labels, unfused)


def _steps(call: _CallPtr) raises -> XnSteps:
    """Where the operations of a label propagation's fit or query leave what the next one reads (lane w1149): slots of the
    device on a GPU route with the hand-off store (each step came down, and went up again), else host scratch."""
    var steps = XnSteps()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if member_handoff_route(call[].route):
            steps.stay(call[].route)
    return steps^


def _lp_predict(slot: _SlotPtr, call: _CallPtr) raises:
    var estimator = _name(slot)
    var request = _lp_request(slot, call, True)
    var rows = request.rows
    _dense(call[].dst, MEMBER_I32, "the prediction buffer (class codes)", estimator)
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one class code per row of X")
    if rows == 0:
        return
    request.labels = call[].dst.data
    var steps = _steps(call)
    var status = lp_query_run(XnDriver(call[].route.entry.call), request, steps)
    if status != 0:
        admitted_finite_refuse(status, estimator)
    var marker = slot[].lp_marker
    if marker < 0 or (slot[].lp_flags & LP_FITTED_CODES) != 0:
        # No marker, or the caller decodes the fitted classes' codes itself (LP_FITTED_CODES): as written.
        return
    # THE UNLABELED MARKER: a fitted class c at or above the marker is the caller's code c + 1 (parallel over
    # the rows).
    var dst = call[].dst.data
    var tasks = max(host_predict_task_count_work(rows, rows), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _shift(t: Int) {imm dst, imm rows, imm chunk, imm marker}:
        var d = _I32P(unsafe_from_address=dst)
        for i in range(t * chunk, min((t + 1) * chunk, rows)):  # member predict: this task's rows
            var code = Int(d.unsafe_load(i))
            if code >= marker:
                d.unsafe_store(i, Int32(code + 1))

    if tasks <= 1:
        _shift(0)
    else:
        host_parallelize(_shift, tasks)


def _lp_proba(slot: _SlotPtr, call: _CallPtr) raises:
    """predict_proba: float32 rows x classes (the image's width); a float64
    buffer is filled from the state's float32 scratch (grown once), cast in
    parallel over rows."""
    var estimator = _name(slot)
    var request = _lp_request(slot, call, False)
    var rows = request.rows
    var classes = slot[].classes
    var asked_wide = call[].dst.dtype == MEMBER_F64
    _dense(call[].dst, MEMBER_F64 if asked_wide else MEMBER_F32, "the probability buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != classes:
        raise Error("ValueError: the probability buffer holds one row of " + String(classes)
            + " class probabilities per row of X")
    var count = rows * classes
    if count == 0:
        return
    var target = call[].dst.data
    if asked_wide:
        if len(slot[].proba32) < count:
            slot[].proba32 = List[Float32](length=count, fill=Float32(0.0))
        target = Int(slot[].proba32.unsafe_ptr())
    request.dst = target
    var steps = _steps(call)
    var status = lp_query_run(XnDriver(call[].route.entry.call), request, steps)
    if status != 0:
        admitted_finite_refuse(status, estimator)
    if not asked_wide:
        return
    var src = target
    var dst = call[].dst.data
    var tasks = max(host_predict_task_count_work(rows, count), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def _cast(t: Int) {imm src, imm dst, imm rows, imm classes, imm chunk}:
        var lo = t * chunk * classes
        var hi = min((t + 1) * chunk, rows) * classes
        var s = _F32P(unsafe_from_address=src)
        var d = _F64P(unsafe_from_address=dst)
        for i in range(lo, hi):  # member predict_proba: this task's words
            d.unsafe_store(i, Float64(s.unsafe_load(i)))

    if tasks <= 1:
        _cast(0)
    else:
        host_parallelize(_cast, tasks)


def _lp_export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this
    state's next fit, import or free (the borrowed rows are copied here)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # THE LIFETIME RULE: the borrowed fit rows, once; no view is answered.
        _lof_own_rows(slot, call, False)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _LP_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has four fitted blocks")
        block = LP_BLOCK_ROWS + block
    if block == LP_BLOCK_ROWS:
        _lof_own_rows(slot, call, True)
        call[].dst = MemberMatrix(_rows_view(slot), slot[].rows, slot[].features)
    elif block == LP_BLOCK_DISTRIBUTIONS:
        call[].dst = MemberMatrix(Int(slot[].lp_dist.unsafe_ptr()), slot[].rows, slot[].classes)
    elif block == LP_BLOCK_TRANSDUCTION:
        if len(slot[].lp_codes) != slot[].rows:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an imported " + estimator + " state holds no transduction codes")
        call[].dst = MemberMatrix(Int(slot[].lp_codes.unsafe_ptr()), 1, slot[].rows, MEMBER_I32)
    elif block == LP_BLOCK_SCALARS:
        slot[].lp_scalars[0] = Float64(slot[].lp_iterations)
        slot[].lp_scalars[1] = Float64(slot[].features)
        call[].dst = MemberMatrix(Int(slot[].lp_scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == LP_BLOCK_LOOP:
        # `fit_loop_` (lane typed-core-L4 wave 5): the fit's iterations and loop milliseconds, the door's FitLoop.
        if slot[].lp_loop_ns < 0:
            # a loaded state ran no fit loop: scikit-learn's words for an attribute it does not have
            raise Error("AttributeError: '" + estimator + "' object has no attribute 'fit_loop_'")
        slot[].lp_loop[0] = Float64(slot[].lp_iterations)
        slot[].lp_loop[1] = FitLoop(slot[].lp_iterations, slot[].lp_loop_ns, True).milliseconds()
        call[].dst = MemberMatrix(Int(slot[].lp_loop.unsafe_ptr()), 1, 2, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _LP_BLOCKS
    call[].classes = slot[].classes


def _lp_import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in (the rows, the label distributions, the
    optional transduction codes, the scalars); MEMBER_IMPORT_DONE completes
    the state (the class count is the distributions' width)."""
    var estimator = _name(slot)
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    if block == LP_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the scalars", estimator)
        if count != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member's scalars are two float64 words (n_iter, features)")
        slot[].fitted = False
        slot[].lp_iterations = Int(_F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0])
        slot[].lp_loop_ns = -1  # an import carries no fit loop (LP_BLOCK_LOOP refuses)
    elif block == LP_BLOCK_TRANSDUCTION:
        _dense(call[].x, MEMBER_I32, "the transduction codes", estimator)
        slot[].fitted = False
        slot[].lp_codes = List[Int32](length=count, fill=Int32(0))
        unsafe_memcpy(dest=slot[].lp_codes.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
    elif block == LP_BLOCK_ROWS or block == LP_BLOCK_DISTRIBUTIONS:
        _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        slot[].fitted = False
        var words = List[Float32](length=count, fill=Float32(0.0))
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == LP_BLOCK_ROWS:
            _rows_dev_free(slot)
            slot[].fit_rows = words^
            slot[].rows_addr = Int(slot[].fit_rows.unsafe_ptr())
            slot[].rows = call[].x.rows
            slot[].features = call[].x.cols
        else:
            slot[].lp_dist = words^
            slot[].classes = call[].x.cols
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var rows = slot[].rows
    if (rows == 0 or slot[].features == 0 or len(slot[].fit_rows) != rows * slot[].features
            or slot[].classes < 1 or len(slot[].lp_dist) != rows * slot[].classes):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its rows and one label distribution per row")
    if len(slot[].lp_codes) != 0 and len(slot[].lp_codes) != rows:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member holds one transduction code per fitted row")
    slot[].lp_k = xn_semi_knn_k(slot[].lp_neighbors, rows) if slot[].lp_knn else 0
    slot[].proba32 = List[Float32]()
    slot[].proba64 = List[Float64]()
    slot[].fitted = True


# ------------------------------------------------------------ dispatch


comptime _NC_EUCLIDEAN = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION
    | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_CLASSIFIER)
comptime _NC_MANHATTAN = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_CLASSIFIER


# MEMBER_CAN_TEST_ROWS, per kind (MEMBER-ABI-V2 item 25: set only where every
# published operation of the kind refuses non-finite words itself):
#   NearestCentroid: none: bit clear. Its fit and its fused queries return
#     the deferred finite word (`_nc_fit` / `_nc_predict` / `_nc_decision` /
#     `_nc_proba` below), but `nc_labels_run` on the unfused entries defers
#     nothing (neighbors/nearest_centroid_run.mojo:140-166: status 0), and
#     the fused choice depends on the image and the row count.
#   LocalOutlierFactor (both kinds): SET. Fit (`lof_fit_run`,
#     neighbors/lof_run.mojo:64) and every query (`lof_query_run`, :130) take
#     the finite word of the distance entry on BOTH the tiled and the
#     unfused path (core/lof_plan.mojo:73-94 `select`: the status word is a
#     parameter of `sqdist` and of `knn_sq` / `knn_sq_tiled`), refused by
#     `admitted_finite_refuse` in `_lof_fit` and `_lof_query`.
#   OneClassSVM, KernelPCA, PolynomialCountSketch, AdditiveChi2Sampler,
#   SkewedChi2Sampler, KNNImputer, SVGP: none: bit clear (their RUN calls
#     return no finite word; KNNImputer admits NaN as missing by design and
#     its RUN applies no infinity rule).
comptime _LOF_NOVELTY = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE_SAMPLES
    | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_TEST_ROWS)
comptime _LOF_OUTLIER = (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT   # fit_predict: FIT + fit_output
    | MEMBER_CAN_TEST_ROWS
    | MEMBER_CAN_PREDICT)  # w520-s2: kneighbors / kneighbors_graph (PREDICT queries); a plain predict stays refused
                           # in scikit-learn's novelty words by `_lof_query` (lof_check_novelty)
comptime _KERNEL_PCA = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
comptime _TRANSFORMER = _KERNEL_PCA   # fit, transform, export, import (fit_output TRANSFORM)
comptime _SVGP = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
comptime _OCSVM = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE_SAMPLES
    | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT)
# LabelPropagation / LabelSpreading: SET for MEMBER_CAN_TEST_ROWS. The fit
# (`lp_fit_run`, neighbors/label_propagation_run.mojo:121/130) and every query
# (`lp_query_run`: the dense proba, the kNN indices or the RBF weights, its
# first operation) return the finite word of X, refused by
# `admitted_finite_refuse` in `_lp_fit`, `_lp_predict` and `_lp_proba`. The
# fit BORROWS X as its fitted rows (LIFETIME, as LocalOutlierFactor).
comptime _LABEL_PROP = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_EXPORT
    | MEMBER_CAN_IMPORT | MEMBER_CAN_CLASSIFIER | MEMBER_CAN_TEST_ROWS)


def _fold_kind(kind: Int) -> Bool:
    """The kinds whose every read of X is an upload through the device ops'
    `_buf` (x_neighbors/device_ops.mojo, THE FOLD X WORD) during the call,
    with no host read of X and no borrow of X past the call (lane
    vdf-scope-cluster3): NearestCentroid. LocalOutlierFactor and KernelPCA
    keep their fold's rows in THE FITTED-ROWS SLOT (`_rows_fold_op`, lane
    vdf-scope-cluster5), as LabelPropagation / LabelSpreading (lane vdf-scope-cluster6); a KNNImputer
    borrows the fit X as its fitted rows; OneClassSVM gathers its support vectors from host X
    (core/ocsvm_plan.mojo `oc_take_rows_into`); the samplers and SVGP are
    left on the host gather (vdf-scope-cluster3-RESULT.md)."""
    return kind == XNEIGHBORS_KIND_NEAREST_CENTROID


def _fold_bits(call: _CallPtr) -> Int:
    """MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE on a GPU route whose image
    ships the x_prep family store (the fold's rows taken there), else 0:
    the CPU column keeps its host path (the caller gathers)."""
    if call[].route.device == DEVICE_GPU and member_fold_store_ready(call):
        return MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
    return 0


def _handed_bits(call: _CallPtr) -> Int:
    """`_fold_bits` of a kind whose queries read X through the same uploads and test it there (NearestCentroid,
    LabelPropagation, LabelSpreading): a hand-off X too (lane w833; `MemberHanded` in the ABI entry)."""
    var bits = _fold_bits(call)
    # (and a hand-off dst, lane w1041: every operation's one download takes a slot, x_neighbors/device_ops.mojo `_down`)
    return bits | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT if bits != 0 else 0


def _transformer_bits(slot: _SlotPtr, call: _CallPtr) -> Int:
    """THE DEVICE HAND-OFF of the transformer kinds (KernelPCA, KernelCenterer, PolynomialCountSketch, the two chi2
    samplers, KNNImputer; lane w1042) on a GPU route with the hand-off store: every x_neighbors op of their transforms
    uploads its rows through `_buf` and downloads its result through `_down` (x_neighbors/device_ops.mojo), which read
    and write a slot, so a transform reads a hand-off X and leaves its output in a hand-off dst, and a fit reads a hand-off
    X; the two that keep the fit's rows, a KernelPCA and a KNNImputer without a masked copy, keep a device copy of them
    (`_handed_fit_kept`; audit w1042a: they were fitted on host rows, which they borrow); a KernelPCA's fit with
    fit_inverse_transform=True hands that copy to its pre-image ridge as the targets (`_kp_fit_inverse`).
    SkewedChi2Sampler's one-call `fast` form reads and writes a slot too (x_neighbors/kfeat_dev.mojo, lane w1144)."""
    var kind = slot[].kind
    if (kind != XNEIGHBORS_KIND_KERNEL_PCA and kind != XNEIGHBORS_KIND_PCS and kind != XNEIGHBORS_KIND_ACHI2
            and kind != XNEIGHBORS_KIND_SCHI2 and kind != XNEIGHBORS_KIND_IMPUTER):
        return 0
    if not member_handoff_route(call[].route):
        return 0
    return MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM


def _lp_fit_bits(slot: _SlotPtr, call: _CallPtr) -> Int:
    """THE DEVICE HAND-OFF of a LabelPropagation's and a LabelSpreading's fit (lane w1090i) on a GPU route with the hand-off
    store: X and y in slots. X is read through the ops' uploads alone (`_rows_fold_kind`), and the state keeps a device
    copy of the fit's rows of its own (`_handed_fit_kept`), as a fold's fit does; y, the core's codes with -1 for a row of
    no label (LP_UNLABELED_CODES, the schema's form), is counted and numbered where it lies (`_lp_core_codes_there`). A few
    compares, once per capability question and per fit given a slot."""
    if (not _lp_kind(slot[].kind) or (slot[].lp_flags & LP_UNLABELED_CODES) == 0
            or not member_handoff_route(call[].route)):
        return 0
    return MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT


def _fit_x_bits(slot: _SlotPtr, call: _CallPtr) -> Int:
    """MEMBER_DEVICE_X_FIT of a NearestCentroid, a LocalOutlierFactor by any search and a OneClassSVM (lane w1132) on a GPU
    route with the hand-off store: their fits read X through the ops' uploads alone, as a fold's fit does (`_nc_fold_op`,
    `_rows_fold_op`). A LocalOutlierFactor keeps a device copy of the rows (`_handed_fit_kept`); the other two keep words of
    their own. A precomputed kernel's matrix too (lane w1144): the solve and the support columns' take read it through the
    same uploads (x_neighbors/ocsvm_dev.mojo `op_ocsvm`, x_neighbors/device_ops.mojo `op_take_cols`), and its fit keeps no
    row of it. A few compares, once per capability question and per fit given a slot."""
    var kind = slot[].kind
    if kind == XNEIGHBORS_KIND_SVGP:
        # (lane w1132b) its two ops, the inducing rows' gather and the variational fit, put X and y up through `_buf` and
        # `_up_direct` (x_neighbors/iter_device.mojo), which take a slot's word; the state keeps words of its own
        return MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT if member_handoff_route(call[].route) else 0
    if not _fold_kind(kind) and kind != XNEIGHBORS_KIND_LOF and kind != XNEIGHBORS_KIND_OCSVM:
        return 0
    if _fold_bits(call) == 0 or not member_handoff_route(call[].route):
        return 0
    # (lane w1132b) and a NearestCentroid's class codes: every op that reads them uploads through `_buf_i`, which takes a
    # slot's word, the class counts' too; and a OneClassSVM's sample weights, whose positive rows are picked on the device
    # (x_neighbors/device_ops.mojo `op_pos_compact`)
    # (lane w1179) and the queries of LocalOutlierFactor's kneighbors and kneighbors_graph, which every search of `_lof_search`
    # reads through the same uploads
    return MEMBER_DEVICE_X_FIT | (MEMBER_DEVICE_Y_FIT if _fold_kind(kind) else (
        MEMBER_DEVICE_W_FIT if kind == XNEIGHBORS_KIND_OCSVM else MEMBER_DEVICE_X_QUERY))


def _codes_bits(slot: _SlotPtr, call: _CallPtr) -> Int:
    """MEMBER_DEVICE_DST_CODES (lane w1132b) of the kinds whose predict ends in one download of int32 words
    (x_neighbors/device_ops.mojo `_down_i`, which takes a slot's word): NearestCentroid's and the label propagations' class
    codes, LocalOutlierFactor's and OneClassSVM's -1 and 1. Not a label propagation whose codes are moved past an unlabeled
    marker on the host (`_lp_predict`). A few compares, once per capability question."""
    var kind = slot[].kind
    if (not _fold_kind(kind) and not _lp_kind(kind) and kind != XNEIGHBORS_KIND_LOF and kind != XNEIGHBORS_KIND_OCSVM) or (
            _lp_kind(kind) and slot[].lp_marker >= 0 and (slot[].lp_flags & LP_FITTED_CODES) == 0):
        return 0
    return MEMBER_DEVICE_DST_CODES if member_handoff_route(call[].route) else 0


def _entry_tests(call: _CallPtr) raises -> Bool:
    """Whether the entries of this call test the hand-off X they upload (`MemberHanded`): every kind's do but a OneClassSVM's
    queries, whose X the host admission tests (core/member_host_surface.mojo `member_host_handed_flags`). One compare for a
    host X."""
    if not member_is_handoff(call[].x) or call[].state == 0:
        return True
    return _STORE.state(call[].state)[].kind != XNEIGHBORS_KIND_OCSVM


def _handed_fit_kept(slot: _SlotPtr, call: _CallPtr) raises:
    """The fit of a KernelPCA, of a LabelPropagation or a LabelSpreading, of a LocalOutlierFactor (lane w1132), or of a
    KNNImputer without a masked copy, on rows in
    a caller's hand-off slot (`x.data` is
    the slot's word; audit w1042a). The state keeps its fit's rows and the caller frees its slot when the fit returns, so
    the rows are copied into a slot of the state's own first (n x d float32 words, one gather of every column on the
    device: only the d column numbers cross), the fit reads that copy, and it becomes THE FITTED-ROWS SLOT, as a fold's
    does (`_rows_fold_op`). A fit that raises frees it with `own` and leaves the state unfitted. Before: the rows came home
    for the fit and went up again at it and at every later transform. Once per such fit."""
    var given = call[].x
    var own = HandedSlot()
    var word = own.make(call[].route, given.rows, given.cols)
    member_handoff_columns(call[].route, member_word_view(given.data, given.rows, given.cols),
                           member_identity_columns(given.cols), own.slot.view(), 0, 1.0)
    call[].x = MemberMatrix(word, given.rows, given.cols)  # (the ABI entry's `restore` puts the caller's view back)
    try:
        _rows_fold_dispatch(slot, call, MEMBER_OP_FIT)
    except error:
        slot[].fitted = False
        slot[].rows_addr = 0
        raise error^
    if slot[].rows_addr == word:
        slot[].rows_store = own.slot.store
        slot[].rows_slot = own.slot.slot
        own.slot.slot = -1  # (the state's from here: this value's end frees nothing)
    _ = own.given()  # the slot is read up to here


def _nc_fold_op(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """A NearestCentroid FIT / PREDICT / DECISION / PREDICT_PROBA over the
    rows `call.row_index` of the WHOLE host X (MEMBER_CAN_ROW_INDEX |
    MEMBER_CAN_SCOPE, lane vdf-scope-cluster3; the pattern of
    core/logistic_member.mojo `_fold_op`): X found in the caller's scope's
    x_prep cache, or put ONCE and published with the pin (THE PIN RULE:
    `call.pin_kept`), or, outside a scope, put into a slot this call owns;
    the fold's rows taken ON THE DEVICE into a fresh slot
    (`member_fold_x_open`), and every device op of the RUN uploads them
    from there (THE FOLD X WORD at `_buf`): no host gather of X, no per-fold
    upload of X. The fit's class codes are y's rows taken through the same
    index on the host (4-byte words, bit for bit, row chunks across the
    host's cores). Same rows in the same order as the host gather: the same
    bytes as the host-index path and the CPU column. The call's views are
    restored and the fold slot freed whether the operation returns or
    raises. The fitted state keeps only its own words (centroids, std,
    deviations, priors): nothing points into the slot after the call."""
    if not _fold_kind(slot[].kind):
        raise Error("TypeError: a " + _name(slot) + " member reads whole host views (no row or column index)")
    var estimator = _name(slot)
    var x = call[].x
    var y = call[].y
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[Int32]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if operation == MEMBER_OP_FIT:
            _dense(y, MEMBER_I32, "y (class codes)", estimator)
            if y.rows != x.rows or y.cols != 1:
                raise Error("X and y have different numbers of rows")
            host_y = List[Int32](length=max(fold.rows, 1), fill=Int32(0))
            member_fold_take_view(y, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
            call[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1, MEMBER_I32)
        call[].row_index = MemberMatrix()
        if operation == MEMBER_OP_FIT:
            _nc_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _nc_predict(slot, call)
        elif operation == MEMBER_OP_DECISION:
            _nc_decision(slot, call)
        else:
            _nc_proba(slot, call)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].row_index = index
    member_fold_x_finish(fold, estimator, failure^)
    _ = host_y^


def _capabilities(slot: _SlotPtr) -> Int:
    # MEMBER_BORROWS_FIT, kind-exact: LocalOutlierFactor, KernelPCA and a
    # KNNImputer without a masked copy read the caller's fit X as their
    # fitted rows until an export of the rows block, or MEMBER_EXPORT_OWN,
    # copied them. Every other kind owns its fitted words.
    if slot[].kind == XNEIGHBORS_KIND_LOF:
        return (_LOF_NOVELTY if slot[].novelty else _LOF_OUTLIER) | MEMBER_BORROWS_FIT
    if slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA and slot[].kp_center:
        # KernelCenterer (lane w550-a1): fit, transform, export, import; it keeps no rows, so it borrows nothing
        return _TRANSFORMER
    if slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA and slot[].kp_inverse:
        # fit_inverse_transform=True (lane w7-core): inverse_transform served; no fold of device rows (the pre-image
        # fit reads X's host words as its targets, so the caller gathers a fold's host rows: `_kp_folds`)
        return _TRANSFORMER | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_BORROWS_FIT
    if slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA or (slot[].kind == XNEIGHBORS_KIND_IMPUTER and not slot[].im_mask):
        return _TRANSFORMER | MEMBER_BORROWS_FIT
    if slot[].kind == XNEIGHBORS_KIND_OCSVM:
        return _OCSVM
    if slot[].kind == XNEIGHBORS_KIND_SVGP:
        return _SVGP
    if (slot[].kind == XNEIGHBORS_KIND_PAGERANK or slot[].kind == XNEIGHBORS_KIND_LOUVAIN
            or slot[].kind == XNEIGHBORS_KIND_LEIDEN):
        return MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    if slot[].kind == XNEIGHBORS_KIND_PAGA or slot[].kind == XNEIGHBORS_KIND_PHENOGRAPH:
        return MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT  # lane META-SAVE: IMPORT served
    if slot[].kind == XNEIGHBORS_KIND_LABEL_PROPAGATION or slot[].kind == XNEIGHBORS_KIND_LABEL_SPREADING:
        return _LABEL_PROP | MEMBER_BORROWS_FIT
    if (slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA or slot[].kind == XNEIGHBORS_KIND_PCS
            or slot[].kind == XNEIGHBORS_KIND_ACHI2 or slot[].kind == XNEIGHBORS_KIND_SCHI2
            or slot[].kind == XNEIGHBORS_KIND_IMPUTER):
        return _TRANSFORMER
    return _NC_EUCLIDEAN if slot[].euclidean else _NC_MANHATTAN


def _new(call: _CallPtr) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an XNeighbors member takes its kind as the first parameter")
    var words = _F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=0])
    if Float64(kind) != words[unsafe_offset=0] or kind < 0 or kind >= XNEIGHBORS_KIND_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown XNeighbors member kind")
    if kind == XNEIGHBORS_KIND_NEAREST_CENTROID:
        if call[].param_count < 6:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NearestCentroid member takes six parameters (kind, metric, priors, "
                + "shrink_threshold, fused, wide) and the given priors")
        if words[unsafe_offset=1] != 0.0 and words[unsafe_offset=1] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown NearestCentroid metric code")
        if words[unsafe_offset=2] != 0.0 and words[unsafe_offset=2] != 1.0 and words[unsafe_offset=2] != 2.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown NearestCentroid priors code")
        if (words[unsafe_offset=2] == 2.0) != (call[].param_count > 6):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NearestCentroid given priors come as words 6 .. 6 + classes")
    elif kind == XNEIGHBORS_KIND_OCSVM:
        if call[].param_count != 14:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a OneClassSVM member takes fourteen parameters (kind, kernel, nu, degree, "
                + "coef0, gamma mode, gamma, max_iter cap, tol, solve, fast, fused labels, reserved, precomputed)")
        if words[unsafe_offset=13] != 0.0 and words[unsafe_offset=9] != Float64(OC_SOLVE_GRAM):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a precomputed OneClassSVM member solves on its Gram matrix")
        if words[unsafe_offset=5] != 0.0 and words[unsafe_offset=5] != 1.0 and words[unsafe_offset=5] != 2.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown OneClassSVM gamma code")
    elif kind == XNEIGHBORS_KIND_KERNEL_PCA:
        if call[].param_count != 12 and call[].param_count != _KC_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelPCA member takes twelve parameters (kind, kernel, n_components, "
                + "auto solver, resident, gamma given, gamma, degree, coef0, remove_zero_eig, fit_inverse_transform, "
                + "alpha), and a KernelCenterer member a thirteenth (1)")
        if call[].param_count == _KC_WORDS and (words[unsafe_offset=12] != 1.0 or words[unsafe_offset=1] >= 0.0 or words[unsafe_offset=10] != 0.0):
            # lane w550-a1: KernelCenterer is the centering of a precomputed kernel alone
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KernelCenterer member's words are a precomputed kernel (-1), no pre-image map "
                + "and word 12 = 1")
    elif kind == XNEIGHBORS_KIND_PCS:
        if call[].param_count != 6:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PolynomialCountSketch member takes six parameters (kind, gamma, degree, "
                + "coef0, n_components, the seed's bits)")
        _ = pcs_options(Int(words[unsafe_offset=2]), Int(words[unsafe_offset=4]))
    elif kind == XNEIGHBORS_KIND_ACHI2:
        if call[].param_count != 5:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AdditiveChi2Sampler member takes five parameters (kind, sample_steps, "
                + "interval, interval valid, device scan)")
    elif kind == XNEIGHBORS_KIND_SCHI2:
        if call[].param_count != 5:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SkewedChi2Sampler member takes five parameters (kind, n_components, "
                + "skewedness, seed word, one-call transform)")
    elif kind == XNEIGHBORS_KIND_IMPUTER:
        if call[].param_count != 10:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KNNImputer member takes ten parameters (kind, n_neighbors, distance, "
                + "mask, missing value, keep_empty_features, add_indicator, uncompact, reserved, lean)")
        # n_neighbors below 1 fits and is refused at transform, as the door (lane mf-nbr6).
    elif kind == XNEIGHBORS_KIND_SVGP:
        if call[].param_count != 10:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SVGP member takes ten parameters (kind, n_inducing, gamma, "
                + "kernel_variance, noise_variance, jitter, reserved, inducing address, inducing rows, "
                + "inducing columns)")
    elif kind == XNEIGHBORS_KIND_PAGERANK:
        if call[].param_count != _PR_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PageRank member takes fourteen parameters (kind, max_iter, tol, binary, alpha, "
                + "csr, indptr, indices, vals, nnz, n, personalization, dangling, nstart)")
    elif kind == XNEIGHBORS_KIND_PHENOGRAPH:
        if call[].param_count != _PH_WORDS and call[].param_count != _PH_WORDS_FULL:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PhenoGraph member takes sixteen parameters (kind, k, csr, indptr, indices, "
                + "nnz, n, prune, algo, weighted, resolution, q_tol, n_iterations, quality, seed bits, "
                + "min_cluster_size), or twenty (then: directed, the Gaussian kernel, the distances' address, the "
                + "metric)")
    elif kind == XNEIGHBORS_KIND_PAGA:
        if call[].param_count != _PA_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PAGA member takes seven parameters (kind, csr, indptr, indices, nnz, n, "
                + "labels)")
    elif kind == XNEIGHBORS_KIND_LEIDEN:
        if call[].param_count != _LD_WORDS and call[].param_count != _LD_WORDS_ASYM:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Leiden member takes twelve parameters (kind, n_iterations, quality, seed bits, "
                + "resolution, labels by size, csr, indptr, indices, vals, nnz, n), or thirteen (then: how an "
                + "asymmetric adjacency is served)")
    elif kind == XNEIGHBORS_KIND_LOUVAIN:
        if call[].param_count != _LV_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Louvain member takes eleven parameters (kind, max_level, resolution, "
                + "threshold, labels by size, csr, indptr, indices, vals, nnz, n)")
    elif kind == XNEIGHBORS_KIND_LABEL_PROPAGATION or kind == XNEIGHBORS_KIND_LABEL_SPREADING:
        if call[].param_count != _LP_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelPropagation / LabelSpreading member takes fourteen parameters (kind, "
                + "knn, n_neighbors, rbf kernel code, gamma, raw graph, clamp weight, alpha, tol, max_iter, "
                + "unfused, reserved, dense proba, unlabeled marker)")
        if words[unsafe_offset=1] != 0.0 and words[unsafe_offset=1] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown LabelPropagation graph code")
    else:
        if call[].param_count != 7 and call[].param_count < _LOF_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LocalOutlierFactor member takes seven parameters (kind, n_neighbors, "
                + "novelty, contamination auto, contamination, unfused, algorithm), or nine (the metric code, p) and "
                + "metric_params' words")
        local_check_n_neighbors(Int(words[unsafe_offset=1]))
    call[].state = _mint(words, call[].param_count)


def _outputs(kind: Int, classes: Int, call: _CallPtr) raises:
    """OUTPUTS of a kind: NearestCentroid answers `classes` (proba),
    1 or `classes` (decision), 1 (predict); the outlier detectors one column
    and no classes."""
    if kind == XNEIGHBORS_KIND_LABEL_PROPAGATION or kind == XNEIGHBORS_KIND_LABEL_SPREADING:
        # predict_proba `classes` columns, predict one code; no decision.
        call[].classes = classes
        call[].out_cols = classes if call[].flags == MEMBER_OP_PREDICT_PROBA else 1
        return
    if kind == XNEIGHBORS_KIND_NEAREST_CENTROID:
        call[].classes = classes
        if call[].flags == MEMBER_OP_PREDICT_PROBA:
            call[].out_cols = classes
        elif call[].flags == MEMBER_OP_DECISION:
            call[].out_cols = 1 if classes == 2 else classes
        else:
            call[].out_cols = 1
        return
    if kind < 0 or kind >= XNEIGHBORS_KIND_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown XNeighbors member kind")
    call[].classes = 0
    call[].out_cols = 1


def _out_dtype(kind: Int, asked: Int) -> Int:
    """The element type of `dst` for the asked operation of a kind:
    NearestCentroid's predict writes int32 class codes; LocalOutlierFactor's
    and OneClassSVM's predict (and fit_predict) int64 labels; every other
    output float32 (NearestCentroid's predict_proba also takes a float64
    buffer when the caller hands one)."""
    if asked == MEMBER_OP_PREDICT or asked == MEMBER_OP_FIT:
        if (kind == XNEIGHBORS_KIND_NEAREST_CENTROID or kind == XNEIGHBORS_KIND_LABEL_PROPAGATION
                or kind == XNEIGHBORS_KIND_LABEL_SPREADING):
            return MEMBER_I32
        if kind == XNEIGHBORS_KIND_LOF or kind == XNEIGHBORS_KIND_OCSVM:
            return MEMBER_I64
    return MEMBER_F32


def _xneighbors_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_SQUARE | MEMBER_READS_RESULT_THERE | MEMBER_READS_FIT_MARKS
        if call[].state == 0:
            return (_NC_EUCLIDEAN | _LOF_NOVELTY | _OCSVM | _TRANSFORMER | _SVGP | _LABEL_PROP | MEMBER_BORROWS_FIT
                | MEMBER_CAN_INVERSE_TRANSFORM | _fold_bits(call))
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if _rows_fold_kind(held[].kind) and _kp_folds(held):
            # THE FITTED-ROWS SLOT (lane vdf-scope-cluster5): a state whose rows are resident borrows nothing.
            # (lane w833) LocalOutlierFactor's and OneClassSVM's queries read X through the same uploads
            var handed = (_lp_kind(held[].kind) or held[].kind == XNEIGHBORS_KIND_LOF
                          or held[].kind == XNEIGHBORS_KIND_OCSVM)
            var bits = _capabilities(held) | (_handed_bits(call) if handed else _fold_bits(call))
            if held[].rows_slot >= 0:
                bits = bits & ~MEMBER_BORROWS_FIT
            return (bits | _transformer_bits(held, call) | _lp_fit_bits(held, call) | _fit_x_bits(held, call)
                    | _codes_bits(held, call))
        if held[].kind == XNEIGHBORS_KIND_SVGP or held[].kind == XNEIGHBORS_KIND_LOF:
            # SVGP's query uploads X through `_buf`, a tree LocalOutlierFactor's through `space_tree_knn_device_into`:
            # both read a slot's word as a host address (lane w833)
            # (their float32 answers go down through `_down`, which takes a slot's word too: lane w1041)
            return _capabilities(held) | _codes_bits(held, call) | _fit_x_bits(held, call) | (
                (MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT) if member_handoff_route(call[].route) else 0)
        return (_capabilities(held) | (_handed_bits(call) if _fold_kind(held[].kind) else 0)
                | _transformer_bits(held, call) | _fit_x_bits(held, call) | _codes_bits(held, call))
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _release_slot(call[].state)  # the state's resident rows and lists are freed after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # No state (member_outputs): answer from the NEW words (the kind)
        # and `call.classes`, as a state made from them and fitted would.
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an XNeighbors member takes its kind as the first parameter")
        var asked = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
        call[].out_dtype = _out_dtype(asked, call[].flags)
        if asked == XNEIGHBORS_KIND_KERNEL_PCA:
            # The kept component count is chosen by the fit (rank, zero eigenvalues). lane w3-core: in the core's
            # after-fit words (core/member_present_entry.mojo _WIDTH_AFTER_FIT): a fit_transform ask is then a RESULT
            # the fit sizes (Python's KernelPCA.fit_transform was refused before its fit)
            raise Error("mojolearn: KernelPCA is not fitted yet: its output width is known after its fit")
        if asked == XNEIGHBORS_KIND_ACHI2:
            if call[].param_count != 5:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AdditiveChi2Sampler member takes five parameters")
            call[].classes = 0
            call[].out_cols = xn_achi2_width(call[].x.cols, Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=1]))
            return 0
        if asked == XNEIGHBORS_KIND_IMPUTER:
            if call[].param_count != 10:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a KNNImputer member takes ten parameters")
            var asked_words = _F64P(unsafe_from_address=call[].params)
            if asked_words[unsafe_offset=5] == 0.0 or asked_words[unsafe_offset=6] != 0.0:
                # The kept columns (and the indicator columns) are chosen by the fit.
                raise Error("mojolearn: KNNImputer is not fitted yet: its output width is known after its fit")
            call[].classes = 0
            call[].out_cols = call[].x.cols
            return 0
        if asked == XNEIGHBORS_KIND_SCHI2:
            if call[].param_count != 5:
                # lane fix-classical: five, as its NEW check and the schema's "words": 5 (it said four, so every
                # by-name fit_transform sizing before a state was refused)
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SkewedChi2Sampler member takes five parameters")
            call[].classes = 0
            call[].out_cols = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=1])
            return 0
        if asked == XNEIGHBORS_KIND_PCS:
            if call[].param_count != 6:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PolynomialCountSketch member takes six parameters")
            call[].classes = 0
            call[].out_cols = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=4])  # n_components (the schema's word 4)
            return 0
        _outputs(asked, call[].classes, call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if (operation == MEMBER_OP_OUTPUTS and slot[].kind == XNEIGHBORS_KIND_SVGP
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and (call[].block == SV_QUERY_LATENT or call[].block == SV_QUERY_NOISY)):
        # lane fix-classical (smoke 2afcec3334: "SVGP.predict_y's output is not sized by the core"): predict_f /
        # predict_y asked as themselves by the core's sizing (core/member_host_door.mojo `member_host_call_result`):
        # the mean, one float32 column per X row (`_sv_predict`; the variance, its rank-1 second output, alike).
        # One kind compare for every other OUTPUTS ask
        if not slot[].fitted:
            raise Error("NotFittedError: mojolearn: call fit before predict")
        call[].dst.rows = call[].x.rows
        call[].out_cols = 1
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return 0
    if (operation == MEMBER_OP_OUTPUTS and slot[].kind == XNEIGHBORS_KIND_LOF
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == LOF_QUERY_KNEIGHBORS):
        # w520-s2: LocalOutlierFactor.kneighbors asked as itself by the core's sizing: n_queries x k float32 distances
        # (the int64 ids, its second output, take the same shape); k and its checks as `_lof_kneighbors` reads them
        if not slot[].fitted:
            raise Error("NotFittedError: mojolearn: call fit before kneighbors")
        # (lane w694) X is given when it has rows: the core sizes with X's extents and no words yet (data 0), so
        # `x.given()` sized a given X as None (the fitted rows, the X=None limit)
        # (lane w696: rows or columns, as `_lof_k`: an empty X is a given X)
        var asked_rows = call[].x.rows if (call[].x.rows > 0 or call[].x.cols > 0) else slot[].rows
        call[].dst.rows = asked_rows
        call[].out_cols = _lof_k(slot, call, asked_rows)
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        if member_handoff_route(call[].route):
            member_second_there(call)  # (lane w1179: `_lof_kneighbors` leaves both outputs in slots)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        call[].out_dtype = _out_dtype(slot[].kind, call[].flags)
        if slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA:
            if not slot[].fitted:
                raise Error("NotFittedError: This KernelPCA instance is not fitted yet (its output width is known after its fit)")
            call[].classes = 0
            # inverse_transform answers the fitted width (lane w7-core); every other ask the kept components
            call[].out_cols = slot[].features if call[].flags == MEMBER_OP_INVERSE_TRANSFORM else slot[].kp_kept
            return 0
        if slot[].kind == XNEIGHBORS_KIND_PCS:
            call[].classes = 0
            call[].out_cols = slot[].pc_components
            return 0
        if slot[].kind == XNEIGHBORS_KIND_ACHI2:
            call[].classes = 0
            call[].out_cols = xn_achi2_width(slot[].features if slot[].fitted else call[].x.cols, slot[].ac_steps)
            return 0
        if slot[].kind == XNEIGHBORS_KIND_SCHI2:
            call[].classes = 0
            call[].out_cols = slot[].sc_components
            return 0
        if slot[].kind == XNEIGHBORS_KIND_IMPUTER:
            if not slot[].fitted and (not slot[].im_keep_empty or slot[].im_indicator):
                raise Error("NotFittedError: This KNNImputer instance is not fitted yet (its output width is known after its fit)")
            call[].classes = 0
            call[].out_cols = _im_width(slot, 1) if slot[].fitted else call[].x.cols
            return 0
        _outputs(slot[].kind, slot[].classes if slot[].fitted else call[].classes, call)
        return 0
    if member_is_handoff(call[].x) and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
        # lane w1042: a transformer kind's hand-off X (`_transformer_bits`; PREDICT's group is `MemberHanded`'s): its
        # deferred finite test on the device, then the slot's address word, which the kind's ops upload from
        # (lane w1090i: a label propagation's fit too, X and y, `_lp_fit_bits`; its first op tests the X it uploads)
        var handed = _transformer_bits(slot, call) | _lp_fit_bits(slot, call) | _fit_x_bits(slot, call)
        if (handed & (MEMBER_DEVICE_X_FIT if operation == MEMBER_OP_FIT else MEMBER_DEVICE_X_TRANSFORM)) == 0:
            raise Error("TypeError: a " + _name(slot) + " member reads host rows in this operation")
        var saved = member_handoff_enter(call, _name(slot), _lp_kind(slot[].kind))
        try:
            if operation == MEMBER_OP_FIT and (_lp_kind(slot[].kind) or slot[].kind == XNEIGHBORS_KIND_LOF
                                               or (slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA and not slot[].kp_center)
                                               or (slot[].kind == XNEIGHBORS_KIND_IMPUTER and not slot[].im_mask)):
                _handed_fit_kept(slot, call)
            else:
                _ = _xneighbors_member(operation, address)
        finally:
            saved.restore(call)
        return 0
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and _rows_fold_kind(slot[].kind) and _kp_folds(slot) and _rows_fold_operation(slot[].kind, operation)):
        # A fold over the WHOLE host X: its rows taken on the device (lanes vdf-scope-cluster5 / 6).
        _rows_fold_op(slot, call, operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_LABEL_PROPAGATION or slot[].kind == XNEIGHBORS_KIND_LABEL_SPREADING:
        if operation == MEMBER_OP_FIT:
            _lp_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _lp_predict(slot, call)
        elif operation == MEMBER_OP_PREDICT_PROBA:
            _lp_proba(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _lp_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _lp_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_PHENOGRAPH:
        if operation == MEMBER_OP_FIT:
            _ph_fit(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _ph_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _ph_import(slot, call)  # lane META-SAVE
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_PAGA:
        if operation == MEMBER_OP_FIT:
            _pa_fit(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _pa_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _pa_import(slot, call)  # lane META-SAVE
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_LOUVAIN or slot[].kind == XNEIGHBORS_KIND_LEIDEN:
        if operation == MEMBER_OP_FIT:
            _lv_fit(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _lv_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _lv_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_PAGERANK:
        if operation == MEMBER_OP_FIT:
            _pr_fit(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _pr_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _pr_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_SVGP:
        if operation == MEMBER_OP_FIT:
            _sv_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _sv_predict(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _sv_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _sv_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_IMPUTER:
        if operation == MEMBER_OP_FIT:
            _im_fit(slot, call)
        elif operation == MEMBER_OP_TRANSFORM:
            _im_transform(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _im_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _im_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_SCHI2:
        if operation == MEMBER_OP_FIT:
            _sc_fit(slot, call)
        elif operation == MEMBER_OP_TRANSFORM:
            _sc_transform(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _sc_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _sc_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_ACHI2:
        if operation == MEMBER_OP_FIT:
            _ac_fit(slot, call)
        elif operation == MEMBER_OP_TRANSFORM:
            _ac_transform(slot, call, False)
        elif operation == MEMBER_OP_EXPORT:
            _ac_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _ac_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_PCS:
        if operation == MEMBER_OP_FIT:
            _pc_fit(slot, call)
        elif operation == MEMBER_OP_TRANSFORM:
            _pc_transform(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _pc_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _pc_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_KERNEL_PCA:
        if operation == MEMBER_OP_FIT:
            _kp_fit(slot, call)
        elif operation == MEMBER_OP_TRANSFORM:
            _kp_transform(slot, call)
        elif operation == MEMBER_OP_INVERSE_TRANSFORM:
            _kp_inverse(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _kp_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _kp_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_OCSVM:
        if call[].x.data < 0:
            _slot_finite(call, _name(slot))  # a hand-off X: the core's admission tests host rows only (lane w833)
        if operation == MEMBER_OP_FIT:
            _oc_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _oc_query(slot, call, LOF_RESULT_LABELS, "predict")
        elif operation == MEMBER_OP_DECISION:
            _oc_query(slot, call, LOF_RESULT_DECISION, "decision_function")
        elif operation == MEMBER_OP_SCORE_SAMPLES:
            _oc_query(slot, call, LOF_RESULT_SCORES, "score_samples")
        elif operation == MEMBER_OP_EXPORT:
            _oc_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _oc_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if slot[].kind == XNEIGHBORS_KIND_LOF:
        var lof_query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
        if operation == MEMBER_OP_FIT:
            _lof_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT and lof_query and call[].block == LOF_QUERY_KNEIGHBORS:
            _lof_kneighbors(slot, call)  # w520-s2
        elif operation == MEMBER_OP_PREDICT and lof_query and call[].block == LOF_QUERY_KNEIGHBORS_GRAPH:
            _lof_kneighbors_graph(slot, call)  # w520-s2
        elif operation == MEMBER_OP_PREDICT:
            _lof_query(slot, call, LOF_RESULT_LABELS, "predict")
        elif operation == MEMBER_OP_DECISION:
            _lof_query(slot, call, LOF_RESULT_DECISION, "decision_function")
        elif operation == MEMBER_OP_SCORE_SAMPLES:
            _lof_query(slot, call, LOF_RESULT_SCORES, "score_samples")
        elif operation == MEMBER_OP_EXPORT:
            _lof_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _lof_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return 0
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_PREDICT_PROBA)):
        _nc_fold_op(slot, call, operation)
        return 0
    if operation == MEMBER_OP_FIT:
        _nc_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _nc_predict(slot, call)
    elif operation == MEMBER_OP_DECISION:
        _nc_decision(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _nc_proba(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _nc_export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _nc_import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def _both_there(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """Whether the call, whose dst is a slot, is LocalOutlierFactor's kneighbors with its row numbers in a second one (lane
    w1179). Asked of a prediction into a slot alone."""
    return (slot[].kind == XNEIGHBORS_KIND_LOF and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == LOF_QUERY_KNEIGHBORS and member_is_handoff(call[].y))


def _with_second(operation: Int, address: Int) raises -> Int:
    """The operation with the second output's slot opened around it (core/member_handed_dst.mojo `MemberHandedSecond`)."""
    var call = _CallPtr(unsafe_from_address=address)
    var second = MemberHandedSecond(call)
    var word = 0
    try:
        word = _xneighbors_member(operation, address)
    finally:
        second.close(call)
    return word


def xneighbors_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the XNeighbors family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var dst = MemberHandedDst(call, operation, "XNeighbors", True)  # (one compare for a host dst)
        var word = 0
        var both = False
        try:
            if dst.predicts and not dst.open_codes(call):  # (lane w1132b: `_codes_bits`)
                var held = _STORE.state(call[].state)
                both = _both_there(held, call)
                dst.refuse(_name(held), operation == MEMBER_OP_PREDICT and held[].kind != XNEIGHBORS_KIND_SVGP and not both,
                           (call[].flags & MEMBER_FAMILY_QUERY) != 0 and not both)
                dst.open_slot(call)
            var handed = MemberHanded(call, operation, "XNeighbors", _entry_tests(call))
            try:
                word = _with_second(operation, address) if both else _xneighbors_member(operation, address)
            finally:
                handed.close(call)
        finally:
            dst.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # (lock word), the x_neighbors store (x_neighbors/xn_store.mojo: core DeviceStore), the kfeat stage
            # (x_neighbors/kfeat_dev.mojo: lock word), the OneClassSVM resident fits (svm: core FittedResidentStore, as
            # kernel_svm), the fitted-rows slots and arena cache (locked), the API tables and contexts (published once;
            # used under the device-work lock); a state's resident handle word is the state's own. So its C calls take
            # no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
