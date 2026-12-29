# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_cluster estimators as MEMBERS (core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `xcluster_member_v2`, published by each x_cluster image
(`xcluster_member_publish`): the device image `_mojolearn_x_cluster`
(bindings/_mojolearn_x_cluster.mojo, `KMEANS_VARIANTS_DEVICE_API`) and the
host image `_mojolearn_x_cluster_host` (vendor 0). It runs the family's
existing typed RUN over the entries of the `DeviceRoute` it is handed:
`route.entry` is the image's KMeans-variants entry
(core/kmeans_variants_api.mojo `KMeansVariantsDriver`: the bisecting fit and
tree descent, the centers queries, the resident centers), `route.flags` that
entry's capability word (`VARIANTS_CAP_*`, read once by the caller's
UNPACK). `route.second` (MeanShift, AffinityPropagation) is the image's centroid-fit entry
(core/cluster_centroid_fit_api.mojo `CentroidFitDriver`). `route.third`
(BayesianGaussianMixture) is the image's typed BGMM entry
(core/bgmm_native_api.mojo `BgmmDriver`: ENTRY_BGMM fit, ENTRY_BGMM_SCORE).
No other route slot is read by the kinds published here. No kernel is touched.

Kinds (MEMBER_OP_NEW word [0]): 0 MiniBatchKMeans, 1 BisectingKMeans,
2 MeanShift, 3 OPTICS (lane mf-member8: fit, export and import; the class
has no predict; fit with fit_output MEMBER_OP_PREDICT writes the training
labels, scikit-learn's fit_predict, lane cfix-d), 4 AffinityPropagation, 5 BayesianGaussianMixture,
6 Harmony, 7 SelfOrganizingMap, 8 FlowSOM (lane M-XCL, pass 3: their typed entry in
`route.third`: the Harmony entry, or the FlowSOM entry for both 7 and 8).

MEMBER_OP_NEW parameters (Float64 words):
  kind 0 MiniBatchKMeans (11 words, 13 + data with an array init): [0] 0,
  [1] n_clusters, [2] init (0 'k-means++', 1 'random'; with explicit
  starting centers 0 and the centers follow as data: [11] rows, [12]
  columns, [13..] their float32 words), [3] n_init ('auto' resolved by
  the caller's UNPACK with the estimator's own rule), [4] max_iter, [5] tol,
  [6] random_state as int64 BITS (as kind 1), [7] batch_size,
  [8] max_no_improvement (-1 for None), [9] init_size (0 for None; the C
  schema packs None as 0.5, which a fit reads as 0 and a first kept
  partial step tells from an explicit 0: `_MB_INIT_SIZE_NONE`),
  [10] reassignment_ratio.
  kind 1 BisectingKMeans (8 words): [0] 1, [1] n_clusters, [2] init
  (0 'random', 1 'k-means++'), [3] n_init, [4] max_iter, [5] tol,
  [6] random_state as the BITS of an int64 (`bitcast[DType.float64](Int64(seed))`,
  the estimator's own seed rule: None is 0, the low 63 bits of an int),
  [7] bisecting_strategy (0 'biggest_inertia', 1 'largest_cluster').
  kind 2 MeanShift (6 words): [0] 2, [1] bandwidth (0 for None: the entry
  estimates it), [2] cluster_all (0/1), [3] max_iter, [4] bin_seeding (0/1),
  [5] min_bin_freq; explicit seeds follow as data: [6] rows, [7] columns,
  [8..] their float32 words. MeanShift takes no sample weights and has no transform or
  score (refused in words).
  kind 4 AffinityPropagation (7 words): [0] 4, [1] damping, [2] max_iter,
  [3] convergence_iter, [4] random_state as int64 BITS, [5] preference mode
  (0 the median similarity, 1 a scalar, 2 one per sample), [6] the scalar
  preference; 9 + data words when affinity='precomputed' or the preference
  is per sample: [7] precomputed (0/1), [8] the per-sample preference count
  (0 none), [9..] its float32 words. A precomputed fit reads X as the
  n x n similarity matrix and its predict is scikit-learn's refusal. No
  sample weights, no transform or score (refused in words). Predict writes
  -1 for every row when the fit found no exemplar, as the class does.
  kind 3 OPTICS (14 words, lane mf-member8; `optics_fit_stage`'s reads, the
  row-count-dependent ones resolved at fit): [0] 3, [1] min_samples mode
  (0 a count: an int, or a float above 1; 1 a fraction in (0, 1]), [2] its
  value, [3] 1 when the value was a float (the refusal prints it as one),
  [4] min_cluster_size mode (-1 None: min_samples; else as [1]), [5] its
  value, [6] its float word, [7] cluster_method (0 'xi', 1 'dbscan'),
  [8] predecessor_correction (0 / 1), [9] metric code, [10] metric power,
  [11] max_eps, [12] xi (the class's second read), [13] eps (max_eps for
  None); then, with metric_params' weights of 'minkowski' (lane w849), the
  tail [14 ..] of neighbors/metric_space.mojo THE WORDS, whose rows the
  neighbours provider in `route.fourth` moves. The OPTICS entry
  (core/optics_fit_api.mojo `OpticsFitDriver`, the
  binding's `optics_fit_native_api_v1`) is `route.third`. No sample weights,
  no predict (scikit-learn's AttributeError words).
  kind 5 BayesianGaussianMixture (13 words): [0] 5, [1] n_components,
  [2] covariance_type (0 'full', 1 'tied', 2 'diag', 3 'spherical'),
  [3] init_params (0 'kmeans', 1 'random', 2 'k-means++',
  3 'random_from_data'), [4] weight_concentration_prior_type
  (1 'dirichlet_process', 0 'dirichlet_distribution'),
  [5] weight_concentration_prior (-1 for None), [6] mean_precision_prior
  (-1 for None), [7] degrees_of_freedom_prior (-1 for None), [8] reg_covar,
  [9] tol, [10] max_iter, [11] n_init, [12] random_state as int64 BITS (-1
  None: the fixed seed 0, in the fit and in `sample`). 27 + data words when a prior is an array, a
  warm state is held or the words are a GaussianMixture's: [13] mean_prior
  size (-1 None), [14] covariance prior mode (0 None, 1 full/tied d x d,
  2 diag d, 3 spherical scalar), [15] its rows, [16] its columns, [17] warm
  (1: warm_start with a previous state of the same n_components and
  covariance_type, its words in the data; 2 (lane M-XCL, pass 3: the C
  path's warm_start): this state's OWN previous fit, kept after every fit,
  when X has its width; [18] .. [20] then 0), [18] that state's feature count, [19] its lower_bound_,
  [20] its word count, [21] plain (1: scikit-learn's GaussianMixture on the
  same entry, `_gmm_ext_fit`'s plain mode: word [4] is 0 and the priors -1),
  [22] weights_init size (-1 None), [23] means_init rows (-1 None), [24] its
  columns, [25] precisions_init size (-1 None), [26] 1 when precisions_init
  is finite; then the mean prior, the covariance prior, the warm state and
  the weights, means and precisions starts, each packed from a fresh word.
  A GaussianMixture whose options need the option-parity fit
  (`_gmm_needs_ext`) is admitted by its own family's UNPACK as this kind
  with plain words (lane mf-clu6); its starts are checked against X at fit
  in `gmm_ext_fit_stage`'s order and used only when no warm state is.
  No sample weights, no transform (refused in words). Predict writes the
  first largest log responsibility per row (int32), predict_proba the
  responsibilities (float32 rows x n_components), score_samples the
  per-row log likelihood (float32 rows x 1) and score `call.value` = the
  entry's float-float fold of the per-row log likelihoods over the row
  count, as the class's own `score`. sample(n_samples) (the PREDICT family
  query _QUERY_BGMM_SAMPLE) draws through GaussianMixture.sample's entry in
  `route.fourth` (`_bgmm_sample`); word [12] -1 is random_state None.
  kind 6 Harmony (lane M-XCL, pass 3; 20 words + three float64 tails):
  [0] 6, [1] n_clusters (-1 None), [2] sigma, [3] alpha, [4] tau,
  [5] block_size, [6] max_iter_harmony, [7] max_iter_kmeans,
  [8] epsilon_cluster, [9] epsilon_harmony, [10] random_state as int64 BITS
  (None 0), [11] theta mode (0 a number in [12], None packed 2.0; 1 a list),
  [13] the theta list's count, [14] lamb mode (0 None, 1 a number in [15],
  -1 estimating as None; 2 a list), [16] the lamb list's count,
  [17] reference_values mode (-1 None, 0 one value in [18], 1 a list),
  [19] its count; then the reference, theta and lamb lists' values, each
  only in its list mode, in that order. FIT reads X and the batch in
  `call.y` (one covariate: a vector of labels or the core's codes,
  `call.classes` > 0; several: an n x c matrix of numbers, classes 0) and
  runs `route.third` (core/harmony_api.mojo); fit_output TRANSFORM writes
  the corrected embedding (fit_transform). Blocks by name: FAMILY the
  centroids (k x d), FAMILY + 50 the embedding (n x d), + 51 R (n x k),
  + 52 the objective (float64 1 x rounds), SCALARS [n_iter, converged,
  n_clusters]. No predict, transform, import or block index.
  kinds 7 SelfOrganizingMap / 8 FlowSOM (lane M-XCL; 27 words + data):
  [0] kind, [1] xdim, [2] ydim, [3] rlen, [4] mst, [5] [6] alpha, [7] [8]
  radius (-1, 0 for None), [9] distf (1 .. 4), [10] gaussian, [11] online,
  [12] init (0 False, 1 True, 2 'pca', 3 'sample'), [13] initf 'pca',
  [14] map (FlowSOM 1), [15] seed BITS, [16] seed given, [17] random_state
  BITS, [18] random_state given, FlowSOM's [19] n_clusters, [20] K (-1
  None), [21] H, [22] resample_proportion, [23] linkage code
  (x_cluster/bodies.mojo LINK_*), [24] [25] the given codes' rows and
  columns (0 none), [26] the importance count (-1 none); then the codes'
  and the importance's float32 words. FIT / PREDICT run `route.third`
  (core/flowsom_api.mojo); fit_output PREDICT writes labels_ (fit_predict).
  Blocks by name: FAMILY the codes (m x d), FAMILY + 1 labels_ (the codes'
  indices for SelfOrganizingMap, the metaclusters for FlowSOM), + 53
  cluster_labels_, + 54 distances_, FlowSOM's + 55 metaclustering_, + 56
  the consensus (m x m), + 57 the tree's edges ((m - 1) x 2), + 58 their
  lengths, SCALARS [radius_, n_clusters_].
A clusterer, not a classifier: `y` is not read (Harmony's batch aside), `classes` is 0.

Views: X dense row-major host float32, BORROWED for the call (never copied:
the kernel reads the caller's words, as the estimator's own door reads the
admitted array); sample weights (fit only) a dense host float32 vector
(MEMBER_CAN_SAMPLE_WEIGHT; negative weights are the estimator's own rule).
X is admitted finite by the caller's UNPACK, as by the estimator's own door.
No row or column index and no device-home view: refused in words (the caller
hands gathered host words).

Outputs: predict writes cluster ids as int32 (MEMBER_I32, rows x 1): the
nearest center for kind 0, the bisection-tree descent of
`BisectingKMeans.predict` for kind 1; transform writes
float32 distances to the leaf centers (rows x n_clusters); score sets
`call.value` to minus the inertia of X under the leaf centers (no weights:
the class's score counts every row once, so a weight is refused).
`call.fit_output = MEMBER_OP_PREDICT` writes the training labels in the fit
call (fit_predict); `MEMBER_OP_TRANSFORM` the fitted rows' distances.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
0 `MEMBER_BLOCK_FAMILY` float32 n_clusters x features, the (leaf) centers;
1 `MEMBER_BLOCK_SCALARS` float64: kind 0 [inertia, n_steps, n_iter],
kind 1 [inertia];
2 `MEMBER_BLOCK_FAMILY + 1` int32 1 x rows, the training labels (empty after
an import that did not give them);
kind 0: 3 `MEMBER_BLOCK_FAMILY + 4` float32 1 x n_clusters, the counts
(empty after an import that did not give them). An import needs 0 and 1.
kind 2: SCALARS [bandwidth, n_iter]; centers are n_found x features. An
import needs 0 and 1.
kind 4: SCALARS [n_iter]; 3 `MEMBER_BLOCK_FAMILY + 5` int32 1 x k, the
exemplar indices; 4 `MEMBER_BLOCK_FAMILY + 6` float32 rows x rows, the
affinity matrix; 5 `MEMBER_BLOCK_FAMILY + 7` float32 1 x m, the final message
diagonal (empty after an import). Centers may be empty (no exemplar). An
import needs 0 and 1.
kind 3 (OPTICS, 6 blocks): 0 `MEMBER_BLOCK_FAMILY + 1` int32 1 x rows, the
labels; 1 `MEMBER_BLOCK_FAMILY + 40` float32 1 x rows, core_distances_;
2 `+ 41` float32 1 x rows, reachability_; 3 `+ 42` int32 1 x rows,
ordering_; 4 `+ 43` int32 1 x rows, predecessor_; 5 `+ 44` int32 m x 2,
cluster_hierarchy_ (0 x 2 for 'dbscan'); 6 `MEMBER_BLOCK_SCALARS` float64
[n_features_in_].
kind 1: 3 `MEMBER_BLOCK_FAMILY + 2` float32 nodes x features, the tree
centers; 4 `MEMBER_BLOCK_FAMILY + 3` int32 nodes x 3, the tree (left, right,
label). An import needs blocks 0, 1, 3 and 4.
kind 5 (18 blocks): index j = 0 .. 15 is `MEMBER_BLOCK_FAMILY + 8 + j`, the
entry's float block f[j] as float32 1 x len (bgmm_entry's order: weights,
means, full covariances, full precision factors, wc0, wc1, mean_precision,
degrees_of_freedom, log constants, mean_prior, full covariance_prior, nk,
log_det_chol, then covariances, precision factors and covariance prior in
the covariance type's shape); 16 `MEMBER_BLOCK_SCALARS` float64 [lower_bound,
n_iter, converged, weight_concentration_prior, mean_precision_prior,
degrees_of_freedom_prior]; 17 `MEMBER_BLOCK_FAMILY + 1` int32 1 x rows, the
training labels. An import needs f[1] (means, as n_components x features),
f[3] (full precision factors), f[8] (log constants) and the scalars; the
other blocks are empty after an import that did not give them. By name
only (audit M-XCL; export only): `MEMBER_BLOCK_FAMILY + 59` covariances_,
+60 precisions_cholesky_, +61 covariance_prior_, +62 degrees_of_freedom_,
+63 weight_concentration_, in the door's shapes per covariance_type and
weight prior type (`_bgmm_named_export`).
kind 0 also keeps a step block `MEMBER_BLOCK_FAMILY + 45` float64 (not
imported, not by index): after a fit [the fit loop's steps, its
milliseconds] (`fit_loop_`), after a partial step [the random stream's high
word, its low word, the reassignment counter] (`_partial_state`).

Kind 0 under `call.flags` MEMBER_SEEDS_LENT at MEMBER_OP_FIT (lane
typed-core-L4 wave 4f; the public door's lending, as MeanShift's seeds):
the entry's auxiliary words (the explicit starting centers, then the sample
weights, end to end, exactly as the public door's `VariantsAuxiliaryPins`
lays them out, a single part borrowed) are LENT in `call.y` (1 x count,
dense host F32; empty when there are none), NEW word [2] is 2 for explicit
starting centers (admitted and refused by the caller's UNPACK in the
public door's order), and `call.weights` only says whether weights were
given (their words are in the auxiliary). No copy, no rescan here.
Kind 5 under MEMBER_SEEDS_LENT at MEMBER_OP_FIT (lane typed-core-L4 wave
4g; the public mixture doors' lending): NEW holds the 13 scalar words only,
the entry's auxiliary words (mean prior, covariance prior and warm state,
or a GaussianMixture's warm state or starts, end to end as the door's
`_aux` laid them out once) are LENT in `call.y` (1 x count, dense host F32)
and eight fit words in `call.params` [mean prior given, covariance prior
mode, warm, the warm state's lower_bound_, plain, weights_init,
means_init and precisions_init flags]: every refusal ran in the door's
UNPACK. Such a state also exports its warm-start words (block FAMILY + 47,
`_warm`'s state); every kind-5 state exports its score words (FAMILY + 46,
`_score_words`).
MEMBER_OP_PARTIAL_FIT of kind 0 (`MiniBatchKMeans.partial_fit`, one step
on all of X; the public door keeps the stream state on the model and reads
it in its order): the auxiliary words (the first step's explicit starting
centers, or the previous centers and counts, then the sample weights, end
to end) LENT in `call.y` as above, and nine step words in `call.params` /
`call.param_count`: [0] first step (0/1), [1] init mode (0 'k-means++',
1 'random', 2 explicit), [2] init size, [3] batch size, [4] steps since
the last reassignment, [5] the stream's high word, [6] its low word,
[7] weights given (0/1), [8] reassignment_ratio. The step is the door's
`minibatch_partial` entry call; the state's centers, counts and labels
become the step's, scalars [inertia, 0, 0] and the step block the carried
stream.
MEMBER_OP_PARTIAL_FIT of kind 0 with NO step words (`call.params` 0: the C
library's MOJOLEARN_OP_PARTIAL_FIT, a meta-estimator's partial_fit; lane
M-XCL, pass 3): the STATE keeps the stream the public door keeps on the
model (`stream`: [batch, init mode, init size, high word, low word, steps
since the last reassignment]), read and written in the door's
`minibatch_public_partial_fit` order and words: a first step (the state was
never fitted) checks n_clusters against the rows, takes the batch
(`minibatch_partial_batch`), the init size (`minibatch_partial_init_size`;
NEW word [9] 0 is None), the init mode (NEW word [2], or 2 with explicit
starting centers in the NEW data words, refused as the fit refuses them) and
the stream from the seed (NEW word [6]); a later step refuses a feature count
other than the fitted one, and a state fitted by `fit` starts the stream from
the seed with the batch of this X and init (0, 0), as the door. The auxiliary
words (the starting centers, or the state's centers and counts, then the
caller's `call.weights`) are laid out once per step. SCALARS become
[inertia, the previous n_steps_ + 1 (1 on a first step), the previous
n_iter_]; the step block the carried stream, as the door's form.
The fit loop of the last `fit` (`fit_loop_`) is also kept by name in
`MEMBER_BLOCK_FAMILY + 48` float64 [steps, milliseconds] (lane M-XCL), across
partial steps, as the door keeps the attribute; the stream is kept across a
`fit` too (the door's `_partial_state` outlives a fit).

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so an operation runs on its slot without the
store's lock (the lock covers mint, free and the handle lookup). A state on a
GPU image keeps its leaf centers resident after its first centers query (one
upload per fitted state, as the estimator's own resident lease), released at
its next fit, import or free. Serial by nature here: the store's bookkeeping.
"""
from std.memory import bitcast, unsafe_memcpy
from std.atomic import Atomic, Ordering
from cluster.kmeans_variants_api import (
    KMeansVariantsDriver, VariantsSpan, VariantsResultSlot, VariantsQueryRequest, BisectFitRequest,
    BisectPredictRequest, MiniBatchFitRequest, MiniBatchPartialRequest, VARIANTS_CAP_RESIDENT, VARIANTS_CAP_DEVSCAN,
)
from core.admitted_weights import admitted_fill
from x_cluster.bgmm_native_api import BgmmDriver, BgmmFitRequest, BgmmResultSlot
from x_cluster.cluster_centroid_fit_api import (
    CentroidFitDriver, CentroidFitResultSlot, MeanShiftFitRequest, AffinityFitRequest,
)
from x_cluster.optics_fit_api import OpticsFitDriver, OpticsFitResultSlot, OpticsMetric
from core.member_abi import MEMBER_IGNORES_Y, MEMBER_SEEDS_LENT, MEMBER_PREF_LENT
from core.member_abi import MEMBER_GIL_FREE
from core.sparse_admit import SPARSE_REACH, sparse_distances_from, sparse_distances_least, sparse_refuse_text
from core.member_abi import MEMBER_BLOCK_HISTORY
from core.fit_history import FitHistory
from core.member_history import history_asked, history_export, history_import, history_walk_count
# lane w749b: OPTICS' algorithm='kd_tree' / 'ball_tree' through the one neighbour-search entry
from core.member_history import fit_option
from cluster.neighbor_search import neighbor_tree_knn_once
# lane w849: OPTICS' metric_params weights
from neighbors.metric_space import metric_space_build, metric_space_overflow, metric_space_take_list
from neighbors.neighbors_entry_table import nb_metric_space_call
# lane w997: a tree's distances left on the device, in a slot OPTICS' fit owns until its entry has read it
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from neighbors.handed_slot import HandedSlot
from cluster.neighbor_words import (
    NEIGHBOR_ALGORITHM_KD_TREE, NEIGHBOR_CODE_MOVED, neighbor_pairwise_code, neighbor_tree_admit,
)
from core.admitted_refusals import admitted_finite_refuse
from neighbors.impl.distance.detail.distance_ops import DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_LINF, DIST_LP_UNEXPANDED
# lane w1050: OPTICS under the metrics of pairwise_distances
from neighbors.impl.distance.detail.distance_cells import pd_metric_name
from core.pairwise_ask import PAIRWISE_METRIC_BASE, pairwise_ask_of_words, pairwise_tail_words
from neighbors.square_distances import SquareDistances
from cluster.cluster_fit_door_run import OPTICS_PRECOMPUTED, optics_euclidean_metric
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_TRANSFORM
from core.member_abi import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_DST_TRANSFORM  # lane w1042
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.member_device_io import (
    member_is_handoff, member_handoff_enter, member_handoff_fit, member_handoff_read_view,
    member_handoff_route, member_word_view, member_handoff_finite, member_handoff_new, member_x_word, member_words_view,
)
from core.arena_cache_run import arena_cache_free, arena_store_read
from core.entry_table import EntryRef, entry_ref_unresolved
from core.member_abi import MEMBER_X_UNTESTED
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_HOME_DEVICE,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_SCORE_SAMPLES,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_families import MEMBER_FAMILY_XCLUSTER
from core.member_abi import MEMBER_FAMILY_QUERY
# BayesianGaussianMixture.sample: GaussianMixture.sample's entry (the mixture image's, `route.fourth` of kind 5) over
# this state's weights, means and full precision factors; random_state None is a sampler's None
from mixture.mixture_native_api import GmmDriver, GmmScoreRequest
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from core.member_abi import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.member_abi import MEMBER_OP_PARTIAL_FIT
from x_cluster.xcluster_admit import xcluster_nonfinite_text
from core.device_route import DEVICE_GPU
from cluster.kmeans_variants_api import VARIANTS_CAP_FOLD_X
# lane vdf-scope-cluster3: THE FOLD X WORD (core/fold_x_device.mojo), the member side (lane vdf-scope-linear).
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_close, member_fold_take_f32, member_fold_store_ready,
    MemberFoldColumn, member_fold_column_open, member_fold_column_close,
)
from core.cluster_member_words import member_words_f32_slots, member_words_take_f32
# lane M-XCL (pass 3): Harmony, SelfOrganizingMap and FlowSOM as kinds 6, 7, 8 (their typed entries in route.third;
# the batch labels encoded by the core's one label encoder, per covariate, across the host's workers)
from x_cluster.harmony_api import HarmonyDriver, HarmonyRequest, HarmonyResultSlot
from x_cluster.flowsom_api import (
    FlowsomDriver, FlowsomRequest, FlowsomResultSlot, FLOWSOM_SOM, FLOWSOM_FIT, FLOWSOM_MAP, FLOWSOM_INIT_SAMPLE,
    FLOWSOM_INIT_PCA, FLOWSOM_INIT_GIVEN,
)
from core.member_labels import member_labels_encode, MemberLabels, MEMBER_LABELS_TEXT
from core.label_values import label_values_places, label_values_texts, label_values_told_whole  # `_harmony_fit`
from core.utf8_points import utf8_points_at
from core.nan_canon import nan_f64
from core.str_labels_table import StrTable
from core.str_labels_native_run import _str_unique_native
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_finite_scan import host_all_finite_f32
from cluster.cluster_fit_door_run import meanshift_seed_features, affinity_similarity_square, affinity_preference_rows
from cluster.cluster_fit_door_run import optics_precomputed_square, optics_fit_request
from cluster.cluster_fit_door_run import (
    cluster_rows_cover, minibatch_partial_batch, minibatch_partial_init_size, minibatch_seed_high, minibatch_seed_low,
)
from core.member_abi import MEMBER_FIT_OPTIONS, MEMBER_CAN_PARTIAL_FIT
from mixture.mixture_door_run import (
    mixture_mean_prior_size, mixture_square_prior_refused, mixture_diag_prior_size, mixture_rows_cover,
    mixture_weights_size, mixture_means_shape, mixture_precision_values,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from core.mixture_precisions import mixture_precisions  # w520-s2: BayesianGaussianMixture.precisions_
# lane w19-core: the state walk's common part (index names, block views, imported block copies)
from core.member_walk import (
    walk_name, walk_view_f32, walk_view_i32, walk_row_f32, walk_row_f64, walk_take_f32, walk_take_f64, walk_take_i32,
    walk_take_scalars,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _KIND_MINIBATCH = 0
comptime _KIND_BISECT = 1
comptime _KIND_MEANSHIFT = 2
comptime _KIND_OPTICS = 3
comptime _KIND_AFFINITY = 4
comptime _KIND_BGMM = 5
# lane M-XCL (pass 3; C_LIBRARY_PASS3_SPEC.md 5.1 "XCLUSTER (25) new kinds"): Harmony, SelfOrganizingMap, FlowSOM
comptime _KIND_HARMONY = 6
comptime _KIND_SOM = 7
comptime _KIND_FLOWSOM = 8
comptime _HM_WORDS = 20
comptime _SOM_WORDS = 27
#: lane w19-core: SelfOrganizingMap / FlowSOM's importance weights (float32 1 x features; empty: none given), a block of
#: their state walk (`_new_kind_walk`)
comptime _BLOCK_IMPORTANCE = MEMBER_BLOCK_FAMILY + 64
comptime _BLOCK_EMBEDDING = MEMBER_BLOCK_FAMILY + 50
comptime _BLOCK_SOFT = MEMBER_BLOCK_FAMILY + 51
comptime _BLOCK_OBJECTIVE = MEMBER_BLOCK_FAMILY + 52
comptime _BLOCK_CODE_LABELS = MEMBER_BLOCK_FAMILY + 53
comptime _BLOCK_DISTANCES = MEMBER_BLOCK_FAMILY + 54
comptime _BLOCK_METACLUSTERS = MEMBER_BLOCK_FAMILY + 55
comptime _BLOCK_CONSENSUS = MEMBER_BLOCK_FAMILY + 56
comptime _BLOCK_MST_EDGES = MEMBER_BLOCK_FAMILY + 57
comptime _BLOCK_MST_LENGTHS = MEMBER_BLOCK_FAMILY + 58
# BayesianGaussianMixture's attributes whose shape follows covariance_type / the prior type (audit M-XCL; by name only,
# export only, never by index nor imported): views of the entry blocks f[13], f[14], f[15], f[7] and f[4] / f[5] in
# the door's PACK shapes (bindings/member_xcluster_public_door.mojo:1283-1310)
comptime _BLOCK_BGMM_COVARIANCES = MEMBER_BLOCK_FAMILY + 59
comptime _BLOCK_BGMM_PCHOL = MEMBER_BLOCK_FAMILY + 60
comptime _BLOCK_BGMM_COV_PRIOR = MEMBER_BLOCK_FAMILY + 61
comptime _BLOCK_BGMM_DOF = MEMBER_BLOCK_FAMILY + 62
comptime _BLOCK_BGMM_CONCENTRATION = MEMBER_BLOCK_FAMILY + 63
# w520-s2 (scikit-learn's precisions_; by name only, export only): the precision matrices made from f[14] per
# covariance_type at each read (core/mixture_precisions.mojo), in precisions_cholesky_'s shape. 65: after the highest
# block (64, _BLOCK_IMPORTANCE)
comptime _BLOCK_BGMM_PRECISIONS = MEMBER_BLOCK_FAMILY + 65
# w520-s2-audit (scikit-learn's lower_bounds_; by name only, export only): float64 1 x n_iter_, the best init's bound
# of each EM iteration (`lower_bounds`, kept at the fit; a state restored from a save holds none: AttributeError).
# GaussianMixture's option route reads it from its kind-5 state (mixture/mixture_member.mojo _XC_LOWER_BOUNDS).
comptime _BLOCK_BGMM_LOWER_BOUNDS = MEMBER_BLOCK_FAMILY + 66
# OPTICS (lane mf-member8): its five fitted arrays beside the labels.
comptime _OPTICS_WORDS = 14
comptime _BLOCK_OPTICS_CORE = MEMBER_BLOCK_FAMILY + 40
comptime _BLOCK_OPTICS_REACH = MEMBER_BLOCK_FAMILY + 41
comptime _BLOCK_OPTICS_ORDER = MEMBER_BLOCK_FAMILY + 42
comptime _BLOCK_OPTICS_PRED = MEMBER_BLOCK_FAMILY + 43
comptime _BLOCK_OPTICS_HIER = MEMBER_BLOCK_FAMILY + 44
# BayesianGaussianMixture: the entry's sixteen float blocks f[0 .. 15], named
# _BLOCK_BGMM + j; f[1] means, f[3] full precision factors, f[8] constants.
comptime _BGMM_BLOCKS = 16
comptime _BLOCK_BGMM = MEMBER_BLOCK_FAMILY + 8
comptime _BGMM_SCALARS = 6
# BayesianGaussianMixture.sample(n_samples): a FAMILY QUERY of PREDICT (core/schema/xcluster.json query 70, the number
# GaussianMixture.sample and KernelDensity.sample use), never an export block
comptime _QUERY_BGMM_SAMPLE = MEMBER_BLOCK_FAMILY + 6
# The public door's blocks (lane typed-core-L4 wave 4g): the score words (`_score_words`) and, after a fit under
# MEMBER_SEEDS_LENT, the warm-start words (`_warm`'s state). Family-local block ids.
comptime _BLOCK_BGMM_SCORE_WORDS = MEMBER_BLOCK_FAMILY + 46
comptime _BLOCK_BGMM_WARM = MEMBER_BLOCK_FAMILY + 47
# The fit words a BGMM fit under MEMBER_SEEDS_LENT reads at call.params: [mean prior given, covariance prior mode,
# warm, lower_bound_ of the warm state, plain, weights_init flag, means_init flag, precisions_init flag].
comptime _BG_FIT_WORDS = 8
comptime _BLOCK_CENTERS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_LABELS = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_TREE_CENTERS = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_TREE_NODES = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_COUNTS = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_EXEMPLARS = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_AFFINITY = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_MESSAGES = MEMBER_BLOCK_FAMILY + 7
# MiniBatchKMeans' step words (fit loop or carried stream; lane typed-core-L4 wave 4f).
comptime _BLOCK_STEP = MEMBER_BLOCK_FAMILY + 45
# lane M-XCL (pass 3): MiniBatchKMeans' `fit_loop_` of the last fit, kept across partial steps (by name only)
comptime _BLOCK_FIT_LOOP = MEMBER_BLOCK_FAMILY + 48
# parity-main G12: MiniBatchKMeans' `n_iter_` by name, SCALARS[2] as 1 x 1; absent (AttributeError) while only partial
# steps ran (SCALARS[2] -1), as origin/main's partial_fit never set it (bindings/cluster_fit_public_native_pack.mojo:173-178)
comptime _BLOCK_N_ITER = MEMBER_BLOCK_FAMILY + 49
# lane w723a: MiniBatchKMeans' carried partial_fit stream (`stream`, 1 x _MB_STREAM_WORDS float64), a block of the state
# walk only when a partial step ran, so the next partial_fit of a loaded state draws what the saved one's would
comptime _BLOCK_MB_STREAM = MEMBER_BLOCK_FAMILY + 67
comptime _MB_STEP_WORDS = 9
# The query kinds of the resident centers query (x_cluster/resident.mojo XC_RES_*).
comptime _RES_PREDICT = 0
comptime _RES_SCORE = 1
comptime _RES_TRANSFORM = 2


struct XClusterMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    # The resident leaf-center handle of a GPU image (-1: none minted).
    var handle: Int
    var centers: List[Float32]
    var labels: List[Int32]
    var tree_centers: List[Float32]
    var tree_nodes: List[Int32]
    var counts: List[Float32]
    var exemplars: List[Int32]
    var affinity: List[Float32]
    var messages: List[Float32]
    var scalars: List[Float64]
    # BayesianGaussianMixture: the entry's float blocks (f[0 .. 15]) and the
    # score entry's model words (means, full precision factors, constants
    # end to end), laid out ONCE per fitted state (the door lays them out on
    # every query).
    var mixture: List[List[Float32]]
    var score_words: List[Float32]
    # OPTICS (lane mf-member8): core distances, reachability, ordering,
    # predecessors and the xi hierarchy (start, end pairs), as its entry
    # returns them (`labels` holds its labels).
    var core_distances: List[Float32]
    var reachability: List[Float32]
    var ordering: List[Int32]
    var predecessor: List[Int32]
    var hierarchy: List[Int32]
    # MiniBatchKMeans (kind 0): the fit loop's [steps, milliseconds] or a
    # partial step's carried stream [high, low, since reassignment].
    var step: List[Float64]
    # BayesianGaussianMixture under MEMBER_SEEDS_LENT (lane typed-core-L4
    # wave 4g): the state a warm_start refit resumes from, blocks [11, 4, 5,
    # 6, 1, 7, 2, 3] end to end (the public door's `_state` layout).
    var warm: List[Float32]
    # MiniBatchKMeans (kind 0; lane M-XCL, pass 3): the last fit's loop
    # [steps, milliseconds] (`fit_loop_`, kept across partial steps) and the
    # stream a partial step with no step words carries (module note:
    # [batch, init mode, init size, high, low, since]; empty: none yet).
    var fit_loop: List[Float64]
    var stream: List[Float64]
    # Harmony (kind 6; lane M-XCL, pass 3): the corrected embedding, the soft assignment R and the objective per
    # round (`centers` holds the cluster centroids).
    var embedding: List[Float32]
    var soft: List[Float32]
    var objective: List[Float64]
    # SelfOrganizingMap / FlowSOM (kinds 7 / 8; lane M-XCL): each training row's code and distance, the codes'
    # metaclusters, the consensus, the tree's edges and lengths, and the importance weights a predict maps with
    # (`centers` holds the codes, `labels` labels_).
    var code_labels: List[Int32]
    var distances: List[Float32]
    var metaclusters: List[Int32]
    var consensus: List[Float32]
    var edges: List[Int32]
    var lengths: List[Float32]
    var importance: List[Float32]
    # BayesianGaussianMixture (kind 5; audit M-XCL): `weight_concentration_` of a 'dirichlet_process' fit as one 2 x k
    # block (f[4] then f[5] end to end), laid out at its first by-name read (`_bgmm_named_export`); empty otherwise
    var concentration: List[Float32]
    # w520-s2: BayesianGaussianMixture's precisions_ (`_BLOCK_BGMM_PRECISIONS`), made from f[14] at each read
    var precisions_full: List[Float32]
    # w520-s2-audit: BayesianGaussianMixture's lower_bounds_ (`_BLOCK_BGMM_LOWER_BOUNDS`), kept at each fit
    var lower_bounds: List[Float64]
    # THE FIT HISTORY (lane w530-t11b, store_history; core/member_history.mojo): MiniBatchKMeans' convergence rows,
    # BisectingKMeans' bisections, SelfOrganizingMap's epochs; MEMBER_BLOCK_HISTORY, the save walk's last block when
    # kept; cleared with the fitted blocks (`clear`)
    var history: FitHistory
    # AffinityPropagation (kind 4; audit w1025a): the hand-off slot of the x_prep store `affinity_store` a fit over an X on
    # the device left its similarities in (-1: none; `affinity` holds the words), read home at the block's first export
    var affinity_slot: Int
    var affinity_store: EntryRef

    def __init__(out self):
        self.kind = -1
        self.affinity_slot = -1
        self.affinity_store = entry_ref_unresolved()
        self.history = FitHistory()
        self.precisions_full = List[Float32]()
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.handle = -1
        self.centers = List[Float32]()
        self.labels = List[Int32]()
        self.tree_centers = List[Float32]()
        self.tree_nodes = List[Int32]()
        self.counts = List[Float32]()
        self.exemplars = List[Int32]()
        self.affinity = List[Float32]()
        self.messages = List[Float32]()
        self.scalars = List[Float64]()
        self.lower_bounds = List[Float64]()  # w520-s2-audit
        self.mixture = List[List[Float32]]()
        self.score_words = List[Float32]()
        self.core_distances = List[Float32]()
        self.reachability = List[Float32]()
        self.ordering = List[Int32]()
        self.predecessor = List[Int32]()
        self.hierarchy = List[Int32]()
        self.step = List[Float64]()
        self.warm = List[Float32]()
        self.fit_loop = List[Float64]()
        self.stream = List[Float64]()
        self.embedding = List[Float32]()
        self.soft = List[Float32]()
        self.objective = List[Float64]()
        self.code_labels = List[Int32]()
        self.distances = List[Float32]()
        self.metaclusters = List[Int32]()
        self.consensus = List[Float32]()
        self.edges = List[Int32]()
        self.lengths = List[Float32]()
        self.importance = List[Float32]()
        self.concentration = List[Float32]()

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.centers = List[Float32]()
        self.labels = List[Int32]()
        self.tree_centers = List[Float32]()
        self.tree_nodes = List[Int32]()
        self.counts = List[Float32]()
        self.exemplars = List[Int32]()
        self.affinity = List[Float32]()
        self.messages = List[Float32]()
        self.scalars = List[Float64]()
        self.lower_bounds = List[Float64]()  # w520-s2-audit
        self.mixture = List[List[Float32]]()
        self.score_words = List[Float32]()
        self.core_distances = List[Float32]()
        self.reachability = List[Float32]()
        self.ordering = List[Int32]()
        self.predecessor = List[Int32]()
        self.hierarchy = List[Int32]()
        self.step = List[Float64]()
        self.warm = List[Float32]()
        self.embedding = List[Float32]()
        self.soft = List[Float32]()
        self.objective = List[Float64]()
        self.code_labels = List[Int32]()
        self.distances = List[Float32]()
        self.metaclusters = List[Int32]()
        self.consensus = List[Float32]()
        self.edges = List[Int32]()
        self.lengths = List[Float32]()
        self.importance = List[Float32]()
        self.concentration = List[Float32]()
        self.history.clear()  # lane w530-t11b
        # `fit_loop` and `stream` are NOT cleared here: a fit or a partial step clears the fitted blocks but the
        # door keeps fit_loop_ across partial steps and _partial_state across a fit (module note); a minted state
        # starts without them and a released one takes them with it (core/member_store.mojo; was `forget`, whose
        # only callers were the store's mint and release, lane store-rollout 2026-12-10).


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# XClusterMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock; THE FIRST-QUERY RACE takes the same word through `lock_word()`).
# V5: the store became MemberStoreTable[XClusterMemberSlot] (generation / live moved from the slot to the store's
# cell); name and version moved together.
# V3 (audit XC, wave 6): XClusterMemberSlot gained `step`, `warm` this wave (THE RULE, core/shared_slot.mojo).
# V4 (lane M-XCL, pass 3): it gained `fit_loop`, `stream` and the Harmony / SOM / FlowSOM blocks.
# V6 (w520-s2): it gained `precisions_full` (BayesianGaussianMixture's precisions_) and `lower_bounds` (its lower_bounds_).
# V7 (lane w530-t11b): it gained `history` (store_history).
# V8 (audit w1025a): it gained `affinity_slot` and `affinity_store`.
comptime _STORE = MemberStore[XClusterMemberSlot, "MojolearnXClusterMemberStoreV8", 8, "x_cluster", _CHUNK, _INDEX_SPAN]
# store_history (lane w530-t11b): the FIT option word 0 of MiniBatchKMeans, BisectingKMeans and SelfOrganizingMap
# (core/schema/xcluster.json "fit_option": 0), read once per fit (core/member_history.mojo history_asked)
comptime _FIT_OPTION_HISTORY = 0
#: MiniBatchKMeans' compute_labels, the FIT option word 1
comptime _FIT_OPTION_LABELS = 1
comptime _Slot = MutPointer[XClusterMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]


def _name(kind: Int) -> String:
    if kind == _KIND_MINIBATCH:
        return "MiniBatchKMeans"
    if kind == _KIND_BISECT:
        return "BisectingKMeans"
    if kind == _KIND_MEANSHIFT:
        return "MeanShift"
    if kind == _KIND_OPTICS:
        return "OPTICS"
    if kind == _KIND_AFFINITY:
        return "AffinityPropagation"
    if kind == _KIND_BGMM:
        return "BayesianGaussianMixture"
    if kind == _KIND_HARMONY:
        return "Harmony"
    if kind == _KIND_SOM:
        return "SelfOrganizingMap"
    if kind == _KIND_FLOWSOM:
        return "FlowSOM"
    return "an x_cluster estimator"


def _param_count(kind: Int) raises -> Int:
    """The NEW word count of a published kind; every other kind is refused."""
    if kind == _KIND_MINIBATCH:
        return 11
    if kind == _KIND_BISECT:
        return 8
    if kind == _KIND_MEANSHIFT:
        return 6
    if kind == _KIND_OPTICS:
        return _OPTICS_WORDS
    if kind == _KIND_AFFINITY:
        return 7
    if kind == _KIND_BGMM:
        return 13
    if kind == _KIND_HARMONY:
        return _HM_WORDS
    if kind == _KIND_SOM or kind == _KIND_FLOWSOM:
        return _SOM_WORDS
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: x_cluster member kind " + String(kind) + " is not published")


def _fixed_k(kind: Int) -> Bool:
    """The k-means kinds fix n_clusters (word 1); the others find theirs."""
    return kind == _KIND_MINIBATCH or kind == _KIND_BISECT


def _clusters(slot: _Slot) -> Int:
    """The clusters a k-means kind or a mixture answers with (its transform's or predict_proba's width): a fitted
    MiniBatchKMeans' own centers, which a set_params of n_clusters keeps and its partial_fit goes on from (scikit-learn's;
    audit w1073a: that set_params waited for the next fit, and the partial_fit was refused); else word 1. Two compares."""
    if slot[].kind == _KIND_MINIBATCH and slot[].fitted and slot[].features > 0:
        return len(slot[].centers) // slot[].features
    return Int(slot[].words[1])


comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _MB_DATA = 13
comptime _MS_DATA = 8
comptime _AP_DATA = 9
comptime _BG_DATA = 27


def _data(slot: _Slot, at: Int) -> _F32P:
    """The float32 data packed from parameter word `at` of the state."""
    return _F32P(unsafe_from_address=Int(slot[].words.unsafe_ptr()) + 8 * at)


def _bgmm_offsets(w: _Words) -> List[Int]:
    """The first words of the mean prior, the covariance prior, the warm
    state and the weights, means and precisions starts of a mixture's data
    words, and the total."""
    var mean = max(Int(w[unsafe_offset=13]), 0)
    var cov = Int(w[unsafe_offset=15]) * Int(w[unsafe_offset=16]) if Int(w[unsafe_offset=14]) > 0 else 0
    var at_cov = _BG_DATA + member_words_f32_slots(mean)
    var at_warm = at_cov + member_words_f32_slots(cov)
    var at_weights = at_warm + member_words_f32_slots(Int(w[unsafe_offset=20]))
    var at_means = at_weights + member_words_f32_slots(max(Int(w[unsafe_offset=22]), 0))
    var at_precisions = at_means + member_words_f32_slots(max(Int(w[unsafe_offset=23]), 0) * max(Int(w[unsafe_offset=24]), 0))
    var offsets: List[Int] = [_BG_DATA, at_cov, at_warm, at_weights, at_means, at_precisions,
        at_precisions + member_words_f32_slots(max(Int(w[unsafe_offset=25]), 0))]
    return offsets^


def _harmony_tail(w: _Words, which: Int) -> Int:
    """The float64 tail words of Harmony's list `which` (0 theta, 1 lamb, 2 reference_values; module note, kind
    6): its element count in its list mode, else 0. The tails follow the 20 words in the schema's parameter order:
    reference_values, theta, lamb (the door's read order; each packed by its count_tail as it is read)."""
    if which == 0:
        return max(Int(w[unsafe_offset=13]), 0) if w[unsafe_offset=11] == 1.0 else 0
    if which == 1:
        return max(Int(w[unsafe_offset=16]), 0) if w[unsafe_offset=14] == 2.0 else 0
    # reference_values: a list of numbers (mode 1: word 19 its count) or ONE TEXT label (mode 2, audit M-XCL: word 19
    # its packed byte words' count; core/xcluster_schema.mojo `harmony_reference_hook`). Mode 2 was missed here, so
    # NEW refused every text reference ("a Harmony member takes 20 parameter words") and theta's / lamb's tails would
    # have been read over the text's words (smoke p3xcl:413)
    return max(Int(w[unsafe_offset=19]), 0) if (w[unsafe_offset=17] == 1.0 or w[unsafe_offset=17] == 2.0) else 0


def _word_count(kind: Int, w: _Words, given: Int) raises -> Int:
    """The NEW word count of a published kind for these words: its scalar
    words, or (lane mf-clu6) those plus its data words."""
    var base = _param_count(kind)
    if kind == _KIND_HARMONY and given >= base:
        # its three float64 tails (theta, lamb, reference_values lists), each only in its list mode (lane M-XCL)
        return base + _harmony_tail(w, 0) + _harmony_tail(w, 1) + _harmony_tail(w, 2)
    if (kind == _KIND_SOM or kind == _KIND_FLOWSOM) and given >= base:
        # the given initial codes' and the importance weights' float32 words (lane M-XCL)
        return (base + member_words_f32_slots(Int(w[unsafe_offset=24]) * Int(w[unsafe_offset=25]))
            + member_words_f32_slots(max(Int(w[unsafe_offset=26]), 0)))
    if given <= base:
        return base
    if kind == _KIND_MINIBATCH and given >= _MB_DATA:
        return _MB_DATA + member_words_f32_slots(Int(w[unsafe_offset=11]) * Int(w[unsafe_offset=12]))
    if kind == _KIND_MEANSHIFT and given >= _MS_DATA:
        return _MS_DATA + member_words_f32_slots(Int(w[unsafe_offset=6]) * Int(w[unsafe_offset=7]))
    if kind == _KIND_AFFINITY and given >= _AP_DATA:
        return _AP_DATA + member_words_f32_slots(Int(w[unsafe_offset=8]))
    if kind == _KIND_BGMM and given >= _BG_DATA:
        return _bgmm_offsets(w)[6]
    if kind == _KIND_OPTICS and given >= _OPTICS_WORDS + 3:
        # [the form, the size, 0] and one value a feature, or mahalanobis' matrix (core/pairwise_ask.mojo)
        return _OPTICS_WORDS + pairwise_tail_words(w[unsafe_offset=_OPTICS_WORDS], w[unsafe_offset=_OPTICS_WORDS + 1])
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member's data words are incomplete")


def _mint(words: _Words, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock; a default state is forgotten, with no
    resident handle)."""
    var state = XClusterMemberSlot()
    state.kind = Int(words[unsafe_offset=0])
    # One copy: the words may carry a data block (lane mf-clu6).
    state.words = List[Float64](unsafe_uninit_length=count)
    unsafe_memcpy(dest=state.words.unsafe_ptr(), src=words, count=count)
    return _STORE.mint(state^)


def _driver(call: _Call) -> KMeansVariantsDriver:
    return KMeansVariantsDriver(call[].route.entry.call)


def _release_resident(slot: _Slot, call: _Call) raises:
    """Release the slot's resident leaf centers (a GPU image's handle) and the
    slot of AffinityPropagation's similarities, before a new fit or import and
    at free."""
    if slot[].affinity_slot >= 0:
        var kept = slot[].affinity_slot
        slot[].affinity_slot = -1
        arena_cache_free(slot[].affinity_store, kept)
    if slot[].handle < 0:
        return
    var handle = slot[].handle
    slot[].handle = -1
    _driver(call).release(handle)


def _resident_keep(slot: _Slot, call: _Call, handle: Int) raises:
    """THE FIRST-QUERY RACE (wave 7 round 3, lane R3-CLU; obligation 3 of
    bindings/member_held_view_door.mojo THE SAFETY RULES): two first queries
    on one held state (two threads, the GIL released) both see no resident
    leaf centers and both prepare them. The store's lock decides which handle
    the slot keeps; the other copy is released at once (never leaked, never a
    handle overwritten under a reader). Only the build path takes the lock
    (once per fitted state; a query that finds the handle takes none)."""
    var lock = _STORE.lock_word()  # the store's lock word, as before (core/member_store.mojo)
    var spare = handle
    shared_slot_lock(lock)
    if slot[].handle < 0:
        _handle_publish(slot, handle)
        spare = -1
    shared_slot_unlock(lock)
    if spare >= 0:
        _driver(call).release(spare)


@always_inline
def _handle_publish(slot: _Slot, handle: Int):
    """The resident handle stored with RELEASE order (lane leftovers-a, concurrency latent item: a query that finds
    it reads it with ACQUIRE, `_handle_seen`)."""
    Atomic.store[ordering=Ordering.RELEASE](
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].handle))), Int64(handle))


@always_inline
def _handle_seen(slot: _Slot) -> Int:
    """The resident handle read with ACQUIRE order (-1: none yet); read ONCE per query into a local."""
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].handle)))))


def _whole_x(call: _Call, kind: Int) raises:
    """X is a whole dense host float32 view: no index, no device view."""
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + _name(kind) + " member reads no row or column index"
            + " (a fold is handed over as gathered host words)")
    if call[].x.home == MEMBER_HOME_DEVICE or not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + _name(kind) + " member reads X as a dense host float32 view")


def _destination(call: _Call, rows: Int, cols: Int, dtype: Int, what: String) raises:
    if not call[].dst.dense_host(dtype):
        raise Error("TypeError: an x_cluster member writes " + what + " as a dense host "
            + (String("int32") if dtype == MEMBER_I32 else String("float32")) + " view")
    if call[].dst.rows != rows or call[].dst.cols != cols:
        raise Error("ValueError: " + what + " holds " + String(rows) + " x " + String(cols) + " values")


def _copy_i32(dst: Int, values: List[Int32], count: Int):
    if count > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst),
            src=values.unsafe_ptr(), count=count)


def _copy_f32(dst: Int, values: List[Float32], count: Int):
    if count > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst),
            src=values.unsafe_ptr(), count=count)


# ---------------------------------------------------------------- shared fit checks
def _fit_weights(call: _Call, kind: Int, rows: Int) raises -> VariantsSpan:
    """The caller's sample weights as a borrowed span (no copy), or none."""
    if call[].weights.rows == 0:
        return VariantsSpan(0, 0)
    if not call[].weights.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + _name(kind) + " member reads sample_weight as a dense host float32 view")
    if call[].weights.rows * call[].weights.cols != rows:
        raise Error("ValueError: sample_weight and X have different numbers of rows")
    return VariantsSpan(call[].weights.data, rows)


def _fit_output(call: _Call, kind: Int, rows: Int, k: Int) raises -> Int:
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    elif output == MEMBER_OP_TRANSFORM:
        _destination(call, rows, k, MEMBER_F32, "the distance buffer")
    elif output != 0:
        member_unsupported(_name(kind), output)
    return output


def _fit_done(slot: _Slot, call: _Call, output: Int, rows: Int) raises:
    if output == MEMBER_OP_PREDICT:
        _copy_i32(call[].dst.data, slot[].labels, rows)
    elif output == MEMBER_OP_TRANSFORM:
        _centers_query(slot, call, _RES_TRANSFORM)


# ---------------------------------------------------------------- MiniBatchKMeans
def _labels_wanted(call: _Call) -> Bool:
    """compute_labels: False only where the FIT option word 1 says so (a caller that sends no options wants them).
    Read once per fit or partial step."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or not call[].params or call[].param_count <= _FIT_OPTION_LABELS:
        return True
    return history_asked(call, _FIT_OPTION_LABELS)


def _minibatch_fit(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind
    _whole_x(call, kind)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var w = slot[].words.unsafe_ptr()
    var k = Int(w[unsafe_offset=1])
    if k > rows:
        raise Error("mojolearn: n_clusters=" + String(k) + " exceeds n_samples=" + String(rows))
    var weights = _fit_weights(call, kind, rows)
    # Explicit starting centers (lane mf-clu6): the door's refusals in its
    # order (bindings/cluster_fit_public_native_unpack.mojo `_init_array`:
    # a NaN or an infinity, then the shape), then the entry's auxiliary words
    # are the centers, and the weights go by their own address word (audit
    # w1011a: they were copied behind the centers): the caller's words, or a
    # fold's slot. Under MEMBER_SEEDS_LENT (lane typed-core-L4 wave 4f) the
    # caller lent those auxiliary words in `call.y`, admitted and refused in
    # its order: read by pointer, nothing copied or rescanned.
    var lent = (call[].flags & MEMBER_SEEDS_LENT) != 0
    var has_init = (w[unsafe_offset=2] == 2.0) if lent else (len(slot[].words) > _param_count(kind))
    var auxiliary = VariantsSpan(0, 0)
    var weights_word = weights.address
    if lent:
        auxiliary = _lent_aux(call, kind)
        weights_word = 0  # (the caller lent them behind the centers)
    elif has_init:
        var start_rows = Int(w[unsafe_offset=11])
        var start_cols = Int(w[unsafe_offset=12])
        if not host_all_finite_f32(_data(slot, _MB_DATA), start_rows * start_cols):
            raise Error("mojolearn: init contains NaN or infinity")
        if start_rows != k or start_cols != cols:
            raise Error("The shape of the initial centers (" + String(start_rows) + ", " + String(start_cols)
                + ") does not match the number of clusters " + String(k) + " and features " + String(cols) + ".")
        auxiliary = VariantsSpan(Int(_data(slot, _MB_DATA)), k * cols)  # (the state's own words, read in place)
    var output = _fit_output(call, kind, rows, k)
    var wanted = _labels_wanted(call)
    if output == MEMBER_OP_PREDICT and not wanted:
        raise Error("AttributeError: 'MiniBatchKMeans' object has no attribute 'labels_'")  # fit(X).labels_
    _release_resident(slot, call)
    slot[].clear()
    # store_history (lane w530-t11b): the FIT option word 0, read once per fit; one row [ewa inertia, batch inertia,
    # squared center shift] per step after the first (max_iter * rows / batch steps at most)
    var history = 0
    if history_asked(call, _FIT_OPTION_HISTORY):
        var batch = max(min(Int(w[unsafe_offset=7]), rows), 1)
        slot[].history.begin(3, max(Int(w[unsafe_offset=4]), 0) * rows // batch)
        history = slot[].history.address()
    var request = MiniBatchFitRequest(VariantsSpan(call[].x.data, rows * cols), auxiliary, rows, cols, k,
        Int(w[unsafe_offset=4]), Int(w[unsafe_offset=7]), Int(w[unsafe_offset=8]), Int(w[unsafe_offset=9]), Int(w[unsafe_offset=3]), has_init, Int(bitcast[DType.int64](w[unsafe_offset=6])),
        w[unsafe_offset=2] == 1.0, weights.count > 0, (call[].route.flags & VARIANTS_CAP_DEVSCAN) != 0, w[unsafe_offset=5], w[unsafe_offset=10], history,
        wanted, weights_word)
    var result = VariantsResultSlot()
    try:
        _driver(call).minibatch_fit(request, result)
    except error:
        if String(error).find("contains NaN or infinity") >= 0:
            raise Error("mojolearn: X contains NaN or infinity")
        raise error
    swap(slot[].centers, result.storage[0].centers)
    swap(slot[].counts, result.storage[0].counts)
    if wanted:
        swap(slot[].labels, result.storage[0].labels)
    var scalars: List[Float64] = [result.storage[0].inertia, Float64(result.storage[0].steps),
        Float64(result.storage[0].iterations)]
    slot[].scalars = scalars^
    # `fit_loop_` (lane ab-loop-mode): the fit loop's steps and milliseconds, as the door published them.
    var step: List[Float64] = [Float64(result.storage[0].loop.iterations), result.storage[0].loop.milliseconds()]
    slot[].step = step^
    # the same two words kept by name across partial steps (FAMILY + 48, lane M-XCL): two float64, once per fit
    slot[].fit_loop = slot[].step.copy()
    slot[].features = cols
    slot[].fitted = True
    _fit_done(slot, call, output, rows)


def _lent_aux(call: _Call, kind: Int) raises -> VariantsSpan:
    """The entry's auxiliary words the caller lent in `call.y` (empty: none)."""
    var count = call[].y.rows * call[].y.cols
    if count == 0:
        return VariantsSpan(0, 0)
    if not call[].y.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + _name(kind) + " member reads its lent auxiliary words as a dense host float32 view")
    return VariantsSpan(call[].y.data, count)


def _minibatch_partial(slot: _Slot, call: _Call) raises:
    """One `MiniBatchKMeans.partial_fit` step (module docstring): the door's
    `minibatch_partial` entry call on the lent auxiliary words and the nine
    step words; the state takes the step's centers, counts and labels (no
    copy) and keeps the carried stream in its step block."""
    var kind = slot[].kind
    if not call[].params or (call[].flags & MEMBER_FIT_OPTIONS) != 0:
        # no step words: the state carries the stream itself (lane M-XCL, pass 3; module note)
        _minibatch_partial_kept(slot, call)
        return
    _whole_x(call, kind)
    if call[].param_count != _MB_STEP_WORDS:
        raise Error("mojolearn: internal error (please report it): a MiniBatchKMeans partial_fit takes " + String(_MB_STEP_WORDS) + " step words")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var s = _Words(unsafe_from_address=call[].params)
    var auxiliary = _lent_aux(call, kind)
    var request = MiniBatchPartialRequest(VariantsSpan(call[].x.data, rows * cols), auxiliary, rows, cols,
        Int(slot[].words[1]), s[unsafe_offset=0] != 0.0, Int(s[unsafe_offset=1]), Int(s[unsafe_offset=2]), Int(s[unsafe_offset=3]), Int(s[unsafe_offset=4]), Int(s[unsafe_offset=5]), Int(s[unsafe_offset=6]),
        s[unsafe_offset=7] != 0.0, s[unsafe_offset=8], 0)  # (the caller lent the weights behind the centers)
    _release_resident(slot, call)
    slot[].clear()
    var result = VariantsResultSlot()
    _driver(call).minibatch_partial(request, result)
    swap(slot[].centers, result.storage[0].centers)
    swap(slot[].counts, result.storage[0].counts)
    swap(slot[].labels, result.storage[0].labels)
    var scalars: List[Float64] = [result.storage[0].inertia, 0.0, 0.0]
    slot[].scalars = scalars^
    var step: List[Float64] = [Float64(result.storage[0].state_hi), Float64(result.storage[0].state_lo),
        Float64(result.storage[0].since_reassignment)]
    slot[].step = step^
    slot[].features = cols
    slot[].fitted = True


comptime _MB_STREAM_WORDS = 6
# MiniBatchKMeans NEW word [9] for init_size=None on the C path (core/schema/xcluster.json "none": 0.5): no int, so an
# explicit init_size=0 stays explicit for a first partial step; `Int(w[9])` is 0 for a fit, the door's None word
comptime _MB_INIT_SIZE_NONE = 0.5


def _minibatch_partial_kept(slot: _Slot, call: _Call) raises:
    """One `MiniBatchKMeans.partial_fit` step with the stream kept by the STATE (lane M-XCL, pass 3; module note):
    the public door's `minibatch_public_partial_fit` (bindings/member_xcluster_public_door.mojo:717-836), read for
    read, with the model's `_partial_batch` / `_partial_init` / `_partial_state` / `n_steps_` here in the slot.
    The same entry call (`minibatch_partial`) on auxiliary words laid out once per step, as the door's
    `VariantsAuxiliaryPins` lays them out (the first step's explicit starting centers, or the state's centers and
    counts; the weights by their own address). The state is replaced only when the step returns (a refused step keeps the previous
    fit, as the door's model keeps its attributes). Once per partial_fit call; no loop over rows here."""
    var kind = slot[].kind
    _whole_x(call, kind)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var w = slot[].words.unsafe_ptr()
    var asked = Int(w[unsafe_offset=1])
    var k = _clusters(slot)  # (a fitted state's own centers)
    var first = not slot[].fitted
    if not first and len(slot[].stream) != _MB_STREAM_WORDS:
        # a state fitted by `fit` (or imported): continue from its centers and counts with the stream started from
        # the seed and this X's batch, as the door writes `_partial_batch`, `_partial_init` and `_partial_state`
        # (:735-744) before its feature check
        var seed0 = Int(bitcast[DType.int64](w[unsafe_offset=6]))
        var started: List[Float64] = [Float64(minibatch_partial_batch(Int(w[unsafe_offset=7]), rows)), 0.0, 0.0,
            Float64(minibatch_seed_high(seed0)), Float64(minibatch_seed_low(seed0)), 0.0]
        slot[].stream = started^
    if not first and cols != slot[].features:
        raise Error("X has " + String(cols) + " features, MiniBatchKMeans was fitted with " + String(slot[].features))
    var weights = _fit_weights(call, kind, rows)
    var batch = 0
    var mode = 0
    var init_size = 0
    var high = 0
    var low = 0
    var since = 0
    # n_steps_ / n_iter_ carried as the door's model carries them (origin/main bindings/cluster_fit_public_native_pack.mojo
    # :173-178: n_steps_ = getattr(model, 'n_steps_', 0) + 1, n_iter_ untouched): a fit's values when one ran before,
    # else 0 steps and n_iter_ -1, absent (parity-main G12: a first step after a fit restarted n_steps_ at 1 and
    # n_iter_ read 0 with no fit)
    var prev_steps = 0.0
    var prev_iter = -1.0
    if len(slot[].scalars) >= 3:
        prev_steps = slot[].scalars[1]
        prev_iter = slot[].scalars[2]
    var auxiliary = VariantsSpan(0, 0)  # the starting centers, or the state's centers and counts
    var aux = List[Float32]()
    if first:
        cluster_rows_cover(k, rows)
        batch = minibatch_partial_batch(Int(w[unsafe_offset=7]), rows)
        # NEW word [9] _MB_INIT_SIZE_NONE (0.5, no int) is init_size=None (the schema's "none"; audit M-XCL: it was 0,
        # so an explicit init_size=0 took None's 3 * batch where the door's explicit 0 takes 3 * n_clusters,
        # bindings/member_xcluster_public_door.mojo:759-762); a fit reads Int(w[9]) = 0 for None, as before
        init_size = minibatch_partial_init_size(w[unsafe_offset=9] != _MB_INIT_SIZE_NONE, Int(w[unsafe_offset=9]), batch, k, rows)
        var has_init = len(slot[].words) > _param_count(kind)
        mode = 2 if has_init else (1 if w[unsafe_offset=2] == 1.0 else 0)
        if has_init:
            # the door's `_init_array` refusals, in its order (a NaN or an infinity, then the shape), as the fit's
            var start_rows = Int(w[unsafe_offset=11])
            var start_cols = Int(w[unsafe_offset=12])
            if not host_all_finite_f32(_data(slot, _MB_DATA), start_rows * start_cols):
                raise Error("mojolearn: init contains NaN or infinity")
            if start_rows != k or start_cols != cols:
                raise Error("The shape of the initial centers (" + String(start_rows) + ", " + String(start_cols)
                    + ") does not match the number of clusters " + String(k) + " and features " + String(cols) + ".")
            auxiliary = VariantsSpan(Int(_data(slot, _MB_DATA)), k * cols)  # (the state's own words, read in place)
        var seed = Int(bitcast[DType.int64](w[unsafe_offset=6]))
        high = minibatch_seed_high(seed)
        low = minibatch_seed_low(seed)
        since = 0
    else:
        batch = Int(slot[].stream[0])
        mode = Int(slot[].stream[1])
        init_size = Int(slot[].stream[2])
        high = Int(slot[].stream[3])
        low = Int(slot[].stream[4])
        since = Int(slot[].stream[5])
        if len(slot[].centers) != k * cols or len(slot[].counts) != k:
            raise Error("ValueError: MiniBatchKMeans.partial_fit continues from the centers of the last fit and the number of "
                + "samples in each, and this model does not hold them (it was loaded from a file without counts_); call fit "
                + "first")
        if len(slot[].scalars) >= 3:
            prev_steps = slot[].scalars[1]
            prev_iter = slot[].scalars[2]
        aux = List[Float32](unsafe_uninit_length=k * cols + k)
        unsafe_memcpy(dest=aux.unsafe_ptr(), src=slot[].centers.unsafe_ptr(), count=k * cols)
        unsafe_memcpy(dest=aux.unsafe_ptr().unsafe_offset(k * cols), src=slot[].counts.unsafe_ptr(), count=k)
        auxiliary = VariantsSpan(Int(aux.unsafe_ptr()), len(aux))
    # (audit w1011a: the weights go by their own address; they were copied behind the centers)
    # the step reassigns when a center holds no row or 10 * n_clusters rows went by, n_clusters the parameter's
    # (scikit-learn's `_random_reassign`), and it compares its count with 10 * k: the count goes in shifted by the difference
    # of the two, 0 unless a set_params changed n_clusters, and is counted here again
    var shift = 0 if first else 10 * (k - asked)
    var next = since + batch
    if shift != 0:
        var due = next >= 10 * asked
        for j in range(k):  # small-loop(the centers, after a set_params of n_clusters only)
            due = due or slot[].counts[j] == Float32(0)
        next = 0 if due else next
    var request = MiniBatchPartialRequest(VariantsSpan(call[].x.data, rows * cols), auxiliary, rows, cols, k, first,
        mode, init_size, batch, since + shift, high, low, weights.count > 0, w[unsafe_offset=10], weights.address)
    var result = VariantsResultSlot()
    _driver(call).minibatch_partial(request, result)
    _ = len(aux)  # the auxiliary words outlive the entry
    if shift == 0:
        next = result.storage[0].since_reassignment
    _release_resident(slot, call)
    slot[].clear()  # the kept fit loop and stream stay (XClusterMemberSlot.clear)
    swap(slot[].centers, result.storage[0].centers)
    swap(slot[].counts, result.storage[0].counts)
    if _labels_wanted(call):
        swap(slot[].labels, result.storage[0].labels)
    var scalars: List[Float64] = [result.storage[0].inertia, prev_steps + 1.0, prev_iter]
    slot[].scalars = scalars^
    var step: List[Float64] = [Float64(result.storage[0].state_hi), Float64(result.storage[0].state_lo),
        Float64(next)]
    slot[].step = step^
    # the carried stream, written IN PLACE (audit M-XCL: a new six-word list was built per step); a first step sizes
    # it once
    if len(slot[].stream) != _MB_STREAM_WORDS:
        slot[].stream = List[Float64](length=_MB_STREAM_WORDS, fill=0.0)
    slot[].stream[0] = Float64(batch)
    slot[].stream[1] = Float64(mode)
    slot[].stream[2] = Float64(init_size)
    slot[].stream[3] = Float64(result.storage[0].state_hi)
    slot[].stream[4] = Float64(result.storage[0].state_lo)
    slot[].stream[5] = Float64(next)
    slot[].features = cols
    slot[].fitted = True


# ---------------------------------------------------------------- MeanShift
def _meanshift_fit(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind
    _whole_x(call, kind)
    if call[].weights.rows > 0:
        raise Error("TypeError: MeanShift takes no sample_weight")
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        _destination(call, call[].x.rows, 1, MEMBER_I32, "the label buffer")
    elif output != 0:
        member_unsupported(_name(kind), output)
    if not call[].route.has_second:
        raise Error("mojolearn: internal error (please report it): a MeanShift member's route holds no centroid-fit entry")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var w = slot[].words.unsafe_ptr()
    # Explicit seeds (lane mf-clu6): the door's refusals in its order
    # (`meanshift_fit_stage`: a NaN or an infinity, then the feature count).
    var seeds = VariantsSpan(0, 0)
    var n_seeds = 0
    if (call[].flags & MEMBER_SEEDS_LENT) != 0:
        # MEMBER_SEEDS_LENT: the caller's admitted seeds (finite, X's width: its refusals ran in the door's
        # order), borrowed by pointer for this fit as the door passed them; no copy, no second scan.
        if call[].y.rows > 0:
            if not call[].y.dense_host(MEMBER_F32) or call[].y.cols != cols:
                raise Error("TypeError: a MeanShift member reads lent seeds as dense host float32 rows of X's width")
            n_seeds = call[].y.rows
            seeds = VariantsSpan(call[].y.data, n_seeds * cols)
    elif len(slot[].words) > _param_count(kind):
        n_seeds = Int(w[unsafe_offset=6])
        var seed_cols = Int(w[unsafe_offset=7])
        if not host_all_finite_f32(_data(slot, _MS_DATA), n_seeds * seed_cols):
            raise Error("mojolearn: seeds contains NaN or infinity")
        meanshift_seed_features(seed_cols, cols)
        seeds = VariantsSpan(Int(_data(slot, _MS_DATA)), n_seeds * seed_cols)
    _release_resident(slot, call)
    slot[].clear()
    var request = MeanShiftFitRequest(VariantsSpan(call[].x.data, rows * cols), seeds, rows, cols, n_seeds,
        w[unsafe_offset=2] != 0.0, Int(w[unsafe_offset=3]), w[unsafe_offset=4] != 0.0, Int(w[unsafe_offset=5]), w[unsafe_offset=1])
    var result = CentroidFitResultSlot()
    CentroidFitDriver(call[].route.second.call).meanshift(request, result)
    swap(slot[].centers, result.storage[0].centers)
    swap(slot[].labels, result.storage[0].labels)
    var scalars: List[Float64] = [result.storage[0].bandwidth, Float64(result.storage[0].iterations)]
    slot[].scalars = scalars^
    slot[].features = cols
    slot[].fitted = True
    _fit_done(slot, call, output, rows)


# ---------------------------------------------------------------- AffinityPropagation
def _affinity_fit(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind
    _whole_x(call, kind)
    if call[].weights.rows > 0:
        raise Error("TypeError: AffinityPropagation takes no sample_weight")
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        _destination(call, call[].x.rows, 1, MEMBER_I32, "the label buffer")
    elif output != 0:
        member_unsupported(_name(kind), output)
    if not call[].route.has_second:
        raise Error("mojolearn: internal error (please report it): an AffinityPropagation member's route holds no centroid-fit entry")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var w = slot[].words.unsafe_ptr()
    # affinity='precomputed' and a per-sample preference (lane mf-clu6): the
    # door's refusals in its order (`affinity_fit_stage`: the square
    # similarity matrix, then one preference per sample).
    var precomputed = _affinity_precomputed(slot)
    if precomputed and sparse_distances_from(call[].flags):
        # scikit-learn takes no sparse matrix of similarities (sklearn/cluster/_affinity_propagation.py `fit`)
        raise Error(sparse_refuse_text(String("AffinityPropagation with affinity='precomputed'")))
    affinity_similarity_square(precomputed, rows, cols)
    var preference = VariantsSpan(0, 0)
    if Int(w[unsafe_offset=5]) == 2 and (call[].flags & MEMBER_PREF_LENT) != 0:
        # MEMBER_PREF_LENT: the caller's prepared preference words, borrowed by pointer for this fit.
        var count = call[].y.rows * call[].y.cols
        if count > 0 and not call[].y.dense_host(MEMBER_F32):
            raise Error("TypeError: an AffinityPropagation member reads a lent preference as dense host float32")
        affinity_preference_rows(count, rows)
        preference = VariantsSpan(call[].y.data if count > 0 else 0, count)
    elif Int(w[unsafe_offset=5]) == 2:
        affinity_preference_rows(Int(w[unsafe_offset=8]), rows)
        preference = VariantsSpan(Int(_data(slot, _AP_DATA)), Int(w[unsafe_offset=8]))
    _release_resident(slot, call)
    slot[].clear()
    var request = AffinityFitRequest(VariantsSpan(call[].x.data, rows * cols), preference, rows, cols,
        precomputed, Int(w[unsafe_offset=5]), Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]), Int(bitcast[DType.int64](w[unsafe_offset=4])), w[unsafe_offset=1], w[unsafe_offset=6])
    var result = CentroidFitResultSlot()
    # audit w1025a: over an X on the device the n x n similarities stay there, in a slot the state owns from here
    # (`_release_resident` frees it, also after a refused fit), and come home at affinity_matrix_'s first read; they came
    # home at every such fit
    var word = 0
    if call[].x.data < 0:
        var made = member_handoff_new(call[].route, rows, rows)
        word = member_x_word(made.view())
        slot[].affinity_store = made.store
        slot[].affinity_slot = made.slot
        made.slot = -1
    CentroidFitDriver(call[].route.second.call).affinity(request, result, word)
    swap(slot[].centers, result.storage[0].centers)
    swap(slot[].labels, result.storage[0].labels)
    swap(slot[].exemplars, result.storage[0].center_indices)
    swap(slot[].affinity, result.storage[0].affinity)
    swap(slot[].messages, result.storage[0].message_diagonal)
    var scalars: List[Float64] = [Float64(result.storage[0].iterations)]
    slot[].scalars = scalars^
    slot[].features = cols
    slot[].fitted = True
    _fit_done(slot, call, output, rows)


def _affinity_home(slot: _Slot) raises:
    """The similarities a fit left on the device, read home into the state's list and their slot freed: the first export
    of the affinity block. Nothing for a state that holds the words."""
    if slot[].affinity_slot < 0:
        return
    var n = len(slot[].labels)
    slot[].affinity = List[Float32](length=n * n, fill=Float32(0.0))
    arena_store_read(slot[].affinity_store, slot[].affinity_slot, Int(slot[].affinity.unsafe_ptr()), n * n)
    var kept = slot[].affinity_slot
    slot[].affinity_slot = -1
    arena_cache_free(slot[].affinity_store, kept)


def _affinity_precomputed(slot: _Slot) raises -> Bool:
    return len(slot[].words) > _param_count(_KIND_AFFINITY) and slot[].words[7] != 0.0


def _affinity_predict(slot: _Slot, call: _Call) raises:
    """Nearest exemplar; every row -1 when the fit found none. A
    precomputed fit has no centers: scikit-learn's own refusal
    (sklearn/cluster/_affinity_propagation.py `AffinityPropagation.predict`)."""
    if _affinity_precomputed(slot):
        raise Error("Predict method is not supported when affinity='precomputed'.")
    if slot[].fitted and len(slot[].centers) == 0:
        var rows = _query_rows(slot, call)
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
        admitted_fill[DType.int32](MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].dst.data),
            rows, Int32(-1))
        return
    _centers_query(slot, call, _RES_PREDICT)


# ---------------------------------------------------------------- OPTICS (lane mf-member8)
def _attribute_of(operation: Int) -> String:
    """The public method an operation is (scikit-learn's AttributeError names it)."""
    if operation == MEMBER_OP_PREDICT:
        return "predict"
    if operation == MEMBER_OP_PREDICT_PROBA:
        return "predict_proba"
    if operation == MEMBER_OP_TRANSFORM:
        return "transform"
    if operation == MEMBER_OP_SCORE:
        return "score"
    if operation == MEMBER_OP_SCORE_SAMPLES:
        return "score_samples"
    return "operation " + String(operation)


def _optics_float(value: Float64, is_float: Bool) -> String:
    """The value as `str(value)` prints it: an int, or a float."""
    if is_float:
        return String(value)
    return String(Int(value))


def _optics_size(mode: Int, value: Float64, is_float: Bool, n: Int, name: String) raises -> Int:
    """`OPTICS._size` (bindings/cluster_fit_public_native_unpack.mojo
    `_optics_size`) over the admitted words: a count in [2, n] (an int, or an
    integral float above 1), or a fraction in (0, 1] of n (at least 2). The
    refusals that need no row count were raised at admission, in its words.
    Mode 2: a count the caller already refused against THIS X's rows (the
    public `OPTICS.fit`, which admits X first): no second check. Mode 3: a
    fraction from that same caller (as mode 1)."""
    if mode == 2:
        return Int(value)
    # A float above 1 (mode 1 from the schema's float form) is a count, as origin/main's `_optics_size` read it
    # (parity-main G12): an integral float in [2, n], else the count words. Mode 3 values are in (0, 1].
    if mode == 0 or value > 1.0:
        if Float64(Int(value)) != value or value < 2.0 or value > Float64(n):
            raise Error(name + " must be no greater than the number of samples (" + String(n) + ") and >= 2, got "
                        + _optics_float(value, is_float))
        return Int(value)
    return max(2, Int(value * Float64(n)))


#: OPTICS' FIT option words (lane w749b; core/schema/xcluster.json "pack": {"fit_option": 0 / 1}): algorithm (0
#: 'auto' and 'brute', 2 'kd_tree', 3 'ball_tree') and leaf_size (a tree word's; unread otherwise). Read once a fit.
comptime _OPTICS_OPTION_ALGORITHM = 0
comptime _OPTICS_OPTION_LEAF_SIZE = 1


def _optics_weighted(slot: _Slot) -> Bool:
    """An OPTICS state with minkowski's weights in metric_params (lane w849): its fit moves X. Not one of a metric the fit
    asks of pairwise_distances, which takes the values itself (lane w1050) unless a tree is asked (`_optics_tree_code`)."""
    return len(slot[].words) > _OPTICS_WORDS and slot[].words[9] < Float64(PAIRWISE_METRIC_BASE)


def _optics_moved(slot: _Slot, call: _Call, power: Float64, mut held: HandedSlot, mut home: List[Float32]) raises -> Int:
    """X in the weighted distance's space (neighbors/metric_space.mojo): the unweighted distances of the moved rows are
    the weighted ones of X, so the fit after it is the one without weights. By the neighbours provider of the route's
    column, once per fit; X is tested finite first. X is host rows or, on a GPU route, the word of a slot (a hand-off X, a
    fold's rows), which is tested and moved there: only its first row, the map's centre, comes to the host. Returns the
    address word the fit reads the moved rows at: on a GPU route THE FOLD X WORD of a slot `held` makes and owns (audit
    w997a: the moved rows came down and went up again), else the address of `home`, which then holds them. THE CALLER
    names both again after the fit."""
    if not call[].route.has_fourth:
        raise Error("mojolearn: internal error (please report it): an OPTICS member with metric_params weights needs the neighbours provider")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var x = call[].x.data
    if not _optics_finite(call, x, rows, cols):
        admitted_finite_refuse(1, "OPTICS")
    var space = metric_space_take_list(slot[].words, _OPTICS_WORDS)
    if x < 0:
        var first = List[Float32](length=cols, fill=Float32(0.0))
        var centre = member_words_view(first, 1, cols)
        member_handoff_read_view(call[].route, member_word_view(x, 1, cols), centre.data)
        metric_space_build(space, power, cols, centre.data)
        _ = first^  # written and read through the view
    else:
        metric_space_build(space, power, cols, x)
    var word = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if member_handoff_route(call[].route):
            word = held.make(call[].route, rows, cols)
    if word == 0:
        home = List[Float32](unsafe_uninit_length=max(rows * cols, 1))  # every word written by the move
        word = Int(home.unsafe_ptr())
    metric_space_overflow(nb_metric_space_call(call[].route.fourth.call, x,
        Int(space.centre.unsafe_ptr()), Int(space.words.unsafe_ptr()), word, rows, cols, space.kind))
    _ = space^  # the map's words, read through their addresses
    return word


def _optics_finite(call: _Call, x: Int, rows: Int, cols: Int) raises -> Bool:
    """Whether the rows at the word `x` are finite: tested where they lie, host rows or a slot's. Once per fit."""
    if x < 0:
        return member_handoff_finite(call[].route, member_word_view(x, rows, cols))
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x), rows * cols)


def _optics_tree_code(slot: _Slot, kind: Int, metric: OpticsMetric) raises -> Int:
    """The distance code of OPTICS' tree `kind`, or the refusal of a metric that tree does not search, before anything is
    computed. A k-d tree serves 'euclidean', 'manhattan', 'chebyshev' and 'minkowski'; a ball tree also the metrics of
    cluster/neighbor_words.mojo `neighbor_pairwise_code` ('canberra', 'braycurtis', 'hamming', 'haversine', those of true
    and false) and, over the rows moved into the metric's space (NEIGHBOR_CODE_MOVED added), 'seuclidean', 'mahalanobis'
    and a weighted 'minkowski', as scikit-learn's. Once per fit with a tree word."""
    var weighted = len(slot[].words) > _OPTICS_WORDS
    var code = -1
    var name = String("cosine")
    if metric.code == -1 or metric.code == 0 or (metric.code == -2 and metric.power == 2.0):
        code = DIST_L2_SQRT_EXPANDED
    elif metric.code == 1 or (metric.code == -2 and metric.power == 1.0):
        code = DIST_L1
    elif metric.code == 2:
        code = DIST_LINF
    elif metric.code == 3 or metric.code == -2:
        code = DIST_LP_UNEXPANDED
    elif metric.code == 5:
        name = String("precomputed")
    elif metric.code >= PAIRWISE_METRIC_BASE:
        code = neighbor_pairwise_code(metric.code - PAIRWISE_METRIC_BASE, weighted)
        name = pd_metric_name(metric.code - PAIRWISE_METRIC_BASE)
    if _optics_weighted(slot):
        code += NEIGHBOR_CODE_MOVED
        name = String("minkowski")
    neighbor_tree_admit("OPTICS", kind, code, name, metric.power, weighted)
    return code


def _optics_tree_knn(call: _Call, x: Int, kind: Int, leaf: Int, rows: Int, cols: Int, min_samples: Int,
                     code: Int, power: Float64, handed_word: Int = 0) raises -> List[Float32]:
    """OPTICS.fit UNDER A TREE WORD (lane w749b; AGENTS.md part 2 "A name runs what it names"; scikit-learn's
    compute_optics_graph: `nbrs = NearestNeighbors(algorithm=..., leaf_size=...)`, the core distances
    `nbrs.kneighbors(X, min_samples)[0][:, -1]`): the tree of `kind` is built over the fit's rows with the fit's
    leaf_size on this library's column and ONE k-NN query of every row (k = min_samples, the row itself first)
    gives the rows x min_samples distances the fit takes its core distances from (x_cluster/optics.mojo
    `optics_graph`); the tree is dropped. The ordering reads the pairwise distances whatever the word (each step's
    neighbourhood within max_eps is a compare on them). `code` and `power` are the tree's distance (`_optics_tree_code`,
    which refused the others). The rows are tested finite first.
    `x` is the word the fit reads them at: host rows, or on a GPU library a slot (a hand-off X, a fold's rows, moved
    rows), which the tree reads and the test reads on the device (audit w997a: they came home for it). Once per fit."""
    if min_samples < 1 or min_samples > rows:
        raise Error("ValueError: mojolearn OPTICS: min_samples=" + String(min_samples) + " is not between 1 and the "
            + String(rows) + " samples")
    if not _optics_finite(call, x, rows, cols):
        admitted_finite_refuse(1, "OPTICS")
    if handed_word < 0:
        # lane w997 (OPEN_WORK E2 (1)): THE DISTANCES STAY ON THE DEVICE, in the slot `handed_word` names (the
        # caller's, a GPU library: neighbors/handed_slot.mojo); the row numbers are not asked for (0). No list is
        # filled, and the list returned is empty
        neighbor_tree_knn_once("OPTICS", kind, leaf if leaf >= 1 else 30, x, rows, cols, code, power,
                               x, rows, min_samples, False, handed_word, 0)
        return List[Float32]()
    var distances = List[Float32](length=rows * min_samples, fill=Float32(0.0))
    var ids = List[Int32](length=rows * min_samples, fill=Int32(0))
    neighbor_tree_knn_once("OPTICS", kind, leaf if leaf >= 1 else 30, x, rows, cols, code, power,
                           x, rows, min_samples, False, Int(distances.unsafe_ptr()),
                           Int(ids.unsafe_ptr()))
    _ = len(ids) + len(distances)  # written through their addresses above
    return distances^


def _optics_fit(slot: _Slot, call: _Call) raises:
    """`OPTICS.fit(X)` (bindings/cluster_fit_public_native_pack.mojo
    `optics_fit`): the two sizes over X's row count, the precomputed square
    check, one OPTICS entry call on the borrowed X, its arrays kept."""
    var kind = slot[].kind
    _whole_x(call, kind)
    if call[].weights.rows > 0:
        raise Error("TypeError: OPTICS takes no sample_weight")
    # fit_predict (scikit-learn's ClusterMixin.fit_predict: fit, then labels_): the training labels into the
    # caller's int32 buffer, as every other kind of this member writes them (`_fit_done`); OPTICS has no predict.
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        _destination(call, call[].x.rows, 1, MEMBER_I32, "the label buffer")
    elif output != 0:
        member_unsupported(_name(kind), output)
    if not call[].route.has_third:
        raise Error("mojolearn: internal error (please report it): an OPTICS member's route holds no OPTICS entry")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var w = slot[].words.unsafe_ptr()
    var min_samples = _optics_size(Int(w[unsafe_offset=1]), w[unsafe_offset=2], w[unsafe_offset=3] != 0.0, rows, "min_samples")
    var min_cluster_size = min_samples
    if Int(w[unsafe_offset=4]) >= 0:
        min_cluster_size = _optics_size(Int(w[unsafe_offset=4]), w[unsafe_offset=5], w[unsafe_offset=6] != 0.0, rows, "min_cluster_size")
    var metric = OpticsMetric(Int(w[unsafe_offset=9]), w[unsafe_offset=10])
    # Size modes 2 / 3: the caller admitted X and ran the row-count refusals
    # and this square check in the public method's order (lane typed-core-L8
    # wave 4: once per fit, as the old door): not repeated here.
    if Int(w[unsafe_offset=1]) < 2:
        optics_precomputed_square(metric.code, rows, cols)
    # a sparse matrix of distances (core/sparse_admit.mojo): a pair it does not store is beyond every max_eps, and a row
    # holds its min_samples nearest (scikit-learn's `_kneighbors_from_graph`, its refusal). The extraction's eps keeps the
    # caller's own number.
    var reach = w[unsafe_offset=11]
    if metric.code == OPTICS_PRECOMPUTED and sparse_distances_from(call[].flags):
        reach = min(reach, SPARSE_REACH)
        var fewest = sparse_distances_least(call[].x.data, rows, "OPTICS")
        if fewest < min_samples:
            raise Error("ValueError: " + String(min_samples) + " neighbors per samples are required, but some samples have "
                + "only " + String(fewest) + " neighbors in precomputed graph matrix. Decrease number of neighbors used or "
                + "recompute the graph with more neighbors.")
    var is_xi = w[unsafe_offset=7] == 0.0
    var tree_word = Int(fit_option(call, _OPTICS_OPTION_ALGORITHM))
    var tree_code = _optics_tree_code(slot, tree_word, metric) if tree_word >= NEIGHBOR_ALGORITHM_KD_TREE else 0
    var tree_power = metric.power
    var moves = _optics_weighted(slot)
    if tree_code >= NEIGHBOR_CODE_MOVED:
        # a ball tree's 'seuclidean', 'mahalanobis' and weighted 'minkowski': the tree and the ordering both read the moved
        # rows, whose euclidean distances the first two are
        tree_code -= NEIGHBOR_CODE_MOVED
        moves = True
        if metric.code >= PAIRWISE_METRIC_BASE:
            metric = optics_euclidean_metric()
    var x = call[].x.data
    var moved = List[Float32]()
    var moved_slot = HandedSlot()
    if moves:
        x = _optics_moved(slot, call, w[unsafe_offset=10], moved_slot, moved)
    # lane w1050: a metric the fit has no kernel of its own for: its distances by pairwise_distances' run, once, which the
    # fit reads as a precomputed matrix; one compare a fit for every other metric
    var square = SquareDistances()
    var read_at = x
    var width = cols
    var fit_metric = metric.copy()
    if metric.code >= PAIRWISE_METRIC_BASE:
        read_at = square.form(call[].route, x, rows, cols,
                              pairwise_ask_of_words(slot[].words, metric.code, 0.0, _OPTICS_WORDS))
        width = rows
        fit_metric = OpticsMetric(OPTICS_PRECOMPUTED, 0.0)
    slot[].clear()
    var request = optics_fit_request(VariantsSpan(read_at, rows * width), rows, width, min_samples,
        min_cluster_size, is_xi, w[unsafe_offset=8] != 0.0, fit_metric, reach, w[unsafe_offset=12], w[unsafe_offset=13])
    var result = OpticsFitResultSlot()
    if tree_word >= NEIGHBOR_ALGORITHM_KD_TREE:
        # lane w749b: algorithm='kd_tree' / 'ball_tree' (the FIT option word 0: 2 / 3) takes the core distances
        # from that tree's k-NN (`_optics_tree_knn`); one compare per fit for 'auto' and 'brute'. The tree reads X where
        # the fit does: a hand-off X, a fold's rows or moved rows are the word of a slot, below 0 (audit w913c brought
        # them home for the tree; audit w997a: cluster/neighbor_search.mojo `neighbor_tree_build` reads the slot)
        # lane w997 (OPEN_WORK E2 (1)): on a GPU library the tree's distances stay on the device, in a slot OWNED HERE
        # (`knn_slot`, named again after the fit so that it outlives the fit's read) whose word the fit is given
        # where it was given the list's address; on the CPU column the list is where the fit reads it
        var knn_slot = HandedSlot()
        var knn_word = 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if member_handoff_route(call[].route):
                knn_word = knn_slot.make(call[].route, rows, min_samples)
        var knn = _optics_tree_knn(call, x, tree_word, Int(fit_option(call, _OPTICS_OPTION_LEAF_SIZE)), rows, cols,
                                   min_samples, tree_code, tree_power, knn_word)
        OpticsFitDriver(call[].route.third.call).fit_given(
            request, knn_word if knn_word < 0 else Int(knn.unsafe_ptr()), result)
        _ = len(knn)  # read by the fit through its address
        _ = knn_slot^  # the fit returned: its device copy of the slot was waited for inside it
    else:
        OpticsFitDriver(call[].route.third.call).fit(request, result)
    _ = moved^  # read by the fit through `x` (its device copy of the slot was waited for inside it)
    _ = moved_slot^
    _ = square^
    swap(slot[].core_distances, result.storage[0].core_distances)
    swap(slot[].reachability, result.storage[0].reachability)
    swap(slot[].ordering, result.storage[0].ordering)
    swap(slot[].predecessor, result.storage[0].predecessor)
    swap(slot[].labels, result.storage[0].labels)
    swap(slot[].hierarchy, result.storage[0].hierarchy)
    _ = result^
    var scalars: List[Float64] = [Float64(cols)]
    slot[].scalars = scalars^
    slot[].features = cols
    slot[].fitted = True
    _fit_done(slot, call, output, rows)


def _optics_block_at(index: Int) raises -> Int:
    if index == 0:
        return _BLOCK_LABELS
    if index >= 1 and index <= 5:
        return _BLOCK_OPTICS_CORE + index - 1
    if index == 6:
        return MEMBER_BLOCK_SCALARS
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an OPTICS member has 7 fitted blocks")


def _optics_export(slot: _Slot, call: _Call) raises:
    """A view of one of OPTICS's fitted arrays; the slot owns the words."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _optics_block_at(block)
    if block == _BLOCK_LABELS:
        call[].dst = _i32_view(slot[].labels, 1, len(slot[].labels))
    elif block == _BLOCK_OPTICS_CORE:
        call[].dst = _f32_view(slot[].core_distances, 1, len(slot[].core_distances))
    elif block == _BLOCK_OPTICS_REACH:
        call[].dst = _f32_view(slot[].reachability, 1, len(slot[].reachability))
    elif block == _BLOCK_OPTICS_ORDER:
        call[].dst = _i32_view(slot[].ordering, 1, len(slot[].ordering))
    elif block == _BLOCK_OPTICS_PRED:
        call[].dst = _i32_view(slot[].predecessor, 1, len(slot[].predecessor))
    elif block == _BLOCK_OPTICS_HIER:
        call[].dst = _i32_view(slot[].hierarchy, len(slot[].hierarchy) // 2, 2)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an OPTICS member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 7


def _optics_import(slot: _Slot, call: _Call) raises:
    """Round b (lane mf-member8): copy one of OPTICS's fitted arrays in (the
    export's blocks; an empty 'dbscan' hierarchy is not sent);
    MEMBER_IMPORT_DONE needs the five per-row arrays of one length and the
    scalars block [n_features_in_]."""
    var block = call[].block
    slot[].fitted = False
    if block == _BLOCK_LABELS:
        slot[].labels = _take_i32(call, "labels")
    elif block == _BLOCK_OPTICS_CORE:
        slot[].core_distances = _take_f32(call, "core distances")
    elif block == _BLOCK_OPTICS_REACH:
        slot[].reachability = _take_f32(call, "reachability")
    elif block == _BLOCK_OPTICS_ORDER:
        slot[].ordering = _take_i32(call, "ordering")
    elif block == _BLOCK_OPTICS_PRED:
        slot[].predecessor = _take_i32(call, "predecessor")
    elif block == _BLOCK_OPTICS_HIER:
        if call[].x.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the OPTICS hierarchy block holds two int32 words per cluster")
        slot[].hierarchy = _take_i32(call, "hierarchy")
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the OPTICS scalars block is one host float64 word (n_features_in_)")
        var scalars: List[Float64] = [_Words(unsafe_from_address=call[].x.data)[unsafe_offset=0]]
        slot[].scalars = scalars^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an OPTICS member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var n = len(slot[].labels)
    if (n == 0 or len(slot[].core_distances) != n or len(slot[].reachability) != n or len(slot[].ordering) != n
            or len(slot[].predecessor) != n or len(slot[].scalars) != 1):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted OPTICS state needs its labels, core distances, reachability, ordering, "
                    + "predecessors and scalars blocks")
    slot[].features = Int(slot[].scalars[0])
    slot[].fitted = True


# ---------------------------------------------------------------- BayesianGaussianMixture
def _bgmm_driver(call: _Call) raises -> BgmmDriver:
    if not call[].route.has_third:
        raise Error("mojolearn: internal error (please report it): a BayesianGaussianMixture member's route holds no mixture entry")
    return BgmmDriver(call[].route.third.call)


def _bgmm_ready(slot: _Slot) raises:
    """Check the scoring blocks and lay out the score entry's model words
    (means, full precision factors, constants) once for this state."""
    var k = Int(slot[].words[1])
    var d = slot[].features
    var whole = len(slot[].mixture) == _BGMM_BLOCKS and d > 0 and len(slot[].scalars) == _BGMM_SCALARS
    if whole:
        whole = (len(slot[].mixture[1]) == k * d and len(slot[].mixture[3]) == k * d * d
            and len(slot[].mixture[8]) == k)
    if not whole:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted BayesianGaussianMixture state needs its means, precision factors,"
            + " constants and scalars blocks")
    var words = List[Float32](length=k * d + k * d * d + k, fill=0.0)
    _copy_f32(Int(words.unsafe_ptr()), slot[].mixture[1], k * d)
    _copy_f32(Int(words.unsafe_ptr()) + 4 * k * d, slot[].mixture[3], k * d * d)
    _copy_f32(Int(words.unsafe_ptr()) + 4 * (k * d + k * d * d), slot[].mixture[8], k)
    slot[].score_words = words^
    slot[].fitted = True


def _bgmm_fit(slot: _Slot, call: _Call) raises:
    """ENTRY_BGMM on the borrowed X: the words `bgmm_fit_stage` reads, laid
    out as `bgmm_entry_ints` / `bgmm_entry_floats` (mixture/mixture_door_run.mojo)
    lay them out, with no mean or covariance prior, no warm state and no
    plain-mode init words; the array priors and a held warm state (lane
    mf-clu6) are the state's data words, refused and laid out in the
    door's order (bindings/mixture_public_native_unpack.mojo
    `bgmm_fit_stage`: the mean prior's size, the covariance prior's shape,
    then the warm state when its feature count is X's)."""
    var kind = slot[].kind
    _whole_x(call, kind)
    if call[].weights.rows > 0:
        raise Error("TypeError: BayesianGaussianMixture takes no sample_weight")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    elif output != 0:
        member_unsupported(_name(kind), output)
    var driver = _bgmm_driver(call)
    var w = slot[].words.unsafe_ptr()
    var k = Int(w[unsafe_offset=1])
    mixture_rows_cover(k, rows)
    var mean_prior = False
    var cov_mode = 0
    var warm = False
    var lower = 0.0
    var plain = False
    var flag_w = 0
    var flag_m = 0
    var flag_p = 0
    var aux = List[Float32]()
    var lent = (call[].flags & MEMBER_SEEDS_LENT) != 0
    # the state's own warm start (lane M-XCL, pass 3; NEW word 17 = 2, data words present, not plain): this state
    # keeps its warm words after every fit (`_bgmm_warm`) and the next fit resumes from them
    var own_warm = (not lent and len(slot[].words) > _param_count(kind) and w[unsafe_offset=21] == 0.0 and w[unsafe_offset=17] == 2.0)
    var lent_span = VariantsSpan(0, 0)
    if lent:
        # MEMBER_SEEDS_LENT (lane typed-core-L4 wave 4g): the public door's
        # `bgmm_fit_stage` / `gmm_ext_fit_stage` ran every refusal and laid
        # out the entry's auxiliary words once (`_aux`); they are lent in
        # call.y (read by pointer, no copy) and the entry's flag words in
        # call.params (_BG_FIT_WORDS). NEW holds the 13 scalar words only.
        if not call[].params or call[].param_count != _BG_FIT_WORDS:
            raise Error("mojolearn: internal error (please report it): a lent BayesianGaussianMixture fit takes " + String(_BG_FIT_WORDS)
                + " fit words")
        var f = _Words(unsafe_from_address=call[].params)
        mean_prior = f[unsafe_offset=0] != 0.0
        cov_mode = Int(f[unsafe_offset=1])
        warm = f[unsafe_offset=2] != 0.0
        lower = f[unsafe_offset=3]
        plain = f[unsafe_offset=4] != 0.0
        flag_w = Int(f[unsafe_offset=5])
        flag_m = Int(f[unsafe_offset=6])
        flag_p = Int(f[unsafe_offset=7])
        lent_span = _lent_aux(call, kind)
    elif len(slot[].words) > _param_count(kind) and w[unsafe_offset=21] != 0.0:
        # A GaussianMixture (`gmm_ext_fit_stage`): the warm state when its
        # feature count is X's, else the starts, checked against X in the
        # door's order (weights, means, precisions: count, then finite).
        plain = True
        var at = _bgmm_offsets(_Words(unsafe_from_address=Int(w)))
        warm = w[unsafe_offset=17] != 0.0 and Int(w[unsafe_offset=18]) == cols
        if warm:
            lower = w[unsafe_offset=19]
            var warm_count = Int(w[unsafe_offset=20])
            aux = List[Float32](unsafe_uninit_length=warm_count)
            if warm_count > 0:
                unsafe_memcpy(dest=aux.unsafe_ptr(), src=_data(slot, at[2]), count=warm_count)
        else:
            var weights_count = max(Int(w[unsafe_offset=22]), 0)
            if Int(w[unsafe_offset=22]) >= 0:
                mixture_weights_size(Int(w[unsafe_offset=22]), k)
                flag_w = 1
            var means_count = 0
            if Int(w[unsafe_offset=23]) >= 0:
                mixture_means_shape(Int(w[unsafe_offset=23]), Int(w[unsafe_offset=24]), k, cols)
                means_count = Int(w[unsafe_offset=23]) * Int(w[unsafe_offset=24])
                flag_m = 1
            var precisions_count = 0
            if Int(w[unsafe_offset=25]) >= 0:
                var ct = Int(w[unsafe_offset=2])
                var want = mixture_precision_values(ct, k, cols)
                if Int(w[unsafe_offset=25]) != want:
                    var names: List[String] = ["full", "tied", "diag", "spherical"]
                    raise Error("The parameter '" + names[ct] + " precision' has " + String(Int(w[unsafe_offset=25]))
                                + " values, expected " + String(want))
                if w[unsafe_offset=26] == 0.0:
                    raise Error("precisions_init must be finite")
                precisions_count = Int(w[unsafe_offset=25])
                flag_p = ct + 1
            aux = List[Float32](unsafe_uninit_length=weights_count + means_count + precisions_count)
            if weights_count > 0:
                unsafe_memcpy(dest=aux.unsafe_ptr(), src=_data(slot, at[3]), count=weights_count)
            if means_count > 0:
                unsafe_memcpy(dest=aux.unsafe_ptr().unsafe_offset(weights_count), src=_data(slot, at[4]), count=means_count)
            if precisions_count > 0:
                unsafe_memcpy(dest=aux.unsafe_ptr().unsafe_offset(weights_count).unsafe_offset(means_count), src=_data(slot, at[5]),
                    count=precisions_count)
    elif len(slot[].words) > _param_count(kind):
        var at = _bgmm_offsets(_Words(unsafe_from_address=Int(w)))
        var mean_size = Int(w[unsafe_offset=13])
        cov_mode = Int(w[unsafe_offset=14])
        var cov_rows = Int(w[unsafe_offset=15])
        var cov_cols = Int(w[unsafe_offset=16])
        mean_prior = mean_size >= 0
        if mean_prior:
            mixture_mean_prior_size(mean_size, cols)
        if cov_mode == 1 and mixture_square_prior_refused(cov_rows, cov_cols, cols):
            raise Error("The parameter '" + (String("tied") if Int(w[unsafe_offset=2]) == 1 else String("full")) + " covariance prior' should"
                + " have the shape of (" + String(cols) + ", " + String(cols) + ")")
        if cov_mode == 2:
            mixture_diag_prior_size(cov_rows * cov_cols, cols)
        var warm_count = 0
        if own_warm:
            # word 17 = 2 (lane M-XCL, pass 3: the schema's warm_start, core/xcluster_schema.mojo
            # `bgmm_warm_start_hook`): THE STATE'S OWN previous fit, when X has its width, with its lower_bound_, as
            # the door resumes from the model's `_warm` (bindings/member_xcluster_boundary_door.mojo:522-531)
            warm = (slot[].fitted and len(slot[].warm) > 0 and slot[].features == cols
                    and len(slot[].scalars) == _BGMM_SCALARS)
            if warm:
                lower = slot[].scalars[0]
                warm_count = len(slot[].warm)
        else:
            warm = w[unsafe_offset=17] != 0.0 and Int(w[unsafe_offset=18]) == cols
            if warm:
                lower = w[unsafe_offset=19]
                warm_count = Int(w[unsafe_offset=20])
        var mean_count = max(mean_size, 0)
        var cov_count = cov_rows * cov_cols if cov_mode > 0 else 0
        aux = List[Float32](unsafe_uninit_length=mean_count + cov_count + warm_count)
        if mean_count > 0:
            unsafe_memcpy(dest=aux.unsafe_ptr(), src=_data(slot, at[0]), count=mean_count)
        if cov_count > 0:
            unsafe_memcpy(dest=aux.unsafe_ptr().unsafe_offset(mean_count), src=_data(slot, at[1]), count=cov_count)
        if warm_count > 0 and own_warm:
            unsafe_memcpy(dest=aux.unsafe_ptr().unsafe_offset(mean_count).unsafe_offset(cov_count), src=slot[].warm.unsafe_ptr(),
                count=warm_count)
        elif warm_count > 0:
            unsafe_memcpy(dest=aux.unsafe_ptr().unsafe_offset(mean_count).unsafe_offset(cov_count), src=_data(slot, at[2]), count=warm_count)
    slot[].clear()
    # ORDER MATCHES x_cluster/entries.mojo::bgmm_entry (ip, then fp).
    var ints: List[Int] = [rows, cols, k, 1 if w[unsafe_offset=4] != 0.0 else 0, Int(w[unsafe_offset=10]), Int(w[unsafe_offset=11]), Int(w[unsafe_offset=3]),
        _bgmm_fit_seed(w[unsafe_offset=12]), 1 if mean_prior else 0, cov_mode, Int(w[unsafe_offset=2]), 1 if warm else 0,
        1 if plain else 0, flag_w, flag_m, flag_p]
    var floats: List[Float64] = [w[unsafe_offset=5], w[unsafe_offset=6], w[unsafe_offset=7], w[unsafe_offset=8], w[unsafe_offset=9], lower]
    var aux_span = VariantsSpan(Int(aux.unsafe_ptr()), len(aux)) if len(aux) > 0 else VariantsSpan(0, 0)
    if lent:
        aux_span = lent_span
    var request = BgmmFitRequest(VariantsSpan(call[].x.data, rows * cols), aux_span, ints^, floats^)
    var result = BgmmResultSlot()
    driver.fit(request, result)
    _ = len(aux)  # the prior and warm words outlive the entry
    if len(result.storage[0].f) < _BGMM_BLOCKS or len(result.storage[0].i) < 1:
        raise Error("mojolearn: internal error (please report it): the BGMM entry returned fewer blocks than bgmm_entry documents")
    # The entry's result lists become the state's blocks (no copy).
    swap(slot[].mixture, result.storage[0].f)
    swap(slot[].labels, result.storage[0].i[0])
    swap(slot[].scalars, result.storage[0].s)
    # w520-s2-audit: the entry's words past the six scalars are lower_bounds_ (x_cluster/entries.mojo bgmm_entry),
    # kept beside them; the scalars block stays its six words (its save and its import)
    slot[].lower_bounds = List[Float64](capacity=max(len(slot[].scalars) - _BGMM_SCALARS, 0))
    for t in range(_BGMM_SCALARS, len(slot[].scalars)):  # small-loop(the iterations run, once per fit)
        slot[].lower_bounds.append(slot[].scalars[t])
    if len(slot[].scalars) > _BGMM_SCALARS:
        slot[].scalars.resize(_BGMM_SCALARS, 0.0)
    slot[].features = cols
    _bgmm_ready(slot)
    if lent or own_warm:
        _bgmm_warm(slot, k, plain)
    if output == MEMBER_OP_PREDICT:
        _copy_i32(call[].dst.data, slot[].labels, rows)


def _bgmm_warm(slot: _Slot, k: Int, plain: Bool):
    """The warm-start words of a fitted state: blocks [11, 4, 5, 6, 1, 7, 2,
    3] end to end, an empty block 5 (Dirichlet distribution) as k zeros;
    `plain` (a GaussianMixture, `_gmm_ext_fit`'s order [11, 4, -1, 6, 1, 7,
    2, 3]): k zeros in block 5's place always. The bytes the public doors'
    `_state` laid out (one allocation of the final size, one copy a block)."""
    var order: List[Int] = [11, 4, 5, 6, 1, 7, 2, 3]
    var total = 0
    for j in range(len(order)):  # driver-loop: the eight warm-state blocks
        var size = len(slot[].mixture[order[j]])
        total += k if (order[j] == 5 and (plain or size == 0)) else size
    var words = List[Float32](length=total, fill=0.0)
    var at = 0
    for j in range(len(order)):  # driver-loop: the eight warm-state blocks
        var size = len(slot[].mixture[order[j]])
        if order[j] == 5 and (plain or size == 0):
            at += k  # zero-filled
            continue
        if size > 0:
            unsafe_memcpy(dest=words.unsafe_ptr().unsafe_offset(at), src=slot[].mixture[order[j]].unsafe_ptr(), count=size)
        at += size
    slot[].warm = words^


def _bgmm_query(slot: _Slot, call: _Call, operation: Int) raises:
    """ENTRY_BGMM_SCORE on the borrowed X and the state's model words, the
    flags of the class's own query: predict 0 (labels), predict_proba 1
    (f[2]), score_samples 0 (f[1]), score 2 (s[0] over the row count)."""
    var rows = _query_rows(slot, call)
    var k = Int(slot[].words[1])
    var flags = 0
    if operation == MEMBER_OP_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _destination(call, rows, k, MEMBER_F32, "the responsibility buffer")
        flags = 1
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        _destination(call, rows, 1, MEMBER_F32, "the log-likelihood buffer")
    else:
        if call[].weights.rows > 0:
            raise Error("TypeError: the score of a BayesianGaussianMixture member counts every row once"
                + " (no sample_weight)")
        flags = 2
    var result = BgmmResultSlot()
    _bgmm_driver(call).score(VariantsSpan(call[].x.data, rows * slot[].features),
        VariantsSpan(Int(slot[].score_words.unsafe_ptr()), len(slot[].score_words)), rows, slot[].features, k,
        flags, result, min(call[].dst.data, 0) if flags == 1 else 0)
    if flags == 1 and call[].dst.data < 0:
        return  # left in the caller's hand-off slot (audit w1041a; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT)
    if operation == MEMBER_OP_PREDICT:
        _copy_i32(call[].dst.data, result.storage[0].i[0], rows)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _copy_f32(call[].dst.data, result.storage[0].f[2], rows * k)
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        _copy_f32(call[].dst.data, result.storage[0].f[1], rows)
    else:
        call[].value = result.storage[0].s[0] / Float64(rows)


def _bgmm_seed_none(word: Float64) -> Bool:
    """random_state None: NEW word 12 holds int64 -1 (core/schema/xcluster.json packs None as -1; every accepted
    seed is a non-negative int64)."""
    return Int(bitcast[DType.int64](word)) == -1


def _bgmm_fit_seed(word: Float64) -> Int:
    """The fit's seed of NEW word 12: None is seed 0, as before None was packed apart (an estimator fit's None is a
    fixed seed, core/seed_none.mojo SEED_NONE_MODEL). Once per fit."""
    if _bgmm_seed_none(word):
        return 0
    return Int(bitcast[DType.int64](word))


def _bgmm_sample_count(call: _Call) -> Int:
    """n_samples of `sample`: the method's option word 0, else its default 1. One word read per call."""
    if call[].param_count >= 1 and call[].params:
        return Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0])
    return 1


def _bgmm_sample_outputs(slot: _Slot, call: _Call):
    """OUTPUTS of `sample(n_samples)` asked AS ITSELF (core/member_host_door.mojo `member_host_call_result`): float32
    n_samples x features (the components, the second output, n_samples x 1 by its schema rank); a call `_bgmm_sample`
    refuses (unfitted, n_samples < 1) is answered 1 x 1: it refuses before it writes. Once per sizing call."""
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    call[].dst.rows = 1
    call[].out_cols = 1
    if not slot[].fitted:
        return
    var n = _bgmm_sample_count(call)
    if n >= 1:
        call[].dst.rows = n
        call[].out_cols = slot[].features


def _bgmm_sample(slot: _Slot, call: _Call) raises:
    """`BayesianGaussianMixture.sample(n_samples)`, scikit-learn's `BaseMixture.sample`: `x` n_samples x features
    float32 grouped by component ascending and `y` (n_samples x 1 int32) the component of each row. ONE BODY with
    GaussianMixture.sample: the mixture image's sample entry (`route.fourth`, host or device as the route's column;
    mixture/checks/sample.mojo, the draws keyed by the seed and each row's position) over this state's weights_ f[0],
    means_ f[1] and the fit's own full precision factors f[3] (the factors every score of this state reads; the
    covariance type's shape f[14] is a view of them), so a state samples as a GaussianMixture with the same weights,
    means and precisions. The seed: random_state (NEW word 12); None the fixed seed (core/seed_none.mojo
    SEED_NONE_SAMPLER, as GaussianMixture.sample: the same draws at every call). Refused: unfitted,
    n_samples below 1 (scikit-learn's words), an imported state without weights_. Once per call; no copy
    of the model words (the entry reads them by address)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This BayesianGaussianMixture instance is not fitted yet. Call 'fit' with "
            + "appropriate arguments before using this estimator.")
    var n = _bgmm_sample_count(call)
    if n < 1:
        raise Error("ValueError: Invalid value for 'n_samples': " + String(n)
            + " . The sampling requires at least one sample.")
    if not call[].route.has_fourth:
        raise Error("mojolearn: internal error (please report it): a BayesianGaussianMixture member's route holds no GaussianMixture entry"
            + " (route.fourth) to sample with")
    var k = Int(slot[].words[1])
    var d = slot[].features
    if (len(slot[].mixture) != _BGMM_BLOCKS or len(slot[].mixture[0]) != k or len(slot[].mixture[1]) != k * d
            or len(slot[].mixture[3]) != k * d * d or len(slot[].mixture[12]) != k):
        raise Error("ValueError: BayesianGaussianMixture.sample needs weights_, means_ and the precision factors of"
            + " the fit; this state was imported without them")
    var seed: UInt64
    if _bgmm_seed_none(slot[].words[12]):
        seed = seed_of_none(SEED_NONE_SAMPLER, "BayesianGaussianMixture.sample")
    else:
        seed = UInt64(Int(bitcast[DType.int64](slot[].words[12])))
    _destination(call, n, d, MEMBER_F32, "the sample buffer")
    if not call[].y.dense_host(MEMBER_I32) or call[].y.rows != n or call[].y.cols != 1:
        raise Error("ValueError: the component buffer holds " + String(n) + " x 1 int32 values")
    # the scalars block is [lower_bound, n_iter, converged, ...]; the entry's model prefix carries them unread
    var request = GmmScoreRequest(Int(slot[].mixture[0].unsafe_ptr()), Int(slot[].mixture[1].unsafe_ptr()),
        Int(slot[].mixture[2].unsafe_ptr()), Int(slot[].mixture[3].unsafe_ptr()), Int(slot[].mixture[12].unsafe_ptr()),
        0, call[].dst.data, k, d, Int(slot[].scalars[1]), slot[].scalars[2] != 0.0, n, slot[].scalars[0])
    GmmDriver(call[].route.fourth.call).sample(request, call[].y.data, seed)


def _bgmm_block_at(index: Int) raises -> Int:
    if index < 0 or index >= _BGMM_BLOCKS + 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a BayesianGaussianMixture member has " + String(_BGMM_BLOCKS + 2)
            + " fitted blocks")
    if index < _BGMM_BLOCKS:
        return _BLOCK_BGMM + index
    return MEMBER_BLOCK_SCALARS if index == _BGMM_BLOCKS else _BLOCK_LABELS


def _bgmm_walk(slot: _Slot) -> Int:
    """The BayesianGaussianMixture save walk's count: the sixteen mixture blocks, the scalars, the labels, then (lane
    w530-t11b, task T11) lower_bounds_ when the fit kept it, so a loaded model answers it (and GaussianMixture's
    option route, whose walk is this state's)."""
    return _BGMM_BLOCKS + 2 + (1 if len(slot[].lower_bounds) > 0 else 0)


def _bgmm_walk_at(slot: _Slot, index: Int) raises -> Int:
    """`_bgmm_block_at` with lower_bounds_ as the walk's last index when kept (lane w530-t11b)."""
    if index == _BGMM_BLOCKS + 2 and _bgmm_walk(slot) > index:
        return _BLOCK_BGMM_LOWER_BOUNDS
    return _bgmm_block_at(index)


def _bgmm_export(slot: _Slot, call: _Call, block: Int) raises:
    if block >= _BLOCK_BGMM and block < _BLOCK_BGMM + _BGMM_BLOCKS:
        var j = block - _BLOCK_BGMM
        if j == 1:
            var d = slot[].features
            call[].dst = _f32_view(slot[].mixture[1], len(slot[].mixture[1]) // d, d)
        else:
            call[].dst = _f32_view(slot[].mixture[j], 1, len(slot[].mixture[j]))
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_LABELS:
        call[].dst = _i32_view(slot[].labels, 1, len(slot[].labels))
    elif block == _BLOCK_BGMM_SCORE_WORDS:
        # The score entry's model words `_bgmm_ready` laid out (the public `_score_words`).
        call[].dst = _f32_view(slot[].score_words, 1, len(slot[].score_words))
    elif block == _BLOCK_BGMM_WARM:
        # Empty unless the state was fitted under MEMBER_SEEDS_LENT or with its own warm start (NEW word 17 = 2).
        call[].dst = _f32_view(slot[].warm, 1, len(slot[].warm))
    elif block >= _BLOCK_BGMM_COVARIANCES and block <= _BLOCK_BGMM_CONCENTRATION:
        _bgmm_named_export(slot, call, block)
    elif block == _BLOCK_BGMM_PRECISIONS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2: precisions_ from precisions_cholesky_'s view (NEW word 2 the covariance_type, word 1 k)
        _bgmm_named_export(slot, call, _BLOCK_BGMM_PCHOL)
        var factors = call[].dst
        var w = slot[].words.unsafe_ptr()
        mixture_precisions(factors.data, factors.rows * factors.cols, Int(w[unsafe_offset=1]), slot[].features, Int(w[unsafe_offset=2]),
                           slot[].precisions_full)
        call[].dst = MemberMatrix(Int(slot[].precisions_full.unsafe_ptr()), factors.rows, factors.cols)
    elif block == _BLOCK_BGMM_LOWER_BOUNDS:
        # w520-s2-audit: lower_bounds_, as the fit kept them; lane w530-t11b: also the save walk's last block
        if len(slot[].lower_bounds) == 0 and Int(slot[].scalars[1]) > 0:
            raise Error("AttributeError: 'BayesianGaussianMixture' object has no attribute 'lower_bounds_'")
        call[].dst = MemberMatrix(Int(slot[].lower_bounds.unsafe_ptr()), 1, len(slot[].lower_bounds), MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a BayesianGaussianMixture member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _bgmm_walk(slot)


def _bgmm_named_export(slot: _Slot, call: _Call, block: Int) raises:
    """The five attributes whose shape follows a setting (audit M-XCL; the door's PACK, bindings/
    member_xcluster_public_door.mojo:1283-1310 and mixture/mixture_door_run.mojo `mixture_by_type_shape`), as views of
    the state's entry blocks in rows x cols per covariance_type (NEW word 2: 0 full, 1 tied, 2 diag, 3 spherical) and
    the weight prior type (word 4: 1 'dirichlet_process'):
      covariances_ (f[13]) / precisions_cholesky_ (f[14]): full k x (d * d) (the door's (k, d, d) row-major),
        tied d x d, diag k x d, spherical 1 x k (the door's (k,));
      covariance_prior_ (f[15]): full / tied d x d, diag 1 x d, spherical 1 x 1 (the door's float);
      degrees_of_freedom_ (f[7]): tied 1 x 1 (the door's float), else 1 x k;
      weight_concentration_: 'dirichlet_process' 2 x k (the door's tuple (f[4], f[5]) as the rows of one block, laid
        out once at the first read), 'dirichlet_distribution' 1 x k (f[4]).
    A block whose length is not rows x cols is refused in words (never a shifted read). The static rank the schema
    states is the full / process form; the per-state rank is SHARED NEED S1 (mojolearn_estimator_attribute_shape).
    Once per read; no copy except the 2 x k concentration's one layout per fit."""
    var w = slot[].words.unsafe_ptr()
    var ct = Int(w[unsafe_offset=2])
    var k = Int(w[unsafe_offset=1])
    var d = slot[].features
    var j = 13
    var rows = 0
    var cols = 0
    if block == _BLOCK_BGMM_COVARIANCES or block == _BLOCK_BGMM_PCHOL:
        j = 13 if block == _BLOCK_BGMM_COVARIANCES else 14
        if ct == 0:
            rows = k
            cols = d * d
        elif ct == 1:
            rows = d
            cols = d
        elif ct == 2:
            rows = k
            cols = d
        else:
            rows = 1
            cols = k
    elif block == _BLOCK_BGMM_COV_PRIOR:
        j = 15
        if ct == 0 or ct == 1:
            rows = d
            cols = d
        elif ct == 2:
            rows = 1
            cols = d
        else:
            rows = 1
            cols = 1
    elif block == _BLOCK_BGMM_DOF:
        j = 7
        rows = 1
        cols = 1 if ct == 1 else k
        if ct == 1:
            # tied: scikit-learn's `_estimate_wishart_tied` makes ONE float (prior + nk.sum() / n_components); the fit
            # keeps it in every one of f[7]'s k words (the door reads word 0: bindings/member_xcluster_public_door.mojo
            # :1294-1297), so the C read is that word 0 as 1 x 1 (smoke p3xcl: "f[7] holds 2 values, not 1 x 1")
            if len(slot[].mixture[j]) < 1:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the BayesianGaussianMixture block f[7] holds no degrees_of_freedom_ value")
            call[].dst = _f32_view(slot[].mixture[j], 1, 1)
            return
    else:
        # weight_concentration_
        if w[unsafe_offset=4] == 0.0:
            j = 4
            rows = 1
            cols = k
        else:
            if len(slot[].concentration) != 2 * k:
                if len(slot[].mixture[4]) != k or len(slot[].mixture[5]) != k:
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the BayesianGaussianMixture state holds no 'dirichlet_process' "
                        + "weight concentration of " + String(k) + " components")
                var both = List[Float32](unsafe_uninit_length=2 * k)
                unsafe_memcpy(dest=both.unsafe_ptr(), src=slot[].mixture[4].unsafe_ptr(), count=k)
                unsafe_memcpy(dest=both.unsafe_ptr().unsafe_offset(k), src=slot[].mixture[5].unsafe_ptr(), count=k)
                slot[].concentration = both^
            call[].dst = _f32_view(slot[].concentration, 2, k)
            return
    if len(slot[].mixture[j]) != rows * cols:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the BayesianGaussianMixture block f[" + String(j) + "] holds "
            + String(len(slot[].mixture[j])) + " values, not " + String(rows) + " x " + String(cols)
            + " for its covariance_type")
    call[].dst = _f32_view(slot[].mixture[j], rows, cols)


def _bgmm_import(slot: _Slot, call: _Call) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _BLOCK_BGMM_LOWER_BOUNDS if block == _BGMM_BLOCKS + 2 else _bgmm_block_at(block)
    if len(slot[].mixture) != _BGMM_BLOCKS:
        slot[].fitted = False
        slot[].mixture = List[List[Float32]]()
        for _ in range(_BGMM_BLOCKS):  # driver-loop: the sixteen fitted blocks
            slot[].mixture.append(List[Float32]())
    if block >= _BLOCK_BGMM and block < _BLOCK_BGMM + _BGMM_BLOCKS:
        slot[].fitted = False
        var j = block - _BLOCK_BGMM
        slot[].mixture[j] = _take_f32(call, "mixture")
        slot[].concentration = List[Float32]()  # laid out again from the imported f[4] / f[5] at its next read
        slot[].lower_bounds = List[Float64]()  # w520-s2-audit: a restored state holds no lower_bounds_
        if j == 1:
            slot[].features = call[].x.cols
            slot[].labels = List[Int32]()
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != _BGMM_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the BayesianGaussianMixture scalars block is " + String(_BGMM_SCALARS)
                + " host float64 words")
        var source = _Words(unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=_BGMM_SCALARS, fill=0.0)
        for i in range(_BGMM_SCALARS):  # driver-loop: six scalar words
            slot[].scalars[i] = source[unsafe_offset=i]
    elif block == _BLOCK_LABELS:
        slot[].labels = _take_i32(call, "labels")
    elif block == _BLOCK_BGMM_LOWER_BOUNDS:
        # lane w530-t11b: the saved lower_bounds_ (float64 1 x n_iter_), the walk's last block
        slot[].lower_bounds = walk_take_f64(call[].x, "BayesianGaussianMixture", "lower_bounds_")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a BayesianGaussianMixture member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) != 0:
        _bgmm_ready(slot)
        # lane w723a: warm_start=True (`_bgmm_fit`'s own_warm): the next fit of a loaded state resumes from this fit, as
        # the saved one's would; the words are the imported blocks end to end (it started again from nothing)
        if (len(slot[].words) > _param_count(_KIND_BGMM) and slot[].words[21] == 0.0 and slot[].words[17] == 2.0):
            _bgmm_warm(slot, Int(slot[].words[1]), False)


# ---------------------------------------------------------------- BisectingKMeans
def _bisect_fit(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind
    _whole_x(call, kind)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var k = Int(slot[].words[1])
    if k > rows:
        raise Error("mojolearn: n_clusters=" + String(k) + " exceeds n_samples=" + String(rows))
    var weights = _fit_weights(call, kind, rows)
    var output = _fit_output(call, kind, rows, k)
    _release_resident(slot, call)
    slot[].clear()
    var w = slot[].words.unsafe_ptr()
    # store_history (lane w530-t11b): the FIT option word 0, read once per fit; one row per bisection
    # (n_clusters - 1 rows) [the split's 2-means inertia, the bisected leaf's score, its rows]
    var history = 0
    if history_asked(call, _FIT_OPTION_HISTORY):
        slot[].history.begin(3, max(k - 1, 1))
        history = slot[].history.address()
    var request = BisectFitRequest(VariantsSpan(call[].x.data, rows * cols), weights, rows, cols, k,
        Int(w[unsafe_offset=3]), w[unsafe_offset=2] == 0.0, Int(w[unsafe_offset=4]), Int(bitcast[DType.int64](w[unsafe_offset=6])), w[unsafe_offset=7] != 0.0, w[unsafe_offset=5], history)
    var result = VariantsResultSlot()
    _driver(call).bisect_fit(request, result)
    # The entry's result lists become the state's blocks (no copy).
    swap(slot[].centers, result.storage[0].centers)
    swap(slot[].labels, result.storage[0].labels)
    swap(slot[].tree_centers, result.storage[0].tree_centers)
    swap(slot[].tree_nodes, result.storage[0].tree_nodes)
    var scalars: List[Float64] = [result.storage[0].inertia]
    slot[].scalars = scalars^
    slot[].features = cols
    slot[].fitted = True
    _fit_done(slot, call, output, rows)


def _bisect_predict(slot: _Slot, call: _Call) raises:
    var rows = _query_rows(slot, call)
    _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    var request = BisectPredictRequest(VariantsSpan(call[].x.data, rows * slot[].features),
        VariantsSpan(Int(slot[].tree_centers.unsafe_ptr()), len(slot[].tree_centers)),
        VariantsSpan(Int(slot[].tree_nodes.unsafe_ptr()) if len(slot[].tree_nodes) > 0 else 0,
            len(slot[].tree_nodes)), rows, slot[].features)
    var result = VariantsResultSlot()
    _driver(call).bisect_predict(request, result)
    _copy_i32(call[].dst.data, result.storage[0].labels, rows)


# ---------------------------------------------------------------- centers queries
def _query_rows(slot: _Slot, call: _Call) raises -> Int:
    if not slot[].fitted:
        raise Error("RuntimeError: this estimator is not fitted yet")
    _whole_x(call, slot[].kind)
    if call[].x.cols != slot[].features:
        raise Error("mojolearn: X has " + String(call[].x.cols) + " features, " + _name(slot[].kind)
            + " was fitted with " + String(slot[].features))
    return call[].x.rows


def _centers_query(slot: _Slot, call: _Call, query: Int) raises:
    """predict / transform / score against the state's centers: the resident
    copy on a GPU image (minted once per fitted state), else the centers
    handed over, as the estimator's own `_CentersMixin` door."""
    var rows = _query_rows(slot, call)
    var k = len(slot[].centers) // slot[].features if slot[].features > 0 else 0
    var destination = 0
    if query == _RES_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
        destination = call[].dst.data
    elif query == _RES_TRANSFORM:
        _destination(call, rows, k, MEMBER_F32, "the distance buffer")
        destination = call[].dst.data
    elif call[].weights.rows > 0:
        raise Error("TypeError: the score of a " + _name(slot[].kind) + " member counts every row once"
            + " (no sample_weight)")
    var driver = _driver(call)
    var result = VariantsResultSlot()
    var seen = _handle_seen(slot)
    if seen < 0 and (call[].route.flags & VARIANTS_CAP_RESIDENT) != 0:
        _resident_keep(slot, call, driver.prepare(Int(slot[].centers.unsafe_ptr()), k, slot[].features))
        seen = _handle_seen(slot)
    if seen >= 0:
        var total = driver.resident_query(seen, query, call[].x.data, rows, k, slot[].features,
            destination, result)
        if query == _RES_SCORE:
            call[].value = -total
        return
    var request = VariantsQueryRequest(VariantsSpan(call[].x.data, rows * slot[].features),
        VariantsSpan(Int(slot[].centers.unsafe_ptr()), len(slot[].centers)), rows, k, slot[].features,
        query == _RES_SCORE)
    driver.query(request, query == _RES_TRANSFORM, result)
    if query == _RES_SCORE:
        call[].value = -result.storage[0].inertia
    elif query == _RES_TRANSFORM:
        _copy_f32(destination, result.storage[0].distances, rows * k)
    else:
        _copy_i32(destination, result.storage[0].labels, rows)


# ---------------------------------------------------------------- Harmony (kind 6; lane M-XCL, pass 3)
def _column_bytes(y: MemberMatrix, cc: Int) -> List[UInt8]:
    """Column `cc` of a dense host n x c batch (any element width) as one contiguous vector, gathered over row
    chunks across the host's workers (one copy, once per covariate per fit; the Python door copies each covariate's
    codes once too, bindings/harmony_native_door.mojo:114)."""
    var n = y.rows
    var element = y.element_bytes()
    var words = List[UInt8](length=max(n * element, 1), fill=UInt8(0))
    var src = y.data
    var dst = Int(words.unsafe_ptr())
    # row r's value is r * step + first: a column-major batch (its layout bit) was read as a row-major one
    var step = y.cols if (y.dtype & 256) == 0 else 1
    var first = cc if (y.dtype & 256) == 0 else cc * n
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm src, imm dst, imm step, imm first, imm element, imm n, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for r in range(lo, hi):  # native gather: this task's rows of one batch column
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst + r * element),
                src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src + (r * step + first) * element),
                count=element)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    return words^


def _harmony_text_covariate(y: MemberMatrix, c: Int, cc: Int, mut codes: List[Int32]) raises -> MemberLabels:
    """Covariate `cc` of an n x c TEXT batch (audit M-XCL): the `y.rows * c` NUL-ended UTF-8 values packed at `y.data`
    (W1b's TEXT form, core/member_labels.mojo module note), value r * c + cc being row r's, or in a column-major matrix
    (its layout bit: R's, Julia's, MATLAB's) value cc * n + r. Its values are
    gathered into one str-label table (their bytes as points, W1b's rule: for valid UTF-8 the byte order IS the
    code-point order) and encoded by THE str-label encoder (core/str_labels_native_run.mojo `_str_unique_native`, the
    one `member_labels_encode_text` and the Python door's `classical_encode_labels` of a list of str run): the classes
    in code-point order, one int32 code per row into `codes` (sized here). Serial by nature: a value starts where the
    previous one's NUL ends, so the boundaries are one scan of the bytes (as `_text_table`); the encoder that follows
    runs over the host's cores. Once per covariate per fit."""
    var n = y.rows
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=y.data)
    var table = StrTable()
    table.starts = List[Int](capacity=n)
    table.lengths = List[Int](capacity=n)
    var at = 0
    var step = c if (y.dtype & 256) == 0 else 1  # between two values of the covariate, and its first and last
    var first = cc if (y.dtype & 256) == 0 else cc * n
    var last = first + (n - 1) * step
    for v in range(n * c):  # native input marshaling: one scan over the packed values (boundaries are sequential)
        var mine = v >= first and v <= last and (v - first) % step == 0
        var start = len(table.points)
        while src[unsafe_offset=at] != 0:  # native input marshaling: the bytes of one value
            if mine:
                table.points.append(UInt32(src[unsafe_offset=at]))
            at += 1
        at += 1  # the value's NUL
        if mine:
            table.starts.append(start)
            table.lengths.append(len(table.points) - start)
    codes = List[Int32](unsafe_uninit_length=n)  # the encoder writes every code
    var firsts = _str_unique_native(table, n, Int(codes.unsafe_ptr()))
    var k = len(firsts)
    if k < 1:
        raise Error("RuntimeError: mojolearn core: the label encoder returned " + String(k) + " classes")
    var offsets = List[UInt64](capacity=k)
    var text = List[UInt8]()
    for g in range(k):  # small-loop(the distinct classes of one covariate, once per fit)
        offsets.append(UInt64(len(text)))
        var s = table.starts[firsts[g]]
        for q in range(table.lengths[firsts[g]]):  # small-loop(the bytes of one class)
            text.append(UInt8(table.points[s + q]))
        text.append(UInt8(0))
    _ = len(codes)  # written through its address above
    return MemberLabels(offsets^, text^)


def _text_class_is(classes: MemberLabels, g: Int, value: List[UInt8]) -> Bool:
    """TEXT class `g` (its bytes before its NUL) equals the UTF-8 bytes `value` (Python's str equality, W1b's rule)."""
    var start = Int(classes.words[g])
    var stop = Int(classes.words[g + 1]) - 1 if g + 1 < classes.count() else len(classes.text) - 1
    if stop - start != len(value):
        return False
    for q in range(len(value)):  # small-loop(the bytes of one label)
        if classes.text[start + q] != value[q]:
            return False
    return True


def _told_text_is(told: List[Float64], starts: List[Int], counts: List[Int], code: Int, points: List[UInt32]) -> Bool:
    """The text that class `code` stands for among the texts `told` (core/label_values.mojo) equals the characters
    `points`."""
    if code < 0 or code >= len(starts) or counts[code] != len(points):
        return False
    for q in range(len(points)):  # small-loop(the characters of one label)
        if told[starts[code] + q] != Float64(points[q]):
            return False
    return True


def _harmony_fit(slot: _Slot, call: _Call) raises:
    """`Harmony.fit(X, batch)` (fit_output TRANSFORM: fit_transform's embedding), the Python door's UNPACK and RUN
    (bindings/harmony_native_door.mojo `harmony_fit`), read for read, from the NEW words (module note, kind 6) and
    the batch in `call.y`: one covariate as a vector of labels (numbers, or the codes the core encoded from numeric
    or TEXT labels: `call.classes` > 0), several as an n x c matrix of numbers (classes 0). Each covariate is
    encoded by the core's label encoder (np.unique's order, as the door's `classical_encode_labels`); the entry is
    `route.third` (core/harmony_api.mojo `HarmonyDriver.fit`). Once per fit."""
    var kind = slot[].kind
    _whole_x(call, kind)
    if call[].weights.rows > 0:
        raise Error("TypeError: Harmony takes no sample_weight")
    var n = call[].x.rows
    var d = call[].x.cols
    var output = call[].fit_output
    if output == MEMBER_OP_TRANSFORM:
        _destination(call, n, d, MEMBER_F32, "the embedding buffer")
    elif output != 0:
        member_unsupported(_name(kind), output)
    if not call[].route.has_third:
        raise Error("mojolearn: internal error (please report it): a Harmony member's route holds no Harmony entry")
    if n < 2 or d < 1:
        raise Error("ValueError: Harmony: X must have at least two rows and one column")
    var y = call[].y
    if not y.given():
        raise Error("TypeError: Harmony.fit() missing 1 required positional argument: 'batch'")
    # TEXT labels (audit M-XCL; W1b's form, core/member_labels.mojo MEMBER_LABELS_TEXT: NUL-ended UTF-8 values packed
    # in one buffer, row-major for several covariates) have no element stride: only their offset is checked
    var text_batch = (y.dtype & 255) == MEMBER_LABELS_TEXT
    if y.home == MEMBER_HOME_DEVICE or (not text_batch and y.stride != y.cols) or y.offset != 0:
        raise Error("TypeError: a Harmony member reads the batch as a dense host view")
    var coded = call[].classes > 0
    var w = slot[].words.unsafe_ptr()
    # the reference values (R harmony's reference_values; the door reads them before the labels): word 17 -1 none,
    # 0 one number (word 18), 1 a list of numbers (its count in word 19, its values in the first tail), 2 one TEXT
    # label (audit M-XCL: its byte count in word 18, its UTF-8 bytes in the first tail, word 19 their word count;
    # core/xcluster_schema.mojo `harmony_reference_hook`)
    var ref_mode = Int(w[unsafe_offset=17])
    var has_ref = ref_mode >= 0
    var refs = List[Float64]()
    var ref_text = List[UInt8]()
    if ref_mode == 0:
        refs.append(w[unsafe_offset=18])
    elif ref_mode == 1:
        for r in range(_harmony_tail(w, 2)):  # small-loop(the reference values given)
            refs.append(w[unsafe_offset=_HM_WORDS + r])
    elif ref_mode == 2:
        var byte_count = Int(w[unsafe_offset=18])
        ref_text = List[UInt8](unsafe_uninit_length=byte_count)
        if byte_count > 0:
            unsafe_memcpy(dest=ref_text.unsafe_ptr(),
                src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(w) + 8 * _HM_WORDS), count=byte_count)
    # a batch of class codes: the labels they stand for, told by the meta-estimator that makes this fit
    # (core/label_values.mojo, core/member_label_texts.mojo `member_label_reads`); none: the codes are the labels
    var told = List[Float64]()
    if has_ref and coded and (call[].flags & MEMBER_FIT_OPTIONS) != 0:
        told = label_values_told_whole(call[].params, call[].param_count)
    var told_starts = List[Int]()
    var told_counts = List[Int]()
    var ref_points = List[UInt32]()
    if label_values_texts(told):
        label_values_places(told, told_starts, told_counts)
        ref_points = utf8_points_at(Int(ref_text.unsafe_ptr()), len(ref_text))
    # one covariate (a vector), or several (an n x c matrix of numbers, or n x c TEXT labels row-major: one column each)
    var c = 1
    var labels_n = y.rows * y.cols
    if y.rows > 1 and y.cols > 1:
        if coded:
            raise Error("ValueError: mojolearn core C API: several Harmony batch covariates are numbers or TEXT "
                + "labels, one column each (classes 0); class codes are one covariate")
        c = y.cols
        labels_n = y.rows
    var codes = List[Int32](length=c * n, fill=Int32(0))
    var offsets = List[Int32](length=c, fill=Int32(0))
    var levels = List[Int](length=c, fill=0)
    var reflev = List[Int32]()
    var nb = 0
    for cc in range(c):  # small-loop(covariates: one label encoding per batch covariate)
        var column = List[UInt8]()
        var view = MemberMatrix(y.data, labels_n, 1, y.dtype)
        var covariate = List[Int32]()
        var classes: MemberLabels
        if c > 1 and text_batch:
            # several TEXT covariates (audit M-XCL: refused before): column cc's values, encoded by the str-label
            # encoder the Python door's `classical_encode_labels` runs for a list of str (code-point order)
            classes = _harmony_text_covariate(y, c, cc, covariate)
        else:
            if c > 1:
                column = _column_bytes(y, cc)
                view = MemberMatrix(Int(column.unsafe_ptr()), labels_n, 1, y.dtype)
            classes = member_labels_encode(view, "Harmony", covariate)
        _ = len(column)  # the gathered column is read through `view` above
        if labels_n != n:
            raise Error("ValueError: Harmony: batch has " + String(labels_n) + " labels for " + String(n) + " rows")
        unsafe_memcpy(dest=codes.unsafe_ptr().unsafe_offset(cc * n), src=covariate.unsafe_ptr(), count=n)
        var count = classes.count()
        offsets[cc] = Int32(nb)
        levels[cc] = count
        nb += count
        if has_ref:
            # the door's py_contains(refs, label): a number equals a number, a str a str (a TEXT class never equals
            # a numeric reference, a numeric class never a TEXT one)
            for g in range(count):  # small-loop(levels: this covariate's labels against the reference values)
                var hit = Int32(0)
                if classes.is_text():
                    if ref_mode == 2 and _text_class_is(classes, g, ref_text):
                        hit = Int32(1)
                else:
                    var value = (bitcast[DType.float64](classes.words[g]) if classes.dtype == MEMBER_F64
                                 else Float64(bitcast[DType.int64](classes.words[g])))
                    if len(told_starts) > 0:
                        # class code `value` stands for a text, which no number equals
                        if ref_mode == 2 and _told_text_is(told, told_starts, told_counts, Int(value), ref_points):
                            hit = Int32(1)
                        reflev.append(hit)
                        continue
                    if len(told) > 0:
                        value = told[Int(value)] if Int(value) < len(told) else nan_f64()
                    for r in range(len(refs)):  # small-loop(the reference values given)
                        if refs[r] == value:
                            hit = Int32(1)
                reflev.append(hit)
    if has_ref:
        var any_ref = False
        for q in range(nb):  # small-loop(levels: is any level a reference)
            any_ref = any_ref or reflev[q] != 0
        if not any_ref:
            raise Error("ValueError: Harmony: reference_values matches no batch label")
    # theta (word 11: 0 a number in word 12, None packed as 2.0; 1 a list, the first tail), then lamb (word 14: 0
    # None, 1 a number in word 15 (-1 estimates), 2 a list, the second tail), the door's order and words
    var theta_at = _HM_WORDS + _harmony_tail(w, 2)
    var theta_c = List[Float64](length=c, fill=w[unsafe_offset=12])
    if w[unsafe_offset=11] == 1.0:
        if _harmony_tail(w, 0) != c:
            raise Error("ValueError: Harmony: theta must be a number or one number per batch covariate")
        for cc in range(c):  # small-loop(covariates: one theta each)
            theta_c[cc] = w[unsafe_offset=theta_at + cc]
    var lamb_mode = Int(w[unsafe_offset=14])
    var lamb_est = lamb_mode == 0 or (lamb_mode == 1 and w[unsafe_offset=15] == -1.0)
    var alpha = w[unsafe_offset=3]
    if lamb_est and not (alpha > 0.0):
        raise Error("ValueError: Harmony: alpha must be positive")
    var lamb_c = List[Float64](length=c, fill=0.0 - alpha)
    if not lamb_est:
        if lamb_mode == 2:
            if _harmony_tail(w, 1) != c:
                raise Error("ValueError: Harmony: lamb must be a number or one number per batch covariate")
            var lamb_at = theta_at + _harmony_tail(w, 0)
            for cc in range(c):  # small-loop(covariates: one lamb each)
                lamb_c[cc] = w[unsafe_offset=lamb_at + cc]
        else:
            for cc in range(c):  # small-loop(covariates: one lamb each)
                lamb_c[cc] = w[unsafe_offset=15]
    var theta = List[Float64]()
    var lamb = List[Float64]()
    for cc in range(c):  # small-loop(covariates: their levels' parameters)
        if theta_c[cc] < 0.0:
            raise Error("ValueError: Harmony: theta must be non-negative")
        if not lamb_est and not (lamb_c[cc] > 0.0):
            raise Error("ValueError: Harmony: lamb must be positive, or None to estimate it from alpha")
        for _ in range(levels[cc]):  # small-loop(levels: one parameter per batch level)
            theta.append(theta_c[cc])
            lamb.append(lamb_c[cc])
    # n_clusters (word 1; -1 None: harmonypy's min(round(N / 30), 100), Python's round half to even, at least one)
    var k = 0
    if w[unsafe_offset=1] < 0.0:
        var whole = n // 30
        var twice_rest = 2 * (n - whole * 30)
        if twice_rest > 30 or (twice_rest == 30 and whole % 2 == 1):
            whole += 1
        k = max(1, min(whole, 100))
    else:
        k = Int(w[unsafe_offset=1])
    if k < 1 or k > n:
        raise Error("ValueError: Harmony: n_clusters must be in [1, n_samples]")
    var sigma = w[unsafe_offset=2]
    var tau = w[unsafe_offset=4]
    var block_size = w[unsafe_offset=5]
    var max_iter_harmony = Int(w[unsafe_offset=6])
    var max_iter_kmeans = Int(w[unsafe_offset=7])
    if not (sigma > 0.0):
        raise Error("ValueError: Harmony: sigma must be positive")
    if tau < 0.0:
        raise Error("ValueError: Harmony: tau must be non-negative")
    if not (block_size > 0.0 and block_size <= 1.0):
        raise Error("ValueError: Harmony: block_size must be in (0, 1]")
    if max_iter_harmony < 1 or max_iter_kmeans < 1:
        raise Error("ValueError: Harmony: max_iter_harmony and max_iter_kmeans must be positive")
    var request = HarmonyRequest(call[].x.data, Int(codes.unsafe_ptr()), Int(offsets.unsafe_ptr()),
        Int(theta.unsafe_ptr()), Int(lamb.unsafe_ptr()), Int(reflev.unsafe_ptr()) if has_ref else 0, n, d, k, c, nb,
        max_iter_harmony, max_iter_kmeans, Int(bitcast[DType.int64](w[unsafe_offset=10])), sigma, tau, block_size, w[unsafe_offset=8], w[unsafe_offset=9])
    var result = HarmonyResultSlot()
    HarmonyDriver(call[].route.third.call).fit(request, result)
    _ = len(codes)  # the request's words are read through their addresses above
    _ = len(offsets)
    _ = len(theta)
    _ = len(lamb)
    _ = len(reflev)
    slot[].clear()
    swap(slot[].centers, result.storage[0].y)
    swap(slot[].embedding, result.storage[0].z_corr)
    swap(slot[].soft, result.storage[0].r)
    swap(slot[].objective, result.storage[0].objective)
    var scalars: List[Float64] = [Float64(result.storage[0].n_iter), 1.0 if result.storage[0].converged else 0.0,
        Float64(k)]
    slot[].scalars = scalars^
    slot[].features = d
    slot[].fitted = True
    if output == MEMBER_OP_TRANSFORM:
        _copy_f32(call[].dst.data, slot[].embedding, n * d)


# ---------------------------------------------------------------- SelfOrganizingMap / FlowSOM (kinds 7 / 8)
def _som_fit(slot: _Slot, call: _Call) raises:
    """`SelfOrganizingMap.fit` / `FlowSOM.fit` (fit_output PREDICT: fit_predict), the Python door's `_som_unpack`
    and RUN (bindings/flowsom_native_door.mojo `som_fit`, `flowsom_fit`) from the NEW words (module note, kinds 7
    and 8): the refusals that read X (its size, the grid against the rows, the given codes' shape, the importance
    count) here in the door's order, the parameters' own refusals at the schema's stages before. The entry is
    `route.third` (core/flowsom_api.mojo `FlowsomDriver.run`: FLOWSOM_SOM or FLOWSOM_FIT). Once per fit."""
    var kind = slot[].kind
    var flowsom = kind == _KIND_FLOWSOM
    var owner = _name(kind)
    _whole_x(call, kind)
    if call[].weights.rows > 0:
        raise Error("TypeError: " + owner + " takes no sample_weight")
    var n = call[].x.rows
    var d = call[].x.cols
    var output = call[].fit_output
    if output == MEMBER_OP_PREDICT:
        _destination(call, n, 1, MEMBER_I32, "the label buffer")
    elif output != 0:
        member_unsupported(owner, output)
    if not call[].route.has_third:
        raise Error("mojolearn: internal error (please report it): a " + owner + " member's route holds no FlowSOM entry")
    if n < 1 or d < 1:
        raise Error("ValueError: " + owner + ": X must have at least one row and one column")
    var w = slot[].words.unsafe_ptr()
    var xdim = Int(w[unsafe_offset=1])
    var ydim = Int(w[unsafe_offset=2])
    var m = xdim * ydim
    if flowsom and m < 2:
        raise Error("ValueError: FlowSOM: xdim * ydim must be at least 2 (the metaclustering clusters the codes)")
    # init (word 12: 0 False, 1 True, 2 'pca', 3 'sample') with initf (word 13: 1 'pca'), then the given codes
    var init_code = Int(w[unsafe_offset=12])
    var init = FLOWSOM_INIT_SAMPLE
    if init_code == 1:
        if w[unsafe_offset=13] == 0.0:
            raise Error("ValueError: " + owner + ": init=True needs initf; R's default Initialize_KWSP is not built: "
                + "pass initf='pca', init='pca' or init=False")
        init = FLOWSOM_INIT_PCA
    elif init_code == 2:
        init = FLOWSOM_INIT_PCA
    var codes_rows = Int(w[unsafe_offset=24])
    var codes_cols = Int(w[unsafe_offset=25])
    var codes = List[Float32]()
    if codes_rows > 0:
        if init != FLOWSOM_INIT_SAMPLE or init_code == 3:
            raise Error("ValueError: " + owner + ": codes are the initialization; leave init at False")
        # the door's `admit_f32(codes, 2, "codes")` refuses a NaN or an infinity before the shape (audit M-XCL: not
        # checked; bindings/flowsom_native_door.mojo:207, core/admitted_input.mojo:322's words)
        if not host_all_finite_f32(_F32P(unsafe_from_address=Int(w) + 8 * _SOM_WORDS), codes_rows * codes_cols):
            raise Error("Input codes contains NaN or infinity")
        if codes_rows != m or codes_cols != d:
            raise Error("ValueError: " + owner + ": codes must have shape (xdim * ydim, n_features)")
        codes = member_words_take_f32(Int(w), _SOM_WORDS, codes_rows * codes_cols)
        init = FLOWSOM_INIT_GIVEN
    if init == FLOWSOM_INIT_SAMPLE and m > n:
        raise Error("ValueError: " + owner + ": xdim * ydim must not exceed n_samples when the codes start from rows "
            + "of X (pass init='pca' or codes)")
    if init == FLOWSOM_INIT_PCA and n < 2:
        raise Error("ValueError: " + owner + ": the PCA initialization needs at least two rows")
    var importance = List[Float32]()
    var weights = Int(w[unsafe_offset=26])
    if weights >= 0:
        # the door's `admit_f32(importance, 1, "importance")` refuses a NaN or an infinity before the count (audit
        # M-XCL: a NaN was refused in the positivity words; bindings/flowsom_native_door.mojo:221)
        if not host_all_finite_f32(_F32P(unsafe_from_address=Int(w) + 8 * (_SOM_WORDS
                + member_words_f32_slots(codes_rows * codes_cols))), weights):
            raise Error("Input importance contains NaN or infinity")
        if weights != d:
            raise Error("ValueError: " + owner + ": importance must hold one positive weight per feature")
        importance = member_words_take_f32(Int(w), _SOM_WORDS + member_words_f32_slots(codes_rows * codes_cols), d)
        for f in range(d):  # small-loop(features: one weight each, the parameter's own words)
            if not (importance[f] > Float32(0)) or importance[f] == Float32.MAX * Float32(2):
                raise Error("ValueError: " + owner + ": importance must hold one positive weight per feature")
    var mapped = True if flowsom else w[unsafe_offset=14] != 0.0
    if output == MEMBER_OP_PREDICT and not mapped:
        raise Error("NotImplementedError: mojolearn core C API: SelfOrganizingMap.fit_predict with map=False is "
            + "None in Python, which a C output has no form for: fit with map=True, or call fit")
    # seed (word 15, given: word 16) or its alias random_state (word 17, given: word 18), one mechanism; None is 0
    if w[unsafe_offset=16] != 0.0 and w[unsafe_offset=18] != 0.0:
        raise Error("ValueError: " + owner + ": give seed or random_state, not both (they are one parameter)")
    var seed = Int(bitcast[DType.int64](w[unsafe_offset=15])) if w[unsafe_offset=16] != 0.0 else (
        Int(bitcast[DType.int64](w[unsafe_offset=17])) if w[unsafe_offset=18] != 0.0 else 0)
    var n_clusters = 0
    var k_inner = 0
    var reps = 0
    var ms = 0
    var linkage = 0
    if flowsom:
        n_clusters = Int(w[unsafe_offset=19])
        if n_clusters > m:
            raise Error("ValueError: FlowSOM: n_clusters must not exceed xdim * ydim (the codes are clustered)")
        k_inner = n_clusters if w[unsafe_offset=20] < 0.0 else Int(w[unsafe_offset=20])
        reps = Int(w[unsafe_offset=21])
        # Python flowsom / ConsensusClusterPlus: int(m * proportion) codes per repetition
        ms = Int(Float64(m) * w[unsafe_offset=22])
        if ms < 2 or ms < k_inner:
            raise Error("ValueError: FlowSOM: each repetition draws int(xdim * ydim * resample_proportion) = "
                + String(ms) + " codes, fewer than 2 or than K = " + String(k_inner))
        linkage = Int(w[unsafe_offset=23])
    # store_history (lane w530-t11b): the FIT option word 0 (SelfOrganizingMap's), read once per fit; batch training
    # one row per epoch (rlen x mst), online one row; kept in a local table until the slot's blocks are replaced below
    var fit_history = FitHistory()
    var history = 0
    if history_asked(call, _FIT_OPTION_HISTORY):
        fit_history.begin(2, 1 if w[unsafe_offset=11] != 0.0 else max(Int(w[unsafe_offset=3]), 1) * max(Int(w[unsafe_offset=4]), 1))
        history = fit_history.address()
    var request = FlowsomRequest(call[].x.data, Int(codes.unsafe_ptr()) if len(codes) > 0 else 0,
        Int(importance.unsafe_ptr()) if len(importance) > 0 else 0, 0, n, d, xdim, ydim, Int(w[unsafe_offset=3]), Int(w[unsafe_offset=4]),
        Int(w[unsafe_offset=9]), Int(w[unsafe_offset=10]), Int(w[unsafe_offset=11]), init, seed, 1 if mapped else 0, n_clusters, k_inner, reps, ms, linkage, m,
        w[unsafe_offset=5], w[unsafe_offset=6], w[unsafe_offset=7], w[unsafe_offset=8], history)
    var result = FlowsomResultSlot()
    FlowsomDriver(call[].route.third.call).run(FLOWSOM_FIT if flowsom else FLOWSOM_SOM, request, result)
    _ = len(codes)  # read through the request's addresses above
    slot[].clear()
    slot[].history = fit_history^  # the fit's rows (none unless asked)
    swap(slot[].centers, result.storage[0].codes)
    swap(slot[].importance, importance)
    if mapped:
        swap(slot[].code_labels, result.storage[0].labels)
        swap(slot[].distances, result.storage[0].dist)
    if flowsom:
        swap(slot[].labels, result.storage[0].meta_labels)
        swap(slot[].metaclusters, result.storage[0].meta)
        swap(slot[].consensus, result.storage[0].consensus)
        # the tree's m - 1 edges in the order Prim added them: (parent, node) and the euclidean length (the door's
        # PACK, bindings/flowsom_native_door.mojo:349-356)
        slot[].edges = List[Int32](capacity=2 * (m - 1))
        slot[].lengths = List[Float32](capacity=m - 1)
        for s in range(1, m):  # driver-loop: over the codes, one tree edge per code after the first
            var node = Int(result.storage[0].order[s])
            slot[].edges.append(result.storage[0].parent[node])
            slot[].edges.append(Int32(node))
            slot[].lengths.append(result.storage[0].lengths[node])
    elif mapped:
        slot[].labels = slot[].code_labels.copy()  # labels_ is cluster_labels_ (the door sets both)
    var scalars: List[Float64] = [result.storage[0].radius, Float64(n_clusters)]
    slot[].scalars = scalars^
    slot[].features = d
    slot[].fitted = True
    if output == MEMBER_OP_PREDICT:
        _copy_i32(call[].dst.data, slot[].labels, n)


def _som_predict(slot: _Slot, call: _Call) raises:
    """`SelfOrganizingMap.predict` (each row's nearest code) / `FlowSOM.predict` (its code's metacluster): the
    door's `_predict_run` (bindings/flowsom_native_door.mojo:363-418) on the state's codes, its distf and importance
    words (FLOWSOM_MAP on `route.third`). Once per call."""
    var kind = slot[].kind
    var owner = _name(kind)
    if not slot[].fitted:
        raise Error("RuntimeError: this estimator is not fitted yet")
    _whole_x(call, kind)
    var n = call[].x.rows
    var d = call[].x.cols
    var m = len(slot[].centers) // slot[].features if slot[].features > 0 else 0
    if d != slot[].features:
        raise Error("ValueError: " + owner + ": X has " + String(d) + " features, the codes " + String(slot[].features))
    var flowsom = kind == _KIND_FLOWSOM
    if flowsom and len(slot[].metaclusters) != m:
        raise Error("ValueError: FlowSOM: metaclustering_ must hold one label per code")
    _destination(call, n, 1, MEMBER_I32, "the label buffer")
    var request = FlowsomRequest(call[].x.data, Int(slot[].centers.unsafe_ptr()),
        Int(slot[].importance.unsafe_ptr()) if len(slot[].importance) > 0 else 0,
        Int(slot[].metaclusters.unsafe_ptr()) if flowsom else 0, n, d, m, 1, 1, 1, Int(slot[].words[9]), 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, m, 0.0, 0.0, 0.0, 0.0, 0)
    var result = FlowsomResultSlot()
    FlowsomDriver(call[].route.third.call).run(FLOWSOM_MAP, request, result)
    if flowsom:
        _copy_i32(call[].dst.data, result.storage[0].meta_labels, n)
    else:
        _copy_i32(call[].dst.data, result.storage[0].labels, n)


def _new_kind_export(slot: _Slot, call: _Call, block: Int) raises:
    """A fitted block of Harmony / SelfOrganizingMap / FlowSOM, by name (module note; these classes have no save,
    so no import and no index order)."""
    var kind = slot[].kind
    var d = slot[].features
    var n = len(slot[].labels)
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # store_history's rows (lane w530-t11b); rows 0: history_ None
        call[].out_cols = 0
        return
    if block == _BLOCK_CENTERS:
        call[].dst = _f32_view(slot[].centers, len(slot[].centers) // d if d > 0 else 0, d)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif kind == _KIND_HARMONY and block == _BLOCK_EMBEDDING:
        call[].dst = _f32_view(slot[].embedding, len(slot[].embedding) // d if d > 0 else 0, d)
    elif kind == _KIND_HARMONY and block == _BLOCK_SOFT:
        var k = Int(slot[].scalars[2]) if len(slot[].scalars) > 2 else 0
        call[].dst = _f32_view(slot[].soft, len(slot[].soft) // k if k > 0 else 0, k)
    elif kind == _KIND_HARMONY and block == _BLOCK_OBJECTIVE:
        var count = len(slot[].objective)
        call[].dst = MemberMatrix(Int(slot[].objective.unsafe_ptr()) if count > 0 else 0, 1 if count > 0 else 0,
            count, MEMBER_F64)
    elif kind != _KIND_HARMONY and block == _BLOCK_LABELS:
        call[].dst = _i32_view(slot[].labels, 1, n)
    elif kind != _KIND_HARMONY and block == _BLOCK_CODE_LABELS:
        call[].dst = _i32_view(slot[].code_labels, 1, len(slot[].code_labels))
    elif kind != _KIND_HARMONY and block == _BLOCK_DISTANCES:
        call[].dst = _f32_view(slot[].distances, 1, len(slot[].distances))
    elif kind == _KIND_FLOWSOM and block == _BLOCK_METACLUSTERS:
        call[].dst = _i32_view(slot[].metaclusters, 1, len(slot[].metaclusters))
    elif kind == _KIND_FLOWSOM and block == _BLOCK_CONSENSUS:
        var m = len(slot[].metaclusters)
        call[].dst = _f32_view(slot[].consensus, m, m)
    elif kind == _KIND_FLOWSOM and block == _BLOCK_MST_EDGES:
        call[].dst = _i32_view(slot[].edges, len(slot[].edges) // 2, 2)
    elif kind == _KIND_FLOWSOM and block == _BLOCK_MST_LENGTHS:
        call[].dst = _f32_view(slot[].lengths, 1, len(slot[].lengths))
    elif kind != _KIND_HARMONY and block == _BLOCK_IMPORTANCE:
        # lane w19-core: the importance weights a predict maps with (empty: none given), a block of the state walk
        call[].dst = walk_row_f32(slot[].importance)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 0


def _new_kind_walk(kind: Int, kept: Bool) -> List[Int]:
    """`_new_kind_names` with a kept history (store_history, lane w530-t11b: SelfOrganizingMap) as the last name."""
    var names = _new_kind_names(kind)
    if kept:
        names.append(MEMBER_BLOCK_HISTORY)
    return names^


def _new_kind_names(kind: Int) -> List[Int]:
    """THE STATE WALK of Harmony / SelfOrganizingMap / FlowSOM (lane w19-core; core/member_walk.mojo): SCALARS first
    (Harmony [n_iter, converged, k], the maps [radius, n_clusters]; `_new_kind_import` starts the state there), the
    centers (the codes) next, whose columns are the features, then every fitted block the state answers by name, and
    for the maps the importance weights a predict maps with. Once per walk index of a save."""
    if kind == _KIND_HARMONY:
        var harmony: List[Int] = [MEMBER_BLOCK_SCALARS, _BLOCK_CENTERS, _BLOCK_EMBEDDING, _BLOCK_SOFT, _BLOCK_OBJECTIVE]
        return harmony^
    var names: List[Int] = [MEMBER_BLOCK_SCALARS, _BLOCK_CENTERS, _BLOCK_IMPORTANCE, _BLOCK_LABELS,
                            _BLOCK_CODE_LABELS, _BLOCK_DISTANCES]
    if kind == _KIND_FLOWSOM:
        names.append(_BLOCK_METACLUSTERS)
        names.append(_BLOCK_CONSENSUS)
        names.append(_BLOCK_MST_EDGES)
        names.append(_BLOCK_MST_LENGTHS)
    return names^


def _new_kind_import(slot: _Slot, call: _Call) raises:
    """THE STATE WALK of Harmony / SelfOrganizingMap / FlowSOM read back (lane w19-core): each block by the name
    `_new_kind_export` answered, SCALARS first (a new state: the earlier fit's blocks go); MEMBER_IMPORT_DONE checks the
    state complete, as the fit leaves it, and marks it fitted. A read only: no kernel runs. One copy per block."""
    var kind = slot[].kind
    var owner = _name(kind)
    var block = call[].block
    var harmony = kind == _KIND_HARMONY
    var flowsom = kind == _KIND_FLOWSOM
    var scalar_count = 3 if harmony else 2
    if block == MEMBER_BLOCK_SCALARS:
        var words = walk_take_scalars(call[].x, owner, scalar_count)
        slot[].clear()
        slot[].scalars = words^
    elif len(slot[].scalars) != scalar_count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + owner + " state imports its scalars block first")
    elif block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)  # a saved history, the walk's last block (lane w530-t11b)
    elif block == _BLOCK_CENTERS:
        slot[].centers = walk_take_f32(call[].x, owner, "centers")
        slot[].features = call[].x.cols if len(slot[].centers) > 0 else 0
    elif harmony and block == _BLOCK_EMBEDDING:
        slot[].embedding = walk_take_f32(call[].x, owner, "embedding")
    elif harmony and block == _BLOCK_SOFT:
        slot[].soft = walk_take_f32(call[].x, owner, "soft assignment")
    elif harmony and block == _BLOCK_OBJECTIVE:
        slot[].objective = walk_take_f64(call[].x, owner, "objective")
    elif not harmony and block == _BLOCK_IMPORTANCE:
        slot[].importance = walk_take_f32(call[].x, owner, "importance")
    elif not harmony and block == _BLOCK_LABELS:
        slot[].labels = walk_take_i32(call[].x, owner, "labels")
    elif not harmony and block == _BLOCK_CODE_LABELS:
        slot[].code_labels = walk_take_i32(call[].x, owner, "cluster labels")
    elif not harmony and block == _BLOCK_DISTANCES:
        slot[].distances = walk_take_f32(call[].x, owner, "distances")
    elif flowsom and block == _BLOCK_METACLUSTERS:
        slot[].metaclusters = walk_take_i32(call[].x, owner, "metaclustering")
    elif flowsom and block == _BLOCK_CONSENSUS:
        slot[].consensus = walk_take_f32(call[].x, owner, "consensus")
    elif flowsom and block == _BLOCK_MST_EDGES:
        slot[].edges = walk_take_i32(call[].x, owner, "tree edges")
    elif flowsom and block == _BLOCK_MST_LENGTHS:
        slot[].lengths = walk_take_f32(call[].x, owner, "tree lengths")
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + owner + " member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var d = slot[].features
    var m = len(slot[].centers) // d if d > 0 else 0
    var whole = len(slot[].scalars) == scalar_count and d > 0 and m > 0 and len(slot[].centers) == m * d
    if harmony:
        # lane w21-audit: the fit always leaves the embedding (n x d) and the soft assignment (n x k) of the same n
        # rows (`_harmony_fit`); an empty or a row-count-disagreeing one was taken before
        var k = Int(slot[].scalars[2]) if whole else 0
        var rows = len(slot[].embedding) // d if d > 0 else 0
        whole = (whole and k >= 1 and rows >= 1 and len(slot[].embedding) == rows * d
                 and len(slot[].soft) == rows * k)
    else:
        # lane w21-audit: labels_ is one per row as the code labels and distances are (FlowSOM: the metacluster of
        # each row, SelfOrganizingMap: cluster_labels_ itself; all three empty for a map=False fit)
        whole = (whole and (len(slot[].importance) == 0 or len(slot[].importance) == d)
                 and len(slot[].code_labels) == len(slot[].distances)
                 and len(slot[].labels) == len(slot[].code_labels))
    if flowsom:
        whole = (whole and len(slot[].metaclusters) == m and len(slot[].edges) == 2 * (m - 1)
                 and len(slot[].lengths) == m - 1 and (len(slot[].consensus) == 0 or len(slot[].consensus) == m * m))
    if not whole:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded " + owner + " state needs its scalars and centers, and every fitted block of "
            + "the walk in its fit's sizes")
    slot[].fitted = True


# ---------------------------------------------------------------- fitted blocks
def _block_count(kind: Int) -> Int:
    if kind == _KIND_AFFINITY:
        return 6
    if kind == _KIND_MEANSHIFT:
        return 3
    if kind == _KIND_MINIBATCH:
        return 4
    return 5 if kind == _KIND_BISECT else 0


def _scalar_count(kind: Int) -> Int:
    if kind == _KIND_AFFINITY:
        return 1
    if kind == _KIND_MEANSHIFT:
        return 2
    return 3 if kind == _KIND_MINIBATCH else 1


def _block_at(kind: Int, index: Int) raises -> Int:
    if index < 0 or index >= _block_count(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member has " + String(_block_count(kind))
            + " fitted blocks")
    if index == 0:
        return _BLOCK_CENTERS
    if index == 1:
        return MEMBER_BLOCK_SCALARS
    if index == 2:
        return _BLOCK_LABELS
    if kind == _KIND_MINIBATCH:
        return _BLOCK_COUNTS
    if kind == _KIND_AFFINITY:
        return _BLOCK_EXEMPLARS if index == 3 else (_BLOCK_AFFINITY if index == 4 else _BLOCK_MESSAGES)
    if index == 3:
        return _BLOCK_TREE_CENTERS
    return _BLOCK_TREE_NODES


# lane w19-core (fold): a block's view and an imported block's copy are core/member_walk.mojo's, one body for every
# member's walk (these four were this file's own copies)
@always_inline
def _f32_view(values: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    return walk_view_f32(values, rows, cols)


@always_inline
def _i32_view(values: List[Int32], rows: Int, cols: Int) -> MemberMatrix:
    return walk_view_i32(values, rows, cols)


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    var kind = slot[].kind
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(kind) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if kind == _KIND_BGMM:
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
            block = _bgmm_walk_at(slot, block)
        _bgmm_export(slot, call, block)
        return
    if kind == _KIND_OPTICS:
        _optics_export(slot, call)
        return
    if kind == _KIND_HARMONY or kind == _KIND_SOM or kind == _KIND_FLOWSOM:
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
            # lane w19-core: THE STATE WALK of these classes (`_new_kind_walk`), which have no model file of their own
            # but are pickled, cloned fitted, nested and moved between columns through the core's state blob (it was
            # refused "exports its blocks by name only": the C smoke's restore check skipped all three)
            var names = _new_kind_walk(kind, slot[].history.kept())
            _new_kind_export(slot, call, walk_name(names, block, _name(kind)))
            call[].out_cols = len(names)
            return
        _new_kind_export(slot, call, block)
        return
    # lane w530-t11b: a kept history (store_history: MiniBatchKMeans, BisectingKMeans) is the walk's last block; lane
    # w723a: before it MiniBatchKMeans' carried partial_fit stream, when a partial step made one
    var streamed = 1 if kind == _KIND_MINIBATCH and len(slot[].stream) == _MB_STREAM_WORDS else 0
    var plain_count = _block_count(kind) + streamed
    var count = plain_count + history_walk_count(slot[].history)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block == plain_count and count > block:
            block = MEMBER_BLOCK_HISTORY
        elif streamed == 1 and block == plain_count - 1:
            block = _BLOCK_MB_STREAM
        else:
            block = _block_at(kind, block)
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # rows 0 without it (history_ None)
        call[].out_cols = count
        return
    var d = slot[].features
    if block == _BLOCK_CENTERS:
        call[].dst = _f32_view(slot[].centers, len(slot[].centers) // d, d)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_LABELS:
        if kind == _KIND_MINIBATCH and len(slot[].labels) == 0 and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
            # compute_labels=False (asked by name; the SAVE walk, by index, carries the empty block)
            raise Error("AttributeError: 'MiniBatchKMeans' object has no attribute 'labels_'")
        call[].dst = _i32_view(slot[].labels, 1, len(slot[].labels))
    elif block == _BLOCK_TREE_CENTERS and kind == _KIND_BISECT:
        call[].dst = _f32_view(slot[].tree_centers, len(slot[].tree_centers) // d, d)
    elif block == _BLOCK_TREE_NODES and kind == _KIND_BISECT:
        call[].dst = _i32_view(slot[].tree_nodes, len(slot[].tree_nodes) // 3, 3)
    elif block == _BLOCK_COUNTS and kind == _KIND_MINIBATCH:
        call[].dst = _f32_view(slot[].counts, 1, len(slot[].counts))
    elif block == _BLOCK_MB_STREAM and kind == _KIND_MINIBATCH:
        call[].dst = walk_row_f64(slot[].stream)
    elif block == _BLOCK_STEP and kind == _KIND_MINIBATCH:
        call[].dst = MemberMatrix(Int(slot[].step.unsafe_ptr()) if len(slot[].step) else 0, 1, len(slot[].step),
            MEMBER_F64)
    elif block == _BLOCK_FIT_LOOP and kind == _KIND_MINIBATCH:
        # `fit_loop_` of the last fit (lane M-XCL): 1 x 2 float64; a state no fit loop ran on (only partial steps, or
        # loaded) does not have the attribute (it answered 0 x 0)
        if len(slot[].fit_loop) == 0:
            raise Error("AttributeError: 'MiniBatchKMeans' object has no attribute 'fit_loop_'")
        call[].dst = walk_row_f64(slot[].fit_loop)
    elif block == _BLOCK_N_ITER and kind == _KIND_MINIBATCH:
        if len(slot[].scalars) < 3 or slot[].scalars[2] < 0.0:
            raise Error("AttributeError: 'MiniBatchKMeans' object has no attribute 'n_iter_'")
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * 2, 1, 1, MEMBER_F64)
    elif block == _BLOCK_EXEMPLARS and kind == _KIND_AFFINITY:
        call[].dst = _i32_view(slot[].exemplars, 1, len(slot[].exemplars))
    elif block == _BLOCK_AFFINITY and kind == _KIND_AFFINITY:
        var n = len(slot[].labels)
        _affinity_home(slot)
        call[].dst = _f32_view(slot[].affinity, n, len(slot[].affinity) // n if n > 0 else 0)
    elif block == _BLOCK_MESSAGES and kind == _KIND_AFFINITY:
        call[].dst = _f32_view(slot[].messages, 1, len(slot[].messages))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


@always_inline
def _take_f32(call: _Call, what: String) raises -> List[Float32]:
    # An empty block is what `_f32_view` / `_i32_view` export for one the state holds no words of (an
    # AffinityPropagation without exemplars, a 'dbscan' OPTICS hierarchy, a covariance form's unused mixture
    # block): the SAVE walk carries it empty and the completion decides (lane SFIX-RESTORE: refused before)
    return walk_take_f32(call[].x, "x_cluster", what)


@always_inline
def _take_i32(call: _Call, what: String) raises -> List[Int32]:
    return walk_take_i32(call[].x, "x_cluster", what)  # empty: as `_take_f32`


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var kind = slot[].kind
    if kind == _KIND_BGMM:
        _bgmm_import(slot, call)
        return
    if kind == _KIND_OPTICS:
        _optics_import(slot, call)
        return
    if kind == _KIND_HARMONY or kind == _KIND_SOM or kind == _KIND_FLOWSOM:
        _new_kind_import(slot, call)  # lane w19-core: THE STATE WALK read back (was refused: no import)
        return
    var block = call[].block
    if block == _BLOCK_CENTERS:
        _release_resident(slot, call)
        slot[].fitted = False
        slot[].centers = _take_f32(call, "centers")
        slot[].features = call[].x.cols
        slot[].labels = List[Int32]()
        slot[].history.clear()  # a load: a model saved without a history keeps none (lane w530-t11b)
        slot[].stream = List[Float64]()  # and one saved without a carried stream starts it from the seed
    elif block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)  # a saved history, the walk's last block (lane w530-t11b)
    elif block == _BLOCK_MB_STREAM and kind == _KIND_MINIBATCH:
        var words = walk_take_f64(call[].x, "MiniBatchKMeans", "partial_fit stream", _MB_STREAM_WORDS)
        for j in range(len(words)):  # small-loop(the six stream words, once per load)
            # each a whole number below 2^53, the batch at least 1, the init mode 0 to 2: the next step reads them as Int
            if not (words[j] >= (1.0 if j == 0 else 0.0) and words[j] <= (2.0 if j == 1 else 9007199254740991.0)
                    and Float64(Int(words[j])) == words[j]):
                raise Error("ValueError: mojolearn: the saved MiniBatchKMeans partial_fit stream is malformed: word "
                    + String(j) + " is " + String(words[j]))
        slot[].stream = words^
    elif block == MEMBER_BLOCK_SCALARS:
        var count = _scalar_count(kind)
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(kind) + " scalars block is " + String(count)
                + " host float64 words")
        var source = _Words(unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=count, fill=0.0)
        for i in range(count):  # driver-loop: at most three scalar words
            slot[].scalars[i] = source[unsafe_offset=i]
    elif block == _BLOCK_LABELS:
        slot[].labels = _take_i32(call, "labels")
    elif block == _BLOCK_TREE_CENTERS and kind == _KIND_BISECT:
        slot[].tree_centers = _take_f32(call, "tree centers")
    elif block == _BLOCK_TREE_NODES and kind == _KIND_BISECT:
        if call[].x.cols != 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the BisectingKMeans tree block holds three int32 words per node")
        slot[].tree_nodes = _take_i32(call, "tree")
    elif block == _BLOCK_COUNTS and kind == _KIND_MINIBATCH:
        slot[].counts = _take_f32(call, "counts")
    elif block == _BLOCK_EXEMPLARS and kind == _KIND_AFFINITY:
        slot[].exemplars = _take_i32(call, "exemplar indices")
    elif (block == _BLOCK_AFFINITY or block == _BLOCK_MESSAGES) and kind == _KIND_AFFINITY:
        # affinity_matrix_ and the fit's message record (blocks 4 and 5 of the SAVE walk); lane SFIX-RESTORE:
        # before, the import refused them, so the walk of a fitted AffinityPropagation never restored
        if block == _BLOCK_AFFINITY:
            slot[].affinity = _take_f32(call, "affinity")
        else:
            slot[].messages = _take_f32(call, "messages")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var d = slot[].features
    # MeanShift and AffinityPropagation find their own center count (none
    # at all for an AffinityPropagation that found no exemplar); the
    # k-means kinds fix it, but a MiniBatchKMeans keeps its fit through a
    # set_params of n_clusters (`_clusters`).
    var k = Int(slot[].words[1]) if kind == _KIND_BISECT else (len(slot[].centers) // d if d > 0 else 0)
    var least = 0 if kind == _KIND_AFFINITY else 1
    # By division too (R3-SAVE): `k` may be the NEW word of a pickled n_clusters; a wrapped product is no match.
    if (d == 0 or k < least or len(slot[].centers) != k * d or len(slot[].centers) // d != k
            or len(slot[].scalars) != _scalar_count(kind)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _name(kind) + " state needs its centers and scalars blocks")
    if kind == _KIND_BISECT and (len(slot[].tree_nodes) == 0
            or len(slot[].tree_centers) != (len(slot[].tree_nodes) // 3) * d):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted BisectingKMeans state needs its tree centers and tree blocks")
    slot[].fitted = True


# ---------------------------------------------------------------- the entry
def _capabilities(kind: Int) -> Int:
    # A state's kind, or (kind -1, state 0) the family's union. No
    # MEMBER_CAN_TEST_ROWS for any kind: X is admitted finite by the caller
    # (module docstring); the variants, centroid and BGMM entries do not test it.
    if kind == _KIND_OPTICS:
        # Lane mf-member8: fit, export and import (a fitted OPTICS held by a
        # meta-estimator's state); no predict.
        return MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y
    if kind == _KIND_MEANSHIFT or kind == _KIND_AFFINITY:
        return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    if kind == _KIND_HARMONY:
        # lane M-XCL: fit (fit_transform its fit output) and export by name; its y is the batch. lane w19-core: and the
        # state walk, exported by index and imported (`_new_kind_walk`), though the class has no model file
        return MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    if kind == _KIND_SOM or kind == _KIND_FLOWSOM:
        return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y
    var bgmm = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_SCORE_SAMPLES
        | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT)
    if kind == _KIND_BGMM:
        return bgmm
    var centers = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_SCORE
        | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT)
    if kind < 0:
        return centers | bgmm | MEMBER_CAN_PARTIAL_FIT
    if kind == _KIND_MINIBATCH:
        # MiniBatchKMeans' MEMBER_OP_PARTIAL_FIT: advertised since the state keeps its own stream (lane M-XCL, pass
        # 3: a call with no step words is the generic partial_fit a meta-estimator or the C library sends; the
        # public door's nine step words stay its own form, lane typed-core-L4 wave 4f)
        return centers | MEMBER_CAN_PARTIAL_FIT
    return centers


def _fold_ready(call: _Call) -> Bool:
    """THE FOLD X WORD on this route (lane vdf-scope-cluster3): a GPU route
    whose variants entry reads X only through uploads that take the word
    (`VARIANTS_CAP_FOLD_X`, the device image in every mode since lane
    vdf2-tail, which retired the fast-only slot bit) and keeps the
    queries' centers resident (`VARIANTS_CAP_RESIDENT`: the centers queries
    then run `xc_resident_query`, never the host-list query), and whose
    image ships the x_prep family store the fold's rows are taken in."""
    var flags = call[].route.flags
    return (call[].route.device == DEVICE_GPU and (flags & VARIANTS_CAP_FOLD_X) != 0
        and (flags & VARIANTS_CAP_RESIDENT) != 0 and member_fold_store_ready(call))


def _fold_kind(kind: Int) -> Bool:
    """MiniBatchKMeans and BisectingKMeans (or the family's union, -1): the
    kinds whose fits and queries on the variants entry read X only through
    the uploads `VARIANTS_CAP_FOLD_X` names. MeanShift, AffinityPropagation
    and OPTICS (lane vdf-scope-cluster6): the centroid-fit and OPTICS entries of the same image take THE FOLD X
    WORD as a float slot of their ops (x_cluster/device_execution.mojo `_fold_execute`: one device copy, every
    read of X there, AffinityPropagation's exemplar rows gathered on the device); their predict is the
    resident centers query. BayesianGaussianMixture (lane vdf-scope-cluster7): its fit and score entries take
    the word the same way (`_fold_execute`; the k-means and k-means++ initialisations read that one slot)."""
    return (kind == _KIND_MINIBATCH or kind == _KIND_BISECT or kind == _KIND_MEANSHIFT or kind == _KIND_AFFINITY
            or kind == _KIND_OPTICS or kind == _KIND_BGMM or kind < 0)


def _fold_operation(kind: Int, operation: Int) -> Bool:
    """The operations `_fold_op` serves for a `_fold_kind` kind: the k-means kinds' fit and centers queries;
    MeanShift's and AffinityPropagation's fit and predict; OPTICS's fit (fit_predict) only."""
    if operation == MEMBER_OP_FIT:
        return True
    if kind == _KIND_OPTICS:
        return False
    if kind == _KIND_BGMM:
        return (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
                or operation == MEMBER_OP_SCORE_SAMPLES or operation == MEMBER_OP_SCORE)
    if kind == _KIND_MEANSHIFT or kind == _KIND_AFFINITY:
        return operation == MEMBER_OP_PREDICT
    return operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_SCORE


def _fold_run(slot: _Slot, call: _Call, operation: Int) raises:
    """The operation of a fold kind over `call.x` as `_fold_op` (a fold slot's word) or `_handoff_op` (a hand-off
    slot's word, or its counted host words) prepared it: ONE body for both (moved out of `_fold_op` unchanged)."""
    var kind = slot[].kind
    if operation == MEMBER_OP_FIT:
        if kind == _KIND_MINIBATCH:
            _minibatch_fit(slot, call)
        elif kind == _KIND_MEANSHIFT:
            _meanshift_fit(slot, call)
        elif kind == _KIND_AFFINITY:
            _affinity_fit(slot, call)
        elif kind == _KIND_OPTICS:
            _optics_fit(slot, call)
        elif kind == _KIND_BGMM:
            _bgmm_fit(slot, call)
        else:
            _bisect_fit(slot, call)
    elif kind == _KIND_BGMM:
        _bgmm_query(slot, call, operation)
    elif kind == _KIND_SOM or kind == _KIND_FLOWSOM:
        _som_predict(slot, call)  # (lane w833: the one operation these kinds take a hand-off X at, `_xcluster_member`)
    elif operation == MEMBER_OP_PREDICT and kind == _KIND_AFFINITY:
        _affinity_predict(slot, call)
    elif operation == MEMBER_OP_PREDICT and kind == _KIND_BISECT:
        _bisect_predict(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _centers_query(slot, call, _RES_PREDICT)
    elif operation == MEMBER_OP_TRANSFORM:
        _centers_query(slot, call, _RES_TRANSFORM)
    else:
        _centers_query(slot, call, _RES_SCORE)


def _handoff_op(slot: _Slot, call: _Call, operation: Int) raises:
    """THE DEVICE HAND-OFF (lane w29-device-io; core/member_abi.mojo): a fold kind's operation (`_fold_operation`) of a
    hand-off X, the slot's fold word read by the same entries as `_fold_op`'s (core/member_device_io.mojo
    `member_handoff_enter`: its deferred test on the device). Views and flags restored on every path. (Lane w1011: a
    WEIGHTED MiniBatchKMeans fit read the slot's words home; its entry reads X in the slot like any other.)"""
    var saved = member_handoff_fit(call, _name(slot[].kind), xcluster_nonfinite_text("X"))  # (a host X's words: xcluster_admit.mojo)
    try:
        _fold_run(slot, call, operation)
    finally:
        saved.restore(call)


def _fold_op(slot: _Slot, call: _Call, operation: Int) raises:
    """A MiniBatchKMeans / BisectingKMeans FIT, PREDICT, TRANSFORM or SCORE
    over the rows `call.row_index` of the WHOLE host X
    (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE, lane vdf-scope-cluster3; the
    pattern of core/logistic_member.mojo `_fold_op`): X found in the
    caller's scope's x_prep cache, or put ONCE and published with the pin
    (THE PIN RULE: `call.pin_kept`), or, outside a scope, put into a slot
    this call owns; the fold's rows taken ON THE DEVICE into a fresh slot
    (`member_fold_x_open`), and the variants entry uploads them from there
    (THE FOLD X WORD). A fit's sample weights are the base's column taken
    through the same index: MiniBatchKMeans' on the device, as X's rows (the
    column found in the scope's cache by its own pin, or put for this call;
    audit w1011a), BisectingKMeans', whose fit reads host weights, on the
    host (row chunks across the host's cores). Same rows in
    the same order as the host gather: the same bytes as the host-index path
    and the CPU column. The call's views are restored and the fold slot
    freed whether the operation returns or raises; the fitted state keeps
    only its own words (centers, labels, tree), nothing in the slot."""
    var kind = slot[].kind
    var x = call[].x
    var weights = call[].weights
    var index = call[].row_index
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + _name(kind) + " member reads every column of X (no column index)")
    if not x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + _name(kind) + " member reads X as a dense host float32 view")
    var fold = MemberFoldX()
    var fold_w = MemberFoldColumn()
    var host_w = List[Float32]()
    var weighted = operation == MEMBER_OP_FIT and weights.rows > 0
    var failure = String("")
    try:
        member_fold_x_open(call, fold, _name(kind))
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if weighted:
            if not weights.dense_host(MEMBER_F32) or weights.rows * weights.cols != x.rows:
                raise Error("ValueError: sample_weight and X have different numbers of rows")
            if kind == _KIND_MINIBATCH:
                member_fold_column_open(call, fold, MemberMatrix(weights.data, x.rows, 1), call[].weights_pin,
                                        call[].weights_pin_kept, fold_w, "sample_weight", _name(kind))
                call[].weights = MemberMatrix(fold_w.word(), fold.rows, 1)
            else:
                host_w = List[Float32](length=max(fold.rows, 1), fill=Float32(0.0))
                member_fold_take_f32(weights.data, fold.index, fold.rows, 1, Int(host_w.unsafe_ptr()))
                call[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
        call[].row_index = MemberMatrix()
        _fold_run(slot, call, operation)
    except error:
        failure = String(error)
    call[].x = x
    call[].weights = weights
    call[].row_index = index
    try:
        member_fold_column_close(fold, fold_w)
    except weights_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + _name(kind) + " member's fold weights were not freed: " + String(weights_error)
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + _name(kind) + " member's fold slot was not freed: " + String(close_error)
    _ = host_w^
    if failure.byte_length() > 0:
        raise Error(failure)


def _xcluster_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var which = -1
        if call[].state != 0:
            var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            which = held[].kind
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-cluster3): the fold kinds on a route that reads
        # THE FOLD X WORD (`_fold_ready`); every other kind and the CPU column keep the caller's gather.
        var fold = (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE) if (
            _fold_kind(which) and _fold_ready(call)) else 0
        # THE DEVICE HAND-OFF (lane w29-device-io): a live fold kind reads a hand-off X at the operations its fold
        # route serves (`_fold_operation`, `_handoff_op`), kind-exact
        if fold != 0 and which >= 0:
            if which == _KIND_BGMM:
                fold |= MEMBER_DEVICE_DST_PREDICT  # its responsibilities left in a hand-off dst (`_bgmm_query`)
            fold |= MEMBER_DEVICE_X_FIT
            if _fold_operation(which, MEMBER_OP_PREDICT) or _fold_operation(which, MEMBER_OP_SCORE):
                fold |= MEMBER_DEVICE_X_PREDICT
            if _fold_operation(which, MEMBER_OP_TRANSFORM):
                # lane w1042: the distances stay in a hand-off dst (x_cluster/resident.mojo `xc_resident_query`)
                fold |= MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
        elif (which == _KIND_SOM or which == _KIND_FLOWSOM) and call[].route.has_third and (
                member_handoff_route(call[].route)):
            # (lane w833) their predict puts X in a slot of the FlowSOM entry's ops (x_cluster/flowsom_device.mojo)
            fold = MEMBER_DEVICE_X_PREDICT
        # MEMBER_GIL_FREE, every kind (THE GIL RULE; lane lock-device, 2026-12-09, trace in
        # ~/mojolearn-evidence/briefs-20261209/lock-device-RESULT.md "clustering"): the process-wide state the kinds
        # reach is this store (its lock word), the resident centers registry (x_cluster/resident.mojo, lock word),
        # the arena cache (core/arena_cache_run.mojo, lock), the image's context (x_cluster/device_ops.mojo, published
        # once, used under the device-work lock) and API tables written once; the resident handle words are the
        # state's own (one state, one thread). So its C calls take no process lock.
        return _capabilities(which) | fold | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an x_cluster member's first parameter word is its kind")
        var words = _Words(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        var count = _word_count(kind, words, call[].param_count)
        if call[].param_count != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member takes " + String(count) + " parameter words")
        if _fixed_k(kind) and words[unsafe_offset=1] < 1.0:
            raise Error("ValueError: n_clusters must be at least 1, got " + String(Int(words[unsafe_offset=1])))
        if kind == _KIND_BGMM and words[unsafe_offset=1] < 1.0:
            raise Error("ValueError: n_components must be at least 1, got " + String(Int(words[unsafe_offset=1])))
        if kind == _KIND_BGMM and (words[unsafe_offset=10] < 1.0 or words[unsafe_offset=11] < 1.0):
            raise Error("n_init and max_iter must be >= 1")
        if _fixed_k(kind) and words[unsafe_offset=3] < 1.0:
            raise Error("ValueError: n_init must be at least 1, got " + String(Int(words[unsafe_offset=3])))
        call[].state = _mint(words, count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        try:
            _release_resident(held, call)
        finally:
            _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == _QUERY_BGMM_SAMPLE and call[].state != 0:
            var asked_slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            if asked_slot[].kind == _KIND_BGMM:
                _bgmm_sample_outputs(asked_slot, call)
                return 0
        # Only the k-means kinds transform, with n_clusters columns; only
        # BayesianGaussianMixture answers predict_proba, n_components columns.
        var clusters = 0
        var asked = MEMBER_OP_TRANSFORM
        var which = -1
        if call[].state != 0:
            var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            which = held[].kind
            if _fixed_k(which) or which == _KIND_BGMM:
                clusters = _clusters(held)
        elif call[].params and call[].param_count >= 2:
            var words = _Words(unsafe_from_address=call[].params)
            which = Int(words[unsafe_offset=0])
            if _fixed_k(which) or which == _KIND_BGMM:
                clusters = Int(words[unsafe_offset=1])
        if which == _KIND_BGMM:
            asked = MEMBER_OP_PREDICT_PROBA
        call[].out_cols = clusters if call[].flags == asked else 1
        call[].classes = 0
        # predict: int32 cluster ids (every kind); transform (the k-means
        # kinds) float32 distances; predict_proba and score_samples
        # (BayesianGaussianMixture) float32. An unknown kind stays unsaid.
        var op = call[].flags
        if which >= 0:
            if op == MEMBER_OP_PREDICT:
                call[].out_dtype = MEMBER_I32
            elif op == MEMBER_OP_TRANSFORM and _fixed_k(which):
                call[].out_dtype = MEMBER_F32
            elif (op == MEMBER_OP_PREDICT_PROBA or op == MEMBER_OP_SCORE_SAMPLES) and which == _KIND_BGMM:
                call[].out_dtype = MEMBER_F32
            elif op == MEMBER_OP_TRANSFORM and which == _KIND_HARMONY:
                # Harmony's fit_transform: the corrected embedding, X's width (lane M-XCL)
                call[].out_cols = call[].x.cols
                call[].out_dtype = MEMBER_F32
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if member_is_handoff(call[].x) and not (_fold_kind(kind) and _fold_operation(kind, operation)
                                            and _fold_ready(call)):
        # THE DEVICE HAND-OFF's fallback for an operation no device form serves (the capability bits are per group:
        # MeanShift's score, say): the slot's words home once (counted, RUC_HANDOFF), then the host call
        var x = call[].x
        var home = List[Float32](length=max(x.rows * x.cols, 1), fill=Float32(0.0))
        member_handoff_read_view(call[].route, x, Int(home.unsafe_ptr()))
        call[].x = MemberMatrix(Int(home.unsafe_ptr()), x.rows, x.cols)
        try:
            _ = _xcluster_member(operation, address)
        finally:
            call[].x = x
        _ = len(home)  # read through the call above
        return 0
    if member_is_handoff(call[].x):
        _handoff_op(slot, call, operation)  # THE DEVICE HAND-OFF (lane w29-device-io)
    elif (call[].row_index.rows > 0 and _fold_kind(kind) and _fold_operation(kind, operation)
            and _fold_ready(call)):
        _fold_op(slot, call, operation)
    elif operation == MEMBER_OP_FIT and kind == _KIND_MINIBATCH:
        _minibatch_fit(slot, call)
    elif operation == MEMBER_OP_PARTIAL_FIT and kind == _KIND_MINIBATCH:
        _minibatch_partial(slot, call)
    elif operation == MEMBER_OP_PREDICT and kind == _KIND_MINIBATCH:
        _centers_query(slot, call, _RES_PREDICT)
    elif operation == MEMBER_OP_FIT and kind == _KIND_MEANSHIFT:
        _meanshift_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and kind == _KIND_MEANSHIFT:
        _centers_query(slot, call, _RES_PREDICT)
    elif operation == MEMBER_OP_FIT and kind == _KIND_OPTICS:
        _optics_fit(slot, call)
    elif kind == _KIND_OPTICS and operation != MEMBER_OP_EXPORT and operation != MEMBER_OP_IMPORT:
        # scikit-learn's own failure (round b): OPTICS has fit_predict only.
        raise Error("AttributeError: 'OPTICS' object has no attribute '" + _attribute_of(operation) + "'")
    elif operation == MEMBER_OP_FIT and kind == _KIND_AFFINITY:
        _affinity_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and kind == _KIND_AFFINITY:
        _affinity_predict(slot, call)
    elif operation == MEMBER_OP_FIT and kind == _KIND_BISECT:
        _bisect_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and kind == _KIND_BISECT:
        _bisect_predict(slot, call)
    elif operation == MEMBER_OP_FIT and kind == _KIND_HARMONY:
        _harmony_fit(slot, call)
    elif operation == MEMBER_OP_FIT and (kind == _KIND_SOM or kind == _KIND_FLOWSOM):
        _som_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and (kind == _KIND_SOM or kind == _KIND_FLOWSOM):
        _som_predict(slot, call)
    elif operation == MEMBER_OP_FIT and kind == _KIND_BGMM:
        _bgmm_fit(slot, call)
    elif (kind == _KIND_BGMM and operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == _QUERY_BGMM_SAMPLE):
        _bgmm_sample(slot, call)
    elif kind == _KIND_BGMM and (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
            or operation == MEMBER_OP_SCORE_SAMPLES or operation == MEMBER_OP_SCORE):
        _bgmm_query(slot, call, operation)
    elif operation == MEMBER_OP_TRANSFORM and _fixed_k(kind):
        _centers_query(slot, call, _RES_TRANSFORM)
    elif operation == MEMBER_OP_SCORE and _fixed_k(kind):
        _centers_query(slot, call, _RES_SCORE)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(kind), operation)
    return 0


def xcluster_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the x_cluster estimators (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var dst = MemberHandedDst(call, operation, "x_cluster", True)  # (lane w1042; one compare for a host dst)
        var word = 0
        try:
            if dst.predicts:
                dst.refuse(_name(_STORE.state(call[].state)[].kind), operation == MEMBER_OP_PREDICT)
                dst.open_slot(call)
            word = _xcluster_member(operation, address)
        finally:
            dst.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def xcluster_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's x_cluster member entry. One line in the image's
    module initialization, after its variants kernel table exists; a build
    with no vendor (`vendor` < 0) publishes nothing."""
    if vendor < 0:
        return
    member_publish[MEMBER_FAMILY_XCLUSTER](mode, vendor, publisher, xcluster_member_v2)
